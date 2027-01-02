#include "attention_tile.hpp"
#include "halomesh_kernels_internal.h"

namespace {
using namespace hm;

__global__ void gather(hm_attention p, unsigned *err) {
    unsigned r = blockIdx.y, i = blockIdx.x, d = threadIdx.x * 2;
    int k = visible(p, r, i, err);
    if (k < 0) return;
    PageRow row;
    auto *dst = p.gather + (size_t(r) * p.width + i) * 512;
    if (!locate(p.pages, r, k, row)) {
        if (!d) reject(err, HM_INVALID_ARGUMENT);
        dst[d] = dst[d + 1] = 0;
        return;
    }
    auto *src = p.pages.data + row.latent;
    hm_bf16 a = latent_value(src, d), b = latent_value(src, d + 1);
    if (!isfinite(expand(a)) || !isfinite(expand(b))) reject(err);
    dst[d] = a;
    dst[d + 1] = b;
}

// Eight waves share a query. Each wave scores eight gathered keys and each
// thread carries two output channels across successive 64-key online tiles.
template <bool Split>
__global__ __launch_bounds__(256) void attention(hm_attention p, const hm_bf16 *kv_hi,
                                                 uint32_t kv_split, unsigned *err) {
    unsigned r = blockIdx.y, h = blockIdx.x, t = threadIdx.x, lane = t % 32, wave = t / 32;
    size_t head = size_t(r) * p.heads + h;
    __shared__ float q[512], prob[64], rescale, denom, peak;
    __shared__ int key[64];
    if (p.positions[r] >= HM_CONTEXT_MAX) {
        if (!t) reject(err, HM_INVALID_ARGUMENT);
        return;
    }
    const auto *cache = p.kv ? p.kv : p.gather + size_t(r) * p.width * 512;
    auto *in = p.q + head * 512;
    float2 v{expand(in[t * 2]), expand(in[t * 2 + 1])};
    float sine = 0, cosine = 1;
    if (t >= 224) {
        float phase = float(p.positions[r]) * frequency(p.layer, t - 224);
        sincosf(phase, &sine, &cosine);
        v = rotate(v, sine, cosine);
    }
    q[2 * t] = v.x;
    q[2 * t + 1] = v.y;
    if (!t) {
        peak = -INFINITY;
        denom = 0;
    }
    float2 acc{};
    for (unsigned start = 0; start < p.width; start += 64) {
        if (t < 64) {
            unsigned i = start + t;
            int k = i < p.width ? visible(p, r, i, err) : -1;
            key[t] = !p.kv && k >= 0 ? int(i) : k;
        }
        __syncthreads();
        for (int j = wave; j < 64; j += 8) {
            int k = key[j];
            float score = 0;
            if (k >= 0) {
                const auto *kv = attention_row<Split>(cache, kv_hi, kv_split, k);
#pragma unroll
                for (int d = 0; d < 512; d += 32)
                    score = fmaf(q[d + lane], expand(kv[d + lane]), score);
                score = sum_wave(score) * 0x1.6a09e6p-5f;
                if (!isfinite(score)) reject(err);
            }
            if (!lane) prob[j] = k >= 0 ? score : -INFINITY;
        }
        __syncthreads();
        if (!wave) {
            float a = prob[lane], b = prob[lane + 32], old = peak;
            float high = fmaxf(old, maximum<32>(fmaxf(a, b)));
            bool empty = high == -INFINITY;
            float change = empty ? 1.f : expf(old - high);
            a = empty ? 0.f : expf(a - high);
            b = empty ? 0.f : expf(b - high);
            prob[lane] = expand(bf16(a));
            prob[lane + 32] = expand(bf16(b));
            float sum = sum_wave(a + b);
            if (!lane) {
                denom = denom * change + sum;
                peak = high;
                rescale = change;
            }
        }
        __syncthreads();
        acc.x *= rescale;
        acc.y *= rescale;
        for (int j = 0; j < 64; j++) {
            int k = key[j];
            if (k < 0) continue;
            auto *kv = attention_row<Split>(cache, kv_hi, kv_split, k) + 2 * t;
            acc.x = fmaf(prob[j], expand(kv[0]), acc.x);
            acc.y = fmaf(prob[j], expand(kv[1]), acc.y);
        }
        __syncthreads();
    }
    if (!isfinite(p.sink[h])) reject(err);
    float2 out{};
    if (denom != 0) {
        float delta = p.sink[h] - peak;
        // Preserve the usual division order. Split a large negative exponent
        // so scaling a large numerator need not underflow prematurely.
        bool dominant = delta > 80.f;
        float s = dominant ? expf(-.5f * delta) : 1.f;
        float div = dominant ? fmaf(denom * s, s, 1.f) : denom + expf(delta);
        out = {expand(bf16((acc.x * s) * s / div)), expand(bf16((acc.y * s) * s / div))};
    }
    if (t >= 224) out = rotate(out, -sine, cosine);
    if (!isfinite(out.x) || !isfinite(out.y)) reject(err);
    auto dst = p.output + head * HM_WINDOW_BYTES;
    float high = maximum<16>(fmaxf(fabsf(out.x), fabsf(out.y)));
    uint8_t code = ceil_scale(fmaxf(high, 1.e-4f) / 448.f);
    if (!(t % 16)) dst[512 + t / 16] = code;
    dst[2 * t] = encode8(out.x / scale(code));
    dst[2 * t + 1] = encode8(out.y / scale(code));
}

// Four waves score the same 16 keys, each over a quarter of the channels.
// Keep the tile in registers through softmax. A full 64 x 512 BF16 tile
// alone would exhaust LDS. Use a single 16-key WMMA slice at prefill
// sizes to keep two transpose buffers resident per CU.
template <unsigned Keys, bool Split>
__global__ __launch_bounds__(512) void attention_heads(hm_attention p, const hm_bf16 *kv_hi,
                                                          uint32_t kv_split, unsigned *err) {
    using Acc = float __attribute__((ext_vector_type(8)));
    unsigned r = blockIdx.y, first = 16 * blockIdx.x, t = threadIdx.x;
    unsigned wave = t / 32, lane = t % 32, l = t % 16, half = lane / 16;
    unsigned key = (wave / 4) * 16 + l, channel = (wave % 4) * 128;
    if (p.positions[r] >= HM_CONTEXT_MAX) {
        if (!t) reject(err, HM_INVALID_ARGUMENT);
        return;
    }
    __shared__ int index[64];
    __shared__ float partial[3][16][65], rescale[16], denom[16], peak[16];
    __shared__ float2 normalization[16];
    // Shift each head by four LDS banks for the 16-byte probability reads.
    __shared__ __align__(16) hm_bf16 prob[16][64 + 8];
    __shared__ hm_bf16 values[Keys][520];
    const auto *cache = p.kv ? p.kv : p.gather + size_t(r) * p.width * 512;
    size_t head = size_t(r) * p.heads + first;
    // Use the transpose buffer to rotate each query pair once, including
    // the partial head group. All four key groups reuse these queries.
    unsigned qh = t / 32, qd = 16 * lane;
    BfFragment data{};
    if (first + qh < p.heads)
        __builtin_memcpy(&data, p.q + (head + qh) * 512 + qd, sizeof(data));
    __builtin_memcpy(&values[qh][qd], &data, sizeof(data));
    sync_lds();
    unsigned d = 448 + lane * 2;
    float sine, cosine;
    sincosf(float(p.positions[r]) * frequency(p.layer, lane), &sine, &cosine);
    float2 pair = rotate({expand(values[qh][d]), expand(values[qh][d + 1])}, sine, cosine);
    values[qh][d] = bf16(pair.x);
    values[qh][d + 1] = bf16(pair.y);
    sync_lds();
    // A half-wave can retain half of each query and exchange it at the
    // product, trading shuffles for fewer live registers on long batches.
    constexpr unsigned fragments = Keys == 16 ? 4 : 8;
    BfFragment query[fragments];
#pragma unroll
    for (unsigned j = 0; j < fragments; ++j) {
        unsigned slice = Keys == 16 ? 2 * j + half : j;
        __builtin_memcpy(&query[j], &values[l][channel + 16 * slice], sizeof(BfFragment));
    }
    if (!lane) {
        peak[wave] = -INFINITY;
        denom[wave] = 0;
    }
    const float sink = t < 16 && first + t < p.heads ? p.sink[first + t] : 0.f;
    Acc acc[2]{};
    for (unsigned start = 0; start < p.width; start += 64) {
        if (t < 64) {
            unsigned i = start + t;
            int k = i < p.width ? visible(p, r, i, err) : -1;
            index[t] = !p.kv && k >= 0 ? int(i) : k;
        }
        sync_lds();
        int k = index[key];
        BfFragment kv[4]{};
        if (k >= 0) {
            const auto *row = attention_row<Split>(cache, kv_hi, kv_split, k);
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
                __builtin_memcpy(&kv[i], row + channel + 32 * i + 16 * half, sizeof(BfFragment));
        }
        Acc dot{};
        auto product = [&](unsigned i) {
            BfFragment other = other_half(kv[i]);
            BfFragment lo, hi;
            if constexpr (Keys == 16) {
                BfFragment q = other_half(query[i]);
                lo = half ? q : query[i];
                hi = half ? query[i] : q;
            } else {
                lo = query[i * 2];
                hi = query[i * 2 + 1];
            }
            dot = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(lo, half ? other : kv[i], dot);
            dot = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(hi, half ? kv[i] : other, dot);
        };
        // Add the rotated channels last. Summing them into a small partial
        // before the other 448 channels can flip the rounded probability.
        product(0);
        product(1);
        if (wave % 4 != 3) {
            product(2);
            product(3);
#pragma unroll
            for (unsigned i = 0; i < 8; ++i)
                partial[wave % 4][2 * i + half][key] = dot[i];
        }
        sync_lds();
        if (wave % 4 == 3) {
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                unsigned h = 2 * i + half;
                dot[i] += (partial[0][h][key] + partial[1][h][key]) + partial[2][h][key];
            }
            product(2);
            product(3);
#pragma unroll
            for (unsigned i = 0; i < 8; ++i)
                partial[0][2 * i + half][key] = dot[i];
        }
        sync_lds();
        auto score = [&](unsigned j) {
            float v = partial[0][wave][j];
            if (index[j] < 0) return -INFINITY;
            if (!isfinite(v)) reject(err);
            return v / sqrtf(512.f);
        };
        float a = score(lane), b = score(lane + 32), old = peak[wave];
        float high = fmaxf(old, maximum<32>(fmaxf(a, b)));
        bool empty = high == -INFINITY;
        float change = empty ? 1.f : expf(old - high);
        a = empty ? 0.f : expf(a - high);
        b = empty ? 0.f : expf(b - high);
        prob[wave][lane] = bf16(a);
        prob[wave][lane + 32] = bf16(b);
        partial[1][wave][lane] = a;
        partial[1][wave][lane + 32] = b;
        if (!lane) {
            peak[wave] = high;
            rescale[wave] = change;
        }
        auto transpose = [&](unsigned part) {
            if (key / Keys != part) return;
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
                __builtin_memcpy(&values[key % Keys][channel + 32 * i + 16 * half], &kv[i],
                                 sizeof(BfFragment));
        };
        // Publish the first values with the probabilities so the ordered
        // denominator sum can overlap the other waves' first value product.
        transpose(0);
        sync_lds();
        // Use one lane per head for the canonical FMA-first ordered FP32 sum,
        // matching attention_prefill regardless of FP contraction flags.
        if (t < 16) {
            float sum = attention_denom(denom[t], rescale[t], partial[1][t]);
            denom[t] = sum;
            // The next barrier shares one sink adjustment across all 256
            // channel pairs. Keep a zero divisor for fully masked heads.
            if (start + 64 >= p.width) {
                if (!isfinite(sink)) reject(err);
                float s = 1.f;
                if (sum != 0) {
                    float delta = sink - peak[t];
                    bool dominant = delta > 80.f;
                    s = dominant ? expf(-.5f * delta) : 1.f;
                    sum = dominant ? fmaf(sum * s, s, 1.f) : sum + expf(delta);
                }
                normalization[t] = {s, sum};
            }
        }
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            float factor = rescale[2 * i + half];
            acc[0][i] *= factor;
            acc[1][i] *= factor;
        }
#pragma unroll 2
        for (unsigned part = 0; part < 64 / Keys; ++part) {
            if (part) {
                transpose(part);
                sync_lds();
            }
#pragma unroll
            for (unsigned i = 0; i < Keys / 16; ++i) {
                BfFragment weights;
                __builtin_memcpy(&weights, &prob[l][Keys * part + 16 * i], sizeof(weights));
                // Load both adjacent output channels in one LDS word.
                // WMMA's even and odd results are already a RoPE pair.
                unsigned even[8], odd[8];
#pragma unroll
                for (unsigned d = 0; d < 8; ++d) {
                    unsigned lo, hi;
                    unsigned row = 16 * i + 2 * d, col = 32 * wave + 2 * l;
                    __builtin_memcpy(&lo, &values[row][col], sizeof(lo));
                    __builtin_memcpy(&hi, &values[row + 1][col], sizeof(hi));
                    auto channels = attention_channels(lo, hi);
                    even[d] = channels.lo;
                    odd[d] = channels.hi;
                }
                acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                    weights, __builtin_bit_cast(BfFragment, even), acc[0]);
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                    weights, __builtin_bit_cast(BfFragment, odd), acc[1]);
            }
            sync_lds();
        }
    }
    // Each half-wave holds all 32 channels of one output scale group.
    if (wave >= 14) {
        // Both halves need the same 16 phases already used to rotate Q.
        unsigned src_lane = (wave - 14) * 16 + l;
        sine = __shfl(sine, src_lane, 32);
        cosine = __shfl(cosine, src_lane, 32);
    }
    for (unsigned i = 0; i < 8; ++i) {
        unsigned h = 2 * i + half;
        if (first + h >= p.heads) continue;
        auto [s, div] = normalization[h];
        float x = 0, y = 0;
        if (div != 0) {
            x = expand(bf16((acc[0][i] * s) * s / div));
            y = expand(bf16((acc[1][i] * s) * s / div));
        }
        float2 out{x, y};
        if (wave >= 14) out = rotate(out, -sine, cosine);
        if (!isfinite(out.x) || !isfinite(out.y)) reject(err);
        auto *dst = p.output + (head + h) * HM_WINDOW_BYTES;
        float high = maximum<16>(fmaxf(fabsf(out.x), fabsf(out.y)));
        uint8_t code = ceil_scale(fmaxf(high, 1.e-4f) / 448.f);
        if (!l) dst[512 + wave] = code;
        dst[32 * wave + 2 * l] = encode8(out.x / scale(code));
        dst[32 * wave + 2 * l + 1] = encode8(out.y / scale(code));
    }
}

template <bool Pair>
__global__ void compressor(const void *kv, const float *gate, const hm_bf16 *weight, hm_bf16 *out,
                           float eps, unsigned *err) {
    unsigned t = threadIdx.x;
    size_t base = size_t(blockIdx.x) * 512;
    float v[2], ss = 0;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        unsigned d = t + i * 256;
        if constexpr (Pair) {
            size_t j = base * 2 + d;
            auto *x = static_cast<const float *>(kv);
            if (!isfinite(gate[j]) || !isfinite(gate[j + 512])) reject(err);
            v[i] = expand(bf16(pool(x[j], x[j + 512], gate[j], gate[j + 512])));
        } else
            v[i] = expand(static_cast<const hm_bf16 *>(kv)[base + d]);
        ss += v[i] * v[i];
    }
    __shared__ float sums[8];
    ss = sum_wave(ss);
    if (!(t % 32)) sums[t / 32] = ss;
    __syncthreads();
    float norm = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) norm += sums[i];
    if (!isfinite(norm) || !isfinite(norm / 512 + eps)) {
        reject(err);
        return;
    }
    float inv = rsqrtf(norm / 512 + eps);
#pragma unroll
    for (int i = 0; i < 2; i++) {
        unsigned d = t + i * 256;
        store(out, HM_BF16, base + d, v[i] * inv * expand(weight[d]), err);
    }
}
// One descriptor check for both entries. The split entry adds its own bank
// checks on top, so hm_sparse_mla keeps its exact original contract.
bool valid_attention(hm_context c, hm_attention p) {
    return valid(c) && aligned(p.q, 2) && (!p.kv || aligned(p.kv, 2)) && aligned(p.indices, 4) &&
           aligned(p.positions, 4) && aligned(p.sink, 4) && p.output && p.m && p.m <= 65535 &&
           p.heads && p.heads <= 65535 && p.n && p.n <= INT32_MAX && p.width &&
           p.width <= INT32_MAX && p.layer < 40 &&
           (!p.tree || (aligned(p.tree, 2) && p.tree_start <= p.n && p.n - p.tree_start <= 16 &&
                        p.m <= 16));
}
// Split == false never reads kv_hi or kv_split, so the original launches keep
// their original device code; only two unused scalar kernel arguments are added.
template <bool Split>
hm_status_t launch_attention(hm_context c, hm_attention p, const hm_bf16 *kv_hi,
                             uint32_t kv_split) {
    if (p.m > 16 && p.heads > 16 && p.width >= 256)
        return Split ? launch_attention_prefill_split(c, p, kv_hi, kv_split)
                     : launch_attention_prefill(c, p);
    if (unsigned keys = attention_keys(p.m, p.heads)) {
        dim3 grid((p.heads + 15) / 16, p.m);
        if (keys == 16)
            attention_heads<16, Split><<<grid, 512, 0, stream(c)>>>(p, kv_hi, kv_split,
                                                                    c.device_error);
        else
            attention_heads<32, Split><<<grid, 512, 0, stream(c)>>>(p, kv_hi, kv_split,
                                                                    c.device_error);
    } else
        attention<Split><<<dim3(p.heads, p.m), 256, 0, stream(c)>>>(p, kv_hi, kv_split,
                                                                    c.device_error);
    return launched();
}
} // namespace
hm_status_t hm_sparse_mla(hm_context c, hm_attention p) {
    if (!valid_attention(c, p)) return HM_INVALID_ARGUMENT;
    if (!p.kv) {
        if (!valid_pages(p.pages) || p.n > HM_CONTEXT_MAX / ratio(p.pages) || p.width > 640 ||
            !aligned(p.gather, 2) || p.gather_bytes < size_t(p.m) * p.width * 512 * sizeof(hm_bf16))
            return HM_INVALID_ARGUMENT;
        gather<<<dim3(p.width, p.m), 256, 0, stream(c)>>>(p, c.device_error);
        if (launched() != HM_OK) return HM_HIP_ERROR;
    } else if (p.pages.data || p.gather) {
        return HM_INVALID_ARGUMENT;
    }
    return launch_attention<false>(c, p, nullptr, 0);
}
hm_status_t hm::hm_sparse_mla_split(hm_context c, hm_attention p, hm::attention_split s) {
    if (!valid_attention(c, p) || !p.kv || p.pages.data || p.gather || !s.kv_hi ||
        !aligned(s.kv_hi, 2) || s.kv_split > p.n)
        return HM_INVALID_ARGUMENT;
    return launch_attention<true>(c, p, s.kv_hi, s.kv_split);
}
hm_status_t hm_compress(hm_context c, const void *kv, const float *gate, const hm_bf16 *norm,
                        hm_bf16 *out, unsigned groups, unsigned ratio, float eps) {
    if (!valid(c) || !aligned(kv, ratio == 1 ? 2 : 4) || !aligned(norm, 2) || !aligned(out, 2) ||
        !groups || groups > INT32_MAX / 256 || !std::isfinite(eps) || eps <= 0 ||
        (ratio != 1 && ratio != 2) || (ratio == 2 && !aligned(gate, 4)))
        return HM_INVALID_ARGUMENT;
    if (ratio == 2)
        compressor<true><<<groups, 256, 0, stream(c)>>>(kv, gate, norm, out, eps, c.device_error);
    else
        compressor<false><<<groups, 256, 0, stream(c)>>>(kv, gate, norm, out, eps, c.device_error);
    return launched();
}
