#include "../../hip/common.hpp"
#include "../../hip/hc.hpp"
#include "runtime_internal.hpp"
#include "nemo_q8.hpp"
#include <type_traits>
#include "vision_order.hpp"
#include "vision_v1b.hpp"

namespace hmrt {
namespace ops {
namespace {

__device__ __forceinline__ uint32_t bits(float x) {
    return __builtin_bit_cast(uint32_t, x);
}
__device__ __forceinline__ float real(uint32_t u) {
    return __builtin_bit_cast(float, u);
}
__device__ __forceinline__ float expand(uint16_t b) {
    return real(uint32_t(b) << 16);
}
__device__ __forceinline__ uint16_t bf16(float f) {
    uint32_t u = bits(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float e8m0(uint8_t s) {
    if (s == 255) return real(0x7fc00000u);
    return real(s ? uint32_t(s) << 23 : 0x00400000u);
}
__device__ __forceinline__ uint8_t ceil_scale(float x) {
    return uint8_t((bits(x) + 0x7fffffu) >> 23);
}
__device__ __forceinline__ float fp8(unsigned u) {
    unsigned m = u & 127u;
    unsigned mag = m < 8u ? bits(float(m) * 0x1p-9f) : (m + 960u) << 20;
    if (m == 127u) mag = 0x7fc00000u;
    return real(mag | ((u & 128u) << 24));
}
__device__ __forceinline__ float fp4(unsigned u) {
    unsigned m = u & 7u;
    unsigned mag = m < 2u ? m * 0x3f000000u : (252u + m) << 22;
    return real(mag | ((u & 8u) << 28));
}
__device__ __forceinline__ uint8_t encode4(float x) {
    float a = fabsf(x);
    return uint8_t(((bits(x) >> 28) & 8u) | ((a > .25f) + (a >= .75f) + (a > 1.25f) +
                                            (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.0f)));
}
__device__ __forceinline__ float softplus_dev(float z) {
    if (z > 20.f) return z;
    float e = expf(z), t = 1.f + e;
    return log2f(t) * 0x1.62e43p-1f + (e - (t - 1.f)) / t;
}
__device__ __constant__ float kRopeFreq[2][32] = {
    {1.000000000e+00f, 7.498942018e-01f, 5.623413324e-01f, 4.216965139e-01f, 3.162277639e-01f,
     2.371373624e-01f, 1.778279394e-01f, 1.333521456e-01f, 1.000000015e-01f, 7.498941571e-02f,
     5.623412877e-02f, 4.216964915e-02f, 3.162277862e-02f, 2.371373586e-02f, 1.778279431e-02f,
     1.333521493e-02f, 9.999999776e-03f, 7.498942316e-03f, 5.623413250e-03f, 4.216964822e-03f,
     3.162277862e-03f, 2.371373819e-03f, 1.778279431e-03f, 1.333521446e-03f, 1.000000047e-03f,
     7.498941850e-04f, 5.623413017e-04f, 4.216964880e-04f, 3.162277862e-04f, 2.371373848e-04f,
     1.778279402e-04f, 1.333521504e-04f},
    {1.000000000e+00f, 6.876560450e-01f, 4.728707969e-01f, 3.251724541e-01f, 2.236067951e-01f,
     1.537645608e-01f, 1.057371199e-01f, 7.271077484e-02f, 5.000000075e-02f, 3.438280150e-02f,
     2.364354022e-02f, 1.625862345e-02f, 1.118034031e-02f, 7.688228041e-03f, 5.286856554e-03f,
     3.635538509e-03f, 2.499999944e-03f, 1.719140098e-03f, 1.182176988e-03f, 8.129311609e-04f,
     5.590170040e-04f, 3.844113962e-04f, 2.643428161e-04f, 1.817769371e-04f, 1.250000059e-04f,
     8.595699910e-05f, 5.910885375e-05f, 4.064655514e-05f, 2.795085129e-05f, 1.922056981e-05f,
     1.321714080e-05f, 9.088847037e-06f}};
__device__ __forceinline__ float frequency(int layer, int pair) {
    bool yarn = layer >= 2 && layer < 40;
    float f = kRopeFreq[yarn ? 1 : 0][pair];
    if (!yarn) return f;
    float ramp = fminf(1.f, fmaxf(0.f, (float(pair) - 15.f) / 10.f));
    return f * (1.f - ramp) + (f / 16.f) * ramp;
}
__device__ __forceinline__ float block_sum(float v, float *sh) {
    for (int o = 16; o; o >>= 1) v += __shfl_down(v, o, 32);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (!lane) sh[warp] = v;
    __syncthreads();
    float t = (threadIdx.x < 8) ? sh[threadIdx.x] : 0.f;
    for (int o = 16; o; o >>= 1) t += __shfl_down(t, o, 32);
    if (threadIdx.x == 0) sh[0] = t;
    __syncthreads();
    float out = sh[0];
    __syncthreads();
    return out;
}
__device__ __forceinline__ float block_max(float v, float *sh) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_down(v, o, 32));
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (!lane) sh[warp] = v;
    __syncthreads();
    float t = (threadIdx.x < 8) ? sh[threadIdx.x] : -INFINITY;
    for (int o = 16; o; o >>= 1) t = fmaxf(t, __shfl_down(t, o, 32));
    if (threadIdx.x == 0) sh[0] = t;
    __syncthreads();
    float out = sh[0];
    __syncthreads();
    return out;
}
__device__ __forceinline__ bool block_any(bool v, uint32_t *sh) {
    uint32_t m = uint32_t(__ballot(v));
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (!lane) sh[warp] = m;
    __syncthreads();
    uint32_t any = sh[0] | sh[1] | sh[2] | sh[3] | sh[4] | sh[5] | sh[6] | sh[7];
    __syncthreads();
    return any != 0u;
}
__device__ __forceinline__ uint64_t splitmix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void k_embed(const uint16_t *w, hm_zip3 packed, uint32_t cols, uint32_t vocab_rows,
                        const uint32_t *tokens, uint16_t *out, uint32_t col_off,
                        uint32_t out_cols, uint32_t token) {
    uint32_t r = blockIdx.x;
    uint32_t tok = tokens ? tokens[r] : token;
    uint16_t *dst = out + size_t(r) * out_cols + col_off;
    if (tok >= vocab_rows) return; // Caller clears the partial row first.
    if (!packed.sign_mantissa) {
        const uint16_t *src = w + size_t(tok) * cols;
        for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) dst[c] = src[c];
        return;
    }
    for (unsigned c = threadIdx.x; c < cols; c += blockDim.x) {
        size_t i = size_t(tok)*cols + c, block = i / 32;
        unsigned lane = i % 32, bit = 1u << lane;
        const auto *plane = packed.planes + 3*block;
        unsigned code = ((plane[0] >> lane) & 1) | (((plane[1] >> lane) & 1) << 1) |
                        (((plane[2] >> lane) & 1) << 2);
        unsigned exponent = packed.first + code;
        if (code == 7) {
            unsigned mask = plane[0] & plane[1] & plane[2];
            exponent = packed.exponents[packed.prefix[block] + __popc(mask & (bit - 1))];
        }
        unsigned sm = packed.sign_mantissa[i];
        dst[c] = uint16_t(((sm & 0x80) << 8) | (exponent << 7) | (sm & 0x7f));
    }
}
__global__ void k_cast_f2b(const float *x, uint16_t *y, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = bf16(x[i]);
}
__global__ void k_cast_b2f(const uint16_t *x, float *y, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = expand(x[i]);
}
using Bf8 = uint16_t __attribute__((ext_vector_type(8)));
using Fl4 = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float hc_dot(float dot, Bf8 b, Fl4 lo, Fl4 hi) {
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) dot = fmaf(expand(b[i]), lo[i], dot);
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) dot = fmaf(expand(b[i+4]), hi[i], dot);
    return dot;
}

__device__ __forceinline__ float hc_square(float ss, Bf8 b) {
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) ss = fmaf(expand(b[i]), expand(b[i]), ss);
    return ss;
}

// Keep the single-token contiguous splits. For M>1 each block owns one of the
// original eight waves, so its FMA chain and the final tree both stay unchanged.
template<unsigned R>
__global__ void k_hc_proj_split(const Bf8 *x, const Fl4 *fn, unsigned col_off, unsigned out_cols,
                                float *out, float *partial, uint32_t *counters) {
    constexpr unsigned chunks = kHcDim/8;
    unsigned m = blockIdx.x, split = blockIdx.y, t = threadIdx.x;
    unsigned start = R == 1 ? split*(chunks/8) : split*32;
    unsigned end = R == 1 ? start + chunks/8 : chunks;
    float ss[R]{}, dot[R]{};
    for (unsigned i = start+t; i < end; i += 256) {
        auto *w = fn + 2*(m*chunks+i);
        Fl4 lo = w[0], hi = w[1];
#pragma unroll
        for (unsigned j = 0; j < R; ++j) {
            Bf8 v = x[j*chunks+i];
            ss[j] = hc_square(ss[j], v);
            dot[j] = hc_dot(dot[j], v, lo, hi);
        }
    }
    __shared__ float sh[8];
    partial += m*R*16;
#pragma unroll
    for (unsigned j = 0; j < R; ++j) {
        float s = R == 1 ? block_sum(ss[j], sh) : hm::sum_wave(ss[j]);
        float d = R == 1 ? block_sum(dot[j], sh) : hm::sum_wave(dot[j]);
        if (!t) {
            partial[j*16+split] = s;
            partial[j*16+8+split] = d;
        }
    }
    if (t) return;
    __threadfence();
    if (__hip_atomic_fetch_add(counters+m, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) != 7)
        return;
    counters[m] = 0;
    auto total = [&](unsigned offset) {
        float v[8];
#pragma unroll
        for (unsigned i = 0; i < 8; ++i)
            v[i] = real(__hip_atomic_load(reinterpret_cast<unsigned *>(partial)+offset+i,
                                          __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT));
        if constexpr (R == 1) {
            float sum = 0;
            for (float a : v) sum += a;
            return sum;
        }
        return ((v[0]+v[4])+(v[2]+v[6])) + ((v[1]+v[5])+(v[3]+v[7]));
    };
    for (unsigned j = 0; j < R; ++j)
        out[j*out_cols+col_off+m] = total(j*16+8)*rsqrtf(total(j*16)/kHcDim + 1e-20f);
}

#if HM_TIER1_EAGER_FUSIONS
template <unsigned Stride> __device__ __forceinline__ float hc_sum4(float v) {
    v += hm::exchange<Stride>(v);
    return v + hm::exchange<Stride * 2>(v);
}

/* F1b: Fused HC projection (replicated 24-row fn, M=1..16) + exact Sinkhorn.
 * Uses counters[0..23] for per-column 8-split arrival and counters[24] for
 * 24-column arrival; all counters self-reset to 0 before returning. */
template <unsigned R>
__global__ void k_hc_proj_sinkhorn(const Bf8 *x, const Fl4 *fn, const float *scale,
                                   const float *base, float *hc_mix_out, float *sinkhorn_out,
                                   float *partial, uint32_t *counters, uint32_t *err) {
    constexpr unsigned chunks = kHcDim / 8;
    unsigned m = blockIdx.x, split = blockIdx.y, t = threadIdx.x;
    unsigned start = R == 1 ? split * (chunks / 8) : split * 32;
    unsigned end = R == 1 ? start + chunks / 8 : chunks;
    float *const partial_base = partial;
    float ss[R]{}, dot[R]{};
    if (!m) {
        for (unsigned i = start + t; i < end; i += 256) {
            auto *w = fn + 2 * (m * chunks + i);
            Fl4 lo = w[0], hi = w[1];
#pragma unroll
            for (unsigned j = 0; j < R; ++j) {
                Bf8 v = x[j * chunks + i];
                ss[j] = hc_square(ss[j], v);
                dot[j] = hc_dot(dot[j], v, lo, hi);
                if constexpr (R > 8) __builtin_amdgcn_sched_barrier(0);
            }
        }
    } else {
        for (unsigned i = start + t; i < end; i += 256) {
            auto *w = fn + 2 * (m * chunks + i);
            Fl4 lo = w[0], hi = w[1];
#pragma unroll
            for (unsigned j = 0; j < R; ++j) {
                Bf8 v = x[j * chunks + i];
                dot[j] = hc_dot(dot[j], v, lo, hi);
                if constexpr (R > 8) __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
    __shared__ float sh[8];
    partial += m * R * 16;
#pragma unroll
    for (unsigned j = 0; j < R; ++j) {
        if (!m) {
            float s = R == 1 ? block_sum(ss[j], sh) : hm::sum_wave(ss[j]);
            if (!t) partial[j * 16 + split] = s;
        }
        float d = R == 1 ? block_sum(dot[j], sh) : hm::sum_wave(dot[j]);
        if (!t) partial[j * 16 + 8 + split] = d;
    }
    if (t >= 32) return;
    int col_last = 0;
    if (!t) {
        __threadfence();
        col_last = (__hip_atomic_fetch_add(counters + m, 1u, __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_AGENT) == 7u) ? 1 : 0;
    }
    if (!__shfl(col_last, 0, 32)) return;
    int all_last = 0;
    if (!t) {
        counters[m] = 0;
        auto total = [&](unsigned offset) {
            float v[8];
#pragma unroll
            for (unsigned i = 0; i < 8; ++i)
                v[i] = real(__hip_atomic_load(reinterpret_cast<unsigned *>(partial) + offset + i,
                                              __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT));
            if constexpr (R == 1) {
                float sum = 0;
                for (float a : v) sum += a;
                return sum;
            }
            return ((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7]));
        };
        for (unsigned j = 0; j < R; ++j) {
            if (!m) partial_base[j * 16] = rsqrtf(total(j * 16) / kHcDim + 1e-20f);
            hc_mix_out[j * 24 + m] = total(j * 16 + 8);
        }
        __threadfence();
        all_last = (__hip_atomic_fetch_add(counters + 24, 1u, __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_AGENT) == 23u) ? 1 : 0;
        if (all_last) counters[24] = 0;
    }
    if (!__shfl(all_last, 0, 32)) return;
    /* Apply shared inv_rms from column 0 to all 24 columns in parallel before Sinkhorn. */
    for (unsigned r = 0; r < R; ++r) {
        const float inv = real(__hip_atomic_load(
            reinterpret_cast<const unsigned *>(partial_base) + r * 16, __ATOMIC_ACQUIRE,
            __HIP_MEMORY_SCOPE_AGENT));
        if (t < 24u) {
            auto *mix_u = reinterpret_cast<unsigned *>(hc_mix_out + r * 24 + t);
            float raw_dot =
                real(__hip_atomic_load(mix_u, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT));
            __hip_atomic_store(mix_u, __float_as_uint(raw_dot * inv), __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __threadfence();
    /* Exact 16-lane Sinkhorn matching ops.hip::sinkhorn bit-for-bit. */
    constexpr float eps = 1.e-6f;
    const unsigned lane = t % 16, half = t / 16;
#pragma unroll 1
    for (unsigned r = half; r < R; r += 2) {
        const auto *mix_u = reinterpret_cast<const unsigned *>(hc_mix_out + r * 24);
        float *out = sinkhorn_out + r * 24;
        if (lane < 8) {
            float mv = real(__hip_atomic_load(mix_u + lane, __ATOMIC_ACQUIRE,
                                              __HIP_MEMORY_SCOPE_AGENT));
            float z = mv * scale[lane / 4] + base[lane];
            if (!isfinite(z)) hm::reject(err);
            float p = 1.f / (1.f + expf(-z));
            out[lane] = lane < 4 ? p + eps : 2.f * p;
        }
        float mv8 = real(__hip_atomic_load(mix_u + 8 + lane, __ATOMIC_ACQUIRE,
                                           __HIP_MEMORY_SCOPE_AGENT));
        float a = mv8 * scale[2] + base[8 + lane];
        if (!isfinite(a)) hm::reject(err);
        a = expf(a - hm::maximum<4>(a));
        a = a / hc_sum4<1>(a) + eps;
        a /= hc_sum4<4>(a) + eps;
        for (int iter = 1; iter < 20; ++iter) {
            a /= hc_sum4<1>(a) + eps;
            a /= hc_sum4<4>(a) + eps;
        }
        hm::store(out, HM_FP32, 8 + lane, a, err);
    }
}

/* F2 + F3 helper: exact ops.hip::rms_body<true, false> for aligned widths <= 2048. */
template <unsigned Width>
__device__ __forceinline__ void rms_row_exact(uint16_t *x, const uint16_t *w, uint16_t *dst,
                                              uint32_t *err) {
    static_assert(Width % 8 == 0 && Width <= 2048);
    __shared__ float sums[8];
    const unsigned tid = threadIdx.x;
    const bool aligned16 = ((uintptr_t(x) | uintptr_t(w) | uintptr_t(dst)) & 15u) == 0u;
    Bf8 cached{};
    float ss = 0.f;
    if (aligned16) {
        const unsigned i = tid * 8;
        if (i < Width) {
            cached = hm::load<Bf8>(x + i);
            ss = hc_square(ss, cached);
        }
    } else {
        for (unsigned i = tid; i < Width; i += 256) {
            float f = expand(x[i]);
            ss += f * f;
        }
    }
    ss = hm::sum_wave(ss);
    if ((tid % 32) == 0) sums[tid / 32] = ss;
    hm::sync_lds();
    const float sum = hm::sum_wave(tid % 32 < 8 ? sums[tid % 32] : 0.f);
    if (!isfinite(sum)) hm::reject(err);
    const float inv = rsqrtf(sum / float(Width) + 1e-20f);
    if (aligned16) {
        const unsigned i = tid * 8;
        if (i < Width) {
            Bf8 wv = hm::load<Bf8>(w + i);
            bool bad = false;
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                cached[j] = bf16(expand(cached[j]) * inv * expand(wv[j]));
                bad |= (cached[j] & 0x7f80) == 0x7f80;
            }
            if (bad) hm::reject(err);
            __builtin_memcpy(dst + i, &cached, sizeof(cached));
        }
    } else {
        for (unsigned i = tid; i < Width; i += 256)
            hm::store(dst, HM_BF16, i, expand(x[i]) * inv * expand(w[i]), err);
    }
}

template <bool WriteUnpacked = false>
__device__ __forceinline__ void pack_window_row_fused(uint16_t *kv_row, const uint16_t *kv_norm,
                                                      uint32_t pos, int layer, uint8_t *packed_row,
                                                      uint16_t *dfly_row, uint32_t *err) {
    __shared__ alignas(16) uint16_t kv_sh[kKVDim];
    const unsigned t = threadIdx.x;
    /* 1. Exact kv_norm(512) -> BF16 rounded in kv_sh. */
    rms_row_exact<kKVDim>(kv_row, kv_norm, kv_sh, err);
    hm::sync_lds();
    /* 2. Exact k_rope(64) in place on kv_sh[448..511] -> BF16 rounded. */
    if (t < kRopeDim / 2) {
        const float phase = float(pos) * frequency(layer, int(t));
        float s, c;
        sincosf(phase, &s, &c);
        uint16_t *p = kv_sh + (kKVDim - kRopeDim) + 2u * t;
        const float a = expand(p[0]), b = expand(p[1]);
        p[0] = bf16(a * c - b * s);
        p[1] = bf16(b * c + a * s);
    }
    hm::sync_lds();
    /* 3. Write rotated BF16 to kv_full (and dfly_staged if active) + exact FP8 window quant. */
    const uint16_t b0 = kv_sh[2u * t], b1 = kv_sh[2u * t + 1u];
    const float x = expand(b0), y = expand(b1);
    if (!isfinite(x) || !isfinite(y)) hm::reject(err);
    const float peak = hm::maximum<16>(fmaxf(fabsf(x), fabsf(y)));
    const uint8_t code = hm::ceil_scale(fmaxf(peak, 1.e-4f) / 448.f);
    const float sc = hm::scale(code);
    const uint8_t q0 = hm::encode8(x / sc);
    const uint8_t q1 = hm::encode8(y / sc);
    if constexpr (WriteUnpacked) {
        if (!(sc > 0.f) || !isfinite(sc)) hm::reject(err);
        hm::store(kv_row, HM_BF16, 2u * t, hm::fp8(q0) * sc, err);
        hm::store(kv_row, HM_BF16, 2u * t + 1u, hm::fp8(q1) * sc, err);
    } else {
        kv_row[2u * t] = b0;
        kv_row[2u * t + 1u] = b1;
        if (dfly_row) {
            dfly_row[2u * t] = b0;
            dfly_row[2u * t + 1u] = b1;
        }
        if ((t % 16u) == 0u) packed_row[512u + t / 16u] = code;
        packed_row[2u * t] = q0;
        packed_row[2u * t + 1u] = q1;
    }
}

__global__ void k_pack_window_fused(uint16_t *kv_full, const uint16_t *kv_norm,
                                    const uint32_t *positions, int layer, uint8_t *packed_out,
                                    uint16_t *dfly_dst, uint32_t *err) {
    const uint32_t r = blockIdx.x;
    pack_window_row_fused<false>(kv_full + size_t(r) * kKVDim, kv_norm, positions[r], layer,
                                 packed_out + size_t(r) * kWindowBytes,
                                 dfly_dst ? dfly_dst + size_t(r) * kKVDim : nullptr, err);
}

/* F2 + F3 combined when paired == true: blockIdx.y == 0 runs q_norm(1280);
 * blockIdx.y == 1 runs kv_norm(512) -> rope -> [dfly_staged] -> window FP8 quant (or round-trip). */
template <bool WriteUnpacked = false>
__global__ void k_qnorm_and_pack_window(uint16_t *qr_full, const uint16_t *q_norm,
                                        uint16_t *kv_full, const uint16_t *kv_norm,
                                        const uint32_t *positions, int layer, uint8_t *packed_out,
                                        uint16_t *dfly_dst, uint32_t *err) {
    const uint32_t r = blockIdx.x;
    if (blockIdx.y == 0u) {
        uint16_t *qrow = qr_full + size_t(r) * kQLora;
        rms_row_exact<kQLora>(qrow, q_norm, qrow, err);
        return;
    }
    pack_window_row_fused<WriteUnpacked>(
        kv_full + size_t(r) * kKVDim, kv_norm, positions[r], layer,
        packed_out ? packed_out + size_t(r) * kWindowBytes : nullptr,
        dfly_dst ? dfly_dst + size_t(r) * kKVDim : nullptr, err);
}
#endif

// One workgroup owns a single 32-lane slice of the original 256-lane
// reduction. Its waves share a weight panel across four input rows each.
template<unsigned Waves>
__global__ void k_hc_proj_rows(const Bf8 *x, const Fl4 *fn, unsigned cols, unsigned rows,
                               float *partial) {
    constexpr unsigned chunks = kHcDim/8, R = 4;
    __shared__ Fl4 panel[Waves][64];
    unsigned wave = threadIdx.x/32, lane = threadIdx.x%32;
    unsigned first = (blockIdx.x*Waves+wave)*R, col = blockIdx.y*Waves;
    unsigned split = blockIdx.z;
    float ss[R]{}, dot[Waves][R]{};
    for (unsigned i = split*32+lane; i < chunks; i += 256) {
        if (i >= 256) hm::sync_lds();
        if (col+wave < cols) {
            auto *w = fn + 2*((col+wave)*chunks+i);
            panel[wave][2*lane] = w[0];
            panel[wave][2*lane+1] = w[1];
        }
        Bf8 a[R];
#pragma unroll
        for (unsigned j = 0; j < R; ++j) {
            a[j] = first+j < rows ? x[(first+j)*chunks+i] : Bf8{};
            if (!col) ss[j] = hc_square(ss[j],a[j]);
        }
        hm::sync_lds();
#pragma unroll
        for (unsigned c = 0; c < Waves; ++c) {
            if (col+c >= cols) continue;
            Fl4 lo = panel[c][2*lane], hi = panel[c][2*lane+1];
#pragma unroll
            for (unsigned j = 0; j < R; ++j)
                dot[c][j] = hc_dot(dot[c][j],a[j],lo,hi);
        }
    }
#pragma unroll
    for (unsigned j = 0; j < R; ++j) {
        if (first+j >= rows) break;
        auto store = [&](unsigned m, float value) {
            float sum = hm::sum_wave(value);
            if (!lane) partial[((first+j)*25+m)*8+split] = sum;
        };
        if (!col) store(24,ss[j]);
#pragma unroll
        for (unsigned c = 0; c < Waves; ++c)
            if (col+c < cols) store(col+c,dot[c][j]);
    }
}

// Two groups of 256 threads share each eight-row input tile for prefill (n_rows > 64).
// Halves MALL HC-weight traffic vs R=4 while preserving exact per-row reduction order.
__global__ void k_hc_proj_prefill(const Bf8 *x, const Fl4 *fn, unsigned local_rows, unsigned rows,
                                  unsigned col_off, unsigned out_cols, float *out) {
    constexpr unsigned R = 8, C = 12, chunks = kHcDim/8;
    static_assert(chunks % 256 == 0);
    __shared__ Bf8 tile[R][256];
    __shared__ float sums[R][2*C+1][8];
    unsigned first = blockIdx.x*R, half = threadIdx.x/256, t = threadIdx.x%256;
    float ss[R]{}, dot[C][R]{};
    for (unsigned i = t; i < chunks; i += 256) {
        if (i >= 256) hm::sync_lds();
#pragma unroll
        for (unsigned j = 0; j < R/2; ++j) {
            unsigned r = (R/2)*half+j;
            tile[r][t] = first+r < rows ? x[(first+r)*chunks+i] : Bf8{};
        }
        hm::sync_lds();
        Bf8 a[R];
#pragma unroll
        for (unsigned j = 0; j < R; ++j) {
            a[j] = tile[j][t];
            if (!half) ss[j] = hc_square(ss[j], a[j]);
        }
#pragma unroll
        for (unsigned c = 0; c < C; ++c) {
            unsigned m = half*C+c;
            if (m >= local_rows) continue;
            auto *w = fn + 2*(m*chunks+i);
            Fl4 lo = w[0], hi = w[1];
#pragma unroll
            for (unsigned j = 0; j < R; ++j)
                dot[c][j] = hc_dot(dot[c][j], a[j], lo, hi);
        }
    }
    unsigned lane = t%32;
#pragma unroll
    for (unsigned j = 0; j < R; ++j) {
        if (!half) {
            float v = hm::sum_wave(ss[j]);
            if (!lane) sums[j][2*C][t/32] = v;
        }
#pragma unroll
        for (unsigned c = 0; c < C; ++c) {
            float v = hm::sum_wave(dot[c][j]);
            if (!lane) sums[j][half*C+c][t/32] = v;
        }
    }
    hm::sync_lds();
    unsigned j = threadIdx.x/64;
    if (first+j >= rows) return;
    float ss_total = hm::sum_wave(lane < 8 ? sums[j][2*C][lane] : 0.f);
    float scale = rsqrtf(ss_total/kHcDim + 1e-20f);
    unsigned out_warp = (threadIdx.x/32) & 1u;
    for (unsigned m = out_warp; m < local_rows; m += 2) {
        float d = hm::sum_wave(lane < 8 ? sums[j][m][lane] : 0.f);
        if (!lane) out[(first+j)*out_cols+col_off+m] = d*scale;
    }
}

__global__ void k_hc_proj_finish(const float *partial, unsigned cols, unsigned offset,
                                 unsigned stride, float *out) {
    unsigned r = blockIdx.x, t = threadIdx.x;
    auto total = [&](unsigned m) {
        auto *v = partial+(r*25+m)*8;
        return ((v[0]+v[4])+(v[2]+v[6])) + ((v[1]+v[5])+(v[3]+v[7]));
    };
    if (t < cols) out[r*stride+offset+t] = total(t)*rsqrtf(total(24)/kHcDim + 1e-20f);
}

__global__ void k_hc_pre_rmsnorm(const Bf8 *x, const float *pre, unsigned stride,
                                 const Bf8 *weight, Bf8 *y, unsigned *err) {
    // Match hm_rmsnorm_bf16's aligned 8-wide, 256-thread traversal and wave tree.
    constexpr unsigned width = kHidden/8;
    __shared__ float sums[8];
    unsigned r = blockIdx.x, t = threadIdx.x;
    x += r*4*width;
    pre += r*stride;
    Bf8 mixed[3];
    float ss = 0;
#pragma unroll
    for (unsigned j = 0; j < 3; ++j) {
        unsigned i = t+j*256;
        if (i >= width) continue;
        Bf8 a = x[i], b = x[width+i], c = x[2*width+i], d = x[3*width+i];
#pragma unroll
        for (unsigned k = 0; k < 8; ++k)
            mixed[j][k] = hc_pre_value(pre, a[k], b[k], c[k], d[k]);
        ss = hc_square(ss, mixed[j]);
    }
    ss = hm::sum_wave(ss);
    if (t%32 == 0) sums[t/32] = ss;
    hm::sync_lds();
    float total = hm::sum_wave(t%32 < 8 ? sums[t%32] : 0.f);
    float inv = rsqrtf(total/kHidden + 1e-20f);
    bool bad = !isfinite(total);
#pragma unroll
    for (unsigned j = 0; j < 3; ++j) {
        unsigned i = t+j*256;
        if (i >= width) continue;
        Bf8 v = mixed[j], w = weight[i];
#pragma unroll
        for (unsigned k = 0; k < 8; ++k) {
            v[k] = hc_norm_value(v[k], inv, w[k]);
            bad |= (v[k] & 0x7f80) == 0x7f80;
        }
        y[r*width+i] = v;
    }
    if (bad) hm::reject(err);
}
__global__ void k_hc_post(const Bf8 *x, const Bf8 *resid, const float *out24, Bf8 *y) {
    constexpr unsigned width = kHidden/8;
    unsigned r = blockIdx.x;
    const float *p = out24 + r*24;
    for (unsigned d = threadIdx.x; d < width; d += blockDim.x) {
        unsigned off = r*4*width+d;
        Bf8 xv = x[r*width+d], a = resid[off], b = resid[off+width],
            u = resid[off+2*width], v = resid[off+3*width];
#pragma unroll
        for (unsigned h = 0; h < 4; ++h) {
            Bf8 result;
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                result[i] = hm::hc_post(p, h, xv[i], a[i], b[i], u[i], v[i]);
            }
            y[off+h*width] = result;
        }
    }
}
__global__ void k_rope_heads(uint16_t *x, const uint32_t *positions, uint32_t heads,
                             uint32_t head_dim, uint32_t last_dims, int layer) {
    uint32_t r = blockIdx.x, h = blockIdx.y*8+threadIdx.x/32, i = threadIdx.x%32;
    if (h >= heads) return;
    uint32_t pairs = last_dims / 2;
    if (i >= pairs) return;
    float phase = float(positions[r]) * frequency(layer, int(i));
    float s, c;
    sincosf(phase, &s, &c);
    uint16_t *p = x + (size_t(r) * heads + h) * head_dim + (head_dim - last_dims) + 2 * i;
    float a = expand(p[0]), b = expand(p[1]);
    p[0] = bf16(a * c - b * s);
    p[1] = bf16(b * c + a * s);
}
__global__ void k_rope(uint16_t *x, const uint32_t *positions, uint32_t width, uint32_t last_dims,
                       int layer, int inverse) {
    uint32_t r = blockIdx.x;
    uint32_t i = threadIdx.x;
    uint32_t pairs = last_dims / 2;
    if (i >= pairs) return;
    float phase = float(positions[r]) * frequency(layer, int(i));
    float s, c;
    sincosf(phase, &s, &c);
    if (inverse) s = -s;
    uint16_t *p = x + size_t(r) * width + (width - last_dims) + 2 * i;
    float a = expand(p[0]), b = expand(p[1]);
    p[0] = bf16(a * c - b * s);
    p[1] = bf16(b * c + a * s);
}
__global__ void k_hc_mean(const uint16_t *h, uint16_t *out, uint32_t out_off, uint32_t out_stride) {
    uint32_t r = blockIdx.x;
    const uint16_t *hr = h + size_t(r) * kHcDim;
    uint16_t *o = out + size_t(r) * out_stride + out_off;
    for (uint32_t d = threadIdx.x; d < kHidden; d += blockDim.x) {
        float v = expand(hr[d]) + expand(hr[kHidden + d]) + expand(hr[2 * kHidden + d]) +
                  expand(hr[3 * kHidden + d]);
        o[d] = bf16(v * 0.25f);
    }
}
__global__ void k_swiglu(const uint16_t *gate, const uint16_t *up, const float *route,
                         uint32_t inter, uint16_t *out) {
    uint32_t r = blockIdx.x;
    for (uint32_t j = threadIdx.x; j < inter; j += blockDim.x) {
        float g = fminf(expand(gate[size_t(r) * inter + j]), 10.f);
        float u = fmaxf(-10.f, fminf(10.f, expand(up[size_t(r) * inter + j])));
        float v = (g / (1.f + expf(-g))) * u;
        if (route) v *= route[r];
        out[size_t(r) * inter + j] = bf16(v);
    }
}
__global__ void k_mul_cast(const float *x, float scale, uint16_t *y, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = bf16(x[i] * scale);
}
__global__ void k_scale_round(const uint16_t *x, float scale, float *y, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = expand(bf16(expand(x[i]) * scale));
}
__global__ void k_bias_cast(const float *x, const uint16_t *bias, uint16_t *y, uint32_t cols) {
    uint32_t r = blockIdx.x;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x)
        y[size_t(r) * cols + c] = bf16(x[size_t(r) * cols + c] + expand(bias[c]));
}
__global__ void k_copy_cols_b(const uint16_t *src, uint32_t rows, uint32_t cols, uint32_t col_off,
                              uint32_t total_cols, uint16_t *dst) {
    (void)rows;
    uint32_t r = blockIdx.x;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x)
        dst[size_t(r) * total_cols + col_off + c] = src[size_t(r) * cols + c];
}
__global__ void k_copy_cols_f(const float *src, uint32_t rows, uint32_t cols, uint32_t col_off,
                              uint32_t total_cols, float *dst) {
    (void)rows;
    uint32_t r = blockIdx.x;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x)
        dst[size_t(r) * total_cols + col_off + c] = src[size_t(r) * cols + c];
}
__global__ void k_dequant_engram(const uint8_t *payload, uint16_t *out, const DecodeState *decode,
                                 unsigned layer, const uint64_t *guard, uint32_t *err) {
    uint32_t r = blockIdx.x;
    if (decode) {
        auto seen = __hip_atomic_load(guard,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM);
        if (!valid_signal(seen,1)) {
            if (!threadIdx.x) hm::reject(err);
            for (unsigned i = threadIdx.x; i < 2048; i += blockDim.x) out[r*2048+i] = 0;
            return;
        }
        payload = decode->engram[layer];
    }
    for (int col = 0; col < 8; ++col) {
        const uint8_t *p = payload + (size_t(r) * 8 + col) * HM_ENGRAM_ROW_SLOT_BYTES;
        uint16_t *dst = out + size_t(r) * 2048 + col * 256;
        for (uint32_t d = threadIdx.x; d < 256; d += blockDim.x)
            dst[d] = bf16(fp8(p[d]) * e8m0(p[256 + d / 32]));
    }
}
__global__ void k_engram_gate(const uint16_t *x, const uint16_t *kv, const uint16_t *qw,
                              const uint16_t *kw, const uint8_t *mask, uint16_t *out) {
    __shared__ float sh[8];
    uint32_t r = blockIdx.x / 4, h = blockIdx.x % 4;
    const uint16_t *xr = x + size_t(r) * kHcDim + size_t(h) * kHidden;
    const uint16_t *key = kv + size_t(r) * 25600 + size_t(h) * kHidden;
    const uint16_t *val = kv + size_t(r) * 25600 + size_t(4) * kHidden;
    const uint16_t *qp = qw + size_t(h) * kHidden;
    const uint16_t *kp = kw + size_t(h) * kHidden;
    float sh2 = 0, sk2 = 0, dot = 0;
    for (uint32_t d = threadIdx.x; d < kHidden; d += blockDim.x) {
        float xv = expand(xr[d]), kvv = expand(key[d]);
        float w = expand(qp[d]) * expand(kp[d]);
        sh2 += xv * xv;
        sk2 += kvv * kvv;
        dot += xv * w * kvv;
    }
    sh2 = block_sum(sh2, sh);
    sk2 = block_sum(sk2, sh);
    dot = block_sum(dot, sh);
    float rstd = rsqrtf(sh2 / float(kHidden) + 1e-20f) * rsqrtf(sk2 / float(kHidden) + 1e-20f);
    dot *= rstd * rsqrtf(float(kHidden));
    float g = 1.f / (1.f + expf(-copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot)));
    if (!mask[r]) g = 0.f;
    uint16_t *o = out + size_t(r) * kHcDim + size_t(h) * kHidden;
    for (uint32_t d = threadIdx.x; d < kHidden; d += blockDim.x)
        o[d] = bf16(expand(xr[d]) + g * expand(val[d]));
}
__global__ void k_compress_step(const float *kv, const float *gate, uint32_t rows,
                                uint32_t start_pos, float *state_kv, float *state_gate,
                                float *kv_pairs, float *gate_pairs, const DecodeState *decode,
                                unsigned compressor) {
    uint32_t d = threadIdx.x;
    if (decode) {
        start_pos = decode->p0;
        state_kv = decode->state + compressor*4*kKVDim;
        state_gate = state_kv + 2*kKVDim;
        if (rows == 1 && !(start_pos & 1)) {
            kv_pairs[d] = kv_pairs[kKVDim+d] = 0.f;
            gate_pairs[d] = gate_pairs[kKVDim+d] = 0.f;
        }
    }
    // Only block zero reads an incoming half pair. It also commits the
    // final state so no other block can overwrite that half before it is read.
    unsigned g = blockIdx.x, end = pair_end(start_pos,g);
    if (end < rows) {
        unsigned to = 2*g*kKVDim+d, from = end*kKVDim+d;
        kv_pairs[to] = end ? kv[from-kKVDim] : state_kv[d];
        gate_pairs[to] = end ? gate[from-kKVDim] : state_gate[d];
        kv_pairs[to+kKVDim] = kv[from];
        gate_pairs[to+kKVDim] = gate[from];
    }
    if (g == 0) {
        for (unsigned r = rows > 1 ? rows-2 : 0; r < rows; ++r) {
            unsigned slot = ((start_pos+r)&1u)*kKVDim+d;
            state_kv[slot] = kv[r*kKVDim+d];
            state_gate[slot] = gate[r*kKVDim+d];
        }
    }
}
__global__ void k_pack_q_index(const uint16_t *q, uint8_t *out) {
    uint32_t r = blockIdx.x, head = blockIdx.y*8+threadIdx.x/32, lane = threadIdx.x%32;
    const uint16_t *src = q + (size_t(r) * 32 + head) * 128;
    uint8_t *dst = out + (size_t(r) * 32 + head) * 68;
    for (int g = 0; g < 4; ++g) {
        float x = expand(src[g * 32 + lane]);
        float peak = fabsf(x);
        for (int o = 16; o; o >>= 1) peak = fmaxf(peak, __shfl_xor(peak, o, 32));
        uint8_t sc = ceil_scale(fmaxf(peak, 6.f * 0x1p-126f) / 6.f);
        float s = e8m0(sc);
        uint8_t code = encode4(x / s);
        uint8_t other = uint8_t(__shfl_xor(unsigned(code), 1, 32));
        if (!(lane & 1u)) dst[g * 16 + lane / 2] = uint8_t(code | (other << 4));
        if (lane == 0) dst[64 + g] = sc;
    }
    (void)lane;
}
__global__ void k_table_fill(uint32_t *dst, const uint32_t *src, uint32_t stride, unsigned used) {
    uint32_t r = blockIdx.x;
    uint32_t *d = dst + size_t(r) * stride;
    for (uint32_t c = threadIdx.x; c < used; c += blockDim.x) d[c] = src[c];
}
__global__ void k_fill_index_lengths(const uint32_t *pos, uint32_t cr, uint32_t rows,
                                     uint32_t *lengths) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) lengths[i] = cr ? (pos[i] + 1u) / cr : 0u;
}
__global__ void k_fill_identity_topk(const uint32_t *pos, uint32_t cr, uint32_t *topk_pos,
                                     uint32_t *cand_ids) {
    uint32_t r = blockIdx.x;
    uint32_t len = cr ? (pos[r] + 1u) / cr : 0u;
    if (len > uint32_t(kIndexTopK)) len = uint32_t(kIndexTopK);
    uint32_t *dst = topk_pos + size_t(r) * kIndexTopK;
    for (uint32_t c = threadIdx.x; c < uint32_t(kIndexTopK); c += blockDim.x)
        dst[c] = c < len ? c : UINT32_MAX;
    if (cand_ids) {
        uint32_t blocks = (len + 7u) / 8u;
        uint32_t *cd = cand_ids + size_t(r) * kCandidateBlocks;
        for (uint32_t c = threadIdx.x; c < uint32_t(kCandidateBlocks); c += blockDim.x)
            cd[c] = c < blocks ? c : UINT32_MAX;
    }
}
__device__ void group_bounds(unsigned p0, unsigned cr, unsigned j, unsigned *last, unsigned *start) {
    if (cr == 1u) {
        last[j] = p0 + j;
        start[j] = p0 + j;
    } else {
        uint32_t p = ((p0 & 1u) ? p0 : p0 + 1u) + 2u * j;
        last[j] = p;
        start[j] = p - 1u;
    }
}
__global__ void k_fill_group_bounds(uint32_t p0, uint32_t cr, uint32_t gcount, uint32_t *last,
                                    uint32_t *start) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < gcount) group_bounds(p0,cr,j,last,start);
}

__global__ void k_decode_groups(const DecodeState *d, unsigned cr, unsigned count, unsigned scratch,
                                unsigned *last, unsigned *start, unsigned *tables) {
    unsigned t = threadIdx.x;
    bool empty = cr == 2 && d->rows == 1 && !(d->p0 & 1);
    if (t < count) group_bounds(empty ? 0 : d->p0,cr,t,last,start);
    if (t < count*kDecodePages) tables[t] = empty ? scratch : d->table[t%kDecodePages];
}

__global__ void k_shared_kv_indices(int32_t *out, const uint32_t *positions, uint32_t width,
                                    uint32_t w_start, uint32_t win_span, uint32_t cr,
                                    const uint32_t *picks, const int32_t *unpacked, unsigned *err) {
    unsigned r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    int index = shared_kv_index(positions[r],c,w_start,win_span,cr,
                                picks ? picks+r*kIndexTopK : nullptr,unpacked);
    if (index == kInvalidScale) hm::reject(err);
    out[size_t(r)*width+c] = index < 0 ? -1 : index;
}
__global__ void k_signal_seq(uint64_t *flag, uint64_t seq) {
    __threadfence_system();
    __hip_atomic_store(flag,seq,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
}
__global__ void k_wait_flag(const uint64_t *flag, uint64_t seq, uint32_t *err) {
    uint64_t seen;
    while ((seen = __hip_atomic_load(flag,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM)) < seq)
        __builtin_amdgcn_s_sleep(1);
    if (!valid_signal(seen,seq)) hm::reject(err);
}
__global__ void k_cp_transfer(const CpBuffers *slot, const uint64_t *guard, const uint4 *src,
                              uint4 *dst, unsigned words, uint32_t *err) {
    auto seen = __hip_atomic_load(guard,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM);
    unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (!valid_signal(seen,1)) {
        if (!i) hm::reject(err);
        if (dst && i < words) dst[i] = {};
        return;
    }
    if (i < words) {
        if (src) static_cast<uint4 *>(slot->tx)[i] = src[i];
        else dst[i] = static_cast<const uint4 *>(slot->result)[i];
    }
}
__global__ void k_store_u32(uint32_t *dst, uint32_t value) { *dst = value; }
__global__ void k_gather_rows(const uint16_t *src, uint32_t cols, const uint32_t *rows,
                              uint16_t *dst) {
    uint32_t r = blockIdx.x;
    const uint16_t *s = src + size_t(rows[r]) * cols;
    uint16_t *d = dst + size_t(r) * cols;
    if (((uintptr_t(s) | uintptr_t(d)) & 15u) == 0u) {
        const Bf8 *sv = reinterpret_cast<const Bf8 *>(s);
        Bf8 *dv = reinterpret_cast<Bf8 *>(d);
        for (uint32_t j = threadIdx.x; j < cols / 8; j += blockDim.x) dv[j] = sv[j];
    } else {
        for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) d[c] = s[c];
    }
}
__global__ void k_scatter_add_rows_f32(const uint16_t *src, uint32_t cols, const uint32_t *rows,
                                       float *dst) {
    uint32_t r = blockIdx.x;
    const uint16_t *s = src + size_t(r) * cols;
    float *d = dst + size_t(rows ? rows[r] : r) * cols;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) d[c] += expand(s[c]);
}
__global__ void k_window_temp(uint8_t *temp, const uint8_t *ring, const uint8_t *cur,
                              uint32_t w_start, uint32_t p0, uint8_t *save) {
    uint32_t t = blockIdx.x, pos = w_start + t;
    const uint32_t *src;
    if (pos < p0) src = reinterpret_cast<const uint32_t *>(ring + size_t(pos % kWindow) * kWindowBytes);
    else src = reinterpret_cast<const uint32_t *>(cur + size_t(pos - p0) * kWindowBytes);
    uint32_t *dst = reinterpret_cast<uint32_t *>(temp + size_t(t) * kWindowBytes);
    if (threadIdx.x < kWindowBytes / 4) dst[threadIdx.x] = src[threadIdx.x];
    if (save && pos >= p0) {
        auto *saved = reinterpret_cast<uint32_t *>(save + size_t(pos-p0)*kWindowBytes);
        auto *old = reinterpret_cast<const uint32_t *>(pos-p0 < kWindow ?
            ring + size_t(pos%kWindow)*kWindowBytes : cur + size_t(pos-p0-kWindow)*kWindowBytes);
        saved[threadIdx.x] = pos < kWindow ? 0 : old[threadIdx.x];
    }
}
__global__ void k_window_update(uint8_t *ring, const uint8_t *cur, uint32_t p0) {
    uint32_t r = blockIdx.x, pos = p0 + r;
    const uint32_t *src = reinterpret_cast<const uint32_t *>(cur + size_t(r) * kWindowBytes);
    uint32_t *dst = reinterpret_cast<uint32_t *>(ring + size_t(pos % kWindow) * kWindowBytes);
    if (threadIdx.x < kWindowBytes / 4) dst[threadIdx.x] = src[threadIdx.x];
}
/* Restores only the ring slots written by speculative rows past valid_rows,
 * across all 40 layers in one launch. journal layout: [kLayers][kSpecBatchRows][528]. */
__global__ void k_window_restore_span(uint8_t *ring, const uint8_t *snap, uint32_t p0,
                                      uint32_t row_start, uint32_t rows, uint32_t packed_start) {
    uint32_t layer = blockIdx.y, j = blockIdx.x;
    if (j >= rows) return;
    uint32_t slot = (p0 + row_start + j) % uint32_t(kWindow);
    const uint32_t *s = reinterpret_cast<const uint32_t *>(
        snap + (size_t(layer)*kSpecBatchRows + packed_start+row_start+j)*kWindowBytes);
    uint32_t *d = reinterpret_cast<uint32_t *>(
        ring + (size_t(layer) * kWindow + slot) * kWindowBytes);
    if (threadIdx.x < kWindowBytes / 4) d[threadIdx.x] = s[threadIdx.x];
}
__global__ void k_spec_comp_save(float *save_kv, float *save_gate, const float *kv,
                                 const float *gate, uint32_t row0, uint32_t rows) {
    uint32_t r = blockIdx.x, d = threadIdx.x;
    if (r >= rows || d >= uint32_t(kKVDim)) return;
    save_kv[(size_t(row0) + r) * kKVDim + d] = kv[size_t(r) * kKVDim + d];
    save_gate[(size_t(row0) + r) * kKVDim + d] = gate[size_t(r) * kKVDim + d];
}
__global__ void k_unpack_fp8(const uint8_t *src, uint16_t *dst, uint32_t rows) {
    (void)rows;
    uint32_t r = blockIdx.x;
    const uint8_t *s = src + size_t(r) * 528;
    uint16_t *d = dst + size_t(r) * 512;
    for (uint32_t i = threadIdx.x; i < 512; i += blockDim.x)
        d[i] = bf16(fp8(s[i]) * e8m0(s[512 + i / 32]));
}
/* 256-thread blocks: lane t unpacks outputs 2t and 2t+1, sharing the scale
 * byte (one UE8M0 scale per 32 FP8 values, one E4M3 scale per 16 FP4). */
__device__ __forceinline__ void unpack_window_row(const uint8_t *s, uint16_t *d, uint32_t t, unsigned *err) {
    uint16_t two;
    __builtin_memcpy(&two, s + 2u * t, sizeof(two));
    float sc = e8m0(s[512u + t / 16u]);
    float x = fp8(two & 0xffu)*sc, y = fp8(two >> 8)*sc;
    if (!isfinite(x) || !isfinite(y)) hm::reject(err);
    d[2u * t] = bf16(x);
    d[2u * t + 1u] = bf16(y);
}
__device__ __forceinline__ void unpack_latent_row(const uint8_t *lat, uint16_t *d, uint32_t t, unsigned *err) {
    uint8_t byte = lat[t];
    unsigned code = lat[256u + t / 8u];
    if (!valid_latent_scale(code)) {
        if (err && !(t%8)) hm::reject(err);
        d[2*t] = d[2*t+1] = 0x7fc0;
        return;
    }
    float sc = fp8(code);
    d[2u * t] = bf16(fp4(byte & 15u) * sc);
    d[2u * t + 1u] = bf16(fp4(byte >> 4) * sc);
}
__device__ __forceinline__ void zero_kv_row(uint16_t *kv, int32_t *idx) {
    uint32_t t = threadIdx.x;
    kv[2u * t] = 0;
    kv[2u * t + 1u] = 0;
    if (t == 0) *idx = -1;
}
__device__ __forceinline__ void gather_latent(const uint8_t *pages, const uint32_t *table,
        unsigned page_count, unsigned source, unsigned pos, uint16_t *d, int32_t *idx, unsigned row,
        unsigned *err, bool deferred) {
    uint32_t ratio = source == HM_SOURCE_20 ? 1u : 2u;
    uint32_t rows_per_page = kWindow / ratio;
    uint32_t group = uint32_t(pos);
    uint32_t logical = group / rows_per_page;
    uint32_t page = logical < kPageTableStride ? table[logical] : UINT32_MAX;
    if (page >= page_count) {
        zero_kv_row(d, idx);
        return;
    }
    size_t base = size_t(page) * HM_KV_PAGE_BYTES;
    uint32_t rp = 64 * source + group % rows_per_page;
    const uint8_t *lat = pages + base + size_t(rp) * HM_LATENT_BYTES;
    unpack_latent_row(lat,d,threadIdx.x,deferred ? nullptr : err);
    // Dense banks may contain unused latent rows. Mark their signed map
    // entries here and reject only when a causal query selects the row.
    if (threadIdx.x < 32) {
        bool malformed = deferred && __any(!valid_latent_scale(lat[256+threadIdx.x]));
        if (!threadIdx.x) *idx = malformed ? kInvalidScale : int32_t(row);
    }
}

template<bool Keys, bool Groups = false, bool Windows = false>
__device__ __forceinline__ const AttentionBatch::Entry &find_run(const AttentionBatch &batch,
                                                                 unsigned id) {
    unsigned lo = 0, hi = batch.size;
    while (lo+1 < hi) {
        unsigned mid = (lo+hi)/2;
        const auto &run = batch.entries[mid];
        if ((Windows ? run.window_offset : Groups ? run.first_group : Keys ? run.offset : run.row) <= id) lo = mid;
        else hi = mid;
    }
    return batch.entries[lo];
}

// A pair ends at every odd absolute position. Only the first row of a
// run may need the incoming half pair. Its threads also own the state update,
// so a later block cannot race the read. Match hm_compress's BF16 rounding,
// two channels per lane, wave sum, then eight wave partials in order.
__global__ void k_compress_multi(const AttentionBatch *batch, const float *kv, const float *gate,
        float *state, unsigned compressor, const uint16_t *norm, uint16_t *latent,
        unsigned *last, unsigned *start, unsigned *err) {
    const unsigned r = blockIdx.x, t = threadIdx.x;
    const auto &a = find_run<false>(*batch,r);
    unsigned j = r-a.row, pos = a.pos+j, group = a.first_group+j/2;
    auto *s = state+(a.slot*3+compressor)*4*kKVDim;
    float v[2]{}, ss = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        unsigned d = t+256*i, k = r*kKVDim+d;
        if (pos & 1) {
            float x0 = j ? kv[k-kKVDim] : s[d], x1 = kv[k];
            float g0 = j ? gate[k-kKVDim] : s[2*kKVDim+d], g1 = gate[k];
            if (!isfinite(g0) || !isfinite(g1)) hm::reject(err);
            v[i] = expand(bf16(hm::pool(x0,x1,g0,g1)));
            ss += v[i]*v[i];
            if (a.prefix && pos+1 == a.prefix_end) {
                auto *out = reinterpret_cast<float *>(a.prefix+kSpecSnapWinBytes)+compressor*4*kKVDim;
                out[d] = x0;
                out[kKVDim+d] = x1;
                out[2*kKVDim+d] = g0;
                out[3*kKVDim+d] = g1;
            }
        }
        if (!j) {
            for (unsigned u = a.count > 1 ? a.count-2 : 0; u < a.count; ++u) {
                unsigned dst = ((a.pos+u)&1)*kKVDim+d, src = (a.row+u)*kKVDim+d;
                s[dst] = kv[src];
                s[2*kKVDim+dst] = gate[src];
            }
        }
    }
    if (!(pos&1)) return;
    if (!t) {
        last[group] = pos;
        start[group] = pos-1;
    }
    __shared__ float sums[8];
    ss = hm::sum_wave(ss);
    if (!(t%32)) sums[t/32] = ss;
    __syncthreads();
    float total = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) total += sums[i];
    if (!isfinite(total) || !isfinite(total/512+1e-20f)) return hm::reject(err);
    float inv = rsqrtf(total/512+1e-20f);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        unsigned d = t+256*i;
        hm::store(latent,HM_BF16,group*kKVDim+d,v[i]*inv*expand(norm[d]),err);
    }
}

template<bool Groups>
__global__ void k_multi_tables(const AttentionBatch *batch, const unsigned *tables, unsigned first,
        unsigned stride, unsigned *out, uint16_t *pool, unsigned cap, const uint16_t *latent) {
    unsigned id = first+blockIdx.x;
    const auto &a = find_run<false,Groups>(*batch,id);
    auto *table = tables+a.slot*kPageTableStride;
    unsigned used = (a.pos+a.count+kWindow-1)/kWindow;
    for (unsigned j = threadIdx.x; j < stride; j += blockDim.x)
        out[blockIdx.x*stride+j] = j < used ? table[j] : UINT32_MAX;
    // Only L20 (ratio one) supplies the DFly2 global side cache.
    if (pool && threadIdx.x < kKVDim/8) {
        unsigned pos = a.pos+id-a.first_group;
        auto *dst = dfly_global_row(pool,cap,table[pos/kWindow],pos);
        if (dst) reinterpret_cast<Bf8 *>(dst)[threadIdx.x] =
            reinterpret_cast<const Bf8 *>(latent+id*kKVDim)[threadIdx.x];
    }
}

__global__ void k_multi_picks(const AttentionBatch *batch, unsigned stage, const unsigned *topk,
                              int32_t *saved, int32_t *previous) {
    unsigned r = blockIdx.x;
    const auto &a = find_run<false>(*batch,r);
    bool end = r+1 == a.row+a.count, capture = a.prefix && a.pos+r+1-a.row == a.prefix_end;
    if (!saved && !end && !capture) return;
    for (unsigned j = threadIdx.x; j < kIndexTopK; j += blockDim.x) {
        int pick = int(topk[r*kIndexTopK+j]);
        if (saved) saved[r*kIndexTopK+j] = pick;
        else if (end) previous[(a.slot*3+stage)*kIndexTopK+j] = pick;
        if (capture) {
            auto *dst = reinterpret_cast<int32_t *>(a.prefix+kPrefixDraftOffset+kHidden*2);
            dst[stage*kIndexTopK+j] = pick;
        }
    }
}

// Unpack the union before any ring slot can be overwritten. Keep indices
// local until the query pass so a missing page stays masked at every offset.
__global__ void k_multi_kv(const AttentionBatch *desc, const uint8_t *ring, const uint8_t *packed,
        const uint8_t *pages, const unsigned *tables, unsigned page_count, unsigned source,
        unsigned layer, uint16_t *kv, int32_t *idx, uint8_t *journal, unsigned cr,
        const unsigned *topk, bool reuse, unsigned *err) {
    const auto &batch = *desc;
    unsigned key = blockIdx.x, t = threadIdx.x;
    const auto &a = reuse ? find_run<true,false,true>(batch,key) : find_run<true>(batch,key);
    unsigned local = key-(reuse ? a.window_offset : a.offset);
    key = a.offset+local;
    auto *d = kv+key*kHeadDim;
    if (local >= a.span) {
        if (reuse) return;
        unsigned group = local-a.span;
        if (a.selected) {
            unsigned q = group/kIndexTopK;
            group = topk[a.row*kIndexTopK+group];
            if (group >= (a.pos+q+1)/cr) {
                zero_kv_row(d,idx+key);
                return;
            }
        }
        gather_latent(pages,tables+a.slot*kPageTableStride,page_count,source,group,d,idx+key,local,err,a.dense);
        return;
    }
    unsigned pos = a.start+local;
    auto *src = pos < a.pos
        ? ring+((a.slot*kLayers+layer)*kWindow+pos%kWindow)*kWindowBytes
        : packed+(a.row+pos-a.pos)*kWindowBytes;
    unpack_window_row(src,d,t,err);
    if (!t) idx[key] = local;
    if (a.save && pos >= a.pos && t < kWindowBytes/4) {
        const unsigned r = a.row+pos-a.pos;
        auto *dst = journal + (layer*kSpecBatchRows+r)*kWindowBytes;
        const auto *old = pos-a.pos < kWindow ?
            ring+((a.slot*kLayers+layer)*kWindow+pos%kWindow)*kWindowBytes :
            packed+(r-kWindow)*kWindowBytes;
        reinterpret_cast<unsigned *>(dst)[t] = pos < kWindow ? 0 :
            reinterpret_cast<const unsigned *>(old)[t];
    }
    if (a.prefix && pos < a.prefix_end && pos+kWindow >= a.prefix_end && t < kWindowBytes/4) {
        auto *dst = a.prefix+(layer*kWindow+pos%kWindow)*kWindowBytes;
        reinterpret_cast<unsigned *>(dst)[t] = reinterpret_cast<const unsigned *>(src)[t];
    }
}

__global__ void k_multi_window(const AttentionBatch *desc, uint8_t *ring, const uint8_t *packed,
        unsigned layer, unsigned cr, const int32_t *idx, int32_t *out, const unsigned *topk, unsigned *err) {
    const auto &batch = *desc;
    unsigned r = blockIdx.x, t = threadIdx.x;
    const auto &a = find_run<false>(batch,r);
    unsigned pos = a.pos+r-a.row;
    if (t < kWindowBytes/4 && pos+kWindow >= a.pos+a.count) {
        auto *dst = reinterpret_cast<unsigned *>(ring+
            ((a.slot*kLayers+layer)*kWindow+pos%kWindow)*kWindowBytes);
        dst[t] = reinterpret_cast<const unsigned *>(packed+r*kWindowBytes)[t];
    }
    const unsigned span = a.span + (a.selected ? (r-a.row)*kIndexTopK : 0);
    for (unsigned c = t; c < batch.width; c += blockDim.x) {
        int local = shared_kv_index(pos,c,a.start,span,cr,a.dense ? topk+r*kIndexTopK : nullptr,idx+a.offset);
        if (local == kInvalidScale) hm::reject(err);
        out[r*batch.width+c] = local < 0 ? -1 : int(a.offset)+local;
    }
}

#if HM_TIER1_EAGER_FUSIONS
/* F4c: Fused multi-sequence decode KV unpack + ring update + shared indices when
 * every sequence has count == 1 and (cr == 0 || reuse), proving zero ring/idx hazards. */
__global__ void k_multi_kv_window_m1(const AttentionBatch *desc, uint8_t *ring,
        const uint8_t *packed, const uint8_t *pages, const unsigned *tables, unsigned page_count,
        unsigned source, unsigned layer, uint16_t *kv, int32_t *idx, int32_t *out, unsigned cr,
        const unsigned *topk, bool reuse, unsigned kv_blocks, unsigned *err) {
    const auto &batch = *desc;
    const unsigned t = threadIdx.x;
    if (blockIdx.x < kv_blocks) {
        unsigned key = blockIdx.x;
        const auto &a = reuse ? find_run<true, false, true>(batch, key) : find_run<true>(batch, key);
        unsigned local = key - (reuse ? a.window_offset : a.offset);
        key = a.offset + local;
        auto *d = kv + key * kHeadDim;
        if (local >= a.span) {
            if (reuse) return;
            unsigned group = local - a.span;
            if (a.selected) {
                group = topk[a.row * kIndexTopK + group];
                if (group >= (a.pos + 1u) / cr) {
                    zero_kv_row(d, idx + key);
                    return;
                }
            }
            gather_latent(pages, tables + a.slot * kPageTableStride, page_count, source, group, d,
                          idx + key, local, err, a.dense);
            return;
        }
        unsigned pos = a.start + local;
        const uint8_t *src = pos < a.pos
            ? ring + ((a.slot * kLayers + layer) * kWindow + pos % kWindow) * kWindowBytes
            : packed + a.row * kWindowBytes;
        unpack_window_row(src, d, t, err);
        if (!t) idx[key] = int32_t(local);
        return;
    }
    const unsigned r = blockIdx.x - kv_blocks;
    const auto &a = find_run<false>(batch, r);
    const unsigned pos = a.pos;
    if (t < kWindowBytes / 4) {
        auto *dst = reinterpret_cast<unsigned *>(
            ring + ((a.slot * kLayers + layer) * kWindow + pos % kWindow) * kWindowBytes);
        dst[t] = reinterpret_cast<const unsigned *>(packed + r * kWindowBytes)[t];
    }
    for (unsigned c = t; c < batch.width; c += blockDim.x) {
        int local = shared_kv_index(pos, c, a.start, a.span, cr,
                                    a.dense ? topk + r * kIndexTopK : nullptr, idx + a.offset);
        if (local == kInvalidScale) hm::reject(err);
        out[r * batch.width + c] = local < 0 ? -1 : int(a.offset) + local;
    }
}

/* F4a: Single-launch decode KV prep for M=1 (cnt == 1, no prefix capture).
 * For cnt == 1, p0 % 128 is strictly disjoint from (w_start .. p0-1) % 128. */
__global__ void k_decode_kv_prep_m1(uint8_t *ring, const uint8_t *cur_packed, uint32_t w_start,
                                    uint32_t p0, const uint8_t *pages, const uint32_t *table,
                                    uint32_t page_count, uint32_t source, const int32_t *topk,
                                    uint32_t topk_n, uint16_t *kv, int32_t *idx, unsigned *err) {
    const uint32_t win_count = p0 - w_start + 1u;
    const uint32_t row = blockIdx.x;
    const uint32_t t = threadIdx.x;
    uint16_t *d = kv + size_t(row) * kHeadDim;
    if (row < win_count) {
        const uint32_t pos = w_start + row;
        const uint8_t *s = pos < p0 ? ring + size_t(pos % kWindow) * kWindowBytes : cur_packed;
        unpack_window_row(s, d, t, err);
        if (t == 0) idx[row] = int32_t(row);
        if (pos == p0 && t < kWindowBytes / 4) {
            auto *rdst = reinterpret_cast<uint32_t *>(ring + size_t(p0 % kWindow) * kWindowBytes);
            rdst[t] = reinterpret_cast<const uint32_t *>(cur_packed)[t];
        }
        return;
    }
    const uint32_t j = row - win_count;
    if (j >= topk_n) {
        zero_kv_row(d, idx + row);
        return;
    }
    const int32_t pos = topk ? topk[j] : int32_t(j);
    if (pos < 0) {
        zero_kv_row(d, idx + row);
        return;
    }
    gather_latent(pages, table, page_count, source, uint32_t(pos), d, idx + row, row, err, !topk);
}

/* F4b Launch 1: Direct unpack from ring/cur_packed + optional spec journal save + latent gather. */
__global__ void k_attn_kv_build_direct(const uint8_t *ring, const uint8_t *cur_packed,
                                       uint32_t w_start, uint32_t p0, uint32_t win_count,
                                       uint8_t *save, const uint8_t *pages, const uint32_t *table,
                                       uint32_t page_count, uint32_t source, uint32_t n_run,
                                       uint16_t *kv, int32_t *idx, unsigned *err) {
    const uint32_t row = blockIdx.x;
    const uint32_t t = threadIdx.x;
    uint16_t *d = kv + size_t(row) * kHeadDim;
    if (row < win_count) {
        const uint32_t pos = w_start + row;
        const uint8_t *s = pos < p0 ? ring + size_t(pos % kWindow) * kWindowBytes
                                    : cur_packed + size_t(pos - p0) * kWindowBytes;
        unpack_window_row(s, d, t, err);
        if (t == 0) idx[row] = int32_t(row);
        if (save && pos >= p0 && t < kWindowBytes / 4) {
            auto *saved = reinterpret_cast<uint32_t *>(save + size_t(pos - p0) * kWindowBytes);
            const auto *old = reinterpret_cast<const uint32_t *>(
                pos - p0 < kWindow ? ring + size_t(pos % kWindow) * kWindowBytes
                                   : cur_packed + size_t(pos - p0 - kWindow) * kWindowBytes);
            saved[t] = pos < kWindow ? 0u : old[t];
        }
        return;
    }
    const uint32_t j = row - win_count;
    if (j >= n_run) {
        zero_kv_row(d, idx + row);
        return;
    }
    gather_latent(pages, table, page_count, source, j, d, idx + row, row, err, true);
}

/* F4b Launch 2: Ring update + shared KV index table (data-independent). */
__global__ void k_ring_update_and_shared_indices(uint8_t *ring, const uint8_t *cur_packed,
        uint32_t p0, uint32_t tail, uint32_t skip, int32_t *out, const uint32_t *positions,
        uint32_t width, uint32_t idx_blocks_per_row, uint32_t w_start, uint32_t win_span,
        uint32_t cr, const uint32_t *picks, const int32_t *unpacked, unsigned *err) {
    const uint32_t t = threadIdx.x;
    if (blockIdx.x < tail) {
        const uint32_t r = skip + blockIdx.x;
        const uint32_t pos = p0 + r;
        if (t < kWindowBytes / 4) {
            auto *dst = reinterpret_cast<uint32_t *>(ring + size_t(pos % kWindow) * kWindowBytes);
            dst[t] = reinterpret_cast<const uint32_t *>(cur_packed + size_t(r) * kWindowBytes)[t];
        }
        return;
    }
    const uint32_t idx_blk = blockIdx.x - tail;
    const uint32_t r = idx_blk / idx_blocks_per_row;
    const uint32_t c = (idx_blk % idx_blocks_per_row) * 256u + t;
    if (c >= width) return;
    const int index = shared_kv_index(positions[r], c, w_start, win_span, cr,
                                      picks ? picks + size_t(r) * kIndexTopK : nullptr, unpacked);
    if (index == kInvalidScale) hm::reject(err);
    out[size_t(r) * width + c] = index < 0 ? -1 : index;
}
#endif

template<bool Decode = false>
__global__ void k_attn_kv_build(const uint8_t *win, uint32_t win_count, const uint8_t *pages,
                                const uint32_t *table, uint32_t page_count, uint32_t source,
                                const int32_t *topk, uint32_t topk_n, uint16_t *kv, int32_t *idx,
                                const DecodeState *desc, unsigned layer, unsigned cr, bool reuse, unsigned *err) {
    uint32_t row = blockIdx.x;
    if constexpr (Decode) {
        win_count = desc->span;
        topk_n = desc->groups(cr);
        if (row >= win_count+(reuse ? 0 : topk_n)) return;
        table = desc->table;
    }
    uint16_t *d = kv + size_t(row) * 512;
    if (row < win_count) {
        const uint8_t *s;
        if constexpr (Decode) {
            unsigned pos = desc->start+row;
            s = pos < desc->p0 ? desc->ring + (layer*kWindow+pos%kWindow)*kWindowBytes
                               : win + (pos-desc->p0)*kWindowBytes;
        } else s = win + size_t(row)*kWindowBytes;
        unpack_window_row(s,d,threadIdx.x,err);
        if (threadIdx.x == 0) idx[row] = int32_t(row);
        return;
    }
    uint32_t j = row - win_count;
    if (j >= topk_n) {
        zero_kv_row(d, idx + row);
        return;
    }
    int32_t pos = topk ? topk[j] : int32_t(j);
    if (pos < 0) {
        zero_kv_row(d, idx + row);
        return;
    }
    gather_latent(pages,table,page_count,source,pos,d,idx+row,row,err,!Decode && !topk);
}
/* Consecutive queries share one unpacked window span, followed by private top-k rows. */
// Every old window read has completed before this launch overwrites the ring.
__global__ void k_decode_update(const DecodeState *d, unsigned layer, unsigned cr, unsigned width,
                                const uint8_t *packed, const int32_t *index, int32_t *out,
                                int stage, int32_t *saved, uint8_t *journal) {
    unsigned r = blockIdx.x, t = threadIdx.x, pos = d->p0+r;
    if (t < kWindowBytes/4) {
        auto *dst = d->ring+(layer*kWindow+pos%kWindow)*kWindowBytes;
        if (journal && d->rows > 1) {
            auto *save = journal+(layer*kSpecBatchRows+r)*kWindowBytes;
            reinterpret_cast<unsigned *>(save)[t] = pos < kWindow ? 0 :
                reinterpret_cast<const unsigned *>(dst)[t];
        }
        reinterpret_cast<uint32_t *>(dst)[t] = reinterpret_cast<const uint32_t *>(packed+r*kWindowBytes)[t];
    }
    for (unsigned i = t; i < width; i += blockDim.x)
        out[r*width+i] = shared_kv_index(pos,i,d->start,d->span,cr,nullptr,index);
    if (stage >= 0) {
        auto *picks = d->rows == 1 ? d->picks+stage*kIndexTopK
                                  : saved+(stage*kSpecCompMaxRows+r)*kIndexTopK;
        for (unsigned i = t; i < kIndexTopK; i += blockDim.x) picks[i] = i <= pos ? int(i) : -1;
    }
}

__global__ void k_attn_kv_build_batch(const uint8_t *win, LongKvBatch batch,
                                      const uint8_t *pages, const uint32_t *table,
                                      uint32_t page_count, uint32_t source,
                                      const int32_t *topk, uint16_t *kv, int32_t *idx, bool reuse, unsigned *err) {
    uint32_t bi = blockIdx.y, t = blockIdx.x + (reuse ? batch.max_picks : 0);
    auto row = batch.row(bi);
    int32_t *indices = idx + bi * batch.stride;
    if (t >= batch.max_picks) {
        uint32_t slot = (t - batch.max_picks) * batch.rows + bi;
        if (slot >= batch.span) return;
        unpack_window_row(win + slot * kWindowBytes, kv + slot * kHeadDim, threadIdx.x,err);
        if (t == batch.max_picks) {
            uint32_t col = threadIdx.x;
            if (col < row.windows) indices[col] = int32_t(row.window + col);
            else if (col + batch.max_picks < batch.stride) indices[col + batch.max_picks] = -1;
        }
        return;
    }
    uint32_t slot = row.selected + t;
    uint16_t *d = kv + slot * kHeadDim;
    int32_t *out_idx = indices + row.windows + t;
    if (t >= row.picks) {
        zero_kv_row(d, out_idx);
        return;
    }
    int32_t group = topk[size_t(bi) * kIndexTopK + t];
    if (group < 0) {
        zero_kv_row(d, out_idx);
        return;
    }
    uint32_t ratio = source == HM_SOURCE_20 ? 1u : 2u;
    uint32_t rows_per_page = kWindow / ratio;
    uint32_t logical = uint32_t(group) / rows_per_page;
    uint32_t page = logical < uint32_t(kPageTableStride) ? table[logical] : UINT32_MAX;
    if (page >= page_count) {
        zero_kv_row(d, out_idx);
        return;
    }
    size_t base = size_t(page) * HM_KV_PAGE_BYTES;
    uint32_t rp = 64 * source + uint32_t(group) % rows_per_page;
    const uint8_t *lat = pages + base + size_t(rp) * HM_LATENT_BYTES;
    unpack_latent_row(lat,d,threadIdx.x,err);
    if (threadIdx.x == 0) *out_idx = int32_t(slot);
}
__global__ void k_moe_route(const float *logits, const float *bias, const float *bias_vl,
                            const uint8_t *mask, uint32_t rows, uint32_t experts, uint32_t topk,
                            uint32_t *ids, float *weights, bool round_bf16) {
    /* 1 wave32 per row, 4 waves/block: holds up to 512 experts in registers (16/lane). */
    uint32_t lane = threadIdx.x & 31u;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t r = blockIdx.x * 4u + warp;
    if (r >= rows) return;
    __shared__ float raw[4][512];
    const float *bptr = (mask && mask[r] && bias_vl) ? bias_vl : bias;
    float score[16];
#pragma unroll
    for (uint32_t i = 0; i < 16; ++i) {
        uint32_t e = lane + i * 32u;
        score[i] = -INFINITY;
        if (e < experts) {
            float v = sqrtf(softplus_dev(logits[size_t(r) * experts + e]));
            raw[warp][e] = v;
            score[i] = v + bptr[e];
        }
    }
    __builtin_amdgcn_wave_barrier();
    float total = 0.f;
    float mine = 0.f;
    for (uint32_t slot = 0; slot < topk; ++slot) {
        float best = -INFINITY;
        uint32_t best_id = UINT32_MAX;
#pragma unroll
        for (uint32_t i = 0; i < 16; ++i) {
            if (score[i] > best) {
                best = score[i];
                best_id = lane + i * 32u;
            }
        }
        float high = best;
#pragma unroll
        for (int o = 16; o; o >>= 1) high = fmaxf(high, __shfl_xor(high, o, 32));
        uint32_t chosen = (best == high) ? best_id : UINT32_MAX;
#pragma unroll
        for (int o = 16; o; o >>= 1) chosen = min(chosen, __shfl_xor(chosen, o, 32));
        float val = chosen < experts ? raw[warp][chosen] : 0.f;
        total += val;
        if (lane == slot) {
            ids[size_t(r) * topk + slot] = chosen;
            mine = val;
        }
#pragma unroll
        for (uint32_t i = 0; i < 16; ++i)
            if (lane + i * 32u == chosen) score[i] = -INFINITY;
    }
    if (lane < topk) {
        float w = (topk > 1) ? (mine / (total + 1e-20f)) : mine;
        float route = w * 1.5f;
        weights[size_t(r) * topk + lane] = round_bf16 ? expand(bf16(route)) : route;
    }
}
__global__ void k_moe_count(const uint32_t *ids, uint32_t *counts, uint32_t size,
                            uint32_t experts, uint32_t *err) {
    uint32_t i = blockIdx.x * 128u + threadIdx.x;
    if (i >= size) return;
    uint32_t e = ids[i];
    if (e < experts) atomicAdd(counts + e, 1u);
    else if (err) atomicOr(err, 1u);
}
__global__ void k_moe_scan(uint32_t *counts, uint32_t *offsets, uint32_t experts) {
    uint32_t lane = threadIdx.x, start = lane * 16u, end = min(start + 16u, experts);
    uint32_t sum = 0;
    for (uint32_t e = start; e < end; ++e) sum += counts[e];
    uint32_t incl = sum;
    for (uint32_t delta = 1; delta < 32; delta <<= 1) {
        uint32_t prev = __shfl_up(incl, delta, 32);
        if (lane >= delta) incl += prev;
    }
    uint32_t pos = incl - sum;
    for (uint32_t e = start; e < end; ++e) {
        offsets[e] = pos;
        pos += counts[e];
        counts[e] = 0;
    }
    if (lane == 31u) offsets[experts] = incl;
}
__global__ void k_moe_scatter(const uint32_t *ids, uint32_t *counts, const uint32_t *offsets,
                              uint32_t *jobs, uint32_t size, uint32_t experts) {
    uint32_t i = blockIdx.x * 128u + threadIdx.x;
    if (i >= size) return;
    uint32_t e = ids[i];
    if (e < experts) jobs[offsets[e] + atomicAdd(counts + e, 1u)] = i;
}
__global__ void k_logits_argmax(const float *logits, uint32_t n_local, uint32_t col_off,
                                uint32_t *tokens, float *vals, const uint32_t *ids,
                                const uint32_t *error) {
    __shared__ float sv[8];
    __shared__ uint32_t st[8];
    uint32_t r = blockIdx.x;
    float bv = -INFINITY;
    uint32_t bt = UINT32_MAX;
    for (uint32_t c = threadIdx.x; c < n_local; c += blockDim.x) {
        float v = logits[size_t(r) * n_local + c];
        uint32_t t = col_off + (ids ? ids[size_t(r)*n_local+c] : c);
        if (v > bv || (v == bv && t < bt)) {
            bv = v;
            bt = t;
        }
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o; o >>= 1) {
        float ov = __shfl_xor(bv, o, 32);
        uint32_t ot = __shfl_xor(bt, o, 32);
        if (ov > bv || (ov == bv && ot < bt)) {
            bv = ov;
            bt = ot;
        }
    }
    if (lane == 0) {
        sv[warp] = bv;
        st[warp] = bt;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        bv = threadIdx.x < 8 ? sv[threadIdx.x] : -INFINITY;
        bt = threadIdx.x < 8 ? st[threadIdx.x] : UINT32_MAX;
        for (int o = 16; o; o >>= 1) {
            float ov = __shfl_xor(bv, o, 32);
            uint32_t ot = __shfl_xor(bt, o, 32);
            if (ov > bv || (ov == bv && ot < bt)) {
                bv = ov;
                bt = ot;
            }
        }
        if (threadIdx.x == 0) {
            tokens[r] = !r && *error ? kPickError : bt;
            vals[r] = bv;
        }
    }
}
__global__ void k_logits_gumbel(const float *logits, uint32_t n_local, uint32_t col_off,
                                float inv_temp, uint64_t seed, uint64_t step, uint32_t rank,
                                uint32_t *tokens, float *scores, const uint32_t *error) {
    __shared__ float sv[8];
    __shared__ uint32_t st[8];
    uint32_t r = blockIdx.x;
    float bs = -INFINITY;
    uint32_t bt = UINT32_MAX;
    for (uint32_t c = threadIdx.x; c < n_local; c += blockDim.x) {
        uint32_t t = col_off + c;
        uint64_t h = splitmix(seed ^ (step * 0x9e3779b97f4a7c15ULL) ^
                              (uint64_t(rank) << 48) ^ (uint64_t(r) << 32) ^ uint64_t(t));
        float g = gumbel_noise(h);
        float s = logits[size_t(r) * n_local + c] * inv_temp + g;
        if (s > bs || (s == bs && t < bt)) {
            bs = s;
            bt = t;
        }
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o; o >>= 1) {
        float os = __shfl_xor(bs, o, 32);
        uint32_t ot = __shfl_xor(bt, o, 32);
        if (os > bs || (os == bs && ot < bt)) {
            bs = os;
            bt = ot;
        }
    }
    if (lane == 0) {
        sv[warp] = bs;
        st[warp] = bt;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        bs = threadIdx.x < 8 ? sv[threadIdx.x] : -INFINITY;
        bt = threadIdx.x < 8 ? st[threadIdx.x] : UINT32_MAX;
        for (int o = 16; o; o >>= 1) {
            float os = __shfl_xor(bs, o, 32);
            uint32_t ot = __shfl_xor(bt, o, 32);
            if (os > bs || (os == bs && ot < bt)) {
                bs = os;
                bt = ot;
            }
        }
        if (threadIdx.x == 0) {
            tokens[r] = !r && *error ? kPickError : bt;
            scores[r] = bs;
        }
    }
}
__global__ void k_logits_softmax_stats(const float *logits, const ops::SoftmaxStatsParams *params,
                                       uint32_t n_local, float *out_max, float *out_sum,
                                       float *save_dst, uint32_t save_stride, uint32_t *error) {
    __shared__ float sh[8];
    __shared__ uint32_t sh_bad[8];
    const uint32_t b = blockIdx.x;
    const ops::SoftmaxStatsParams p = params[b];
    const float *row = logits + size_t(p.src_row) * n_local;
    float *dst = (save_dst && p.save_row != UINT32_MAX)
                     ? (save_dst + size_t(p.save_row) * save_stride)
                     : nullptr;
    float m = -INFINITY;
    bool bad = false;
    for (uint32_t c = threadIdx.x; c < n_local; c += blockDim.x) {
        float x = row[c];
        if (dst) dst[c] = x;
        float v = x * p.inv_t;
        if (isnan(v) || (isinf(v) && v > 0.f)) bad = true;
        if (v > m) m = v;
    }
    if (block_any(bad, sh_bad)) {
        if (threadIdx.x == 0) {
            if (error) hm::reject(error);
            out_max[b] = real(0x7fc00000u);
            out_sum[b] = 0.f;
        }
        return;
    }
    m = block_max(m, sh);
    float sum = 0.f;
    if (isfinite(m)) {
        for (uint32_t c = threadIdx.x; c < n_local; c += blockDim.x) {
            sum += expf(row[c] * p.inv_t - m);
        }
        sum = block_sum(sum, sh);
    }
    if (threadIdx.x == 0) {
        out_max[b] = (!b && error && *error) ? real(0x7fc00000u) : m;
        out_sum[b] = sum;
    }
}
__global__ void k_logits_verify_stats(const float *logits, const ops::SoftmaxStatsParams *params,
                                      uint32_t n_local, uint32_t col_off, float *out_max,
                                      float *out_sum, float *out_draft_logit, uint32_t *error) {
    __shared__ float sh[8];
    __shared__ uint32_t sh_bad[8];
    const uint32_t b = blockIdx.x;
    const ops::SoftmaxStatsParams p = params[b];
    const float *row = logits + size_t(p.src_row) * n_local;
    float m = -INFINITY;
    bool bad = false;
    for (uint32_t c = threadIdx.x; c < n_local; c += blockDim.x) {
        float v = row[c] * p.inv_t;
        if (isnan(v) || (isinf(v) && v > 0.f)) bad = true;
        if (v > m) m = v;
    }
    if (block_any(bad, sh_bad)) {
        if (threadIdx.x == 0) {
            if (error) hm::reject(error);
            out_max[b] = real(0x7fc00000u);
            out_sum[b] = 0.f;
            out_draft_logit[b] = -INFINITY;
        }
        return;
    }
    m = block_max(m, sh);
    float sum = 0.f;
    if (isfinite(m)) {
        for (uint32_t c = threadIdx.x; c < n_local; c += blockDim.x) {
            sum += expf(row[c] * p.inv_t - m);
        }
        sum = block_sum(sum, sh);
    }
    if (threadIdx.x == 0) {
        out_max[b] = (!b && error && *error) ? real(0x7fc00000u) : m;
        out_sum[b] = sum;
        float dl = -INFINITY;
        if (p.draft_tok >= col_off && p.draft_tok - col_off < n_local) {
            dl = row[p.draft_tok - col_off];
        }
        out_draft_logit[b] = dl;
    }
}
__global__ void k_logits_sample_shard(const float *logits, const ops::SampleShardParams *params,
                                      uint32_t n_local, uint32_t col_off, uint32_t *out_tokens,
                                      float *out_logits, const uint32_t *error) {
    __shared__ float warp_sums[8];
    __shared__ uint32_t sh_last[8];
    __shared__ uint32_t sh_hit[8];
    const uint32_t b = blockIdx.x;
    const ops::SampleShardParams p = params[b];
    const float *row = logits + size_t(p.src_row) * n_local;
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    float running_sum = 0.f;
    uint32_t last_pos = UINT32_MAX;
    for (uint32_t base = 0; base < n_local; base += 256u) {
        const uint32_t c = base + t;
        const float w = (c < n_local) ? expf(row[c] * p.inv_t - p.local_max) : 0.f;
        float scan = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            float prev = __shfl_up(scan, o, 32);
            if (int(lane) >= o) scan += prev;
        }
        const uint32_t pos_mask = uint32_t(__ballot(c < n_local && w > 0.f));
        if (lane == 31u) warp_sums[warp] = scan;
        if (lane == 0u) {
            sh_last[warp] = pos_mask
                                ? (base + warp * 32u + (31u - uint32_t(__builtin_clz(pos_mask))))
                                : UINT32_MAX;
        }
        __syncthreads();
        float warp_off = running_sum;
        float tile_total = 0.f;
#pragma unroll
        for (uint32_t k = 0; k < 8u; ++k) {
            float ws = warp_sums[k];
            if (k < warp) warp_off += ws;
            tile_total += ws;
            uint32_t lp = sh_last[k];
            if (lp != UINT32_MAX) last_pos = lp;
        }
        const float inc = warp_off + scan;
        if (running_sum + tile_total > p.local_target) {
            const uint32_t hit_mask =
                uint32_t(__ballot(c < n_local && w > 0.f && inc > p.local_target));
            if (lane == 0u) {
                sh_hit[warp] =
                    hit_mask ? (warp * 32u + uint32_t(__builtin_ctz(hit_mask))) : 256u;
            }
            __syncthreads();
            uint32_t best = 256u;
#pragma unroll
            for (uint32_t k = 0; k < 8u; ++k) {
                uint32_t h = sh_hit[k];
                if (best == 256u && h < 256u) best = h;
            }
            if (best < 256u) {
                if (t == 0u) {
                    uint32_t idx = base + best;
                    out_tokens[b] = (!b && error && *error) ? kPickError : (col_off + idx);
                    if (out_logits) out_logits[b] = row[idx];
                }
                return;
            }
        }
        running_sum += tile_total;
        __syncthreads();
    }
    if (t == 0u) {
        uint32_t idx = (last_pos < n_local) ? last_pos : 0u;
        out_tokens[b] = (!b && error && *error) ? kPickError : (col_off + idx);
        if (out_logits) out_logits[b] = row[idx];
    }
}
__global__ void k_logits_residual_sum(const float *p_logits, const float *q_logits,
                                      const ops::ResidualRowParams *params, uint32_t n_local,
                                      uint32_t q_stride, float *out_sums, const uint32_t *error) {
    __shared__ float sh[8];
    const uint32_t b = blockIdx.x;
    const ops::ResidualRowParams p = params[b];
    const float *prow = p_logits + size_t(p.p_row) * n_local;
    const float *qrow = q_logits + size_t(p.q_row) * q_stride;
    float sum = 0.f;
    for (uint32_t c = threadIdx.x; c < n_local; c += blockDim.x) {
        float pc = expf(prow[c] * p.inv_t_p - p.max_p) * p.inv_z_p;
        float qc = expf(qrow[c] * p.inv_t_q - p.max_q) * p.inv_z_q;
        sum += fmaxf(pc - qc, 0.f);
    }
    sum = block_sum(sum, sh);
    if (threadIdx.x == 0u) {
        out_sums[b] = (!b && error && *error) ? real(0x7fc00000u) : sum;
    }
}
__global__ void k_logits_sample_residual(const float *p_logits, const float *q_logits,
                                         const ops::ResidualRowParams *params, uint32_t n_local,
                                         uint32_t q_stride, uint32_t col_off, uint32_t *out_tokens,
                                         const uint32_t *error) {
    __shared__ float warp_sums[8];
    __shared__ uint32_t sh_last[8];
    __shared__ uint32_t sh_hit[8];
    const uint32_t b = blockIdx.x;
    const ops::ResidualRowParams p = params[b];
    const float *prow = p_logits + size_t(p.p_row) * n_local;
    const float *qrow = q_logits + size_t(p.q_row) * q_stride;
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    float running_sum = 0.f;
    uint32_t last_pos = UINT32_MAX;
    for (uint32_t base = 0; base < n_local; base += 256u) {
        const uint32_t c = base + t;
        float w = 0.f;
        if (c < n_local) {
            float pc = expf(prow[c] * p.inv_t_p - p.max_p) * p.inv_z_p;
            float qc = expf(qrow[c] * p.inv_t_q - p.max_q) * p.inv_z_q;
            w = fmaxf(pc - qc, 0.f);
        }
        float scan = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            float prev = __shfl_up(scan, o, 32);
            if (int(lane) >= o) scan += prev;
        }
        const uint32_t pos_mask = uint32_t(__ballot(c < n_local && w > 0.f));
        if (lane == 31u) warp_sums[warp] = scan;
        if (lane == 0u) {
            sh_last[warp] = pos_mask
                                ? (base + warp * 32u + (31u - uint32_t(__builtin_clz(pos_mask))))
                                : UINT32_MAX;
        }
        __syncthreads();
        float warp_off = running_sum;
        float tile_total = 0.f;
#pragma unroll
        for (uint32_t k = 0; k < 8u; ++k) {
            float ws = warp_sums[k];
            if (k < warp) warp_off += ws;
            tile_total += ws;
            uint32_t lp = sh_last[k];
            if (lp != UINT32_MAX) last_pos = lp;
        }
        const float inc = warp_off + scan;
        if (running_sum + tile_total > p.local_target) {
            const uint32_t hit_mask =
                uint32_t(__ballot(c < n_local && w > 0.f && inc > p.local_target));
            if (lane == 0u) {
                sh_hit[warp] =
                    hit_mask ? (warp * 32u + uint32_t(__builtin_ctz(hit_mask))) : 256u;
            }
            __syncthreads();
            uint32_t best = 256u;
#pragma unroll
            for (uint32_t k = 0; k < 8u; ++k) {
                uint32_t h = sh_hit[k];
                if (best == 256u && h < 256u) best = h;
            }
            if (best < 256u) {
                if (t == 0u) {
                    uint32_t idx = base + best;
                    out_tokens[b] = (!b && error && *error) ? kPickError : (col_off + idx);
                }
                return;
            }
        }
        running_sum += tile_total;
        __syncthreads();
    }
    if (t == 0u) {
        uint32_t idx = (last_pos < n_local) ? last_pos : 0u;
        out_tokens[b] = (!b && error && *error) ? kPickError : (col_off + idx);
    }
}
__global__ void k_draft_metadata(DsparkBatch batch, unsigned *tokens, unsigned *positions) {
    auto s = batch.slots[blockIdx.x];
    unsigned i = threadIdx.x;
    if (i >= s.count) return;
    tokens[s.base+i] = i ? kNoiseToken : s.anchor;
    positions[s.base+i] = s.pos+i;
}

__global__ void k_draft_context(DsparkBatch batch, const uint16_t *rings, unsigned stage,
                                const uint16_t *values, uint16_t *keys, int32_t *indices) {
    auto s = batch.slots[blockIdx.y];
    unsigned c = blockIdx.x, t = threadIdx.x, key = s.key(c);
    unsigned row = blockIdx.y*batch.width+c;
    if (t < s.count) indices[(s.base+t)*batch.width+c] = key == UINT32_MAX ? -1 : int(row);
    if (key == UINT32_MAX) return;
    auto *src = key < kWindow
        ? rings+((s.slot*kMtpStages+stage)*kWindow+key)*kKVDim
        : values+(s.base+key-kWindow)*kKVDim;
    for (unsigned d = t; d < kKVDim; d += blockDim.x) keys[row*kKVDim+d] = src[d];
}

__global__ void k_head_add(const float *a, const float *b, uint32_t n_local,
                           const uint32_t *indices, float *out) {
    uint32_t r = blockIdx.x;
    for (uint32_t c = threadIdx.x; c < n_local; c += blockDim.x)
        out[size_t(r)*n_local+c] = a[size_t(indices[r])*n_local+c] + b[size_t(r)*n_local+c];
}
__global__ void k_slice_cols(const uint16_t *src, uint32_t src_cols, uint32_t col_off,
                             uint32_t cols, uint16_t *dst) {
    uint32_t r = blockIdx.x;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x)
        dst[size_t(r) * cols + c] = src[size_t(r) * src_cols + col_off + c];
}
__global__ void k_ring_scatter(uint16_t *ring, const uint16_t *values, const uint32_t *pos) {
    uint32_t r = blockIdx.x;
    uint32_t slot = pos[r] & 127u;
    uint16_t *dst = ring + size_t(slot) * kKVDim;
    const uint16_t *src = values + size_t(r) * kKVDim;
    for (uint32_t d = threadIdx.x; d < kKVDim; d += blockDim.x) dst[d] = src[d];
}
__global__ void k_add_f32(float *dst, const float *src, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}
__global__ void k_image_merge(uint16_t *emb, const uint8_t *kinds, const uint32_t *erows,
                              const uint16_t *start, const uint16_t *end, const uint16_t *nl,
                              const uint16_t *embeds) {
    uint32_t r = blockIdx.x, kind = kinds[r];
    if (kind == 0) return;
    const uint16_t *src = nullptr;
    if (kind == 1) src = start;
    else if (kind == 4) src = end;
    else if (kind == 3) src = nl;
    else if (kind == 2) src = embeds + size_t(erows[r]) * kHidden;
    if (!src) return;
    uint16_t *dst = emb + size_t(r) * kHidden;
    for (uint32_t d = threadIdx.x; d < kHidden; d += blockDim.x) dst[d] = src[d];
}
__device__ __constant__ float kVisionInv[16] = {
    1.f, 0.562341325f, 0.316227766f, 0.177827941f, 0.1f, 0.0562341325f, 0.0316227766f,
    0.0177827941f, 0.01f, 0.00562341325f, 0.00316227766f, 0.00177827941f, 0.001f,
    0.000562341325f, 0.000316227766f, 0.000177827941f};
__global__ void k_vision_rope(uint16_t *x, uint32_t n_h, uint32_t n_w, uint32_t heads,
                              uint32_t head_dim) {
    uint32_t tok = blockIdx.x, t = threadIdx.x;
    uint32_t pair = t % 32, h = t / 32;
    if (h >= heads) return;
    uint32_t ih = tok / n_w, iw = tok % n_w;
    float pos = float(pair < 16 ? ih : iw);
    float phase = pos * kVisionInv[pair % 16];
    float s, c;
    sincosf(phase, &s, &c);
    for (int part = 0; part < 2; ++part) {
        uint16_t *p = x + size_t(tok) * 3 * heads * head_dim +
                      size_t(part) * heads * head_dim + size_t(h) * head_dim;
        float a = expand(p[pair]), b = expand(p[pair + 32]);
        p[pair] = bf16(a * c - b * s);
        p[pair + 32] = bf16(b * c + a * s);
    }
    (void)n_h;
}
__global__ void k_vision_rope_range(uint16_t *x, uint32_t row_off, uint32_t n_w) {
    uint32_t tok = row_off + blockIdx.x, t = threadIdx.x;
    uint32_t pair = t % 32u, h = t / 32u;
    if (h >= 16u) return;
    uint32_t ih = tok / n_w, iw = tok % n_w;
    float pos = float(pair < 16u ? ih : iw);
    float phase = pos * kVisionInv[pair % 16u];
    float s, c;
    sincosf(phase, &s, &c);
    for (int part = 0; part < 2; ++part) {
        uint16_t *p = x + size_t(tok) * 3072u + size_t(part) * 1024u + size_t(h) * 64u;
        float a = expand(p[pair]), b = expand(p[pair + 32u]);
        p[pair] = bf16(a * c - b * s);
        p[pair + 32u] = bf16(b * c + a * s);
    }
}

using VisionEight = uint16_t __attribute__((ext_vector_type(8)));

// Workgroup release-acquire global fence for gfx11 WGP mode (two CUs share GL1
// and LDS, not L0): drain all stores to GL1 before s_barrier, then invalidate L0
// after s_barrier so no wave can read a stale pre-barrier L0 line.
__device__ __forceinline__ void vision_sync_wg_global() {
    __threadfence_block();
    hm::sync_lds();
    __threadfence_block();
}

// Exact bit-for-bit match to ops.hip:rms_body<true, false> for width == 1024, eps == 1e-6f.
// Must be invoked with all threads in the workgroup reaching the sync_lds() barriers.
__device__ __forceinline__ void vision_rms_pair_1024(const uint16_t *x, const uint16_t *w,
                                                     uint16_t *y, uint32_t row0, uint32_t rows,
                                                     uint32_t n_rows, float sums[2][4],
                                                     unsigned *err) {
    unsigned tid = threadIdx.x;
    unsigned grp = tid >> 7;     // 0 or 1 (2 rows in parallel across 256 threads)
    unsigned ltid = tid & 127u;  // 0..127 (4 waves of 32 lanes)
    unsigned i = ltid * 8u;
    for (unsigned r_loc = grp; r_loc < rows; r_loc += 2u) {
        uint32_t r = row0 + r_loc;
        bool live = r < n_rows;
        VisionEight v{};
        float ss = 0.f;
        if (live) {
            v = hm::load<VisionEight>(x + size_t(r) * 1024u + i);
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) {
                float f = expand(v[j]);
                ss = fmaf(f, f, ss);
            }
        }
        ss = hm::sum_wave(ss);
        if ((ltid & 31u) == 0u) sums[grp][ltid >> 5] = ss;
        hm::sync_lds();
        if (live) {
            float sum = (sums[grp][0] + sums[grp][2]) + (sums[grp][1] + sums[grp][3]);
            if (!isfinite(sum)) hm::reject(err);
            float inv = rsqrtf(sum / 1024.f + 1e-6f);
            VisionEight weights = hm::load<VisionEight>(w + i);
            bool invalid = false;
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) {
                v[j] = bf16(expand(v[j]) * inv * expand(weights[j]));
                invalid |= (v[j] & 0x7f80u) == 0x7f80u;
            }
            if (invalid) hm::reject(err);
            __builtin_memcpy(__builtin_assume_aligned(y + size_t(r) * 1024u + i, 16), &v, sizeof(v));
        }
        hm::sync_lds();
    }
}

enum class VisionGemmEp : unsigned { BiasCast = 0, ResAdd = 1, BiasGelu = 2 };

// Ascending K16 WMMA 64x128 tile (256 threads, double-buffered BK=32, 24 KiB LDS -> 10 w/SIMD)
// matching dense.hip:prefill_tile's exact K16 accumulation order, with fused V1b epilogues.
template <VisionGemmEp Ep>
__global__ __launch_bounds__(256)
void k_vision_gemm_64x128(const uint16_t *x, const uint16_t *w, const uint16_t *bias,
                          uint16_t *out, uint32_t m, uint32_t n, uint32_t k, unsigned *err) {
    using Halves = struct { VisionEight lo, hi; };
    __shared__ VisionEight panels[2][4][64u + 128u];
    auto tile = hm::swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, false);
    unsigned t = threadIdx.x, l = t % 16u, half = (t / 16u) % 2u, wave = t / 32u;
    unsigned row = tile.row * 64u, col = tile.col * 128u;
    unsigned ar = (wave / 2u) * 16u, bc = (wave % 2u) * 64u + l;
    unsigned strip = t % 4u, first = t / 4u;
    float __attribute__((ext_vector_type(8))) acc[4]{};

    VisionEight next_x{}, next_w0{}, next_w1{};
    auto fetch = [&](size_t z) {
        size_t off = z + size_t(strip) * 8u;
        unsigned r = row + first;
        next_x = (r < m) ? hm::load<VisionEight>(x + size_t(r) * k + off) : VisionEight{};
        unsigned c0 = col + first, c1 = col + 64u + first;
        next_w0 = (c0 < n) ? hm::load<VisionEight>(w + size_t(c0) * k + off) : VisionEight{};
        next_w1 = (c1 < n) ? hm::load<VisionEight>(w + size_t(c1) * k + off) : VisionEight{};
    };
    auto stage = [&](unsigned slot) {
        panels[slot][strip][hm::strip_row(first, strip)] = next_x;
        panels[slot][strip][64u + hm::strip_row(first, strip)] = next_w0;
        panels[slot][strip][64u + hm::strip_row(64u + first, strip)] = next_w1;
    };
    auto compute = [&](unsigned slot) {
#pragma unroll
        for (unsigned h = 0; h < 2u; ++h) {
            unsigned s = 2u * h;
            auto get = [&](unsigned r_idx) {
                Halves v{panels[slot][s][r_idx], panels[slot][s + 1u][r_idx ^ 2u]};
                return __builtin_bit_cast(hm::BfFragment, v);
            };
            hm::BfFragment a = get(hm::strip_row(ar + l, s));
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                hm::BfFragment b = get(64u + hm::strip_row(bc + 16u * j, s));
                acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[j]);
                if (j == 1u) asm volatile("" : "+v"(acc[j]) : : "memory");
            }
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) asm volatile("" : "+v"(acc[j]) : : "memory");
        }
    };

    fetch(0u);
    for (size_t z = 0; z < k; z += 32u) {
        unsigned slot = (z / 32u) & 1u;
        stage(slot);
        hm::sync_lds();
        if (z + 32u < k) fetch(z + 32u);
        compute(slot);
    }

    bool invalid = false;
#pragma unroll
    for (unsigned j = 0; j < 4u; ++j) {
        unsigned c = col + bc + 16u * j;
        if (c >= n) continue;
        float bv = 0.f;
        if constexpr (Ep == VisionGemmEp::BiasCast || Ep == VisionGemmEp::BiasGelu)
            bv = expand(bias[c]);
#pragma unroll
        for (unsigned d = 0; d < 8u; ++d) {
            unsigned r = row + ar + 2u * d + half;
            if (r >= m) continue;
            float v = acc[j][d];
            invalid |= !isfinite(v);
            size_t idx = size_t(r) * n + c;
            uint16_t res = 0u;
            if constexpr (Ep == VisionGemmEp::BiasCast) {
                res = bf16(v + bv);
            } else if constexpr (Ep == VisionGemmEp::ResAdd) {
                uint16_t b = bf16(v);
                res = bf16(expand(out[idx]) + expand(b));
            } else {
                float u = expand(bf16(v + bv));
                res = bf16(0.5f * u * (1.f + erff(u * 0.7071067811865476f)));
            }
            invalid |= (res & 0x7f80u) == 0x7f80u;
            out[idx] = res;
        }
    }
    if (invalid) hm::reject(err);
}

// Fused norm1 + wqkv + bias + 2D-RoPE (1 dispatch/block).
// Normalizes each row tile once into y (L1/L2 hot), precomputes the 32 RoPE
// sin/cos pairs once per token (16x fewer sincosf calls), then sweeps all
// 24 128-col tiles in exact K16 WMMA order with in-register 2D-RoPE epilogue.
template <unsigned Rows>
__global__ __launch_bounds__(256)
void k_vision_norm_wqkv_rope(const uint16_t *x, const uint16_t *norm1, uint16_t *y,
                             const uint16_t *wqkv_w, const uint16_t *wqkv_b, uint16_t *qkv,
                             uint32_t n_rows, uint32_t n_w, unsigned *err) {
    static_assert(Rows == 32u || Rows == 64u);
    using Halves = struct { VisionEight lo, hi; };
    __shared__ VisionEight panel[4][Rows + 128u];
    __shared__ float sc_sin[Rows][32];
    __shared__ float sc_cos[Rows][32];
    __shared__ float rms_sums[2][4];

    unsigned t = threadIdx.x, l = t % 16u, half = (t / 16u) % 2u, wave = t / 32u;
    unsigned row = blockIdx.x * Rows;

    // 1. Exact RMSNorm(x, norm1) -> y for this tile's rows.
    vision_rms_pair_1024(x, norm1, y, row, Rows, n_rows, rms_sums, err);

    // 2. Precompute the 32 RoPE phases once per token (shared by all 16 Q and 16 K heads).
    for (unsigned idx = t; idx < Rows * 32u; idx += 256u) {
        unsigned r_loc = idx >> 5, pair = idx & 31u;
        uint32_t tok = row + r_loc;
        if (tok < n_rows) {
            uint32_t ih = tok / n_w, iw = tok % n_w;
            float pos = float(pair < 16u ? ih : iw);
            float s, c;
            sincosf(pos * kVisionInv[pair & 15u], &s, &c);
            sc_sin[r_loc][pair] = s;
            sc_cos[r_loc][pair] = c;
        }
    }
    vision_sync_wg_global();

    unsigned strip = t % 4u, first = t / 4u;
    constexpr unsigned kGroups = (Rows == 64u) ? 4u : 2u;
    unsigned ar = (Rows == 64u) ? (wave / 2u) * 16u : (wave / 4u) * 16u;
    unsigned head_sub = (Rows == 64u) ? (wave % 2u) * 64u : ((wave % 4u) / 2u) * 64u;
    unsigned pair_sub = (Rows == 64u) ? 0u : ((wave % 4u) % 2u) * 16u;
    bool invalid = false;

    for (unsigned c_tile = 0; c_tile < 24u; ++c_tile) {
        unsigned col = c_tile * 128u;
        float __attribute__((ext_vector_type(8))) acc[kGroups]{};

        VisionEight next_x{}, next_w0{}, next_w1{};
        auto fetch = [&](size_t z) {
            size_t off = z + size_t(strip) * 8u;
            if (first < Rows) {
                unsigned r = row + first;
                next_x = (r < n_rows) ? hm::load<VisionEight>(y + size_t(r) * 1024u + off)
                                      : VisionEight{};
            }
            next_w0 = hm::load<VisionEight>(wqkv_w + size_t(col + first) * 1024u + off);
            next_w1 = hm::load<VisionEight>(wqkv_w + size_t(col + 64u + first) * 1024u + off);
        };
        auto stage = [&]() {
            if (first < Rows) panel[strip][hm::strip_row(first, strip)] = next_x;
            panel[strip][Rows + hm::strip_row(first, strip)] = next_w0;
            panel[strip][Rows + hm::strip_row(64u + first, strip)] = next_w1;
        };

        fetch(0u);
        for (size_t z = 0; z < 1024u; z += 32u) {
            if (z || c_tile) hm::sync_lds();
            stage();
            hm::sync_lds();
            if (z + 32u < 1024u) fetch(z + 32u);
#pragma unroll
            for (unsigned h = 0; h < 2u; ++h) {
                unsigned s = 2u * h;
                auto get = [&](unsigned r_idx) {
                    Halves v{panel[s][r_idx], panel[s + 1u][r_idx ^ 2u]};
                    return __builtin_bit_cast(hm::BfFragment, v);
                };
                hm::BfFragment a = get(hm::strip_row(ar + l, s));
                if constexpr (Rows == 64u) {
#pragma unroll
                    for (unsigned j = 0; j < 4u; ++j) {
                        hm::BfFragment b = get(Rows + hm::strip_row(head_sub + 16u * j + l, s));
                        acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[j]);
                        if (j == 1u) asm volatile("" : "+v"(acc[j]) : : "memory");
                    }
                } else {
                    hm::BfFragment b0 = get(Rows + hm::strip_row(head_sub + pair_sub + l, s));
                    hm::BfFragment b1 = get(Rows + hm::strip_row(head_sub + pair_sub + 32u + l, s));
                    acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b0, acc[0]);
                    acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b1, acc[1]);
                }
#pragma unroll
                for (unsigned j = 0; j < kGroups; ++j) asm volatile("" : "+v"(acc[j]) : : "memory");
            }
        }

        const bool is_qk = c_tile < 16u;
        if constexpr (Rows == 64u) {
            float b_lo[2] = {expand(wqkv_b[col + head_sub + l]),
                             expand(wqkv_b[col + head_sub + 16u + l])};
            float b_hi[2] = {expand(wqkv_b[col + head_sub + 32u + l]),
                             expand(wqkv_b[col + head_sub + 48u + l])};
#pragma unroll
            for (unsigned p = 0; p < 2u; ++p) {
                unsigned pair = p * 16u + l;
                unsigned c_lo = col + head_sub + pair;
                unsigned c_hi = c_lo + 32u;
#pragma unroll
                for (unsigned d = 0; d < 8u; ++d) {
                    unsigned r_loc = ar + 2u * d + half;
                    unsigned r = row + r_loc;
                    if (r >= n_rows) continue;
                    float va = acc[p][d], vb = acc[p + 2u][d];
                    invalid |= !isfinite(va) || !isfinite(vb);
                    uint16_t qa = bf16(va + b_lo[p]);
                    uint16_t qb = bf16(vb + b_hi[p]);
                    if (is_qk) {
                        float fa = expand(qa), fb = expand(qb);
                        float s = sc_sin[r_loc][pair], c = sc_cos[r_loc][pair];
                        qa = bf16(fa * c - fb * s);
                        qb = bf16(fb * c + fa * s);
                    }
                    invalid |= ((qa & 0x7f80u) == 0x7f80u) || ((qb & 0x7f80u) == 0x7f80u);
                    qkv[size_t(r) * 3072u + c_lo] = qa;
                    qkv[size_t(r) * 3072u + c_hi] = qb;
                }
            }
        } else {
            unsigned pair = pair_sub + l;
            unsigned c_lo = col + head_sub + pair;
            unsigned c_hi = c_lo + 32u;
            float b_lo = expand(wqkv_b[c_lo]);
            float b_hi = expand(wqkv_b[c_hi]);
#pragma unroll
            for (unsigned d = 0; d < 8u; ++d) {
                unsigned r_loc = ar + 2u * d + half;
                unsigned r = row + r_loc;
                if (r >= n_rows) continue;
                float va = acc[0][d], vb = acc[1][d];
                invalid |= !isfinite(va) || !isfinite(vb);
                uint16_t qa = bf16(va + b_lo);
                uint16_t qb = bf16(vb + b_hi);
                if (is_qk) {
                    float fa = expand(qa), fb = expand(qb);
                    float s = sc_sin[r_loc][pair], c = sc_cos[r_loc][pair];
                    qa = bf16(fa * c - fb * s);
                    qb = bf16(fb * c + fa * s);
                }
                invalid |= ((qa & 0x7f80u) == 0x7f80u) || ((qb & 0x7f80u) == 0x7f80u);
                qkv[size_t(r) * 3072u + c_lo] = qa;
                qkv[size_t(r) * 3072u + c_hi] = qb;
            }
        }
    }
    if (invalid) hm::reject(err);
}

// Fused wo + bias + residual_add + norm2 (1 dispatch/block).
// Sweeps the 2.0 MiB MALL-resident wo_w across 8 128-col tiles in exact K16
// WMMA order, writes x, fences L0->L1, and runs exact RMSNorm(x, norm2) -> y.
template <unsigned Rows>
__global__ __launch_bounds__(256)
void k_vision_wo_res_norm(const uint16_t *attn, const uint16_t *wo_w, const uint16_t *wo_b,
                          uint16_t *x, const uint16_t *norm2, uint16_t *y, uint32_t n_rows,
                          unsigned *err) {
    static_assert(Rows == 32u || Rows == 64u);
    using Halves = struct { VisionEight lo, hi; };
    __shared__ VisionEight panels[2][4][Rows + 128u];
    __shared__ float rms_sums[2][4];

    unsigned t = threadIdx.x, l = t % 16u, half = (t / 16u) % 2u, wave = t / 32u;
    unsigned row = blockIdx.x * Rows;
    unsigned strip = t % 4u, first = t / 4u;
    constexpr unsigned kGroups = (Rows == 64u) ? 4u : 2u;
    unsigned ar = (Rows == 64u) ? (wave / 2u) * 16u : (wave / 4u) * 16u;
    unsigned bc = (Rows == 64u) ? (wave % 2u) * 64u + l : (wave % 4u) * 32u + l;
    bool invalid = false;

    for (unsigned c_tile = 0; c_tile < 8u; ++c_tile) {
        unsigned col = c_tile * 128u;
        float __attribute__((ext_vector_type(8))) acc[kGroups]{};

        VisionEight next_x{}, next_w0{}, next_w1{};
        auto fetch = [&](size_t z) {
            size_t off = z + size_t(strip) * 8u;
            if (first < Rows) {
                unsigned r = row + first;
                next_x = (r < n_rows) ? hm::load<VisionEight>(attn + size_t(r) * 1024u + off)
                                      : VisionEight{};
            }
            next_w0 = hm::load<VisionEight>(wo_w + size_t(col + first) * 1024u + off);
            next_w1 = hm::load<VisionEight>(wo_w + size_t(col + 64u + first) * 1024u + off);
        };
        auto stage = [&](unsigned slot) {
            if (first < Rows) panels[slot][strip][hm::strip_row(first, strip)] = next_x;
            panels[slot][strip][Rows + hm::strip_row(first, strip)] = next_w0;
            panels[slot][strip][Rows + hm::strip_row(64u + first, strip)] = next_w1;
        };

        fetch(0u);
        for (size_t z = 0; z < 1024u; z += 32u) {
            unsigned slot = (z / 32u) & 1u;
            stage(slot);
            hm::sync_lds();
            if (z + 32u < 1024u) fetch(z + 32u);
#pragma unroll
            for (unsigned h = 0; h < 2u; ++h) {
                unsigned s = 2u * h;
                auto get = [&](unsigned r_idx) {
                    Halves v{panels[slot][s][r_idx], panels[slot][s + 1u][r_idx ^ 2u]};
                    return __builtin_bit_cast(hm::BfFragment, v);
                };
                hm::BfFragment a = get(hm::strip_row(ar + l, s));
#pragma unroll
                for (unsigned j = 0; j < kGroups; ++j) {
                    hm::BfFragment b = get(Rows + hm::strip_row(bc + 16u * j, s));
                    acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[j]);
                    if constexpr (kGroups == 4u)
                        if (j == 1u) asm volatile("" : "+v"(acc[j]) : : "memory");
                }
#pragma unroll
                for (unsigned j = 0; j < kGroups; ++j) asm volatile("" : "+v"(acc[j]) : : "memory");
            }
        }
        hm::sync_lds();

#pragma unroll
        for (unsigned j = 0; j < kGroups; ++j) {
            unsigned c = col + bc + 16u * j;
            float bv = expand(wo_b[c]);
#pragma unroll
            for (unsigned d = 0; d < 8u; ++d) {
                unsigned r = row + ar + 2u * d + half;
                if (r >= n_rows) continue;
                float v = acc[j][d];
                invalid |= !isfinite(v);
                size_t idx = size_t(r) * 1024u + c;
                uint16_t proj = bf16(v + bv);
                uint16_t xnew = bf16(expand(x[idx]) + expand(proj));
                invalid |= (xnew & 0x7f80u) == 0x7f80u;
                x[idx] = xnew;
            }
        }
    }
    if (invalid) hm::reject(err);

    vision_sync_wg_global();
    vision_rms_pair_1024(x, norm2, y, row, Rows, n_rows, rms_sums, err);
}

// Fused mlp_w1 + bf16_silu_mul (1 dispatch/block).
// Each 64x64 output tile computes matching 64 gate columns [c..c+63] and 64 up
// columns [2816+c..2816+c+63] in one pass over y (24 KiB LDS -> 10 w/SIMD),
// eliminating 18.2 GB of f32+b16 intermediate DRAM traffic across 32 blocks.
__global__ __launch_bounds__(256)
void k_vision_mlp_w1_silu(const uint16_t *y, const uint16_t *mlp_w1, uint16_t *mid,
                          uint32_t n_rows, unsigned *err) {
    using Halves = struct { VisionEight lo, hi; };
    __shared__ VisionEight panels[2][4][64u + 128u];
    auto tile = hm::swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, false);
    unsigned t = threadIdx.x, l = t % 16u, half = (t / 16u) % 2u, wave = t / 32u;
    unsigned row = tile.row * 64u, col = tile.col * 64u;
    unsigned ar = (wave / 2u) * 16u, sub = (wave % 2u) * 32u;
    unsigned strip = t % 4u, first = t / 4u;
    float __attribute__((ext_vector_type(8))) acc[4]{}; // [0,1] = gate, [2,3] = up

    VisionEight next_y{}, next_wg{}, next_wu{};
    auto fetch = [&](size_t z) {
        size_t off = z + size_t(strip) * 8u;
        unsigned r = row + first;
        next_y = (r < n_rows) ? hm::load<VisionEight>(y + size_t(r) * 1024u + off) : VisionEight{};
        next_wg = hm::load<VisionEight>(mlp_w1 + size_t(col + first) * 1024u + off);
        next_wu = hm::load<VisionEight>(mlp_w1 + size_t(2816u + col + first) * 1024u + off);
    };
    auto stage = [&](unsigned slot) {
        panels[slot][strip][hm::strip_row(first, strip)] = next_y;
        panels[slot][strip][64u + hm::strip_row(first, strip)] = next_wg;
        panels[slot][strip][64u + hm::strip_row(64u + first, strip)] = next_wu;
    };

    fetch(0u);
    for (size_t z = 0; z < 1024u; z += 32u) {
        unsigned slot = (z / 32u) & 1u;
        stage(slot);
        hm::sync_lds();
        if (z + 32u < 1024u) fetch(z + 32u);
#pragma unroll
        for (unsigned h = 0; h < 2u; ++h) {
            unsigned s = 2u * h;
            auto get = [&](unsigned r_idx) {
                Halves v{panels[slot][s][r_idx], panels[slot][s + 1u][r_idx ^ 2u]};
                return __builtin_bit_cast(hm::BfFragment, v);
            };
            hm::BfFragment a = get(hm::strip_row(ar + l, s));
            hm::BfFragment bg0 = get(64u + hm::strip_row(sub + l, s));
            hm::BfFragment bg1 = get(64u + hm::strip_row(sub + 16u + l, s));
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, bg0, acc[0]);
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, bg1, acc[1]);
            asm volatile("" : "+v"(acc[0]), "+v"(acc[1]) : : "memory");
            hm::BfFragment bu0 = get(64u + hm::strip_row(64u + sub + l, s));
            hm::BfFragment bu1 = get(64u + hm::strip_row(64u + sub + 16u + l, s));
            acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, bu0, acc[2]);
            acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, bu1, acc[3]);
            asm volatile("" : "+v"(acc[2]), "+v"(acc[3]) : : "memory");
        }
    }

    bool invalid = false;
#pragma unroll
    for (unsigned p = 0; p < 2u; ++p) {
        unsigned c = col + sub + 16u * p + l;
#pragma unroll
        for (unsigned d = 0; d < 8u; ++d) {
            unsigned r = row + ar + 2u * d + half;
            if (r >= n_rows) continue;
            float gv = acc[p][d], uv = acc[p + 2u][d];
            invalid |= !isfinite(gv) || !isfinite(uv);
            float g = expand(bf16(gv));
            float u = expand(bf16(uv));
            float s = expand(bf16(g / (1.f + expf(-g))));
            uint16_t res = bf16(s * u);
            invalid |= (res & 0x7f80u) == 0x7f80u;
            mid[size_t(r) * 2816u + c] = res;
        }
    }
    if (invalid) hm::reject(err);
}

// Fused final_norm + 3x3 aligner_grid (1 dispatch).
// Every patch (ih, iw) belongs to exactly one 3x3 aligner cell; normalizes
// each patch once in exact ops.hip:rms_body order and scatters directly to grid.
__global__ __launch_bounds__(128)
void k_vision_norm_grid(const uint16_t *x, const uint16_t *norm_w, uint16_t *grid,
                        uint32_t n_h, uint32_t n_w, unsigned *err) {
    __shared__ float sums[4];
    uint32_t nllm_w = (n_w + 2u) / 3u;
    uint32_t l = blockIdx.x;
    uint32_t oh = l / nllm_w, ow = l % nllm_w;
    uint16_t *dst = grid + size_t(l) * 9216u;
    unsigned tid = threadIdx.x; // 0..127
    unsigned c_base = tid * 8u;
    VisionEight weights = hm::load<VisionEight>(norm_w + c_base);

    for (uint32_t dy = 0; dy < 3u; ++dy) {
        for (uint32_t dx = 0; dx < 3u; ++dx) {
            uint32_t ih = oh * 3u + dy, iw = ow * 3u + dx;
            bool in_bounds = (ih < n_h) && (iw < n_w);
            VisionEight v{};
            float ss = 0.f;
            if (in_bounds) {
                v = hm::load<VisionEight>(x + size_t(ih * n_w + iw) * 1024u + c_base);
#pragma unroll
                for (unsigned j = 0; j < 8u; ++j) {
                    float f = expand(v[j]);
                    ss = fmaf(f, f, ss);
                }
            }
            ss = hm::sum_wave(ss);
            if ((tid & 31u) == 0u) sums[tid >> 5] = ss;
            hm::sync_lds();
            if (in_bounds) {
                float sum = (sums[0] + sums[2]) + (sums[1] + sums[3]);
                if (!isfinite(sum)) hm::reject(err);
                float inv = rsqrtf(sum / 1024.f + 1e-6f);
                bool invalid = false;
#pragma unroll
                for (unsigned j = 0; j < 8u; ++j) {
                    uint16_t b = bf16(expand(v[j]) * inv * expand(weights[j]));
                    invalid |= (b & 0x7f80u) == 0x7f80u;
                    dst[size_t(c_base + j) * 9u + dy * 3u + dx] = b;
                }
                if (invalid) hm::reject(err);
            } else {
#pragma unroll
                for (unsigned j = 0; j < 8u; ++j)
                    dst[size_t(c_base + j) * 9u + dy * 3u + dx] = 0u;
            }
            hm::sync_lds();
        }
    }
}
__global__ void k_vision_attn(const uint16_t *qkv, uint16_t *out, uint32_t n_tokens,
                              uint32_t heads, uint32_t head_dim) {
    /* 16 heads x 16 lanes; each lane owns 4 of the 64 head dims; 4 queries per
       block to reuse each key/value pair in registers. */
    uint32_t h = threadIdx.x / 16, lane = threadIdx.x % 16;
    if (h >= heads) return;
    uint32_t q0 = blockIdx.x * 4;
    float q[4][4], acc[4][4], m[4], l[4];
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        uint32_t qt = q0 + qi;
        if (qt < n_tokens) {
            const uint16_t *qp = qkv + size_t(qt) * 3 * heads * head_dim + h * head_dim +
                                 lane * 4;
            for (int d = 0; d < 4; ++d) q[qi][d] = expand(qp[d]);
        } else {
            for (int d = 0; d < 4; ++d) q[qi][d] = 0.f;
        }
        m[qi] = -INFINITY;
        l[qi] = 0.f;
        for (int d = 0; d < 4; ++d) acc[qi][d] = 0.f;
    }
    const float scale = 0.125f;
    for (uint32_t k = 0; k < n_tokens; ++k) {
        const uint16_t *kp = qkv + size_t(k) * 3 * heads * head_dim + heads * head_dim +
                             h * head_dim + lane * 4;
        const uint16_t *vp = kp + heads * head_dim;
        float kv[4], vv[4];
        for (int d = 0; d < 4; ++d) {
            kv[d] = expand(kp[d]);
            vv[d] = expand(vp[d]);
        }
#pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            if (q0 + qi >= n_tokens) continue;
            float dot = 0.f;
            for (int d = 0; d < 4; ++d) dot += q[qi][d] * kv[d];
            for (int o = 8; o; o >>= 1) dot += __shfl_xor(dot, o, 16);
            float sc = dot * scale;
            float nm = fmaxf(m[qi], sc);
            float alpha = expf(m[qi] - nm);
            float p = expf(sc - nm);
            l[qi] = l[qi] * alpha + p;
            for (int d = 0; d < 4; ++d) acc[qi][d] = acc[qi][d] * alpha + p * vv[d];
            m[qi] = nm;
        }
    }
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        uint32_t qt = q0 + qi;
        if (qt >= n_tokens) continue;
        uint16_t *op = out + size_t(qt) * heads * head_dim + h * head_dim + lane * 4;
        float inv = l[qi] > 0.f ? 1.f / l[qi] : 0.f;
        for (int d = 0; d < 4; ++d) op[d] = bf16(acc[qi][d] * inv);
    }
}
// One dword per lane. Rotate each row so columns occupy different LDS
// banks and both half waves can read identical WMMA fragments by broadcast.
__device__ inline unsigned vision_word(unsigned r, unsigned j) {
    return 32*r+((r+j)&31);
}
__device__ inline void vision_tile(unsigned *tile, const uint16_t *qkv, unsigned base,
                                   unsigned n, unsigned h) {
    unsigned lane = threadIdx.x%32;
#pragma unroll 1
    for (unsigned r = threadIdx.x/32; r < 32; r += 4) {
        unsigned j = vision_word(r,lane);
        unsigned i = (base+r)*1536+512+h*32+lane;
        auto *words = reinterpret_cast<const unsigned *>(qkv);
        tile[j] = base+r < n ? words[i] : 0;
        tile[1024+r*32+lane] = base+r < n ? words[i+512] : 0;
    }
}

__global__ void k_vision_attn_tiled_strict(const uint16_t *qkv, uint16_t *out, uint32_t n_tokens,
                              uint32_t heads, uint32_t head_dim, unsigned *err) {
    __shared__ unsigned tile[2][2048];
    unsigned h = blockIdx.y, lane = threadIdx.x%16;
    unsigned q0 = blockIdx.x*32+(threadIdx.x/16)*4;
    float q[4][4], acc[4][4], m[4], l[4];
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        uint32_t qt = q0 + qi;
        if (qt < n_tokens) {
            const uint16_t *qp = qkv + size_t(qt) * 3 * heads * head_dim + h * head_dim +
                                 lane * 4;
            for (int d = 0; d < 4; ++d) q[qi][d] = expand(qp[d]);
        } else {
            for (int d = 0; d < 4; ++d) q[qi][d] = 0.f;
        }
        m[qi] = -INFINITY;
        l[qi] = 0.f;
        for (int d = 0; d < 4; ++d) acc[qi][d] = 0.f;
    }
    const float scale = 0.125f;
    vision_tile(tile[0],qkv,0,n_tokens,h);
    hm::sync_lds();
    for (unsigned base = 0; base < n_tokens; base += 32) {
        unsigned slot = (base/32)%2;
        if (base+32 < n_tokens) vision_tile(tile[slot^1],qkv,base+32,n_tokens,h);
        for (unsigned k = 0; k < 32 && base+k < n_tokens; ++k) {
            float kv[4], vv[4];
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                unsigned j = vision_word(k,lane*2+d/2);
                kv[d] = expand(uint16_t(tile[slot][j] >> (16*(d%2))));
                vv[d] = expand(uint16_t(tile[slot][1024+32*k+lane*2+d/2] >> (16*(d%2))));
            }
#pragma unroll
            for (int qi = 0; qi < 4; ++qi) {
                if (q0 + qi >= n_tokens) continue;
                float dot = 0.f;
                for (int d = 0; d < 4; ++d) dot += q[qi][d] * kv[d];
                for (int o = 8; o; o >>= 1) dot += __shfl_xor(dot, o, 16);
                float sc = dot * scale;
                float nm = fmaxf(m[qi], sc);
                float alpha = expf(m[qi] - nm);
                float p = expf(sc - nm);
                l[qi] = l[qi] * alpha + p;
                for (int d = 0; d < 4; ++d) acc[qi][d] = acc[qi][d] * alpha + p * vv[d];
                m[qi] = nm;
            }
        }
        hm::sync_lds();
    }
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        uint32_t qt = q0 + qi;
        if (qt >= n_tokens) continue;
        uint16_t *op = out + size_t(qt) * heads * head_dim + h * head_dim + lane * 4;
        bool invalid = !isfinite(l[qi]) || !isfinite(m[qi]);
        float inv = l[qi] > 0.f ? 1.f / l[qi] : 0.f;
        for (int d = 0; d < 4; ++d) {
            float value = acc[qi][d]*inv;
            invalid |= !isfinite(value);
            op[d] = bf16(value);
        }
        if (invalid) atomicExch(err,unsigned(HM_INVALID_ARGUMENT));
    }
}

template <unsigned Threads>
__device__ __forceinline__ void vision_tile_linear(unsigned *tile, const uint16_t *qkv,
                                                   unsigned base, unsigned n, unsigned h) {
    constexpr unsigned waves = Threads / 32u;
    unsigned lane = threadIdx.x % 32u;
    auto *words = reinterpret_cast<const unsigned *>(qkv);
#pragma unroll 1
    for (unsigned r = threadIdx.x / 32u; r < 32u; r += waves) {
        unsigned j = r * 32u + lane;
        bool live = base + r < n;
        size_t i = size_t(base + r) * 1536u + 512u + size_t(h) * 32u + lane;
        tile[j] = live ? words[i] : 0u;
        tile[1024u + j] = live ? words[i + 512u] : 0u;
    }
}

// Exact native BF16 attention preserving per-key online softmax, 4-term lane
// dot order, and descending XOR(8,4,2,1) reduction via Gray-coded DPP.
// Packs 8 queries per 16-lane half-wave (Br=64 @ 128 thr, Br=128 @ 256 thr),
// issues 1 expf() per key across all 8 queries via v_permlane16_b32 (zero
// ds_bpermute_b32), and uses the uniform !rise fast path (exact under
// amdhsa_float_denorm_mode_32 == 3).
template <unsigned Threads>
__global__ __launch_bounds__(Threads)
void k_vision_attn_dpp_v2(const uint16_t *qkv, uint16_t *out, uint32_t n_tokens,
                          uint32_t head_off, uint32_t q_tile_off, unsigned *err) {
#if defined(HM_VISION_DPP_PAIRED) && HM_VISION_DPP_PAIRED
#ifdef __FAST_MATH__
#error "Paired vision attention requires strict FP32 arithmetic"
#endif
#pragma clang fp contract(off)
    // Qualification builds only. Keep the existing DPP opt-in and small grid.
    constexpr bool paired = Threads == 256u;
#else
    constexpr bool paired = false;
#endif
    constexpr unsigned kHalfWaves = Threads / 16u;
    constexpr unsigned kQPerHalf = 8u;
    constexpr unsigned kBr = kHalfWaves * kQPerHalf;
    alignas(8) __shared__ unsigned tile[2][2048];
    unsigned h = head_off + blockIdx.y;
    unsigned half_lane = threadIdx.x % 16u;
    unsigned lane = vision_order::group(half_lane);
    unsigned q0 = (q_tile_off + blockIdx.x) * kBr + (threadIdx.x / 16u) * kQPerHalf;
    float q[kQPerHalf][4], acc[kQPerHalf][4], m[kQPerHalf], l[kQPerHalf];
#pragma unroll
    for (unsigned qi = 0; qi < kQPerHalf; ++qi) {
        uint32_t qt = q0 + qi;
        if (qt < n_tokens) {
            const uint16_t *qp = qkv + size_t(qt) * 3072u + size_t(h) * 64u + lane * 4u;
            uint64_t qw;
            __builtin_memcpy(&qw, qp, sizeof(qw));
            q[qi][0] = expand(uint16_t(qw));
            q[qi][1] = expand(uint16_t(qw >> 16));
            q[qi][2] = expand(uint16_t(qw >> 32));
            q[qi][3] = expand(uint16_t(qw >> 48));
        } else {
#pragma unroll
            for (int d = 0; d < 4; ++d) q[qi][d] = 0.f;
        }
        m[qi] = -INFINITY;
        l[qi] = 0.f;
#pragma unroll
        for (int d = 0; d < 4; ++d) acc[qi][d] = 0.f;
    }
    vision_tile_linear<Threads>(tile[0], qkv, 0u, n_tokens, h);
    hm::sync_lds();
    unsigned qslot = half_lane & 7u;
    for (unsigned base = 0; base < n_tokens; base += 32u) {
        unsigned slot = (base / 32u) & 1u;
        if (base + 32u < n_tokens) vision_tile_linear<Threads>(tile[slot ^ 1u], qkv, base + 32u, n_tokens, h);
        unsigned limit = n_tokens - base < 32u ? n_tokens - base : 32u;
        for (unsigned k = 0; k < limit; ++k) {
            uint64_t kw, vw;
            __builtin_memcpy(&kw, tile[slot] + 32u * k + lane * 2u, sizeof(kw));
            __builtin_memcpy(&vw, tile[slot] + 1024u + 32u * k + lane * 2u, sizeof(vw));
            float kv[4] = {
                expand(uint16_t(kw)),
                expand(uint16_t(kw >> 16)),
                expand(uint16_t(kw >> 32)),
                expand(uint16_t(kw >> 48)),
            };
            float vv[4] = {
                expand(uint16_t(vw)),
                expand(uint16_t(vw >> 16)),
                expand(uint16_t(vw >> 32)),
                expand(uint16_t(vw >> 48)),
            };
            // Padded queries hold zero Q and never store; keep all 16 lanes active for DPP.
            float dots[kQPerHalf];
#pragma unroll
            for (unsigned qi = 0; qi < kQPerHalf; ++qi) {
                float dot = 0.f;
#pragma unroll
                for (int d = 0; d < 4; ++d) dot += q[qi][d] * kv[d];
                asm("v_add_f32_dpp %0, %1, %1 row_mirror" : "=v"(dot) : "v"(dot));
                asm("v_add_f32_dpp %0, %1, %1 row_half_mirror" : "=v"(dot) : "v"(dot));
                asm("v_add_f32_dpp %0, %1, %1 quad_perm:[3,2,1,0]" : "=v"(dot) : "v"(dot));
                asm("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2]" : "=v"(dot) : "v"(dot));
                dots[qi] = dot;
            }
            if constexpr (paired) {
                // After the DPP tree every lane has the same eight scores.
                // Pair i and i+8 within each half-wave. They track the same
                // peak for query i and evaluate alpha and p in one exp issue.
                float selected = dots[0];
#pragma unroll
                for (unsigned i = 1; i < kQPerHalf; ++i)
                    if (qslot == i) selected = dots[i];
                float score = selected * 0.125f;
                float peak = fmaxf(m[0], score);
                float arg = (half_lane < 8u ? m[0] : score) - peak;
                m[0] = peak;
                unsigned factors = bits(expf(arg));
                auto permute = [&](unsigned sel) {
                    return real(__builtin_amdgcn_permlane16(0u, factors, sel, sel, false, true));
                };
                // Selectors use one nibble per destination. Both halves
                // maintain the strict denominator in ascending key order.
                l[0] = l[0] * permute(0x76543210u) + permute(0xfedcba98u);
#pragma unroll
                for (unsigned qi = 0; qi < kQPerHalf; ++qi) {
                    float alpha = permute(0x11111111u * qi);
                    float p = permute(0x11111111u * (qi + 8u));
#pragma unroll
                    for (int d = 0; d < 4; ++d)
                        acc[qi][d] = acc[qi][d] * alpha + p * vv[d];
                }
                continue;
            }
            vision_order::SoftmaxStep st[kQPerHalf];
#pragma unroll
            for (unsigned qi = 0; qi < kQPerHalf; ++qi) st[qi] = vision_order::prepare(m[qi], dots[qi]);
            float packed_arg = (qslot < 4u)
                ? ((qslot < 2u) ? (qslot == 0u ? st[0].arg : st[1].arg)
                                : (qslot == 2u ? st[2].arg : st[3].arg))
                : ((qslot < 6u) ? (qslot == 4u ? st[4].arg : st[5].arg)
                                : (qslot == 6u ? st[6].arg : st[7].arg));
            unsigned packed_fac = bits(expf(packed_arg));
#pragma unroll
            for (unsigned qi = 0; qi < kQPerHalf; ++qi) {
                unsigned sel = 0x11111111u * qi;
                float fac = real(__builtin_amdgcn_permlane16(0u, packed_fac, sel, sel, false, true));
                if (__builtin_expect(!st[qi].rise, 1)) {
                    l[qi] = l[qi] + fac;
#pragma unroll
                    for (int d = 0; d < 4; ++d) acc[qi][d] = acc[qi][d] + fac * vv[d];
                } else {
                    float p_val = st[qi].rise_nonfinite ? (m[qi] - m[qi]) : 1.f;
                    l[qi] = l[qi] * fac + p_val;
#pragma unroll
                    for (int d = 0; d < 4; ++d) acc[qi][d] = acc[qi][d] * fac + p_val * vv[d];
                }
            }
        }
        hm::sync_lds();
    }
    if constexpr (paired) {
        // Broadcast before the query tail mask so every source lane is live.
        unsigned sums = bits(l[0]), peaks = bits(m[0]);
#pragma unroll
        for (unsigned qi = 0; qi < kQPerHalf; ++qi) {
            unsigned sel = 0x11111111u * qi;
            l[qi] = real(__builtin_amdgcn_permlane16(0u, sums, sel, sel, false, true));
            m[qi] = real(__builtin_amdgcn_permlane16(0u, peaks, sel, sel, false, true));
        }
    }
#pragma unroll
    for (unsigned qi = 0; qi < kQPerHalf; ++qi) {
        uint32_t qt = q0 + qi;
        if (qt >= n_tokens) continue;
        uint16_t *op = out + size_t(qt) * 1024u + size_t(h) * 64u + lane * 4u;
        bool invalid = !isfinite(l[qi]) || !isfinite(m[qi]);
        float inv = l[qi] > 0.f ? 1.f / l[qi] : 0.f;
        uint16_t res[4];
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            float value = acc[qi][d] * inv;
            invalid |= !isfinite(value);
            res[d] = bf16(value);
        }
        uint64_t ow = uint64_t(res[0]) | (uint64_t(res[1]) << 16) |
                      (uint64_t(res[2]) << 32) | (uint64_t(res[3]) << 48);
        __builtin_memcpy(op, &ow, sizeof(ow));
        if (invalid) atomicExch(err, unsigned(HM_INVALID_ARGUMENT));
    }
}

using VisionAcc = float __attribute__((ext_vector_type(8)));
using VisionWords = unsigned __attribute__((ext_vector_type(8)));

__device__ inline hm::BfFragment vision_fragment(const unsigned *tile, unsigned r, unsigned panel) {
    asm volatile("" : "+v"(r));
    VisionWords a;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) a[i] = tile[vision_word(r,panel*8+i)];
    return __builtin_bit_cast(hm::BfFragment,a);
}

// K Q^T leaves even/odd keys of each query in opposite half waves.
// The same layout in V^T P yields even/odd output channels.
__global__ __launch_bounds__(128)
void k_vision_attn_wmma(const uint16_t *qkv, uint16_t *out, unsigned n, unsigned *err) {
    __shared__ unsigned tile[2][2048];
    unsigned wave = threadIdx.x/32, lane = threadIdx.x%32, l = lane%16, f = lane/16;
    unsigned head = blockIdx.y, first = blockIdx.x*64, query = first+wave*16+l;
    for (unsigned r = wave; r < 64; r += 4)
        tile[0][vision_word(r,lane)] = first+r < n ?
            reinterpret_cast<const unsigned *>(qkv)[(first+r)*1536+head*32+lane] : 0;
    hm::sync_lds();
    VisionAcc acc[4]{};
    float peak = -INFINITY, denom = 0;
    for (unsigned base = 0; base < n; base += 32) {
        constexpr unsigned slot = 1;
        vision_tile(tile[slot],qkv,base,n,head);
        hm::sync_lds();
        VisionAcc scores[2]{};
        float high = peak;
#pragma unroll
        for (unsigned g = 0; g < 2; ++g) {
#pragma unroll
            for (unsigned z = 0; z < 4; ++z) {
                scores[g] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                    vision_fragment(tile[slot],16*g+l,z),vision_fragment(tile[0],wave*16+l,z),scores[g]);
                asm volatile("" : "+v"(scores[g]) : : "memory");
            }
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                scores[g][i] = base+16*g+2*i+f < n ? scores[g][i]*0.125f : -INFINITY;
                high = fmaxf(high,scores[g][i]);
            }
        }
        high = fmaxf(high,__shfl_xor(high,16));
        float alpha = exp2f((peak-high)*0x1.715476p+0f);
        peak = high;
#pragma unroll
        for (unsigned c = 0; c < 4; ++c) acc[c] *= alpha;
        float sum = 0;
#pragma unroll
        for (unsigned g = 0; g < 2; ++g) {
            VisionWords packed;
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                float prob = exp2f((scores[g][i]-high)*0x1.715476p+0f);
                sum += prob;
                unsigned p = unsigned(bf16(prob)) << (16*f);
                packed[i] = p | __shfl_xor(p,16);
            }
#pragma unroll
            for (unsigned c = 0; c < 4; ++c) {
                hm::BfFragment v;
                unsigned col = c*8+l/2;
                asm volatile("" : "+v"(col));
#pragma unroll
                for (unsigned j = 0; j < 16; ++j)
                    v[j] = short(tile[slot][1024+32*(g*16+j)+col] >> (16*(l%2)));
                acc[c] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                    v,__builtin_bit_cast(hm::BfFragment,packed),acc[c]);
                asm volatile("" : "+v"(acc[c]) : : "memory");
            }
        }
        denom = denom*alpha + (sum+__shfl_xor(sum,16));
        hm::sync_lds();
    }
    float inv = 1.f/denom;
    bool invalid = !isfinite(denom) || !isfinite(peak);
#pragma unroll
    for (unsigned c = 0; c < 4; ++c) {
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            float x = acc[c][i]*inv;
            invalid |= !isfinite(x);
            unsigned word = unsigned(bf16(x)) << (f*16);
            word |= __shfl_xor(word,16);
            if (!f) tile[0][vision_word(wave*16+l,c*8+i)] = word;
        }
    }
    if (invalid && query < n) atomicExch(err,unsigned(HM_INVALID_ARGUMENT));
    hm::sync_lds();
    for (unsigned r = wave; r < 64 && first+r < n; r += 4)
        reinterpret_cast<unsigned *>(out)[(first+r)*512+head*32+lane] = tile[0][vision_word(r,lane)];
}
__global__ void k_vision_silu(const uint16_t *w1, uint16_t *y, uint32_t inter) {
    uint32_t r = blockIdx.x;
    for (uint32_t j = threadIdx.x; j < inter; j += blockDim.x) {
        float g = expand(w1[size_t(r) * 2 * inter + j]);
        float u = expand(w1[size_t(r) * 2 * inter + inter + j]);
        float s = expand(bf16(g / (1.f + expf(-g))));
        y[size_t(r) * inter + j] = bf16(s * u);
    }
}
__global__ void k_vision_gelu(const float *x, uint16_t *y, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = expand(bf16(x[i]));
        y[i] = bf16(0.5f * v * (1.f + erff(v * 0.7071067811865476f)));
    }
}
__global__ void k_vision_grid(const uint16_t *x, uint16_t *out, uint32_t n_h, uint32_t n_w,
                              uint32_t dim, uint32_t ratio) {
    uint32_t nllm_w = (n_w + ratio - 1) / ratio;
    uint32_t l = blockIdx.x;
    uint32_t oh = l / nllm_w, ow = l % nllm_w;
    uint32_t col_stride = dim * ratio * ratio;
    uint16_t *dst = out + size_t(l) * col_stride;
    for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
        for (uint32_t dy = 0; dy < ratio; ++dy)
            for (uint32_t dx = 0; dx < ratio; ++dx) {
                uint32_t ih = oh * ratio + dy, iw = ow * ratio + dx;
                uint16_t v = 0;
                if (ih < n_h && iw < n_w) v = x[size_t(ih * n_w + iw) * dim + c];
                dst[c * ratio * ratio + dy * ratio + dx] = v;
            }
    }
}
__global__ void k_rms_f32(const float *x, const uint16_t *w, uint16_t *y, uint32_t width,
                          float eps) {
    __shared__ float sh[8];
    uint32_t r = blockIdx.x;
    const float *xr = x + size_t(r) * width;
    uint16_t *yr = y + size_t(r) * width;
    float ss = 0.f;
    for (uint32_t d = threadIdx.x; d < width; d += blockDim.x) ss += xr[d] * xr[d];
    ss = block_sum(ss, sh);
    float inv = rsqrtf(ss / float(width) + eps);
    for (uint32_t d = threadIdx.x; d < width; d += blockDim.x)
        yr[d] = bf16(xr[d] * inv * expand(w[d]));
}
__global__ void k_add_bias_b(const uint16_t *x, const uint16_t *bias, uint16_t *y, uint32_t cols) {
    uint32_t r = blockIdx.x;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x)
        y[size_t(r) * cols + c] = bf16(expand(x[size_t(r) * cols + c]) + expand(bias[c]));
}
__global__ void k_add_bf16(const uint16_t *a, const uint16_t *b, uint16_t *y, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = bf16(expand(a[i]) + expand(b[i]));
}
__global__ void k_expand_hc(const uint16_t *src, uint16_t *dst) {
    uint32_t r = blockIdx.x;
    const uint16_t *s = src + size_t(r) * kHidden;
    uint16_t *d = dst + size_t(r) * kHcDim;
    for (uint32_t x = threadIdx.x; x < kHidden; x += blockDim.x) {
        uint16_t v = s[x];
        d[x] = v;
        d[kHidden + x] = v;
        d[2 * kHidden + x] = v;
        d[3 * kHidden + x] = v;
    }
}
__global__ void k_pad_rows(const uint16_t *src, uint16_t *dst, uint32_t cols, uint32_t out_cols) {
    uint32_t r = blockIdx.x;
    for (uint32_t c = threadIdx.x; c < out_cols; c += blockDim.x)
        dst[size_t(r) * out_cols + c] = c < cols ? src[size_t(r) * cols + c] : 0;
}
__global__ void k_bias_gelu(const float *x, const uint16_t *bias, uint16_t *y, uint32_t cols) {
    uint32_t r = blockIdx.x;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = x[size_t(r) * cols + c] + expand(bias[c]);
        v = expand(bf16(v));
        y[size_t(r) * cols + c] = bf16(0.5f * v * (1.f + erff(v * 0.7071067811865476f)));
    }
}
// DFly's single-sequence projections use four independent FMA chains per
// lane. Keep that traversal across a batch, including indexed shortlist rows.
// Native large-M WMMA has a different accumulation tree.
template<unsigned Rows, bool Packed>
__global__ void k_dense_rows(const hm::ZipStrip *x, const uint16_t *raw, hm_zip3 packed,
        const unsigned *ids, unsigned count, unsigned m, unsigned n, unsigned k, void *out,
        hm_dtype_t type, unsigned *err) {
    unsigned lane = threadIdx.x%32, col = blockIdx.x*4+threadIdx.x/32;
    if (col >= count) return;
    unsigned first = blockIdx.y*Rows;
    unsigned row = ids ? ids[first*count+col] : col;
    if (row >= n) return hm::reject(err,HM_INVALID_ARGUMENT);
    float sums[Rows][4]{};
    for (unsigned j = lane*8; j < k; j += 256) {
        size_t w = size_t(row)*k+j;
        hm::ZipStrip v;
        if constexpr (Packed) v = hm::unzip8(packed,hm::zip_block(packed,w/32),w);
        else __builtin_memcpy(&v,raw+w,sizeof(v));
#pragma unroll
        for (unsigned r = 0; r < Rows; ++r) {
            if (first+r < m) hm::dense_accumulate(sums[r],v,x[((first+r)*k+j)/8]);
        }
    }
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r) {
        if (first+r >= m) break;
        float value = hm::sum_wave(hm::dense_sum(sums[r]));
        if (!lane) hm::store(out,type,size_t(first+r)*count+col,value,err);
    }
}

#if HM_TIER1_EAGER_FUSIONS
struct HeadZipCur {
    unsigned a, b, c;
    uint64_t sm, esc;
};

/* F6: Fused head GEMV + local argmax for all-greedy M<=16 decode.
 * Preserves the exact 4-chain dense_accumulate + dense_sum + sum_wave order of
 * dense.hip and the exact tie-breaking / NaN / kPickError rules of k_logits_argmax.
 * Uses 192 B inside the idle, self-resetting 256-byte hc_counters buffer. */
template <unsigned Rows, bool Packed, bool AddMain = false, bool Exact = false,
          bool SmNt = true>
__launch_bounds__(128, 8)
__global__ void k_head_gemv_argmax(const hm::ZipStrip *x, const uint16_t *raw, hm_zip3 packed,
                                   unsigned m, unsigned n_local, unsigned k, unsigned col_off,
                                   uint32_t *tokens, float *vals, uint64_t *best_keys,
                                   uint32_t *done_counts, const float *main_logits,
                                   const uint32_t *indices, uint32_t *err) {
    const unsigned wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned first = blockIdx.y * Rows;
    const unsigned col = blockIdx.x * 4 + wave;
    __shared__ float sh_v[Rows][4];
    __shared__ uint32_t sh_id[Rows][4];

    if (col < n_local) {
        float sums[Rows][4]{};
        const unsigned groups = k / 8;
        const unsigned q = threadIdx.x & 3u;
        const unsigned offset = q * 8;
        const unsigned shift = (k >= 2048 && !(k % 1024)) ? ((col * 8u) % groups) : 0u;
        auto gidx = [&](unsigned step) {
            unsigned g = step + shift;
            return g >= groups ? g - groups : g;
        };
        auto accum = [&](unsigned g, const hm::ZipStrip &v) {
            float wf[8];
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) wf[j] = expand(v[j]);
#pragma unroll
            for (unsigned r = 0; r < Rows; ++r) {
                if constexpr (!Exact) {
                    if (first + r >= m) continue;
                }
                hm::ZipStrip a;
                __builtin_memcpy(&a, __builtin_assume_aligned(
                    x + ((first + r) * k + g * 8) / 8, 16), sizeof(a));
#pragma unroll
                for (unsigned j = 0; j < 8; ++j)
                    sums[r][j % 4] = fmaf(wf[j], expand(a[j]), sums[r][j % 4]);
            }
        };
        if constexpr (Packed) {
            constexpr auto Policy = SmNt ? hm::bench::Load::sm_nt : hm::bench::Load::normal;
            const hm::ZipRow zr = hm::zip_row(packed, col, k, q);
            if constexpr (Rows <= 6) {
                hm::ZipLoad s0 = lane < groups ? hm::fetch8_row<Policy>(zr, gidx(lane)) : hm::ZipLoad{};
                hm::ZipLoad next = lane + 32 < groups ? hm::fetch8_row<Policy>(zr, gidx(lane + 32)) : hm::ZipLoad{};
                HeadZipCur cur{};
                if (lane < groups) {
                    hm::ZipBlock p0 = hm::zip_quad_block(s0.word);
                    unsigned h0 = 0;
                    cur = {p0.a, p0.b, p0.c, s0.sm, hm::load_escapes(packed, p0, offset, h0)};
                }
                for (unsigned step = lane; step < groups; step += 32) {
                    hm::ZipStrip v = hm::unzip8_core(packed, cur.a, cur.b, cur.c, offset, cur.sm, cur.esc);
                    hm::ZipBlock pn{};
                    uint64_t en = 0;
                    hm::ZipLoad next2{};
                    if (step + 32 < groups) {
                        pn = hm::zip_quad_block(next.word);
                        unsigned hn = 0;
                        en = hm::load_escapes(packed, pn, offset, hn);
                        if (step + 64 < groups) next2 = hm::fetch8_row<Policy>(zr, gidx(step + 64));
                    }
                    accum(gidx(step), v);
                    cur = {pn.a, pn.b, pn.c, next.sm, en};
                    next = next2;
                }
            } else {
                hm::ZipLoad next = lane < groups ? hm::fetch8_row<Policy>(zr, gidx(lane)) : hm::ZipLoad{};
                for (unsigned step = lane; step < groups; step += 32) {
                    hm::ZipLoad cur = next;
                    if (step + 32 < groups) next = hm::fetch8_row<Policy>(zr, gidx(step + 32));
                    const unsigned g = gidx(step);
                    hm::ZipStrip v = hm::unzip8(packed, hm::zip_quad_block(cur.word), size_t(g) * 8, cur.sm);
                    accum(g, v);
                }
            }
        } else {
            const size_t row_base = size_t(col) * k;
            auto load_raw = [&](unsigned g) {
                return __builtin_nontemporal_load(
                    reinterpret_cast<const hm::ZipStrip *>(raw + row_base + size_t(g) * 8));
            };
            hm::ZipStrip next = lane < groups ? load_raw(gidx(lane)) : hm::ZipStrip{};
            for (unsigned step = lane; step < groups; step += 32) {
                hm::ZipStrip v = next;
                if (step + 32 < groups) next = load_raw(gidx(step + 32));
                accum(gidx(step), v);
            }
        }
#pragma unroll
        for (unsigned r = 0; r < Rows; ++r) {
            if constexpr (!Exact) {
                if (first + r >= m) break;
            }
            const float dot = hm::sum_wave(hm::dense_sum(sums[r]));
            if (!lane) {
                const float value =
                    AddMain ? (main_logits[size_t(indices[first + r]) * n_local + col] + dot)
                            : dot;
                if (!isfinite(value)) hm::reject(err);
                sh_v[r][wave] = value;
                sh_id[r][wave] = col;
            }
        }
    } else if (!lane) {
#pragma unroll
        for (unsigned r = 0; r < Rows; ++r) {
            sh_v[r][wave] = -INFINITY;
            sh_id[r][wave] = UINT32_MAX;
        }
    }
    hm::sync_lds();

    const unsigned r = threadIdx.x;
    if (r >= Rows || (!Exact && first + r >= m)) return;
    float bv = -INFINITY;
    uint32_t bt = UINT32_MAX;
#pragma unroll
    for (unsigned w = 0; w < 4; ++w) {
        const float v = sh_v[r][w];
        const uint32_t id = sh_id[r][w];
        if (id == UINT32_MAX || isnan(v)) continue;
        if (bt == UINT32_MAX || v > bv || (v == bv && id < bt)) {
            bv = v;
            bt = id;
        }
    }
    const unsigned row_idx = first + r;
    if (bt != UINT32_MAX) {
        const uint64_t key = shortlist_key(bv, bt);
        atomicMax(reinterpret_cast<unsigned long long *>(best_keys + row_idx),
                  static_cast<unsigned long long>(key));
    }
    __threadfence();
    if (__hip_atomic_fetch_add(done_counts + row_idx, 1u, __ATOMIC_ACQ_REL,
                               __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1u) {
        const uint64_t best = __hip_atomic_load(best_keys + row_idx, __ATOMIC_ACQUIRE,
                                                __HIP_MEMORY_SCOPE_AGENT);
        best_keys[row_idx] = 0ULL;
        done_counts[row_idx] = 0u;
        uint32_t tok = UINT32_MAX;
        float val = -INFINITY;
        decode_shortlist_key(best, col_off, tok, val);
        const uint32_t dev_err = __hip_atomic_load(err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        tokens[row_idx] = (!row_idx && dev_err) ? kPickError : tok;
        vals[row_idx] = val;
    }
}
#endif

__global__ void k_dfly_prepare(DflyBatch batch, unsigned *tokens, unsigned *positions) {
    unsigned seq = blockIdx.x, depth = threadIdx.x;
    if (depth >= kDflyRows) return;
    unsigned r = seq*kDflyRows+depth;
    tokens[r] = depth ? kNoiseToken : batch.slots[seq].anchor;
    unsigned pos = batch.slots[seq].pos+depth;
    positions[r] = pos;
    positions[(kDflyRows+depth)*batch.size+seq] = pos;
}

__global__ void k_dfly_anchors(DflyBatch batch, uint16_t *x, const uint16_t *embed_norm,
        const uint16_t *enorm, const uint16_t *hnorm, uint16_t *pairs) {
    unsigned b = blockIdx.x, part = blockIdx.y;
    auto *dst = part ? pairs+(2*b+part-1)*kHidden : x+(batch.size*kDflyRows+b)*kHidden;
    if (part && !batch.slots[b].previous) {
        for (unsigned d = threadIdx.x; d < kHidden; d += 256) dst[d] = 0;
        return;
    }
    auto *src = part == 2 ? batch.slots[b].previous : x+b*kDflyRows*kHidden;
    auto *w = part == 2 ? hnorm : part ? enorm : embed_norm;
    __shared__ float sums[8];
    float ss = 0;
    for (unsigned d = threadIdx.x; d < kHidden; d += 256) {
        float a = expand(src[d]);
        ss = fmaf(a,a,ss);
    }
    float inv = rsqrtf(block_sum(ss,sums)/kHidden+1e-20f);
    for (unsigned d = threadIdx.x; d < kHidden; d += 256)
        dst[d] = dfly_norm_value(src[d],inv,w[d]);
}

__global__ void k_dfly_norm(const uint16_t *x, const uint16_t *w, uint16_t *out, CorrectionRows limits) {
    if (limits.live != UINT32_MAX && !limits.keep(blockIdx.x/kDflyRows,blockIdx.x%kDflyRows)) return;
    __shared__ float sums[8];
    x += blockIdx.x * kHidden;
    out += blockIdx.x * kHidden;
    float ss = 0;
    for (unsigned i = threadIdx.x; i < kHidden; i += 256) {
        float a = expand(x[i]);
        ss = fmaf(a, a, ss);
    }
    float inv = rsqrtf(block_sum(ss, sums) / kHidden + 1e-20f);
    for (unsigned i = threadIdx.x; i < kHidden; i += 256)
        out[i] = dfly_norm_value(x[i], inv, w[i]);
}

// Preserve the draft norm's scalar traversal, reduction tree and two BF16 roundings.
__global__ void k_dfly_pre_norm(const uint16_t *x, const float *pre, const uint16_t *w,
                                uint16_t *out) {
    __shared__ float sums[8];
    x += blockIdx.x*kHcDim;
    pre += blockIdx.x*24;
    out += blockIdx.x*kHidden;
    constexpr unsigned n = kHidden/256;
    uint16_t mixed[n];
    float ss = 0;
#pragma unroll
    for (unsigned j = 0; j < n; ++j) {
        unsigned i = threadIdx.x + j*256;
        mixed[j] = hc_pre_value(pre, x[i], x[kHidden+i], x[2*kHidden+i], x[3*kHidden+i]);
        float a = expand(mixed[j]);
        ss = fmaf(a, a, ss);
    }
    float inv = rsqrtf(block_sum(ss, sums) / kHidden + 1e-20f);
#pragma unroll
    for (unsigned j = 0; j < n; ++j) {
        unsigned i = threadIdx.x + j*256;
        out[i] = dfly_norm_value(mixed[j], inv, w[i]);
    }
}

__global__ void k_dfly_fuse(DflyBatch batch, uint16_t *x, const uint16_t *gate, const uint16_t *y) {
    unsigned b = blockIdx.y, i = blockIdx.x*256+threadIdx.x;
    if (!batch.slots[b].previous) return;
    x += b*kDflyRows*kHidden;
    x[i] = bf16(expand(x[i])+expand(bf16(expand(gate[i])*expand(y[b*kHidden+i]))));
}

__global__ void k_dfly_combine(const uint16_t *x, const uint16_t *result, uint16_t *out,
                               unsigned slot) {
    unsigned b = blockIdx.y, i = blockIdx.x*256+threadIdx.x, dst = b*kHidden+i;
    auto delta = bf16(expand(result[dst])+expand(result[gridDim.y*kHidden+dst]));
    out[dst] = bf16(expand(x[(b*kDflyRows+slot)*kHidden+i])+expand(delta));
}

constexpr unsigned context_rows = kIndexTopK + kWindow;
constexpr unsigned draft_width = context_rows + 6;

__global__ void k_dfly_global_kv_store(uint16_t *pool, unsigned cap, const unsigned *table,
                                       const unsigned *positions, const uint16_t *latent) {
    unsigned r = blockIdx.x, pos = positions[r];
    auto *dst = dfly_global_row(pool, cap, table[pos/kWindow], pos);
    if (!dst) return;
    auto *src = reinterpret_cast<const Bf8 *>(latent + size_t(r)*kKVDim);
    for (unsigned i = threadIdx.x; i < kKVDim/8; i += 32)
        reinterpret_cast<Bf8 *>(dst)[i] = src[i];
}

// Global picks and the window are distinct records even at identical positions.
__global__ void k_dfly_context(DflyBatch batch, unsigned stage, const uint16_t *windows,
                               const uint8_t *pages, const uint32_t *tables, uint32_t page_count,
                               const uint16_t *side, unsigned cap, const uint16_t *local,
                               uint16_t *kv, int32_t *idx, uint32_t *err) {
    unsigned b = blockIdx.y, r = blockIdx.x, lane = threadIdx.x;
    const auto &s = batch.slots[b];
    auto *ring = windows+(size_t(s.slot)*3+stage)*kWindow*kHeadDim;
    auto *table = tables+size_t(s.slot)*kPageTableStride;
    unsigned pos = s.picks ? s.pos : 0;
    local += b*kDflyRows*kHeadDim;
    idx += b*kDflyRows*draft_width;
    uint16_t *dst = kv + (b*draft_width+r)*kHeadDim;
    bool valid = true;
    if (r < kIndexTopK) {
        int32_t t = pos ? s.picks[stage*kIndexTopK+r] : -1;
        valid = t >= 0 && unsigned(t) < pos;
        if (valid) {
            unsigned page = table[t / kWindow];
            if (page >= page_count) {
                if (!lane) atomicExch(err, uint32_t(HM_INVALID_ARGUMENT));
                valid = false;
            } else if (auto *exact = dfly_global_row(side, cap, page, t)) {
                dst[lane] = exact[lane];
                dst[lane+256] = exact[lane+256];
            } else {
                auto *record = pages + size_t(page)*HM_KV_PAGE_BYTES +
                               (64*HM_SOURCE_20 + t % kWindow)*HM_LATENT_BYTES;
                unpack_latent_row(record,dst,lane,err);
            }
        } else if (t != -1 && !lane) atomicExch(err, uint32_t(HM_INVALID_ARGUMENT));
    } else if (r < context_rows) {
        valid = pos + r >= context_rows;
        if (valid) {
            auto *src = ring + ((pos+r-context_rows)%kWindow)*kHeadDim;
            dst[lane] = src[lane];
            dst[lane+256] = src[lane+256];
        }
    } else {
        const auto *src = local + (r-context_rows)*kHeadDim;
        dst[lane] = src[lane];
        dst[lane+256] = src[lane+256];
    }
    if (lane < 6) idx[lane*draft_width + r] = valid ? int32_t(r) : -1;
}

// Save the four live FMA chains per lane, not a rounded half-dot product.
// A serial embedding then continues exactly where dense_rows would have left off.
struct Projection {
    const uint16_t *raw;
    hm_zip3 packed;
    uint16_t *output;
};

struct Correction {
    Projection kv, query, gate, up, block;
    unsigned intermediate, width;

    __device__ Projection select(unsigned &row) const {
        if (row < kKVDim) return kv;
        row -= kKVDim;
        if (row < kQLora) return query;
        row -= kQLora;
        if (row < intermediate) return gate;
        row -= intermediate;
        if (row < intermediate) return up;
        row -= intermediate;
        return block;
    }
};

template<unsigned rows, bool Masked = false>
__global__ void k_dfly_project(Correction p, const hm::ZipStrip *input, Fl4 *partial,
                               unsigned slot, unsigned *err, CorrectionRows limits) {
    constexpr bool Hidden = rows > 1;
    unsigned out = blockIdx.x*4 + threadIdx.x/32, lane = threadIdx.x%32;
    unsigned row = out, b = blockIdx.y;
    p.kv.output += b*kKVDim;
    p.query.output += b*kQLora;
    p.gate.output += b*2*p.intermediate;
    p.up.output += b*2*p.intermediate;
    p.block.output += b*(p.width-kKVDim-kQLora-2*p.intermediate);
    Projection w = p.select(row);
    partial += b*kDflyRows*p.width*32;
    input += b*(Hidden ? kDflyRows : 1)*(kHidden/8);
    float acc[rows][4]{};
    if constexpr (!Hidden) {
        auto initial = partial[(slot*p.width + out)*32 + lane];
        __builtin_memcpy(acc[0], &initial, sizeof(initial));
    }
    for (unsigned c = lane*8; c < kHidden; c += 256) {
        auto v = correction_weights(w.raw, w.packed, row, c, !Hidden);
#pragma unroll
        for (unsigned j = 0; j < rows; ++j) {
            if ((Hidden && !j && out >= kKVDim) || (Masked && !limits.keep(b,j))) continue;
            hm::dense_accumulate(acc[j], v, input[(j*kHidden + c)/8]);
        }
    }
    if constexpr (Hidden) {
#pragma unroll
        for (unsigned j = 0; j < rows; ++j) {
            if ((!j && out >= kKVDim) || (Masked && !limits.keep(b,j))) continue;
            partial[(j*p.width + out)*32 + lane] = __builtin_bit_cast(Fl4, acc[j]);
        }
    } else {
        auto &a = acc[0];
        float value = hm::sum_wave((a[0]+a[1])+(a[2]+a[3]));
        if (!lane) hm::store(w.output, HM_BF16, row, value, err);
    }
}

// The six backbone queries see every local key under one sink. Correction
// instead uses a separate, causal distribution over the corrected prefix.
template<bool Correct>
__global__ void k_dfly_scores(const uint16_t *query, const uint16_t *context, const int32_t *idx,
                               const uint16_t *keys, const float *rel, unsigned slot, float *scores,
                               unsigned sequences) {
    unsigned b = blockIdx.z, h = blockIdx.y, t = threadIdx.x, lane = t%32;
    context += b*draft_width*kHeadDim;
    idx += b*kDflyRows*draft_width;
    query += b*gridDim.y*kHeadDim;
    scores += (b*gridDim.y+h)*draft_width;
    float q[kHeadDim/32];
#pragma unroll
    for (unsigned i = 0; i < kHeadDim/32; ++i) q[i] = expand(query[h*kHeadDim+lane+i*32]);
    for (unsigned r = (blockIdx.x*blockDim.x+t)/32; r < draft_width; r += gridDim.x*blockDim.x/32) {
        bool block = Correct && r >= context_rows;
        bool valid = block ? r - context_rows <= slot : idx[r] >= 0;
        float dot = 0;
        if (valid) {
            auto *k = block ? keys + ((r-context_rows)*sequences+b)*kHeadDim : context + r*kHeadDim;
#pragma unroll
            for (unsigned i = 0; i < kHeadDim/32; ++i) dot = fmaf(q[i], expand(k[lane+i*32]), dot);
            dot = hm::sum_wave(dot);
            dot *= rsqrtf(float(kHeadDim));
            if (block) dot += rel[h*16 + slot - (r-context_rows)];
        }
        if (!lane) scores[r] = valid ? dot : -INFINITY;
    }
}

template<bool Correct>
__global__ void k_dfly_normalize(float *weights, const float *sink, const float *block_sink,
                                  unsigned slot, unsigned heads) {
    __shared__ float scores[draft_width], sums[8], peak[2], denom[2];
    unsigned h = blockIdx.x, t = threadIdx.x, lane = t%32;
    weights += (blockIdx.y*gridDim.x+h)*draft_width;
    for (unsigned r = t; r < draft_width; r += 256) scores[r] = weights[r];
    __syncthreads();
    constexpr unsigned length = Correct ? context_rows : draft_width;
    float best = sink[h%heads];
    for (unsigned r = t; r < length; r += 256) best = fmaxf(best, scores[r]);
    for (int off = 16; off; off >>= 1) best = fmaxf(best, __shfl_down(best, off, 32));
    if (!lane) sums[t/32] = best;
    __syncthreads();
    if (!t) {
        peak[0] = sums[0];
        for (unsigned i = 1; i < 8; ++i) peak[0] = fmaxf(peak[0], sums[i]);
        if constexpr (Correct) {
            peak[1] = block_sink[h];
            for (unsigned r = 0; r <= slot; ++r) peak[1] = fmaxf(peak[1], scores[context_rows+r]);
        }
    }
    __syncthreads();
    float total = 0;
    for (unsigned r = t; r < length; r += 256) {
        scores[r] = expf(scores[r] - peak[0]);
        total += scores[r];
    }
    float sum = block_sum(total, sums);
    if (!t) {
        denom[0] = sum + expf(sink[h%heads]-peak[0]);
        if constexpr (Correct) {
            denom[1] = expf(block_sink[h]-peak[1]);
            for (unsigned r = 0; r <= slot; ++r) {
                auto &v = scores[context_rows+r];
                v = expf(v-peak[1]);
                denom[1] += v;
            }
        }
    }
    __syncthreads();
    for (unsigned r = t; r < (Correct ? context_rows+slot+1 : draft_width); r += 256)
        weights[r] = scores[r]/denom[Correct && r >= context_rows];
}

// Split output pairs across blocks, keeping the serial context order of each sum.
template<bool Correct>
__global__ void k_dfly_correction(uint16_t *query, const uint16_t *context, const int32_t *idx,
                                  const uint16_t *keys, const uint16_t *gate, const float *scores,
                                  const float *bias, unsigned slot, unsigned pos, unsigned heads,
                                  const unsigned *positions, unsigned sequences) {
    unsigned b = blockIdx.z, h = blockIdx.y, t = blockIdx.x*blockDim.x+threadIdx.x;
    if (positions) pos = positions[b*kDflyRows]+slot;
    context += b*draft_width*kHeadDim;
    idx += b*kDflyRows*draft_width;
    uint16_t *row = query + (b*gridDim.y+h)*kHeadDim;
    scores += (b*gridDim.y+h)*draft_width;
    constexpr unsigned length = Correct ? context_rows : draft_width;
    float c0 = 0, c1 = 0;
    for (unsigned r = 0; r < length; ++r) {
        if (idx[r] < 0) continue;
        float a = scores[r];
        const auto *v = context + r*kHeadDim + 2*t;
        c0 = fmaf(a, expand(v[0]), c0);
        c1 = fmaf(a, expand(v[1]), c1);
    }
    float x = expand(bf16(c0)), y = expand(bf16(c1));
    if constexpr (Correct) {
        float p0 = 0, p1 = 0;
        for (unsigned r = 0; r <= slot; ++r) {
            float a = scores[context_rows+r];
            const auto *v = keys + (r*sequences+b)*kHeadDim + 2*t;
            p0 = fmaf(a, expand(v[0]), p0);
            p1 = fmaf(a, expand(v[1]), p1);
        }
        float g = tanhf(expand(gate[b*heads+h]) + bias[h*16 + slot]);
        x = expand(bf16(x + g*p0));
        y = expand(bf16(y + g*p1));
    } else {
        pos += h/heads;
    }
    if (t >= 224) {
        float sn, cs;
        sincosf(float(pos)*frequency(28, t-224), &sn, &cs);
        row[2*t] = bf16(x*cs + y*sn);
        row[2*t+1] = bf16(y*cs - x*sn);
    } else {
        row[2*t] = bf16(x);
        row[2*t+1] = bf16(y);
    }
}

// Candidate order is immaterial. The final argmax compares actual token IDs.
__global__ void k_shortlist(const float *logits, unsigned n, unsigned k, uint32_t *ids, unsigned *err) {
    __shared__ unsigned bins[256], remaining, written;
    __shared__ uint64_t threshold;
    unsigned t = threadIdx.x;
    logits += blockIdx.x * n;
    ids += blockIdx.x * k;
    if (!t) { remaining = k; written = 0; threshold = 0; }
    for (int shift = 40; shift >= 0; shift -= 8) {
        bins[t] = 0;
        __syncthreads();
        uint64_t prefix = threshold >> (shift+8);
        for (unsigned i = t; i < n; i += 256) {
            uint64_t key = shortlist_key(logits[i], i);
            if (key >> (shift+8) == prefix) atomicAdd(&bins[(key >> shift) & 255], 1u);
        }
        __syncthreads();
        if (!t) {
            for (int b = 255; b >= 0; --b) {
                if (remaining <= bins[b]) {
                    threshold |= uint64_t(b) << shift;
                    break;
                }
                remaining -= bins[b];
            }
        }
        __syncthreads();
    }
    for (unsigned i = t; i < n; i += 256) {
        if (shortlist_key(logits[i], i) < threshold) continue;
        unsigned dst = atomicAdd(&written, 1u);
        if (dst < k) ids[dst] = i;
    }
    __syncthreads();
    if (!t && written != k) hm::reject(err, HM_INVALID_ARGUMENT);
}

/* ========================= DSpine2-b8 Device Kernels ========================= */

__global__ void k_dspine2_union_l32_l36(const int32_t *l36, const int32_t *l32, int32_t *out) {
    constexpr unsigned kHashMask = 2047u;
    __shared__ int32_t htab[2048];
    __shared__ int32_t s36[kIndexTopK];
    __shared__ int32_t s32[kIndexTopK];
    __shared__ uint8_t novel[kIndexTopK];
    __shared__ unsigned count;
    const unsigned t = threadIdx.x;
    const unsigned b = blockIdx.x;
    const int32_t *p36 = l36 + size_t(b) * kIndexTopK;
    const int32_t *p32 = l32 + size_t(b) * kIndexTopK;
    int32_t *dst = out + size_t(b) * (3u * kIndexTopK);
    for (unsigned i = t; i < 2048u; i += 256) htab[i] = -1;
    for (unsigned i = t; i < kIndexTopK; i += 256) {
        s36[i] = p36[i];
        s32[i] = p32[i];
    }
    __syncthreads();
    for (unsigned i = t; i < kIndexTopK; i += 256) {
        int32_t v = s36[i];
        if (v < 0) continue;
        unsigned slot = (uint32_t(v) * 2654435761u) & kHashMask;
        for (unsigned probe = 0; probe < 2048u; ++probe) {
            int32_t prev = atomicCAS(&htab[slot], -1, v);
            if (prev == -1 || prev == v) break;
            slot = (slot + 1u) & kHashMask;
        }
    }
    __syncthreads();
    for (unsigned i = t; i < kIndexTopK; i += 256) {
        int32_t v = s32[i];
        bool keep = v >= 0;
        if (keep) {
            unsigned slot = (uint32_t(v) * 2654435761u) & kHashMask;
            for (unsigned probe = 0; probe < 2048u; ++probe) {
                int32_t cur = htab[slot];
                if (cur == -1) break;
                if (cur == v) { keep = false; break; }
                slot = (slot + 1u) & kHashMask;
            }
        }
        novel[i] = keep ? 1u : 0u;
    }
    __syncthreads();
    for (unsigned i = t; i < kIndexTopK; i += 256) dst[i] = s36[i];
    if (!t) {
        unsigned n = 0;
        for (unsigned i = 0; i < kIndexTopK && n < (kDspine2SparseTopK - kIndexTopK); ++i) {
            if (novel[i]) dst[kIndexTopK + n++] = s32[i];
        }
        count = n;
    }
    __syncthreads();
    for (unsigned i = kIndexTopK + count + t; i < 3u * kIndexTopK; i += 256) dst[i] = -1;
}

__global__ void k_dspine2_aux_norm_cat(const uint16_t *aux, const uint16_t *w0, const uint16_t *w1,
                                       const uint16_t *w2, const uint16_t *w3, uint16_t *out) {
    __shared__ float sums[8];
    const unsigned r = blockIdx.x, a = blockIdx.y, t = threadIdx.x;
    const uint16_t *w = a == 0 ? w0 : (a == 1 ? w1 : (a == 2 ? w2 : w3));
    const uint16_t *src = aux + (size_t(r) * kDspine2AuxLayers + a) * kHidden;
    uint16_t *dst = out + (size_t(r) * kDspine2AuxLayers + a) * kHidden;
    float ss = 0.f;
    for (unsigned i = t; i < kHidden; i += 256) {
        float v = expand(src[i]);
        ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(block_sum(ss, sums) / float(kHidden) + 1e-20f);
    for (unsigned i = t; i < kHidden; i += 256)
        dst[i] = bf16(expand(src[i]) * inv * expand(w[i]));
}

__global__ void k_dspine2_silu_sigmoid_mul(const uint16_t *a_in, const uint16_t *g_in,
                                           const uint16_t *g_bias, uint16_t *out, uint32_t cols) {
    const unsigned r = blockIdx.x;
    const size_t base = size_t(r) * cols;
    for (unsigned c = threadIdx.x; c < cols; c += 256) {
        float a = expand(a_in[base + c]);
        float g = expand(g_in[base + c]) + expand(g_bias[c]);
        float silu_a = a / (1.f + expf(-a));
        float sig_g = 1.f / (1.f + expf(-g));
        out[base + c] = bf16(silu_a * sig_g);
    }
}

__global__ void k_dspine2_swa_residual_scatter(uint16_t *ring, const uint8_t *target_win_ring,
                                               const uint16_t *swa_kv, const uint16_t *swa_kv_norm,
                                               const uint16_t *swa_gate, const uint32_t *positions,
                                               uint32_t *err) {
    __shared__ float sums[8];
    __shared__ uint16_t res_sh[kKVDim];
    __shared__ uint16_t tgt_sh[kKVDim];
    const unsigned r = blockIdx.x, t = threadIdx.x;
    const uint32_t pos = positions[r];
    const uint16_t *src = swa_kv + size_t(r) * kKVDim;
    float ss = 0.f;
    for (unsigned i = t; i < kKVDim; i += 256) {
        float v = expand(src[i]);
        ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(block_sum(ss, sums) / float(kKVDim) + 1e-20f);
    for (unsigned i = t; i < kKVDim; i += 256) {
        uint16_t normed = bf16(expand(src[i]) * inv * expand(swa_kv_norm[i]));
        res_sh[i] = bf16(expand(normed) * expand(swa_gate[i]));
    }
    __syncthreads();
    if (t < kRopeDim / 2) {
        float phase = float(pos) * frequency(28, int(t));
        float sn, cs;
        sincosf(phase, &sn, &cs);
        uint16_t *p = res_sh + (kKVDim - kRopeDim) + 2u * t;
        float a = expand(p[0]), b = expand(p[1]);
        p[0] = bf16(a * cs - b * sn);
        p[1] = bf16(b * cs + a * sn);
    }
    const uint8_t *win_rec = target_win_ring + size_t(pos % kWindow) * kWindowBytes;
    unpack_window_row(win_rec, tgt_sh, t, err);
    __syncthreads();
    uint16_t *dst = ring + size_t(pos % kWindow) * kKVDim;
    for (unsigned i = t; i < kKVDim; i += 256)
        dst[i] = bf16(expand(tgt_sh[i]) + expand(res_sh[i]));
}

__global__ void k_dspine2_prepare(Dspine2Batch batch, uint32_t *tokens, uint32_t *positions) {
    const unsigned b = blockIdx.x, slot = threadIdx.x;
    if (slot >= kDspine2Block) return;
    const unsigned r = b * kDspine2Block + slot;
    tokens[r] = slot ? kDspine2MaskToken : batch.slots[b].anchor;
    positions[r] = batch.slots[b].pos + slot;
}

__global__ void k_dspine2_entry_norm_cat(Dspine2Batch batch, const uint16_t *x_blocks,
                                         const uint16_t *mtp_enorm, const uint16_t *mtp_hnorm,
                                         const uint16_t *ctx_enorm, const uint16_t *ctx_hnorm,
                                         uint16_t *mtp_eh_out, uint16_t *ctx_eh_out,
                                         float *raw_slot0_rms) {
    __shared__ float sums[8];
    const unsigned b = blockIdx.x, part = blockIdx.y, t = threadIdx.x;
    const bool has_prev = batch.slots[b].previous != nullptr;
    const uint16_t *src = part == 0 ? (x_blocks + size_t(b) * kDspine2Block * kHidden)
                                    : batch.slots[b].previous;
    uint16_t *mtp_dst = mtp_eh_out + (size_t(b) * 2 + part) * kHidden;
    uint16_t *ctx_dst = ctx_eh_out + (size_t(b) * 2 + part) * kHidden;
    if (part == 1 && !has_prev) {
        for (unsigned i = t; i < kHidden; i += 256) mtp_dst[i] = ctx_dst[i] = 0;
        return;
    }
    float ss = 0.f;
    for (unsigned i = t; i < kHidden; i += 256) {
        float v = expand(src[i]);
        ss = fmaf(v, v, ss);
    }
    float mean_sq = block_sum(ss, sums) / float(kHidden);
    if (part == 0 && !t) raw_slot0_rms[b] = sqrtf(fmaxf(mean_sq, 1e-6f));
    float inv = rsqrtf(mean_sq + 1e-20f);
    const uint16_t *mw = part == 0 ? mtp_enorm : mtp_hnorm;
    const uint16_t *cw = part == 0 ? ctx_enorm : ctx_hnorm;
    for (unsigned i = t; i < kHidden; i += 256) {
        float xn = expand(src[i]) * inv;
        mtp_dst[i] = bf16(xn * expand(mw[i]));
        ctx_dst[i] = bf16(xn * expand(cw[i]));
    }
}

__global__ void k_dspine2_entry_finish(Dspine2Batch batch, uint16_t *x_blocks,
                                       const uint16_t *mtp_delta, const uint16_t *mtp_gate,
                                       const uint16_t *slot_embed, const uint16_t *ctx_deltas,
                                       const float *raw_slot0_rms, uint16_t *hc_out) {
    __shared__ float sums[8];
    __shared__ float fused_rms;
    const unsigned b = blockIdx.x, t = threadIdx.x;
    const bool has_prev = batch.slots[b].previous != nullptr;
    uint16_t *xb = x_blocks + size_t(b) * kDspine2Block * kHidden;
    float ss = 0.f;
    for (unsigned i = t; i < kHidden; i += 256) {
        float x0 = expand(xb[i]);
        if (has_prev) {
            uint16_t d = bf16(expand(mtp_delta[size_t(b) * kHidden + i]) * expand(mtp_gate[i]));
            x0 = expand(bf16(x0 + expand(d)));
        }
        uint16_t v0 = bf16(x0);
        xb[i] = v0;
        float vf = expand(v0);
        ss = fmaf(vf, vf, ss);
        for (unsigned h = 0; h < kHcMult; ++h)
            hc_out[(size_t(b) * kDspine2Block) * kHcDim + h * kHidden + i] = v0;
    }
    float mean_sq = block_sum(ss, sums) / float(kHidden);
    if (!t) fused_rms = sqrtf(fmaxf(mean_sq, 1e-6f));
    __syncthreads();
    const float f_rms = fused_rms;
    const float r_rms = raw_slot0_rms[b];
    for (unsigned s = 1; s < kDspine2Block; ++s) {
        uint16_t *xs = xb + size_t(s) * kHidden;
        const uint16_t *cd = ctx_deltas + (size_t(b) * (kDspine2Block - 1) + (s - 1)) * kHidden;
        uint16_t *hc_row = hc_out + (size_t(b) * kDspine2Block + s) * kHcDim;
        for (unsigned i = t; i < kHidden; i += 256) {
            float v = expand(xs[i]);
            float se = expand(slot_embed[size_t(i) * (kDspine2Block - 1) + (s - 1)]);
            uint16_t after_slot = bf16(v + f_rms * se);
            uint16_t final_v = bf16(expand(after_slot) + r_rms * expand(cd[i]));
            xs[i] = final_v;
            for (unsigned h = 0; h < kHcMult; ++h) hc_row[h * kHidden + i] = final_v;
        }
    }
}

__global__ void k_dspine2_context(Dspine2Batch batch, unsigned stage, const uint16_t *windows,
                                  const uint8_t *pages, const uint32_t *tables,
                                  uint32_t page_count, const uint16_t *side, unsigned cap,
                                  const uint16_t *local, uint16_t *kv, int32_t *idx,
                                  uint32_t *err) {
    constexpr unsigned win_end = kWindow;
    constexpr unsigned glob_end = kWindow + kDspine2SparseTopK;
    const unsigned b = blockIdx.y, lane = threadIdx.x;
    const unsigned raw_r = blockIdx.x;
    const unsigned r = (stage > 0u && raw_r >= win_end) ? (raw_r + kDspine2SparseTopK) : raw_r;
    const auto &s = batch.slots[b];
    const uint16_t *ring = windows + (size_t(s.slot) * 3 + stage) * kWindow * kHeadDim;
    const uint32_t *table = tables + size_t(s.slot) * kPageTableStride;
    const unsigned pos = s.pos;
    uint16_t *dst = kv + (size_t(b) * kDspine2ContextWidth + r) * kHeadDim;
    bool valid = true;
    if (r < win_end) {
        valid = pos + r >= win_end;
        if (valid) {
            const uint16_t *src = ring + ((pos + r - win_end) % kWindow) * kHeadDim;
            dst[lane] = src[lane];
            dst[lane + 256] = src[lane + 256];
        }
    } else if (r < glob_end) {
        int32_t t = (pos > 0 && s.picks) ? s.picks[r - win_end] : -1;
        valid = t >= 0 && unsigned(t) < pos;
        if (valid) {
            unsigned page = table[t / kWindow];
            if (page >= page_count) {
                if (!lane) atomicExch(err, uint32_t(HM_INVALID_ARGUMENT));
                valid = false;
            } else if (auto *exact = dfly_global_row(side, cap, page, t)) {
                dst[lane] = exact[lane];
                dst[lane + 256] = exact[lane + 256];
            } else {
                auto *record = pages + size_t(page) * HM_KV_PAGE_BYTES +
                               (64 * HM_SOURCE_20 + t % kWindow) * HM_LATENT_BYTES;
                unpack_latent_row(record, dst, lane, err);
            }
        } else if (t != -1 && !lane) {
            atomicExch(err, uint32_t(HM_INVALID_ARGUMENT));
        }
    } else {
        const uint16_t *src = local + (size_t(b) * kDspine2Block + (r - glob_end)) * kHeadDim;
        dst[lane] = src[lane];
        dst[lane + 256] = src[lane + 256];
    }
    if (!lane) idx[size_t(b) * kDspine2ContextWidth + r] = valid ? int32_t(r) : -1;
}

// Exact 4-head KV reuse: each wave reads every KV row once for 4 heads sharing the same slot.
__global__ void k_dspine2_scores(const uint16_t *query, const uint16_t *context, const int32_t *idx,
                                 unsigned local_heads, float *scores) {
    constexpr unsigned glob_end = kWindow + kDspine2SparseTopK;
    constexpr unsigned kH = 4;
    const unsigned b = blockIdx.z, grp = blockIdx.y, t = threadIdx.x, lane = t % 32;
    const unsigned groups_per_slot = local_heads / kH;
    const unsigned slot = grp / groups_per_slot;
    const unsigned qh0 = slot * local_heads + (grp % groups_per_slot) * kH;
    const unsigned total_qh = kDspine2Block * local_heads;
    context += size_t(b) * kDspine2ContextWidth * kHeadDim;
    idx += size_t(b) * kDspine2ContextWidth;
    const uint16_t *qbase = query + (size_t(b) * total_qh + qh0) * kHeadDim;
    float *sbase = scores + (size_t(b) * total_qh + qh0) * kDspine2ContextWidth;
    float q[kH][kHeadDim / 32];
#pragma unroll
    for (unsigned h = 0; h < kH; ++h) {
        const uint16_t *qh = qbase + size_t(h) * kHeadDim;
#pragma unroll
        for (unsigned i = 0; i < kHeadDim / 32; ++i) q[h][i] = expand(qh[lane + i * 32]);
    }
    const float scale = rsqrtf(float(kHeadDim));
    for (unsigned r = (blockIdx.x * blockDim.x + t) / 32; r < kDspine2ContextWidth;
         r += gridDim.x * blockDim.x / 32) {
        const bool is_block = r >= glob_end;
        const bool valid = is_block ? ((r - glob_end) <= slot) : (idx[r] >= 0);
        float dot[kH]{};
        if (valid) {
            const uint16_t *k = context + size_t(r) * kHeadDim;
#pragma unroll
            for (unsigned i = 0; i < kHeadDim / 32; ++i) {
                const float kv = expand(k[lane + i * 32]);
#pragma unroll
                for (unsigned h = 0; h < kH; ++h) dot[h] = fmaf(q[h][i], kv, dot[h]);
            }
#pragma unroll
            for (unsigned h = 0; h < kH; ++h) dot[h] = hm::sum_wave(dot[h]) * scale;
        }
        if (!lane) {
#pragma unroll
            for (unsigned h = 0; h < kH; ++h)
                sbase[size_t(h) * kDspine2ContextWidth + r] = valid ? dot[h] : -INFINITY;
        }
    }
}

__global__ void k_dspine2_normalize(float *weights, const float *sink, unsigned local_heads) {
    __shared__ float scores[kDspine2ContextWidth];
    __shared__ float sums[8];
    __shared__ float peak, denom;
    const unsigned qh = blockIdx.x, b = blockIdx.y, t = threadIdx.x, lane = t % 32;
    const unsigned h = qh % local_heads;
    weights += (size_t(b) * gridDim.x + qh) * kDspine2ContextWidth;
    float best = sink[h];
    for (unsigned r = t; r < kDspine2ContextWidth; r += 256) {
        float v = weights[r];
        scores[r] = v;
        best = fmaxf(best, v);
    }
    for (int off = 16; off; off >>= 1) best = fmaxf(best, __shfl_down(best, off, 32));
    if (!lane) sums[t / 32] = best;
    __syncthreads();
    if (!t) {
        float p = sums[0];
        for (unsigned i = 1; i < 8; ++i) p = fmaxf(p, sums[i]);
        peak = p;
    }
    __syncthreads();
    float total = 0.f;
    for (unsigned r = t; r < kDspine2ContextWidth; r += 256) {
        float e = expf(scores[r] - peak);
        scores[r] = e;
        total += e;
    }
    float sum = block_sum(total, sums);
    if (!t) denom = sum + expf(sink[h] - peak);
    __syncthreads();
    const float inv_d = 1.f / denom;
    for (unsigned r = t; r < kDspine2ContextWidth; r += 256) weights[r] = scores[r] * inv_d;
}

// Exact 4-head KV reuse for PV accumulation + shared RoPE inverse rotation per slot.
__global__ void k_dspine2_attn_out(uint16_t *query, const uint16_t *context, const int32_t *idx,
                                   const float *weights, unsigned local_heads,
                                   const uint32_t *positions) {
    constexpr unsigned glob_end = kWindow + kDspine2SparseTopK;
    constexpr unsigned kH = 4;
    const unsigned b = blockIdx.z, grp = blockIdx.y, t = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned groups_per_slot = local_heads / kH;
    const unsigned slot = grp / groups_per_slot;
    const unsigned qh0 = slot * local_heads + (grp % groups_per_slot) * kH;
    const unsigned total_qh = kDspine2Block * local_heads;
    const uint32_t pos = positions[b * kDspine2Block + slot];
    context += size_t(b) * kDspine2ContextWidth * kHeadDim;
    idx += size_t(b) * kDspine2ContextWidth;
    uint16_t *qbase = query + (size_t(b) * total_qh + qh0) * kHeadDim;
    const float *wbase = weights + (size_t(b) * total_qh + qh0) * kDspine2ContextWidth;
    float c0[kH]{}, c1[kH]{};
    for (unsigned r = 0; r < kDspine2ContextWidth; ++r) {
        if (r < glob_end ? (idx[r] < 0) : ((r - glob_end) > slot)) continue;
        const uint16_t *v = context + size_t(r) * kHeadDim + 2u * t;
        const float v0 = expand(v[0]), v1 = expand(v[1]);
#pragma unroll
        for (unsigned h = 0; h < kH; ++h) {
            const float a = wbase[size_t(h) * kDspine2ContextWidth + r];
            c0[h] = fmaf(a, v0, c0[h]);
            c1[h] = fmaf(a, v1, c1[h]);
        }
    }
    if (t >= 224) {
        float sn, cs;
        sincosf(float(pos) * frequency(28, int(t - 224)), &sn, &cs);
#pragma unroll
        for (unsigned h = 0; h < kH; ++h) {
            const float x = expand(bf16(c0[h])), y = expand(bf16(c1[h]));
            uint16_t *row = qbase + size_t(h) * kHeadDim;
            row[2u * t] = bf16(x * cs + y * sn);
            row[2u * t + 1u] = bf16(y * cs - x * sn);
        }
    } else {
#pragma unroll
        for (unsigned h = 0; h < kH; ++h) {
            uint16_t *row = qbase + size_t(h) * kHeadDim;
            row[2u * t] = bf16(c0[h]);
            row[2u * t + 1u] = bf16(c1[h]);
        }
    }
}

__global__ void k_dspine2_hc_collapse(const uint16_t *streams, const float *hc24, uint16_t *out) {
    const unsigned r = blockIdx.x;
    const uint16_t *s = streams + size_t(r) * kHcDim;
    const float *p = hc24 + size_t(r) * 24;
    uint16_t *o = out + size_t(r) * kHidden;
    for (unsigned d = threadIdx.x; d < kHidden; d += 256)
        o[d] = hc_pre_value(p, s[d], s[kHidden + d], s[2 * kHidden + d], s[3 * kHidden + d]);
}

__global__ void k_dspine2_silu_mul_unclipped(const uint16_t *gate, const uint16_t *up,
                                             uint16_t *out, uint32_t cols) {
    const unsigned r = blockIdx.x;
    const size_t base = size_t(r) * cols;
    for (unsigned c = threadIdx.x; c < cols; c += 256) {
        float g = expand(gate[base + c]);
        float u = expand(up[base + c]);
        out[base + c] = bf16((g / (1.f + expf(-g))) * u);
    }
}

__global__ void k_dspine2_silu_bf16(const uint16_t *in, uint16_t *out, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = expand(in[i]);
        out[i] = bf16(x / (1.f + expf(-x)));
    }
}

__global__ void k_dspine2_spine_res_add(const uint16_t *hn_s, const uint16_t *up_out,
                                        float res_scale, uint16_t *h_q) {
    const unsigned r = blockIdx.x;
    const size_t base = size_t(r) * kHidden;
    for (unsigned d = threadIdx.x; d < kHidden; d += 256)
        h_q[base + d] = bf16(expand(hn_s[base + d]) + res_scale * expand(up_out[base + d]));
}

__global__ void k_dspine2_topk_local(const float *logits, uint32_t n_local, uint32_t col_off,
                                     uint32_t k, uint32_t *ids_out, float *vals_out,
                                     uint32_t *err) {
    __shared__ unsigned bins[256], remaining, written;
    __shared__ uint64_t threshold;
    const unsigned t = threadIdx.x, row = blockIdx.x;
    const uint32_t k_eff = n_local < k ? n_local : k;
    logits += size_t(row) * n_local;
    ids_out += size_t(row) * k;
    vals_out += size_t(row) * k;
    if (!t) { remaining = k_eff; written = 0; threshold = 0; }
    for (int shift = 40; shift >= 0; shift -= 8) {
        bins[t] = 0;
        __syncthreads();
        const uint64_t prefix = threshold >> (shift + 8);
        for (unsigned i = t; i < n_local; i += 256) {
            float v = logits[i];
            if (!isfinite(v)) hm::reject(err);
            uint64_t key = shortlist_key(v, i);
            if ((key >> (shift + 8)) == prefix) atomicAdd(&bins[(key >> shift) & 255], 1u);
        }
        __syncthreads();
        if (!t) {
            for (int b = 255; b >= 0; --b) {
                if (remaining <= bins[b]) {
                    threshold |= uint64_t(b) << shift;
                    break;
                }
                remaining -= bins[b];
            }
        }
        __syncthreads();
    }
    for (unsigned i = t; i < n_local; i += 256) {
        if (shortlist_key(logits[i], i) < threshold) continue;
        unsigned dst = atomicAdd(&written, 1u);
        if (dst < k_eff) {
            ids_out[dst] = col_off + i;
            vals_out[dst] = logits[i];
        }
    }
    for (unsigned i = k_eff + t; i < k; i += 256) {
        ids_out[i] = UINT32_MAX;
        vals_out[i] = -INFINITY;
    }
    __syncthreads();
    if (!t && written != k_eff) hm::reject(err, HM_INVALID_ARGUMENT);
}

__global__ void k_dspine2_spine_soft_embed(const uint32_t *top16_core_idx, const float *top16_vals,
                                           const uint16_t *core_embed_rep,
                                           const uint16_t *anchor_embeds, float beta,
                                           const uint16_t *emb_norm_w, uint16_t *en_out,
                                           uint32_t *err) {
    __shared__ float p_top[kDspine2TopM];
    __shared__ uint32_t idx_top[kDspine2TopM];
    __shared__ float sums[8];
    const unsigned b = blockIdx.x, slot = blockIdx.y, t = threadIdx.x;
    uint16_t *dst = en_out + (size_t(b) * kDspine2Block + slot) * kHidden;
    if (slot == 0) {
        const uint16_t *src = anchor_embeds + size_t(b) * kHidden;
        float ss = 0.f;
        for (unsigned d = t; d < kHidden; d += 256) {
            float v = expand(src[d]);
            ss = fmaf(v, v, ss);
        }
        float inv = rsqrtf(block_sum(ss, sums) / float(kHidden) + kDspine2BridgeEps);
        for (unsigned d = t; d < kHidden; d += 256)
            dst[d] = bf16(expand(src[d]) * inv * expand(emb_norm_w[d]));
        return;
    }
    const unsigned snd = b * (kDspine2Block - 1) + (slot - 1);
    if (t < kDspine2TopM) {
        idx_top[t] = top16_core_idx[size_t(snd) * kDspine2TopM + t];
        p_top[t] = top16_vals[size_t(snd) * kDspine2TopM + t] * beta;
    }
    __syncthreads();
    if (!t) {
        bool bad = false;
        for (unsigned m = 0; m < kDspine2TopM; ++m)
            if (idx_top[m] >= kDspine2CoreK || !isfinite(p_top[m])) bad = true;
        if (bad) {
            hm::reject(err, HM_INVALID_ARGUMENT);
            for (unsigned m = 0; m < kDspine2TopM; ++m) {
                idx_top[m] = 0;
                p_top[m] = 0.f;
            }
        } else {
            float mx = p_top[0];
            for (unsigned m = 1; m < kDspine2TopM; ++m) mx = fmaxf(mx, p_top[m]);
            float sm = 0.f;
            for (unsigned m = 0; m < kDspine2TopM; ++m) {
                p_top[m] = expf(p_top[m] - mx);
                sm += p_top[m];
            }
            float inv_s = sm > 0.f ? 1.f / sm : 0.f;
            for (unsigned m = 0; m < kDspine2TopM; ++m)
                p_top[m] = expand(bf16(p_top[m] * inv_s));
        }
    }
    __syncthreads();
    float ss = 0.f;
    for (unsigned d = t; d < kHidden; d += 256) {
        float acc = 0.f;
#pragma unroll
        for (unsigned m = 0; m < kDspine2TopM; ++m)
            acc = fmaf(p_top[m], expand(core_embed_rep[size_t(idx_top[m]) * kHidden + d]), acc);
        uint16_t e = bf16(acc);
        dst[d] = e;
        float ef = expand(e);
        ss = fmaf(ef, ef, ss);
    }
    float inv = rsqrtf(block_sum(ss, sums) / float(kHidden) + kDspine2BridgeEps);
    for (unsigned d = t; d < kHidden; d += 256)
        dst[d] = bf16(expand(dst[d]) * inv * expand(emb_norm_w[d]));
}

__device__ __constant__ float kAlibiSlopes[8] = {0.f, 0.f, 0.25f, 0.5f, 1.f, 1.5f, 2.5f, 4.f};

__global__ void k_dspine2_spine_alibi_recur(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                                            float *u_state, const float *rec_gate_sig, uint32_t hop,
                                            uint16_t *u_write_bf16) {
    constexpr unsigned H = kDspine2SpineHeads;
    constexpr unsigned D = kDspine2SpineDim / H;
    const unsigned b = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float q_sh[kDspine2Block][D];
    __shared__ float k_sh[kDspine2Block][D];
    __shared__ float v_sh[kDspine2Block][D];
    __shared__ float att[kDspine2Block][kDspine2Block];
    const size_t base = size_t(b) * kDspine2Block * kDspine2SpineDim;
    for (unsigned s = 0; s < kDspine2Block; ++s) {
        size_t off = base + size_t(s) * kDspine2SpineDim + size_t(h) * D + d;
        q_sh[s][d] = expand(q[off]);
        k_sh[s][d] = expand(k[off]);
        v_sh[s][d] = expand(v[off]);
    }
    __syncthreads();
    if (d < kDspine2Block) {
        const float slope = kAlibiSlopes[h];
        const float scale = rsqrtf(float(D));
        float row_sc[kDspine2Block];
        float mx = -INFINITY;
        for (unsigned j = 0; j < kDspine2Block; ++j) {
            if (j <= d) {
                float dot = 0.f;
                for (unsigned c = 0; c < D; ++c) dot = fmaf(q_sh[d][c], k_sh[j][c], dot);
                float sc = dot * scale - slope * float(d - j);
                row_sc[j] = sc;
                mx = fmaxf(mx, sc);
            } else {
                row_sc[j] = -INFINITY;
            }
        }
        float sm = 0.f;
        for (unsigned j = 0; j <= d; ++j) {
            row_sc[j] = expf(row_sc[j] - mx);
            sm += row_sc[j];
        }
        float inv_s = 1.f / sm;
        for (unsigned j = 0; j < kDspine2Block; ++j)
            att[d][j] = j <= d ? (row_sc[j] * inv_s) : 0.f;
    }
    __syncthreads();
    const float rg = hop >= 1 ? rec_gate_sig[h * D + d] : 0.f;
    for (unsigned s = 0; s < kDspine2Block; ++s) {
        float msg = 0.f;
        for (unsigned j = 0; j <= s; ++j) msg = fmaf(att[s][j], v_sh[j][d], msg);
        size_t u_off = base + size_t(s) * kDspine2SpineDim + size_t(h) * D + d;
        float u_next = hop >= 1 ? fmaf(rg, u_state[u_off], msg) : msg;
        u_state[u_off] = u_next;
        if (s >= 1) {
            size_t w_off = (size_t(b) * (kDspine2Block - 1) + (s - 1)) * kDspine2SpineDim +
                           size_t(h) * D + d;
            u_write_bf16[w_off] = bf16(u_next);
        }
    }
}

__global__ void k_dspine2_spine_write_lift(uint16_t *streams, const uint16_t *h_pre,
                                           const float *hc24, const uint16_t *w_out,
                                           float write_scale) {
    __shared__ float sums[8];
    const unsigned b = blockIdx.x, s = blockIdx.y + 1, t = threadIdx.x;
    const unsigned row = b * kDspine2Block + s;
    const uint16_t *hp = h_pre + size_t(row) * kHidden;
    const uint16_t *wo = w_out + (size_t(b) * (kDspine2Block - 1) + (s - 1)) * kHidden;
    const float *pm = hc24 + size_t(row) * 24;
    float ss = 0.f;
    for (unsigned d = t; d < kHidden; d += 256) {
        float v = expand(hp[d]);
        ss = fmaf(v, v, ss);
    }
    const float rms_h = sqrtf(fmaxf(block_sum(ss, sums) / float(kHidden), 1e-6f));
    const float denom = fmaxf(pm[0] + pm[1] + pm[2] + pm[3], 1e-6f);
    const float inv_denom = 1.f / denom;
    uint16_t *st = streams + size_t(row) * kHcDim;
    for (unsigned d = t; d < kHidden; d += 256) {
        float hp_f = expand(hp[d]);
        uint16_t delta_b = bf16(rms_h * write_scale * expand(wo[d]));
        uint16_t hpost_b = bf16(hp_f + expand(delta_b));
        float actual_delta = (expand(hpost_b) - hp_f) * inv_denom;
#pragma unroll
        for (unsigned k = 0; k < kHcMult; ++k)
            st[k * kHidden + d] = bf16(expand(st[k * kHidden + d]) + actual_delta);
    }
}

__global__ void k_dspine2_tail_hoist_norm(const uint16_t *h_base, const uint16_t *tail_h_norm_w,
                                          uint16_t *hn_out, float *rms_base_out) {
    __shared__ float sums[8];
    const unsigned b = blockIdx.x, s = blockIdx.y, t = threadIdx.x;
    const uint16_t *src = h_base + (size_t(b) * kDspine2Block + (s + 1)) * kHidden;
    uint16_t *dst = hn_out + (size_t(b) * (kDspine2Block - 1) + s) * kHidden;
    float ss = 0.f;
    for (unsigned d = t; d < kHidden; d += 256) {
        float v = expand(src[d]);
        ss = fmaf(v, v, ss);
    }
    float mean_sq = block_sum(ss, sums) / float(kHidden);
    if (!t) rms_base_out[b * (kDspine2Block - 1) + s] = sqrtf(fmaxf(mean_sq, 1e-8f));
    float inv = rsqrtf(mean_sq + kDspine2BridgeEps);
    for (unsigned d = t; d < kHidden; d += 256)
        dst[d] = bf16(expand(src[d]) * inv * expand(tail_h_norm_w[d]));
}

__global__ void k_dspine2_embed_from_core(const uint16_t *core_embed_rep,
                                          Dspine2PrevToks anchor_core_idx, uint32_t mask_core_idx,
                                          uint16_t *x_blocks, uint16_t *anchor_embeds,
                                          uint32_t *err) {
    const unsigned b = blockIdx.y, slot = blockIdx.x;
    const uint32_t cidx = slot == 0u ? anchor_core_idx.tok[b] : mask_core_idx;
    if (cidx >= kDspine2CoreK) {
        if (!threadIdx.x) hm::reject(err, HM_INVALID_ARGUMENT);
        return;
    }
    const uint4 *src = reinterpret_cast<const uint4 *>(core_embed_rep + size_t(cidx) * kHidden);
    uint4 *dst =
        reinterpret_cast<uint4 *>(x_blocks + (size_t(b) * kDspine2Block + slot) * kHidden);
    uint4 *anc =
        slot == 0u ? reinterpret_cast<uint4 *>(anchor_embeds + size_t(b) * kHidden) : nullptr;
    constexpr unsigned vecs = kHidden / 8u;
    for (unsigned i = threadIdx.x; i < vecs; i += 256u) {
        uint4 v = src[i];
        dst[i] = v;
        if (anc) anc[i] = v;
    }
}

__global__ void k_dspine2_scatter_bf16_rows(const uint16_t *src_chunk,
                                            const uint32_t *src_dst_pairs, uint16_t *dst_table,
                                            uint32_t *err) {
    const unsigned idx = blockIdx.x;
    const uint32_t packed = src_dst_pairs[idx];
    const uint32_t src_row = packed & 0xffffu;
    const uint32_t dst_row = packed >> 16;
    if (dst_row >= kDspine2CoreK) {
        if (!threadIdx.x) hm::reject(err, HM_INVALID_ARGUMENT);
        return;
    }
    const uint4 *src = reinterpret_cast<const uint4 *>(src_chunk + size_t(src_row) * kHidden);
    uint4 *out = reinterpret_cast<uint4 *>(dst_table + size_t(dst_row) * kHidden);
    constexpr unsigned vecs = kHidden / 8u;
    for (unsigned i = threadIdx.x; i < vecs; i += 256u) out[i] = src[i];
}

__global__ void k_dspine2_tail_step_act(const uint16_t *tail_gu_e_cache,
                                        Dspine2PrevToks prev_tokens, const uint16_t *gh_all,
                                        const uint16_t *uh_all, uint32_t slot,
                                        uint32_t local_inter, uint16_t *act_out, uint32_t *err) {
    const unsigned b = blockIdx.x;
    const uint32_t tok = prev_tokens.tok[b];
    if (tok >= uint32_t(kVocab)) {
        if (!threadIdx.x) hm::reject(err, HM_INVALID_ARGUMENT);
        return;
    }
    const uint16_t *ge = tail_gu_e_cache + size_t(tok) * (2u * local_inter);
    const uint16_t *ue = ge + local_inter;
    const size_t h_off = (size_t(b) * (kDspine2Block - 1) + slot) * local_inter;
    const uint16_t *gh = gh_all + h_off;
    const uint16_t *uh = uh_all + h_off;
    uint16_t *dst = act_out + size_t(b) * local_inter;
    for (unsigned c = threadIdx.x; c < local_inter; c += 256) {
        float g = expand(bf16(expand(gh[c]) + expand(ge[c])));
        float u = expand(bf16(expand(uh[c]) + expand(ue[c])));
        dst[c] = bf16((g / (1.f + expf(-g))) * u);
    }
}

__global__ void k_dspine2_tail_rms_align(const uint16_t *h_base, const uint16_t *down_out,
                                         float tail_scale1, const float *rms_all, uint32_t slot,
                                         uint16_t *h_corr_out) {
    __shared__ float sums[8];
    const unsigned b = blockIdx.x, t = threadIdx.x;
    const uint16_t *hb = h_base + (size_t(b) * kDspine2Block + slot) * kHidden;
    const uint16_t *dn = down_out + size_t(b) * kHidden;
    uint16_t *dst = h_corr_out + size_t(b) * kHidden;
    float ss = 0.f;
    for (unsigned d = t; d < kHidden; d += 256) {
        uint16_t m = bf16(expand(hb[d]) + tail_scale1 * expand(dn[d]));
        dst[d] = m;
        float mf = expand(m);
        ss = fmaf(mf, mf, ss);
    }
    const float rms_corr = sqrtf(fmaxf(block_sum(ss, sums) / float(kHidden), 1e-8f));
    const float scale = rms_all[size_t(b) * (kDspine2Block - 1) + (slot - 1)] / rms_corr;
    for (unsigned d = t; d < kHidden; d += 256) dst[d] = bf16(expand(dst[d]) * scale);
}

__global__ void k_dspine2_gather_head_rows(const uint16_t *raw, hm_zip3 packed, uint32_t local_rows,
                                           uint32_t cols, uint32_t row_off,
                                           const uint32_t *global_ids, uint16_t *out) {
    const unsigned r = blockIdx.x;
    const uint32_t gid = global_ids[r];
    uint16_t *dst = out + size_t(r) * cols;
    if (gid < row_off || gid >= row_off + local_rows) {
        for (unsigned c = threadIdx.x; c < cols; c += 256) dst[c] = 0;
        return;
    }
    const uint32_t local_r = gid - row_off;
    if (!packed.sign_mantissa) {
        const uint16_t *src = raw + size_t(local_r) * cols;
        for (unsigned c = threadIdx.x; c < cols; c += 256) dst[c] = src[c];
        return;
    }
    for (unsigned c = threadIdx.x; c < cols; c += 256) {
        size_t i = size_t(local_r) * cols + c, block = i / 32;
        unsigned lane = i % 32, bit = 1u << lane;
        const auto *plane = packed.planes + 3 * block;
        unsigned code = ((plane[0] >> lane) & 1) | (((plane[1] >> lane) & 1) << 1) |
                        (((plane[2] >> lane) & 1) << 2);
        unsigned exponent = packed.first + code;
        if (code == 7) {
            unsigned mask = plane[0] & plane[1] & plane[2];
            exponent = packed.exponents[packed.prefix[block] + __popc(mask & (bit - 1))];
        }
        unsigned sm = packed.sign_mantissa[i];
        dst[c] = uint16_t(((sm & 0x80) << 8) | (exponent << 7) | (sm & 0x7f));
    }
}

__global__ void k_dspine2_unzip_cols(const uint16_t *raw, hm_zip3 packed, uint32_t total_cols,
                                     uint32_t col_start, uint32_t cols_out, uint16_t *out) {
    const unsigned r = blockIdx.x;
    uint16_t *dst = out + size_t(r) * cols_out;
    if (!packed.sign_mantissa) {
        const uint16_t *src = raw + size_t(r) * total_cols + col_start;
        for (unsigned c = threadIdx.x; c < cols_out; c += 256) dst[c] = src[c];
        return;
    }
    for (unsigned c = threadIdx.x; c < cols_out; c += 256) {
        size_t i = size_t(r) * total_cols + col_start + c, block = i / 32;
        unsigned lane = i % 32, bit = 1u << lane;
        const auto *plane = packed.planes + 3 * block;
        unsigned code = ((plane[0] >> lane) & 1) | (((plane[1] >> lane) & 1) << 1) |
                        (((plane[2] >> lane) & 1) << 2);
        unsigned exponent = packed.first + code;
        if (code == 7) {
            unsigned mask = plane[0] & plane[1] & plane[2];
            exponent = packed.exponents[packed.prefix[block] + __popc(mask & (bit - 1))];
        }
        unsigned sm = packed.sign_mantissa[i];
        dst[c] = uint16_t(((sm & 0x80) << 8) | (exponent << 7) | (sm & 0x7f));
    }
}

__global__ void k_dspine2_interleave_gu(const uint16_t *g_in, const uint16_t *u_in, uint16_t *dst,
                                        uint32_t inter) {
    const unsigned r = blockIdx.x;
    const uint16_t *g = g_in + size_t(r) * inter;
    const uint16_t *u = u_in + size_t(r) * inter;
    uint16_t *o = dst + size_t(r) * (2u * inter);
    for (unsigned c = threadIdx.x; c < inter; c += 256) {
        o[c] = g[c];
        o[inter + c] = u[c];
    }
}

template <bool Packed>
__device__ __forceinline__ float dspine2_cand_dot(const hm::ZipStrip *xb, const uint16_t *raw,
                                                  hm_zip3 packed, unsigned col, unsigned lane,
                                                  unsigned q) {
    constexpr unsigned groups = kHidden / 8;
    const unsigned shift = (col * 8u) % groups;
    auto gidx = [&](unsigned step) {
        unsigned g = step + shift;
        return g >= groups ? g - groups : g;
    };
    float sums[4]{};
    if constexpr (Packed) {
        const hm::ZipRow zr = hm::zip_row(packed, col, kHidden, q);
        const size_t offset = size_t(q) * 8u;
        hm::ZipLoad s0 = lane < groups ? hm::fetch8_row<hm::bench::Load::normal>(zr, gidx(lane))
                                       : hm::ZipLoad{};
        hm::ZipLoad next =
            lane + 32u < groups ? hm::fetch8_row<hm::bench::Load::normal>(zr, gidx(lane + 32u))
                                : hm::ZipLoad{};
        struct ZipCur {
            unsigned a, b, c;
            uint64_t sm, esc;
        } cur{};
        if (lane < groups) {
            hm::ZipBlock p0 = hm::zip_quad_block(s0.word);
            unsigned h0 = 0;
            cur = {p0.a, p0.b, p0.c, s0.sm, hm::load_escapes(packed, p0, offset, h0)};
        }
        for (unsigned step = lane; step < groups; step += 32u) {
            hm::ZipStrip v = hm::unzip8_core(packed, cur.a, cur.b, cur.c, offset, cur.sm, cur.esc);
            hm::ZipBlock pn{};
            uint64_t en = 0;
            hm::ZipLoad next2{};
            if (step + 32u < groups) {
                pn = hm::zip_quad_block(next.word);
                unsigned hn = 0;
                en = hm::load_escapes(packed, pn, offset, hn);
                if (step + 64u < groups)
                    next2 = hm::fetch8_row<hm::bench::Load::normal>(zr, gidx(step + 64u));
            }
            const unsigned g = gidx(step);
            hm::ZipStrip a;
            __builtin_memcpy(&a, __builtin_assume_aligned(xb + g, 16), sizeof(a));
            hm::dense_accumulate(sums, v, a);
            cur = {pn.a, pn.b, pn.c, next.sm, en};
            next = next2;
        }
    } else {
        const hm::ZipStrip *wr = reinterpret_cast<const hm::ZipStrip *>(raw + size_t(col) * kHidden);
        for (unsigned step = lane; step < groups; step += 32u) {
            const unsigned g = gidx(step);
            hm::ZipStrip v = wr[g];
            hm::ZipStrip a;
            __builtin_memcpy(&a, __builtin_assume_aligned(xb + g, 16), sizeof(a));
            hm::dense_accumulate(sums, v, a);
        }
    }
    return hm::sum_wave(hm::dense_sum(sums));
}

template <bool Packed>
__global__ void k_dspine2_cand_score_shard(const hm::ZipStrip *x, const uint16_t *raw,
                                           hm_zip3 packed, const uint32_t *cand_ids,
                                           uint32_t k_cand, uint32_t head_off, uint32_t head_rows,
                                           float *scores_out, uint32_t *err) {
    const unsigned wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned c = blockIdx.x * 4 + wave;
    const unsigned b = blockIdx.y;
    if (c >= k_cand) return;
    const uint32_t gid = cand_ids[size_t(b) * k_cand + c];
    if (gid >= uint32_t(kVocab)) {
        if (!lane) scores_out[size_t(b) * k_cand + c] = -INFINITY;
        return;
    }
    if (gid < head_off || gid >= head_off + head_rows) {
        if (!lane) scores_out[size_t(b) * k_cand + c] = 0.f;
        return;
    }
    constexpr unsigned groups = kHidden / 8;
    const float dot =
        dspine2_cand_dot<Packed>(x + size_t(b) * groups, raw, packed, gid - head_off, lane,
                                 threadIdx.x & 3u);
    if (!lane) {
        if (!isfinite(dot)) hm::reject(err);
        scores_out[size_t(b) * k_cand + c] = dot;
    }
}
} // namespace

static thread_local hipStream_t g_stream = nullptr;
static thread_local uint32_t *g_err = nullptr;

bool signal_seq(void *stream, uint64_t *flag, uint64_t seq) {
    k_signal_seq<<<1,1,0,static_cast<hipStream_t>(stream)>>>(flag,seq);
    return hipGetLastError() == hipSuccess;
}

bool wait_flag(void *stream, const uint64_t *flag, uint64_t seq, uint32_t *device_error) {
    k_wait_flag<<<1,1,0,static_cast<hipStream_t>(stream)>>>(flag,seq,device_error);
    return hipGetLastError() == hipSuccess;
}

void set_ctx(void *stream, uint32_t *device_error) {
    g_stream = static_cast<hipStream_t>(stream);
    g_err = device_error;
}

void dfly_norm(const uint16_t *x, const uint16_t *w, uint16_t *out, uint32_t rows,
               CorrectionRows limits) {
    k_dfly_norm<<<rows, 256, 0, g_stream>>>(x, w, out, limits);
}
hm_engine_status_t dense_rows(const TensorRef &w, const uint16_t *x, unsigned rows, void *out,
                              hm_dtype_t dtype, const unsigned *ids, unsigned count) {
    if (!rows || !w.rows || !w.cols || w.cols%32 || !w.ptr || !out || !x || (ids && !count))
        return HM_ENGINE_E_INVALID;
    if (!ids) count = w.rows;
    auto launch = [&]<unsigned Rows, bool Packed>() {
        dim3 grid((count+3)/4,(rows+Rows-1)/Rows);
        k_dense_rows<Rows,Packed><<<grid,128,0,g_stream>>>(reinterpret_cast<const hm::ZipStrip *>(x),
            reinterpret_cast<const uint16_t *>(w.ptr),w.zip3,ids,count,rows,w.rows,w.cols,out,dtype,g_err);
    };
    if (ids) {
        if (w.is_zip3) launch.template operator()<1,true>();
        else launch.template operator()<1,false>();
    } else {
        if (w.is_zip3) launch.template operator()<8,true>();
        else launch.template operator()<8,false>();
    }
    return hipGetLastError() == hipSuccess ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
}
void dfly_prepare(Engine &e, const DflyBatch &batch) {
    k_dfly_prepare<<<batch.size,32,0,g_stream>>>(batch,e.group_start_dev,e.group_last_dev);
}
void dfly_anchors(Engine &e, const DflyBatch &batch) {
    auto &w = *e.w.dfly;
    k_dfly_anchors<<<dim3(batch.size,3),256,0,g_stream>>>(batch,e.x_norm,
        reinterpret_cast<const uint16_t *>(w.embed_norm.ptr),reinterpret_cast<const uint16_t *>(w.enorm.ptr),
        reinterpret_cast<const uint16_t *>(w.hnorm.ptr),e.ffn_out_x);
}
void dfly_fuse(Engine &e, const DflyBatch &batch, const uint16_t *projection) {
    k_dfly_fuse<<<dim3(kHidden/256,batch.size),256,0,g_stream>>>(batch,e.x_norm,
        reinterpret_cast<const uint16_t *>(e.w.dfly->gate.ptr),projection);
}
void dfly_combine(Engine &e, const uint16_t *result, unsigned live, unsigned slot) {
    k_dfly_combine<<<dim3(kHidden/256,live),256,0,g_stream>>>(e.x_norm,result,e.ffn_out_x,slot);
}
void dfly_pre_norm(const uint16_t *x, const float *pre, const uint16_t *weight, uint16_t *out,
                   unsigned rows) {
    k_dfly_pre_norm<<<rows,256,0,g_stream>>>(x,pre,weight,out);
}
void dfly_global_kv_store(Engine &e, uint32_t slot, uint32_t rows, bool decode) {
    auto *table = decode ? e.seq_page_table_tmp : e.page_table_dev + size_t(slot)*kPageTableStride;
    k_dfly_global_kv_store<<<rows, 32, 0, g_stream>>>(e.dfly_global_kv, e.dfly_kv_page_cap,
        table, e.group_last_dev, e.comp_latent);
}
void dfly_context(Engine &e, const SeqState &s, uint32_t stage, uint32_t pos) {
    DflyBatch batch{};
    batch.add({0,1,0,unsigned(s.slot),pos},nullptr,s.dfly_prev_valid ? s.dfly_prev_topk : nullptr);
    dfly_context(e,batch,stage);
}
void dfly_context(Engine &e, const DflyBatch &batch, unsigned stage) {
    static_assert(size_t(kDflySlots)*draft_width*kHeadDim*2 <= kAttnKvBytes);
    static_assert(size_t(kDflySlots)*kDflyRows*draft_width*4 <= kAttnIdxBatchBytes);
    k_dfly_context<<<dim3(draft_width,batch.size),256,0,g_stream>>>(batch,stage,e.dfly_window,
        e.kv_pages,e.page_table_dev,e.kv_page_slot_count,e.dfly_global_kv,e.dfly_kv_page_cap,
        e.kv_full,e.attn_kv,e.attn_idx_batch,g_err);
}
hm_engine_status_t dfly_project(Engine &e, const uint16_t *input, int slot,
                                unsigned live, unsigned sequences, CorrectionRows limits) {
    const auto &w = *e.w.dfly;
    const auto &l = w.correction;
    auto matrix = [](const TensorRef &t, uint16_t *dest) {
        return Projection{reinterpret_cast<const uint16_t *>(t.ptr), t.zip3, dest};
    };
    unsigned j = slot < 0 ? 0 : unsigned(slot);
    unsigned width = kKVDim + kQLora + 2*w.gate_proj.rows + l.local_heads;
    // Four accumulators per lane remain live across correction depths.
    // Grouped MoE storage is idle after the last backbone reduction.
    if (!live || live > sequences || sequences > kDflySlots || j >= kDflyRows ||
        width%4 || !e.moe_grouped_scratch ||
        dfly_partial_bytes(sequences,width) > e.moe_grouped_scratch_bytes)
        return HM_ENGINE_E_CAPACITY;
    Correction p{matrix(l.wkv, e.kv_full+j*sequences*kKVDim), matrix(l.wq_a, e.qr_full),
                 matrix(w.gate_proj, e.comp_in), matrix(w.up_proj, e.comp_in+w.gate_proj.rows),
                 matrix(w.block_gate, e.comp_key), w.gate_proj.rows, width};
    auto *x = reinterpret_cast<const hm::ZipStrip *>(input);
    auto *partial = reinterpret_cast<Fl4 *>(e.moe_grouped_scratch);
    // Retain the six-row stride and the original reduction order. The
    // all-K=1 case needs only the anchor KV and one correction row.
    dim3 grid((slot == 0 ? kKVDim : width)/4,live);
    if (slot >= 0)
        k_dfly_project<1><<<grid,128,0,g_stream>>>(p,x,partial,j,g_err,limits);
    else if (!limits.live)
        k_dfly_project<2><<<grid,128,0,g_stream>>>(p,x,partial,j,g_err,limits);
    else if (limits.live == UINT32_MAX)
        k_dfly_project<kDflyRows><<<grid,128,0,g_stream>>>(p,x,partial,j,g_err,limits);
    else
        k_dfly_project<kDflyRows,true><<<grid,128,0,g_stream>>>(p,x,partial,j,g_err,limits);
    return hipGetLastError() == hipSuccess ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
}
void dfly_attention(Engine &e, const ModelWeights::LayerW &l, uint32_t pos, unsigned sequences) {
    unsigned n = kDflyRows*l.local_heads;
    auto *scores = e.comp_gate_f32;
    static_assert(size_t(kDflySlots)*kDflyRows*24*draft_width <= size_t(kMaxRows)*kKVDim);
    k_dfly_scores<false><<<dim3(16,n,sequences),128,0,g_stream>>>(
        e.q_buf,e.attn_kv,e.attn_idx_batch,nullptr,nullptr,0,scores,sequences);
    k_dfly_normalize<false><<<dim3(n,sequences),256,0,g_stream>>>(
        scores,reinterpret_cast<const float *>(l.sink.ptr),nullptr,0,l.local_heads);
    k_dfly_correction<false><<<dim3(4,n,sequences),64,0,g_stream>>>(
        e.q_buf,e.attn_kv,e.attn_idx_batch,nullptr,nullptr,scores,nullptr,0,pos,l.local_heads,
        sequences > 1 ? e.group_last_dev : nullptr,sequences);
}
void dfly_correction(Engine &e, uint32_t slot, uint32_t pos, const uint16_t *gate,
                     unsigned live, unsigned sequences) {
    const auto &w = *e.w.dfly;
    unsigned heads = w.correction.local_heads;
    auto *scores = e.comp_gate_f32;
    k_dfly_scores<true><<<dim3(16,heads,live),128,0,g_stream>>>(e.q_buf,e.attn_kv,e.attn_idx_batch,
        e.kv_full,reinterpret_cast<const float *>(w.rel_bias.ptr),slot,scores,sequences);
    k_dfly_normalize<true><<<dim3(heads,live),256,0,g_stream>>>(scores,
        reinterpret_cast<const float *>(w.correction.sink.ptr),
        reinterpret_cast<const float *>(w.block_sink.ptr),slot,heads);
    k_dfly_correction<true><<<dim3(4,heads,live),64,0,g_stream>>>(
        e.q_buf,e.attn_kv,e.attn_idx_batch,e.kv_full,gate,scores,
        reinterpret_cast<const float *>(w.gate_bias.ptr),slot,pos,heads,
        sequences > 1 ? e.group_last_dev : nullptr,sequences);
}
void dfly_shortlist(const float *logits, uint32_t n, uint32_t k, uint32_t *ids, unsigned rows) {
    k_shortlist<<<rows,256,0,g_stream>>>(logits,n,k,ids,g_err);
}
void dspine2_union_l32_l36(const int32_t *l36, const int32_t *l32, int32_t *out, uint32_t count) {
    if (count) k_dspine2_union_l32_l36<<<count, 256, 0, g_stream>>>(l36, l32, out);
}
void dspine2_aux_norm_cat(const uint16_t *aux, const uint16_t *w0, const uint16_t *w1,
                          const uint16_t *w2, const uint16_t *w3, uint16_t *out, uint32_t rows) {
    if (rows)
        k_dspine2_aux_norm_cat<<<dim3(rows, kDspine2AuxLayers), 256, 0, g_stream>>>(
            aux, w0, w1, w2, w3, out);
}
void dspine2_silu_sigmoid_mul(const uint16_t *a_in, const uint16_t *g_in, const uint16_t *g_bias,
                              uint16_t *out, uint32_t rows, uint32_t cols) {
    if (rows && cols)
        k_dspine2_silu_sigmoid_mul<<<rows, 256, 0, g_stream>>>(a_in, g_in, g_bias, out, cols);
}
void dspine2_swa_residual_scatter(uint16_t *ring, const uint8_t *target_win_ring,
                                  const uint16_t *swa_kv, const uint16_t *swa_kv_norm,
                                  const uint16_t *swa_gate, const uint32_t *positions,
                                  uint32_t rows) {
    if (rows)
        k_dspine2_swa_residual_scatter<<<rows, 256, 0, g_stream>>>(
            ring, target_win_ring, swa_kv, swa_kv_norm, swa_gate, positions, g_err);
}
void dspine2_prepare(Engine &e, const Dspine2Batch &batch) {
    if (batch.size)
        k_dspine2_prepare<<<batch.size, 32, 0, g_stream>>>(batch, e.group_start_dev, e.group_last_dev);
}
void dspine2_embed_from_core(const uint16_t *core_embed_rep, Dspine2PrevToks anchor_core_idx,
                             uint32_t mask_core_idx, uint32_t bs, uint16_t *x_blocks,
                             uint16_t *anchor_embeds) {
    if (bs)
        k_dspine2_embed_from_core<<<dim3(kDspine2Block, bs), 256, 0, g_stream>>>(
            core_embed_rep, anchor_core_idx, mask_core_idx, x_blocks, anchor_embeds, g_err);
}
void dspine2_scatter_bf16_rows(const uint16_t *src_chunk, const uint32_t *src_dst_pairs,
                               uint32_t count, uint16_t *dst_table) {
    if (count)
        k_dspine2_scatter_bf16_rows<<<count, 256, 0, g_stream>>>(src_chunk, src_dst_pairs,
                                                                 dst_table, g_err);
}
void dspine2_entry_norm_cat(const Dspine2Batch &batch, const uint16_t *x_blocks,
                            const uint16_t *mtp_enorm, const uint16_t *mtp_hnorm,
                            const uint16_t *ctx_enorm, const uint16_t *ctx_hnorm,
                            uint16_t *mtp_eh_out, uint16_t *ctx_eh_out, float *raw_slot0_rms) {
    if (batch.size)
        k_dspine2_entry_norm_cat<<<dim3(batch.size, 2), 256, 0, g_stream>>>(
            batch, x_blocks, mtp_enorm, mtp_hnorm, ctx_enorm, ctx_hnorm, mtp_eh_out, ctx_eh_out,
            raw_slot0_rms);
}
void dspine2_entry_finish(const Dspine2Batch &batch, uint16_t *x_blocks,
                          const uint16_t *mtp_delta, const uint16_t *mtp_gate,
                          const uint16_t *slot_embed, const uint16_t *ctx_deltas,
                          const float *raw_slot0_rms, uint16_t *hc_out) {
    if (batch.size)
        k_dspine2_entry_finish<<<batch.size, 256, 0, g_stream>>>(
            batch, x_blocks, mtp_delta, mtp_gate, slot_embed, ctx_deltas, raw_slot0_rms, hc_out);
}
void dspine2_context(Engine &e, const Dspine2Batch &batch, unsigned stage) {
    static_assert(size_t(kDspine2Slots) * kDspine2ContextWidth * kHeadDim * 2 <= kAttnKvBytes);
    static_assert(size_t(kDspine2Slots) * kDspine2ContextWidth * 4 <= kAttnIdxBatchBytes);
    if (batch.size) {
        const unsigned blocks_x =
            stage == 0u ? kDspine2ContextWidth : (kWindow + kDspine2Block);
        k_dspine2_context<<<dim3(blocks_x, batch.size), 256, 0, g_stream>>>(
            batch, stage, e.dfly_window, e.kv_pages, e.page_table_dev, e.kv_page_slot_count,
            e.dfly_global_kv, e.dfly_kv_page_cap, e.kv_full, e.attn_kv, e.attn_idx_batch, g_err);
    }
}
void dspine2_attention(Engine &e, const ModelWeights::LayerW &l, const Dspine2Batch &batch) {
    const unsigned n = kDspine2Block * l.local_heads;
    const unsigned n_grp = n / 4u;
    float *scores = e.tmp_f32;
    static_assert(size_t(kDspine2Slots) * kDspine2Block * 24 * kDspine2ContextWidth * sizeof(float) <=
                  kTmpF32Bytes);
    k_dspine2_scores<<<dim3(16, n_grp, batch.size), 128, 0, g_stream>>>(
        e.q_buf, e.attn_kv, e.attn_idx_batch, l.local_heads, scores);
    k_dspine2_normalize<<<dim3(n, batch.size), 256, 0, g_stream>>>(
        scores, reinterpret_cast<const float *>(l.sink.ptr), l.local_heads);
    k_dspine2_attn_out<<<dim3(4, n_grp, batch.size), 64, 0, g_stream>>>(
        e.q_buf, e.attn_kv, e.attn_idx_batch, scores, l.local_heads, e.group_last_dev);
}
void dspine2_hc_collapse(const uint16_t *streams, const float *hc24, uint16_t *out, uint32_t rows) {
    if (rows) k_dspine2_hc_collapse<<<rows, 256, 0, g_stream>>>(streams, hc24, out);
}
void dspine2_silu_mul_unclipped(const uint16_t *gate, const uint16_t *up, uint16_t *out,
                                uint32_t rows, uint32_t cols) {
    if (rows && cols)
        k_dspine2_silu_mul_unclipped<<<rows, 256, 0, g_stream>>>(gate, up, out, cols);
}
void dspine2_silu_bf16(const uint16_t *in, uint16_t *out, size_t n) {
    if (n) k_dspine2_silu_bf16<<<(n + 255) / 256, 256, 0, g_stream>>>(in, out, n);
}
void dspine2_spine_res_add(const uint16_t *hn_s, const uint16_t *up_out, float res_scale,
                           uint16_t *h_q, uint32_t rows) {
    if (rows) k_dspine2_spine_res_add<<<rows, 256, 0, g_stream>>>(hn_s, up_out, res_scale, h_q);
}
void dspine2_topk_local(const float *logits, uint32_t rows, uint32_t n_local, uint32_t col_off,
                        uint32_t k, uint32_t *ids_out, float *vals_out) {
    if (rows && n_local && k)
        k_dspine2_topk_local<<<rows, 256, 0, g_stream>>>(logits, n_local, col_off, k, ids_out,
                                                         vals_out, g_err);
}
void dspine2_spine_soft_embed(const uint32_t *top16_core_idx, const float *top16_vals,
                              const uint16_t *core_embed_rep, const uint16_t *anchor_embeds,
                              float beta, const uint16_t *emb_norm_w, uint16_t *en_out,
                              uint32_t bs) {
    if (bs)
        k_dspine2_spine_soft_embed<<<dim3(bs, kDspine2Block), 256, 0, g_stream>>>(
            top16_core_idx, top16_vals, core_embed_rep, anchor_embeds, beta, emb_norm_w, en_out,
            g_err);
}
void dspine2_spine_alibi_recur(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                               float *u_state, const float *rec_gate_sig, uint32_t bs,
                               uint32_t hop, uint16_t *u_write_bf16) {
    if (bs)
        k_dspine2_spine_alibi_recur<<<dim3(bs, kDspine2SpineHeads),
                                      kDspine2SpineDim / kDspine2SpineHeads, 0, g_stream>>>(
            q, k, v, u_state, rec_gate_sig, hop, u_write_bf16);
}
void dspine2_spine_write_lift(uint16_t *streams, const uint16_t *h_pre, const float *hc24,
                              const uint16_t *w_out, float write_scale, uint32_t bs) {
    if (bs)
        k_dspine2_spine_write_lift<<<dim3(bs, kDspine2Block - 1), 256, 0, g_stream>>>(
            streams, h_pre, hc24, w_out, write_scale);
}
void dspine2_tail_hoist_norm(const uint16_t *h_base, const uint16_t *tail_h_norm_w,
                             uint16_t *hn_out, float *rms_base_out, uint32_t bs) {
    if (bs)
        k_dspine2_tail_hoist_norm<<<dim3(bs, kDspine2Block - 1), 256, 0, g_stream>>>(
            h_base, tail_h_norm_w, hn_out, rms_base_out);
}
void dspine2_tail_step_act(const uint16_t *tail_gu_e_cache, Dspine2PrevToks prev_tokens,
                           const uint16_t *gh_all, const uint16_t *uh_all, uint32_t slot,
                           uint32_t local_inter, uint16_t *act_out, uint32_t bs) {
    if (bs && local_inter)
        k_dspine2_tail_step_act<<<bs, 256, 0, g_stream>>>(
            tail_gu_e_cache, prev_tokens, gh_all, uh_all, slot, local_inter, act_out, g_err);
}
void dspine2_tail_rms_align(const uint16_t *h_base, const uint16_t *down_out,
                            float tail_scale1, const float *rms_all, uint32_t slot,
                            uint16_t *h_corr_out, uint32_t bs) {
    if (bs)
        k_dspine2_tail_rms_align<<<bs, 256, 0, g_stream>>>(
            h_base, down_out, tail_scale1, rms_all, slot, h_corr_out);
}
void dspine2_gather_head_rows(const TensorRef &w, const uint32_t *global_ids, uint32_t count,
                              uint32_t row_off, uint16_t *out) {
    if (count && w.rows && w.cols)
        k_dspine2_gather_head_rows<<<count, 256, 0, g_stream>>>(
            reinterpret_cast<const uint16_t *>(w.ptr), w.zip3, w.rows, w.cols, row_off,
            global_ids, out);
}
void dspine2_unzip_cols(const TensorRef &w, uint32_t col_start, uint32_t cols_out, uint16_t *out) {
    if (w.rows && cols_out)
        k_dspine2_unzip_cols<<<w.rows, 256, 0, g_stream>>>(
            reinterpret_cast<const uint16_t *>(w.ptr), w.zip3, w.cols, col_start, cols_out, out);
}
void dspine2_interleave_gu(const uint16_t *g_in, const uint16_t *u_in, uint16_t *dst,
                           uint32_t rows, uint32_t inter) {
    if (rows && inter) k_dspine2_interleave_gu<<<rows, 256, 0, g_stream>>>(g_in, u_in, dst, inter);
}
hm_engine_status_t dspine2_cand_score_shard(const TensorRef &head, const uint16_t *h_corr,
                                            const uint32_t *cand_ids, uint32_t bs, uint32_t k_cand,
                                            uint32_t head_off, uint32_t head_rows,
                                            float *scores_out) {
    if (!bs || !k_cand || !head_rows || !head.ptr || !h_corr || !cand_ids || !scores_out)
        return HM_ENGINE_E_INVALID;
    dim3 grid((k_cand + 3u) / 4u, bs);
    if (head.is_zip3)
        k_dspine2_cand_score_shard<true><<<grid, 128, 0, g_stream>>>(
            reinterpret_cast<const hm::ZipStrip *>(h_corr), nullptr, head.zip3, cand_ids, k_cand,
            head_off, head_rows, scores_out, g_err);
    else
        k_dspine2_cand_score_shard<false><<<grid, 128, 0, g_stream>>>(
            reinterpret_cast<const hm::ZipStrip *>(h_corr),
            reinterpret_cast<const uint16_t *>(head.ptr), head.zip3, cand_ids, k_cand, head_off,
            head_rows, scores_out, g_err);
    return hipGetLastError() == hipSuccess ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
}

/* ------------------------- NemoChonk kernels ---------------------------- */
namespace {
template <uint32_t Mask>
__device__ __forceinline__ float n_warp_dpp_stage(float v) {
    if constexpr (Mask == 1u) {
        asm("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2]" : "=v"(v) : "v"(v));
    } else if constexpr (Mask == 2u) {
        asm("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1]" : "=v"(v) : "v"(v));
    } else if constexpr (Mask == 7u) {
        asm("v_add_f32_dpp %0, %1, %1 row_half_mirror" : "=v"(v) : "v"(v));
    } else if constexpr (Mask == 8u) {
        asm("v_add_f32_dpp %0, %1, %1 row_ror:8" : "=v"(v) : "v"(v));
    } else {
        static_assert(Mask == 16u, "unsupported wave32 DPP stage");
        uint32_t u = bits(v);
        u = __builtin_amdgcn_ds_swizzle(u, 0x401fu);
        return v + real(u);
    }
    return v;
}
// Pinned llama.cpp HIP wave32 warp_reduce_sum order. All 32 lanes of the
// wave must participate in these DPP/SWIZZLE exchanges.
__device__ __forceinline__ float n_warp_sum(float v) {
    v = n_warp_dpp_stage<nemo::kWarpSum32DppLaneXor[0]>(v);
    v = n_warp_dpp_stage<nemo::kWarpSum32DppLaneXor[1]>(v);
    v = n_warp_dpp_stage<nemo::kWarpSum32DppLaneXor[2]>(v);
    v = n_warp_dpp_stage<nemo::kWarpSum32DppLaneXor[3]>(v);
    return n_warp_dpp_stage<nemo::kWarpSum32DppLaneXor[4]>(v);
}
// CUDA norm.cu block_reduce<SUM, block_size> path: warp_reduce_sum<32> on
// each warp, then warp_reduce_sum<32> over warp sums with zero sentinel lanes
// (ggml-src-ggml-cuda-common-reduce.cuh:288-306).
template <uint32_t Warps>
__device__ __forceinline__ float n_block_sum_n(float v, float *sh) {
    uint32_t lane = threadIdx.x & 31u, w = threadIdx.x >> 5;
    v = n_warp_sum(v);
    if (!lane && w < Warps) sh[w] = v;
    __syncthreads();
    float s = 0.f;
    if (w == 0) {
        s = lane < Warps ? sh[lane] : 0.f;
        s = n_warp_sum(s);
    }
    if (w == 0 && lane == 0) sh[0] = s;
    __syncthreads();
    return sh[0];
}
__global__ void k_nemo_f32w_mm(const float *x, const float *w, float *y, uint32_t m,
                               uint32_t n, uint32_t k) {
    uint32_t col = blockIdx.x * 4u + threadIdx.x / 32u, row = blockIdx.y;
    uint32_t lane = threadIdx.x & 31u;
    if (col >= n || row >= m) return;
    float acc = 0.f;
    const float *xr = x + size_t(row) * k;
    const float *wr = w + size_t(col) * k;
    for (uint32_t i = lane; i < k; i += 32u) acc = fmaf(xr[i], wr[i], acc);
    acc = n_warp_sum(acc);
    if (!lane) y[size_t(row) * n + col] = acc;
}
#if HM_NEMO_NANO
__global__ void k_nemo_q8_embed(const nemo::Q8Block *w, const uint32_t *tokens, float *out,
                                 uint32_t cols) {
    const uint32_t r = blockIdx.x;
    const auto *src = w + size_t(tokens[r]) * (cols / 32);
    for (uint32_t i = threadIdx.x; i < cols; i += blockDim.x)
        out[size_t(r) * cols + i] = nemo::q8_value(src, i);
}
#endif

#if HM_NEMO_NANO
// A wave owns eight rows by four columns. Share each input across all four
// columns and each weight across eight rows. Lanes and block order are
// identical to the one-row calculation, including the final wave sum.
template <uint32_t Depth, class Weight>
__global__ void k_nemo_prompt(const float *x, const Weight *w, float *y,
                              uint32_t n, uint32_t width, uint32_t stride) {
    const uint32_t k = Depth ? Depth : width;
    const uint32_t col = (blockIdx.x * 4u + threadIdx.x / 32u) * 4u;
    if (col >= n) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.y * 8u;
    const uint32_t blocks = k / 32u;
    float acc[4][8] = {};
    const auto *src = x + size_t(row) * k;
    constexpr bool raw = std::is_same_v<Weight, float>;
    const auto *weight = w + size_t(col) * (raw ? k : blocks);
#pragma unroll 2
    for (uint32_t b = 0; b < blocks; ++b) {
        float in[8], v[4];
#pragma unroll
        for (unsigned r = 0; r < 8; ++r)
            in[r] = src[size_t(r) * k + lane];
#pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            if constexpr (raw) v[j] = weight[size_t(j) * k + lane];
            else v[j] = nemo::q8_block_value(weight[size_t(j) * blocks], lane);
#pragma unroll
        for (unsigned j = 0; j < 4; ++j)
#pragma unroll
            for (unsigned r = 0; r < 8; ++r)
                acc[j][r] = fmaf(in[r], v[j], acc[j][r]);
        src += 32;
        weight += raw ? 32u : 1u;
    }
#pragma unroll
    for (unsigned r = 0; r < 8; ++r) {
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) acc[j][r] = n_warp_sum(acc[j][r]);
        if (!lane) {
#pragma unroll
            for (unsigned j = 0; j < 4; ++j)
                y[size_t(row + r) * stride + col + j] = acc[j][r];
        }
    }
}
#endif
// A wave owns one output column. Reuse its packed weights across prompt
// rows while preserving the F32 FMA and wave reduction order of decode.
template <unsigned Rows>
__global__ void k_nemo_linear(const float *x, const uint8_t *w, float *y, uint32_t m,
                              uint32_t n, uint32_t k, uint32_t y_stride) {
    uint32_t col = blockIdx.x * 4u + threadIdx.x / 32u, row = blockIdx.y * Rows;
    uint32_t lane = threadIdx.x & 31u;
    if (col >= n || row >= m) return;
    float acc[Rows] = {};
#if HM_NEMO_NANO
    // Q8_0 rows are whole 32-value blocks, so b walks full blocks and lane
    // keeps its i%32 index. Unrolling only prefetches loads; each row still
    // accumulates blocks in order before the unchanged warp reduction.
    const uint32_t nb = k >> 5;
    const auto *wb = reinterpret_cast<const nemo::Q8Block *>(w) + size_t(col) * nb;
    const float *xr = x + size_t(row) * k;
    constexpr uint32_t kUnroll = Rows <= 2u ? 8u : 4u;
    uint32_t b = 0;
    for (; b + kUnroll <= nb; b += kUnroll) {
        float value[kUnroll];
#pragma unroll
        for (unsigned u = 0; u < kUnroll; ++u)
            value[u] = nemo::q8_block_value(wb[b + u], lane);
#pragma unroll
        for (unsigned u = 0; u < kUnroll; ++u)
#pragma unroll
            for (unsigned j = 0; j < Rows; ++j)
                acc[j] = fmaf(xr[size_t(j) * k + u * 32u + lane], value[u], acc[j]);
        xr += kUnroll * 32u;
    }
    for (; b < nb; ++b) {
        const float value = nemo::q8_block_value(wb[b], lane);
#pragma unroll
        for (unsigned j = 0; j < Rows; ++j)
            acc[j] = fmaf(xr[size_t(j) * k + lane], value, acc[j]);
        xr += 32u;
    }
#else
    const auto *wr = reinterpret_cast<const uint16_t *>(w) + size_t(col) * k;
    for (uint32_t i = lane; i < k; i += 32u) {
        const float value = nemo::bf16_expand(wr[i]);
#pragma unroll
        for (unsigned j = 0; j < Rows; ++j)
            acc[j] = fmaf(x[size_t(row + j) * k + i], value, acc[j]);
    }
#endif
#pragma unroll
    for (unsigned j = 0; j < Rows; ++j) {
        const float sum = n_warp_sum(acc[j]);
        if (!lane) y[size_t(row + j) * y_stride + col] = sum;
    }
}
// CUDA rms_norm_f32<float, Block, Vpt, true> (ggml-src-ggml-cuda-norm.cu:128-250,
// dispatch 562-639): float4 groups, Block threads, Vpt float4 loads per thread.
template <uint32_t Block, uint32_t Vpt>
__global__ void k_nemo_rmsnorm_f32_vec(const float *x, const float *w, float *y,
                                       uint32_t rows, uint32_t width, float eps) {
    __shared__ float sh[32];
    uint32_t r = blockIdx.x, tid = threadIdx.x;
    if (r >= rows) return;
    const float *xr = x + size_t(r) * width;
    float *yr = y + size_t(r) * width;
    const uint32_t n4 = width / 4u;
    const float4 *x4 = reinterpret_cast<const float4 *>(xr);
    const float4 *w4 = reinterpret_cast<const float4 *>(w);
    float4 *y4 = reinterpret_cast<float4 *>(yr);
    float4 xs[Vpt]{};
    float tmp = 0.f;
#pragma unroll
    for (uint32_t k = 0; k < Vpt; ++k) {
        const uint32_t i = tid + k * Block;
        if (i < n4) {
            xs[k] = x4[i];
            tmp += xs[k].x * xs[k].x + xs[k].y * xs[k].y +
                   xs[k].z * xs[k].z + xs[k].w * xs[k].w;
        }
    }
    tmp = n_block_sum_n<Block / 32u>(tmp, sh);
    const float scale = rsqrtf(nemo::rms_mean_square_f32(tmp, int(width)) + eps);
#pragma unroll
    for (uint32_t k = 0; k < Vpt; ++k) {
        const uint32_t i = tid + k * Block;
        if (i < n4) {
            const float4 m = w4[i];
            float4 r4;
            r4.x = (scale * xs[k].x) * m.x;
            r4.y = (scale * xs[k].y) * m.y;
            r4.z = (scale * xs[k].z) * m.z;
            r4.w = (scale * xs[k].w) * m.w;
            y4[i] = r4;
        }
    }
}
template <uint32_t Block>
__global__ void k_nemo_rmsnorm_f32_scalar(const float *x, const float *w, float *y,
                                          uint32_t rows, uint32_t width, float eps) {
    __shared__ float sh[32];
    uint32_t r = blockIdx.x, tid = threadIdx.x;
    if (r >= rows) return;
    const float *xr = x + size_t(r) * width;
    float *yr = y + size_t(r) * width;
    float tmp = 0.f;
    for (uint32_t col = tid; col < width; col += Block) {
        const float xi = xr[col];
        tmp += xi * xi;
    }
    tmp = n_block_sum_n<Block / 32u>(tmp, sh);
    const float scale = rsqrtf(nemo::rms_mean_square_f32(tmp, int(width)) + eps);
    for (uint32_t col = tid; col < width; col += Block)
        yr[col] = (scale * xr[col]) * w[col];
}
// CUDA norm_f32<Block, true, true> (ggml-src-ggml-cuda-norm.cu:11-67,
// dispatch 508-538): one-pass sum/sumsq, var=sumsq/n-mean^2, then affine.
template <uint32_t Block>
__global__ void k_nemo_layernorm_f32(const float *x, const float *w, const float *b, float *y,
                                     uint32_t rows, uint32_t width, uint32_t stride, float eps) {
    static_assert(Block % 32u == 0 && Block <= 1024u);
    constexpr uint32_t warps = Block / 32u;
    __shared__ float sums[warps], squares[warps];
    uint32_t r = blockIdx.x, tid = threadIdx.x;
    if (r >= rows) return;
    const float *xr = x + size_t(r) * stride;
    float *yr = y + size_t(r) * stride;
    float sum = 0.f, sumsq = 0.f;
    for (uint32_t col = tid; col < width; col += Block) {
        const float xi = xr[col];
        sum += xi;
        sumsq += xi * xi;
    }
    // Keep both reductions scalar, with the same wave and block reduction
    // order. The two scratch arrays are disjoint across the shared barriers.
    const uint32_t lane = tid & 31u, wave = tid >> 5;
    sum = n_warp_sum(sum);
    sumsq = n_warp_sum(sumsq);
    if (!lane) {
        sums[wave] = sum;
        squares[wave] = sumsq;
    }
    __syncthreads();
    if (!wave) {
        sum = n_warp_sum(lane < warps ? sums[lane] : 0.f);
        sumsq = n_warp_sum(lane < warps ? squares[lane] : 0.f);
        if (!lane) {
            sums[0] = sum;
            squares[0] = sumsq;
        }
    }
    __syncthreads();
    const float mean = nemo::layernorm_mean_f32(sums[0], int(width));
    const float var = nemo::layernorm_var_f32(squares[0], mean, int(width));
    const float inv = rsqrtf(var + eps);
    for (uint32_t col = tid; col < width; col += Block)
        yr[col] = nemo::layernorm_affine_f32(xr[col], mean, inv, w[col], b[col]);
}
// Residual read: matmul over 3 streams followed by the CUDA rms_norm_f32
// fused-mul path for width=5632 (Block=1024, Vpt=4, vec=true).
__global__ void k_nemo_hc_read(const float *streams, const float *rd, const float *norm,
                               float *out, uint32_t rows, uint32_t width, float eps) {
    extern __shared__ float shf[];
    __shared__ float sh[32];
    constexpr uint32_t kBlock = 1024u, kVpt = 4u;
    uint32_t r = blockIdx.x, tid = threadIdx.x;
    if (r >= rows) return;
    const float *s0 = streams + (size_t(r) * 3 + 0) * width;
    const float *s1 = streams + (size_t(r) * 3 + 1) * width;
    const float *s2 = streams + (size_t(r) * 3 + 2) * width;
    const uint32_t n4 = width / 4u;
    float ss = 0.f;
#pragma unroll
    for (uint32_t k = 0; k < kVpt; ++k) {
        const uint32_t i = tid + k * kBlock;
        if (i < n4) {
            const uint32_t base = 4u * i;
            float4 v;
            v.x = nemo::hc_read_dot(rd[0], rd[1], rd[2], s0[base + 0u], s1[base + 0u], s2[base + 0u]);
            v.y = nemo::hc_read_dot(rd[0], rd[1], rd[2], s0[base + 1u], s1[base + 1u], s2[base + 1u]);
            v.z = nemo::hc_read_dot(rd[0], rd[1], rd[2], s0[base + 2u], s1[base + 2u], s2[base + 2u]);
            v.w = nemo::hc_read_dot(rd[0], rd[1], rd[2], s0[base + 3u], s1[base + 3u], s2[base + 3u]);
            shf[base + 0u] = v.x; shf[base + 1u] = v.y;
            shf[base + 2u] = v.z; shf[base + 3u] = v.w;
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    ss = n_block_sum_n<kBlock / 32u>(ss, sh);
    const float scale = rsqrtf(nemo::rms_mean_square_f32(ss, int(width)) + eps);
    float *yr = out + size_t(r) * width;
#pragma unroll
    for (uint32_t k = 0; k < kVpt; ++k) {
        const uint32_t i = tid + k * kBlock;
        if (i < n4) {
            const uint32_t base = 4u * i;
            const float4 m = *reinterpret_cast<const float4 *>(norm + base);
            float4 r4;
            r4.x = (scale * shf[base + 0u]) * m.x;
            r4.y = (scale * shf[base + 1u]) * m.y;
            r4.z = (scale * shf[base + 2u]) * m.z;
            r4.w = (scale * shf[base + 3u]) * m.w;
            *reinterpret_cast<float4 *>(yr + base) = r4;
        }
    }
}
__global__ void k_nemo_hc_write(float *streams, const uint8_t *mix, const float *wr,
                                const float *upd, uint32_t rows, uint32_t width) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    float *s0 = streams + (size_t(r) * 3 + 0) * width;
    float *s1 = streams + (size_t(r) * 3 + 1) * width;
    float *s2 = streams + (size_t(r) * 3 + 2) * width;
    const float *u = upd + size_t(r) * width;
#if HM_NEMO_NANO
    const auto *coeff = reinterpret_cast<const _Float16 *>(mix);
#else
    const auto *coeff = reinterpret_cast<const float *>(mix);
#endif
    for (uint32_t i = threadIdx.x; i < width; i += 256u) {
        float a = s0[i], b = s1[i], c = s2[i], x = u[i];
        s0[i] = nemo::hc_stream_update(coeff[0], coeff[1], coeff[2], wr[0], a, b, c, x);
        s1[i] = nemo::hc_stream_update(coeff[3], coeff[4], coeff[5], wr[1], a, b, c, x);
        s2[i] = nemo::hc_stream_update(coeff[6], coeff[7], coeff[8], wr[2], a, b, c, x);
    }
}
__global__ void k_nemo_expand(const float *x, float *streams, uint32_t rows, uint32_t width) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    for (uint32_t i = threadIdx.x; i < width; i += 256u) {
        float v = x[size_t(r) * width + i];
        streams[(size_t(r) * 3 + 0) * width + i] = v;
        streams[(size_t(r) * 3 + 1) * width + i] = v;
        streams[(size_t(r) * 3 + 2) * width + i] = v;
    }
}
// In-place F32 conv+silu: qkv rows live in `mixed` at their final channel
// offsets; state is raw F32 (T=F32, no BF16 window cast).
__global__ void k_nemo_conv(float *mixed, const float *w, float *state, const NemoRun *runs,
                            uint32_t nruns, uint32_t rec_layer) {
    constexpr uint32_t ch = nemo::kConvCh;
    uint32_t c = blockIdx.y * 256u + threadIdx.x;
    if (blockIdx.x >= nruns || c >= ch) return;
    const NemoRun run = runs[blockIdx.x];
    float *st = run.conv + size_t(rec_layer) * 3 * ch; (void)state;
    float h0 = st[0 * ch + c];
    float h1 = st[1 * ch + c];
    float h2 = st[2 * ch + c];
    float w0 = w[size_t(c) * 4 + 0], w1 = w[size_t(c) * 4 + 1];
    float w2 = w[size_t(c) * 4 + 2], w3 = w[size_t(c) * 4 + 3];
    for (uint32_t r = 0; r < run.count; ++r) {
        size_t row = size_t(run.row0) + r;
        float x = mixed[row * ch + c];
        float y = nemo::conv_dot4(h0, h1, h2, x, w0, w1, w2, w3);
        h0 = h1; h1 = h2; h2 = x;
        mixed[row * ch + c] = nemo::silu_f32(y);
    }
    st[0 * ch + c] = h0;
    st[1 * ch + c] = h1;
    st[2 * ch + c] = h2;
}
// Exact GPU rms_norm reduction for a 128-wide row: 32 lanes load four
// consecutive values (rms_norm_f32<bf16,32,1,true>), then warp sum
// (ggml-src-ggml-cuda-norm.cu:192-208; gated_delta_net.cu:38-46).
__device__ __forceinline__ float n_gdn_l2_scale128(const float *raw, float *sh, float eps) {
    __syncthreads();
    if (threadIdx.x < 32) {
        const uint32_t l = threadIdx.x;
        const float x0 = raw[4u * l + 0u], x1 = raw[4u * l + 1u];
        const float x2 = raw[4u * l + 2u], x3 = raw[4u * l + 3u];
        float tmp = 0.0f;
        tmp += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        tmp = n_warp_sum(tmp);
        if (l == 0) sh[0] = rsqrtf(tmp / 128.0f + eps);
    }
    __syncthreads();
    return sh[0];
}
// RMS norm over V=64 per head after the output gate
// (ggml-src-ggml-cuda-norm.cu:192-208, ncols=64 -> block_size 32, vpt 1).
__device__ __forceinline__ float n_gdn_rms64_scale(const float *raw, float *sh, float eps) {
    __syncthreads();
    if (threadIdx.x < 32) {
        float tmp = 0.0f;
        if (threadIdx.x < 16) {
            const uint32_t l = threadIdx.x;
            const float x0 = raw[4u * l + 0u], x1 = raw[4u * l + 1u];
            const float x2 = raw[4u * l + 2u], x3 = raw[4u * l + 3u];
            tmp += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        }
        tmp = n_warp_sum(tmp);
        if (threadIdx.x == 0) sh[0] = rsqrtf(tmp / 64.0f + eps);
    }
    __syncthreads();
    return sh[0];
}
__global__ void k_nemo_gdp(const float *mixed, const float *alpha, const float *beta,
                           const float *gate, const float *ssm_a, const float *dt,
                           const float *norm, float *out, const NemoRun *runs, uint32_t nruns,
                           uint32_t rec_layer, float decay_min, float rms_eps) {
    constexpr uint32_t D = nemo::kGdpD, H = nemo::kGdpH, V = nemo::kGdpV;
    constexpr uint32_t QN = H * D, KN = nemo::kGdpR * QN;
    constexpr uint32_t CH = nemo::kConvCh;
    __shared__ float shk[D], shq[D], shv[D], sh[8];
    if (blockIdx.x >= nruns) return;
    const NemoRun run = runs[blockIdx.x];
    const uint32_t d = threadIdx.x;
#if HM_NEMO_NANO
    // A block owns half the state rows. Row-major transfers are coalesced.
    // Padding each row by one float keeps adjacent row owners in distinct
    // LDS banks at any fixed column. The other half has its own block.
    static_assert(D == 2 * V);
    const uint32_t h = blockIdx.y / 2, half_row = (blockIdx.y & 1u) * V;
    float *state = run.state + ((size_t(rec_layer) * H + h) * D + half_row) * D;
    __shared__ float local[V][D + 1];
    for (unsigned i = 0; i < V; ++i) local[i][d] = state[i * D + d];
    __syncthreads();
    float *S = local[d % V];
#else
    const uint32_t h = blockIdx.y;
    float *S = run.state + (size_t(rec_layer) * H + h) * D * D + size_t(d) * D;
#endif
    float av = ssm_a[h], bv = dt[h], nv = norm[h * V + (d < V ? d : 0)];
    const float l2_eps = nemo::kGdnL2Eps / float(D);
    const float qk_scale = nemo::gdn_inv_sqrt_d();
    for (uint32_t r = 0; r < run.count; ++r) {
        size_t row = size_t(run.row0) + r;
        const float *m = mixed + row * CH;
        float a = alpha[row * H + h] + bv;
        float g = nemo::gdn_decay_gate(a, av, decay_min);
        float decay = expf(g);
        for (uint32_t j = 0; j < nemo::kGdpR; ++j) {
            const float kx = m[QN + j * QN + h * D + d];
            shk[d] = kx;
            const float kscale = n_gdn_l2_scale128(shk, sh, l2_eps);
            float qx = 0.0f, qscale = 0.0f;
            if (j == nemo::kGdpR - 1) {
                qx = m[h * D + d];
                shq[d] = qx;
                qscale = n_gdn_l2_scale128(shq, sh, l2_eps);
            }
            shk[d] = nemo::gdn_l2_apply_f32(kx, kscale, qk_scale);
            if (j == nemo::kGdpR - 1) shq[d] = nemo::gdn_l2_apply_f32(qx, qscale, qk_scale);
            __syncthreads();
            const float b = nemo::sigmoid_f32(beta[row * (H * nemo::kGdpR) + j * H + h]);
#if HM_NEMO_NANO
            if (d < V) {
                const float vx = half_row == 0 ? m[QN + KN + j * H * V + h * V + d] : 0.0f;
                if (j == 0)
                    nemo::gdn_row_update_decay(S, shk, vx, decay, b, int(D));
                else
                    nemo::gdn_row_update_plain(S, shk, vx, b, int(D));
                if (!half_row && j == nemo::kGdpR - 1)
                    shv[d] = nemo::gdn_row_dot(S, shq, int(D)) * qk_scale;
            }
#else
            const float vx = d < V ? m[QN + KN + j * H * V + h * V + d] : 0.0f;
            if (j == 0)
                nemo::gdn_row_update_decay(S, shk, vx, decay, b, int(D));
            else
                nemo::gdn_row_update_plain(S, shk, vx, b, int(D));
            if (j == nemo::kGdpR - 1) {
                const float ov = nemo::gdn_row_dot(S, shq, int(D));
                if (d < V) shv[d] = ov * qk_scale;
            }
#endif
            __syncthreads();
        }
#if HM_NEMO_NANO
        if (half_row) continue; // uniform across the entire state-only block
#endif
        if (d < V) {
            const float gg = gate[row * (H * V) + h * V + d];
            shv[d] = shv[d] * nemo::silu_f32(gg);
        }
        const float inv = n_gdn_rms64_scale(shv, sh, rms_eps);
        if (d < V)
            out[row * (H * V) + h * V + d] = nemo::gdp_out_f32(shv[d], inv, nv);
        __syncthreads();
    }
#if HM_NEMO_NANO
    for (unsigned i = 0; i < V; ++i) state[i * D + d] = local[i][d];
#endif
}
__device__ __forceinline__ float nemo_sqrelu(float x) {
    return nemo::squared_relu_clamp(x);
}
__global__ void k_nemo_relu2_f32(float *x, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = nemo_sqrelu(x[i]);
}
__global__ void k_nemo_scale_f32(float *x, size_t n, float s) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] * s;
}
__global__ void k_nemo_kv_store_f16(const float *k, const float *v, const float *idxk,
                                    uint32_t stride, uint8_t *pages, const uint32_t *tables,
                                    const uint32_t *pos, const uint32_t *slot, uint32_t rows,
                                    uint32_t layer, uint32_t page_bytes) {
    uint32_t r = blockIdx.x, t = threadIdx.x;
    if (r >= rows) return;
    uint32_t p = pos[r];
    uint32_t logical = p / nemo::kPageTokens;
    uint32_t phys = tables[size_t(slot[r]) * 8192u + logical];
    if (phys == UINT32_MAX) return;
    uint8_t *page = pages + size_t(phys) * page_bytes;
    uint32_t off = p % nemo::kPageTokens;
    uint8_t *kb = page + size_t(layer) * 131072u;
    uint8_t *vb = kb + 65536u;
    auto *kr = reinterpret_cast<uint16_t *>(kb + size_t(off) * 256u * 2u);
    auto *vr = reinterpret_cast<uint16_t *>(vb + size_t(off) * 256u * 2u);
    if (t < 256u) {
        kr[t] = nemo::f16_bits_from_f32(k[size_t(r) * stride + t]);
        vr[t] = nemo::f16_bits_from_f32(v[size_t(r) * stride + t]);
    }
    if (t < 128u) {
        auto *ir = reinterpret_cast<uint16_t *>(page + nemo::kAttnKvBytes +
                                                size_t(layer) * 32768u +
                                                size_t(off) * 128u * 2u);
        ir[t] = nemo::f16_bits_from_f32(idxk[size_t(r) * stride + t]);
    }
}
__global__ void k_nemo_idx_scores(const float *iq, const float *iw, const uint8_t *pages,
                                  const uint32_t *tables, const uint32_t *pos,
                                  const uint32_t *slot, float *scores, uint32_t row0,
                                  uint32_t nrows, uint32_t layer, uint32_t nkeys,
                                  uint32_t page_bytes) {
    uint32_t lr = blockIdx.y, key = blockIdx.x * blockDim.x + threadIdx.x;
    if (lr >= nrows || key >= nkeys) return;
    uint32_t r = row0 + lr;
    uint32_t p = pos[r];
    if (key > p) { scores[size_t(lr) * nkeys + key] = -INFINITY; return; }
    uint32_t logical = key / nemo::kPageTokens, off = key % nemo::kPageTokens;
    uint32_t phys = tables[size_t(slot[r]) * 8192u + logical];
    if (phys == UINT32_MAX) { scores[size_t(lr) * nkeys + key] = -INFINITY; return; }
    const auto *kp = reinterpret_cast<const uint16_t *>(
        pages + size_t(phys) * page_bytes + nemo::kAttnKvBytes +
        size_t(layer) * 32768u + size_t(off) * 128u * 2u);
    const float *qr = iq + size_t(r) * nemo::kIdxProjDim;
    float total = 0.f;
    for (uint32_t h = 0; h < nemo::kIdxHeads; ++h) {
        float dot = 0.f;
        const float *qh = qr + h * nemo::kIdxDim;
        for (uint32_t d = 0; d < nemo::kIdxDim; ++d)
            dot = fmaf(qh[d], nemo::f16_to_f32(kp[d]), dot);
        total += nemo::indexer_contrib_f32(dot, iw[size_t(r) * nemo::kIdxHeads + h]);
    }
    scores[size_t(lr) * nkeys + key] = total;
}
__device__ __forceinline__ uint32_t nemo_score_key(float x) {
    uint32_t u = bits(x);
    if ((u & 0x7fffffffu) == 0u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
__global__ void k_nemo_select_top2048(const float *scores, int32_t *out, uint32_t nkeys,
                                      uint32_t rows, unsigned *err) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_bucket, s_need, invalid;
    uint32_t r = blockIdx.x, t = threadIdx.x;
    if (r >= rows) return;
    const float *row = scores + size_t(r) * nkeys;
    if (!t) invalid = 0;
    uint32_t prefix = 0, need = 2048;
    for (int pass = 3; pass >= 0; --pass) {
        if (t < 256) hist[t] = 0;
        __syncthreads();
        uint32_t mask = pass == 3 ? 0u : (0xffffffffu << ((pass + 1) * 8));
        for (uint32_t i = t; i < nkeys; i += blockDim.x) {
            float s = row[i];
            if (pass == 3 && !isfinite(s) && s != -INFINITY) {
                atomicOr(&invalid, 1u);
                continue;
            }
            uint32_t k = (s == -INFINITY) ? 0u : nemo_score_key(s);
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> (pass * 8)) & 255u], 1u);
        }
        __syncthreads();
        // Every lane must reach the same barriers, including on a bad score.
        if (pass == 3 && (invalid || nkeys <= 2048)) {
            if (!t && invalid) atomicOr(err, 1u);
            for (uint32_t i = t; i < 2048; i += blockDim.x)
                out[size_t(r) * 2048 + i] = !invalid && i < nkeys ? int32_t(i) : -1;
            return;
        }
        if (t == 0) {
            uint32_t acc = 0;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = hist[b];
                if (acc + c >= need) { s_bucket = b; s_need = need - acc; break; }
                acc += c;
            }
        }
        __syncthreads();
        prefix |= s_bucket << (pass * 8);
        need = s_need;
    }
    // Each 32-lane group owns 128 keys. Pack (greater, equal) in two
    // 16-bit fields within a 1024-key tile, keeping row totals separate.
    int32_t *dst = out + size_t(r) * 2048;
    const uint32_t wave = t / 32, lane = t % 32, bit = 1u << lane;
    const uint32_t shift = (t % warpSize) & 32u;
    uint32_t greater = 0, equal = 0;
    for (uint32_t base = 0; base < nkeys; base += 1024) {
        const uint32_t start = base + wave * 128 + lane;
        uint32_t gt[4], eq[4], counts = 0;
        for (uint32_t j = 0; j < 4; ++j) {
            uint32_t i = start + j * 32;
            float s = i < nkeys ? row[i] : -INFINITY;
            uint32_t k = (s == -INFINITY) ? 0u : nemo_score_key(s);
            gt[j] = uint32_t(__ballot(k > prefix) >> shift);
            eq[j] = uint32_t(__ballot(i < nkeys && k == prefix) >> shift);
            counts += (__popc(gt[j]) << 16) + __popc(eq[j]);
        }
        // Alternate slots so the next tile cannot overwrite counts still
        // being read. Its barrier precedes reuse two tiles later.
        uint32_t *totals = hist + (base / 1024 % 2) * 8;
        if (!lane) totals[wave] = counts;
        __syncthreads();
        uint32_t before = 0, total = 0;
        for (uint32_t w = 0; w < 8; ++w) {
            if (w < wave) before += totals[w];
            total += totals[w];
        }
        for (uint32_t j = 0; j < 4; ++j) {
            uint32_t g = greater + (before >> 16) + __popc(gt[j] & (bit - 1));
            uint32_t e = equal + (before & 65535u) + __popc(eq[j] & (bit - 1));
            // Only the earliest 'need' ties contribute to the output rank.
            if ((gt[j] & bit) || ((eq[j] & bit) && e < need))
                dst[g + min(e, need)] = int32_t(start + j * 32);
            before += (__popc(gt[j]) << 16) + __popc(eq[j]);
        }
        greater += total >> 16;
        equal += total & 65535u;
    }
}
#if HM_NEMO_NANO
// Each wave computes four independent keys for one head. Keep the original
// eight-lane dot trees, then visit their scores in order for every output.
template <bool Sparse>
__global__ void k_nemo_mqa_tiled(const float *q, const uint8_t *pages, const uint32_t *tables,
                                 const uint32_t *pos, const uint32_t *slot, float *out,
                                 uint32_t layer, uint32_t page_bytes, const int32_t *topk) {
    static_assert(nemo::kHeadDim == 256 && nemo::kPageTokens == 128 && nemo::kHeads == 16);
    // Offset the four groups by eight banks each for the strided K reads.
    __shared__ float sk[4][264], sv[4][256];
    __shared__ bool valid[4];
    const uint32_t r = blockIdx.x, t = threadIdx.x, lane = t % 32, l = lane % 8;
    const uint32_t h = Sparse ? t / 32 : blockIdx.y * 8 + t / 32;
    const size_t base = size_t(r) * nemo::kAttnDim + h * nemo::kHeadDim;
    const uint32_t n = pos[r] + 1;
    const uint32_t *table = tables + size_t(slot[r]) * 8192u;
    float qv[32], acc[8]{};
#pragma unroll
    for (int j = 0; j < 32; ++j) qv[j] = q[base + l + 8 * j];
    float m = -INFINITY, denom = 0.f;
    constexpr uint32_t span = Sparse ? nemo::kIdxTopK : nemo::kPageTokens;
    static_assert(span % 4 == 0);
    const uint32_t end = Sparse ? min(n, span) : n;
    for (uint32_t first = 0; first < end; first += span) {
        const uint16_t *kb = nullptr;
        if constexpr (!Sparse) {
            const uint32_t phys = table[first / nemo::kPageTokens];
            if (phys == UINT32_MAX) continue;
            kb = reinterpret_cast<const uint16_t *>(
                pages + size_t(phys) * page_bytes + size_t(layer) * 131072u);
        }
        const uint32_t count = min(end - first, span);
        for (uint32_t off = 0; off < count; off += 4) {
            if constexpr (Sparse) {
                // One set of four waves loads each key once for all 16 heads.
                const uint32_t s = t / 128, d = t % 128 * 2;
                // A short row in a mixed batch ignores the selection list.
                const uint32_t key = n <= span ? off + s
                    : uint32_t(topk[size_t(r) * span + off + s]);
                const uint32_t phys = key < n ? table[key / nemo::kPageTokens] : UINT32_MAX;
                if (!d) valid[s] = phys != UINT32_MAX;
                uint16_t k[2]{}, v[2]{};
                if (phys != UINT32_MAX) {
                    kb = reinterpret_cast<const uint16_t *>(
                        pages + size_t(phys) * page_bytes + size_t(layer) * 131072u) +
                        (key % nemo::kPageTokens) * 256 + d;
                    __builtin_memcpy(k, kb, sizeof(k));
                    __builtin_memcpy(v, kb + 32768, sizeof(v));
                }
#pragma unroll
                for (unsigned i = 0; i < 2; ++i) {
                    sk[s][d + i] = float(__builtin_bit_cast(_Float16, k[i]));
                    sv[s][d + i] = float(__builtin_bit_cast(_Float16, v[i]));
                }
            } else {
#pragma unroll
                for (uint32_t s = 0; s < 4; ++s) {
                    const uint32_t d = (off + s) * 256 + t;
                    const bool live = off + s < count;
                    sk[s][t] = live ? float(__builtin_bit_cast(_Float16, kb[d])) : 0.f;
                    sv[s][t] = live ? float(__builtin_bit_cast(_Float16, kb[32768 + d])) : 0.f;
                }
            }
            __syncthreads();
            float dot = 0.f;
#pragma unroll
            for (int j = 0; j < 32; ++j) dot = fmaf(qv[j], sk[lane / 8][l + 8 * j], dot);
            dot += __shfl_xor(dot, 1, 32);
            dot += __shfl_xor(dot, 2, 32);
            dot += __shfl_xor(dot, 4, 32);
#pragma unroll
            for (uint32_t s = 0; s < 4; ++s) {
                if constexpr (Sparse) {
                    if (!valid[s]) continue;
                } else if (off + s >= count) break;
                const float score = __shfl(dot, s * 8 + l, 32) * nemo::kAttnScale;
                float alpha, pv;
                nemo::flash_attn_step_f32(score, m, denom, alpha, pv);
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[j] = fmaf(pv, sv[s][lane + 32 * j], acc[j] * alpha);
            }
            __syncthreads();
        }
    }
    const float inv = denom > 0.f ? 1.f / denom : 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) out[base + lane + 32 * j] = acc[j] * inv;
}
#else
__global__ void k_nemo_mqa(const float *q, const uint8_t *pages, const uint32_t *tables,
                           const uint32_t *pos, const uint32_t *slot, const int32_t *topk,
                           float *out, uint32_t rows, uint32_t layer, uint32_t page_bytes) {
    __shared__ float sk[256], sv[256];
    uint32_t r = blockIdx.x, tid = threadIdx.x;
    if (r >= rows) return;
    uint32_t h = tid / 8u, l = tid % 8u;
    uint32_t p = pos[r], n = p + 1;
    const float *qr = q + size_t(r) * nemo::kAttnDim + h * nemo::kHeadDim;
    float qv[32], acc[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        qv[j] = qr[l + 8u * j];
        acc[j] = 0.f;
    }
    float m = -INFINITY, denom = 0.f;
    uint32_t count = n <= uint32_t(nemo::kIdxTopK) ? n : uint32_t(nemo::kIdxTopK);
    for (uint32_t it = 0; it < count; ++it) {
        uint32_t key = n <= uint32_t(nemo::kIdxTopK) ? it
            : uint32_t(topk[size_t(r) * nemo::kIdxTopK + it]);
        if (key >= n) continue;
        uint32_t phys = tables[size_t(slot[r]) * 8192u + key / nemo::kPageTokens];
        if (phys == UINT32_MAX) continue;
        uint32_t off = key % nemo::kPageTokens;
        const auto *kb = reinterpret_cast<const uint16_t *>(
            pages + size_t(phys) * page_bytes + size_t(layer) * 131072u +
            size_t(off) * 256u * 2u);
        const auto *vb = reinterpret_cast<const uint16_t *>(
            pages + size_t(phys) * page_bytes + size_t(layer) * 131072u + 65536u +
            size_t(off) * 256u * 2u);
        static_assert(nemo::kHeads == 16 || nemo::kHeads == 32);
#pragma unroll
        for (unsigned d = tid; d < 256u; d += 8u * nemo::kHeads) {
            sk[d] = nemo::f16_to_f32(kb[d]);
            sv[d] = nemo::f16_to_f32(vb[d]);
        }
        __syncthreads();
        float dot = 0.f;
#pragma unroll
        for (int j = 0; j < 32; ++j) dot = fmaf(qv[j], sk[l + 8u * j], dot);
        dot += __shfl_xor(dot, 1, 32);
        dot += __shfl_xor(dot, 2, 32);
        dot += __shfl_xor(dot, 4, 32);
        const float score = dot * nemo::kAttnScale;
        float alpha = 0.f, pv = 0.f;
        nemo::flash_attn_step_f32(score, m, denom, alpha, pv);
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            acc[j] = acc[j] * alpha;
            acc[j] = fmaf(pv, sv[l + 8u * j], acc[j]);
        }
        __syncthreads();
    }
    float inv = denom > 0.f ? 1.f / denom : 0.f;
    float *dst = out + size_t(r) * nemo::kAttnDim + h * nemo::kHeadDim;
#pragma unroll
    for (int j = 0; j < 32; ++j) dst[l + 8u * j] = acc[j] * inv;
}
#endif
#if HM_NEMO_NANO
struct SlotWeights { float values[nemo::kTopK]; };
__global__ void k_nemo_weighted_row(const float *down, SlotWeights w, float *dst) {
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < nemo::kLatent) dst[col] = nemo::weighted_column(down + col, w.values);
}
#endif
__global__ void k_nemo_store_weighted_slots(const float *down, const uint32_t *dest,
                                            const float *weights, float *dst, uint32_t m,
                                            uint32_t k) {
    uint32_t r = blockIdx.y;
    if (r >= m) return;
    uint32_t idx = dest[r];
    float w = weights[r];
    const float *d = down + size_t(r) * k;
    float *o = dst + size_t(idx) * k;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < k; i += gridDim.x * blockDim.x)
        o[i] = nemo::expert_weighted_mul_f32(w, d[i]);
}
__global__ void k_nemo_ordered_route_sum(const float *gathered, const uint32_t *map, float *dst,
                                         uint32_t rows, uint32_t k) {
    uint32_t r = blockIdx.y;
    if (r >= rows) return;
    const uint32_t *m = map + size_t(r) * nemo::kTopK;
    float *o = dst + size_t(r) * k;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < k; i += gridDim.x * blockDim.x) {
        float acc = gathered[size_t(m[0]) + i];
        for (uint32_t s = 1; s < uint32_t(nemo::kTopK); ++s)
            acc = nemo::expert_add_f32(acc, gathered[size_t(m[s]) + i]);
        o[i] = acc;
    }
}
__global__ void k_nemo_gather_rows_f32(const float *src, uint32_t cols, const uint32_t *rows,
                                       float *dst) {
    uint32_t r = blockIdx.x;
    const float *s = src + size_t(rows[r]) * cols;
    float *d = dst + size_t(r) * cols;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) d[c] = s[c];
}
} // namespace
bool f32w_mm(const float *x, const float *w, float *y, uint32_t m, uint32_t n, uint32_t k) {
    if (!m || !n || !k) return false;
#if HM_NEMO_NANO
    // The router uses ordinary FP32 weights. Tile only complete groups, so
    // every score keeps its original lane assignment and ordered FMAs.
    if (m >= 8 && n == nemo::kExperts && k == nemo::kD) {
        const uint32_t grouped = m - m % 8;
        k_nemo_prompt<nemo::kD><<<dim3((n + 15u) / 16u, grouped / 8), 128, 0, g_stream>>>(
            x, w, y, n, k, n);
        if (hipGetLastError() != hipSuccess) return false;
        m -= grouped;
        if (!m) return true;
        x += size_t(grouped) * k;
        y += size_t(grouped) * n;
    }
#endif
    k_nemo_f32w_mm<<<dim3((n + 3u) / 4u, m), 128, 0, g_stream>>>(x, w, y, m, n, k);
    return hipGetLastError() == hipSuccess;
}
#if HM_NEMO_NANO
void q8_embed(const TensorRef &w, const uint32_t *tokens, float *out, uint32_t rows) {
    if (rows)
        k_nemo_q8_embed<<<rows, 256, 0, g_stream>>>(
            reinterpret_cast<const nemo::Q8Block *>(w.ptr), tokens, out, w.cols);
}
#endif
bool nemo_linear(const float *x, const uint8_t *w, float *y, uint32_t m, uint32_t n,
                 uint32_t k, uint32_t y_stride) {
    if (!m || !n || !k) return false;
    const uint32_t grid = (n + 3u) / 4u;
#if HM_NEMO_NANO
    const auto tile = [&]<unsigned Rows>() {
        if (m < Rows) return true;
        const uint32_t grouped = m - m % Rows;
        k_nemo_linear<Rows><<<dim3(grid, grouped / Rows), 128, 0, g_stream>>>(
            x, w, y, grouped, n, k, y_stride);
        if (hipGetLastError() != hipSuccess) return false;
        m -= grouped;
        if (!m) return true;
        x += size_t(grouped) * k;
        y += size_t(grouped) * y_stride;
        return true;
    };
    if (m >= 8 && n % 4 == 0) {
        const uint32_t grouped = m - m % 8;
        const auto project = [&]<uint32_t Depth>() {
            k_nemo_prompt<Depth><<<dim3((n + 15u) / 16u, grouped / 8), 128, 0, g_stream>>>(
                x, reinterpret_cast<const nemo::Q8Block *>(w), y, n, k, y_stride);
        };
        if (k == nemo::kD) project.template operator()<nemo::kD>();
        else project.template operator()<0>();
        if (hipGetLastError() != hipSuccess) return false;
        m -= grouped;
        if (!m) return true;
        x += size_t(grouped) * k;
        y += size_t(grouped) * y_stride;
    }
    if (!tile.operator()<4>() || !tile.operator()<2>()) return false;
    if (!m) return true;
#endif
    k_nemo_linear<1><<<dim3(grid, m), 128, 0, g_stream>>>(x, w, y, m, n, k, y_stride);
    return hipGetLastError() == hipSuccess;
}
void rmsnorm_f32(const float *x, const float *w, float *y, uint32_t rows, uint32_t width,
                 float eps) {
    if (!rows) return;
    if (width % 4u == 0u) {
        const uint32_t n4 = width / 4u;
        if (n4 <= 32u)
            k_nemo_rmsnorm_f32_vec<32u, 1u><<<rows, 32u, 0, g_stream>>>(x, w, y, rows, width, eps);
        else if (n4 <= 128u)
            k_nemo_rmsnorm_f32_vec<128u, 1u><<<rows, 128u, 0, g_stream>>>(x, w, y, rows, width, eps);
        else if (n4 <= 256u)
            k_nemo_rmsnorm_f32_vec<256u, 1u><<<rows, 256u, 0, g_stream>>>(x, w, y, rows, width, eps);
        else if (n4 <= 512u)
            k_nemo_rmsnorm_f32_vec<512u, 1u><<<rows, 512u, 0, g_stream>>>(x, w, y, rows, width, eps);
        else if (n4 <= 1024u)
            k_nemo_rmsnorm_f32_vec<1024u, 1u><<<rows, 1024u, 0, g_stream>>>(x, w, y, rows, width, eps);
        else if (n4 <= 4096u)
            k_nemo_rmsnorm_f32_vec<1024u, 4u><<<rows, 1024u, 0, g_stream>>>(x, w, y, rows, width, eps);
        else
            k_nemo_rmsnorm_f32_scalar<1024u><<<rows, 1024u, 0, g_stream>>>(x, w, y, rows, width, eps);
    } else if (width < 1024u) {
        k_nemo_rmsnorm_f32_scalar<256u><<<rows, 256u, 0, g_stream>>>(x, w, y, rows, width, eps);
    } else {
        k_nemo_rmsnorm_f32_scalar<1024u><<<rows, 1024u, 0, g_stream>>>(x, w, y, rows, width, eps);
    }
}
void layernorm_f32(const float *x, const float *w, const float *b, float *y, uint32_t rows,
                   uint32_t width, uint32_t stride, float eps) {
    if (!rows) return;
    if (width <= 2048u)
        k_nemo_layernorm_f32<256u><<<rows, 256u, 0, g_stream>>>(x, w, b, y, rows, width, stride, eps);
    else
        k_nemo_layernorm_f32<1024u><<<rows, 1024u, 0, g_stream>>>(x, w, b, y, rows, width, stride, eps);
}
void scale_f32(float *x, size_t n, float s) {
    const size_t b = (n + 255u) / 256u;
    if (b) k_nemo_scale_f32<<<unsigned(b), 256, 0, g_stream>>>(x, n, s);
}
void hc_read_norm(const float *streams, const float *read, const float *norm, float *out,
                  uint32_t rows, uint32_t width, float eps) {
    if (rows)
        k_nemo_hc_read<<<rows, 1024, size_t(width) * 4, g_stream>>>(streams, read, norm, out, rows,
                                                                   width, eps);
}
void hc_write(float *streams, const uint8_t *mix, const float *write, const float *update_f32,
              uint32_t rows, uint32_t width) {
    if (rows) k_nemo_hc_write<<<rows, 256, 0, g_stream>>>(streams, mix, write, update_f32, rows, width);
}
void expand_streams(const float *x, float *streams, uint32_t rows) {
    if (rows) k_nemo_expand<<<rows, 256, 0, g_stream>>>(x, streams, rows, nemo::kD);
}
bool conv1d_silu(float *mixed, const float *w, float *state, const NemoRun *runs,
                 uint32_t nruns, uint32_t layer) {
    if (!nruns) return false;
    k_nemo_conv<<<dim3(nruns, (nemo::kConvCh + 255u) / 256u), 256, 0, g_stream>>>(
            mixed, w, state, runs, nruns, layer);
    return hipGetLastError() == hipSuccess;
}
bool gdp(const float *mixed, const float *alpha, const float *beta, const float *gate,
         const float *ssm_a, const float *dt, const float *norm, float *out,
         const NemoRun *runs, uint32_t nruns, uint32_t layer, float decay_min, float rms_eps) {
    if (!nruns) return false;
    k_nemo_gdp<<<dim3(nruns, nemo::kGdpH * (HM_NEMO_NANO ? 2u : 1u)), 128, 0, g_stream>>>(
            mixed, alpha, beta, gate, ssm_a, dt, norm, out, runs, nruns, layer, decay_min, rms_eps);
    return hipGetLastError() == hipSuccess;
}
void gather_rows_f32(const float *src, uint32_t src_cols, const uint32_t *rows,
                     uint32_t count, float *dst) {
    if (count) k_nemo_gather_rows_f32<<<count, 256, 0, g_stream>>>(src, src_cols, rows, dst);
}
void relu2_f32_inplace(float *x, size_t n) {
    size_t b = (n + 255u) / 256u;
    if (b) k_nemo_relu2_f32<<<unsigned(b), 256, 0, g_stream>>>(x, n);
}
void kv_store_f16(const float *k, const float *v, const float *idxk, uint32_t stride,
                  uint8_t *pages, const uint32_t *tables, const uint32_t *pos,
                  const uint32_t *slot, uint32_t rows, uint32_t layer, uint32_t page_bytes) {
    if (rows)
        k_nemo_kv_store_f16<<<rows, 256, 0, g_stream>>>(k, v, idxk, stride, pages, tables, pos,
                                                        slot, rows, layer, page_bytes);
}
void index_scores(const float *idx_q, const float *idx_w, const uint8_t *pages,
                  const uint32_t *tables, const uint32_t *pos, const uint32_t *slot, float *scores,
                  uint32_t row0, uint32_t nrows, uint32_t layer, uint32_t nkeys,
                  uint32_t page_bytes) {
    if (nrows && nkeys)
        k_nemo_idx_scores<<<dim3((nkeys + 255u) / 256u, nrows), 256, 0, g_stream>>>(
            idx_q, idx_w, pages, tables, pos, slot, scores, row0, nrows, layer, nkeys, page_bytes);
}
void select_top2048(const float *scores, uint32_t nkeys, int32_t *out, uint32_t rows,
                    unsigned *err) {
    if (rows)
        k_nemo_select_top2048<<<rows, 256, 0, g_stream>>>(scores, out, nkeys, rows, err);
}
bool mqa_attention(const float *q, const uint8_t *pages, const uint32_t *tables,
                   const uint32_t *pos, const uint32_t *slot, const int32_t *topk,
                   float *out, uint32_t rows, uint32_t layer, uint32_t page_bytes) {
    if (!rows) return false;
#if HM_NEMO_NANO
    if (topk)
        k_nemo_mqa_tiled<true><<<rows, 512, 0, g_stream>>>(
            q, pages, tables, pos, slot, out, layer, page_bytes, topk);
    else
        k_nemo_mqa_tiled<false><<<dim3(rows, 2), 256, 0, g_stream>>>(
            q, pages, tables, pos, slot, out, layer, page_bytes, nullptr);
#else
    k_nemo_mqa<<<rows, 8u * nemo::kHeads, 0, g_stream>>>(
        q, pages, tables, pos, slot, topk, out, rows, layer, page_bytes);
#endif
    return hipGetLastError() == hipSuccess;
}
#if HM_NEMO_NANO
void weighted_row(const float *down, const float *host_weights, float *dst) {
    SlotWeights w;
    for (int i = 0; i < nemo::kTopK; ++i) w.values[i] = host_weights[i];
    k_nemo_weighted_row<<<(nemo::kLatent + 255) / 256, 256, 0, g_stream>>>(down, w, dst);
}
#endif
void store_weighted_slots(const float *down, const uint32_t *dest, const float *w, float *dst,
                          uint32_t m, uint32_t k) {
    if (m && k)
        k_nemo_store_weighted_slots<<<dim3((k + 255u) / 256u > 16u ? 16u : (k + 255u) / 256u, m),
                                      256, 0, g_stream>>>(down, dest, w, dst, m, k);
}
void ordered_route_sum(const float *gathered, const uint32_t *map, float *dst, uint32_t rows,
                       uint32_t k) {
    if (rows && k)
        k_nemo_ordered_route_sum<<<dim3((k + 255u) / 256u, rows), 256, 0, g_stream>>>(
            gathered, map, dst, rows, k);
}
void embed_gather(const TensorRef &w, uint32_t rows, const uint32_t *tokens, uint16_t *out,
                  uint32_t out_cols, uint32_t token) {
    if (rows)
        k_embed<<<rows, 256, 0, g_stream>>>(reinterpret_cast<const uint16_t *>(w.ptr), w.zip3,
                                            w.cols, w.rows, tokens, out, w.col_off, out_cols, token);
}
void pack_group_cols_bf16(const uint16_t *src, uint32_t rows, uint32_t src_stride,
                          uint32_t col_off, uint32_t cols, uint16_t *dst) {
    if (rows) k_slice_cols<<<rows, 256, 0, g_stream>>>(src, src_stride, col_off, cols, dst);
}
void scatter_group_cols_bf16(const uint16_t *src, uint32_t rows, uint32_t cols, uint32_t col_off,
                             uint32_t dst_stride, uint16_t *dst) {
    if (rows) k_copy_cols_b<<<rows, 256, 0, g_stream>>>(src, rows, cols, col_off, dst_stride, dst);
}
void add_bf16(const uint16_t *a, const uint16_t *b, uint16_t *y, size_t n) {
    size_t bl = (n + 255) / 256;
    if (bl) k_add_bf16<<<unsigned(bl), 256, 0, g_stream>>>(a, b, y, n);
}
void expand_hc(const uint16_t *src, uint16_t *dst, uint32_t rows) {
    if (rows) k_expand_hc<<<rows, 256, 0, g_stream>>>(src, dst);
}
void pad_rows_bf16(const uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t cols,
                   uint32_t out_cols) {
    if (rows) k_pad_rows<<<rows, 256, 0, g_stream>>>(src, dst, cols, out_cols);
}
void bias_gelu_bf16(const float *x, const uint16_t *bias, uint16_t *y, uint32_t rows,
                    uint32_t cols) {
    if (rows) k_bias_gelu<<<rows, 256, 0, g_stream>>>(x, bias, y, cols);
}
void cast_f32_bf16(const float *src, uint16_t *dst, size_t n) {
    size_t b = (n + 255) / 256;
    if (b) k_cast_f2b<<<unsigned(b), 256, 0, g_stream>>>(src, dst, n);
}
void cast_bf16_f32(const uint16_t *src, float *dst, size_t n) {
    size_t b = (n + 255) / 256;
    if (b) k_cast_b2f<<<unsigned(b), 256, 0, g_stream>>>(src, dst, n);
}
void fill_zero(void *dst, size_t bytes) {
    if (bytes) (void)hipMemsetAsync(dst, 0, bytes, g_stream);
}
void hc_proj(const uint16_t *x, const float *fn, uint32_t local_rows, uint32_t n_rows,
             uint32_t col_off, uint32_t out_cols, float *out, float *partial,
             uint32_t *counters, unsigned original) {
    if (!n_rows || !local_rows) return;
    // Loader tensor offsets and workspace rows are all 16-byte aligned.
    auto *a = reinterpret_cast<const Bf8 *>(x);
    auto *w = reinterpret_cast<const Fl4 *>(fn);
    if (n_rows > 64 || original > 64) {
        k_hc_proj_prefill<<<(n_rows+7)/8, 512, 0, g_stream>>>(
            a, w, local_rows, n_rows, col_off, out_cols, out);
        return;
    }
    // The single-row specialization partitions the K dimension differently.
    // A single retained row from a larger batch keeps the eight wave sums.
    if (n_rows > 8 || original > 8 || (n_rows == 1 && original > 1)) {
        dim3 grid((n_rows+7)/8, (local_rows+1)/2, 8);
        k_hc_proj_rows<2><<<grid, 64, 0, g_stream>>>(a, w, local_rows, n_rows, partial);
        k_hc_proj_finish<<<n_rows, 32, 0, g_stream>>>(partial, local_rows, col_off, out_cols, out);
        return;
    }
    auto launch = [&]<unsigned R>() {
        k_hc_proj_split<R><<<dim3(local_rows, 8), R == 1 ? 256 : 32, 0, g_stream>>>(
            a, w, col_off, out_cols, out, partial, counters);
    };
    switch (n_rows) {
    case 1: return launch.template operator()<1>();
    case 2: return launch.template operator()<2>();
    case 3: return launch.template operator()<3>();
    case 4: return launch.template operator()<4>();
    case 5: return launch.template operator()<5>();
    case 6: return launch.template operator()<6>();
    case 7: return launch.template operator()<7>();
    case 8: return launch.template operator()<8>();
    }
}
hm_engine_status_t hc_proj_sinkhorn(const uint16_t *x, const float *fn, uint32_t n_rows,
                                    const float *scale, const float *base, float *hc_mix_out,
                                    float *sinkhorn_out, float *partial, uint32_t *counters) {
#if HM_TIER1_EAGER_FUSIONS
    if (!n_rows || n_rows > 16u || !x || !fn || !scale || !base || !hc_mix_out || !sinkhorn_out ||
        !partial || !counters)
        return HM_ENGINE_E_INVALID;
    auto *a = reinterpret_cast<const Bf8 *>(x);
    auto *w = reinterpret_cast<const Fl4 *>(fn);
    auto launch = [&]<unsigned R>() {
        k_hc_proj_sinkhorn<R><<<dim3(24u, 8u), R == 1 ? 256u : 32u, 0, g_stream>>>(
            a, w, scale, base, hc_mix_out, sinkhorn_out, partial, counters, g_err);
    };
    switch (n_rows) {
    case 1: launch.template operator()<1>(); break;
    case 2: launch.template operator()<2>(); break;
    case 3: launch.template operator()<3>(); break;
    case 4: launch.template operator()<4>(); break;
    case 5: launch.template operator()<5>(); break;
    case 6: launch.template operator()<6>(); break;
    case 7: launch.template operator()<7>(); break;
    case 8: launch.template operator()<8>(); break;
    case 9: launch.template operator()<9>(); break;
    case 10: launch.template operator()<10>(); break;
    case 11: launch.template operator()<11>(); break;
    case 12: launch.template operator()<12>(); break;
    case 13: launch.template operator()<13>(); break;
    case 14: launch.template operator()<14>(); break;
    case 15: launch.template operator()<15>(); break;
    case 16: launch.template operator()<16>(); break;
    }
    return hipGetLastError() == hipSuccess ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
#else
    (void)x; (void)fn; (void)n_rows; (void)scale; (void)base; (void)hc_mix_out;
    (void)sinkhorn_out; (void)partial; (void)counters;
    return HM_ENGINE_E_INVALID;
#endif
}
hm_engine_status_t pack_window_fused(uint16_t *kv_full, const uint16_t *kv_norm,
                                     const uint32_t *positions, uint32_t rows, int layer,
                                     uint8_t *packed_out, uint16_t *dfly_dst) {
#if HM_TIER1_EAGER_FUSIONS
    if (!rows) return HM_ENGINE_OK;
    if (!kv_full || !kv_norm || !positions || !packed_out) return HM_ENGINE_E_INVALID;
    k_pack_window_fused<<<rows, 256, 0, g_stream>>>(kv_full, kv_norm, positions, layer,
                                                    packed_out, dfly_dst, g_err);
    return hipGetLastError() == hipSuccess ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
#else
    (void)kv_full; (void)kv_norm; (void)positions; (void)rows; (void)layer;
    (void)packed_out; (void)dfly_dst;
    return HM_ENGINE_E_INVALID;
#endif
}
hm_engine_status_t qnorm_and_pack_window(uint16_t *qr_full, const uint16_t *q_norm,
                                         uint16_t *kv_full, const uint16_t *kv_norm,
                                         const uint32_t *positions, uint32_t rows, int layer,
                                         uint8_t *packed_out, uint16_t *dfly_dst,
                                         bool write_unpacked) {
#if HM_TIER1_EAGER_FUSIONS
    if (!rows) return HM_ENGINE_OK;
    if (!qr_full || !q_norm || !kv_full || !kv_norm || !positions ||
        (!write_unpacked && !packed_out) || (write_unpacked && dfly_dst))
        return HM_ENGINE_E_INVALID;
    if (write_unpacked)
        k_qnorm_and_pack_window<true><<<dim3(rows, 2u), 256, 0, g_stream>>>(
            qr_full, q_norm, kv_full, kv_norm, positions, layer, packed_out, dfly_dst, g_err);
    else
        k_qnorm_and_pack_window<false><<<dim3(rows, 2u), 256, 0, g_stream>>>(
            qr_full, q_norm, kv_full, kv_norm, positions, layer, packed_out, dfly_dst, g_err);
    return hipGetLastError() == hipSuccess ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
#else
    (void)qr_full; (void)q_norm; (void)kv_full; (void)kv_norm; (void)positions;
    (void)rows; (void)layer; (void)packed_out; (void)dfly_dst; (void)write_unpacked;
    return HM_ENGINE_E_INVALID;
#endif
}
hm_engine_status_t head_gemv_local_argmax(const TensorRef &w, const uint16_t *x, uint32_t rows,
                                          uint32_t col_off, uint32_t *tokens, float *vals,
                                          uint32_t *scratch_counters, const float *main_logits,
                                          const uint32_t *indices) {
#if HM_TIER1_EAGER_FUSIONS
    if (!rows || rows > 16u || !w.rows || w.rows > 65535u || !w.cols || (w.cols % 32u) ||
        !w.ptr || !x || !tokens || !vals || !scratch_counters ||
        (uintptr_t(scratch_counters) & 7u) != 0u || (uintptr_t(x) & 15u) != 0u ||
        (!w.is_zip3 && (uintptr_t(w.ptr) & 15u) != 0u) ||
        bool(main_logits) != bool(indices))
        return HM_ENGINE_E_INVALID;
    auto *best_keys = reinterpret_cast<uint64_t *>(scratch_counters);
    auto *done_counts = scratch_counters + 32u;
    const bool add_main = main_logits != nullptr;
    const bool sm_aligned = w.is_zip3 && (uintptr_t(w.zip3.sign_mantissa) & 7u) == 0u;
    auto launch = [&]<unsigned R, bool Packed, bool AddMain, bool Exact, bool SmNt>() {
        dim3 grid((w.rows + 3u) / 4u, (rows + R - 1u) / R);
        k_head_gemv_argmax<R, Packed, AddMain, Exact, SmNt><<<grid, 128, 0, g_stream>>>(
            reinterpret_cast<const hm::ZipStrip *>(x), reinterpret_cast<const uint16_t *>(w.ptr),
            w.zip3, rows, w.rows, w.cols, col_off, tokens, vals, best_keys, done_counts,
            main_logits, indices, g_err);
    };
    auto dispatch_mode = [&]<unsigned R, bool Exact>() {
        if (w.is_zip3) {
            if (sm_aligned) {
                if (add_main) launch.template operator()<R, true, true, Exact, true>();
                else launch.template operator()<R, true, false, Exact, true>();
            } else {
                if (add_main) launch.template operator()<R, true, true, Exact, false>();
                else launch.template operator()<R, true, false, Exact, false>();
            }
        } else {
            if (add_main) launch.template operator()<R, false, true, Exact, true>();
            else launch.template operator()<R, false, false, Exact, true>();
        }
    };
    switch (rows) {
    case 1u: dispatch_mode.template operator()<1, true>(); break;
    case 2u: dispatch_mode.template operator()<2, true>(); break;
    case 3u: dispatch_mode.template operator()<3, true>(); break;
    case 4u: dispatch_mode.template operator()<4, true>(); break;
    case 5u: dispatch_mode.template operator()<5, true>(); break;
    case 6u: dispatch_mode.template operator()<6, true>(); break;
    case 7u: dispatch_mode.template operator()<7, true>(); break;
    case 8u: dispatch_mode.template operator()<8, true>(); break;
    case 9u: dispatch_mode.template operator()<9, true>(); break;
    default: dispatch_mode.template operator()<8, false>(); break;
    }
    return hipGetLastError() == hipSuccess ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
#else
    (void)w; (void)x; (void)rows; (void)col_off; (void)tokens; (void)vals; (void)scratch_counters;
    (void)main_logits; (void)indices;
    return HM_ENGINE_E_INVALID;
#endif
}
hm_engine_status_t hc_pre_rmsnorm(const uint16_t *x, const float *pre, uint32_t pre_stride,
                                 const uint16_t *weight, uint32_t rows, uint16_t *y) {
    k_hc_pre_rmsnorm<<<rows, 256, 0, g_stream>>>(reinterpret_cast<const Bf8 *>(x), pre, pre_stride,
        reinterpret_cast<const Bf8 *>(weight), reinterpret_cast<Bf8 *>(y), g_err);
    return hipGetLastError() == hipSuccess ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
}
void hc_post(const uint16_t *x, const uint16_t *resid, const float *out24, uint32_t rows,
             uint16_t *y) {
    if (rows) k_hc_post<<<rows, 256, 0, g_stream>>>(reinterpret_cast<const Bf8 *>(x),
        reinterpret_cast<const Bf8 *>(resid), out24, reinterpret_cast<Bf8 *>(y));
}
void rope_apply_heads(uint16_t *x, const uint32_t *positions, uint32_t rows, uint32_t heads,
                      uint32_t head_dim, uint32_t last_dims, int layer) {
    if (rows) k_rope_heads<<<dim3(rows, (heads+7)/8), 256, 0, g_stream>>>(x, positions, heads, head_dim,
                                                                  last_dims, layer);
}
void rope_apply(uint16_t *x, const uint32_t *positions, uint32_t rows, uint32_t width,
                uint32_t last_dims, int layer, int inverse) {
    if (rows) k_rope<<<rows, 32, 0, g_stream>>>(x, positions, width, last_dims, layer, inverse);
}
void hc_mean(const uint16_t *h, uint32_t rows, uint16_t *out, uint32_t out_off,
             uint32_t out_stride) {
    if (rows) k_hc_mean<<<rows, 256, 0, g_stream>>>(h, out, out_off, out_stride);
}
void swiglu_bf16(const uint16_t *gate, const uint16_t *up, const float *route, uint32_t rows,
                 uint32_t inter, uint16_t *out) {
    if (rows) k_swiglu<<<rows, 256, 0, g_stream>>>(gate, up, route, inter, out);
}
void mul_cast_bf16(const float *x, float scale, uint16_t *y, size_t n) {
    size_t b = (n + 255) / 256;
    if (b) k_mul_cast<<<unsigned(b), 256, 0, g_stream>>>(x, scale, y, n);
}
void scale_round_bf16_to_f32(const uint16_t *x, float scale, float *y, size_t n) {
    size_t b = (n + 255) / 256;
    if (b) k_scale_round<<<unsigned(b), 256, 0, g_stream>>>(x, scale, y, n);
}
void bias_cast_bf16(const float *x, const uint16_t *bias, uint16_t *y, uint32_t rows,
                    uint32_t cols) {
    if (rows) k_bias_cast<<<rows, 256, 0, g_stream>>>(x, bias, y, cols);
}
void copy_cols_bf16(const uint16_t *src, uint32_t rows, uint32_t cols, uint32_t col_off,
                    uint32_t total_cols, uint16_t *dst) {
    if (rows) k_copy_cols_b<<<rows, 256, 0, g_stream>>>(src, rows, cols, col_off, total_cols, dst);
}
void copy_cols_f32(const float *src, uint32_t rows, uint32_t cols, uint32_t col_off,
                   uint32_t total_cols, float *dst) {
    if (rows) k_copy_cols_f<<<rows, 256, 0, g_stream>>>(src, rows, cols, col_off, total_cols, dst);
}
void dequant_engram_rows(const uint8_t *payload, uint16_t *out, uint32_t rows,
                         const DecodeState *decode, unsigned layer, const uint64_t *guard) {
    if (rows) k_dequant_engram<<<rows,256,0,g_stream>>>(payload,out,decode,layer,guard,g_err);
}

bool cp_transfer(const CpBuffers *slot, const uint64_t *guard, const void *src, void *dst,
                 unsigned bytes) {
    if (!bytes || bytes%sizeof(uint4) || bool(src) == bool(dst)) return false;
    unsigned words = bytes/sizeof(uint4);
    k_cp_transfer<<<(words+255)/256,256,0,g_stream>>>(slot,guard,static_cast<const uint4 *>(src),
                                                   static_cast<uint4 *>(dst),words,g_err);
    return hipGetLastError() == hipSuccess;
}
void engram_gate(const uint16_t *x, const uint16_t *kv, const uint16_t *qw, const uint16_t *kw,
                 const uint8_t *mask, uint32_t rows, uint16_t *out) {
    if (rows) k_engram_gate<<<rows * 4, 256, 0, g_stream>>>(x, kv, qw, kw, mask, out);
}
void compression_step(const float *kv_cur, const float *gate_cur, uint32_t rows,
                      uint32_t start_pos, float *state_kv, float *state_gate, float *kv_pairs,
                      float *gate_pairs, const DecodeState *decode, unsigned compressor) {
    if (!rows) return;
    unsigned pairs = (rows+(decode ? 1u : start_pos&1u))/2;
    k_compress_step<<<pairs ? pairs : 1, 512, 0, g_stream>>>(kv_cur, gate_cur, rows, start_pos, state_kv,
                                             state_gate, kv_pairs, gate_pairs, decode, compressor);
}
void pack_q_index(const uint16_t *q, uint8_t *out, uint32_t rows) {
    if (rows) k_pack_q_index<<<dim3(rows, 4), 256, 0, g_stream>>>(q, out);
}
void table_fill_rows(uint32_t *dst, const uint32_t *src, uint32_t rows, uint32_t stride, unsigned used) {
    if (rows && used) k_table_fill<<<rows, used <= 32 ? 32 : 256, 0, g_stream>>>(dst, src, stride, used);
}
void fill_index_lengths(const uint32_t *positions, uint32_t cr, uint32_t rows, uint32_t *lengths) {
    if (rows) {
        uint32_t blocks = (rows + 255) / 256;
        k_fill_index_lengths<<<blocks, 256, 0, g_stream>>>(positions, cr, rows, lengths);
    }
}
void fill_identity_topk(const uint32_t *positions, uint32_t cr, uint32_t rows, uint32_t *topk_pos,
                        uint32_t *cand_ids) {
    if (rows) k_fill_identity_topk<<<rows, 256, 0, g_stream>>>(positions, cr, topk_pos, cand_ids);
}
void fill_group_bounds(uint32_t p0, uint32_t cr, uint32_t gcount, uint32_t *last,
                       uint32_t *start) {
    if (gcount) {
        uint32_t blocks = (gcount + 255) / 256;
        k_fill_group_bounds<<<blocks, 256, 0, g_stream>>>(p0, cr, gcount, last, start);
    }
}
void shared_kv_indices(int32_t *out, const uint32_t *positions, uint32_t rows, uint32_t width,
                       uint32_t w_start, uint32_t win_span, uint32_t cr,
                       const uint32_t *picks, const int32_t *unpacked) {
    if (rows && width)
        k_shared_kv_indices<<<dim3((width + 255) / 256, rows), 256, 0, g_stream>>>(
            out, positions, width, w_start, win_span, cr, picks, unpacked,g_err);
}
void store_u32(uint32_t *dst, uint32_t value) { k_store_u32<<<1, 1, 0, g_stream>>>(dst, value); }
void gather_rows_bf16(const uint16_t *src, uint32_t src_cols, const uint32_t *rows,
                      uint32_t count, uint16_t *dst) {
    if (count) k_gather_rows<<<count, 256, 0, g_stream>>>(src, src_cols, rows, dst);
}
void scatter_add_rows_bf16_to_f32(const uint16_t *src, uint32_t cols, const uint32_t *rows,
                                  uint32_t count, float *dst) {
    if (count) k_scatter_add_rows_f32<<<count, 256, 0, g_stream>>>(src, cols, rows, dst);
}
void window_build_temp(uint8_t *packed_window, const uint8_t *ring, const uint8_t *cur_packed,
                       uint32_t w_start, uint32_t p0, uint32_t rows, uint8_t *save) {
    if (!rows) return;
    uint32_t total = p0 + rows - w_start;
    k_window_temp<<<total, kWindowBytes / 4, 0, g_stream>>>(
        packed_window, ring, cur_packed, w_start, p0, save);
}
void window_ring_update(uint8_t *ring, const uint8_t *cur_packed, uint32_t p0, uint32_t rows) {
    if (!rows) return;
    uint32_t tail = rows > uint32_t(kWindow) ? uint32_t(kWindow) : rows;
    uint32_t skip = rows - tail;
    k_window_update<<<tail, kWindowBytes / 4, 0, g_stream>>>(
        ring, cur_packed + size_t(skip) * kWindowBytes, p0 + skip);
}
void window_restore_span(uint8_t *ring, const uint8_t *snap, uint32_t p0, uint32_t row_start,
                         uint32_t rows, uint32_t packed_start) {
    rows = journal_restore_count(rows);
    if (rows) k_window_restore_span<<<dim3(rows, kLayers), kWindowBytes / 4, 0, g_stream>>>(
        ring, snap, p0, row_start, rows, packed_start);
}
void spec_comp_save(float *save_kv, float *save_gate, const float *kv_cur, const float *gate_cur,
                    uint32_t row0, uint32_t rows) {
    if (rows) k_spec_comp_save<<<rows, 512, 0, g_stream>>>(save_kv, save_gate, kv_cur, gate_cur,
                                                           row0, rows);
}
void unpack_fp8_rows(const uint8_t *src, uint16_t *dst, uint32_t rows) {
    if (rows) k_unpack_fp8<<<rows, 256, 0, g_stream>>>(src, dst, rows);
}
void compress_multi(Engine &e, const AttentionBatch *batch, unsigned compressor, const uint16_t *norm) {
    k_compress_multi<<<batch->rows,256,0,g_stream>>>(batch,e.comp_kv_f32,e.comp_gate_f32,
        e.comp_state,compressor,norm,e.comp_latent,e.group_last_dev,e.group_start_dev,g_err);
}
void multi_tables(Engine &e, const AttentionBatch *batch, unsigned first, unsigned count,
                  unsigned stride, bool groups, bool store_dfly) {
    auto run = [&]<bool Groups>() {
        k_multi_tables<Groups><<<count,256,0,g_stream>>>(batch,e.page_table_dev,first,stride,
            e.seq_page_table_tmp,store_dfly ? e.dfly_global_kv : nullptr,e.dfly_kv_page_cap,e.comp_latent);
    };
    if (groups) run.template operator()<true>();
    else run.template operator()<false>();
}
void multi_picks(Engine &e, const AttentionBatch *batch, unsigned stage, unsigned base) {
    auto *saved = e.plan.spec_verify ? e.dfly_topk_save+(stage*kSpecCompMaxRows+base)*kIndexTopK : nullptr;
    k_multi_picks<<<batch->rows,256,0,g_stream>>>(batch,stage,e.topk_pos+base*kIndexTopK,saved,e.dfly_picks);
}
void attention_kv_build_multi(Engine &e, const AttentionBatch &batch, unsigned layer,
                              unsigned source, unsigned cr, unsigned base, bool reuse) {
    auto *desc = e.attention_batches+layer+(base ? kLayers : 0);
#if HM_TIER1_EAGER_FUSIONS
    if (e.tier1_fusions && can_fuse_multi_kv_window(batch, cr, reuse)) {
        const unsigned kv_blocks = reuse ? batch.windows : batch.keys;
        k_multi_kv_window_m1<<<kv_blocks + batch.rows, 256, 0, g_stream>>>(
            desc, e.window_ring, e.packed_qkv, e.kv_pages, e.page_table_dev, e.kv_page_slot_count,
            source, layer, e.attn_kv, e.attn_idx, e.attn_idx_batch, cr,
            e.topk_pos + base * kIndexTopK, reuse, kv_blocks, g_err);
        return;
    }
#endif
    k_multi_kv<<<reuse ? batch.windows : batch.keys,256,0,g_stream>>>(desc,e.window_ring,e.packed_qkv,e.kv_pages,
        e.page_table_dev,e.kv_page_slot_count,source,layer,e.attn_kv,e.attn_idx,e.spec_snap,
        cr,e.topk_pos+base*kIndexTopK,reuse,g_err);
    k_multi_window<<<batch.rows,256,0,g_stream>>>(desc,e.window_ring,e.packed_qkv,
        layer,cr,e.attn_idx,e.attn_idx_batch,e.topk_pos+base*kIndexTopK,g_err);
}

void attention_kv_build(const uint8_t *window_packed, uint32_t win_count, const uint8_t *pages,
                        const uint32_t *table, uint32_t page_count, uint32_t source,
                        const int32_t *topk_pos, uint32_t topk_n, uint16_t *kv_out,
                        int32_t *idx_out, bool reuse) {
    k_attn_kv_build<<<win_count + (reuse ? 0 : topk_n), 256, 0, g_stream>>>(
        window_packed, win_count, pages, table, page_count, source, topk_pos, topk_n, kv_out,
        idx_out, nullptr, 0, 0, false,g_err);
}

hm_engine_status_t decode_kv_prep_m1(uint8_t *ring, const uint8_t *cur_packed, uint32_t w_start,
                                     uint32_t p0, const uint8_t *pages, const uint32_t *table,
                                     uint32_t page_count, uint32_t source, const int32_t *topk_pos,
                                     uint32_t topk_n, uint16_t *kv_out, int32_t *idx_out,
                                     bool reuse) {
#if HM_TIER1_EAGER_FUSIONS
    if (!ring || !cur_packed || !kv_out || !idx_out || w_start > p0) return HM_ENGINE_E_INVALID;
    const uint32_t win_count = p0 - w_start + 1u;
    k_decode_kv_prep_m1<<<win_count + (reuse ? 0u : topk_n), 256, 0, g_stream>>>(
        ring, cur_packed, w_start, p0, pages, table, page_count, source, topk_pos, topk_n, kv_out,
        idx_out, g_err);
    return hipGetLastError() == hipSuccess ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
#else
    (void)ring; (void)cur_packed; (void)w_start; (void)p0; (void)pages; (void)table;
    (void)page_count; (void)source; (void)topk_pos; (void)topk_n; (void)kv_out; (void)idx_out;
    (void)reuse;
    return HM_ENGINE_E_INVALID;
#endif
}

hm_engine_status_t attention_kv_build_direct(const uint8_t *ring, const uint8_t *cur_packed,
                                             uint32_t w_start, uint32_t p0, uint32_t cnt,
                                             uint8_t *save, const uint8_t *pages,
                                             const uint32_t *table, uint32_t page_count,
                                             uint32_t source, uint32_t n_run, uint16_t *kv_out,
                                             int32_t *idx_out, bool reuse) {
#if HM_TIER1_EAGER_FUSIONS
    if (!ring || !cur_packed || !cnt || !kv_out || !idx_out || w_start > p0)
        return HM_ENGINE_E_INVALID;
    const uint32_t win_count = p0 + cnt - w_start;
    k_attn_kv_build_direct<<<win_count + (reuse ? 0u : n_run), 256, 0, g_stream>>>(
        ring, cur_packed, w_start, p0, win_count, save, pages, table, page_count, source, n_run,
        kv_out, idx_out, g_err);
    return hipGetLastError() == hipSuccess ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
#else
    (void)ring; (void)cur_packed; (void)w_start; (void)p0; (void)cnt; (void)save; (void)pages;
    (void)table; (void)page_count; (void)source; (void)n_run; (void)kv_out; (void)idx_out;
    (void)reuse;
    return HM_ENGINE_E_INVALID;
#endif
}

hm_engine_status_t ring_update_and_shared_indices(uint8_t *ring, const uint8_t *cur_packed,
                                                  uint32_t p0, uint32_t cnt, int32_t *out,
                                                  const uint32_t *positions, uint32_t width,
                                                  uint32_t w_start, uint32_t win_span, uint32_t cr,
                                                  const uint32_t *picks, const int32_t *unpacked) {
#if HM_TIER1_EAGER_FUSIONS
    if (!cnt) return HM_ENGINE_OK;
    if (!ring || !cur_packed || !out || !positions) return HM_ENGINE_E_INVALID;
    const uint32_t tail = cnt > uint32_t(kWindow) ? uint32_t(kWindow) : cnt;
    const uint32_t skip = cnt - tail;
    const uint32_t idx_blocks_per_row = (width + 255u) / 256u;
    const uint32_t total_blocks = tail + cnt * idx_blocks_per_row;
    k_ring_update_and_shared_indices<<<total_blocks, 256, 0, g_stream>>>(
        ring, cur_packed, p0, tail, skip, out, positions, width, idx_blocks_per_row, w_start,
        win_span, cr, picks, unpacked, g_err);
    return hipGetLastError() == hipSuccess ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
#else
    (void)ring; (void)cur_packed; (void)p0; (void)cnt; (void)out; (void)positions; (void)width;
    (void)w_start; (void)win_span; (void)cr; (void)picks; (void)unpacked;
    return HM_ENGINE_E_INVALID;
#endif
}

void decode_groups(Engine &e, unsigned cr, unsigned groups) {
    k_decode_groups<<<1,64,0,g_stream>>>(e.decode,cr,groups,e.kv_page_slot_count,
                                        e.group_last_dev,e.group_start_dev,e.seq_page_table_tmp);
}

void decode_gather(Engine &e, unsigned layer, unsigned source, unsigned rows, int stage, bool reuse) {
    unsigned cr = compress_ratio(layer), width = decode_width(cr);
    k_attn_kv_build<true><<<(reuse ? kWindow : width)+rows-1,256,0,g_stream>>>(
        e.packed_qkv,0,e.kv_pages,nullptr,e.kv_page_slot_count,source,nullptr,0,
        e.attn_kv,e.attn_idx,e.decode,layer,cr,reuse,g_err);
    k_decode_update<<<rows,256,0,g_stream>>>(e.decode,layer,cr,width,e.packed_qkv,e.attn_idx,
                                            e.attn_idx_batch,stage,e.dfly_topk_save,e.spec_snap);
}

void attention_kv_build_batch(const uint8_t *window_packed, LongKvBatch batch,
                              const uint8_t *pages, const uint32_t *table, uint32_t page_count,
                              uint32_t source, const int32_t *topk_pos, uint16_t *kv_out,
                              int32_t *idx_out, bool reuse) {
    uint32_t windows = (batch.span + batch.rows - 1) / batch.rows;
    k_attn_kv_build_batch<<<dim3((reuse ? 0 : batch.max_picks) + windows, batch.rows), 256, 0, g_stream>>>(
        window_packed, batch, pages, table, page_count, source, topk_pos, kv_out, idx_out, reuse,g_err);
}
void moe_route(const float *logits, const float *bias, const float *bias_vl,
               const uint8_t *image_mask, uint32_t rows, uint32_t experts, uint32_t topk,
               uint32_t *ids, float *weights, bool round_bf16) {
    if (rows)
        k_moe_route<<<(rows + 3u) / 4u, 128, 0, g_stream>>>(logits, bias, bias_vl, image_mask,
                                                            rows, experts, topk, ids, weights, round_bf16);
}
bool moe_bucket_jobs(const uint32_t *ids, uint32_t *counts, uint32_t *offsets, uint32_t *jobs,
                     uint32_t rows, uint32_t topk, uint32_t experts) {
    if (!rows || !topk || !experts || experts > 512u) return false;
    uint32_t size = rows * topk;
    if (hipMemsetAsync(counts, 0, size_t(experts) * sizeof(uint32_t), g_stream) != hipSuccess)
        return false;
    k_moe_count<<<(size + 127u) / 128u, 128, 0, g_stream>>>(ids, counts, size, experts, g_err);
    k_moe_scan<<<1, 32, 0, g_stream>>>(counts, offsets, experts);
    k_moe_scatter<<<(size + 127u) / 128u, 128, 0, g_stream>>>(ids, counts, offsets, jobs, size, experts);
    return hipGetLastError() == hipSuccess;
}
void logits_local_argmax(const float *logits, uint32_t rows, uint32_t n_local, uint32_t col_off,
                         uint32_t *tokens, float *vals, const uint32_t *ids) {
    if (rows)
        k_logits_argmax<<<rows, 256, 0, g_stream>>>(logits, n_local, col_off, tokens, vals, ids, g_err);
}
void logits_local_gumbel(const float *logits, uint32_t rows, uint32_t n_local, uint32_t col_off,
                         float inv_temp, uint64_t seed, uint64_t step, uint32_t rank,
                         uint32_t *tokens, float *scores) {
    if (rows)
        k_logits_gumbel<<<rows, 256, 0, g_stream>>>(logits, n_local, col_off, inv_temp, seed, step,
                                                    rank, tokens, scores, g_err);
}
void logits_softmax_stats(const float *logits, const SoftmaxStatsParams *params, uint32_t count,
                          uint32_t n_local, float *out_max, float *out_sum,
                          float *save_dst, uint32_t save_stride) {
    if (count && n_local)
        k_logits_softmax_stats<<<count, 256, 0, g_stream>>>(logits, params, n_local, out_max,
                                                            out_sum, save_dst, save_stride, g_err);
}
void logits_verify_stats(const float *logits, const SoftmaxStatsParams *params, uint32_t count,
                         uint32_t n_local, uint32_t col_off, float *out_max, float *out_sum,
                         float *out_draft_logit) {
    if (count && n_local)
        k_logits_verify_stats<<<count, 256, 0, g_stream>>>(logits, params, n_local, col_off,
                                                           out_max, out_sum, out_draft_logit, g_err);
}
void logits_sample_shard(const float *logits, const SampleShardParams *params, uint32_t count,
                         uint32_t n_local, uint32_t col_off, uint32_t *out_tokens,
                         float *out_logits) {
    if (count && n_local)
        k_logits_sample_shard<<<count, 256, 0, g_stream>>>(logits, params, n_local, col_off,
                                                           out_tokens, out_logits, g_err);
}
void logits_residual_sum(const float *p_logits, const float *q_logits,
                         const ResidualRowParams *params, uint32_t count, uint32_t n_local,
                         uint32_t q_stride, float *out_sums) {
    if (count && n_local)
        k_logits_residual_sum<<<count, 256, 0, g_stream>>>(p_logits, q_logits, params, n_local,
                                                           q_stride, out_sums, g_err);
}
void logits_sample_residual(const float *p_logits, const float *q_logits,
                            const ResidualRowParams *params, uint32_t count, uint32_t n_local,
                            uint32_t q_stride, uint32_t col_off, uint32_t *out_tokens) {
    if (count && n_local)
        k_logits_sample_residual<<<count, 256, 0, g_stream>>>(p_logits, q_logits, params, n_local,
                                                              q_stride, col_off, out_tokens, g_err);
}
void draft_metadata(Engine &e, const DsparkBatch &batch) {
    k_draft_metadata<<<batch.size,32,0,g_stream>>>(batch,e.group_start_dev,e.group_last_dev);
}
void draft_context(Engine &e, const DsparkBatch &batch, unsigned stage) {
    static_assert(size_t(kSpecSlots)*(kWindow+kMtpBlock)*kHeadDim*2 <= kAttnKvBytes);
    k_draft_context<<<dim3(batch.width,batch.size),256,0,g_stream>>>(batch,
        reinterpret_cast<const uint16_t *>(e.mtp_ring),stage,e.kv_full,e.attn_kv,e.attn_idx_batch);
}
void head_add_markov(const float *main_logits, const float *markov_bias, uint32_t rows,
                     uint32_t n_local, const uint32_t *indices, float *out) {
    if (rows) k_head_add<<<rows,256,0,g_stream>>>(main_logits,markov_bias,n_local,indices,out);
}
void slice_cols_bf16(const uint16_t *src, uint32_t rows, uint32_t src_cols, uint32_t col_off,
                     uint32_t cols, uint16_t *dst) {
    if (rows) k_slice_cols<<<rows, 256, 0, g_stream>>>(src, src_cols, col_off, cols, dst);
}
void ring_scatter_bf16(uint16_t *ring, const uint16_t *values, const uint32_t *positions,
                       uint32_t rows) {
    if (rows) k_ring_scatter<<<rows, 256, 0, g_stream>>>(ring, values, positions);
}
void add_f32_inplace(float *dst, const float *src, size_t n) {
    size_t blocks = (n + 255) / 256;
    if (blocks) k_add_f32<<<unsigned(blocks), 256, 0, g_stream>>>(dst, src, n);
}
void image_merge(uint16_t *emb, const uint8_t *kinds, const uint32_t *embed_rows,
                 uint32_t rows, const uint16_t *img_start, const uint16_t *img_end,
                 const uint16_t *img_newline, const uint16_t *img_embeds) {
    if (rows) k_image_merge<<<rows, 256, 0, g_stream>>>(emb, kinds, embed_rows, img_start, img_end,
                                                       img_newline, img_embeds);
}
void vision_rope(uint16_t *x, uint32_t n_h, uint32_t n_w, uint32_t heads, uint32_t head_dim) {
    uint32_t tokens = n_h * n_w;
    if (tokens) k_vision_rope<<<tokens, heads * 32, 0, g_stream>>>(x, n_h, n_w, heads, head_dim);
}
void vision_rope_range(uint16_t *x, uint32_t row_off, uint32_t count, uint32_t n_w) {
    if (count) k_vision_rope_range<<<count, 512, 0, g_stream>>>(x, row_off, n_w);
}
void vision_v1b_patch_embed_bias(const uint16_t *patch_dev, const uint16_t *patch_w_padded,
                                 const uint16_t *patch_b, uint16_t *x, uint32_t rows) {
    if (!rows) return;
    dim3 grid(1024u / 128u, (rows + 63u) / 64u);
    k_vision_gemm_64x128<VisionGemmEp::BiasCast><<<grid, 256, 0, g_stream>>>(
        patch_dev, patch_w_padded, patch_b, x, rows, 1024u, 608u, g_err);
}
void vision_v1b_norm_wqkv_rope(const uint16_t *x, const uint16_t *norm1, uint16_t *y,
                               const uint16_t *wqkv_w, const uint16_t *wqkv_b, uint16_t *qkv,
                               uint32_t rows, uint32_t n_w) {
    if (!rows) return;
    if (rows >= 2048u)
        k_vision_norm_wqkv_rope<64u><<<(rows + 63u) / 64u, 256, 0, g_stream>>>(
            x, norm1, y, wqkv_w, wqkv_b, qkv, rows, n_w, g_err);
    else
        k_vision_norm_wqkv_rope<32u><<<(rows + 31u) / 32u, 256, 0, g_stream>>>(
            x, norm1, y, wqkv_w, wqkv_b, qkv, rows, n_w, g_err);
}
void vision_v1b_wo_res_norm(const uint16_t *attn, const uint16_t *wo_w, const uint16_t *wo_b,
                            uint16_t *x, const uint16_t *norm2, uint16_t *y, uint32_t rows) {
    if (!rows) return;
    if (rows >= 2048u)
        k_vision_wo_res_norm<64u><<<(rows + 63u) / 64u, 256, 0, g_stream>>>(
            attn, wo_w, wo_b, x, norm2, y, rows, g_err);
    else
        k_vision_wo_res_norm<32u><<<(rows + 31u) / 32u, 256, 0, g_stream>>>(
            attn, wo_w, wo_b, x, norm2, y, rows, g_err);
}
void vision_v1b_mlp_w1_silu(const uint16_t *y, const uint16_t *mlp_w1, uint16_t *mid,
                            uint32_t rows) {
    if (!rows) return;
    dim3 grid(2816u / 64u, (rows + 63u) / 64u);
    k_vision_mlp_w1_silu<<<grid, 256, 0, g_stream>>>(y, mlp_w1, mid, rows, g_err);
}
void vision_v1b_mlp_w2_res(const uint16_t *mid, const uint16_t *mlp_w2, uint16_t *x, uint32_t rows) {
    if (!rows) return;
    dim3 grid(1024u / 128u, (rows + 63u) / 64u);
    k_vision_gemm_64x128<VisionGemmEp::ResAdd><<<grid, 256, 0, g_stream>>>(
        mid, mlp_w2, nullptr, x, rows, 1024u, 2816u, g_err);
}
void vision_v1b_norm_grid(const uint16_t *x, const uint16_t *norm_w, uint16_t *grid,
                          uint32_t n_h, uint32_t n_w) {
    uint32_t nllm = ((n_h + 2u) / 3u) * ((n_w + 2u) / 3u);
    if (nllm) k_vision_norm_grid<<<nllm, 128, 0, g_stream>>>(x, norm_w, grid, n_h, n_w, g_err);
}
void vision_v1b_aligner_w1_gelu(const uint16_t *grid, const uint16_t *w1, const uint16_t *b1,
                                uint16_t *out, uint32_t llm_rows) {
    if (!llm_rows) return;
    dim3 grid_dim(5120u / 128u, (llm_rows + 63u) / 64u);
    k_vision_gemm_64x128<VisionGemmEp::BiasGelu><<<grid_dim, 256, 0, g_stream>>>(
        grid, w1, b1, out, llm_rows, 5120u, 9216u, g_err);
}
void vision_v1b_aligner_w2_bias(const uint16_t *mid, const uint16_t *w2, const uint16_t *b2,
                                uint16_t *out, uint32_t llm_rows) {
    if (!llm_rows) return;
    dim3 grid_dim(5120u / 128u, (llm_rows + 63u) / 64u);
    k_vision_gemm_64x128<VisionGemmEp::BiasCast><<<grid_dim, 256, 0, g_stream>>>(
        mid, w2, b2, out, llm_rows, 5120u, 5120u, g_err);
}
void vision_attention(const uint16_t *qkv, uint16_t *out, unsigned n, VisionAttention mode) {
    if (!n) return;
    if (mode == VisionAttention::Reference)
        k_vision_attn<<<(n+3)/4,256,0,g_stream>>>(qkv,out,n,16,64);
    else if (mode == VisionAttention::Strict)
        k_vision_attn_tiled_strict<<<dim3((n+31)/32,16),128,0,g_stream>>>(qkv,out,n,16,64,g_err);
    else
        k_vision_attn_wmma<<<dim3((n+63)/64,16),128,0,g_stream>>>(qkv,out,n,g_err);
}
void vision_attention_dpp_v2_slice(const uint16_t *qkv, uint16_t *out, uint32_t n_tokens,
                                   uint32_t head_off, uint32_t head_count,
                                   uint32_t q_tile_off, uint32_t q_tile_count) {
    if (!n_tokens || !head_count || !q_tile_count) return;
    if (vision_order::use_large_tile(n_tokens))
        k_vision_attn_dpp_v2<256u><<<dim3(q_tile_count, head_count), 256, 0, g_stream>>>(
            qkv, out, n_tokens, head_off, q_tile_off, g_err);
    else
        k_vision_attn_dpp_v2<128u><<<dim3(q_tile_count, head_count), 128, 0, g_stream>>>(
            qkv, out, n_tokens, head_off, q_tile_off, g_err);
}
void vision_attention_dpp_v2(const uint16_t *qkv, uint16_t *out, uint32_t n_tokens) {
    if (!n_tokens) return;
    unsigned br = vision_order::use_large_tile(n_tokens) ? vision_order::kDppV2TileLarge
                                                         : vision_order::kDppV2TileSmall;
    vision_attention_dpp_v2_slice(qkv, out, n_tokens, 0u, 16u, 0u, (n_tokens + br - 1u) / br);
}
void vision_silu_mul(const uint16_t *w1out, uint16_t *y, uint32_t rows, uint32_t inter) {
    if (rows) k_vision_silu<<<rows, 256, 0, g_stream>>>(w1out, y, inter);
}
void vision_gelu_bf16(const float *x, uint16_t *y, size_t n) {
    size_t b = (n + 255) / 256;
    if (b) k_vision_gelu<<<unsigned(b), 256, 0, g_stream>>>(x, y, n);
}
void vision_aligner_grid(const uint16_t *x, uint16_t *out, uint32_t n_h, uint32_t n_w,
                         uint32_t dim, uint32_t ratio) {
    uint32_t nllm = ((n_h + ratio - 1) / ratio) * ((n_w + ratio - 1) / ratio);
    if (nllm) k_vision_grid<<<nllm, 256, 0, g_stream>>>(x, out, n_h, n_w, dim, ratio);
}
void rms_norm_f32_bf16(const float *x, const uint16_t *w, uint16_t *y, uint32_t rows,
                       uint32_t width, float eps) {
    if (rows) k_rms_f32<<<rows, 256, 0, g_stream>>>(x, w, y, width, eps);
}
void add_bias_bf16(const uint16_t *x, const uint16_t *bias, uint16_t *y, uint32_t rows,
                   uint32_t cols) {
    if (rows) k_add_bias_b<<<rows, 256, 0, g_stream>>>(x, bias, y, cols);
}
} // namespace ops
} // namespace hmrt
