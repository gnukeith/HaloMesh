#include "common.hpp"

namespace {
using namespace hm;

constexpr unsigned rms_chunk = 256 * 8;
constexpr unsigned rms_cache = 3;

template <bool Cache>
__global__ void rms(const hm_bf16 *x, const hm_bf16 *w, hm_bf16 *y, unsigned width, float eps,
                    uint32_t *err) {
    __shared__ float sums[8];
    unsigned tid = threadIdx.x;
    x += size_t(blockIdx.x) * width;
    y += size_t(blockIdx.x) * width;
    using Eight = unsigned short __attribute__((ext_vector_type(8)));
    // Odd row strides and the ABI's two-byte alignment can misalign any row.
    uintptr_t addresses = uintptr_t(x) | uintptr_t(y) | uintptr_t(w);
    unsigned bulk = (addresses & 15) ? 0 : width & ~7u;
    // Keep short rows in registers across the reduction. Longer rows
    // stream their vectors again instead of spilling to scratch.
    Eight cached[rms_cache];
    unsigned chunks = Cache ? rms_cache : (bulk + rms_chunk - 1) / rms_chunk;
    float ss = 0;
    for (unsigned k = 0; k < chunks; k++) {
        unsigned i = tid * 8 + k * rms_chunk;
        if (i >= bulk) continue;
        Eight v = __builtin_bit_cast(Eight, load<uint4>(x + i));
        if constexpr (Cache) cached[k] = v;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float f = expand(v[j]);
            ss += f * f;
        }
    }
    for (unsigned i = bulk + tid; i < width; i += 256) {
        float f = expand(x[i]);
        ss += f * f;
    }
    ss = sum_wave(ss);
    if (tid % 32 == 0) sums[tid / 32] = ss;
    __syncthreads();
    float sum = sum_wave(tid % 32 < 8 ? sums[tid % 32] : 0.f);
    if (!isfinite(sum)) reject(err);
    float inv = rsqrtf(sum / width + eps);
    for (unsigned k = 0; k < chunks; k++) {
        unsigned i = tid * 8 + k * rms_chunk;
        if (i >= bulk) continue;
        Eight v = Cache ? cached[k] : __builtin_bit_cast(Eight, load<uint4>(x + i));
        Eight weights = __builtin_bit_cast(Eight, load<uint4>(w + i));
        bool invalid = false;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            v[j] = bf16(expand(v[j]) * inv * expand(weights[j]));
            invalid |= (v[j] & 0x7f80) == 0x7f80;
        }
        if (invalid) reject(err);
        __builtin_memcpy(__builtin_assume_aligned(y + i, 16), &v, sizeof(v));
    }
    for (unsigned i = bulk + tid; i < width; i += 256)
        store(y, HM_BF16, i, expand(x[i]) * inv * expand(w[i]), err);
}

__device__ inline float sum4(float v, int stride) {
    v += __shfl_xor(v, stride, 16);
    return v + __shfl_xor(v, stride * 2, 16);
}

__global__ void sinkhorn(const float *mix, const float *s, const float *base, float *out,
                         unsigned rows, uint32_t *err) {
    constexpr float eps = 1.e-6f;
    unsigned lane = threadIdx.x % 16, r = blockIdx.x * 8 + threadIdx.x / 16;
    if (r >= rows) return;
    mix += size_t(r) * 24;
    out += size_t(r) * 24;
    if (lane < 8) {
        float z = mix[lane] * s[lane / 4] + base[lane];
        if (!isfinite(z)) reject(err);
        float p = 1.f / (1.f + expf(-z));
        out[lane] = lane < 4 ? p + eps : 2.f * p;
    }
    float a = mix[8 + lane] * s[2] + base[8 + lane];
    if (!isfinite(a)) reject(err);
    a = expf(a - maximum<4>(a));
    a = a / sum4(a, 1) + eps;
    a /= sum4(a, 4) + eps;
    for (int iter = 1; iter < 20; iter++) {
        a /= sum4(a, 1) + eps;
        a /= sum4(a, 4) + eps;
    }
    store(out, HM_FP32, 8 + lane, a, err);
}

template <bool Bucket>
__global__ void select_routes(const float *x, const float *bias, uint32_t *ids, float *weights,
                              uint32_t *counts, unsigned rows, unsigned experts, uint32_t *err) {
    unsigned lane = threadIdx.x % 32, r = blockIdx.x * 4 + threadIdx.x / 32;
    if (r >= rows) return;
    __shared__ float raw[4][512];
    float score[16];
#pragma unroll
    for (unsigned i = 0; i < 16; i++) {
        unsigned e = lane + i * 32;
        score[i] = -INFINITY;
        if (e < experts) {
            float z = x[size_t(r) * experts + e];
            float b = bias[e];
            if (!isfinite(z) || !isfinite(b)) {
                reject(err);
                z = b = 0;
            }
            float v = sqrtf(softplus(z));
            raw[threadIdx.x / 32][e] = v;
            score[i] = v + b;
        }
    }
    __builtin_amdgcn_wave_barrier();
    float total = 0, mine = 0;
    for (unsigned slot = 0; slot < 6; slot++) {
        float best = -INFINITY;
        unsigned id = UINT32_MAX;
#pragma unroll
        for (unsigned i = 0; i < 16; i++) {
            if (score[i] > best) {
                best = score[i];
                id = lane + i * 32;
            }
        }
        float high = maximum<32>(best);
        unsigned chosen = best == high ? id : UINT32_MAX;
        for (int mask = 16; mask; mask >>= 1)
            chosen = min(chosen, __shfl_xor(chosen, mask, 32));
        float value = raw[threadIdx.x / 32][chosen];
        total += value;
        if (lane == slot) {
            ids[r * 6 + slot] = chosen;
            if constexpr (Bucket) atomicAdd(counts + chosen, 1u);
            mine = value;
        }
#pragma unroll
        for (unsigned i = 0; i < 16; i++)
            if (lane + i * 32 == chosen) score[i] = -INFINITY;
    }
    if (lane < 6) weights[r * 6 + lane] = mine / (total + 1.e-20f) * 1.5f;
}

// Scan one wave's worth of contiguous runs, then reuse the histogram as
// write cursors. Scatter restores the final counts without a second buffer.
__global__ void scan(uint32_t *counts, uint32_t *offsets, unsigned experts) {
    unsigned lane = threadIdx.x, start = lane * 16, end = min(start + 16, experts);
    unsigned sum = 0;
    for (unsigned e = start; e < end; e++)
        sum += counts[e];
    unsigned incl = sum;
    for (unsigned delta = 1; delta < 32; delta *= 2) {
        unsigned prev = __shfl_up(incl, delta, 32);
        if (lane >= delta) incl += prev;
    }
    unsigned pos = incl - sum;
    for (unsigned e = start; e < end; e++) {
        offsets[e] = pos;
        pos += counts[e];
        counts[e] = 0;
    }
    if (lane == 31) offsets[experts] = incl;
}

__global__ void scatter(const uint32_t *ids, uint32_t *counts, const uint32_t *offsets,
                        uint32_t *jobs, unsigned size) {
    unsigned i = blockIdx.x * 128 + threadIdx.x;
    if (i < size) {
        unsigned e = ids[i];
        jobs[offsets[e] + atomicAdd(counts + e, 1u)] = i;
    }
}

__global__ void reduce(const float *a, const float *b, const float *c, void *y, hm_dtype_t type,
                       unsigned count, uint32_t *err) {
    unsigned i = blockIdx.x * 256 + threadIdx.x;
    if (i < count) store(y, type, i, reduce3(a[i], b[i], c[i]), err);
}
} // namespace

hm_status_t hm_rmsnorm_bf16(hm_context c, const hm_bf16 *x, const hm_bf16 *w, hm_bf16 *y,
                            uint32_t rows, uint32_t width, float eps) {
    if (!valid(c) || !aligned(x, 2) || !aligned(w, 2) || !aligned(y, 2) || !rows ||
        rows > INT32_MAX / 256 || !width || width > INT32_MAX || !(eps > 0) || !std::isfinite(eps))
        return HM_INVALID_ARGUMENT;
    if (width <= rms_cache * rms_chunk)
        rms<true><<<rows, 256, 0, stream(c)>>>(x, w, y, width, eps, c.device_error);
    else
        rms<false><<<rows, 256, 0, stream(c)>>>(x, w, y, width, eps, c.device_error);
    return launched();
}

hm_status_t hm_mhc_sinkhorn_fp32(hm_context c, const float *mix, const float *s, const float *base,
                                 float *out, uint32_t rows) {
    if (!valid(c) || !aligned(mix, 4) || !aligned(s, 4) || !aligned(base, 4) || !aligned(out, 4) ||
        !rows || rows > INT32_MAX / 16)
        return HM_INVALID_ARGUMENT;
    sinkhorn<<<(rows + 7) / 8, 128, 0, stream(c)>>>(mix, s, base, out, rows, c.device_error);
    return launched();
}

hm_status_t hm_moe_route_topk6_fp32(hm_context c, const float *x, const float *bias, uint32_t *ids,
                                    float *weights, uint32_t *counts, uint32_t *offsets,
                                    uint32_t *jobs, uint32_t rows, uint32_t experts) {
    if (!valid(c) || !aligned(x, 4) || !aligned(bias, 4) || !aligned(ids, 4) ||
        !aligned(weights, 4) || !rows || rows > INT32_MAX / 32 || experts < 6 || experts > 512)
        return HM_INVALID_ARGUMENT;
    if (!counts && !offsets && !jobs) {
        select_routes<false><<<(rows + 3) / 4, 128, 0, stream(c)>>>(
            x, bias, ids, weights, nullptr, rows, experts, c.device_error);
        return launched();
    }
    if (!aligned(counts, 4) || !aligned(offsets, 4) || !aligned(jobs, 4))
        return HM_INVALID_ARGUMENT;
    if (hipMemsetAsync(counts, 0, experts * sizeof(*counts), stream(c)) != hipSuccess)
        return HM_HIP_ERROR;
    select_routes<true><<<(rows + 3) / 4, 128, 0, stream(c)>>>(
        x, bias, ids, weights, counts, rows, experts, c.device_error);
    if (launched() != HM_OK) return HM_HIP_ERROR;
    scan<<<1, 32, 0, stream(c)>>>(counts, offsets, experts);
    if (launched() != HM_OK) return HM_HIP_ERROR;
    scatter<<<(rows * 6 + 127) / 128, 128, 0, stream(c)>>>(ids, counts, offsets, jobs, rows * 6);
    return launched();
}
hm_status_t hm_fp32_reduce3_bf16(hm_context ctx, const float *a, const float *b, const float *c,
                                 void *y, hm_dtype_t type, uint32_t count) {
    if (!valid(ctx) || !aligned(a, 4) || !aligned(b, 4) || !aligned(c, 4) ||
        !valid_output(y, type) || !count || count > INT32_MAX)
        return HM_INVALID_ARGUMENT;
    reduce<<<(count + 255) / 256, 256, 0, stream(ctx)>>>(a, b, c, y, type, count, ctx.device_error);
    return launched();
}
