#include "common.hpp"
#include "router.hpp"
#include "hc.hpp"

namespace {
using namespace hm;

constexpr unsigned rms_chunk = 256 * 8;
constexpr unsigned rms_cache = 3;
using Eight = unsigned short __attribute__((ext_vector_type(8)));

__device__ __forceinline__ Eight hc_strip(Eight input, const hm_bf16 *resid, const float *mix,
                                         hm_bf16 *next, unsigned width, unsigned *err) {
    Eight a = load<Eight>(resid), b = load<Eight>(resid + width);
    Eight c = load<Eight>(resid + 2 * width), d = load<Eight>(resid + 3 * width);
    Eight updated[4], mixed;
    bool invalid = false;
#pragma unroll
    for (unsigned h = 0; h < 4; ++h) {
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            auto v = hc_post(mix, h, input[i], a[i], b[i], c[i], d[i]);
            updated[h][i] = v;
            invalid |= (v & 0x7f80) == 0x7f80;
        }
        __builtin_memcpy(__builtin_assume_aligned(next + h * width, 16), &updated[h], sizeof(Eight));
    }
    if (invalid) reject(err);
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
        mixed[i] = hc_collapse(mix, updated[0][i], updated[1][i], updated[2][i], updated[3][i]);
    return mixed;
}

__device__ __forceinline__ float strip_squares(Eight v, float ss) {
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        float f = expand(v[j]);
        ss = fmaf(f, f, ss);
    }
    return ss;
}

__device__ __forceinline__ void norm_strip(Eight v, const hm_bf16 *w, hm_bf16 *out, float inv,
                                           unsigned *err) {
    Eight weights = load<Eight>(w);
    bool invalid = false;
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        v[j] = bf16(expand(v[j]) * inv * expand(weights[j]));
        invalid |= (v[j] & 0x7f80) == 0x7f80;
    }
    if (invalid) reject(err);
    __builtin_memcpy(__builtin_assume_aligned(out, 16), &v, sizeof(v));
}

template <bool Cache, bool Post>
__device__ __forceinline__ void rms_body(const hm_bf16 *x, const hm_bf16 *w, hm_bf16 *y,
                                         unsigned width, unsigned x_stride, unsigned y_stride,
                                         float eps, unsigned *err, const hm_bf16 *resid,
                                         const float *mix, hm_bf16 *next) {
    __shared__ float sums[8];
    unsigned tid = threadIdx.x;
    x += size_t(blockIdx.x) * x_stride;
    y += size_t(blockIdx.x) * y_stride;
    // Odd row strides and the ABI's two-byte alignment can misalign any row.
    uintptr_t addresses = uintptr_t(x) | uintptr_t(y) | uintptr_t(w);
    unsigned bulk = Post ? width : (addresses & 15) ? 0 : width & ~7u;
    // Keep short rows in registers across the reduction. Longer rows
    // stream their vectors again instead of spilling to scratch.
    Eight cached[rms_cache];
    unsigned chunks = Cache ? rms_cache : (bulk + rms_chunk - 1) / rms_chunk;
    float ss = 0;
    for (unsigned k = 0; k < chunks; k++) {
        unsigned i = tid * 8 + k * rms_chunk;
        if (i >= bulk) continue;
        Eight v = __builtin_bit_cast(Eight, load<uint4>(x + i));
        if constexpr (Post) {
            static_assert(Cache);
            size_t offset = size_t(blockIdx.x) * 4 * width + i;
            v = hc_strip(v, resid + offset, mix + size_t(blockIdx.x) * 24, next + offset, width, err);
        }
        if constexpr (Cache) cached[k] = v;
        ss = strip_squares(v, ss);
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
        norm_strip(v, w + i, y + i, inv, err);
    }
    for (unsigned i = bulk + tid; i < width; i += 256)
        store(y, HM_BF16, i, expand(x[i]) * inv * expand(w[i]), err);
}

template <bool Cache>
__global__ void rms(const hm_bf16 *x, const hm_bf16 *w, hm_bf16 *y, unsigned width, float eps,
                    uint32_t *err) {
    rms_body<Cache, false>(x, w, y, width, width, width, eps, err, nullptr, nullptr, nullptr);
}

template <bool Cache>
__global__ void rms_strided(const hm_bf16 *x, const hm_bf16 *w, hm_bf16 *y, unsigned width,
                            unsigned x_stride, unsigned y_stride, float eps, uint32_t *err) {
    rms_body<Cache, false>(x, w, y, width, x_stride, y_stride, eps, err, nullptr, nullptr, nullptr);
}

__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(16)))
void hc_post_norm(const hm_bf16 *x, const hm_bf16 *resid, const float *mix, const hm_bf16 *w,
                  hm_bf16 *next, hm_bf16 *y, unsigned width, float eps, unsigned *err) {
    rms_body<true, true>(x, w, y, width, width, width, eps, err, resid, mix, next);
}

// Each lane updates all four streams once. Hand later strips back to the
// first eight waves so the FP32 sum follows the original FMA and XOR order.
__global__ __launch_bounds__(768)
void hc_post_short(const hm_bf16 *x, const hm_bf16 *resid, const float *mix, const hm_bf16 *w,
                   hm_bf16 *next, hm_bf16 *y, unsigned width, float eps, unsigned *err) {
    __shared__ Eight later[512];
    __shared__ float sums[8];
    unsigned t = threadIdx.x, i = 8 * t;
    size_t row = size_t(blockIdx.x) * width;
    Eight v{};
    float ss = 0;
    if (i < width) {
        size_t at = 4 * row + i;
        v = hc_strip(load<Eight>(x + row + i), resid + at, mix + size_t(blockIdx.x) * 24,
                     next + at, width, err);
        if (t < 256)
            ss = strip_squares(v, ss);
        else
            later[t - 256] = v;
    }
    sync_lds();
    if (t < 256) {
        if (i + rms_chunk < width) ss = strip_squares(later[t], ss);
        if (i + 2 * rms_chunk < width) ss = strip_squares(later[t + 256], ss);
        ss = sum_wave(ss);
        if (!(t % 32)) sums[t / 32] = ss;
    }
    sync_lds();
    float sum = sum_wave(t % 32 < 8 ? sums[t % 32] : 0.f);
    if (!isfinite(sum)) reject(err);
    if (i < width) norm_strip(v, w + i, y + row + i, rsqrtf(sum / width + eps), err);
}

template <unsigned Stride> __device__ inline float sum4(float v) {
    v += exchange<Stride>(v);
    return v + exchange<Stride * 2>(v);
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
    a = a / sum4<1>(a) + eps;
    a /= sum4<4>(a) + eps;
    for (int iter = 1; iter < 20; iter++) {
        a /= sum4<1>(a) + eps;
        a /= sum4<4>(a) + eps;
    }
    store(out, HM_FP32, 8 + lane, a, err);
}

template <bool Bucket>
__global__ void select_routes(const float *x, const float *bias, uint32_t *ids, float *weights,
                              uint32_t *counts, unsigned rows, unsigned experts, uint32_t *err) {
    unsigned r = blockIdx.x * 4 + threadIdx.x / 32;
    if (r >= rows) return;
    __shared__ float raw[4][512];
    route_row<Bucket>(x, bias, ids, weights, counts, r, experts, raw[threadIdx.x / 32], err);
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

hm_status_t hm_rmsnorm_bf16_strided(hm_context c, const hm_bf16 *x, const hm_bf16 *w, hm_bf16 *y,
                                    uint32_t rows, uint32_t width, uint32_t x_stride,
                                    uint32_t y_stride, float eps) {
    if (!valid(c) || !aligned(x, 2) || !aligned(w, 2) || !aligned(y, 2) || !rows ||
        rows > INT32_MAX / 256 || !width || width > INT32_MAX || x_stride < width ||
        y_stride < width || !(eps > 0) || !std::isfinite(eps) ||
        size_t(rows) > PTRDIFF_MAX / sizeof(hm_bf16) / x_stride ||
        size_t(rows) > PTRDIFF_MAX / sizeof(hm_bf16) / y_stride)
        return HM_INVALID_ARGUMENT;
    size_t x_bytes = size_t(rows) * x_stride * sizeof(hm_bf16);
    size_t y_bytes = size_t(rows) * y_stride * sizeof(hm_bf16);
    if (overlaps(y, y_bytes, w, size_t(width) * sizeof(hm_bf16)))
        return HM_INVALID_ARGUMENT;
    if (x == y) {
        if (x_stride != y_stride) return HM_INVALID_ARGUMENT;
    } else if (overlaps(y, y_bytes, x, x_bytes)) {
        return HM_INVALID_ARGUMENT;
    }
    if (width <= rms_cache * rms_chunk)
        rms_strided<true><<<rows, 256, 0, stream(c)>>>(x, w, y, width, x_stride, y_stride, eps,
                                                       c.device_error);
    else
        rms_strided<false><<<rows, 256, 0, stream(c)>>>(x, w, y, width, x_stride, y_stride, eps,
                                                        c.device_error);
    return launched();
}

hm_status_t hm_hc_post_collapse_rmsnorm_bf16(hm_context c, const hm_bf16 *x,
                                            const hm_bf16 *resid, const float *mix,
                                            const hm_bf16 *w, hm_bf16 *next, hm_bf16 *y,
                                            unsigned rows, unsigned width, float eps) {
    if (!valid(c) || !aligned(x) || !aligned(resid) || !aligned(mix, 4) || !aligned(w) ||
        !aligned(next) || !aligned(y) || !rows || rows > INT32_MAX / 256 || !width ||
        width % 8 || width > rms_cache * rms_chunk || !(eps > 0) || !std::isfinite(eps))
        return HM_INVALID_ARGUMENT;
    size_t bytes = size_t(rows) * width * sizeof(hm_bf16);
    auto aliases = [&](const void *input, size_t size) {
        return overlaps(next, 4 * bytes, input, size) || overlaps(y, bytes, input, size);
    };
    if (aliases(x, bytes) || aliases(resid, 4 * bytes) || aliases(mix, size_t(rows) * 24 * 4) ||
        aliases(w, width * sizeof(*w)) || overlaps(next, 4 * bytes, y, bytes))
        return HM_INVALID_ARGUMENT;
    unsigned threads = hc_threads(rows, width);
    if (threads > 256)
        hc_post_short<<<rows, threads, 0, stream(c)>>>(x, resid, mix, w, next, y, width, eps, c.device_error);
    else
        hc_post_norm<<<rows, 256, 0, stream(c)>>>(x, resid, mix, w, next, y, width, eps, c.device_error);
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
