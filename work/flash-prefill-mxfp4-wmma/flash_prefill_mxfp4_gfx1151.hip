#pragma once
// LD-DEC20 Track 3: gfx1151 (RDNA 3.5, wave32) MXFP4 prefill kernels.
//
//   Arm A (unfused baseline):
//     dequant_mxfp4_to_bf16_kernel -> bf16_wmma_gemm_kernel -> relu2_act_kernel
//   Arm B (single-pass fused):
//     mxfp4_wmma_relu2_kernel
//
// Both arms use the identical 64x64 CTA tile (4 waves, each wave 64M x 16N
// with 4 M-blocks of 16 rows), identical LDS activation staging (2 x 4096 B),
// identical half-split B fragment exchange, identical ascending-K WMMA order,
// and identical relu2_f32 epilogue, so every output element is bit-identical
// between the two arms. Arm B replaces the materialized BF16 weight load with
// direct MXFP4 nibble + E8M0 scale loads, a 1 KiB packed-BF16 LDS LUT
// (ds_load_b32 returns two exact BF16 values), a packed 16-bit exponent add,
// and a wave-uniform exact slow-path guard for scales 0, 1, 253..255.
//
// LDS per CTA (Arm B / Arm A GEMM): 2 * 4096 B (A tile) + 1024 B (LUT) = 9216 B.
// Zero FP64, zero scratch/spills, wave32 only, no global or L1 LUT traffic.

#include <hip/hip_runtime.h>

#include "flash_prefill_mxfp4_spec.hpp"

namespace flashprefill {

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)
#error "flash_prefill_mxfp4_gfx1151 requires wave32 (-mno-wavefrontsize64)"
#endif
static_assert(kLanes == 32u && kWavesPerCta == 4u, "wave32 4-wave CTA layout");
#endif

#if defined(__HIP_DEVICE_COMPILE__)

using Dw = unsigned int __attribute__((ext_vector_type(8)));
using Acc = float __attribute__((ext_vector_type(8)));
using BfFragment = short __attribute__((ext_vector_type(16)));
using Strip = unsigned short __attribute__((ext_vector_type(8)));

struct BfHalves {
    Strip lo;
    Strip hi;
};

struct alignas(16) ATile {
    Strip strip[4][64];
};

static_assert(sizeof(Strip) == 16u, "8 BF16 strip");
static_assert(sizeof(Dw) == 32u, "8 VGPR fragment");
static_assert(sizeof(Acc) == 32u, "8 VGPR accumulator");
static_assert(sizeof(BfFragment) == 32u, "16 BF16 WMMA operand");
static_assert(sizeof(ATile) == 4096u, "64 rows x 32 BF16 A tile");

struct APrefetch {
    Strip s0;
    Strip s1;
};

struct BPrefetchMx {
    uint2 bytes;
    uint32_t sc;
};

struct BPrefetchA {
    uint4 lo;
    uint4 hi;
};

// ---------------------------------------------------------------------------
// Device helpers.
// ---------------------------------------------------------------------------
__device__ __forceinline__ Acc wmma_bf16(const BfFragment& a, const BfFragment& b,
                                         const Acc& c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

__device__ __forceinline__ uint32_t exchange_half_lanes(uint32_t u) {
    return __builtin_amdgcn_permlanex16(0, u, 0x76543210u, 0xfedcba98u, false, true);
}

__device__ __forceinline__ Dw make_local_bf16(uint4 lo, uint4 hi) {
    Dw d;
    d[0] = lo.x;
    d[1] = lo.y;
    d[2] = lo.z;
    d[3] = lo.w;
    d[4] = hi.x;
    d[5] = hi.y;
    d[6] = hi.z;
    d[7] = hi.w;
    return d;
}

__device__ __forceinline__ void init_lut(uint32_t* s_lut, uint32_t tid) {
    for (uint32_t i = tid; i < kLutEntries; i += kThreads)
        s_lut[i] = e2m1_pair_bf16_bits(i);
}

__device__ __forceinline__ Strip load_strip_ptr(const uint16_t* p) {
    Strip v;
    __builtin_memcpy(&v, __builtin_assume_aligned(p, 16), 16u);
    return v;
}

__device__ __forceinline__ APrefetch load_a_prefetch(const uint16_t* row0_ptr,
                                                     const uint16_t* row1_ptr,
                                                     uint32_t b) {
    const size_t off = size_t(b) * 32u;
    APrefetch a;
    a.s0 = load_strip_ptr(row0_ptr + off);
    a.s1 = load_strip_ptr(row1_ptr + off);
    return a;
}

__device__ __forceinline__ void stage_a(ATile& tile, const APrefetch& a,
                                        uint32_t arow0, uint32_t arow1, uint32_t aj) {
    const uint32_t swz = aj << 1u;
    tile.strip[aj][arow0 ^ swz] = a.s0;
    tile.strip[aj][arow1 ^ swz] = a.s1;
}

__device__ __forceinline__ BfFragment load_a_frag(const ATile& tile, uint32_t mblk,
                                                  uint32_t khalf, uint32_t l16) {
    const uint32_t row = (mblk << 4u) + l16;
    const uint32_t j0 = khalf << 1u;
    const uint32_t j1 = j0 + 1u;
    BfHalves h;
    h.lo = tile.strip[j0][row ^ (j0 << 1u)];
    h.hi = tile.strip[j1][row ^ (j1 << 1u)];
    return __builtin_bit_cast(BfFragment, h);
}

__device__ __forceinline__ BPrefetchMx load_b_mx(const uint8_t* nib_row,
                                                 const uint8_t* sc_row,
                                                 uint32_t b) {
    BPrefetchMx r;
    const uint8_t* p = nib_row + size_t(b) * 16u;
    __builtin_memcpy(&r.bytes, __builtin_assume_aligned(p, 8), 8u);
    r.sc = sc_row[b];
    return r;
}

__device__ __forceinline__ BPrefetchA load_b_bf16(const uint16_t* w_row, uint32_t b) {
    const uint16_t* p = w_row + size_t(b) * 32u;
    BPrefetchA r;
    __builtin_memcpy(&r.lo, __builtin_assume_aligned(p, 16), 16u);
    __builtin_memcpy(&r.hi, __builtin_assume_aligned(p + 8u, 16), 16u);
    return r;
}

__device__ __forceinline__ Dw decode_b_fast(uint2 bytes, uint32_t sc,
                                            const uint32_t* s_lut) {
    Dw out;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t word = (i < 4u) ? bytes.x : bytes.y;
        const uint32_t byte = (word >> ((i & 3u) << 3u)) & 0xFFu;
        out[i] = scale_pair_fast(s_lut[byte], sc);
    }
    return out;
}

__device__ __forceinline__ Dw decode_b_slow(uint2 bytes, uint32_t sc) {
    Dw out;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t word = (i < 4u) ? bytes.x : bytes.y;
        const uint32_t byte = (word >> ((i & 3u) << 3u)) & 0xFFu;
        const uint32_t lo = dequant_weight_bf16_slow(byte & 0xFu, sc);
        const uint32_t hi = dequant_weight_bf16_slow(byte >> 4u, sc);
        out[i] = lo | (hi << 16u);
        asm volatile("" : "+v"(out[i]) : : "memory");
    }
    return out;
}

template <bool kMxfp4, bool kRelu2>
__device__ __forceinline__ void gemm_body(const uint16_t* __restrict__ x,
                                          [[maybe_unused]] const uint8_t* __restrict__ nibbles,
                                          [[maybe_unused]] const uint8_t* __restrict__ scales,
                                          [[maybe_unused]] const uint16_t* __restrict__ w_bf16,
                                          float* __restrict__ y, uint32_t M, uint32_t N,
                                          uint32_t K,
                                          [[maybe_unused]] uint32_t* s_lut) {
    __shared__ __align__(16) ATile s_a[kATileSlots];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t half = lane >> 4u;
    const uint32_t l16 = lane & 15u;
    const uint32_t m_cta = blockIdx.x * kCtaRows;
    const uint32_t n_block = blockIdx.y * kCtaCols + wave * kTileCols;
    const uint32_t n_col = n_block + l16;
    const uint32_t arow0 = tid >> 2u;
    const uint32_t arow1 = arow0 + 32u;
    const uint32_t aj = tid & 3u;
    const uint32_t G = K >> 5u;

    // Clamp out-of-range M rows to row M-1: their outputs are never stored,
    // so no per-iteration branch or exec mask is needed for A loads.
    const uint32_t r0_abs = m_cta + arow0;
    const uint32_t r1_abs = m_cta + arow1;
    const uint32_t r0 = r0_abs < M ? r0_abs : (M - 1u);
    const uint32_t r1 = r1_abs < M ? r1_abs : (M - 1u);
    const uint16_t* xptr0 = x + size_t(r0) * K + aj * 8u;
    const uint16_t* xptr1 = x + size_t(r1) * K + aj * 8u;
    [[maybe_unused]] const uint8_t* nib_row = nullptr;
    [[maybe_unused]] const uint8_t* sc_row = nullptr;
    [[maybe_unused]] const uint16_t* w_row = nullptr;
    if constexpr (kMxfp4) {
        nib_row = nibbles + size_t(n_col) * (K >> 1u) + (half << 3u);
        sc_row = scales + size_t(n_col) * (K >> 5u);
    } else {
        w_row = w_bf16 + size_t(n_col) * K + (half << 4u);
    }

    if constexpr (kMxfp4) init_lut(s_lut, tid);

    APrefetch ap = load_a_prefetch(xptr0, xptr1, 0u);
    [[maybe_unused]] BPrefetchMx bpm{};
    [[maybe_unused]] BPrefetchA bpa{};
    if constexpr (kMxfp4) {
        bpm = load_b_mx(nib_row, sc_row, 0u);
    } else {
        bpa = load_b_bf16(w_row, 0u);
    }

    Acc acc[4];
#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) acc[m] = Acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t b = 0u; b < G; ++b) {
        const uint32_t slot = b & 1u;
        stage_a(s_a[slot], ap, arow0, arow1, aj);
        __work_group_barrier(__CLK_LOCAL_MEM_FENCE);

        Dw local;
        if constexpr (kMxfp4) {
            if (__any(scale_is_slow(bpm.sc) ? 1 : 0)) {
                local = decode_b_slow(bpm.bytes, bpm.sc);
            } else {
                local = decode_b_fast(bpm.bytes, bpm.sc, s_lut);
            }
        } else {
            local = make_local_bf16(bpa.lo, bpa.hi);
        }

        const bool half_b = half != 0u;
        Dw b0;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t loc = local[i];
            const uint32_t oth = exchange_half_lanes(loc);
            b0[i] = half_b ? oth : loc;
        }
        const BfFragment bf0 = __builtin_bit_cast(BfFragment, b0);

        if (b + 1u < G) {
            ap = load_a_prefetch(xptr0, xptr1, b + 1u);
            if constexpr (kMxfp4) {
                bpm = load_b_mx(nib_row, sc_row, b + 1u);
            } else {
                bpa = load_b_bf16(w_row, b + 1u);
            }
        }
        const ATile& tile = s_a[slot];
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            const BfFragment a0 = load_a_frag(tile, m, 0u, l16);
            acc[m] = wmma_bf16(a0, bf0, acc[m]);
            if constexpr (!kMxfp4) __builtin_amdgcn_sched_barrier(0);
        }

        Dw b1;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t loc = local[i];
            const uint32_t oth = exchange_half_lanes(loc);
            b1[i] = half_b ? loc : oth;
        }
        const BfFragment bf1 = __builtin_bit_cast(BfFragment, b1);
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            const BfFragment a1 = load_a_frag(tile, m, 1u, l16);
            acc[m] = wmma_bf16(a1, bf1, acc[m]);
            if constexpr (!kMxfp4) __builtin_amdgcn_sched_barrier(0);
        }
    }

#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row = m_cta + (m << 4u) + (j << 1u) + half;
            if (row < M) {
                const float v = acc[m][j];
                y[size_t(row) * N + n_col] = kRelu2 ? relu2_f32(v) : v;
            }
        }
    }
}

#endif  // __HIP_DEVICE_COMPILE__

// ---------------------------------------------------------------------------
// Kernels.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void dequant_mxfp4_to_bf16_kernel(
    const uint8_t* __restrict__ nibbles, const uint8_t* __restrict__ scales,
    uint16_t* __restrict__ w_bf16, uint32_t N, uint32_t K) {
    const uint32_t tid = threadIdx.x;
    const uint32_t chunks_per_row = K >> 3u;
    const uint32_t total = N * chunks_per_row;
    const uint32_t g = blockIdx.x * kThreads + tid;
    if (g >= total) return;
    const uint32_t n = g / chunks_per_row;
    const uint32_t c = g - n * chunks_per_row;
    const uint32_t k = c << 3u;
    const uint32_t sc = scales[size_t(n) * (K >> 5u) + (k >> 5u)];
    const uint8_t* src = nibbles + size_t(n) * (K >> 1u) + (k >> 1u);
    uint32_t bytes4;
    __builtin_memcpy(&bytes4, __builtin_assume_aligned(src, 4), 4u);
    uint32_t words[4];
    if (!scale_is_slow(sc)) {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t byte = (bytes4 >> (i << 3u)) & 0xFFu;
            words[i] = scale_pair_fast(e2m1_pair_bf16_bits(byte), sc);
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t byte = (bytes4 >> (i << 3u)) & 0xFFu;
            const uint32_t lo = dequant_weight_bf16_slow(byte & 0xFu, sc);
            const uint32_t hi = dequant_weight_bf16_slow(byte >> 4u, sc);
            words[i] = lo | (hi << 16u);
        }
    }
    uint4 out;
    out.x = words[0];
    out.y = words[1];
    out.z = words[2];
    out.w = words[3];
    uint16_t* dst = w_bf16 + size_t(n) * K + k;
    __builtin_memcpy(__builtin_assume_aligned(dst, 16), &out, 16u);
}

__global__ __launch_bounds__(kThreads) void bf16_wmma_gemm_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w_bf16,
    float* __restrict__ y_pre, uint32_t M, uint32_t N, uint32_t K) {
#if defined(__HIP_DEVICE_COMPILE__)
    gemm_body<false, false>(x, nullptr, nullptr, w_bf16, y_pre, M, N, K, nullptr);
#else
    (void)x;
    (void)w_bf16;
    (void)y_pre;
    (void)M;
    (void)N;
    (void)K;
#endif
}

__global__ __launch_bounds__(kThreads) void mxfp4_wmma_relu2_kernel(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ nibbles,
    const uint8_t* __restrict__ scales, float* __restrict__ y, uint32_t M,
    uint32_t N, uint32_t K) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ __align__(16) uint32_t s_lut[kLutEntries];
    gemm_body<true, true>(x, nibbles, scales, nullptr, y, M, N, K, s_lut);
#else
    (void)x;
    (void)nibbles;
    (void)scales;
    (void)y;
    (void)M;
    (void)N;
    (void)K;
#endif
}

__global__ __launch_bounds__(256) void relu2_act_kernel(
    const float* __restrict__ y_pre, float* __restrict__ y_post, uint64_t count) {
    const uint64_t i =
        (uint64_t(blockIdx.x) * 256ull + uint64_t(threadIdx.x)) * 4ull;
    if (i >= count) return;
    float4 v;
    __builtin_memcpy(&v, __builtin_assume_aligned(y_pre + i, 16), 16u);
    v.x = relu2_f32(v.x);
    v.y = relu2_f32(v.y);
    v.z = relu2_f32(v.z);
    v.w = relu2_f32(v.w);
    __builtin_memcpy(__builtin_assume_aligned(y_post + i, 16), &v, 16u);
}

// ---------------------------------------------------------------------------
// Host launch helpers.
// ---------------------------------------------------------------------------
inline hipError_t launch_dequant_mxfp4_to_bf16(
    const uint8_t* nibbles, const uint8_t* scales, uint16_t* w_bf16, uint32_t N,
    uint32_t K, hipStream_t stream = nullptr) {
    const uint32_t err = dequant_launch_error(nibbles, scales, w_bf16, N, K);
    if (err != kOk) return hipErrorInvalidValue;
    const uint32_t chunks = N * (K >> 3u);
    const uint32_t blocks = ceil_div_u32(chunks, kThreads);
    hipLaunchKernelGGL(dequant_mxfp4_to_bf16_kernel, dim3(blocks),
                       dim3(kThreads), 0, stream, nibbles, scales, w_bf16, N, K);
    return hipGetLastError();
}

inline hipError_t launch_bf16_wmma_gemm(const uint16_t* x, const uint16_t* w_bf16,
                                        float* y_pre, uint32_t M, uint32_t N,
                                        uint32_t K, hipStream_t stream = nullptr) {
    const uint32_t err = gemm_launch_error(x, w_bf16, y_pre, M, N, K);
    if (err != kOk) return hipErrorInvalidValue;
    const dim3 grid(ceil_div_u32(M, kCtaRows), N / kCtaCols, 1u);
    hipLaunchKernelGGL(bf16_wmma_gemm_kernel, grid, dim3(kThreads), 0, stream, x,
                       w_bf16, y_pre, M, N, K);
    return hipGetLastError();
}

inline hipError_t launch_mxfp4_wmma_relu2(const uint16_t* x,
                                          const uint8_t* nibbles,
                                          const uint8_t* scales, float* y,
                                          uint32_t M, uint32_t N, uint32_t K,
                                          hipStream_t stream = nullptr) {
    const uint32_t err = fused_launch_error(x, nibbles, scales, y, M, N, K);
    if (err != kOk) return hipErrorInvalidValue;
    const dim3 grid(ceil_div_u32(M, kCtaRows), N / kCtaCols, 1u);
    hipLaunchKernelGGL(mxfp4_wmma_relu2_kernel, grid, dim3(kThreads), 0, stream, x,
                       nibbles, scales, y, M, N, K);
    return hipGetLastError();
}

inline hipError_t launch_relu2_act(const float* y_pre, float* y_post,
                                   uint64_t count, hipStream_t stream = nullptr) {
    const uint32_t err = relu2_launch_error(y_pre, y_post, count);
    if (err != kOk) return hipErrorInvalidValue;
    const uint64_t quads = count / 4ull;
    const uint64_t blocks = (quads + 255ull) / 256ull;
    if (blocks == 0ull || blocks > 0x7FFFFFFFull) return hipErrorInvalidValue;
    hipLaunchKernelGGL(relu2_act_kernel, dim3(static_cast<uint32_t>(blocks)),
                       dim3(256), 0, stream, y_pre, y_post, count);
    return hipGetLastError();
}

}  // namespace flashprefill
