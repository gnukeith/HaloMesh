#pragma once
// LD-DEC21 Track 3: gfx1151 (RDNA 3.5, wave32) MXFP4 prefill FFN kernels.
//
//   Arm A (unfused baseline, 5 kernels per FFN):
//     dequant(W1) -> bf16_wmma_gemm(X, W1) -> relu2_bf16_act
//     dequant(W2) -> bf16_wmma_gemm(H_bf16, W2) -> Y
//   Arm B (2 kernels per FFN):
//     mxfp4_w1_relu2_bf16_tilemask_kernel -> H_bf16 + packed tile_nz mask
//     mxfp4_w2_wmma_skip_kernel           -> Y (exact zero-tile skipping)
//
// Both arms use the identical 64x64 CTA tile (4 waves, each wave 64M x 16N
// with 4 M-blocks of 16 rows), 1 KiB packed-BF16 LDS LUT, half-split B
// fragment exchange (v_permlanex16), ascending-K WMMA order, and the same
// relu2_f32 -> BF16 RNE conversion. Arm B replaces materialized BF16 weights
// with native MXFP4 nibble + E8M0 scale loads and skips W2 work for 64x32
// blocks whose H_bf16 tile_nz mask byte is 0 (all +0.0). Callers pass
// w2_finite = (all W2 scale bytes < 253): when false (possible Inf/NaN
// weights) skipping is disabled and the standard ascending-K WMMA path
// runs every block, preserving 0*Inf/0*NaN NaN propagation exactly.
//
// LDS per CTA (W1 fused / W2 skip / Arm A GEMM): 2 * 4096 + 1024 = 9216 B.
// Zero FP64, zero scratch/spills, wave32 only.

#include <hip/hip_runtime.h>

#include "flash_prefill_ffn_spec.hpp"

namespace flashprefill {

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)
#error "flash_prefill_ffn_gfx1151 requires wave32 (-mno-wavefrontsize64)"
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
// Device helpers (proven LD-DEC20 mechanics).
// ---------------------------------------------------------------------------
__device__ __forceinline__ Acc wmma_bf16(const BfFragment& a, const BfFragment& b,
                                         const Acc& c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

__device__ __forceinline__ uint32_t exchange_half_lanes(uint32_t u) {
    return __builtin_amdgcn_permlanex16(0, u, 0x76543210u, 0xfedcba98u, false,
                                        true);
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
                                        uint32_t arow0, uint32_t arow1,
                                        uint32_t aj) {
    const uint32_t swz = aj << 1u;
    tile.strip[aj][arow0 ^ swz] = a.s0;
    tile.strip[aj][arow1 ^ swz] = a.s1;
}

__device__ __forceinline__ BfFragment load_a_frag(const ATile& tile,
                                                  uint32_t mblk, uint32_t khalf,
                                                  uint32_t l16) {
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

__device__ __forceinline__ BPrefetchA load_b_bf16(const uint16_t* w_row,
                                                  uint32_t b) {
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

// ---------------------------------------------------------------------------
// Arm A bf16 WMMA GEMM body (identical to LD-DEC20 Arm A).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void bf16_gemm_body(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w_bf16,
    float* __restrict__ y, uint32_t M, uint32_t N, uint32_t K) {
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

    const uint32_t r0_abs = m_cta + arow0;
    const uint32_t r1_abs = m_cta + arow1;
    const uint32_t r0 = r0_abs < M ? r0_abs : (M - 1u);
    const uint32_t r1 = r1_abs < M ? r1_abs : (M - 1u);
    const uint16_t* xptr0 = x + size_t(r0) * K + aj * 8u;
    const uint16_t* xptr1 = x + size_t(r1) * K + aj * 8u;
    const uint16_t* w_row = w_bf16 + size_t(n_col) * K + (half << 4u);

    APrefetch ap = load_a_prefetch(xptr0, xptr1, 0u);
    BPrefetchA bpa = load_b_bf16(w_row, 0u);

    Acc acc[4];
#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m)
        acc[m] = Acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t b = 0u; b < G; ++b) {
        const uint32_t slot = b & 1u;
        stage_a(s_a[slot], ap, arow0, arow1, aj);
        __work_group_barrier(__CLK_LOCAL_MEM_FENCE);

        const Dw local = make_local_bf16(bpa.lo, bpa.hi);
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
            bpa = load_b_bf16(w_row, b + 1u);
        }
        const ATile& tile = s_a[slot];
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            const BfFragment a0 = load_a_frag(tile, m, 0u, l16);
            acc[m] = wmma_bf16(a0, bf0, acc[m]);
            __builtin_amdgcn_sched_barrier(0);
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
            __builtin_amdgcn_sched_barrier(0);
        }
    }

#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row = m_cta + (m << 4u) + (j << 1u) + half;
            if (row < M) y[size_t(row) * N + n_col] = acc[m][j];
        }
    }
}

// ---------------------------------------------------------------------------
// Arm B Stage 1: fused MXFP4 W1 WMMA + relu^2 -> BF16 + atomicOr tile mask.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void w1_mxfp4_body(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ nibbles,
    const uint8_t* __restrict__ scales, uint16_t* __restrict__ h_bf16,
    uint32_t* __restrict__ tile_nz, uint32_t M, uint32_t N, uint32_t K,
    uint32_t* s_lut) {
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

    const uint32_t r0_abs = m_cta + arow0;
    const uint32_t r1_abs = m_cta + arow1;
    const uint32_t r0 = r0_abs < M ? r0_abs : (M - 1u);
    const uint32_t r1 = r1_abs < M ? r1_abs : (M - 1u);
    const uint16_t* xptr0 = x + size_t(r0) * K + aj * 8u;
    const uint16_t* xptr1 = x + size_t(r1) * K + aj * 8u;
    const uint8_t* nib_row = nibbles + size_t(n_col) * (K >> 1u) + (half << 3u);
    const uint8_t* sc_row = scales + size_t(n_col) * (K >> 5u);

    init_lut(s_lut, tid);

    APrefetch ap = load_a_prefetch(xptr0, xptr1, 0u);
    BPrefetchMx bpm = load_b_mx(nib_row, sc_row, 0u);

    Acc acc[4];
#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m)
        acc[m] = Acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t b = 0u; b < G; ++b) {
        const uint32_t slot = b & 1u;
        stage_a(s_a[slot], ap, arow0, arow1, aj);
        __work_group_barrier(__CLK_LOCAL_MEM_FENCE);

        Dw local;
        if (__any(scale_is_slow(bpm.sc) ? 1 : 0)) {
            local = decode_b_slow(bpm.bytes, bpm.sc);
        } else {
            local = decode_b_fast(bpm.bytes, bpm.sc, s_lut);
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
            bpm = load_b_mx(nib_row, sc_row, b + 1u);
        }
        const ATile& tile = s_a[slot];
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            const BfFragment a0 = load_a_frag(tile, m, 0u, l16);
            acc[m] = wmma_bf16(a0, bf0, acc[m]);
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
        }
    }

    // Epilogue: relu^2 -> BF16 RNE + exact 16x16 tile-nonzero mask.
    uint32_t tile_nibble = 0u;
#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
        uint32_t nz = 0u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row = m_cta + (m << 4u) + (j << 1u) + half;
            if (row < M) {
                const uint32_t hb =
                    relu2_to_bf16_bits(acc[m][j]);
                h_bf16[size_t(row) * N + n_col] = static_cast<uint16_t>(hb);
                nz |= (hb != 0u) ? 1u : 0u;
            }
        }
        if (__any(static_cast<int>(nz)) != 0) tile_nibble |= (1u << m);
    }
    if (lane == 0u && tile_nibble != 0u) {
        const uint32_t k16_tiles = N >> 4u;
        const uint32_t k16_tile = (blockIdx.y << 2u) + wave;
        const uint32_t nib_idx = blockIdx.x * k16_tiles + k16_tile;
        const uint32_t word_idx = nib_idx >> 3u;
        const uint32_t shift = (nib_idx & 7u) << 2u;
        atomicOr(reinterpret_cast<unsigned int*>(&tile_nz[word_idx]),
                 static_cast<unsigned int>(tile_nibble << shift));
    }
}

// ---------------------------------------------------------------------------
// Arm B Stage 2: MXFP4 W2 WMMA with exact zero-tile skipping.
//
// w2_finite == 1 means every UE8M0 scale byte of W2 is < 253, so every
// decoded BF16 weight is finite (sc in 0..252 decodes to finite values,
// including subnormals for sc=0/1). Then 0.0 * w = +-0.0 and a 64x32 block
// whose tile_nz mask byte is 0 (all H_bf16 +0.0) can be skipped bit-exactly
// (no A staging, no barrier, no W2 nibble/scale load, no WMMA).
// w2_finite == 0 means some scale byte is >= 253 (possible +-Inf/NaN
// weight: 0*Inf = 0*NaN = NaN), so the kernel disables skipping and runs
// the standard ascending-K path on every block (A tiles for zero-mask
// blocks are +0.0 from H_bf16, reproducing Arm A NaN/Inf bits exactly).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void w2_skip_body(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ nibbles,
    const uint8_t* __restrict__ scales, const uint32_t* __restrict__ tile_nz,
    float* __restrict__ y, uint32_t M, uint32_t N, uint32_t K,
    uint32_t w2_finite, uint32_t* s_lut) {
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

    const uint32_t r0_abs = m_cta + arow0;
    const uint32_t r1_abs = m_cta + arow1;
    const uint32_t r0 = r0_abs < M ? r0_abs : (M - 1u);
    const uint32_t r1 = r1_abs < M ? r1_abs : (M - 1u);
    const uint16_t* xptr0 = x + size_t(r0) * K + aj * 8u;
    const uint16_t* xptr1 = x + size_t(r1) * K + aj * 8u;
    const uint8_t* nib_row =
        nibbles + size_t(n_col) * (K >> 1u) + (half << 3u);
    const uint8_t* sc_row = scales + size_t(n_col) * (K >> 5u);
    const uint8_t* mask_row =
        reinterpret_cast<const uint8_t*>(tile_nz) + size_t(blockIdx.x) * G;

    init_lut(s_lut, tid);

    bool half_b = half != 0u;
    Acc acc[4];
#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m)
        acc[m] = Acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // Each executed block unconditionally updates acc (no conditional acc
    // branches -> no register-copy explosion). w2_finite==0 executes all
    // blocks; w2_finite==1 skips mask-zero blocks (CTA-uniform).
    uint32_t b = 0u;
    if (w2_finite != 0u) {
        while (b < G && mask_row[b] == 0u) ++b;
    }
    bool have = b < G;
    APrefetch ap{};
    BPrefetchMx bpm{};
    if (have) {
        ap = load_a_prefetch(xptr0, xptr1, b);
        bpm = load_b_mx(nib_row, sc_row, b);
    }

    uint32_t slot = 0u;
    while (have) {
        const uint32_t cur_b = b;
        stage_a(s_a[slot], ap, arow0, arow1, aj);
        __work_group_barrier(__CLK_LOCAL_MEM_FENCE);

        const bool any_slow = __any(scale_is_slow(bpm.sc) ? 1 : 0) != 0;
        Dw local = any_slow ? decode_b_slow(bpm.bytes, bpm.sc)
                            : decode_b_fast(bpm.bytes, bpm.sc, s_lut);
        Dw b0;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t loc = local[i];
            const uint32_t oth = exchange_half_lanes(loc);
            b0[i] = half_b ? oth : loc;
        }
        const BfFragment bf0 = __builtin_bit_cast(BfFragment, b0);

        uint32_t nxt = cur_b + 1u;
        if (w2_finite != 0u) {
            while (nxt < G && mask_row[nxt] == 0u) ++nxt;
        }
        if (nxt < G) {
            ap = load_a_prefetch(xptr0, xptr1, nxt);
            bpm = load_b_mx(nib_row, sc_row, nxt);
        }

        const ATile& tile = s_a[slot];
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            const BfFragment a0 = load_a_frag(tile, m, 0u, l16);
            acc[m] = wmma_bf16(a0, bf0, acc[m]);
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
        }

        b = nxt;
        have = b < G;
        slot ^= 1u;
    }

#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row = m_cta + (m << 4u) + (j << 1u) + half;
            if (row < M) y[size_t(row) * N + n_col] = acc[m][j];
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
    float* __restrict__ y, uint32_t M, uint32_t N, uint32_t K) {
#if defined(__HIP_DEVICE_COMPILE__)
    bf16_gemm_body(x, w_bf16, y, M, N, K);
#else
    (void)x;
    (void)w_bf16;
    (void)y;
    (void)M;
    (void)N;
    (void)K;
#endif
}

__global__ __launch_bounds__(256) void relu2_bf16_act_kernel(
    const float* __restrict__ y_pre, uint16_t* __restrict__ h_bf16,
    uint64_t count) {
    const uint64_t i =
        (uint64_t(blockIdx.x) * 256ull + uint64_t(threadIdx.x)) * 8ull;
    if (i >= count) return;
    float4 v0;
    float4 v1;
    __builtin_memcpy(&v0, __builtin_assume_aligned(y_pre + i, 16), 16u);
    __builtin_memcpy(&v1, __builtin_assume_aligned(y_pre + i + 4u, 16), 16u);
    uint4 out;
    out.x = relu2_to_bf16_bits(v0.x) | (relu2_to_bf16_bits(v0.y) << 16u);
    out.y = relu2_to_bf16_bits(v0.z) | (relu2_to_bf16_bits(v0.w) << 16u);
    out.z = relu2_to_bf16_bits(v1.x) | (relu2_to_bf16_bits(v1.y) << 16u);
    out.w = relu2_to_bf16_bits(v1.z) | (relu2_to_bf16_bits(v1.w) << 16u);
    __builtin_memcpy(__builtin_assume_aligned(h_bf16 + i, 16), &out, 16u);
}

__global__ __launch_bounds__(kThreads) void mxfp4_w1_relu2_bf16_tilemask_kernel(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ nibbles,
    const uint8_t* __restrict__ scales, uint16_t* __restrict__ h_bf16,
    uint32_t* __restrict__ tile_nz, uint32_t M, uint32_t N, uint32_t K) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ __align__(16) uint32_t s_lut[kLutEntries];
    w1_mxfp4_body(x, nibbles, scales, h_bf16, tile_nz, M, N, K, s_lut);
#else
    (void)x;
    (void)nibbles;
    (void)scales;
    (void)h_bf16;
    (void)tile_nz;
    (void)M;
    (void)N;
    (void)K;
#endif
}

__global__ __launch_bounds__(kThreads) void mxfp4_w2_wmma_skip_kernel(
    const uint16_t* __restrict__ h_bf16, const uint8_t* __restrict__ nibbles,
    const uint8_t* __restrict__ scales, const uint32_t* __restrict__ tile_nz,
    float* __restrict__ y, uint32_t M, uint32_t N, uint32_t K,
    uint32_t w2_finite) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ __align__(16) uint32_t s_lut[kLutEntries];
    w2_skip_body(h_bf16, nibbles, scales, tile_nz, y, M, N, K, w2_finite,
                 s_lut);
#else
    (void)h_bf16;
    (void)nibbles;
    (void)scales;
    (void)tile_nz;
    (void)y;
    (void)M;
    (void)N;
    (void)K;
    (void)w2_finite;
#endif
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

inline hipError_t launch_bf16_wmma_gemm(const uint16_t* x,
                                        const uint16_t* w_bf16, float* y,
                                        uint32_t M, uint32_t N, uint32_t K,
                                        hipStream_t stream = nullptr) {
    const uint32_t err = gemm_launch_error(x, w_bf16, y, M, N, K);
    if (err != kOk) return hipErrorInvalidValue;
    const dim3 grid(ceil_div_u32(M, kCtaRows), N / kCtaCols, 1u);
    hipLaunchKernelGGL(bf16_wmma_gemm_kernel, grid, dim3(kThreads), 0, stream, x,
                       w_bf16, y, M, N, K);
    return hipGetLastError();
}

inline hipError_t launch_relu2_bf16_act(const float* y_pre, uint16_t* h_bf16,
                                        uint64_t count,
                                        hipStream_t stream = nullptr) {
    const uint32_t err = relu2_bf16_launch_error(y_pre, h_bf16, count);
    if (err != kOk) return hipErrorInvalidValue;
    const uint64_t groups = count / 8ull;
    const uint64_t blocks = (groups + 255ull) / 256ull;
    if (blocks == 0ull || blocks > 0x7FFFFFFFull) return hipErrorInvalidValue;
    hipLaunchKernelGGL(relu2_bf16_act_kernel, dim3(static_cast<uint32_t>(blocks)),
                       dim3(256), 0, stream, y_pre, h_bf16, count);
    return hipGetLastError();
}

inline hipError_t launch_mxfp4_w1_relu2_bf16_tilemask(
    const uint16_t* x, const uint8_t* nibbles, const uint8_t* scales,
    uint16_t* h_bf16, uint32_t* tile_nz, uint32_t M, uint32_t N_mid,
    uint32_t K_in, uint32_t mask_bytes, hipStream_t stream = nullptr) {
    const uint32_t err = w1_fused_launch_error(x, nibbles, scales, h_bf16,
                                               tile_nz, M, N_mid, K_in,
                                               mask_bytes);
    if (err != kOk) return hipErrorInvalidValue;
    const hipError_t ze = hipMemsetAsync(tile_nz, 0, mask_bytes, stream);
    if (ze != hipSuccess) return ze;
    const dim3 grid(ceil_div_u32(M, kCtaRows), N_mid / kCtaCols, 1u);
    hipLaunchKernelGGL(mxfp4_w1_relu2_bf16_tilemask_kernel, grid,
                       dim3(kThreads), 0, stream, x, nibbles, scales, h_bf16,
                       tile_nz, M, N_mid, K_in);
    return hipGetLastError();
}

inline hipError_t launch_mxfp4_w2_wmma_skip(
    const uint16_t* h_bf16, const uint8_t* nibbles, const uint8_t* scales,
    const uint32_t* tile_nz, float* y, uint32_t M, uint32_t N_out,
    uint32_t N_mid, uint32_t mask_bytes, bool w2_finite,
    hipStream_t stream = nullptr) {
    const uint32_t err = w2_skip_launch_error(h_bf16, nibbles, scales, tile_nz,
                                              y, M, N_out, N_mid, mask_bytes);
    if (err != kOk) return hipErrorInvalidValue;
    const dim3 grid(ceil_div_u32(M, kCtaRows), N_out / kCtaCols, 1u);
    hipLaunchKernelGGL(mxfp4_w2_wmma_skip_kernel, grid, dim3(kThreads), 0,
                       stream, h_bf16, nibbles, scales, tile_nz, y, M, N_out,
                       N_mid, w2_finite ? 1u : 0u);
    return hipGetLastError();
}

}  // namespace flashprefill
