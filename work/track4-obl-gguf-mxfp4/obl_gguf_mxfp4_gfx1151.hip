#pragma once
// Track 4 (LH-DEC32): gfx1151 (RDNA 3.5, wave32) direct native GGUF
// split-half (j, j+16) MXFP4 WMMA prefill FFN kernels.
//
// Zero offline repacking, zero weight modification, zero intermediate BF16
// weight buffer on Arm B:
//   Arm A (unfused baseline, 5 kernels):
//     dequant_gguf(W1) -> bf16_wmma_gemm(X, W1) -> relu2_bf16_act
//     dequant_gguf(W2) -> bf16_wmma_gemm(H_bf16, W2)
//   Arm B (2 kernels):
//     gguf_mxfp4_w1_relu2_bf16_tilemask_kernel -> H_bf16 + packed tile_nz mask
//     gguf_mxfp4_w2_wmma_skip_kernel           -> Y (exact zero-tile skipping;
//                                                 w2_finite=0 disables skip
//                                                 for Inf/NaN propagation parity)
//
// Why split-half (j, j+16) is cleaner than Safetensors (2j, 2j+1) on WMMA:
//   half=0 loads qs[0..7] (low = k=0..7,   high = k=16..23)
//   half=1 loads qs[8..15] (low = k=8..15, high = k=24..31)
//   Each K=16 WMMA sub-tile needs only 4 v_permlanex16 exchanges (8 total per
//   K=32 block, half of Safetensors' 16) and zero even/odd de-interleaving.
//
// LDS per CTA: 2 * 4096 (ATile double-buffer) + 1024 (s_lut) = 9216 B.
// Zero FP64, zero scratch/spills, wave32 only.

#include <hip/hip_runtime.h>

#include "obl_gguf_mxfp4_spec.hpp"

namespace oblgguf {

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)
#error "obl_gguf_mxfp4_gfx1151 requires wave32 (-mno-wavefrontsize64)"
#endif
static_assert(kLanes == 32u && kWavesPerCta == 4u, "wave32 4-wave CTA layout");
#endif

#if defined(__HIP_DEVICE_COMPILE__)

using Dw = unsigned int __attribute__((ext_vector_type(8)));
using HalfDw = unsigned int __attribute__((ext_vector_type(4)));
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
static_assert(sizeof(HalfDw) == 16u, "4 VGPR half fragment");
static_assert(sizeof(Dw) == 32u, "8 VGPR fragment");
static_assert(sizeof(Acc) == 32u, "8 VGPR accumulator");
static_assert(sizeof(BfFragment) == 32u, "16 BF16 WMMA operand");
static_assert(sizeof(ATile) == 4096u, "64 rows x 32 BF16 A tile");

struct APrefetch {
    Strip s0;
    Strip s1;
};

struct BPrefetchGguf {
    uint2 qs8;
    uint32_t sc;
};

struct BPrefetchA {
    uint4 lo;
    uint4 hi;
};

// ---------------------------------------------------------------------------
// Device helpers.
// ---------------------------------------------------------------------------
__device__ __forceinline__ Acc wmma_bf16(const BfFragment& a,
                                         const BfFragment& b, const Acc& c) {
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

// Fast aligned 32-bit funnel-shift loader for 8 bytes inside a 4-byte-aligned
// row (guaranteed when G % 4 == 0 and blocks is 16-byte aligned). Zero
// unaligned global_load faults and zero OOB reads across row boundaries.
__device__ __forceinline__ uint2 load_qs8_aligned_row(const uint8_t* p) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t off = static_cast<uint32_t>(addr & 3u);
    const uint32_t* base =
        reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3u));
    const uint32_t w0 = base[0];
    const uint32_t w1 = base[1];
    if (off == 0u) return make_uint2(w0, w1);
    const uint32_t w2 = base[2];
    const uint32_t sh = off << 3u;
    const uint32_t rsh = 32u - sh;
    return make_uint2((w0 >> sh) | (w1 << rsh), (w1 >> sh) | (w2 << rsh));
}

__device__ __forceinline__ uint2 load_qs8_bytes(const uint8_t* p) {
    const uint32_t w0 = uint32_t(p[0]) | (uint32_t(p[1]) << 8u) |
                        (uint32_t(p[2]) << 16u) | (uint32_t(p[3]) << 24u);
    const uint32_t w1 = uint32_t(p[4]) | (uint32_t(p[5]) << 8u) |
                        (uint32_t(p[6]) << 16u) | (uint32_t(p[7]) << 24u);
    return make_uint2(w0, w1);
}

__device__ __forceinline__ BPrefetchGguf load_b_gguf(
    const GgufMxfp4Block* blk_row, uint32_t half, uint32_t b,
    bool row_aligned4) {
    const GgufMxfp4Block& blk = blk_row[b];
    const uint8_t* qp = blk.qs + (half << 3u);
    BPrefetchGguf r;
    r.qs8 = row_aligned4 ? load_qs8_aligned_row(qp) : load_qs8_bytes(qp);
    r.sc = blk.e;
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

__device__ __forceinline__ HalfDw decode_gguf_half_fast(uint2 qs8, uint32_t sc,
                                                        bool khalf1,
                                                        const uint32_t* s_lut) {
    HalfDw out;
#pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t word = (p < 2u) ? qs8.x : qs8.y;
        const uint32_t w = (word >> ((p & 1u) << 4u)) & 0xFFFFu;
        const uint32_t idx =
            khalf1 ? (((w >> 4u) & 0x0Fu) | ((w >> 8u) & 0xF0u))
                   : ((w & 0x0Fu) | ((w >> 4u) & 0xF0u));
        out[p] = scale_pair_fast(s_lut[idx], sc);
    }
    return out;
}

__device__ __forceinline__ HalfDw decode_gguf_half_slow(uint2 qs8, uint32_t sc,
                                                        bool khalf1) {
    HalfDw out;
#pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t word = (p < 2u) ? qs8.x : qs8.y;
        const uint32_t w = (word >> ((p & 1u) << 4u)) & 0xFFFFu;
        const uint32_t b0 = w & 0xFFu;
        const uint32_t b1 = w >> 8u;
        const uint32_t n0 = khalf1 ? (b0 >> 4u) : (b0 & 0xFu);
        const uint32_t n1 = khalf1 ? (b1 >> 4u) : (b1 & 0xFu);
        const uint32_t lo = dequant_weight_bf16_slow(n0, sc);
        const uint32_t hi = dequant_weight_bf16_slow(n1, sc);
        out[p] = lo | (hi << 16u);
        asm volatile("" : "+v"(out[p]) : : "memory");
    }
    return out;
}

// 4 v_permlanex16 exchanges per K=16 sub-tile (8 total per K=32 block).
__device__ __forceinline__ BfFragment exchange_gguf_b_frag(const HalfDw& loc4,
                                                           bool half_b) {
    Dw b;
#pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t loc = loc4[p];
        const uint32_t oth = exchange_half_lanes(loc);
        b[p] = half_b ? oth : loc;
        b[p + 4u] = half_b ? loc : oth;
    }
    return __builtin_bit_cast(BfFragment, b);
}

// ---------------------------------------------------------------------------
// Arm A: unfused BF16 WMMA GEMM body.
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
// Arm B Stage 1: direct GGUF MXFP4 W1 WMMA + relu^2 -> BF16 + tile_nz mask.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void gguf_w1_body(
    const uint16_t* __restrict__ x, const GgufMxfp4Block* __restrict__ blocks,
    uint16_t* __restrict__ h_bf16, uint32_t* __restrict__ tile_nz, uint32_t M,
    uint32_t N, uint32_t K, uint32_t* s_lut) {
    __shared__ __align__(16) ATile s_a[kATileSlots];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t half = lane >> 4u;
    const uint32_t l16 = lane & 15u;
    const bool half_b = half != 0u;
    const uint32_t m_cta = blockIdx.x * kCtaRows;
    const uint32_t n_block = blockIdx.y * kCtaCols + wave * kTileCols;
    const uint32_t n_col = n_block + l16;
    const uint32_t arow0 = tid >> 2u;
    const uint32_t arow1 = arow0 + 32u;
    const uint32_t aj = tid & 3u;
    const uint32_t G = K >> 5u;
    const bool row_aligned4 = (G & 3u) == 0u;

    const uint32_t r0_abs = m_cta + arow0;
    const uint32_t r1_abs = m_cta + arow1;
    const uint32_t r0 = r0_abs < M ? r0_abs : (M - 1u);
    const uint32_t r1 = r1_abs < M ? r1_abs : (M - 1u);
    const uint16_t* xptr0 = x + size_t(r0) * K + aj * 8u;
    const uint16_t* xptr1 = x + size_t(r1) * K + aj * 8u;
    const GgufMxfp4Block* blk_row = blocks + size_t(n_col) * G;

    init_lut(s_lut, tid);

    APrefetch ap = load_a_prefetch(xptr0, xptr1, 0u);
    BPrefetchGguf bpm = load_b_gguf(blk_row, half, 0u, row_aligned4);

    Acc acc[4];
#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m)
        acc[m] = Acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t b = 0u; b < G; ++b) {
        const uint32_t slot = b & 1u;
        stage_a(s_a[slot], ap, arow0, arow1, aj);
        __work_group_barrier(__CLK_LOCAL_MEM_FENCE);

        const uint2 cur_qs8 = bpm.qs8;
        const uint32_t cur_sc = bpm.sc;
        const bool any_slow = __any(scale_is_slow(cur_sc) ? 1 : 0) != 0;

        if (b + 1u < G) {
            ap = load_a_prefetch(xptr0, xptr1, b + 1u);
            bpm = load_b_gguf(blk_row, half, b + 1u, row_aligned4);
        }

        const ATile& tile = s_a[slot];
        const HalfDw lo4 = any_slow
                               ? decode_gguf_half_slow(cur_qs8, cur_sc, false)
                               : decode_gguf_half_fast(cur_qs8, cur_sc, false,
                                                       s_lut);
        const BfFragment bf0 = exchange_gguf_b_frag(lo4, half_b);
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            const BfFragment a0 = load_a_frag(tile, m, 0u, l16);
            acc[m] = wmma_bf16(a0, bf0, acc[m]);
        }

        const HalfDw hi4 = any_slow
                               ? decode_gguf_half_slow(cur_qs8, cur_sc, true)
                               : decode_gguf_half_fast(cur_qs8, cur_sc, true,
                                                       s_lut);
        const BfFragment bf1 = exchange_gguf_b_frag(hi4, half_b);
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            const BfFragment a1 = load_a_frag(tile, m, 1u, l16);
            acc[m] = wmma_bf16(a1, bf1, acc[m]);
        }
    }

    uint32_t tile_nibble = 0u;
#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
        uint32_t nz = 0u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row = m_cta + (m << 4u) + (j << 1u) + half;
            if (row < M) {
                const uint32_t hb = relu2_to_bf16_bits(acc[m][j]);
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
// Arm B Stage 2: direct GGUF MXFP4 W2 WMMA with exact zero-tile skipping.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void gguf_w2_skip_body(
    const uint16_t* __restrict__ x, const GgufMxfp4Block* __restrict__ blocks,
    const uint32_t* __restrict__ tile_nz, float* __restrict__ y, uint32_t M,
    uint32_t N, uint32_t K, uint32_t w2_finite, uint32_t* s_lut) {
    __shared__ __align__(16) ATile s_a[kATileSlots];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t half = lane >> 4u;
    const uint32_t l16 = lane & 15u;
    const bool half_b = half != 0u;
    const uint32_t m_cta = blockIdx.x * kCtaRows;
    const uint32_t n_block = blockIdx.y * kCtaCols + wave * kTileCols;
    const uint32_t n_col = n_block + l16;
    const uint32_t arow0 = tid >> 2u;
    const uint32_t arow1 = arow0 + 32u;
    const uint32_t aj = tid & 3u;
    const uint32_t G = K >> 5u;
    const bool row_aligned4 = (G & 3u) == 0u;

    const uint32_t r0_abs = m_cta + arow0;
    const uint32_t r1_abs = m_cta + arow1;
    const uint32_t r0 = r0_abs < M ? r0_abs : (M - 1u);
    const uint32_t r1 = r1_abs < M ? r1_abs : (M - 1u);
    const uint16_t* xptr0 = x + size_t(r0) * K + aj * 8u;
    const uint16_t* xptr1 = x + size_t(r1) * K + aj * 8u;
    const GgufMxfp4Block* blk_row = blocks + size_t(n_col) * G;
    const uint8_t* mask_row =
        reinterpret_cast<const uint8_t*>(tile_nz) + size_t(blockIdx.x) * G;

    init_lut(s_lut, tid);

    Acc acc[4];
#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m)
        acc[m] = Acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    uint32_t b = 0u;
    if (w2_finite != 0u) {
        while (b < G && mask_row[b] == 0u) ++b;
    }
    bool have = b < G;
    APrefetch ap{};
    BPrefetchGguf bpm{};
    if (have) {
        ap = load_a_prefetch(xptr0, xptr1, b);
        bpm = load_b_gguf(blk_row, half, b, row_aligned4);
    }

    uint32_t slot = 0u;
    while (have) {
        const uint32_t cur_b = b;
        stage_a(s_a[slot], ap, arow0, arow1, aj);
        __work_group_barrier(__CLK_LOCAL_MEM_FENCE);

        const uint2 cur_qs8 = bpm.qs8;
        const uint32_t cur_sc = bpm.sc;
        const bool any_slow = __any(scale_is_slow(cur_sc) ? 1 : 0) != 0;

        uint32_t nxt = cur_b + 1u;
        if (w2_finite != 0u) {
            while (nxt < G && mask_row[nxt] == 0u) ++nxt;
        }
        if (nxt < G) {
            ap = load_a_prefetch(xptr0, xptr1, nxt);
            bpm = load_b_gguf(blk_row, half, nxt, row_aligned4);
        }

        const ATile& tile = s_a[slot];
        const HalfDw lo4 = any_slow
                               ? decode_gguf_half_slow(cur_qs8, cur_sc, false)
                               : decode_gguf_half_fast(cur_qs8, cur_sc, false,
                                                       s_lut);
        const BfFragment bf0 = exchange_gguf_b_frag(lo4, half_b);
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            const BfFragment a0 = load_a_frag(tile, m, 0u, l16);
            acc[m] = wmma_bf16(a0, bf0, acc[m]);
        }

        const HalfDw hi4 = any_slow
                               ? decode_gguf_half_slow(cur_qs8, cur_sc, true)
                               : decode_gguf_half_fast(cur_qs8, cur_sc, true,
                                                       s_lut);
        const BfFragment bf1 = exchange_gguf_b_frag(hi4, half_b);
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
__global__ __launch_bounds__(kThreads) void dequant_gguf_mxfp4_to_bf16_kernel(
    const GgufMxfp4Block* __restrict__ blocks, uint16_t* __restrict__ w_bf16,
    uint32_t N, uint32_t K) {
    const uint32_t G = K >> 5u;
    const uint32_t total = N * G;
    const uint32_t g = blockIdx.x * kThreads + threadIdx.x;
    if (g >= total) return;
    const uint32_t n = g / G;
    const uint32_t b = g - n * G;
    const GgufMxfp4Block& blk = blocks[size_t(n) * G + b];
    const uint32_t sc = blk.e;
    const bool slow = scale_is_slow(sc);
    uint32_t lo_words[8];
    uint32_t hi_words[8];
#pragma unroll
    for (uint32_t p = 0u; p < 8u; ++p) {
        const uint32_t b0 = blk.qs[2u * p];
        const uint32_t b1 = blk.qs[2u * p + 1u];
        if (!slow) {
            lo_words[p] =
                scale_pair_fast(e2m1_pair_bf16_bits(gguf_lo_pair_lut_idx(b0, b1)),
                                sc);
            hi_words[p] =
                scale_pair_fast(e2m1_pair_bf16_bits(gguf_hi_pair_lut_idx(b0, b1)),
                                sc);
        } else {
            lo_words[p] = dequant_weight_bf16_slow(b0 & 0xFu, sc) |
                          (dequant_weight_bf16_slow(b1 & 0xFu, sc) << 16u);
            hi_words[p] = dequant_weight_bf16_slow(b0 >> 4u, sc) |
                          (dequant_weight_bf16_slow(b1 >> 4u, sc) << 16u);
        }
    }
    uint4 o0{lo_words[0], lo_words[1], lo_words[2], lo_words[3]};
    uint4 o1{lo_words[4], lo_words[5], lo_words[6], lo_words[7]};
    uint4 o2{hi_words[0], hi_words[1], hi_words[2], hi_words[3]};
    uint4 o3{hi_words[4], hi_words[5], hi_words[6], hi_words[7]};
    uint16_t* dst = w_bf16 + size_t(n) * K + size_t(b) * 32u;
    __builtin_memcpy(__builtin_assume_aligned(dst, 16), &o0, 16u);
    __builtin_memcpy(__builtin_assume_aligned(dst + 8u, 16), &o1, 16u);
    __builtin_memcpy(__builtin_assume_aligned(dst + 16u, 16), &o2, 16u);
    __builtin_memcpy(__builtin_assume_aligned(dst + 24u, 16), &o3, 16u);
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

__global__ __launch_bounds__(kThreads) void
gguf_mxfp4_w1_relu2_bf16_tilemask_kernel(
    const uint16_t* __restrict__ x, const GgufMxfp4Block* __restrict__ blocks,
    uint16_t* __restrict__ h_bf16, uint32_t* __restrict__ tile_nz, uint32_t M,
    uint32_t N, uint32_t K) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ __align__(16) uint32_t s_lut[kLutEntries];
    gguf_w1_body(x, blocks, h_bf16, tile_nz, M, N, K, s_lut);
#else
    (void)x;
    (void)blocks;
    (void)h_bf16;
    (void)tile_nz;
    (void)M;
    (void)N;
    (void)K;
#endif
}

__global__ __launch_bounds__(kThreads) void gguf_mxfp4_w2_wmma_skip_kernel(
    const uint16_t* __restrict__ h_bf16,
    const GgufMxfp4Block* __restrict__ blocks,
    const uint32_t* __restrict__ tile_nz, float* __restrict__ y, uint32_t M,
    uint32_t N, uint32_t K, uint32_t w2_finite) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ __align__(16) uint32_t s_lut[kLutEntries];
    gguf_w2_skip_body(h_bf16, blocks, tile_nz, y, M, N, K, w2_finite, s_lut);
#else
    (void)h_bf16;
    (void)blocks;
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
inline hipError_t launch_dequant_gguf_mxfp4_to_bf16(
    const GgufMxfp4Block* blocks, uint16_t* w_bf16, uint32_t N, uint32_t K,
    hipStream_t stream = nullptr) {
    if (dequant_launch_error(blocks, w_bf16, N, K) != kOk)
        return hipErrorInvalidValue;
    const uint32_t total = N * (K >> 5u);
    const uint32_t grid = ceil_div_u32(total, kThreads);
    hipLaunchKernelGGL(dequant_gguf_mxfp4_to_bf16_kernel, dim3(grid),
                       dim3(kThreads), 0, stream, blocks, w_bf16, N, K);
    return hipGetLastError();
}

inline hipError_t launch_bf16_wmma_gemm(const uint16_t* x,
                                        const uint16_t* w_bf16, float* y,
                                        uint32_t M, uint32_t N, uint32_t K,
                                        hipStream_t stream = nullptr) {
    if (gemm_launch_error(x, w_bf16, y, M, N, K) != kOk)
        return hipErrorInvalidValue;
    const dim3 grid(ceil_div_u32(M, kCtaRows), N / kCtaCols, 1u);
    hipLaunchKernelGGL(bf16_wmma_gemm_kernel, grid, dim3(kThreads), 0, stream,
                       x, w_bf16, y, M, N, K);
    return hipGetLastError();
}

inline hipError_t launch_relu2_bf16_act(const float* y_pre, uint16_t* h_bf16,
                                        uint64_t count,
                                        hipStream_t stream = nullptr) {
    if (relu2_bf16_launch_error(y_pre, h_bf16, count) != kOk)
        return hipErrorInvalidValue;
    const uint64_t groups = count / 8ull;
    const uint64_t grid = (groups + 255ull) / 256ull;
    if (grid == 0ull || grid > 0x7FFFFFFFull) return hipErrorInvalidValue;
    hipLaunchKernelGGL(relu2_bf16_act_kernel, dim3(static_cast<uint32_t>(grid)),
                       dim3(256), 0, stream, y_pre, h_bf16, count);
    return hipGetLastError();
}

inline hipError_t launch_gguf_mxfp4_w1_relu2_bf16_tilemask(
    const uint16_t* x, const GgufMxfp4Block* blocks, uint16_t* h_bf16,
    uint32_t* tile_nz, uint32_t M, uint32_t N_mid, uint32_t K_in,
    uint32_t mask_bytes, hipStream_t stream = nullptr) {
    if (w1_fused_launch_error(x, blocks, h_bf16, tile_nz, M, N_mid, K_in,
                              mask_bytes) != kOk)
        return hipErrorInvalidValue;
    const hipError_t ze = hipMemsetAsync(tile_nz, 0, mask_bytes, stream);
    if (ze != hipSuccess) return ze;
    const dim3 grid(ceil_div_u32(M, kCtaRows), N_mid / kCtaCols, 1u);
    hipLaunchKernelGGL(gguf_mxfp4_w1_relu2_bf16_tilemask_kernel, grid,
                       dim3(kThreads), 0, stream, x, blocks, h_bf16, tile_nz,
                       M, N_mid, K_in);
    return hipGetLastError();
}

inline hipError_t launch_gguf_mxfp4_w2_wmma_skip(
    const uint16_t* h_bf16, const GgufMxfp4Block* blocks,
    const uint32_t* tile_nz, float* y, uint32_t M, uint32_t N_out,
    uint32_t N_mid, uint32_t mask_bytes, bool w2_finite,
    hipStream_t stream = nullptr) {
    if (w2_skip_launch_error(h_bf16, blocks, tile_nz, y, M, N_out, N_mid,
                             mask_bytes) != kOk)
        return hipErrorInvalidValue;
    const dim3 grid(ceil_div_u32(M, kCtaRows), N_out / kCtaCols, 1u);
    hipLaunchKernelGGL(gguf_mxfp4_w2_wmma_skip_kernel, grid, dim3(kThreads), 0,
                       stream, h_bf16, blocks, tile_nz, y, M, N_out, N_mid,
                       w2_finite ? 1u : 0u);
    return hipGetLastError();
}

}  // namespace oblgguf
