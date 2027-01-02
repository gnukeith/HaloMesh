#pragma once
// Track 4 (LH-DEC32): native untouched GGUF split-half (j, j+16) MXFP4
// prefill FFN (W1 -> relu^2 -> W2) specification and CPU oracle for gfx1151
// (RDNA 3.5, wave32).
//
// GGUF 17-byte block layout (NOT Safetensors interleaved (2j, 2j+1)!):
//   struct GgufMxfp4Block {
//       uint8_t e;       // UE8M0 scale: 2^(e-127) for 0..254; 255 = NaN
//       uint8_t qs[16];  // byte j (0..15): low nibble  = elem j    (k=0..15)
//                        //                 high nibble = elem j+16 (k=16..31)
//   };
//
// Split-half matches gfx1151 16x16x16 WMMA sub-tiles directly:
//   Low nibbles of qs[0..7]  (half=0) and qs[8..15]  (half=1) form k=0..15.
//   High nibbles of qs[0..7] (half=0) and qs[8..15]  (half=1) form k=16..31.
//   That cuts cross-lane v_permlanex16 exchanges per K32 block in half
//   (4 for k=0..15 + 4 for k=16..31 = 8, vs 16 for Safetensors interleaved).
//
// Silicon contracts carried over from flash_prefill_ffn_wmma_v3:
//   - Exact sc=0, nib=0x99 negative-weight row -> +0.0 (0x0000), exposing
//     fast-only decode wrap to +Inf -> relu^2 0x4380.
//   - Strict sub_ftz_rows_ok(M, rows): subnormal sc=0/1 nib=0x11 rows must
//     be uniformly preserved (0) or uniformly flushed (M) under HW BF16 FTZ.
//   - Explicit gguf_has_nan_scale (e == 255) rejection helper AND w2_finite
//     (all W2 e < 253) propagation parity guard when Inf/NaN scales exist.
//   - Strict word-rounded tile_nz_word_bytes for 32-bit atomicOr writes.
//   - Explicit < 240 MiB GPU + host peak budget (static_assert enforced).

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__) || defined(__HIP__) || defined(__HIP_DEVICE_COMPILE__)
#define OGM_HD __host__ __device__ __forceinline__
#else
#define OGM_HD inline
#endif

namespace oblgguf {

// ---------------------------------------------------------------------------
// Untouched GGUF MXFP4 17-byte block format.
// ---------------------------------------------------------------------------
struct GgufMxfp4Block {
    uint8_t e;
    uint8_t qs[16];
};
static_assert(sizeof(GgufMxfp4Block) == 17u,
              "GGUF MXFP4 block must be exactly 17 bytes");
static_assert(alignof(GgufMxfp4Block) == 1u,
              "GGUF MXFP4 block must have byte alignment");

// ---------------------------------------------------------------------------
// Exact-bounds 8-byte qs half loaders (split-half, any row/block alignment).
// ---------------------------------------------------------------------------
struct GgufQs8 {
    uint32_t x;
    uint32_t y;
};

OGM_HD GgufQs8 gguf_load_qs8_copy(const uint8_t* p) {
    GgufQs8 r{};
    __builtin_memcpy(&r, p, 8u);
    return r;
}

OGM_HD GgufQs8 gguf_load_qs8_funnel(const uint8_t* p) {
    const uint32_t off =
        static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p) & 3u);
    const uint8_t* base = p - off;
    uint32_t w0 = 0u;
    uint32_t w1 = 0u;
    __builtin_memcpy(&w0, __builtin_assume_aligned(base, 4u), 4u);
    __builtin_memcpy(&w1, __builtin_assume_aligned(base + 4u, 4u), 4u);
    if (off == 0u) return GgufQs8{w0, w1};
    uint32_t w2 = 0u;
    __builtin_memcpy(&w2, __builtin_assume_aligned(base + 8u, 4u), 4u);
    const uint32_t sh = off << 3u;
    const uint32_t rsh = 32u - sh;
    return GgufQs8{(w0 >> sh) | (w1 << rsh), (w1 >> sh) | (w2 << rsh)};
}

// Funnel reads at most [p-off, p-off+12): always inside this block for
// half=0; for half=1 only 1..3 bytes past qs[15] when off != 0 and b+1 < G.
// Final half=1 unaligned block falls back to the exact 8-byte copy so the
// last tensor byte is never over-read.
OGM_HD GgufQs8 gguf_load_qs8_half(const GgufMxfp4Block* blk_row, uint32_t b,
                                  uint32_t G, uint32_t half) {
    const uint8_t* p = blk_row[b].qs + (half << 3u);
    const uint32_t off =
        static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p) & 3u);
    if (off != 0u && half != 0u && b + 1u == G)
        return gguf_load_qs8_copy(p);
    return gguf_load_qs8_funnel(p);
}

// ---------------------------------------------------------------------------
// Geometry, tiling, LDS budget, Mistral 5 Flash routed expert shapes.
// ---------------------------------------------------------------------------
inline constexpr uint32_t kMxfp4Block = 32u;
inline constexpr uint32_t kMxfp4BlockBytes = 17u;
inline constexpr uint32_t kLanes = 32u;
inline constexpr uint32_t kTileRows = 64u;
inline constexpr uint32_t kTileCols = 16u;
inline constexpr uint32_t kMBlocksPerWave = 4u;
inline constexpr uint32_t kK16PerK32 = 2u;
inline constexpr uint32_t kWavesPerCta = 4u;
inline constexpr uint32_t kCtaRows = kTileRows;
inline constexpr uint32_t kCtaCols = kWavesPerCta * kTileCols;
inline constexpr uint32_t kThreads = kWavesPerCta * kLanes;
inline constexpr uint32_t kLutEntries = 256u;
inline constexpr uint32_t kLutBytes = kLutEntries * 4u;
inline constexpr uint32_t kATileBytes = kTileRows * kMxfp4Block * 2u;
inline constexpr uint32_t kATileSlots = 2u;
inline constexpr uint32_t kLdsBytes = kATileSlots * kATileBytes + kLutBytes;
static_assert(kLdsBytes == 9216u, "LDS per CTA");
static_assert(kLdsBytes <= 32768u, "LDS per CTA must stay <= 32 KiB");

inline constexpr uint32_t kRoutedKIn = 1536u;
inline constexpr uint32_t kRoutedNMid = 7168u;
inline constexpr uint32_t kRoutedNOut = 1536u;
inline constexpr uint32_t kMaxM = 256u;
inline constexpr uint32_t kMaxKIn = kRoutedKIn;
inline constexpr uint32_t kMaxNMid = kRoutedNMid;
inline constexpr uint32_t kMaxNOut = kRoutedNOut;
inline constexpr uint32_t kMaxW1Elts = kMaxNMid * kMaxKIn;
inline constexpr uint32_t kMaxW2Elts = kMaxNOut * kMaxNMid;
inline constexpr uint32_t kMaxWElts =
    kMaxW1Elts > kMaxW2Elts ? kMaxW1Elts : kMaxW2Elts;
inline constexpr uint32_t kMaxW1Blocks = kMaxNMid * (kMaxKIn / kMxfp4Block);
inline constexpr uint32_t kMaxW2Blocks = kMaxNOut * (kMaxNMid / kMxfp4Block);
inline constexpr uint32_t kMaxWBlocks =
    kMaxW1Blocks > kMaxW2Blocks ? kMaxW1Blocks : kMaxW2Blocks;
inline constexpr uint32_t kTileNzAllocBytes = 4096u;
inline constexpr uint32_t kExactSmallKThreshold = 2048u;

static_assert((kRoutedKIn / kMxfp4Block) % 4u == 0u,
              "routed W1 K32 blocks divisible by 4 (4-byte aligned rows)");
static_assert((kRoutedNMid / kMxfp4Block) % 4u == 0u,
              "routed W2 K32 blocks divisible by 4 (4-byte aligned rows)");
static_assert(uint64_t(kMaxW1Blocks) * kMxfp4BlockBytes == 5849088ull,
              "exact per-expert W1 slab size");
static_assert(uint64_t(kMaxW2Blocks) * kMxfp4BlockBytes == 5849088ull,
              "exact per-expert W2 slab size");

// ---------------------------------------------------------------------------
// Error codes and scalar bit/math helpers.
// ---------------------------------------------------------------------------
inline constexpr uint32_t kOk = 0u;
inline constexpr uint32_t kErrInvalidDim = 1u;
inline constexpr uint32_t kErrNull = 2u;
inline constexpr uint32_t kErrMisaligned = 4u;
inline constexpr uint32_t kErrMaskTooSmall = 8u;

OGM_HD constexpr uint32_t ceil_div_u32(uint32_t n, uint32_t d) {
    return (n == 0u || d == 0u) ? 0u : 1u + (n - 1u) / d;
}

OGM_HD bool is_aligned(const void* p, size_t align) {
    return p != nullptr && align != 0u &&
           ((reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u);
}

OGM_HD constexpr uint32_t sat_add_u32(uint32_t a, uint32_t b) {
    if (a == 0xFFFFFFFFu || b == 0xFFFFFFFFu) return 0xFFFFFFFFu;
    const uint32_t s = a + b;
    return s < a ? 0xFFFFFFFFu : s;
}

OGM_HD uint32_t f32_to_bits(float x) { return __builtin_bit_cast(uint32_t, x); }
OGM_HD float bits_to_f32(uint32_t u) { return __builtin_bit_cast(float, u); }

OGM_HD bool is_nan_f32(float x) {
    const uint32_t b = f32_to_bits(x);
    return (b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0u;
}

OGM_HD bool is_finite_f32(float x) {
    return (f32_to_bits(x) & 0x7F800000u) != 0x7F800000u;
}

OGM_HD bool is_normal_f32(float x) {
    const uint32_t e = f32_to_bits(x) & 0x7F800000u;
    return e != 0u && e != 0x7F800000u;
}

OGM_HD bool is_normal_bf16_bits(uint32_t b) {
    const uint32_t e = (b >> 7u) & 0xFFu;
    return e != 0u && e != 0xFFu;
}

OGM_HD float bf16_bits_to_f32(uint32_t b16) {
    return bits_to_f32((b16 & 0xFFFFu) << 16u);
}

OGM_HD float fp_mul(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

OGM_HD float fp_add(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

OGM_HD float fp_sub(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
}

OGM_HD float fp_fma(float a, float b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fmaf_rn(a, b, c);
#else
    return fmaf(a, b, c);
#endif
}

OGM_HD float fp_div(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}

// Paired sc=0/1 check: both +0 (HW BF16 WMMA FTZ) or both normal with y1=2*y0.
OGM_HD bool sc01_y_pair_ok(uint32_t u0, uint32_t u1, bool& both_zero) {
    both_zero = (u0 == 0u && u1 == 0u);
    if (both_zero) return true;
    const float y0 = bits_to_f32(u0);
    const float y1 = bits_to_f32(u1);
    if (!is_normal_f32(y0) || !is_normal_f32(y1)) return false;
    return u1 == f32_to_bits(fp_mul(y0, 2.0f));
}

// Subnormal observation must be uniform across rows (0 or M).
OGM_HD bool sub_ftz_rows_ok(uint32_t M, uint32_t ftz_rows) {
    return ftz_rows == 0u || ftz_rows == M;
}

// ---------------------------------------------------------------------------
// Tile mask layout helpers.
// ---------------------------------------------------------------------------
OGM_HD constexpr uint32_t tile_nz_required_bytes(uint32_t M, uint32_t n_mid) {
    return ceil_div_u32(M, kCtaRows) * (n_mid / kMxfp4Block);
}

OGM_HD constexpr uint32_t tile_nz_word_bytes(uint32_t M, uint32_t n_mid) {
    return (tile_nz_required_bytes(M, n_mid) + 3u) & ~3u;
}

static_assert(tile_nz_required_bytes(kMaxM, kMaxNMid) == 896u,
              "max routed packed mask is 896 B (4 x 224)");
static_assert(tile_nz_word_bytes(kMaxM, kMaxNMid) == 896u,
              "max routed word-rounded mask is 896 B");
static_assert(tile_nz_word_bytes(kMaxM, kMaxNMid) <= kTileNzAllocBytes,
              "tile_nz allocation must fit max packed mask");

// ---------------------------------------------------------------------------
// Explicit GPU + host peak memory budget (< 240 MiB, static_assert enforced).
// ---------------------------------------------------------------------------
inline constexpr uint32_t kMaxFlushMb = 64u;
inline constexpr uint64_t kMiB = 1024ull * 1024ull;
inline constexpr uint64_t kMemoryCapBytes = 240ull * kMiB;
inline constexpr uint64_t kCompareChunkBytes = 256ull * 1024ull;

inline constexpr uint64_t kGpuXBytes = uint64_t(kMaxM) * kMaxKIn * 2ull;
inline constexpr uint64_t kGpuW1BlkBytes =
    uint64_t(kMaxW1Blocks) * kMxfp4BlockBytes;
inline constexpr uint64_t kGpuW2BlkBytes =
    uint64_t(kMaxW2Blocks) * kMxfp4BlockBytes;
inline constexpr uint64_t kGpuWBf16Bytes = uint64_t(kMaxWElts) * 2ull;
inline constexpr uint64_t kGpuHBf16Bytes = uint64_t(kMaxM) * kMaxNMid * 2ull;
inline constexpr uint64_t kGpuYaBytes = uint64_t(kMaxM) * kMaxNMid * 4ull;
inline constexpr uint64_t kGpuTileNzBytes = uint64_t(kTileNzAllocBytes);
inline constexpr uint64_t kGpuFlushBytes = uint64_t(kMaxFlushMb) * kMiB;
inline constexpr uint64_t kGpuSinkBytes = 16ull;
inline constexpr uint64_t kGpuBoundBytes =
    kGpuXBytes + kGpuW1BlkBytes + kGpuW2BlkBytes + kGpuWBf16Bytes +
    kGpuHBf16Bytes + kGpuYaBytes + kGpuTileNzBytes + kGpuFlushBytes +
    kGpuSinkBytes;

inline constexpr uint64_t kHostXBytes = uint64_t(kMaxM) * kMaxKIn * 2ull;
inline constexpr uint64_t kHostWBlkBytes =
    uint64_t(kMaxWBlocks) * kMxfp4BlockBytes;
inline constexpr uint64_t kHostHRefBytes = uint64_t(kMaxM) * kMaxNMid * 2ull;
inline constexpr uint64_t kHostYRefBytes = uint64_t(kMaxM) * kMaxNOut * 4ull;
inline constexpr uint64_t kHostChunkBytes = 2ull * kCompareChunkBytes;
inline constexpr uint64_t kHostWrowBytes = uint64_t(kMaxNMid) * 4ull;
inline constexpr uint64_t kHostSmallBytes = 128ull * 1024ull;
inline constexpr uint64_t kHostBoundBytes =
    kHostXBytes + kHostWBlkBytes + kHostHRefBytes + kHostYRefBytes +
    kHostChunkBytes + kHostWrowBytes + kHostSmallBytes;
inline constexpr uint64_t kTotalBoundBytes = kGpuBoundBytes + kHostBoundBytes;

static_assert(kGpuBoundBytes < kMemoryCapBytes,
              "GPU peak budget must stay < 240 MiB");
static_assert(kTotalBoundBytes < kMemoryCapBytes,
              "GPU + host peak budget must stay < 240 MiB");

// ---------------------------------------------------------------------------
// Native MXFP4 (E2M1 + UE8M0) decode and split-half (j, j+16) indexing.
// ---------------------------------------------------------------------------
OGM_HD uint32_t gguf_nibble_at(const GgufMxfp4Block& blk, uint32_t k_in_32) {
    return (k_in_32 < 16u) ? static_cast<uint32_t>(blk.qs[k_in_32] & 0xFu)
                           : static_cast<uint32_t>(blk.qs[k_in_32 - 16u] >> 4u);
}

// Pack two low nibbles (k=2p, 2p+1) or two high nibbles (k=16+2p, 16+2p+1)
// from consecutive bytes (qs[2p], qs[2p+1]) into an 8-bit s_lut index.
OGM_HD uint32_t gguf_lo_pair_lut_idx(uint32_t b_even, uint32_t b_odd) {
    return (b_even & 0x0Fu) | ((b_odd & 0x0Fu) << 4u);
}

OGM_HD uint32_t gguf_hi_pair_lut_idx(uint32_t b_even, uint32_t b_odd) {
    return (b_even >> 4u) | (b_odd & 0xF0u);
}

OGM_HD uint32_t e2m1_f32_bits(uint32_t nib) {
    const uint32_t m = nib & 7u;
    const uint32_t mag = (m < 2u) ? (m * 0x3F000000u) : ((252u + m) << 22u);
    const uint32_t sign = (m != 0u) ? ((nib & 8u) << 28u) : 0u;
    return mag | sign;
}

OGM_HD uint32_t e2m1_bf16_bits(uint32_t nib) {
    const uint32_t m = nib & 7u;
    const uint32_t mag =
        (m < 2u) ? (m ? 0x3F00u : 0u) : (0x3F80u + ((m - 2u) << 6u));
    const uint32_t sign = (m != 0u) ? ((nib & 8u) << 12u) : 0u;
    return mag | sign;
}

OGM_HD uint32_t e2m1_pair_bf16_bits(uint32_t byte) {
    const uint32_t lo = e2m1_bf16_bits(byte & 0xFu);
    const uint32_t hi = e2m1_bf16_bits(byte >> 4u);
    return lo | (hi << 16u);
}

OGM_HD constexpr bool scale_is_slow(uint32_t sc) {
    return sc <= 1u || sc >= 253u;
}

OGM_HD uint32_t weight_f32_bits(uint32_t nib, uint32_t sc) {
    const float e = bits_to_f32(e2m1_f32_bits(nib));
    const float w_norm = fp_mul(e, bits_to_f32(sc << 23u));
    const float w_zero = fp_mul(fp_mul(e, 0x1p-64f), 0x1p-63f);
    const uint32_t wb = (sc == 0u) ? f32_to_bits(w_zero) : f32_to_bits(w_norm);
    return (sc == 255u) ? 0x7FC00000u : wb;
}

OGM_HD uint32_t f32_bits_to_bf16_rne(uint32_t u) {
    const uint32_t mag = u & 0x7FFFFFFFu;
    const uint32_t rounded = (u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u;
    const uint32_t is_nan = (mag > 0x7F800000u) ? 0xFFFFFFFFu : 0u;
    return (0x7FC0u & is_nan) | (rounded & ~is_nan & 0xFFFFu);
}

OGM_HD uint32_t dequant_weight_bf16_slow(uint32_t nib, uint32_t sc) {
    return f32_bits_to_bf16_rne(weight_f32_bits(nib, sc));
}

OGM_HD uint32_t scale_pair_fast(uint32_t pair, uint32_t sc) {
#if defined(__HIP_DEVICE_COMPILE__)
    using U16x2 = unsigned short __attribute__((ext_vector_type(2)));
    const unsigned short d = static_cast<unsigned short>((sc - 127u) << 7u);
    const U16x2 v = __builtin_bit_cast(U16x2, pair);
    const U16x2 s = v + U16x2{d, d};
    const U16x2 r = U16x2{static_cast<unsigned short>(v[0] ? s[0] : v[0]),
                          static_cast<unsigned short>(v[1] ? s[1] : v[1])};
    return __builtin_bit_cast(uint32_t, r);
#else
    const uint16_t d = static_cast<uint16_t>((sc - 127u) << 7u);
    const uint32_t lo = pair & 0xFFFFu;
    const uint32_t hi = (pair >> 16u) & 0xFFFFu;
    const uint32_t rlo = lo != 0u ? ((lo + d) & 0xFFFFu) : 0u;
    const uint32_t rhi = hi != 0u ? ((hi + d) & 0xFFFFu) : 0u;
    return rlo | (rhi << 16u);
#endif
}

// ---------------------------------------------------------------------------
// Deterministic strict-FP32 tanh / tanh-clamped squared ReLU.
// ---------------------------------------------------------------------------
OGM_HD float tanh_f32(float x) {
    const uint32_t b = f32_to_bits(x);
    if ((b & 0x7F800000u) == 0x7F800000u) {
        if ((b & 0x007FFFFFu) != 0u) return bits_to_f32(0x7FC00000u);
        return (b & 0x80000000u) != 0u ? -1.0f : 1.0f;
    }
    const uint32_t sign = b & 0x80000000u;
    const float ax = bits_to_f32(b & 0x7FFFFFFFu);
    float t;
    if (ax >= 9.02f) {
        t = 1.0f;
    } else if (ax < 0.5f) {
        const float u = fp_mul(ax, ax);
        float p = bits_to_f32(0x3A1AAC12u);
        p = fp_fma(p, u, bits_to_f32(0xBABED1B2u));
        p = fp_fma(p, u, bits_to_f32(0x3B6B69E8u));
        p = fp_fma(p, u, bits_to_f32(0xBC11371Bu));
        p = fp_fma(p, u, bits_to_f32(0x3CB327A4u));
        p = fp_fma(p, u, bits_to_f32(0xBD5D0DD1u));
        p = fp_fma(p, u, bits_to_f32(0x3E088889u));
        p = fp_fma(p, u, bits_to_f32(0xBEAAAAABu));
        const float xu = fp_mul(ax, u);
        t = fp_fma(xu, p, ax);
    } else {
        const float two_ax = fp_add(ax, ax);
        const float pp = fp_mul(two_ax, bits_to_f32(0x3FB8AA3Bu));
        const int k = static_cast<int>(fp_add(pp, 0.5f));
        const float z = -two_ax;
        float r = fp_fma(static_cast<float>(k), bits_to_f32(0x3F317200u), z);
        r = fp_fma(static_cast<float>(k), bits_to_f32(0x35BFBE8Eu), r);
        float q = bits_to_f32(0x37D00D01u);
        q = fp_fma(q, r, bits_to_f32(0x39500D01u));
        q = fp_fma(q, r, bits_to_f32(0x3AB60B61u));
        q = fp_fma(q, r, bits_to_f32(0x3C088889u));
        q = fp_fma(q, r, bits_to_f32(0x3D2AAAABu));
        q = fp_fma(q, r, bits_to_f32(0x3E2AAAABu));
        q = fp_fma(q, r, bits_to_f32(0x3F000000u));
        const float r2 = fp_mul(r, r);
        const float tail = fp_mul(r2, q);
        const float hi = fp_add(1.0f, r);
        const float lo = fp_sub(r, fp_sub(hi, 1.0f));
        const float s = fp_add(hi, tail);
        const float bb = fp_sub(s, hi);
        const float e1 = fp_add(fp_sub(hi, fp_sub(s, bb)), fp_sub(tail, bb));
        const float er = fp_add(s, fp_add(e1, lo));
        const uint32_t eb = f32_to_bits(er) - (uint32_t(k) << 23u);
        const float e = bits_to_f32(eb);
        const float num_hi = fp_sub(1.0f, e);
        const float num_lo = fp_sub(-e, fp_sub(num_hi, 1.0f));
        const float den_hi = fp_add(1.0f, e);
        const float den_lo = fp_sub(e, fp_sub(den_hi, 1.0f));
        const float qq = fp_div(num_hi, den_hi);
        const float rem = fp_add(fp_fma(-qq, den_hi, num_hi),
                                 fp_fma(-qq, den_lo, num_lo));
        t = fp_add(qq, fp_div(rem, den_hi));
    }
    return bits_to_f32(f32_to_bits(t) | sign);
}

OGM_HD float clamp_tanh_f32(float y) {
    if (is_nan_f32(y)) return bits_to_f32(0x7FC00000u);
    const float x = fp_mul(y, 0.0625f);
    const float t = tanh_f32(x);
    return fp_mul(16.0f, t);
}

OGM_HD float relu2_f32(float y) {
    if (!(y > 0.0f)) return is_nan_f32(y) ? bits_to_f32(0x7FC00000u) : 0.0f;
    const float c = clamp_tanh_f32(y);
    const float r = (c > 0.0f) ? c : 0.0f;
    return fp_mul(r, r);
}

OGM_HD uint32_t relu2_to_bf16_bits(float y) {
    return f32_bits_to_bf16_rne(f32_to_bits(relu2_f32(y)));
}

// ---------------------------------------------------------------------------
// Launch validators.
// ---------------------------------------------------------------------------
OGM_HD uint32_t gemm_dim_error(uint32_t M, uint32_t N, uint32_t K) {
    if (M == 0u || M > 65535u) return kErrInvalidDim;
    if (N < kCtaCols || (N % kCtaCols) != 0u || N > 65535u * kCtaCols)
        return kErrInvalidDim;
    if (K < kMxfp4Block || (K % kMxfp4Block) != 0u) return kErrInvalidDim;
    if (uint64_t(N) * uint64_t(K) > (1ull << 31)) return kErrInvalidDim;
    return kOk;
}

OGM_HD uint32_t dequant_launch_error(const void* blocks, const void* w_bf16,
                                     uint32_t N, uint32_t K) {
    const uint32_t dim = gemm_dim_error(1u, N, K);
    if (dim != kOk) return dim;
    if (blocks == nullptr || w_bf16 == nullptr) return kErrNull;
    if (!is_aligned(blocks, 16u) || !is_aligned(w_bf16, 16u))
        return kErrMisaligned;
    return kOk;
}

OGM_HD uint32_t gemm_launch_error(const void* x, const void* w_bf16,
                                  const void* y, uint32_t M, uint32_t N,
                                  uint32_t K) {
    const uint32_t dim = gemm_dim_error(M, N, K);
    if (dim != kOk) return dim;
    if (x == nullptr || w_bf16 == nullptr || y == nullptr) return kErrNull;
    if (!is_aligned(x, 16u) || !is_aligned(w_bf16, 16u) ||
        !is_aligned(y, 16u))
        return kErrMisaligned;
    return kOk;
}

OGM_HD uint32_t relu2_bf16_launch_error(const void* y_pre, const void* h_bf16,
                                        uint64_t count) {
    if (y_pre == nullptr || h_bf16 == nullptr) return kErrNull;
    if (!is_aligned(y_pre, 16u) || !is_aligned(h_bf16, 16u))
        return kErrMisaligned;
    if (count == 0u || (count % 8ull) != 0ull) return kErrInvalidDim;
    return kOk;
}

OGM_HD uint32_t w1_fused_launch_error(const void* x, const void* blocks,
                                      const void* h_bf16, const void* tile_nz,
                                      uint32_t M, uint32_t N_mid, uint32_t K_in,
                                      uint32_t mask_bytes) {
    const uint32_t dim = gemm_dim_error(M, N_mid, K_in);
    if (dim != kOk) return dim;
    if (x == nullptr || blocks == nullptr || h_bf16 == nullptr ||
        tile_nz == nullptr)
        return kErrNull;
    if (!is_aligned(x, 16u) || !is_aligned(blocks, 16u) ||
        !is_aligned(h_bf16, 16u) || !is_aligned(tile_nz, 4u))
        return kErrMisaligned;
    if (mask_bytes < tile_nz_word_bytes(M, N_mid)) return kErrMaskTooSmall;
    return kOk;
}

OGM_HD uint32_t w2_skip_launch_error(const void* h_bf16, const void* blocks,
                                     const void* tile_nz, const void* y,
                                     uint32_t M, uint32_t N_out, uint32_t N_mid,
                                     uint32_t mask_bytes) {
    const uint32_t dim = gemm_dim_error(M, N_out, N_mid);
    if (dim != kOk) return dim;
    if (h_bf16 == nullptr || blocks == nullptr || tile_nz == nullptr ||
        y == nullptr)
        return kErrNull;
    if (!is_aligned(h_bf16, 16u) || !is_aligned(blocks, 16u) ||
        !is_aligned(y, 16u) || !is_aligned(tile_nz, 4u))
        return kErrMisaligned;
    if (mask_bytes < tile_nz_required_bytes(M, N_mid)) return kErrMaskTooSmall;
    return kOk;
}

// ---------------------------------------------------------------------------
// Host helpers, strict CLI parser, scale admission checks, reference oracle.
// ---------------------------------------------------------------------------
inline bool parse_u32_strict(const char* s, unsigned lo, unsigned hi,
                             unsigned& out) {
    if (s == nullptr || s[0] == '\0') return false;
    unsigned v = 0u;
    for (const char* p = s; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return false;
        const unsigned d = static_cast<unsigned>(*p - '0');
        if (d > hi || v > (hi - d) / 10u) return false;
        v = v * 10u + d;
    }
    if (v < lo || v > hi) return false;
    out = v;
    return true;
}

inline bool gguf_has_nan_scale(const GgufMxfp4Block* blocks, size_t count) {
    for (size_t i = 0u; i < count; ++i)
        if (blocks[i].e == 255u) return true;
    return false;
}

inline bool gguf_scales_all_finite(const GgufMxfp4Block* blocks, size_t count) {
    for (size_t i = 0u; i < count; ++i)
        if (blocks[i].e >= 253u) return false;
    return true;
}

inline void ref_dequant_gguf_bf16(const GgufMxfp4Block* blocks, uint32_t N,
                                  uint32_t K, uint16_t* w_bf16) {
    const uint32_t G = K / kMxfp4Block;
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t b = 0u; b < G; ++b) {
            const GgufMxfp4Block& blk = blocks[size_t(n) * G + b];
            uint16_t* dst = w_bf16 + size_t(n) * K + size_t(b) * 32u;
            for (uint32_t j = 0u; j < 16u; ++j) {
                dst[j] = static_cast<uint16_t>(
                    dequant_weight_bf16_slow(blk.qs[j] & 0xFu, blk.e));
                dst[j + 16u] = static_cast<uint16_t>(
                    dequant_weight_bf16_slow(blk.qs[j] >> 4u, blk.e));
            }
        }
    }
}

inline bool wmma_wave_step_ref(float acc[32][8], const uint16_t a_frag[32][16],
                               const uint16_t b_frag[32][16]) {
    bool ok = true;
    for (int i = 0; i < 16; ++i)
        for (int k = 0; k < 16; ++k)
            if (a_frag[i][k] != a_frag[i + 16][k] ||
                b_frag[i][k] != b_frag[i + 16][k])
                ok = false;
    for (int lane = 0; lane < 32; ++lane) {
        const uint32_t half = static_cast<uint32_t>(lane) >> 4u;
        const uint32_t l16 = static_cast<uint32_t>(lane) & 15u;
        for (int j = 0; j < 8; ++j) {
            const uint32_t row = 2u * static_cast<uint32_t>(j) + half;
            float s = acc[lane][j];
            for (int k = 0; k < 16; ++k) {
                const float av = bf16_bits_to_f32(a_frag[row][k]);
                const float bv = bf16_bits_to_f32(b_frag[l16][k]);
                s = fp_fma(av, bv, s);
            }
            acc[lane][j] = s;
        }
    }
    return ok;
}

inline void ref_mask_from_h(const uint16_t* h, uint32_t M, uint32_t n_mid,
                            uint32_t* mask_words, uint32_t mask_bytes) {
    std::memset(mask_words, 0, mask_bytes);
    const uint32_t m16_tiles = ceil_div_u32(M, 16u);
    const uint32_t k16_tiles = n_mid / 16u;
    uint8_t* bytes = reinterpret_cast<uint8_t*>(mask_words);
    for (uint32_t m16 = 0u; m16 < m16_tiles; ++m16) {
        for (uint32_t k16 = 0u; k16 < k16_tiles; ++k16) {
            bool nz = false;
            for (uint32_t r = 0u; r < 16u && !nz; ++r) {
                const uint32_t row = m16 * 16u + r;
                if (row >= M) break;
                const uint16_t* hp = h + size_t(row) * n_mid + k16 * 16u;
                for (uint32_t c = 0u; c < 16u; ++c) {
                    if (hp[c] != 0u) {
                        nz = true;
                        break;
                    }
                }
            }
            if (nz) {
                const uint32_t g = m16 >> 2u;
                const uint32_t mblk = m16 & 3u;
                const uint32_t byte_idx = g * (n_mid / 32u) + (k16 >> 1u);
                const uint32_t bit = (k16 & 1u) * 4u + mblk;
                bytes[byte_idx] = static_cast<uint8_t>(bytes[byte_idx] |
                                                       (1u << bit));
            }
        }
    }
}

// Decode half-block (8 bytes of qs) into 4 packed BF16 pairs for k=0..15
// (khalf=0, low nibbles) or k=16..31 (khalf=1, high nibbles).
inline void decode_gguf_qs_half(const uint8_t qs8[8], uint32_t sc, bool khalf1,
                                bool use_slow, uint32_t out_pairs[4]) {
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t b0 = qs8[2u * p];
        const uint32_t b1 = qs8[2u * p + 1u];
        if (use_slow) {
            const uint32_t n0 = khalf1 ? (b0 >> 4u) : (b0 & 0xFu);
            const uint32_t n1 = khalf1 ? (b1 >> 4u) : (b1 & 0xFu);
            out_pairs[p] = dequant_weight_bf16_slow(n0, sc) |
                           (dequant_weight_bf16_slow(n1, sc) << 16u);
        } else {
            const uint32_t idx = khalf1 ? gguf_hi_pair_lut_idx(b0, b1)
                                        : gguf_lo_pair_lut_idx(b0, b1);
            out_pairs[p] = scale_pair_fast(e2m1_pair_bf16_bits(idx), sc);
        }
    }
}

inline void assemble_gguf_b_frag(const uint32_t local_half[32][4],
                                 uint16_t b_frag[32][16]) {
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const bool half_b = (lane >> 4u) != 0u;
        const uint32_t other = lane ^ 16u;
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t loc = local_half[lane][p];
            const uint32_t oth = local_half[other][p];
            const uint32_t w_lo = half_b ? oth : loc;
            const uint32_t w_hi = half_b ? loc : oth;
            b_frag[lane][2u * p] = static_cast<uint16_t>(w_lo & 0xFFFFu);
            b_frag[lane][2u * p + 1u] = static_cast<uint16_t>(w_lo >> 16u);
            b_frag[lane][2u * p + 8u] = static_cast<uint16_t>(w_hi & 0xFFFFu);
            b_frag[lane][2u * p + 9u] = static_cast<uint16_t>(w_hi >> 16u);
        }
    }
}

inline bool simulate_bf16_gemm_cpu(const uint16_t* x, const uint16_t* w_bf16,
                                   uint32_t M, uint32_t N, uint32_t K,
                                   float* y) {
    if (gemm_dim_error(M, N, K) != kOk) return false;
    const uint32_t G = K / kMxfp4Block;
    const uint32_t m_ctas = ceil_div_u32(M, kCtaRows);
    const uint32_t n_ctas = N / kCtaCols;
    uint16_t atile[2][4][64][8];
    bool ok = true;

    for (uint32_t bx = 0u; bx < m_ctas; ++bx) {
        for (uint32_t by = 0u; by < n_ctas; ++by) {
            const uint32_t m_cta = bx * kCtaRows;
            const uint32_t n_cta = by * kCtaCols;
            float acc[kWavesPerCta][kMBlocksPerWave][32][8]{};
            for (uint32_t b = 0u; b < G; ++b) {
                const uint32_t slot = b & 1u;
                for (uint32_t tid = 0u; tid < kThreads; ++tid) {
                    const uint32_t row0 = tid >> 2u;
                    const uint32_t j = tid & 3u;
                    for (uint32_t rr = 0u; rr < 2u; ++rr) {
                        const uint32_t row = row0 + rr * 32u;
                        uint16_t* dst = atile[slot][j][row ^ (2u * j)];
                        const uint32_t r_abs = m_cta + row;
                        const uint32_t r_safe = r_abs < M ? r_abs : (M - 1u);
                        const uint16_t* src =
                            x + size_t(r_safe) * K + size_t(b) * 32u + j * 8u;
                        for (int q = 0; q < 8; ++q) dst[q] = src[q];
                    }
                }
                for (uint32_t w = 0u; w < kWavesPerCta; ++w) {
                    const uint32_t n_base = n_cta + w * kTileCols;
                    uint16_t b_local[32][16];
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        const uint32_t half = lane >> 4u;
                        const uint32_t l16 = lane & 15u;
                        const uint16_t* wp = w_bf16 +
                                             size_t(n_base + l16) * K +
                                             size_t(b) * 32u + half * 16u;
                        for (uint32_t q = 0u; q < 16u; ++q)
                            b_local[lane][q] = wp[q];
                    }
                    uint16_t b0[32][16];
                    uint16_t b1[32][16];
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        const bool half = (lane >> 4u) != 0u;
                        const uint32_t other = lane ^ 16u;
                        for (uint32_t q = 0u; q < 16u; ++q) {
                            const uint16_t loc = b_local[lane][q];
                            const uint16_t oth = b_local[other][q];
                            b0[lane][q] = half ? oth : loc;
                            b1[lane][q] = half ? loc : oth;
                        }
                    }
                    for (uint32_t kh = 0u; kh < kK16PerK32; ++kh) {
                        const uint16_t(*bfrag)[16] = kh == 0u ? b0 : b1;
                        for (uint32_t mblk = 0u; mblk < kMBlocksPerWave;
                             ++mblk) {
                            uint16_t afrag[32][16];
                            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                                const uint32_t l16 = lane & 15u;
                                const uint32_t row = 16u * mblk + l16;
                                const uint32_t j0 = 2u * kh;
                                const uint32_t j1 = j0 + 1u;
                                const uint16_t* lo =
                                    atile[slot][j0][row ^ (2u * j0)];
                                const uint16_t* hi =
                                    atile[slot][j1][row ^ (2u * j1)];
                                for (int q = 0; q < 8; ++q) afrag[lane][q] = lo[q];
                                for (int q = 0; q < 8; ++q)
                                    afrag[lane][q + 8] = hi[q];
                            }
                            if (!wmma_wave_step_ref(acc[w][mblk], afrag, bfrag))
                                ok = false;
                        }
                    }
                }
            }
            for (uint32_t w = 0u; w < kWavesPerCta; ++w) {
                const uint32_t n_base = n_cta + w * kTileCols;
                for (uint32_t mblk = 0u; mblk < kMBlocksPerWave; ++mblk) {
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        const uint32_t half = lane >> 4u;
                        const uint32_t l16 = lane & 15u;
                        const uint32_t col = n_base + l16;
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            const uint32_t row =
                                m_cta + 16u * mblk + 2u * j + half;
                            if (row < M)
                                y[size_t(row) * N + col] =
                                    acc[w][mblk][lane][j];
                        }
                    }
                }
            }
        }
    }
    return ok;
}

inline bool simulate_gguf_w1_fused_cpu(
    const uint16_t* x, const GgufMxfp4Block* blocks, uint32_t M, uint32_t N,
    uint32_t K, uint16_t* h_bf16, uint32_t* mask_words, uint32_t mask_bytes,
    bool bug_fast_only = false) {
    if (gemm_dim_error(M, N, K) != kOk) return false;
    if (mask_bytes < tile_nz_word_bytes(M, N)) return false;
    std::memset(mask_words, 0, mask_bytes);
    const uint32_t G = K / kMxfp4Block;
    const uint32_t m_ctas = ceil_div_u32(M, kCtaRows);
    const uint32_t n_ctas = N / kCtaCols;
    const uint32_t k16_tiles = N / 16u;
    uint16_t atile[2][4][64][8];
    bool ok = true;

    for (uint32_t bx = 0u; bx < m_ctas; ++bx) {
        for (uint32_t by = 0u; by < n_ctas; ++by) {
            const uint32_t m_cta = bx * kCtaRows;
            const uint32_t n_cta = by * kCtaCols;
            float acc[kWavesPerCta][kMBlocksPerWave][32][8]{};

            for (uint32_t b = 0u; b < G; ++b) {
                const uint32_t slot = b & 1u;
                for (uint32_t tid = 0u; tid < kThreads; ++tid) {
                    const uint32_t row0 = tid >> 2u;
                    const uint32_t j = tid & 3u;
                    for (uint32_t rr = 0u; rr < 2u; ++rr) {
                        const uint32_t row = row0 + rr * 32u;
                        uint16_t* dst = atile[slot][j][row ^ (2u * j)];
                        const uint32_t r_abs = m_cta + row;
                        const uint32_t r_safe = r_abs < M ? r_abs : (M - 1u);
                        const uint16_t* src =
                            x + size_t(r_safe) * K + size_t(b) * 32u + j * 8u;
                        for (int q = 0; q < 8; ++q) dst[q] = src[q];
                    }
                }
                for (uint32_t w = 0u; w < kWavesPerCta; ++w) {
                    const uint32_t n_base = n_cta + w * kTileCols;
                    uint8_t qs_lane[32][8];
                    uint32_t sc_lane[32];
                    bool any_slow = false;
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        const uint32_t half = lane >> 4u;
                        const uint32_t l16 = lane & 15u;
                        const GgufMxfp4Block& blk =
                            blocks[size_t(n_base + l16) * G + b];
                        sc_lane[lane] = blk.e;
                        if (!bug_fast_only && scale_is_slow(sc_lane[lane]))
                            any_slow = true;
                        std::memcpy(qs_lane[lane], blk.qs + half * 8u, 8u);
                    }
                    for (uint32_t kh = 0u; kh < kK16PerK32; ++kh) {
                        uint32_t local_half[32][4];
                        for (uint32_t lane = 0u; lane < 32u; ++lane)
                            decode_gguf_qs_half(qs_lane[lane], sc_lane[lane],
                                                kh != 0u, any_slow,
                                                local_half[lane]);
                        uint16_t bfrag[32][16];
                        assemble_gguf_b_frag(local_half, bfrag);
                        for (uint32_t mblk = 0u; mblk < kMBlocksPerWave;
                             ++mblk) {
                            uint16_t afrag[32][16];
                            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                                const uint32_t l16 = lane & 15u;
                                const uint32_t row = 16u * mblk + l16;
                                const uint32_t j0 = 2u * kh;
                                const uint32_t j1 = j0 + 1u;
                                const uint16_t* lo =
                                    atile[slot][j0][row ^ (2u * j0)];
                                const uint16_t* hi =
                                    atile[slot][j1][row ^ (2u * j1)];
                                for (int q = 0; q < 8; ++q) afrag[lane][q] = lo[q];
                                for (int q = 0; q < 8; ++q)
                                    afrag[lane][q + 8] = hi[q];
                            }
                            if (!wmma_wave_step_ref(acc[w][mblk], afrag, bfrag))
                                ok = false;
                        }
                    }
                }
            }

            for (uint32_t w = 0u; w < kWavesPerCta; ++w) {
                const uint32_t n_base = n_cta + w * kTileCols;
                const uint32_t k16_tile = n_base / 16u;
                uint32_t tile_nibble = 0u;
                for (uint32_t mblk = 0u; mblk < kMBlocksPerWave; ++mblk) {
                    bool any_nz = false;
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        const uint32_t half = lane >> 4u;
                        const uint32_t l16 = lane & 15u;
                        const uint32_t col = n_base + l16;
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            const uint32_t row =
                                m_cta + 16u * mblk + 2u * j + half;
                            if (row >= M) continue;
                            const uint32_t hb =
                                relu2_to_bf16_bits(acc[w][mblk][lane][j]);
                            h_bf16[size_t(row) * N + col] =
                                static_cast<uint16_t>(hb);
                            if (hb != 0u) any_nz = true;
                        }
                    }
                    if (any_nz) tile_nibble |= (1u << mblk);
                }
                if (tile_nibble != 0u) {
                    const uint32_t nib_idx = bx * k16_tiles + k16_tile;
                    const uint32_t word = nib_idx >> 3u;
                    const uint32_t shift = (nib_idx & 7u) * 4u;
                    mask_words[word] |= (tile_nibble << shift);
                }
            }
        }
    }
    return ok;
}

struct SimW2Stats {
    uint32_t executed_blocks = 0u;
    uint32_t skipped_zero_blocks = 0u;
    uint32_t forced_zero_blocks = 0u;
};

inline bool simulate_gguf_w2_skip_cpu(
    const uint16_t* h_bf16, const GgufMxfp4Block* blocks, uint32_t M,
    uint32_t N, uint32_t K, const uint32_t* mask_words, uint32_t mask_bytes,
    float* y_out, bool bug_ignore_guard = false, SimW2Stats* stats_out = nullptr) {
    if (gemm_dim_error(M, N, K) != kOk) return false;
    if (mask_bytes < tile_nz_required_bytes(M, K)) return false;
    const uint32_t G = K / kMxfp4Block;
    const uint32_t m_ctas = ceil_div_u32(M, kCtaRows);
    const uint32_t n_ctas = N / kCtaCols;
    const uint8_t* mask_bytes_view =
        reinterpret_cast<const uint8_t*>(mask_words);
    const bool finite_skip =
        bug_ignore_guard ? true
                         : gguf_scales_all_finite(blocks, size_t(N) * G);
    bool ok = true;
    SimW2Stats st{};

    for (uint32_t bx = 0u; bx < m_ctas; ++bx) {
        for (uint32_t by = 0u; by < n_ctas; ++by) {
            const uint32_t m_cta = bx * kCtaRows;
            const uint32_t n_cta = by * kCtaCols;
            float acc[kWavesPerCta][kMBlocksPerWave][32][8]{};

            for (uint32_t b = 0u; b < G; ++b) {
                const uint32_t mb = mask_bytes_view[bx * G + b];
                if (finite_skip && mb == 0u) {
                    ++st.skipped_zero_blocks;
                    continue;
                }
                if (!finite_skip && mb == 0u) ++st.forced_zero_blocks;
                ++st.executed_blocks;
                for (uint32_t w = 0u; w < kWavesPerCta; ++w) {
                    const uint32_t n_base = n_cta + w * kTileCols;
                    uint8_t qs_lane[32][8];
                    uint32_t sc_lane[32];
                    bool any_slow = false;
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        const uint32_t half = lane >> 4u;
                        const uint32_t l16 = lane & 15u;
                        const GgufMxfp4Block& blk =
                            blocks[size_t(n_base + l16) * G + b];
                        sc_lane[lane] = blk.e;
                        if (scale_is_slow(sc_lane[lane])) any_slow = true;
                        std::memcpy(qs_lane[lane], blk.qs + half * 8u, 8u);
                    }
                    for (uint32_t kh = 0u; kh < kK16PerK32; ++kh) {
                        uint32_t local_half[32][4];
                        for (uint32_t lane = 0u; lane < 32u; ++lane)
                            decode_gguf_qs_half(qs_lane[lane], sc_lane[lane],
                                                kh != 0u, any_slow,
                                                local_half[lane]);
                        uint16_t bfrag[32][16];
                        assemble_gguf_b_frag(local_half, bfrag);
                        for (uint32_t mblk = 0u; mblk < kMBlocksPerWave;
                             ++mblk) {
                            uint16_t afrag[32][16];
                            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                                const uint32_t l16 = lane & 15u;
                                const uint32_t row_abs =
                                    m_cta + 16u * mblk + l16;
                                const uint32_t row =
                                    row_abs < M ? row_abs : (M - 1u);
                                const uint32_t kbase = b * 32u + kh * 16u;
                                for (uint32_t q = 0u; q < 16u; ++q)
                                    afrag[lane][q] =
                                        h_bf16[size_t(row) * K + kbase + q];
                            }
                            if (!wmma_wave_step_ref(acc[w][mblk], afrag, bfrag))
                                ok = false;
                        }
                    }
                }
            }

            for (uint32_t w = 0u; w < kWavesPerCta; ++w) {
                const uint32_t n_base = n_cta + w * kTileCols;
                for (uint32_t mblk = 0u; mblk < kMBlocksPerWave; ++mblk) {
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        const uint32_t half = lane >> 4u;
                        const uint32_t l16 = lane & 15u;
                        const uint32_t col = n_base + l16;
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            const uint32_t row =
                                m_cta + 16u * mblk + 2u * j + half;
                            if (row < M)
                                y_out[size_t(row) * N + col] =
                                    acc[w][mblk][lane][j];
                        }
                    }
                }
            }
        }
    }
    if (stats_out != nullptr) *stats_out = st;
    return ok;
}

// ---------------------------------------------------------------------------
// Deterministic host fixtures (splitmix64).
// ---------------------------------------------------------------------------
inline uint64_t splitmix64(uint64_t& s) {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

inline void fill_exact_x(uint16_t* x, uint32_t M, uint32_t K, uint64_t seed) {
    static const uint16_t xvals[5] = {0x0000u, 0x3E80u, 0x3F00u, 0x3F40u,
                                      0x3F80u};
    uint64_t s = seed;
    const size_t mk = size_t(M) * K;
    for (size_t i = 0u; i < mk; ++i) x[i] = xvals[splitmix64(s) % 5u];
}

inline void fill_exact_gguf_w1(GgufMxfp4Block* blocks, uint32_t N, uint32_t K,
                               uint64_t seed) {
    static const uint8_t svals_lo[6] = {119u, 120u, 121u, 122u, 123u, 124u};
    static const uint8_t svals_hi[6] = {117u, 118u, 119u, 120u, 121u, 122u};
    const uint8_t* svals = (K > kExactSmallKThreshold) ? svals_hi : svals_lo;
    uint64_t s = seed;
    const size_t nblk = size_t(N) * (K / kMxfp4Block);
    for (size_t i = 0u; i < nblk; ++i) {
        blocks[i].e = svals[splitmix64(s) % 6u];
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint64_t hv = splitmix64(s);
            const uint32_t lo = static_cast<uint32_t>(hv % 8u);
            const uint32_t hi = static_cast<uint32_t>((hv >> 8u) % 8u);
            blocks[i].qs[j] = static_cast<uint8_t>(lo | (hi << 4u));
        }
    }
}

inline void fill_exact_gguf_w2(GgufMxfp4Block* blocks, uint32_t N, uint32_t K,
                               uint64_t seed) {
    static const uint8_t nvals[6] = {0u, 1u, 2u, 3u, 4u, 6u};
    uint64_t s = seed;
    const size_t nblk = size_t(N) * (K / kMxfp4Block);
    for (size_t i = 0u; i < nblk; ++i) {
        blocks[i].e = 127u;
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint64_t hv = splitmix64(s);
            const uint32_t lo = nvals[hv % 6u];
            const uint32_t hi = nvals[(hv >> 8u) % 6u];
            blocks[i].qs[j] = static_cast<uint8_t>(lo | (hi << 4u));
        }
    }
}

inline void fill_special_x(uint16_t* x, uint32_t M, uint32_t K, uint64_t seed) {
    uint64_t s = seed;
    const size_t mk = size_t(M) * K;
    for (size_t i = 0u; i < mk; ++i) {
        const uint64_t hv = splitmix64(s);
        const uint32_t e = 188u + static_cast<uint32_t>(hv & 1u);
        const uint32_t man = static_cast<uint32_t>((hv >> 8u) & 0x7Fu);
        x[i] = static_cast<uint16_t>((e << 7u) | man);
    }
}

// SPECIAL W1 (H parity): forced rows at b=0:
//   n=0 sc=0 nib 0x11 -> slow 0x0020 subnormal (HW-FTZ observation row)
//   n=1 sc=1 nib 0x11 -> slow 0x0040 subnormal (HW-FTZ observation row)
//   n=2..4 scales 253/254/255 nib 0x77 -> Inf/NaN (n=4 canonical NaN H)
//   n=5 sc=0 nib 0x77 -> slow 0x0140 normal
//   n=6 sc=1 nib 0x77 -> slow 0x01C0 normal
//   n=7 sc=0 nib 0x99 -> slow 0x8020 negative -> relu^2 +0.0 (fast -> 0x4380)
//   n=8 canonical zero nibbles {0x88,0x80,0x08,0x00}
//   n=9 asymmetric split-half sentinel (sc=120, qs[j]=0x92 -> k=0..15 +1.0, k=16..31 -0.5)
inline void fill_special_gguf_w1_h(GgufMxfp4Block* blocks, uint32_t N,
                                   uint32_t K, uint64_t seed) {
    uint64_t s = seed;
    const uint32_t G = K / kMxfp4Block;
    const size_t nblk = size_t(N) * G;
    for (size_t i = 0u; i < nblk; ++i) {
        blocks[i].e = static_cast<uint8_t>(splitmix64(s) & 0xFFu);
        for (uint32_t j = 0u; j < 16u; ++j)
            blocks[i].qs[j] = static_cast<uint8_t>(splitmix64(s) & 0xFFu);
    }
    static const uint8_t forced[8] = {0u, 1u, 253u, 254u, 255u, 0u, 1u, 0u};
    for (uint32_t n = 0u; n < 8u && n < N; ++n) {
        const uint8_t fb = (n < 2u) ? 0x11u : ((n == 7u) ? 0x99u : 0x77u);
        GgufMxfp4Block& b0 = blocks[size_t(n) * G];
        b0.e = forced[n];
        std::memset(b0.qs, fb, 16u);
        if (n < 2u || n >= 5u) {
            for (uint32_t b = 1u; b < G; ++b) {
                blocks[size_t(n) * G + b].e = 120u;
                std::memset(blocks[size_t(n) * G + b].qs, 0u, 16u);
            }
        }
    }
    if (N > 8u) {
        static const uint8_t pat[4] = {0x88u, 0x80u, 0x08u, 0x00u};
        std::memcpy(blocks[size_t(8u) * G].qs, pat, 4u);
    }
    if (N > 9u) {
        blocks[size_t(9u) * G].e = 120u;
        std::memset(blocks[size_t(9u) * G].qs, 0x92u, 16u);
        for (uint32_t b = 1u; b < G; ++b) {
            blocks[size_t(9u) * G + b].e = 120u;
            std::memset(blocks[size_t(9u) * G + b].qs, 0u, 16u);
        }
    }
}

inline void fill_special_gguf_w1_clean(GgufMxfp4Block* blocks, uint32_t N,
                                       uint32_t K, uint64_t seed) {
    uint64_t s = seed;
    const uint32_t G = K / kMxfp4Block;
    const size_t nblk = size_t(N) * G;
    for (size_t i = 0u; i < nblk; ++i) {
        blocks[i].e = static_cast<uint8_t>(splitmix64(s) % 171u);
        for (uint32_t j = 0u; j < 16u; ++j)
            blocks[i].qs[j] = static_cast<uint8_t>(splitmix64(s) & 0xFFu);
    }
    static const uint8_t forced[3] = {0u, 1u, 140u};
    for (uint32_t n = 0u; n < 3u && n < N; ++n) {
        const uint8_t fb = (n < 2u) ? 0x11u : 0x77u;
        blocks[size_t(n) * G].e = forced[n];
        std::memset(blocks[size_t(n) * G].qs, fb, 16u);
        for (uint32_t b = 1u; b < G; ++b) {
            blocks[size_t(n) * G + b].e = 120u;
            std::memset(blocks[size_t(n) * G + b].qs, 0u, 16u);
        }
    }
    if (N > 5u) {
        static const uint8_t pat[4] = {0x88u, 0x80u, 0x08u, 0x00u};
        std::memcpy(blocks[size_t(5u) * G].qs, pat, 4u);
    }
    if (N >= 32u) {
        for (uint32_t n = N - 32u; n < N; ++n) {
            for (uint32_t b = 0u; b < G; ++b) {
                blocks[size_t(n) * G + b].e = 120u;
                std::memset(blocks[size_t(n) * G + b].qs, 0xFFu, 16u);
            }
        }
    }
}

inline void fill_special_gguf_w2_guard(GgufMxfp4Block* blocks, uint32_t N,
                                       uint32_t K, uint64_t seed) {
    uint64_t s = seed;
    const uint32_t G = K / kMxfp4Block;
    const uint32_t b_last = G - 1u;
    const size_t nblk = size_t(N) * G;
    for (size_t i = 0u; i < nblk; ++i) {
        blocks[i].e = static_cast<uint8_t>(110u + (splitmix64(s) % 31u));
        for (uint32_t j = 0u; j < 16u; ++j)
            blocks[i].qs[j] = static_cast<uint8_t>(splitmix64(s) & 0xFFu);
    }
    static const uint8_t forced[5] = {0u, 1u, 253u, 254u, 255u};
    for (uint32_t n = 0u; n < 5u && n < N; ++n) {
        blocks[size_t(n) * G].e = forced[n];
        std::memset(blocks[size_t(n) * G].qs, 0x77u, 16u);
        if (n < 2u) {
            for (uint32_t b = 1u; b < G; ++b) {
                blocks[size_t(n) * G + b].e = 120u;
                std::memset(blocks[size_t(n) * G + b].qs, 0u, 16u);
            }
        }
    }
    if (N > 8u) {
        static const uint8_t pat[4] = {0x88u, 0x80u, 0x08u, 0x00u};
        std::memcpy(blocks[size_t(5u) * G].qs, pat, 4u);
        blocks[size_t(5u) * G].e = 0u;
        blocks[size_t(6u) * G].e = 1u;
        for (uint32_t r = 0u; r < 2u; ++r) {
            const uint32_t n = 7u + r;
            blocks[size_t(n) * G].e = static_cast<uint8_t>(r);
            std::memset(blocks[size_t(n) * G].qs, 0x11u, 16u);
            for (uint32_t b = 1u; b < G; ++b) {
                blocks[size_t(n) * G + b].e = 120u;
                std::memset(blocks[size_t(n) * G + b].qs, 0u, 16u);
            }
        }
    }
    if (N >= 64u) {
        for (uint32_t n = 0u; n < 16u; ++n)
            blocks[size_t(n) * G + b_last].e = 120u;
        static const uint8_t guard_sc[3] = {255u, 254u, 253u};
        for (uint32_t grp = 0u; grp < 3u; ++grp) {
            for (uint32_t n = 16u + grp * 16u; n < 32u + grp * 16u; ++n) {
                blocks[size_t(n) * G + b_last].e = guard_sc[grp];
                std::memset(blocks[size_t(n) * G + b_last].qs, 0x77u, 16u);
            }
        }
    }
}

enum class SparsityMode : uint32_t {
    Dense = 0u,
    Unif85,
    Unif90,
    Unif95,
    Struct50,
    Struct75,
    Struct75K16,
    Count
};

inline const char* sparsity_mode_name(SparsityMode m) {
    switch (m) {
        case SparsityMode::Dense: return "dense";
        case SparsityMode::Unif85: return "unif85";
        case SparsityMode::Unif90: return "unif90";
        case SparsityMode::Unif95: return "unif95";
        case SparsityMode::Struct50: return "struct50";
        case SparsityMode::Struct75: return "struct75";
        case SparsityMode::Struct75K16: return "struct75_k16";
        case SparsityMode::Count: break;
    }
    return "unknown";
}

inline bool mode_is_uniform(SparsityMode m) {
    return m == SparsityMode::Unif85 || m == SparsityMode::Unif90 ||
           m == SparsityMode::Unif95;
}

inline bool timing_k32_dead(SparsityMode m, uint32_t b) {
    if (m == SparsityMode::Struct50) return ((b * 5u + 3u) & 7u) < 4u;
    if (m == SparsityMode::Struct75) return ((b * 5u + 3u) & 7u) < 6u;
    return false;
}

inline bool timing_k16_dead(SparsityMode m, uint32_t t) {
    if (m == SparsityMode::Struct75K16) return ((t * 5u + 3u) & 7u) < 6u;
    return false;
}

inline uint32_t uniform_neg_threshold_u32(SparsityMode m, uint32_t K_in) {
    double z = 0.0;
    if (m == SparsityMode::Unif85) z = 1.036433389;
    else if (m == SparsityMode::Unif90) z = 1.281551566;
    else if (m == SparsityMode::Unif95) z = 1.644853627;
    else return 0u;
    const double mu_x = 0.75;
    const double Ex2 = 0.625;
    const double Ee = 18.0 / 7.0;
    const double Ee2 = 68.5 / 7.0;
    const double C =
        std::sqrt(static_cast<double>(K_in)) * mu_x * Ee / std::sqrt(Ex2 * Ee2);
    double q = 0.5 + 0.5 * z / C;
    if (q < 0.0) q = 0.0;
    if (q > 1.0) q = 1.0;
    const double t = q * 4294967296.0;
    if (t >= 4294967296.0) return 0xFFFFFFFFu;
    return static_cast<uint32_t>(t);
}

inline void fill_timing_x(uint16_t* x, uint32_t M, uint32_t K, uint64_t seed) {
    uint64_t s = seed;
    const size_t mk = size_t(M) * K;
    for (size_t i = 0u; i < mk; ++i)
        x[i] = (splitmix64(s) & 1ull) ? 0x3F80u : 0x3F00u;
}

inline void fill_timing_gguf_w1(GgufMxfp4Block* blocks, uint32_t N_mid,
                                uint32_t K_in, SparsityMode mode,
                                uint64_t seed) {
    uint64_t s = seed;
    const uint32_t G = K_in / kMxfp4Block;
    const bool unif = mode_is_uniform(mode);
    const uint32_t neg_thresh =
        unif ? uniform_neg_threshold_u32(mode, K_in) : 0u;
    const uint8_t row_sc =
        unif ? ((K_in <= kExactSmallKThreshold) ? 125u : 124u)
             : ((K_in <= kExactSmallKThreshold) ? 122u : 120u);
    for (uint32_t n = 0u; n < N_mid; ++n) {
        const bool dead =
            (mode == SparsityMode::Struct50 || mode == SparsityMode::Struct75)
                ? timing_k32_dead(mode, n / 32u)
                : (mode == SparsityMode::Struct75K16
                       ? timing_k16_dead(mode, n / 16u)
                       : false);
        for (uint32_t b = 0u; b < G; ++b) {
            GgufMxfp4Block& blk = blocks[size_t(n) * G + b];
            blk.e = row_sc;
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint64_t h1 = splitmix64(s);
                const uint64_t h2 = splitmix64(s);
                const uint32_t mag1 = 1u + static_cast<uint32_t>(h1 % 7u);
                const uint32_t mag2 = 1u + static_cast<uint32_t>(h2 % 7u);
                const bool neg1 =
                    unif ? (static_cast<uint32_t>(h1 >> 32u) < neg_thresh)
                         : dead;
                const bool neg2 =
                    unif ? (static_cast<uint32_t>(h2 >> 32u) < neg_thresh)
                         : dead;
                blk.qs[j] = static_cast<uint8_t>((mag1 | (neg1 ? 8u : 0u)) |
                                                 ((mag2 | (neg2 ? 8u : 0u))
                                                  << 4u));
            }
        }
    }
}

inline void fill_timing_gguf_w2(GgufMxfp4Block* blocks, uint32_t N_out,
                                uint32_t K2, uint64_t seed) {
    uint64_t s = seed;
    const uint32_t G = K2 / kMxfp4Block;
    const size_t nblk = size_t(N_out) * G;
    for (size_t i = 0u; i < nblk; ++i) {
        blocks[i].e = static_cast<uint8_t>(114u + (splitmix64(s) % 5u));
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint64_t h1 = splitmix64(s);
            const uint64_t h2 = splitmix64(s);
            const uint32_t mag1 = 1u + static_cast<uint32_t>(h1 % 7u);
            const uint32_t mag2 = 1u + static_cast<uint32_t>(h2 % 7u);
            const bool neg1 = ((h1 >> 32u) & 1u) != 0u;
            const bool neg2 = ((h2 >> 32u) & 1u) != 0u;
            blocks[i].qs[j] = static_cast<uint8_t>(
                (mag1 | (neg1 ? 8u : 0u)) | ((mag2 | (neg2 ? 8u : 0u)) << 4u));
        }
    }
}

}  // namespace oblgguf
