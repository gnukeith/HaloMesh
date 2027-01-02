#pragma once
// LD-DEC21 Track 3: end-to-end MXFP4 prefill FFN (W1 -> relu^2 -> W2) with
// exact 16x16 activation-tile zero-K skipping for gfx1151 (RDNA 3.5, wave32).
//
// Contract
// --------
//   H_fp32[M, N_mid] = relu2(X[M, K_in] @ W1[N_mid, K_in]^T)
//   H_bf16[M, N_mid] = bf16_rne(H_fp32)              (exact BF16, 16B aligned)
//   Y[M, N_out]      = H_bf16[M, N_mid] @ W2[N_out, N_mid]^T
//   X        : BF16 bits, row-major [M, K_in], 16-byte aligned.
//   W1, W2   : native MXFP4, lossless layout (zero re-quantization):
//                nibbles[N][K/2]: byte q holds K index 2q in bits 0..3 and
//                  K index 2q+1 in bits 4..7 (low nibble first).
//                scales[N][K/32]: one UE8M0 byte per row and 32-K block.
//              K % 32 == 0, N % 64 == 0, M >= 1.
//   H_bf16   : BF16 bits, row-major [M, N_mid], 16-byte aligned.
//   Y        : FP32, row-major [M, N_out], 16-byte aligned.
//   relu2(y) = (r > 0 ? r : +0)^2, r = 16 * tanh(y / 16), deterministic strict
//              FP32 shared by host and device (no libm tanh call, no FP64,
//              NaN -> canonical qNaN 0x7FC00000, output never -0.0f).
//
// Dequant-to-BF16 contract (identical to LD-DEC20):
//   Each E2M1 nibble {0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6} is exact in
//   BF16; nibble 0x0 and nibble 0x8 both canonicalize to +0.0. The UE8M0
//   scale is 2^(sc-127) for sc in 0..254 and canonical qNaN for sc == 255
//   (scale 0 uses the FTZ-safe two-step 2^-64 * 2^-63 multiply). The exact
//   FP32 weight is converted to BF16 with round-to-nearest-even.
//   Fast path (sc in 2..252): exact exponent add ((sc - 127) << 7) on each
//   nonzero packed BF16 half using the 1 KiB packed-BF16 LDS LUT.
//   Slow path scales {0, 1, 253, 254, 255} use the exact canonical decode.
//
// Exact 16x16 tile-nonzero bitmask (uint32_t tile_nz[])
// -----------------------------------------------------
//   Stage 1 (Arm B W1 fused) emits one bit per (16-row M-tile, 16-col H-tile)
//   set iff ANY of the 256 BF16 values in that 16x16 tile of H_bf16 is
//   non-zero (bf16 bits != 0x0000; relu2 never emits -0.0).
//   Layout: a 4-bit nibble per (m64_group = ceil(M/64) group of 4 m16 tiles,
//   k16_tile = 16-col H tile):
//       idx   = m64_group * (N_mid/16) + k16_tile
//       word  = idx >> 3              (eight nibbles per uint32 word)
//       shift = (idx & 7) * 4
//       nibble bit m (0..3) = m16 tile (m64_group*4 + m) is non-zero.
//   Viewed as bytes (Stage 2 kernel), byte (m64_group * G + b) holds the two
//   k16 tiles of K32 block b = k16_tile/2:
//       bits 0..3 = low nibble  = k16 = 2*b     (khalf 0), bits = mblk 0..3
//       bits 4..7 = high nibble = k16 = 2*b + 1 (khalf 1), bits = mblk 0..3
//   Required bytes = ceil(M/64) * (N_mid/32); max 4*236 = 944 B (alloc 4 KiB).
//   Stage 1 zeroes those bytes via hipMemsetAsync then each wave atomicOr's
//   its 4-bit nibble exactly once per 64x64 output tile.
//
// Exact skip rule (Stage 2 Arm B W2)
// ----------------------------------
//   A 16x16 tile with mask bit 0 has H_bf16 == +0.0 in all 256 positions.
//   A 64x32 CTA block whose mask byte is 0 has all 4 mblks x 2 khalfs zero.
//   For finite weights w (every W2 scale byte < 253: sc in 0..252 decodes
//   to finite BF16, including subnormals for sc=0/1), 0.0 * w = +-0.0 and
//   adding +-0.0 cannot change accumulator bits, so the entire block (A
//   staging, barrier, W2 nibble/scale load, decode and WMMA) is skipped
//   bit-exactly. If ANY W2 scale byte is >= 253 the decoded weight can be
//   +Inf, -Inf or NaN (0 * Inf = 0 * NaN = NaN), so callers pass
//   w2_finite = 0 and the kernel disables skipping: it runs the standard
//   ascending-K WMMA path on every block using the true +0.0 A tiles,
//   preserving Arm A NaN/Inf bits exactly. (Computing w2_finite once at
//   weight-load time costs a single 1.3 MB byte scan; no per-block guard
//   branch sits in the hot loop.)
//
// CPU WMMA model / exactness:
//   Same as LD-DEC20: wmma_wave_step_ref sums each 16-K step with strict
//   sequential FP32 FMA. gfx1151 hardware WMMA uses a non-IEEE internal
//   accumulator, so CPU bit-parity is gated on the EXACT fixture where every
//   product and partial sum is exactly representable and all addends are
//   nonnegative. On arbitrary signed/special data the hardware gate is
//   Arm A vs Arm B (identical WMMA instructions/operands/order, except
//   proven-exact skipped zero tiles).

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__HIPCC__) || defined(__HIP__) || defined(__HIP_DEVICE_COMPILE__)
#define FPF_HD __host__ __device__ __forceinline__
#else
#define FPF_HD inline
#endif

namespace flashprefill {

// ---------------------------------------------------------------------------
// Geometry, tiling, LDS budget, target shapes.
// ---------------------------------------------------------------------------
inline constexpr uint32_t kMxfp4Block = 32u;
inline constexpr uint32_t kMxfp4BlockBytes = 16u;
inline constexpr uint32_t kLanes = 32u;
inline constexpr uint32_t kTileRows = 64u;          // 4 M-blocks of 16 per wave
inline constexpr uint32_t kTileCols = 16u;          // 1 N-block of 16 per wave
inline constexpr uint32_t kMBlocksPerWave = 4u;
inline constexpr uint32_t kK16PerK32 = 2u;
inline constexpr uint32_t kWavesPerCta = 4u;
inline constexpr uint32_t kCtaRows = kTileRows;     // 64 rows per CTA
inline constexpr uint32_t kCtaCols = kWavesPerCta * kTileCols;  // 64 cols
inline constexpr uint32_t kThreads = kWavesPerCta * kLanes;     // 128
inline constexpr uint32_t kLutEntries = 256u;
inline constexpr uint32_t kLutBytes = kLutEntries * 4u;         // 1024 B
inline constexpr uint32_t kATileBytes = kTileRows * kMxfp4Block * 2u;  // 4096 B
inline constexpr uint32_t kATileSlots = 2u;
inline constexpr uint32_t kLdsBytes = kATileSlots * kATileBytes + kLutBytes;
static_assert(kLdsBytes == 9216u, "LDS per CTA");
static_assert(kLdsBytes <= 32768u, "LDS per CTA must stay <= 32 KiB");

// Target Mistral 5 Flash FFN geometries (LD-DEC21, TP3 where noted).
inline constexpr uint32_t kRoutedKIn = 1536u;
inline constexpr uint32_t kRoutedNMid = 7168u;
inline constexpr uint32_t kRoutedNOut = 1536u;
inline constexpr uint32_t kDenseKIn = 5632u;
inline constexpr uint32_t kDenseNMid = 7552u;
inline constexpr uint32_t kDenseNOut = 5632u;

inline constexpr uint32_t kMaxM = 256u;
inline constexpr uint32_t kMaxKIn = kDenseKIn;
inline constexpr uint32_t kMaxNMid = kDenseNMid;
inline constexpr uint32_t kMaxNOut = kDenseNOut;
inline constexpr uint32_t kMaxW1Elts = kMaxNMid * kMaxKIn;
inline constexpr uint32_t kMaxW2Elts = kMaxNOut * kMaxNMid;
inline constexpr uint32_t kMaxWElts = kMaxW1Elts > kMaxW2Elts ? kMaxW1Elts
                                                              : kMaxW2Elts;
inline constexpr uint32_t kTileNzAllocBytes = 4096u;

// EXACT fixture W1 scale shift threshold (LN-REV-MICRO16 v2 finding #1).
inline constexpr uint32_t kExactSmallKThreshold = 2048u;

// ---------------------------------------------------------------------------
// Error codes, alignment, saturating add, bit helpers.
// ---------------------------------------------------------------------------
inline constexpr uint32_t kOk = 0u;
inline constexpr uint32_t kErrInvalidDim = 1u;
inline constexpr uint32_t kErrNull = 2u;
inline constexpr uint32_t kErrMisaligned = 4u;
inline constexpr uint32_t kErrMaskTooSmall = 8u;

FPF_HD constexpr uint32_t ceil_div_u32(uint32_t n, uint32_t d) {
    return (n == 0u || d == 0u) ? 0u : 1u + (n - 1u) / d;
}

FPF_HD bool is_aligned(const void* p, size_t align) {
    return p != nullptr && align != 0u &&
           ((reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u);
}

FPF_HD constexpr uint32_t sat_add_u32(uint32_t a, uint32_t b) {
    if (a == 0xFFFFFFFFu || b == 0xFFFFFFFFu) return 0xFFFFFFFFu;
    const uint32_t s = a + b;
    return s < a ? 0xFFFFFFFFu : s;
}

FPF_HD uint32_t f32_to_bits(float x) { return __builtin_bit_cast(uint32_t, x); }
FPF_HD float bits_to_f32(uint32_t u) { return __builtin_bit_cast(float, u); }

FPF_HD bool is_nan_f32(float x) {
    const uint32_t b = f32_to_bits(x);
    return (b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0u;
}

FPF_HD bool is_finite_f32(float x) {
    return (f32_to_bits(x) & 0x7F800000u) != 0x7F800000u;
}

FPF_HD bool is_normal_f32(float x) {
    const uint32_t e = f32_to_bits(x) & 0x7F800000u;
    return e != 0u && e != 0x7F800000u;
}

FPF_HD bool is_normal_bf16_bits(uint32_t b) {
    const uint32_t e = (b >> 7u) & 0xFFu;
    return e != 0u && e != 0xFFu;
}

FPF_HD float bf16_bits_to_f32(uint32_t b16) {
    return bits_to_f32((b16 & 0xFFFFu) << 16u);
}

FPF_HD float fp_mul(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

FPF_HD float fp_add(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

FPF_HD float fp_sub(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
}

FPF_HD float fp_fma(float a, float b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fmaf_rn(a, b, c);
#else
    return fmaf(a, b, c);
#endif
}

FPF_HD float fp_div(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}

// Paired sc=0/1 output check (sc1 must decode 2x sc0): either both +0 (gfx1151
// WMMA BF16 input FTZ) or both normal and u1 == 2*u0 bit-exact.
FPF_HD bool sc01_y_pair_ok(uint32_t u0, uint32_t u1, bool& both_zero) {
    both_zero = (u0 == 0u && u1 == 0u);
    if (both_zero) return true;
    const float y0 = bits_to_f32(u0);
    const float y1 = bits_to_f32(u1);
    if (!is_normal_f32(y0) || !is_normal_f32(y1)) return false;
    return u1 == f32_to_bits(fp_mul(y0, 2.0f));
}

// A subnormal-input observation must be uniform across rows: all preserved
// (0) or all flushed to +0 (M); a partial mix is a fixture/hardware bug.
FPF_HD bool sub_ftz_rows_ok(uint32_t M, uint32_t ftz_rows) {
    return ftz_rows == 0u || ftz_rows == M;
}

// ---------------------------------------------------------------------------
// Tile mask layout helpers.
// ---------------------------------------------------------------------------
// Required bytes for the packed (m64_group, k32_block) byte view: one byte
// per (m64 group, K32 block of H columns).
FPF_HD constexpr uint32_t tile_nz_required_bytes(uint32_t M, uint32_t n_mid) {
    return ceil_div_u32(M, kCtaRows) * (n_mid / kMxfp4Block);
}

// 32-bit atomicOr writes whole words; callers allocate/launch word-rounded.
FPF_HD constexpr uint32_t tile_nz_word_bytes(uint32_t M, uint32_t n_mid) {
    return (tile_nz_required_bytes(M, n_mid) + 3u) & ~3u;
}

static_assert(tile_nz_required_bytes(kMaxM, kMaxNMid) == 944u,
              "max packed mask is 944 B (4 groups x 236 K32 blocks)");
static_assert(tile_nz_word_bytes(kMaxM, kMaxNMid) == 944u,
              "max packed mask word-rounded is 944 B");
static_assert(tile_nz_required_bytes(kMaxM, kMaxNMid) <= kTileNzAllocBytes,
              "tile_nz allocation must fit max packed mask");

// Stage 1 nibble position for one (m64_group, k16_tile) wave write.
FPF_HD constexpr uint32_t mask_word_index(uint32_t m64_group,
                                          uint32_t k16_tile,
                                          uint32_t k16_tiles) {
    return (m64_group * k16_tiles + k16_tile) >> 3u;
}
FPF_HD constexpr uint32_t mask_word_shift(uint32_t m64_group,
                                          uint32_t k16_tile,
                                          uint32_t k16_tiles) {
    return ((m64_group * k16_tiles + k16_tile) & 7u) * 4u;
}

// ---------------------------------------------------------------------------
// Explicit GPU + host peak memory budget (< 240 MiB, static_assert enforced).
// Worst case M=256, dense TP3 dims, --flush-mb 64, --reps 1000.
// Arm B final Y aliases the prefix of w_bf16 (unused by Arm B), so no
// separate y_b device buffer is allocated.
// ---------------------------------------------------------------------------
inline constexpr uint32_t kMaxFlushMb = 64u;
inline constexpr uint64_t kMiB = 1024ull * 1024ull;
inline constexpr uint64_t kMemoryCapBytes = 240ull * kMiB;
inline constexpr uint32_t kMaxCpuThreads = 16u;
inline constexpr uint64_t kCompareChunkBytes = 256ull * 1024ull;

inline constexpr uint64_t kGpuXBytes = uint64_t(kMaxM) * kMaxKIn * 2ull;
inline constexpr uint64_t kGpuW1NibBytes = uint64_t(kMaxNMid) * kMaxKIn / 2ull;
inline constexpr uint64_t kGpuW1ScaleBytes = uint64_t(kMaxNMid) * kMaxKIn / 32ull;
inline constexpr uint64_t kGpuW2NibBytes = uint64_t(kMaxNOut) * kMaxNMid / 2ull;
inline constexpr uint64_t kGpuW2ScaleBytes = uint64_t(kMaxNOut) * kMaxNMid / 32ull;
inline constexpr uint64_t kGpuWBf16Bytes = uint64_t(kMaxWElts) * 2ull;
inline constexpr uint64_t kGpuHBf16Bytes = uint64_t(kMaxM) * kMaxNMid * 2ull;
inline constexpr uint64_t kGpuYaBytes = uint64_t(kMaxM) * kMaxNMid * 4ull;
inline constexpr uint64_t kGpuTileNzBytes = uint64_t(kTileNzAllocBytes);
inline constexpr uint64_t kGpuFlushBytes = uint64_t(kMaxFlushMb) * kMiB;
inline constexpr uint64_t kGpuSinkBytes = 16ull;
inline constexpr uint64_t kGpuBoundBytes =
    kGpuXBytes + kGpuW1NibBytes + kGpuW1ScaleBytes + kGpuW2NibBytes +
    kGpuW2ScaleBytes + kGpuWBf16Bytes + kGpuHBf16Bytes + kGpuYaBytes +
    kGpuTileNzBytes + kGpuFlushBytes + kGpuSinkBytes;

inline constexpr uint64_t kHostXBytes = uint64_t(kMaxM) * kMaxKIn * 2ull;
inline constexpr uint64_t kHostWeightNibBytes =
    uint64_t(kMaxNMid) * kMaxKIn / 2ull > uint64_t(kMaxNOut) * kMaxNMid / 2ull
        ? uint64_t(kMaxNMid) * kMaxKIn / 2ull
        : uint64_t(kMaxNOut) * kMaxNMid / 2ull;
inline constexpr uint64_t kHostWeightScaleBytes =
    uint64_t(kMaxNMid) * kMaxKIn / 32ull > uint64_t(kMaxNOut) * kMaxNMid / 32ull
        ? uint64_t(kMaxNMid) * kMaxKIn / 32ull
        : uint64_t(kMaxNOut) * kMaxNMid / 32ull;
inline constexpr uint64_t kHostHRefBytes = uint64_t(kMaxM) * kMaxNMid * 2ull;
inline constexpr uint64_t kHostYRefBytes = uint64_t(kMaxM) * kMaxNOut * 4ull;
inline constexpr uint64_t kHostChunkBytes = 2ull * kCompareChunkBytes;
inline constexpr uint64_t kHostWrowBytes =
    uint64_t(kMaxCpuThreads) * kMaxNMid * 4ull;
inline constexpr uint64_t kHostSmallBytes = 128ull * 1024ull;
inline constexpr uint64_t kHostBoundBytes =
    kHostXBytes + kHostWeightNibBytes + kHostWeightScaleBytes + kHostHRefBytes +
    kHostYRefBytes + kHostChunkBytes + kHostWrowBytes + kHostSmallBytes;
inline constexpr uint64_t kTotalBoundBytes = kGpuBoundBytes + kHostBoundBytes;
static_assert(kGpuBoundBytes < kMemoryCapBytes,
              "GPU peak budget must stay < 240 MiB");
static_assert(kTotalBoundBytes < kMemoryCapBytes,
              "Explicit GPU + host peak budget must stay < 240 MiB");

// ---------------------------------------------------------------------------
// Native MXFP4 (E2M1 + UE8M0) decode, canonical W1 v3 semantics.
// ---------------------------------------------------------------------------
FPF_HD uint32_t e2m1_f32_bits(uint32_t nib) {
    const uint32_t m = nib & 7u;
    const uint32_t mag = (m < 2u) ? (m * 0x3F000000u) : ((252u + m) << 22u);
    const uint32_t sign = (m != 0u) ? ((nib & 8u) << 28u) : 0u;
    return mag | sign;
}

FPF_HD uint32_t e2m1_bf16_bits(uint32_t nib) {
    const uint32_t m = nib & 7u;
    const uint32_t mag = (m < 2u) ? (m ? 0x3F00u : 0u)
                                  : (0x3F80u + ((m - 2u) << 6u));
    const uint32_t sign = (m != 0u) ? ((nib & 8u) << 12u) : 0u;
    return mag | sign;
}

FPF_HD uint32_t e2m1_pair_bf16_bits(uint32_t byte) {
    const uint32_t lo = e2m1_bf16_bits(byte & 0xFu);
    const uint32_t hi = e2m1_bf16_bits(byte >> 4u);
    return lo | (hi << 16u);
}

FPF_HD constexpr bool scale_is_slow(uint32_t sc) {
    return sc <= 1u || sc >= 253u;
}

FPF_HD uint32_t weight_f32_bits(uint32_t nib, uint32_t sc) {
    const float e = bits_to_f32(e2m1_f32_bits(nib));
    const float w_norm = fp_mul(e, bits_to_f32(sc << 23u));
    const float w_zero = fp_mul(fp_mul(e, 0x1p-64f), 0x1p-63f);
    const uint32_t wb = (sc == 0u) ? f32_to_bits(w_zero) : f32_to_bits(w_norm);
    return (sc == 255u) ? 0x7FC00000u : wb;
}

FPF_HD uint32_t f32_bits_to_bf16_rne(uint32_t u) {
    const uint32_t mag = u & 0x7FFFFFFFu;
    const uint32_t rounded = (u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u;
    const uint32_t is_nan = (mag > 0x7F800000u) ? 0xFFFFFFFFu : 0u;
    return (0x7FC0u & is_nan) | (rounded & ~is_nan & 0xFFFFu);
}

FPF_HD uint32_t dequant_weight_bf16_slow(uint32_t nib, uint32_t sc) {
    return f32_bits_to_bf16_rne(weight_f32_bits(nib, sc));
}

FPF_HD uint32_t scale_pair_fast(uint32_t pair, uint32_t sc) {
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

FPF_HD uint32_t decode_byte_pair_bf16(uint32_t byte, uint32_t sc) {
    if (scale_is_slow(sc)) {
        const uint32_t lo = dequant_weight_bf16_slow(byte & 0xFu, sc);
        const uint32_t hi = dequant_weight_bf16_slow(byte >> 4u, sc);
        return lo | (hi << 16u);
    }
    return scale_pair_fast(e2m1_pair_bf16_bits(byte), sc);
}

// ---------------------------------------------------------------------------
// Deterministic strict-FP32 tanh / tanh-clamped squared ReLU.
// ---------------------------------------------------------------------------
FPF_HD float tanh_f32(float x) {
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

FPF_HD float clamp_tanh_f32(float y) {
    if (is_nan_f32(y)) return bits_to_f32(0x7FC00000u);
    const float x = fp_mul(y, 0.0625f);
    const float t = tanh_f32(x);
    return fp_mul(16.0f, t);
}

FPF_HD float relu2_f32(float y) {
    if (!(y > 0.0f)) return is_nan_f32(y) ? bits_to_f32(0x7FC00000u) : 0.0f;
    const float c = clamp_tanh_f32(y);
    const float r = (c > 0.0f) ? c : 0.0f;
    return fp_mul(r, r);
}

FPF_HD uint32_t relu2_to_bf16_bits(float y) {
    return f32_bits_to_bf16_rne(f32_to_bits(relu2_f32(y)));
}

// ---------------------------------------------------------------------------
// Launch validators.
// ---------------------------------------------------------------------------
FPF_HD uint32_t gemm_dim_error(uint32_t M, uint32_t N, uint32_t K) {
    if (M == 0u || M > 65535u) return kErrInvalidDim;
    if (N < kCtaCols || (N % kCtaCols) != 0u || N > 65535u * kCtaCols)
        return kErrInvalidDim;
    if (K < kMxfp4Block || (K % kMxfp4Block) != 0u) return kErrInvalidDim;
    if (uint64_t(N) * uint64_t(K) > (1ull << 31)) return kErrInvalidDim;
    return kOk;
}

FPF_HD uint32_t dequant_launch_error(const void* nibbles, const void* scales,
                                     const void* w_bf16, uint32_t N, uint32_t K) {
    const uint32_t dim = gemm_dim_error(1u, N, K);
    if (dim != kOk) return dim;
    if (nibbles == nullptr || scales == nullptr || w_bf16 == nullptr)
        return kErrNull;
    if (!is_aligned(nibbles, 16u) || !is_aligned(w_bf16, 16u))
        return kErrMisaligned;
    return kOk;
}

FPF_HD uint32_t gemm_launch_error(const void* x, const void* w_bf16,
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

FPF_HD uint32_t relu2_bf16_launch_error(const void* y_pre, const void* h_bf16,
                                        uint64_t count) {
    if (y_pre == nullptr || h_bf16 == nullptr) return kErrNull;
    if (!is_aligned(y_pre, 16u) || !is_aligned(h_bf16, 16u))
        return kErrMisaligned;
    if (count == 0u || (count % 8ull) != 0ull) return kErrInvalidDim;
    return kOk;
}

FPF_HD uint32_t w1_fused_launch_error(const void* x, const void* nibbles,
                                      const void* scales, const void* h_bf16,
                                      const void* tile_nz, uint32_t M,
                                      uint32_t N_mid, uint32_t K_in,
                                      uint32_t mask_bytes) {
    const uint32_t dim = gemm_dim_error(M, N_mid, K_in);
    if (dim != kOk) return dim;
    if (x == nullptr || nibbles == nullptr || scales == nullptr ||
        h_bf16 == nullptr || tile_nz == nullptr)
        return kErrNull;
    if (!is_aligned(x, 16u) || !is_aligned(nibbles, 16u) ||
        !is_aligned(h_bf16, 16u) || !is_aligned(tile_nz, 4u))
        return kErrMisaligned;
    // 32-bit atomicOr writes whole 4-byte words: require 4-byte rounded bytes.
    const uint32_t alloc_bytes = tile_nz_word_bytes(M, N_mid);
    if (mask_bytes < alloc_bytes) return kErrMaskTooSmall;
    return kOk;
}

FPF_HD uint32_t w2_skip_launch_error(const void* h_bf16, const void* nibbles,
                                     const void* scales, const void* tile_nz,
                                     const void* y, uint32_t M, uint32_t N_out,
                                     uint32_t N_mid, uint32_t mask_bytes) {
    const uint32_t dim = gemm_dim_error(M, N_out, N_mid);
    if (dim != kOk) return dim;
    if (h_bf16 == nullptr || nibbles == nullptr || scales == nullptr ||
        tile_nz == nullptr || y == nullptr)
        return kErrNull;
    if (!is_aligned(h_bf16, 16u) || !is_aligned(nibbles, 16u) ||
        !is_aligned(y, 16u) || !is_aligned(tile_nz, 4u))
        return kErrMisaligned;
    if (mask_bytes < tile_nz_required_bytes(M, N_mid)) return kErrMaskTooSmall;
    return kOk;
}

// ---------------------------------------------------------------------------
// Host-side reference helpers, mask oracle, CPU simulators, fixtures.
// ---------------------------------------------------------------------------
inline uint32_t diff_bits_u32(const void* a, const void* b, size_t count) {
    const uint32_t* pa = static_cast<const uint32_t*>(a);
    const uint32_t* pb = static_cast<const uint32_t*>(b);
    uint32_t d = 0u;
    for (size_t i = 0u; i < count; ++i)
        if (pa[i] != pb[i]) d = sat_add_u32(d, 1u);
    return d;
}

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

inline void ref_dequant_bf16(const uint8_t* nibbles, const uint8_t* scales,
                             uint32_t N, uint32_t K, uint16_t* w_bf16) {
    const uint32_t G = K / kMxfp4Block;
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t b = 0u; b < G; ++b) {
            const uint32_t sc = scales[size_t(n) * G + b];
            const uint8_t* src = nibbles + size_t(n) * (K / 2u) + size_t(b) * 16u;
            uint16_t* dst = w_bf16 + size_t(n) * K + size_t(b) * 32u;
            for (uint32_t q = 0u; q < 16u; ++q) {
                dst[2u * q] = static_cast<uint16_t>(
                    dequant_weight_bf16_slow(src[q] & 0xFu, sc));
                dst[2u * q + 1u] = static_cast<uint16_t>(
                    dequant_weight_bf16_slow(src[q] >> 4u, sc));
            }
        }
    }
}

inline float ref_gemm_element(const uint16_t* x, const uint16_t* w_bf16,
                              uint32_t m, uint32_t n, uint32_t K,
                              bool apply_relu2) {
    const uint16_t* xr = x + size_t(m) * K;
    const uint16_t* wr = w_bf16 + size_t(n) * K;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < K; ++k)
        acc = fp_fma(bf16_bits_to_f32(xr[k]), bf16_bits_to_f32(wr[k]), acc);
    return apply_relu2 ? relu2_f32(acc) : acc;
}

inline void ref_gemm_cpu(const uint16_t* x, const uint16_t* w_bf16, uint32_t M,
                         uint32_t N, uint32_t K, float* y, bool apply_relu2) {
    for (uint32_t m = 0u; m < M; ++m)
        for (uint32_t n = 0u; n < N; ++n)
            y[size_t(m) * N + n] =
                ref_gemm_element(x, w_bf16, m, n, K, apply_relu2);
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

// Host tile-mask oracle: one bit per (16-row M tile, 16-col H tile).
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

struct TileMaskStats {
    uint32_t valid_tiles;
    uint32_t zero_tiles;
    uint32_t mask_bytes_total;
    uint32_t zero_mask_bytes;
};

inline TileMaskStats ref_mask_stats(const uint16_t* h, uint32_t M,
                                    uint32_t n_mid) {
    TileMaskStats st{};
    const uint32_t m16_tiles = ceil_div_u32(M, 16u);
    const uint32_t k16_tiles = n_mid / 16u;
    st.valid_tiles = m16_tiles * k16_tiles;
    const uint32_t mask_bytes = tile_nz_required_bytes(M, n_mid);
    st.mask_bytes_total = mask_bytes;
    uint32_t* words = nullptr;
    // Small fixed-size scratch: max required bytes is 944.
    uint32_t scratch[kTileNzAllocBytes / 4u];
    words = scratch;
    ref_mask_from_h(h, M, n_mid, words, mask_bytes);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(words);
    for (uint32_t i = 0u; i < mask_bytes; ++i)
        if (bytes[i] == 0u) ++st.zero_mask_bytes;
    for (uint32_t m16 = 0u; m16 < m16_tiles; ++m16) {
        for (uint32_t k16 = 0u; k16 < k16_tiles; ++k16) {
            const uint32_t g = m16 >> 2u;
            const uint32_t mblk = m16 & 3u;
            const uint32_t byte_idx = g * (n_mid / 32u) + (k16 >> 1u);
            const uint32_t bit = (k16 & 1u) * 4u + mblk;
            if (((bytes[byte_idx] >> bit) & 1u) == 0u) ++st.zero_tiles;
        }
    }
    return st;
}

// Bit-exact CPU simulation of the Arm A bf16 WMMA GEMM (FP32 output, no relu2).
template <bool kMxfp4>
inline bool simulate_gemm_fp32_cpu(const uint16_t* x, const uint8_t* nibbles,
                                   const uint8_t* scales, const uint16_t* w_bf16,
                                   uint32_t M, uint32_t N, uint32_t K, float* y) {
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
            float acc[kWavesPerCta][kMBlocksPerWave][32][8];
            for (uint32_t w = 0u; w < kWavesPerCta; ++w)
                for (uint32_t mblk = 0u; mblk < kMBlocksPerWave; ++mblk)
                    for (int lane = 0; lane < 32; ++lane)
                        for (int j = 0; j < 8; ++j)
                            acc[w][mblk][lane][j] = 0.0f;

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
                    uint32_t sc_lane[32];
                    uint16_t nib_bytes[32][8];
                    bool any_slow = false;
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        const uint32_t half = lane >> 4u;
                        const uint32_t l16 = lane & 15u;
                        const uint32_t n = n_base + l16;
                        if constexpr (kMxfp4) {
                            const size_t noff = size_t(n) * (K / 2u) +
                                                size_t(b) * 16u + half * 8u;
                            for (uint32_t q = 0u; q < 8u; ++q)
                                nib_bytes[lane][q] = nibbles[noff + q];
                            sc_lane[lane] = scales[size_t(n) * G + b];
                            if (scale_is_slow(sc_lane[lane])) any_slow = true;
                        } else {
                            const uint16_t* wp = w_bf16 + size_t(n) * K +
                                                 size_t(b) * 32u + half * 16u;
                            for (uint32_t q = 0u; q < 16u; ++q)
                                b_local[lane][q] = wp[q];
                        }
                    }
                    if constexpr (kMxfp4) {
                        for (uint32_t lane = 0u; lane < 32u; ++lane) {
                            const uint32_t sc = sc_lane[lane];
                            for (uint32_t q = 0u; q < 8u; ++q) {
                                const uint32_t byte = nib_bytes[lane][q];
                                uint32_t pair;
                                if (any_slow) {
                                    const uint32_t lo = dequant_weight_bf16_slow(
                                        byte & 0xFu, sc);
                                    const uint32_t hi = dequant_weight_bf16_slow(
                                        byte >> 4u, sc);
                                    pair = lo | (hi << 16u);
                                } else {
                                    pair = scale_pair_fast(
                                        e2m1_pair_bf16_bits(byte), sc);
                                }
                                b_local[lane][2u * q] =
                                    static_cast<uint16_t>(pair & 0xFFFFu);
                                b_local[lane][2u * q + 1u] =
                                    static_cast<uint16_t>(pair >> 16u);
                            }
                        }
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
                        for (uint32_t mblk = 0u; mblk < kMBlocksPerWave; ++mblk) {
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
                            const uint32_t row = m_cta + 16u * mblk + 2u * j + half;
                            if (row >= M) continue;
                            y[size_t(row) * N + col] = acc[w][mblk][lane][j];
                        }
                    }
                }
            }
        }
    }
    return ok;
}

// Bit-exact CPU simulation of Arm B Stage 1: fused MXFP4 W1 WMMA + relu^2 ->
// BF16 + atomicOr tile mask (zeroed mask_words assumed, mask_bytes complete).
inline bool simulate_w1_fused_cpu(const uint16_t* x, const uint8_t* nibbles,
                                  const uint8_t* scales, uint32_t M, uint32_t N,
                                  uint32_t K, uint16_t* h_bf16,
                                  uint32_t* mask_words, uint32_t mask_bytes) {
    if (gemm_dim_error(M, N, K) != kOk) return false;
    if (mask_bytes < tile_nz_required_bytes(M, N)) return false;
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
            float acc[kWavesPerCta][kMBlocksPerWave][32][8];
            for (uint32_t w = 0u; w < kWavesPerCta; ++w)
                for (uint32_t mblk = 0u; mblk < kMBlocksPerWave; ++mblk)
                    for (int lane = 0; lane < 32; ++lane)
                        for (int j = 0; j < 8; ++j)
                            acc[w][mblk][lane][j] = 0.0f;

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
                    uint32_t sc_lane[32];
                    uint16_t nib_bytes[32][8];
                    bool any_slow = false;
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        const uint32_t half = lane >> 4u;
                        const uint32_t l16 = lane & 15u;
                        const uint32_t n = n_base + l16;
                        const size_t noff = size_t(n) * (K / 2u) +
                                            size_t(b) * 16u + half * 8u;
                        for (uint32_t q = 0u; q < 8u; ++q)
                            nib_bytes[lane][q] = nibbles[noff + q];
                        sc_lane[lane] = scales[size_t(n) * G + b];
                        if (scale_is_slow(sc_lane[lane])) any_slow = true;
                    }
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        const uint32_t sc = sc_lane[lane];
                        for (uint32_t q = 0u; q < 8u; ++q) {
                            const uint32_t byte = nib_bytes[lane][q];
                            uint32_t pair;
                            if (any_slow) {
                                const uint32_t lo =
                                    dequant_weight_bf16_slow(byte & 0xFu, sc);
                                const uint32_t hi =
                                    dequant_weight_bf16_slow(byte >> 4u, sc);
                                pair = lo | (hi << 16u);
                            } else {
                                pair = scale_pair_fast(
                                    e2m1_pair_bf16_bits(byte), sc);
                            }
                            b_local[lane][2u * q] =
                                static_cast<uint16_t>(pair & 0xFFFFu);
                            b_local[lane][2u * q + 1u] =
                                static_cast<uint16_t>(pair >> 16u);
                        }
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
                        for (uint32_t mblk = 0u; mblk < kMBlocksPerWave; ++mblk) {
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

            // Epilogue: relu2 -> BF16 + per-(mblk) tile-nonzero nibble.
            for (uint32_t w = 0u; w < kWavesPerCta; ++w) {
                const uint32_t n_base = n_cta + w * kTileCols;
                const uint32_t k16_tile = n_base / 16u;
                uint32_t tile_nibble = 0u;
                for (uint32_t mblk = 0u; mblk < kMBlocksPerWave; ++mblk) {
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
                        }
                    }
                    bool any_nz = false;
                    for (uint32_t r = 0u; r < 16u && !any_nz; ++r) {
                        const uint32_t row = m_cta + 16u * mblk + r;
                        if (row >= M) break;
                        for (uint32_t c = 0u; c < 16u; ++c)
                            if (h_bf16[size_t(row) * N + n_base + c] != 0u) {
                                any_nz = true;
                                break;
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

inline bool scales_all_finite_for_skip(const uint8_t* scales, size_t count) {
    for (size_t i = 0u; i < count; ++i)
        if (scales[i] >= 253u) return false;
    return true;
}

struct SimW2Stats {
    uint32_t executed_blocks;
    uint32_t skipped_zero_blocks;
    uint32_t forced_zero_blocks;
};

// Bit-exact CPU simulation of Arm B Stage 2 skip kernel. The kernel takes a
// w2_finite flag (= all W2 scales < 253): when true it skips every CTA block
// whose mask byte is 0; when false it executes every CTA block (standard
// ascending-K WMMA with true A tiles so 0*Inf/0*NaN NaN propagation matches
// Arm A). bug_ignore_guard=true forces finite_skip even when scales >= 253
// (negative control proving the NaN/Inf guard fixture is discriminative).
inline bool simulate_w2_skip_cpu(const uint16_t* h_bf16,
                                 const uint8_t* nibbles, const uint8_t* scales,
                                 uint32_t M, uint32_t N, uint32_t K,
                                 const uint32_t* mask_words, uint32_t mask_bytes,
                                 float* y_out, bool bug_ignore_guard,
                                 SimW2Stats* stats_out) {
    if (gemm_dim_error(M, N, K) != kOk) return false;
    if (mask_bytes < tile_nz_required_bytes(M, K)) return false;
    const uint32_t G = K / kMxfp4Block;
    const uint32_t m_ctas = ceil_div_u32(M, kCtaRows);
    const uint32_t n_ctas = N / kCtaCols;
    const uint8_t* mask_bytes_view = reinterpret_cast<const uint8_t*>(mask_words);
    const bool finite_scales =
        scales_all_finite_for_skip(scales, size_t(N) * G);
    const bool finite_skip = bug_ignore_guard ? true : finite_scales;
    bool ok = true;
    SimW2Stats st{};

    for (uint32_t bx = 0u; bx < m_ctas; ++bx) {
        for (uint32_t by = 0u; by < n_ctas; ++by) {
            const uint32_t m_cta = bx * kCtaRows;
            const uint32_t n_cta = by * kCtaCols;
            float acc[kWavesPerCta][kMBlocksPerWave][32][8];
            for (uint32_t w = 0u; w < kWavesPerCta; ++w)
                for (uint32_t mblk = 0u; mblk < kMBlocksPerWave; ++mblk)
                    for (int lane = 0; lane < 32; ++lane)
                        for (int j = 0; j < 8; ++j)
                            acc[w][mblk][lane][j] = 0.0f;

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
                    uint32_t sc_col[16];
                    bool any_slow = false;
                    for (uint32_t l16 = 0u; l16 < 16u; ++l16) {
                        const uint32_t sc =
                            scales[size_t(n_base + l16) * G + b];
                        sc_col[l16] = sc;
                        if (scale_is_slow(sc)) any_slow = true;
                    }
                    for (uint32_t kh = 0u; kh < kK16PerK32; ++kh) {
                        uint16_t bfrag[32][16];
                        for (uint32_t lane = 0u; lane < 32u; ++lane) {
                            const uint32_t l16 = lane & 15u;
                            const uint32_t n = n_base + l16;
                            const uint32_t sc = sc_col[l16];
                            const uint8_t* nibrow = nibbles +
                                                    size_t(n) * (K / 2u) +
                                                    size_t(b) * 16u;
                            for (uint32_t q = 0u; q < 16u; ++q) {
                                const uint32_t ql = kh * 16u + q;
                                const uint32_t byte = nibrow[ql >> 1u];
                                const uint32_t nib =
                                    (ql & 1u) ? (byte >> 4u) : (byte & 0xFu);
                                uint32_t wb;
                                if (any_slow) {
                                    wb = dequant_weight_bf16_slow(nib, sc);
                                } else {
                                    const uint32_t pair = scale_pair_fast(
                                        e2m1_pair_bf16_bits(byte), sc);
                                    wb = (ql & 1u) ? (pair >> 16u)
                                                   : (pair & 0xFFFFu);
                                }
                                bfrag[lane][q] = static_cast<uint16_t>(wb);
                            }
                        }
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
                            if (row >= M) continue;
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

// EXACT fixture: nonnegative exact-arithmetic values.
inline void fill_exact_x(uint16_t* x, uint32_t M, uint32_t K, uint64_t seed) {
    static const uint16_t xvals[5] = {0x0000u, 0x3E80u, 0x3F00u, 0x3F40u,
                                      0x3F80u};
    uint64_t s = seed;
    const size_t mk = size_t(M) * K;
    for (size_t i = 0u; i < mk; ++i)
        x[i] = xvals[splitmix64(s) % 5u];
}

inline void fill_exact_w1(uint8_t* nib, uint8_t* sc, uint32_t N, uint32_t K,
                          uint64_t seed) {
    static const uint8_t svals_lo[6] = {119u, 120u, 121u, 122u, 123u, 124u};
    static const uint8_t svals_hi[6] = {117u, 118u, 119u, 120u, 121u, 122u};
    const uint8_t* svals = (K > kExactSmallKThreshold) ? svals_hi : svals_lo;
    uint64_t s = seed;
    const size_t nib_count = size_t(N) * (K / 2u);
    for (size_t i = 0u; i < nib_count; ++i) {
        const uint64_t hv = splitmix64(s);
        const uint32_t lo = static_cast<uint32_t>(hv % 8u);
        const uint32_t hi = static_cast<uint32_t>((hv >> 8u) % 8u);
        nib[i] = static_cast<uint8_t>(lo | (hi << 4u));
    }
    const size_t sc_count = size_t(N) * (K / 32u);
    for (size_t i = 0u; i < sc_count; ++i)
        sc[i] = svals[splitmix64(s) % 6u];
}

// W2 EXACT fixture: H_bf16 is integer in [128, 256] (from W1 EXACT), W2
// weights are half-integer multiples of {0, .5, 1, 1.5, 2, 4} (scale 127).
// Products are half-integers; worst-case sum 7552*256*4 = 7.73e6 (< 2^24/2),
// so every product and partial sum is exactly representable in FP32.
inline void fill_exact_w2(uint8_t* nib, uint8_t* sc, uint32_t N, uint32_t K,
                          uint64_t seed) {
    static const uint8_t nvals[6] = {0u, 1u, 2u, 3u, 4u, 6u};
    uint64_t s = seed;
    const size_t nib_count = size_t(N) * (K / 2u);
    for (size_t i = 0u; i < nib_count; ++i) {
        const uint64_t hv = splitmix64(s);
        const uint32_t lo = nvals[hv % 6u];
        const uint32_t hi = nvals[(hv >> 8u) % 6u];
        nib[i] = static_cast<uint8_t>(lo | (hi << 4u));
    }
    const size_t sc_count = size_t(N) * (K / 32u);
    for (size_t i = 0u; i < sc_count; ++i) sc[i] = 127u;
}

// SPECIAL X: all positive, exponent 188/189 (~2^61..2^63) so isolated
// subnormal W1 weights (sc=0/1) produce visible normal BF16 H values after
// relu^2 (dot ~5e-18 -> relu^2 ~2e-35).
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

// SPECIAL W1 (H parity phase, includes sc=255 -> NaN H in forced rows):
// random signed nibbles/scales; forced rows at b=0:
//   n=0 sc=0 nib 0x11 -> slow 0x0020 subnormal (HW-FTZ observation row)
//   n=1 sc=1 nib 0x11 -> slow 0x0040 subnormal (HW-FTZ observation row)
//   n=2..4 scales 253/254/255 nib 0x77 -> Inf/NaN (n=4 canonical NaN H)
//   n=5 sc=0 nib 0x77 -> slow 0x0140 NORMAL (6 * 2^-127 = 3 * 2^-126)
//   n=6 sc=1 nib 0x77 -> slow 0x01C0 NORMAL (6 * 2^-126)
//   n=7 sc=0 nib 0x99 -> slow 0x8020 negative -> relu^2 +0.0; buggy fast
//        wraps to +Inf (0x7F80) -> relu^2 0x4380 (exposes fast-only decode)
// Rows 0,1,5,6,7 isolated (b>=1 nibbles 0, scale 120). Row 8 first 4 bytes
// test canonical-zero nibbles {0x88,0x80,0x08,0x00}.
inline void fill_special_w1_h(uint8_t* nib, uint8_t* sc, uint32_t N, uint32_t K,
                              uint64_t seed) {
    uint64_t s = seed;
    const uint32_t G = K / 32u;
    const size_t nib_count = size_t(N) * (K / 2u);
    for (size_t i = 0u; i < nib_count; ++i)
        nib[i] = static_cast<uint8_t>(splitmix64(s) & 0xFFu);
    const size_t sc_count = size_t(N) * G;
    for (size_t i = 0u; i < sc_count; ++i)
        sc[i] = static_cast<uint8_t>(splitmix64(s) & 0xFFu);
    static const uint8_t forced[8] = {0u, 1u, 253u, 254u, 255u,
                                      0u, 1u, 0u};
    for (uint32_t n = 0u; n < 8u && n < N; ++n) {
        uint8_t* nb = nib + size_t(n) * (K / 2u);
        const uint8_t fb = (n < 2u) ? 0x11u : ((n == 7u) ? 0x99u : 0x77u);
        for (uint32_t q = 0u; q < 16u; ++q) nb[q] = fb;
        sc[size_t(n) * G] = forced[n];
        if (n < 2u || n >= 5u) {
            for (uint32_t b = 1u; b < G; ++b) {
                uint8_t* nbb = nb + size_t(b) * 16u;
                for (uint32_t q = 0u; q < 16u; ++q) nbb[q] = 0x00u;
                sc[size_t(n) * G + b] = 120u;
            }
        }
    }
    if (N > 8u && K >= 32u) {
        uint8_t* nb = nib + size_t(8u) * (K / 2u);
        static const uint8_t pat[4] = {0x88u, 0x80u, 0x08u, 0x00u};
        for (uint32_t q = 0u; q < 4u; ++q) nb[q] = pat[q];
    }
}

// SPECIAL W1 (W2 guard phase, finite H: no scale >= 253 anywhere):
// random signed nibbles, scales 0..170 (bounded so X~2^62 * weight never
// overflows FP32); forced rows 0..2 isolated at b=0: row0 scale 0 (0x11),
// row1 scale 1 (0x11) subnormal H, row2 scale 140 (0x77) positive finite dot
// -> H = 256 guaranteeing block0 has a 256 value; last 32 rows all negative
// nibbles 0xFF scale 120 with positive X -> H exactly +0.0.
inline void fill_special_w1_clean(uint8_t* nib, uint8_t* sc, uint32_t N,
                                  uint32_t K, uint64_t seed) {
    uint64_t s = seed;
    const uint32_t G = K / 32u;
    const size_t nib_count = size_t(N) * (K / 2u);
    for (size_t i = 0u; i < nib_count; ++i)
        nib[i] = static_cast<uint8_t>(splitmix64(s) & 0xFFu);
    const size_t sc_count = size_t(N) * G;
    for (size_t i = 0u; i < sc_count; ++i)
        sc[i] = static_cast<uint8_t>(splitmix64(s) % 171u);
    static const uint8_t forced[3] = {0u, 1u, 140u};
    for (uint32_t n = 0u; n < 3u && n < N; ++n) {
        uint8_t* nb = nib + size_t(n) * (K / 2u);
        const uint8_t fb = (n < 2u) ? 0x11u : 0x77u;
        for (uint32_t q = 0u; q < 16u; ++q) nb[q] = fb;
        sc[size_t(n) * G] = forced[n];
        for (uint32_t b = 1u; b < G; ++b) {
            uint8_t* nbb = nb + size_t(b) * 16u;
            for (uint32_t q = 0u; q < 16u; ++q) nbb[q] = 0x00u;
            sc[size_t(n) * G + b] = 120u;
        }
    }
    if (N > 5u && K >= 32u) {
        uint8_t* nb = nib + size_t(5u) * (K / 2u);
        static const uint8_t pat[4] = {0x88u, 0x80u, 0x08u, 0x00u};
        for (uint32_t q = 0u; q < 4u; ++q) nb[q] = pat[q];
    }
    if (N >= 32u) {
        for (uint32_t n = N - 32u; n < N; ++n) {
            uint8_t* nb = nib + size_t(n) * (K / 2u);
            const size_t row_bytes = size_t(K / 2u);
            for (size_t q = 0u; q < row_bytes; ++q) nb[q] = 0xFFu;
            for (uint32_t b = 0u; b < G; ++b)
                sc[size_t(n) * G + b] = 120u;
        }
    }
}

// SPECIAL W2 (NaN/Inf guard phase): finite random scales 110..140 elsewhere;
// forced rows at b=0:
//   n=0,1 scales 0/1 nib 0x77 -> slow 0x0140/0x01C0 NORMAL (exact 2x ratio)
//   n=2..4 scales 253/254/255 nib 0x77 -> Inf/NaN
//   n=5,6 canonical +0 nibbles 0x88/0x80/0x08/0x00, scales 0/1
//   n=7,8 scales 0/1 nib 0x11 -> slow 0x0020/0x0040 subnormal (HW-FTZ obs)
// Rows 0,1,7,8 isolated (b>=1 nibbles 0, scale 120).
// guard rows 16..31 b_last sc=255 (NaN),
// rows 32..47 b_last sc=254 (Inf via 0x77), rows 48..63 b_last sc=253 (Inf);
// rows 0..15 b_last scales 120 so the zero-mask block is legitimately skipped.
inline void fill_special_w2_guard(uint8_t* nib, uint8_t* sc, uint32_t N,
                                  uint32_t K, uint64_t seed) {
    uint64_t s = seed;
    const uint32_t G = K / 32u;
    const uint32_t b_last = G - 1u;
    const size_t nib_count = size_t(N) * (K / 2u);
    for (size_t i = 0u; i < nib_count; ++i)
        nib[i] = static_cast<uint8_t>(splitmix64(s) & 0xFFu);
    const size_t sc_count = size_t(N) * G;
    for (size_t i = 0u; i < sc_count; ++i)
        sc[i] = static_cast<uint8_t>(110u + (splitmix64(s) % 31u));
    static const uint8_t forced[5] = {0u, 1u, 253u, 254u, 255u};
    for (uint32_t n = 0u; n < 5u && n < N; ++n) {
        uint8_t* nb = nib + size_t(n) * (K / 2u);
        for (uint32_t q = 0u; q < 16u; ++q) nb[q] = 0x77u;
        sc[size_t(n) * G] = forced[n];
        if (n < 2u) {
            for (uint32_t b = 1u; b < G; ++b) {
                uint8_t* nbb = nb + size_t(b) * 16u;
                for (uint32_t q = 0u; q < 16u; ++q) nbb[q] = 0x00u;
                sc[size_t(n) * G + b] = 120u;
            }
        }
    }
    if (N > 8u && K >= 32u) {
        uint8_t* nb5 = nib + size_t(5u) * (K / 2u);
        static const uint8_t pat[4] = {0x88u, 0x80u, 0x08u, 0x00u};
        for (uint32_t q = 0u; q < 4u; ++q) nb5[q] = pat[q];
        sc[size_t(5u) * G] = 0u;
        sc[size_t(6u) * G] = 1u;
        for (uint32_t r = 0u; r < 2u; ++r) {
            const uint32_t n = 7u + r;
            uint8_t* nb = nib + size_t(n) * (K / 2u);
            for (uint32_t q = 0u; q < 16u; ++q) nb[q] = 0x11u;
            sc[size_t(n) * G] = r;
            for (uint32_t b = 1u; b < G; ++b) {
                uint8_t* nbb = nb + size_t(b) * 16u;
                for (uint32_t q = 0u; q < 16u; ++q) nbb[q] = 0x00u;
                sc[size_t(n) * G + b] = 120u;
            }
        }
    }
    // Last K32 block: rows 0..15 safe normal scales; guard rows 16..63.
    if (N >= 64u) {
        for (uint32_t n = 0u; n < 16u; ++n)
            sc[size_t(n) * G + b_last] = 120u;
        static const uint8_t guard_sc[3] = {255u, 254u, 253u};
        for (uint32_t grp = 0u; grp < 3u; ++grp) {
            for (uint32_t n = 16u + grp * 16u; n < 32u + grp * 16u; ++n) {
                uint8_t* nb = nib + size_t(n) * (K / 2u) +
                              size_t(b_last) * 16u;
                for (uint32_t q = 0u; q < 16u; ++q) nb[q] = 0x77u;
                sc[size_t(n) * G + b_last] = guard_sc[grp];
            }
        }
    }
}

// Timing sparsity modes.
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

// Deterministic scrambled block-correlated dead pattern (exact density per 8
// blocks; remainder of G_N not divisible by 8 shifts realized fraction
// slightly and is reported by the bench).
inline bool timing_k32_dead(SparsityMode m, uint32_t b) {
    if (m == SparsityMode::Struct50) return ((b * 5u + 3u) & 7u) < 4u;
    if (m == SparsityMode::Struct75) return ((b * 5u + 3u) & 7u) < 6u;
    return false;
}

inline bool timing_k16_dead(SparsityMode m, uint32_t t) {
    if (m == SparsityMode::Struct75K16) return ((t * 5u + 3u) & 7u) < 6u;
    return false;
}

// Sign-bias threshold for uniform sparsity. With X iid in {0.5, 1.0}
// (mu=0.75, E[x^2]=0.625) and W nibble magnitude uniform on {1..7}
// (E|e|=18/7, E[e^2]=68.5/7), P(dot <= 0) = Phi(C(K)*(2q-1)) with
// C(K) = sqrt(K)*mu*E|e|/sqrt(E[x^2]*E[e^2]). Solved for q at s=0.85/0.90/0.95.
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

// Timing X: iid positive {0.5, 1.0}.
inline void fill_timing_x(uint16_t* x, uint32_t M, uint32_t K, uint64_t seed) {
    uint64_t s = seed;
    const size_t mk = size_t(M) * K;
    for (size_t i = 0u; i < mk; ++i)
        x[i] = (splitmix64(s) & 1ull) ? 0x3F80u : 0x3F00u;
}

inline void fill_timing_w1(uint8_t* nib, uint8_t* sc, uint32_t N_mid,
                           uint32_t K_in, SparsityMode mode, uint64_t seed) {
    uint64_t s = seed;
    const uint32_t G = K_in / 32u;
    const bool unif = mode_is_uniform(mode);
    const uint32_t neg_thresh =
        unif ? uniform_neg_threshold_u32(mode, K_in) : 0u;
    uint8_t row_sc = 120u;
    if (unif) {
        row_sc = (K_in <= kExactSmallKThreshold) ? 125u : 124u;
    } else {
        row_sc = (K_in <= kExactSmallKThreshold) ? 122u : 120u;
    }
    for (uint32_t n = 0u; n < N_mid; ++n) {
        const uint32_t b_of_n = n / 32u;
        const uint32_t t_of_n = n / 16u;
        const bool dead = (mode == SparsityMode::Struct50 ||
                           mode == SparsityMode::Struct75)
                              ? timing_k32_dead(mode, b_of_n)
                              : (mode == SparsityMode::Struct75K16
                                     ? timing_k16_dead(mode, t_of_n)
                                     : false);
        uint8_t* nrow = nib + size_t(n) * (K_in / 2u);
        for (size_t q = 0u; q < size_t(K_in / 2u); ++q) {
            const uint64_t h1 = splitmix64(s);
            const uint64_t h2 = splitmix64(s);
            const uint32_t mag1 = 1u + static_cast<uint32_t>(h1 % 7u);
            const uint32_t mag2 = 1u + static_cast<uint32_t>(h2 % 7u);
            bool neg1;
            bool neg2;
            if (unif) {
                neg1 = static_cast<uint32_t>(h1 >> 32u) < neg_thresh;
                neg2 = static_cast<uint32_t>(h2 >> 32u) < neg_thresh;
            } else {
                neg1 = dead;
                neg2 = dead;
            }
            nrow[q] = static_cast<uint8_t>(
                (mag1 | (neg1 ? 8u : 0u)) | ((mag2 | (neg2 ? 8u : 0u)) << 4u));
        }
        uint8_t* srow = sc + size_t(n) * G;
        for (uint32_t b = 0u; b < G; ++b) srow[b] = row_sc;
    }
}

inline void fill_timing_w2(uint8_t* nib, uint8_t* sc, uint32_t N_out,
                           uint32_t K2, uint64_t seed) {
    uint64_t s = seed;
    const uint32_t G = K2 / 32u;
    const size_t nib_count = size_t(N_out) * (K2 / 2u);
    for (size_t i = 0u; i < nib_count; ++i) {
        const uint64_t h1 = splitmix64(s);
        const uint64_t h2 = splitmix64(s);
        const uint32_t mag1 = 1u + static_cast<uint32_t>(h1 % 7u);
        const uint32_t mag2 = 1u + static_cast<uint32_t>(h2 % 7u);
        const bool neg1 = ((h1 >> 32u) & 1u) != 0u;
        const bool neg2 = ((h2 >> 32u) & 1u) != 0u;
        nib[i] = static_cast<uint8_t>((mag1 | (neg1 ? 8u : 0u)) |
                                      ((mag2 | (neg2 ? 8u : 0u)) << 4u));
    }
    const size_t sc_count = size_t(N_out) * G;
    for (size_t i = 0u; i < sc_count; ++i)
        sc[i] = static_cast<uint8_t>(114u + (splitmix64(s) % 5u));
}

}  // namespace flashprefill
