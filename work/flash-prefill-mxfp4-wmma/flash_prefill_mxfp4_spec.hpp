#pragma once
// LD-DEC20 Track 3: fused MXFP4 prefill WMMA + relu^2 specification for
// gfx1151 (RDNA 3.5, wave32).
//
// Contract
// --------
//   Y[M, N] = relu2(X[M, K] @ W[N, K]^T)
//   X        : BF16 bits, row-major [M, K], 16-byte aligned.
//   W        : native MXFP4, lossless layout (zero re-quantization):
//                nibbles[N][K/2]: byte q holds K index 2q in bits 0..3 and
//                  K index 2q+1 in bits 4..7 (low nibble first).
//                scales[N][K/32]: one UE8M0 byte per row and 32-K block.
//              K % 32 == 0, N % 64 == 0, M >= 1.
//   Y        : FP32, row-major [M, N], 16-byte aligned.
//   relu2(y) = (r > 0 ? r : +0)^2, r = 16 * tanh(y / 16), deterministic strict
//              FP32 shared by host and device (no libm tanh call, no FP64,
//              NaN -> canonical qNaN 0x7FC00000, output never -0.0f).
//
// Dequant-to-BF16 contract (Arm A dequant and Arm B slow path):
//   Each E2M1 nibble {0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6} is exact in
//   BF16; nibble 0x0 and nibble 0x8 both canonicalize to +0.0. The UE8M0
//   scale is 2^(sc-127) for sc in 0..254 and canonical qNaN for sc == 255
//   (scale 0 uses the FTZ-safe two-step 2^-64 * 2^-63 multiply from the W1 v3
//   contract). The exact FP32 weight is converted to BF16 with round-to-
//   nearest-even (finite overflow -> Inf, any NaN -> 0x7FC0).
//
// Fast path (sc in 2..252, exact exponent add on packed BF16):
//   For sc in 2..252 every scaled weight is a normal BF16 (exponent
//   126..129 + (sc-127) in 1..254), so multiplying by 2^(sc-127) is the
//   integer add ((sc - 127) << 7) on the 16-bit BF16 pattern of each nonzero
//   weight; zero weights stay zero. The 1 KiB LDS table stores all 256 packed
//   nibble bytes as two exact unscaled BF16 values. Scales {0, 1, 253, 254,
//   255} use the exact slow path because sc=0/1 reach BF16 subnormals or
//   underflow and sc=253..255 reach Inf/NaN. The host test proves all
//   256 bytes x 256 scales bit-exact against the canonical slow decode.
//
// WMMA tile contract (gfx1151 wave32, v_wmma_f32_16x16x16_bf16):
//   A wave computes 64 M rows x 16 N columns: 4 M-blocks of 16 rows, each
//   accumulating K in ascending order over 16-element steps in accumulate[m]
//   (8 FP32 = 32 accumulator VGPRs). Wave lane layout:
//     lane = half*16 + l16, half in {0,1}, l16 in 0..15.
//     A/B fragments are replicated across half 0 and half 1.
//     Lane l16 holds A row l16 (16 BF16 along K) and B row (N col) l16.
//     Accumulator element j of lane (half, l16) is output row 2*j + half,
//     output column l16 within the 16x16 tile.
//   Weights are loaded half-split across the two halves for each K32 block:
//     half 0 loads/decodes K 0..15 of its N row, half 1 loads/decodes K 16..31;
//     one v_permlanex16 exchange plus a half predicate select produces the K16
//     fragments for both WMMA steps with zero duplicated weight traffic.
//   A CTA is 4 waves = 128 threads covering 64 M rows x 64 N columns. The
//   activation tile (64 rows x 32 BF16 = 4096 B, double buffered) is staged in
//   LDS once per K32 block by all 128 threads (2 strips of 8 BF16 each) and
//   shared by all 4 waves. LDS per CTA: 2 * 4096 + 1024 = 9216 B.
//   Arm A (unfused) and Arm B (fused) execute the identical wave mapping,
//   fragment exchange and ascending-K WMMA sequence, so every accumulator
//   sees bit-identical BF16 operands in the same order and therefore produces
//   bit-identical FP32 bits. Arm A applies relu2 in a separate pass; Arm B
//   applies the same relu2 in registers before the single FP32 store.
//
// CPU WMMA model: wmma_wave_step_ref sums each 16-K step with strict
// sequential FP32 FMA (fp_fma) in ascending k. gfx1151 hardware WMMA uses an
// internal non-IEEE accumulation adder, so the CPU model is bit-exact with
// silicon only when every product and partial sum is exactly representable
// and all addends are nonnegative (the bench's EXACT parity fixture). On
// arbitrary signed/special data the hardware gate is Arm A vs Arm B, which
// share the same hardware instructions and operands bit for bit.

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
// Geometry, tiling, LDS budget.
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

// Target Mistral 5 Flash geometries (LD-DEC20).
inline constexpr uint32_t kRoutedN = 7168u;
inline constexpr uint32_t kRoutedK = 1536u;
inline constexpr uint32_t kDenseN = 7552u;
inline constexpr uint32_t kDenseK = 5632u;

// ---------------------------------------------------------------------------
// Explicit GPU + host peak memory budget (< 240 MiB, static_assert enforced).
// Worst case is M=256, N=7552, K=5632, --flush-mb 64, --reps 1000.
// ---------------------------------------------------------------------------
inline constexpr uint32_t kMaxM = 256u;
inline constexpr uint32_t kMaxN = kDenseN;
inline constexpr uint32_t kMaxK = kDenseK;
inline constexpr uint32_t kMaxFlushMb = 64u;
inline constexpr uint64_t kMiB = 1024ull * 1024ull;
inline constexpr uint64_t kMemoryCapBytes = 240ull * kMiB;

inline constexpr uint64_t kGpuXBytes = uint64_t(kMaxM) * kMaxK * 2ull;
inline constexpr uint64_t kGpuNibbleBytes = uint64_t(kMaxN) * kMaxK / 2ull;
inline constexpr uint64_t kGpuScaleBytes = uint64_t(kMaxN) * kMaxK / 32ull;
inline constexpr uint64_t kGpuWBf16Bytes = uint64_t(kMaxN) * kMaxK * 2ull;
inline constexpr uint64_t kGpuYBytes = uint64_t(kMaxM) * kMaxN * 4ull;
inline constexpr uint64_t kGpuFlushBytes = uint64_t(kMaxFlushMb) * kMiB;
inline constexpr uint64_t kGpuSmallBytes = 4096ull;
inline constexpr uint64_t kGpuBoundBytes = kGpuXBytes + kGpuNibbleBytes +
                                           kGpuScaleBytes + kGpuWBf16Bytes +
                                           2ull * kGpuYBytes + kGpuFlushBytes +
                                           kGpuSmallBytes;
inline constexpr uint64_t kHostXfBytes = uint64_t(kMaxM) * kMaxK * 4ull;
inline constexpr uint64_t kHostWrowBytes = 16ull * kMaxK * 4ull;
inline constexpr uint64_t kHostSmallBytes = 64ull * 1024ull;
inline constexpr uint64_t kHostBoundBytes = kGpuXBytes + kGpuNibbleBytes +
                                            kGpuScaleBytes + 2ull * kGpuYBytes +
                                            kHostXfBytes + kHostWrowBytes +
                                            kHostSmallBytes;
inline constexpr uint64_t kTotalBoundBytes = kGpuBoundBytes + kHostBoundBytes;
static_assert(kGpuBoundBytes < kMemoryCapBytes,
              "GPU peak budget must stay < 240 MiB");
static_assert(kTotalBoundBytes < kMemoryCapBytes,
              "Explicit GPU + host peak budget must stay < 240 MiB");

// ---------------------------------------------------------------------------
// Error codes, alignment, saturating add, bit helpers.
// ---------------------------------------------------------------------------
inline constexpr uint32_t kOk = 0u;
inline constexpr uint32_t kErrInvalidDim = 1u;
inline constexpr uint32_t kErrNull = 2u;
inline constexpr uint32_t kErrMisaligned = 4u;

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

// One packed nibble byte -> two exact unscaled BF16 values (lo nibble low 16).
FPF_HD uint32_t e2m1_pair_bf16_bits(uint32_t byte) {
    const uint32_t lo = e2m1_bf16_bits(byte & 0xFu);
    const uint32_t hi = e2m1_bf16_bits(byte >> 4u);
    return lo | (hi << 16u);
}

// Fast exponent-add path is exact only for sc in [2, 252].
FPF_HD constexpr bool scale_is_slow(uint32_t sc) {
    return sc <= 1u || sc >= 253u;
}

// Canonical exact FP32 bits of weight(nib, sc). Branchless: sc == 255 is
// canonical qNaN; sc == 0 uses the FTZ-safe two-step 2^-64 * 2^-63 product;
// sc in 1..254 multiplies by the exact power-of-two 2^(sc-127).
FPF_HD uint32_t weight_f32_bits(uint32_t nib, uint32_t sc) {
    const float e = bits_to_f32(e2m1_f32_bits(nib));
    const float w_norm = fp_mul(e, bits_to_f32(sc << 23u));
    const float w_zero = fp_mul(fp_mul(e, 0x1p-64f), 0x1p-63f);
    const uint32_t wb = (sc == 0u) ? f32_to_bits(w_zero) : f32_to_bits(w_norm);
    return (sc == 255u) ? 0x7FC00000u : wb;
}

// Canonical FP32 -> BF16 round-to-nearest-even (NaN -> 0x7FC0), branchless.
FPF_HD uint32_t f32_bits_to_bf16_rne(uint32_t u) {
    const uint32_t mag = u & 0x7FFFFFFFu;
    const uint32_t rounded = (u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u;
    const uint32_t is_nan = (mag > 0x7F800000u) ? 0xFFFFFFFFu : 0u;
    return (0x7FC0u & is_nan) | (rounded & ~is_nan & 0xFFFFu);
}

// Exact slow-path BF16 weight for every nibble and scale.
FPF_HD uint32_t dequant_weight_bf16_slow(uint32_t nib, uint32_t sc) {
    return f32_bits_to_bf16_rne(weight_f32_bits(nib, sc));
}

// Fast-path packed-pair scale for sc in [2, 252].
// Per 16-bit half: keep zero halves zero, otherwise add ((sc-127) << 7).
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

// Host/reference pair decode selecting the exact slow path for special scales.
FPF_HD uint32_t decode_byte_pair_bf16(uint32_t byte, uint32_t sc) {
    if (scale_is_slow(sc)) {
        const uint32_t lo = dequant_weight_bf16_slow(byte & 0xFu, sc);
        const uint32_t hi = dequant_weight_bf16_slow(byte >> 4u, sc);
        return lo | (hi << 16u);
    }
    return scale_pair_fast(e2m1_pair_bf16_bits(byte), sc);
}

// ---------------------------------------------------------------------------
// Deterministic strict-FP32 tanh / tanh-clamped squared ReLU (W1 v3 contract).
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

// Exact tanh-clamped squared ReLU. y <= 0 is +0.0f; NaN -> 0x7FC00000.
FPF_HD float relu2_f32(float y) {
    if (!(y > 0.0f)) return is_nan_f32(y) ? bits_to_f32(0x7FC00000u) : 0.0f;
    const float c = clamp_tanh_f32(y);
    const float r = (c > 0.0f) ? c : 0.0f;
    return fp_mul(r, r);
}

// ---------------------------------------------------------------------------
// Launch validators (host and kernel entry checks share these).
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
    if (nibbles == nullptr || scales == nullptr || w_bf16 == nullptr) return kErrNull;
    if (!is_aligned(nibbles, 16u) || !is_aligned(w_bf16, 16u)) return kErrMisaligned;
    return kOk;
}

FPF_HD uint32_t gemm_launch_error(const void* x, const void* w_bf16, const void* y,
                                  uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t dim = gemm_dim_error(M, N, K);
    if (dim != kOk) return dim;
    if (x == nullptr || w_bf16 == nullptr || y == nullptr) return kErrNull;
    if (!is_aligned(x, 16u) || !is_aligned(w_bf16, 16u) || !is_aligned(y, 16u))
        return kErrMisaligned;
    return kOk;
}

FPF_HD uint32_t fused_launch_error(const void* x, const void* nibbles,
                                   const void* scales, const void* y, uint32_t M,
                                   uint32_t N, uint32_t K) {
    const uint32_t dim = gemm_dim_error(M, N, K);
    if (dim != kOk) return dim;
    if (x == nullptr || nibbles == nullptr || scales == nullptr || y == nullptr)
        return kErrNull;
    if (!is_aligned(x, 16u) || !is_aligned(nibbles, 16u) || !is_aligned(y, 16u))
        return kErrMisaligned;
    return kOk;
}

FPF_HD uint32_t relu2_launch_error(const void* y_pre, const void* y, uint64_t count) {
    if (y_pre == nullptr || y == nullptr) return kErrNull;
    if (!is_aligned(y_pre, 16u) || !is_aligned(y, 16u)) return kErrMisaligned;
    if (count == 0u || (count % 4ull) != 0ull) return kErrInvalidDim;
    return kOk;
}

// Host-side reference helpers and bit-exact CPU model (plain host inline
// functions; never called from device kernels).
// Saturating bitwise diff count over count 32-bit words (0xFFFFFFFF sentinel).
inline uint32_t diff_bits_u32(const void* a, const void* b, size_t count) {
    const uint32_t* pa = static_cast<const uint32_t*>(a);
    const uint32_t* pb = static_cast<const uint32_t*>(b);
    uint32_t d = 0u;
    for (size_t i = 0u; i < count; ++i)
        if (pa[i] != pb[i]) d = sat_add_u32(d, 1u);
    return d;
}

// Canonical dequant (slow path for every weight) into row-major BF16 [N, K].
inline void ref_dequant_bf16(const uint8_t* nibbles, const uint8_t* scales,
                             uint32_t N, uint32_t K, uint16_t* w_bf16) {
    const uint32_t G = K / kMxfp4Block;
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t b = 0u; b < G; ++b) {
            const uint32_t sc = scales[size_t(n) * G + b];
            const uint8_t* src = nibbles + size_t(n) * (K / 2u) + size_t(b) * 16u;
            uint16_t* dst = w_bf16 + size_t(n) * K + size_t(b) * 32u;
            for (uint32_t q = 0u; q < 16u; ++q) {
                dst[2u * q] = static_cast<uint16_t>(dequant_weight_bf16_slow(src[q] & 0xFu, sc));
                dst[2u * q + 1u] =
                    static_cast<uint16_t>(dequant_weight_bf16_slow(src[q] >> 4u, sc));
            }
        }
    }
}

// Direct CPU GEMM + relu2 in ascending K order (strict sequential FMA).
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

// One 16x16x16 wave WMMA step per the gfx1151 wave32 fragment contract.
// a_frag[lane][k] is the BF16 K slice of A row lane%16; b_frag[lane][k] is
// the BF16 K slice of B row (N column) lane%16; lanes 16..31 must replicate
// lanes 0..15. acc[lane][j] is output row 2*j + lane/16, col lane%16.
// Returns false when the fragment replication contract is violated.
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

// Bit-exact CPU simulation of the Arm A (kMxfp4=false) or Arm B (kMxfp4=true)
// kernel: CTA/wave mapping, ATile swizzle staging, half-split B load/decode,
// permlanex16 exchange, half select, ascending K32/K16 WMMA order, epilogue.
// Returns false on invalid dims or a fragment replication violation.
template <bool kMxfp4, bool kRelu2>
inline bool simulate_kernel_cpu(const uint16_t* x, const uint8_t* nibbles,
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
                // Stage A tile: 128 threads x 2 strips (row0 = tid/4, row1 = row0+32).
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
                                    const uint32_t lo =
                                        dequant_weight_bf16_slow(byte & 0xFu, sc);
                                    const uint32_t hi =
                                        dequant_weight_bf16_slow(byte >> 4u, sc);
                                    pair = lo | (hi << 16u);
                                } else {
                                    pair = scale_pair_fast(
                                        e2m1_pair_bf16_bits(byte), sc);
                                }
                                b_local[lane][2u * q] = static_cast<uint16_t>(pair & 0xFFFFu);
                                b_local[lane][2u * q + 1u] =
                                    static_cast<uint16_t>(pair >> 16u);
                            }
                        }
                    }

                    // permlanex16 exchange across the 16-lane halves + select.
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
                                for (int q = 0; q < 8; ++q) afrag[lane][q + 8] = hi[q];
                            }
                            if (!wmma_wave_step_ref(acc[w][mblk], afrag, bfrag))
                                ok = false;
                        }
                    }
                }
            }

            // Epilogue.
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
                            const float v = acc[w][mblk][lane][j];
                            y[size_t(row) * N + col] =
                                kRelu2 ? relu2_f32(v) : v;
                        }
                    }
                }
            }
        }
    }
    return ok;
}

}  // namespace flashprefill
