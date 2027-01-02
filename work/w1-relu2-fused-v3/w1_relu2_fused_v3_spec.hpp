#pragma once
// Fused W1 (up_proj) + tanh-clamped squared-ReLU + active/force bitmask
// specification for Mistral 5 Flash routed MXFP4 experts (LD-DEC12 v3).
//
// Target: gfx1151 (RDNA 3.5, wave32), M <= 4 verify-window tokens, top_k <= 10,
// F32 activations/output, packed MXFP4 (U8 E2M1 + per-32 UE8M0). 100% Tier-0
// lossless: zero weight/precision modification, only a lossless byte permutation
// of the native MXFP4 nibbles and scales.
//
// Geometry (TP-3 rank0/1 shard):
//   N_w1 = 2400 = 75 * 32 output neurons (mid columns, W2 K groups = 75)
//   K_w1 = 1536 = 48 * 32 latent input dim (W1 MXFP4 blocks = 48)
//   bytes/expert = 2400*1536/2 + 2400*48 = 1,843,200 + 115,200 = 1,958,400
//
// Lossless coalesced uint4 layout (per expert):
//   nibbles: tile[ng][b][lane] = 16 contiguous bytes = 32 sequential nibbles
//            (k_local j at bit 4*j, low nibble first) of neuron
//            n = 32*ng + lane, MXFP4 block b. Offset:
//              ((ng * G + b) * 32 + lane) * 16
//   scales:  one UE8M0 byte per (ng, b, lane):
//              (ng * G + b) * 32 + lane
//   G = K/32, NG = N/32. A wave32 task owns one neuron group ng of one route
//   entry: lane l owns neuron j = 32*ng + l, loads one 16 B uint4 per block b
//   (32 lanes * 16 B = 512 contiguous bytes = coalesced global_load_b128,
//   aligned to 16 B per lane and 512 B per tile), and reuses the decoded weight
//   across every active token of the entry. Scales are a coalesced 32 B load.
//
// Fused epilogue (zero extra DRAM pass for bitmask_build):
//   For each active token t and neuron j:
//     y = strict FMA chain over k = 0..K-1 ascending (matching the unfused
//         W1 GEMV kernel and the CPU reference bit for bit);
//     a = relu(16 * tanh(y / 16))^2 with NaN propagation and exact IEEE
//         special values (see w1_relu2_f32 below);
//     store mid[row_t * N + j] = a;
//   then wave32 __ballot_sync over the 32 lanes of group ng emits:
//     active_mask[z][ng] = bits of neurons with any active-token a != 0.0f;
//     force_mask[z][ng]  = static per-expert force replay bits
//                          (non-finite W2 weight columns) |
//                          bits of neurons with non-finite a or a == -0.0f.
//   active_mask | force_mask equals the relu2_w2_v2 standalone bitmask_build
//   mask word (ballot(mid != 0.0f) | static force mask) on every output this
//   activation can produce (the activation never emits -0.0f; the -0.0f force
//   bit is defensive and testable).
//
// Arithmetic contract:
//   * strict RN FP32 ops, zero FP64, denormal IEEE mode preserved
//     (-fno-fast-math -ffp-contract=off -fno-gpu-flush-denormals-to-zero);
//   * exact E2M1/UE8M0 decode bit-identical to relu2_w2_v2_spec.hpp,
//     including scale 0 (two-step 2^-64 * 2^-63), scale 253/254 overflow
//     flags, and scale 255 canonical qNaN + kErrScaleNaN;
//   * v3 hot-path E2M1 decode uses a 256-entry, 2 KiB read-only LDS byte-pair
//     table (low nibble -> pair.x, high nibble -> pair.y) whose entries are
//     the exact branchless VALU E2M1 FP32 bit patterns built by
//     w1_e2m1_valu_bits; the scale multiply and strict ascending-k FMA chain
//     are unchanged (zero ds_bpermute, zero register shuffle table, zero
//     global/L1 LUT traffic); scales 0 and 253..255 keep the exact slow path;
//   * deterministic FP32 tanh shared by host and device (no libm tanh call),
//     max observed 1 ULP vs glibc tanhf, exact +-0, +-Inf, NaN handling;
//   * no FP64 anywhere. Device compilation never includes host emulation.

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__HIPCC__) || defined(__HIP__) || defined(__HIP_DEVICE_COMPILE__)
#define W1V3_HD __host__ __device__ __forceinline__
#else
#define W1V3_HD inline
#endif

namespace w1fused_v3 {

inline constexpr uint32_t kMxfp4Block = 32u;
inline constexpr uint32_t kMxfp4BlockBytes = 17u;
inline constexpr uint32_t kTopK = 10u;
inline constexpr uint32_t kMaxWindowTokens = 4u;
inline constexpr uint32_t kMaxCompactEntries = 40u;
inline constexpr uint32_t kMaxExpertId = 0xFFFEu;  // 0xFFFF reserved sentinel
inline constexpr uint16_t kNoExpert = 0xFFFFu;
inline constexpr uint32_t kLanes = 32u;
inline constexpr uint32_t kTileThreads = 128u;
inline constexpr uint32_t kTileWaves = kTileThreads / kLanes;
inline constexpr uint32_t kMaxBlocks = 256u;  // K or N <= 8192; g fits uint8
inline constexpr uint32_t kMaxNeurons = kMaxBlocks * kMxfp4Block;
inline constexpr uint32_t kMaxGridDimYZ = 65535u;

// Verified Mistral 5 Flash routed W1 TP-3 shard geometry.
inline constexpr uint32_t kFlashW1Neurons = 2400u;  // 75 * 32
inline constexpr uint32_t kFlashW1NeuronGroups = kFlashW1Neurons / kMxfp4Block;
inline constexpr uint32_t kFlashW1Latent = 1536u;  // 48 * 32
inline constexpr uint32_t kFlashW1Groups = kFlashW1Latent / kMxfp4Block;
inline constexpr uint32_t kFlashW1NibbleBytes =
    (kFlashW1Neurons / 2u) * kFlashW1Latent;
inline constexpr uint32_t kFlashW1ScaleBytes = kFlashW1Neurons * kFlashW1Groups;
inline constexpr uint32_t kLutEntries = 256u;
inline constexpr uint32_t kLutBytes = kLutEntries * 8u;  // two FP32 values/entry
inline constexpr uint32_t kFlashW1ExpertBytes =
    kFlashW1NibbleBytes + kFlashW1ScaleBytes;
inline constexpr uint32_t kFlashArenaExperts = 36u;

static_assert(kFlashW1NeuronGroups == 75u, "N_w1 = 75 * 32");
static_assert(kFlashW1Groups == 48u, "K_w1 = 48 * 32");
static_assert(kFlashW1NibbleBytes == 1843200u, "nibble byte total");
static_assert(kFlashW1ScaleBytes == 115200u, "scale byte total");
static_assert(kFlashW1ExpertBytes == 1958400u, "1,958,400 B/expert");
static_assert(kFlashW1ExpertBytes % 16u == 0u, "expert tile alignment");
static_assert(kTileThreads == kLanes * kTileWaves, "block = 4 waves");
static_assert(kFlashArenaExperts * kFlashW1ExpertBytes == 70502400u,
              "70.50 MB across U=36 experts");

// Mistral 5 Flash activation constant (parent-params.json: ffn_type squared_relu,
// squared_relu_tanh_clamp_scale = 16.0).
inline constexpr float kClampScale = 16.0f;

inline constexpr uint32_t kErrNone = 0u;
inline constexpr uint32_t kErrInvalidDim = 1u << 0;
inline constexpr uint32_t kErrScaleNaN = 1u << 1;
inline constexpr uint32_t kErrNonFiniteInput = 1u << 2;
inline constexpr uint32_t kErrNonFiniteCompute = 1u << 3;
inline constexpr uint32_t kErrExpertOob = 1u << 4;
inline constexpr uint32_t kErrLaunchContract = 1u << 5;
inline constexpr uint32_t kErrRouteDuplicate = 1u << 6;
inline constexpr uint32_t kErrRouteTable = 1u << 7;

// ABI-identical to LD-AA1 / zeroscan CompactRouteEntry + CompactRouteTable.
struct alignas(8) CompactRouteEntry {
    uint16_t expert_id;       // 0..num_experts-1; kNoExpert = inactive sentinel
    uint8_t token_mask;       // bits 0..M-1 (4-bit verify window)
    uint8_t slot_indices[4];  // top_k slot index per active token m
    uint8_t reserved;         // must be 0
};
static_assert(sizeof(CompactRouteEntry) == 8u, "7 B payload + 1 B pad");
static_assert(alignof(CompactRouteEntry) == 8u, "entries must be 8-B aligned");
static_assert(offsetof(CompactRouteEntry, expert_id) == 0u, "expert_id offset");
static_assert(offsetof(CompactRouteEntry, token_mask) == 2u, "token_mask offset");
static_assert(offsetof(CompactRouteEntry, slot_indices) == 3u,
              "slot_indices offset");
static_assert(offsetof(CompactRouteEntry, reserved) == 7u, "reserved offset");

struct alignas(8) CompactRouteTable {
    static constexpr uint32_t kEntries = kMaxCompactEntries;
    CompactRouteEntry entries[kEntries];
};
static_assert(sizeof(CompactRouteTable) == 320u, "40 x 8 B aligned entries");

W1V3_HD constexpr uint32_t ceil_div_u32(uint32_t n, uint32_t d) {
    if (n == 0u || d == 0u) return 0u;
    return 1u + (n - 1u) / d;
}

W1V3_HD bool is_ptr_aligned(const void* p, size_t align) {
    return p != nullptr && align != 0u &&
           ((reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u);
}

W1V3_HD uint32_t f32_to_bits(float x) { return __builtin_bit_cast(uint32_t, x); }
W1V3_HD float bits_to_f32(uint32_t u) { return __builtin_bit_cast(float, u); }
W1V3_HD bool is_finite_f32(float f) {
    return (f32_to_bits(f) & 0x7F800000u) != 0x7F800000u;
}
W1V3_HD bool is_nan_f32(float f) {
    const uint32_t b = f32_to_bits(f);
    return (b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0u;
}

// Strict noncontracted FP32 ops. Host builds of tests use
// -ffp-contract=off -fno-fast-math; device uses noncontracting RN intrinsics.
W1V3_HD float w1_mul(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}
W1V3_HD float w1_add(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}
W1V3_HD float w1_sub(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
}
W1V3_HD float w1_fma(float a, float b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fmaf_rn(a, b, c);
#else
    return fmaf(a, b, c);
#endif
}
W1V3_HD float w1_div(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}

// ---------------------------------------------------------------------------
// Native MXFP4 (E2M1 + UE8M0) decode; bit-identical to relu2_w2_v2_spec.hpp.
// ---------------------------------------------------------------------------
W1V3_HD float decode_e2m1_f32(uint8_t nibble) {
    const uint32_t m = nibble & 7u;
    const uint32_t mag = (m < 2u) ? (m * 0x3F000000u) : ((252u + m) << 22);
    const uint32_t sign = uint32_t(nibble & 8u) << 28;
    return bits_to_f32(mag | sign);
}

W1V3_HD float scale_f32_ftz_safe(float val, uint8_t e8m0) {
    if (e8m0 == 0xFFu) return bits_to_f32(0x7FC00000u);
    if (e8m0 == 0x00u) return w1_mul(w1_mul(val, 0x1p-64f), 0x1p-63f);
    return w1_mul(val, bits_to_f32(uint32_t(e8m0) << 23));
}

// Canonical GGML nibble canonicalization: nibble 0/8 decode to +0.
W1V3_HD float weight_from_panel(uint8_t nib, uint8_t s_code) {
    const float e = (nib == 8u || nib == 0u) ? 0.0f : decode_e2m1_f32(nib);
    return scale_f32_ftz_safe(e, s_code);
}

// Branchless kernel weight path: exact bit-for-bit equivalent to
// weight_from_panel(nib, sc) plus the same error bits. Handles special
// scales 0, 253, 254, 255.
W1V3_HD uint32_t w1_weight_bits(uint32_t nib, uint32_t sc, uint32_t& local_err) {
    const uint32_t m = nib & 7u;
    const uint32_t mag = (m < 2u) ? (m * 0x3F000000u) : ((252u + m) << 22u);
    const uint32_t sign = (m != 0u) ? ((nib & 8u) << 28u) : 0u;
    const float e = bits_to_f32(mag | sign);
    const float w_norm = w1_mul(e, bits_to_f32((sc & 0xFFu) << 23u));
    const float w_zero = w1_mul(w1_mul(e, 0x1p-64f), 0x1p-63f);
    uint32_t wb = (sc == 0u) ? f32_to_bits(w_zero) : f32_to_bits(w_norm);
    wb = (sc == 0xFFu) ? 0x7FC00000u : wb;
    local_err |= (sc == 0xFFu) ? kErrScaleNaN : 0u;
    const bool nonfinite = ((wb & 0x7F800000u) == 0x7F800000u);
    local_err |= (nonfinite && sc != 0xFFu) ? kErrNonFiniteCompute : 0u;
    return wb;
}

// Fast path for E8M0 scales in 1..252: every E2M1 weight is finite, so no
// zero-scale/NaN/overflow handling or weight error flags are needed.
W1V3_HD uint32_t w1_weight_fast_bits(uint32_t nib, uint32_t sc) {
    const uint32_t m = nib & 7u;
    const uint32_t mag = (m < 2u) ? (m * 0x3F000000u) : ((252u + m) << 22u);
    const uint32_t sign = (nib & 8u) << 28u;
    const uint32_t eb = (m == 0u) ? 0u : (mag | sign);
    return f32_to_bits(w1_mul(bits_to_f32(eb), bits_to_f32(sc << 23u)));
}

// Nibble -> canonical E2M1 float bits (same value as w1_weight_fast_bits with
// scale 1.0). Kept as the canonical reference mapping for v1 comparisons.
W1V3_HD uint32_t w1_decode_e2m1_bits(uint32_t nib) {
    const uint32_t m = nib & 7u;
    const uint32_t mag = (m < 2u) ? (m ? 0x3F000000u : 0u) : ((252u + m) << 22u);
    const uint32_t sign = (m != 0u) ? ((nib & 8u) << 28u) : 0u;
    return mag | sign;
}

// Pure branchless VALU E2M1 magnitude/sign bit decode (LD-DEC12 v2/v3).
// Exact for all 16 nibbles, including canonical nibble 0/8 -> +0.0f. v3
// uses this helper to build its 256-entry LDS byte-pair table at CTA start;
// the table entries are the exact FP32 patterns this helper produces.
// base folds the E2M1 sign bit into the exponent base (0x3F000000 / 0xBF000000):
//   m = nib & 7;  base = 0x3F000000 + ((nib & 8) << 28);
//   m < 2: m * base  (m=0 -> +0 for nibble 0/8, m=1 -> +-0.5)
//   m >= 2: (m << 22) + base  ((252 + m) << 22 | sign)
// The mask-select form lowers to VALU compare + v_and_or_b32 (no divergent
// exec-mask branches). v3 builds its 256-entry LDS byte-pair table from this
// exact mapping once per CTA; the hot loop reads the precomputed FP32 values.
W1V3_HD uint32_t w1_e2m1_valu_bits(uint32_t nib) {
    const uint32_t m = nib & 7u;
    const uint32_t base = ((nib & 8u) << 28u) + 0x3F000000u;
    const uint32_t a = m * base;
    const uint32_t b = (m << 22u) + base;
    const uint32_t mask = (m < 2u) ? 0xFFFFFFFFu : 0u;
    return (a & mask) | (b & ~mask);
}

W1V3_HD float w1_e2m1_valu_f32(uint32_t nib) {
    return bits_to_f32(w1_e2m1_valu_bits(nib));
}

// v3 LDS byte-pair table mapping: a packed W1 nibble byte holds sequential
// nibbles 2q (low nibble) and 2q+1 (high nibble); pair.x is the exact FP32
// E2M1 value of the low nibble, pair.y of the high nibble. Both nibble 0 and
// nibble 8 map to canonical +0.0f. Exact for all 256 byte values.
W1V3_HD void w1_e2m1_pair_from_byte(uint32_t byte, float& lo, float& hi) {
    lo = w1_e2m1_valu_f32(byte & 0x0Fu);
    hi = w1_e2m1_valu_f32(byte >> 4u);
}

W1V3_HD bool w1_scale_bad(uint32_t sc) { return sc == 0u || sc >= 253u; }

// ---------------------------------------------------------------------------
// Deterministic FP32 tanh-clamped squared ReLU (clamp scale 16).
//
// Formula (Mistral 5 Flash, parent-params.json ffn_type=squared_relu,
// squared_relu_tanh_clamp_scale=16.0):
//   c = 16 * tanh(y / 16)
//   r = (c > 0) ? c : +0.0f          (NaN propagates as canonical qNaN,
//                                     matching tl.maximum(..., PropagateNan.ALL))
//   a = r * r
// Special values: y=+-0 -> +0; y<=0 finite -> +0; y=+Inf -> 256.0f;
// y=-Inf -> +0; y=NaN -> 0x7FC00000. Output is never -0.0f.
//
// tanh is a shared strict-FP32 implementation (no libm call) so host and GPU
// produce bit-identical results. Max observed error over sampled FP32 vs
// glibc tanhf/double tanh: 1 ULP; special values exact.
// ---------------------------------------------------------------------------
W1V3_HD float w1_tanh_f32(float x) {
    const uint32_t b = f32_to_bits(x);
    if ((b & 0x7F800000u) == 0x7F800000u) {
        if ((b & 0x007FFFFFu) != 0u) return bits_to_f32(0x7FC00000u);
        return (b & 0x80000000u) != 0u ? -1.0f : 1.0f;
    }
    const uint32_t sign = b & 0x80000000u;
    const float ax = bits_to_f32(b & 0x7FFFFFFFu);
    float t;
    if (ax >= 9.02f) {
        // For |x| >= 9.02, correctly rounded tanhf(x) is exactly +-1.0f.
        t = 1.0f;
    } else if (ax < 0.5f) {
        // Taylor/minimax odd polynomial on [0, 0.5):
        // tanh(x) = x + x^3 * P(x^2), terms through x^17.
        const float u = w1_mul(ax, ax);
        float p = bits_to_f32(0x3A1AAC12u);  // +0.0005900274
        p = w1_fma(p, u, bits_to_f32(0xBABED1B2u));  // -0.0014558344
        p = w1_fma(p, u, bits_to_f32(0x3B6B69E8u));  // +0.0035921279
        p = w1_fma(p, u, bits_to_f32(0xBC11371Bu));  // -0.0088632358
        p = w1_fma(p, u, bits_to_f32(0x3CB327A4u));  // +0.0218694881
        p = w1_fma(p, u, bits_to_f32(0xBD5D0DD1u));  // -0.0539682545
        p = w1_fma(p, u, bits_to_f32(0x3E088889u));  // +0.1333333403
        p = w1_fma(p, u, bits_to_f32(0xBEAAAAABu));  // -0.3333333433
        const float xu = w1_mul(ax, u);
        t = w1_fma(xu, p, ax);
    } else {
        // exp(-2x) = 2^k * exp(r), |r| <= ln2/2, Cody-Waite split of ln2.
        const float two_ax = w1_add(ax, ax);
        const float pp = w1_mul(two_ax, bits_to_f32(0x3FB8AA3Bu));  // log2(e)
        const int k = static_cast<int>(w1_add(pp, 0.5f));  // trunc, pp > 0
        const float z = -two_ax;
        float r = w1_fma(static_cast<float>(k), bits_to_f32(0x3F317200u), z);
        r = w1_fma(static_cast<float>(k), bits_to_f32(0x35BFBE8Eu), r);
        // Accurate exp(r) on |r| <= 0.36: exp(r) = (1 + r) + r^2 * Q(r)
        // using double-float TwoSum for the final add.
        float q = bits_to_f32(0x37D00D01u);  // 1/8!
        q = w1_fma(q, r, bits_to_f32(0x39500D01u));  // 1/7!
        q = w1_fma(q, r, bits_to_f32(0x3AB60B61u));  // 1/6!
        q = w1_fma(q, r, bits_to_f32(0x3C088889u));  // 1/5!
        q = w1_fma(q, r, bits_to_f32(0x3D2AAAABu));  // 1/4!
        q = w1_fma(q, r, bits_to_f32(0x3E2AAAABu));  // 1/3!
        q = w1_fma(q, r, bits_to_f32(0x3F000000u));  // 1/2
        const float r2 = w1_mul(r, r);
        const float tail = w1_mul(r2, q);
        // FastTwoSum(1, r) = hi + lo (|1| >= |r|).
        const float hi = w1_add(1.0f, r);
        const float lo = w1_sub(r, w1_sub(hi, 1.0f));
        // TwoSum(hi, tail) = s + e1.
        const float s = w1_add(hi, tail);
        const float bb = w1_sub(s, hi);
        const float e1 = w1_add(w1_sub(hi, w1_sub(s, bb)), w1_sub(tail, bb));
        const float er = w1_add(s, w1_add(e1, lo));
        const uint32_t eb = f32_to_bits(er) - (uint32_t(k) << 23);
        const float e = bits_to_f32(eb);
        // Accurate (1 - e) / (1 + e) via FastTwoSum pairs and one quotient
        // residual correction. 1 >= e for ax >= 0.5.
        const float num_hi = w1_sub(1.0f, e);
        const float num_lo = w1_sub(-e, w1_sub(num_hi, 1.0f));
        const float den_hi = w1_add(1.0f, e);
        const float den_lo = w1_sub(e, w1_sub(den_hi, 1.0f));
        const float qq = w1_div(num_hi, den_hi);
        const float rem =
            w1_add(w1_fma(-qq, den_hi, num_hi), w1_fma(-qq, den_lo, num_lo));
        t = w1_add(qq, w1_div(rem, den_hi));
    }
    return bits_to_f32(f32_to_bits(t) | sign);
}

W1V3_HD float w1_clamp_tanh_f32(float y) {
    if (is_nan_f32(y)) return bits_to_f32(0x7FC00000u);
    const float x = w1_mul(y, 0.0625f);  // exact y / 16 (power of two)
    const float t = w1_tanh_f32(x);
    return w1_mul(kClampScale, t);
}

W1V3_HD float w1_relu2_f32(float y) {
    if (is_nan_f32(y)) return bits_to_f32(0x7FC00000u);
    const float c = w1_clamp_tanh_f32(y);
    const float r = (c > 0.0f) ? c : 0.0f;
    return w1_mul(r, r);
}

// ---------------------------------------------------------------------------
// Lossless W1 layout helpers.
// ---------------------------------------------------------------------------
W1V3_HD constexpr uint32_t w1_nibble_bytes(uint32_t N, uint32_t K) {
    return (N / 2u) * K;
}
W1V3_HD constexpr uint32_t w1_scale_bytes(uint32_t N, uint32_t K) {
    return N * (K / kMxfp4Block);
}
W1V3_HD constexpr uint32_t w1_expert_bytes(uint32_t N, uint32_t K) {
    return w1_nibble_bytes(N, K) + w1_scale_bytes(N, K);
}
W1V3_HD size_t w1_nibble_group_offset(uint32_t K, uint32_t ng) {
    const uint32_t G = K / kMxfp4Block;
    return size_t(ng) * size_t(G) * 512u;
}
W1V3_HD size_t w1_scale_group_offset(uint32_t K, uint32_t ng) {
    const uint32_t G = K / kMxfp4Block;
    return size_t(ng) * size_t(G) * 32u;
}
W1V3_HD size_t w1_nibble_byte_offset(uint32_t K, uint32_t ng, uint32_t b,
                                   uint32_t lane) {
    const uint32_t G = K / kMxfp4Block;
    return (size_t(ng) * size_t(G) + size_t(b)) * 512u + size_t(lane) * 16u;
}
W1V3_HD size_t w1_scale_byte_offset(uint32_t K, uint32_t ng, uint32_t b,
                                  uint32_t lane) {
    const uint32_t G = K / kMxfp4Block;
    return (size_t(ng) * size_t(G) + size_t(b)) * 32u + size_t(lane);
}

// Dense GGML 16-B block nibble layout (canonical source / pack only).
W1V3_HD uint32_t dense_nibble_byte_index(uint32_t j) {
    return (j >> 3) * 4u + (j & 3u);
}
W1V3_HD uint32_t dense_nibble_shift(uint32_t j) {
    return ((j >> 2) & 1u) * 4u;
}
W1V3_HD uint8_t dense_block_nibble(const uint8_t block16[16], uint32_t j) {
    return uint8_t((block16[dense_nibble_byte_index(j)] >>
                    dense_nibble_shift(j)) &
                   0x0Fu);
}

// Sequential nibble j in a W1 16-B tile: byte j/2, low nibble for even j.
W1V3_HD uint8_t w1_tile_nibble(const uint8_t tile[16], uint32_t j) {
    return uint8_t((tile[j >> 1] >> ((j & 1u) * 4u)) & 0x0Fu);
}

// Lossless permutation canonical GGML dense blocks -> W1 coalesced tile.
W1V3_HD void pack_w1_tile_from_dense(const uint8_t dense_block[16],
                                   uint8_t out_tile[16]) {
    for (uint32_t q = 0u; q < 16u; ++q) out_tile[q] = 0u;
    for (uint32_t j = 0u; j < 32u; ++j) {
        const uint8_t nib = dense_block_nibble(dense_block, j);
        out_tile[j >> 1] = uint8_t(out_tile[j >> 1] | uint8_t(nib << ((j & 1u) * 4u)));
    }
}

W1V3_HD void pack_w1_layout(const uint8_t* dense_scales, const uint8_t* dense_nibbles,
                          uint32_t N, uint32_t K, uint8_t* out_nibbles,
                          uint8_t* out_scales) {
    const uint32_t G = K / kMxfp4Block;
    const uint32_t NG = N / kMxfp4Block;
    for (uint32_t ng = 0u; ng < NG; ++ng) {
        for (uint32_t b = 0u; b < G; ++b) {
            for (uint32_t lane = 0u; lane < kLanes; ++lane) {
                const uint32_t n = ng * kMxfp4Block + lane;
                const size_t dense_block = (size_t(n) * G + b) * 16u;
                uint8_t tile[16];
                pack_w1_tile_from_dense(dense_nibbles + dense_block, tile);
                const size_t dst =
                    (size_t(ng) * G + b) * 512u + size_t(lane) * 16u;
                __builtin_memcpy(out_nibbles + dst, tile, 16u);
                out_scales[(size_t(ng) * G + b) * 32u + lane] =
                    dense_scales[size_t(n) * G + b];
            }
        }
    }
}

W1V3_HD void unpack_w1_layout(const uint8_t* in_nibbles, const uint8_t* in_scales,
                            uint32_t N, uint32_t K, uint8_t* dense_scales,
                            uint8_t* dense_nibbles) {
    const uint32_t G = K / kMxfp4Block;
    const uint32_t NG = N / kMxfp4Block;
    for (uint32_t ng = 0u; ng < NG; ++ng) {
        for (uint32_t b = 0u; b < G; ++b) {
            for (uint32_t lane = 0u; lane < kLanes; ++lane) {
                const uint32_t n = ng * kMxfp4Block + lane;
                const size_t src =
                    (size_t(ng) * G + b) * 512u + size_t(lane) * 16u;
                const uint8_t* tile = in_nibbles + src;
                uint8_t block16[16];
                for (uint32_t q = 0u; q < 16u; ++q) block16[q] = 0u;
                for (uint32_t j = 0u; j < 32u; ++j) {
                    const uint8_t nib = w1_tile_nibble(tile, j);
                    const uint32_t bi = dense_nibble_byte_index(j);
                    const uint32_t sh = dense_nibble_shift(j);
                    block16[bi] = uint8_t(block16[bi] | uint8_t(nib << sh));
                }
                const size_t dst_block = (size_t(n) * G + b) * 16u;
                __builtin_memcpy(dense_nibbles + dst_block, block16, 16u);
                dense_scales[size_t(n) * G + b] =
                    in_scales[(size_t(ng) * G + b) * 32u + lane];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Route-table validators and active-token expansion (same contract as W2 v2).
// ---------------------------------------------------------------------------
W1V3_HD uint32_t compact_dim_error(uint32_t M, uint32_t top_k, uint32_t num_experts) {
    if (M == 0u || M > kMaxWindowTokens || top_k == 0u || top_k > kTopK ||
        num_experts == 0u || num_experts > kMaxExpertId ||
        M * top_k > kMaxCompactEntries)
        return kErrInvalidDim;
    return kErrNone;
}

W1V3_HD uint32_t w1_dim_error(uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
                            uint32_t num_experts, uint32_t U) {
    if (compact_dim_error(M, top_k, num_experts) != kErrNone) return kErrInvalidDim;
    if (N == 0u || N > kMaxNeurons || (N % kMxfp4Block) != 0u || K == 0u ||
        K > kMaxNeurons || (K % kMxfp4Block) != 0u)
        return kErrInvalidDim;
    if (U == 0u || U > kMaxCompactEntries) return kErrInvalidDim;
    return kErrNone;
}

W1V3_HD uint32_t route_entry_error(const CompactRouteEntry& e, uint32_t M,
                                 uint32_t top_k, uint32_t num_experts) {
    if (e.reserved != 0u) return kErrRouteTable;
    const uint32_t eid = uint32_t(e.expert_id);
    if (eid == uint32_t(kNoExpert)) {
        const bool clean = e.token_mask == 0u && e.slot_indices[0] == 0u &&
                           e.slot_indices[1] == 0u && e.slot_indices[2] == 0u &&
                           e.slot_indices[3] == 0u;
        return clean ? kErrNone : kErrRouteTable;
    }
    if (eid >= num_experts) return kErrExpertOob;
    const uint32_t mask = uint32_t(e.token_mask);
    if (mask == 0u || (mask & ~((1u << M) - 1u)) != 0u) return kErrRouteTable;
    for (uint32_t m = 0u; m < kMaxWindowTokens; ++m) {
        if ((mask & (1u << m)) != 0u && e.slot_indices[m] >= top_k)
            return kErrRouteTable;
    }
    return kErrNone;
}

// Expand active tokens in m ascending order into token indices and slot rows.
W1V3_HD void entry_active_tokens_rows(const CompactRouteEntry& e, uint32_t top_k,
                                    uint32_t& C, uint32_t tok[4],
                                    uint32_t rows[4]) {
    uint32_t c = 0u;
    uint32_t t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u;
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    const uint32_t mask = uint32_t(e.token_mask);
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (uint32_t m = 0u; m < kMaxWindowTokens; ++m) {
        if ((mask & (1u << m)) != 0u) {
            const uint32_t o = m * top_k + uint32_t(e.slot_indices[m]);
            if (c == 0u) {
                t0 = m;
                a0 = o;
            } else if (c == 1u) {
                t1 = m;
                a1 = o;
            } else if (c == 2u) {
                t2 = m;
                a2 = o;
            } else {
                t3 = m;
                a3 = o;
            }
            ++c;
        }
    }
    C = c;
    tok[0] = t0;
    tok[1] = t1;
    tok[2] = t2;
    tok[3] = t3;
    rows[0] = a0;
    rows[1] = a1;
    rows[2] = a2;
    rows[3] = a3;
}

W1V3_HD void entry_active_rows(const CompactRouteEntry& e, uint32_t top_k,
                             uint32_t& C, uint32_t& o0, uint32_t& o1, uint32_t& o2,
                             uint32_t& o3) {
    uint32_t tok[4];
    uint32_t rows[4];
    entry_active_tokens_rows(e, top_k, C, tok, rows);
    o0 = rows[0];
    o1 = rows[1];
    o2 = rows[2];
    o3 = rows[3];
}

// Compact route builder (host and tests; same behavior as W2 v2).
W1V3_HD uint32_t compact_route_table_impl(const int32_t* ids, uint32_t M, uint32_t top_k,
                                        uint32_t num_experts, CompactRouteTable* table,
                                        uint32_t* out_U) {
    if (ids == nullptr || table == nullptr) return kErrLaunchContract;
    const uint32_t dim_err = compact_dim_error(M, top_k, num_experts);
    if (dim_err != kErrNone) return dim_err;
    for (uint32_t i = 0u; i < kMaxCompactEntries; ++i) {
        CompactRouteEntry z{};
        z.expert_id = kNoExpert;
        z.token_mask = 0u;
        z.slot_indices[0] = 0u;
        z.slot_indices[1] = 0u;
        z.slot_indices[2] = 0u;
        z.slot_indices[3] = 0u;
        z.reserved = 0u;
        table->entries[i] = z;
    }
    uint32_t U = 0u;
    uint32_t err = kErrNone;
    const uint32_t total = M * top_k;
    for (uint32_t q = 0u; q < total; ++q) {
        const int32_t eid = ids[q];
        if (eid == -1) continue;
        if (eid < -1 || static_cast<uint32_t>(eid) >= num_experts) {
            err |= kErrExpertOob;
            continue;
        }
        uint32_t idx = kMaxCompactEntries;
        for (uint32_t i = 0u; i < U; ++i) {
            if (table->entries[i].expert_id == static_cast<uint16_t>(eid)) {
                idx = i;
                break;
            }
        }
        if (idx == kMaxCompactEntries) {
            idx = U;
            CompactRouteEntry z{};
            z.expert_id = static_cast<uint16_t>(eid);
            z.reserved = 0u;
            table->entries[U] = z;
            ++U;
        }
        const uint32_t m = q / top_k;
        const uint32_t sl = q % top_k;
        const uint32_t bit = 1u << m;
        if ((uint32_t(table->entries[idx].token_mask) & bit) != 0u) {
            err |= kErrRouteDuplicate;
            continue;
        }
        table->entries[idx].token_mask =
            static_cast<uint8_t>(uint32_t(table->entries[idx].token_mask) | bit);
        table->entries[idx].slot_indices[m] = static_cast<uint8_t>(sl);
    }
    if (out_U != nullptr) *out_U = U;
    return err;
}

// ---------------------------------------------------------------------------
// Launch validators (shared by host tests and kernel entry checks).
// ---------------------------------------------------------------------------
W1V3_HD bool w1_fused_bad_launch(const void* x, const void* nibbles, const void* scales,
                               const void* force_static, const void* route,
                               const void* mid, const void* active_mask,
                               const void* force_mask, const void* err_flag,
                               uint32_t block_x, uint32_t block_y, uint32_t block_z,
                               uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                               uint32_t U, uint32_t N) {
    if ((N % kMxfp4Block) != 0u) return true;
    const uint32_t ng = N / kMxfp4Block;
    const uint32_t tasks = U * ng;
    return block_x != kTileThreads || block_y != 1u || block_z != 1u ||
           grid_x < ceil_div_u32(tasks, kTileWaves) ||
           grid_x > kMaxGridDimYZ || grid_y != 1u || grid_z != 1u || U == 0u ||
           U > kMaxCompactEntries || !is_ptr_aligned(x, 16u) ||
           !is_ptr_aligned(nibbles, 16u) || !is_ptr_aligned(scales, 4u) ||
           !is_ptr_aligned(force_static, 4u) || !is_ptr_aligned(route, 8u) ||
           !is_ptr_aligned(mid, 4u) || !is_ptr_aligned(active_mask, 4u) ||
           !is_ptr_aligned(force_mask, 4u) ||
           (err_flag != nullptr && !is_ptr_aligned(err_flag, 4u));
}

W1V3_HD bool w1_unfused_bad_launch(const void* x, const void* nibbles,
                                 const void* scales, const void* route, const void* mid,
                                 const void* err_flag, uint32_t block_x,
                                 uint32_t block_y, uint32_t block_z, uint32_t grid_x,
                                 uint32_t grid_y, uint32_t grid_z, uint32_t U,
                                 uint32_t N) {
    if ((N % kMxfp4Block) != 0u) return true;
    const uint32_t ng = N / kMxfp4Block;
    const uint32_t tasks = U * ng;
    return block_x != kTileThreads || block_y != 1u || block_z != 1u ||
           grid_x < ceil_div_u32(tasks, kTileWaves) ||
           grid_x > kMaxGridDimYZ || grid_y != 1u || grid_z != 1u || U == 0u ||
           U > kMaxCompactEntries || !is_ptr_aligned(x, 16u) ||
           !is_ptr_aligned(nibbles, 16u) || !is_ptr_aligned(scales, 4u) ||
           !is_ptr_aligned(route, 8u) || !is_ptr_aligned(mid, 4u) ||
           (err_flag != nullptr && !is_ptr_aligned(err_flag, 4u));
}

W1V3_HD bool w1_bitmask_build_bad_launch(const void* mid, const void* force_static,
                                       const void* route, const void* active_mask,
                                       const void* force_mask, const void* err_flag,
                                       uint32_t block_x, uint32_t block_y,
                                       uint32_t block_z, uint32_t grid_x,
                                       uint32_t grid_y, uint32_t grid_z, uint32_t U,
                                       uint32_t Kmid) {
    if ((Kmid % kMxfp4Block) != 0u) return true;
    return block_x != kTileThreads || block_y != 1u || block_z != 1u ||
           grid_x < ceil_div_u32(U, kTileWaves) || grid_x > kMaxGridDimYZ ||
           grid_y != 1u || grid_z != 1u || U == 0u ||
           U > kMaxCompactEntries || !is_ptr_aligned(mid, 4u) ||
           !is_ptr_aligned(force_static, 4u) || !is_ptr_aligned(route, 8u) ||
           !is_ptr_aligned(active_mask, 4u) || !is_ptr_aligned(force_mask, 4u) ||
           (err_flag != nullptr && !is_ptr_aligned(err_flag, 4u));
}

// ---------------------------------------------------------------------------
// Canonical CPU reference helpers (plain host inline functions; not called by
// device kernels, compiled on both host and device passes of .hip TUs).
// ---------------------------------------------------------------------------

// Canonical CPU reference for one route entry (packed W1 layout, one expert).
// Exact same accumulation order, decode, activation and mask definitions as the
// GPU fused/unfused kernels. Caller zero-initializes output buffers.
inline uint32_t w1_entry_reference_host(
    const uint8_t* nibbles_e, const uint8_t* scales_e,
    const uint32_t* force_static_e, const float* x, const CompactRouteEntry& e,
    uint32_t M, uint32_t N, uint32_t K, uint32_t top_k, uint32_t num_experts,
    float* mid, uint32_t* active_mask_out, uint32_t* force_mask_out) {
    const uint32_t ent_err = route_entry_error(e, M, top_k, num_experts);
    if (ent_err != kErrNone) return ent_err;
    if (N == 0u || (N % kMxfp4Block) != 0u || K == 0u ||
        (K % kMxfp4Block) != 0u || N > kMaxNeurons || K > kMaxNeurons)
        return kErrInvalidDim;
    if (e.expert_id == kNoExpert) return kErrNone;

    uint32_t C;
    uint32_t tok[4];
    uint32_t rows[4];
    entry_active_tokens_rows(e, top_k, C, tok, rows);

    const uint32_t G = K / kMxfp4Block;
    const uint32_t NG = N / kMxfp4Block;
    uint32_t err = kErrNone;

    for (uint32_t ng = 0u; ng < NG; ++ng) {
        uint32_t act_word = 0u;
        uint32_t force_word = 0u;
        for (uint32_t lane = 0u; lane < kLanes; ++lane) {
            const uint32_t n = ng * kMxfp4Block + lane;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t b = 0u; b < G; ++b) {
                const size_t tile = size_t(ng) * G + b;
                const uint8_t* tile_ptr = nibbles_e + (tile * 32u + lane) * 16u;
                const uint32_t sc = scales_e[tile * 32u + lane];
                const bool bad = w1_scale_bad(sc);
                uint32_t words[4];
                std::memcpy(words, tile_ptr, 16u);
                for (uint32_t j = 0u; j < 32u; ++j) {
                    const uint32_t nib = (words[j >> 3] >> (4u * (j & 7u))) & 0x0Fu;
                    uint32_t wb;
                    if (!bad) {
                        wb = w1_weight_fast_bits(nib, sc);
                    } else {
                        wb = w1_weight_bits(nib, sc, err);
                    }
                    const float wv = bits_to_f32(wb);
                    const uint32_t k = (b << 5) + j;
                    for (uint32_t t = 0u; t < C; ++t) {
                        const float xv = x[size_t(tok[t]) * size_t(K) + size_t(k)];
                        if (!is_finite_f32(xv)) err |= kErrNonFiniteInput;
                        acc[t] = w1_fma(wv, xv, acc[t]);
                    }
                }
            }
            bool lane_act = false;
            bool lane_force = false;
            for (uint32_t t = 0u; t < C; ++t) {
                const float y = acc[t];
                const float a = w1_relu2_f32(y);
                if (!is_finite_f32(y) || !is_finite_f32(a))
                    err |= kErrNonFiniteCompute;
                mid[size_t(rows[t]) * size_t(N) + size_t(n)] = a;
                if (a != 0.0f) lane_act = true;
                if (!is_finite_f32(a) || f32_to_bits(a) == 0x80000000u)
                    lane_force = true;
            }
            if (lane_act) act_word |= (1u << lane);
            if (lane_force) force_word |= (1u << lane);
        }
        active_mask_out[ng] = act_word;
        force_mask_out[ng] = force_word | force_static_e[ng];
    }
    return err;
}

// Exact mask semantics of relu2_w2_v2's standalone bitmask_build kernel:
// masks[z][g] = ballot(mid != 0.0f across active tokens) | force_masks[eid][g].
// Kmid is the W1 neuron dimension N_w1 (2400).
inline void build_w2_v2_masks_host(const float* mid, const uint32_t* force_masks,
                                   const CompactRouteTable& route, uint32_t U,
                                   uint32_t M, uint32_t Kmid, uint32_t top_k,
                                   uint32_t num_experts, uint32_t* masks_out) {
    const uint32_t G = (Kmid % kMxfp4Block) == 0u ? Kmid / kMxfp4Block : 0u;
    for (uint32_t z = 0u; z < U; ++z) {
        for (uint32_t g = 0u; g < G; ++g)
            masks_out[size_t(z) * size_t(G) + g] = 0u;
        const CompactRouteEntry& e = route.entries[z];
        if (route_entry_error(e, M, top_k, num_experts) != kErrNone) continue;
        if (e.expert_id == kNoExpert) continue;
        uint32_t C;
        uint32_t tok[4];
        uint32_t rows[4];
        entry_active_tokens_rows(e, top_k, C, tok, rows);
        const uint32_t eid = uint32_t(e.expert_id);
        for (uint32_t g = 0u; g < G; ++g) {
            uint32_t word = 0u;
            for (uint32_t j = 0u; j < kMxfp4Block; ++j) {
                const uint32_t k = (g << 5) + j;
                bool act = false;
                for (uint32_t t = 0u; t < C; ++t) {
                    if (mid[size_t(rows[t]) * size_t(Kmid) + size_t(k)] != 0.0f)
                        act = true;
                }
                if (act) word |= (1u << j);
            }
            masks_out[size_t(z) * size_t(G) + g] =
                word | force_masks[size_t(eid) * size_t(G) + g];
        }
    }
}

}  // namespace w1fused_v3
