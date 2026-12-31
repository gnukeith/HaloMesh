#pragma once
#include <cmath>
#include <cstdint>

#ifdef __HIPCC__
#define HM_INLINE __host__ __device__ __forceinline__
#else
#define HM_INLINE inline
#endif

namespace hm {
struct TilePosition {
    unsigned row, col;
};
// Interleave row and column bits inside a square. Eight 128-row tiles
// from each BF16 operand at K=5120 occupy 20 MiB together.
HM_INLINE TilePosition swizzle(unsigned x, unsigned y, unsigned nx, unsigned ny, bool deep) {
    if (deep && !((nx | ny) & 3u)) {
        unsigned shift = (nx | ny) & 4u ? 2 : 3;
        unsigned mask = (1u << shift) - 1;
        unsigned i = (y & mask) * nx + x;
        unsigned row = (i & 1) | ((i >> 1) & 2) | ((i >> 2) & 4);
        unsigned col = ((i >> 1) & 1) | ((i >> 2) & 2) | ((i >> 3) & 4);
        return {(y & ~mask) + (row & mask), ((i >> shift) & ~mask) + (col & mask)};
    }
    // The last four-row stripe can be shorter on a ragged grid.
    unsigned first = y & ~3u;
    unsigned height = ny - first < 4 ? ny - first : 4;
    unsigned i = (y - first) * nx + x;
    return {first + i % height, i / height};
}
inline unsigned gemm_cols(unsigned m, unsigned n) {
    // A 64x128 tile can leave most compute units idle on short batches.
    uint64_t tiles = uint64_t((m + 63) / 64) * ((n + 127) / 128);
    if (m <= 32 || (m <= 64 && tiles < 32)) return 16;
    return m <= 64 || tiles < 32 ? 64 : 128;
}
// Four lanes write one row. XOR the strip into the row so eight
// neighboring lanes touch disjoint sets of four banks on writes and reads.
HM_INLINE unsigned strip_row(unsigned row, unsigned strip) {
    return row ^ (2 * strip);
}
// Each lane reads 16 bytes. MXFP4 fits a complete K group in that
// load, while the two halves of an FP8 group share their scale.
template <bool EightBit, unsigned Lanes = 4> struct WeightPanel {
    static constexpr unsigned depth = EightBit ? Lanes / 2 : Lanes;
    unsigned block, half;

    HM_INLINE explicit WeightPanel(unsigned t)
        : block((t % Lanes) / (EightBit ? 2 : 1)), half(EightBit ? t % 2 : 0) {}
};
HM_INLINE uint32_t bits(float x) {
    return __builtin_bit_cast(uint32_t, x);
}
HM_INLINE float real(uint32_t u) {
    return __builtin_bit_cast(float, u);
}
HM_INLINE float expand(uint16_t b) {
    return real(uint32_t(b) << 16);
}
template <class V> HM_INLINE void dense_accumulate(float (&acc)[4], V w, V a) {
#ifdef __HIPCC__
#pragma unroll
#endif
    for (unsigned j = 0; j < 8; j++)
        acc[j % 4] = fmaf(expand(w[j]), expand(a[j]), acc[j % 4]);
}
HM_INLINE uint16_t bf16(float f) {
    uint32_t u = bits(f);
    if ((u & 0x7fffffff) > 0x7f800000) return 0x7fc0;
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}

HM_INLINE float scale(uint8_t s) {
    if (s == 255) return real(0x7fc00000);
    return real(s ? uint32_t(s) << 23 : 0x00400000);
}

// x is positive and normal after the group-specific minimum is applied.
HM_INLINE uint8_t ceil_scale(float x) {
    return (bits(x) + 0x7fffff) >> 23;
}

HM_INLINE float fp4(unsigned u) {
    unsigned m = u & 7;
    unsigned mag = m < 2 ? m * 0x3f000000u : (252 + m) << 22;
    return real(mag | (u & 8) << 28);
}

// Each unscaled E2M1 magnitude fits exactly in the high byte of an FP16.
// Keep both low bytes zero for a packed dot with an FP32 accumulator.
HM_INLINE uint32_t fp4_pair(unsigned u) {
    constexpr uint64_t table = 0x464442403e3c3800ull;
    unsigned lo = (table >> ((u & 7) * 8)) & 255;
    unsigned hi = (table >> (((u >> 4) & 7) * 8)) & 255;
    return (lo << 8) | ((u & 8) << 12) | (hi << 24) | ((u & 128) << 24);
}

// Select bytes from {lo, hi}. Selector 12 inserts a zero byte.
HM_INLINE unsigned perm(unsigned hi, unsigned lo, unsigned mask) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_amdgcn_perm(hi, lo, mask);
#else
    unsigned out = 0;
    for (int j = 0; j < 32; j += 8) {
        unsigned i = (mask >> j) & 255;
        if (i < 8) out |= (((i < 4 ? lo : hi) >> (8 * (i % 4))) & 255) << j;
    }
    return out;
#endif
}
struct Pairs {
    unsigned v[4];
};
HM_INLINE Pairs decode8(unsigned w) {
    unsigned lo = perm(0x46444240, 0x3e3c3800, w & 0x07070707) | ((w & 0x08080808) << 4);
    unsigned hi = perm(0x46444240, 0x3e3c3800, (w >> 4) & 0x07070707) | (w & 0x80808080);
    return {{perm(hi, lo, 0x040c000c), perm(hi, lo, 0x050c010c), perm(hi, lo, 0x060c020c),
             perm(hi, lo, 0x070c030c)}};
}

// Expand four consecutive E2M1 nibbles into two BF16 pairs.
struct BfPairs {
    unsigned lo, hi;
};
// Select either four-nibble sub-block directly from the packed word.
// Both halves share the same shift and use the sign bit even for zero.
template <bool Upper = false, bool IntegerDot = false> HM_INLINE BfPairs fp4_bf16(unsigned code) {
    unsigned u = perm(code >> 4, code, Upper ? 0x07030602 : 0x05010400);
    unsigned mag = u & 0x07070707;
    unsigned lo = perm(0xc0804000, 0xc0800000, mag);
    // An exponent offset of ten makes E4M3 * E2M1 an integer. Leave
    // both zeros untouched. The native FP4 bytes never change.
    unsigned hi = perm(IntegerDot ? 0x45454545 : 0x40404040,
                       IntegerDot ? 0x44444400 : 0x3f3f3f00, mag) | ((u & 0x08080808) << 4);
    return {perm(hi, lo, 0x05010400), perm(hi, lo, 0x07030602)};
}

// The smallest nonzero product is 2^-9 * 2^-1. WMMA can leave low
// fractional bits even when every product is integral. Remove them at
// the K32 boundary. Fold the inverse weight offset into the activation
// scale when quantizing the row, before sharing it across output columns.
HM_INLINE float mx_group_scale(float sx) { return sx * 0x1p-10f; }
HM_INLINE float mx_group_sum(float integer_dot, float adjusted_scale = mx_group_scale(1.f)) {
    return __builtin_rintf(integer_dot) * adjusted_scale;
}

// The low three bits index E4M3 subnormals. Normals only need a bias shift.
// Callers reject the two NaN encodings before consuming the result.
HM_INLINE unsigned fp8_bf16_pair(unsigned code) {
    unsigned a = code & 127, b = (code >> 8) & 127;
    unsigned lo = perm(0x60402000, 0xc0800000, code & 0x707);
    unsigned hi = perm(0x3c3c3c3c, 0x3b3b3b00, code & 0x707);
    unsigned sub = perm(hi, lo, 0x05010400);
    unsigned first = a < 8 ? sub & 0xffff : (a << 4) + 0x3c00;
    unsigned second = b < 8 ? sub >> 16 : (b << 4) + 0x3c00;
    return first | (second << 16) | ((code & 128) << 8) | ((code & 0x8000) << 16);
}

HM_INLINE BfPairs fp8_bf16x4(unsigned w) {
    // Each magnitude is below 128. Adding 120 sets the top bit of
    // precisely the normal bytes without carrying into another code.
    unsigned mag = w & 0x7f7f7f7f;
    unsigned normal = (((mag + 0x78787878) >> 7) & 0x01010101) * 255;
    unsigned sub = w & 0x07070707;
    unsigned lo = ((w << 4) & 0xf0f0f0f0 & normal) | (perm(0x60402000, 0xc0800000, sub) & ~normal);
    unsigned hi = ((((mag >> 4) & 0x07070707) + 0x3c3c3c3c) & normal) |
                  (perm(0x3c3c3c3c, 0x3b3b3b00, sub) & ~normal) | (w & 0x80808080);
    return {perm(hi, lo, 0x05010400), perm(hi, lo, 0x07030602)};
}

// The peak is clamped to at least 1e-4. Since 448 = 1.75 * 2^8, the
// scale exponent is peak's exponent minus eight, plus one above 1.75.
HM_INLINE float activation_scale(float peak) {
    return real(((bits(peak) + 0x1fffff) & 0x7f800000) - (8u << 23));
}
// Activation scales and their reciprocals are normal powers of two.
HM_INLINE float inverse_activation_scale(float s) {
    return real((254u << 23) - bits(s));
}

// Adding a power of two 20 exponents higher makes one FP32 ULP equal
// one E4M3 step. Clamp the exponent at -6 for the subnormal step of 2^-9.
HM_INLINE uint16_t round_e4m3(float x) {
    float mag = fabsf(x);
    unsigned exponent = bits(fmaxf(mag, 0x1p-6f)) & 0x7f800000;
    float bias = real(exponent + (20u << 23));
    return (bits((mag + bias) - bias) | (bits(x) & 0x80000000)) >> 16;
}

HM_INLINE float fp8(unsigned u) {
    unsigned m = u & 127;
    unsigned mag = m < 8 ? bits(float(m) * 0x1p-9f) : (m + 960) << 20;
    if (m == 127) mag = 0x7fc00000;
    return real(mag | (u & 128) << 24);
}

// Opt-in direct-feed index tag: (page << 9) | row-in-page. HM_PAGE_ROWS is
// 320, so nine row bits cover every latent slot in a page and the remaining
// twenty bits hold page numbers below 2^21.
enum : int32_t { HM_DIRECT_GROUP = 0x40000000, HM_DIRECT_ROW_MASK = 511 };
HM_INLINE int32_t direct_latent_index(unsigned page, unsigned rp) {
    return int32_t(HM_DIRECT_GROUP) | int32_t((page << 9) | rp);
}
HM_INLINE bool valid_latent_scale(unsigned code) { return code > 0 && code < 127; }

// Exact FP4 x E4M3 -> BF16 conversion of one 16-channel scale group, the
// same values unpack_latent_row and latent_value produce. `c` is a multiple
// of 16. Invalid scales fill 0x7fc0 and return false so the caller rejects.
struct LatentFragment {
    uint16_t v[16];
};
HM_INLINE bool decode_latent_fragment(const uint8_t *row, unsigned c, LatentFragment &out) {
    unsigned code = row[256u + (c >> 4)];
    if (!valid_latent_scale(code)) {
#ifdef __HIPCC__
#pragma unroll
#endif
        for (unsigned i = 0; i < 16; ++i) out.v[i] = 0x7fc0;
        return false;
    }
    float s = fp8(code);
    const uint8_t *src = row + (c >> 1);
#ifdef __HIPCC__
#pragma unroll
#endif
    for (unsigned i = 0; i < 8; ++i) {
        uint8_t byte = src[i];
        out.v[2 * i] = bf16(fp4(byte & 15u) * s);
        out.v[2 * i + 1] = bf16(fp4(byte >> 4) * s);
    }
    return true;
}

// E4M3 normals need an exponent bias adjustment. Subnormals fit the
// high-byte lookup exactly. The caller rejects both NaN encodings.
HM_INLINE unsigned fp8_pair(unsigned code) {
    unsigned a = code & 127, b = (code >> 8) & 127;
    unsigned sub = perm(0x23222120, 0x1e1c1800, code & 0x707);
    unsigned lo = a < 8 ? (sub & 255) << 8 : (a << 7) + 0x2000;
    unsigned hi = b < 8 ? (sub & 0xff00) : (b << 7) + 0x2000;
    return lo | (hi << 16) | ((code & 128) << 8) | ((code & 0x8000) << 16);
}

// Each masked byte is at most 127, so addition cannot carry between bytes.
// Only the NaN magnitudes set a high bit. OR the flags across a whole group.
HM_INLINE unsigned fp8_nan_flags(unsigned word) {
    return (word & 0x7f7f7f7fu) + 0x01010101u;
}

// Align E4M3 with the low four FP16 exponent bits. The bias difference
// scales by 2^-8, including subnormals. Normalize before the packed dot.
template <bool High> HM_INLINE unsigned fp8_fast_pair(unsigned word) {
    using Halves = _Float16 __attribute__((vector_size(4)));
    unsigned t = perm(0, word, High ? 0x030c020c : 0x010c000c);
    unsigned p = (t & 0x80008000u) | ((t & 0x7f007f00u) >> 1);
    Halves pair = __builtin_bit_cast(Halves, p) * Halves{256, 256};
    return __builtin_bit_cast(unsigned, pair);
}

// Finite inputs, saturating round-to-nearest-even. For subnormals the ULP
// at 2^14 is 2^-9, so a single FP32 add rounds to the E4M3 grid.
HM_INLINE uint8_t encode8(float x) {
    unsigned u = bits(x), m = u & 0x7fffffff;
    unsigned v = m < 0x3c800000 ? bits(real(m) + 0x1p14f) - bits(0x1p14f)
                                : ((m + 0x7ffff + ((m >> 20) & 1)) >> 20) - 960;
    return ((u >> 24) & 128) | (v > 126 ? 126 : v);
}
HM_INLINE uint8_t encode4(float x) {
    float a = fabsf(x);
    return ((bits(x) >> 28) & 8) | ((a > .25f) + (a >= .75f) + (a > 1.25f) + (a >= 1.75f) +
                                    (a > 2.5f) + (a >= 3.5f) + (a > 5.0f));
}

// Compensate for rounding in 1+exp(z), especially when it rounds to one.
// ROCm 7.2 log1pf extracts its exponent via FP64 on gfx1151.
HM_INLINE float softplus(float z) {
    if (z > 20.f) return z;
    float e = expf(z), t = 1.f + e;
    return log2f(t) * 0x1.62e43p-1f + (e - (t - 1.f)) / t;
}

HM_INLINE float swiglu(float gate, float up) {
    gate = fminf(gate, 10.0f);
    up = fmaxf(-10.0f, fminf(10.0f, up));
    return (gate / (1.0f + expf(-gate))) * up;
}

HM_INLINE float projected_swiglu(float gate, float up) {
    return swiglu(expand(bf16(gate)), expand(bf16(up)));
}

// Four signed, doubled E2M1 values from two bytes.
HM_INLINE unsigned index_bytes(unsigned x) {
    unsigned pair = (x & 255) | ((x & 0xff00) << 8);
    unsigned c = (pair & 0x000f000f) | ((pair & 0x00f000f0) << 4);
    unsigned mag = c & 0x07070707;
    unsigned sign = perm(0, 0xff00, (c >> 3) & 0x01010101);
    unsigned pos = perm(0x0c080604, 0x03020100, mag);
    unsigned neg = perm(0xf4f8fafc, 0xfdfeff00, mag);
    return (pos & ~sign) | (neg & sign);
}
// Rounded FP32 reciprocals of base^(i/32). Device powf on ROCm 7.2
// emits a double-precision exponent extraction. The CPU oracle checks all bins.
#ifdef __HIP_DEVICE_COMPILE__
static __device__ __constant__
#else
inline constexpr
#endif
    float rope_freq[2][32] = {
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
HM_INLINE float frequency(unsigned layer, unsigned pair) {
    float freq = rope_freq[layer >= 2][pair];
    float ramp = layer < 2 ? 0.f : fminf(1.f, fmaxf(0.f, (float(pair) - 15.f) / 10.f));
    return freq * (1.f - ramp) + (freq / 16.f) * ramp;
}
HM_INLINE float pool(float a, float b, float ga, float gb) {
    float m = fmaxf(ga, gb), wa = expf(ga - m), wb = expf(gb - m);
    return a * (wa / (wa + wb)) + b * (wb / (wa + wb));
}

HM_INLINE float reduce3(float a, float b, float c) {
    return (a + b) + c;
}
} // namespace hm
#undef HM_INLINE
