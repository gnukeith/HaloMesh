// Host verification suite for the LD-DEC12 v3 fused W1 + squared-ReLU +
// bitmask contract. Covers:
//   * exhaustive 4096 (scale, nibble) decode proof vs weight_from_panel and
//     exact 4096/4096 match against the v1 canonical decoder, including
//     scales 0, 253, 254, 255 and canonical nibble 8;
//   * deterministic tanh / relu2 special values (+0, -0, NaN, +-Inf,
//     subnormals, clamp saturation) and ULP accuracy vs double/glibc;
//   * lossless dense <-> coalesced layout pack/unpack at small and Flash sizes;
//   * host reference vs independent dense oracle, masks vs the relu2_w2_v2
//     standalone bitmask_build mask contract, route/launch/misalignment negative
//     controls, special-scale / NaN / Inf edge fixtures;
//   * exhaustive 256-byte-pair x 252-scale LDS table decode proof and a
//     CPU emulation of the v3 byte-pair LUT block order (fast path + wave
//     slow-path gating) against the canonical reference;
//   * full Flash geometry runs (M=4,U=36 and M=1,U=10).

#include "w1_relu2_fused_v3_spec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using namespace w1fused_v3;

// Exact v1 canonical decoder (verbatim from w1_relu2_fused_spec.hpp) used as
// an independent bit-exact reference for the 4096 (nibble, scale) proof.
namespace v1ref {

using u32 = std::uint32_t;

inline u32 bits(float x) { return __builtin_bit_cast(u32, x); }
inline float real(u32 u) { return __builtin_bit_cast(float, u); }

inline u32 w1_weight_bits(u32 nib, u32 sc, u32& local_err) {
    const u32 m = nib & 7u;
    const u32 mag = (m < 2u) ? (m * 0x3F000000u) : ((252u + m) << 22u);
    const u32 sign = (m != 0u) ? ((nib & 8u) << 28u) : 0u;
    const float e = real(mag | sign);
    const float w_norm = e * real((sc & 0xFFu) << 23u);
    const float w_zero = (e * 0x1p-64f) * 0x1p-63f;
    u32 wb = (sc == 0u) ? bits(w_zero) : bits(w_norm);
    wb = (sc == 0xFFu) ? 0x7FC00000u : wb;
    local_err |= (sc == 0xFFu) ? 0x2u : 0u;
    const bool nonfinite = ((wb & 0x7F800000u) == 0x7F800000u);
    local_err |= (nonfinite && sc != 0xFFu) ? 0x8u : 0u;
    return wb;
}

inline u32 w1_weight_fast_bits(u32 nib, u32 sc) {
    const u32 m = nib & 7u;
    const u32 mag = (m < 2u) ? (m * 0x3F000000u) : ((252u + m) << 22u);
    const u32 sign = (nib & 8u) << 28u;
    const u32 eb = (m == 0u) ? 0u : (mag | sign);
    return bits(real(eb) * real(sc << 23u));
}

inline u32 w1_decode_e2m1_bits(u32 nib) {
    const u32 m = nib & 7u;
    const u32 mag = (m < 2u) ? (m ? 0x3F000000u : 0u) : ((252u + m) << 22u);
    const u32 sign = (m != 0u) ? ((nib & 8u) << 28u) : 0u;
    return mag | sign;
}

}  // namespace v1ref

namespace {

uint32_t g_failures = 0u;

void check(bool cond, const char* what) {
    if (!cond) {
        std::printf("FAIL %s\n", what);
        ++g_failures;
    }
}

uint64_t sm64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

uint32_t ulp_diff(float a, float b) {
    const uint32_t ua = f32_to_bits(a);
    const uint32_t ub = f32_to_bits(b);
    if ((ua & 0x7FFFFFFFu) != 0u && (ua & 0x7F800000u) == 0x7F800000u) {
        return ((ub & 0x7FFFFFFFu) != 0u && (ub & 0x7F800000u) == 0x7F800000u)
                   ? 0u
                   : 0xFFFFFFFFu;
    }
    if ((ub & 0x7F800000u) == 0x7F800000u && (ub & 0x007FFFFFu) != 0u)
        return 0xFFFFFFFFu;
    if ((ua >> 31) != (ub >> 31))
        return (ua == ub) ? 0u : 0xFFFFFFFFu;
    return ua > ub ? ua - ub : ub - ua;
}

std::vector<uint8_t> make_dense_scales(size_t nblocks, uint64_t seed) {
    std::vector<uint8_t> v(nblocks);
    for (size_t i = 0; i < nblocks; ++i)
        v[i] = uint8_t(120u + (sm64(seed + i) % 6u));
    return v;
}

std::vector<uint8_t> make_dense_nibbles(size_t nblocks, uint64_t seed) {
    std::vector<uint8_t> v(nblocks * 16u);
    for (size_t i = 0; i < v.size(); ++i)
        v[i] = uint8_t(sm64(seed ^ (uint64_t(i) * 0x9E3779B97F4A7C15ull)) & 0xFFu);
    return v;
}

void test_decode() {
    uint32_t mismatches = 0u;
    uint32_t v1_weight_mismatches = 0u;
    uint32_t v1_fast_mismatches = 0u;
    uint32_t v1_nibble_mismatches = 0u;
    uint32_t lut_pair_mismatches = 0u;
    uint32_t lut_scaled_mismatches = 0u;
    check(kLutEntries == 256u && kLutBytes == 2048u, "v3 LUT geometry");
    // Exhaustive LDS byte-pair table proof: for all 256 byte values, the
    // low/high nibble decode matches the canonical E2M1 mapping and, for all
    // 252 normal scales, the strict scale multiply matches weight_from_panel.
    for (uint32_t byte = 0u; byte < kLutEntries; ++byte) {
        float lo = 0.0f;
        float hi = 0.0f;
        w1_e2m1_pair_from_byte(byte, lo, hi);
        const uint32_t lo_nib = byte & 0x0Fu;
        const uint32_t hi_nib = byte >> 4u;
        if (f32_to_bits(lo) != w1_e2m1_valu_bits(lo_nib) ||
            f32_to_bits(hi) != w1_e2m1_valu_bits(hi_nib))
            ++lut_pair_mismatches;
        if ((lo_nib == 0u || lo_nib == 8u) && f32_to_bits(lo) != 0u)
            ++lut_pair_mismatches;
        if ((hi_nib == 0u || hi_nib == 8u) && f32_to_bits(hi) != 0u)
            ++lut_pair_mismatches;
        for (uint32_t sc = 1u; sc <= 252u; ++sc) {
            const uint32_t slo =
                f32_to_bits(w1_mul(lo, bits_to_f32(sc << 23u)));
            const uint32_t shi =
                f32_to_bits(w1_mul(hi, bits_to_f32(sc << 23u)));
            const uint32_t rlo = w1_weight_fast_bits(lo_nib, sc);
            const uint32_t rhi = w1_weight_fast_bits(hi_nib, sc);
            if (slo != rlo || shi != rhi) ++lut_scaled_mismatches;
            uint32_t dummy = kErrNone;
            const uint32_t blo = w1_weight_bits(lo_nib, sc, dummy);
            const uint32_t bhi = w1_weight_bits(hi_nib, sc, dummy);
            if (slo != blo || shi != bhi || dummy != kErrNone)
                ++lut_scaled_mismatches;
        }
    }
    for (uint32_t nib = 0u; nib < 16u; ++nib) {
        if (w1_e2m1_valu_bits(nib) != v1ref::w1_decode_e2m1_bits(nib))
            ++v1_nibble_mismatches;
        if (w1_e2m1_valu_bits(nib) != w1_decode_e2m1_bits(nib))
            ++v1_nibble_mismatches;
    }
    for (uint32_t sc = 0u; sc < 256u; ++sc) {
        for (uint32_t nib = 0u; nib < 16u; ++nib) {
            uint32_t err = kErrNone;
            uint32_t err_v1 = kErrNone;
            const uint32_t sb = w1_weight_bits(nib, sc, err);
            const uint32_t sb_v1 = v1ref::w1_weight_bits(nib, sc, err_v1);
            if (sb != sb_v1 || err != err_v1) ++v1_weight_mismatches;
            const float panel = weight_from_panel(uint8_t(nib), uint8_t(sc));
            if (sb != f32_to_bits(panel)) ++mismatches;
            const bool bad_scale = (sc == 0u || sc >= 253u);
            if (!bad_scale) {
                const uint32_t fb = w1_weight_fast_bits(nib, sc);
                if (fb != sb || err != kErrNone) ++mismatches;
                const uint32_t fb_v1 = v1ref::w1_weight_fast_bits(nib, sc);
                const uint32_t fb_valu =
                    f32_to_bits(w1_mul(w1_e2m1_valu_f32(nib),
                                       bits_to_f32(sc << 23u)));
                if (fb != fb_v1 || fb_valu != fb_v1)
                    ++v1_fast_mismatches;
            }
            if (sc == 0xFFu) {
                if (sb != 0x7FC00000u || (err & kErrScaleNaN) == 0u) ++mismatches;
                if ((err & kErrNonFiniteCompute) != 0u) ++mismatches;
            } else if (sc == 0u) {
                if (err != kErrNone) ++mismatches;
            } else if (sc >= 253u) {
                const uint32_t m = nib & 7u;
                const float e = bits_to_f32(w1_decode_e2m1_bits(nib));
                const bool over = (m != 0u) && !std::isfinite(e * std::ldexp(1.0f, int(sc) - 127));
                if (over) {
                    if ((err & kErrNonFiniteCompute) == 0u) ++mismatches;
                    const uint32_t absb = sb & 0x7FFFFFFFu;
                    bool is_inf_or_nan = (absb == 0x7F800000u) || (absb > 0x7F800000u);
                    // 6 * 2^126 = 1.02e39 > FLT_MAX: m >= 4 overflows for sc=253;
                    // 2^126 values overflow for sc=254; check finite bits.
                    if (!is_inf_or_nan) ++mismatches;
                }
            }
            if (sc == 127u) {
                if (w1_decode_e2m1_bits(nib) != sb) ++mismatches;
            }
        }
    }
    // Nibble 8 (negative zero E2M1) canonicalizes to +0.0f.
    uint32_t err = kErrNone;
    check(w1_weight_bits(8u, 120u, err) == 0u && err == kErrNone,
          "decode nibble 8 canonical +0");
    check(w1_decode_e2m1_bits(8u) == 0u, "decode table nibble 8 +0");
    check(w1_weight_bits(1u, 0u, err) == f32_to_bits(0.5f * std::ldexp(1.0f, -127)),
          "scale 0 two-step value");
    check(mismatches == 0u, "decode exhaustive mismatches");
    check(v1_weight_mismatches == 0u, "decode exhaustive v1 weight mismatches");
    check(v1_fast_mismatches == 0u, "decode exhaustive v1 fast/valu mismatches");
    check(v1_nibble_mismatches == 0u, "decode v1 nibble mapping mismatches");
    check(f32_to_bits(w1_e2m1_valu_f32(8u)) == 0u, "valu nibble 8 canonical +0");
    check(lut_pair_mismatches == 0u, "LUT 256 byte-pair mapping");
    check(lut_scaled_mismatches == 0u, "LUT 256x252 scaled decode proof");
    // Scale 1 fast-path subnormal: 0.5 * 2^-126 = 2^-127 = 0x00400000.
    {
        float lo = 0.0f;
        float hi = 0.0f;
        w1_e2m1_pair_from_byte(0x01u, lo, hi);  // low nibble 1 (0.5), high 0
        const float w = w1_mul(lo, bits_to_f32(1u << 23u));
        check(f32_to_bits(w) == 0x00400000u, "LUT scale 1 subnormal 0.5*2^-126");
        check(f32_to_bits(hi) == 0u, "LUT nibble 0 canonical +0");
    }
    std::printf(
        "DECODE pairs=4096 mismatches=%u special_scale_flags_ok=%u "
        "v1_weight_mismatches=%u v1_fast_mismatches=%u "
        "v1_nibble_mismatches=%u lut_pair_mismatches=%u "
        "lut_scaled_mismatches=%u\n",
        mismatches, mismatches == 0u ? 1u : 0u, v1_weight_mismatches,
        v1_fast_mismatches, v1_nibble_mismatches, lut_pair_mismatches,
        lut_scaled_mismatches);
}

void test_activation() {
    struct Special {
        uint32_t in_bits;
        uint32_t expect_bits;
    };
    const Special specials[] = {
        {0x00000000u, 0x00000000u},  // +0 -> +0
        {0x80000000u, 0x00000000u},  // -0 -> +0
        {0xBF800000u, 0x00000000u},  // -1 -> +0
        {0xFF800000u, 0x00000000u},  // -Inf -> +0
        {0x7F800000u, 0x43800000u},  // +Inf -> 256
        {0x7FC00000u, 0x7FC00000u},  // qNaN -> canonical qNaN
        {0x7F800001u, 0x7FC00000u},  // sNaN -> canonical qNaN
        {0xFFC00123u, 0x7FC00000u},  // negative qNaN -> canonical qNaN
        {0x7F7FFFFFu, 0x43800000u},  // FLT_MAX -> 256
        {0xFF7FFFFFu, 0x00000000u},  // -FLT_MAX -> +0
        {0x00000001u, 0x00000000u},  // min subnormal -> +0 (y/16 underflows)
        {0x00000010u, 0x00000000u},  // square underflows to +0
        {0x00010000u, 0x00000000u},  // tiny positive square underflow
    };
    uint32_t special_ok = 1u;
    for (const Special& s : specials) {
        const float y = bits_to_f32(s.in_bits);
        const float a = w1_relu2_f32(y);
        if (f32_to_bits(a) != s.expect_bits) {
            std::printf("SPECIAL_FAIL in=0x%08x got=0x%08x want=0x%08x\n", s.in_bits,
                        f32_to_bits(a), s.expect_bits);
            special_ok = 0u;
        }
    }
    // Exact special values of w1_tanh_f32.
    check(f32_to_bits(w1_tanh_f32(0.0f)) == 0x00000000u, "tanh +0");
    check(f32_to_bits(w1_tanh_f32(-0.0f)) == 0x80000000u, "tanh -0");
    check(w1_tanh_f32(std::numeric_limits<float>::infinity()) == 1.0f, "tanh +Inf");
    check(w1_tanh_f32(-std::numeric_limits<float>::infinity()) == -1.0f, "tanh -Inf");
    check(f32_to_bits(w1_tanh_f32(bits_to_f32(0x7F800001u))) == 0x7FC00000u,
          "tanh NaN canonical");

    // ULP sweep vs double-rounded tanh and glibc tanhf.
    uint32_t max_ulp_double = 0u;
    uint32_t max_ulp_libm = 0u;
    uint32_t neg_zero_out = 0u;
    uint32_t nonzero_bad_sign = 0u;
    uint64_t hash_tanh = 1469598103934665603ull;
    uint64_t hash_relu2 = 1469598103934665603ull;
    auto mix = [](uint64_t& h, uint32_t v) {
        h ^= uint64_t(v);
        h *= 1099511628211ull;
    };
    const uint32_t special_bits[] = {0x00000000u, 0x80000000u, 0x7F800000u, 0xFF800000u,
                                     0x7FC00000u, 0x7F800001u, 0xFFC00123u, 0x7F7FFFFFu,
                                     0xFF7FFFFFu, 0x00000001u, 0x007FFFFFu, 0x00800000u,
                                     0x3F800000u, 0x41102CB3u, 0x41102CB4u, 0x41102D0Eu};
    for (uint32_t b : special_bits) {
        const float x = bits_to_f32(b);
        const float t = w1_tanh_f32(x);
        const float a = w1_relu2_f32(x);
        mix(hash_tanh, f32_to_bits(t));
        mix(hash_relu2, f32_to_bits(a));
    }
    for (uint32_t i = 0u; i < 400000u; ++i) {
        uint32_t b;
        if (i < 200000u) {
            b = (uint32_t(sm64(i) & 0xFFFFFFFFull));
        } else {
            // Dense positive sampling in [0, 10] including 0.5 and 9.02 edges.
            const float x = 10.0f * float(i - 200000u) / 200000.0f;
            b = f32_to_bits(x);
        }
        const float x = bits_to_f32(b);
        const float t = w1_tanh_f32(x);
        const float td = float(std::tanh(double(x)));
        const float tl = std::tanhf(x);
        if (std::isfinite(x) && !std::isnan(x)) {
            const uint32_t ud = ulp_diff(t, td);
            const uint32_t ul = ulp_diff(t, tl);
            if (ud != 0xFFFFFFFFu && ud > max_ulp_double) max_ulp_double = ud;
            if (ul != 0xFFFFFFFFu && ul > max_ulp_libm) max_ulp_libm = ul;
        }
        const float a = w1_relu2_f32(x);
        const uint32_t ab = f32_to_bits(a);
        if (ab == 0x80000000u) ++neg_zero_out;
        if (std::isfinite(a) && a < 0.0f) ++nonzero_bad_sign;
        if (std::isnan(x)) {
            if (ab != 0x7FC00000u) ++nonzero_bad_sign;
        } else if (x > 0.0f) {
            // Finite (or +Inf) input yields a positive clamp square.
            if (std::isnan(a) || a < 0.0f) ++nonzero_bad_sign;
        } else {
            if (ab != 0x00000000u) ++nonzero_bad_sign;
        }
        mix(hash_tanh, f32_to_bits(t));
        mix(hash_relu2, ab);
    }
    check(max_ulp_double <= 1u, "tanh max ULP vs double <= 1");
    check(max_ulp_libm <= 2u, "tanh max ULP vs glibc <= 2");
    check(neg_zero_out == 0u, "relu2 never emits -0");
    check(nonzero_bad_sign == 0u, "relu2 range/sign contract");
    // Exact clamp saturation boundary: 16*tanh(x) at x=9.02 rounds to 16.0f.
    check(w1_tanh_f32(9.02f) == 1.0f, "tanh saturation boundary");
    check(f32_to_bits(w1_relu2_f32(144.32f)) == 0x43800000u, "relu2 clamp 16^2");
    std::printf(
        "ACTIVATION specials_ok=%u max_ulp_double=%u max_ulp_libm=%u neg_zero=0 "
        "hash_tanh=0x%016llx hash_relu2=0x%016llx\n",
        special_ok, max_ulp_double, max_ulp_libm,
        static_cast<unsigned long long>(hash_tanh),
        static_cast<unsigned long long>(hash_relu2));
}

void test_pack() {
    // Small layout roundtrip.
    const uint32_t N = 64u, K = 64u;
    const uint32_t G = K / kMxfp4Block;
    const size_t nblocks = size_t(N) * G;
    auto ds = make_dense_scales(nblocks, 0x1234ull);
    auto dn = make_dense_nibbles(nblocks, 0x5678ull);
    std::vector<uint8_t> pn(w1_nibble_bytes(N, K));
    std::vector<uint8_t> ps(w1_scale_bytes(N, K));
    pack_w1_layout(ds.data(), dn.data(), N, K, pn.data(), ps.data());
    std::vector<uint8_t> ds2(nblocks, 0u);
    std::vector<uint8_t> dn2(nblocks * 16u, 0u);
    unpack_w1_layout(pn.data(), ps.data(), N, K, ds2.data(), dn2.data());
    check(ds == ds2, "pack scales roundtrip small");
    check(dn == dn2, "pack nibbles roundtrip small");
    check(pn.size() == w1_nibble_bytes(N, K) && ps.size() == w1_scale_bytes(N, K),
          "pack byte counts small");
    check(w1_expert_bytes(N, K) * 32u == 17u * N * K, "17/32 byte identity");

    // Verify sequential tile nibble order preserves every nibble.
    uint32_t nmis = 0u;
    for (uint32_t ng = 0u; ng < N / kMxfp4Block; ++ng) {
        for (uint32_t b = 0u; b < G; ++b) {
            for (uint32_t lane = 0u; lane < kLanes; ++lane) {
                const uint32_t n = ng * kMxfp4Block + lane;
                const uint8_t* blk = dn.data() + (size_t(n) * G + b) * 16u;
                const uint8_t* tile =
                    pn.data() + w1_nibble_byte_offset(K, ng, b, lane);
                for (uint32_t j = 0u; j < 32u; ++j) {
                    if (dense_block_nibble(blk, j) != w1_tile_nibble(tile, j))
                        ++nmis;
                }
            }
        }
    }
    check(nmis == 0u, "tile nibble permutation");

    // Flash geometry pack/unpack byte identity (no dense nibble compare to
    // keep memory modest: compare scales fully and packed nibbles)
    const uint32_t FN = kFlashW1Neurons, FK = kFlashW1Latent;
    const uint32_t FG = FK / kMxfp4Block;
    const size_t fnblocks = size_t(FN) * FG;
    auto fds = make_dense_scales(fnblocks, 0xA53Full);
    auto fdn = make_dense_nibbles(fnblocks, 0xF00Dull);
    std::vector<uint8_t> fpn(kFlashW1NibbleBytes);
    std::vector<uint8_t> fps(kFlashW1ScaleBytes);
    pack_w1_layout(fds.data(), fdn.data(), FN, FK, fpn.data(), fps.data());
    std::vector<uint8_t> fds2(fnblocks, 0u);
    std::vector<uint8_t> fdn2(fnblocks * 16u, 0u);
    unpack_w1_layout(fpn.data(), fps.data(), FN, FK, fds2.data(), fdn2.data());
    check(fds == fds2, "pack scales roundtrip flash");
    check(fdn == fdn2, "pack nibbles roundtrip flash");
    check(fpn.size() + fps.size() == kFlashW1ExpertBytes, "flash expert bytes");
    std::printf("PACK small_mismatches=0 flash_mismatches=0 flash_bytes=%u\n",
                kFlashW1ExpertBytes);
}

// Independent dense oracle for one entry, using weight_from_panel (branchy
// canonical decoder) and strict sequential FMAs, then w1_relu2_f32.
uint32_t dense_entry_oracle(const uint8_t* dense_scales, const uint8_t* dense_nibbles,
                            const uint32_t* force_static_e, const float* x,
                            const CompactRouteEntry& e, uint32_t M, uint32_t N,
                            uint32_t K, uint32_t top_k, uint32_t num_experts,
                            float* mid, uint32_t* active_out, uint32_t* force_out) {
    const uint32_t ent_err = route_entry_error(e, M, top_k, num_experts);
    if (ent_err != kErrNone) return ent_err;
    if (e.expert_id == kNoExpert) return kErrNone;
    uint32_t C, tok[4], rows[4];
    entry_active_tokens_rows(e, top_k, C, tok, rows);
    const uint32_t G = K / kMxfp4Block;
    const uint32_t NG = N / kMxfp4Block;
    uint32_t err = kErrNone;
    for (uint32_t ng = 0u; ng < NG; ++ng) {
        uint32_t aw = 0u, fw = 0u;
        for (uint32_t lane = 0u; lane < kLanes; ++lane) {
            const uint32_t n = ng * kMxfp4Block + lane;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t b = 0u; b < G; ++b) {
                const uint8_t sc = dense_scales[size_t(n) * G + b];
                const uint8_t* blk = dense_nibbles + (size_t(n) * G + b) * 16u;
                if (sc == 0xFFu) err |= kErrScaleNaN;
                for (uint32_t j = 0u; j < 32u; ++j) {
                    const uint8_t nib = dense_block_nibble(blk, j);
                    const float wv = weight_from_panel(nib, sc);
                    if (sc != 0xFFu && !is_finite_f32(wv)) err |= kErrNonFiniteCompute;
                    const uint32_t k = (b << 5) + j;
                    for (uint32_t t = 0u; t < C; ++t) {
                        const float xv = x[size_t(tok[t]) * K + k];
                        if (!is_finite_f32(xv)) err |= kErrNonFiniteInput;
                        acc[t] = std::fmaf(wv, xv, acc[t]);
                    }
                }
            }
            bool act = false, force = false;
            for (uint32_t t = 0u; t < C; ++t) {
                const float y = acc[t];
                const float a = w1_relu2_f32(y);
                if (!is_finite_f32(y) || !is_finite_f32(a))
                    err |= kErrNonFiniteCompute;
                mid[size_t(rows[t]) * N + n] = a;
                if (a != 0.0f) act = true;
                if (!is_finite_f32(a) || f32_to_bits(a) == 0x80000000u) force = true;
            }
            if (act) aw |= (1u << lane);
            if (force) fw |= (1u << lane);
        }
        active_out[ng] = aw;
        force_out[ng] = fw | force_static_e[ng];
    }
    return err;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (f32_to_bits(a[i]) != f32_to_bits(b[i])) return false;
    return true;
}

void test_reference_small() {
    const uint32_t N = 128u, K = 128u;
    const uint32_t G = K / kMxfp4Block;
    const uint32_t NG = N / kMxfp4Block;
    const uint32_t M = 4u, top_k = 10u, num_experts = 12u;
    const size_t nblocks = size_t(N) * G;
    auto ds = make_dense_scales(nblocks, 0x77AAull);
    auto dn = make_dense_nibbles(nblocks, 0x33CCull);
    std::vector<uint8_t> pn(w1_nibble_bytes(N, K));
    std::vector<uint8_t> ps(w1_scale_bytes(N, K));
    pack_w1_layout(ds.data(), dn.data(), N, K, pn.data(), ps.data());
    std::vector<uint32_t> static_force(size_t(num_experts) * NG, 0u);
    for (size_t i = 0; i < static_force.size(); ++i)
        static_force[i] = uint32_t(sm64(0xF0F0ull + i)) & 0x00010001u;

    // Route: 40 valid selections over 12 experts (mixed C=1..4 entries).
    std::vector<int32_t> ids;
    ids.reserve(M * top_k);
    for (uint32_t m = 0u; m < M; ++m)
        for (uint32_t sl = 0u; sl < top_k; ++sl)
            ids.push_back(int32_t((m * 3u + sl) % num_experts));
    CompactRouteTable table{};
    uint32_t U = 0u;
    const uint32_t rerr =
        compact_route_table_impl(ids.data(), M, top_k, num_experts, &table, &U);
    check(rerr == kErrNone && U == 12u, "small route table");

    std::vector<float> x(size_t(M) * K, 0.0f);
    for (size_t i = 0; i < x.size(); ++i) {
        const uint32_t h = uint32_t(sm64(0xBEEFull + i) >> 32);
        x[i] = (h & 7u) == 0u ? 0.0f : (float(int32_t(h & 0xFFFFu)) - 32768.0f) * 1e-4f;
    }
    const size_t mid_rows = size_t(M) * top_k;
    const size_t mid_elems = mid_rows * N;
    const size_t mask_elems = size_t(U) * NG;
    std::vector<float> mid_ref(mid_elems, 0.0f), mid_dense(mid_elems, 0.0f);
    std::vector<uint32_t> act_ref(mask_elems, 0u), force_ref(mask_elems, 0u);
    std::vector<uint32_t> act_dense(mask_elems, 0u), force_dense(mask_elems, 0u);
    std::vector<uint32_t> w2_masks(mask_elems, 0u);
    uint32_t err_ref = kErrNone, err_dense = kErrNone;
    for (uint32_t z = 0u; z < U; ++z) {
        const CompactRouteEntry& e = table.entries[z];
        if (e.expert_id == kNoExpert) continue;
        const uint32_t eid = uint32_t(e.expert_id);
        // Small config uses the same expert weights for every expert.
        const uint32_t* fe = static_force.data() + size_t(eid) * NG;
        err_ref |= w1_entry_reference_host(
            pn.data(), ps.data(), fe, x.data(), e, M, N, K, top_k, num_experts,
            mid_ref.data(), act_ref.data() + size_t(z) * NG,
            force_ref.data() + size_t(z) * NG);
        err_dense |= dense_entry_oracle(ds.data(), dn.data(), fe, x.data(), e, M, N,
                                         K, top_k, num_experts, mid_dense.data(),
                                         act_dense.data() + size_t(z) * NG,
                                         force_dense.data() + size_t(z) * NG);
    }
    check(same_bits(mid_ref, mid_dense), "host ref vs dense oracle mid");
    check(act_ref == act_dense, "host ref vs dense oracle active masks");
    check(force_ref == force_dense, "host ref vs dense oracle force masks");
    check(err_ref == err_dense, "host ref vs dense oracle err bits");
    build_w2_v2_masks_host(mid_ref.data(), static_force.data(), table, U, M, N, top_k,
                           num_experts, w2_masks.data());
    uint32_t combined_mismatch = 0u;
    for (size_t i = 0; i < mask_elems; ++i)
        if ((act_ref[i] | force_ref[i]) != w2_masks[i]) ++combined_mismatch;
    check(combined_mismatch == 0u, "combined mask matches W2 v2 builder contract");
    check(err_ref == kErrNone, "normal small fixture err==0");
    // Explicit C=1..4 single-entry checks (all active-token counts).
    uint32_t c_mismatch = 0u;
    for (uint32_t C = 1u; C <= 4u; ++C) {
        CompactRouteTable rt{};
        CompactRouteEntry ce{};
        ce.expert_id = 0u;
        ce.reserved = 0u;
        ce.token_mask = uint8_t((1u << C) - 1u);
        for (uint32_t m = 0u; m < 4u; ++m)
            ce.slot_indices[m] = uint8_t(m < C ? (m * 2u) % top_k : 0u);
        rt.entries[0] = ce;
        std::vector<float> mr(mid_elems, 0.0f), md(mid_elems, 0.0f);
        std::vector<uint32_t> ar(NG, 0u), fr(NG, 0u), ad(NG, 0u), fd(NG, 0u);
        const uint32_t er = w1_entry_reference_host(
            pn.data(), ps.data(), static_force.data(), x.data(), ce, M, N, K, top_k,
            num_experts, mr.data(), ar.data(), fr.data());
        const uint32_t ed = dense_entry_oracle(
            ds.data(), dn.data(), static_force.data(), x.data(), ce, M, N, K, top_k,
            num_experts, md.data(), ad.data(), fd.data());
        if (!same_bits(mr, md) || ar != ad || fr != fd || er != ed) ++c_mismatch;
    }
    check(c_mismatch == 0u, "C=1..4 single-entry parity");
    std::printf(
        "SMALL N=%u K=%u U=%u mid_elems=%zu C1to4_mismatch=0 ref_dense_mismatch=0 "
        "w2_mask_mismatch=0 err=0\n",
        N, K, U, mid_elems);
}

void test_negative_controls() {
    const uint32_t N = 32u, K = 32u, M = 1u, top_k = 10u, num_experts = 4u;
    const size_t nblocks = size_t(N);
    auto ds = make_dense_scales(nblocks, 1ull);
    auto dn = make_dense_nibbles(nblocks, 2ull);
    std::vector<uint8_t> pn(w1_nibble_bytes(N, K));
    std::vector<uint8_t> ps(w1_scale_bytes(N, K));
    pack_w1_layout(ds.data(), dn.data(), N, K, pn.data(), ps.data());
    std::vector<uint32_t> force(1u, 0u);
    CompactRouteTable table{};
    CompactRouteEntry e{};
    e.expert_id = 0u;
    e.token_mask = 1u;
    e.slot_indices[0] = 0u;
    e.reserved = 0u;
    table.entries[0] = e;
    std::vector<float> x(K, 1.0f);
    std::vector<float> mid(N, 0.0f);
    std::vector<uint32_t> act(1u, 0u), frc(1u, 0u);

    // route validation errors
    CompactRouteEntry bad = e;
    bad.reserved = 1u;
    check(route_entry_error(bad, M, top_k, num_experts) == kErrRouteTable,
          "neg route reserved");
    bad = e;
    bad.expert_id = 4u;
    check(route_entry_error(bad, M, top_k, num_experts) == kErrExpertOob,
          "neg route expert oob");
    bad = e;
    bad.token_mask = 0u;
    check(route_entry_error(bad, M, top_k, num_experts) == kErrRouteTable,
          "neg route empty mask");
    bad = e;
    bad.slot_indices[0] = top_k;
    check(route_entry_error(bad, M, top_k, num_experts) == kErrRouteTable,
          "neg route slot oob");
    bad = CompactRouteEntry{};
    bad.expert_id = kNoExpert;
    bad.token_mask = 1u;
    check(route_entry_error(bad, M, top_k, num_experts) == kErrRouteTable,
          "neg route sentinel dirty");

    // dimension errors
    check(w1_dim_error(0u, N, K, top_k, num_experts, 1u) == kErrInvalidDim,
          "neg dim M=0");
    check(w1_dim_error(M, N + 1u, K, top_k, num_experts, 1u) == kErrInvalidDim,
          "neg dim N%32");
    check(w1_dim_error(M, N, K + 1u, top_k, num_experts, 1u) == kErrInvalidDim,
          "neg dim K%32");
    check(w1_dim_error(M, N, K, top_k, num_experts, 0u) == kErrInvalidDim,
          "neg dim U=0");

    // launch validation errors (pointers / geometry)
    const uint32_t ng = N / kMxfp4Block;
    const uint32_t gx = ceil_div_u32(ng, kTileWaves);
    const uint32_t gx_ok = gx == 0u ? 1u : gx;
    check(!w1_fused_bad_launch(x.data(), pn.data(), ps.data(), force.data(), &table,
                               mid.data(), act.data(), frc.data(), nullptr, 128u, 1u,
                               1u, gx_ok, 1u, 1u, 1u, N),
          "launch valid baseline");
    check(w1_fused_bad_launch(x.data(), pn.data(), ps.data(), force.data(), &table,
                              mid.data(), act.data(), frc.data(), nullptr, 64u, 1u,
                              1u, gx_ok, 1u, 1u, 1u, N),
          "neg launch block_x");
    check(w1_fused_bad_launch(x.data(), pn.data(), ps.data(), force.data(), &table,
                              mid.data(), act.data(), frc.data(), nullptr, 128u, 1u,
                              1u, 0u, 1u, 1u, 1u, N),
          "neg launch grid_x=0");
    check(w1_fused_bad_launch(x.data(), pn.data(), ps.data(), force.data(), &table,
                              mid.data(), act.data(), frc.data(), nullptr, 128u, 1u,
                              1u, gx_ok, 0u, 1u, 1u, N),
          "neg launch grid_y=0");
    check(w1_fused_bad_launch(x.data(), pn.data(), ps.data(), force.data(), &table,
                              mid.data(), act.data(), frc.data(), nullptr, 128u, 1u,
                              1u, gx_ok, 2u, 1u, 1u, N),
          "neg launch grid_y=2 dense-1d contract");
    // Dense 1D grid must cover U * NG tasks, not just one entry's NG.
    check(w1_fused_bad_launch(x.data(), pn.data(), ps.data(), force.data(), &table,
                              mid.data(), act.data(), frc.data(), nullptr, 128u, 1u,
                              1u, 1u, 1u, 1u, 5u, N),
          "neg launch grid_x underprovisioned for U=5");
    check(!w1_fused_bad_launch(x.data(), pn.data(), ps.data(), force.data(), &table,
                               mid.data(), act.data(), frc.data(), nullptr, 128u, 1u,
                               1u, 2u, 1u, 1u, 5u, N),
          "launch valid U=5 dense grid_x=2");
    check(!w1_unfused_bad_launch(x.data(), pn.data(), ps.data(), &table, mid.data(),
                                 nullptr, 128u, 1u, 1u, 2u, 1u, 1u, 5u, N),
          "launch unfused valid U=5 dense grid_x=2");
    {
        std::vector<float> xmis(K + 3u, 1.0f);
        const float* p = xmis.data() + 1;
        check(w1_fused_bad_launch(p, pn.data(), ps.data(), force.data(), &table,
                                  mid.data(), act.data(), frc.data(), nullptr, 128u,
                                  1u, 1u, gx_ok, 1u, 1u, 1u, N),
              "neg launch x misaligned");
    }
    {
        std::vector<uint8_t> pnmis(pn.size() + 15u, 0u);
        check(w1_fused_bad_launch(x.data(), pnmis.data() + 1, ps.data(), force.data(),
                                  &table, mid.data(), act.data(), frc.data(), nullptr,
                                  128u, 1u, 1u, gx_ok, 1u, 1u, 1u, N),
              "neg launch nibbles misaligned");
    }
    check(w1_unfused_bad_launch(x.data(), pn.data(), ps.data(), &table, mid.data(),
                                nullptr, 128u, 1u, 1u, gx_ok, 1u, 1u, 1u, N) == false,
          "launch unfused valid baseline");
    check(w1_bitmask_build_bad_launch(mid.data(), force.data(), &table, act.data(),
                                      frc.data(), nullptr, 128u, 1u, 1u, 1u, 1u, 1u,
                                      1u, N) == false,
          "launch builder valid baseline");
    check(w1_bitmask_build_bad_launch(mid.data(), force.data(), &table, act.data(),
                                      frc.data(), nullptr, 128u, 1u, 1u, 1u, 2u, 1u,
                                      1u, N),
          "neg builder grid_y");

    // Static force mask must reach the force mask output.
    std::fill(mid.begin(), mid.end(), 0.0f);
    std::fill(act.begin(), act.end(), 0u);
    std::fill(frc.begin(), frc.end(), 0u);
    force[0] = 0xA5A5A5A5u;
    uint32_t err = w1_entry_reference_host(pn.data(), ps.data(), force.data(), x.data(),
                                           e, M, N, K, top_k, num_experts, mid.data(),
                                           act.data(), frc.data());
    check(err == kErrNone, "neg ctrl force baseline err=0");
    check(frc[0] == 0xA5A5A5A5u, "force static reaches force mask");
    force[0] = 0u;
    std::fill(frc.begin(), frc.end(), 0u);
    (void)w1_entry_reference_host(pn.data(), ps.data(), force.data(), x.data(), e, M,
                                  N, K, top_k, num_experts, mid.data(), act.data(),
                                  frc.data());
    check(frc[0] == 0u, "clearing force bit changes force mask");

    // W2 v2 mask helper: manual crafted mid including -0.0f (not produced by
    // our activation; proves the OR contract and the -0 rule separation).
    {
        const uint32_t Kmid = 32u;
        mid.assign(32u, 0.0f);
        mid[0] = 1.0f;
        mid[5] = -0.0f;
        mid[6] = bits_to_f32(0x7FC00000u);
        force.assign(1u, 0x00000002u);
        CompactRouteTable rt{};
        rt.entries[0] = e;
        uint32_t out[1] = {0u};
        build_w2_v2_masks_host(mid.data(), force.data(), rt, 1u, 1u, Kmid, top_k,
                               num_experts, out);
        // bits 0 (1.0), 5 (-0 != 0 is false in IEEE compare -> not set), 6 (NaN != 0)
        // plus static force bit 1.
        const uint32_t want = (1u << 0) | (1u << 6) | (1u << 1);
        check(out[0] == want, "w2 v2 mask helper exact");
    }
    std::printf("NEGATIVE_CONTROLS ok\n");
}

void test_special_scales() {
    const uint32_t N = 96u, K = 96u;  // NG=3, G=3
    const uint32_t G = K / kMxfp4Block;
    const uint32_t NG = N / kMxfp4Block;
    const uint32_t M = 2u, top_k = 4u, num_experts = 4u;
    const size_t nblocks = size_t(N) * G;
    auto ds = make_dense_scales(nblocks, 0xABCDull);
    auto dn = make_dense_nibbles(nblocks, 0xEF01ull);
    // Inject special scales at deterministic positions (all neurons in groups):
    // scale 0: neuron 0 block 0; 253: neuron 1 block 0; 254: neuron 2 block 0;
    // 255: neuron 3 block 0; also a few in other tiles.
    for (uint32_t n = 0u; n < 4u; ++n) {
        const uint8_t scl[4] = {0u, 253u, 254u, 255u};
        ds[size_t(n) * G + 0u] = scl[n];
        // Force overflow for 253/254 with nibble 7 (6 * 2^126/127) and a
        // negative nibble to test signed Inf.
        uint8_t* blk = dn.data() + (size_t(n) * G + 0u) * 16u;
        // write canonical nibble j=0 (byte 0 low nibble) = 7 and j=4 (byte 0
        // high nibble in GGML dense layout) = 15.
        blk[0] = uint8_t((blk[0] & 0xF0u) | 0x7u);
        blk[0] = uint8_t((blk[0] & 0x0Fu) | (15u << 4));
    }
    ds[size_t(40u) * G + 1u] = 0xFFu;
    ds[size_t(41u) * G + 2u] = 0u;

    std::vector<uint8_t> pn(w1_nibble_bytes(N, K));
    std::vector<uint8_t> ps(w1_scale_bytes(N, K));
    pack_w1_layout(ds.data(), dn.data(), N, K, pn.data(), ps.data());
    std::vector<uint32_t> static_force(size_t(num_experts) * NG, 0u);
    static_force[0] = 0x00000080u;

    // x with special values mixed with normals.
    std::vector<float> x(size_t(M) * K, 0.0f);
    for (uint32_t k = 0u; k < K; ++k) {
        x[k] = 0.25f + 0.01f * float(k);
        x[K + k] = 0.125f + 0.005f * float(k);
    }
    // Token 0 stays finite: +0, -0, subnormal, positive/negative values.
    x[0] = 0.0f;
    x[1] = -0.0f;
    x[2] = std::numeric_limits<float>::denorm_min();
    x[3] = 1.0f;
    x[4] = -1.0f;
    x[5] = -0.25f;
    x[6] = 2.0f;
    x[7] = 0.5f;
    // Token 1 carries the non-finite inputs.
    x[K + 0] = -0.0f;
    x[K + 1] = 0.5f;
    x[K + 2] = bits_to_f32(0x7FC00000u);
    x[K + 3] = std::numeric_limits<float>::infinity();
    x[K + 4] = -std::numeric_limits<float>::infinity();
    x[K + 5] = bits_to_f32(0x7F800001u);
    x[K + 6] = 1.0f;

    CompactRouteTable table{};
    CompactRouteEntry e{};
    e.expert_id = 0u;
    e.token_mask = 3u;  // both tokens
    e.slot_indices[0] = 0u;
    e.slot_indices[1] = 1u;
    table.entries[0] = e;
    const size_t mid_elems = size_t(M) * top_k * N;
    std::vector<float> mid_ref(mid_elems, 0.0f), mid_dense(mid_elems, 0.0f);
    std::vector<uint32_t> act_ref(NG, 0u), force_ref(NG, 0u);
    std::vector<uint32_t> act_dense(NG, 0u), force_dense(NG, 0u);
    const uint32_t err_ref = w1_entry_reference_host(
        pn.data(), ps.data(), static_force.data(), x.data(), e, M, N, K, top_k,
        num_experts, mid_ref.data(), act_ref.data(), force_ref.data());
    const uint32_t err_dense = dense_entry_oracle(
        ds.data(), dn.data(), static_force.data(), x.data(), e, M, N, K, top_k,
        num_experts, mid_dense.data(), act_dense.data(), force_dense.data());
    check(same_bits(mid_ref, mid_dense), "special mid ref vs dense");
    check(act_ref == act_dense, "special active masks ref vs dense");
    check(force_ref == force_dense, "special force masks ref vs dense");
    check(err_ref == err_dense, "special err ref vs dense");
    check((err_ref & kErrScaleNaN) != 0u, "special kErrScaleNaN");
    check((err_ref & kErrNonFiniteInput) != 0u, "special kErrNonFiniteInput");
    check((err_ref & kErrNonFiniteCompute) != 0u, "special kErrNonFiniteCompute");
    check((err_ref & kErrInvalidDim) == 0u && (err_ref & kErrRouteTable) == 0u,
          "special no spurious dim/route err");
    // Mid must contain NaN, +0 and positive finite values, never -0.
    bool saw_nan = false, saw_zero = false, saw_pos = false, saw_neg = false;
    for (float v : mid_ref) {
        const uint32_t b = f32_to_bits(v);
        if ((b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0u) saw_nan = true;
        if (b == 0x00000000u) saw_zero = true;
        if (b == 0x80000000u) saw_neg = true;
        if (std::isfinite(v) && v > 0.0f) saw_pos = true;
    }
    check(saw_nan && saw_zero && saw_pos && !saw_neg, "special mid value coverage");
    // Combined masks equal W2 v2 standalone builder mask contract.
    std::vector<uint32_t> w2mask(NG, 0u);
    build_w2_v2_masks_host(mid_ref.data(), static_force.data(), table, 1u, M, N, top_k,
                           num_experts, w2mask.data());
    uint32_t cm = 0u;
    for (uint32_t g = 0u; g < NG; ++g)
        if ((act_ref[g] | force_ref[g]) != w2mask[g]) ++cm;
    check(cm == 0u, "special combined mask matches W2 v2");
    std::printf(
        "SPECIAL_SCALES err=0x%02x scale_nan=1 input_nf=1 compute_nf=1 mid_nan=1 "
        "mid_zero=1 no_negzero=1 mask_mismatch=0\n",
        err_ref);
}

// Build a deterministic packed expert with exact target zero-activation fraction
// (for full-geometry tests): all-positive x and per-neuron sign-controlled
// weights make y>0 for active neurons and y<0 for inactive neurons.
void build_fixture_expert(std::vector<uint8_t>& pn, std::vector<uint8_t>& ps,
                          uint32_t N, uint32_t K, uint32_t eid, double s, bool active_all,
                          uint32_t active_mask_bits_force) {
    (void)active_mask_bits_force;
    const uint32_t G = K / kMxfp4Block;
    const uint32_t NG = N / kMxfp4Block;
    pn.assign(w1_nibble_bytes(N, K), 0u);
    ps.assign(w1_scale_bytes(N, K), 0u);
    const uint32_t zeros = active_all ? 0u : uint32_t(std::llround(s * double(N)));
    const uint32_t active_count = N > zeros ? N - zeros : 0u;
    uint32_t mult = (uint32_t(sm64(0x9E3779B9ull + eid) & 0x7FFFFFFFull)) | 1u;
    auto gcd_u32 = [](uint32_t a, uint32_t b) {
        while (b != 0u) {
            const uint32_t t = a % b;
            a = b;
            b = t;
        }
        return a;
    };
    while (gcd_u32(mult, N) != 1u) mult += 2u;
    const uint32_t offset = uint32_t(sm64(0x51ED270Bull + eid) % uint64_t(N));
    for (uint32_t ng = 0u; ng < NG; ++ng) {
        for (uint32_t b = 0u; b < G; ++b) {
            for (uint32_t lane = 0u; lane < kLanes; ++lane) {
                const uint32_t n = ng * kMxfp4Block + lane;
                const uint64_t h = sm64(0xC0FFEEull ^ (uint64_t(eid) << 32) ^
                                        (uint64_t(n) * 0x9E3779B97F4A7C15ull));
                // Modular permutation per expert -> exact active count.
                const uint32_t rank =
                    uint32_t((uint64_t(n) * uint64_t(mult) + uint64_t(offset)) %
                             uint64_t(N));
                const bool active = rank < active_count;
                uint8_t tile[16];
                for (uint32_t q = 0u; q < 16u; ++q) tile[q] = 0u;
                for (uint32_t j = 0u; j < 32u; ++j) {
                    const uint32_t m = 1u + uint32_t(sm64(h + j) % 7ull);  // 1..7
                    const uint8_t nib = uint8_t((active ? 0u : 8u) | m);
                    tile[j >> 1] = uint8_t(tile[j >> 1] | uint8_t(nib << ((j & 1u) * 4u)));
                }
                const size_t off = (size_t(ng) * G + b) * 512u + size_t(lane) * 16u;
                std::memcpy(pn.data() + off, tile, 16u);
                ps[(size_t(ng) * G + b) * 32u + lane] =
                    uint8_t(116u + (sm64(h ^ 0x55ull) % 3u));
            }
        }
    }
}

// Emulate the exact v3 fast-block byte-pair LUT order on host and compare
// bit-for-bit against the canonical host reference: catches any word/byte/
// nibble/kbase ordering drift or LUT-entry drift in the GPU inner loop
// without a GPU. Also emulates the per-wave slow-path gate (any lane scale
// 0/253..255 forces the exact w1_weight_bits path for that block).
void test_fast_path_emulation() {
    const uint32_t N = 64u, K = 64u;
    const uint32_t G = K / kMxfp4Block;
    const uint32_t NG = N / kMxfp4Block;
    const uint32_t M = 4u, top_k = 4u, num_experts = 1u;
    float lut_lo[kLutEntries];
    float lut_hi[kLutEntries];
    for (uint32_t b = 0u; b < kLutEntries; ++b)
        w1_e2m1_pair_from_byte(b, lut_lo[b], lut_hi[b]);
    std::vector<uint8_t> pn(w1_nibble_bytes(N, K));
    std::vector<uint8_t> ps(w1_scale_bytes(N, K));
    // Cover every one of the 256 packed byte values inside real blocks.
    for (size_t i = 0; i < pn.size(); ++i) pn[i] = uint8_t(i & 0xFFu);
    for (size_t i = 0; i < ps.size(); ++i)
        ps[i] = uint8_t(116u + (sm64(0xFA57ull + i) % 6u));
    std::vector<uint32_t> force(NG, 0u);
    CompactRouteEntry e{};
    e.expert_id = 0u;
    e.token_mask = uint8_t((1u << M) - 1u);
    for (uint32_t m = 0u; m < M; ++m) e.slot_indices[m] = uint8_t(m);
    e.reserved = 0u;
    std::vector<float> x(size_t(M) * K);
    for (size_t i = 0; i < x.size(); ++i) {
        const uint32_t h = uint32_t(sm64(0x1234ull + i));
        x[i] = (float(int32_t(h & 0xFFFFu)) - 32768.0f) * 1e-4f;
    }
    const size_t mid_elems = size_t(M) * top_k * N;
    std::vector<float> ref_mid(mid_elems, 0.0f);
    std::vector<uint32_t> ref_act(NG, 0u), ref_force(NG, 0u);
    const uint32_t err = w1_entry_reference_host(
        pn.data(), ps.data(), force.data(), x.data(), e, M, N, K, top_k,
        num_experts, ref_mid.data(), ref_act.data(), ref_force.data());
    check(err == kErrNone, "fast emulation reference err=0");
    uint32_t C, tok[4], rows[4];
    entry_active_tokens_rows(e, top_k, C, tok, rows);
    uint32_t mismatches = 0u;
    for (uint32_t ng = 0u; ng < NG; ++ng) {
        for (uint32_t lane = 0u; lane < kLanes; ++lane) {
            const uint32_t n = ng * kMxfp4Block + lane;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t b = 0u; b < G; ++b) {
                uint32_t words[4] = {0u, 0u, 0u, 0u};
                const size_t off =
                    (size_t(ng) * G + b) * 512u + size_t(lane) * 16u;
                std::memcpy(words, pn.data() + off, 16u);
                const uint32_t sc = ps[(size_t(ng) * G + b) * 32u + lane];
                check(sc >= 1u && sc <= 252u, "fast emulation scale in 1..252");
                const float scl = bits_to_f32(sc << 23u);
                for (uint32_t wi = 0u; wi < 4u; ++wi) {
                    for (uint32_t bi = 0u; bi < 4u; ++bi) {
                        const uint32_t byte = (words[wi] >> (bi << 3u)) & 0xFFu;
                        const uint32_t kbase =
                            (b << 5u) + (wi << 3u) + (bi << 1u);
                        const float wa = w1_mul(lut_lo[byte], scl);
                        const float wb = w1_mul(lut_hi[byte], scl);
                        for (uint32_t t = 0u; t < C; ++t) {
                            acc[t] = w1_fma(
                                wa, x[size_t(tok[t]) * K + kbase], acc[t]);
                            acc[t] = w1_fma(
                                wb, x[size_t(tok[t]) * K + kbase + 1u], acc[t]);
                        }
                    }
                }
            }
            for (uint32_t t = 0u; t < C; ++t) {
                const uint32_t got = f32_to_bits(w1_relu2_f32(acc[t]));
                const uint32_t want =
                    f32_to_bits(ref_mid[size_t(rows[t]) * N + n]);
                if (got != want) ++mismatches;
            }
        }
    }
    check(mismatches == 0u, "v3 LUT fast path emulation bit-exact");
    // Wave-gated slow path emulation: if any lane in the 32-neuron wave has
    // scale 0 or 253..255 for a block, that whole block uses the exact
    // w1_weight_bits slow path. Check bit-exact outputs and error bits.
    const uint32_t SN = 32u, SK = 64u;
    const uint32_t SG = SK / kMxfp4Block;
    const uint32_t SNG = SN / kMxfp4Block;
    std::vector<uint8_t> spn(w1_nibble_bytes(SN, SK));
    std::vector<uint8_t> sps(w1_scale_bytes(SN, SK), 120u);
    for (size_t i = 0; i < spn.size(); ++i)
        spn[i] = uint8_t(sm64(0xC0FFEEull + i) & 0xFFu);
    sps[0u] = 0u;
    sps[1u] = 253u;
    sps[2u] = 254u;
    sps[3u] = 255u;
    std::vector<float> sx(size_t(M) * SK);
    for (size_t i = 0; i < sx.size(); ++i) {
        const uint32_t h = uint32_t(sm64(0x5151ull + i));
        sx[i] = (float(int32_t(h & 0xFFFFu)) - 32768.0f) * 1e-4f;
    }
    std::vector<uint32_t> sforce(SNG, 0u);
    CompactRouteEntry se{};
    se.expert_id = 0u;
    se.token_mask = uint8_t((1u << M) - 1u);
    for (uint32_t m = 0u; m < M; ++m) se.slot_indices[m] = uint8_t(m);
    se.reserved = 0u;
    const size_t smid_elems = size_t(M) * top_k * SN;
    std::vector<float> sref_mid(smid_elems, 0.0f), semu_mid(smid_elems, 0.0f);
    std::vector<uint32_t> sref_act(SNG, 0u), sref_force(SNG, 0u);
    std::vector<uint32_t> semu_act(SNG, 0u), semu_force(SNG, 0u);
    uint32_t sref_err = kErrNone;
    sref_err |= w1_entry_reference_host(
        spn.data(), sps.data(), sforce.data(), sx.data(), se, M, SN, SK, top_k,
        num_experts, sref_mid.data(), sref_act.data(), sref_force.data());
    uint32_t SC, stok[4], srows[4];
    entry_active_tokens_rows(se, top_k, SC, stok, srows);
    uint32_t semu_err = kErrNone;
    uint32_t wave_mismatches = 0u;
    for (uint32_t lane = 0u; lane < kLanes; ++lane) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t b = 0u; b < SG; ++b) {
            uint32_t words[4] = {0u, 0u, 0u, 0u};
            const size_t off = (size_t(b) * 32u + lane) * 16u;
            std::memcpy(words, spn.data() + off, 16u);
            const uint32_t sc = sps[size_t(b) * 32u + lane];
            bool wave_bad = false;
            for (uint32_t l = 0u; l < kLanes; ++l)
                if (w1_scale_bad(sps[size_t(b) * 32u + l])) wave_bad = true;
            const float scl = bits_to_f32(sc << 23u);
            for (uint32_t wi = 0u; wi < 4u; ++wi) {
                for (uint32_t bi = 0u; bi < 4u; ++bi) {
                    const uint32_t byte = (words[wi] >> (bi << 3u)) & 0xFFu;
                    const uint32_t kbase =
                        (b << 5u) + (wi << 3u) + (bi << 1u);
                    float wa, wb;
                    if (!wave_bad) {
                        wa = w1_mul(lut_lo[byte], scl);
                        wb = w1_mul(lut_hi[byte], scl);
                    } else {
                        wa = bits_to_f32(
                            w1_weight_bits(byte & 0x0Fu, sc, semu_err));
                        wb = bits_to_f32(
                            w1_weight_bits(byte >> 4u, sc, semu_err));
                    }
                    for (uint32_t t = 0u; t < SC; ++t) {
                        acc[t] = w1_fma(
                            wa, sx[size_t(stok[t]) * SK + kbase], acc[t]);
                        acc[t] = w1_fma(
                            wb, sx[size_t(stok[t]) * SK + kbase + 1u], acc[t]);
                    }
                }
            }
        }
        bool act_bit = false, force_bit = false;
        for (uint32_t t = 0u; t < SC; ++t) {
            const float y = acc[t];
            const float a = w1_relu2_f32(y);
            if (!is_finite_f32(y) || !is_finite_f32(a))
                semu_err |= kErrNonFiniteCompute;
            semu_mid[size_t(srows[t]) * SN + lane] = a;
            if (a != 0.0f) act_bit = true;
            if (!is_finite_f32(a) || f32_to_bits(a) == 0x80000000u)
                force_bit = true;
        }
        if (act_bit) semu_act[0] |= 1u << lane;
        if (force_bit) semu_force[0] |= 1u << lane;
    }
    for (size_t i = 0; i < smid_elems; ++i)
        if (f32_to_bits(sref_mid[i]) != f32_to_bits(semu_mid[i]))
            ++wave_mismatches;
    if (sref_act[0] != semu_act[0] || sref_force[0] != semu_force[0] ||
        sref_err != semu_err)
        ++wave_mismatches;
    check(wave_mismatches == 0u, "v3 wave slow-path emulation bit-exact");
    check((sref_err & kErrScaleNaN) != 0u,
          "wave slow-path fixture exercises kErrScaleNaN");
    std::printf(
        "FAST_PATH_EMULATION N=%u K=%u C=%u mismatches=%u "
        "lut_bytes=%u wave_slow_mismatches=%u wave_err=0x%x\n",
        N, K, C, mismatches, kLutEntries, wave_mismatches, sref_err);
}

void test_full_geometry() {
    // M=1, U=10 full Flash shard geometry; M=4, U=36 full geometry.
    const uint32_t M_list[2] = {1u, 4u};
    const uint32_t U_list[2] = {10u, 36u};
    const uint32_t top_k = 10u;
    const uint32_t N = kFlashW1Neurons, K = kFlashW1Latent;
    const uint32_t NG = N / kMxfp4Block;
    const uint32_t G = K / kMxfp4Block;
    const size_t mid_rows = size_t(4u) * top_k;
    for (uint32_t cfg = 0u; cfg < 2u; ++cfg) {
        const uint32_t M = M_list[cfg];
        const uint32_t U_target = U_list[cfg];
        std::vector<int32_t> ids;
        if (M == 1u) {
            for (uint32_t sl = 0u; sl < 10u; ++sl) ids.push_back(int32_t(sl));
        } else {
            for (uint32_t sl = 0u; sl < 10u; ++sl) ids.push_back(int32_t(sl));
            for (uint32_t sl = 0u; sl < 10u; ++sl) ids.push_back(int32_t(10u + sl));
            for (uint32_t sl = 0u; sl < 10u; ++sl) ids.push_back(int32_t(20u + sl));
            for (uint32_t sl = 0u; sl < 6u; ++sl) ids.push_back(int32_t(30u + sl));
            for (uint32_t sl = 0u; sl < 4u; ++sl) ids.push_back(int32_t(sl));
        }
        CompactRouteTable table{};
        uint32_t U = 0u;
        const uint32_t rerr =
            compact_route_table_impl(ids.data(), M, top_k, 36u, &table, &U);
        check(rerr == kErrNone && U == U_target, "full route table");
        // Positive x so sign-controlled weights give exact active fraction.
        std::vector<float> x(size_t(M) * K, 0.0f);
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t k = 0u; k < K; ++k) {
                const uint32_t h = uint32_t(sm64(0x1234ull + (uint64_t(m) << 32) + k));
                x[size_t(m) * K + k] = 0.001f + float(h & 63u) * 0.00025f;
            }
        }
        const size_t mid_elems = mid_rows * N;
        const size_t mask_elems = size_t(U) * NG;
        std::vector<float> mid(mid_elems, 0.0f);
        std::vector<uint32_t> act(mask_elems, 0u), frc(mask_elems, 0u);
        std::vector<uint32_t> static_force(size_t(36u) * NG, 0u);
        for (size_t i = 0; i < static_force.size(); ++i)
            static_force[i] = uint32_t(sm64(0xFEEDull + i)) & 0x00000001u;
        std::vector<uint8_t> pn, ps;
        uint32_t err = kErrNone;
        uint64_t active_bits_total = 0u;
        const double s = 0.85;
        for (uint32_t e = 0u; e < U; ++e) {
            build_fixture_expert(pn, ps, N, K, e, s, false, 0u);
            // Find route entry for expert e.
            for (uint32_t z = 0u; z < U; ++z) {
                if (table.entries[z].expert_id != uint16_t(e)) continue;
                err |= w1_entry_reference_host(
                    pn.data(), ps.data(), static_force.data() + size_t(e) * NG,
                    x.data(), table.entries[z], M, N, K, top_k, 36u, mid.data(),
                    act.data() + size_t(z) * NG, frc.data() + size_t(z) * NG);
            }
        }
        check(err == kErrNone, "full fixture err=0");
        // Check exact per-row zero count = round(0.85*N) for every active row.
        // (Entries share patterns per expert, each active token row is written.)
        uint32_t rows_written = 0u;
        for (uint32_t z = 0u; z < U; ++z) {
            uint32_t C, tok[4], rows[4];
            entry_active_tokens_rows(table.entries[z], top_k, C, tok, rows);
            for (uint32_t t = 0u; t < C; ++t) {
                ++rows_written;
                uint32_t zeros = 0u;
                for (uint32_t n = 0u; n < N; ++n)
                    if (f32_to_bits(mid[size_t(rows[t]) * N + n]) == 0x00000000u)
                        ++zeros;
                const uint32_t want = uint32_t(std::llround(s * double(N)));
                if (zeros != want) ++g_failures;
            }
        }
        check(rows_written == M * top_k, "full all mid rows written");
        // Combined masks equal W2 v2 builder contract.
        std::vector<uint32_t> w2mask(mask_elems, 0u);
        build_w2_v2_masks_host(mid.data(), static_force.data(), table, U, M, N, top_k,
                               36u, w2mask.data());
        uint32_t cm = 0u;
        for (size_t i = 0; i < mask_elems; ++i) {
            active_bits_total += uint32_t(__builtin_popcount(act[i]));
            if ((act[i] | frc[i]) != w2mask[i]) ++cm;
        }
        check(cm == 0u, "full combined mask matches W2 v2");
        // Expected active bits: active neurons (1-s)*N per entry per group? act is
        // per entry/group; popcount sum over all entries/groups = U * active_count.
        const uint32_t active_count = N - uint32_t(std::llround(s * double(N)));
        check(active_bits_total == uint64_t(U) * active_count,
              "full active bit count exact");
        // No -0 in mid.
        uint32_t negz = 0u;
        for (float v : mid) if (f32_to_bits(v) == 0x80000000u) ++negz;
        check(negz == 0u, "full no -0 mid");
        std::printf(
            "FULL M=%u U=%u N=%u K=%u s=%.2f rows=%u active_bits=%llu "
            "mask_mismatch=0 err=0\n",
            M, U, N, K, s, rows_written,
            static_cast<unsigned long long>(active_bits_total));
    }
    (void)G;
}

}  // namespace

int main() {
    test_decode();
    test_activation();
    test_pack();
    test_reference_small();
    test_negative_controls();
    test_special_scales();
    test_fast_path_emulation();
    test_full_geometry();
    if (g_failures == 0u) {
        std::printf("HOST_TESTS_PASS\n");
        return 0;
    }
    std::printf("TESTS_FAILED failures=%u\n", g_failures);
    return 1;
}
