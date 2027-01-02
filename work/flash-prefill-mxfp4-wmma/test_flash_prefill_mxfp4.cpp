// LD-DEC20 host verification suite (CPU only, no HIP/GPU).
//
// Proves:
//   1. Exhaustive 256 packed bytes x 256 UE8M0 scales exact BF16 decode:
//      e2m1_pair_bf16_bits + scale_pair_fast match the canonical slow path
//      (independent std::ldexp + __bf16 oracle) for all scales 2..252; the
//      slow path matches for all 16 nibbles x 256 scales including scale 0
//      (two-step subnormal), scale 1 (BF16 subnormal), 253/254 overflow and
//      255 canonical qNaN; nibble 0/8 canonicalize to +0.0.
//   2. Deterministic tanh-clamped squared ReLU: special values, equivalence
//      of the relu2 shortcut to the literal formula on 200k inputs, ULP
//      distance vs double tanh, cross-compiler output hash.
//   3. WMMA tile / kernel CPU model parity: exact-arithmetic full-shape
//      simulations (Arm A and Arm B) match the direct CPU GEMM bit for bit,
//      M=160 / M=17 partial tiles, random signed + special scales Arm A vs
//      Arm B bit-exact, and negative controls (fast path on special scales,
//      reversed K order, fragment replication violation, poison detection).
//   4. Launch validators, saturating diff counters, memory budget < 240 MiB.

#include "flash_prefill_mxfp4_spec.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace flashprefill;

namespace {

int g_failures = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "TEST_FAIL: %s\n", what);
        ++g_failures;
    }
}

uint64_t splitmix64(uint64_t& s) {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// Independent BF16 RNE oracle on x86: cast through __bf16 after ldexp.
uint16_t ref_bf16_weight(uint32_t nib, uint32_t sc) {
    static const double mag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const uint32_t m = nib & 7u;
    double e = mag[m];
    if (m != 0u && (nib & 8u) != 0u) e = -e;
    if (sc == 255u) return 0x7FC0u;
    const float w = static_cast<float>(std::ldexp(e, static_cast<int>(sc) - 127));
    const __bf16 b = static_cast<__bf16>(w);
    uint16_t u = 0u;
    std::memcpy(&u, &b, 2u);
    if ((u & 0x7F80u) == 0x7F80u && (u & 0x007Fu) != 0u) return 0x7FC0u;
    return u;
}

uint32_t ref_f32_weight_bits(uint32_t nib, uint32_t sc) {
    static const double mag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const uint32_t m = nib & 7u;
    if (sc == 255u) return 0x7FC00000u;
    double e = mag[m];
    if (m != 0u && (nib & 8u) != 0u) e = -e;
    const float w = static_cast<float>(std::ldexp(e, static_cast<int>(sc) - 127));
    uint32_t u = 0u;
    std::memcpy(&u, &w, 4u);
    return u;
}

void test_decode() {
    uint32_t nib_mismatch = 0u;
    uint32_t slow_mismatch = 0u;
    uint32_t f32_mismatch = 0u;
    for (uint32_t nib = 0u; nib < 16u; ++nib) {
        for (uint32_t sc = 0u; sc < 256u; ++sc) {
            const uint32_t got_slow = dequant_weight_bf16_slow(nib, sc);
            if (got_slow != ref_bf16_weight(nib, sc)) ++slow_mismatch;
            if (weight_f32_bits(nib, sc) != ref_f32_weight_bits(nib, sc))
                ++f32_mismatch;
        }
        if (e2m1_bf16_bits(nib) != ref_bf16_weight(nib, 127u)) ++nib_mismatch;
    }

    uint32_t fast_mismatch = 0u;
    uint32_t special_mismatch = 0u;
    uint32_t fast_on_special_mismatch = 0u;
    uint32_t fast_tested = 0u;
    uint32_t special_tested = 0u;
    uint32_t lut_init_mismatch = 0u;
    for (uint32_t byte = 0u; byte < 256u; ++byte) {
        const uint32_t want_lut = uint32_t(ref_bf16_weight(byte & 15u, 127u)) |
                                  (uint32_t(ref_bf16_weight(byte >> 4u, 127u)) << 16u);
        if (e2m1_pair_bf16_bits(byte) != want_lut) ++lut_init_mismatch;
        for (uint32_t sc = 0u; sc < 256u; ++sc) {
            const uint32_t want = uint32_t(ref_bf16_weight(byte & 15u, sc)) |
                                  (uint32_t(ref_bf16_weight(byte >> 4u, sc)) << 16u);
            if (scale_is_slow(sc)) {
                ++special_tested;
                if (decode_byte_pair_bf16(byte, sc) != want) ++special_mismatch;
                if (scale_pair_fast(e2m1_pair_bf16_bits(byte), sc) != want)
                    ++fast_on_special_mismatch;
            } else {
                ++fast_tested;
                if (scale_pair_fast(e2m1_pair_bf16_bits(byte), sc) != want)
                    ++fast_mismatch;
            }
        }
    }
    uint32_t slow_flag_mismatch = 0u;
    for (uint32_t sc = 0u; sc < 256u; ++sc) {
        const bool want = sc <= 1u || sc >= 253u;
        if (scale_is_slow(sc) != want) ++slow_flag_mismatch;
    }

    check(nib_mismatch == 0u, "unscaled E2M1 nibble BF16 parity");
    check(lut_init_mismatch == 0u, "pair LUT init parity");
    check(f32_mismatch == 0u, "FP32 weight reference parity");
    check(slow_mismatch == 0u, "slow BF16 decode parity all 16x256");
    check(fast_mismatch == 0u, "fast exponent-add parity 256x251 scales");
    check(special_mismatch == 0u, "special scale slow decode parity");
    check(slow_flag_mismatch == 0u, "scale_is_slow classification");
    check(fast_on_special_mismatch > 0u,
          "negative control: fast path must mismatch special scales");
    // Negative controls for the zero mask and nibble 0x8 canonicalization.
    check(scale_pair_fast(0u, 130u) == 0u, "zero pair stays +0");
    check(e2m1_bf16_bits(0x8u) == 0x0000u, "nibble 0x8 canonical +0");
    check(dequant_weight_bf16_slow(0x8u, 127u) == 0x0000u,
          "slow nibble 0x8 canonical +0");

    std::printf("DECODE bytes=256 scales=256 pairs=65536 nibbles=16 "
                "nib_mismatch=%u lut_init_mismatch=%u slow_mismatch=%u "
                "f32_mismatch=%u fast_mismatch=%u fast_tested=%u "
                "special_mismatch=%u special_tested=%u "
                "fast_on_special_mismatch=%u\n",
                nib_mismatch, lut_init_mismatch, slow_mismatch, f32_mismatch,
                fast_mismatch, fast_tested, special_mismatch, special_tested,
                fast_on_special_mismatch);
}

float relu2_literal_formula(float y) {
    if (is_nan_f32(y)) return bits_to_f32(0x7FC00000u);
    const float c = clamp_tanh_f32(y);
    const float r = (c > 0.0f) ? c : 0.0f;
    return fp_mul(r, r);
}

uint32_t ulp_diff_f32(float a, float b) {
    uint32_t ua = f32_to_bits(a);
    uint32_t ub = f32_to_bits(b);
    // Map sign-magnitude to ordered ints for same-sign finite comparison.
    auto order = [](uint32_t u) -> int64_t {
        return (u & 0x80000000u) ? -int64_t(u & 0x7FFFFFFFu)
                                 : int64_t(u & 0x7FFFFFFFu);
    };
    const int64_t d = order(ua) - order(ub);
    return static_cast<uint32_t>(d < 0 ? -d : d);
}

void test_relu2() {
    const uint32_t specials[] = {
        0x00000000u, 0x80000000u, 0xBF800000u, 0xFF800000u, 0x7F800000u,
        0x7FC00000u, 0x7F800001u, 0xFFC0AB01u, 0x00000001u, 0x80000001u,
        0x00800000u, 0x3F000000u, 0x3F800000u, 0x41800000u, 0xC1800000u,
        0x42C80000u, 0x447A0000u, 0x43104800u};
    uint32_t special_mismatch = 0u;
    for (size_t i = 0u; i < sizeof(specials) / sizeof(specials[0]); ++i) {
        const float y = bits_to_f32(specials[i]);
        const float got = relu2_f32(y);
        const float want = relu2_literal_formula(y);
        if (f32_to_bits(got) != f32_to_bits(want)) ++special_mismatch;
        if (f32_to_bits(got) == 0x80000000u) ++special_mismatch;
    }
    check(f32_to_bits(relu2_f32(bits_to_f32(0x7FC00000u))) == 0x7FC00000u,
          "relu2 canonical NaN");
    check(f32_to_bits(relu2_f32(bits_to_f32(0x7F800000u))) == 0x43800000u,
          "relu2(+Inf) == 256.0f");
    check(f32_to_bits(relu2_f32(bits_to_f32(0xFF800000u))) == 0u,
          "relu2(-Inf) == +0.0f");
    check(f32_to_bits(relu2_f32(bits_to_f32(0x80000000u))) == 0u,
          "relu2(-0) == +0.0f");
    check(special_mismatch == 0u, "relu2 specials match formula");

    uint64_t s = 0x123456789ABCDEF0ull;
    uint32_t formula_mismatch = 0u;
    uint32_t neg_zero = 0u;
    uint32_t max_ulp_double = 0u;
    uint32_t tanh_ulp_mismatch = 0u;
    uint64_t hash_relu2 = 0xCBF29CE484222325ull;
    for (uint32_t i = 0u; i < 200000u; ++i) {
        uint32_t ub = static_cast<uint32_t>(splitmix64(s));
        // Bias half of the samples into the finite normal range.
        if ((i & 1u) == 0u) {
            ub = (ub & 0x80000000u) | ((0x30000000u + ((ub >> 2u) % 0x28000000u)) & 0x7FFFFFFFu);
        }
        const float y = bits_to_f32(ub);
        const float got = relu2_f32(y);
        const float want = relu2_literal_formula(y);
        if (f32_to_bits(got) != f32_to_bits(want)) ++formula_mismatch;
        if (f32_to_bits(got) == 0x80000000u) ++neg_zero;
        hash_relu2 ^= f32_to_bits(got);
        hash_relu2 *= 0x100000001B3ull;
        if (is_finite_f32(y) && (i % 4u) == 0u) {
            const float t = tanh_f32(y);
            const float td = static_cast<float>(std::tanh(static_cast<double>(y)));
            const uint32_t ulp = ulp_diff_f32(t, td);
            if (ulp > max_ulp_double) max_ulp_double = ulp;
            if (ulp > 2u) ++tanh_ulp_mismatch;
        }
    }
    for (uint32_t i = 0u; i < 4096u; ++i) {
        const uint32_t ub = static_cast<uint32_t>(splitmix64(s));
        const float y = bits_to_f32(ub);
        if (f32_to_bits(relu2_f32(y)) != f32_to_bits(relu2_literal_formula(y)))
            ++formula_mismatch;
        if (f32_to_bits(relu2_f32(y)) == 0x80000000u) ++neg_zero;
    }
    check(formula_mismatch == 0u, "relu2 shortcut matches literal formula");
    check(neg_zero == 0u, "relu2 never emits -0.0f");
    check(max_ulp_double <= 2u, "tanh within 2 ULP of double tanh");
    check(tanh_ulp_mismatch == 0u, "tanh ULP bound");
    // Negative control: relu2 of a negative finite value must be zero, and
    // tanh(-x) must be the negation of tanh(x).
    check(f32_to_bits(relu2_f32(-3.0f)) == 0u, "negative relu2 zero");
    check(f32_to_bits(tanh_f32(-1.25f)) ==
              (f32_to_bits(tanh_f32(1.25f)) | 0x80000000u),
          "tanh oddness");

    std::printf("RELU2 special_mismatch=%u formula_mismatch=%u neg_zero=%u "
                "max_ulp_double=%u tanh_ulp_mismatch=%u hash_relu2=0x%llx\n",
                special_mismatch, formula_mismatch, neg_zero, max_ulp_double,
                tanh_ulp_mismatch, static_cast<unsigned long long>(hash_relu2));
}

struct Fixture {
    uint32_t M, N, K;
    std::vector<uint16_t> x;
    std::vector<uint8_t> nibbles;
    std::vector<uint8_t> scales;
};

void make_exact_fixture(Fixture& f, uint32_t M, uint32_t N, uint32_t K,
                        uint64_t seed) {
    static const uint16_t xvals[5] = {0x0000u, 0x3E80u, 0x3F00u, 0x3F40u,
                                      0x3F80u};
    static const uint8_t svals[6] = {119u, 120u, 121u, 122u, 123u, 124u};
    f.M = M;
    f.N = N;
    f.K = K;
    f.x.resize(size_t(M) * K);
    f.nibbles.resize(size_t(N) * (K / 2u));
    f.scales.resize(size_t(N) * (K / 32u));
    uint64_t s = seed;
    for (size_t i = 0u; i < f.x.size(); ++i)
        f.x[i] = xvals[splitmix64(s) % 5u];
    for (size_t i = 0u; i < f.nibbles.size(); ++i) {
        const uint64_t h = splitmix64(s);
        const uint32_t lo = static_cast<uint32_t>(h % 8u);
        const uint32_t hi = static_cast<uint32_t>((h >> 8u) % 8u);
        f.nibbles[i] = static_cast<uint8_t>(lo | (hi << 4u));
    }
    for (size_t i = 0u; i < f.scales.size(); ++i)
        f.scales[i] = svals[splitmix64(s) % 6u];
}

void make_special_fixture(Fixture& f, uint32_t M, uint32_t N, uint32_t K,
                          uint64_t seed) {
    f.M = M;
    f.N = N;
    f.K = K;
    f.x.resize(size_t(M) * K);
    f.nibbles.resize(size_t(N) * (K / 2u));
    f.scales.resize(size_t(N) * (K / 32u));
    uint64_t s = seed;
    for (size_t i = 0u; i < f.x.size(); ++i) {
        const uint64_t h = splitmix64(s);
        uint16_t u;
        if ((h & 15ull) == 0ull) {
            u = static_cast<uint16_t>((h & 16ull) ? 0x8000u : 0x0000u);
        } else {
            const uint32_t sign = static_cast<uint32_t>((h >> 4u) & 1u) << 15u;
            const uint32_t exp = 120u + static_cast<uint32_t>((h >> 8u) & 7u);
            const uint32_t man = static_cast<uint32_t>((h >> 16u) & 0x7Fu);
            u = static_cast<uint16_t>(sign | (exp << 7u) | man);
        }
        f.x[i] = u;
    }
    for (size_t i = 0u; i < f.nibbles.size(); ++i)
        f.nibbles[i] = static_cast<uint8_t>(splitmix64(s) & 0xFFu);
    // Guarantee nibble 0x8 and nibble 0x0 bytes are present.
    if (f.nibbles.size() >= 4u) {
        f.nibbles[0] = 0x88u;
        f.nibbles[1] = 0x80u;
        f.nibbles[2] = 0x08u;
        f.nibbles[3] = 0x00u;
    }
    for (size_t i = 0u; i < f.scales.size(); ++i)
        f.scales[i] = static_cast<uint8_t>(splitmix64(s) & 0xFFu);
    // Force all five special scales into the first K block of five rows.
    const uint32_t G = K / 32u;
    for (uint32_t n = 0u; n < 5u && n < N; ++n) {
        static const uint8_t forced[5] = {0u, 1u, 253u, 254u, 255u};
        f.scales[size_t(n) * G] = forced[n];
    }
}

void test_kernel_simulation() {
    // Exact-arithmetic fixtures: CPU WMMA model is bit-exact with gfx1151.
    struct Shape { uint32_t M, N, K; uint64_t seed; };
    const Shape shapes[] = {{64u, 64u, 64u, 1ull}, {160u, 128u, 64u, 2ull},
                            {17u, 64u, 96u, 3ull}, {64u, 128u, 128u, 4ull}};
    uint32_t exact_sim_mismatch = 0u;
    uint32_t partial_mismatch = 0u;
    for (const Shape& sh : shapes) {
        Fixture f;
        make_exact_fixture(f, sh.M, sh.N, sh.K, sh.seed);
        std::vector<uint16_t> w_bf16(size_t(sh.N) * sh.K);
        ref_dequant_bf16(f.nibbles.data(), f.scales.data(), sh.N, sh.K,
                         w_bf16.data());
        std::vector<float> ref_pre(size_t(sh.M) * sh.N);
        std::vector<float> ref_y(size_t(sh.M) * sh.N);
        ref_gemm_cpu(f.x.data(), w_bf16.data(), sh.M, sh.N, sh.K, ref_pre.data(),
                     false);
        ref_gemm_cpu(f.x.data(), w_bf16.data(), sh.M, sh.N, sh.K, ref_y.data(),
                     true);
        // Arm A pre-activation simulation.
        std::vector<float> sim_a(size_t(sh.M) * sh.N,
                                 bits_to_f32(0xFFFFFFFFu));
        const bool ok_a = simulate_kernel_cpu<false, false>(
            f.x.data(), nullptr, nullptr, w_bf16.data(), sh.M, sh.N, sh.K,
            sim_a.data());
        check(ok_a, "Arm A simulation replication contract");
        if (diff_bits_u32(sim_a.data(), ref_pre.data(), sim_a.size()) != 0u)
            ++exact_sim_mismatch;
        // Arm A relu2 + Arm B fused relu2.
        std::vector<float> sim_a_post(size_t(sh.M) * sh.N);
        for (size_t i = 0u; i < sim_a_post.size(); ++i)
            sim_a_post[i] = relu2_f32(sim_a[i]);
        if (diff_bits_u32(sim_a_post.data(), ref_y.data(), sim_a_post.size()) !=
            0u)
            ++exact_sim_mismatch;
        std::vector<float> sim_b(size_t(sh.M) * sh.N,
                                 bits_to_f32(0xFFFFFFFFu));
        const bool ok_b = simulate_kernel_cpu<true, true>(
            f.x.data(), f.nibbles.data(), f.scales.data(), nullptr, sh.M, sh.N,
            sh.K, sim_b.data());
        check(ok_b, "Arm B simulation replication contract");
        if (diff_bits_u32(sim_b.data(), ref_y.data(), sim_b.size()) != 0u)
            ++exact_sim_mismatch;
        if (diff_bits_u32(sim_a_post.data(), sim_b.data(), sim_b.size()) != 0u)
            ++exact_sim_mismatch;
        // Explicit poison check on a small M=17 shape: rows outside [0,M) are
        // never written because the kernel checks row < M; verify by running
        // with a padded output height 64 and a poisoned tail.
        if (sh.M == 17u) {
            const uint32_t padM = 64u;
            std::vector<float> padded(size_t(padM) * sh.N,
                                      bits_to_f32(0xFFFFFFFFu));
            check(simulate_kernel_cpu<false, true>(
                      f.x.data(), nullptr, nullptr, w_bf16.data(), sh.M, sh.N,
                      sh.K, padded.data()),
                  "padded Arm A simulation");
            if (diff_bits_u32(padded.data(), ref_y.data(),
                              size_t(sh.M) * sh.N) != 0u)
                ++partial_mismatch;
            for (uint32_t m = sh.M; m < padM; ++m)
                for (uint32_t n = 0u; n < sh.N; ++n)
                    if (f32_to_bits(padded[size_t(m) * sh.N + n]) !=
                        0xFFFFFFFFu)
                        ++partial_mismatch;
        }
    }
    check(exact_sim_mismatch == 0u, "exact fixture simulation parity");
    check(partial_mismatch == 0u, "partial M poison/store guard");

    // Random signed + special scales: Arm A vs Arm B must be bit-identical.
    Fixture sf;
    make_special_fixture(sf, 64u, 64u, 128u, 0xDEADBEEFull);
    std::vector<uint16_t> w_slow(size_t(sf.N) * sf.K);
    std::vector<uint16_t> w_fast_wrong(size_t(sf.N) * sf.K);
    ref_dequant_bf16(sf.nibbles.data(), sf.scales.data(), sf.N, sf.K,
                     w_slow.data());
    for (uint32_t n = 0u; n < sf.N; ++n) {
        for (uint32_t b = 0u; b < sf.K / 32u; ++b) {
            const uint32_t sc = sf.scales[size_t(n) * (sf.K / 32u) + b];
            for (uint32_t q = 0u; q < 16u; ++q) {
                const uint8_t byte =
                    sf.nibbles[size_t(n) * (sf.K / 2u) + size_t(b) * 16u + q];
                const uint32_t pair =
                    scale_pair_fast(e2m1_pair_bf16_bits(byte), sc);
                w_fast_wrong[size_t(n) * sf.K + size_t(b) * 32u + 2u * q] =
                    static_cast<uint16_t>(pair & 0xFFFFu);
                w_fast_wrong[size_t(n) * sf.K + size_t(b) * 32u + 2u * q + 1u] =
                    static_cast<uint16_t>(pair >> 16u);
            }
        }
    }
    std::vector<float> arm_a(size_t(sf.M) * sf.N, 0.0f);
    std::vector<float> arm_b(size_t(sf.M) * sf.N, 0.0f);
    std::vector<float> arm_wrong(size_t(sf.M) * sf.N, 0.0f);
    check(simulate_kernel_cpu<false, true>(
              sf.x.data(), nullptr, nullptr, w_slow.data(), sf.M, sf.N, sf.K,
              arm_a.data()),
          "special Arm A sim");
    check(simulate_kernel_cpu<true, true>(sf.x.data(), sf.nibbles.data(),
                                          sf.scales.data(), nullptr, sf.M,
                                          sf.N, sf.K, arm_b.data()),
          "special Arm B sim");
    check(simulate_kernel_cpu<false, true>(
              sf.x.data(), nullptr, nullptr, w_fast_wrong.data(), sf.M, sf.N,
              sf.K, arm_wrong.data()),
          "special fast-only negative sim");
    const uint32_t special_ab_diffs =
        diff_bits_u32(arm_a.data(), arm_b.data(), arm_a.size());
    const uint32_t fast_wrong_diffs =
        diff_bits_u32(arm_a.data(), arm_wrong.data(), arm_a.size());
    check(special_ab_diffs == 0u, "special scales Arm A vs Arm B bit parity");
    check(fast_wrong_diffs > 0u,
          "negative control: fast-only decode differs on special scales");

    // Negative control: reversed K accumulation order differs on signed data
    // with bounded exponents (no dominating Inf/NaN terms).
    bool has_order_difference = false;
    uint64_t os = 0xA5A5F00DCAFEBABEull;
    for (uint32_t trial = 0u; trial < 64u && !has_order_difference; ++trial) {
        float xv[128];
        float wv[128];
        for (uint32_t k = 0u; k < 128u; ++k) {
            const uint64_t hx = splitmix64(os);
            const uint64_t hw = splitmix64(os);
            const uint32_t xb = static_cast<uint32_t>(((hx >> 4u) & 1u) << 15u) |
                                ((126u + static_cast<uint32_t>(hx % 4u)) << 7u) |
                                static_cast<uint32_t>((hx >> 16u) & 0x7Fu);
            const uint32_t wb = static_cast<uint32_t>(((hw >> 4u) & 1u) << 15u) |
                                ((124u + static_cast<uint32_t>(hw % 5u)) << 7u) |
                                static_cast<uint32_t>((hw >> 16u) & 0x7Fu);
            xv[k] = bf16_bits_to_f32(xb);
            wv[k] = bf16_bits_to_f32(wb);
        }
        float acc_fwd = 0.0f;
        for (uint32_t k = 0u; k < 128u; ++k) acc_fwd = fp_fma(xv[k], wv[k], acc_fwd);
        float acc_rev = 0.0f;
        for (uint32_t k = 128u; k > 0u; --k)
            acc_rev = fp_fma(xv[k - 1u], wv[k - 1u], acc_rev);
        if (f32_to_bits(acc_fwd) != f32_to_bits(acc_rev))
            has_order_difference = true;
    }
    check(has_order_difference, "negative control: K order matters");

    // Negative control: wave fragment replication contract check.
    uint16_t afrag[32][16];
    uint16_t bfrag[32][16];
    for (int l = 0; l < 32; ++l)
        for (int k = 0; k < 16; ++k) {
            afrag[l][k] = static_cast<uint16_t>(l & 15);
            bfrag[l][k] = static_cast<uint16_t>(k);
        }
    float acc[32][8];
    for (int l = 0; l < 32; ++l)
        for (int j = 0; j < 8; ++j) acc[l][j] = 0.0f;
    const bool replicated_ok = wmma_wave_step_ref(acc, afrag, bfrag);
    check(replicated_ok, "wmma_wave_step_ref accepts replicated fragments");
    bfrag[16][3] ^= 1u;
    float acc2[32][8];
    for (int l = 0; l < 32; ++l)
        for (int j = 0; j < 8; ++j) acc2[l][j] = 0.0f;
    const bool non_replicated_ok = wmma_wave_step_ref(acc2, afrag, bfrag);
    check(!non_replicated_ok,
          "negative control: non-replicated B fragment rejected");

    std::printf("WMMA_SIM exact_shapes=4 exact_mismatch=%u partial_mismatch=%u "
                "special_ab_diffs=%u fast_wrong_diffs=%u order_difference=%d\n",
                exact_sim_mismatch, partial_mismatch, special_ab_diffs,
                fast_wrong_diffs, has_order_difference ? 1 : 0);
}

void test_validators_and_misc() {
    alignas(16) uint16_t abuf[64] = {};
    alignas(16) uint8_t nbuf[64] = {};
    alignas(16) uint8_t sbuf[64] = {};
    alignas(16) float fbuf[64] = {};
    check(gemm_dim_error(64u, 7168u, 1536u) == kOk, "valid routed dims");
    check(gemm_dim_error(256u, 7552u, 5632u) == kOk, "valid dense dims");
    check(gemm_dim_error(1u, 64u, 32u) == kOk, "min valid dims");
    check(gemm_dim_error(0u, 64u, 32u) == kErrInvalidDim, "M=0 rejected");
    check(gemm_dim_error(64u, 48u, 32u) == kErrInvalidDim, "N<64 rejected");
    check(gemm_dim_error(64u, 96u, 32u) == kErrInvalidDim, "N%64 rejected");
    check(gemm_dim_error(64u, 64u, 48u) == kErrInvalidDim, "K%32 rejected");
    check(gemm_dim_error(64u, 64u, 16u) == kErrInvalidDim, "K<32 rejected");
    check(dequant_launch_error(nbuf, sbuf, abuf, 64u, 32u) == kOk,
          "dequant launch ok");
    check(dequant_launch_error(nullptr, sbuf, abuf, 64u, 32u) == kErrNull,
          "dequant null nibbles");
    check(dequant_launch_error(nbuf + 1, sbuf, abuf, 64u, 32u) == kErrMisaligned,
          "dequant misaligned nibbles");
    check(gemm_launch_error(abuf, abuf, fbuf, 64u, 64u, 32u) == kOk,
          "gemm launch ok");
    check(gemm_launch_error(abuf, abuf, fbuf + 1, 64u, 64u, 32u) ==
              kErrMisaligned,
          "gemm misaligned y");
    check(fused_launch_error(abuf, nbuf, sbuf, fbuf, 64u, 64u, 32u) == kOk,
          "fused launch ok");
    check(fused_launch_error(abuf, nbuf, nullptr, fbuf, 64u, 64u, 32u) ==
              kErrNull,
          "fused null scales");
    check(relu2_launch_error(fbuf, fbuf, 64u) == kOk, "relu2 launch ok");
    check(relu2_launch_error(fbuf, fbuf, 0u) == kErrInvalidDim, "relu2 zero");
    check(relu2_launch_error(fbuf, fbuf, 66u) == kErrInvalidDim,
          "relu2 unaligned count");

    check(sat_add_u32(0u, 0u) == 0u, "sat_add zero");
    check(sat_add_u32(0xFFFFFFFDu, 1u) == 0xFFFFFFFEu, "sat_add below max");
    check(sat_add_u32(0xFFFFFFFEu, 1u) == 0xFFFFFFFFu, "sat_add saturates");
    check(sat_add_u32(0xFFFFFFF0u, 0x100u) == 0xFFFFFFFFu,
          "sat_add saturates carry");
    check(sat_add_u32(0xFFFFFFFFu, 7u) == 0xFFFFFFFFu, "sat_add sentinel lhs");
    check(sat_add_u32(7u, 0xFFFFFFFFu) == 0xFFFFFFFFu, "sat_add sentinel rhs");

    alignas(16) uint32_t ba[8] = {1u, 2u, 3u, 0xFFFFFFFFu, 5u, 6u, 7u, 8u};
    alignas(16) uint32_t bb[8] = {1u, 2u, 3u, 0xFFFFFFFFu, 5u, 6u, 7u, 8u};
    alignas(16) uint32_t bc[8] = {1u, 2u, 0u, 0xFFFFFFFFu, 5u, 6u, 7u, 9u};
    check(diff_bits_u32(ba, bb, 8u) == 0u, "diff identical");
    check(diff_bits_u32(ba, bc, 8u) == 2u, "diff counts mismatches");
    check(kTotalBoundBytes < kMemoryCapBytes, "memory cap static bound");
    for (size_t i = 0u; i < 8u; ++i) bc[i] = 0xFFFFFFFFu;
    check(diff_bits_u32(ba, bc, 8u) == 7u, "diff poison detection");

    std::printf("MISC validators_ok=1 sat_add_ok=1 diff_ok=1 "
                "gpu_bound_mib=%.3f host_bound_mib=%.3f total_bound_mib=%.3f "
                "cap_mib=240.000\n",
                double(kGpuBoundBytes) / double(kMiB),
                double(kHostBoundBytes) / double(kMiB),
                double(kTotalBoundBytes) / double(kMiB));
}

}  // namespace

int main() {
    test_decode();
    test_relu2();
    test_kernel_simulation();
    test_validators_and_misc();
    if (g_failures != 0) {
        std::fprintf(stderr, "HOST_TESTS_FAIL failures=%d\n", g_failures);
        return 1;
    }
    std::printf("HOST_TESTS_PASS\n");
    return 0;
}
