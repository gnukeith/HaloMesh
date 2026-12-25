#include "model.hpp"
#include "ops.hpp"
#include "postprocess.hpp"
#include "preprocess.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_failed = 0;

void check(bool cond, const char *expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_failed;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

float from_bits(uint32_t u) noexcept { return std::bit_cast<float>(u); }
uint32_t to_bits(float f) noexcept { return std::bit_cast<uint32_t>(f); }

uint32_t ulp_diff_finite(float a, float b) noexcept {
    auto ordered = [](float v) -> uint32_t {
        uint32_t u = to_bits(v);
        return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    };
    const uint32_t oa = ordered(a);
    const uint32_t ob = ordered(b);
    return oa >= ob ? (oa - ob) : (ob - oa);
}

// Reference uncontracted F32 log matching layout_log.cpp via volatile barriers.
float ref_uncontracted_layout_log_normal(float x) noexcept {
    constexpr uint32_t base = 0x3f2aaaabu;
    const uint32_t bits = to_bits(x);
    const uint32_t offset = bits - base;
    const float e = static_cast<float>(std::bit_cast<int32_t>(offset) >> 23);
    const float r = from_bits(base + (offset & 0x007fffffu)) - 1.0f;

    auto mul = [](float a, float b) -> float {
        volatile float v = a * b;
        return v;
    };
    auto add = [](float a, float b) -> float {
        volatile float v = a + b;
        return v;
    };

    float p = -0x1.08059p-3f;
    p = add(mul(p, r), 0x1.1e66bap-3f);
    p = add(mul(p, r), -0x1.f3113cp-4f);
    p = add(mul(p, r), 0x1.1ed718p-3f);
    p = add(mul(p, r), -0x1.559dccp-3f);
    p = add(mul(p, r), 0x1.99d028p-3f);
    p = add(mul(p, r), -0x1.fffefp-3f);
    p = add(mul(p, r), 0x1.555506p-2f);
    p = add(mul(p, r), -0.5f);
    const float reduced = add(r, mul(mul(p, r), r));
    return add(add(reduced, mul(e, 0x1.7f7d1cp-20f)), mul(e, 0x1.62e4p-1f));
}

// 1. GELU 32-bit edge cases excluded from the prior finite-only sweep, plus seam checks.
void test_gelu_edges() {
    using hm::layout::ops::gelu_exact_f32;

    // Signed zeros must preserve exact sign bit.
    CHECK(to_bits(gelu_exact_f32(from_bits(0x00000000u))) == 0x00000000u);
    CHECK(to_bits(gelu_exact_f32(from_bits(0x80000000u))) == 0x80000000u);

    // Non-finite inputs (all 16,777,216 non-finite patterns were excluded by the prior sweep).
    // +inf: gelu.cpp bypasses polynomial loop (bits > 0x40b15cee), yielding (+inf * 2.0f) * 0.5f = +inf.
    // Note: this differs from oneDNN AVX-512 injector, which evaluates index-23 0.0f * (+inf) -> NaN.
    CHECK(to_bits(gelu_exact_f32(from_bits(0x7f800000u))) == 0x7f800000u);

    // -inf: p becomes -1.0f so (-inf) * (1.0f + (-1.0f)) = (-inf) * 0.0f = NaN (not mathematical 0.0f).
    CHECK(std::isnan(gelu_exact_f32(from_bits(0xff800000u))));

    // Quiet and signaling NaNs of both signs must propagate NaN (never return finite).
    const uint32_t nan_bits[] = {
        0x7fc00000u, 0xffc00000u, 0x7fc01234u, 0xffd5a5a5u, 0x7f800001u, 0xff800001u, 0x7fffffffu, 0xffffffffu,
    };
    for (uint32_t nb : nan_bits) {
        CHECK(std::isnan(gelu_exact_f32(from_bits(nb))));
    }

    // Subnormal and min-normal inputs preserve sign and finiteness.
    const uint32_t sub_bits[] = {
        0x00000001u, 0x00000002u, 0x00400000u, 0x007fffffu, 0x00800000u,
        0x80000001u, 0x80000002u, 0x80400000u, 0x807fffffu, 0x80800000u,
    };
    for (uint32_t sb : sub_bits) {
        const float x = from_bits(sb);
        const float y = gelu_exact_f32(x);
        CHECK(std::isfinite(y));
        CHECK(std::signbit(y) == std::signbit(x));
        const float ref = static_cast<float>(0.5 * static_cast<double>(x) *
                                             (1.0 + std::erf(static_cast<double>(x) * 0.70710678118654752440)));
        CHECK(ulp_diff_finite(y, ref) <= 1u);
    }

    // Interval-index clamp seam (0x3de00000 -> 0x3de00001) and saturation seam (0x40b15cee -> 0x40b15cef).
    const uint32_t seam_bits[] = {
        0x3de00000u, 0x3de00001u, 0x40b15ceeu, 0x40b15cefu,
        0xbde00000u, 0xbde00001u, 0xc0b15ceeu, 0xc0b15cefu,
    };
    for (uint32_t sb : seam_bits) {
        const float x = from_bits(sb);
        const float y = gelu_exact_f32(x);
        const double ref_d = 0.5 * static_cast<double>(x) *
                             (1.0 + std::erf(static_cast<double>(x) * 0.70710678118654752440));
        const float ref = static_cast<float>(ref_d);
        CHECK(std::isfinite(y));
        CHECK(std::fabs(static_cast<double>(y) - ref_d) <= 1e-6 * std::max(1.0, std::fabs(ref_d)) + 1e-12);
        (void)ref;
    }

    // Pre-halving overflow seam: (x * (1 + 1)) * 0.5f overflows for x >= 2^127 (0x7f000000),
    // while negative large finite inputs cancel to -0.0f without overflow.
    const float max_finite_gelu_in = from_bits(0x7effffffu);
    CHECK(to_bits(gelu_exact_f32(max_finite_gelu_in)) == 0x7effffffu);
    CHECK(to_bits(gelu_exact_f32(from_bits(0x7f000000u))) == 0x7f800000u);
    CHECK(to_bits(gelu_exact_f32(from_bits(0x7f7fffffu))) == 0x7f800000u);
    CHECK(to_bits(gelu_exact_f32(from_bits(0xff7fffffu))) == 0x80000000u);
}

// 2. layout_log_f32 and inverse_sigmoid_f32 excluded domain (subnormals, zeros, negatives, non-finite)
//    plus contract-off verification on normal mantissa seams.
void test_log_edges() {
    using hm::layout::ops::inverse_sigmoid_f32;
    using hm::layout::ops::layout_log_f32;

    // Zeros -> -inf.
    CHECK(to_bits(layout_log_f32(from_bits(0x00000000u))) == 0xff800000u);
    CHECK(to_bits(layout_log_f32(from_bits(0x80000000u))) == 0xff800000u);

    // +inf -> +inf; -inf and all negative finite values -> NaN; NaNs -> NaN.
    CHECK(to_bits(layout_log_f32(from_bits(0x7f800000u))) == 0x7f800000u);
    const uint32_t nan_inputs[] = {
        0x80000001u, 0x807fffffu, 0x80800000u, 0xbf800000u, 0xff7fffffu,
        0xff800000u, 0x7fc00000u, 0xffc00000u, 0x7f800001u, 0xff800001u,
    };
    for (uint32_t ni : nan_inputs) {
        CHECK(std::isnan(layout_log_f32(from_bits(ni))));
    }

    // Positive subnormals (excluded from prior positive-normal sweep) take the std::log branch.
    // Check accuracy vs FP64 log and monotonicity across the 0x007fffff -> 0x00800000 seam.
    std::vector<uint32_t> pos_sub = {0x00000001u, 0x00000002u, 0x00000003u, 0x007ffffeu, 0x007fffffu};
    for (uint32_t shift = 2; shift < 23; ++shift) {
        const uint32_t p = 1u << shift;
        pos_sub.push_back(p - 1u);
        pos_sub.push_back(p);
        pos_sub.push_back(p + 1u);
    }
    for (uint32_t sb : pos_sub) {
        const float x = from_bits(sb);
        const float y = layout_log_f32(x);
        const float ref = static_cast<float>(std::log(static_cast<double>(x)));
        CHECK(std::isfinite(y) && y < 0.0f);
        CHECK(ulp_diff_finite(y, ref) <= 1u);
    }
    const float y_max_sub = layout_log_f32(from_bits(0x007fffffu));
    const float y_min_norm = layout_log_f32(from_bits(0x00800000u));
    CHECK(y_max_sub <= y_min_norm);
    CHECK(ulp_diff_finite(y_min_norm, static_cast<float>(std::log(static_cast<double>(from_bits(0x00800000u))))) <= 1u);

    // Exact 1.0f -> +0.0f, range-split seams (2/3 and 4/3), FLT_MAX, and exact powers of 2.
    CHECK(to_bits(layout_log_f32(1.0f)) == 0x00000000u);
    CHECK(layout_log_f32(from_bits(0x3f2aaaaau)) <= layout_log_f32(from_bits(0x3f2aaaabu)));
    CHECK(layout_log_f32(from_bits(0x3faaaaaau)) <= layout_log_f32(from_bits(0x3faaaaabu)));
    CHECK(ulp_diff_finite(layout_log_f32(from_bits(0x7f7fffffu)),
                          static_cast<float>(std::log(static_cast<double>(from_bits(0x7f7fffffu))))) <= 1u);

    // Verify compiled layout_log_f32 actually preserves uncontracted F32 Horner rounding
    // (no FMA contraction) across 1,024 normal mantissas spanning both sides of the 4/3 split.
    for (uint32_t i = 0; i < 1024u; ++i) {
        const uint32_t bits = 0x3f2aaaabu + i * 8191u;
        const float x = from_bits(bits);
        CHECK(to_bits(layout_log_f32(x)) == to_bits(ref_uncontracted_layout_log_normal(x)));
    }

    // inverse_sigmoid_f32 edge cases including clamping and NaN propagation.
    CHECK(to_bits(inverse_sigmoid_f32(0.5f)) == 0x00000000u);
    CHECK(to_bits(inverse_sigmoid_f32(-1.0f)) == to_bits(inverse_sigmoid_f32(0.0f)));
    CHECK(to_bits(inverse_sigmoid_f32(-std::numeric_limits<float>::infinity())) ==
          to_bits(inverse_sigmoid_f32(0.0f)));
    CHECK(to_bits(inverse_sigmoid_f32(2.0f)) == to_bits(inverse_sigmoid_f32(1.0f)));
    CHECK(to_bits(inverse_sigmoid_f32(std::numeric_limits<float>::infinity())) ==
          to_bits(inverse_sigmoid_f32(1.0f)));
    CHECK(std::isnan(inverse_sigmoid_f32(from_bits(0x7fc00000u))));
}

// 3. activation_exp_f32, sigmoid_f32, silu_f32, sigmoid_element_f32 edge cases.
void test_activation_exp_and_sigmoid_edges() {
    using hm::layout::ops::activation_exp_f32;
    using hm::layout::ops::sigmoid_element_f32;
    using hm::layout::ops::sigmoid_f32;
    using hm::layout::ops::silu_f32;

    // Signed zeros, overflow seam, underflow/subnormal band, infinities, NaNs.
    CHECK(to_bits(activation_exp_f32(from_bits(0x00000000u))) == to_bits(1.0f));
    CHECK(to_bits(activation_exp_f32(from_bits(0x80000000u))) == to_bits(1.0f));
    CHECK(std::isfinite(activation_exp_f32(from_bits(0x42b17217u))));  // 88.7228317f: largest finite expf
    CHECK(std::isinf(activation_exp_f32(from_bits(0x42b17218u))) &&
          !std::signbit(activation_exp_f32(from_bits(0x42b17218u))));  // 88.722839f: overflows to +inf
    CHECK(to_bits(activation_exp_f32(from_bits(0x7f800000u))) == 0x7f800000u);
    CHECK(to_bits(activation_exp_f32(from_bits(0xff800000u))) == 0x00000000u);
    CHECK(std::isnan(activation_exp_f32(from_bits(0x7fc00000u))));
    CHECK(std::isnan(activation_exp_f32(from_bits(0xffc00000u))));

    // Subnormal exp output band [-105.0f, -87.33f] and hard flush below -105.0f.
    const float sub_xs[] = {-87.33655f, -88.72284f, -95.0f, -103.0f, -104.0f, -105.0f};
    float prev = std::numeric_limits<float>::infinity();
    for (float x : sub_xs) {
        const float y = activation_exp_f32(x);
        const float ref = static_cast<float>(std::exp(static_cast<double>(x)));
        CHECK(std::isfinite(y) && y >= 0.0f && y <= prev);
        CHECK(ulp_diff_finite(y, ref) <= 2u);
        prev = y;
    }
    CHECK(to_bits(activation_exp_f32(-105.0001f)) == 0x00000000u);

    // sigmoid_f32 / silu_f32 non-finite and extreme negative inputs.
    CHECK(sigmoid_f32(0.0f) == 0.5f && sigmoid_f32(-0.0f) == 0.5f);
    CHECK(sigmoid_f32(std::numeric_limits<float>::infinity()) == 1.0f);
    CHECK(sigmoid_f32(-std::numeric_limits<float>::infinity()) == 0.0f);
    CHECK(sigmoid_f32(-89.0f) == 0.0f); // 1/(1+exp(89)) flushes subnormal range to 0
    CHECK(std::isnan(sigmoid_f32(from_bits(0x7fc00000u))));

    CHECK(to_bits(silu_f32(from_bits(0x00000000u))) == 0x00000000u);
    CHECK(to_bits(silu_f32(from_bits(0x80000000u))) == 0x80000000u);
    CHECK(to_bits(silu_f32(from_bits(0x7f800000u))) == 0x7f800000u);
    // (-inf) / (1 + (+inf)) = (-inf)/(+inf) = NaN (not mathematical 0.0f).
    CHECK(std::isnan(silu_f32(from_bits(0xff800000u))));
    CHECK(std::isnan(silu_f32(from_bits(0x7fc00000u))));

    // sigmoid_element_f32 seam at count - count % 32:
    // count < 32 uses scalar std::exp; count == 33 switches between index 31 and 32.
    const float x_test = -1.2345679f;
    const float expected_vec = sigmoid_f32(x_test);
    const float expected_scalar = 1.0f / (1.0f + std::exp(-x_test));
    CHECK(to_bits(sigmoid_element_f32(x_test, 0u, 31u)) == to_bits(expected_scalar));
    CHECK(to_bits(sigmoid_element_f32(x_test, 31u, 33u)) == to_bits(expected_vec));
    CHECK(to_bits(sigmoid_element_f32(x_test, 32u, 33u)) == to_bits(expected_scalar));
}

// 4. Reduction, LayerNorm(256), box_dot, and SDPA/flash_vector_exp edge cases.
void test_ops_edges() {
    using namespace hm::layout::ops;

    // layout_sum_f32 edge lengths: 0, 1..7, 8, 31, 32, 512, 513, 520, plus cancellation and non-finite.
    CHECK(to_bits(layout_sum_f32(nullptr, 0u)) == 0x00000000u);
    for (size_t n : {size_t{1}, size_t{7}, size_t{8}, size_t{31}, size_t{32},
                     size_t{512}, size_t{513}, size_t{520}}) {
        std::vector<float> v(n, 1.0f);
        CHECK(layout_sum_f32(v.data(), n) == static_cast<float>(n));
    }
    {
        std::vector<float> v(17, 0.0f);
        v[16] = std::numeric_limits<float>::quiet_NaN();
        CHECK(std::isnan(layout_sum_f32(v.data(), v.size())));
    }

    // layer_norm_f32(d=256): in-place == out-of-place bit-for-bit, zero variance, large offset stability,
    // F32 variance overflow (1e20f), and NaN propagation.
    {
        std::vector<float> x(256), w(256, 1.0f), b(256, 0.25f);
        for (size_t i = 0; i < 256; ++i) x[i] = 10000.0f + (static_cast<float>(i) - 127.5f) * 0.01f;
        std::vector<float> y_oop(256), y_ip = x;
        LayerNormParams ln{w.data(), b.data(), 1e-5f};
        layer_norm_f32(x.data(), y_oop.data(), 1, 256, ln);
        layer_norm_f32(y_ip.data(), y_ip.data(), 1, 256, ln);
        for (size_t i = 0; i < 256; ++i) {
            CHECK(to_bits(y_oop[i]) == to_bits(y_ip[i]));
            CHECK(std::isfinite(y_oop[i]));
        }
        // Welford preserves accurate mean/variance at |mean|/std ~ 1.35e4 vs FP64 reference on x.
        double mean64 = 0.0;
        for (float v : x) mean64 += static_cast<double>(v);
        mean64 /= 256.0;
        double var64 = 0.0;
        for (float v : x) {
            const double d = static_cast<double>(v) - mean64;
            var64 += d * d;
        }
        const double inv64 = 1.0 / std::sqrt(var64 / 256.0 + 1e-5);
        for (size_t i = 0; i < 256; ++i) {
            const double ref = (static_cast<double>(x[i]) - mean64) * inv64 + 0.25;
            CHECK(std::fabs(static_cast<double>(y_oop[i]) - ref) < 1e-3);
        }

        // Zero variance constant vector -> exact bias.
        std::vector<float> z(256, 42.0f), zy(256);
        layer_norm_f32(z.data(), zy.data(), 1, 256, ln);
        for (float v : zy) CHECK(v == 0.25f);

        // Constant large finite magnitude (+1e20f > sqrt(FLT_MAX)): true variance is 0,
        // so output must be finite exact bias (no spurious (+inf)*0 -> NaN at lane==0).
        std::vector<float> big_const(256, 1e20f);
        layer_norm_f32(big_const.data(), zy.data(), 1, 256, ln);
        for (float v : zy) {
            CHECK(std::isfinite(v));
            CHECK(v == 0.25f);
        }

        // Alternating large finite magnitude (+/-1e20f): true variance 1e40 overflows F32 m2 -> +inf,
        // so output must explicitly reject via NaN rather than silently returning inv_std=0 -> bias.
        std::vector<float> big(256);
        for (size_t i = 0; i < 256; ++i) big[i] = (i & 1u) ? 1e20f : -1e20f;
        layer_norm_f32(big.data(), zy.data(), 1, 256, ln);
        for (float v : zy) CHECK(std::isnan(v));

        // NaN propagation.
        z[137] = std::numeric_limits<float>::quiet_NaN();
        layer_norm_f32(z.data(), zy.data(), 1, 256, ln);
        CHECK(std::isnan(zy[0]));
    }

    // Generic layer_norm_f32 (d != 256): variance overflow must explicitly emit NaN, not silent bias.
    {
        const size_t d = 16;
        std::vector<float> w(d, 1.0f), b(d, 0.25f), x(d), y(d);
        LayerNormParams ln{w.data(), b.data(), 1e-5f};
        for (size_t i = 0; i < d; ++i) x[i] = (i & 1u) ? 1e20f : -1e20f;
        layer_norm_f32(x.data(), y.data(), 1, d, ln);
        for (float v : y) CHECK(std::isnan(v));

        std::vector<float> c(d, std::ldexp(1.0f, 66));
        layer_norm_f32(c.data(), y.data(), 1, d, ln);
        for (float v : y) CHECK(std::isfinite(v) && v == 0.25f);
    }

    // ReLU (standalone + fused BN) and max_pool2d_k2s1_f32 must propagate NaN (never silence to 0 or neighbor).
    {
        std::vector<float> v(17, 1.0f);
        v[0] = std::numeric_limits<float>::quiet_NaN();
        v[16] = std::numeric_limits<float>::quiet_NaN();
        apply_activation_inplace(v.data(), v.size(), Act::ReLU);
        CHECK(std::isnan(v[0]));
        CHECK(std::isnan(v[16]));
        CHECK(v[1] == 1.0f);

        ExecPool pool(1);
        const float w1 = 1.0f, b0 = 0.0f, rm = 0.0f, rv = 1.0f;
        BatchNormParams bn{&w1, &b0, &rm, &rv, 0.0f, true};
        std::vector<float> bnv(17, 2.0f);
        bnv[0] = std::numeric_limits<float>::quiet_NaN();
        bnv[16] = std::numeric_limits<float>::quiet_NaN();
        batch_norm_2d_inplace(pool, bnv.data(), 1, 17, bn, Act::ReLU);
        CHECK(std::isnan(bnv[0]));
        CHECK(std::isnan(bnv[16]));

        // FrozenBatchNorm must preserve uncontracted (x * scale) + shift rounding:
        // (1 + 2^-13) * (1 - 2^-13) + (-1.0f) == 0.0f uncontracted, vs -2^-26 under FMA contraction.
        const float fa = 1.0f + std::ldexp(1.0f, -13);
        const float fb = 1.0f - std::ldexp(1.0f, -13);
        const float bn_w = fb, bn_b = -1.0f;
        BatchNormParams bn_f{&bn_w, &bn_b, &rm, &rv, 0.0f, true};
        std::vector<float> fv(17, fa);
        batch_norm_2d_inplace(pool, fv.data(), 1, 17, bn_f, Act::None);
        CHECK(to_bits(fv[0]) == 0x00000000u);
        CHECK(to_bits(fv[16]) == 0x00000000u);

        std::vector<float> mp_in = {std::numeric_limits<float>::quiet_NaN(), 1.0f, 2.0f, 3.0f};
        std::vector<float> mp_out(1, 0.0f);
        max_pool2d_k2s1_f32(mp_in.data(), 1, 2, 2, mp_out.data());
        CHECK(std::isnan(mp_out[0]));
    }

    // linear_f32(n=10, k=256, bias) exercises box_dot<4> (cols 0..7) and box_dot<8> (cols 8..9).
    // Engineer a cancellation pair where FMA (1 + 2^-13)*(1 - 2^-13) - 1 = -2^-26 != 0
    // whereas separately rounded F32 mul+add rounds (1 + 2^-13)*(1 - 2^-13) to 1.0f so 1.0f - 1.0f == 0.0f.
    {
        ExecPool pool(1);
        std::vector<float> x(256, 0.0f), w(10u * 256u, 0.0f), bias(10, 0.0f), y(10, 0.0f);
        const float a = 1.0f + std::ldexp(1.0f, -13);
        const float b = 1.0f - std::ldexp(1.0f, -13);
        // Place -1.0f in lane 0 of block 0, and cancelling product a*b in lane 0 of block 1,
        // so acc[0] is already -1.0f before adding products[0] (where an FMA would fuse acc[0] += a*b!).
        x[0] = -1.0f;
        x[16] = a;
        for (size_t j = 0; j < 10; ++j) {
            w[j * 256u + 0u] = 1.0f;
            w[j * 256u + 16u] = b;
        }
        linear_f32(pool, x.data(), w.data(), bias.data(), y.data(), 1, 256, 10, Act::None);
        // Under separate mul+add (box_dot contract), a*b rounds to 1.0f, then (-1.0f) + 1.0f == exact 0.0f.
        // Under contracted FMA, fma(a, b, -1.0f) would be -2^-26 != 0.0f.
        for (size_t j = 0; j < 10; ++j) {
            CHECK(to_bits(y[j]) == 0x00000000u);
        }
    }

    // softmax_rows_f32: cols=15 (scalar), cols=16 (vector), cols=17 (vector+tail), subnormal & extreme spread.
    {
        for (size_t cols : {size_t{1}, size_t{15}, size_t{16}, size_t{17}}) {
            std::vector<float> row(cols, -90.0f);
            row[0] = 0.0f;
            softmax_rows_f32(row.data(), 1, cols);
            CHECK(std::fabs(row[0] - 1.0f) < 1e-6f);
            for (size_t c = 1; c < cols; ++c) {
                CHECK(std::isfinite(row[c]) && row[c] > 0.0f); // activation_exp_f32 preserves -90 subnormal
            }
        }
        std::vector<float> eq = {-1e30f, -1e30f};
        softmax_rows_f32(eq.data(), 1, 2);
        CHECK(eq[0] == 0.5f && eq[1] == 0.5f);

        // NaN and +inf in softmax_rows_f32 must propagate NaN to the entire row.
        for (size_t cols : {size_t{4}, size_t{17}}) {
            std::vector<float> rn(cols, 0.0f);
            rn[0] = std::numeric_limits<float>::quiet_NaN();
            softmax_rows_f32(rn.data(), 1, cols);
            for (float v : rn) CHECK(std::isnan(v));

            std::vector<float> ri(cols, 0.0f);
            ri[0] = std::numeric_limits<float>::infinity();
            softmax_rows_f32(ri.data(), 1, cols);
            for (float v : ri) CHECK(std::isnan(v));
        }
    }

    // self_attention_f32 (sdpa_f32 / flash_vector_exp):
    // (a) seq=17 NaN propagation in BOTH vector lanes (key 0) and scalar tail (key 16).
    // (b) seq=17 finite score overflow (Q/K = 1e20f -> dot*scale = +inf) must emit NaN.
    // (c) seq=513 multi-block online softmax rescale path (block=512) + NaN in block 0 / block 1.
    {
        ExecPool pool(1);
        const size_t d = 4, heads = 1;
        std::vector<float> eye(d * d, 0.0f), zb(d, 0.0f);
        for (size_t i = 0; i < d; ++i) eye[i * d + i] = 1.0f;

        // (a) seq=17 NaN propagation across both vector lanes and scalar tail.
        const size_t seq = 17;
        auto run_sdpa = [&](size_t nan_key_idx) -> std::vector<float> {
            std::vector<float> x(seq * d, 0.0f), out(seq * d, 0.0f);
            for (size_t t = 0; t < seq; ++t) {
                x[t * d + 0] = 1.0f;
                x[t * d + 1] = static_cast<float>(t + 1);
            }
            // Inject NaN into Q/K input of one key row via pos_embed so V remains finite.
            std::vector<float> pos(seq * d, 0.0f);
            pos[nan_key_idx * d + 0] = std::numeric_limits<float>::quiet_NaN();
            self_attention_f32(pool, x.data(), pos.data(), seq, d, heads,
                               eye.data(), zb.data(), eye.data(), zb.data(),
                               eye.data(), zb.data(), eye.data(), zb.data(), out.data());
            return out;
        };

        // For query row 1 (finite query) attending to key 16 (scalar tail NaN): output must be NaN.
        auto out_tail_nan = run_sdpa(16u);
        CHECK(std::isnan(out_tail_nan[1u * d + 1u]));

        // For query row 1 (finite query) attending to key 0 (vector lane 0 NaN): output must be NaN.
        auto out_vec_nan = run_sdpa(0u);
        CHECK(std::isnan(out_vec_nan[1u * d + 1u]));

        // (b) Finite Q/K overflow in dot*scale -> +inf score -> (+inf)-(+inf)=NaN must not be silenced.
        {
            std::vector<float> x(seq * d, 0.0f), pos(seq * d, 0.0f), out(seq * d, 0.0f);
            for (size_t t = 0; t < seq; ++t) {
                x[t * d + 0] = 1.0f;
                x[t * d + 1] = static_cast<float>(t + 1);
            }
            pos[0u * d + 0] = 1e20f;
            pos[1u * d + 0] = 1e20f;
            self_attention_f32(pool, x.data(), pos.data(), seq, d, heads,
                               eye.data(), zb.data(), eye.data(), zb.data(),
                               eye.data(), zb.data(), eye.data(), zb.data(), out.data());
            CHECK(std::isnan(out[1u * d + 1u]));
        }

        // (c) seq=513 triggers online softmax block rescale (block 0: 0..511, block 1: 512).
        const size_t seq_mb = 513;
        std::vector<float> xmb(seq_mb * d, 0.0f), outmb(seq_mb * d, 0.0f);
        for (size_t t = 0; t < seq_mb; ++t) {
            xmb[t * d + 0] = (t == 512u) ? 20.0f : 1.0f;
            xmb[t * d + 1] = (t == 512u) ? 7.0f : 0.0f;
        }
        self_attention_f32(pool, xmb.data(), nullptr, seq_mb, d, heads,
                           eye.data(), zb.data(), eye.data(), zb.data(),
                           eye.data(), zb.data(), eye.data(), zb.data(), outmb.data());
        // Query 0 has dot(q0, k512)/2 = 10 vs 0.5 -> overwhelmingly attends to token 512 (v_1 = 7.0).
        CHECK(std::isfinite(outmb[1]) && std::fabs(outmb[1] - 7.0f) < 0.3f);

        // Multi-block NaN in block 1 (index 512) must propagate NaN to query 0.
        std::vector<float> pos_mb(seq_mb * d, 0.0f);
        pos_mb[512u * d + 0] = std::numeric_limits<float>::quiet_NaN();
        self_attention_f32(pool, xmb.data(), pos_mb.data(), seq_mb, d, heads,
                           eye.data(), zb.data(), eye.data(), zb.data(),
                           eye.data(), zb.data(), eye.data(), zb.data(), outmb.data());
        CHECK(std::isnan(outmb[1]));
    }

    // ms_deform_attn_core_f32 must preserve uncontracted (sample * weight) + dst rounding.
    {
        ExecPool pool(1);
        const float a = 1.0f + std::ldexp(1.0f, -13);
        const float b = 1.0f - std::ldexp(1.0f, -13);
        // 2 levels (1x1 each), 1 point per level at center (0.5, 0.5):
        // level 0 sample=1.0f with weight=-1.0f -> dst=-1.0f;
        // level 1 sample=a with weight=b -> uncontracted (-1.0f + round(a*b)) == 0.0f.
        const std::vector<std::pair<size_t, size_t>> shapes2 = {{1u, 1u}, {1u, 1u}};
        const std::vector<float> val2 = {1.0f, a};
        const std::vector<float> locs = {0.5f, 0.5f, 0.5f, 0.5f};
        const std::vector<float> weights = {-1.0f, b};
        std::vector<float> out(1u, 0.0f);
        ms_deform_attn_core_f32(pool, val2.data(), shapes2, locs.data(), weights.data(),
                                1u, 1u, 1u, 1u, out.data());
        CHECK(to_bits(out[0]) == 0x00000000u);

        // Non-finite sampling location must propagate NaN without int64 float-cast-overflow UB,
        // and huge finite out-of-bounds location (1e30f) must safely yield 0.0f without UB.
        const std::vector<float> locs_nan = {std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.5f, 0.5f};
        ms_deform_attn_core_f32(pool, val2.data(), shapes2, locs_nan.data(), weights.data(),
                                1u, 1u, 1u, 1u, out.data());
        CHECK(std::isnan(out[0]));

        const std::vector<float> locs_oob = {1e30f, 1e30f, -1e30f, -1e30f};
        ms_deform_attn_core_f32(pool, val2.data(), shapes2, locs_oob.data(), weights.data(),
                                1u, 1u, 1u, 1u, out.data());
        CHECK(to_bits(out[0]) == 0x00000000u);
    }
}

// 6. Model forward explicit rejection of NaN and invalid finite overflow before returning output.
void test_model_numeric_rejection() {
    const char *mdir = std::getenv("HALOMESH_LAYOUT_MODEL_DIR");
    if (!mdir || mdir[0] == '\0') return;
    hm::layout::PPDocLayoutV4Model model;
    std::string err;
    CHECK(model.load(mdir, true, err) == HM_OCR_OK);

    const size_t h = model.config().preproc.height;
    const size_t w = model.config().preproc.width;
    hm::layout::ops::ExecPool pool(1);

    // (a) Single NaN pixel in input_chw must fail closed with HM_OCR_ERR_NUMERIC and empty output.
    {
        std::vector<float> chw(3u * h * w, 0.0f);
        chw[12345u] = std::numeric_limits<float>::quiet_NaN();
        hm::layout::ForwardOutput out;
        err.clear();
        const hm_ocr_status_t st = model.forward(pool, chw.data(), h, w, out, nullptr, nullptr, err);
        CHECK(st == HM_OCR_ERR_NUMERIC);
        CHECK(out.logits.empty() && out.pred_boxes.empty());
    }

    // (b) Finite extreme input (1e35f) that overflows internal F32 ops must fail closed with HM_OCR_ERR_NUMERIC.
    {
        std::vector<float> chw(3u * h * w, 1e35f);
        hm::layout::ForwardOutput out;
        err.clear();
        const hm_ocr_status_t st = model.forward(pool, chw.data(), h, w, out, nullptr, nullptr, err);
        CHECK(st == HM_OCR_ERR_NUMERIC);
        CHECK(out.logits.empty() && out.pred_boxes.empty());
    }
}

// 7. Postprocess finite gate: finite ForwardOutput that overflows during page-coordinate scaling
//    (e.g. pred_boxes=1e37f * page_w=1000 -> +inf in quad_xy) must be rejected before publishing.
void test_postprocess_finite_gate() {
    hm::layout::ModelConfig cfg;
    cfg.num_queries = 1;
    cfg.num_labels = 1;

    hm::layout::ForwardOutput fwd;
    fwd.logits = {10.0f}; // sigmoid ~ 1.0 > threshold
    fwd.pred_boxes = {1e37f, 0.5f, 0.4f, 0.4f, 0.6f, 0.4f, 0.6f, 0.6f, 0.4f, 0.6f};
    fwd.relative_order_logits = {0.0f};
    fwd.successor_order_logits = {0.0f};
    fwd.has_warp_params = false;

    hm::layout::PostprocessOptions opt;
    opt.score_threshold = 0.3f;
    opt.enable_nms = false;
    opt.enable_merge_bboxes = false;
    opt.enable_filter_overlap = false;
    opt.enable_large_image_filter = false;
    opt.enable_deform_rectify = false;

    // Overflowing quad_xy (+inf) must fail validate_postprocess_finite.
    hm::layout::PostprocessResult post =
        hm::layout::postprocess_layout(fwd, cfg, opt, nullptr, 1000u, 1000u, 0u);
    // Construct a region with overflowing quad_xy directly as well (since clamp+filter may drop degenerate AABB).
    hm::layout::DecodedRegion dr{};
    dr.score = 0.99f;
    dr.bbox_xyxy[0] = 0.0f;
    dr.bbox_xyxy[1] = 0.0f;
    dr.bbox_xyxy[2] = 100.0f;
    dr.bbox_xyxy[3] = 100.0f;
    dr.quad_xy[0] = std::numeric_limits<float>::infinity();
    post.regions.push_back(dr);

    std::string err;
    CHECK(!hm::layout::validate_postprocess_finite(post, err));
    CHECK(!err.empty());

    // Non-finite warp_params must fail validate_postprocess_finite.
    hm::layout::PostprocessResult post_wp;
    post_wp.warp_params.valid = 1u;
    post_wp.warp_params.roll_deg = std::numeric_limits<float>::quiet_NaN();
    err.clear();
    CHECK(!hm::layout::validate_postprocess_finite(post_wp, err));

    // Clean finite postprocess result must pass.
    hm::layout::PostprocessResult post_ok;
    post_ok.warp_params.valid = 1u;
    post_ok.warp_params.roll_deg = 1.5f;
    post_ok.warp_params.quadrant_conf = 0.99f;
    dr.quad_xy[0] = 10.0f;
    post_ok.regions.push_back(dr);
    err.clear();
    CHECK(hm::layout::validate_postprocess_finite(post_ok, err));
}

// 5. Preprocess bicubic contract-off check on odd resize geometry.
void test_preprocess_edges() {
    hm::layout::PreprocessorConfig cfg;
    cfg.height = 17;
    cfg.width = 19;
    cfg.rescale_factor = 1.0f / 255.0f;
    std::vector<uint8_t> rgb(13u * 11u * 3u);
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<uint8_t>((i * 73u + 19u) & 255u);
    std::vector<float> out1, out2;
    std::string err;
    CHECK(hm::layout::preprocess_rgb8_to_chw_f32(rgb.data(), 11, 13, 0, 10000, cfg, out1, err) == HM_OCR_OK);
    // Re-run with padded stride to prove stride-independence bit-for-bit.
    const uint32_t stride = 11u * 3u + 7u;
    std::vector<uint8_t> padded(13u * stride, 0xAAu);
    for (size_t y = 0; y < 13u; ++y) {
        for (size_t x = 0; x < 11u * 3u; ++x) padded[y * stride + x] = rgb[y * 11u * 3u + x];
    }
    CHECK(hm::layout::preprocess_rgb8_to_chw_f32(padded.data(), 11, 13, stride, 10000, cfg, out2, err) == HM_OCR_OK);
    CHECK(out1.size() == out2.size());
    for (size_t i = 0; i < out1.size(); ++i) {
        CHECK(to_bits(out1[i]) == to_bits(out2[i]));
        CHECK(std::isfinite(out1[i]) && out1[i] >= 0.0f && out1[i] <= 1.0f);
    }
}

} // namespace

int main() {
    test_gelu_edges();
    test_log_edges();
    test_activation_exp_and_sigmoid_edges();
    test_ops_edges();
    test_preprocess_edges();
    test_model_numeric_rejection();
    test_postprocess_finite_gate();
    if (g_failed != 0) {
        std::fprintf(stderr, "Layout F32 edge tests FAILED (%d failures)\n", g_failed);
        return 1;
    }
    std::printf("Layout F32 edge tests PASSED\n");
    return 0;
}
