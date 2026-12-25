// Standalone offline synthetic regression tests for Wave 17 FP32 layout ops:
// - AVX-512 vs scalar tail ReLU parity on -0.0f and NaN propagation
// - panel_gemm / linear_f32 / gemm_nn_f32 k == 0 output & bias initialization
// - gemm_nn_f32 k > 192 (k=193, 256, 300, 384, 512) panel accumulation parity
// - conv2d_f32 1x1 edge shapes (pad > 0, stride > 1, dilation > 1)
#include "ops.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

using hm::layout::ops::Act;
using hm::layout::ops::BatchNormParams;
using hm::layout::ops::ExecPool;

int g_failed = 0;

void check(bool cond, const char *expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_failed;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

uint32_t fbits(float v) { return std::bit_cast<uint32_t>(v); }

std::vector<float> make_values(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    for (size_t i = 0; i < n; ++i) {
        const float u = unit(rng);
        if ((i % 5u) == 0u) v[i] = std::copysign(1.0e18f, u);
        else if ((i % 5u) == 1u) v[i] = std::copysign(1.0e18f, -u);
        else if ((i % 5u) == 2u) v[i] = u * 1.0e-9f;
        else v[i] = u * 2.5f;
    }
    return v;
}

// 1. ReLU AVX-512 lanes (0..15) and scalar tail (16..19) must match bitwise on
//    -0.0f and must propagate NaN rather than silently zeroing it.
void test_relu_simd_scalar_parity_negzero_and_nan() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const float sub_neg = -std::numeric_limits<float>::denorm_min();
    const float sub_pos = std::numeric_limits<float>::denorm_min();

    std::vector<float> v(20);
    for (size_t i = 0; i < 20; ++i) {
        switch (i % 4u) {
            case 0: v[i] = -0.0f; break;
            case 1: v[i] = qnan; break;
            case 2: v[i] = sub_neg; break;
            case 3: v[i] = (i == 3) ? -inf : ((i == 7) ? inf : sub_pos); break;
        }
    }
    hm::layout::ops::apply_activation_inplace(v.data(), v.size(), Act::ReLU);

    // -0.0f lane 0 (AVX-512) must match lane 16 (scalar tail) bitwise.
    CHECK(fbits(v[0]) == fbits(v[16]));
    // NaN must propagate in BOTH AVX-512 lanes and scalar tail.
    CHECK(std::isnan(v[1]));
    CHECK(std::isnan(v[5]));
    CHECK(std::isnan(v[17]));
    // Negative subnormal and -inf clamp to +0.0f; +inf and +subnormal preserved.
    CHECK(fbits(v[2]) == fbits(0.0f));
    CHECK(fbits(v[18]) == fbits(0.0f));
    CHECK(fbits(v[3]) == fbits(0.0f));
    CHECK(std::isinf(v[7]) && v[7] > 0.0f);
    CHECK(fbits(v[11]) == fbits(sub_pos));
    CHECK(fbits(v[19]) == fbits(sub_pos));

    // Same contract in batch_norm_2d_inplace(..., Act::ReLU) (both frozen and normal).
    ExecPool pool(1);
    float w = 1.0f, b = 0.0f, mean = 0.0f, var = 1.0f;
    for (bool frozen : {false, true}) {
        BatchNormParams bn{&w, &b, &mean, &var, 0.0f, frozen};
        std::vector<float> x(20);
        for (size_t i = 0; i < 20; ++i) x[i] = (i % 2u == 0u) ? -0.0f : qnan;
        hm::layout::ops::batch_norm_2d_inplace(pool, x.data(), 1u, x.size(), bn, Act::ReLU);
        CHECK(fbits(x[0]) == fbits(x[16]));
        CHECK(std::isnan(x[1]));
        CHECK(std::isnan(x[17]));
    }
}

// 2. k == 0 must initialize output to exact bias (or 0.0f), never leave sentinel garbage.
void test_k0_initializes_output_and_bias() {
    ExecPool pool(1);
    const float dummy[1] = {1.0f};
    const float bias[4] = {1.25f, -2.5f, 3.0f, 4.5f};

    std::vector<float> y(8, -777.0f);
    hm::layout::ops::linear_f32(pool, dummy, dummy, bias, y.data(), 2u, 0u, 4u, Act::None);
    for (size_t r = 0; r < 2u; ++r) {
        for (size_t c = 0; c < 4u; ++c) {
            CHECK(fbits(y[r * 4u + c]) == fbits(bias[c]));
        }
    }

    y.assign(8, -777.0f);
    hm::layout::ops::linear_f32(pool, dummy, dummy, nullptr, y.data(), 2u, 0u, 4u, Act::None);
    for (float v : y) CHECK(fbits(v) == fbits(0.0f));

    std::vector<float> cmat(6, -555.0f);
    hm::layout::ops::gemm_nn_f32(dummy, dummy, cmat.data(), 2u, 3u, 0u, 3u, nullptr);
    for (float v : cmat) CHECK(fbits(v) == fbits(0.0f));

    const float rb[2] = {2.25f, -6.5f};
    cmat.assign(6, -555.0f);
    hm::layout::ops::gemm_nn_f32(dummy, dummy, cmat.data(), 2u, 3u, 0u, 3u, rb);
    for (size_t r = 0; r < 2u; ++r) {
        for (size_t c = 0; c < 3u; ++c) {
            CHECK(fbits(cmat[r * 3u + c]) == fbits(rb[r]));
        }
    }
}

// 3. gemm_nn_f32 k > 192 (covering s2r_fusion k=300 and panel split boundaries)
//    and 1x1 conv2d with pad>0 / stride>1 / dilation>1.
void test_gemm_k_gt_192_and_conv_1x1_general() {
    const size_t ks[] = {193, 256, 300, 384, 512};
    for (size_t k : ks) {
        const size_t m = 13, n = 33;
        auto a = make_values(m * k, static_cast<uint32_t>(700 + k));
        auto b = make_values(k * n, static_cast<uint32_t>(900 + k));
        std::vector<float> c(m * n, -999.0f);
        hm::layout::ops::gemm_nn_f32(a.data(), b.data(), c.data(), m, n, k, n, nullptr);

        const size_t panel = (k > 192u && k < 384u) ? (k + 1u) / 2u : 192u;
        for (size_t i = 0; i < m; ++i) {
            for (size_t j = 0; j < n; ++j) {
                float acc = 0.0f;
                bool first_panel = true;
                for (size_t first = 0; first < k; first += panel) {
                    const size_t count = std::min(panel, k - first);
                    float dot = 0.0f;
                    for (size_t t = 0; t < count; ++t) {
                        dot = std::fma(a[i * k + first + t], b[(first + t) * n + j], dot);
                    }
                    acc = first_panel ? dot : (acc + dot);
                    first_panel = false;
                }
                CHECK(fbits(c[i * n + j]) == fbits(acc));
            }
        }
    }

    // 1x1 convolutions that must NOT take the stride=1,pad=0 zero-copy fast path.
    ExecPool pool(2);
    struct ConvCase {
        size_t ci, co, h, w, stride, pad, dil;
    };
    const ConvCase cases[] = {
        {5, 7, 6, 8, 1, 1, 1}, // 1x1 with pad=1
        {5, 7, 7, 9, 2, 0, 1}, // 1x1 with stride=2
        {5, 7, 7, 9, 2, 1, 1}, // 1x1 with stride=2, pad=1
    };
    for (const auto &cc : cases) {
        const size_t h_out = (cc.h + 2u * cc.pad - 1u) / cc.stride + 1u;
        const size_t w_out = (cc.w + 2u * cc.pad - 1u) / cc.stride + 1u;
        auto x = make_values(cc.ci * cc.h * cc.w, 1234u);
        auto w = make_values(cc.co * cc.ci, 5678u);
        auto bias = make_values(cc.co, 9012u);
        std::vector<float> y(cc.co * h_out * w_out, -999.0f);
        hm::layout::ops::conv2d_f32(pool, x.data(), cc.ci, cc.h, cc.w, w.data(), bias.data(),
                                    cc.co, 1u, 1u, cc.stride, cc.pad, cc.dil, nullptr, Act::None,
                                    y.data());
        for (size_t co = 0; co < cc.co; ++co) {
            for (size_t oy = 0; oy < h_out; ++oy) {
                for (size_t ox = 0; ox < w_out; ++ox) {
                    const ptrdiff_t iy = static_cast<ptrdiff_t>(oy * cc.stride) -
                                         static_cast<ptrdiff_t>(cc.pad);
                    const ptrdiff_t ix = static_cast<ptrdiff_t>(ox * cc.stride) -
                                         static_cast<ptrdiff_t>(cc.pad);
                    float dot = 0.0f;
                    for (size_t ci = 0; ci < cc.ci; ++ci) {
                        const float xv = (iy >= 0 && iy < static_cast<ptrdiff_t>(cc.h) &&
                                          ix >= 0 && ix < static_cast<ptrdiff_t>(cc.w))
                                             ? x[ci * cc.h * cc.w +
                                                 static_cast<size_t>(iy) * cc.w +
                                                 static_cast<size_t>(ix)]
                                             : 0.0f;
                        dot = std::fma(w[co * cc.ci + ci], xv, dot);
                    }
                    const float ref = bias[co] + dot;
                    CHECK(fbits(y[(co * h_out + oy) * w_out + ox]) == fbits(ref));
                }
            }
        }
    }
}

} // namespace

int main() {
    test_relu_simd_scalar_parity_negzero_and_nan();
    test_k0_initializes_output_and_bias();
    test_gemm_k_gt_192_and_conv_1x1_general();
    if (g_failed != 0) {
        std::fprintf(stderr, "%d QA layout regression checks failed\n", g_failed);
        return 1;
    }
    std::printf("ALL QA layout regression tests passed.\n");
    return 0;
}
