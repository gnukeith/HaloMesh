#include "ops.hpp"
#include "preprocess.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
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

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) return 1e30f;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

void test_preprocess_exact() {
    hm::layout::PreprocessorConfig cfg;
    cfg.height = 8;
    cfg.width = 8;
    cfg.rescale_factor = 1.0f / 255.0f;

    // 1. Constant color image must stay exact constant after bicubic resize.
    {
        std::vector<uint8_t> rgb(5 * 7 * 3);
        for (size_t i = 0; i < 5 * 7; ++i) {
            rgb[i * 3 + 0] = 17;
            rgb[i * 3 + 1] = 128;
            rgb[i * 3 + 2] = 240;
        }
        std::vector<float> out;
        std::string err;
        CHECK(hm::layout::preprocess_rgb8_to_chw_f32(rgb.data(), 7, 5, 0, 10000, cfg, out, err) == HM_OCR_OK);
        CHECK(out.size() == 3u * 8u * 8u);
        for (size_t i = 0; i < 64; ++i) {
            CHECK(std::fabs(out[i] - 17.0f / 255.0f) < 1e-6f);
            CHECK(std::fabs(out[64 + i] - 128.0f / 255.0f) < 1e-6f);
            CHECK(std::fabs(out[128 + i] - 240.0f / 255.0f) < 1e-6f);
        }
    }

    // 2. Identity size preserves exact values + non-compact stride works.
    {
        const uint32_t stride = 8 * 3 + 5;
        std::vector<uint8_t> rgb(8 * stride, 99);
        for (uint32_t y = 0; y < 8; ++y) {
            for (uint32_t x = 0; x < 8; ++x) {
                rgb[y * stride + x * 3 + 0] = static_cast<uint8_t>(y * 16 + x);
                rgb[y * stride + x * 3 + 1] = static_cast<uint8_t>(200 - y * 8);
                rgb[y * stride + x * 3 + 2] = static_cast<uint8_t>(x * 30);
            }
        }
        std::vector<float> out;
        std::string err;
        CHECK(hm::layout::preprocess_rgb8_to_chw_f32(rgb.data(), 8, 8, stride, 10000, cfg, out, err) == HM_OCR_OK);
        CHECK(std::fabs(out[0] - 0.0f) < 1e-7f);
        CHECK(std::fabs(out[3 * 8 + 5] - static_cast<float>(3 * 16 + 5) / 255.0f) < 1e-6f);
        CHECK(std::fabs(out[128 + 7] - 210.0f / 255.0f) < 1e-6f);
    }

    // 3. Overshoot clamping: step edge 0 -> 255 must stay clamped in [0, 1].
    {
        std::vector<uint8_t> rgb(16 * 16 * 3, 0);
        for (size_t y = 0; y < 16; ++y) {
            for (size_t x = 8; x < 16; ++x) {
                rgb[(y * 16 + x) * 3 + 0] = 255;
                rgb[(y * 16 + x) * 3 + 1] = 255;
                rgb[(y * 16 + x) * 3 + 2] = 255;
            }
        }
        hm::layout::PreprocessorConfig big_cfg = cfg;
        big_cfg.height = 31;
        big_cfg.width = 31;
        std::vector<float> out;
        std::string err;
        CHECK(hm::layout::preprocess_rgb8_to_chw_f32(rgb.data(), 16, 16, 0, 10000, big_cfg, out, err) == HM_OCR_OK);
        for (float v : out) {
            CHECK(v >= 0.0f && v <= 1.0f);
        }
    }

    // 4. Invalid inputs fail closed.
    {
        std::vector<uint8_t> rgb(12, 0);
        std::vector<float> out;
        std::string err;
        CHECK(hm::layout::preprocess_rgb8_to_chw_f32(nullptr, 2, 2, 0, 100, cfg, out, err) == HM_OCR_ERR_INVALID);
        CHECK(hm::layout::preprocess_rgb8_to_chw_f32(rgb.data(), 0, 2, 0, 100, cfg, out, err) == HM_OCR_ERR_INVALID);
        CHECK(hm::layout::preprocess_rgb8_to_chw_f32(rgb.data(), 2, 2, 5, 100, cfg, out, err) == HM_OCR_ERR_INVALID);
        CHECK(hm::layout::preprocess_rgb8_to_chw_f32(rgb.data(), 2, 2, 0, 3, cfg, out, err) == HM_OCR_ERR_INVALID);
    }
}

void test_gemm_and_linear() {
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    hm::layout::ops::ExecPool pool(1);

    // Non-multiple-of-6/16/32 edge dimensions: M=19, N=53, K=37.
    const size_t M = 19, N = 53, K = 37;
    std::vector<float> A(M * K), B(K * N), bias(M), C(M * N), ref(M * N);
    for (float &v : A) v = dist(rng);
    for (float &v : B) v = dist(rng);
    for (float &v : bias) v = dist(rng);

    hm::layout::ops::gemm_nn_f32(A.data(), B.data(), C.data(), M, N, K, N, bias.data());
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            double s = bias[i];
            for (size_t p = 0; p < K; ++p) s += static_cast<double>(A[i * K + p]) * static_cast<double>(B[p * N + j]);
            ref[i * N + j] = static_cast<float>(s);
        }
    }
    CHECK(max_abs_diff(C, ref) < 1e-5f);

    // Linear Y[M, N] = X[M, K] * W[N, K]^T + bias[N] with ReLU.
    std::vector<float> W(N * K), lbias(N), Y(M * N), yref(M * N);
    for (float &v : W) v = dist(rng);
    for (float &v : lbias) v = dist(rng);
    hm::layout::ops::linear_f32(pool, A.data(), W.data(), lbias.data(), Y.data(), M, K, N,
                                hm::layout::ops::Act::ReLU);
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            double s = lbias[j];
            for (size_t p = 0; p < K; ++p) s += static_cast<double>(A[i * K + p]) * static_cast<double>(W[j * K + p]);
            float v = static_cast<float>(s);
            yref[i * N + j] = v > 0.0f ? v : 0.0f;
        }
    }
    CHECK(max_abs_diff(Y, yref) < 1e-5f);

    // Multi-thread ExecPool(2) determinism check (must match 1-thread bit-for-bit).
    hm::layout::ops::ExecPool pool2(2);
    std::vector<float> Y2(M * N, 0.0f);
    hm::layout::ops::linear_f32(pool2, A.data(), W.data(), lbias.data(), Y2.data(), M, K, N,
                                hm::layout::ops::Act::ReLU);
    CHECK(max_abs_diff(Y, Y2) == 0.0f);
}

void test_conv2d_dilated_and_dw() {
    std::mt19937 rng(67890);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    hm::layout::ops::ExecPool pool(1);

    // Dilated 3x3 conv (dilation=2, pad=2, like deform_head.body.2) + BN + SiLU.
    {
        const size_t ci = 5, co = 13, h = 9, w = 11, kh = 3, kw = 3, stride = 1, pad = 2, dil = 2;
        std::vector<float> x(ci * h * w), wt(co * ci * kh * kw), b(co);
        std::vector<float> bnw(co), bnb(co), bnm(co), bnv(co);
        for (float &v : x) v = dist(rng);
        for (float &v : wt) v = dist(rng);
        for (float &v : b) v = dist(rng);
        for (size_t i = 0; i < co; ++i) {
            bnw[i] = 0.8f + 0.1f * static_cast<float>(i);
            bnb[i] = -0.1f * static_cast<float>(i);
            bnm[i] = 0.05f * static_cast<float>(i);
            bnv[i] = 0.5f + 0.2f * static_cast<float>(i);
        }
        hm::layout::ops::BatchNormParams bn{bnw.data(), bnb.data(), bnm.data(), bnv.data(), 1e-5f};
        std::vector<float> y(co * h * w), ref(co * h * w);
        hm::layout::ops::conv2d_f32(pool, x.data(), ci, h, w, wt.data(), b.data(),
                                    co, kh, kw, stride, pad, dil, &bn, hm::layout::ops::Act::SiLU, y.data());
        std::vector<float> y_mt(co * h * w, 0.0f);
        hm::layout::ops::ExecPool pool2(2);
        hm::layout::ops::conv2d_f32(pool2, x.data(), ci, h, w, wt.data(), b.data(),
                                    co, kh, kw, stride, pad, dil, &bn, hm::layout::ops::Act::SiLU, y_mt.data());
        CHECK(max_abs_diff(y, y_mt) == 0.0f);
        for (size_t oc = 0; oc < co; ++oc) {
            const float inv = 1.0f / std::sqrt(bnv[oc] + 1e-5f);
            const float sc = bnw[oc] * inv;
            const float sh = bnb[oc] - bnm[oc] * sc;
            for (size_t oy = 0; oy < h; ++oy) {
                for (size_t ox = 0; ox < w; ++ox) {
                    double acc = b[oc];
                    for (size_t ic = 0; ic < ci; ++ic) {
                        for (size_t ky = 0; ky < kh; ++ky) {
                            const ptrdiff_t iy = static_cast<ptrdiff_t>(oy + ky * dil) - static_cast<ptrdiff_t>(pad);
                            if (iy < 0 || iy >= static_cast<ptrdiff_t>(h)) continue;
                            for (size_t kx = 0; kx < kw; ++kx) {
                                const ptrdiff_t ix = static_cast<ptrdiff_t>(ox + kx * dil) - static_cast<ptrdiff_t>(pad);
                                if (ix < 0 || ix >= static_cast<ptrdiff_t>(w)) continue;
                                acc += static_cast<double>(x[(ic * h + static_cast<size_t>(iy)) * w + static_cast<size_t>(ix)]) *
                                       static_cast<double>(wt[((oc * ci + ic) * kh + ky) * kw + kx]);
                            }
                        }
                    }
                    const float bn_v = static_cast<float>(acc) * sc + sh;
                    ref[(oc * h + oy) * w + ox] = hm::layout::ops::silu_f32(bn_v);
                }
            }
        }
        CHECK(max_abs_diff(y, ref) < 1e-5f);
    }

    // 1x1 conv fast path vs naive.
    {
        const size_t ci = 17, co = 29, h = 7, w = 13;
        std::vector<float> x(ci * h * w), wt(co * ci), y(co * h * w), ref(co * h * w);
        for (float &v : x) v = dist(rng);
        for (float &v : wt) v = dist(rng);
        hm::layout::ops::conv2d_f32(pool, x.data(), ci, h, w, wt.data(), nullptr,
                                    co, 1, 1, 1, 0, 1, nullptr, hm::layout::ops::Act::None, y.data());
        for (size_t oc = 0; oc < co; ++oc) {
            for (size_t p = 0; p < h * w; ++p) {
                double s = 0.0;
                for (size_t ic = 0; ic < ci; ++ic) s += wt[oc * ci + ic] * x[ic * h * w + p];
                ref[oc * h * w + p] = static_cast<float>(s);
            }
        }
        CHECK(max_abs_diff(y, ref) < 1e-5f);
    }

    // Cross the vector boundary on either side and check padded tails with bias.
    for (size_t w : {15u, 16u, 17u, 32u, 33u}) {
        for (size_t stride : {1u, 2u}) {
            constexpr size_t h = 7;
            const size_t oh = (h - 1) / stride + 1, ow = (w - 1) / stride + 1;
            std::vector<float> x(h * w), wt(25), y(oh * ow), ref(y.size());
            for (float &v : x) v = dist(rng);
            for (float &v : wt) v = dist(rng);
            const float bias = dist(rng);
            hm::layout::ops::depthwise_conv2d_f32(pool, x.data(), 1, h, w, wt.data(), &bias,
                                                  5, 5, stride, 2, nullptr,
                                                  hm::layout::ops::Act::None, y.data());
            for (size_t i = 0; i < ref.size(); ++i) {
                float acc = bias;
                for (size_t tap = 0; tap < wt.size(); ++tap) {
                    const size_t iy = (i / ow) * stride + tap / 5;
                    const size_t ix = (i % ow) * stride + tap % 5;
                    if (iy >= 2 && iy < h + 2 && ix >= 2 && ix < w + 2)
                        acc = std::fma(x[(iy - 2) * w + ix - 2], wt[tap], acc);
                }
                ref[i] = acc;
            }
            CHECK(std::memcmp(y.data(), ref.data(), y.size() * sizeof(float)) == 0);
        }
    }

    // Depthwise 5x5 stride 1 pad 2 (HGNetV2 light block).
    {
        const size_t c = 7, h = 8, w = 8;
        std::vector<float> x(c * h * w), wt(c * 25), y(c * h * w), ref(c * h * w);
        for (float &v : x) v = dist(rng);
        for (float &v : wt) v = dist(rng);
        hm::layout::ops::depthwise_conv2d_f32(pool, x.data(), c, h, w, wt.data(), nullptr,
                                              5, 5, 1, 2, nullptr, hm::layout::ops::Act::ReLU, y.data());
        for (size_t ch = 0; ch < c; ++ch) {
            for (size_t oy = 0; oy < h; ++oy) {
                for (size_t ox = 0; ox < w; ++ox) {
                    double acc = 0.0;
                    for (size_t ky = 0; ky < 5; ++ky) {
                        const ptrdiff_t iy = static_cast<ptrdiff_t>(oy + ky) - 2;
                        if (iy < 0 || iy >= static_cast<ptrdiff_t>(h)) continue;
                        for (size_t kx = 0; kx < 5; ++kx) {
                            const ptrdiff_t ix = static_cast<ptrdiff_t>(ox + kx) - 2;
                            if (ix < 0 || ix >= static_cast<ptrdiff_t>(w)) continue;
                            acc += x[(ch * h + static_cast<size_t>(iy)) * w + static_cast<size_t>(ix)] *
                                   wt[ch * 25 + ky * 5 + kx];
                        }
                    }
                    float v = static_cast<float>(acc);
                    ref[(ch * h + oy) * w + ox] = v > 0.0f ? v : 0.0f;
                }
            }
        }
        CHECK(max_abs_diff(y, ref) < 1e-5f);
    }
}

void test_grid_sample_and_stem_helpers() {
    hm::layout::ops::ExecPool pool(1);

    // Verify bilinear grid_sample (align_corners=False, zero-pad) on a 2x2 plane [[10,20],[30,40]]:
    // (0.25,0.25)->10, (0.5,0.5)->25, (0.0,0.25)->5 (half zero-pad), (1.5,1.5)->0 (OOB).
    std::vector<float> value = {10.0f, 20.0f, 30.0f, 40.0f};
    std::vector<std::pair<size_t, size_t>> shapes = {{2, 2}};
    std::vector<float> locs = {
        0.25f, 0.25f,
        0.50f, 0.50f,
        0.00f, 0.25f,
        1.50f, 1.50f,
    };
    std::vector<float> weights = {1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<float> out(4, 0.0f);
    hm::layout::ops::ms_deform_attn_core_f32(pool, value.data(), shapes, locs.data(), weights.data(),
                                             4, 1, 1, 1, out.data());
    CHECK(std::fabs(out[0] - 10.0f) < 1e-6f);
    CHECK(std::fabs(out[1] - 25.0f) < 1e-6f);
    CHECK(std::fabs(out[2] - 5.0f) < 1e-6f);
    CHECK(std::fabs(out[3] - 0.0f) < 1e-6f);

    // Stem pad_right_bottom_1 + max_pool2d_k2s1.
    std::vector<float> img = {1.0f, 5.0f, 2.0f, 3.0f}; // 1x2x2
    std::vector<float> padded(1 * 3 * 3), pooled(1 * 2 * 2);
    hm::layout::ops::pad_right_bottom_1_f32(img.data(), 1, 2, 2, padded.data());
    hm::layout::ops::max_pool2d_k2s1_f32(padded.data(), 1, 3, 3, pooled.data());
    // (0,0): max(1,5,2,3)=5; (0,1): max(5,0,3,0)=5; (1,0): max(2,3,0,0)=3; (1,1): max(3,0,0,0)=3.
    CHECK(pooled[0] == 5.0f && pooled[1] == 5.0f && pooled[2] == 3.0f && pooled[3] == 3.0f);

    // Nearest 2x upsample.
    std::vector<float> up(1 * 4 * 4);
    hm::layout::ops::upsample_nearest_2x_f32(img.data(), 1, 2, 2, up.data());
    CHECK(up[0] == 1.0f && up[1] == 1.0f && up[4] == 1.0f && up[5] == 1.0f);
    CHECK(up[2] == 5.0f && up[3] == 5.0f && up[10] == 3.0f && up[15] == 3.0f);
}

void test_layernorm_and_mha() {
    hm::layout::ops::ExecPool pool(1);
    std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> w = {1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<float> b = {0.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> y(4);
    hm::layout::ops::layer_norm_f32(x.data(), y.data(), 1, 4, {w.data(), b.data(), 1e-5f});
    // mean=2.5, var=1.25 -> inv_std=1/sqrt(1.25001)
    const float inv = 1.0f / std::sqrt(1.25f + 1e-5f);
    CHECK(std::fabs(y[0] - (-1.5f * inv)) < 1e-6f);
    CHECK(std::fabs(y[3] - (1.5f * inv)) < 1e-6f);

    // Self-attention identity projection check: pos_embed affects Q/K, NOT V.
    const size_t seq = 2, d = 4, heads = 2;
    std::vector<float> inp = {1.0f, 0.0f, 0.0f, 0.0f,
                              0.0f, 1.0f, 0.0f, 0.0f};
    std::vector<float> pos = {10.0f, 0.0f, 10.0f, 0.0f,
                              0.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> eye(d * d, 0.0f), zero_b(d, 0.0f), out(seq * d);
    for (size_t i = 0; i < d; ++i) eye[i * d + i] = 1.0f;
    hm::layout::ops::self_attention_f32(pool, inp.data(), pos.data(), seq, d, heads,
                                        eye.data(), zero_b.data(),
                                        eye.data(), zero_b.data(),
                                        eye.data(), zero_b.data(),
                                        eye.data(), zero_b.data(), out.data());
    // Token 0 attends ~100% to token 0 (large pos dot product), returning V[0] = inp[0] (NOT inp[0]+pos[0]!).
    CHECK(std::fabs(out[0] - 1.0f) < 1e-4f && std::fabs(out[1] - 0.0f) < 1e-4f);
    CHECK(std::fabs(out[2] - 0.0f) < 1e-4f && std::fabs(out[3] - 0.0f) < 1e-4f);
}

} // namespace

int main() {
    test_preprocess_exact();
    test_gemm_and_linear();
    test_conv2d_dilated_and_dw();
    test_grid_sample_and_stem_helpers();
    test_layernorm_and_mha();
    if (g_failed != 0) {
        std::fprintf(stderr, "Slice 2 tests FAILED (%d failures)\n", g_failed);
        return 1;
    }
    std::printf("Slice 2 tests PASSED\n");
    return 0;
}
