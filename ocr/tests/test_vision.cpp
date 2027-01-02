#include "kernels.hpp"
#include "model.hpp"
#include "test_common.hpp"
#include "vision.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

using namespace hm::ocr;

void test_smart_resize_anchors() {
    SmartResizeResult g{};
    std::string err;

    // Min pixels anchor (28x28 -> upscaled to 336x336, N=576, V=144).
    HM_CHECK(compute_smart_resize(28, 28, 14, 2, 112896, 1003520, g, err) == HM_OCR_OK);
    HM_CHECK(g.resized_h == 336 && g.resized_w == 336);
    HM_CHECK(g.grid_h == 24 && g.grid_w == 24);
    HM_CHECK(g.num_patches == 576 && g.num_visual_tokens == 144);

    // Mid anchor from D1_ocr_roofline.py: 812x588 -> 58x42 patches, V=609.
    HM_CHECK(compute_smart_resize(812, 588, 14, 2, 112896, 1003520, g, err) == HM_OCR_OK);
    HM_CHECK(g.resized_h == 812 && g.resized_w == 588);
    HM_CHECK(g.grid_h == 58 && g.grid_w == 42);
    HM_CHECK(g.num_patches == 2436 && g.num_visual_tokens == 609);

    // Max pixels cap: 2000x2000 -> scaled down <= 1,003,520 pixels, divisible by 28.
    HM_CHECK(compute_smart_resize(2000, 2000, 14, 2, 112896, 1003520, g, err) == HM_OCR_OK);
    HM_CHECK(g.resized_h % 28 == 0 && g.resized_w % 28 == 0);
    HM_CHECK(static_cast<uint64_t>(g.resized_h) * g.resized_w <= 1003520ull);
    HM_CHECK(g.num_visual_tokens <= 1280u);

    // Extreme aspect ratio >= 200 MUST fail closed.
    HM_CHECK(compute_smart_resize(10, 2000, 14, 2, 112896, 1003520, g, err) == HM_OCR_ERR_INVALID);
    HM_CHECK(compute_smart_resize(0, 100, 14, 2, 112896, 1003520, g, err) == HM_OCR_ERR_INVALID);
    std::cout << "[PASS] smart_resize anchors & aspect>=200 fail-closed tests\n";
}

void test_pos_interp_and_rope_2d() {
    // 1. Bilinear position interpolation: 2x2 grid with linear values f(y,x) = 10*y + x.
    const uint32_t G = 2, H = 4;
    std::vector<uint16_t> pos(G * G * H);
    for (uint32_t y = 0; y < G; ++y) {
        for (uint32_t x = 0; x < G; ++x) {
            float v = static_cast<float>(10 * y + x);
            for (uint32_t d = 0; d < H; ++d) {
                pos[(y * G + x) * H + d] = kernels::f32_to_bf16(v + static_cast<float>(d));
            }
        }
    }
    // Identity 2x2 -> exact recovery.
    std::vector<float> out;
    interpolate_pos_embedding_2d(pos.data(), G, H, 2, 2, out);
    for (size_t i = 0; i < pos.size(); ++i) {
        HM_CHECK_NEAR(out[i], kernels::bf16_to_f32(pos[i]), 1e-6);
    }
    // Upsample 2x2 -> 4x4 with align_corners=False:
    // y=0 -> sy=clamp(-0.25,0,1)=0; y=1 -> sy=0.25; y=2 -> sy=0.75; y=3 -> sy=1.0.
    interpolate_pos_embedding_2d(pos.data(), G, H, 4, 4, out);
    HM_CHECK_NEAR(out[(1 * 4 + 2) * H + 0], 10.0f * 0.25f + 0.75f, 1e-5);
    HM_CHECK_NEAR(out[(2 * 4 + 1) * H + 3], 10.0f * 0.75f + 0.25f + 3.0f, 1e-5);

    // 2. 2D SigLIP RoPE: exact orthogonality + relative-position invariance for head_dim=72!
    const uint32_t gh = 5, gw = 6, nh = 2, hd = 72;
    std::vector<float> cos_h, sin_h;
    build_vision_rope_2d(gh, gw, hd, 10000.0, cos_h, sin_h);

    std::vector<float> q(gh * gw * nh * hd), k(gh * gw * nh * hd);
    for (uint32_t p = 0; p < gh * gw; ++p) {
        for (uint32_t h = 0; h < nh; ++h) {
            for (uint32_t d = 0; d < hd; ++d) {
                // Identical base vectors at every patch to test pure relative invariance.
                q[(p * nh + h) * hd + d] = std::sin(0.13f * static_cast<float>(d + 1 + h * 7));
                k[(p * nh + h) * hd + d] = std::cos(0.17f * static_cast<float>(d + 2 + h * 5));
            }
        }
    }
    float norm_before = 0.0f;
    for (uint32_t d = 0; d < hd; ++d) norm_before += q[d] * q[d];

    std::vector<float> q_orig = q;
    apply_vision_rope_2d_inplace(q.data(), gh * gw, nh, hd, cos_h.data(), sin_h.data());
    apply_vision_rope_2d_inplace(k.data(), gh * gw, nh, hd, cos_h.data(), sin_h.data());

    // Position (0, 0) must be exact identity!
    for (uint32_t d = 0; d < hd; ++d) {
        HM_CHECK_NEAR(q[d], q_orig[d], 1e-7);
    }
    // Norm preservation at non-zero patch (3, 4).
    const size_t idx_34 = (3u * gw + 4u) * nh * hd;
    float norm_after = 0.0f;
    for (uint32_t d = 0; d < hd; ++d) norm_after += q[idx_34 + d] * q[idx_34 + d];
    HM_CHECK_NEAR(norm_after, norm_before, 1e-5);

    // Relative-position invariance: dot(q(1,1), k(3,4)) == dot(q(2,2), k(4,5))!
    auto dot_pair = [&](uint32_t y1, uint32_t x1, uint32_t y2, uint32_t x2) {
        const float *qv = q.data() + (y1 * gw + x1) * nh * hd;
        const float *kv = k.data() + (y2 * gw + x2) * nh * hd;
        double s = 0.0;
        for (uint32_t d = 0; d < hd; ++d) s += double(qv[d]) * double(kv[d]);
        return s;
    };
    const double d1 = dot_pair(1, 1, 3, 4);
    const double d2 = dot_pair(2, 2, 4, 5);
    const double d_diff = dot_pair(1, 1, 4, 3);
    HM_CHECK_NEAR(d1, d2, 1e-5);
    HM_CHECK(std::fabs(d1 - d_diff) > 1e-2);
    std::cout << "[PASS] 2D bilinear pos_embed & exact 2D SigLIP RoPE tests\n";
}

void test_real_vision_forward_if_present() {
    const char *dir = std::getenv("HALOMESH_OCR_MODEL_DIR");
    if (!dir || dir[0] == '\0') {
        std::cout << "[SKIP] real vision forward check (set HALOMESH_OCR_MODEL_DIR)\n";
        return;
    }
    RecognitionModel model;
    std::string err;
    HM_CHECK(model.load(dir, false, err) == HM_OCR_OK);

    // Use a 112x112 multi-token crop (8x8=64 patches -> 4x4=16 merged visual tokens)
    // to run the ACTUAL 27-layer PaddleOCR-VL-1.8 vision weights + mlp_AR on dev CPU!
    std::vector<uint8_t> rgb(112u * 112u * 3u);
    for (uint32_t y = 0; y < 112; ++y) {
        for (uint32_t x = 0; x < 112; ++x) {
            rgb[(y * 112 + x) * 3 + 0] = static_cast<uint8_t>((x * 2) & 0xffu);
            rgb[(y * 112 + x) * 3 + 1] = static_cast<uint8_t>((y * 2) & 0xffu);
            rgb[(y * 112 + x) * 3 + 2] = static_cast<uint8_t>((x + y) & 0xffu);
        }
    }

    VisionOutput out_direct{};
    hm_ocr_status_t st = run_vision_encoder(model, nullptr, rgb.data(), 112, 112, 112 * 3, 12544,
                                            12544, 1, nullptr, out_direct, err);
    if (st != HM_OCR_OK) {
        std::cerr << "real vision direct failed: " << err << "\n";
        std::abort();
    }
    HM_CHECK(out_direct.geom.num_patches == 64u);
    HM_CHECK(out_direct.geom.num_visual_tokens == 16u);
    HM_CHECK(out_direct.visual_embeds.size() == 16u * 1024u);
    HM_CHECK(kernels::is_all_finite(out_direct.visual_embeds.data(), out_direct.visual_embeds.size()));

    // Check non-trivial real embedding energy (not all zero / saturated).
    double l2 = 0.0;
    for (float v : out_direct.visual_embeds) l2 += double(v) * double(v);
    l2 = std::sqrt(l2);
    HM_CHECK(l2 > 0.1 && l2 < 1e4);

    // Compare packed 12x32 N32_K2 against direct mmap on the real 27-layer weights!
    PackedVisionWeights packed;
    packed.build(model);
    VisionOutput out_packed{};
    st = run_vision_encoder(model, &packed, rgb.data(), 112, 112, 112 * 3, 12544, 12544, 1, nullptr,
                            out_packed, err);
    HM_CHECK(st == HM_OCR_OK);
    HM_CHECK(out_packed.visual_embeds.size() == out_direct.visual_embeds.size());

    double dot = 0.0, n1 = 0.0, n2 = 0.0, max_diff = 0.0;
    for (size_t i = 0; i < out_direct.visual_embeds.size(); ++i) {
        const double a = out_direct.visual_embeds[i];
        const double b = out_packed.visual_embeds[i];
        dot += a * b;
        n1 += a * a;
        n2 += b * b;
        max_diff = std::max(max_diff, std::fabs(a - b));
    }
    const double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2));
    // D1 §6.3 G2 parity bar (>= 0.99995) across 27 BF16-rounded ViT layers + mlp_AR
    // The streamed and prepacked weight panels must also match exactly.
    HM_CHECK(max_diff == 0.0);
    HM_CHECK(cos_sim >= 0.99995);
    std::cout << "[PASS] real 27L PaddleOCR-VL-1.8 vision + mlp_AR forward: L2=" << l2
              << " direct_vs_packed cos=" << cos_sim << " max_diff=" << max_diff
              << " direct_ms=" << out_direct.elapsed_ms << " packed_ms=" << out_packed.elapsed_ms
              << "\n";
}

} // namespace

int main() {
    test_smart_resize_anchors();
    test_pos_interp_and_rope_2d();
    test_real_vision_forward_if_present();
    return 0;
}
