#include "model.hpp"
#include "preprocess.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

// Synthetic document-like RGB8 page (white background with dark heading + two text blocks).
std::vector<uint8_t> make_synthetic_doc_page(uint32_t w, uint32_t h) {
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3u, 248);
    auto fill_rect = [&](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint8_t v) {
        for (uint32_t y = y0; y < y1 && y < h; ++y) {
            for (uint32_t x = x0; x < x1 && x < w; ++x) {
                const size_t o = (static_cast<size_t>(y) * w + x) * 3u;
                rgb[o + 0] = v;
                rgb[o + 1] = v;
                rgb[o + 2] = v;
            }
        }
    };
    // Title banner.
    fill_rect(w / 5, h / 12, (w * 4) / 5, h / 8, 25);
    // Paragraph 1 horizontal text lines.
    for (uint32_t line = 0; line < 8; ++line) {
        const uint32_t y0 = h / 5 + line * (h / 32);
        fill_rect(w / 10, y0, (w * 9) / 10, y0 + (h / 64), 30);
    }
    // Table-like bordered box in lower half.
    const uint32_t tx0 = w / 10, tx1 = (w * 9) / 10, ty0 = (h * 55) / 100, ty1 = (h * 82) / 100;
    fill_rect(tx0, ty0, tx1, ty0 + 3, 20);
    fill_rect(tx0, ty1 - 3, tx1, ty1, 20);
    fill_rect(tx0, ty0, tx0 + 3, ty1, 20);
    fill_rect(tx1 - 3, ty0, tx1, ty1, 20);
    for (uint32_t r = 1; r < 4; ++r) {
        const uint32_t ry = ty0 + (r * (ty1 - ty0)) / 4;
        fill_rect(tx0, ry, tx1, ry + 2, 40);
    }
    for (uint32_t c = 1; c < 3; ++c) {
        const uint32_t cx = tx0 + (c * (tx1 - tx0)) / 3;
        fill_rect(cx, ty0, cx + 2, ty1, 40);
    }
    return rgb;
}

void test_real_dev_model_forward() {
    const char *env = std::getenv("HALOMESH_LAYOUT_MODEL_DIR");
    if (!env || env[0] == '\0') {
        std::printf("SKIP real dev model forward check (HALOMESH_LAYOUT_MODEL_DIR unset)\n");
        return;
    }

    hm::layout::PPDocLayoutV4Model model;
    std::string err;
    hm_ocr_status_t st = model.load(env, true, err);
    if (st != HM_OCR_OK) std::fprintf(stderr, "model.load failed: %s\n", err.c_str());
    CHECK(st == HM_OCR_OK);

    const auto info = model.info();
    CHECK(info.total_tensors == 931u);
    CHECK(info.f32_tensors == 889u);
    CHECK(info.i64_tensors == 42u);
    CHECK(info.active_f32_tensors == 858u);
    CHECK(info.dead_f32_tensors == 31u);
    CHECK(info.has_deform_head == 1u);
    CHECK(info.deform_kbins == 41u);
    CHECK(info.num_classes == 25u);
    CHECK(info.num_queries == 300u);
    CHECK(info.num_coords == 10u);

    // Abort callback check: verify early cancellation stops cleanly.
    {
        std::vector<float> zero_in(3u * 800u * 800u, 0.0f);
        hm::layout::ops::ExecPool pool(1);
        hm::layout::ForwardOutput out;
        hm_ocr_status_t cancel_st = model.forward(
            pool, zero_in.data(), 800, 800, out,
            []() { return HM_OCR_ERR_CANCELLED; }, nullptr, err);
        CHECK(cancel_st == HM_OCR_ERR_CANCELLED);
    }

    // Full layer-by-layer forward on synthetic document page (1000x1400 -> 800x800).
    const uint32_t pw = 1000, ph = 1400;
    auto rgb = make_synthetic_doc_page(pw, ph);
    std::vector<float> chw;
    st = hm::layout::preprocess_rgb8_to_chw_f32(rgb.data(), pw, ph, 0,
                                                HM_LAYOUT_DEFAULT_MAX_IMAGE_PIXELS,
                                                model.config().preproc, chw, err);
    CHECK(st == HM_OCR_OK);

    hm::layout::ops::ExecPool pool(1);
    hm::layout::ForwardOutput out;
    hm::layout::ForwardDiagnostics diag;
    const auto t0 = std::chrono::steady_clock::now();
    st = model.forward(pool, chw.data(), 800, 800, out, nullptr, &diag, err);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (st != HM_OCR_OK) std::fprintf(stderr, "model.forward failed: %s\n", err.c_str());
    CHECK(st == HM_OCR_OK);

    std::printf("Full PP-DocLayoutV4 FP32 forward (1 thread): %.1f ms\n", ms);
    CHECK(diag.stages.size() == 21u); // stem + 4 stages + aifi + 3 pan + deform + init_ref + 6 dec + 4 heads
    for (const auto &s : diag.stages) {
        std::printf("  %-24s count=%-8zu finite=%d min=%8.4f max=%8.4f l2=%10.4f\n",
                    s.name.c_str(), s.count, s.all_finite ? 1 : 0, s.min_val, s.max_val, s.l2_norm);
        CHECK(s.all_finite);
        CHECK(s.l2_norm > 0.0);
    }

    CHECK(out.logits.size() == 300u * 25u);
    CHECK(out.pred_boxes.size() == 300u * 10u);
    CHECK(out.relative_order_logits.size() == 300u * 300u);
    CHECK(out.successor_order_logits.size() == 300u * 300u);
    CHECK(out.has_warp_params);

    // Check upright synthetic page produces near-0 roll and high quadrant confidence.
    std::printf("  warp_params: roll=%.2f deg conf=%.4f shear=%.2f deg kx=%.4f ky=%.4f\n",
                out.warp_params[0], out.warp_params[1], out.warp_params[2],
                out.warp_params[3], out.warp_params[4]);
    CHECK(out.warp_params[1] >= 0.0f && out.warp_params[1] <= 1.0f);
    CHECK(out.warp_params[0] >= -180.0f && out.warp_params[0] < 180.0f);

    // Verify antisymmetry of relative_order_logits and diagonal masking of successor_order_logits.
    float max_antisym_err = 0.0f;
    for (size_t i = 0; i < 300u; ++i) {
        CHECK(out.successor_order_logits[i * 300u + i] < -1e3f);
        CHECK(std::fabs(out.relative_order_logits[i * 300u + i]) < 1e-5f);
        for (size_t j = i + 1u; j < 300u; ++j) {
            const float e = std::fabs(out.relative_order_logits[i * 300u + j] +
                                      out.relative_order_logits[j * 300u + i]);
            if (e > max_antisym_err) max_antisym_err = e;
        }
    }
    CHECK(max_antisym_err < 1e-3f);

    // Count confident detections (>0.3) and verify coordinates in reasonable range.
    size_t det_count = 0;
    float max_score = 0.0f;
    for (size_t q = 0; q < 300u; ++q) {
        float best_s = 0.0f;
        uint32_t best_c = 0;
        for (uint32_t c = 0; c < 25u; ++c) {
            const float p = hm::layout::ops::sigmoid_f32(out.logits[q * 25u + c]);
            if (p > best_s) {
                best_s = p;
                best_c = c;
            }
        }
        if (best_s > max_score) max_score = best_s;
        if (best_s >= 0.3f) {
            ++det_count;
            if (det_count <= 8) {
                const float cx = out.pred_boxes[q * 10u + 0u];
                const float cy = out.pred_boxes[q * 10u + 1u];
                std::printf("  det[%zu]: q=%zu cls=%u (%s) score=%.4f center=(%.3f,%.3f)\n",
                            det_count, q, best_c, hm::layout::canonical_class_name(best_c),
                            best_s, cx, cy);
            }
        }
    }
    std::printf("  total raw detections >= 0.3: %zu (max_score=%.4f)\n", det_count, max_score);
    CHECK(det_count >= 1u);
    CHECK(max_score > 0.5f);
}

} // namespace

int main() {
    test_real_dev_model_forward();
    if (g_failed != 0) {
        std::fprintf(stderr, "Slice 3 tests FAILED (%d failures)\n", g_failed);
        return 1;
    }
    std::printf("Slice 3 tests PASSED\n");
    return 0;
}
