#include "halomesh_ocr_layout.h"
#include "postprocess.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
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

void test_quad_geometry() {
    // 1. Axis-aligned overlapping squares: [0,0]-[10,10] and [5,5]-[15,15] -> inter=25.
    const float q1[8] = {0, 0, 10, 0, 10, 10, 0, 10};
    const float q2[8] = {5, 5, 15, 5, 15, 15, 5, 15};
    CHECK(std::fabs(hm::layout::quad_shoelace_area(q1) - 100.0) < 1e-6);
    CHECK(std::fabs(hm::layout::quad_intersection_area(q1, q2) - 25.0) < 1e-6);

    // 2. Rotated diamond inside square: (5,0)-(10,5)-(5,10)-(0,5) -> area=50, fully inside q1.
    const float diamond[8] = {5, 0, 10, 5, 5, 10, 0, 5};
    CHECK(std::fabs(hm::layout::quad_shoelace_area(diamond) - 50.0) < 1e-6);
    CHECK(std::fabs(hm::layout::quad_intersection_area(q1, diamond) - 50.0) < 1e-6);

    // 3. Concave dart quad: (0,0)-(10,0)-(3,3)-(0,10).
    // Area = triangle(0,0)-(10,0)-(3,3) [=15] + triangle(0,0)-(3,3)-(0,10) [=15] = 30.
    const float dart[8] = {0, 0, 10, 0, 3, 3, 0, 10};
    CHECK(std::fabs(hm::layout::quad_shoelace_area(dart) - 30.0) < 1e-6);
    CHECK(std::fabs(hm::layout::quad_valid_area(dart) - 30.0) < 1e-6);
    CHECK(std::fabs(hm::layout::quad_intersection_area(q1, dart) - 30.0) < 1e-6);

    // 4. Self-intersecting bowtie quad: (0,0)-(10,10)-(10,0)-(0,10) -> two triangles of area 25 each = 50.
    const float bowtie[8] = {0, 0, 10, 10, 10, 0, 0, 10};
    CHECK(std::fabs(hm::layout::quad_valid_area(bowtie) - 50.0) < 1e-6);
    CHECK(std::fabs(hm::layout::quad_intersection_area(q1, bowtie) - 50.0) < 1e-6);

    // 5. Disjoint quads -> exact 0.
    const float q3[8] = {20, 20, 30, 20, 30, 30, 20, 30};
    CHECK(hm::layout::quad_intersection_area(q1, q3) == 0.0);
}

void test_reading_order_d2ro() {
    // 4 queries: 2 -> 0 -> 3 -> 1, PLUS a weak cycle edge 1 -> 2 (weight 0.5 vs strong 5.0)
    // that DFS cycle removal must break cleanly, yielding exact order: 2=0, 0=1, 3=2, 1=3.
    const size_t Q = 4;
    std::vector<float> succ(Q * Q, -5.0f);
    std::vector<float> rel(Q * Q, 0.0f);
    for (size_t i = 0; i < Q; ++i) succ[i * Q + i] = -1e4f;
    succ[2 * Q + 0] = 5.0f;
    succ[0 * Q + 3] = 5.0f;
    succ[3 * Q + 1] = 5.0f;
    succ[1 * Q + 2] = 0.5f; // weakest edge in cycle -> must be dropped

    const std::vector<uint32_t> qis = {0, 1, 2, 3, 2}; // duplicate query 2 gets same rank!
    auto ranks = hm::layout::decode_reading_order(qis, rel.data(), succ.data(), Q);
    CHECK(ranks.size() == 5u);
    CHECK(ranks[2] == 0u);
    CHECK(ranks[0] == 1u);
    CHECK(ranks[3] == 2u);
    CHECK(ranks[1] == 3u);
    CHECK(ranks[4] == ranks[2]);

    // Two disconnected components {0} and {1}: relative logits say 1 before 0 (rel[1,0] = +6, rel[0,1] = -6).
    const size_t Q2 = 2;
    std::vector<float> succ2(4, -5.0f);
    succ2[0] = succ2[3] = -1e4f;
    std::vector<float> rel2 = {0.0f, -6.0f, 6.0f, 0.0f};
    auto r2 = hm::layout::decode_reading_order({0, 1}, rel2.data(), succ2.data(), Q2);
    CHECK(r2[1] == 0u && r2[0] == 1u);
}

void test_deform_rectification_plan() {
    // 1. Low confidence (<0.9) -> no correction.
    {
        auto p = hm::layout::plan_page_correction(1000, 1400, {90.0f, 0.85f, 0.0f, 0.0f, 0.0f},
                                                  0.9f, 2.0f, 2.0f, 2.0f);
        CHECK(!p.has_homography && p.rot90_k == 0);
    }
    // 2. Pure 90 deg quarter turn (residual 0.5 deg < 2.0) -> lossless rot90_k = 3 (undo +90).
    {
        auto p = hm::layout::plan_page_correction(1000, 1400, {90.5f, 0.99f, 0.2f, 0.0f, 0.0f},
                                                  0.9f, 2.0f, 2.0f, 2.0f);
        CHECK(!p.has_homography && p.rot90_k == 3);
    }
    // 3. Significant tilt (roll = 8.0 deg >= 2.0) -> full homography.
    {
        auto p = hm::layout::plan_page_correction(1000, 1400, {8.0f, 0.98f, 0.0f, 0.05f, -0.02f},
                                                  0.9f, 2.0f, 2.0f, 2.0f);
        CHECK(p.has_homography && p.rot90_k == 0);
    }
    // 4. Synthetic end-to-end postprocess rot90 crop pixel verification (2x3 red/green/blue crop rotated CCW 90 -> 3x2).
    {
        hm::layout::ModelConfig cfg;
        cfg.num_queries = 1;
        cfg.num_labels = 25;
        hm::layout::ForwardOutput fwd;
        fwd.logits.assign(25, -10.0f);
        fwd.logits[22] = 5.0f; // text
        // quad covering [10,20]..[20,40] in a 100x100 image -> cx=0.15, cy=0.30, dx=+-0.05, dy=+-0.10
        fwd.pred_boxes = {0.15f, 0.30f, 0.45f, 0.40f, 0.55f, 0.40f, 0.55f, 0.60f, 0.45f, 0.60f};
        fwd.relative_order_logits = {0.0f};
        fwd.successor_order_logits = {-1e4f};
        fwd.has_warp_params = true;
        fwd.warp_params = {90.0f, 0.99f, 0.0f, 0.0f, 0.0f}; // pure +90 turn -> rot90_k = 3 (270 CCW = 90 CW)

        std::vector<uint8_t> rgb(100 * 100 * 3, 255);
        // Mark top-left corner of crop (x=10, y=20) red (200, 10, 20).
        rgb[(20 * 100 + 10) * 3 + 0] = 200;
        rgb[(20 * 100 + 10) * 3 + 1] = 10;
        rgb[(20 * 100 + 10) * 3 + 2] = 20;

        hm::layout::PostprocessOptions opt;
        opt.enable_deform_rectify = true;
        auto post = hm::layout::postprocess_layout(fwd, cfg, opt, rgb.data(), 100, 100, 0);
        CHECK(post.warp_params.applied_rot90_k == 3u && post.warp_params.applied_homography == 0u);
        CHECK(post.regions.size() == 1u && post.regions[0].is_rectified);
        // Original crop was 10x20; rot90_k=3 swaps to 20x10.
        CHECK(post.regions[0].rectified_width == 20u && post.regions[0].rectified_height == 10u);
        // k=3 sends (x=0, y=0) -> (dx = ch - 1 - 0 = 19, dy = 0).
        const uint8_t *px = post.regions[0].rectified_rgb.data() + (0u * 20u + 19u) * 3u;
        CHECK(px[0] == 200 && px[1] == 10 && px[2] == 20);
    }
}

void test_c_abi_task_mapping_and_fail_closed() {
    CHECK(std::strcmp(hm_layout_class_name(21), "table") == 0);
    CHECK(std::strcmp(hm_layout_class_name(22), "text") == 0);
    CHECK(hm_layout_class_name(25) == nullptr);

    CHECK(hm_layout_suggested_task(21, 0, 0) == HM_OCR_TASK_TABLE);
    CHECK(hm_layout_suggested_task(5, 0, 0) == HM_OCR_TASK_FORMULA);
    CHECK(hm_layout_suggested_task(15, 0, 0) == HM_OCR_TASK_FORMULA);
    CHECK(hm_layout_suggested_task(11, 0, 0) == HM_OCR_TASK_OCR); // formula_number -> OCR
    CHECK(hm_layout_suggested_task(3, 0, 0) == HM_OCR_TASK_OCR);
    CHECK(hm_layout_suggested_task(3, 1, 0) == HM_OCR_TASK_CHART);
    CHECK(hm_layout_suggested_task(20, 0, 0) == HM_OCR_TASK_OCR);
    CHECK(hm_layout_suggested_task(20, 0, 1) == HM_OCR_TASK_SEAL);

    // Invalid ABI version / struct_size / flags fail closed.
    hm_layout_config_t cfg;
    hm_layout_config_init(&cfg);
    cfg.model_dir = "/nonexistent";
    hm_layout_engine_t *eng = nullptr;
    char err[256] = {};

    cfg.abi_version = 999u;
    CHECK(hm_layout_open(&cfg, &eng, err, sizeof(err)) == HM_OCR_ERR_INVALID);
    hm_layout_config_init(&cfg);
    cfg.model_dir = "/nonexistent";
    cfg.flags = (1u << 30);
    CHECK(hm_layout_open(&cfg, &eng, err, sizeof(err)) == HM_OCR_ERR_UNSUPPORTED);
    hm_layout_config_init(&cfg);
    cfg.model_dir = "/nonexistent";
    cfg.score_threshold = std::nanf("");
    CHECK(hm_layout_open(&cfg, &eng, err, sizeof(err)) == HM_OCR_ERR_INVALID);
    cfg.score_threshold = 1.0f;
    CHECK(hm_layout_open(&cfg, &eng, err, sizeof(err)) == HM_OCR_ERR_INVALID);
    hm_layout_config_init(&cfg);
    cfg.model_dir = "/nonexistent";
    cfg.threads = 257u;
    CHECK(hm_layout_open(&cfg, &eng, err, sizeof(err)) == HM_OCR_ERR_INVALID);
    CHECK(eng == nullptr);
    hm_layout_close(nullptr);
}

void test_filter_boxes_overlap_rules() {
    hm::layout::ModelConfig cfg;
    cfg.num_queries = 5;
    cfg.num_labels = 25;
    hm::layout::ForwardOutput fwd;
    fwd.logits.assign(5 * 25, -10.0f);
    fwd.pred_boxes.assign(5 * 10, 0.0f);
    fwd.relative_order_logits.assign(25, 0.0f);
    fwd.successor_order_logits.assign(25, -5.0f);
    for (size_t i = 0; i < 5; ++i) fwd.successor_order_logits[i * 5 + i] = -1e4f;

    auto set_box = [&](size_t q, uint32_t cls, float cx, float cy, float hw, float hh) {
        fwd.logits[q * 25 + cls] = 5.0f;
        float *b = fwd.pred_boxes.data() + q * 10;
        b[0] = cx; b[1] = cy;
        b[2] = 0.5f - hw; b[3] = 0.5f - hh;
        b[4] = 0.5f + hw; b[5] = 0.5f - hh;
        b[6] = 0.5f + hw; b[7] = 0.5f + hh;
        b[8] = 0.5f - hw; b[9] = 0.5f + hh;
    };
    // q0: reference (cls=18) -> dropped by filter_boxes
    set_box(0, 18, 0.10f, 0.10f, 0.05f, 0.05f);
    // q1: sliver text (< 6px wide on 100x100) -> dropped
    set_box(1, 22, 0.30f, 0.10f, 0.02f, 0.05f);
    // q2: large table [10,50]-[90,90] + q3: smaller text inside it [20,55]-[80,85] -> text dropped
    set_box(2, 21, 0.50f, 0.70f, 0.40f, 0.20f);
    set_box(3, 22, 0.50f, 0.70f, 0.30f, 0.15f);
    // q4: image overlapping same table -> protected pair {table, image}, BOTH kept
    set_box(4, 14, 0.50f, 0.70f, 0.20f, 0.10f);

    hm::layout::PostprocessOptions opt;
    opt.enable_nms = false;
    opt.enable_merge_bboxes = false;
    opt.enable_filter_overlap = true;
    auto post = hm::layout::postprocess_layout(fwd, cfg, opt, nullptr, 100, 100, 0);
    CHECK(post.regions.size() == 2u);
    bool has_table = false, has_image = false;
    for (const auto &r : post.regions) {
        if (r.class_id == 21u) has_table = true;
        if (r.class_id == 14u) has_image = true;
    }
    CHECK(has_table && has_image);
}

std::vector<uint8_t> make_doc_page(uint32_t w, uint32_t h) {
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
    fill_rect(w / 5, h / 12, (w * 4) / 5, h / 8, 25);
    for (uint32_t line = 0; line < 8; ++line) {
        const uint32_t y0 = h / 5 + line * (h / 32);
        fill_rect(w / 10, y0, (w * 9) / 10, y0 + (h / 64), 30);
    }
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

void test_real_dev_model_c_abi_vtable() {
    const char *env = std::getenv("HALOMESH_LAYOUT_MODEL_DIR");
    if (!env || env[0] == '\0') {
        std::printf("SKIP real dev model C ABI vtable check (HALOMESH_LAYOUT_MODEL_DIR unset)\n");
        return;
    }

    char err[256] = {};
    hm_layout_model_info_t vinfo{};
    CHECK(hm_layout_validate_model(env, &vinfo, err, sizeof(err)) == HM_OCR_OK);
    CHECK(vinfo.total_tensors == 931u && vinfo.f32_tensors == 889u && vinfo.i64_tensors == 42u);
    CHECK(vinfo.active_f32_tensors == 858u && vinfo.dead_f32_tensors == 31u);

    hm_layout_config_t cfg;
    hm_layout_config_init(&cfg);
    cfg.model_dir = env;
    cfg.enable_filter_overlap = 0u; // inspect raw LayoutAnalysisProcess boxes (both table + text)
    cfg.enable_deform_rectify = 1u;
    cfg.deform_min_roll = 0.1f; // force rectification path to exercise warpPerspective crop

    hm_layout_engine_t *eng = nullptr;
    hm_ocr_status_t st = hm_layout_open(&cfg, &eng, err, sizeof(err));
    if (st != HM_OCR_OK) std::fprintf(stderr, "hm_layout_open err: %s\n", err);
    CHECK(st == HM_OCR_OK && eng != nullptr);

    hm_ocr_layout_vtable_t vt{};
    CHECK(hm_layout_fill_vtable(eng, &vt) == HM_OCR_OK);
    CHECK(vt.abi_version == HM_OCR_ABI_VERSION);
    CHECK(vt.struct_size == sizeof(hm_ocr_layout_vtable_t));
    CHECK(vt.ctx == eng && vt.detect_page && vt.release_regions && vt.purge_owner);

    const uint32_t w = 1000, h = 1400;
    auto rgb = make_doc_page(w, h);
    const hm_ocr_layout_region_t *regions = nullptr;
    size_t count = 0;
    void *token = nullptr;

    // owner_id == 0 must fail closed.
    CHECK(vt.detect_page(vt.ctx, 0, rgb.data(), w, h, 0, 0, &regions, &count, &token, err, sizeof(err)) ==
          HM_OCR_ERR_INVALID);
    CHECK(vt.purge_owner(vt.ctx, 0, err, sizeof(err)) == HM_OCR_ERR_INVALID);

    // Timeout == 1 ms on 1-core FP32 model must fail closed with HM_OCR_ERR_TIMEOUT.
    CHECK(vt.detect_page(vt.ctx, 77, rgb.data(), w, h, 0, 1, &regions, &count, &token, err, sizeof(err)) ==
          HM_OCR_ERR_TIMEOUT);
    CHECK(token == nullptr);

    // Normal end-to-end detect_page through C ABI vtable.
    st = vt.detect_page(vt.ctx, 42, rgb.data(), w, h, 0, 60000, &regions, &count, &token, err, sizeof(err));
    if (st != HM_OCR_OK) std::fprintf(stderr, "detect_page err: %s\n", err);
    CHECK(st == HM_OCR_OK && token != nullptr && count >= 1u && regions != nullptr);

    hm_layout_warp_params_t wp{};
    CHECK(hm_layout_token_warp_params(eng, token, &wp) == HM_OCR_OK);
    CHECK(wp.valid == 1u && wp.applied_homography == 1u);
    std::printf("C ABI detect_page: count=%zu warp=(roll=%.2f conf=%.4f homography=%u)\n",
                count, wp.roll_deg, wp.quadrant_conf, wp.applied_homography);

    bool found_table = false;
    for (size_t i = 0; i < count; ++i) {
        const auto &r = regions[i];
        CHECK(r.reading_order == i);
        CHECK(r.class_id < 25u);
        CHECK(r.score >= 0.3f && r.score <= 1.0f);
        CHECK(r.bbox_xyxy[2] > r.bbox_xyxy[0] && r.bbox_xyxy[3] > r.bbox_xyxy[1]);
        CHECK(r.is_rectified == 1u && r.rectified_rgb != nullptr &&
              r.rectified_width >= 2u && r.rectified_height >= 2u &&
              r.rectified_stride == r.rectified_width * 3u);
        if (r.class_id == 21u && r.suggested_task == HM_OCR_TASK_TABLE) found_table = true;
        std::printf("  region[%zu]: order=%u cls=%u (%s) task=%d score=%.4f box=[%.1f,%.1f,%.1f,%.1f] rect=%ux%u\n",
                    i, r.reading_order, r.class_id, hm_layout_class_name(r.class_id),
                    static_cast<int>(r.suggested_task), r.score,
                    r.bbox_xyxy[0], r.bbox_xyxy[1], r.bbox_xyxy[2], r.bbox_xyxy[3],
                    r.rectified_width, r.rectified_height);
    }
    CHECK(found_table);

    // Purge owner scrubs buffers cleanly in-place without UAF; then release_regions frees.
    CHECK(vt.purge_owner(vt.ctx, 42, err, sizeof(err)) == HM_OCR_OK);
    CHECK(regions[0].score == 0.0f); // scrubbed by explicit_bzero!
    vt.release_regions(vt.ctx, token);
    CHECK(hm_layout_token_warp_params(eng, token, &wp) == HM_OCR_ERR_INVALID);

    // Concurrent in-flight cancellation via purge_owner while detect_page is running.
    {
        hm_ocr_status_t worker_st = HM_OCR_OK;
        const hm_ocr_layout_region_t *r2 = nullptr;
        size_t c2 = 0;
        void *t2 = nullptr;
        char werr[128] = {};
        std::atomic<bool> started{false};
        std::thread worker([&]() {
            started.store(true, std::memory_order_release);
            worker_st = vt.detect_page(vt.ctx, 99, rgb.data(), w, h, 0, 60000,
                                       &r2, &c2, &t2, werr, sizeof(werr));
        });
        while (!started.load(std::memory_order_acquire)) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        CHECK(vt.purge_owner(vt.ctx, 99, err, sizeof(err)) == HM_OCR_OK);
        worker.join();
        CHECK(worker_st == HM_OCR_ERR_CANCELLED && t2 == nullptr);
    }

    hm_layout_close(eng);

    // Also verify default enable_filter_overlap=1 on the real model (prunes table contained
    // inside the page-spanning synthetic text box per PaddleX filter_boxes).
    {
        hm_layout_config_t fcfg;
        hm_layout_config_init(&fcfg);
        fcfg.model_dir = env;
        hm_layout_engine_t *feng = nullptr;
        CHECK(hm_layout_open(&fcfg, &feng, err, sizeof(err)) == HM_OCR_OK && feng != nullptr);
        hm_ocr_layout_vtable_t fvt{};
        CHECK(hm_layout_fill_vtable(feng, &fvt) == HM_OCR_OK);
        const hm_ocr_layout_region_t *freg = nullptr;
        size_t fcnt = 0;
        void *ftok = nullptr;
        CHECK(fvt.detect_page(fvt.ctx, 55, rgb.data(), w, h, 0, 60000, &freg, &fcnt, &ftok, err, sizeof(err)) ==
              HM_OCR_OK);
        CHECK(fcnt == 1u && freg != nullptr && freg[0].is_rectified == 0u);
        fvt.release_regions(fvt.ctx, ftok);
        hm_layout_close(feng);
    }
}

} // namespace

int main() {
    test_quad_geometry();
    test_reading_order_d2ro();
    test_deform_rectification_plan();
    test_c_abi_task_mapping_and_fail_closed();
    test_filter_boxes_overlap_rules();
    test_real_dev_model_c_abi_vtable();
    if (g_failed != 0) {
        std::fprintf(stderr, "Slice 4 tests FAILED (%d failures)\n", g_failed);
        return 1;
    }
    std::printf("Slice 4 tests PASSED\n");
    return 0;
}
