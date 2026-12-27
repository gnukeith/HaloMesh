#include "halomesh_ocr.h"
#include "test_common.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <thread>
#include <vector>

namespace {

constexpr int side = 800;
using Page = std::vector<uint8_t>;

void label(Page &page, int x, int y, std::string_view text, int scale) {
    constexpr std::string_view letters = " ABCEHLOR0126";
    constexpr unsigned char rows[][7] = {
        {}, {14,17,17,31,17,17,17}, {30,17,17,30,17,17,30}, {14,17,16,16,16,17,14},
        {31,16,16,30,16,16,31}, {17,17,17,31,17,17,17}, {16,16,16,16,16,16,31},
        {14,17,17,17,17,17,14}, {30,17,17,30,20,18,17}, {14,17,19,21,25,17,14},
        {4,12,4,4,4,4,14}, {14,17,1,2,4,8,31}, {6,8,16,30,17,17,14}
    };
    for (char ch : text) {
        size_t glyph = letters.find(ch);
        HM_CHECK(glyph != letters.npos);
        for (int dy = 0; dy < 7 * scale; ++dy) {
            for (int dx = 0; dx < 5 * scale; ++dx) {
                if (rows[glyph][dy / scale] & (16 >> (dx / scale)))
                    std::memset(&page[((y + dy) * side + x + dx) * 3], 16, 3);
            }
        }
        x += 6 * scale;
    }
}

Page table_page() {
    Page page(side * side * 3, 255);
    for (int row = 0; row < 3; ++row) {
        label(page, 140, 230 + 100 * row, row == 0 ? "A" : row == 1 ? "B" : "C", 6);
        label(page, 440, 230 + 100 * row, row == 0 ? "12" : row == 1 ? "20" : "26", 6);
    }
    for (int x : {100, 400, 700})
        for (int y = 200; y <= 500; ++y) std::memset(&page[(y * side + x) * 3], 0, 9);
    for (int top : {200, 300, 400, 500})
        for (int y = top; y < top + 3; ++y) std::memset(&page[(y * side + 100) * 3], 0, 1800);
    return page;
}

void check_page(hm_ocr_engine_t *engine, const Page &page, bool table) {
    char err[256]{};
    hm_ocr_crop_input_t image{};
    image.struct_size = sizeof(image);
    image.width = image.height = side;
    image.data = page.data();
    image.data_len = page.size();
    hm_ocr_result_t *result = nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    const auto status = hm_ocr_parse_page(engine, 7, &image, 0, &result, err, sizeof(err));
    const double total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (status != HM_OCR_OK) std::fprintf(stderr, "parse failed: %s\n", err);
    HM_CHECK(status == HM_OCR_OK && result);
    HM_CHECK(hm_ocr_result_count(result) == (table ? 1u : 2u));
    double vision_ms = 0.0, prefill_ms = 0.0, decode_ms = 0.0;
    for (size_t i = 0; i < hm_ocr_result_count(result); ++i) {
        hm_ocr_layout_region_t r{};
        hm_ocr_crop_stats_t stats{};
        HM_CHECK(hm_ocr_result_region(result, i, &r) == HM_OCR_OK);
        HM_CHECK(r.reading_order == i && r.class_id < 25 && r.score >= 0.3f && r.score <= 1);
        HM_CHECK(!r.rectified_rgb && r.bbox_xyxy[0] < r.bbox_xyxy[2] && r.bbox_xyxy[1] < r.bbox_xyxy[3]);
        HM_CHECK(r.suggested_task == (table ? HM_OCR_TASK_TABLE : HM_OCR_TASK_OCR));
        HM_CHECK(hm_ocr_result_stats(result, i, &stats) == HM_OCR_OK);
        HM_CHECK(stats.status == HM_OCR_OK && stats.hit_eos && stats.visual_tokens > 0);
        vision_ms += stats.vision_ms;
        prefill_ms += stats.prefill_ms;
        decode_ms += stats.decode_ms;
        const int32_t *ids = nullptr;
        size_t count = 0;
        HM_CHECK(hm_ocr_result_tokens(result, i, &ids, &count) == HM_OCR_OK);
        HM_CHECK(ids && count == stats.generated_tokens && count > 1);
        const char *text = nullptr;
        size_t len = 0;
        HM_CHECK(hm_ocr_result_text(result, i, &text, &len) == HM_OCR_OK);
        std::fprintf(stderr, "region %zu, class %u: %.*s\n", i, r.class_id, int(len), text);
        std::string_view expected = table ? "<fcel>A<fcel>12<nl><fcel>B<fcel>20<nl><fcel>C<fcel>26<nl>"
                                          : i == 0 ? "HELLO 2026" : "OCR 120\nHELLO 10";
        HM_CHECK(std::string_view(text, len) == expected);
    }
    const double layout_ms = std::max(0.0, total_ms - (vision_ms + prefill_ms + decode_ms));
    std::fprintf(stderr,
                 "timing (%s): total_ms=%.2f layout_ms=%.2f vision_ms=%.2f prefill_ms=%.2f decode_ms=%.2f\n",
                 table ? "table" : "text", total_ms, layout_ms, vision_ms, prefill_ms, decode_ms);
    hm_ocr_result_free(result);
    HM_CHECK(hm_ocr_purge_owner(engine, 7, err, sizeof(err)) == HM_OCR_OK);
}

void check_cancellation(hm_ocr_engine_t *engine, const Page &page) {
    hm_ocr_crop_input_t image{};
    image.struct_size = sizeof(image);
    image.width = image.height = side;
    image.data = page.data();
    image.data_len = page.size();
    char err[256]{};
    hm_ocr_result_t *result = nullptr;
    HM_CHECK(hm_ocr_parse_page(engine, 7, &image, 1, &result, err, sizeof(err)) == HM_OCR_ERR_TIMEOUT);
    HM_CHECK(!result && err[0]);
    auto invalid = image;
    invalid.height = 4;
    HM_CHECK(hm_ocr_parse_page(engine, 7, &invalid, 1, &result, err, sizeof(err)) == HM_OCR_ERR_INVALID);
    HM_CHECK(!result && err[0]);
    invalid.format = HM_OCR_PIXFMT_ENCODED;
    invalid.data_len = 1;
    HM_CHECK(hm_ocr_parse_page(engine, 7, &invalid, 0, &result, err, sizeof(err)) == HM_OCR_ERR_INVALID);
    HM_CHECK(!result && err[0]);

    // The engine has one slot. Observe admission via the public busy status, without a timer race.
    std::atomic<bool> done{false};
    std::thread worker([&] {
        char msg[256]{};
        hm_ocr_result_t *out = nullptr;
        hm_ocr_status_t st;
        do {
            st = hm_ocr_parse_page(engine, 7, &image, 0, &out, msg, sizeof(msg));
        } while (st == HM_OCR_ERR_BUSY);
        done = true;
        HM_CHECK(st == HM_OCR_ERR_CANCELLED && !out && msg[0]);
    });
    for (;;) {
        HM_CHECK(!done);
        auto st = hm_ocr_recognize_crops(engine, 8, &invalid, 1, 0, &result, err, sizeof(err));
        HM_CHECK(!result);
        if (st == HM_OCR_ERR_BUSY) break;
        HM_CHECK(st == HM_OCR_ERR_INVALID);
        std::this_thread::yield();
    }
    HM_CHECK(hm_ocr_purge_owner(engine, 8, err, sizeof(err)) == HM_OCR_OK);
    HM_CHECK(hm_ocr_purge_owner(engine, 7, err, sizeof(err)) == HM_OCR_OK);
    worker.join();
}

} // namespace

int main() {
    hm_ocr_config_t cfg{};
    cfg.abi_version = HM_OCR_ABI_VERSION;
    cfg.struct_size = sizeof(cfg);
    cfg.recognition_model_dir = std::getenv("HALOMESH_OCR_MODEL_DIR");
    const char *layout = std::getenv("HALOMESH_LAYOUT_MODEL_DIR");
    HM_CHECK(cfg.recognition_model_dir && layout);
    cfg.max_in_flight_crops = 1;
    if (const char *thr_env = std::getenv("HALOMESH_OCR_TEST_THREADS")) {
        const long parsed = std::strtol(thr_env, nullptr, 10);
        if (parsed > 0 && parsed <= 256) cfg.threads_per_worker = static_cast<uint32_t>(parsed);
    }
    cfg.flags = HM_OCR_FLAG_PACK_N32;
    cfg.default_timeout_ms = 300000;
    cfg.max_new_tokens = 64;
    char err[256]{};
    hm_ocr_engine_t *eng = nullptr;
    HM_CHECK(hm_ocr_open_native(&cfg, nullptr, &eng, err, sizeof(err)) == HM_OCR_ERR_INVALID);
    HM_CHECK(!eng && err[0]);
    HM_CHECK(hm_ocr_open_native(&cfg, cfg.recognition_model_dir, &eng, err, sizeof(err)) != HM_OCR_OK);
    HM_CHECK(!eng && err[0]);
    HM_CHECK(hm_ocr_open_native(&cfg, layout, &eng, err, sizeof(err)) == HM_OCR_OK && eng);
    Page page(side * side * 3, 255);
    label(page, 124, 74, "HELLO 2026", 9);
    label(page, 100, 510, "OCR 120", 7);
    label(page, 100, 586, "HELLO 10", 7);
    check_cancellation(eng, page);
    check_page(eng, page, false);
    Page rotated(page.size());
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x)
            std::copy_n(&page[(y * side + x) * 3], 3, &rotated[((side - 1 - x) * side + y) * 3]);
    check_page(eng, rotated, false);
    check_page(eng, table_page(), true);
    hm_ocr_close(eng);
}
