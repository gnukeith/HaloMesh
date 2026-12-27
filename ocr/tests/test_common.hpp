#pragma once

#include "halomesh_ocr.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// Always-on test assertions (never compiled out under -DNDEBUG).
#define HM_CHECK(cond)                                                                             \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "HM_CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

#define HM_CHECK_NEAR(a, b, tol)                                                                   \
    do {                                                                                           \
        const double hm_a_ = static_cast<double>(a);                                               \
        const double hm_b_ = static_cast<double>(b);                                               \
        const double hm_diff_ = std::fabs(hm_a_ - hm_b_);                                          \
        if (!(hm_diff_ <= static_cast<double>(tol))) {                                             \
            std::fprintf(stderr, "HM_CHECK_NEAR failed at %s:%d: |%.9g - %.9g| = %.9g > %.9g\n",   \
                         __FILE__, __LINE__, hm_a_, hm_b_, hm_diff_, static_cast<double>(tol));    \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

namespace hm::ocr::test {

struct Glyph5x7 {
    char ch;
    uint8_t rows[7];
};

inline std::vector<uint8_t> render_text_rgb8(const char *text, uint32_t w, uint32_t h,
                                             uint32_t scale) {
    static constexpr Glyph5x7 kFont[] = {
        {'A', {0x0e, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11}},
        {'B', {0x1e, 0x11, 0x11, 0x1e, 0x11, 0x11, 0x1e}},
        {'H', {0x11, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11}},
        {'E', {0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x1f}},
        {'L', {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1f}},
        {'O', {0x0e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e}},
        {'C', {0x0e, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0e}},
        {'R', {0x1e, 0x11, 0x11, 0x1e, 0x14, 0x12, 0x11}},
        {' ', {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}},
        {'0', {0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e}},
        {'1', {0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e}},
        {'2', {0x0e, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1f}},
        {'6', {0x06, 0x08, 0x10, 0x1e, 0x11, 0x11, 0x0e}},
    };
    std::vector<uint8_t> img(static_cast<size_t>(w) * h * 3u, 255u);
    const size_t len = std::strlen(text);
    const uint32_t char_w = 6u * scale;
    const uint32_t char_h = 7u * scale;
    const uint32_t total_w = static_cast<uint32_t>(len) * char_w;
    const uint32_t x0 = (w > total_w) ? (w - total_w) / 2u : 0u;
    const uint32_t y0 = (h > char_h) ? (h - char_h) / 2u : 0u;

    for (size_t ci = 0; ci < len; ++ci) {
        const Glyph5x7 *g = nullptr;
        for (const auto &entry : kFont) {
            if (entry.ch == text[ci]) {
                g = &entry;
                break;
            }
        }
        if (!g) continue;
        for (uint32_t r = 0; r < 7; ++r) {
            for (uint32_t c = 0; c < 5; ++c) {
                if ((g->rows[r] & (1u << (4u - c))) == 0) continue;
                for (uint32_t sy = 0; sy < scale; ++sy) {
                    const uint32_t py = y0 + r * scale + sy;
                    if (py >= h) continue;
                    for (uint32_t sx = 0; sx < scale; ++sx) {
                        const uint32_t px =
                            x0 + static_cast<uint32_t>(ci) * char_w + c * scale + sx;
                        if (px >= w) continue;
                        uint8_t *p = img.data() + (static_cast<size_t>(py) * w + px) * 3u;
                        p[0] = 16u;
                        p[1] = 16u;
                        p[2] = 16u;
                    }
                }
            }
        }
    }
    return img;
}

struct ResultSnap {
    std::string text;
    std::vector<int32_t> tokens;
    hm_ocr_crop_stats_t stats{};
};

inline ResultSnap snap_result(const hm_ocr_result_t *res, size_t idx) {
    ResultSnap s;
    const char *txt = nullptr;
    size_t len = 0;
    HM_CHECK(hm_ocr_result_text(res, idx, &txt, &len) == HM_OCR_OK);
    s.text.assign(txt, len);
    const int32_t *ids = nullptr;
    size_t count = 0;
    HM_CHECK(hm_ocr_result_tokens(res, idx, &ids, &count) == HM_OCR_OK);
    if (count) s.tokens.assign(ids, ids + count);
    HM_CHECK(hm_ocr_result_stats(res, idx, &s.stats) == HM_OCR_OK);
    s.stats.vision_ms = 0.0;
    s.stats.prefill_ms = 0.0;
    s.stats.decode_ms = 0.0;
    return s;
}

inline void check_snap_equal(const ResultSnap &a, const ResultSnap &b, bool compare_spec = true) {
    HM_CHECK(a.text == b.text);
    HM_CHECK(a.tokens == b.tokens);
    HM_CHECK(a.stats.status == b.stats.status);
    HM_CHECK(a.stats.resized_width == b.stats.resized_width);
    HM_CHECK(a.stats.resized_height == b.stats.resized_height);
    HM_CHECK(a.stats.grid_h == b.stats.grid_h);
    HM_CHECK(a.stats.grid_w == b.stats.grid_w);
    HM_CHECK(a.stats.visual_tokens == b.stats.visual_tokens);
    HM_CHECK(a.stats.prompt_tokens == b.stats.prompt_tokens);
    HM_CHECK(a.stats.generated_tokens == b.stats.generated_tokens);
    HM_CHECK(a.stats.hit_eos == b.stats.hit_eos);
    HM_CHECK(a.stats.hit_max_tokens == b.stats.hit_max_tokens);
    HM_CHECK(a.stats.hit_repetition_guard == b.stats.hit_repetition_guard);
    if (compare_spec) {
        HM_CHECK(a.stats.spec_proposed == b.stats.spec_proposed);
        HM_CHECK(a.stats.spec_accepted == b.stats.spec_accepted);
        HM_CHECK(a.stats.spec_verify_steps == b.stats.spec_verify_steps);
    }
}

} // namespace hm::ocr::test
