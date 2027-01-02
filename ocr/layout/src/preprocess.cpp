#include "preprocess.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace hm::layout {

namespace {

// Keys cubic kernel with a = -0.75 (matches PyTorch/torchvision bicubic antialias=False
// and OpenCV INTER_CUBIC).
inline float cubic_weight_m075(float x) noexcept {
    const float ax = std::fabs(x);
    if (ax <= 1.0f) {
        return ((1.25f * ax - 2.25f) * ax) * ax + 1.0f;
    }
    if (ax < 2.0f) {
        return (((-0.75f * ax + 3.75f) * ax) - 6.0f) * ax + 3.0f;
    }
    return 0.0f;
}

struct CubicTap4 {
    int32_t idx[4];
    float w[4];
};

std::vector<CubicTap4> build_cubic_taps(uint32_t in_size, uint32_t out_size) {
    std::vector<CubicTap4> taps(out_size);
    const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
    const int32_t max_idx = static_cast<int32_t>(in_size) - 1;
    for (uint32_t o = 0; o < out_size; ++o) {
        const double src = (static_cast<double>(o) + 0.5) * scale - 0.5;
        const int32_t base = static_cast<int32_t>(std::floor(src));
        const float u = static_cast<float>(src - static_cast<double>(base));
        CubicTap4 t{};
        float wsum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const int32_t raw = base + (k - 1);
            t.idx[k] = std::clamp(raw, int32_t{0}, max_idx);
            t.w[k] = cubic_weight_m075(u - static_cast<float>(k - 1));
            wsum += t.w[k];
        }
        if (wsum != 0.0f) {
            const float inv = 1.0f / wsum;
            for (int k = 0; k < 4; ++k) t.w[k] *= inv;
        }
        taps[o] = t;
    }
    return taps;
}

void resample_row_h(const uint8_t *src_row,
                    const std::vector<CubicTap4> &xtaps,
                    float *dst_row) noexcept {
    const size_t out_w = xtaps.size();
    for (size_t x = 0; x < out_w; ++x) {
        const CubicTap4 &t = xtaps[x];
        const uint8_t *p0 = src_row + static_cast<size_t>(t.idx[0]) * 3u;
        const uint8_t *p1 = src_row + static_cast<size_t>(t.idx[1]) * 3u;
        const uint8_t *p2 = src_row + static_cast<size_t>(t.idx[2]) * 3u;
        const uint8_t *p3 = src_row + static_cast<size_t>(t.idx[3]) * 3u;
        const float w0 = t.w[0], w1 = t.w[1], w2 = t.w[2], w3 = t.w[3];
        dst_row[x * 3u + 0u] = w0 * static_cast<float>(p0[0]) + w1 * static_cast<float>(p1[0]) +
                               w2 * static_cast<float>(p2[0]) + w3 * static_cast<float>(p3[0]);
        dst_row[x * 3u + 1u] = w0 * static_cast<float>(p0[1]) + w1 * static_cast<float>(p1[1]) +
                               w2 * static_cast<float>(p2[1]) + w3 * static_cast<float>(p3[1]);
        dst_row[x * 3u + 2u] = w0 * static_cast<float>(p0[2]) + w1 * static_cast<float>(p1[2]) +
                               w2 * static_cast<float>(p2[2]) + w3 * static_cast<float>(p3[2]);
    }
}

} // namespace

hm_ocr_status_t preprocess_rgb8_to_chw_f32(const uint8_t *rgb,
                                           uint32_t width,
                                           uint32_t height,
                                           uint32_t stride_bytes,
                                           uint32_t max_image_pixels,
                                           const PreprocessorConfig &cfg,
                                           std::vector<float> &out_chw,
                                           std::string &err) {
    if (!rgb) {
        err = "input RGB pointer is null";
        return HM_OCR_ERR_INVALID;
    }
    if (width == 0 || height == 0) {
        err = "input image dimensions must be non-zero";
        return HM_OCR_ERR_INVALID;
    }
    if (cfg.width == 0 || cfg.height == 0) {
        err = "preprocessor output dimensions must be non-zero";
        return HM_OCR_ERR_MODEL;
    }
    const uint64_t pixels = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    if (max_image_pixels > 0 && pixels > static_cast<uint64_t>(max_image_pixels)) {
        err = "input image exceeds configured max_image_pixels limit";
        return HM_OCR_ERR_INVALID;
    }
    const uint64_t min_stride = static_cast<uint64_t>(width) * 3ull;
    if (min_stride > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        err = "input image row stride overflow";
        return HM_OCR_ERR_INVALID;
    }
    const uint32_t stride = (stride_bytes == 0) ? static_cast<uint32_t>(min_stride) : stride_bytes;
    if (stride < static_cast<uint32_t>(min_stride)) {
        err = "input stride_bytes smaller than width * 3";
        return HM_OCR_ERR_INVALID;
    }

    const uint32_t out_w = cfg.width;
    const uint32_t out_h = cfg.height;
    const size_t plane = static_cast<size_t>(out_w) * static_cast<size_t>(out_h);
    out_chw.resize(3u * plane);

    const float scale_c[3] = {
        (cfg.do_rescale ? cfg.rescale_factor : 1.0f) / (cfg.do_normalize ? cfg.image_std[0] : 1.0f),
        (cfg.do_rescale ? cfg.rescale_factor : 1.0f) / (cfg.do_normalize ? cfg.image_std[1] : 1.0f),
        (cfg.do_rescale ? cfg.rescale_factor : 1.0f) / (cfg.do_normalize ? cfg.image_std[2] : 1.0f),
    };
    const float bias_c[3] = {
        cfg.do_normalize ? (-cfg.image_mean[0] / cfg.image_std[0]) : 0.0f,
        cfg.do_normalize ? (-cfg.image_mean[1] / cfg.image_std[1]) : 0.0f,
        cfg.do_normalize ? (-cfg.image_mean[2] / cfg.image_std[2]) : 0.0f,
    };

    float *dst_r = out_chw.data();
    float *dst_g = out_chw.data() + plane;
    float *dst_b = out_chw.data() + 2u * plane;

    // Exact fast path when input already matches target resolution.
    if (width == out_w && height == out_h) {
        for (uint32_t y = 0; y < out_h; ++y) {
            const uint8_t *row = rgb + static_cast<size_t>(y) * stride;
            const size_t row_off = static_cast<size_t>(y) * out_w;
            for (uint32_t x = 0; x < out_w; ++x) {
                dst_r[row_off + x] = static_cast<float>(row[x * 3u + 0u]) * scale_c[0] + bias_c[0];
                dst_g[row_off + x] = static_cast<float>(row[x * 3u + 1u]) * scale_c[1] + bias_c[1];
                dst_b[row_off + x] = static_cast<float>(row[x * 3u + 2u]) * scale_c[2] + bias_c[2];
            }
        }
        return HM_OCR_OK;
    }

    const std::vector<CubicTap4> xtaps = build_cubic_taps(width, out_w);
    const std::vector<CubicTap4> ytaps = build_cubic_taps(height, out_h);

    // 4-slot direct-mapped cache indexed by (sy & 3): any 4 consecutive source
    // rows [base-1..base+2] map to 4 distinct slots with zero eviction aliasing.
    const size_t hrow_floats = static_cast<size_t>(out_w) * 3u;
    std::vector<float> hcache(4u * hrow_floats, 0.0f);
    std::array<int32_t, 4> cached_sy = {-1, -1, -1, -1};

    auto get_hrow = [&](int32_t sy) -> const float * {
        const uint32_t slot = static_cast<uint32_t>(sy) & 3u;
        float *buf = hcache.data() + slot * hrow_floats;
        if (cached_sy[slot] != sy) {
            cached_sy[slot] = sy;
            const uint8_t *src_row = rgb + static_cast<size_t>(sy) * stride;
            resample_row_h(src_row, xtaps, buf);
        }
        return buf;
    };

    for (uint32_t y = 0; y < out_h; ++y) {
        const CubicTap4 &ty = ytaps[y];
        const float *r0 = get_hrow(ty.idx[0]);
        const float *r1 = get_hrow(ty.idx[1]);
        const float *r2 = get_hrow(ty.idx[2]);
        const float *r3 = get_hrow(ty.idx[3]);
        const float wy0 = ty.w[0], wy1 = ty.w[1], wy2 = ty.w[2], wy3 = ty.w[3];
        const size_t row_off = static_cast<size_t>(y) * out_w;

        for (uint32_t x = 0; x < out_w; ++x) {
            const size_t i0 = static_cast<size_t>(x) * 3u;
            const float vr = wy0 * r0[i0 + 0u] + wy1 * r1[i0 + 0u] + wy2 * r2[i0 + 0u] + wy3 * r3[i0 + 0u];
            const float vg = wy0 * r0[i0 + 1u] + wy1 * r1[i0 + 1u] + wy2 * r2[i0 + 1u] + wy3 * r3[i0 + 1u];
            const float vb = wy0 * r0[i0 + 2u] + wy1 * r1[i0 + 2u] + wy2 * r2[i0 + 2u] + wy3 * r3[i0 + 2u];

            // Match PPDocLayoutV4ImageProcessor: round-to-even + clamp [0, 255] uint8 before rescale.
            const float qr = std::clamp(std::nearbyintf(vr), 0.0f, 255.0f);
            const float qg = std::clamp(std::nearbyintf(vg), 0.0f, 255.0f);
            const float qb = std::clamp(std::nearbyintf(vb), 0.0f, 255.0f);

            dst_r[row_off + x] = qr * scale_c[0] + bias_c[0];
            dst_g[row_off + x] = qg * scale_c[1] + bias_c[1];
            dst_b[row_off + x] = qb * scale_c[2] + bias_c[2];
        }
    }
    return HM_OCR_OK;
}

} // namespace hm::layout
