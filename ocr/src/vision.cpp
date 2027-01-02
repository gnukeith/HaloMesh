#include "vision.hpp"
#include "kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace hm::ocr {

using kernels::round_bf16;

namespace {

constexpr size_t kMaxEncodedBytes = 32ull << 20;
constexpr uint64_t kMaxImageDim = 16384ull;
constexpr uint64_t kMaxImagePixels = 16ull * 1024ull * 1024ull;

bool check_raw_dims(uint64_t w, uint64_t h) {
    return w > 0 && h > 0 && w <= kMaxImageDim && h <= kMaxImageDim && w * h <= kMaxImagePixels;
}

bool png_probe_dims(const uint8_t *b, size_t len, uint64_t &w, uint64_t &h) {
    if (len < 24 || b[0] != 0x89 || b[1] != 'P' || b[2] != 'N' || b[3] != 'G' || b[4] != 0x0d ||
        b[5] != 0x0a || b[6] != 0x1a || b[7] != 0x0a) {
        return false;
    }
    if (b[12] != 'I' || b[13] != 'H' || b[14] != 'D' || b[15] != 'R') return false;
    w = (uint64_t(b[16]) << 24) | (uint64_t(b[17]) << 16) | (uint64_t(b[18]) << 8) | b[19];
    h = (uint64_t(b[20]) << 24) | (uint64_t(b[21]) << 16) | (uint64_t(b[22]) << 8) | b[23];
    return true;
}

bool jpeg_probe_dims(const uint8_t *b, size_t len, uint64_t &w, uint64_t &h) {
    if (len < 4 || b[0] != 0xff || b[1] != 0xd8) return false;
    size_t i = 2;
    while (i + 3 < len) {
        while (i < len && b[i] != 0xff) ++i;
        while (i < len && b[i] == 0xff) ++i;
        if (i >= len) return false;
        uint8_t m = b[i++];
        if (m == 0xd9 || m == 0xda) return false;
        if (m == 0x01 || (m >= 0xd0 && m <= 0xd8)) continue;
        if (i + 1 >= len) return false;
        uint16_t seg = static_cast<uint16_t>((uint16_t(b[i]) << 8) | b[i + 1]);
        if (seg < 2 || i + seg > len) return false;
        bool is_sof = (m >= 0xc0 && m <= 0xc3) || (m >= 0xc5 && m <= 0xc7) ||
                      (m >= 0xc9 && m <= 0xcb) || (m >= 0xcd && m <= 0xcf);
        if (is_sof) {
            if (seg < 7) return false;
            h = (uint64_t(b[i + 3]) << 8) | b[i + 4];
            w = (uint64_t(b[i + 5]) << 8) | b[i + 6];
            return true;
        }
        i += seg;
    }
    return false;
}

struct PngSimplifiedImage {
    void *opaque;
    uint32_t version;
    uint32_t width;
    uint32_t height;
    uint32_t format;
    int flags;
    int colormap_entries;
    uint32_t warning_or_error;
    char message[64];
};

struct ImageDecoders {
    // libpng16 simplified API
    void *png_h = nullptr;
    int (*png_begin)(PngSimplifiedImage *, const void *, size_t) = nullptr;
    int (*png_finish)(PngSimplifiedImage *, const void *, void *, int32_t, void *) = nullptr;
    void (*png_free)(PngSimplifiedImage *) = nullptr;

    // libwebp
    void *webp_h = nullptr;
    int (*webp_get_info)(const uint8_t *, size_t, int *, int *) = nullptr;
    uint8_t *(*webp_decode_rgb_into)(const uint8_t *, size_t, uint8_t *, size_t, int) = nullptr;

    // libturbojpeg
    void *tj_h = nullptr;
    void *(*tj_init)() = nullptr;
    int (*tj_header)(void *, unsigned char *, unsigned long, int *, int *, int *, int *) = nullptr;
    int (*tj_decode)(void *, unsigned char *, unsigned long, unsigned char *, int, int, int, int,
                     int) = nullptr;
    int (*tj_destroy)(void *) = nullptr;
};

const ImageDecoders &image_decoders() {
    static ImageDecoders d;
    static std::once_flag once;
    std::call_once(once, [&]() {
        d.png_h = ::dlopen("libpng16.so.16", RTLD_LAZY | RTLD_LOCAL);
        if (d.png_h) {
            d.png_begin = reinterpret_cast<decltype(d.png_begin)>(
                ::dlsym(d.png_h, "png_image_begin_read_from_memory"));
            d.png_finish = reinterpret_cast<decltype(d.png_finish)>(
                ::dlsym(d.png_h, "png_image_finish_read"));
            d.png_free = reinterpret_cast<decltype(d.png_free)>(::dlsym(d.png_h, "png_image_free"));
        }
        d.webp_h = ::dlopen("libwebp.so.7", RTLD_LAZY | RTLD_LOCAL);
        if (d.webp_h) {
            d.webp_get_info =
                reinterpret_cast<decltype(d.webp_get_info)>(::dlsym(d.webp_h, "WebPGetInfo"));
            d.webp_decode_rgb_into = reinterpret_cast<decltype(d.webp_decode_rgb_into)>(
                ::dlsym(d.webp_h, "WebPDecodeRGBInto"));
        }
        d.tj_h = ::dlopen("libturbojpeg.so.0", RTLD_LAZY | RTLD_LOCAL);
        if (d.tj_h) {
            d.tj_init = reinterpret_cast<decltype(d.tj_init)>(::dlsym(d.tj_h, "tjInitDecompress"));
            d.tj_header = reinterpret_cast<decltype(d.tj_header)>(
                ::dlsym(d.tj_h, "tjDecompressHeader3"));
            d.tj_decode =
                reinterpret_cast<decltype(d.tj_decode)>(::dlsym(d.tj_h, "tjDecompress2"));
            d.tj_destroy = reinterpret_cast<decltype(d.tj_destroy)>(::dlsym(d.tj_h, "tjDestroy"));
        }
    });
    return d;
}

double cubic_catmull_rom(double x) {
    x = std::fabs(x);
    constexpr double a = -0.5;
    if (x <= 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
    return 0.0;
}

void run_linear(const uint16_t *a_bf16, const uint32_t *ap_m12, const uint16_t *raw_w,
                const std::vector<uint16_t> *packed_w, const uint16_t *bias_bf16, float *out,
                int m, int n, int k, int threads) {
    if (packed_w && !packed_w->empty() && ap_m12) {
        kernels::matmul_bf16_packed_n32(ap_m12, packed_w->data(), bias_bf16, out, m, n, k, threads);
    } else {
        kernels::matmul_bf16_direct(a_bf16, raw_w, bias_bf16, out, m, n, k, threads);
    }
    kernels::round_bf16_inplace(out, static_cast<size_t>(m) * n);
}

// The CPU BF16 patch convolution reduces spatial positions first, with
// adjacent channel pairs (R,G) and (B,0). Reorder without changing any weight.
std::vector<uint16_t> patch_weights_rgbx(const RecognitionModel &model) {
    const auto &c = model.config();
    const size_t area = size_t(c.vis_patch_size) * c.vis_patch_size;
    const auto *src = model.patch_embed_w().data;
    std::vector<uint16_t> dst(size_t(c.vis_hidden_size) * area * 4);
    for (size_t h = 0; h < c.vis_hidden_size; ++h)
        for (size_t i = 0; i < area; ++i)
            for (size_t ch = 0; ch < 3; ++ch)
                dst[(h * area + i) * 4 + ch] = src[(h * 3 + ch) * area + i];
    return dst;
}

// Preserve the two independent FP32 accumulators of the padded vision
// value reduction. All inputs are BF16 values represented in FP32.
void weighted_values(const float *weights, const float *v, float *out, uint32_t n, uint32_t width) {
    for (uint32_t col = 0; col < width; col += 16) {
        float even[16]{}, odd[16]{};
        for (uint32_t k = 0; k < n; ++k) {
            float *sum = (k & 1) ? odd : even;
            const float *row = v + size_t(k) * width + col;
            for (int j = 0; j < 16; ++j) sum[j] += weights[k] * row[j];
        }
        for (int j = 0; j < 16; ++j) out[col + j] = even[j] + odd[j];
    }
}

void scrub_vec(std::vector<float> &v) {
    if (!v.empty()) ::explicit_bzero(v.data(), v.size() * sizeof(float));
}
void scrub_vec(std::vector<uint16_t> &v) {
    if (!v.empty()) ::explicit_bzero(v.data(), v.size() * sizeof(uint16_t));
}
void scrub_vec(std::vector<uint32_t> &v) {
    if (!v.empty()) ::explicit_bzero(v.data(), v.size() * sizeof(uint32_t));
}
void scrub_vec(std::vector<uint8_t> &v) {
    if (!v.empty()) ::explicit_bzero(v.data(), v.size());
}

} // namespace

void PackedVisionWeights::build(const RecognitionModel &model) {
    clear();
    const auto &c = model.config();
    const int vh = static_cast<int>(c.vis_hidden_size);
    const int vi = static_cast<int>(c.vis_intermediate_size);
    const int pk = static_cast<int>(4 * c.vis_patch_size * c.vis_patch_size);
    const int ar_in = static_cast<int>(c.vis_hidden_size * c.vis_spatial_merge_size *
                                       c.vis_spatial_merge_size);
    const int lh = static_cast<int>(c.hidden_size);

    auto pack_one = [](const Bf16TensorView &v, int n, int k, std::vector<uint16_t> &dst) {
        dst.resize(kernels::packed_bf16_elems_n32k2(n, k));
        kernels::pack_bf16_n32k2(v.data, dst.data(), n, k);
    };

    patch_w.resize(kernels::packed_bf16_elems_n32k2(vh, pk));
    kernels::pack_bf16_n32k2(patch_weights_rgbx(model).data(), patch_w.data(), vh, pk);
    layers.resize(model.vision_layers().size());
    for (size_t i = 0; i < model.vision_layers().size(); ++i) {
        const auto &src = model.vision_layers()[i];
        auto &dst = layers[i];
        pack_one(src.q_w, vh, vh, dst.q_w);
        pack_one(src.k_w, vh, vh, dst.k_w);
        pack_one(src.v_w, vh, vh, dst.v_w);
        pack_one(src.out_w, vh, vh, dst.out_w);
        pack_one(src.fc1_w, vi, vh, dst.fc1_w);
        pack_one(src.fc2_w, vh, vi, dst.fc2_w);
    }
    pack_one(model.mlp_ar().linear1_w, ar_in, ar_in, ar_l1_w);
    pack_one(model.mlp_ar().linear2_w, lh, ar_in, ar_l2_w);
    enabled = true;
}

void PackedVisionWeights::clear() {
    enabled = false;
    patch_w.clear();
    layers.clear();
    ar_l1_w.clear();
    ar_l2_w.clear();
}

hm_ocr_status_t compute_smart_resize(uint32_t src_h, uint32_t src_w, uint32_t patch_size,
                                     uint32_t merge_size, uint32_t min_pixels, uint32_t max_pixels,
                                     SmartResizeResult &out, std::string &err) {
    if (src_h == 0 || src_w == 0 || patch_size == 0 || merge_size == 0 || min_pixels == 0 ||
        min_pixels > max_pixels) {
        err = "invalid smart_resize parameters";
        return HM_OCR_ERR_INVALID;
    }
    const uint32_t factor = patch_size * merge_size;
    const double hi_dim = static_cast<double>(std::max(src_h, src_w));
    const double lo_dim = static_cast<double>(std::min(src_h, src_w));
    if (hi_dim / lo_dim >= 200.0) {
        err = "image aspect ratio >= 200 rejected";
        return HM_OCR_ERR_INVALID;
    }

    double h = static_cast<double>(src_h);
    double w = static_cast<double>(src_w);
    if (h < static_cast<double>(factor)) {
        w = std::nearbyint(w * static_cast<double>(factor) / h);
        h = static_cast<double>(factor);
    }
    if (w < static_cast<double>(factor)) {
        h = std::nearbyint(h * static_cast<double>(factor) / w);
        w = static_cast<double>(factor);
    }
    if (std::max(h, w) / std::min(h, w) >= 200.0) {
        err = "clamped image aspect ratio >= 200 rejected";
        return HM_OCR_ERR_INVALID;
    }

    auto round_to_factor = [factor](double v) -> uint64_t {
        double r = std::nearbyint(v / static_cast<double>(factor)) * static_cast<double>(factor);
        return std::max<uint64_t>(factor, static_cast<uint64_t>(r));
    };

    uint64_t h_bar = round_to_factor(h);
    uint64_t w_bar = round_to_factor(w);

    if (h_bar * w_bar > static_cast<uint64_t>(max_pixels)) {
        const double beta = std::sqrt((h * w) / static_cast<double>(max_pixels));
        h_bar = std::max<uint64_t>(
            factor, static_cast<uint64_t>(std::floor(h / beta / static_cast<double>(factor))) *
                        factor);
        w_bar = std::max<uint64_t>(
            factor, static_cast<uint64_t>(std::floor(w / beta / static_cast<double>(factor))) *
                        factor);
    } else if (h_bar * w_bar < static_cast<uint64_t>(min_pixels)) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / (h * w));
        h_bar = static_cast<uint64_t>(std::ceil(h * beta / static_cast<double>(factor))) * factor;
        w_bar = static_cast<uint64_t>(std::ceil(w * beta / static_cast<double>(factor))) * factor;
    }

    if (h_bar == 0 || w_bar == 0 || h_bar > kMaxImageDim || w_bar > kMaxImageDim ||
        h_bar * w_bar > kMaxImagePixels) {
        err = "smart_resize produced out-of-bounds dimensions";
        return HM_OCR_ERR_INVALID;
    }

    out = SmartResizeResult{};
    out.resized_h = static_cast<uint32_t>(h_bar);
    out.resized_w = static_cast<uint32_t>(w_bar);
    out.grid_h = out.resized_h / patch_size;
    out.grid_w = out.resized_w / patch_size;
    out.merged_h = out.grid_h / merge_size;
    out.merged_w = out.grid_w / merge_size;
    out.num_patches = out.grid_h * out.grid_w;
    out.num_visual_tokens = out.merged_h * out.merged_w;
    return HM_OCR_OK;
}

hm_ocr_status_t decode_encoded_image_rgb8(const uint8_t *bytes, size_t len,
                                          std::vector<uint8_t> &out_rgb, uint32_t &out_w,
                                          uint32_t &out_h, std::string &err) {
    if (!bytes || len < 12 || len > kMaxEncodedBytes) {
        err = "encoded image buffer null, too small, or exceeds 32 MiB cap";
        return HM_OCR_ERR_INVALID;
    }
    const auto &dec = image_decoders();
    uint64_t pw = 0, ph = 0;

    // PNG
    if (bytes[0] == 0x89 && bytes[1] == 'P' && bytes[2] == 'N' && bytes[3] == 'G') {
        if (!png_probe_dims(bytes, len, pw, ph) || !check_raw_dims(pw, ph)) {
            err = "PNG header invalid or exceeds pixel cap";
            return HM_OCR_ERR_INVALID;
        }
        if (!dec.png_begin || !dec.png_finish || !dec.png_free) {
            err = "libpng16 unavailable for PNG decode";
            return HM_OCR_ERR_UNSUPPORTED;
        }
        PngSimplifiedImage img{};
        img.version = 1u; // PNG_IMAGE_VERSION
        if (!dec.png_begin(&img, bytes, len)) {
            err = "PNG decode begin failed";
            return HM_OCR_ERR_INVALID;
        }
        if (!check_raw_dims(img.width, img.height)) {
            dec.png_free(&img);
            err = "PNG dimensions exceed pixel cap";
            return HM_OCR_ERR_INVALID;
        }
        img.format = 2u; // PNG_FORMAT_RGB
        out_rgb.resize(static_cast<size_t>(img.width) * static_cast<size_t>(img.height) * 3u);
        int ok = dec.png_finish(&img, nullptr, out_rgb.data(), 0, nullptr);
        out_w = img.width;
        out_h = img.height;
        dec.png_free(&img);
        if (!ok) {
            scrub_vec(out_rgb);
            out_rgb.clear();
            err = "PNG decode failed";
            return HM_OCR_ERR_INVALID;
        }
        return HM_OCR_OK;
    }

    // JPEG
    if (bytes[0] == 0xff && bytes[1] == 0xd8) {
        if (!jpeg_probe_dims(bytes, len, pw, ph) || !check_raw_dims(pw, ph)) {
            err = "JPEG header invalid or exceeds pixel cap";
            return HM_OCR_ERR_INVALID;
        }
        if (!dec.tj_init || !dec.tj_header || !dec.tj_decode || !dec.tj_destroy) {
            err = "libturbojpeg unavailable for JPEG decode";
            return HM_OCR_ERR_UNSUPPORTED;
        }
        void *h = dec.tj_init();
        if (!h) {
            err = "tjInitDecompress failed";
            return HM_OCR_ERR_OOM;
        }
        int jw = 0, jh = 0, subsamp = 0, colorspace = 0;
        unsigned char *src = const_cast<unsigned char *>(bytes);
        if (dec.tj_header(h, src, static_cast<unsigned long>(len), &jw, &jh, &subsamp,
                          &colorspace) != 0 ||
            !check_raw_dims(static_cast<uint64_t>(jw), static_cast<uint64_t>(jh))) {
            dec.tj_destroy(h);
            err = "JPEG header parse failed or exceeds pixel cap";
            return HM_OCR_ERR_INVALID;
        }
        out_rgb.resize(static_cast<size_t>(jw) * static_cast<size_t>(jh) * 3u);
        int rc = dec.tj_decode(h, src, static_cast<unsigned long>(len), out_rgb.data(), jw, 0, jh,
                               0 /*TJPF_RGB*/, 0);
        dec.tj_destroy(h);
        if (rc != 0) {
            scrub_vec(out_rgb);
            out_rgb.clear();
            err = "JPEG decode failed";
            return HM_OCR_ERR_INVALID;
        }
        out_w = static_cast<uint32_t>(jw);
        out_h = static_cast<uint32_t>(jh);
        return HM_OCR_OK;
    }

    // WebP
    if (bytes[0] == 'R' && bytes[1] == 'I' && bytes[2] == 'F' && bytes[3] == 'F' &&
        bytes[8] == 'W' && bytes[9] == 'E' && bytes[10] == 'B' && bytes[11] == 'P') {
        if (!dec.webp_get_info || !dec.webp_decode_rgb_into) {
            err = "libwebp unavailable for WebP decode";
            return HM_OCR_ERR_UNSUPPORTED;
        }
        int ww = 0, wh = 0;
        if (!dec.webp_get_info(bytes, len, &ww, &wh) ||
            !check_raw_dims(static_cast<uint64_t>(ww), static_cast<uint64_t>(wh))) {
            err = "WebP header invalid or exceeds pixel cap";
            return HM_OCR_ERR_INVALID;
        }
        out_rgb.resize(static_cast<size_t>(ww) * static_cast<size_t>(wh) * 3u);
        if (!dec.webp_decode_rgb_into(bytes, len, out_rgb.data(), out_rgb.size(), ww * 3)) {
            scrub_vec(out_rgb);
            out_rgb.clear();
            err = "WebP decode failed";
            return HM_OCR_ERR_INVALID;
        }
        out_w = static_cast<uint32_t>(ww);
        out_h = static_cast<uint32_t>(wh);
        return HM_OCR_OK;
    }

    err = "unsupported image format (magic bytes must be PNG, JPEG, or WebP)";
    return HM_OCR_ERR_INVALID;
}

void resize_bicubic_rgb8(const uint8_t *src, uint32_t sw, uint32_t sh, uint32_t src_stride,
                         uint32_t dw, uint32_t dh, std::vector<uint8_t> &dst) {
    if (!src || !check_raw_dims(sw, sh) || !check_raw_dims(dw, dh) || src_stride < sw * 3u)
        throw std::invalid_argument("invalid RGB8 resize dimensions or stride");

    dst.resize(static_cast<size_t>(dw) * static_cast<size_t>(dh) * 3u);
    if (sw == dw && sh == dh) {
        for (uint32_t y = 0; y < sh; ++y) {
            std::memcpy(dst.data() + static_cast<size_t>(y) * dw * 3u,
                        src + static_cast<size_t>(y) * src_stride, static_cast<size_t>(dw) * 3u);
        }
        return;
    }

    // Pillow's RGB resampler quantizes signed coefficients to 22 fractional
    // bits, then rounds and clips to uint8 after *each* separable pass.
    constexpr int unit = 1 << 22;
    struct Tap {
        uint32_t start;
        std::vector<int32_t> weights;
    };
    auto build_taps = [](uint32_t size, uint32_t target) {
        if (size == target) return std::vector<Tap>{};
        std::vector<Tap> taps(target);
        const double scale = static_cast<double>(size) / target;
        const double filter = std::max(1.0, scale);
        std::vector<double> weights;
        for (uint32_t i = 0; i < target; ++i) {
            const double center = (i + 0.5) * scale;
            const int begin = std::max(0, int(center - 2 * filter + 0.5));
            const int end = std::min(int(size), int(center + 2 * filter + 0.5));
            taps[i].start = begin;
            weights.clear();
            double sum = 0;
            for (int j = begin; j < end; ++j) {
                weights.push_back(cubic_catmull_rom((j - center + 0.5) / filter));
                sum += weights.back();
            }
            taps[i].weights.reserve(weights.size());
            for (double w : weights)
                taps[i].weights.push_back(static_cast<int32_t>(std::lround(w / sum * unit)));
        }
        return taps;
    };
    auto sample = [](const uint8_t *src, size_t stride, const Tap &tap, uint8_t *pixel) {
        int32_t sum[3] = {unit / 2, unit / 2, unit / 2};
        for (size_t i = 0; i < tap.weights.size(); ++i) {
            const auto *p = src + (tap.start + i) * stride;
            for (size_t c = 0; c < 3; ++c) sum[c] += tap.weights[i] * p[c];
        }
        for (size_t c = 0; c < 3; ++c) pixel[c] = std::clamp(sum[c] >> 22, 0, 255);
    };
    const auto wx = build_taps(sw, dw);
    const auto wy = build_taps(sh, dh);
    const auto horizontal = [&](const uint8_t *in, size_t stride, size_t rows, uint8_t *out) {
        for (size_t y = 0; y < rows; ++y)
            for (size_t x = 0; x < dw; ++x)
                sample(in + y * stride, 3, wx[x], out + (y * dw + x) * 3);
    };
    const auto vertical = [&](const uint8_t *in, size_t stride, size_t cols, uint8_t *out) {
        for (size_t y = 0; y < dh; ++y)
            for (size_t x = 0; x < cols; ++x)
                sample(in + x * 3, stride, wy[y], out + (y * cols + x) * 3);
    };
    if (sw == dw) return vertical(src, src_stride, sw, dst.data());
    if (sh == dh) return horizontal(src, src_stride, sh, dst.data());

    // Pillow 13 RGB bicubic pass order. Rounding between passes makes the
    // direction observable. Signed differences also cover mixed up/down scales.
    const int rows_removed = int(sh) - int(dh);
    const int cols_removed = int(sw) - int(dw);
    const bool vertical_first = rows_removed > 0 && rows_removed > 2 * cols_removed;
    // The selected intermediate fits within the larger input/output pixel count.
    const size_t tmp_width = vertical_first ? sw : dw;
    std::vector<uint8_t> tmp(tmp_width * (vertical_first ? dh : sh) * 3);
    if (vertical_first) {
        vertical(src, src_stride, sw, tmp.data());
        horizontal(tmp.data(), tmp_width * 3, dh, dst.data());
    } else {
        horizontal(src, src_stride, sh, tmp.data());
        vertical(tmp.data(), tmp_width * 3, dw, dst.data());
    }
    scrub_vec(tmp);
}

void interpolate_pos_embedding_2d(const uint16_t *pos_bf16, uint32_t pos_grid, uint32_t hidden,
                                  uint32_t grid_h, uint32_t grid_w, std::vector<float> &out) {
    const size_t n_patches = static_cast<size_t>(grid_h) * static_cast<size_t>(grid_w);
    out.assign(n_patches * static_cast<size_t>(hidden), 0.0f);

    // Pre-decode position table to FP32 once for clean bilinear accumulation.
    const size_t src_count =
        static_cast<size_t>(pos_grid) * static_cast<size_t>(pos_grid) * static_cast<size_t>(hidden);
    std::vector<float> pos_f32(src_count);
    kernels::bf16_to_f32_vec(pos_bf16, pos_f32.data(), src_count);

    // Keep half-pixel coordinates and weights in FP32. Compute distances
    // before clamping tap indices, including at the replicated borders.
    struct Taps {
        uint32_t lo, hi;
        float left, right;
    };
    auto taps = [pos_grid](uint32_t index, uint32_t length) {
        const float src = (index + 0.5f) * pos_grid / length - 0.5f;
        const float base = std::floor(src);
        const float frac = src - base;
        const auto lo = static_cast<uint32_t>(std::max(0.0f, base));
        const auto hi = std::min(static_cast<uint32_t>(base + 1.0f), pos_grid - 1);
        return Taps{lo, hi, 1.0f - frac, 1.0f - (1.0f - frac)};
    };
    for (uint32_t y = 0; y < grid_h; ++y) {
        const auto [y0, y1, wy0, wy] = taps(y, grid_h);
        for (uint32_t x = 0; x < grid_w; ++x) {
            const auto [x0, x1, wx0, wx] = taps(x, grid_w);
            const float *p00 =
                pos_f32.data() + (static_cast<size_t>(y0) * pos_grid + x0) * hidden;
            const float *p01 =
                pos_f32.data() + (static_cast<size_t>(y0) * pos_grid + x1) * hidden;
            const float *p10 =
                pos_f32.data() + (static_cast<size_t>(y1) * pos_grid + x0) * hidden;
            const float *p11 =
                pos_f32.data() + (static_cast<size_t>(y1) * pos_grid + x1) * hidden;

            const float w00 = wy0 * wx0;
            const float w01 = wy0 * wx;
            const float w10 = wy * wx0;
            const float w11 = wy * wx;

            float *dst = out.data() + (static_cast<size_t>(y) * grid_w + x) * hidden;
            for (uint32_t d = 0; d < hidden; ++d) {
                dst[d] = w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
            }
        }
    }
}

void build_vision_rope_2d(uint32_t grid_h, uint32_t grid_w, uint32_t head_dim, double theta,
                          std::vector<float> &cos_half, std::vector<float> &sin_half) {
    const uint32_t half_dim = head_dim / 2u;
    const uint32_t quarter_dim = head_dim / 4u;
    std::vector<float> inv_freq(quarter_dim);
    for (uint32_t k = 0; k < quarter_dim; ++k) {
        inv_freq[k] = 1.0f / std::pow(static_cast<float>(theta), float(2u * k) / half_dim);
    }

    const size_t n_patches = static_cast<size_t>(grid_h) * static_cast<size_t>(grid_w);
    cos_half.resize(n_patches * half_dim);
    sin_half.resize(n_patches * half_dim);

    for (uint32_t gh = 0; gh < grid_h; ++gh) {
        for (uint32_t gw = 0; gw < grid_w; ++gw) {
            const size_t base = (static_cast<size_t>(gh) * grid_w + gw) * half_dim;
            for (uint32_t k = 0; k < quarter_dim; ++k) {
                const float ah = static_cast<float>(gh) * inv_freq[k];
                const float aw = static_cast<float>(gw) * inv_freq[k];
                cos_half[base + k] = static_cast<float>(std::cos(ah));
                sin_half[base + k] = static_cast<float>(std::sin(ah));
                cos_half[base + quarter_dim + k] = static_cast<float>(std::cos(aw));
                sin_half[base + quarter_dim + k] = static_cast<float>(std::sin(aw));
            }
        }
    }
}

void apply_vision_rope_2d_inplace(float *qk, uint32_t num_patches, uint32_t num_heads,
                                  uint32_t head_dim, const float *cos_half, const float *sin_half) {
    const uint32_t half_dim = head_dim / 2u;
    const uint32_t hidden = num_heads * head_dim;
    for (uint32_t p = 0; p < num_patches; ++p) {
        const float *c = cos_half + static_cast<size_t>(p) * half_dim;
        const float *s = sin_half + static_cast<size_t>(p) * half_dim;
        float *row = qk + static_cast<size_t>(p) * hidden;
        for (uint32_t h = 0; h < num_heads; ++h) {
            float *v = row + static_cast<size_t>(h) * head_dim;
            for (uint32_t k = 0; k < half_dim; ++k) {
                const float x1 = v[k];
                const float x2 = v[k + half_dim];
                v[k] = x1 * c[k] - x2 * s[k];
                v[k + half_dim] = x2 * c[k] + x1 * s[k];
            }
        }
    }
}

hm_ocr_status_t run_vision_encoder(const RecognitionModel &model,
                                   const PackedVisionWeights *packed, const uint8_t *rgb,
                                   uint32_t src_w, uint32_t src_h, uint32_t src_stride,
                                   uint32_t min_pixels, uint32_t max_pixels, int threads,
                                   const std::atomic<bool> *cancel_flag, VisionOutput &out,
                                   std::string &err, std::chrono::steady_clock::time_point deadline) {
    if (!model.is_loaded() || !rgb) {
        err = "vision encoder model not loaded or null RGB input";
        return HM_OCR_ERR_INVALID;
    }
    if (!check_raw_dims(src_w, src_h) || src_stride < src_w * 3u) {
        err = "invalid RGB dimensions or stride";
        return HM_OCR_ERR_INVALID;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const auto &c = model.config();
    const bool use_packed = packed && packed->enabled;

    SmartResizeResult geom{};
    hm_ocr_status_t st = compute_smart_resize(src_h, src_w, c.vis_patch_size,
                                              c.vis_spatial_merge_size, min_pixels, max_pixels,
                                              geom, err);
    if (st != HM_OCR_OK) return st;

    const uint32_t N = geom.num_patches;
    const uint32_t V = geom.num_visual_tokens;
    const uint32_t H = c.vis_hidden_size;
    const uint32_t I = c.vis_intermediate_size;
    const uint32_t NH = c.vis_num_attention_heads;
    const uint32_t HD = c.vis_head_dim;
    const uint32_t P = c.vis_patch_size;
    const uint32_t M = c.vis_spatial_merge_size;
    const uint32_t PK = 4 * P * P;
    const uint32_t AR_IN = H * M * M;
    const uint32_t LH = c.hidden_size;

    // 1. Bicubic resize + patchify (grid_h, grid_w, P, P, RGBX) with exact rescale & normalize.
    std::vector<uint8_t> resized;
    resize_bicubic_rgb8(rgb, src_w, src_h, src_stride, geom.resized_w, geom.resized_h, resized);

    std::vector<uint16_t> patches_bf16(static_cast<size_t>(N) * PK);
    for (uint32_t gh = 0; gh < geom.grid_h; ++gh) {
        for (uint32_t gw = 0; gw < geom.grid_w; ++gw) {
            uint16_t *dst =
                patches_bf16.data() + (static_cast<size_t>(gh) * geom.grid_w + gw) * PK;
            for (uint32_t ch = 0; ch < 3u; ++ch) {
                const double scale = c.rescale_factor / c.image_std[ch];
                const double bias = -c.image_mean[ch] / c.image_std[ch];
                for (uint32_t dy = 0; dy < P; ++dy) {
                    const uint32_t y = gh * P + dy;
                    for (uint32_t dx = 0; dx < P; ++dx) {
                        const uint32_t x = gw * P + dx;
                        const uint8_t px =
                            resized[(static_cast<size_t>(y) * geom.resized_w + x) * 3u + ch];
                        const float val = static_cast<float>(static_cast<double>(px) * scale + bias);
                        dst[(dy * P + dx) * 4 + ch] = kernels::f32_to_bf16(val);
                    }
                }
            }
        }
    }
    scrub_vec(resized);
    resized.clear();

    // 2. Patch embedding linear projection + 2D bilinear position embedding.
    std::vector<float> hidden(static_cast<size_t>(N) * H);
    std::vector<uint32_t> ap_buf;
    if (use_packed) {
        ap_buf.resize(kernels::packed_a_u32_elems_m12k2(static_cast<int>(N), static_cast<int>(PK)));
        kernels::pack_a_m12k2_bf16(patches_bf16.data(), ap_buf.data(), static_cast<int>(N),
                                   static_cast<int>(PK));
    }
    std::vector<uint16_t> patch_w;
    if (!use_packed) patch_w = patch_weights_rgbx(model);
    run_linear(patches_bf16.data(), use_packed ? ap_buf.data() : nullptr,
               patch_w.data(), use_packed ? &packed->patch_w : nullptr,
               model.patch_embed_b().data, hidden.data(), static_cast<int>(N), static_cast<int>(H),
               static_cast<int>(PK), threads);
    scrub_vec(patches_bf16);

    std::vector<float> pos_interp;
    interpolate_pos_embedding_2d(model.pos_embed_w().data, c.vis_pos_grid, H, geom.grid_h,
                                 geom.grid_w, pos_interp);
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] = round_bf16(hidden[i] + round_bf16(pos_interp[i]));
    scrub_vec(pos_interp);

    // 3. Precompute 2D Vision RoPE tables.
    std::vector<float> rope_cos, rope_sin;
    build_vision_rope_2d(geom.grid_h, geom.grid_w, HD, c.vis_rope_theta, rope_cos, rope_sin);

    const uint32_t hd_pad = (HD + 15u) & ~15u;
    const size_t attn_workers =
        static_cast<size_t>(std::max(1, std::min(threads, static_cast<int>(NH))));
    const size_t head_elems = static_cast<size_t>(N) * hd_pad;

    // Scratch buffers reused across all 27 vision layers (zero hot-loop heap churn).
    std::vector<float> norm_f32(static_cast<size_t>(N) * H);
    std::vector<uint16_t> act_bf16(static_cast<size_t>(N) * std::max(H, I));
    std::vector<float> q_buf(static_cast<size_t>(N) * H);
    std::vector<float> k_buf(static_cast<size_t>(N) * H);
    std::vector<float> v_buf(static_cast<size_t>(N) * H);
    std::vector<float> attn_out(static_cast<size_t>(N) * H);
    std::vector<float> proj_buf(static_cast<size_t>(N) * H);
    std::vector<float> mlp_mid(static_cast<size_t>(N) * I);
    // Four microkernel strips per slab keep score storage linear in N.
    constexpr int slab = 4 * kernels::kPackM;
    const size_t packed_q_size = kernels::packed_a_u32_elems_m12k2(slab, hd_pad);
    const size_t packed_k_size = kernels::packed_bf16_elems_n32k2(N, hd_pad);
    std::vector<uint16_t> q_head(attn_workers * head_elems);
    std::vector<uint16_t> k_head(attn_workers * head_elems);
    std::vector<uint32_t> packed_q(attn_workers * packed_q_size);
    std::vector<uint16_t> packed_k(attn_workers * packed_k_size);
    std::vector<float> v_head(attn_workers * head_elems, 0.0f);
    std::vector<float> o_head(attn_workers * head_elems, 0.0f);
    std::vector<float> scores(attn_workers * N * slab);
    if (use_packed) {
        const size_t max_k = std::max(H, I);
        ap_buf.resize(
            kernels::packed_a_u32_elems_m12k2(static_cast<int>(N), static_cast<int>(max_k)));
    }

    const float attn_scale = static_cast<float>(1.0 / std::sqrt(HD));
    const float ln_eps = static_cast<float>(c.vis_layer_norm_eps);

    auto cleanup_scratch = [&]() {
        scrub_vec(hidden);
        scrub_vec(norm_f32);
        scrub_vec(act_bf16);
        scrub_vec(q_buf);
        scrub_vec(k_buf);
        scrub_vec(v_buf);
        scrub_vec(attn_out);
        scrub_vec(proj_buf);
        scrub_vec(mlp_mid);
        scrub_vec(q_head);
        scrub_vec(k_head);
        scrub_vec(packed_q);
        scrub_vec(packed_k);
        scrub_vec(v_head);
        scrub_vec(o_head);
        scrub_vec(scores);
        scrub_vec(ap_buf);
    };

    for (size_t li = 0; li < model.vision_layers().size(); ++li) {
        if (std::chrono::steady_clock::now() >= deadline) {
            cleanup_scratch();
            err = "vision timed out";
            return HM_OCR_ERR_TIMEOUT;
        }
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            cleanup_scratch();
            err = "vision encoding cancelled by owner purge";
            return HM_OCR_ERR_CANCELLED;
        }
        const auto &L = model.vision_layers()[li];
        const auto *PL = use_packed ? &packed->layers[li] : nullptr;

        // Pre-attention LayerNorm -> BF16 activations.
        for (uint32_t p = 0; p < N; ++p) {
            kernels::layernorm_f32(hidden.data() + static_cast<size_t>(p) * H, L.ln1_w.data,
                                   L.ln1_b.data, norm_f32.data() + static_cast<size_t>(p) * H,
                                   static_cast<int>(H), ln_eps);
        }
        kernels::f32_to_bf16_vec(norm_f32.data(), act_bf16.data(), static_cast<size_t>(N) * H);
        if (use_packed) {
            kernels::pack_a_m12k2_bf16(act_bf16.data(), ap_buf.data(), static_cast<int>(N),
                                       static_cast<int>(H));
        }

        run_linear(act_bf16.data(), use_packed ? ap_buf.data() : nullptr, L.q_w.data,
                   PL ? &PL->q_w : nullptr, L.q_b.data, q_buf.data(), static_cast<int>(N),
                   static_cast<int>(H), static_cast<int>(H), threads);
        run_linear(act_bf16.data(), use_packed ? ap_buf.data() : nullptr, L.k_w.data,
                   PL ? &PL->k_w : nullptr, L.k_b.data, k_buf.data(), static_cast<int>(N),
                   static_cast<int>(H), static_cast<int>(H), threads);
        run_linear(act_bf16.data(), use_packed ? ap_buf.data() : nullptr, L.v_w.data,
                   PL ? &PL->v_w : nullptr, L.v_b.data, v_buf.data(), static_cast<int>(N),
                   static_cast<int>(H), static_cast<int>(H), threads);

        // Apply exact FP32 2D Vision RoPE to Q and K.
        apply_vision_rope_2d_inplace(q_buf.data(), N, NH, HD, rope_cos.data(), rope_sin.data());
        apply_vision_rope_2d_inplace(k_buf.data(), N, NH, HD, rope_cos.data(), rope_sin.data());

        kernels::round_bf16_inplace(q_buf.data(), q_buf.size());
        kernels::round_bf16_inplace(k_buf.data(), k_buf.size());

        // The eager BF16 QK product uses channel pairs, like the linear
        // projections. Each worker reuses a packed key panel for the head.
        std::atomic<bool> attn_ok{true};
        auto run_head_range = [&](size_t wid, uint32_t h_lo, uint32_t h_hi) {
            uint16_t *qh = q_head.data() + wid * head_elems;
            uint16_t *kh = k_head.data() + wid * head_elems;
            float *vh = v_head.data() + wid * head_elems;
            float *oh = o_head.data() + wid * head_elems;
            float *sc = scores.data() + wid * N * slab;
            auto *qp = packed_q.data() + wid * packed_q_size;
            auto *kp = packed_k.data() + wid * packed_k_size;
            for (uint32_t h = h_lo; h < h_hi; ++h) {
                if (!attn_ok.load(std::memory_order_relaxed)) return;
                const size_t hoff = static_cast<size_t>(h) * HD;
                for (uint32_t p = 0; p < N; ++p) {
                    const size_t src_off = static_cast<size_t>(p) * H + hoff;
                    const size_t dst_off = static_cast<size_t>(p) * hd_pad;
                    kernels::f32_to_bf16_vec(q_buf.data() + src_off, qh + dst_off, HD);
                    kernels::f32_to_bf16_vec(k_buf.data() + src_off, kh + dst_off, HD);
                    std::memcpy(vh + dst_off, v_buf.data() + src_off, HD * sizeof(float));
                }
                kernels::pack_bf16_n32k2(kh, kp, N, hd_pad);
                for (uint32_t lo = 0; lo < N; lo += slab) {
                    const uint32_t rows = std::min<uint32_t>(N - lo, slab);
                    kernels::pack_a_m12k2_bf16(qh + size_t(lo) * hd_pad, qp, rows, hd_pad);
                    kernels::matmul_bf16_packed_n32(qp, kp, nullptr, sc, rows, N, hd_pad, 1);
                    for (uint32_t r = 0; r < rows; ++r) {
                        float *row = sc + size_t(r) * N;
                        if (!kernels::attention_probabilities(row, N, attn_scale, true)) {
                            attn_ok.store(false, std::memory_order_relaxed);
                            return;
                        }
                        weighted_values(row, vh, oh + size_t(lo + r) * hd_pad, N, hd_pad);
                    }
                }
                for (uint32_t p = 0; p < N; ++p) {
                    std::memcpy(attn_out.data() + static_cast<size_t>(p) * H + hoff,
                                oh + static_cast<size_t>(p) * hd_pad, HD * sizeof(float));
                }
            }
        };
        if (attn_workers <= 1) {
            run_head_range(0, 0, NH);
        } else {
            std::vector<std::jthread> pool;
            pool.reserve(attn_workers - 1);
            const uint32_t base = NH / static_cast<uint32_t>(attn_workers);
            const uint32_t rem = NH % static_cast<uint32_t>(attn_workers);
            uint32_t cur = 0;
            for (size_t w = 0; w < attn_workers; ++w) {
                const uint32_t len = base + (w < rem ? 1u : 0u);
                const uint32_t lo = cur;
                const uint32_t hi = cur + len;
                cur = hi;
                if (w + 1 == attn_workers) {
                    run_head_range(w, lo, hi);
                } else {
                    pool.emplace_back([&, w, lo, hi]() { run_head_range(w, lo, hi); });
                }
            }
            for (auto &th : pool) th.join();
        }
        if (!attn_ok.load(std::memory_order_relaxed)) {
            cleanup_scratch();
            err = "non-finite attention softmax in vision layer " + std::to_string(li);
            return HM_OCR_ERR_NUMERIC;
        }

        // Output projection + residual.
        kernels::f32_to_bf16_vec(attn_out.data(), act_bf16.data(), static_cast<size_t>(N) * H);
        if (use_packed) {
            kernels::pack_a_m12k2_bf16(act_bf16.data(), ap_buf.data(), static_cast<int>(N),
                                       static_cast<int>(H));
        }
        run_linear(act_bf16.data(), use_packed ? ap_buf.data() : nullptr, L.out_w.data,
                   PL ? &PL->out_w : nullptr, L.out_b.data, proj_buf.data(), static_cast<int>(N),
                   static_cast<int>(H), static_cast<int>(H), threads);
        for (size_t i = 0; i < hidden.size(); ++i) hidden[i] = round_bf16(hidden[i] + proj_buf[i]);

        // Pre-MLP LayerNorm -> fc1 -> gelu_pytorch_tanh -> fc2 + residual.
        for (uint32_t p = 0; p < N; ++p) {
            kernels::layernorm_f32(hidden.data() + static_cast<size_t>(p) * H, L.ln2_w.data,
                                   L.ln2_b.data, norm_f32.data() + static_cast<size_t>(p) * H,
                                   static_cast<int>(H), ln_eps);
        }
        kernels::f32_to_bf16_vec(norm_f32.data(), act_bf16.data(), static_cast<size_t>(N) * H);
        if (use_packed) {
            kernels::pack_a_m12k2_bf16(act_bf16.data(), ap_buf.data(), static_cast<int>(N),
                                       static_cast<int>(H));
        }
        run_linear(act_bf16.data(), use_packed ? ap_buf.data() : nullptr, L.fc1_w.data,
                   PL ? &PL->fc1_w : nullptr, L.fc1_b.data, mlp_mid.data(), static_cast<int>(N),
                   static_cast<int>(I), static_cast<int>(H), threads);

        kernels::gelu_pytorch_tanh_to_bf16_vec(mlp_mid.data(), act_bf16.data(), mlp_mid.size());
        if (use_packed) {
            kernels::pack_a_m12k2_bf16(act_bf16.data(), ap_buf.data(), static_cast<int>(N),
                                       static_cast<int>(I));
        }
        run_linear(act_bf16.data(), use_packed ? ap_buf.data() : nullptr, L.fc2_w.data,
                   PL ? &PL->fc2_w : nullptr, L.fc2_b.data, proj_buf.data(), static_cast<int>(N),
                   static_cast<int>(H), static_cast<int>(I), threads);
        for (size_t i = 0; i < hidden.size(); ++i) hidden[i] = round_bf16(hidden[i] + proj_buf[i]);
    }

    // 4. Vision post_layernorm (eps=vis_layer_norm_eps).
    for (uint32_t p = 0; p < N; ++p) {
        kernels::layernorm_f32(hidden.data() + static_cast<size_t>(p) * H,
                               model.vision_post_ln_w().data, model.vision_post_ln_b().data,
                               norm_f32.data() + static_cast<size_t>(p) * H, static_cast<int>(H),
                               ln_eps);
    }

    kernels::round_bf16_inplace(norm_f32.data(), norm_f32.size());

    // 5. mlp_AR: pre_norm (eps=1e-5 BEFORE 2x2 merge) -> 2x2 spatial merge -> linear_1 -> exact GELU -> linear_2.
    for (uint32_t p = 0; p < N; ++p) {
        kernels::layernorm_f32(norm_f32.data() + static_cast<size_t>(p) * H,
                               model.mlp_ar().pre_norm_w.data, model.mlp_ar().pre_norm_b.data,
                               hidden.data() + static_cast<size_t>(p) * H, static_cast<int>(H),
                               1e-5f);
    }

    // Exact merge order: (grid_h, grid_w, H) -> (merged_h, M, merged_w, M, H) -> (merged_h*merged_w, M*M*H)
    std::vector<uint16_t> merged_bf16(static_cast<size_t>(V) * AR_IN);
    for (uint32_t mh = 0; mh < geom.merged_h; ++mh) {
        for (uint32_t mw = 0; mw < geom.merged_w; ++mw) {
            uint16_t *dst = merged_bf16.data() + (static_cast<size_t>(mh) * geom.merged_w + mw) * AR_IN;
            uint32_t slot = 0;
            for (uint32_t p1 = 0; p1 < M; ++p1) {
                for (uint32_t p2 = 0; p2 < M; ++p2) {
                    const uint32_t gh = mh * M + p1;
                    const uint32_t gw = mw * M + p2;
                    const float *src = hidden.data() + (static_cast<size_t>(gh) * geom.grid_w + gw) * H;
                    kernels::f32_to_bf16_vec(src, dst + static_cast<size_t>(slot) * H, H);
                    ++slot;
                }
            }
        }
    }

    std::vector<float> ar_mid(static_cast<size_t>(V) * AR_IN);
    std::vector<uint32_t> ap_ar;
    if (use_packed) {
        ap_ar.resize(
            kernels::packed_a_u32_elems_m12k2(static_cast<int>(V), static_cast<int>(AR_IN)));
        kernels::pack_a_m12k2_bf16(merged_bf16.data(), ap_ar.data(), static_cast<int>(V),
                                   static_cast<int>(AR_IN));
    }
    run_linear(merged_bf16.data(), use_packed ? ap_ar.data() : nullptr,
               model.mlp_ar().linear1_w.data, use_packed ? &packed->ar_l1_w : nullptr,
               model.mlp_ar().linear1_b.data, ar_mid.data(), static_cast<int>(V),
               static_cast<int>(AR_IN), static_cast<int>(AR_IN), threads);
    for (size_t i = 0; i < ar_mid.size(); ++i) {
        merged_bf16[i] = kernels::f32_to_bf16(kernels::gelu_exact(ar_mid[i]));
    }
    if (use_packed) {
        kernels::pack_a_m12k2_bf16(merged_bf16.data(), ap_ar.data(), static_cast<int>(V),
                                   static_cast<int>(AR_IN));
    }

    out.geom = geom;
    out.visual_embeds.resize(static_cast<size_t>(V) * LH);
    run_linear(merged_bf16.data(), use_packed ? ap_ar.data() : nullptr,
               model.mlp_ar().linear2_w.data, use_packed ? &packed->ar_l2_w : nullptr,
               model.mlp_ar().linear2_b.data, out.visual_embeds.data(), static_cast<int>(V),
               static_cast<int>(LH), static_cast<int>(AR_IN), threads);

    scrub_vec(merged_bf16);
    scrub_vec(ar_mid);
    scrub_vec(ap_ar);
    cleanup_scratch();

    if (!kernels::is_all_finite(out.visual_embeds.data(), out.visual_embeds.size())) {
        scrub_vec(out.visual_embeds);
        out.visual_embeds.clear();
        err = "non-finite output in vision projector";
        return HM_OCR_ERR_NUMERIC;
    }

    const auto t1 = std::chrono::steady_clock::now();
    out.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return HM_OCR_OK;
}

} // namespace hm::ocr
