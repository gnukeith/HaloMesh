#include "runtime_internal.hpp"
#include "vision_order.hpp"
#include "vision_v1b.hpp"

#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <openssl/sha.h>
#include <bit>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace hmrt {

static constexpr int kPatchK = 588;
static constexpr int kPatchPad = 608;

namespace {

void secure_zero(void *ptr, size_t len) noexcept {
    if (!ptr || !len) return;
    explicit_bzero(ptr, len);
}

template <class T>
struct VecZeroGuard {
    std::vector<T> &v;
    ~VecZeroGuard() { secure_zero(v.data(), v.size() * sizeof(T)); }
};

struct WandApi {
    void *h = nullptr;
    void (*genesis)() = nullptr;
    void *(*create)() = nullptr;
    int (*read_blob)(void *, const void *, size_t) = nullptr;
    size_t (*width)(const void *) = nullptr;
    size_t (*height)(const void *) = nullptr;
    int (*export_pixels)(void *, long long, long long, size_t, size_t, const char *, int, void *) = nullptr;
    void (*destroy)(void *) = nullptr;
    bool ok = false;
};

WandApi &wand_api() {
    static WandApi api;
    static std::once_flag once;
    std::call_once(once, [&]() {
        const char *names[] = {"libMagickWand-7.Q16HDRI.so.10", "libMagickWand-7.Q16.so.10",
                               "libMagickWand-7.so.10", "libMagickWand-7.Q16HDRI.so.7"};
        for (const char *n : names) {
            api.h = dlopen(n, RTLD_LAZY | RTLD_LOCAL);
            if (api.h) break;
        }
        if (!api.h) return;
        api.genesis = reinterpret_cast<void (*)()>(dlsym(api.h, "MagickWandGenesis"));
        api.create = reinterpret_cast<void *(*)()>(dlsym(api.h, "NewMagickWand"));
        api.read_blob = reinterpret_cast<int (*)(void *, const void *, size_t)>(
            dlsym(api.h, "MagickReadImageBlob"));
        api.width = reinterpret_cast<size_t (*)(const void *)>(dlsym(api.h, "MagickGetImageWidth"));
        api.height = reinterpret_cast<size_t (*)(const void *)>(dlsym(api.h, "MagickGetImageHeight"));
        api.export_pixels = reinterpret_cast<int (*)(void *, long long, long long, size_t, size_t,
                                                     const char *, int, void *)>(
            dlsym(api.h, "MagickExportImagePixels"));
        api.destroy = reinterpret_cast<void (*)(void *)>(dlsym(api.h, "DestroyMagickWand"));
        api.ok = api.genesis && api.create && api.read_blob && api.width && api.height &&
                 api.export_pixels && api.destroy;
        if (api.ok) api.genesis();
    });
    return api;
}

struct PngImage {
    void *opaque;
    uint32_t version, width, height, format;
    int flags, colormap_entries;
    uint32_t warning_or_error;
    char message[64];
};
using PngBegin = int (*)(PngImage *, const void *, size_t);
using PngFinish = int (*)(PngImage *, const void *, void *, int32_t, void *);
using PngFree = void (*)(PngImage *);

static constexpr uint64_t kMaxImageBytes = 32ULL << 20;
static constexpr uint64_t kMaxImageDim = 16384ULL;
static constexpr uint64_t kMaxImagePixels = 16ULL * 1024ULL * 1024ULL;

bool check_dims(uint64_t W, uint64_t H) {
    return W > 0 && H > 0 && W <= kMaxImageDim && H <= kMaxImageDim &&
           W * H <= kMaxImagePixels;
}

/* Parse PNG IHDR width/height directly from header before touching libpng. */
bool png_probe_dims(const uint8_t *b, size_t len, uint64_t *w, uint64_t *h) {
    if (len < 24 || b[0] != 0x89 || b[1] != 'P' || b[2] != 'N' || b[3] != 'G' ||
        b[4] != 0x0D || b[5] != 0x0A || b[6] != 0x1A || b[7] != 0x0A)
        return false;
    if (b[12] != 'I' || b[13] != 'H' || b[14] != 'D' || b[15] != 'R') return false;
    *w = (uint64_t(b[16]) << 24) | (uint64_t(b[17]) << 16) | (uint64_t(b[18]) << 8) | b[19];
    *h = (uint64_t(b[20]) << 24) | (uint64_t(b[21]) << 16) | (uint64_t(b[22]) << 8) | b[23];
    return true;
}

/* Parse JPEG SOF marker dimensions directly before touching any JPEG decoder. */
bool jpeg_probe_dims(const uint8_t *b, size_t len, uint64_t *w, uint64_t *h) {
    if (len < 4 || b[0] != 0xFF || b[1] != 0xD8) return false;
    size_t i = 2;
    while (i + 3 < len) {
        while (i < len && b[i] != 0xFF) ++i;
        while (i < len && b[i] == 0xFF) ++i;
        if (i >= len) return false;
        uint8_t m = b[i++];
        if (m == 0xD9 || m == 0xDA) return false;
        if (m == 0x01 || (m >= 0xD0 && m <= 0xD8)) continue;
        if (i + 1 >= len) return false;
        uint16_t seg = uint16_t((uint16_t(b[i]) << 8) | b[i + 1]);
        if (seg < 2 || i + seg > len) return false;
        bool is_sof = (m >= 0xC0 && m <= 0xC3) || (m >= 0xC5 && m <= 0xC7) ||
                      (m >= 0xC9 && m <= 0xCB) || (m >= 0xCD && m <= 0xCF);
        if (is_sof) {
            if (seg < 7) return false;
            *h = (uint64_t(b[i + 3]) << 8) | b[i + 4];
            *w = (uint64_t(b[i + 5]) << 8) | b[i + 6];
            return true;
        }
        i += seg;
    }
    return false;
}

struct TurboJpegApi {
    void *h = nullptr;
    void *(*init_dec)() = nullptr;
    int (*dec_hdr3)(void *, const unsigned char *, unsigned long, int *, int *, int *, int *) = nullptr;
    int (*dec2)(void *, const unsigned char *, unsigned long, unsigned char *, int, int, int, int, int) = nullptr;
    int (*destroy)(void *) = nullptr;
    bool ok = false;
};

TurboJpegApi &tj_api() {
    static TurboJpegApi api;
    static std::once_flag once;
    std::call_once(once, [&]() {
        const char *names[] = {"libturbojpeg.so.0", "libturbojpeg.so"};
        for (const char *n : names) {
            api.h = dlopen(n, RTLD_LAZY | RTLD_LOCAL);
            if (api.h) break;
        }
        if (!api.h) return;
        api.init_dec = reinterpret_cast<void *(*)()>(dlsym(api.h, "tjInitDecompress"));
        api.dec_hdr3 = reinterpret_cast<int (*)(void *, const unsigned char *, unsigned long, int *, int *, int *, int *)>(
            dlsym(api.h, "tjDecompressHeader3"));
        api.dec2 = reinterpret_cast<int (*)(void *, const unsigned char *, unsigned long, unsigned char *, int, int, int, int, int)>(
            dlsym(api.h, "tjDecompress2"));
        api.destroy = reinterpret_cast<int (*)(void *)>(dlsym(api.h, "tjDestroy"));
        api.ok = api.init_dec && api.dec_hdr3 && api.dec2 && api.destroy;
    });
    return api;
}

struct WebpApi {
    void *h = nullptr;
    int (*get_info)(const uint8_t *, size_t, int *, int *) = nullptr;
    uint8_t *(*dec_rgb)(const uint8_t *, size_t, int *, int *) = nullptr;
    void (*wfree)(void *) = nullptr;
    bool ok = false;
};

WebpApi &webp_api() {
    static WebpApi api;
    static std::once_flag once;
    std::call_once(once, [&]() {
        api.h = dlopen("libwebp.so.7", RTLD_LAZY | RTLD_LOCAL);
        if (!api.h) return;
        api.get_info = reinterpret_cast<int (*)(const uint8_t *, size_t, int *, int *)>(
            dlsym(api.h, "WebPGetInfo"));
        api.dec_rgb = reinterpret_cast<uint8_t *(*)(const uint8_t *, size_t, int *, int *)>(
            dlsym(api.h, "WebPDecodeRGB"));
        api.wfree = reinterpret_cast<void (*)(void *)>(dlsym(api.h, "WebPFree"));
        api.ok = api.get_info && api.dec_rgb && api.wfree;
    });
    return api;
}

bool decode_magick(const uint8_t *bytes, size_t len, std::vector<uint8_t> &rgb, int *w, int *h) {
    WandApi &api = wand_api();
    if (!api.ok) return false;
    void *wand = api.create();
    if (!wand) return false;
    if (!api.read_blob(wand, bytes, len)) {
        api.destroy(wand);
        return false;
    }
    size_t W = api.width(wand), H = api.height(wand);
    if (!check_dims(W, H)) {
        api.destroy(wand);
        return false;
    }
    rgb.resize(W * H * 3);
    if (!api.export_pixels(wand, 0, 0, W, H, "RGB", 1, rgb.data())) {
        api.destroy(wand);
        return false;
    }
    api.destroy(wand);
    *w = int(W);
    *h = int(H);
    return true;
}

bool decode_jpeg(const uint8_t *bytes, size_t len, std::vector<uint8_t> &rgb, int *w, int *h) {
    uint64_t pw = 0, ph = 0;
    if (!jpeg_probe_dims(bytes, len, &pw, &ph) || !check_dims(pw, ph)) return false;
    TurboJpegApi &api = tj_api();
    if (api.ok) {
        void *tj = api.init_dec();
        if (!tj) return false;
        int W = 0, H = 0, subsamp = 0, colorspace = 0;
        if (api.dec_hdr3(tj, bytes, static_cast<unsigned long>(len), &W, &H, &subsamp,
                         &colorspace) != 0 ||
            !check_dims(uint64_t(W > 0 ? W : 0), uint64_t(H > 0 ? H : 0))) {
            api.destroy(tj);
            return false;
        }
        rgb.resize(size_t(W) * size_t(H) * 3);
        int rc = api.dec2(tj, bytes, static_cast<unsigned long>(len), rgb.data(), W, 0, H,
                          0 /* TJPF_RGB */, 0);
        api.destroy(tj);
        if (rc != 0) return false;
        *w = W;
        *h = H;
        return true;
    }
    return decode_magick(bytes, len, rgb, w, h);
}

bool decode_png(const uint8_t *bytes, size_t len, std::vector<uint8_t> &rgb, int *w, int *h) {
    uint64_t pw = 0, ph = 0;
    if (!png_probe_dims(bytes, len, &pw, &ph) || !check_dims(pw, ph)) return false;
    static void *handle = []() {
        void *p = dlopen("libpng16.so.16", RTLD_LAZY | RTLD_LOCAL);
        if (!p) p = dlopen("libpng16.so.16.59.0", RTLD_LAZY | RTLD_LOCAL);
        return p;
    }();
    if (!handle) return false;
    auto begin = reinterpret_cast<PngBegin>(dlsym(handle, "png_image_begin_read_from_memory"));
    auto finish = reinterpret_cast<PngFinish>(dlsym(handle, "png_image_finish_read"));
    auto free_img = reinterpret_cast<PngFree>(dlsym(handle, "png_image_free"));
    if (!begin || !finish || !free_img) return false;
    PngImage img{};
    img.version = 1;
    if (!begin(&img, bytes, len)) return false;
    img.format = 2; /* PNG_FORMAT_RGB */
    size_t W = img.width, H = img.height;
    if (!check_dims(W, H)) {
        free_img(&img);
        return false;
    }
    rgb.resize(W * H * 3);
    int ok = finish(&img, nullptr, rgb.data(), int32_t(W * 3), nullptr);
    free_img(&img);
    if (!ok) return false;
    *w = int(W);
    *h = int(H);
    return true;
}

bool decode_webp(const uint8_t *bytes, size_t len, std::vector<uint8_t> &rgb, int *w, int *h) {
    WebpApi &api = webp_api();
    if (!api.ok) return false;
    int W = 0, H = 0;
    if (!api.get_info(bytes, len, &W, &H) ||
        !check_dims(uint64_t(W > 0 ? W : 0), uint64_t(H > 0 ? H : 0)))
        return false;
    uint8_t *out = api.dec_rgb(bytes, len, &W, &H);
    if (!out || !check_dims(uint64_t(W > 0 ? W : 0), uint64_t(H > 0 ? H : 0))) {
        if (out) api.wfree(out);
        return false;
    }
    const size_t bytes_out = size_t(W) * size_t(H) * 3;
    auto release = [&](uint8_t *p) { secure_zero(p, bytes_out); api.wfree(p); };
    std::unique_ptr<uint8_t, decltype(release)> decoded(out, release);
    rgb.assign(out, out + bytes_out);
    *w = W;
    *h = H;
    return true;
}

bool decode_rgb(const uint8_t *bytes, size_t len, const char *media, std::vector<uint8_t> &rgb,
                int *w, int *h) {
    (void)media;
    if (!bytes || len < 12 || len > kMaxImageBytes) return false;
    /* Strict magic-signature dispatch only: PNG, JPEG, or WebP. Never fall across decoders. */
    if (bytes[0] == 0x89 && bytes[1] == 'P' && bytes[2] == 'N' && bytes[3] == 'G')
        return decode_png(bytes, len, rgb, w, h);
    if (bytes[0] == 0xFF && bytes[1] == 0xD8)
        return decode_jpeg(bytes, len, rgb, w, h);
    if (bytes[0] == 'R' && bytes[1] == 'I' && bytes[2] == 'F' && bytes[3] == 'F' &&
        bytes[8] == 'W' && bytes[9] == 'E' && bytes[10] == 'B' && bytes[11] == 'P')
        return decode_webp(bytes, len, rgb, w, h);
    return false;
}

float cubic(float x) {
    x = std::fabs(x);
    const float a = -0.5f;
    if (x <= 1.f) return ((a + 2.f) * x - (a + 3.f)) * x * x + 1.f;
    if (x < 2.f) return ((a * x - 5.f * a) * x + 8.f * a) * x - 4.f * a;
    return 0.f;
}
void resize_bicubic(const std::vector<uint8_t> &in, int sw, int sh, int dw, int dh,
                    std::vector<uint8_t> &out) {
    struct Wt { int start; std::vector<float> w; };
    auto weights = [](int src, int dst) {
        std::vector<Wt> ws(dst);
        double scale = double(src) / dst;
        double fscale = std::max(1.0, scale);
        double support = 2.0 * fscale;
        for (int i = 0; i < dst; ++i) {
            double center = (i + 0.5) * scale - 0.5;
            int j0 = int(std::floor(center - support)) + 1;
            int j1 = int(std::floor(center + support));
            j0 = std::max(0, j0);
            j1 = std::min(src - 1, j1);
            ws[i].start = j0;
            float sum = 0.f;
            for (int j = j0; j <= j1; ++j) {
                float w = cubic(float((j - center) / fscale));
                ws[i].w.push_back(w);
                sum += w;
            }
            if (sum != 0.f)
                for (float &w : ws[i].w) w /= sum;
        }
        return ws;
    };
    auto wx = weights(sw, dw);
    std::vector<float> tmp(size_t(dw) * sh * 3, 0.f);
    VecZeroGuard<float> tmp_guard{tmp};
    for (int y = 0; y < sh; ++y) {
        for (int x = 0; x < dw; ++x) {
            const Wt &t = wx[x];
            float r = 0, g = 0, b = 0;
            for (size_t k = 0; k < t.w.size(); ++k) {
                const uint8_t *p = in.data() + (size_t(y) * sw + t.start + k) * 3;
                r += t.w[k] * p[0];
                g += t.w[k] * p[1];
                b += t.w[k] * p[2];
            }
            float *d = tmp.data() + (size_t(y) * dw + x) * 3;
            d[0] = r;
            d[1] = g;
            d[2] = b;
        }
    }
    auto wy = weights(sh, dh);
    out.resize(size_t(dw) * dh * 3);
    for (int y = 0; y < dh; ++y) {
        const Wt &t = wy[y];
        for (int x = 0; x < dw; ++x) {
            float r = 0, g = 0, b = 0;
            for (size_t k = 0; k < t.w.size(); ++k) {
                const float *p = tmp.data() + (size_t(t.start + k) * dw + x) * 3;
                r += t.w[k] * p[0];
                g += t.w[k] * p[1];
                b += t.w[k] * p[2];
            }
            uint8_t *d = out.data() + (size_t(y) * dw + x) * 3;
            d[0] = uint8_t(std::clamp(int(std::lround(r)), 0, 255));
            d[1] = uint8_t(std::clamp(int(std::lround(g)), 0, 255));
            d[2] = uint8_t(std::clamp(int(std::lround(b)), 0, 255));
        }
    }
}

hm_engine_status_t gather_flat(Engine &e, uint64_t total, const uint8_t *local_dev,
                               uint16_t *full_dev, bool keep_all) {
    uint64_t ext[3];
    flat_extents(total, ext);
    uint64_t off = 0;
    for (uint32_t r = 0; r < e.cfg.rank; ++r) off += ext[r];
    uint64_t le = ext[e.cfg.rank];
    const uint64_t chunk = 1u << 20;
    for (uint64_t c0 = 0; c0 < total; c0 += chunk) {
        uint32_t cn = uint32_t(std::min<uint64_t>(chunk, total - c0));
        uint32_t pad = (cn + 31u) & ~31u;
        ops::fill_zero(e.tmp_f32, size_t(pad) * 4);
        uint64_t i0 = std::max(c0, off), i1 = std::min(c0 + cn, off + le);
        if (i1 > i0)
            ops::cast_bf16_f32(reinterpret_cast<const uint16_t *>(local_dev) + (i0 - off),
                               e.tmp_f32 + (i0 - c0), size_t(i1 - i0));
        hm_engine_status_t st = allreduce_f32(e, e.tmp_f32, pad);
        if (st != HM_ENGINE_OK) return st;
        if (full_dev && (keep_all || e.cfg.rank == 0))
            ops::cast_f32_bf16(e.tmp_f32, full_dev + c0, cn);
    }
    return HM_ENGINE_OK;
}

uint64_t vt_elems(const ModelWeights::VisionTensor &v) {
    return uint64_t(v.local.glob_rows) * v.local.glob_cols;
}

struct SlotPinGuard {
    uint32_t &pin;
    SlotPinGuard(VisionCache &cache, VisionCache::Entry *entry)
        : pin(cache.pins[entry-cache.entries.data()]) { ++pin; }
    SlotPinGuard(const SlotPinGuard &) = delete;
    ~SlotPinGuard() { --pin; }
};

} // namespace

bool image_decode_plan(const uint8_t *bytes, size_t len, const char *media_type, int *n_llm_h,
                       int *n_llm_w, int *n_vit_h, int *n_vit_w, uint16_t **patches_host) {
    if (!bytes || !len || !patches_host) return false;
    std::vector<uint8_t> rgb;
    VecZeroGuard<uint8_t> rgb_guard{rgb};
    int w = 0, h = 0;
    if (!decode_rgb(bytes, len, media_type, rgb, &w, &h)) return false;
    int llh = 0, llw = 0, vh = 0, vw = 0;
    plan_image_grid(w, h, &llh, &llw, &vh, &vw);
    int best_w = vw * 14, best_h = vh * 14;
    double ir = double(w) / h, dr = double(best_w) / best_h;
    int rw = best_w, rh = best_h;
    if (ir != dr) {
        if (ir > dr) {
            int nh = int(std::lround(double(h) / w * best_w));
            rh = std::clamp(nh, 1, best_h);
            rw = best_w;
        } else {
            int nw = int(std::lround(double(w) / h * best_h));
            rw = std::clamp(nw, 1, best_w);
            rh = best_h;
        }
    }
    std::vector<uint8_t> resized;
    VecZeroGuard<uint8_t> resized_guard{resized};
    resize_bicubic(rgb, w, h, rw, rh, resized);
    std::vector<uint8_t> padded(size_t(best_w) * best_h * 3, 127);
    VecZeroGuard<uint8_t> padded_guard{padded};
    int ox = std::clamp(int(std::lround((best_w - rw) * 0.5)), 0, best_w - rw);
    int oy = std::clamp(int(std::lround((best_h - rh) * 0.5)), 0, best_h - rh);
    for (int y = 0; y < rh; ++y)
        std::memcpy(padded.data() + (size_t(oy + y) * best_w + ox) * 3,
                    resized.data() + size_t(y) * rw * 3, size_t(rw) * 3);
    uint64_t n_tokens = uint64_t(vh) * vw;
    uint16_t *patches = static_cast<uint16_t *>(
        std::calloc(size_t(n_tokens) * kPatchPad, sizeof(uint16_t)));
    if (!patches) return false;
    for (int th = 0; th < vh; ++th) {
        for (int tw = 0; tw < vw; ++tw) {
            uint16_t *dst = patches + (size_t(th) * vw + tw) * kPatchPad;
            for (int c = 0; c < 3; ++c)
                for (int py = 0; py < 14; ++py)
                    for (int px = 0; px < 14; ++px) {
                        int x = tw * 14 + px, y = th * 14 + py;
                        float v = float(padded[(size_t(y) * best_w + x) * 3 + c]) / 255.f;
                        v = (v - 0.5f) / 0.5f;
                        dst[c * 196 + py * 14 + px] = f32_to_bf16(v);
                    }
        }
    }
    *patches_host = patches;
    if (n_llm_h) *n_llm_h = llh;
    if (n_llm_w) *n_llm_w = llw;
    if (n_vit_h) *n_vit_h = vh;
    if (n_vit_w) *n_vit_w = vw;
    return true;
}

hm_engine_status_t vision_gather_weights(Engine &e) {
    ModelWeights &w = e.w;
    if (!w.loaded) return HM_ENGINE_E_INVALID;
    if (!e.cfg.rank) {
        auto &cache = e.vision_cache;
        e.vision_scratch_bytes = kVisionScratchBytes;
        if (hipMalloc(&e.vision_scratch,kVisionScratchBytes) != hipSuccess ||
            hipHostMalloc(&e.vision_upload,kVisionUploadBytes) != hipSuccess ||
            (cache.capacity && hipMalloc(&cache.data,cache.capacity*kVisionSlotBytes) != hipSuccess))
            return HM_ENGINE_E_HIP;
    }
    uint64_t total_bytes = 0;
    std::vector<std::pair<ModelWeights::VisionTensor *, uint64_t>> items;
    auto add = [&](ModelWeights::VisionTensor &v) {
        items.emplace_back(&v, total_bytes);
        total_bytes += vt_elems(v) * 2;
    };
    add(w.patch_w); add(w.patch_b); add(w.norm_w);
    add(w.aligner_w1); add(w.aligner_w1_b); add(w.aligner_w2); add(w.aligner_w2_b);
    for (auto &b : w.vision_blocks) {
        add(b.wqkv_w); add(b.wqkv_b); add(b.wo_w); add(b.wo_b); add(b.mlp_w1); add(b.mlp_w2);
        add(b.norm1); add(b.norm2);
    }
    if (e.cfg.rank == 0) {
        void *p = nullptr;
        if (hipMalloc(&p, total_bytes) != hipSuccess) return HM_ENGINE_E_HIP;
        w.vision_full_dev = static_cast<uint8_t *>(p);
        w.vision_full_bytes = size_t(total_bytes);
        for (auto &it : items)
            it.first->full_dev = w.vision_full_dev + it.second;
    }
    for (auto &it : items) {
        ModelWeights::VisionTensor *v = it.first;
        uint16_t *full = (e.cfg.rank == 0)
                             ? reinterpret_cast<uint16_t *>(const_cast<uint8_t *>(v->full_dev))
                             : nullptr;
        hm_engine_status_t st = gather_flat(e, vt_elems(*v), v->local.ptr, full, false);
        if (st != HM_ENGINE_OK) return st;
    }
    if (e.cfg.rank == 0) {
        void *p = nullptr;
        if (hipMalloc(&p, size_t(1024) * kPatchPad * 2) != hipSuccess) return HM_ENGINE_E_HIP;
        w.patch_w_padded = static_cast<uint8_t *>(p);
        ops::pad_rows_bf16(reinterpret_cast<const uint16_t *>(w.patch_w.full_dev),
                           reinterpret_cast<uint16_t *>(w.patch_w_padded), 1024, kPatchK,
                           kPatchPad);
    }
    void *img = nullptr;
    if (hipMalloc(&img, 3 * kHidden * 2) != hipSuccess) return HM_ENGINE_E_HIP;
    uint16_t *ip = static_cast<uint16_t *>(img);
    w.image_start_full = ip;
    w.image_end_full = ip + kHidden;
    w.image_newline_full = ip + 2 * kHidden;
    hm_engine_status_t st = gather_flat(e, kHidden, w.image_start.local.ptr, ip, true);
    if (st != HM_ENGINE_OK) return st;
    st = gather_flat(e, kHidden, w.image_end.local.ptr, ip + kHidden, true);
    if (st != HM_ENGINE_OK) return st;
    st = gather_flat(e, kHidden, w.image_newline.local.ptr, ip + 2 * kHidden, true);
    return st;
}

static bool vision_policy(const Engine &e, unsigned &policy) {
    uint32_t dpp = 0, fused = 0;
    if (!vision_order::parse_flag_01("HALOMESH_VISION_DPP_V2",dpp) ||
        !vision_v1b::parse_flag_01("HALOMESH_VISION_V1B_FUSED",fused) ||
        (dpp && e.vision_wmma)) return false;
    policy = e.vision_wmma | (dpp << 1) | (fused << 2);
    return true;
}

static hm_engine_status_t vision_range(Engine &e, int n_llm_h, int n_llm_w, int n_vit_h, int n_vit_w,
                                       const uint16_t *patches_host, uint16_t *out_embed_dev,
                                       unsigned begin, unsigned end, unsigned policy) {
    if (e.cfg.rank != 0) return HM_ENGINE_E_INVALID;
    ModelWeights &w = e.w;
    if (n_vit_h < 1 || n_vit_w < 1 || n_vit_h > 10240 || n_vit_w > 10240 ||
        n_llm_h != (n_vit_h+2)/3 || n_llm_w != (n_vit_w+2)/3) return HM_ENGINE_E_INVALID;
    uint32_t N = uint32_t(n_vit_h * n_vit_w);
    uint32_t L = uint32_t(n_llm_h * n_llm_w);
    if (N == 0 || N > 10240 || L == 0 || L > 1024) return HM_ENGINE_E_CAPACITY;
    if (!e.vision_scratch || !e.vision_upload || (!begin && !patches_host) || !out_embed_dev ||
        e.vision_scratch_bytes < kVisionScratchBytes) return HM_ENGINE_E_INVALID;
    const bool use_dpp_v2 = policy & 2u;
    auto upload = [&](uint16_t *dst) {
        if (begin) return hipSuccess;
        size_t bytes = size_t(N)*kPatchPad*2;
        std::memcpy(e.vision_upload,patches_host,bytes);
        return hipMemcpyAsync(dst,e.vision_upload,bytes,hipMemcpyHostToDevice,
                              static_cast<hipStream_t>(e.stream));
    };
    // x stays at the same offset across calls. Only the first layer reads
    // host patches and only the final layer runs the aligner.
    auto run = [&](auto layers) {
        const unsigned slice = e.vision_slice ? e.vision_slice : kVisionLayers;
        for (unsigned first = begin; first < end; first += slice) {
            auto st = layers(first,std::min(first+slice,end));
            if (st != HM_ENGINE_OK) return st;
            if (first+slice < end && check_device_error(e) != HM_ENGINE_OK) return HM_ENGINE_E_HIP;
        }
        return hipGetLastError() == hipSuccess ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
    };
    if (policy & 4u) {
        auto layout = vision_v1b::plan_scratch(N, L);
        if (layout.total_bytes > e.vision_scratch_bytes) return HM_ENGINE_E_CAPACITY;
        uint8_t *base = static_cast<uint8_t *>(e.vision_scratch);
        auto *patch_dev = reinterpret_cast<uint16_t *>(base + layout.patch_dev_off);
        auto *qkv = reinterpret_cast<uint16_t *>(base + layout.qkv_off);
        auto *x = reinterpret_cast<uint16_t *>(base + layout.x_off);
        auto *y = reinterpret_cast<uint16_t *>(base + layout.y_off);
        auto *attn = reinterpret_cast<uint16_t *>(base + layout.attn_off);
        auto *grid = reinterpret_cast<uint16_t *>(base + layout.grid_off);
        auto *mid = reinterpret_cast<uint16_t *>(base + layout.mid_off);
        auto *align_mid = reinterpret_cast<uint16_t *>(base + layout.align_mid_off);
        auto *tail_f32 = reinterpret_cast<float *>(base + layout.tail_f32_off);
        auto *tail_b16 = reinterpret_cast<uint16_t *>(base + layout.tail_b16_off);
        if (upload(patch_dev) != hipSuccess) return HM_ENGINE_E_HIP;
        hm_context ctx{static_cast<void *>(e.stream), e.device_error};
        auto tail_gemm = [&](const uint16_t *xin, const void *win, void *yout,
                             const uint16_t *bias, uint32_t m, uint32_t n, uint32_t k,
                             bool f32_out = false) {
            hm_status_t st =
                hm_bf16_gemm(ctx, xin, reinterpret_cast<const hm_bf16 *>(win), tail_f32, m, n, k);
            if (st != HM_OK) return false;
            if (f32_out) return true;
            if (bias) ops::bias_cast_bf16(tail_f32, bias, static_cast<uint16_t *>(yout), m, n);
            else ops::cast_f32_bf16(tail_f32, static_cast<uint16_t *>(yout), size_t(m) * n);
            return true;
        };
        auto sp = vision_v1b::split_vision_rows(N);
        auto *patch_b = reinterpret_cast<const uint16_t *>(w.patch_b.full_dev);
        if (!begin && sp.wmma_rows) {
            ops::vision_v1b_patch_embed_bias(
                patch_dev, reinterpret_cast<const uint16_t *>(w.patch_w_padded), patch_b, x,
                sp.wmma_rows);
        }
        if (!begin && sp.tail_rows) {
            if (!tail_gemm(patch_dev + size_t(sp.wmma_rows) * kPatchPad, w.patch_w_padded,
                           x + size_t(sp.wmma_rows) * 1024u, patch_b, sp.tail_rows, 1024u,
                           kPatchPad))
                return HM_ENGINE_E_HIP;
        }
        auto layers_v1b = [&](unsigned first, unsigned end) {
            for (unsigned b = first; b < end; ++b) {
                auto &B = w.vision_blocks[b];
                auto *norm1 = reinterpret_cast<const uint16_t *>(B.norm1.full_dev);
                auto *norm2 = reinterpret_cast<const uint16_t *>(B.norm2.full_dev);
                auto *wqkv_w = reinterpret_cast<const uint16_t *>(B.wqkv_w.full_dev);
                auto *wqkv_b = reinterpret_cast<const uint16_t *>(B.wqkv_b.full_dev);
                auto *wo_w = reinterpret_cast<const uint16_t *>(B.wo_w.full_dev);
                auto *wo_b = reinterpret_cast<const uint16_t *>(B.wo_b.full_dev);
                auto *mlp_w1 = reinterpret_cast<const uint16_t *>(B.mlp_w1.full_dev);
                auto *mlp_w2 = reinterpret_cast<const uint16_t *>(B.mlp_w2.full_dev);
                if (sp.wmma_rows) {
                    ops::vision_v1b_norm_wqkv_rope(x, norm1, y, wqkv_w, wqkv_b, qkv, sp.wmma_rows,
                                                   uint32_t(n_vit_w));
                }
                if (sp.tail_rows) {
                    if (hm_rmsnorm_bf16(ctx, x + size_t(sp.wmma_rows) * 1024u, norm1,
                                        y + size_t(sp.wmma_rows) * 1024u, sp.tail_rows, 1024u,
                                        1e-6f) != HM_OK)
                        return HM_ENGINE_E_HIP;
                    if (!tail_gemm(y + size_t(sp.wmma_rows) * 1024u, B.wqkv_w.full_dev,
                                   qkv + size_t(sp.wmma_rows) * 3072u, wqkv_b, sp.tail_rows, 3072u,
                                   1024u))
                        return HM_ENGINE_E_HIP;
                    ops::vision_rope_range(qkv, sp.wmma_rows, sp.tail_rows, uint32_t(n_vit_w));
                }
                if (use_dpp_v2) ops::vision_attention_dpp_v2(qkv, attn, N);
                else ops::vision_attention(qkv, attn, N,
                                      e.vision_wmma ? ops::VisionAttention::Wmma
                                                    : ops::VisionAttention::Strict);
                if (sp.wmma_rows) {
                    ops::vision_v1b_wo_res_norm(attn, wo_w, wo_b, x, norm2, y, sp.wmma_rows);
                }
                if (sp.tail_rows) {
                    if (!tail_gemm(attn + size_t(sp.wmma_rows) * 1024u, B.wo_w.full_dev,
                                   y + size_t(sp.wmma_rows) * 1024u, wo_b, sp.tail_rows, 1024u,
                                   1024u))
                        return HM_ENGINE_E_HIP;
                    ops::add_bf16(x + size_t(sp.wmma_rows) * 1024u,
                                  y + size_t(sp.wmma_rows) * 1024u,
                                  x + size_t(sp.wmma_rows) * 1024u, size_t(sp.tail_rows) * 1024u);
                    if (hm_rmsnorm_bf16(ctx, x + size_t(sp.wmma_rows) * 1024u, norm2,
                                        y + size_t(sp.wmma_rows) * 1024u, sp.tail_rows, 1024u,
                                        1e-6f) != HM_OK)
                        return HM_ENGINE_E_HIP;
                }
                if (sp.wmma_rows) {
                    ops::vision_v1b_mlp_w1_silu(y, mlp_w1, mid, sp.wmma_rows);
                    ops::vision_v1b_mlp_w2_res(mid, mlp_w2, x, sp.wmma_rows);
                }
                if (sp.tail_rows) {
                    if (!tail_gemm(y + size_t(sp.wmma_rows) * 1024u, B.mlp_w1.full_dev, tail_f32,
                                   nullptr, sp.tail_rows, 5632u, 1024u, true))
                        return HM_ENGINE_E_HIP;
                    ops::cast_f32_bf16(tail_f32, tail_b16, size_t(sp.tail_rows) * 5632u);
                    ops::vision_silu_mul(tail_b16, mid + size_t(sp.wmma_rows) * 2816u, sp.tail_rows,
                                         2816u);
                    if (!tail_gemm(mid + size_t(sp.wmma_rows) * 2816u, B.mlp_w2.full_dev, tail_f32,
                                   nullptr, sp.tail_rows, 1024u, 2816u, true))
                        return HM_ENGINE_E_HIP;
                    ops::cast_f32_bf16(tail_f32, tail_b16, size_t(sp.tail_rows) * 1024u);
                    ops::add_bf16(x + size_t(sp.wmma_rows) * 1024u, tail_b16,
                                  x + size_t(sp.wmma_rows) * 1024u, size_t(sp.tail_rows) * 1024u);
                }
            }
            return HM_ENGINE_OK;
        };
        auto st = run(layers_v1b);
        if (st != HM_ENGINE_OK || end != kVisionLayers) return st;
        ops::vision_v1b_norm_grid(x, reinterpret_cast<const uint16_t *>(w.norm_w.full_dev), grid,
                                  uint32_t(n_vit_h), uint32_t(n_vit_w));
        if (vision_v1b::aligner_uses_wmma(L)) {
            ops::vision_v1b_aligner_w1_gelu(
                grid, reinterpret_cast<const uint16_t *>(w.aligner_w1.full_dev),
                reinterpret_cast<const uint16_t *>(w.aligner_w1_b.full_dev), align_mid, L);
            ops::vision_v1b_aligner_w2_bias(
                align_mid, reinterpret_cast<const uint16_t *>(w.aligner_w2.full_dev),
                reinterpret_cast<const uint16_t *>(w.aligner_w2_b.full_dev), out_embed_dev, L);
        } else {
            if (!tail_gemm(grid, w.aligner_w1.full_dev, tail_f32, nullptr, L, 5120u, 9216u, true))
                return HM_ENGINE_E_HIP;
            ops::bias_gelu_bf16(tail_f32,
                                reinterpret_cast<const uint16_t *>(w.aligner_w1_b.full_dev),
                                align_mid, L, 5120u);
            if (!tail_gemm(align_mid, w.aligner_w2.full_dev, tail_f32, nullptr, L, 5120u, 5120u,
                           true))
                return HM_ENGINE_E_HIP;
            ops::bias_cast_bf16(tail_f32,
                                reinterpret_cast<const uint16_t *>(w.aligner_w2_b.full_dev),
                                out_embed_dev, L, 5120u);
        }
        return hipGetLastError() == hipSuccess ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
    }
    constexpr unsigned chunk = kVisionChunk;
    uint8_t *base = static_cast<uint8_t *>(e.vision_scratch);
    size_t off = 0;
    auto take = [&](size_t bytes) { uint8_t *p = base + off; off += (bytes + 255) & ~size_t(255); return p; };
    uint16_t *patch_dev = reinterpret_cast<uint16_t *>(take(size_t(N) * kPatchPad * 2));
    uint16_t *qkv = reinterpret_cast<uint16_t *>(take(size_t(N) * 3072 * 2));
    uint16_t *x = reinterpret_cast<uint16_t *>(take(size_t(N) * 1024 * 2));
    uint16_t *y = reinterpret_cast<uint16_t *>(take(size_t(N) * 1024 * 2));
    uint16_t *attn = reinterpret_cast<uint16_t *>(take(size_t(N) * 1024 * 2));
    uint16_t *grid = reinterpret_cast<uint16_t *>(take(size_t(L) * 9216 * 2));
    float *f32 = reinterpret_cast<float *>(take(size_t(chunk) * 5632 * 4));
    uint16_t *b16 = reinterpret_cast<uint16_t *>(take(size_t(chunk) * 5632 * 2));
    uint16_t *mid = reinterpret_cast<uint16_t *>(take(size_t(chunk) * 2816 * 2));
    if (off > e.vision_scratch_bytes) return HM_ENGINE_E_CAPACITY;
    if (upload(patch_dev) != hipSuccess) return HM_ENGINE_E_HIP;
    hm_context ctx{static_cast<void *>(e.stream), e.device_error};
    auto gemm = [&](const uint16_t *xin, const void *win, void *yout, const uint16_t *bias,
                    uint32_t m, uint32_t n, uint32_t k, bool f32_out = false) {
        hm_status_t st = hm_bf16_gemm(ctx, xin, reinterpret_cast<const hm_bf16 *>(win), f32, m, n, k);
        if (st != HM_OK) return false;
        if (f32_out) return true;
        if (bias) ops::bias_cast_bf16(f32, bias, static_cast<uint16_t *>(yout), m, n);
        else ops::cast_f32_bf16(f32, static_cast<uint16_t *>(yout), size_t(m) * n);
        return true;
    };
    /* patch embed, padded K=608 */
    for (uint32_t r = 0; !begin && r < N; r += chunk) {
        uint32_t cnt = std::min(chunk, N - r);
        if (!gemm(patch_dev + size_t(r) * kPatchPad, w.patch_w_padded, x + size_t(r) * 1024,
                  reinterpret_cast<const uint16_t *>(w.patch_b.full_dev), cnt, 1024, kPatchPad))
            return HM_ENGINE_E_HIP;
    }
    auto layers = [&](unsigned first, unsigned end) {
        for (unsigned b = first; b < end; ++b) {
            auto &B = w.vision_blocks[b];
            const uint16_t *norm1 = reinterpret_cast<const uint16_t *>(B.norm1.full_dev);
            const uint16_t *norm2 = reinterpret_cast<const uint16_t *>(B.norm2.full_dev);
            if (hm_rmsnorm_bf16(ctx, reinterpret_cast<hm_bf16 *>(x), norm1, reinterpret_cast<hm_bf16 *>(y),
                                N, 1024, 1e-6f) != HM_OK)
                return HM_ENGINE_E_HIP;
            for (uint32_t r = 0; r < N; r += chunk) {
                uint32_t cnt = std::min(chunk, N - r);
                if (!gemm(y + size_t(r) * 1024, B.wqkv_w.full_dev, qkv + size_t(r) * 3072,
                          reinterpret_cast<const uint16_t *>(B.wqkv_b.full_dev), cnt, 3072, 1024))
                    return HM_ENGINE_E_HIP;
            }
            ops::vision_rope(qkv, uint32_t(n_vit_h), uint32_t(n_vit_w), 16, 64);
            if (use_dpp_v2) ops::vision_attention_dpp_v2(qkv, attn, N);
            else ops::vision_attention(qkv,attn,N,e.vision_wmma ? ops::VisionAttention::Wmma :
                                                                  ops::VisionAttention::Strict);
            for (uint32_t r = 0; r < N; r += chunk) {
                uint32_t cnt = std::min(chunk, N - r);
                if (!gemm(attn + size_t(r) * 1024, B.wo_w.full_dev, y + size_t(r) * 1024,
                          reinterpret_cast<const uint16_t *>(B.wo_b.full_dev), cnt, 1024, 1024))
                    return HM_ENGINE_E_HIP;
            }
            ops::add_bf16(x, y, x, size_t(N) * 1024);
            if (hm_rmsnorm_bf16(ctx, reinterpret_cast<hm_bf16 *>(x), norm2,
                                reinterpret_cast<hm_bf16 *>(y), N, 1024, 1e-6f) != HM_OK)
                return HM_ENGINE_E_HIP;
            for (uint32_t r = 0; r < N; r += chunk) {
                uint32_t cnt = std::min(chunk, N - r);
                if (!gemm(y + size_t(r) * 1024, B.mlp_w1.full_dev, f32, nullptr, cnt, 5632, 1024,
                          true))
                    return HM_ENGINE_E_HIP;
                ops::cast_f32_bf16(f32, b16, size_t(cnt) * 5632);
                ops::vision_silu_mul(b16, mid, cnt, 2816);
                if (!gemm(mid, B.mlp_w2.full_dev, f32, nullptr, cnt, 1024, 2816, true))
                    return HM_ENGINE_E_HIP;
                ops::cast_f32_bf16(f32, b16, size_t(cnt) * 1024);
                ops::add_bf16(x + size_t(r) * 1024, b16, x + size_t(r) * 1024, size_t(cnt) * 1024);
            }
        }
        return HM_ENGINE_OK;
    };
    auto st = run(layers);
    if (st != HM_ENGINE_OK || end != kVisionLayers) return st;
    if (hm_rmsnorm_bf16(ctx, reinterpret_cast<hm_bf16 *>(x),
                        reinterpret_cast<const uint16_t *>(w.norm_w.full_dev),
                        reinterpret_cast<hm_bf16 *>(y), N, 1024, 1e-6f) != HM_OK)
        return HM_ENGINE_E_HIP;
    ops::vision_aligner_grid(y, grid, uint32_t(n_vit_h), uint32_t(n_vit_w), 1024, 3);
    if (!gemm(grid,w.aligner_w1.full_dev,f32,nullptr,L,5120,9216,true)) return HM_ENGINE_E_HIP;
    ops::bias_gelu_bf16(f32,reinterpret_cast<const uint16_t *>(w.aligner_w1_b.full_dev),b16,L,5120);
    if (!gemm(b16,w.aligner_w2.full_dev,f32,nullptr,L,5120,5120,true)) return HM_ENGINE_E_HIP;
    ops::bias_cast_bf16(f32,reinterpret_cast<const uint16_t *>(w.aligner_w2_b.full_dev),
                        out_embed_dev,L,5120);
    return HM_ENGINE_OK;
}

hm_engine_status_t vision_forward(Engine &e, int n_llm_h, int n_llm_w, int n_vit_h, int n_vit_w,
                                  const uint16_t *patches_host, uint16_t *out_embed_dev) {
    unsigned policy;
    if (!vision_policy(e,policy)) return HM_ENGINE_E_INVALID;
    return vision_range(e,n_llm_h,n_llm_w,n_vit_h,n_vit_w,patches_host,out_embed_dev,
                        0,kVisionLayers,policy);
}

VisionCache::Entry *VisionCache::lookup(uint64_t scope, const PrefixDigest &digest) {
    if (!scope) return nullptr;
    for (unsigned i = 0; i < capacity; ++i) {
        auto &entry = entries[i];
        if (entry.used && entry.scope_hash == scope && entry.digest == digest) {
            entry.used = ++clock;
            return &entry;
        }
    }
    return nullptr;
}

VisionCache::Entry *VisionCache::victim(uint64_t scope) {
    if (!scope || !capacity) return nullptr;
    const uint32_t cap = std::min<uint32_t>(capacity, uint32_t(entries.size()));
    const uint32_t quota = cap >= 4 ? std::max<uint32_t>(1u, cap / 4u) : cap;
    struct ScopeCount {
        uint64_t scope = 0;
        uint32_t count = 0;
    };
    ScopeCount counts[64]{};
    uint32_t n_scopes = 0;
    auto count_of = [&](uint64_t s) -> uint32_t {
        for (uint32_t k = 0; k < n_scopes; ++k)
            if (counts[k].scope == s) return counts[k].count;
        return 0;
    };
    for (uint32_t i = 0; i < cap; ++i) {
        if (!entries[i].used || !entries[i].scope_hash) continue;
        bool found = false;
        for (uint32_t k = 0; k < n_scopes; ++k) {
            if (counts[k].scope == entries[i].scope_hash) {
                ++counts[k].count;
                found = true;
                break;
            }
        }
        if (!found && n_scopes < 64) counts[n_scopes++] = {entries[i].scope_hash, 1};
    }
    const uint32_t scope_count = count_of(scope);
    Entry *free_slot = nullptr;
    Entry *same_lru = nullptr;
    Entry *over_quota_lru = nullptr;
    Entry *global_lru = nullptr;
    for (uint32_t i = 0; i < cap; ++i) {
        if (pins[i] != 0) continue;
        Entry &e = entries[i];
        if (!e.used) {
            if (!free_slot) free_slot = &e;
            continue;
        }
        if (e.scope_hash == scope && (!same_lru || e.used < same_lru->used)) same_lru = &e;
        if (count_of(e.scope_hash) > quota &&
            (!over_quota_lru || e.used < over_quota_lru->used))
            over_quota_lru = &e;
        if (!global_lru || e.used < global_lru->used) global_lru = &e;
    }
    // Enforce per-scope quota (SEC-5): once a tenant reaches its slot quota it
    // may only evict its own unpinned LRU entries, preventing cross-tenant
    // eviction DoS and global-LRU Prime+Probe timing oracles.
    if (scope_count >= quota) return same_lru;
    if (free_slot) return free_slot;
    if (over_quota_lru) return over_quota_lru;
    return global_lru;
}

bool vision_key(const ImageStore &image, const PrefixDigest &manifest, unsigned policy, PrefixDigest &key) {
    static_assert(std::endian::native == std::endian::little && sizeof(policy) == 4);
    if (!image.scope_hash) return false;
    PrefixDigest raw;
    uint64_t len = image.bytes.size();
    uint64_t media_len = image.media_type.size();
    if (!SHA256(image.bytes.data(),len,raw.data())) return false;
    std::string bytes = "hm/vision/embed/v3";
    bytes.append(reinterpret_cast<const char *>(&image.scope_hash),sizeof(image.scope_hash));
    bytes.append(reinterpret_cast<const char *>(manifest.data()),manifest.size());
    bytes.append(reinterpret_cast<const char *>(&policy),sizeof(policy));
    bytes.append(reinterpret_cast<const char *>(&media_len),sizeof(media_len));
    bytes.append(image.media_type.data(),image.media_type.size());
    bytes.append(reinterpret_cast<const char *>(&len),sizeof(len));
    bytes.append(reinterpret_cast<const char *>(raw.data()),raw.size());
    return SHA256(reinterpret_cast<const uint8_t *>(bytes.data()),bytes.size(),key.data());
}

// Never touch the pinned source after an unsuccessful fence. Teardown or
// purge can scrub it once a later synchronization proves DMA has completed.
static hm_engine_status_t finish_vision(Engine &e, size_t patch_bytes) {
    auto st = check_device_error(e);
    if (st != HM_ENGINE_OK) {
        e.fabric_fatal = true;
        return st;
    }
    secure_zero(e.vision_upload, std::min(patch_bytes, kVisionUploadBytes));
    return HM_ENGINE_OK;
}

hm_engine_status_t vision_embed(Engine &e, ImageStore &img, unsigned offset, unsigned remaining,
                                int &h, int &w, VisionStage *stage) {
    auto &active = e.vision_stage;
    if (!stage && active.cursor) {
        if (active.seq_id != img.seq_id || active.next != kVisionLayers || offset)
            return HM_ENGINE_E_PROTOCOL;
        h = active.h;
        w = active.w;
        if (unsigned(h*w+h+2) > remaining) return HM_ENGINE_E_CAPACITY;
        img.n_llm_h = h;
        img.n_llm_w = w;
        img.vision_policy = active.policy;
        if (active.has_key) {
            img.vision_key = active.key;
            img.has_vision_key = true;
        }
        // The ordinary step broadcasts these rows directly from img_embed.
        active = {};
        return HM_ENGINE_OK;
    }
    auto &cache = e.vision_cache;
    const bool cacheable = cache.enabled(img);
    const uint64_t epoch_before = cache.epoch;
    VisionStage local;
    auto &job = stage ? *stage : local;
    auto &key = job.key;
    auto &vh = job.vh;
    auto &vw = job.vw;
    uint16_t *patches = nullptr;
    VisionCache::Entry *hit = nullptr;
    if (!job.next) {
        if (!vision_policy(e,job.policy)) return HM_ENGINE_E_INVALID;
        if (img.scope_hash) {
            if (!vision_key(img,e.manifest,job.policy,key)) return HM_ENGINE_E_LOAD;
            job.has_key = true;
        }
        hit = cacheable ? cache.lookup(img.scope_hash,key) : nullptr;
        if (hit) {
            h = hit->h;
            w = hit->w;
        } else if (!image_decode_plan(img.bytes.data(),img.bytes.size(),img.media_type.c_str(),
                                      &h,&w,&vh,&vw,&patches)) return HM_ENGINE_E_INVALID;
    }
    const size_t patch_bytes = patches ? size_t(vh) * size_t(vw) * kPatchPad * sizeof(uint16_t) : 0;
    struct PatchScrubGuard {
        uint16_t *p;
        size_t n;
        ~PatchScrubGuard() {
            if (p) {
                secure_zero(p, n);
                std::free(p);
            }
        }
    } owned{patches, patch_bytes};
    const unsigned rows = h*w, expanded = rows+h+2;
    if (!rows || expanded > 1024 || expanded > remaining || offset > kMaxRows-rows)
        return HM_ENGINE_E_CAPACITY;
    if (!e.img_embed || !e.device_error || (cacheable && !cache.data)) return HM_ENGINE_E_INVALID;
    auto *out = e.img_embed+size_t(offset)*kHidden;
    auto copy = [&](uint16_t *dst, const uint16_t *src) {
        return hipMemcpyAsync(dst,src,size_t(rows)*kHidden*2,hipMemcpyDeviceToDevice,
                              static_cast<hipStream_t>(e.stream)) == hipSuccess;
    };
    if (hit) {
        SlotPinGuard pin(cache, hit);
        if (!copy(out,cache.rows(hit))) return HM_ENGINE_E_HIP;
        if (stage && finish_vision(e,0) != HM_ENGINE_OK) return HM_ENGINE_E_HIP;
        job.next = kVisionLayers;
        if (!stage) {
            img.n_llm_h = h;
            img.n_llm_w = w;
            img.vision_policy = job.policy;
            if (job.has_key) {
                img.vision_key = key;
                img.has_vision_key = true;
            }
        }
        return HM_ENGINE_OK;
    }
    const unsigned end = stage ? job.next+1 : kVisionLayers;
    if (stage) {
        auto status = dispatch_vision_slice(e,job.next);
        if (status != HM_ENGINE_OK) return status;
    }
    auto st = vision_range(e,h,w,vh,vw,patches,out,job.next,end,job.policy);
    if (end < kVisionLayers && st == HM_ENGINE_OK) {
        st = finish_vision(e,patch_bytes);
        if (st == HM_ENGINE_OK) job.next = end;
        return st;
    }
    auto stream = static_cast<hipStream_t>(e.stream);
    // Wipe scratch after the last use on the producer stream. A partial
    // result must never become a lookup hit, even if a copy or fence fails.
    if (e.vision_scratch &&
        hipMemsetAsync(e.vision_scratch, 0, e.vision_scratch_bytes, stream) != hipSuccess) {
        e.fabric_fatal = true;
        st = HM_ENGINE_E_HIP;
    }
    auto *entry = st == HM_ENGINE_OK && cacheable && cache.epoch == epoch_before &&
                  !cache.lookup(img.scope_hash, key) ? cache.victim(img.scope_hash) : nullptr;
    if (entry) {
        SlotPinGuard pin(cache, entry);
        *entry = {};
        if (hipMemsetAsync(cache.rows(entry), 0, kVisionSlotBytes, stream) != hipSuccess ||
            !copy(cache.rows(entry),out)) st = HM_ENGINE_E_HIP;
    }
    if (finish_vision(e,patch_bytes) != HM_ENGINE_OK) st = HM_ENGINE_E_HIP;
    if (entry) {
        if (st == HM_ENGINE_OK && cache.epoch == epoch_before) {
            *entry = {key,++cache.clock,h,w,img.scope_hash};
        } else {
            auto wipe = hipMemsetAsync(cache.rows(entry), 0, kVisionSlotBytes, stream);
            if (hipStreamSynchronize(stream) != hipSuccess || wipe != hipSuccess) {
                e.fabric_fatal = true;
                return HM_ENGINE_E_HIP;
            }
            return st == HM_ENGINE_OK ? HM_ENGINE_E_PROTOCOL : st;
        }
    }
    if (st == HM_ENGINE_OK) {
        job.next = end;
        if (!stage) {
            img.n_llm_h = h;
            img.n_llm_w = w;
            img.vision_policy = job.policy;
            if (job.has_key) {
                img.vision_key = key;
                img.has_vision_key = true;
            }
        }
    }
    return st;
}

} // namespace hmrt
