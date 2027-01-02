// Standalone end-to-end silicon smoke/oracle for the held 09 V1b dispatch.
// Reads the exact HVP1 native-vision input stream (same format as the existing
// vision feed): cases/images followed by the 970,506,240-byte native vision
// weight payload. Never touches a model directory directly.
//   feed.py --panel smoke | test_vision_v1b_e2e_silicon --run-gfx1151
// Single-device smoke only; the transport wrapper is a test-only exchange
// stub so the public layer-yield path can run without an RDMA peer.
#include <hip/hip_runtime.h>
#include "runtime_internal.hpp"

#include <openssl/sha.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace hmrt;
constexpr size_t kWeightBytes = 970506240;
constexpr const char *kNativeDigest =
    "bc26bc4649d84b7c6cf583c40b79186a5f0dffc0197a37751f7a9818b9db2727";
constexpr unsigned kCacheCapacity = 4;

[[noreturn]] void fail(const char *where) {
    std::fprintf(stderr, "vision_v1b_e2e: %s\n", where);
    std::puts("{\"kind\":\"vision_v1b_e2e\",\"correct\":false}");
    std::fflush(stdout);
    std::exit(1);
}
void need(bool ok, const char *where) { if (!ok) fail(where); }

struct Digest {
    std::array<uint8_t, 32> bytes{};
    friend bool operator==(const Digest &, const Digest &) = default;
};
Digest digest(const void *p, size_t n) {
    Digest d;
    need(SHA256(static_cast<const uint8_t *>(p), n, d.bytes.data()) != nullptr, "sha256");
    return d;
}
std::string hex(const Digest &d) {
    static constexpr char k[] = "0123456789abcdef";
    std::string s;
    for (uint8_t x : d.bytes) { s.push_back(k[x >> 4]); s.push_back(k[x & 15]); }
    return s;
}
void read_exact(void *p, size_t n, const char *where) {
    need(std::fread(p, 1, n, stdin) == n, where);
}
uint32_t number(const char *where) {
    uint32_t x = 0;
    read_exact(&x, sizeof(x), where);
    return x;
}
struct TestImage {
    uint32_t case_id = 0, image_index = 0;
    ImageStore img;
};
struct Input {
    std::vector<TestImage> images;
    std::vector<uint8_t> weights;
};
void read_hvp1(Input &in) {
    char magic[4]{};
    read_exact(magic, 4, "magic");
    need(!std::memcmp(magic, "HVP1", 4), "magic");
    need(number("device_flag") == 1, "device_flag");
    const uint32_t cases = number("case_count");
    need(cases >= 1 && cases <= 64, "case_count");
    size_t total_image_bytes = 0;
    for (uint32_t c = 0; c < cases; ++c) {
        const uint32_t id = number("case_id");
        need(id > 0, "case_id");
        const uint32_t count = number("image_count");
        need(count >= 1 && count <= 4, "image_count");
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t len = number("image_len");
            need(len >= 12 && len <= (32u << 20), "image_len");
            total_image_bytes += len;
            need(total_image_bytes <= (128u << 20), "total_image_bytes");
            Digest want;
            read_exact(want.bytes.data(), want.bytes.size(), "image_digest");
            TestImage t;
            t.case_id = id;
            t.image_index = i;
            t.img.seq_id = id;
            t.img.image_index = i;
            t.img.scope_hash = 0x5c0be00000000000ull | uint64_t(id);
            t.img.bytes.resize(len);
            read_exact(t.img.bytes.data(), len, "image_bytes");
            need(digest(t.img.bytes.data(), len) == want, "image_digest_match");
            const auto *b = t.img.bytes.data();
            if (!std::memcmp(b, "\x89PNG\r\n\x1a\n", 8)) t.img.media_type = "image/png";
            else if (b[0] == 0xff && b[1] == 0xd8) t.img.media_type = "image/jpeg";
            else {
                need(!std::memcmp(b, "RIFF", 4) && !std::memcmp(b + 8, "WEBP", 4),
                     "image_encoding");
                t.img.media_type = "image/webp";
            }
            in.images.push_back(std::move(t));
        }
    }
    in.weights.resize(kWeightBytes);
    read_exact(in.weights.data(), in.weights.size(), "weights");
    need(hex(digest(in.weights.data(), in.weights.size())) == kNativeDigest, "native_digest");
    need(std::fgetc(stdin) == EOF && std::feof(stdin) && !std::ferror(stdin), "eof");
}

extern "C" hm_transport_status_t __wrap_hm_rdma_engine_exchange_inline(
    hm_rdma_engine_t *, hm_rdma_inline_exchange_t *ex, uint64_t) {
    for (auto &peer : ex->peer) std::memcpy(peer, ex->local, ex->length);
    return HM_TRANSPORT_OK;
}
extern "C" hm_transport_status_t __wrap_hm_rdma_broadcast_bytes(
    hm_rdma_engine_t *, uint32_t, uint32_t, void *, size_t) {
    return HM_TRANSPORT_OK;
}

struct Rig {
    std::unique_ptr<hm_engine> eng = std::make_unique<hm_engine>();
    hipStream_t stream = nullptr;
    std::vector<void *> allocs;
    template <class T> T *alloc(size_t bytes) {
        void *p = nullptr;
        need(hipMalloc(&p, bytes) == hipSuccess, "hipMalloc");
        allocs.push_back(p);
        return static_cast<T *>(p);
    }
    void setup(std::vector<uint8_t> &weights) {
        need(std::getenv("HSA_OVERRIDE_GFX_VERSION") == nullptr, "hsa_override");
        int devices = 0;
        need(hipGetDeviceCount(&devices) == hipSuccess && devices == 1, "device_count");
        hipDeviceProp_t prop{};
        need(hipGetDeviceProperties(&prop, 0) == hipSuccess, "device_props");
        const std::string_view arch(prop.gcnArchName);
        need(arch.substr(0, arch.find(':')) == "gfx1151" && prop.warpSize == 32, "gfx1151");
        need(hipSetDevice(0) == hipSuccess, "set_device");
        need(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess, "stream");
        auto &e = *eng;
        e.stream = stream;
        e.cfg.rank = 0;
        e.vision_slice = 0;
        e.load_done = true;
        e.vision_wmma = 0;
        e.fabric.connected = e.fabric_ready = true;
        e.fabric.peer_link[0] = 1;
        e.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(1);
        e.vision_cache.capacity = kCacheCapacity;
        e.device_error = alloc<uint32_t>(sizeof(uint32_t));
        need(hipMemsetAsync(e.device_error, 0, sizeof(uint32_t), stream) == hipSuccess, "err_zero");
        ops::set_ctx(e.stream, e.device_error);
        e.vision_scratch = alloc<uint8_t>(kVisionScratchBytes);
        e.vision_scratch_bytes = kVisionScratchBytes;
        need(hipHostMalloc(&e.vision_upload, kVisionUploadBytes) == hipSuccess, "host_upload");
        e.vision_cache.data = alloc<uint16_t>(
            (size_t(kCacheCapacity) * kVisionSlotBytes + 1) / 2);
        need(hipMemsetAsync(e.vision_cache.data, 0,
                            size_t(kCacheCapacity) * kVisionSlotBytes, stream) == hipSuccess,
             "cache_zero_init");
        e.img_embed = alloc<uint16_t>(size_t(kMaxRows) * kHidden);
        auto &w = e.w;
        need(weights.size() == kWeightBytes, "weight_bytes");
        const Digest wd = digest(weights.data(), weights.size());
        need(hex(wd) == kNativeDigest, "native_digest2");
        e.manifest = wd.bytes;
        w.vision_full_dev = alloc<uint8_t>(kWeightBytes);
        w.vision_full_bytes = kWeightBytes;
        need(hipMemcpy(w.vision_full_dev, weights.data(), kWeightBytes, hipMemcpyHostToDevice) ==
                 hipSuccess, "weight_upload");
        std::vector<uint8_t>().swap(weights);
        size_t off = 0;
        auto bind = [&](ModelWeights::VisionTensor &v, size_t rows, size_t cols = 1) {
            v.full_dev = w.vision_full_dev + off;
            off += rows * cols * 2;
            need(off <= kWeightBytes, "weight_layout");
        };
        bind(w.patch_w, 1024, 588); bind(w.patch_b, 1024); bind(w.norm_w, 1024);
        bind(w.aligner_w1, 5120, 9216); bind(w.aligner_w1_b, 5120);
        bind(w.aligner_w2, 5120, 5120); bind(w.aligner_w2_b, 5120);
        w.vision_blocks.resize(32);
        for (auto &b : w.vision_blocks) {
            bind(b.wqkv_w, 3072, 1024); bind(b.wqkv_b, 3072);
            bind(b.wo_w, 1024, 1024); bind(b.wo_b, 1024);
            bind(b.mlp_w1, 5632, 1024); bind(b.mlp_w2, 1024, 2816);
            bind(b.norm1, 1024); bind(b.norm2, 1024);
        }
        need(off == kWeightBytes, "weight_layout_end");
        w.patch_w_padded = alloc<uint8_t>(size_t(1024) * 608 * 2);
        ops::pad_rows_bf16(reinterpret_cast<const uint16_t *>(w.patch_w.full_dev),
                           reinterpret_cast<uint16_t *>(w.patch_w_padded), 1024, 588, 608);
        need(hipGetLastError() == hipSuccess, "pad_launch");
        need(check_device_error(e) == HM_ENGINE_OK, "setup_device_error");
    }
    ~Rig() {
        if (stream) (void)hipStreamSynchronize(stream);
        if (eng) {
            if (eng->vision_upload) {
                (void)hipHostFree(eng->vision_upload);
                eng->vision_upload = nullptr;
            }
        }
        for (void *p : allocs) if (p) (void)hipFree(p);
        if (stream) (void)hipStreamDestroy(stream);
    }
};

void set_flag(bool v1b) {
    setenv("HALOMESH_VISION_V1B_FUSED", v1b ? "1" : "0", 1);
    unsetenv("HALOMESH_VISION_DPP_V2");
    unsetenv("HALOMESH_VISION_WMMA_ATTN");
}
struct Cleanup {
    bool stage_clear = true, pending_empty = true, cache_empty = true, cache_zero = true;
    bool scratch_zero = true, upload_zero = true, rows_zero = true;
    bool operator==(const Cleanup &) const = default;
};
bool all_zero_dev(const void *p, size_t bytes) {
    std::vector<uint8_t> out(std::min<size_t>(bytes, 1u << 20));
    for (size_t off = 0; off < bytes; off += out.size()) {
        const size_t n = std::min(out.size(), bytes - off);
        need(hipMemcpy(out.data(), static_cast<const uint8_t *>(p) + off, n,
                       hipMemcpyDeviceToHost) == hipSuccess, "cleanup_copy");
        if (std::any_of(out.begin(), out.begin() + n, [](uint8_t x) { return x != 0; }))
            return false;
    }
    return true;
}
bool sample_zero_dev(const void *p, size_t bytes) {
    std::array<uint8_t, 1024> out{};
    const size_t last = bytes >= out.size() ? bytes - out.size() : 0;
    for (size_t off : {size_t(0), bytes / 2, last}) {
        need(hipMemcpy(out.data(), static_cast<const uint8_t *>(p) + off, out.size(),
                       hipMemcpyDeviceToHost) == hipSuccess, "scratch_sample");
        if (std::any_of(out.begin(), out.end(), [](uint8_t x) { return x != 0; }))
            return false;
    }
    return true;
}
Cleanup cleanup_snapshot(Rig &r, const ImageStore &img, bool check_cache_bytes = true) {
    auto &e = *r.eng;
    Cleanup c;
    c.stage_clear = e.vision_stage.cursor == 0 && e.vision_stage.next == 0 &&
                    e.vision_stage.seq_id == 0;
    c.pending_empty = e.pending_images.empty();
    c.cache_empty = std::all_of(e.vision_cache.entries.begin(), e.vision_cache.entries.end(),
                                [](const VisionCache::Entry &x) { return !x.used; });
    if (check_cache_bytes) {
        c.cache_zero = all_zero_dev(e.vision_cache.data,
                                    size_t(kCacheCapacity) * kVisionSlotBytes);
        c.scratch_zero = sample_zero_dev(e.vision_scratch, e.vision_scratch_bytes);
        auto *upload = static_cast<const uint8_t *>(e.vision_upload);
        c.upload_zero = std::all_of(upload, upload + kVisionUploadBytes,
                                    [](uint8_t x) { return x == 0; });
        c.rows_zero = all_zero_dev(e.img_embed, size_t(kMaxRows) * kHidden * 2);
    }
    (void)img;
    return c;
}
void reset_scope(Rig &r, uint64_t scope) {
    need(hm_engine_purge_scope(r.eng.get(), scope) == HM_ENGINE_OK, "purge");
}
struct ImageOutput {
    std::vector<uint16_t> words;
    int h = 0, w = 0;
};
ImageOutput read_embedding(Rig &r, unsigned rows) {
    ImageOutput out;
    out.words.resize(size_t(rows) * kHidden);
    need(hipMemcpy(out.words.data(), r.eng->img_embed, out.words.size() * 2,
                   hipMemcpyDeviceToHost) == hipSuccess, "read_embedding");
    return out;
}
uint64_t fnv(const std::vector<uint16_t> &v) {
    uint64_t h = 1469598103934665603ull;
    for (uint16_t x : v) {
        h ^= uint8_t(x & 255); h *= 1099511628211ull;
        h ^= uint8_t(x >> 8); h *= 1099511628211ull;
    }
    return h;
}
size_t diff_words(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b) {
    if (a.size() != b.size()) return SIZE_MAX;
    size_t d = 0;
    for (size_t i = 0; i < a.size(); ++i) d += a[i] != b[i];
    return d;
}
void run_case(Rig &r, TestImage &t, size_t &words_out, size_t &mismatch_unsliced,
              size_t &mismatch_yield, bool &cleanup_equal, uint64_t &hash_unsliced,
              uint64_t &hash_yield) {
    auto &e = *r.eng;
    auto &img = t.img;
    const uint64_t scope = img.scope_hash;
    set_flag(false);
    reset_scope(r, scope);
    int h = 0, w = 0;
    need(vision_embed(e, img, 0, 1024, h, w) == HM_ENGINE_OK, "canonical_embed");
    const unsigned rows = unsigned(h * w);
    const auto canonical = read_embedding(r, rows);
    reset_scope(r, scope);
    const Cleanup canon_clean = cleanup_snapshot(r, img, true);

    set_flag(true);
    reset_scope(r, scope);
    h = w = 0;
    need(vision_embed(e, img, 0, 1024, h, w) == HM_ENGINE_OK, "v1b_embed");
    need(unsigned(h * w) == rows, "v1b_rows");
    const auto fused = read_embedding(r, rows);
    const size_t d1 = diff_words(canonical.words, fused.words);
    need(d1 != SIZE_MAX, "v1b_size");
    mismatch_unsliced += d1;
    hash_unsliced ^= fnv(canonical.words) + (fnv(fused.words) << 1);
    reset_scope(r, scope);
    const Cleanup fused_clean = cleanup_snapshot(r, img, true);

    // Public layer-yield path: one layer per call, then compare whole bytes.
    set_flag(true);
    reset_scope(r, scope);
    e.vision_serial = 0;
    hm_runtime_image_t ri{img.bytes.data(), img.bytes.size(), img.media_type.c_str(),
                          img.seq_id, img.image_index};
    need(hm_engine_set_seq_images_scoped(&e, img.seq_id, scope, &ri, 1) == HM_ENGINE_OK,
         "set_images");
    uint64_t cursor = 0;
    uint32_t ready = 0;
    unsigned slices = 0;
    while (true) {
        need(hm_engine_vision_slice(&e, img.seq_id, &cursor, &ready) == HM_ENGINE_OK,
             "vision_slice");
        ++slices;
        if (ready) break;
        need(slices < 32, "yield_count");
    }
    need(slices == 32 && e.vision_stage.next == 32, "yield_state");
    const auto yielded = read_embedding(r, rows);
    const size_t d2 = diff_words(canonical.words, yielded.words);
    need(d2 != SIZE_MAX, "yield_size");
    mismatch_yield += d2;
    hash_yield ^= fnv(yielded.words);
    reset_scope(r, scope);
    const Cleanup yield_clean = cleanup_snapshot(r, img, true);
    cleanup_equal &= (canon_clean == fused_clean) && (canon_clean == yield_clean);
    words_out += canonical.words.size();
}
} // namespace

int main(int argc, char **argv) {
    bool run = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--run-gfx1151")) run = true;
        else if (!std::strcmp(argv[i], "--help") || !std::strcmp(argv[i], "-h")) {
            std::fprintf(stderr, "usage: %s --run-gfx1151 < HVP1-native-vision-stream\n",
                         argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "vision_v1b_e2e: unknown argument %s\n", argv[i]);
            return 2;
        }
    }
    if (!run) {
        std::fprintf(stderr, "vision_v1b_e2e: --run-gfx1151 is required\n");
        return 2;
    }
    setvbuf(stdout, nullptr, _IOLBF, 0);
    Input in;
    read_hvp1(in);
    Rig r;
    r.setup(in.weights);
    size_t words = 0, mis_fused = 0, mis_yield = 0;
    bool cleanup_equal = true;
    uint64_t h_fused = 0, h_yield = 0;
    for (auto &t : in.images) run_case(r, t, words, mis_fused, mis_yield, cleanup_equal,
                                       h_fused, h_yield);
    const bool correct = mis_fused == 0 && mis_yield == 0 && cleanup_equal;
    std::printf("{\"kind\":\"vision_v1b_e2e\",\"correct\":%s,\"images\":%zu,"
                "\"words\":%zu,\"mismatch_unsliced\":%zu,\"mismatch_yield\":%zu,"
                "\"cleanup_equal\":%s,\"hash_unsliced\":\"%016llx\","
                "\"hash_yield\":\"%016llx\"}\n",
                correct ? "true" : "false", in.images.size(), words, mis_fused, mis_yield,
                cleanup_equal ? "true" : "false", (unsigned long long)h_fused,
                (unsigned long long)h_yield);
    return correct ? 0 : 1;
}
