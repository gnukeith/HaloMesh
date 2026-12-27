#include "crop_distributor.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <memory>
#include <string_view>
#include <thread>
#include <utility>

namespace hm::ocr::distributed {

namespace {

constexpr uint64_t kMaxRawDim = 16384ull;
constexpr uint64_t kMaxRawPixels = 16ull * 1024ull * 1024ull;
constexpr uint32_t kWaveHeaderBytes = 40u;
constexpr uint32_t kWaveRecordBytes = 52u;
constexpr uint32_t kResultRecordBytes = 24u;

using Clock = std::chrono::steady_clock;

struct Put {
    std::vector<uint8_t> bytes;

    void raw(const void *p, size_t n) {
        const auto *b = static_cast<const uint8_t *>(p);
        bytes.insert(bytes.end(), b, b + n);
    }
    void u16(uint16_t v) {
        bytes.push_back(static_cast<uint8_t>(v));
        bytes.push_back(static_cast<uint8_t>(v >> 8));
    }
    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) bytes.push_back(static_cast<uint8_t>(v >> (8 * i)));
    }
    void u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) bytes.push_back(static_cast<uint8_t>(v >> (8 * i)));
    }
    void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }
};

struct Get {
    const uint8_t *p = nullptr;
    size_t n = 0;
    size_t off = 0;
    bool ok = true;

    Get() = default;
    Get(const uint8_t *data, size_t len) : p(data), n(len) {}

    bool need(size_t k) {
        if (!ok || k > n - off) {
            ok = false;
            return false;
        }
        return true;
    }
    uint8_t u8() {
        if (!need(1)) return 0;
        return p[off++];
    }
    uint16_t u16() {
        if (!need(2)) return 0;
        uint16_t v = static_cast<uint16_t>(p[off]) |
                     static_cast<uint16_t>(static_cast<uint16_t>(p[off + 1]) << 8);
        off += 2;
        return v;
    }
    uint32_t u32() {
        if (!need(4)) return 0;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(p[off + i]) << (8 * i);
        off += 4;
        return v;
    }
    uint64_t u64() {
        if (!need(8)) return 0;
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[off + i]) << (8 * i);
        off += 8;
        return v;
    }
    int32_t i32() { return static_cast<int32_t>(u32()); }
    void raw(void *dst, size_t k) {
        if (!need(k)) return;
        if (dst && k) std::memcpy(dst, p + off, k);
        off += k;
    }
    bool done() const { return ok && off == n; }
};

inline void wr32(uint8_t *p, size_t off, uint32_t v) {
    for (int i = 0; i < 4; ++i) p[off + static_cast<size_t>(i)] = static_cast<uint8_t>(v >> (8 * i));
}
inline void wr64(uint8_t *p, size_t off, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[off + static_cast<size_t>(i)] = static_cast<uint8_t>(v >> (8 * i));
}
inline uint32_t rd32(const uint8_t *p, size_t off) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(p[off + static_cast<size_t>(i)]) << (8 * i);
    return v;
}
inline uint64_t rd64(const uint8_t *p, size_t off) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[off + static_cast<size_t>(i)]) << (8 * i);
    return v;
}

bool valid_status(int32_t st) {
    return st <= 0 && st >= static_cast<int32_t>(HM_OCR_ERR_PURGE);
}

bool deadline_remaining_ms(Clock::time_point deadline, uint32_t &out) {
    const auto now = Clock::now();
    if (now >= deadline) return false;
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count();
    if (ns <= 0) return false;
    const uint64_t ms = (static_cast<uint64_t>(ns) + 999999ull) / 1000000ull;
    out = static_cast<uint32_t>(std::min<uint64_t>(ms, std::numeric_limits<uint32_t>::max()));
    if (out == 0u) out = 1u;
    return true;
}

bool valid_aspect(uint32_t w, uint32_t h) {
    return std::max(w, h) < 200ull * std::min(w, h);
}

bool valid_task(hm_ocr_task_t t) {
    return t >= HM_OCR_TASK_OCR && t <= HM_OCR_TASK_SEAL;
}

bool valid_pixfmt(hm_ocr_pixel_format_t f) {
    return f == HM_OCR_PIXFMT_RGB8 || f == HM_OCR_PIXFMT_ENCODED;
}

hm_ocr_status_t validate_crop_input_local(const hm_ocr_crop_input_t &in, std::string &err) {
    if (in.struct_size != sizeof(hm_ocr_crop_input_t)) {
        err = "crop input struct_size mismatch";
        return HM_OCR_ERR_INVALID;
    }
    if (!valid_task(in.task) || !valid_pixfmt(in.format)) {
        err = "invalid crop task or pixel format";
        return HM_OCR_ERR_INVALID;
    }
    if (in.flags & ~(HM_OCR_CROP_FLAG_CONVERT_OTSL_HTML | HM_OCR_CROP_FLAG_DISABLE_SPEC)) {
        err = "unsupported crop flags";
        return HM_OCR_ERR_UNSUPPORTED;
    }
    if (!in.data || in.data_len == 0) {
        err = "crop input data is null or empty";
        return HM_OCR_ERR_INVALID;
    }
    if (in.format == HM_OCR_PIXFMT_RGB8) {
        if (!valid_aspect(in.width, in.height) || in.width > kMaxRawDim ||
            in.height > kMaxRawDim ||
            static_cast<uint64_t>(in.width) * in.height > kMaxRawPixels) {
            err = "RGB8 crop dimensions out of bounds";
            return HM_OCR_ERR_INVALID;
        }
        const uint64_t min_stride = static_cast<uint64_t>(in.width) * 3ull;
        const uint64_t stride =
            in.stride_bytes ? static_cast<uint64_t>(in.stride_bytes) : min_stride;
        if (stride < min_stride) {
            err = "RGB8 stride smaller than width * 3";
            return HM_OCR_ERR_INVALID;
        }
        const uint64_t needed = (static_cast<uint64_t>(in.height) - 1ull) * stride + min_stride;
        if (in.data_len < needed) {
            err = "RGB8 data_len smaller than required image bytes";
            return HM_OCR_ERR_INVALID;
        }
    }
    return HM_OCR_OK;
}

struct WaveCropRef {
    uint32_t target_rank = 0u;
    uint32_t canonical_index = 0u;
    uint32_t reading_order = 0u;
};

struct CoordWave {
    uint32_t wave_id = 0u;
    std::vector<WaveCropRef> records;
    std::array<std::vector<WaveCropRef>, kWorldSize> per_rank;
};

struct DecodedCrop {
    WaveCropRef ref;
    hm_ocr_crop_input_t crop{};
    std::vector<uint8_t> data;
};

std::vector<uint8_t> encode_wave_payload(uint64_t owner_id, uint64_t request_id,
                                         uint32_t wave_id, uint32_t total_waves,
                                         uint32_t total_crops, const CropPlan &plan,
                                         const hm_ocr_crop_input_t *crops,
                                         const CoordWave &wave) {
    Put p;
    p.u32(kMagic);
    p.u16(kProtocolVersion);
    p.u16(0u);
    p.u64(owner_id);
    p.u64(request_id);
    p.u32(wave_id);
    p.u32(total_waves);
    p.u32(total_crops);
    p.u32(static_cast<uint32_t>(wave.records.size()));
    for (const auto &rec : wave.records) {
        const auto &in = crops[rec.canonical_index];
        p.u32(rec.target_rank);
        p.u32(rec.canonical_index);
        p.u32(rec.reading_order);
        p.u32(static_cast<uint32_t>(in.task));
        p.u32(static_cast<uint32_t>(in.format));
        p.u32(in.flags);
        p.u32(in.width);
        p.u32(in.height);
        p.u32(in.stride_bytes);
        p.u32(in.max_new_tokens);
        p.u32(in.max_pixels_override);
        p.u64(static_cast<uint64_t>(in.data_len));
        p.raw(in.data, in.data_len);
    }
    (void)plan;
    return p.bytes;
}

hm_ocr_status_t decode_wave_payload(const std::vector<uint8_t> &payload, uint64_t owner_id,
                                    uint64_t request_id, uint32_t wave_id, uint32_t total_waves,
                                    uint32_t total_crops, uint32_t max_in_flight,
                                    uint32_t max_message_bytes,
                                    std::vector<DecodedCrop> &out, std::string &err) {
    out.clear();
    if (payload.size() > max_message_bytes) {
        err = "wave payload exceeds configured bound";
        return HM_OCR_ERR_BUSY;
    }
    Get g(payload.data(), payload.size());
    const uint32_t magic = g.u32();
    const uint16_t version = g.u16();
    (void)g.u16();
    const uint64_t got_owner = g.u64();
    const uint64_t got_req = g.u64();
    const uint32_t got_wave = g.u32();
    const uint32_t got_total_waves = g.u32();
    const uint32_t got_total_crops = g.u32();
    const uint32_t record_count = g.u32();
    if (!g.ok || magic != kMagic || version != kProtocolVersion || got_owner != owner_id ||
        got_req != request_id || got_wave != wave_id || got_total_waves != total_waves ||
        got_total_crops != total_crops || record_count == 0u || record_count > max_in_flight ||
        record_count > kCropPlanMaxRegions) {
        err = "malformed wave payload header";
        return HM_OCR_ERR_INVALID;
    }
    out.reserve(record_count);
    for (uint32_t i = 0; i < record_count; ++i) {
        DecodedCrop d;
        d.ref.target_rank = g.u32();
        d.ref.canonical_index = g.u32();
        d.ref.reading_order = g.u32();
        const uint32_t task = g.u32();
        const uint32_t format = g.u32();
        const uint32_t flags = g.u32();
        const uint32_t width = g.u32();
        const uint32_t height = g.u32();
        const uint32_t stride = g.u32();
        const uint32_t max_new = g.u32();
        const uint32_t max_px = g.u32();
        const uint64_t data_len = g.u64();
        if (!g.ok || d.ref.target_rank >= kWorldSize ||
            d.ref.canonical_index >= total_crops || d.ref.reading_order >= total_crops ||
            task > HM_OCR_TASK_SEAL || format > HM_OCR_PIXFMT_ENCODED ||
            (flags & ~(HM_OCR_CROP_FLAG_CONVERT_OTSL_HTML | HM_OCR_CROP_FLAG_DISABLE_SPEC)) != 0u ||
            data_len == 0u || data_len > max_message_bytes ||
            data_len > std::numeric_limits<size_t>::max()) {
            err = "malformed wave crop record";
            return HM_OCR_ERR_INVALID;
        }
        d.data.resize(static_cast<size_t>(data_len));
        g.raw(d.data.data(), d.data.size());
        if (!g.ok) {
            err = "truncated wave crop data";
            return HM_OCR_ERR_INVALID;
        }
        d.crop.struct_size = sizeof(hm_ocr_crop_input_t);
        d.crop.task = static_cast<hm_ocr_task_t>(task);
        d.crop.format = static_cast<hm_ocr_pixel_format_t>(format);
        d.crop.data = d.data.data();
        d.crop.data_len = d.data.size();
        d.crop.width = width;
        d.crop.height = height;
        d.crop.stride_bytes = stride;
        d.crop.max_new_tokens = max_new;
        d.crop.max_pixels_override = max_px;
        d.crop.flags = flags;
        hm_ocr_status_t vst = validate_crop_input_local(d.crop, err);
        if (vst != HM_OCR_OK) return vst;
        out.push_back(std::move(d));
    }
    if (!g.done()) {
        err = "trailing bytes in wave payload";
        return HM_OCR_ERR_INVALID;
    }
    return HM_OCR_OK;
}

std::vector<uint8_t> encode_result_payload(uint64_t owner_id, uint64_t request_id,
                                           uint32_t wave_id, uint32_t sender_rank,
                                           uint32_t total_crops, uint32_t max_message_bytes,
                                           const std::vector<WaveCropRef> &assigned,
                                           const std::vector<DistributedResultItem> &items,
                                           std::string &err) {
    Put p;
    p.u32(kMagic);
    p.u16(kProtocolVersion);
    p.u16(0u);
    p.u64(owner_id);
    p.u64(request_id);
    p.u32(wave_id);
    p.u32(sender_rank);
    p.u32(static_cast<uint32_t>(items.size()));
    p.u32(total_crops);
    for (size_t i = 0; i < items.size(); ++i) {
        const auto &item = items[i];
        const auto &ref = assigned[i];
        if (item.text.size() > kMaxResultTextBytes || item.tokens.size() > kMaxResultTextBytes ||
            item.tokens.size() > std::numeric_limits<uint32_t>::max()) {
            err = "result item exceeds text/token bound";
            return {};
        }
        const uint64_t item_bytes = static_cast<uint64_t>(kResultRecordBytes) +
                                    static_cast<uint64_t>(sizeof(hm_ocr_crop_stats_t)) +
                                    static_cast<uint64_t>(item.tokens.size()) * sizeof(int32_t) +
                                    static_cast<uint64_t>(item.text.size());
        if (p.bytes.size() > max_message_bytes ||
            item_bytes > static_cast<uint64_t>(max_message_bytes) - p.bytes.size()) {
            err = "result payload exceeds max_message_bytes";
            return {};
        }
        p.u32(ref.canonical_index);
        p.u32(ref.reading_order);
        p.i32(static_cast<int32_t>(item.stats.status));
        p.u32(static_cast<uint32_t>(item.text.size()));
        p.u32(static_cast<uint32_t>(item.tokens.size()));
        p.u32(static_cast<uint32_t>(sizeof(hm_ocr_crop_stats_t)));
        hm_ocr_crop_stats_t st = item.stats;
        p.raw(&st, sizeof(st));
        if (!item.tokens.empty()) p.raw(item.tokens.data(), item.tokens.size() * sizeof(int32_t));
        if (!item.text.empty()) p.raw(item.text.data(), item.text.size());
    }
    return p.bytes;
}

hm_ocr_status_t decode_result_payload(const std::vector<uint8_t> &payload, uint32_t sender_rank,
                                      uint64_t owner_id, uint64_t request_id, uint32_t wave_id,
                                      uint32_t total_crops, uint32_t expected_items,
                                      uint32_t max_message_bytes,
                                      const std::vector<WaveCropRef> &expected,
                                      std::vector<DistributedResultItem> &out,
                                      std::string &err) {
    out.clear();
    if (payload.size() > max_message_bytes) {
        err = "result payload exceeds max_message_bytes";
        return HM_OCR_ERR_BUSY;
    }
    Get g(payload.data(), payload.size());
    const uint32_t magic = g.u32();
    const uint16_t version = g.u16();
    (void)g.u16();
    const uint64_t got_owner = g.u64();
    const uint64_t got_req = g.u64();
    const uint32_t got_wave = g.u32();
    const uint32_t got_sender = g.u32();
    const uint32_t item_count = g.u32();
    const uint32_t got_crops = g.u32();
    if (!g.ok || magic != kMagic || version != kProtocolVersion || got_owner != owner_id ||
        got_req != request_id || got_wave != wave_id || got_sender != sender_rank ||
        got_crops != total_crops || item_count != expected_items ||
        item_count != expected.size()) {
        err = "malformed result payload header";
        return HM_OCR_ERR_INVALID;
    }
    std::vector<uint8_t> seen(expected_items, 0u);
    out.resize(expected_items);
    for (uint32_t i = 0; i < item_count; ++i) {
        const uint32_t canonical = g.u32();
        const uint32_t reading = g.u32();
        const int32_t status = g.i32();
        const uint32_t text_len = g.u32();
        const uint32_t token_count = g.u32();
        const uint32_t stats_size = g.u32();
        if (!g.ok || status != HM_OCR_OK || stats_size != sizeof(hm_ocr_crop_stats_t) ||
            text_len > kMaxResultTextBytes || token_count > kMaxResultTextBytes) {
            err = "malformed result item fields";
            return HM_OCR_ERR_INVALID;
        }
        hm_ocr_crop_stats_t st{};
        g.raw(&st, sizeof(st));
        if (!g.ok || static_cast<int32_t>(st.status) != HM_OCR_OK || st._reserved != 0u) {
            err = "malformed result stats";
            return HM_OCR_ERR_INVALID;
        }
        if (static_cast<uint64_t>(token_count) * sizeof(int32_t) > payload.size() - g.off ||
            static_cast<uint64_t>(text_len) > payload.size() - g.off) {
            err = "truncated result item";
            return HM_OCR_ERR_INVALID;
        }
        size_t expect_idx = expected_items;
        for (size_t j = 0; j < expected.size(); ++j) {
            if (expected[j].canonical_index == canonical) {
                expect_idx = j;
                break;
            }
        }
        if (expect_idx == expected_items || seen[expect_idx] != 0u ||
            expected[expect_idx].reading_order != reading || reading >= total_crops) {
            err = "unexpected, duplicate or misordered result item";
            return HM_OCR_ERR_INVALID;
        }
        seen[expect_idx] = 1u;
        auto &dst = out[expect_idx];
        dst.stats = st;
        dst.stats.status = HM_OCR_OK;
        dst.has_region = false;
        dst.tokens.resize(token_count);
        if (token_count) g.raw(dst.tokens.data(), dst.tokens.size() * sizeof(int32_t));
        dst.text.resize(text_len);
        if (text_len) g.raw(dst.text.data(), text_len);
        if (!g.ok) {
            err = "truncated result item payload";
            return HM_OCR_ERR_INVALID;
        }
    }
    if (!g.done()) {
        err = "trailing bytes in result payload";
        return HM_OCR_ERR_INVALID;
    }
    return HM_OCR_OK;
}

void run_local_purge(CropRankHandler *handler, uint64_t owner_id, hm_ocr_status_t &status,
                     std::string &err) {
    status = HM_OCR_OK;
    if (!handler) {
        err = "rank handler unavailable during purge";
        status = HM_OCR_ERR_PURGE;
        return;
    }
    try {
        status = handler->purge_owner(owner_id, err);
    } catch (...) {
        status = HM_OCR_ERR_PURGE;
        err = "rank purge threw";
    }
    if (status != HM_OCR_OK) {
        if (err.empty()) err = "rank purge failed";
    }
}

struct ExpectedWave {
    std::array<uint32_t, kWorldSize> counts{};
    std::array<std::vector<WaveCropRef>, kWorldSize> refs;
};

} // namespace

uint64_t fnv1a64(const void *data, size_t len) {
    uint64_t h = 14695981039346656037ull;
    const auto *p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

void encode_header(const FrameHeader &hdr, uint8_t out[kHeaderBytes]) {
    std::memset(out, 0, kHeaderBytes);
    wr32(out, 0, kMagic);
    wr32(out, 4, kHeaderBytes);
    out[8] = static_cast<uint8_t>(kProtocolVersion);
    out[9] = static_cast<uint8_t>(kProtocolVersion >> 8);
    out[10] = static_cast<uint8_t>(static_cast<uint16_t>(hdr.kind));
    out[11] = static_cast<uint8_t>(static_cast<uint16_t>(hdr.kind) >> 8);
    wr32(out, 12, hdr.sender_rank);
    wr32(out, 16, hdr.reserved);
    wr64(out, 20, hdr.sender_identity);
    wr64(out, 28, hdr.owner_id);
    wr64(out, 36, hdr.request_id);
    wr32(out, 44, hdr.wave_id);
    wr32(out, 48, hdr.total_waves);
    wr32(out, 52, static_cast<uint32_t>(hdr.status));
    wr32(out, 56, hdr.item_count);
    wr64(out, 60, hdr.payload_bytes);
    wr64(out, 68, hdr.payload_digest);
    wr32(out, 76, hdr.flags);
    wr32(out, 80, hdr.after_flags);
    wr64(out, kHeaderDigestOffset, fnv1a64(out, kHeaderDigestOffset));
}

bool decode_header(const uint8_t in[kHeaderBytes], FrameHeader &out, std::string &err) {
    if (in[248] != 0 || in[249] != 0 || in[250] != 0 || in[251] != 0 || in[252] != 0 ||
        in[253] != 0 || in[254] != 0 || in[255] != 0) {
        err = "non-zero header tail";
        return false;
    }
    const uint64_t digest = rd64(in, kHeaderDigestOffset);
    if (digest != fnv1a64(in, kHeaderDigestOffset)) {
        err = "header digest mismatch";
        return false;
    }
    FrameHeader h{};
    h.magic = rd32(in, 0);
    h.header_bytes = rd32(in, 4);
    h.version = static_cast<uint16_t>(in[8] | (static_cast<uint16_t>(in[9]) << 8));
    h.kind = static_cast<uint16_t>(in[10] | (static_cast<uint16_t>(in[11]) << 8));
    h.sender_rank = rd32(in, 12);
    h.reserved = rd32(in, 16);
    h.sender_identity = rd64(in, 20);
    h.owner_id = rd64(in, 28);
    h.request_id = rd64(in, 36);
    h.wave_id = rd32(in, 44);
    h.total_waves = rd32(in, 48);
    h.status = static_cast<int32_t>(rd32(in, 52));
    h.item_count = rd32(in, 56);
    h.payload_bytes = rd64(in, 60);
    h.payload_digest = rd64(in, 68);
    h.flags = rd32(in, 76);
    h.after_flags = rd32(in, 80);
    h.header_digest = digest;
    if (h.magic != kMagic || h.header_bytes != kHeaderBytes || h.version != kProtocolVersion ||
        !valid_msg_kind(h.kind) || h.sender_rank >= kWorldSize || h.reserved != 0u ||
        h.flags != 0u || h.after_flags != 0u || !valid_status(h.status)) {
        err = "invalid header fields";
        return false;
    }
    out = h;
    return true;
}

// ---------------------------------------------------------------------------
// C ABI transport and rank-handler adapters
// ---------------------------------------------------------------------------
namespace {

class CApiTransport final : public CropTransport {
public:
    explicit CApiTransport(hm_ocr_crop_transport_vtable_t v) : v_(v) {}
    uint32_t world_size() const override { return v_.world_size; }
    uint32_t kind() const override { return v_.kind; }
    uint32_t slots() const override { return v_.slots; }
    hm_ocr_status_t health(uint32_t timeout_ms, std::string &err) override {
        char buf[256]{};
        const hm_ocr_status_t st = v_.health(v_.ctx, timeout_ms, buf, sizeof(buf));
        if (st != HM_OCR_OK) err = buf[0] ? buf : "transport health failed";
        return st;
    }
    hm_ocr_status_t allgather(uint32_t slot, const uint64_t offsets[kWorldSize],
                              const uint64_t bytes[kWorldSize], const void *local_src,
                              void *full_dst, uint32_t timeout_ms,
                              std::string &err) override {
        char buf[256]{};
        const hm_ocr_status_t st =
            v_.allgather(v_.ctx, slot, offsets, bytes, local_src, full_dst, timeout_ms,
                         buf, sizeof(buf));
        if (st != HM_OCR_OK) err = buf[0] ? buf : "transport allgather failed";
        return st;
    }

private:
    hm_ocr_crop_transport_vtable_t v_;
};

void read_public_result(hm_ocr_result_t *res, size_t expected_count,
                        std::vector<DistributedResultItem> &out, std::string &err) {
    out.clear();
    if (!res) {
        err = "rank handler returned null result";
        return;
    }
    const size_t n = hm_ocr_result_count(res);
    if (n != expected_count) {
        err = "rank handler result count mismatch";
        return;
    }
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const char *text = nullptr;
        size_t text_len = 0;
        if (hm_ocr_result_text(res, i, &text, &text_len) != HM_OCR_OK ||
            (text_len > 0 && text == nullptr) || text_len > kMaxResultTextBytes) {
            err = "rank handler result text invalid";
            out.clear();
            return;
        }
        const int32_t *tokens = nullptr;
        size_t token_count = 0;
        if (hm_ocr_result_tokens(res, i, &tokens, &token_count) != HM_OCR_OK ||
            (token_count > 0 && tokens == nullptr) || token_count > kMaxResultTextBytes) {
            err = "rank handler result tokens invalid";
            out.clear();
            return;
        }
        hm_ocr_crop_stats_t stats{};
        if (hm_ocr_result_stats(res, i, &stats) != HM_OCR_OK || stats.status != HM_OCR_OK) {
            err = "rank handler result stats invalid";
            out.clear();
            return;
        }
        hm_ocr_layout_region_t region{};
        const bool has_region = hm_ocr_result_region(res, i, &region) == HM_OCR_OK;
        auto &dst = out[i];
        if (text_len) dst.text.assign(text, text_len);
        if (token_count) dst.tokens.assign(tokens, tokens + token_count);
        dst.stats = stats;
        dst.has_region = has_region;
        dst.region = region;
        dst.region.rectified_rgb = nullptr;
    }
}

class EngineHandler final : public CropRankHandler {
public:
    explicit EngineHandler(hm_ocr_engine_t *engine) : engine_(engine) {}
    hm_ocr_status_t recognize(uint64_t owner_id, const hm_ocr_crop_input_t *crops,
                              size_t n_crops, uint32_t timeout_ms,
                              std::vector<DistributedResultItem> &out,
                              std::string &err) override {
        out.clear();
        if (!engine_) {
            err = "local engine not attached";
            return HM_OCR_ERR_INVALID;
        }
        if (timeout_ms == 0u) {
            err = "local rank timeout expired";
            return HM_OCR_ERR_TIMEOUT;
        }
        hm_ocr_result_t *res = nullptr;
        char buf[256]{};
        const hm_ocr_status_t st =
            hm_ocr_recognize_crops(engine_, owner_id, crops, n_crops, timeout_ms, &res,
                                   buf, sizeof(buf));
        if (st != HM_OCR_OK) {
            err = buf[0] ? buf : "local recognize failed";
            if (res) hm_ocr_result_free(res);
            return st;
        }
        read_public_result(res, n_crops, out, err);
        hm_ocr_result_free(res);
        if (!err.empty()) return HM_OCR_ERR_MODEL;
        return HM_OCR_OK;
    }
    hm_ocr_status_t purge_owner(uint64_t owner_id, std::string &err) override {
        if (!engine_) {
            err = "local engine not attached";
            return HM_OCR_ERR_PURGE;
        }
        char buf[256]{};
        const hm_ocr_status_t st = hm_ocr_purge_owner(engine_, owner_id, buf, sizeof(buf));
        if (st != HM_OCR_OK) err = buf[0] ? buf : "local purge failed";
        return st == HM_OCR_OK ? HM_OCR_OK : HM_OCR_ERR_PURGE;
    }

private:
    hm_ocr_engine_t *engine_;
};

class HandlerVTable final : public CropRankHandler {
public:
    explicit HandlerVTable(hm_ocr_rank_handler_vtable_t v) : v_(v) {}
    hm_ocr_status_t recognize(uint64_t owner_id, const hm_ocr_crop_input_t *crops,
                              size_t n_crops, uint32_t timeout_ms,
                              std::vector<DistributedResultItem> &out,
                              std::string &err) override {
        out.clear();
        hm_ocr_result_t *res = nullptr;
        char buf[256]{};
        const hm_ocr_status_t st =
            v_.recognize(v_.ctx, owner_id, crops, n_crops, timeout_ms, &res, buf, sizeof(buf));
        if (st != HM_OCR_OK) {
            err = buf[0] ? buf : "rank handler recognize failed";
            if (res) hm_ocr_result_free(res);
            return st;
        }
        read_public_result(res, n_crops, out, err);
        hm_ocr_result_free(res);
        if (!err.empty()) return HM_OCR_ERR_MODEL;
        return HM_OCR_OK;
    }
    hm_ocr_status_t purge_owner(uint64_t owner_id, std::string &err) override {
        char buf[256]{};
        const hm_ocr_status_t st = v_.purge_owner(v_.ctx, owner_id, buf, sizeof(buf));
        if (st != HM_OCR_OK) err = buf[0] ? buf : "rank handler purge failed";
        return st;
    }

private:
    hm_ocr_rank_handler_vtable_t v_;
};

} // namespace

// ---------------------------------------------------------------------------
// Distributor implementation
// ---------------------------------------------------------------------------
struct CropDistributor::Impl {
    DistributorConfig cfg;
    std::shared_ptr<CropTransport> transport;
    std::shared_ptr<CropRankHandler> handler;
    uint32_t local_rank = 0u;
    uint32_t coordinator_rank = 0u;
    uint32_t max_in_flight = 0u;
    uint32_t max_message = 0u;
    std::array<uint64_t, kWorldSize> identity{};
    uint32_t next_slot = 0u;
    bool broken = false;
    std::string broken_msg;
    std::mutex mu;
    std::condition_variable cv;
    bool active = false;
    uint64_t active_owner = 0u;
    uint64_t next_request_id = 1u;
    std::atomic<bool> purge_requested{false};

    void mark_broken(std::string_view msg) {
        std::lock_guard<std::mutex> lk(mu);
        broken = true;
        if (broken_msg.empty()) {
            broken_msg = msg.empty() ? "distributed collective state broken" : std::string(msg);
        }
    }

    bool check_broken(std::string &err) {
        std::lock_guard<std::mutex> lk(mu);
        if (!broken) return false;
        err = broken_msg;
        return true;
    }

    hm_ocr_status_t exchange_headers(const FrameHeader &local_hdr,
                                     Clock::time_point deadline,
                                     std::array<FrameHeader, kWorldSize> &out,
                                     std::string &err) {
        uint32_t timeout_ms = 0u;
        if (!deadline_remaining_ms(deadline, timeout_ms)) {
            err = "deadline expired before header exchange";
            mark_broken(err);
            return HM_OCR_ERR_TIMEOUT;
        }
        if (transport->slots() == 0u) {
            err = "transport slots unavailable";
            mark_broken(err);
            return HM_OCR_ERR_UNSUPPORTED;
        }
        const uint32_t slot = next_slot % transport->slots();
        ++next_slot;
        std::vector<uint8_t> in(kHeaderBytes);
        encode_header(local_hdr, in.data());
        uint64_t offsets[kWorldSize]{0u, kHeaderBytes, 2u * kHeaderBytes};
        uint64_t bytes[kWorldSize]{kHeaderBytes, kHeaderBytes, kHeaderBytes};
        std::vector<uint8_t> full(kWorldSize * kHeaderBytes);
        const hm_ocr_status_t st =
            transport->allgather(slot, offsets, bytes, in.data(), full.data(), timeout_ms, err);
        if (st != HM_OCR_OK) {
            mark_broken(err);
            return st;
        }
        for (uint32_t r = 0; r < kWorldSize; ++r) {
            std::string derr;
            if (!decode_header(full.data() + r * kHeaderBytes, out[r], derr)) {
                err = "malformed header from rank " + std::to_string(r) + ": " + derr;
                mark_broken(err);
                return HM_OCR_ERR_INVALID;
            }
        }
        return HM_OCR_OK;
    }

    hm_ocr_status_t exchange_payload(const uint64_t rank_bytes[kWorldSize],
                                     const void *local_src, Clock::time_point deadline,
                                     std::vector<uint8_t> &full, uint64_t &total_out,
                                     std::string &err) {
        total_out = 0u;
        uint64_t offsets[kWorldSize]{};
        uint64_t sum = 0u;
        for (uint32_t r = 0; r < kWorldSize; ++r) {
            if (rank_bytes[r] > max_message) {
                err = "payload slice exceeds max_message_bytes";
                mark_broken(err);
                return HM_OCR_ERR_BUSY;
            }
            offsets[r] = sum;
            if (rank_bytes[r] > std::numeric_limits<uint64_t>::max() - sum) {
                err = "payload size overflow";
                mark_broken(err);
                return HM_OCR_ERR_INVALID;
            }
            sum += rank_bytes[r];
        }
        if (sum == 0u) {
            full.clear();
            return HM_OCR_OK;
        }
        if (sum > static_cast<uint64_t>(kWorldSize) * max_message ||
            sum > std::numeric_limits<size_t>::max()) {
            err = "aggregate payload exceeds bound";
            mark_broken(err);
            return HM_OCR_ERR_BUSY;
        }
        uint32_t timeout_ms = 0u;
        if (!deadline_remaining_ms(deadline, timeout_ms)) {
            err = "deadline expired before payload exchange";
            mark_broken(err);
            return HM_OCR_ERR_TIMEOUT;
        }
        const uint32_t slot = next_slot % transport->slots();
        ++next_slot;
        full.resize(static_cast<size_t>(sum));
        const hm_ocr_status_t st =
            transport->allgather(slot, offsets, rank_bytes, local_src, full.data(), timeout_ms,
                                 err);
        if (st != HM_OCR_OK) {
            mark_broken(err);
            return st;
        }
        total_out = sum;
        return HM_OCR_OK;
    }

    hm_ocr_status_t run_purge_round(uint64_t owner_id, uint64_t request_id,
                                    Clock::time_point deadline, int32_t abort_status,
                                    bool first_round, std::string &err) {
        FrameHeader cmd{};
        cmd.kind = static_cast<uint16_t>(MsgKind::Purge);
        cmd.sender_rank = local_rank;
        cmd.sender_identity = identity[local_rank];
        cmd.owner_id = owner_id;
        cmd.request_id = request_id;
        cmd.wave_id = 0u;
        cmd.total_waves = 0u;
        cmd.status = abort_status;
        std::array<FrameHeader, kWorldSize> hdrs{};
        hm_ocr_status_t st = exchange_headers(cmd, deadline, hdrs, err);
        if (st != HM_OCR_OK) return HM_OCR_ERR_PURGE;
        if (hdrs[0].kind != static_cast<uint16_t>(MsgKind::Purge) ||
            hdrs[0].sender_rank != coordinator_rank ||
            hdrs[0].sender_identity != identity[coordinator_rank] ||
            hdrs[0].owner_id != owner_id || hdrs[0].request_id != request_id ||
            hdrs[0].status != abort_status) {
            err = "invalid purge command header";
            mark_broken(err);
            return HM_OCR_ERR_PURGE;
        }
        for (uint32_t r = 1; r < kWorldSize; ++r) {
            const auto &h = hdrs[r];
            const bool common = h.kind == static_cast<uint16_t>(MsgKind::RankAck) &&
                                h.sender_rank == r && h.sender_identity == identity[r] &&
                                h.status == HM_OCR_OK;
            const bool owner_ok = first_round ? (h.owner_id == 0u && h.request_id == 0u)
                                              : (h.owner_id == owner_id &&
                                                 h.request_id == request_id);
            if (!common || !owner_ok) {
                err = "invalid purge rank acknowledgement header";
                mark_broken(err);
                return HM_OCR_ERR_PURGE;
            }
        }
        hm_ocr_status_t local_status = HM_OCR_OK;
        std::string purge_err;
        run_local_purge(handler.get(), owner_id, local_status, purge_err);
        FrameHeader ack{};
        ack.kind = static_cast<uint16_t>(MsgKind::RankPurgeAck);
        ack.sender_rank = local_rank;
        ack.sender_identity = identity[local_rank];
        ack.owner_id = owner_id;
        ack.request_id = request_id;
        ack.status = static_cast<int32_t>(local_status);
        std::array<FrameHeader, kWorldSize> acks{};
        st = exchange_headers(ack, deadline, acks, err);
        if (st != HM_OCR_OK) return HM_OCR_ERR_PURGE;
        for (uint32_t r = 0; r < kWorldSize; ++r) {
            const auto &h = acks[r];
            if (h.kind != static_cast<uint16_t>(MsgKind::RankPurgeAck) ||
                h.sender_rank != r || h.sender_identity != identity[r] ||
                h.owner_id != owner_id || h.request_id != request_id ||
                h.status != HM_OCR_OK) {
                err = "rank purge acknowledgement failed";
                mark_broken(err);
                return HM_OCR_ERR_PURGE;
            }
        }
        return HM_OCR_OK;
    }

    hm_ocr_status_t worker_purge_ack(uint64_t owner_id, uint64_t request_id,
                                     Clock::time_point deadline, int32_t fallback_status,
                                     hm_ocr_status_t local_final_status,
                                     const std::string &local_error, std::string &err) {
        hm_ocr_status_t local_purge = HM_OCR_OK;
        std::string purge_err;
        run_local_purge(handler.get(), owner_id, local_purge, purge_err);
        FrameHeader ack{};
        ack.kind = static_cast<uint16_t>(MsgKind::RankPurgeAck);
        ack.sender_rank = local_rank;
        ack.sender_identity = identity[local_rank];
        ack.owner_id = owner_id;
        ack.request_id = request_id;
        ack.status = static_cast<int32_t>(local_purge);
        std::array<FrameHeader, kWorldSize> acks{};
        hm_ocr_status_t st = exchange_headers(ack, deadline, acks, err);
        if (st != HM_OCR_OK) return HM_OCR_ERR_PURGE;
        for (uint32_t r = 0; r < kWorldSize; ++r) {
            const auto &h = acks[r];
            if (h.kind != static_cast<uint16_t>(MsgKind::RankPurgeAck) ||
                h.sender_rank != r || h.sender_identity != identity[r] ||
                h.owner_id != owner_id || h.request_id != request_id ||
                h.status != HM_OCR_OK) {
                err = "rank purge acknowledgement failed";
                mark_broken(err);
                return HM_OCR_ERR_PURGE;
            }
        }
        if (local_purge != HM_OCR_OK) {
            err = purge_err.empty() ? "local rank purge failed" : purge_err;
            mark_broken(err);
            return HM_OCR_ERR_PURGE;
        }
        if (local_final_status != HM_OCR_OK) {
            err = local_error.empty() ? "rank failed during request" : local_error;
            return local_final_status;
        }
        return static_cast<hm_ocr_status_t>(fallback_status);
    }

    hm_ocr_status_t coordinator_run(uint64_t owner_id, const hm_ocr_crop_input_t *crops,
                                    const hm_ocr_layout_region_t *regions_opt,
                                    const CropPlan &plan, const std::vector<CoordWave> &waves,
                                    uint64_t request_id, Clock::time_point deadline,
                                    hm_ocr_result_t **out_result, std::string &err) {
        const size_t n = plan.crops.size();
        std::vector<DistributedResultItem> results(n);
        std::vector<uint8_t> seen_canonical(n, 0u);
        std::vector<uint8_t> seen_reading(n, 0u);
        int32_t abort_status = HM_OCR_OK;
        std::string abort_err;
        size_t wave_index = 0u;
        const uint32_t total_waves = static_cast<uint32_t>(waves.size());
        bool request_underway = false;

        while (wave_index < waves.size()) {
            if (purge_requested.load(std::memory_order_acquire)) {
                abort_status = HM_OCR_ERR_CANCELLED;
                abort_err = "owner purge requested";
                break;
            }
            const auto &wave = waves[wave_index];
            std::vector<uint8_t> payload =
                encode_wave_payload(owner_id, request_id, wave.wave_id, total_waves,
                                    static_cast<uint32_t>(n), plan, crops, wave);
            if (payload.size() > max_message) {
                abort_status = HM_OCR_ERR_BUSY;
                abort_err = "wave payload exceeds max_message_bytes";
                break;
            }
            const uint64_t payload_digest = fnv1a64(payload.data(), payload.size());
            FrameHeader cmd{};
            cmd.kind = static_cast<uint16_t>(MsgKind::RequestWave);
            cmd.sender_rank = coordinator_rank;
            cmd.sender_identity = identity[coordinator_rank];
            cmd.owner_id = owner_id;
            cmd.request_id = request_id;
            cmd.wave_id = wave.wave_id;
            cmd.total_waves = total_waves;
            cmd.status = HM_OCR_OK;
            cmd.item_count = static_cast<uint32_t>(wave.records.size());
            cmd.payload_bytes = payload.size();
            cmd.payload_digest = payload_digest;
            std::array<FrameHeader, kWorldSize> hdrs{};
            hm_ocr_status_t st = exchange_headers(cmd, deadline, hdrs, err);
            if (st != HM_OCR_OK) return st;
            // Request command header validation is symmetric on all ranks.
            bool first = !request_underway;
            if (hdrs[0].kind != static_cast<uint16_t>(MsgKind::RequestWave) ||
                hdrs[0].sender_rank != coordinator_rank ||
                hdrs[0].sender_identity != identity[coordinator_rank] ||
                hdrs[0].owner_id != owner_id || hdrs[0].request_id != request_id ||
                hdrs[0].wave_id != wave.wave_id || hdrs[0].total_waves != total_waves ||
                hdrs[0].status != HM_OCR_OK ||
                hdrs[0].item_count != wave.records.size() ||
                hdrs[0].payload_bytes != payload.size() ||
                hdrs[0].payload_digest != payload_digest) {
                err = "invalid request command header";
                mark_broken(err);
                return HM_OCR_ERR_INVALID;
            }
            for (uint32_t r = 1; r < kWorldSize; ++r) {
                const auto &h = hdrs[r];
                const bool common = h.kind == static_cast<uint16_t>(MsgKind::RankAck) &&
                                    h.sender_rank == r && h.sender_identity == identity[r] &&
                                    h.status == HM_OCR_OK;
                const bool owner_ok = first ? (h.owner_id == 0u && h.request_id == 0u)
                                            : (h.owner_id == owner_id &&
                                               h.request_id == request_id);
                if (!common || !owner_ok) {
                    err = "rank not ready for request wave";
                    mark_broken(err);
                    return HM_OCR_ERR_INVALID;
                }
            }
            request_underway = true;
            uint64_t req_bytes[kWorldSize]{static_cast<uint64_t>(payload.size()), 0u, 0u};
            std::vector<uint8_t> received;
            uint64_t total = 0u;
            st = exchange_payload(req_bytes, payload.data(), deadline, received, total, err);
            if (st != HM_OCR_OK) return st;
            int32_t wave_status = HM_OCR_OK;
            std::string wave_err;
            if (received.size() != payload.size() ||
                fnv1a64(received.data(), received.size()) != payload_digest) {
                wave_status = HM_OCR_ERR_INVALID;
                wave_err = "request payload digest mismatch";
            }
            // Execute local rank 0 crops for this wave.
            const auto &assigned = wave.per_rank[0];
            std::vector<hm_ocr_crop_input_t> local_crops;
            local_crops.reserve(assigned.size());
            for (const auto &ref : assigned) {
                local_crops.push_back(crops[ref.canonical_index]);
            }
            std::vector<DistributedResultItem> local_items;
            if (wave_status == HM_OCR_OK && !local_crops.empty()) {
                uint32_t rem_ms = 0u;
                if (!deadline_remaining_ms(deadline, rem_ms)) {
                    wave_status = HM_OCR_ERR_TIMEOUT;
                    wave_err = "deadline expired before local recognize";
                } else {
                    try {
                        wave_status = handler->recognize(owner_id, local_crops.data(),
                                                         local_crops.size(), rem_ms,
                                                         local_items, wave_err);
                    } catch (...) {
                        wave_status = HM_OCR_ERR_MODEL;
                        wave_err = "local rank recognize threw";
                    }
                    if (wave_status == HM_OCR_OK &&
                        local_items.size() != local_crops.size()) {
                        wave_status = HM_OCR_ERR_MODEL;
                        wave_err = "local rank returned wrong item count";
                    }
                }
            }
            if (wave_status != HM_OCR_OK) {
                local_items.clear();
            }
            std::vector<uint8_t> local_payload;
            if (wave_status == HM_OCR_OK && !assigned.empty()) {
                std::vector<WaveCropRef> refs = assigned;
                local_payload = encode_result_payload(owner_id, request_id, wave.wave_id, 0u,
                                                      static_cast<uint32_t>(n), max_message,
                                                      refs, local_items, wave_err);
                if (local_payload.empty()) {
                    wave_status = HM_OCR_ERR_BUSY;
                    local_items.clear();
                }
            }
            FrameHeader rh{};
            rh.kind = static_cast<uint16_t>(MsgKind::Result);
            rh.sender_rank = 0u;
            rh.sender_identity = identity[0];
            rh.owner_id = owner_id;
            rh.request_id = request_id;
            rh.wave_id = wave.wave_id;
            rh.total_waves = total_waves;
            rh.status = wave_status;
            rh.item_count = wave_status == HM_OCR_OK
                                ? static_cast<uint32_t>(assigned.size())
                                : 0u;
            rh.payload_bytes = wave_status == HM_OCR_OK ? local_payload.size() : 0u;
            rh.payload_digest =
                rh.payload_bytes ? fnv1a64(local_payload.data(), local_payload.size()) : 0u;
            std::array<FrameHeader, kWorldSize> rhdrs{};
            st = exchange_headers(rh, deadline, rhdrs, err);
            if (st != HM_OCR_OK) return st;
            ExpectedWave exp{};
            for (uint32_t r = 0; r < kWorldSize; ++r) {
                exp.refs[r] = wave.per_rank[r];
                exp.counts[r] = static_cast<uint32_t>(wave.per_rank[r].size());
            }
            // Validate result header shape/identity; rank errors are handled by purge.
            bool structural = true;
            bool any_error = false;
            int32_t rank_error = HM_OCR_OK;
            for (uint32_t r = 0; r < kWorldSize; ++r) {
                const auto &h = rhdrs[r];
                if (h.kind != static_cast<uint16_t>(MsgKind::Result) ||
                    h.sender_rank != r || h.sender_identity != identity[r] ||
                    h.owner_id != owner_id || h.request_id != request_id ||
                    h.wave_id != wave.wave_id || h.total_waves != total_waves ||
                    !valid_status(h.status) || h.payload_bytes > max_message ||
                    h.item_count > kCropPlanMaxRegions) {
                    structural = false;
                    err = "invalid result header identity or fields";
                    break;
                }
                if (h.status != HM_OCR_OK) {
                    any_error = true;
                    if (rank_error == HM_OCR_OK) rank_error = h.status;
                    if (h.item_count != 0u || h.payload_bytes != 0u ||
                        h.payload_digest != 0u) {
                        structural = false;
                        err = "failed rank returned result payload";
                        break;
                    }
                    continue;
                }
                if (h.item_count != exp.counts[r]) {
                    structural = false;
                    err = "result header item count mismatch";
                    break;
                }
                if ((h.item_count == 0u) != (h.payload_bytes == 0u)) {
                    structural = false;
                    err = "inconsistent result header item/payload sizes";
                    break;
                }
            }
            if (!structural) {
                mark_broken(err);
                return HM_OCR_ERR_INVALID;
            }
            if (any_error) {
                abort_status = rank_error;
                abort_err = wave_err.empty() ? "rank reported failure" : wave_err;
                break;
            }
            bool any_payload = false;
            for (uint32_t r = 0; r < kWorldSize; ++r) {
                if (rhdrs[r].payload_bytes != 0u) any_payload = true;
            }
            if (any_payload) {
                uint64_t rb[kWorldSize]{};
                for (uint32_t r = 0; r < kWorldSize; ++r) rb[r] = rhdrs[r].payload_bytes;
                std::vector<uint8_t> all_payload;
                uint64_t all_total = 0u;
                const void *src = local_payload.empty() ? nullptr : local_payload.data();
                st = exchange_payload(rb, src, deadline, all_payload, all_total, err);
                if (st != HM_OCR_OK) return st;
                uint64_t offset = 0u;
                for (uint32_t r = 0; r < kWorldSize; ++r) {
                    const uint64_t len = rb[r];
                    if (len == 0u) continue;
                    const uint8_t *slice = all_payload.data() + offset;
                    if (fnv1a64(slice, static_cast<size_t>(len)) != rhdrs[r].payload_digest) {
                        abort_status = HM_OCR_ERR_INVALID;
                        abort_err = "result payload digest mismatch";
                        break;
                    }
                    std::vector<uint8_t> slice_vec(slice, slice + len);
                    std::vector<DistributedResultItem> parsed;
                    hm_ocr_status_t pst =
                        decode_result_payload(slice_vec, r, owner_id, request_id,
                                              wave.wave_id, static_cast<uint32_t>(n),
                                              exp.counts[r], max_message, exp.refs[r],
                                              parsed, err);
                    if (pst != HM_OCR_OK) {
                        abort_status = pst;
                        abort_err = err;
                        break;
                    }
                    for (size_t i = 0; i < parsed.size(); ++i) {
                        const auto &ref = exp.refs[r][i];
                        if (seen_canonical[ref.canonical_index] != 0u ||
                            seen_reading[ref.reading_order] != 0u) {
                            abort_status = HM_OCR_ERR_INVALID;
                            abort_err = "duplicate crop result across waves";
                            break;
                        }
                        seen_canonical[ref.canonical_index] = 1u;
                        seen_reading[ref.reading_order] = 1u;
                        results[ref.reading_order] = std::move(parsed[i]);
                    }
                    if (abort_status != HM_OCR_OK) break;
                    offset += len;
                }
                if (abort_status != HM_OCR_OK) break;
            } else if (!wave.records.empty()) {
                abort_status = HM_OCR_ERR_INVALID;
                abort_err = "wave produced no result payload";
                break;
            }
            ++wave_index;
        }

        if (abort_status == HM_OCR_OK) {
            if (purge_requested.load(std::memory_order_acquire)) {
                abort_status = HM_OCR_ERR_CANCELLED;
                abort_err = "owner purge requested";
            } else {
                for (size_t i = 0; i < n; ++i) {
                    if (seen_canonical[i] == 0u || seen_reading[i] == 0u) {
                        abort_status = HM_OCR_ERR_INVALID;
                        abort_err = "incomplete result set";
                        break;
                    }
                }
            }
        }
        if (abort_status != HM_OCR_OK) {
            std::string purge_err;
            hm_ocr_status_t pst = run_purge_round(
                owner_id, request_id, deadline, abort_status, !request_underway, purge_err);
            if (pst != HM_OCR_OK) {
                err = purge_err.empty() ? "distributed purge failed" : purge_err;
                return HM_OCR_ERR_PURGE;
            }
            err = abort_err.empty() ? "distributed request failed" : abort_err;
            return static_cast<hm_ocr_status_t>(abort_status);
        }
        if (purge_requested.load(std::memory_order_acquire)) {
            std::string purge_err;
            if (run_purge_round(owner_id, request_id, deadline, HM_OCR_ERR_CANCELLED,
                                false, purge_err) != HM_OCR_OK) {
                err = purge_err.empty() ? "distributed purge failed" : purge_err;
                return HM_OCR_ERR_PURGE;
            }
            err = "owner purge requested";
            return HM_OCR_ERR_CANCELLED;
        }
        // Done command round: all ranks must acknowledge completion.
        FrameHeader done{};
        done.kind = static_cast<uint16_t>(MsgKind::Done);
        done.sender_rank = coordinator_rank;
        done.sender_identity = identity[coordinator_rank];
        done.owner_id = owner_id;
        done.request_id = request_id;
        done.wave_id = total_waves;
        done.total_waves = total_waves;
        done.status = HM_OCR_OK;
        done.item_count = static_cast<uint32_t>(n);
        std::array<FrameHeader, kWorldSize> dhdrs{};
        hm_ocr_status_t st = exchange_headers(done, deadline, dhdrs, err);
        if (st != HM_OCR_OK) return st;
        if (dhdrs[0].kind != static_cast<uint16_t>(MsgKind::Done) ||
            dhdrs[0].sender_rank != coordinator_rank ||
            dhdrs[0].sender_identity != identity[coordinator_rank] ||
            dhdrs[0].owner_id != owner_id || dhdrs[0].request_id != request_id ||
            dhdrs[0].status != HM_OCR_OK ||
            dhdrs[0].item_count != static_cast<uint32_t>(n)) {
            err = "invalid done header";
            mark_broken(err);
            return HM_OCR_ERR_INVALID;
        }
        for (uint32_t r = 1; r < kWorldSize; ++r) {
            const auto &h = dhdrs[r];
            if (h.kind != static_cast<uint16_t>(MsgKind::RankAck) || h.sender_rank != r ||
                h.sender_identity != identity[r] || h.owner_id != owner_id ||
                h.request_id != request_id || h.status != HM_OCR_OK) {
                err = "rank did not complete request";
                mark_broken(err);
                return HM_OCR_ERR_INVALID;
            }
        }
        if (regions_opt) {
            for (size_t i = 0; i < n; ++i) {
                const uint32_t reading = plan.crops[i].reading_order;
                results[reading].has_region = true;
                results[reading].region = regions_opt[i];
                results[reading].region.rectified_rgb = nullptr;
            }
        }
        hm_ocr_status_t bst = build_distributed_result(results, out_result, err);
        if (bst != HM_OCR_OK) return bst;
        return HM_OCR_OK;
    }
};

CropDistributor::CropDistributor(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
CropDistributor::~CropDistributor() = default;

hm_ocr_status_t CropDistributor::create(DistributorConfig config,
                                        std::unique_ptr<CropDistributor> &out,
                                        std::string &err) {
    out.reset();
    if (!config.transport || !config.handler) {
        err = "distributed transport and rank handler are required";
        return HM_OCR_ERR_INVALID;
    }
    if (config.local_rank >= kWorldSize || config.coordinator_rank != 0u) {
        err = "invalid rank or coordinator rank";
        return HM_OCR_ERR_INVALID;
    }
    if (config.transport_kind != HM_OCR_CROP_TRANSPORT_KIND_ROCE_V2 ||
        config.transport->kind() != HM_OCR_CROP_TRANSPORT_KIND_ROCE_V2) {
        err = "only project CPU RoCE v2 transport is accepted; TCP/local fallback forbidden";
        return HM_OCR_ERR_UNSUPPORTED;
    }
    if (config.transport->world_size() != kWorldSize ||
        config.transport->slots() == 0u || config.transport->slots() > 64u) {
        err = "transport must provide 3 ranks and 1..64 slots";
        return HM_OCR_ERR_INVALID;
    }
    if (config.max_in_flight_crops == 0u ||
        config.max_in_flight_crops > kCropPlanMaxRegions) {
        err = "max_in_flight_crops out of bounds";
        return HM_OCR_ERR_INVALID;
    }
    if (config.max_message_bytes < kHeaderBytes ||
        config.max_message_bytes > 80ull * 1024ull * 1024ull) {
        err = "max_message_bytes out of bounds";
        return HM_OCR_ERR_INVALID;
    }
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        if (config.expected_identity[r] == 0u) {
            err = "rank identities must be non-zero";
            return HM_OCR_ERR_INVALID;
        }
        for (uint32_t j = 0; j < r; ++j) {
            if (config.expected_identity[j] == config.expected_identity[r]) {
                err = "rank identities must be distinct";
                return HM_OCR_ERR_INVALID;
            }
        }
    }
    if (config.ranks.size() != kWorldSize) {
        err = "three CPU rank descriptors are required";
        return HM_OCR_ERR_INVALID;
    }
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        const auto &d = config.ranks[r];
        if (d.rank_id != r || !d.available || !d.explicitly_admitted ||
            d.max_concurrent_crops == 0u || d.max_kv_and_scratch_bytes == 0u ||
            d.available_mem_bytes <= d.reserved_static_bytes ||
            d.available_mem_bytes - d.reserved_static_bytes <= config.policy.min_headroom_bytes) {
            err = "invalid CPU rank descriptor";
            return HM_OCR_ERR_INVALID;
        }
    }
    if (config.policy.coordinator_rank_id != 0u || !config.policy.allow_remote_ranks ||
        !config.policy.fail_on_unavailable_rank || config.policy.max_batch_crops == 0u ||
        config.policy.min_headroom_bytes == 0u) {
        err = "invalid distributed planning policy";
        return HM_OCR_ERR_INVALID;
    }
    const CropModelShape shape = config.shape;
    if (shape.patch_size == 0u || shape.spatial_merge_size == 0u || shape.vis_layers == 0u ||
        shape.vis_hidden == 0u || shape.vis_intermediate == 0u || shape.llm_layers == 0u ||
        shape.llm_hidden == 0u || shape.llm_intermediate == 0u || shape.llm_heads == 0u ||
        shape.llm_kv_heads == 0u || shape.llm_head_dim == 0u || shape.vocab_size == 0u ||
        shape.max_context_tokens == 0u || shape.min_pixels == 0u ||
        shape.max_pixels < shape.min_pixels || shape.default_max_new_tokens == 0u) {
        err = "invalid crop model shape";
        return HM_OCR_ERR_INVALID;
    }
    auto impl = std::make_unique<Impl>();
    impl->cfg = std::move(config);
    impl->transport = impl->cfg.transport;
    impl->handler = impl->cfg.handler;
    impl->local_rank = impl->cfg.local_rank;
    impl->coordinator_rank = impl->cfg.coordinator_rank;
    impl->max_in_flight = impl->cfg.max_in_flight_crops;
    impl->max_message = impl->cfg.max_message_bytes;
    impl->identity = impl->cfg.expected_identity;
    out = std::unique_ptr<CropDistributor>(new CropDistributor(std::move(impl)));
    return HM_OCR_OK;
}

hm_ocr_status_t CropDistributor::recognize(uint64_t owner_id, const hm_ocr_crop_input_t *crops,
                                           const hm_ocr_layout_region_t *regions_opt,
                                           size_t n_crops, uint32_t timeout_ms,
                                           hm_ocr_result_t **out_result, std::string &err) {
    auto &im = *impl_;
    if (out_result) *out_result = nullptr;
    if (!out_result || !crops || n_crops == 0u || owner_id == 0u || timeout_ms == 0u) {
        err = "invalid distributed recognize arguments";
        return HM_OCR_ERR_INVALID;
    }
    if (im.local_rank != im.coordinator_rank) {
        err = "only the coordinator rank may call recognize";
        return HM_OCR_ERR_INVALID;
    }
    if (im.check_broken(err)) {
        return HM_OCR_ERR_MODEL;
    }
    if (n_crops > im.max_in_flight || n_crops > kCropPlanMaxRegions) {
        err = "crop count exceeds bounded in-flight capacity";
        return HM_OCR_ERR_BUSY;
    }
    for (size_t i = 0; i < n_crops; ++i) {
        hm_ocr_status_t vst = validate_crop_input_local(crops[i], err);
        if (vst != HM_OCR_OK) return vst;
    }
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    {
        std::lock_guard<std::mutex> lk(im.mu);
        if (im.active) {
            err = "distributed request already in flight";
            return HM_OCR_ERR_BUSY;
        }
        im.active = true;
        im.active_owner = owner_id;
        im.purge_requested.store(false, std::memory_order_release);
    }
    struct ActiveGuard {
        Impl &im;
        ~ActiveGuard() {
            std::lock_guard<std::mutex> lk(im.mu);
            im.active = false;
            im.active_owner = 0u;
            im.cv.notify_all();
        }
    } active_guard{im};
    const uint64_t request_id = [&] {
        std::lock_guard<std::mutex> lk(im.mu);
        return im.next_request_id++;
    }();
    {
        uint32_t rem_ms = 0u;
        if (!deadline_remaining_ms(deadline, rem_ms)) {
            err = "deadline expired before transport health";
            return HM_OCR_ERR_TIMEOUT;
        }
        hm_ocr_status_t hst = im.transport->health(rem_ms, err);
        if (hst != HM_OCR_OK) return hst;
    }

    CropModelShape shape = im.cfg.shape;
    std::vector<CropSpec> specs;
    hm_ocr_status_t st = build_crop_specs_from_inputs(crops, n_crops, regions_opt, shape,
                                                      specs, err);
    if (st != HM_OCR_OK) return st;
    CropPlan plan{};
    st = build_crop_plan(owner_id, specs, im.cfg.ranks, im.cfg.policy, shape, nullptr, plan, err);
    if (st != HM_OCR_OK) return st;
    if (plan.owner_id != owner_id || plan.crops.size() != n_crops ||
        plan.ranks.size() != kWorldSize) {
        err = "crop plan identity or rank coverage mismatch";
        return HM_OCR_ERR_MODEL;
    }
    size_t max_batches = 0u;
    for (const auto &ra : plan.ranks) {
        if (ra.rank_id >= kWorldSize) {
            err = "crop plan rank id out of range";
            return HM_OCR_ERR_MODEL;
        }
        max_batches = std::max(max_batches, ra.batches.size());
    }
    if (max_batches == 0u || max_batches > std::numeric_limits<uint32_t>::max()) {
        err = "crop plan has invalid batch count";
        return HM_OCR_ERR_MODEL;
    }
    const uint32_t total_waves = static_cast<uint32_t>(max_batches);
    std::vector<CoordWave> waves(total_waves);
    std::vector<uint8_t> assigned(n_crops, 0u);
    for (uint32_t w = 0; w < total_waves; ++w) {
        auto &cw = waves[w];
        cw.wave_id = w;
        for (const auto &ra : plan.ranks) {
            if (w >= ra.batches.size()) continue;
            for (uint32_t idx : ra.batches[w].canonical_indices) {
                if (idx >= n_crops || assigned[idx] != 0u) {
                    err = "crop plan duplicate or out-of-range index";
                    return HM_OCR_ERR_MODEL;
                }
                assigned[idx] = 1u;
                const auto &pc = plan.crops[idx];
                if (pc.canonical_index != idx || pc.rank_id != ra.rank_id) {
                    err = "crop plan metadata mismatch";
                    return HM_OCR_ERR_MODEL;
                }
                WaveCropRef ref{ra.rank_id, idx, pc.reading_order};
                cw.records.push_back(ref);
                cw.per_rank[ra.rank_id].push_back(ref);
            }
        }
        if (cw.records.empty() || cw.records.size() > im.max_in_flight) {
            err = "crop wave exceeds bounded capacity";
            return HM_OCR_ERR_BUSY;
        }
        uint64_t bytes = kWaveHeaderBytes +
                         static_cast<uint64_t>(cw.records.size()) * kWaveRecordBytes;
        for (const auto &ref : cw.records) {
            const uint64_t data_len = static_cast<uint64_t>(crops[ref.canonical_index].data_len);
            if (bytes > im.max_message || data_len > im.max_message - bytes) {
                err = "crop data exceeds max_message_bytes";
                return HM_OCR_ERR_BUSY;
            }
            bytes += data_len;
        }
        if (bytes > im.max_message) {
            err = "wave payload exceeds max_message_bytes";
            return HM_OCR_ERR_BUSY;
        }
    }
    for (size_t i = 0; i < n_crops; ++i) {
        if (assigned[i] == 0u) {
            err = "crop plan did not cover every input crop";
            return HM_OCR_ERR_MODEL;
        }
    }
    if (im.purge_requested.load(std::memory_order_acquire)) {
        std::string purge_err;
        if (im.run_purge_round(owner_id, request_id, deadline, HM_OCR_ERR_CANCELLED, true,
                               purge_err) != HM_OCR_OK) {
            err = purge_err.empty() ? "distributed purge failed" : purge_err;
            return HM_OCR_ERR_PURGE;
        }
        err = "owner purge requested";
        return HM_OCR_ERR_CANCELLED;
    }
    return im.coordinator_run(owner_id, crops, regions_opt, plan, waves, request_id, deadline,
                              out_result, err);
}

hm_ocr_status_t CropDistributor::serve(uint32_t timeout_ms, std::string &err) {
    auto &im = *impl_;
    if (im.local_rank == im.coordinator_rank) {
        err = "coordinator rank must call recognize, not serve";
        return HM_OCR_ERR_UNSUPPORTED;
    }
    if (timeout_ms == 0u) {
        err = "serve timeout must be positive";
        return HM_OCR_ERR_INVALID;
    }
    if (im.check_broken(err)) {
        return HM_OCR_ERR_MODEL;
    }
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    uint32_t rem = 0u;
    if (!deadline_remaining_ms(deadline, rem)) {
        err = "serve deadline expired";
        return HM_OCR_ERR_TIMEOUT;
    }
    std::string herr;
    hm_ocr_status_t health_status = im.transport->health(rem, herr);
    // First header round: coordinator sends RequestWave/Purge; workers send RankAck.
    FrameHeader ack{};
    ack.kind = static_cast<uint16_t>(MsgKind::RankAck);
    ack.sender_rank = im.local_rank;
    ack.sender_identity = im.identity[im.local_rank];
    ack.status = static_cast<int32_t>(health_status);
    std::array<FrameHeader, kWorldSize> hdrs{};
    hm_ocr_status_t st = im.exchange_headers(ack, deadline, hdrs, err);
    if (st != HM_OCR_OK) return st;
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        if (hdrs[r].sender_rank != r || hdrs[r].sender_identity != im.identity[r]) {
            err = "rank identity mismatch in first header";
            im.mark_broken(err);
            return HM_OCR_ERR_INVALID;
        }
    }
    for (uint32_t r = 1; r < kWorldSize; ++r) {
        if (hdrs[r].kind != static_cast<uint16_t>(MsgKind::RankAck) ||
            hdrs[r].status != HM_OCR_OK || hdrs[r].owner_id != 0u ||
            hdrs[r].request_id != 0u) {
            err = "worker rank not ready";
            im.mark_broken(err);
            return HM_OCR_ERR_INVALID;
        }
    }
    const auto &cmd0 = hdrs[0];
    if (cmd0.sender_rank != im.coordinator_rank ||
        cmd0.sender_identity != im.identity[im.coordinator_rank]) {
        err = "coordinator identity mismatch";
        im.mark_broken(err);
        return HM_OCR_ERR_INVALID;
    }
    if (cmd0.kind == static_cast<uint16_t>(MsgKind::Purge)) {
        if (cmd0.owner_id == 0u || cmd0.request_id == 0u) {
            err = "invalid purge owner";
            im.mark_broken(err);
            return HM_OCR_ERR_INVALID;
        }
        return im.worker_purge_ack(cmd0.owner_id, cmd0.request_id, deadline, cmd0.status,
                                   HM_OCR_OK, "", err);
    }
    if (cmd0.kind != static_cast<uint16_t>(MsgKind::RequestWave)) {
        err = "unexpected first command header";
        im.mark_broken(err);
        return HM_OCR_ERR_INVALID;
    }
    if (health_status != HM_OCR_OK) {
        err = herr.empty() ? "rank transport health failed" : herr;
        im.mark_broken(err);
        return health_status;
    }
    const uint64_t owner_id = cmd0.owner_id;
    const uint64_t request_id = cmd0.request_id;
    const uint32_t total_waves = cmd0.total_waves;
    if (owner_id == 0u || request_id == 0u || total_waves == 0u ||
        cmd0.wave_id != 0u || cmd0.status != HM_OCR_OK || cmd0.item_count == 0u ||
        cmd0.payload_bytes == 0u || cmd0.payload_bytes > im.max_message) {
        err = "invalid request command header";
        im.mark_broken(err);
        return HM_OCR_ERR_INVALID;
    }
    uint32_t wave_total_crops = 0u;
    std::vector<uint8_t> seen_canonical;
    std::vector<uint8_t> seen_reading;
    uint32_t wave_id = 0u;
    std::string local_error;
    hm_ocr_status_t local_final_status = HM_OCR_OK;

    while (true) {
        // Current command header is in hdrs[0]; payload for a RequestWave follows.
        if (hdrs[0].kind == static_cast<uint16_t>(MsgKind::RequestWave)) {
            const auto &cmd = hdrs[0];
            if (cmd.owner_id != owner_id || cmd.request_id != request_id ||
                cmd.wave_id != wave_id || cmd.total_waves != total_waves ||
                cmd.item_count == 0u || cmd.payload_bytes == 0u ||
                cmd.payload_bytes > im.max_message || cmd.status != HM_OCR_OK) {
                err = "invalid request wave header";
                im.mark_broken(err);
                return HM_OCR_ERR_INVALID;
            }
            const bool first_wave = (wave_id == 0u);
            for (uint32_t r = 1; r < kWorldSize; ++r) {
                const auto &h = hdrs[r];
                const bool owner_ok = first_wave ? (h.owner_id == 0u && h.request_id == 0u)
                                                 : (h.owner_id == owner_id &&
                                                    h.request_id == request_id);
                if (h.kind != static_cast<uint16_t>(MsgKind::RankAck) ||
                    h.sender_rank != r || h.sender_identity != im.identity[r] ||
                    h.status != HM_OCR_OK || !owner_ok) {
                    err = "worker rank head invalid";
                    im.mark_broken(err);
                    return HM_OCR_ERR_INVALID;
                }
            }
            uint64_t rb[kWorldSize]{cmd.payload_bytes, 0u, 0u};
            std::vector<uint8_t> received;
            uint64_t total = 0u;
            st = im.exchange_payload(rb, nullptr, deadline, received, total, err);
            if (st != HM_OCR_OK) return st;
            int32_t wave_status = HM_OCR_OK;
            std::vector<DecodedCrop> decoded;
            if (received.size() != cmd.payload_bytes ||
                fnv1a64(received.data(), received.size()) != cmd.payload_digest) {
                wave_status = HM_OCR_ERR_INVALID;
                err = "request payload digest mismatch";
            } else {
                if (wave_id == 0u) wave_total_crops = 0u;
                // total_crops is stored in the payload header; probe via decode needs it.
                // Decode header prefix first to recover total_crops.
                Get probe(received.data(), received.size());
                (void)probe.u32();
                (void)probe.u16();
                (void)probe.u16();
                (void)probe.u64();
                (void)probe.u64();
                (void)probe.u32();
                (void)probe.u32();
                wave_total_crops = probe.u32();
                if (wave_total_crops == 0u || wave_total_crops > kCropPlanMaxRegions) {
                    wave_status = HM_OCR_ERR_INVALID;
                    err = "invalid total crop count";
                } else if (seen_canonical.empty()) {
                    seen_canonical.assign(wave_total_crops, 0u);
                    seen_reading.assign(wave_total_crops, 0u);
                } else if (seen_canonical.size() != wave_total_crops) {
                    wave_status = HM_OCR_ERR_INVALID;
                    err = "inconsistent total crop count across waves";
                }
                if (wave_status == HM_OCR_OK) {
                    wave_status = decode_wave_payload(received, owner_id, request_id, wave_id,
                                                      total_waves, wave_total_crops,
                                                      im.max_in_flight, im.max_message,
                                                      decoded, err);
                }
            }
            std::vector<hm_ocr_crop_input_t> local_crops;
            std::vector<WaveCropRef> local_refs;
            ExpectedWave expected{};
            bool expected_known = false;
            if (wave_status == HM_OCR_OK) {
                std::array<uint32_t, kWorldSize> counts{};
                for (const auto &d : decoded) {
                    counts[d.ref.target_rank]++;
                    if (d.ref.target_rank == im.local_rank) {
                        if (seen_canonical[d.ref.canonical_index] != 0u ||
                            seen_reading[d.ref.reading_order] != 0u) {
                            wave_status = HM_OCR_ERR_INVALID;
                            err = "duplicate crop assignment in request";
                            break;
                        }
                        seen_canonical[d.ref.canonical_index] = 1u;
                        seen_reading[d.ref.reading_order] = 1u;
                        local_crops.push_back(d.crop);
                        local_refs.push_back(d.ref);
                    }
                }
                for (uint32_t r = 0; r < kWorldSize; ++r) expected.counts[r] = counts[r];
                expected_known = (wave_status == HM_OCR_OK);
            }
            std::vector<DistributedResultItem> local_items;
            if (wave_status == HM_OCR_OK && !local_crops.empty()) {
                uint32_t rem_ms = 0u;
                if (!deadline_remaining_ms(deadline, rem_ms)) {
                    wave_status = HM_OCR_ERR_TIMEOUT;
                    err = "deadline expired before local recognize";
                } else {
                    try {
                        wave_status = im.handler->recognize(owner_id, local_crops.data(),
                                                            local_crops.size(), rem_ms,
                                                            local_items, err);
                    } catch (...) {
                        wave_status = HM_OCR_ERR_MODEL;
                        err = "rank recognize threw";
                    }
                    if (wave_status == HM_OCR_OK &&
                        local_items.size() != local_crops.size()) {
                        wave_status = HM_OCR_ERR_MODEL;
                        err = "rank returned wrong item count";
                    }
                }
            }
            if (wave_status != HM_OCR_OK) {
                local_items.clear();
                local_final_status = static_cast<hm_ocr_status_t>(wave_status);
                local_error = err;
            }
            std::vector<uint8_t> local_payload;
            if (wave_status == HM_OCR_OK && !local_crops.empty()) {
                local_payload = encode_result_payload(owner_id, request_id, wave_id,
                                                      im.local_rank, wave_total_crops,
                                                      im.max_message, local_refs, local_items, err);
                if (local_payload.empty()) {
                    wave_status = HM_OCR_ERR_BUSY;
                    local_items.clear();
                    local_final_status = HM_OCR_ERR_BUSY;
                    local_error = err;
                }
            }
            FrameHeader rh{};
            rh.kind = static_cast<uint16_t>(MsgKind::Result);
            rh.sender_rank = im.local_rank;
            rh.sender_identity = im.identity[im.local_rank];
            rh.owner_id = owner_id;
            rh.request_id = request_id;
            rh.wave_id = wave_id;
            rh.total_waves = total_waves;
            rh.status = wave_status;
            rh.item_count = wave_status == HM_OCR_OK ? local_crops.size() : 0u;
            rh.payload_bytes = wave_status == HM_OCR_OK ? local_payload.size() : 0u;
            rh.payload_digest =
                rh.payload_bytes ? fnv1a64(local_payload.data(), local_payload.size()) : 0u;
            std::array<FrameHeader, kWorldSize> rhdrs{};
            st = im.exchange_headers(rh, deadline, rhdrs, err);
            if (st != HM_OCR_OK) return st;
            bool structural = true;
            bool any_error = false;
            for (uint32_t r = 0; r < kWorldSize; ++r) {
                const auto &h = rhdrs[r];
                if (h.kind != static_cast<uint16_t>(MsgKind::Result) ||
                    h.sender_rank != r || h.sender_identity != im.identity[r] ||
                    h.owner_id != owner_id || h.request_id != request_id ||
                    h.wave_id != wave_id || h.total_waves != total_waves ||
                    !valid_status(h.status) || h.payload_bytes > im.max_message ||
                    h.item_count > kCropPlanMaxRegions) {
                    structural = false;
                    err = "invalid result header";
                    break;
                }
                if (h.status != HM_OCR_OK) {
                    any_error = true;
                    if (h.item_count != 0u || h.payload_bytes != 0u ||
                        h.payload_digest != 0u) {
                        structural = false;
                        err = "failed rank returned payload";
                        break;
                    }
                } else {
                    const bool count_ok = !expected_known || h.item_count == expected.counts[r];
                    if (!count_ok ||
                        ((h.item_count == 0u) != (h.payload_bytes == 0u))) {
                        structural = false;
                        err = "result header count/payload mismatch";
                        break;
                    }
                }
            }
            if (!structural) {
                im.mark_broken(err);
                return HM_OCR_ERR_INVALID;
            }
            if (!any_error && wave_status != HM_OCR_OK) {
                any_error = true;
            }
            if (!any_error) {
                bool any_payload = false;
                for (uint32_t r = 0; r < kWorldSize; ++r) {
                    if (rhdrs[r].payload_bytes != 0u) any_payload = true;
                }
                if (any_payload) {
                    uint64_t rbytes[kWorldSize]{};
                    for (uint32_t r = 0; r < kWorldSize; ++r) rbytes[r] = rhdrs[r].payload_bytes;
                    std::vector<uint8_t> recv;
                    uint64_t got = 0u;
                    const void *src = local_payload.empty() ? nullptr : local_payload.data();
                    // Only the coordinator consumes result payloads; workers still
                    // participate in the collective and ignore their copy.
                    if (im.local_rank == 0u) {
                        (void)0;
                    }
                    st = im.exchange_payload(rbytes, src, deadline, recv, got, err);
                    if (st != HM_OCR_OK) return st;
                    (void)recv;
                }
            }
            ++wave_id;
            // Next header round: coordinator sends next RequestWave/Done/Purge.
            FrameHeader next_ack{};
            next_ack.kind = static_cast<uint16_t>(MsgKind::RankAck);
            next_ack.sender_rank = im.local_rank;
            next_ack.sender_identity = im.identity[im.local_rank];
            next_ack.owner_id = owner_id;
            next_ack.request_id = request_id;
            next_ack.wave_id = wave_id;
            next_ack.total_waves = total_waves;
            next_ack.status = HM_OCR_OK;
            st = im.exchange_headers(next_ack, deadline, hdrs, err);
            if (st != HM_OCR_OK) return st;
            // Validate common fields and loop on coordinator command kind.
            for (uint32_t r = 0; r < kWorldSize; ++r) {
                if (hdrs[r].sender_rank != r || hdrs[r].sender_identity != im.identity[r]) {
                    err = "rank identity mismatch in header round";
                    im.mark_broken(err);
                    return HM_OCR_ERR_INVALID;
                }
            }
            if (hdrs[0].kind == static_cast<uint16_t>(MsgKind::Done)) {
                if (hdrs[0].sender_rank != im.coordinator_rank ||
                    hdrs[0].owner_id != owner_id || hdrs[0].request_id != request_id ||
                    hdrs[0].status != HM_OCR_OK || hdrs[0].item_count != wave_total_crops) {
                    err = "invalid done header";
                    im.mark_broken(err);
                    return HM_OCR_ERR_INVALID;
                }
                for (uint32_t r = 1; r < kWorldSize; ++r) {
                    const auto &h = hdrs[r];
                    if (h.kind != static_cast<uint16_t>(MsgKind::RankAck) ||
                        h.status != HM_OCR_OK || h.owner_id != owner_id ||
                        h.request_id != request_id) {
                        err = "rank completion ack invalid";
                        im.mark_broken(err);
                        return HM_OCR_ERR_INVALID;
                    }
                }
                if (local_final_status != HM_OCR_OK) {
                    err = local_error.empty() ? "rank failed during request" : local_error;
                    return local_final_status;
                }
                return HM_OCR_OK;
            }
            if (hdrs[0].kind == static_cast<uint16_t>(MsgKind::Purge)) {
                if (hdrs[0].sender_rank != im.coordinator_rank ||
                    hdrs[0].owner_id != owner_id || hdrs[0].request_id != request_id ||
                    !valid_status(hdrs[0].status)) {
                    err = "invalid purge header";
                    im.mark_broken(err);
                    return HM_OCR_ERR_INVALID;
                }
                for (uint32_t r = 1; r < kWorldSize; ++r) {
                    const auto &h = hdrs[r];
                    if (h.kind != static_cast<uint16_t>(MsgKind::RankAck) ||
                        h.sender_rank != r || h.sender_identity != im.identity[r] ||
                        h.status != HM_OCR_OK || h.owner_id != owner_id ||
                        h.request_id != request_id) {
                        err = "invalid purge ack header";
                        im.mark_broken(err);
                        return HM_OCR_ERR_INVALID;
                    }
                }
                return im.worker_purge_ack(owner_id, request_id, deadline, hdrs[0].status,
                                           local_final_status, local_error, err);
            }
            if (hdrs[0].kind != static_cast<uint16_t>(MsgKind::RequestWave)) {
                err = "unexpected coordinator command";
                im.mark_broken(err);
                return HM_OCR_ERR_INVALID;
            }
            // Loop continues with hdrs[0] as the next wave command.
            continue;
        }
        err = "unexpected worker state";
        im.mark_broken(err);
        return HM_OCR_ERR_INVALID;
    }
}

hm_ocr_status_t CropDistributor::purge_owner(uint64_t owner_id, uint32_t timeout_ms,
                                             std::string &err) {
    auto &im = *impl_;
    if (owner_id == 0u || timeout_ms == 0u) {
        err = "invalid purge arguments";
        return HM_OCR_ERR_INVALID;
    }
    if (im.local_rank != im.coordinator_rank) {
        // Worker ranks intentionally still purge local tenant RAM even if the
        // fabric distributor latched broken, so local cleanup is never blocked.
        hm_ocr_status_t localStorage = HM_OCR_OK;
        run_local_purge(im.handler.get(), owner_id, localStorage, err);
        return localStorage;
    }
    if (im.check_broken(err)) {
        return HM_OCR_ERR_MODEL;
    }
    {
        std::lock_guard<std::mutex> lk(im.mu);
        if (im.active) {
            if (im.active_owner != owner_id) {
                err = "another owner request is active";
                return HM_OCR_ERR_BUSY;
            }
            im.purge_requested.store(true, std::memory_order_release);
            return HM_OCR_OK;
        }
        im.active = true;
        im.active_owner = owner_id;
    }
    struct Guard {
        Impl &im;
        ~Guard() {
            std::lock_guard<std::mutex> lk(im.mu);
            im.active = false;
            im.active_owner = 0u;
            im.cv.notify_all();
        }
    } guard{im};
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    uint64_t request_id = 0u;
    {
        std::lock_guard<std::mutex> lk(im.mu);
        request_id = im.next_request_id++;
    }
    return im.run_purge_round(owner_id, request_id, deadline, HM_OCR_OK, true, err);
}

} // namespace hm::ocr::distributed

// ---------------------------------------------------------------------------
// Native C ABI
// ---------------------------------------------------------------------------
struct hm_ocr_distributed {
    std::unique_ptr<hm::ocr::distributed::CropDistributor> impl;
};

namespace {

bool valid_transport_vtable(const hm_ocr_crop_transport_vtable_t *v) {
    return v && v->abi_version == HM_OCR_DISTRIBUTED_ABI_VERSION &&
           v->struct_size == sizeof(hm_ocr_crop_transport_vtable_t) &&
           v->kind == HM_OCR_CROP_TRANSPORT_KIND_ROCE_V2 &&
           v->world_size == HM_OCR_DISTRIBUTED_WORLD_SIZE && v->slots >= 1u &&
           v->slots <= 64u && v->health != nullptr && v->allgather != nullptr;
}

bool valid_handler(const hm_ocr_rank_handler_vtable_t *h) {
    return h && h->abi_version == HM_OCR_DISTRIBUTED_ABI_VERSION &&
           h->struct_size == sizeof(hm_ocr_rank_handler_vtable_t) &&
           h->recognize != nullptr && h->purge_owner != nullptr;
}

hm::ocr::CropModelShape convert_shape(const hm_ocr_distributed_shape_t &s) {
    hm::ocr::CropModelShape out{};
    out.patch_size = s.patch_size;
    out.spatial_merge_size = s.spatial_merge_size;
    out.vis_layers = s.vis_layers;
    out.vis_hidden = s.vis_hidden;
    out.vis_intermediate = s.vis_intermediate;
    out.llm_layers = s.llm_layers;
    out.llm_hidden = s.llm_hidden;
    out.llm_intermediate = s.llm_intermediate;
    out.llm_heads = s.llm_heads;
    out.llm_kv_heads = s.llm_kv_heads;
    out.llm_head_dim = s.llm_head_dim;
    out.vocab_size = s.vocab_size;
    out.max_context_tokens = s.max_context_tokens;
    out.min_pixels = s.min_pixels;
    out.max_pixels = s.max_pixels;
    out.default_max_new_tokens = s.default_max_new_tokens;
    return out;
}

void set_err(char *err, size_t err_len, const std::string &msg) {
    if (!err || err_len == 0u) return;
    const size_t n = msg.size() < err_len - 1u ? msg.size() : err_len - 1u;
    if (n) std::memcpy(err, msg.data(), n);
    err[n] = '\0';
}

} // namespace

extern "C" {

HM_OCR_API hm_ocr_status_t hm_ocr_distributed_open(
    const hm_ocr_distributed_config_t *config, hm_ocr_distributed_t **out,
    char *err, size_t err_len) {
    set_err(err, err_len, "");
    if (out) *out = nullptr;
    if (!config || !out) {
        set_err(err, err_len, "config or out is null");
        return HM_OCR_ERR_INVALID;
    }
    if (config->abi_version != HM_OCR_DISTRIBUTED_ABI_VERSION ||
        config->struct_size != sizeof(hm_ocr_distributed_config_t)) {
        set_err(err, err_len, "distributed config ABI mismatch");
        return HM_OCR_ERR_INVALID;
    }
    if (!valid_transport_vtable(config->transport)) {
        set_err(err, err_len, "invalid RoCE transport vtable");
        return HM_OCR_ERR_UNSUPPORTED;
    }
    if (config->handler && !valid_handler(config->handler)) {
        set_err(err, err_len, "invalid rank handler vtable");
        return HM_OCR_ERR_INVALID;
    }
    if (!config->handler && !config->local_engine) {
        set_err(err, err_len, "local engine or rank handler required");
        return HM_OCR_ERR_INVALID;
    }
    if (config->local_rank >= HM_OCR_DISTRIBUTED_WORLD_SIZE ||
        config->coordinator_rank != 0u ||
        config->transport_kind != HM_OCR_CROP_TRANSPORT_KIND_ROCE_V2) {
        set_err(err, err_len, "invalid rank/coordinator/transport kind");
        return HM_OCR_ERR_UNSUPPORTED;
    }
    if (config->policy.min_headroom_bytes == 0u) {
        set_err(err, err_len, "min_headroom_bytes must be positive");
        return HM_OCR_ERR_INVALID;
    }
    try {
        hm::ocr::distributed::DistributorConfig dc;
        dc.local_rank = config->local_rank;
        dc.coordinator_rank = config->coordinator_rank;
        dc.transport_kind = config->transport_kind;
        dc.max_in_flight_crops = config->max_in_flight_crops;
        dc.max_message_bytes = config->max_message_bytes;
        for (uint32_t i = 0; i < HM_OCR_DISTRIBUTED_WORLD_SIZE; ++i) {
            dc.expected_identity[i] = config->expected_identity[i];
        }
        dc.transport = std::make_shared<hm::ocr::distributed::CApiTransport>(*config->transport);
        if (config->handler) {
            dc.handler = std::make_shared<hm::ocr::distributed::HandlerVTable>(*config->handler);
        } else {
            dc.handler = std::make_shared<hm::ocr::distributed::EngineHandler>(
                config->local_engine);
        }
        dc.shape = convert_shape(config->shape);
        dc.ranks.resize(HM_OCR_DISTRIBUTED_WORLD_SIZE);
        for (uint32_t r = 0; r < HM_OCR_DISTRIBUTED_WORLD_SIZE; ++r) {
            const auto &src = config->ranks[r];
            auto &dst = dc.ranks[r];
            dst.rank_id = src.rank_id;
            dst.available = true;
            dst.explicitly_admitted = true;
            dst.max_concurrent_crops = src.max_concurrent_crops;
            dst.available_mem_bytes = src.available_mem_bytes;
            dst.reserved_static_bytes = src.reserved_static_bytes;
            dst.max_kv_and_scratch_bytes = src.max_kv_and_scratch_bytes;
        }
        dc.policy.coordinator_rank_id = config->policy.coordinator_rank;
        dc.policy.allow_remote_ranks = config->policy.allow_remote_ranks != 0u;
        dc.policy.fail_on_unavailable_rank = config->policy.fail_on_unavailable_rank != 0u;
        dc.policy.max_batch_crops = config->policy.max_batch_crops;
        dc.policy.min_headroom_bytes = config->policy.min_headroom_bytes;
        std::unique_ptr<hm::ocr::distributed::CropDistributor> dist;
        std::string derr;
        hm_ocr_status_t st =
            hm::ocr::distributed::CropDistributor::create(std::move(dc), dist, derr);
        if (st != HM_OCR_OK) {
            set_err(err, err_len, derr);
            return st;
        }
        auto *h = new hm_ocr_distributed();
        h->impl = std::move(dist);
        *out = h;
        return HM_OCR_OK;
    } catch (const std::bad_alloc &) {
        set_err(err, err_len, "out of memory");
        return HM_OCR_ERR_OOM;
    } catch (const std::exception &e) {
        set_err(err, err_len, e.what());
        return HM_OCR_ERR_MODEL;
    }
}

HM_OCR_API void hm_ocr_distributed_close(hm_ocr_distributed_t *distributor) {
    delete distributor;
}

HM_OCR_API hm_ocr_status_t hm_ocr_distributed_recognize(
    hm_ocr_distributed_t *distributor, uint64_t owner_id,
    const hm_ocr_crop_input_t *crops, const hm_ocr_layout_region_t *regions_opt,
    size_t n_crops, uint32_t timeout_ms, hm_ocr_result_t **out_result,
    char *err, size_t err_len) {
    set_err(err, err_len, "");
    if (out_result) *out_result = nullptr;
    if (!distributor || !distributor->impl) {
        set_err(err, err_len, "distributor is null");
        return HM_OCR_ERR_INVALID;
    }
    try {
        std::string derr;
        const hm_ocr_status_t st = distributor->impl->recognize(
            owner_id, crops, regions_opt, n_crops, timeout_ms, out_result, derr);
        if (st != HM_OCR_OK) {
            set_err(err, err_len, derr);
            if (out_result) *out_result = nullptr;
        }
        return st;
    } catch (const std::bad_alloc &) {
        set_err(err, err_len, "out of memory");
        return HM_OCR_ERR_OOM;
    } catch (const std::exception &e) {
        set_err(err, err_len, e.what());
        return HM_OCR_ERR_MODEL;
    }
}

HM_OCR_API hm_ocr_status_t hm_ocr_distributed_serve(
    hm_ocr_distributed_t *rank, uint32_t timeout_ms, char *err, size_t err_len) {
    set_err(err, err_len, "");
    if (!rank || !rank->impl) {
        set_err(err, err_len, "distributor rank is null");
        return HM_OCR_ERR_INVALID;
    }
    try {
        std::string derr;
        const hm_ocr_status_t st = rank->impl->serve(timeout_ms, derr);
        if (st != HM_OCR_OK) set_err(err, err_len, derr);
        return st;
    } catch (const std::bad_alloc &) {
        set_err(err, err_len, "out of memory");
        return HM_OCR_ERR_OOM;
    } catch (const std::exception &e) {
        set_err(err, err_len, e.what());
        return HM_OCR_ERR_MODEL;
    }
}

HM_OCR_API hm_ocr_status_t hm_ocr_distributed_purge_owner(
    hm_ocr_distributed_t *distributor, uint64_t owner_id, uint32_t timeout_ms,
    char *err, size_t err_len) {
    set_err(err, err_len, "");
    if (!distributor || !distributor->impl) {
        set_err(err, err_len, "distributor is null");
        return HM_OCR_ERR_INVALID;
    }
    try {
        std::string derr;
        const hm_ocr_status_t st =
            distributor->impl->purge_owner(owner_id, timeout_ms, derr);
        if (st != HM_OCR_OK) set_err(err, err_len, derr);
        return st;
    } catch (const std::bad_alloc &) {
        set_err(err, err_len, "out of memory");
        return HM_OCR_ERR_OOM;
    } catch (const std::exception &e) {
        set_err(err, err_len, e.what());
        return HM_OCR_ERR_MODEL;
    }
}

} // extern "C"
