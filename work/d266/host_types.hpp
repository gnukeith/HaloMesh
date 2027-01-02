#ifndef D266_HOST_TYPES_HPP
#define D266_HOST_TYPES_HPP

// Host shims for D266 source-extracted CPU lifecycle tests. All history/prefix
// structs and functions come verbatim from out/{base,patched}/*.inc; only
// HIP memcpy, SHA256, page reclaim, and the slot/plan record are shims.

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "halomesh_engine.h"
#include "decision_capture.hpp"
#include "spec_telemetry.hpp"

namespace hmrt {

constexpr int kWindow = 128;
constexpr uint32_t HM_CONTEXT_MAX = 409600;
constexpr int kHidden = 5120;
constexpr int kKVDim = 512;
constexpr int kIndexTopK = 512;
constexpr size_t kDflyWindowBytes = size_t(3) * kWindow * kKVDim * sizeof(uint16_t);
constexpr int SHA256_DIGEST_LENGTH = 32;
constexpr uint32_t kPrefixSlots = 128;
constexpr unsigned kPrefixTargets = 8;
constexpr uint32_t kNoPrefix = kPrefixSlots;
constexpr int kPageTableStride = 4096;
constexpr uint32_t kMaxSeqSlots = HM_STEP_MAX_SLOTS;
constexpr uint32_t kSpecSnapWinBytes = 40u * kWindow * 1024u;
constexpr uint32_t kSpecSnapCompBytes = 3u * 4u * 512u * 4u;
constexpr size_t kPrefixDraftOffset = kSpecSnapWinBytes + kSpecSnapCompBytes;
constexpr size_t kPrefixMtpBytes = size_t(3) * kWindow * 512u * 2u;
constexpr size_t kPrefixDflyWindow = kPrefixDraftOffset + 16u;
constexpr size_t kPrefixDflyBytes = 128u;
inline size_t prefix_bytes(bool dfly) {
    return kPrefixDraftOffset + (dfly ? kPrefixDflyBytes : kPrefixMtpBytes);
}

using PrefixDigest = std::array<uint8_t, 32>;
using PrefixPins = std::array<uint64_t, 2>;
using PrefixCuts = std::array<uint32_t, kPrefixTargets - 1>;

template <class T>
inline void scrub_host_vec(std::vector<T> &v, bool preserve_size = true) {
    const size_t saved = v.size(), cap = v.capacity();
    if (cap) {
        v.resize(cap);
        explicit_bzero(v.data(), cap * sizeof(T));
        v.resize(preserve_size ? saved : 0);
    }
}

struct SeqState;
struct PrefixRequest {
    uint64_t scope = 0;
    uint32_t target = 0, id = kNoPrefix;
    PrefixCuts cuts{};
    bool valid() const;
};
namespace ops {
constexpr int kSpecSnapWinBytesHost = int(kSpecSnapWinBytes);
} // namespace ops

#include "types.inc"

using hipError_t = int;
using hipStream_t = void *;
constexpr hipError_t hipSuccess = 0;
constexpr int hipMemcpyHostToDevice = 1;
constexpr int hipMemcpyDeviceToDevice = 3;
inline hipError_t hipMemcpyAsync(void *, const void *, size_t, int, hipStream_t) {
    return hipSuccess;
}
// Deterministic stand-in for OpenSSL SHA256 over 32B digest || 128 tokens.
inline unsigned char *SHA256(const unsigned char *d, size_t n, unsigned char *md) {
    uint64_t a = 0x243f6a8885a308d3ULL, b = 0x13198a2e03707344ULL;
    for (size_t i = 0; i < n; ++i) {
        a = dec_cap::mix64(a ^ uint64_t(d[i]) ^ (i * 0x9e3779b97f4a7c15ULL));
        b = dec_cap::mix64(b + a + i);
    }
    for (int i = 0; i < 4; ++i) {
        std::memcpy(md + i * 8, i & 1 ? &b : &a, 8);
        a = dec_cap::mix64(a ^ uint64_t(i)); b = dec_cap::mix64(b + a);
    }
    return md;
}

struct SlotMeta {
    uint32_t seq_id = 0;
    uint32_t pos = 0;
    uint32_t token_count = 0;
    uint8_t kind = 0;
    uint8_t flags = 0;
    PrefixRequest prefix;
    uint32_t prefix_start = 0;
};

struct StepPlan {
    uint64_t step_id = 0;
    PrefixPins prefix_pins{};
    bool pinned(unsigned id) const { return prefix_pins[id / 64] & (uint64_t(1) << (id % 64)); }
    void pin(unsigned id) { prefix_pins[id / 64] |= uint64_t(1) << (id % 64); }
    void clear() { prefix_pins = {}; }
};

struct ModelWeights {
    bool has_ext_draft() const { return false; }
};

struct SeqState {
    uint32_t seq_id = 0;
    int slot = -1;
    uint64_t alloc_gen = 0;
    bool active = false;
    uint32_t processed = 0;
    uint32_t emitted = 0;
    PrefixKey prefix;
    uint32_t prefix_start = 0;
    uint32_t prefix_end = 0;
    PrefixCuts cuts{};
    uint32_t prefix_view_until = 0;
    bool prefix_view_active = false;
#ifndef D266_BASE
#include "view_methods.inc"
#else
    void open_prefix_view(uint32_t, uint32_t, uint32_t) {}
    void consume_prefix_view() {}
#endif
    bool target(uint32_t pos) const {
        return pos == prefix_end || std::find(cuts.begin(), cuts.end(), pos) != cuts.end();
    }
    std::vector<uint32_t> pages;
    int64_t eng_hist[3] = {-1, -1, -1};
    uint16_t *dfly_prev_x_norm = nullptr;
    int32_t *dfly_prev_topk = nullptr;
    uint32_t dfly_prev_pos = 0;
    bool dfly_prev_valid = false;
    TokenHistory history;
};

struct Engine {
    spec_telem::SpecTelemetry spec_telemetry;
    StepPlan plan;
    ModelWeights w;
    std::array<PrefixCheckpoint, kPrefixSlots> prefixes{};
    uint64_t prefix_clock = 0;
    std::vector<uint32_t> kv_page_refcount;
    uint8_t *prefix_storage = nullptr;
    size_t prefix_storage_bytes = 0;
    uint32_t suffix_limit = 128;
    void *stream = nullptr;
    uint32_t *page_table_dev = nullptr;
    uint8_t *window_ring = nullptr;
    float *comp_state = nullptr;
    uint8_t *mtp_ring = nullptr;
    uint16_t *dfly_window = nullptr;
    uint16_t *dfly_prev_x_norm = nullptr;
    int32_t *dfly_prev_topk = nullptr;
    uint8_t *prefix_data(uint32_t id) {
        return prefix_storage + size_t(id) * prefix_bytes(w.has_ext_draft());
    }
    const uint8_t *prefix_data(uint32_t id) const {
        return prefix_storage + size_t(id) * prefix_bytes(w.has_ext_draft());
    }
};

// Host reclaim shim: first unpinned empty slot; otherwise discard oldest
// unpinned page-bearing checkpoint (matching reclaim's rw contract).
inline uint32_t reclaim(Engine &e, bool for_write) {
    uint32_t oldest = kNoPrefix;
    for (uint32_t id = 0; id < kPrefixSlots; ++id) {
        if (e.plan.pinned(id)) continue;
        const auto &cp = e.prefixes[id];
        if (cp.pages.empty()) {
            if (for_write) return id;
            continue;
        }
        if (oldest == kNoPrefix || cp.used < e.prefixes[oldest].used) oldest = id;
    }
    if (oldest != kNoPrefix) {
        e.prefixes[oldest] = PrefixCheckpoint{};
        return oldest;
    }
    return kNoPrefix;
}

#include "funcs.inc"

} // namespace hmrt

#endif
