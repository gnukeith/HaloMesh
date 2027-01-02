#ifndef D241_HOST_TYPES_HPP
#define D241_HOST_TYPES_HPP

// Host-side shims for the f19 CPU source-extracted harness.
// All decision/emission/history code is extracted verbatim from the pinned
// f19 candidate into out/extracted_*.inc; only GPU kernels, RDMA transport,
// tokenizer text and step-profile scopes are host boundaries here.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <span>
#include <string>
#include <strings.h>
#include <type_traits>
#include <vector>

#include "halomesh_engine.h"
#include "halomesh_kernels.h"
#include "halomesh_transport.h"
#include "decision_capture.hpp"
#include "spec_telemetry.hpp"

namespace hmrt {

// Constants mirror runtime_internal.hpp; values are asserted by
// extract_sources.py against the pinned source.
constexpr int kHidden = 5120;
constexpr int kVocab = 129280;
constexpr uint32_t kPickError = kVocab;
constexpr int kLayers = 40;
constexpr int kKVDim = 512;
constexpr int kWindow = 128;
constexpr int kIndexTopK = 512;
constexpr int kMtpStages = 3;
constexpr uint32_t kBosId = 0, kEosId = 1, kPadId = 2;
constexpr uint32_t kMaxRows = HM_STEP_PREFILL_RING_TOKENS;
constexpr uint32_t kSpecBatchRows = 576;
constexpr uint32_t kSpecCompMaxRows = 576;
constexpr uint32_t kSpecMaxDrafts = 512;
constexpr uint32_t kSpecMaxRows = 513;
constexpr uint32_t kSpecSlots = HM_STEP_MAX_SLOTS;
constexpr uint32_t kMaxDraftBlock = 8;
constexpr uint32_t kPrefixSlots = 128;
constexpr unsigned kPrefixTargets = 8;
constexpr uint32_t kNoPrefix = kPrefixSlots;
constexpr uint32_t HM_CONTEXT_MAX = 409600;
constexpr uint32_t kMaxSeqSlots = HM_STEP_MAX_SLOTS;
constexpr int kPageTableStride = HM_CONTEXT_MAX / HM_PAGE_TOKENS;
constexpr int SHA256_DIGEST_LENGTH = 32;
constexpr int kWindowBytes = HM_WINDOW_BYTES;
constexpr uint32_t kPickBytes = sizeof(float) + sizeof(uint16_t);
constexpr uint32_t kInlinePicks = HM_RDMA_INLINE_MAX_BYTES / kPickBytes;
constexpr size_t kSpecSnapWinBytes = size_t(kLayers) * kWindow * kWindowBytes;
constexpr size_t kSpecSnapCompBytes = size_t(3) * 4 * kKVDim * 4;
constexpr size_t kPrefixDraftOffset = kSpecSnapWinBytes + kSpecSnapCompBytes;
constexpr size_t kPrefixMtpBytes = size_t(kMtpStages) * kWindow * kKVDim * 2;
constexpr size_t kDflyWindowBytes = size_t(3) * kWindow * kKVDim * sizeof(uint16_t);
constexpr size_t kPrefixDflyWindow =
    kPrefixDraftOffset + size_t(kHidden) * 2 + size_t(3) * kIndexTopK * 4;
constexpr size_t kPrefixDflyBytes =
    kPrefixDflyWindow - kPrefixDraftOffset + kDflyWindowBytes;
inline size_t prefix_bytes(bool dfly) {
    return kPrefixDraftOffset + (dfly ? kPrefixDflyBytes : kPrefixMtpBytes);
}

enum class SpecVerifyMode { Greedy, OneHot, Lossless, Missing };
using PrefixDigest = std::array<uint8_t, 32>;
using PrefixPins = std::array<uint64_t, 2>;
using PrefixCuts = std::array<uint32_t, kPrefixTargets - 1>;

template <class T>
inline void scrub_host_vec(std::vector<T> &v, bool preserve_size = true) {
    static_assert(std::is_trivially_copyable_v<T> && std::is_default_constructible_v<T>);
    const size_t saved = v.size();
    const size_t cap = v.capacity();
    if (cap > 0) {
        v.resize(cap);
        explicit_bzero(v.data(), cap * sizeof(T));
        v.resize(preserve_size ? saved : 0);
    }
}

struct Engine;
struct SeqState;

#include "out/extracted_types.inc"

enum class DType : uint8_t { BF16 = 0, F32 = 1, F8 = 2, I8 = 3, E8M0 = 4, I64 = 5, OTHER = 6 };

struct TensorRef {
    const uint8_t *ptr = nullptr;
    uint64_t bytes = 0;
    DType dtype = DType::OTHER;
    int axis = 0;
    uint32_t rows = 0, cols = 0;
    uint32_t glob_rows = 0, glob_cols = 0;
    uint32_t row_off = 0, col_off = 0;
    bool replicated = false;
    bool scale = false;
    bool is_zip3 = false;
};

struct ModelWeights {
    TensorRef head;
    uint32_t head_rows = 0, head_off = 0;
    bool dfly = false, dspine2 = false;
    bool has_ext_draft() const { return dfly || dspine2; }
};

using hipError_t = int;
using hipStream_t = void *;
constexpr hipError_t hipSuccess = 0;
constexpr int hipMemcpyHostToDevice = 1;
constexpr int hipMemcpyDeviceToHost = 2;
constexpr int hipMemcpyDeviceToDevice = 3;
inline hipError_t hipMemcpyAsync(void *, const void *, size_t, int, hipStream_t) {
    return hipSuccess;
}

struct Engine {
    hm_engine_config_t cfg{};
    spec_telem::SpecTelemetry spec_telemetry;
    StepPlan plan;
    ModelWeights w;
    Fabric fabric;
    std::vector<dec_cap::PickTrace> dec_picks;
    std::vector<uint32_t> emitted_buf;
    bool omit_text = true;
    bool tier1_fusions = false;
    bool adaptive = false;
    uint32_t suffix_limit = 128;
    void *stream = nullptr;
    uint32_t *arg_host_buf = nullptr;
    uint32_t *tmp_u32 = nullptr;
    uint16_t *x_norm = nullptr;
    uint16_t *tmp_bf16 = nullptr;
    uint32_t *group_start_dev = nullptr;
    uint32_t *hc_counters = nullptr;
    float *index_logits = nullptr;
    uint32_t *page_table_dev = nullptr;
    uint8_t *window_ring = nullptr;
    float *comp_state = nullptr;
    uint8_t *mtp_ring = nullptr;
    uint16_t *dfly_window = nullptr;
    uint8_t *prefix_storage = nullptr;
    size_t prefix_storage_bytes = 0;
    std::array<PrefixCheckpoint, kPrefixSlots> prefixes{};
    std::vector<uint32_t> kv_page_refcount;
    uint64_t prefix_clock = 0;
    std::vector<SeqState *> slot_seq;
    uint8_t *prefix_data(uint32_t id) {
        return prefix_storage + size_t(id) * prefix_bytes(w.has_ext_draft());
    }
    const uint8_t *prefix_data(uint32_t id) const {
        return prefix_storage + size_t(id) * prefix_bytes(w.has_ext_draft());
    }
};

struct SeqState {
    uint32_t seq_id = 0;
    int slot = -1;
    uint64_t alloc_gen = 0;
    bool active = false;
    uint32_t processed = 0;
    uint32_t emitted = 0;
    SampleParams sp;
    bool has_sample = false;
    std::vector<uint32_t> pages;
    int64_t eng_hist[3] = {-1, -1, -1};
    TokenHistory history;
    PrefixKey prefix;
    uint32_t prefix_start = 0;
    uint32_t prefix_end = 0;
    PrefixCuts cuts{};
    uint32_t prefix_view_until = 0;
    bool prefix_view_active = false;
    void open_prefix_view(uint32_t pos, uint32_t count, uint32_t target) {
        prefix.scope.open = &prefix_view_active;
        prefix_view_active = true;
        prefix_view_until = std::max(target, pos + (count ? count : 1u));
        prefix.scope.reopen();
        history.view_owner = this;
    }
    void consume_prefix_view() {
        prefix_view_active = false;
        if (prefix.scope.open) *prefix.scope.open = false;
        prefix.digest.fill(0);
        prefix_start = prefix_end = 0;
        cuts = {};
        prefix_view_until = 0;
        history.view_owner = nullptr;
    }
    uint32_t external_source = 0;
    bool finished = false;
    uint32_t pending_draft_count = 0;
    std::vector<double> pending_q_probs;
    bool pending_q_deterministic = false;
    uint16_t *dfly_prev_x_norm = nullptr;
    int32_t *dfly_prev_topk = nullptr;
    uint32_t dfly_prev_pos = 0;
    bool dfly_prev_valid = false;
    void observe(unsigned rows, unsigned emitted_) {
        (void)rows;
        (void)emitted_;
    }
};

void split32_extents(int dim, int out[3]);

namespace step_profile {
enum class Stage { LmHead, Sampling, Draft, Rollback, Verify, Collectives, Engram };
struct StageScope {
    StageScope(void *, Stage, void *) {}
};
} // namespace step_profile
inline void *step_prof(Engine &) { return nullptr; }

struct PickFixItem {
    uint32_t tok = 0;
    float score = 0.0f;
};
struct PickFixture {
    PickFixItem item[3][kMaxRows]{};
};
inline PickFixture &pick_fixture() {
    static PickFixture f;
    return f;
}

inline int rank_from_col_off(uint32_t col_off) {
    int sizes[3];
    split32_extents(kVocab, sizes);
    if (col_off == 0u) return 0;
    if (col_off == uint32_t(sizes[0])) return 1;
    return 2;
}

namespace ops {
inline void logits_local_argmax(const float *logits, uint32_t rows, uint32_t n_local,
                                uint32_t col_off, uint32_t *tokens, float *vals,
                                const uint32_t *ids = nullptr) {
    (void)n_local;
    (void)ids;
    const int rank = rank_from_col_off(col_off);
    for (uint32_t i = 0; i < rows; ++i) {
        const uint32_t row = uint32_t(logits[i]);
        const auto &it = pick_fixture().item[rank][row];
        tokens[i] = it.tok;
        vals[i] = it.score;
    }
}
inline hm_engine_status_t head_gemv_local_argmax(
    const TensorRef &w, const uint16_t *x, uint32_t rows, uint32_t col_off,
    uint32_t *tokens, float *vals, uint32_t *scratch, const float *main_logits = nullptr,
    const uint32_t *indices = nullptr) {
    (void)w;
    (void)scratch;
    (void)main_logits;
    (void)indices;
    const int rank = rank_from_col_off(col_off);
    for (uint32_t j = 0; j < rows; ++j) {
        const uint32_t row = x[size_t(j) * kHidden];
        const auto &it = pick_fixture().item[rank][row];
        tokens[j] = it.tok;
        vals[j] = it.score;
    }
    return HM_ENGINE_OK;
}
inline void gather_rows_bf16(const uint16_t *src, uint32_t src_cols, const uint32_t *rows,
                             uint32_t count, uint16_t *dst) {
    for (uint32_t i = 0; i < count; ++i)
        std::memcpy(dst + size_t(i) * src_cols, src + size_t(rows[i]) * src_cols,
                    size_t(src_cols) * sizeof(uint16_t));
}
inline void store_u32(uint32_t *dst, uint32_t value) { *dst = value; }
} // namespace ops

inline hm_engine_status_t readback_args(Engine &e, uint32_t rows) {
    for (uint32_t i = 0; i < rows; ++i) e.arg_host_buf[i] = e.tmp_u32[i];
    for (uint32_t i = 0; i < rows; ++i) e.arg_host_buf[rows + i] = e.tmp_u32[rows + i];
    return HM_ENGINE_OK;
}

inline hm_engine_status_t check_device_error(Engine &) { return HM_ENGINE_OK; }

inline void tokenizer_text(Engine &, SeqState &, uint32_t, std::string *out) {
    out->clear();
}

// Deterministic 32B SHA256 stand-in (D266 host boundary; digest equality only).
inline unsigned char *SHA256(const unsigned char *d, size_t n, unsigned char *md) {
    uint64_t a = 0x243f6a8885a308d3ULL, b = 0x13198a2e03707344ULL;
    for (size_t i = 0; i < n; ++i) {
        a = dec_cap::mix64(a ^ uint64_t(d[i]) ^ (i * 0x9e3779b97f4a7c15ULL));
        b = dec_cap::mix64(b + a + i);
    }
    for (int i = 0; i < 4; ++i) {
        std::memcpy(md + i * 8, i & 1 ? &b : &a, 8);
        a = dec_cap::mix64(a ^ uint64_t(i));
        b = dec_cap::mix64(b + a);
    }
    return md;
}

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

enum class HostExchangeMode { Preloaded, Threaded, Error };

struct HostBus {
    HostExchangeMode mode = HostExchangeMode::Preloaded;
    uint8_t peer_pkt[3][HM_RDMA_INLINE_MAX_BYTES]{};
    bool peer_valid[3] = {false, false, false};
    std::mutex mu;
    std::condition_variable cv;
    int arrived = 0;
    uint8_t local[3][HM_RDMA_INLINE_MAX_BYTES]{};
    uint32_t length[3]{};
};
inline HostBus &host_bus() {
    static HostBus b;
    return b;
}

inline hm_engine_status_t exchange_inline(Engine &e, hm_rdma_inline_exchange_t &ex,
                                          uint64_t timeout_ns) {
    (void)timeout_ns;
    HostBus &b = host_bus();
    const unsigned me = e.cfg.rank;
    if (me >= HM_RDMA_WORLD_SIZE) return HM_ENGINE_E_PROTOCOL;
    if (b.mode == HostExchangeMode::Error) return HM_ENGINE_E_RDMA;
    if (b.mode == HostExchangeMode::Threaded) {
        std::unique_lock<std::mutex> lk(b.mu);
        std::memcpy(b.local[me], ex.local, sizeof(ex.local));
        b.length[me] = ex.length;
        ++b.arrived;
        if (b.arrived < 3) {
            b.cv.wait(lk, [&] { return b.arrived >= 3; });
        } else {
            b.cv.notify_all();
        }
        for (unsigned pr = 0; pr < 3; ++pr) {
            if (pr == me) continue;
            const int link = e.fabric.peer_link[pr];
            if (link < 0 || link >= int(HM_RDMA_LINKS)) return HM_ENGINE_E_PROTOCOL;
            std::memcpy(ex.peer[link], b.local[pr], HM_RDMA_INLINE_MAX_BYTES);
        }
        return HM_ENGINE_OK;
    }
    for (unsigned pr = 0; pr < 3; ++pr) {
        if (pr == me) continue;
        const int link = e.fabric.peer_link[pr];
        if (link < 0 || link >= int(HM_RDMA_LINKS)) return HM_ENGINE_E_PROTOCOL;
        if (b.peer_valid[pr])
            std::memcpy(ex.peer[link], b.peer_pkt[pr], HM_RDMA_INLINE_MAX_BYTES);
        else
            std::memset(ex.peer[link], 0, HM_RDMA_INLINE_MAX_BYTES);
    }
    return HM_ENGINE_OK;
}

struct StreamObservation {
    Engine &e;
    TokenSink &sink;
    spec_telem::StreamCensus census;
    uint32_t slot = 0;
    uint64_t alloc_gen = 0;
    bool prefill = false;
    bool armed = false;
    bool done = false;
    StreamObservation(Engine &eng, TokenSink &s) : e(eng), sink(s) {}
    StreamObservation(const StreamObservation &) = delete;
    StreamObservation &operator=(const StreamObservation &) = delete;
    ~StreamObservation() { publish(); }
    void arm(uint32_t sl, uint64_t gen, bool is_prefill) {
        census = spec_telem::StreamCensus{};
        slot = sl;
        alloc_gen = gen;
        prefill = is_prefill;
        armed = true;
        done = false;
        sink.stream = &census;
    }
    void complete() {
        done = true;
        armed = false;
        sink.stream = nullptr;
    }
    void publish() {
        if (!armed || done) return;
        done = true;
        armed = false;
        sink.stream = nullptr;
        if (prefill) e.spec_telemetry.note_prefill_stream(slot, census);
        else e.spec_telemetry.note_stream_observed(slot, alloc_gen, census);
    }
};

} // namespace hmrt

#endif
