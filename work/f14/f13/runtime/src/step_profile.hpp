#pragma once

// Opt-in per-step host/GPU stage profiler (HALOMESH_STEP_PROFILE=0|1).
// Header-only so the collector, fake-clock/event tests, and runtime share one
// implementation. Disabled scopes compile to a pointer check and touch no
// clock, event, allocation, or log.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

namespace hmrt::step_profile {

using ClockFn = uint64_t (*)(void *) noexcept;

struct EventOps {
    void *ctx = nullptr;
    bool (*create)(void *ctx, void **event) noexcept = nullptr;
    void (*destroy)(void *ctx, void *event) noexcept = nullptr;
    bool (*record)(void *ctx, void *event, void *stream) noexcept = nullptr;
    bool (*sync)(void *ctx, void *event) noexcept = nullptr;
    bool (*elapsed_ms)(void *ctx, void *start, void *end, float *out_ms) noexcept = nullptr;
};

enum class Phase : uint8_t { Decode = 0, Prefill = 1, Mixed = 2, Count = 3 };

enum class Stage : uint8_t {
    Draft = 0,
    Engram,
    Index,
    AttnMla,
    MoeRoute,
    MoeRouted,
    MoeShared, // reserved; shared launch timing is folded into MoeRouted
    Norm,
    Collectives,
    DeviceWait,
    LmHead,
    Sampling,
    Rollback,
    TargetGraph,
    Count
};

inline constexpr uint64_t kEmitInterval = 128;
// Fixed capacities stay deliberately bounded. Supported schedules can exceed
// them; any frame/stack/event exhaustion marks the whole step incomplete and
// rejects it instead of resizing or publishing partial averages.
inline constexpr uint32_t kMaxGpuEvents = 8192;
inline constexpr uint32_t kMaxFrames = 4096;
inline constexpr uint32_t kMaxStackDepth = 16;
inline constexpr uint32_t kNoFrame = UINT32_MAX;

// Exact small shapes used by the step census, then powers of two.
inline constexpr uint32_t kMBuckets[] = {0,   1,   4,   8,    9,    16,   24,   32,   40,
                                         64,  128, 256, 512,  1024, 2048, 4096, 8192, 16384};
inline constexpr uint32_t kSBuckets[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256};
inline constexpr size_t kMBucketCount = std::size(kMBuckets);
inline constexpr size_t kSBucketCount = std::size(kSBuckets);
inline constexpr size_t kBucketCount = size_t(Phase::Count) * kMBucketCount * kSBucketCount;
inline constexpr size_t kStageCount = size_t(Stage::Count);

inline const char *phase_name(Phase p) noexcept {
    switch (p) {
    case Phase::Decode: return "decode";
    case Phase::Prefill: return "prefill";
    case Phase::Mixed: return "mixed";
    case Phase::Count: break;
    }
    return "invalid";
}

inline constexpr const char *kStageNames[kStageCount] = {
    "draft",      "engram",     "index",     "attn_mla",     "moe_route",
    "moe_routed", "moe_shared", "norm",      "collectives",  "device_wait",
    "lm_head",    "sampling",   "rollback",  "target_graph"};

inline constexpr const char *kStageFieldNames[kStageCount] = {
    "draft_ms",      "engram_ms",     "index_ms",     "attn_mla_ms",     "moe_route_ms",
    "moe_routed_ms", "moe_shared_ms", "norm_ms",      "collectives_ms",  "device_wait_ms",
    "lm_head_ms",    "sampling_ms",   "rollback_ms",  "target_graph_ms"};

inline Phase classify_phase(bool prefill) noexcept {
    return prefill ? Phase::Prefill : Phase::Decode;
}

inline Phase classify_step_phase(bool has_decode, bool has_prefill) noexcept {
    if (has_decode && has_prefill) return Phase::Mixed;
    return has_prefill ? Phase::Prefill : Phase::Decode;
}

inline uint8_t bucket_index(uint32_t m) noexcept {
    for (size_t i = 0; i < kMBucketCount; ++i)
        if (m <= kMBuckets[i]) return uint8_t(i);
    return uint8_t(kMBucketCount - 1);
}

inline uint8_t slot_bucket_index(uint32_t slots) noexcept {
    for (size_t i = 0; i < kSBucketCount; ++i)
        if (slots <= kSBuckets[i]) return uint8_t(i);
    return uint8_t(kSBucketCount - 1);
}

inline size_t bucket_key(Phase phase, uint32_t m, uint32_t slots) noexcept {
    return (size_t(phase) * kMBucketCount + bucket_index(m)) * kSBucketCount +
           slot_bucket_index(slots);
}

inline bool parse_env_flag(const char *value, bool &out) noexcept {
    if (!value) {
        out = false;
        return true;
    }
    if (value[0] == '0' && value[1] == '\0') {
        out = false;
        return true;
    }
    if (value[0] == '1' && value[1] == '\0') {
        out = true;
        return true;
    }
    out = false;
    return false;
}

inline bool should_emit(uint64_t step, uint64_t interval = kEmitInterval) noexcept {
    return step && interval && (step % interval) == 0;
}

inline uint64_t sat_add_u64(uint64_t a, uint64_t b) noexcept {
    return b > std::numeric_limits<uint64_t>::max() - a ? std::numeric_limits<uint64_t>::max()
                                                         : a + b;
}

template <class T>
struct Span {
    T lo;
    T hi;
};

// Nested children lie inside their root frame, so the union of root spans is
// the interval-union coverage of all stage spans. Overlap is cumulative stage
// work minus that union; the gap is wall minus union coverage.
template <class T>
inline T union_coverage(std::array<Span<T>, kMaxFrames> &spans, uint32_t count) noexcept {
    if (!count) return T(0);
    std::sort(spans.begin(), spans.begin() + count,
              [](const Span<T> &a, const Span<T> &b) { return a.lo < b.lo; });
    T total = T(0);
    T lo = spans[0].lo, hi = spans[0].hi;
    for (uint32_t i = 1; i < count; ++i) {
        if (spans[i].lo > hi) {
            total += hi - lo;
            lo = spans[i].lo;
            hi = spans[i].hi;
        } else if (spans[i].hi > hi) {
            hi = spans[i].hi;
        }
    }
    return total + (hi - lo);
}

struct GraphProperties {
    uint64_t route_api_dispatch = 0;
    uint64_t shared_api_dispatch = 0;
    bool observable = false;
};

struct BucketStats {
    uint64_t host_steps = 0;
    uint64_t gpu_steps = 0;
    uint64_t gpu_unavailable = 0;
    uint64_t incomplete_steps = 0;
    uint64_t fusion_unobservable = 0;
    uint64_t host_wall_ns = 0;
    uint64_t host_gap_ns = 0;
    uint64_t host_overlap_ns = 0;
    double gpu_wall_ms = 0.0;
    double gpu_gap_ms = 0.0;
    double gpu_overlap_ms = 0.0;
    std::array<uint64_t, kStageCount> host_stage_ns{};
    std::array<double, kStageCount> gpu_stage_ms{};
    // Event counters are kept for all profiled steps and, separately, for
    // GPU-timed steps so each summary line's counters share its denominator.
    uint64_t graph_captures = 0;
    uint64_t graph_replays = 0;
    uint64_t suppressed_frames = 0;
    uint64_t moe_route_api_dispatch = 0;
    uint64_t moe_shared_api_dispatch = 0;
    uint64_t gpu_graph_captures = 0;
    uint64_t gpu_graph_replays = 0;
    uint64_t gpu_fusion_unobservable = 0;
    uint64_t gpu_suppressed_frames = 0;
    uint64_t gpu_moe_route_api_dispatch = 0;
    uint64_t gpu_moe_shared_api_dispatch = 0;
};

inline void add_bucket_stats(BucketStats &dst, const BucketStats &src) noexcept {
    dst.host_steps = sat_add_u64(dst.host_steps, src.host_steps);
    dst.gpu_steps = sat_add_u64(dst.gpu_steps, src.gpu_steps);
    dst.gpu_unavailable = sat_add_u64(dst.gpu_unavailable, src.gpu_unavailable);
    dst.incomplete_steps = sat_add_u64(dst.incomplete_steps, src.incomplete_steps);
    dst.fusion_unobservable = sat_add_u64(dst.fusion_unobservable, src.fusion_unobservable);
    dst.host_wall_ns = sat_add_u64(dst.host_wall_ns, src.host_wall_ns);
    dst.host_gap_ns = sat_add_u64(dst.host_gap_ns, src.host_gap_ns);
    dst.host_overlap_ns = sat_add_u64(dst.host_overlap_ns, src.host_overlap_ns);
    dst.gpu_wall_ms += src.gpu_wall_ms;
    dst.gpu_gap_ms += src.gpu_gap_ms;
    dst.gpu_overlap_ms += src.gpu_overlap_ms;
    for (size_t s = 0; s < kStageCount; ++s) {
        dst.host_stage_ns[s] = sat_add_u64(dst.host_stage_ns[s], src.host_stage_ns[s]);
        dst.gpu_stage_ms[s] += src.gpu_stage_ms[s];
    }
    dst.graph_captures = sat_add_u64(dst.graph_captures, src.graph_captures);
    dst.graph_replays = sat_add_u64(dst.graph_replays, src.graph_replays);
    dst.suppressed_frames = sat_add_u64(dst.suppressed_frames, src.suppressed_frames);
    dst.moe_route_api_dispatch =
        sat_add_u64(dst.moe_route_api_dispatch, src.moe_route_api_dispatch);
    dst.moe_shared_api_dispatch =
        sat_add_u64(dst.moe_shared_api_dispatch, src.moe_shared_api_dispatch);
    dst.gpu_graph_captures = sat_add_u64(dst.gpu_graph_captures, src.gpu_graph_captures);
    dst.gpu_graph_replays = sat_add_u64(dst.gpu_graph_replays, src.gpu_graph_replays);
    dst.gpu_fusion_unobservable =
        sat_add_u64(dst.gpu_fusion_unobservable, src.gpu_fusion_unobservable);
    dst.gpu_suppressed_frames =
        sat_add_u64(dst.gpu_suppressed_frames, src.gpu_suppressed_frames);
    dst.gpu_moe_route_api_dispatch =
        sat_add_u64(dst.gpu_moe_route_api_dispatch, src.gpu_moe_route_api_dispatch);
    dst.gpu_moe_shared_api_dispatch =
        sat_add_u64(dst.gpu_moe_shared_api_dispatch, src.gpu_moe_shared_api_dispatch);
}

inline void format_bucket_extra(char *buf, size_t cap, const BucketStats &b,
                                bool gpu = false) noexcept {
    if (!buf || !cap) return;
    buf[0] = '\0';
    const uint64_t fusion = gpu ? b.gpu_fusion_unobservable : b.fusion_unobservable;
    if (!b.incomplete_steps && !fusion) return;
    const int n = std::snprintf(
        buf, cap, " incomplete_steps=%llu fusion_unobservable=%llu",
        static_cast<unsigned long long>(b.incomplete_steps),
        static_cast<unsigned long long>(fusion));
    if (n <= 0 || size_t(n) >= cap) buf[0] = '\0';
}

inline bool format_bucket_line(char *buf, size_t cap, uint64_t step, Phase phase,
                               uint32_t m_bucket, uint32_t s_bucket, bool gpu,
                               const BucketStats &b, uint64_t errs, uint64_t ovf,
                               uint64_t clamps) noexcept;

struct Frame {
    uint64_t start_ns = 0;
    uint64_t end_ns = 0;
    uint64_t host_child = 0;
    double gpu_child = 0.0;
    uint32_t parent = kNoFrame;
    uint32_t evt_start = kNoFrame;
    uint32_t evt_end = kNoFrame;
    uint8_t stage = 0;
    uint8_t depth = 0;
    uint8_t flags = 0;
};

class StepProfiler;
inline thread_local StepProfiler *t_step_owner = nullptr;
inline thread_local uint64_t t_step_gen = 0;
inline thread_local StepProfiler *t_lane_owner = nullptr;
inline thread_local uint64_t t_lane_gen = 0;
inline thread_local uint32_t t_top_idx = kNoFrame;
inline thread_local StepProfiler *t_top_prof = nullptr;
inline thread_local uint64_t t_top_gen = 0;

class StepProfiler {
    friend class StepScope;
    friend class StageScope;
    friend class CaptureSuppressGuard;
    friend class LaneScope;

    EventOps ev_{};
    ClockFn clock_ = nullptr;
    void *clock_ctx_ = nullptr;
    std::array<void *, kMaxGpuEvents> events_{};
    std::array<Frame, kMaxFrames> frames_{};
    std::array<BucketStats, kBucketCount> buckets_{};
    uint32_t events_created_ = 0;
    std::atomic<uint32_t> event_cursor_{0};
    std::atomic<uint32_t> frame_count_{0};
    std::atomic<uint32_t> open_frames_{0};
    std::atomic<uint64_t> generation_{0};
    uint32_t start_event_ = kNoFrame;
    uint32_t end_event_ = kNoFrame;
    void *root_stream_ = nullptr;
    uint64_t start_ns_ = 0;
    uint64_t end_ns_ = 0;
    bool enabled_ = false;
    bool gpu_enabled_ = false;
    bool active_ = false;
    std::atomic<bool> gpu_step_ok_{false};
    std::atomic<bool> step_overflow_{false};
    int suppress_depth_ = 0;
    uint64_t capture_route_api_dispatch_ = 0;
    uint64_t capture_shared_api_dispatch_ = 0;
    std::atomic<uint64_t> pending_graph_captures_{0};
    std::atomic<uint64_t> pending_graph_replays_{0};
    std::atomic<uint64_t> pending_fusion_unobservable_{0};
    std::atomic<uint64_t> pending_suppressed_{0};
    std::atomic<uint64_t> pending_route_api_dispatch_{0};
    std::atomic<uint64_t> pending_shared_api_dispatch_{0};
    std::atomic<uint64_t> total_gpu_errors_{0};
    std::atomic<uint64_t> total_gpu_neg_clamps_{0};
    std::atomic<uint64_t> total_host_neg_clamps_{0};
    std::atomic<uint64_t> total_gpu_pool_overflows_{0};
    std::atomic<uint64_t> total_stack_overflows_{0};
    std::atomic<uint64_t> total_frame_overflows_{0};
    std::atomic<uint64_t> total_incomplete_steps_{0};
    std::atomic<uint64_t> total_stale_scopes_{0};
    std::atomic<uint64_t> total_unfinished_scopes_{0};
    bool pending_valid_ = false;
    uint64_t pending_gen_ = 0;
    size_t pending_key_ = 0;
    BucketStats pending_delta_{};

    inline uint64_t now() const noexcept { return clock_(clock_ctx_); }

    void clear_step_counters() noexcept {
        pending_graph_captures_.store(0, std::memory_order_relaxed);
        pending_graph_replays_.store(0, std::memory_order_relaxed);
        pending_fusion_unobservable_.store(0, std::memory_order_relaxed);
        pending_suppressed_.store(0, std::memory_order_relaxed);
        pending_route_api_dispatch_.store(0, std::memory_order_relaxed);
        pending_shared_api_dispatch_.store(0, std::memory_order_relaxed);
        capture_route_api_dispatch_ = 0;
        capture_shared_api_dispatch_ = 0;
    }

    void invalidate_step() noexcept {
        active_ = false;
        frame_count_.store(0, std::memory_order_relaxed);
        event_cursor_.store(0, std::memory_order_relaxed);
        open_frames_.store(0, std::memory_order_relaxed);
        gpu_step_ok_.store(false, std::memory_order_relaxed);
        step_overflow_.store(false, std::memory_order_relaxed);
        suppress_depth_ = 0;
        start_event_ = end_event_ = kNoFrame;
        clear_step_counters();
    }

    void reset_state() noexcept {
        discard_pending();
        generation_.fetch_add(1, std::memory_order_relaxed);
        events_created_ = 0;
        event_cursor_.store(0, std::memory_order_relaxed);
        frame_count_.store(0, std::memory_order_relaxed);
        open_frames_.store(0, std::memory_order_relaxed);
        step_overflow_.store(false, std::memory_order_relaxed);
        start_event_ = end_event_ = kNoFrame;
        start_ns_ = end_ns_ = 0;
        active_ = false;
        gpu_step_ok_.store(false, std::memory_order_relaxed);
        suppress_depth_ = 0;
        clear_step_counters();
        total_gpu_errors_.store(0, std::memory_order_relaxed);
        total_gpu_neg_clamps_.store(0, std::memory_order_relaxed);
        total_host_neg_clamps_.store(0, std::memory_order_relaxed);
        total_gpu_pool_overflows_.store(0, std::memory_order_relaxed);
        total_stack_overflows_.store(0, std::memory_order_relaxed);
        total_frame_overflows_.store(0, std::memory_order_relaxed);
        total_incomplete_steps_.store(0, std::memory_order_relaxed);
        total_stale_scopes_.store(0, std::memory_order_relaxed);
        total_unfinished_scopes_.store(0, std::memory_order_relaxed);
        buckets_.fill(BucketStats{});
        events_.fill(nullptr);
    }

    bool begin_step(void *stream) noexcept {
        if (!enabled_ || active_) return false;
        discard_pending();
        const uint64_t gen = generation_.fetch_add(1, std::memory_order_relaxed) + 1u;
        if (t_step_owner == this) t_step_gen = gen;
        if (t_lane_owner == this) t_lane_gen = gen;
        active_ = true;
        frame_count_.store(0, std::memory_order_relaxed);
        event_cursor_.store(0, std::memory_order_relaxed);
        open_frames_.store(0, std::memory_order_relaxed);
        step_overflow_.store(false, std::memory_order_relaxed);
        suppress_depth_ = 0;
        clear_step_counters();
        start_event_ = end_event_ = kNoFrame;
        root_stream_ = stream;
        start_ns_ = now();
        gpu_step_ok_.store(gpu_enabled_, std::memory_order_relaxed);
        if (gpu_enabled_) {
            const uint32_t slot = event_cursor_.fetch_add(1, std::memory_order_relaxed);
            if (slot < kMaxGpuEvents) {
                if (ev_.record && ev_.record(ev_.ctx, events_[slot], stream))
                    start_event_ = slot;
                else {
                    total_gpu_errors_.fetch_add(1, std::memory_order_relaxed);
                    gpu_step_ok_.store(false, std::memory_order_relaxed);
                }
            } else {
                total_gpu_pool_overflows_.fetch_add(1, std::memory_order_relaxed);
                step_overflow_.store(true, std::memory_order_relaxed);
                gpu_step_ok_.store(false, std::memory_order_relaxed);
            }
        }
        return true;
    }

    bool abort_step(uint64_t gen) noexcept {
        if (!active_ || gen != generation_.load(std::memory_order_relaxed)) return false;
        const uint32_t open = open_frames_.exchange(0, std::memory_order_relaxed);
        const uint32_t guards = suppress_depth_ > 0 ? uint32_t(suppress_depth_) : 0;
        if (open || guards)
            total_unfinished_scopes_.fetch_add(uint64_t(open) + guards,
                                               std::memory_order_relaxed);
        invalidate_step();
        return true;
    }

    bool finish_step(Phase phase, uint32_t m, uint32_t slots, uint64_t gen,
                     bool defer) noexcept {
        if (!active_ || gen != generation_.load(std::memory_order_relaxed)) return false;
        BucketStats &b = buckets_[bucket_key(phase, m, slots)];
        auto reject = [&](bool unfinished) noexcept {
            const uint32_t open = open_frames_.exchange(0, std::memory_order_relaxed);
            const uint32_t guards = suppress_depth_ > 0 ? uint32_t(suppress_depth_) : 0;
            if (unfinished && (open || guards))
                total_unfinished_scopes_.fetch_add(uint64_t(open) + guards,
                                                   std::memory_order_relaxed);
            ++b.incomplete_steps;
            total_incomplete_steps_.fetch_add(1, std::memory_order_relaxed);
            if (gpu_enabled_) ++b.gpu_unavailable;
            invalidate_step();
            return !unfinished;
        };
        if (open_frames_.load(std::memory_order_acquire) != 0 || suppress_depth_ > 0)
            return reject(true);
        if (step_overflow_.load(std::memory_order_relaxed)) return reject(false);
        end_ns_ = now();
        if (gpu_enabled_ && gpu_step_ok_.load(std::memory_order_relaxed)) {
            const uint32_t slot = event_cursor_.fetch_add(1, std::memory_order_relaxed);
            if (slot < kMaxGpuEvents) {
                if (ev_.record && ev_.record(ev_.ctx, events_[slot], root_stream_))
                    end_event_ = slot;
                else {
                    total_gpu_errors_.fetch_add(1, std::memory_order_relaxed);
                    gpu_step_ok_.store(false, std::memory_order_relaxed);
                }
            } else {
                total_gpu_pool_overflows_.fetch_add(1, std::memory_order_relaxed);
                step_overflow_.store(true, std::memory_order_relaxed);
                gpu_step_ok_.store(false, std::memory_order_relaxed);
            }
        }
        if (step_overflow_.load(std::memory_order_relaxed)) return reject(false);
        active_ = false;
        const uint32_t nframes =
            std::min<uint32_t>(frame_count_.load(std::memory_order_relaxed), kMaxFrames);

        std::array<uint64_t, kStageCount> host_stage{};
        uint64_t host_clamps = 0;
        auto host_neg = [&]() { ++host_clamps; };
        const uint64_t wall = end_ns_ >= start_ns_ ? end_ns_ - start_ns_ : (host_neg(), uint64_t(0));
        uint64_t host_excl = 0;
        uint64_t host_union = 0;
        {
            std::array<Span<uint64_t>, kMaxFrames> spans;
            uint32_t span_count = 0;
            for (uint32_t ri = nframes; ri > 0; --ri) {
                Frame &f = frames_[ri - 1];
                const uint64_t inc =
                    f.end_ns >= f.start_ns ? f.end_ns - f.start_ns : (host_neg(), uint64_t(0));
                const uint64_t excl =
                    inc >= f.host_child ? inc - f.host_child : (host_neg(), uint64_t(0));
                host_stage[f.stage] = sat_add_u64(host_stage[f.stage], excl);
                host_excl = sat_add_u64(host_excl, excl);
                if (f.parent != kNoFrame)
                    frames_[f.parent].host_child = sat_add_u64(frames_[f.parent].host_child, inc);
                else if (inc)
                    spans[span_count++] = {f.start_ns, f.end_ns};
            }
            host_union = union_coverage(spans, span_count);
        }
        const uint64_t host_overlap =
            host_excl > host_union ? host_excl - host_union : uint64_t(0);
        const uint64_t hgap = wall >= host_union ? wall - host_union : (host_neg(), uint64_t(0));
        const uint64_t pending_captures = pending_graph_captures_.load(std::memory_order_relaxed);
        const uint64_t pending_replays = pending_graph_replays_.load(std::memory_order_relaxed);
        const uint64_t pending_unobservable =
            pending_fusion_unobservable_.load(std::memory_order_relaxed);
        const uint64_t pending_suppressed = pending_suppressed_.load(std::memory_order_relaxed);
        const uint64_t pending_route =
            pending_route_api_dispatch_.load(std::memory_order_relaxed);
        const uint64_t pending_shared =
            pending_shared_api_dispatch_.load(std::memory_order_relaxed);

        bool gpu_unavailable = false;
        bool gpu_ok = false;
        double root_ms = 0.0;
        double gpu_excl = 0.0;
        double gpu_union = 0.0;
        std::array<double, kStageCount> gpu_stage{};
        uint64_t gpu_clamps = 0;
        auto gpu_clamp = [&]() { ++gpu_clamps; };
        if (gpu_enabled_) {
            if (!gpu_step_ok_.load(std::memory_order_relaxed) || start_event_ == kNoFrame ||
                end_event_ == kNoFrame) {
                gpu_unavailable = true;
            } else if (!ev_.sync || !ev_.sync(ev_.ctx, events_[end_event_])) {
                total_gpu_errors_.fetch_add(1, std::memory_order_relaxed);
                ++b.incomplete_steps;
                total_incomplete_steps_.fetch_add(1, std::memory_order_relaxed);
                ++b.gpu_unavailable;
                invalidate_step();
                return false;
            } else {
                bool ok = true;
                float root_f = 0.f;
                if (!ev_.elapsed_ms ||
                    !ev_.elapsed_ms(ev_.ctx, events_[start_event_], events_[end_event_],
                                    &root_f) ||
                    !std::isfinite(root_f))
                    ok = false;
                if (ok) {
                    if (root_f < 0.f) {
                        gpu_clamp();
                        root_ms = 0.0;
                    } else {
                        root_ms = double(root_f);
                    }
                    std::array<Span<double>, kMaxFrames> spans;
                    uint32_t span_count = 0;
                    for (uint32_t ri = nframes; ri > 0; --ri) {
                        Frame &f = frames_[ri - 1];
                        double incl = 0.0;
                        if (f.evt_start != kNoFrame && f.evt_end != kNoFrame) {
                            float v = 0.f;
                            if (!ev_.elapsed_ms(ev_.ctx, events_[f.evt_start],
                                                events_[f.evt_end], &v) ||
                                !std::isfinite(v)) {
                                ok = false;
                                break;
                            }
                            if (v < 0.f) {
                                gpu_clamp();
                                incl = 0.0;
                            } else {
                                incl = double(v);
                            }
                            if (f.parent == kNoFrame && incl > 0.0) {
                                float off_f = 0.f;
                                if (!ev_.elapsed_ms(ev_.ctx, events_[start_event_],
                                                    events_[f.evt_start], &off_f) ||
                                    !std::isfinite(off_f)) {
                                    ok = false;
                                    break;
                                }
                                const double off =
                                    off_f < 0.f ? (gpu_clamp(), 0.0) : double(off_f);
                                spans[span_count++] = {off, off + incl};
                            }
                        }
                        double excl = 0.0;
                        if (incl >= f.gpu_child) {
                            excl = incl - f.gpu_child;
                        } else {
                            gpu_clamp();
                        }
                        gpu_stage[f.stage] += excl;
                        gpu_excl += excl;
                        if (f.parent != kNoFrame)
                            frames_[f.parent].gpu_child += incl;
                    }
                    if (ok) {
                        gpu_union = union_coverage(spans, span_count);
                        if (!std::isfinite(gpu_union)) ok = false;
                    }
                }
                if (!ok) {
                    total_gpu_errors_.fetch_add(1, std::memory_order_relaxed);
                    gpu_unavailable = true;
                } else {
                    gpu_ok = true;
                    if (root_ms < gpu_union) gpu_clamp();
                }
            }
        }
        BucketStats out{};
        out.host_steps = 1;
        out.host_wall_ns = wall;
        out.host_overlap_ns = host_overlap;
        out.host_gap_ns = hgap;
        out.host_stage_ns = host_stage;
        if (host_clamps)
            total_host_neg_clamps_.fetch_add(host_clamps, std::memory_order_relaxed);
        out.graph_captures = pending_captures;
        out.graph_replays = pending_replays;
        out.fusion_unobservable = pending_unobservable;
        out.suppressed_frames = pending_suppressed;
        out.moe_route_api_dispatch = pending_route;
        out.moe_shared_api_dispatch = pending_shared;
        if (gpu_enabled_) {
            if (gpu_unavailable) {
                out.gpu_unavailable = 1;
            } else if (gpu_ok) {
                out.gpu_steps = 1;
                out.gpu_wall_ms = root_ms;
                out.gpu_stage_ms = gpu_stage;
                if (gpu_excl > gpu_union) out.gpu_overlap_ms = gpu_excl - gpu_union;
                if (root_ms >= gpu_union) out.gpu_gap_ms = root_ms - gpu_union;
                if (gpu_clamps)
                    total_gpu_neg_clamps_.fetch_add(gpu_clamps, std::memory_order_relaxed);
                out.gpu_graph_captures = pending_captures;
                out.gpu_graph_replays = pending_replays;
                out.gpu_fusion_unobservable = pending_unobservable;
                out.gpu_suppressed_frames = pending_suppressed;
                out.gpu_moe_route_api_dispatch = pending_route;
                out.gpu_moe_shared_api_dispatch = pending_shared;
            }
        }
        const size_t key = bucket_key(phase, m, slots);
        invalidate_step();
        if (defer) {
            pending_delta_ = out;
            pending_key_ = key;
            pending_gen_ = generation_.load(std::memory_order_relaxed);
            pending_valid_ = true;
        } else {
            add_bucket_stats(buckets_[key], out);
        }
        return true;
    }

public:
    ~StepProfiler() noexcept { shutdown(); }
    StepProfiler() = default;
    StepProfiler(const StepProfiler &) = delete;
    StepProfiler &operator=(const StepProfiler &) = delete;

    bool init(EventOps ops, ClockFn now, void *clock_ctx = nullptr) noexcept {
        if (enabled_) return false;
        if (!now || !ops.create || !ops.destroy || !ops.record || !ops.sync ||
            !ops.elapsed_ms)
            return false;
        reset_state();
        ev_ = ops;
        clock_ = now;
        clock_ctx_ = clock_ctx;
        uint32_t made = 0;
        for (uint32_t i = 0; i < kMaxGpuEvents; ++i) {
            void *event = nullptr;
            if (!ev_.create(ev_.ctx, &event) || !event) {
                for (uint32_t j = 0; j < made; ++j)
                    if (events_[j]) ev_.destroy(ev_.ctx, events_[j]);
                events_.fill(nullptr);
                ev_ = {};
                clock_ = nullptr;
                clock_ctx_ = nullptr;
                events_created_ = 0;
                return false;
            }
            events_[i] = event;
            ++made;
        }
        events_created_ = made;
        gpu_enabled_ = true;
        enabled_ = true;
        return true;
    }

    bool init_host_only(ClockFn now, void *clock_ctx = nullptr) noexcept {
        if (enabled_) return false;
        if (!now) return false;
        reset_state();
        clock_ = now;
        clock_ctx_ = clock_ctx;
        gpu_enabled_ = false;
        enabled_ = true;
        return true;
    }

    void shutdown() noexcept {
        if (events_created_ && ev_.destroy) {
            for (uint32_t i = 0; i < events_created_; ++i)
                if (events_[i]) ev_.destroy(ev_.ctx, events_[i]);
        }
        events_.fill(nullptr);
        events_created_ = 0;
        invalidate_step();
        discard_pending();
        generation_.fetch_add(1, std::memory_order_relaxed);
        enabled_ = false;
        gpu_enabled_ = false;
        ev_ = {};
        clock_ = nullptr;
        clock_ctx_ = nullptr;
    }

    bool initialized() const noexcept { return enabled_; }
    bool enabled() const noexcept { return enabled_; }
    bool gpu_enabled() const noexcept { return enabled_ && gpu_enabled_; }
    bool is_active_on_this_thread() const noexcept;

    bool begin_on_thread(void *stream) noexcept {
        if (!accessible_on_thread()) return false;
        return begin_step(stream);
    }
    bool accessible_on_thread() const noexcept;

    bool publish_pending() noexcept {
        if (!pending_valid_) return false;
        if (pending_gen_ != generation_.load(std::memory_order_relaxed)) {
            discard_pending();
            return false;
        }
        add_bucket_stats(buckets_[pending_key_], pending_delta_);
        discard_pending();
        return true;
    }
    void discard_pending() noexcept {
        pending_valid_ = false;
        pending_gen_ = 0;
        pending_key_ = 0;
        pending_delta_ = BucketStats{};
    }
    bool has_pending_publication() const noexcept { return pending_valid_; }

    void note_graph_capture() noexcept {
        if (active_) pending_graph_captures_.fetch_add(1, std::memory_order_relaxed);
    }
    void note_graph_replay() noexcept {
        if (active_) pending_graph_replays_.fetch_add(1, std::memory_order_relaxed);
    }
    void note_graph_replay(const GraphProperties &props) noexcept {
        if (!active_) return;
        pending_graph_replays_.fetch_add(1, std::memory_order_relaxed);
        if (!props.observable) {
            pending_fusion_unobservable_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (props.route_api_dispatch)
            pending_route_api_dispatch_.fetch_add(props.route_api_dispatch,
                                                  std::memory_order_relaxed);
        if (props.shared_api_dispatch)
            pending_shared_api_dispatch_.fetch_add(props.shared_api_dispatch,
                                                   std::memory_order_relaxed);
    }
    void note_moe_route_api_dispatch() noexcept {
        if (!active_) return;
        if (suppress_depth_ > 0)
            ++capture_route_api_dispatch_;
        else
            pending_route_api_dispatch_.fetch_add(1, std::memory_order_relaxed);
    }
    void note_moe_shared_api_dispatch() noexcept {
        if (!active_) return;
        if (suppress_depth_ > 0)
            ++capture_shared_api_dispatch_;
        else
            pending_shared_api_dispatch_.fetch_add(1, std::memory_order_relaxed);
    }

    uint64_t gpu_errors() const noexcept {
        return total_gpu_errors_.load(std::memory_order_relaxed);
    }
    uint64_t gpu_neg_clamps() const noexcept {
        return total_gpu_neg_clamps_.load(std::memory_order_relaxed);
    }
    uint64_t host_neg_clamps() const noexcept {
        return total_host_neg_clamps_.load(std::memory_order_relaxed);
    }
    uint64_t gpu_pool_overflows() const noexcept {
        return total_gpu_pool_overflows_.load(std::memory_order_relaxed);
    }
    uint64_t stack_overflows() const noexcept {
        return total_stack_overflows_.load(std::memory_order_relaxed);
    }
    uint64_t frame_overflows() const noexcept {
        return total_frame_overflows_.load(std::memory_order_relaxed);
    }
    uint64_t incomplete_steps() const noexcept {
        return total_incomplete_steps_.load(std::memory_order_relaxed);
    }
    uint64_t stale_scopes() const noexcept {
        return total_stale_scopes_.load(std::memory_order_relaxed);
    }
    uint64_t unfinished_scopes() const noexcept {
        return total_unfinished_scopes_.load(std::memory_order_relaxed);
    }

    const BucketStats &bucket(Phase phase, uint32_t m, uint32_t slots = 1) const noexcept {
        return buckets_[bucket_key(phase, m, slots)];
    }
    const BucketStats &bucket_by_index(size_t key) const noexcept { return buckets_[key]; }

    template <class Sink>
    size_t emit_summary_to(Sink &&sink, uint64_t step, bool reset) {
        size_t emitted = 0;
        char line[1024];
        for (size_t pi = 0; pi < size_t(Phase::Count); ++pi) {
            const Phase phase = static_cast<Phase>(pi);
            for (size_t mi = 0; mi < kMBucketCount; ++mi) {
                for (size_t si = 0; si < kSBucketCount; ++si) {
                    BucketStats &b =
                        buckets_[(pi * kMBucketCount + mi) * kSBucketCount + si];
                    if (!b.host_steps && !b.gpu_steps && !b.gpu_unavailable &&
                        !b.incomplete_steps)
                        continue;
                    const uint64_t errs = gpu_errors();
                    const uint64_t ovf = gpu_pool_overflows() + stack_overflows() +
                                         frame_overflows();
                    const uint64_t clamps = gpu_neg_clamps() + host_neg_clamps();
                    char extra[128];
                    format_bucket_extra(extra, sizeof(extra), b);
                    if (b.host_steps) {
                        if (format_bucket_line(line, sizeof(line), step, phase, kMBuckets[mi],
                                               kSBuckets[si], false, b, errs, ovf, clamps)) {
                            sink(line);
                            ++emitted;
                        }
                    }
                    if (b.gpu_steps) {
                        if (format_bucket_line(line, sizeof(line), step, phase, kMBuckets[mi],
                                               kSBuckets[si], true, b, errs, ovf, clamps)) {
                            sink(line);
                            ++emitted;
                        }
                    } else if (b.gpu_unavailable) {
                        const int n = std::snprintf(
                            line, sizeof(line),
                            "[halomesh-profile] step=%llu phase=%s m_bucket=%u s_bucket=%u "
                            "n=%llu clock=gpu unavailable=1 gpu_unavail=%llu errs=%llu ovf=%llu "
                            "clamps=%llu%s\n",
                            static_cast<unsigned long long>(step), phase_name(phase),
                            kMBuckets[mi], kSBuckets[si],
                            static_cast<unsigned long long>(b.host_steps),
                            static_cast<unsigned long long>(b.gpu_unavailable),
                            static_cast<unsigned long long>(errs),
                            static_cast<unsigned long long>(ovf),
                            static_cast<unsigned long long>(clamps), extra);
                        if (n > 0 && size_t(n) < sizeof(line)) {
                            sink(line);
                            ++emitted;
                        }
                    }
                    if (!b.host_steps && !b.gpu_steps && !b.gpu_unavailable &&
                        b.incomplete_steps) {
                        const int n = std::snprintf(
                            line, sizeof(line),
                            "[halomesh-profile] step=%llu phase=%s m_bucket=%u s_bucket=%u "
                            "clock=host unavailable=1 incomplete_steps=%llu "
                            "fusion_unobservable=%llu errs=%llu ovf=%llu clamps=%llu\n",
                            static_cast<unsigned long long>(step), phase_name(phase),
                            kMBuckets[mi], kSBuckets[si],
                            static_cast<unsigned long long>(b.incomplete_steps),
                            static_cast<unsigned long long>(b.fusion_unobservable),
                            static_cast<unsigned long long>(errs),
                            static_cast<unsigned long long>(ovf),
                            static_cast<unsigned long long>(clamps));
                        if (n > 0 && size_t(n) < sizeof(line)) {
                            sink(line);
                            ++emitted;
                        }
                    }
                    if (reset) b = BucketStats{};
                }
            }
        }
        return emitted;
    }
};

inline bool format_bucket_line(char *buf, size_t cap, uint64_t step, Phase phase,
                               uint32_t m_bucket, uint32_t s_bucket, bool gpu,
                               const BucketStats &b, uint64_t errs, uint64_t ovf,
                               uint64_t clamps) noexcept {
    if (!buf || !cap) return false;
    buf[0] = '\0';
    char tmp[1024];
    char extra[128];
    format_bucket_extra(extra, sizeof(extra), b, gpu);
    const uint64_t nsteps = gpu ? b.gpu_steps : b.host_steps;
    const double denom = nsteps ? double(nsteps) : 1.0;
    const double nscale = gpu ? 1.0 / denom : 1e-6 / denom;
    const uint64_t captures = gpu ? b.gpu_graph_captures : b.graph_captures;
    const uint64_t replays = gpu ? b.gpu_graph_replays : b.graph_replays;
    const uint64_t route_dispatch =
        gpu ? b.gpu_moe_route_api_dispatch : b.moe_route_api_dispatch;
    const uint64_t shared_dispatch =
        gpu ? b.gpu_moe_shared_api_dispatch : b.moe_shared_api_dispatch;
    const uint64_t suppressed = gpu ? b.gpu_suppressed_frames : b.suppressed_frames;
    int n = std::snprintf(
        tmp, sizeof(tmp),
        "[halomesh-profile] step=%llu phase=%s m_bucket=%u s_bucket=%u n=%llu clock=%s "
        "step_wall_ms=%.3f "
        "draft_ms=%.3f engram_ms=%.3f index_ms=%.3f attn_mla_ms=%.3f moe_route_ms=%.3f "
        "moe_routed_ms=%.3f moe_shared_ms=%.3f norm_ms=%.3f collectives_ms=%.3f "
        "device_wait_ms=%.3f lm_head_ms=%.3f sampling_ms=%.3f rollback_ms=%.3f "
        "target_graph_ms=%.3f unaccounted_gap_ms=%.3f overlap_ms=%.3f "
        "gpu_unavail=%llu captures=%llu replays=%llu "
        "route_api_dispatch=%llu shared_api_dispatch=%llu "
        "shared_ms_in_moe_routed=1 suppressed=%llu errs=%llu ovf=%llu clamps=%llu%s\n",
        static_cast<unsigned long long>(step), phase_name(phase), m_bucket, s_bucket,
        static_cast<unsigned long long>(nsteps),
        gpu ? "gpu" : "host",
        gpu ? b.gpu_wall_ms / denom : double(b.host_wall_ns) * nscale,
        (gpu ? b.gpu_stage_ms[size_t(Stage::Draft)] : double(b.host_stage_ns[size_t(Stage::Draft)])) * nscale,
        (gpu ? b.gpu_stage_ms[size_t(Stage::Engram)] : double(b.host_stage_ns[size_t(Stage::Engram)])) * nscale,
        (gpu ? b.gpu_stage_ms[size_t(Stage::Index)] : double(b.host_stage_ns[size_t(Stage::Index)])) * nscale,
        (gpu ? b.gpu_stage_ms[size_t(Stage::AttnMla)] : double(b.host_stage_ns[size_t(Stage::AttnMla)])) * nscale,
        (gpu ? b.gpu_stage_ms[size_t(Stage::MoeRoute)] : double(b.host_stage_ns[size_t(Stage::MoeRoute)])) * nscale,
        (gpu ? b.gpu_stage_ms[size_t(Stage::MoeRouted)] : double(b.host_stage_ns[size_t(Stage::MoeRouted)])) * nscale,
        (gpu ? b.gpu_stage_ms[size_t(Stage::MoeShared)] : double(b.host_stage_ns[size_t(Stage::MoeShared)])) * nscale,
        (gpu ? b.gpu_stage_ms[size_t(Stage::Norm)] : double(b.host_stage_ns[size_t(Stage::Norm)])) * nscale,
        (gpu ? b.gpu_stage_ms[size_t(Stage::Collectives)] : double(b.host_stage_ns[size_t(Stage::Collectives)])) * nscale,
        (gpu ? b.gpu_stage_ms[size_t(Stage::DeviceWait)] : double(b.host_stage_ns[size_t(Stage::DeviceWait)])) * nscale,
        (gpu ? b.gpu_stage_ms[size_t(Stage::LmHead)] : double(b.host_stage_ns[size_t(Stage::LmHead)])) * nscale,
        (gpu ? b.gpu_stage_ms[size_t(Stage::Sampling)] : double(b.host_stage_ns[size_t(Stage::Sampling)])) * nscale,
        (gpu ? b.gpu_stage_ms[size_t(Stage::Rollback)] : double(b.host_stage_ns[size_t(Stage::Rollback)])) * nscale,
        (gpu ? b.gpu_stage_ms[size_t(Stage::TargetGraph)] : double(b.host_stage_ns[size_t(Stage::TargetGraph)])) * nscale,
        (gpu ? b.gpu_gap_ms : double(b.host_gap_ns)) * nscale,
        (gpu ? b.gpu_overlap_ms : double(b.host_overlap_ns)) * nscale,
        static_cast<unsigned long long>(b.gpu_unavailable),
        static_cast<unsigned long long>(captures),
        static_cast<unsigned long long>(replays),
        static_cast<unsigned long long>(route_dispatch),
        static_cast<unsigned long long>(shared_dispatch),
        static_cast<unsigned long long>(suppressed),
        static_cast<unsigned long long>(errs), static_cast<unsigned long long>(ovf),
        static_cast<unsigned long long>(clamps), extra);
    if (n <= 0 || size_t(n) >= sizeof(tmp) || size_t(n) >= cap) return false;
    std::memcpy(buf, tmp, size_t(n) + 1);
    return true;
}

inline bool StepProfiler::accessible_on_thread() const noexcept {
    const uint64_t gen = generation_.load(std::memory_order_relaxed);
    return (t_step_owner == this && t_step_gen == gen) ||
           (t_lane_owner == this && t_lane_gen == gen);
}

inline bool StepProfiler::is_active_on_this_thread() const noexcept {
    return active_ && accessible_on_thread();
}

class StepScope {
    StepProfiler *p_ = nullptr;
    StepProfiler *prev_owner_ = nullptr;
    StepProfiler *prev_top_prof_ = nullptr;
    uint64_t prev_owner_gen_ = 0;
    uint64_t prev_top_gen_ = 0;
    uint64_t gen_ = 0;
    uint32_t prev_top_idx_ = kNoFrame;
    Phase phase_ = Phase::Decode;
    uint32_t m_ = 0;
    uint32_t slots_ = 0;
    bool started_ = false;
    bool finished_ = false;

public:
    StepScope(StepProfiler *p, Phase phase, uint32_t m, void *stream, uint32_t slots = 1) noexcept
        : p_(p), phase_(phase), m_(m), slots_(slots) {
        if (!p_ || !p_->enabled_ || p_->active_) {
            p_ = nullptr;
            return;
        }
        if (p_->begin_step(stream)) {
            gen_ = p_->generation_.load(std::memory_order_relaxed);
            prev_owner_ = t_step_owner;
            prev_owner_gen_ = t_step_gen;
            prev_top_prof_ = t_top_prof;
            prev_top_idx_ = t_top_idx;
            prev_top_gen_ = t_top_gen;
            t_step_owner = p_;
            t_step_gen = gen_;
            t_top_prof = nullptr;
            t_top_idx = kNoFrame;
            t_top_gen = 0;
            started_ = true;
        } else {
            p_ = nullptr;
        }
    }
    ~StepScope() {
        if (!p_ || !started_ || finished_) return;
        const bool owned = t_step_owner == p_ && t_step_gen == gen_;
        if (!p_->active_ || p_->generation_.load(std::memory_order_relaxed) != gen_) {
            p_->total_stale_scopes_.fetch_add(1, std::memory_order_relaxed);
            if (owned) {
                t_step_owner = prev_owner_;
                t_step_gen = prev_owner_gen_;
                t_top_prof = prev_top_prof_;
                t_top_idx = prev_top_idx_;
                t_top_gen = prev_top_gen_;
            }
            return;
        }
        p_->abort_step(gen_);
        if (owned) {
            t_step_owner = prev_owner_;
            t_step_gen = prev_owner_gen_;
            t_top_prof = prev_top_prof_;
            t_top_idx = prev_top_idx_;
            t_top_gen = prev_top_gen_;
        }
    }
    StepScope(const StepScope &) = delete;
    StepScope &operator=(const StepScope &) = delete;

    void set_bucket(Phase phase, uint32_t m, uint32_t slots = 1) noexcept {
        if (p_ && started_ && !finished_ && p_->active_ &&
            p_->generation_.load(std::memory_order_relaxed) == gen_) {
            phase_ = phase;
            m_ = m;
            slots_ = slots;
        }
    }
    bool finish_impl(bool defer) noexcept {
        if (!p_ || !started_ || finished_) return true;
        finished_ = true;
        const bool owned = t_step_owner == p_ && t_step_gen == gen_;
        if (!p_->active_ || p_->generation_.load(std::memory_order_relaxed) != gen_) {
            p_->total_stale_scopes_.fetch_add(1, std::memory_order_relaxed);
            if (owned) {
                t_step_owner = prev_owner_;
                t_step_gen = prev_owner_gen_;
                t_top_prof = prev_top_prof_;
                t_top_idx = prev_top_idx_;
                t_top_gen = prev_top_gen_;
            }
            return false;
        }
        const bool ok = p_->finish_step(phase_, m_, slots_, gen_, defer);
        if (owned) {
            t_step_owner = prev_owner_;
            t_step_gen = prev_owner_gen_;
            t_top_prof = prev_top_prof_;
            t_top_idx = prev_top_idx_;
            t_top_gen = prev_top_gen_;
        }
        return ok;
    }
    bool finish() noexcept { return finish_impl(false); }
    bool seal() noexcept { return finish_impl(true); }
};

// Runtime commit path: finalize the sample and map end-event synchronization
// failure to the caller supplied error status. `seal` leaves publication
// pending until the runtime confirms both image cleanup and snapshot publish.
template <class Status>
inline Status commit_step(StepScope &scope, Phase phase, uint32_t m, uint32_t slots,
                          Status ok, Status fail) noexcept {
    scope.set_bucket(phase, m, slots);
    return scope.finish() ? ok : fail;
}

template <class Status>
inline Status seal_step(StepScope &scope, Phase phase, uint32_t m, uint32_t slots,
                        Status ok, Status fail) noexcept {
    scope.set_bucket(phase, m, slots);
    return scope.seal() ? ok : fail;
}

// Runtime boundary: publish a sealed sample only after every step-success
// operation on this rank has succeeded, otherwise discard it.
inline void finish_publication(StepProfiler *p, bool ok) noexcept {
    if (!p) return;
    if (ok)
        static_cast<void>(p->publish_pending());
    else
        p->discard_pending();
}

class StageScope {
    StepProfiler *p_ = nullptr;
    StepProfiler *prev_top_prof_ = nullptr;
    uint64_t prev_top_gen_ = 0;
    uint64_t gen_ = 0;
    uint32_t prev_top_idx_ = kNoFrame;
    void *stream_ = nullptr;
    uint32_t idx_ = kNoFrame;
    bool pushed_ = false;

public:
    StageScope(StepProfiler *p, Stage stage, void *stream = nullptr) noexcept
        : p_(p), stream_(stream) {
        if (!p_ || !p_->enabled_ || !p_->active_ || !p_->accessible_on_thread()) {
            p_ = nullptr;
            return;
        }
        const uint64_t gen = p_->generation_.load(std::memory_order_relaxed);
        const uint32_t parent =
            (t_top_prof == p_ && t_top_gen == gen && t_top_idx != kNoFrame) ? t_top_idx
                                                                           : kNoFrame;
        const uint8_t depth =
            parent != kNoFrame ? uint8_t(p_->frames_[parent].depth + 1u) : uint8_t(0);
        if (depth >= kMaxStackDepth) {
            p_->total_stack_overflows_.fetch_add(1, std::memory_order_relaxed);
            p_->step_overflow_.store(true, std::memory_order_relaxed);
            return;
        }
        const uint32_t idx = p_->frame_count_.fetch_add(1, std::memory_order_relaxed);
        if (idx >= kMaxFrames) {
            p_->total_frame_overflows_.fetch_add(1, std::memory_order_relaxed);
            p_->step_overflow_.store(true, std::memory_order_relaxed);
            return;
        }
        idx_ = idx;
        Frame &f = p_->frames_[idx_];
        f = Frame{};
        f.stage = uint8_t(stage);
        f.parent = parent;
        f.depth = depth;
        f.start_ns = p_->now();
        if (p_->gpu_step_ok_.load(std::memory_order_relaxed)) {
            if (p_->suppress_depth_ > 0) {
                f.flags = 1u;
                p_->pending_suppressed_.fetch_add(1, std::memory_order_relaxed);
            } else {
                const uint32_t slot = p_->event_cursor_.fetch_add(1, std::memory_order_relaxed);
                if (slot < kMaxGpuEvents) {
                    if (p_->ev_.record(p_->ev_.ctx, p_->events_[slot], stream_)) {
                        f.evt_start = slot;
                    } else {
                        p_->total_gpu_errors_.fetch_add(1, std::memory_order_relaxed);
                        p_->gpu_step_ok_.store(false, std::memory_order_relaxed);
                    }
                } else {
                    p_->total_gpu_pool_overflows_.fetch_add(1, std::memory_order_relaxed);
                    p_->step_overflow_.store(true, std::memory_order_relaxed);
                    p_->gpu_step_ok_.store(false, std::memory_order_relaxed);
                }
            }
        }
        gen_ = gen;
        prev_top_prof_ = t_top_prof;
        prev_top_idx_ = t_top_idx;
        prev_top_gen_ = t_top_gen;
        t_top_prof = p_;
        t_top_idx = idx_;
        t_top_gen = gen_;
        p_->open_frames_.fetch_add(1, std::memory_order_relaxed);
        pushed_ = true;
    }
    ~StageScope() {
        if (!pushed_) return;
        pushed_ = false;
        const uint64_t gen = p_->generation_.load(std::memory_order_relaxed);
        if (!p_->active_ || gen != gen_) {
            p_->total_stale_scopes_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (t_top_prof == p_ && t_top_idx == idx_ && t_top_gen == gen_) {
            t_top_prof = prev_top_prof_;
            t_top_idx = prev_top_idx_;
            t_top_gen = prev_top_gen_;
        }
        Frame &f = p_->frames_[idx_];
        f.end_ns = p_->now();
        if (p_->gpu_step_ok_.load(std::memory_order_relaxed) && f.evt_start != kNoFrame) {
            const uint32_t slot = p_->event_cursor_.fetch_add(1, std::memory_order_relaxed);
            if (slot < kMaxGpuEvents) {
                if (p_->ev_.record(p_->ev_.ctx, p_->events_[slot], stream_)) {
                    f.evt_end = slot;
                } else {
                    p_->total_gpu_errors_.fetch_add(1, std::memory_order_relaxed);
                    p_->gpu_step_ok_.store(false, std::memory_order_relaxed);
                }
            } else {
                p_->total_gpu_pool_overflows_.fetch_add(1, std::memory_order_relaxed);
                p_->step_overflow_.store(true, std::memory_order_relaxed);
                p_->gpu_step_ok_.store(false, std::memory_order_relaxed);
            }
        }
        p_->open_frames_.fetch_sub(1, std::memory_order_relaxed);
    }
    StageScope(const StageScope &) = delete;
    StageScope &operator=(const StageScope &) = delete;
};

class CaptureSuppressGuard {
    StepProfiler *p_ = nullptr;
    uint64_t route_base_ = 0;
    uint64_t shared_base_ = 0;
    uint64_t gen_ = 0;
    bool active_ = false;

    bool live() const noexcept {
        return active_ && p_ && p_->active_ &&
               p_->generation_.load(std::memory_order_relaxed) == gen_;
    }

public:
    explicit CaptureSuppressGuard(StepProfiler *p) noexcept : p_(p) {
        if (p_ && p_->active_) {
            gen_ = p_->generation_.load(std::memory_order_relaxed);
            active_ = true;
            route_base_ = p_->capture_route_api_dispatch_;
            shared_base_ = p_->capture_shared_api_dispatch_;
            ++p_->suppress_depth_;
        }
    }
    ~CaptureSuppressGuard() {
        if (!p_ || !active_) return;
        active_ = false;
        if (!p_->active_ || p_->generation_.load(std::memory_order_relaxed) != gen_) {
            p_->total_stale_scopes_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (p_->suppress_depth_ > 0) --p_->suppress_depth_;
    }
    bool observable() const noexcept { return live(); }
    uint64_t route_api_dispatch() const noexcept {
        return live() ? p_->capture_route_api_dispatch_ - route_base_ : 0;
    }
    uint64_t shared_api_dispatch() const noexcept {
        return live() ? p_->capture_shared_api_dispatch_ - shared_base_ : 0;
    }
    CaptureSuppressGuard(const CaptureSuppressGuard &) = delete;
    CaptureSuppressGuard &operator=(const CaptureSuppressGuard &) = delete;
};

class LaneScope {
    StepProfiler *p_ = nullptr;
    StepProfiler *prev_ = nullptr;
    StepProfiler *prev_top_prof_ = nullptr;
    uint64_t prev_top_gen_ = 0;
    uint64_t prev_gen_ = 0;
    uint64_t gen_ = 0;
    uint32_t prev_top_idx_ = kNoFrame;

public:
    explicit LaneScope(StepProfiler *p) noexcept : p_(p) {
        if (!p_ || !p_->enabled()) {
            p_ = nullptr;
            return;
        }
        gen_ = p_->generation_.load(std::memory_order_relaxed);
        prev_ = t_lane_owner;
        prev_gen_ = t_lane_gen;
        prev_top_prof_ = t_top_prof;
        prev_top_idx_ = t_top_idx;
        prev_top_gen_ = t_top_gen;
        t_lane_owner = p_;
        t_lane_gen = gen_;
    }
    ~LaneScope() {
        if (!p_) return;
        if (p_->generation_.load(std::memory_order_relaxed) != gen_) {
            if (t_lane_owner == p_ && t_lane_gen == gen_) {
                t_lane_owner = prev_;
                t_lane_gen = prev_gen_;
            }
            return;
        }
        if (t_lane_owner == p_ && t_lane_gen == gen_) {
            t_lane_owner = prev_;
            t_lane_gen = prev_gen_;
        }
        t_top_prof = prev_top_prof_;
        t_top_idx = prev_top_idx_;
        t_top_gen = prev_top_gen_;
    }
    LaneScope(const LaneScope &) = delete;
    LaneScope &operator=(const LaneScope &) = delete;
};

} // namespace hmrt::step_profile
