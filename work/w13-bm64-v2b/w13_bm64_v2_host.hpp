// Host-only harness helpers for w13_bm64_v2_bench.hip: memory plan, strict
// CLI parser, leak-tracking allocator wrapper, sticky-error latch and
// chronological AB/BA timing loop. Pure C++20 so unit tests run without HIP.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace w13host {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;

constexpr unsigned kK = 5120, kH = 768, kE = 384;
constexpr unsigned kBlocks = kK / 32; // 160
constexpr u32 kLut = 0x79787776u;     // finite scale bytes 0x76..0x79
constexpr unsigned kShapeList[3] = {1024u, 2048u, 4096u};
constexpr size_t kMatrixDataBytes = size_t(kH) * kBlocks * 16; // 1,966,080
constexpr size_t kMatrixCodeWords = (size_t(kH) * kBlocks + 15) / 16; // 7,680
constexpr size_t kMatrixCodeBytes = kMatrixCodeWords * 4; // 30,720
constexpr size_t kExpertStride = 2 * (kMatrixDataBytes + kMatrixCodeBytes); // 3,993,600
constexpr size_t kMemLimitBytes = 240ull << 20;
constexpr size_t kExpertRecordBytes = 144; // sizeof(hm_expert_u2)
constexpr size_t kExpertTileBytes = 12;    // sizeof(ExpertTile)
constexpr size_t kFlushSinkBytes = 256 * sizeof(unsigned);
constexpr size_t kDeviceErrorAndCountBytes = 2 * sizeof(u32);

struct MemPlan {
    size_t persistent = 0;
    size_t max_shape = 0;
    size_t total = 0;
};

// Phase 1/2 hold one (M, routing) shape at a time, so the bound is persistent
// buffers + largest single shape (including its tile-count word).
inline MemPlan compute_mem_plan(unsigned arena_experts, unsigned flush_mb) {
    MemPlan plan;
    const size_t flush_bytes = size_t(flush_mb) << 20;
    plan.persistent = size_t(arena_experts) * kExpertStride + size_t(kE) * kExpertRecordBytes +
                      flush_bytes + kFlushSinkBytes + kDeviceErrorAndCountBytes;
    for (unsigned m : kShapeList) {
        size_t shape = size_t(m) * kK * 2 + size_t(2) * m * kBlocks * 4; // out + 2 scale planes
        shape += size_t(6) * m * kH * 2;                                 // mid
        shape += size_t(6) * m * (kH / 32) * 4;                          // mid_scale
        shape += size_t(2) * 6 * m * 4;                                  // jobs + routes
        shape += size_t(kE + (6 * m + 63) / 64 + 8) * kExpertTileBytes;  // tiles upper bound
        if (shape > plan.max_shape) plan.max_shape = shape;
    }
    plan.total = plan.persistent + plan.max_shape;
    return plan;
}

inline bool mem_plan_fits(const MemPlan &plan) { return plan.total < kMemLimitBytes; }

struct BenchOptions {
    u32 reps = 10, warmup = 2, flush_mb = 64, arena_experts = 20;
};
constexpr u32 kMinReps = 1, kMaxReps = 1000;
constexpr u32 kMinWarmup = 0, kMaxWarmup = 100;
constexpr u32 kMinFlushMb = 1, kMaxFlushMb = 128;
constexpr u32 kMinArenaExperts = 1, kMaxArenaExperts = 64;

inline const char *bench_usage() {
    return "usage: w13_bm64_v2_bench [--reps 1..1000] [--warmup 0..100] "
           "[--flush-mb 1..128] [--arena-experts 1..64]";
}

// Whole-token decimal unsigned: rejects signs, spaces, trailing junk, overflow.
inline bool parse_u32_strict(const char *tok, u32 &out) {
    if (!tok || !*tok) return false;
    uint64_t v = 0;
    for (const char *p = tok; *p; ++p) {
        if (*p < '0' || *p > '9') return false;
        const uint64_t d = uint64_t(*p - '0');
        if (v > (uint64_t(0xffffffffu) - d) / 10) return false;
        v = v * 10 + d;
    }
    out = u32(v);
    return true;
}

inline bool parse_bench_options(int argc, char **argv, BenchOptions &opt, std::string &err) {
    opt = BenchOptions{};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        u32 *slot = nullptr;
        u32 lo = 0, hi = 0;
        if (a == "--reps") {
            slot = &opt.reps;
            lo = kMinReps;
            hi = kMaxReps;
        } else if (a == "--warmup") {
            slot = &opt.warmup;
            lo = kMinWarmup;
            hi = kMaxWarmup;
        } else if (a == "--flush-mb") {
            slot = &opt.flush_mb;
            lo = kMinFlushMb;
            hi = kMaxFlushMb;
        } else if (a == "--arena-experts") {
            slot = &opt.arena_experts;
            lo = kMinArenaExperts;
            hi = kMaxArenaExperts;
        }
        if (!slot) {
            err = "unknown option '" + a + "'; " + bench_usage();
            return false;
        }
        if (i + 1 >= argc) {
            err = "missing value for " + a + "; " + bench_usage();
            return false;
        }
        const char *tok = argv[++i];
        u32 v = 0;
        if (!parse_u32_strict(tok, v)) {
            err = "invalid unsigned value '" + std::string(tok) + "' for " + a;
            return false;
        }
        if (v < lo || v > hi) {
            err = a + " out of range: " + std::to_string(v) + " not in [" + std::to_string(lo) +
                  ", " + std::to_string(hi) + "]";
            return false;
        }
        *slot = v;
    }
    return true;
}

// Implemented by the host environment: bench.hip -> hipMalloc/hipFree,
// host tests -> malloc/free.
void *host_dev_alloc(size_t bytes);
int host_dev_free(void *p);
[[noreturn]] void host_fail(const char *msg);

// Tracks every device allocation and enforces the < 240 MiB cap per request.
struct MemTracker {
    size_t current = 0, peak = 0, allocations = 0;
    bool would_exceed(size_t bytes) const { return current + bytes >= kMemLimitBytes; }
    bool clean() const { return current == 0; }
    void *alloc(size_t bytes, const char *what) {
        if (bytes == 0) host_fail("zero-size allocation");
        if (would_exceed(bytes)) {
            std::fprintf(stderr,
                         "MemTracker pre-check failed for %s: current=%zu + need=%zu >= "
                         "limit=%zu (240 MiB)\n",
                         what, current, bytes, kMemLimitBytes);
            host_fail("MemTracker pre-check: allocation would reach 240 MiB limit");
        }
        void *p = host_dev_alloc(bytes);
        if (!p) host_fail("hipMalloc failed");
        current += bytes;
        if (current > peak) peak = current;
        ++allocations;
        return p;
    }
    void release(void *p, size_t bytes) {
        if (host_dev_free(p) != 0) host_fail("hipFree failed");
        current -= bytes;
    }
};

template <class T> struct DevBuf {
    T *p = nullptr;
    size_t count = 0;
    MemTracker *tracker = nullptr;
    DevBuf() = default;
    DevBuf(MemTracker &t, size_t n, const char *what) : count(n), tracker(&t) {
        p = static_cast<T *>(t.alloc(n * sizeof(T), what));
    }
    ~DevBuf() {
        if (p) tracker->release(p, count * sizeof(T));
    }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    DevBuf(DevBuf &&o) noexcept : p(o.p), count(o.count), tracker(o.tracker) {
        o.p = nullptr;
        o.count = 0;
        o.tracker = nullptr;
    }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) {
            if (p) tracker->release(p, count * sizeof(T));
            p = o.p;
            count = o.count;
            tracker = o.tracker;
            o.p = nullptr;
            o.count = 0;
            o.tracker = nullptr;
        }
        return *this;
    }
};

// Mirrors device reject_dev's atomicCAS(err, 0, code): first error wins and
// survives every later clean launch.
struct StickyError {
    u32 word = 0;
    void clear() { word = 0; }
    void reject(u32 code = 3u) {
        if (word == 0) word = code;
    }
    bool failed() const { return word != 0; }
    u32 code() const { return word; }
};

struct TimingStats {
    float median_ms = 0, min_ms = 0, max_ms = 0;
    std::vector<float> samples; // chronological launch order
};

inline TimingStats summarize(const std::vector<float> &raw) {
    TimingStats st;
    st.samples = raw;
    std::vector<float> sorted(raw);
    std::sort(sorted.begin(), sorted.end());
    const size_t n = sorted.size();
    st.min_ms = sorted.front();
    st.max_ms = sorted.back();
    st.median_ms =
        (n % 2) ? sorted[n / 2] : 0.5f * (sorted[n / 2 - 1] + sorted[n / 2]);
    return st;
}

// Warmup A,B per iter; measured rep even A,B, odd B,A. Clear StickyError once
// per shape before this loop, never inside run_arm.
template <class RunArm>
void run_timing_loop(u32 warmup, u32 reps, RunArm &&run_arm, std::vector<float> &samples_a,
                     std::vector<float> &samples_b) {
    samples_a.clear();
    samples_b.clear();
    samples_a.reserve(reps);
    samples_b.reserve(reps);
    for (u32 i = 0; i < warmup; ++i) {
        (void)run_arm(false);
        (void)run_arm(true);
    }
    for (u32 r = 0; r < reps; ++r) {
        if (r % 2 == 0) {
            samples_a.push_back(run_arm(false));
            samples_b.push_back(run_arm(true));
        } else {
            samples_b.push_back(run_arm(true));
            samples_a.push_back(run_arm(false));
        }
    }
}

} // namespace w13host
