#include "step_profile.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <thread>
#include <vector>

static std::atomic<uint64_t> g_alloc_count{0};
static thread_local bool g_track_allocs = false;

void *operator new(std::size_t n) {
    if (g_track_allocs) g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    void *p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void *operator new[](std::size_t n) {
    if (g_track_allocs) g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    void *p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete[](void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }
void operator delete[](void *p, std::size_t) noexcept { std::free(p); }

namespace {

using namespace hmrt::step_profile;

int g_tests_run = 0;
int g_tests_failed = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            ++g_tests_failed;                                                                      \
            return;                                                                                \
        }                                                                                          \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                                      \
    do {                                                                                           \
        const double _va = double(a);                                                              \
        const double _vb = double(b);                                                              \
        if (!std::isfinite(_va) || !std::isfinite(_vb) || std::fabs(_va - _vb) > (tol)) {          \
            std::fprintf(stderr, "FAIL %s:%d: %.9f vs %.9f (tol %.9f)\n", __FILE__, __LINE__, _va, \
                         _vb, double(tol));                                                        \
            ++g_tests_failed;                                                                      \
            return;                                                                                \
        }                                                                                          \
    } while (0)

struct FakeClock {
    std::vector<uint64_t> ticks{};
    size_t idx = 0;
    uint64_t last = 0;
    uint64_t calls = 0;

    static uint64_t now(void *ctx) noexcept {
        auto *self = static_cast<FakeClock *>(ctx);
        ++self->calls;
        if (self->idx < self->ticks.size()) self->last = self->ticks[self->idx++];
        return self->last;
    }
};

struct ScriptedAtomicClock {
    std::array<uint64_t, 8> ticks{};
    size_t count = 0;
    std::atomic<size_t> idx{0};
    std::atomic<uint64_t> calls{0};

    static uint64_t now(void *ctx) noexcept {
        auto *self = static_cast<ScriptedAtomicClock *>(ctx);
        self->calls.fetch_add(1, std::memory_order_relaxed);
        const size_t i = self->idx.fetch_add(1, std::memory_order_relaxed);
        return i < self->count ? self->ticks[i] : self->ticks[self->count - 1];
    }
};

struct Gate {
    std::mutex mu;
    std::condition_variable cv;
    bool set = false;

    void signal() {
        std::lock_guard<std::mutex> lk(mu);
        set = true;
        cv.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return set; });
    }
};

struct FakeEventState {
    struct Ev {
        uint32_t id = 0;
        double ts_ms = 0.0;
        void *last_stream = nullptr;
        bool recorded = false;
    };
    uint32_t next_id = 1;
    uint32_t create_calls = 0;
    uint32_t destroy_calls = 0;
    uint32_t record_calls = 0;
    uint32_t sync_calls = 0;
    uint32_t elapsed_calls = 0;
    int32_t fail_create_at = -1;
    int32_t fail_record_at = -1;
    bool fail_sync = false;
    bool fail_elapsed = false;
    bool force_nan = false;
    bool force_inf = false;
    double force_neg_delta = 0.0;
    double wall_bias_ms = 0.0;
    uint32_t wall_end_id = 0;
    double cur_gpu_ms = 0.0;
    std::vector<double> gpu_deltas{};
    size_t gpu_delta_idx = 0;
    std::array<void *, 64> streams{};
    size_t stream_count = 0;

    static bool create(void *ctx, void **out) noexcept {
        auto *s = static_cast<FakeEventState *>(ctx);
        const uint32_t idx = s->create_calls++;
        if (s->fail_create_at >= 0 && int32_t(idx) == s->fail_create_at) return false;
        auto *ev = new Ev{};
        ev->id = s->next_id++;
        *out = ev;
        return true;
    }

    static void destroy(void *ctx, void *p) noexcept {
        auto *s = static_cast<FakeEventState *>(ctx);
        ++s->destroy_calls;
        delete static_cast<Ev *>(p);
    }

    std::mutex mu{};

    static bool record(void *ctx, void *p, void *stream) noexcept {
        auto *s = static_cast<FakeEventState *>(ctx);
        std::lock_guard lock(s->mu);
        const uint32_t idx = s->record_calls++;
        if (s->fail_record_at >= 0 && int32_t(idx) == s->fail_record_at) return false;
        auto *ev = static_cast<Ev *>(p);
        if (s->gpu_delta_idx < s->gpu_deltas.size())
            s->cur_gpu_ms += s->gpu_deltas[s->gpu_delta_idx++];
        ev->ts_ms = s->cur_gpu_ms;
        ev->last_stream = stream;
        ev->recorded = true;
        s->wall_end_id = ev->id;
        if (s->stream_count < s->streams.size()) s->streams[s->stream_count++] = stream;
        return true;
    }

    static bool sync(void *ctx, void *p) noexcept {
        auto *s = static_cast<FakeEventState *>(ctx);
        ++s->sync_calls;
        auto *ev = static_cast<Ev *>(p);
        if (!ev || !ev->recorded) return false;
        return !s->fail_sync;
    }

    static bool elapsed_ms(void *ctx, void *a, void *b, float *out_ms) noexcept {
        auto *s = static_cast<FakeEventState *>(ctx);
        ++s->elapsed_calls;
        if (s->fail_elapsed) return false;
        auto *ea = static_cast<Ev *>(a);
        auto *eb = static_cast<Ev *>(b);
        if (!ea || !eb || !ea->recorded || !eb->recorded) return false;
        if (s->force_nan) {
            *out_ms = std::numeric_limits<float>::quiet_NaN();
            return true;
        }
        if (s->force_inf) {
            *out_ms = std::numeric_limits<float>::infinity();
            return true;
        }
        double d = eb->ts_ms - ea->ts_ms;
        if (s->force_neg_delta != 0.0) d = s->force_neg_delta;
        if (s->wall_bias_ms != 0.0 && eb->id == s->wall_end_id && ea->ts_ms == 0.0)
            d += s->wall_bias_ms;
        *out_ms = static_cast<float>(d);
        return true;
    }

    EventOps ops() noexcept {
        return EventOps{this, &create, &destroy, &record, &sync, &elapsed_ms};
    }
};

void run_test(const char *name, void (*fn)()) {
    const int before = g_tests_failed;
    ++g_tests_run;
    fn();
    if (g_tests_failed == before) std::fprintf(stdout, "PASS %s\n", name);
}

void test_env_parser_strict() {
    bool val = true;
    CHECK(parse_env_flag(nullptr, val) && val == false);
    val = true;
    CHECK(parse_env_flag("0", val) && val == false);
    val = false;
    CHECK(parse_env_flag("1", val) && val == true);
    const char *bad[] = {"", "2", "01", "00", "10", "true", "false", "yes", "no",
                         " 1", "1 ", "1\n", "-0", "-1", "+1"};
    for (const char *s : bad) {
        val = true;
        CHECK(!parse_env_flag(s, val));
        CHECK(val == false);
    }
}

void test_disabled_zero_overhead() {
    FakeClock clk;
    FakeEventState evs;
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs = true;
    StepProfiler *disabled = nullptr;
    {
        LaneScope lane(disabled);
        StepScope step(disabled, Phase::Decode, 8, reinterpret_cast<void *>(0x1234), 2);
        {
            StageScope s0(disabled, Stage::Norm);
            StageScope s1(disabled, Stage::AttnMla);
            StageScope s2(disabled, Stage::Index);
            StageScope s3(disabled, Stage::Collectives);
            StageScope s4(disabled, Stage::MoeRoute);
            StageScope s5(disabled, Stage::MoeRouted);
            StageScope s6(disabled, Stage::LmHead);
            StageScope s7(disabled, Stage::Sampling);
            StageScope s8(disabled, Stage::Rollback);
            StageScope s9(disabled, Stage::Draft);
        }
        CHECK(step.finish());
    }
    g_track_allocs = false;
    CHECK(g_alloc_count.load(std::memory_order_relaxed) == 0u);
    CHECK(clk.calls == 0u);
    CHECK(evs.create_calls == 0u);
    CHECK(evs.record_calls == 0u);
    CHECK(evs.sync_calls == 0u);
    CHECK(evs.elapsed_calls == 0u);

    StepProfiler idle;
    CHECK(!idle.initialized());
    CHECK(!idle.is_active_on_this_thread());
    std::string out;
    idle.emit_summary_to([&](const char *line) { out.append(line); }, 128, true);
    CHECK(out.empty());
}

void test_bucket_mapping_and_phase() {
    CHECK(classify_phase(false) == Phase::Decode);
    CHECK(classify_phase(true) == Phase::Prefill);
    CHECK(classify_step_phase(false, false) == Phase::Decode);
    CHECK(classify_step_phase(true, false) == Phase::Decode);
    CHECK(classify_step_phase(false, true) == Phase::Prefill);
    CHECK(classify_step_phase(true, true) == Phase::Mixed);
    CHECK(std::strcmp(phase_name(Phase::Decode), "decode") == 0);
    CHECK(std::strcmp(phase_name(Phase::Prefill), "prefill") == 0);
    CHECK(std::strcmp(phase_name(Phase::Mixed), "mixed") == 0);

    struct MCase {
        uint32_t m;
        uint32_t want;
    };
    const MCase mcases[] = {
        {0, 0},       {1, 1},        {2, 4},       {4, 4},       {5, 8},       {8, 8},
        {9, 9},       {10, 16},      {16, 16},     {17, 24},     {24, 24},     {25, 32},
        {32, 32},     {33, 40},      {40, 40},     {41, 64},     {64, 64},     {65, 128},
        {128, 128},   {129, 256},    {256, 256},   {257, 512},   {512, 512},   {513, 1024},
        {1024, 1024}, {1025, 2048},  {2048, 2048}, {2049, 4096}, {4096, 4096}, {4097, 8192},
        {8192, 8192}, {8193, 16384}, {409647, 16384},
        {std::numeric_limits<uint32_t>::max(), 16384},
    };
    for (const auto &c : mcases) {
        const size_t bi = bucket_index(c.m);
        CHECK(bi < kMBucketCount);
        CHECK(kMBuckets[bi] == c.want);
    }
    struct SCase {
        uint32_t s;
        uint32_t want;
    };
    const SCase scases[] = {{0, 0},   {1, 1},   {2, 2},   {3, 3},   {4, 4},   {5, 5},
                            {6, 6},   {7, 7},   {8, 8},   {9, 16},  {16, 16}, {17, 32},
                            {32, 32}, {33, 64}, {64, 64}, {65, 128},{128, 128},
                            {129, 256}, {256, 256}, {257, 256}, {1000, 256}};
    for (const auto &c : scases) {
        const size_t bi = slot_bucket_index(c.s);
        CHECK(bi < kSBucketCount);
        CHECK(kSBuckets[bi] == c.want);
    }
    CHECK(bucket_key(Phase::Decode, 9, 1) != bucket_key(Phase::Decode, 9, 2));
    CHECK(bucket_key(Phase::Decode, 9, 1) != bucket_key(Phase::Mixed, 9, 1));
    CHECK(bucket_key(Phase::Decode, 8, 1) == bucket_key(Phase::Decode, 7, 1));
    CHECK_NEAR(kBucketCount, 3u * 18u * 14u, 0.0);
}

void test_nested_stack_exclusive_host_and_gpu() {
    FakeClock clk;
    FakeEventState evs;
    clk.ticks = {
        0,          100'000,   300'000,   800'000,   1'200'000, 1'500'000, 2'400'000, 2'600'000,
        2'700'000,  2'700'000, 3'000'000, 3'500'000, 3'700'000, 3'700'000, 4'100'000, 4'100'000,
        6'100'000,  6'100'000, 6'500'000, 6'800'000, 7'000'000, 7'000'000, 8'100'000, 8'600'000,
        9'000'000,  9'500'000,
    };
    evs.gpu_deltas = {
        0.0,  0.2, 0.25, 0.4, 0.3, 0.35, 0.8, 0.15, 0.05, 0.0,  0.25, 0.45, 0.15,
        0.0,  0.35, 0.0, 1.8, 0.0, 0.3,  0.25, 0.15, 0.0, 1.0,  0.4,  0.35, 0.3,
    };

    StepProfiler prof;
    CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
    CHECK(evs.create_calls == kMaxGpuEvents);
    CHECK(prof.initialized() && prof.gpu_enabled());

    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs = true;
    {
        StepScope step(&prof, Phase::Decode, 8, reinterpret_cast<void *>(0xabc), 3);
        {
            StageScope hc(&prof, Stage::Norm, reinterpret_cast<void *>(0xabc));
            {
                StageScope attn(&prof, Stage::AttnMla, reinterpret_cast<void *>(0xabc));
                {
                    StageScope idx(&prof, Stage::Index, reinterpret_cast<void *>(0xabc));
                }
                StageScope ar(&prof, Stage::Collectives, reinterpret_cast<void *>(0xabc));
            }
        }
        {
            StageScope eng(&prof, Stage::Engram, reinterpret_cast<void *>(0xabc));
            { StageScope ar(&prof, Stage::Collectives, reinterpret_cast<void *>(0xabc)); }
        }
        {
            StageScope mr(&prof, Stage::MoeRoute, reinterpret_cast<void *>(0xabc));
        }
        {
            StageScope me(&prof, Stage::MoeRouted, reinterpret_cast<void *>(0xabc));
        }
        {
            StageScope lm(&prof, Stage::LmHead, reinterpret_cast<void *>(0xabc));
            { StageScope rb(&prof, Stage::Rollback, reinterpret_cast<void *>(0xabc)); }
        }
        {
            StageScope dr(&prof, Stage::Draft, reinterpret_cast<void *>(0xabc));
            { StageScope ar(&prof, Stage::Collectives, reinterpret_cast<void *>(0xabc)); }
        }
        CHECK(step.finish());
    }
    g_track_allocs = false;
    CHECK(g_alloc_count.load(std::memory_order_relaxed) == 0u);
    CHECK(evs.sync_calls == 1u);

    const BucketStats &b = prof.bucket(Phase::Decode, 8, 3);
    CHECK(b.host_steps == 1u);
    CHECK(b.gpu_steps == 1u);
    CHECK(b.host_wall_ns == 9'500'000ULL);
    CHECK(b.host_stage_ns[size_t(Stage::Draft)] == 1'500'000ULL);
    CHECK(b.host_stage_ns[size_t(Stage::Engram)] == 500'000ULL);
    CHECK(b.host_stage_ns[size_t(Stage::AttnMla)] == 1'000'000ULL);
    CHECK(b.host_stage_ns[size_t(Stage::Index)] == 400'000ULL);
    CHECK(b.host_stage_ns[size_t(Stage::MoeRoute)] == 400'000ULL);
    CHECK(b.host_stage_ns[size_t(Stage::MoeRouted)] == 2'000'000ULL);
    CHECK(b.host_stage_ns[size_t(Stage::MoeShared)] == 0ULL);
    CHECK(b.host_stage_ns[size_t(Stage::Norm)] == 300'000ULL);
    CHECK(b.host_stage_ns[size_t(Stage::Collectives)] == 1'900'000ULL);
    CHECK(b.host_stage_ns[size_t(Stage::LmHead)] == 600'000ULL);
    CHECK(b.host_stage_ns[size_t(Stage::Sampling)] == 0ULL);
    CHECK(b.host_stage_ns[size_t(Stage::Rollback)] == 300'000ULL);
    CHECK(b.host_stage_ns[size_t(Stage::TargetGraph)] == 0ULL);
    CHECK(b.host_gap_ns == 600'000ULL);

    CHECK_NEAR(b.gpu_wall_ms, 8.25, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::Draft)], 1.35, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::Engram)], 0.40, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::AttnMla)], 0.90, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::Index)], 0.30, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::MoeRoute)], 0.35, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::MoeRouted)], 1.80, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::MoeShared)], 0.0, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::Norm)], 0.30, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::Collectives)], 1.65, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::LmHead)], 0.45, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::Sampling)], 0.0, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::Rollback)], 0.25, 1e-5);
    CHECK_NEAR(b.gpu_gap_ms, 0.50, 1e-5);

    // Distinct S bucket did not merge into (decode, 8, 3).
    const BucketStats &other = prof.bucket(Phase::Decode, 8, 8);
    CHECK(other.host_steps == 0u && other.gpu_steps == 0u);

    prof.shutdown();
    CHECK(evs.destroy_calls == evs.create_calls);
    CHECK(!prof.initialized());
    prof.shutdown();
    CHECK(evs.destroy_calls == evs.create_calls);
}

void test_mixed_phase_sampling_target_graph_and_set_bucket() {
    FakeClock clk;
    FakeEventState evs;
    clk.ticks = {0, 1'000'000, 2'000'000, 3'000'000, 4'000'000, 5'000'000, 8'000'000, 9'000'000};
    evs.gpu_deltas = {0.0, 0.25, 1.0, 2.0, 1.5, 0.5};
    StepProfiler prof;
    CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
    {
        StepScope step(&prof, Phase::Decode, 1, reinterpret_cast<void *>(0x1), 1);
        {
            StageScope sampling(&prof, Stage::Sampling, reinterpret_cast<void *>(0x1));
            prof.note_graph_capture();
            {
                CaptureSuppressGuard cap(&prof);
                StageScope inner(&prof, Stage::Norm, reinterpret_cast<void *>(0x1));
            }
        }
        prof.note_graph_replay();
        prof.note_moe_route_api_dispatch();
        prof.note_moe_shared_api_dispatch();
        {
            StageScope tg(&prof, Stage::TargetGraph, reinterpret_cast<void *>(0x1));
        }
        // Final shape is a mixed M=40 S=2 step, not the provisional decode M=1 S=1.
        step.set_bucket(Phase::Mixed, 40, 2);
        CHECK(step.finish());
    }
    CHECK(prof.bucket(Phase::Decode, 1, 1).host_steps == 0u);
    const BucketStats &b = prof.bucket(Phase::Mixed, 40, 2);
    CHECK(b.host_steps == 1u);
    CHECK(b.gpu_steps == 1u);
    CHECK(b.host_wall_ns == 9'000'000ULL);
    // host: Sampling 1..4 =3 minus Norm 2..3=1 =>2; Norm=1; TargetGraph 5..8=3;
    // gap = 0..1 + 4..5 + 8..9 = 3ms.
    CHECK(b.host_stage_ns[size_t(Stage::Sampling)] == 2'000'000ULL);
    CHECK(b.host_stage_ns[size_t(Stage::Norm)] == 1'000'000ULL);
    CHECK(b.host_stage_ns[size_t(Stage::TargetGraph)] == 3'000'000ULL);
    CHECK(b.host_gap_ns == 3'000'000ULL);
    // GPU records: start 0; Sampling enter .25; Sampling exit +1.0 =>1.25;
    // TG enter +2.0=>3.25; TG exit +1.5=>4.75; end +.5=>5.25.
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::Sampling)], 1.0, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::TargetGraph)], 1.5, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::Norm)], 0.0, 1e-5);
    CHECK_NEAR(b.gpu_wall_ms, 5.25, 1e-5);
    CHECK_NEAR(b.gpu_gap_ms, 2.75, 1e-5);
    CHECK(b.graph_captures == 1u);
    CHECK(b.graph_replays == 1u);
    CHECK(b.suppressed_frames == 1u);
    CHECK(b.moe_route_api_dispatch == 1u);
    CHECK(b.moe_shared_api_dispatch == 1u);
    prof.shutdown();
    CHECK(evs.destroy_calls == evs.create_calls);
}

void test_exact_formatting_and_interval_emission() {
    CHECK(!should_emit(0));
    CHECK(!should_emit(1));
    CHECK(!should_emit(127));
    CHECK(should_emit(128));
    CHECK(!should_emit(129));
    CHECK(should_emit(256));

    FakeClock clk;
    FakeEventState evs;
    clk.ticks = {0, 1'000'000, 3'500'000, 4'000'000};
    evs.gpu_deltas = {0.0, 0.5, 2.0, 0.25};
    StepProfiler prof;
    CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
    {
        StepScope step(&prof, Phase::Decode, 9, reinterpret_cast<void *>(0x9), 1);
        {
            StageScope moe(&prof, Stage::MoeRouted, reinterpret_cast<void *>(0x9));
        }
        CHECK(step.finish());
    }
    std::string lines;
    prof.emit_summary_to([&](const char *line) { lines.append(line); }, 128, true);

    const std::string expected =
        "[halomesh-profile] step=128 phase=decode m_bucket=9 s_bucket=1 n=1 clock=host "
        "step_wall_ms=4.000 draft_ms=0.000 engram_ms=0.000 index_ms=0.000 attn_mla_ms=0.000 "
        "moe_route_ms=0.000 moe_routed_ms=2.500 moe_shared_ms=0.000 norm_ms=0.000 "
        "collectives_ms=0.000 device_wait_ms=0.000 lm_head_ms=0.000 sampling_ms=0.000 "
        "rollback_ms=0.000 target_graph_ms=0.000 unaccounted_gap_ms=1.500 overlap_ms=0.000 "
        "gpu_unavail=0 captures=0 replays=0 route_api_dispatch=0 shared_api_dispatch=0 shared_ms_in_moe_routed=1 suppressed=0 "
        "errs=0 ovf=0 clamps=0\n"
        "[halomesh-profile] step=128 phase=decode m_bucket=9 s_bucket=1 n=1 clock=gpu "
        "step_wall_ms=2.750 draft_ms=0.000 engram_ms=0.000 index_ms=0.000 attn_mla_ms=0.000 "
        "moe_route_ms=0.000 moe_routed_ms=2.000 moe_shared_ms=0.000 norm_ms=0.000 "
        "collectives_ms=0.000 device_wait_ms=0.000 lm_head_ms=0.000 sampling_ms=0.000 "
        "rollback_ms=0.000 target_graph_ms=0.000 unaccounted_gap_ms=0.750 overlap_ms=0.000 "
        "gpu_unavail=0 captures=0 replays=0 route_api_dispatch=0 shared_api_dispatch=0 shared_ms_in_moe_routed=1 suppressed=0 "
        "errs=0 ovf=0 clamps=0\n";
    CHECK(lines == expected);

    lines.clear();
    prof.emit_summary_to([&](const char *line) { lines.append(line); }, 128, true);
    CHECK(lines.empty());

    char tiny[16]{};
    BucketStats dummy{};
    CHECK(!format_bucket_line(tiny, sizeof(tiny), 1, Phase::Decode, 8, 1, false, dummy, 0, 0, 0));
    CHECK(!format_bucket_line(nullptr, 100, 1, Phase::Decode, 8, 1, false, dummy, 0, 0, 0));

    // Per-step fields are averages over n steps in the bucket.
    {
        FakeClock clk2;
        clk2.ticks = {0, 1'000'000, 2'000'000, 3'000'000, 4'000'000, 5'000'000, 6'000'000,
                      7'000'000};
        StepProfiler p2;
        CHECK(p2.init_host_only(&FakeClock::now, &clk2));
        for (int i = 0; i < 2; ++i) {
            StepScope step(&p2, Phase::Prefill, 512, nullptr, 1);
            { StageScope a(&p2, Stage::Index, nullptr); }
            CHECK(step.finish());
        }
        std::string out;
        p2.emit_summary_to([&](const char *line) { out.append(line); }, 256, true);
        CHECK(out.find("n=2 clock=host step_wall_ms=3.000") != std::string::npos);
        CHECK(out.find("index_ms=1.000") != std::string::npos);
        CHECK(out.find("unaccounted_gap_ms=2.000") != std::string::npos);
        p2.shutdown();
    }

    // GPU-unavailable line is explicit when host samples exist but no GPU sample was usable.
    {
        FakeClock clk2;
        FakeEventState evs2;
        clk2.ticks = {0, 1000, 2000};
        evs2.fail_elapsed = true;
        StepProfiler p2;
        CHECK(p2.init(evs2.ops(), &FakeClock::now, &clk2));
        {
            StepScope step(&p2, Phase::Prefill, 512, reinterpret_cast<void *>(0x2), 4);
            { StageScope s(&p2, Stage::AttnMla, reinterpret_cast<void *>(0x2)); }
            CHECK(step.finish());
        }
        std::string out2;
        p2.emit_summary_to([&](const char *line) { out2.append(line); }, 512, true);
        CHECK(out2.find("clock=host") != std::string::npos);
        CHECK(out2.find("clock=gpu unavailable=1") != std::string::npos);
        CHECK(out2.find("m_bucket=512 s_bucket=4") != std::string::npos);
        p2.shutdown();
    }

    prof.shutdown();
    CHECK(evs.destroy_calls == evs.create_calls);
}

void test_overflow_clamping_and_error_safety() {
    CHECK(sat_add_u64(std::numeric_limits<uint64_t>::max() - 5, 100) ==
          std::numeric_limits<uint64_t>::max());
    CHECK(sat_add_u64(7, 8) == 15);
    {
        FakeClock clk;
        clk.ticks = {5'000'000, 4'000'000, 3'000'000, 2'000'000};
        StepProfiler prof;
        CHECK(prof.init_host_only(&FakeClock::now, &clk));
        {
            StepScope step(&prof, Phase::Decode, 1, nullptr, 1);
            { StageScope a(&prof, Stage::AttnMla); }
            CHECK(step.finish());
        }
        const BucketStats &b = prof.bucket(Phase::Decode, 1, 1);
        CHECK(b.host_steps == 1u);
        CHECK(b.gpu_steps == 0u);
        CHECK(b.host_wall_ns == 0ULL);
        CHECK(b.host_stage_ns[size_t(Stage::AttnMla)] == 0ULL);
        CHECK(b.host_gap_ns == 0ULL);
        CHECK(prof.gpu_pool_overflows() == 0u && prof.gpu_errors() == 0u);
        prof.shutdown();
    }
    {
        EventOps bad{};
        bad.create = &FakeEventState::create;
        StepProfiler prof;
        CHECK(!prof.init(bad, &FakeClock::now));
        CHECK(!prof.initialized());
        FakeEventState evs;
        CHECK(!prof.init(evs.ops(), nullptr));
        CHECK(!prof.initialized());
        CHECK(evs.create_calls == 0u);
    }
    {
        FakeEventState evs;
        evs.fail_create_at = 7;
        StepProfiler prof;
        CHECK(!prof.init(evs.ops(), &FakeClock::now));
        CHECK(!prof.initialized());
        CHECK(evs.create_calls == 8u);
        CHECK(evs.destroy_calls == 7u);
    }
    {
        FakeClock clk;
        FakeEventState evs;
        clk.ticks = {0, 1000, 2000, 3000};
        evs.force_neg_delta = -0.25;
        StepProfiler prof;
        CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
        {
            StepScope step(&prof, Phase::Decode, 1, nullptr, 1);
            { StageScope a(&prof, Stage::AttnMla); }
            CHECK(step.finish());
        }
        const BucketStats &b = prof.bucket(Phase::Decode, 1, 1);
        CHECK(b.gpu_steps == 1u);
        CHECK_NEAR(b.gpu_wall_ms, 0.0, 1e-9);
        CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::AttnMla)], 0.0, 1e-9);
        CHECK_NEAR(b.gpu_gap_ms, 0.0, 1e-9);
        CHECK(prof.gpu_neg_clamps() >= 2u);
        prof.shutdown();
        CHECK(evs.destroy_calls == evs.create_calls);
    }
    for (bool use_inf : {false, true}) {
        FakeClock clk;
        FakeEventState evs;
        clk.ticks = {0, 1000, 2000, 3000};
        evs.force_nan = !use_inf;
        evs.force_inf = use_inf;
        StepProfiler prof;
        CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
        {
            StepScope step(&prof, Phase::Decode, 1, nullptr, 1);
            { StageScope a(&prof, Stage::AttnMla); }
            CHECK(step.finish());
        }
        const BucketStats &b = prof.bucket(Phase::Decode, 1, 1);
        CHECK(b.host_steps == 1u);
        CHECK(b.gpu_steps == 0u);
        CHECK(b.gpu_unavailable == 1u);
        CHECK(std::isfinite(b.gpu_wall_ms) && b.gpu_wall_ms == 0.0);
        CHECK(prof.gpu_errors() >= 1u);
        prof.shutdown();
        CHECK(evs.destroy_calls == evs.create_calls);
    }
    {
        FakeClock clk;
        FakeEventState evs;
        clk.ticks = {0, 1000, 2000, 3000};
        evs.fail_elapsed = true;
        StepProfiler prof;
        CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
        {
            StepScope step(&prof, Phase::Decode, 1, nullptr, 1);
            { StageScope a(&prof, Stage::AttnMla); }
            CHECK(step.finish());
        }
        const BucketStats &b = prof.bucket(Phase::Decode, 1, 1);
        CHECK(b.host_steps == 1u && b.gpu_steps == 0u && b.gpu_unavailable == 1u);
        CHECK(prof.gpu_errors() == 1u);
        prof.shutdown();
    }
    {
        FakeClock clk;
        FakeEventState evs;
        clk.ticks = {0, 1000, 2000, 3000};
        evs.fail_sync = true;
        StepProfiler prof;
        CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
        {
            StepScope step(&prof, Phase::Decode, 8, nullptr, 8);
            { StageScope a(&prof, Stage::AttnMla); }
            CHECK(!step.finish());
        }
        const BucketStats &b = prof.bucket(Phase::Decode, 8, 8);
        CHECK(b.host_steps == 0u);
        CHECK(b.gpu_steps == 0u);
        CHECK(b.gpu_unavailable == 1u);
        CHECK(b.incomplete_steps == 1u);
        CHECK(prof.incomplete_steps() == 1u);
        CHECK(prof.gpu_errors() == 1u);
        prof.shutdown();
        CHECK(evs.destroy_calls == evs.create_calls);
    }
    {
        FakeClock clk;
        FakeEventState evs;
        clk.ticks = {0};
        StepProfiler prof;
        CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
        {
            StepScope step(&prof, Phase::Prefill, 4096, nullptr, 1);
            for (uint32_t i = 0; i < kMaxGpuEvents + 10u; ++i)
                StageScope a(&prof, Stage::MoeRouted);
            CHECK(step.finish());
        }
        const BucketStats &b = prof.bucket(Phase::Prefill, 4096, 1);
        CHECK(b.host_steps == 0u);
        CHECK(b.gpu_steps == 0u);
        CHECK(b.gpu_unavailable == 1u);
        CHECK(b.incomplete_steps == 1u);
        CHECK(prof.incomplete_steps() == 1u);
        CHECK(prof.gpu_pool_overflows() >= 1u);
        CHECK(evs.sync_calls == 0u);
        prof.shutdown();
        CHECK(evs.destroy_calls == evs.create_calls);
    }
    {
        FakeClock clk;
        FakeEventState evs;
        clk.ticks = {0};
        evs.fail_record_at = 1;
        StepProfiler prof;
        CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
        {
            StepScope step(&prof, Phase::Decode, 4, nullptr, 1);
            { StageScope a(&prof, Stage::Norm); }
            CHECK(step.finish());
        }
        const BucketStats &b = prof.bucket(Phase::Decode, 4, 1);
        CHECK(b.host_steps == 1u && b.gpu_steps == 0u && b.gpu_unavailable == 1u);
        CHECK(prof.gpu_errors() == 1u);
        CHECK(evs.sync_calls == 0u);
        prof.shutdown();
    }
    {
        FakeClock clk;
        clk.ticks = {0};
        StepProfiler prof;
        CHECK(prof.init_host_only(&FakeClock::now, &clk));
        {
            StepScope step(&prof, Phase::Decode, 24, nullptr, 1);
            {
                std::array<std::optional<StageScope>, kMaxStackDepth + 4u> scopes;
                for (auto &s : scopes) s.emplace(&prof, Stage::Norm, nullptr);
                CHECK(prof.stack_overflows() == 4u);
            }
            CHECK(step.finish());
        }
        const BucketStats &b = prof.bucket(Phase::Decode, 24, 1);
        CHECK(b.host_steps == 0u);
        CHECK(b.incomplete_steps == 1u);
        CHECK(prof.incomplete_steps() == 1u);
        prof.shutdown();
    }
    {
        FakeClock clk;
        clk.ticks = {0};
        StepProfiler prof;
        CHECK(prof.init_host_only(&FakeClock::now, &clk));
        {
            StepScope step(&prof, Phase::Decode, 2, nullptr, 1);
            for (uint32_t i = 0; i < kMaxFrames + 3u; ++i)
                StageScope a(&prof, Stage::Norm);
            CHECK(prof.frame_overflows() == 3u);
            CHECK(step.finish());
        }
        const BucketStats &b = prof.bucket(Phase::Decode, 2, 1);
        CHECK(b.host_steps == 0u);
        CHECK(b.incomplete_steps == 1u);
        CHECK(prof.incomplete_steps() == 1u);
        prof.shutdown();
    }
    {
        FakeClock clk;
        FakeEventState evs;
        clk.ticks = {0, 1000, 2000, 3000};
        evs.gpu_deltas = {0.0, 0.0, 2.0, 0.0};
        evs.wall_bias_ms = -0.05;
        StepProfiler prof;
        CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
        {
            StepScope step(&prof, Phase::Decode, 32, nullptr, 1);
            { StageScope a(&prof, Stage::MoeRouted); }
            CHECK(step.finish());
        }
        const BucketStats &b = prof.bucket(Phase::Decode, 32, 1);
        CHECK(b.gpu_steps == 1u);
        CHECK_NEAR(b.gpu_gap_ms, 0.0, 1e-9);
        CHECK(prof.gpu_neg_clamps() >= 1u);
        prof.shutdown();
        CHECK(evs.destroy_calls == evs.create_calls);
    }
    {
        FakeClock clk;
        FakeEventState evs;
        clk.ticks = {0, 1000, 2000};
        StepProfiler prof;
        CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
        {
            StepScope step(&prof, Phase::Decode, 40, nullptr, 1);
            StageScope a(&prof, Stage::Draft);
        }
        CHECK(!prof.is_active_on_this_thread());
        CHECK(evs.sync_calls == 0u);
        CHECK(prof.bucket(Phase::Decode, 40, 1).host_steps == 0u);

        clk.ticks = {0, 1000, 3000, 4000};
        clk.idx = 0;
        {
            StepScope step(&prof, Phase::Decode, 40, nullptr, 1);
            { StageScope a(&prof, Stage::Draft); }
            CHECK(step.finish());
        }
        CHECK(prof.bucket(Phase::Decode, 40, 1).host_steps == 1u);
        CHECK(evs.sync_calls == 1u);
        prof.shutdown();
        prof.shutdown();
        CHECK(evs.destroy_calls == evs.create_calls);
    }
}

void test_capture_suppress_guard() {
    FakeClock clk;
    FakeEventState evs;
    clk.ticks = {0, 1000, 3000, 4000};
    StepProfiler prof;
    CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
    {
        StepScope step(&prof, Phase::Decode, 1, nullptr, 1);
        const uint32_t rec_before = evs.record_calls;
        {
            CaptureSuppressGuard cap(&prof);
            StageScope a(&prof, Stage::AttnMla);
        }
        CHECK(evs.record_calls == rec_before);
        CHECK(step.finish());
    }
    const BucketStats &b = prof.bucket(Phase::Decode, 1, 1);
    CHECK(b.host_steps == 1u);
    CHECK(b.host_stage_ns[size_t(Stage::AttnMla)] == 2000ULL);
    CHECK(b.suppressed_frames == 1u);
    CHECK(b.gpu_steps == 1u);
    // Root events still recorded; suppressed child contributes 0 GPU ms.
    CHECK_NEAR(b.gpu_wall_ms, 0.0, 1e-9);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::AttnMla)], 0.0, 1e-9);
    prof.shutdown();
    CHECK(evs.destroy_calls == evs.create_calls);
}

void test_worker_thread_isolation_and_lane_attach() {
    FakeClock clk;
    FakeEventState evs;
    clk.ticks = {0, 1'000'000, 2'000'000, 3'000'000, 4'000'000, 5'000'000};
    evs.gpu_deltas = {0.0, 0.5, 1.0, 0.25, 0.5, 0.25};
    StepProfiler prof;
    CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
    {
        StepScope step(&prof, Phase::Decode, 8, reinterpret_cast<void *>(0xA), 2);
        CHECK(prof.is_active_on_this_thread());
        const uint64_t clk_before = clk.calls;
        const uint32_t rec_before = evs.record_calls;
        bool worker_active = true;
        std::thread worker([&] {
            worker_active = prof.is_active_on_this_thread();
            StageScope s(&prof, Stage::Collectives, reinterpret_cast<void *>(0xB));
        });
        worker.join();
        CHECK(!worker_active);
        CHECK(clk.calls == clk_before);
        CHECK(evs.record_calls == rec_before);

        // LaneScope is the explicit dual-stream attach: B lane stage lands in the same step.
        {
            StageScope a_norm(&prof, Stage::Norm, reinterpret_cast<void *>(0xA));
            std::thread lane([&] {
                CHECK(!prof.is_active_on_this_thread());
                LaneScope attach(&prof);
                CHECK(prof.is_active_on_this_thread());
                StageScope b_collect(&prof, Stage::Collectives, reinterpret_cast<void *>(0xB));
            });
            lane.join();
        }
        CHECK(prof.is_active_on_this_thread());
        CHECK(step.finish());
    }
    const BucketStats &b = prof.bucket(Phase::Decode, 8, 2);
    CHECK(b.host_steps == 1u);
    CHECK(b.gpu_steps == 1u);
    CHECK(b.host_stage_ns[size_t(Stage::Norm)] == 3'000'000ULL);
    CHECK(b.host_stage_ns[size_t(Stage::Collectives)] == 1'000'000ULL);
    CHECK(b.host_overlap_ns == 1'000'000ULL);
    CHECK(b.host_gap_ns == 2'000'000ULL);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::Norm)], 1.75, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::Collectives)], 0.25, 1e-5);
    CHECK_NEAR(b.gpu_wall_ms, 2.5, 1e-5);
    CHECK_NEAR(b.gpu_overlap_ms, 0.25, 1e-5);
    CHECK_NEAR(b.gpu_gap_ms, 0.75, 1e-5);
    // Event records: start(A), Norm(A), Collectives enter(B), Collectives exit(B),
    // Norm exit(A), end(A).
    CHECK(evs.stream_count == 6u);
    CHECK(evs.streams[2] == reinterpret_cast<void *>(0xB));
    CHECK(evs.streams[3] == reinterpret_cast<void *>(0xB));
    CHECK(evs.streams[4] == reinterpret_cast<void *>(0xA));
    CHECK(evs.streams[5] == reinterpret_cast<void *>(0xA));
    prof.shutdown();
    CHECK(evs.destroy_calls == evs.create_calls);
}

void test_concurrent_lane_frames() {
    struct AtomicClock {
        std::atomic<uint64_t> t{0};
        static uint64_t now(void *ctx) noexcept {
            auto *self = static_cast<AtomicClock *>(ctx);
            return self->t.fetch_add(1000, std::memory_order_relaxed);
        }
    };
    AtomicClock clk;
    FakeEventState evs;
    evs.gpu_deltas.assign(1024, 0.001);
    StepProfiler prof;
    CHECK(prof.init(evs.ops(), &AtomicClock::now, &clk));
    {
        StepScope step(&prof, Phase::Decode, 16, reinterpret_cast<void *>(0x10), 4);
        auto work = [&](void *stream) {
            LaneScope attach(&prof);
            for (int i = 0; i < 50; ++i) {
                StageScope a(&prof, Stage::Norm, stream);
                StageScope b(&prof, Stage::Collectives, stream);
            }
        };
        std::thread a([&] { work(reinterpret_cast<void *>(0xA)); });
        std::thread b([&] { work(reinterpret_cast<void *>(0xB)); });
        a.join();
        b.join();
        CHECK(step.finish());
    }
    const BucketStats &bs = prof.bucket(Phase::Decode, 16, 4);
    CHECK(bs.host_steps == 1u);
    CHECK(bs.gpu_steps == 1u);
    CHECK(bs.gpu_unavailable == 0u);
    CHECK(prof.gpu_errors() == 0u);
    CHECK(prof.gpu_pool_overflows() == 0u);
    CHECK(bs.host_stage_ns[size_t(Stage::Norm)] > 0ull);
    CHECK(bs.host_stage_ns[size_t(Stage::Collectives)] > 0ull);
    CHECK(bs.gpu_stage_ms[size_t(Stage::Norm)] > 0.0);
    CHECK(bs.gpu_stage_ms[size_t(Stage::Collectives)] > 0.0);
    // Interval conservation: cumulative work = union + overlap and
    // wall = union + gap, so work + gap == wall + overlap exactly.
    const uint64_t work = bs.host_stage_ns[size_t(Stage::Norm)] +
                          bs.host_stage_ns[size_t(Stage::Collectives)];
    CHECK(work + bs.host_gap_ns == bs.host_wall_ns + bs.host_overlap_ns);
    CHECK(bs.host_gap_ns <= bs.host_wall_ns);
    CHECK(bs.host_overlap_ns <= work);
    prof.shutdown();
    CHECK(evs.destroy_calls == evs.create_calls);
}

void test_multi_bucket_and_409647_prefill() {
    FakeClock clk;
    clk.last = 0;
    StepProfiler prof;
    CHECK(prof.init_host_only(&FakeClock::now, &clk));
    for (uint32_t m : {1u, 8u, 9u, 24u, 32u, 40u}) {
        StepScope step(&prof, Phase::Decode, m, nullptr, m == 9u ? 2u : 1u);
        { StageScope s(&prof, Stage::MoeRouted); }
        CHECK(step.finish());
    }
    uint32_t remaining = 409647u;
    while (remaining > 0u) {
        const uint32_t chunk = remaining > 8192u ? 8192u : remaining;
        StepScope step(&prof, Phase::Prefill, chunk, nullptr, 1);
        { StageScope s(&prof, Stage::AttnMla); }
        CHECK(step.finish());
        remaining -= chunk;
    }
    for (uint32_t m : {1u, 8u, 9u, 24u, 32u, 40u}) {
        const uint32_t s = m == 9u ? 2u : 1u;
        CHECK(prof.bucket(Phase::Decode, m, s).host_steps == 1u);
    }
    CHECK(prof.bucket(Phase::Decode, 9, 1).host_steps == 0u);
    CHECK(prof.bucket(Phase::Prefill, 8192, 1).host_steps == 50u);
    CHECK(prof.bucket(Phase::Prefill, 64, 1).host_steps == 1u);
    CHECK(prof.bucket(Phase::Prefill, 8, 1).host_steps == 0u);
    prof.shutdown();
}

void test_union_overlap_reports_missing_time() {
    ScriptedAtomicClock clk;
    clk.ticks = {0, 1'000'000, 3'000'000, 5'000'000, 7'000'000, 10'000'000};
    clk.count = 6;
    FakeEventState evs;
    evs.gpu_deltas = {0.0, 1.0, 2.0, 2.0, 2.0, 3.0};
    StepProfiler prof;
    CHECK(prof.init(evs.ops(), &ScriptedAtomicClock::now, &clk));
    Gate a_started, b_started, a_done;
    {
        StepScope step(&prof, Phase::Decode, 8, reinterpret_cast<void *>(0xA), 2);
        std::thread ta([&] {
            LaneScope attach(&prof);
            {
                StageScope a(&prof, Stage::AttnMla, reinterpret_cast<void *>(0xA));
                a_started.signal();
                b_started.wait();
            }
            a_done.signal();
        });
        std::thread tb([&] {
            LaneScope attach(&prof);
            a_started.wait();
            {
                StageScope b(&prof, Stage::AttnMla, reinterpret_cast<void *>(0xB));
                b_started.signal();
                a_done.wait();
            }
        });
        ta.join();
        tb.join();
        CHECK(step.finish());
    }
    const BucketStats &b = prof.bucket(Phase::Decode, 8, 2);
    CHECK(b.host_steps == 1u && b.gpu_steps == 1u);
    CHECK(b.host_wall_ns == 10'000'000ULL);
    CHECK(b.host_stage_ns[size_t(Stage::AttnMla)] == 8'000'000ULL);
    CHECK(b.host_gap_ns == 4'000'000ULL);
    CHECK(b.host_overlap_ns == 2'000'000ULL);
    CHECK(b.host_stage_ns[size_t(Stage::AttnMla)] + b.host_gap_ns ==
          b.host_wall_ns + b.host_overlap_ns);
    CHECK_NEAR(b.gpu_wall_ms, 10.0, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::AttnMla)], 8.0, 1e-5);
    CHECK_NEAR(b.gpu_gap_ms, 4.0, 1e-5);
    CHECK_NEAR(b.gpu_overlap_ms, 2.0, 1e-5);
    CHECK(prof.host_neg_clamps() == 0u && prof.gpu_neg_clamps() == 0u);
    std::string line;
    prof.emit_summary_to([&](const char *l) { line.append(l); }, 128, true);
    CHECK(line.find("unaccounted_gap_ms=4.000 overlap_ms=2.000") != std::string::npos);
    prof.shutdown();
    CHECK(evs.destroy_calls == evs.create_calls);
}

void test_dual_prefill_stage_multiplicity_fits_pool() {
    struct IncreasingClock {
        std::atomic<uint64_t> t{0};
        static uint64_t now(void *ctx) noexcept {
            return static_cast<IncreasingClock *>(ctx)->t.fetch_add(1000,
                                                                    std::memory_order_relaxed);
        }
    };
    IncreasingClock clk;
    FakeEventState evs;
    StepProfiler prof;
    CHECK(prof.init(evs.ops(), &IncreasingClock::now, &clk));
    {
        StepScope step(&prof, Phase::Prefill, 8192, reinterpret_cast<void *>(0xA), 1);
        auto lane = [&](void *stream) {
            LaneScope attach(&prof);
            for (int layer = 0; layer < 40; ++layer) {
                const bool idx_src = layer == 2 || layer == 8 || layer == 14 || layer == 20 ||
                                     layer == 24 || layer == 28 || layer == 32 || layer == 36;
                const bool kv_src = layer == 2 || layer == 8 || layer == 14 || layer == 20;
                const bool engram = layer == 1 || layer == 14;
                if (engram) {
                    StageScope eng(&prof, Stage::Engram, stream);
                    for (int chunk = 0; chunk < 16; ++chunk)
                        StageScope coll(&prof, Stage::Collectives, stream);
                }
                {
                    StageScope stage(&prof, Stage::AttnMla, stream);
                    {
                        StageScope norm(&prof, Stage::Norm, stream);
                        { StageScope ag(&prof, Stage::Collectives, stream); }
                        {
                            StageScope attn(&prof, Stage::AttnMla, stream);
                            if (idx_src) { StageScope iq(&prof, Stage::Index, stream); }
                            { StageScope col0(&prof, Stage::Collectives, stream); }
                            if (kv_src) {
                                if (layer == 20) {
                                    StageScope comp(&prof, Stage::Collectives, stream);
                                } else {
                                    StageScope comp0(&prof, Stage::Collectives, stream);
                                    StageScope comp1(&prof, Stage::Collectives, stream);
                                }
                            }
                            if (idx_src) {
                                StageScope queries(&prof, Stage::Index, stream);
                                if (kv_src) { StageScope key(&prof, Stage::Index, stream); }
                                if (layer == 20) {
                                    for (int chunk = 0; chunk < 5; ++chunk)
                                        StageScope dist(&prof, Stage::Collectives, stream);
                                } else if (kv_src) {
                                    StageScope dist(&prof, Stage::Collectives, stream);
                                }
                            }
                            { StageScope col1(&prof, Stage::Collectives, stream); }
                        }
                    }
                    { StageScope post(&prof, Stage::Norm, stream); }
                }
                {
                    StageScope stage(&prof, Stage::MoeRouted, stream);
                    {
                        StageScope norm(&prof, Stage::Norm, stream);
                        { StageScope ag(&prof, Stage::Collectives, stream); }
                    }
                    {
                        StageScope route_prof(&prof, Stage::MoeRoute, stream);
                        { StageScope ag(&prof, Stage::Collectives, stream); }
                        { StageScope col0(&prof, Stage::Collectives, stream); }
                        { StageScope route_call(&prof, Stage::MoeRoute, stream); }
                        { StageScope routed(&prof, Stage::MoeRouted, stream); }
                        { StageScope col1(&prof, Stage::Collectives, stream); }
                    }
                    { StageScope post(&prof, Stage::Norm, stream); }
                }
            }
        };
        std::thread a([&] { lane(reinterpret_cast<void *>(0xA)); });
        std::thread b([&] { lane(reinterpret_cast<void *>(0xB)); });
        a.join();
        b.join();
        CHECK(step.finish());
    }
    const BucketStats &bs = prof.bucket(Phase::Prefill, 8192, 1);
    CHECK(bs.host_steps == 1u && bs.gpu_steps == 1u);
    CHECK(bs.gpu_unavailable == 0u);
    CHECK(prof.gpu_pool_overflows() == 0u);
    CHECK(prof.frame_overflows() == 0u);
    CHECK(prof.stack_overflows() == 0u);
    CHECK(prof.gpu_errors() == 0u);
    CHECK(evs.sync_calls == 1u);
    CHECK(bs.host_stage_ns[size_t(Stage::AttnMla)] > 0u);
    CHECK(bs.host_stage_ns[size_t(Stage::MoeRouted)] > 0u);
    prof.shutdown();
    CHECK(evs.destroy_calls == evs.create_calls);
}

void test_capture_suppresses_execution_counters() {
    FakeClock clk;
    FakeEventState evs;
    clk.ticks = {0, 1000, 2000, 3000};
    evs.gpu_deltas = {0.0, 1.0};
    StepProfiler prof;
    CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
    {
        StepScope step(&prof, Phase::Decode, 1, nullptr, 1);
        {
            CaptureSuppressGuard cap(&prof);
            prof.note_graph_capture();
            prof.note_moe_route_api_dispatch();
            prof.note_moe_route_api_dispatch();
            prof.note_moe_shared_api_dispatch();
            StageScope inner(&prof, Stage::Norm, nullptr);
        }
        prof.note_graph_replay();
        prof.note_moe_route_api_dispatch();
        prof.note_moe_shared_api_dispatch();
        CHECK(step.finish());
    }
    const BucketStats &b = prof.bucket(Phase::Decode, 1, 1);
    CHECK(b.graph_captures == 1u && b.graph_replays == 1u);
    CHECK(b.moe_route_api_dispatch == 1u && b.moe_shared_api_dispatch == 1u);
    CHECK(b.suppressed_frames == 1u);
    prof.shutdown();
    CHECK(evs.destroy_calls == evs.create_calls);
}

void test_device_wait_separate_from_collectives() {
    FakeClock clk;
    FakeEventState evs;
    clk.ticks = {0, 1'000'000, 2'000'000, 3'000'000, 4'000'000, 5'000'000};
    evs.gpu_deltas = {0.0, 0.5, 0.5, 1.0, 0.5, 1.5};
    StepProfiler prof;
    CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
    {
        StepScope step(&prof, Phase::Decode, 8, reinterpret_cast<void *>(0x8), 1);
        {
            StageScope coll(&prof, Stage::Collectives, reinterpret_cast<void *>(0x8));
        }
        {
            StageScope wait(&prof, Stage::DeviceWait, reinterpret_cast<void *>(0x8));
        }
        CHECK(step.finish());
    }
    const BucketStats &b = prof.bucket(Phase::Decode, 8, 1);
    CHECK(b.host_steps == 1u && b.gpu_steps == 1u);
    CHECK(b.host_stage_ns[size_t(Stage::Collectives)] == 1'000'000ULL);
    CHECK(b.host_stage_ns[size_t(Stage::DeviceWait)] == 1'000'000ULL);
    CHECK(b.host_gap_ns == 3'000'000ULL);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::Collectives)], 0.5, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::DeviceWait)], 0.5, 1e-5);
    CHECK_NEAR(b.gpu_wall_ms, 4.0, 1e-5);
    CHECK_NEAR(b.gpu_gap_ms, 3.0, 1e-5);
    std::string out;
    prof.emit_summary_to([&](const char *l) { out.append(l); }, 128, true);
    CHECK(out.find("collectives_ms=1.000 device_wait_ms=1.000") != std::string::npos);
    CHECK(out.find("overlap_ms=0.000") != std::string::npos);
    prof.shutdown();
    CHECK(evs.destroy_calls == evs.create_calls);
}

void test_runtime_commit_propagates_sync_failure() {
    enum class CommitStatus { Ok, Hip };
    for (bool fail : {true, false}) {
        FakeClock clk;
        FakeEventState evs;
        clk.ticks = {0, 1000, 2000, 3000};
        evs.fail_sync = fail;
        StepProfiler prof;
        CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
        {
            StepScope step(&prof, Phase::Prefill, 512, nullptr, 4);
            { StageScope a(&prof, Stage::AttnMla); }
            const CommitStatus st = commit_step(step, Phase::Prefill, 512, 4,
                                                CommitStatus::Ok, CommitStatus::Hip);
            CHECK(st == (fail ? CommitStatus::Hip : CommitStatus::Ok));
        }
        const BucketStats &b = prof.bucket(Phase::Prefill, 512, 4);
        CHECK(b.host_steps == (fail ? 0u : 1u));
        CHECK(b.host_wall_ns == (fail ? 0u : 3000ULL));
        CHECK(b.host_stage_ns[size_t(Stage::AttnMla)] == (fail ? 0u : 1000ULL));
        CHECK(b.host_gap_ns == (fail ? 0u : 2000ULL));
        CHECK(evs.sync_calls == 1u);
        CHECK(b.gpu_steps == (fail ? 0u : 1u));
        CHECK(b.gpu_unavailable == (fail ? 1u : 0u));
        CHECK(b.incomplete_steps == (fail ? 1u : 0u));
        CHECK(prof.incomplete_steps() == (fail ? 1u : 0u));
        CHECK(prof.gpu_errors() == (fail ? 1u : 0u));
        CHECK(prof.host_neg_clamps() == 0u && prof.gpu_neg_clamps() == 0u);
        prof.shutdown();
        CHECK(evs.destroy_calls == evs.create_calls);
    }
}

void test_failed_sync_rejects_host_and_clears_pending() {
    enum class CommitStatus { Ok, Hip };
    FakeClock clk;
    FakeEventState evs;
    clk.ticks = {0, 1000, 2000, 3000};
    evs.fail_sync = true;
    StepProfiler prof;
    CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
    {
        StepScope step(&prof, Phase::Prefill, 512, nullptr, 4);
        { StageScope a(&prof, Stage::AttnMla); }
        prof.note_graph_capture();
        prof.note_moe_route_api_dispatch();
        prof.note_moe_shared_api_dispatch();
        GraphProperties props{};
        props.route_api_dispatch = 1u;
        props.shared_api_dispatch = 1u;
        props.observable = true;
        prof.note_graph_replay(props);
        const CommitStatus st = commit_step(step, Phase::Prefill, 512, 4,
                                            CommitStatus::Ok, CommitStatus::Hip);
        CHECK(st == CommitStatus::Hip);
    }
    const BucketStats &b = prof.bucket(Phase::Prefill, 512, 4);
    CHECK(b.host_steps == 0u && b.gpu_steps == 0u);
    CHECK(b.gpu_unavailable == 1u && b.incomplete_steps == 1u);
    CHECK(b.host_wall_ns == 0u && b.host_stage_ns[size_t(Stage::AttnMla)] == 0u);
    CHECK(b.graph_captures == 0u && b.graph_replays == 0u);
    CHECK(b.moe_route_api_dispatch == 0u && b.moe_shared_api_dispatch == 0u);
    CHECK(b.suppressed_frames == 0u && b.fusion_unobservable == 0u);
    CHECK(prof.incomplete_steps() == 1u);
    CHECK(prof.gpu_errors() == 1u);
    CHECK(prof.host_neg_clamps() == 0u && prof.gpu_neg_clamps() == 0u);
    CHECK(evs.sync_calls == 1u);
    std::string failed_out;
    prof.emit_summary_to([&](const char *line) { failed_out.append(line); }, 128, false);
    CHECK(failed_out.find("step_wall_ms") == std::string::npos);
    CHECK(failed_out.find("clock=host") == std::string::npos);
    CHECK(failed_out.find("incomplete_steps=1") != std::string::npos);

    evs.fail_sync = false;
    clk.ticks = {0, 1000, 3000, 4000};
    clk.idx = 0;
    clk.last = 0;
    {
        StepScope step(&prof, Phase::Prefill, 512, nullptr, 4);
        { StageScope a(&prof, Stage::Index); }
        CHECK(step.finish());
    }
    CHECK(b.host_steps == 1u && b.gpu_steps == 1u && b.incomplete_steps == 1u);
    CHECK(b.host_wall_ns == 4000u);
    CHECK(b.host_stage_ns[size_t(Stage::Index)] == 2000u);
    CHECK(b.host_gap_ns == 2000u);
    CHECK(b.graph_captures == 0u && b.graph_replays == 0u);
    CHECK(b.moe_route_api_dispatch == 0u && b.moe_shared_api_dispatch == 0u);
    CHECK(prof.incomplete_steps() == 1u);
    CHECK(prof.gpu_errors() == 1u);
    CHECK(evs.sync_calls == 2u);
    prof.shutdown();
    CHECK(evs.destroy_calls == evs.create_calls);
}

void test_unfinished_stage_commit_is_controlled_failure() {
    // An open stage aborts commit and its later destructor is inert across a new step.
    enum class CommitStatus { Ok, Hip };
    FakeClock clk;
    FakeEventState evs;
    clk.ticks = {0, 1000, 2000, 3000, 4000, 5000, 6000, 7000};
    StepProfiler prof;
    CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
    std::optional<StageScope> stale;
    {
        StepScope bad(&prof, Phase::Prefill, 512, reinterpret_cast<void *>(0x5), 4);
        stale.emplace(&prof, Stage::AttnMla, reinterpret_cast<void *>(0x5));
        CHECK(prof.is_active_on_this_thread());
        CHECK(commit_step(bad, Phase::Prefill, 512, 4, CommitStatus::Ok, CommitStatus::Hip) ==
              CommitStatus::Hip);
        CHECK(!prof.is_active_on_this_thread());
        const BucketStats &badb = prof.bucket(Phase::Prefill, 512, 4);
        CHECK(badb.host_steps == 0u && badb.gpu_steps == 0u);
        CHECK(badb.gpu_unavailable == 1u && badb.incomplete_steps == 1u);
        CHECK(prof.incomplete_steps() == 1u);
        CHECK(prof.unfinished_scopes() == 1u && prof.stale_scopes() == 0u);
        CHECK(prof.host_neg_clamps() == 0u && prof.gpu_neg_clamps() == 0u);
        CHECK(prof.gpu_errors() == 0u);
        CHECK(evs.sync_calls == 0u && evs.record_calls == 2u);

        {
            StepScope good(&prof, Phase::Decode, 8, reinterpret_cast<void *>(0x6), 2);
            { StageScope g(&prof, Stage::Index, reinterpret_cast<void *>(0x6)); }
            const uint32_t rec_before_stale = evs.record_calls;
            stale.reset();
            CHECK(evs.record_calls == rec_before_stale);
            CHECK(prof.stale_scopes() == 1u);
            { StageScope g2(&prof, Stage::MoeRouted, reinterpret_cast<void *>(0x6)); }
            CHECK(good.finish());
        }
        const BucketStats &goodb = prof.bucket(Phase::Decode, 8, 2);
        CHECK(goodb.host_steps == 1u && goodb.gpu_steps == 1u);
        CHECK(goodb.incomplete_steps == 0u && goodb.gpu_unavailable == 0u);
        CHECK(goodb.host_wall_ns == 5000u);
        CHECK(goodb.host_stage_ns[size_t(Stage::Index)] == 1000u);
        CHECK(goodb.host_stage_ns[size_t(Stage::MoeRouted)] == 1000u);
        CHECK(goodb.host_gap_ns == 3000u);
        CHECK(prof.incomplete_steps() == 1u && prof.unfinished_scopes() == 1u);
        CHECK(prof.stale_scopes() == 1u);
        CHECK(prof.host_neg_clamps() == 0u && prof.gpu_neg_clamps() == 0u);
        CHECK(evs.sync_calls == 1u && evs.record_calls == 8u);
    }
    {
        FakeClock clk2;
        clk2.ticks = {0, 1000, 2000, 3000};
        StepProfiler p2;
        CHECK(p2.init_host_only(&FakeClock::now, &clk2));
        std::optional<StepScope> step;
        std::optional<StageScope> abandoned;
        step.emplace(&p2, Phase::Decode, 4, nullptr, 1);
        abandoned.emplace(&p2, Stage::Norm, nullptr);
        step.reset();
        CHECK(p2.unfinished_scopes() == 1u && p2.stale_scopes() == 0u);
        CHECK(clk2.calls == 2u);
        abandoned.reset();
        CHECK(p2.unfinished_scopes() == 1u && p2.stale_scopes() == 1u);
        CHECK(clk2.calls == 2u);
        CHECK(p2.bucket(Phase::Decode, 4, 1).host_steps == 0u);
        p2.shutdown();
    }
    prof.shutdown();
    CHECK(evs.destroy_calls == evs.create_calls);
}

void test_single_and_multi_run_index_attribution_equivalent() {
    struct Result {
        uint64_t attn_ns;
        uint64_t index_ns;
        uint64_t gap_ns;
        double gpu_attn_ms;
        double gpu_index_ms;
        double gpu_gap_ms;
    };
    // Both runtime paths wrap key projection+norm+key RoPE and index queries in
    // Stage::Index: single-run inside do_attention_layer and batched inside
    // compress_batch. The identical scripted spans must attribute identically.
    auto run = [](bool /*multi_run*/, Result &r) {
        FakeClock clk;
        FakeEventState evs;
        clk.ticks = {0, 1'000'000, 2'000'000, 4'000'000, 5'000'000, 7'000'000, 10'000'000,
                     12'000'000};
        evs.gpu_deltas = {0.0, 1.0, 1.0, 2.0, 1.0, 2.0, 3.0, 2.0};
        StepProfiler prof;
        CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
        {
            StepScope step(&prof, Phase::Prefill, 512, reinterpret_cast<void *>(0x5), 1);
            {
                StageScope attn(&prof, Stage::AttnMla, reinterpret_cast<void *>(0x5));
                { StageScope key(&prof, Stage::Index, reinterpret_cast<void *>(0x5)); }
                { StageScope queries(&prof, Stage::Index, reinterpret_cast<void *>(0x5)); }
            }
            CHECK(step.finish());
        }
        const BucketStats &b = prof.bucket(Phase::Prefill, 512, 1);
        r = {b.host_stage_ns[size_t(Stage::AttnMla)],
             b.host_stage_ns[size_t(Stage::Index)], b.host_gap_ns,
             b.gpu_stage_ms[size_t(Stage::AttnMla)],
             b.gpu_stage_ms[size_t(Stage::Index)], b.gpu_gap_ms};
        prof.shutdown();
        CHECK(evs.destroy_calls == evs.create_calls);
    };
    Result single{}, multi{};
    run(false, single);
    run(true, multi);
    CHECK(single.attn_ns == 5'000'000ULL);
    CHECK(single.index_ns == 4'000'000ULL);
    CHECK(single.gap_ns == 3'000'000ULL);
    CHECK_NEAR(single.gpu_attn_ms, 5.0, 1e-5);
    CHECK_NEAR(single.gpu_index_ms, 4.0, 1e-5);
    CHECK_NEAR(single.gpu_gap_ms, 3.0, 1e-5);
    CHECK(multi.attn_ns == single.attn_ns);
    CHECK(multi.index_ns == single.index_ns);
    CHECK(multi.gap_ns == single.gap_ns);
    CHECK_NEAR(multi.gpu_attn_ms, single.gpu_attn_ms, 1e-9);
    CHECK_NEAR(multi.gpu_index_ms, single.gpu_index_ms, 1e-9);
    CHECK_NEAR(multi.gpu_gap_ms, single.gpu_gap_ms, 1e-9);
}

void test_supported_ordered_prefill_overflow_rejects_sample() {
    // Eight 128-row ordered prefill slots need at least 4,480 stage scopes.
    FakeClock clk;
    clk.ticks = {0};
    StepProfiler prof;
    CHECK(prof.init_host_only(&FakeClock::now, &clk));
    {
        StepScope step(&prof, Phase::Prefill, 8192, nullptr, 8);
        for (uint32_t i = 0; i < 4480u; ++i) {
            StageScope s(&prof, Stage::MoeRouted);
        }
        CHECK(step.finish());
    }
    const BucketStats &rejected = prof.bucket(Phase::Prefill, 8192, 8);
    CHECK(rejected.host_steps == 0u && rejected.gpu_steps == 0u);
    CHECK(rejected.gpu_unavailable == 0u && rejected.incomplete_steps == 1u);
    CHECK(prof.incomplete_steps() == 1u);
    CHECK(prof.frame_overflows() == 4480u - kMaxFrames);
    CHECK(prof.stack_overflows() == 0u && prof.gpu_pool_overflows() == 0u);
    CHECK(prof.host_neg_clamps() == 0u && prof.gpu_neg_clamps() == 0u);
    std::string rejected_out;
    prof.emit_summary_to([&](const char *line) { rejected_out.append(line); }, 128, false);
    CHECK(rejected_out.find("incomplete_steps=1") != std::string::npos);
    CHECK(rejected_out.find("step_wall_ms") == std::string::npos);

    clk.ticks = {0, 1'000'000, 2'000'000, 3'000'000};
    clk.idx = 0;
    clk.last = 0;
    {
        StepScope step(&prof, Phase::Prefill, 8192, nullptr, 8);
        { StageScope s(&prof, Stage::MoeRouted); }
        CHECK(step.finish());
    }
    const BucketStats &b = prof.bucket(Phase::Prefill, 8192, 8);
    CHECK(b.host_steps == 1u && b.incomplete_steps == 1u);
    CHECK(b.host_wall_ns == 3'000'000ULL);
    CHECK(b.host_stage_ns[size_t(Stage::MoeRouted)] == 1'000'000ULL);
    CHECK(b.host_gap_ns == 2'000'000ULL);
    CHECK(prof.incomplete_steps() == 1u);
    prof.shutdown();
}

void test_supported_dual_lane_overflow_rejects_sample() {
    // Supported non-grouped dual-lane shape: 2 x 2,400 routed scopes alone.
    struct IncreasingClock {
        std::atomic<uint64_t> t{0};
        static uint64_t now(void *ctx) noexcept {
            return static_cast<IncreasingClock *>(ctx)->t.fetch_add(1000,
                                                                    std::memory_order_relaxed);
        }
    };
    IncreasingClock clk;
    FakeEventState evs;
    StepProfiler prof;
    CHECK(prof.init(evs.ops(), &IncreasingClock::now, &clk));
    {
        StepScope step(&prof, Phase::Prefill, 8192, reinterpret_cast<void *>(0xA), 2);
        auto lane = [&](void *stream) {
            LaneScope attach(&prof);
            for (uint32_t i = 0; i < 2400u; ++i) {
                StageScope s(&prof, Stage::MoeRouted, stream);
            }
        };
        std::thread a([&] { lane(reinterpret_cast<void *>(0xA)); });
        std::thread b([&] { lane(reinterpret_cast<void *>(0xB)); });
        a.join();
        b.join();
        CHECK(step.finish());
    }
    const BucketStats &b = prof.bucket(Phase::Prefill, 8192, 2);
    CHECK(b.host_steps == 0u && b.gpu_steps == 0u);
    CHECK(b.gpu_unavailable == 1u && b.incomplete_steps == 1u);
    CHECK(prof.incomplete_steps() == 1u);
    CHECK(prof.frame_overflows() == 4800u - kMaxFrames);
    CHECK(prof.stack_overflows() == 0u);
    CHECK(prof.gpu_pool_overflows() >= 1u);
    CHECK(prof.gpu_errors() == 0u);
    CHECK(evs.sync_calls == 0u);
    prof.shutdown();
    CHECK(evs.destroy_calls == evs.create_calls);
}

void test_event_pool_overflow_without_frame_overflow_rejects_sample() {
    // Exactly kMaxFrames frames stay within the frame cap but exhaust the end-event pool.
    FakeClock clk;
    FakeEventState evs;
    clk.ticks = {0};
    StepProfiler prof;
    CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
    {
        StepScope step(&prof, Phase::Prefill, 4096, reinterpret_cast<void *>(0x1), 1);
        for (uint32_t i = 0; i < kMaxFrames; ++i) {
            StageScope s(&prof, Stage::Norm, reinterpret_cast<void *>(0x1));
        }
        CHECK(step.finish());
    }
    const BucketStats &b = prof.bucket(Phase::Prefill, 4096, 1);
    CHECK(b.host_steps == 0u && b.gpu_steps == 0u);
    CHECK(b.gpu_unavailable == 1u && b.incomplete_steps == 1u);
    CHECK(prof.incomplete_steps() == 1u);
    CHECK(prof.frame_overflows() == 0u);
    CHECK(prof.gpu_pool_overflows() >= 1u);
    CHECK(evs.sync_calls == 0u);
    CHECK(prof.gpu_errors() == 0u);
    prof.shutdown();
    CHECK(evs.destroy_calls == evs.create_calls);
}

void test_nested_overlapping_lanes_accounting() {
    ScriptedAtomicClock clk;
    clk.ticks = {0, 1'000'000, 2'000'000, 3'000'000, 4'000'000, 6'000'000, 8'000'000, 10'000'000};
    clk.count = 8;
    FakeEventState evs;
    evs.gpu_deltas = {0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0};
    StepProfiler prof;
    CHECK(prof.init(evs.ops(), &ScriptedAtomicClock::now, &clk));
    Gate a_root_started, b_root_started, a_root_done;
    {
        StepScope step(&prof, Phase::Decode, 8, reinterpret_cast<void *>(0xA), 2);
        std::thread ta([&] {
            LaneScope attach(&prof);
            {
                StageScope root(&prof, Stage::AttnMla, reinterpret_cast<void *>(0xA));
                {
                    StageScope nested(&prof, Stage::Index, reinterpret_cast<void *>(0xA));
                    a_root_started.signal();
                    b_root_started.wait();
                }
            }
            a_root_done.signal();
        });
        std::thread tb([&] {
            LaneScope attach(&prof);
            a_root_started.wait();
            {
                StageScope root(&prof, Stage::AttnMla, reinterpret_cast<void *>(0xB));
                b_root_started.signal();
                a_root_done.wait();
            }
        });
        ta.join();
        tb.join();
        CHECK(step.finish());
    }
    const BucketStats &b = prof.bucket(Phase::Decode, 8, 2);
    CHECK(b.host_steps == 1u && b.gpu_steps == 1u);
    CHECK(b.incomplete_steps == 0u && b.gpu_unavailable == 0u);
    CHECK(b.host_wall_ns == 10'000'000ULL);
    CHECK(b.host_stage_ns[size_t(Stage::AttnMla)] == 8'000'000ULL);
    CHECK(b.host_stage_ns[size_t(Stage::Index)] == 2'000'000ULL);
    CHECK(b.host_gap_ns == 3'000'000ULL);
    CHECK(b.host_overlap_ns == 3'000'000ULL);
    CHECK(b.host_stage_ns[size_t(Stage::AttnMla)] +
              b.host_stage_ns[size_t(Stage::Index)] + b.host_gap_ns ==
          b.host_wall_ns + b.host_overlap_ns);
    CHECK_NEAR(b.gpu_wall_ms, 10.0, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::AttnMla)], 8.0, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::Index)], 2.0, 1e-5);
    CHECK_NEAR(b.gpu_gap_ms, 3.0, 1e-5);
    CHECK_NEAR(b.gpu_overlap_ms, 3.0, 1e-5);
    CHECK(prof.host_neg_clamps() == 0u && prof.gpu_neg_clamps() == 0u);
    CHECK(evs.sync_calls == 1u);
    prof.shutdown();
    CHECK(evs.destroy_calls == evs.create_calls);
}

void test_capture_records_graph_properties_and_unobservable_replay() {
    FakeClock clk;
    FakeEventState evs;
    StepProfiler prof;
    CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
    uint64_t captured_route = 0, captured_shared = 0;
    {
        StepScope step(&prof, Phase::Decode, 1, reinterpret_cast<void *>(0x1), 1);
        {
            CaptureSuppressGuard cap(&prof);
            CHECK(cap.observable());
            prof.note_graph_capture();
            prof.note_moe_route_api_dispatch();
            prof.note_moe_route_api_dispatch();
            prof.note_moe_shared_api_dispatch();
            { StageScope inner(&prof, Stage::Norm, reinterpret_cast<void *>(0x1)); }
            captured_route = cap.route_api_dispatch();
            captured_shared = cap.shared_api_dispatch();
        }
        CHECK(captured_route == 2u && captured_shared == 1u);
        GraphProperties props{};
        props.route_api_dispatch = captured_route;
        props.shared_api_dispatch = captured_shared;
        props.observable = true;
        prof.note_graph_replay(props);
        CHECK(step.finish());
    }
    const BucketStats &b = prof.bucket(Phase::Decode, 1, 1);
    CHECK(b.host_steps == 1u && b.gpu_steps == 1u);
    CHECK(b.graph_captures == 1u && b.graph_replays == 1u);
    CHECK(b.moe_route_api_dispatch == 2u && b.moe_shared_api_dispatch == 1u);
    CHECK(b.suppressed_frames == 1u && b.fusion_unobservable == 0u);

    {
        StepScope step(&prof, Phase::Decode, 2, reinterpret_cast<void *>(0x2), 1);
        { StageScope inner(&prof, Stage::Norm, reinterpret_cast<void *>(0x2)); }
        prof.note_graph_replay(GraphProperties{});
        CHECK(step.finish());
    }
    const BucketStats &b2 = prof.bucket(Phase::Decode, 2, 1);
    CHECK(b2.host_steps == 1u && b2.gpu_steps == 1u);
    CHECK(b2.graph_replays == 1u);
    CHECK(b2.moe_route_api_dispatch == 0u && b2.moe_shared_api_dispatch == 0u);
    CHECK(b2.fusion_unobservable == 1u);

    {
        StepScope step(&prof, Phase::Decode, 8, reinterpret_cast<void *>(0x3), 1);
        { StageScope inner(&prof, Stage::Norm, reinterpret_cast<void *>(0x3)); }
        GraphProperties props{};
        props.shared_api_dispatch = 1u;
        props.observable = true;
        prof.note_graph_replay(props);
        CHECK(step.finish());
    }
    const BucketStats &b3 = prof.bucket(Phase::Decode, 8, 1);
    CHECK(b3.graph_replays == 1u);
    CHECK(b3.moe_route_api_dispatch == 0u && b3.moe_shared_api_dispatch == 1u);
    CHECK(b3.fusion_unobservable == 0u);

    std::string out;
    prof.emit_summary_to([&](const char *line) { out.append(line); }, 128, true);
    CHECK(out.find("fusion_unobservable=1") != std::string::npos);

    StepProfiler idle;
    CaptureSuppressGuard inactive(&idle);
    CHECK(!inactive.observable());
    CHECK(inactive.route_api_dispatch() == 0u && inactive.shared_api_dispatch() == 0u);
    prof.shutdown();
    CHECK(evs.destroy_calls == evs.create_calls);
}

void test_runtime_boundary_publication_after_cleanup_and_snapshot() {
    // Both successful exits in engine.cpp: run_step (host) and run_worker.
    for (int rank = 0; rank < 2; ++rank) {
        auto run = [&](bool forward_ok, bool image_ok, bool snapshot_ok) {
            FakeClock clk;
            FakeEventState evs;
            clk.ticks = {0, 1'000'000, 2'000'000, 3'000'000};
            evs.gpu_deltas = {0.0, 0.5, 1.0, 0.5};
            StepProfiler prof;
            CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
            bool ok = false;
            {
                StepScope step(&prof, Phase::Prefill, 512, reinterpret_cast<void *>(0x7), 2);
                {
                    StageScope s(&prof, Stage::MoeRouted, reinterpret_cast<void *>(0x7));
                }
                prof.note_graph_capture();
                prof.note_moe_route_api_dispatch();
                prof.note_moe_shared_api_dispatch();
                if (forward_ok) {
                    ok = seal_step(step, Phase::Prefill, 512, 2, true, false);
                }
                CHECK(prof.has_pending_publication() == ok);
            }
            if (ok) ok = image_ok;
            if (ok) ok = snapshot_ok;
            finish_publication(&prof, ok);
            const BucketStats &b = prof.bucket(Phase::Prefill, 512, 2);
            if (forward_ok && image_ok && snapshot_ok) {
                CHECK(b.host_steps == 1u && b.gpu_steps == 1u);
                CHECK(b.incomplete_steps == 0u && b.gpu_unavailable == 0u);
                CHECK(b.host_wall_ns == 3'000'000ULL);
                CHECK(b.host_stage_ns[size_t(Stage::MoeRouted)] == 1'000'000ULL);
                CHECK(b.host_gap_ns == 2'000'000ULL);
                CHECK_NEAR(b.gpu_wall_ms, 2.0, 1e-5);
                CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::MoeRouted)], 1.0, 1e-5);
                CHECK_NEAR(b.gpu_gap_ms, 1.0, 1e-5);
                CHECK(b.graph_captures == 1u && b.graph_replays == 0u);
                CHECK(b.moe_route_api_dispatch == 1u && b.moe_shared_api_dispatch == 1u);
                CHECK(b.gpu_graph_captures == 1u);
                CHECK(b.gpu_moe_route_api_dispatch == 1u);
                CHECK(b.gpu_moe_shared_api_dispatch == 1u);
                CHECK(evs.sync_calls == 1u);
            } else if (forward_ok) {
                CHECK(b.host_steps == 0u && b.gpu_steps == 0u);
                CHECK(b.incomplete_steps == 0u && b.gpu_unavailable == 0u);
                CHECK(b.graph_captures == 0u && b.graph_replays == 0u);
                CHECK(b.moe_route_api_dispatch == 0u && b.moe_shared_api_dispatch == 0u);
                CHECK(b.gpu_graph_captures == 0u && b.gpu_moe_route_api_dispatch == 0u);
                CHECK(evs.sync_calls == 1u); // finalized, but cleanup/snapshot failed
            } else {
                CHECK(b.host_steps == 0u && b.gpu_steps == 0u);
                CHECK(b.incomplete_steps == 0u && b.gpu_unavailable == 0u);
                CHECK(evs.sync_calls == 0u);
            }
            CHECK(!prof.has_pending_publication());
            prof.shutdown();
            CHECK(evs.destroy_calls == evs.create_calls);
        };
        run(false, true, true);
        run(true, false, true);
        run(true, true, false);
        run(true, true, true);
        {
            // End-event sync failure rejects both clocks and never stages a sample.
            FakeClock clk;
            FakeEventState evs;
            clk.ticks = {0, 1'000'000, 2'000'000, 3'000'000};
            evs.fail_sync = true;
            StepProfiler prof;
            CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
            bool sealed = true;
            {
                StepScope step(&prof, Phase::Decode, 8, reinterpret_cast<void *>(0x8), 1);
                sealed = seal_step(step, Phase::Decode, 8, 1, true, false);
            }
            CHECK(!sealed && !prof.has_pending_publication());
            finish_publication(&prof, sealed);
            const BucketStats &b = prof.bucket(Phase::Decode, 8, 1);
            CHECK(b.host_steps == 0u && b.gpu_steps == 0u);
            CHECK(b.gpu_unavailable == 1u && b.incomplete_steps == 1u);
            CHECK(prof.incomplete_steps() == 1u && prof.gpu_errors() == 1u);
            CHECK(evs.sync_calls == 1u);
            prof.shutdown();
            CHECK(evs.destroy_calls == evs.create_calls);
        }
    }
}

void test_stale_capture_guard_rejected_and_generation_isolated() {
    FakeClock clk;
    FakeEventState evs;
    StepProfiler prof;
    CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
    std::optional<CaptureSuppressGuard> old_guard;
    {
        StepScope bad(&prof, Phase::Decode, 1, reinterpret_cast<void *>(0x1), 1);
        old_guard.emplace(&prof);
        prof.note_graph_capture();
        prof.note_moe_shared_api_dispatch();
        CHECK(old_guard->observable());
        CHECK(!bad.finish()); // unfinished capture guard rejects the sample
        const BucketStats &bb = prof.bucket(Phase::Decode, 1, 1);
        CHECK(bb.host_steps == 0u && bb.gpu_steps == 0u);
        CHECK(bb.incomplete_steps == 1u && bb.gpu_unavailable == 1u);
        CHECK(prof.unfinished_scopes() == 1u && prof.stale_scopes() == 0u);
        CHECK(!prof.is_active_on_this_thread());
    }
    bool step_ok = false;
    auto capture_replay = [&](uint32_t m) {
        StepScope good(&prof, Phase::Decode, m, reinterpret_cast<void *>(0x2), 1);
        const uint32_t rec_before = evs.record_calls;
        uint64_t captured_route = 0, captured_shared = 0;
        {
            CaptureSuppressGuard cap(&prof);
            if (old_guard) {
                old_guard.reset(); // stale guard must not clear the new capture depth
                CHECK(prof.stale_scopes() == 1u);
            }
            StageScope suppressed(&prof, Stage::Norm, reinterpret_cast<void *>(0x2));
            prof.note_graph_capture();
            prof.note_moe_shared_api_dispatch();
            captured_route = cap.route_api_dispatch();
            captured_shared = cap.shared_api_dispatch();
            CHECK(evs.record_calls == rec_before);
        }
        CHECK(captured_route == 0u && captured_shared == 1u);
        CHECK(evs.record_calls == rec_before); // suppressed stage recorded no events
        GraphProperties props{};
        props.shared_api_dispatch = captured_shared;
        props.observable = true;
        prof.note_graph_replay(props);
        step_ok = good.finish();
    };
    capture_replay(2);
    CHECK(step_ok);
    capture_replay(2);
    CHECK(step_ok);
    const BucketStats &b = prof.bucket(Phase::Decode, 2, 1);
    CHECK(b.host_steps == 2u && b.gpu_steps == 2u);
    CHECK(b.suppressed_frames == 2u);
    CHECK(b.graph_captures == 2u && b.graph_replays == 2u);
    CHECK(b.moe_shared_api_dispatch == 2u);
    CHECK(b.moe_route_api_dispatch == 0u);
    CHECK(b.gpu_moe_shared_api_dispatch == 2u);
    CHECK(prof.unfinished_scopes() == 1u && prof.stale_scopes() == 1u);
    prof.shutdown();
    CHECK(evs.destroy_calls == evs.create_calls);
}

void test_stale_step_scope_generation_isolated_across_shutdown() {
    FakeClock clk;
    FakeEventState evs;
    StepProfiler prof;
    CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
    std::optional<StepScope> old;
    old.emplace(&prof, Phase::Prefill, 512, reinterpret_cast<void *>(0x5), 4);
    { StageScope s(&prof, Stage::AttnMla, reinterpret_cast<void *>(0x5)); }
    prof.shutdown();
    FakeClock clk2;
    FakeEventState evs2;
    evs2.gpu_deltas.assign(8, 0.001);
    CHECK(prof.init(evs2.ops(), &FakeClock::now, &clk2));
    {
        StepScope fresh(&prof, Phase::Decode, 8, reinterpret_cast<void *>(0x6), 2);
        { StageScope s(&prof, Stage::Index, reinterpret_cast<void *>(0x6)); }
        const uint32_t sync_before = evs2.sync_calls;
        old->set_bucket(Phase::Prefill, 512, 4);
        CHECK(!old->finish()); // stale scope cannot finish the new generation
        CHECK(evs2.sync_calls == sync_before);
        CHECK(prof.stale_scopes() == 1u);
        CHECK(prof.is_active_on_this_thread());
        CHECK(fresh.finish());
    }
    const BucketStats &dec = prof.bucket(Phase::Decode, 8, 2);
    const BucketStats &pre = prof.bucket(Phase::Prefill, 512, 4);
    CHECK(dec.host_steps == 1u && dec.gpu_steps == 1u);
    CHECK(pre.host_steps == 0u && pre.gpu_steps == 0u && pre.incomplete_steps == 0u);
    old.reset();
    CHECK(prof.stale_scopes() == 1u);
    prof.shutdown();
    CHECK(evs2.destroy_calls == evs2.create_calls);

    CHECK(prof.init(evs2.ops(), &FakeClock::now, &clk2));
    std::optional<StepScope> old2;
    old2.emplace(&prof, Phase::Prefill, 256, nullptr, 4);
    prof.shutdown();
    CHECK(prof.init_host_only(&FakeClock::now, &clk2));
    {
        StepScope fresh2(&prof, Phase::Decode, 4, nullptr, 1);
        { StageScope s(&prof, Stage::Norm, nullptr); }
        old2.reset(); // stale destructor must not abort the live step
        CHECK(prof.is_active_on_this_thread());
        CHECK(fresh2.finish());
    }
    CHECK(prof.bucket(Phase::Decode, 4, 1).host_steps == 1u);
    CHECK(prof.bucket(Phase::Prefill, 256, 4).host_steps == 0u);
    CHECK(prof.stale_scopes() == 1u);
    prof.shutdown();
    CHECK(evs2.destroy_calls == evs2.create_calls);
}

void test_gpu_summary_counters_follow_gpu_denominator() {
    FakeClock clk;
    FakeEventState evs;
    evs.gpu_deltas = {0.0, 1.0, 0.0, 1.0};
    StepProfiler prof;
    CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
    GraphProperties props{};
    props.route_api_dispatch = 1u;
    props.shared_api_dispatch = 1u;
    props.observable = true;
    {
        StepScope step(&prof, Phase::Decode, 4, reinterpret_cast<void *>(0x4), 2);
        prof.note_graph_replay(props);
        CHECK(step.finish());
    }
    evs.fail_elapsed = true;
    {
        StepScope step(&prof, Phase::Decode, 4, reinterpret_cast<void *>(0x4), 2);
        prof.note_graph_replay(props);
        CHECK(step.finish());
    }
    const BucketStats &b = prof.bucket(Phase::Decode, 4, 2);
    CHECK(b.host_steps == 2u && b.gpu_steps == 1u && b.gpu_unavailable == 1u);
    CHECK(b.graph_replays == 2u && b.graph_captures == 0u);
    CHECK(b.moe_route_api_dispatch == 2u && b.moe_shared_api_dispatch == 2u);
    CHECK(b.gpu_graph_replays == 1u && b.gpu_graph_captures == 0u);
    CHECK(b.gpu_moe_route_api_dispatch == 1u);
    CHECK(b.gpu_moe_shared_api_dispatch == 1u);
    std::string out;
    prof.emit_summary_to([&](const char *line) { out.append(line); }, 128, true);
    CHECK(out.find("n=2 clock=host") != std::string::npos);
    const size_t hpos = out.find("clock=host");
    const size_t gpos = out.find("clock=gpu");
    CHECK(hpos != std::string::npos && gpos != std::string::npos && gpos > hpos);
    const std::string host_line = out.substr(hpos, gpos - hpos);
    const std::string gpu_line = out.substr(gpos);
    CHECK(host_line.find("replays=2 route_api_dispatch=2 shared_api_dispatch=2") !=
          std::string::npos);
    CHECK(out.find("n=1 clock=gpu") != std::string::npos);
    CHECK(gpu_line.find("replays=1 route_api_dispatch=1 shared_api_dispatch=1") !=
          std::string::npos);
    CHECK(gpu_line.find("replays=2") == std::string::npos);
    prof.shutdown();
    CHECK(evs.destroy_calls == evs.create_calls);
}

} // namespace

int main() {
    run_test("env_parser_strict", test_env_parser_strict);
    run_test("disabled_zero_overhead", test_disabled_zero_overhead);
    run_test("bucket_mapping_and_phase", test_bucket_mapping_and_phase);
    run_test("nested_stack_exclusive_host_and_gpu", test_nested_stack_exclusive_host_and_gpu);
    run_test("mixed_phase_sampling_target_graph_and_set_bucket",
             test_mixed_phase_sampling_target_graph_and_set_bucket);
    run_test("exact_formatting_and_interval_emission", test_exact_formatting_and_interval_emission);
    run_test("overflow_clamping_and_error_safety", test_overflow_clamping_and_error_safety);
    run_test("capture_suppress_guard", test_capture_suppress_guard);
    run_test("worker_thread_isolation_and_lane_attach", test_worker_thread_isolation_and_lane_attach);
    run_test("concurrent_lane_frames", test_concurrent_lane_frames);
    run_test("multi_bucket_and_409647_prefill", test_multi_bucket_and_409647_prefill);
    run_test("union_overlap_reports_missing_time", test_union_overlap_reports_missing_time);
    run_test("dual_prefill_stage_multiplicity_fits_pool",
             test_dual_prefill_stage_multiplicity_fits_pool);
    run_test("capture_suppresses_execution_counters",
             test_capture_suppresses_execution_counters);
    run_test("device_wait_separate_from_collectives",
             test_device_wait_separate_from_collectives);
    run_test("runtime_commit_propagates_sync_failure",
             test_runtime_commit_propagates_sync_failure);
    run_test("failed_sync_rejects_host_and_clears_pending",
             test_failed_sync_rejects_host_and_clears_pending);
    run_test("unfinished_stage_commit_is_controlled_failure",
             test_unfinished_stage_commit_is_controlled_failure);
    run_test("single_and_multi_run_index_attribution_equivalent",
             test_single_and_multi_run_index_attribution_equivalent);
    run_test("supported_ordered_prefill_overflow_rejects_sample",
             test_supported_ordered_prefill_overflow_rejects_sample);
    run_test("supported_dual_lane_overflow_rejects_sample",
             test_supported_dual_lane_overflow_rejects_sample);
    run_test("event_pool_overflow_without_frame_overflow_rejects_sample",
             test_event_pool_overflow_without_frame_overflow_rejects_sample);
    run_test("nested_overlapping_lanes_accounting",
             test_nested_overlapping_lanes_accounting);
    run_test("capture_records_graph_properties_and_unobservable_replay",
             test_capture_records_graph_properties_and_unobservable_replay);
    run_test("runtime_boundary_publication_after_cleanup_and_snapshot",
             test_runtime_boundary_publication_after_cleanup_and_snapshot);
    run_test("stale_capture_guard_rejected_and_generation_isolated",
             test_stale_capture_guard_rejected_and_generation_isolated);
    run_test("stale_step_scope_generation_isolated_across_shutdown",
             test_stale_step_scope_generation_isolated_across_shutdown);
    run_test("gpu_summary_counters_follow_gpu_denominator",
             test_gpu_summary_counters_follow_gpu_denominator);
    std::fprintf(stdout, "SUMMARY: %d run, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
