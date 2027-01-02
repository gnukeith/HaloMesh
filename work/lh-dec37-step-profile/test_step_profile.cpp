#include "step_profile.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <thread>
#include <vector>

// Global allocation counter to prove zero heap allocations on disabled path
// and zero per-step heap allocations when enabled after init().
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
        if (self->idx < self->ticks.size()) {
            self->last = self->ticks[self->idx++];
        }
        return self->last;
    }
};

struct FakeEventState {
    struct Ev {
        uint32_t id = 0;
        double ts_ms = 0.0;
        void *stream = nullptr;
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
    bool force_nan = false;
    bool force_inf = false;
    double force_neg_delta = 0.0;
    double wall_bias_ms = 0.0;
    uint32_t wall_end_id = 0;
    double cur_gpu_ms = 0.0;
    std::vector<double> gpu_deltas{};
    size_t gpu_delta_idx = 0;
    std::vector<Ev> live{};

    static bool create(void *ctx, void **out) noexcept {
        auto *s = static_cast<FakeEventState *>(ctx);
        const uint32_t idx = s->create_calls++;
        if (s->fail_create_at >= 0 && int32_t(idx) == s->fail_create_at) return false;
        auto *ev = new Ev{};
        ev->id = s->next_id++;
        s->live.push_back(*ev);
        *out = ev;
        return true;
    }

    static void destroy(void *ctx, void *p) noexcept {
        auto *s = static_cast<FakeEventState *>(ctx);
        ++s->destroy_calls;
        delete static_cast<Ev *>(p);
    }

    static bool record(void *ctx, void *p, void *stream) noexcept {
        auto *s = static_cast<FakeEventState *>(ctx);
        const uint32_t idx = s->record_calls++;
        if (s->fail_record_at >= 0 && int32_t(idx) == s->fail_record_at) return false;
        auto *ev = static_cast<Ev *>(p);
        if (s->gpu_delta_idx < s->gpu_deltas.size()) {
            s->cur_gpu_ms += s->gpu_deltas[s->gpu_delta_idx++];
        }
        ev->ts_ms = s->cur_gpu_ms;
        ev->stream = stream;
        ev->recorded = true;
        s->wall_end_id = ev->id;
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
        double d = (eb->ts_ms - ea->ts_ms);
        if (s->force_neg_delta != 0.0) d = s->force_neg_delta;
        if (s->wall_bias_ms != 0.0 && eb->id == s->wall_end_id && ea->ts_ms == 0.0) {
            d += s->wall_bias_ms;
        }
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
    if (g_tests_failed == before) {
        std::fprintf(stdout, "PASS %s\n", name);
    }
}

void test_env_parser_strict() {
    bool val = true;
    CHECK(parse_env_flag(nullptr, val) && val == false);
    val = true;
    CHECK(parse_env_flag("0", val) && val == false);
    val = false;
    CHECK(parse_env_flag("1", val) && val == true);

    const char *bad[] = {
        "", "2", "01", "00", "10", "true", "false", "yes", "no", " 1", "1 ", "1\n", "-0", "-1", "+1",
    };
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

    // Null profiler pointer: exact HALOMESH_STEP_PROFILE=0 hot-path pattern.
    StepProfiler *disabled = nullptr;
    {
        StepScope step(disabled, Phase::Decode, 8, reinterpret_cast<void *>(0x1234));
        {
            StageScope s0(disabled, Stage::HcNorm);
            StageScope s1(disabled, Stage::AttnMla);
            StageScope s2(disabled, Stage::Index);
            StageScope s3(disabled, Stage::RdmaAr);
            StageScope s4(disabled, Stage::MoeRoute);
            StageScope s5(disabled, Stage::MoeRouted);
            StageScope s6(disabled, Stage::LmHeadSample);
            StageScope s7(disabled, Stage::RollbackSave);
            StageScope s8(disabled, Stage::Draft);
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

    // Uninitialized StepProfiler also does zero event calls and emits nothing.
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
    CHECK(std::strcmp(phase_name(Phase::Decode), "decode") == 0);
    CHECK(std::strcmp(phase_name(Phase::Prefill), "prefill") == 0);

    struct Case {
        uint32_t m;
        uint32_t want;
    };
    const Case cases[] = {
        {0, 0},       {1, 1},       {2, 4},       {4, 4},       {5, 8},       {8, 8},
        {9, 9},       {10, 16},     {16, 16},     {17, 24},     {24, 24},     {25, 32},
        {32, 32},     {33, 40},     {40, 40},     {41, 64},     {64, 64},     {65, 128},
        {128, 128},   {129, 256},   {256, 256},   {257, 512},   {512, 512},   {513, 1024},
        {1024, 1024}, {1025, 2048}, {2048, 2048}, {2049, 4096}, {4096, 4096}, {4097, 8192},
        {8192, 8192}, {8193, 16384},{409647, 16384}, {std::numeric_limits<uint32_t>::max(), 16384},
    };
    for (const auto &c : cases) {
        const size_t bi = bucket_index(c.m);
        CHECK(bi < kMBucketCount);
        CHECK(kMBuckets[bi] == c.want);
    }
}

void test_nested_stack_exclusive_host_and_gpu() {
    FakeClock clk;
    FakeEventState evs;
    // Host timeline (ns):
    // 0: begin_step
    // 100_000: enter HcNorm (gap = 0.1 ms)
    // 300_000: enter AttnMla (HcNorm += 0.2)
    // 800_000: enter Index (AttnMla += 0.5)
    // 1_200_000: exit Index (Index += 0.4)
    // 1_500_000: enter RdmaAr (AttnMla += 0.3)
    // 2_400_000: exit RdmaAr (RdmaAr += 0.9)
    // 2_600_000: exit AttnMla (AttnMla += 0.2 -> total 1.0)
    // 2_700_000: exit HcNorm (HcNorm += 0.1 -> total 0.3)
    // 2_700_000: enter Engram
    // 3_000_000: enter RdmaAr (Engram += 0.3)
    // 3_500_000: exit RdmaAr (RdmaAr += 0.5 -> total 1.4)
    // 3_700_000: exit Engram (Engram += 0.2 -> total 0.5)
    // 3_700_000: enter MoeRoute
    // 4_100_000: exit MoeRoute (MoeRoute += 0.4)
    // 4_100_000: enter MoeRouted
    // 6_100_000: exit MoeRouted (MoeRouted += 2.0)
    // 6_100_000: enter LmHeadSample
    // 6_500_000: enter RollbackSave (LmHeadSample += 0.4)
    // 6_800_000: exit RollbackSave (RollbackSave += 0.3)
    // 7_000_000: exit LmHeadSample (LmHeadSample += 0.2 -> total 0.6)
    // 7_000_000: enter Draft
    // 8_100_000: enter RdmaAr (Draft += 1.1)
    // 8_600_000: exit RdmaAr (RdmaAr += 0.5 -> total 1.9)
    // 9_000_000: exit Draft (Draft += 0.4 -> total 1.5)
    // 9_500_000: end_step (gap += 0.5 -> total gap 0.6, wall = 9.5 ms)
    clk.ticks = {
        0,          100'000,   300'000,   800'000,   1'200'000, 1'500'000, 2'400'000, 2'600'000,
        2'700'000,  2'700'000, 3'000'000, 3'500'000, 3'700'000, 3'700'000, 4'100'000, 4'100'000,
        6'100'000,  6'100'000, 6'500'000, 6'800'000, 7'000'000, 7'000'000, 8'100'000, 8'600'000,
        9'000'000,  9'500'000,
    };
    // GPU timeline deltas (ms) aligned 1:1 with the 26 record() calls above:
    evs.gpu_deltas = {
        0.0,  0.2, 0.25, 0.4, 0.3, 0.35, 0.8, 0.15, 0.05, 0.0,  0.25, 0.45, 0.15,
        0.0,  0.35, 0.0, 1.8, 0.0, 0.3,  0.25, 0.15, 0.0, 1.0,  0.4,  0.35, 0.3,
    };

    StepProfiler prof;
    CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
    CHECK(evs.create_calls == kMaxGpuEvents);

    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs = true;
    {
        StepScope step(&prof, Phase::Decode, 8, reinterpret_cast<void *>(0xabc));
        {
            StageScope hc(&prof, Stage::HcNorm);
            {
                StageScope attn(&prof, Stage::AttnMla);
                { StageScope idx(&prof, Stage::Index); }
                { StageScope ar(&prof, Stage::RdmaAr); }
            }
        }
        {
            StageScope eng(&prof, Stage::Engram);
            { StageScope ar(&prof, Stage::RdmaAr); }
        }
        { StageScope mr(&prof, Stage::MoeRoute); }
        { StageScope me(&prof, Stage::MoeRouted); }
        {
            StageScope lm(&prof, Stage::LmHeadSample);
            { StageScope rb(&prof, Stage::RollbackSave); }
        }
        {
            StageScope dr(&prof, Stage::Draft);
            { StageScope ar(&prof, Stage::RdmaAr); }
        }
        CHECK(step.finish());
    }
    g_track_allocs = false;
    CHECK(g_alloc_count.load(std::memory_order_relaxed) == 0u);
    CHECK(evs.sync_calls == 1u);

    const BucketStats &b = prof.bucket(Phase::Decode, 8);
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
    CHECK(b.host_stage_ns[size_t(Stage::HcNorm)] == 300'000ULL);
    CHECK(b.host_stage_ns[size_t(Stage::RdmaAr)] == 1'900'000ULL);
    CHECK(b.host_stage_ns[size_t(Stage::LmHeadSample)] == 600'000ULL);
    CHECK(b.host_stage_ns[size_t(Stage::RollbackSave)] == 300'000ULL);
    CHECK(b.host_gap_ns == 600'000ULL);

    // Check literal GPU totals:
    // HcNorm: 0.25 + 0.05 = 0.30, AttnMla: 0.4 + 0.35 + 0.15 = 0.90, Index: 0.30
    // RdmaAr: 0.8 + 0.45 + 0.4 = 1.65, Engram: 0.25 + 0.15 = 0.40
    // MoeRoute: 0.35, MoeRouted: 1.80, MoeShared: 0.0
    // LmHeadSample: 0.30 + 0.15 = 0.45, RollbackSave: 0.25
    // Draft: 1.0 + 0.35 = 1.35, gap: 0.20 + 0.30 = 0.50, wall = 8.25
    CHECK_NEAR(b.gpu_wall_ms, 8.25, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::Draft)], 1.35, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::Engram)], 0.40, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::AttnMla)], 0.90, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::Index)], 0.30, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::MoeRoute)], 0.35, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::MoeRouted)], 1.80, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::MoeShared)], 0.0, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::HcNorm)], 0.30, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::RdmaAr)], 1.65, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::LmHeadSample)], 0.45, 1e-5);
    CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::RollbackSave)], 0.25, 1e-5);
    CHECK_NEAR(b.gpu_gap_ms, 0.50, 1e-5);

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
        StepScope step(&prof, Phase::Decode, 9, nullptr);
        { StageScope moe(&prof, Stage::MoeRouted); }
        CHECK(step.finish());
    }
    std::string lines;
    prof.emit_summary_to([&](const char *line) { lines.append(line); }, 128, true);

    const std::string expected =
        "[halomesh-profile] step=128 phase=decode m_bucket=9 n=1 clock=host step_wall_ms=4.000 "
        "draft_ms=0.000 engram_ms=0.000 attn_mla_ms=0.000 index_ms=0.000 moe_route_ms=0.000 "
        "moe_routed_ms=2.500 moe_shared_ms=0.000 hc_norm_ms=0.000 rdma_ar_ms=0.000 "
        "lm_head_sample_ms=0.000 rollback_save_ms=0.000 unaccounted_gap_ms=1.500 "
        "errs=0 ovf=0 clamps=0\n"
        "[halomesh-profile] step=128 phase=decode m_bucket=9 n=1 clock=gpu step_wall_ms=2.750 "
        "draft_ms=0.000 engram_ms=0.000 attn_mla_ms=0.000 index_ms=0.000 moe_route_ms=0.000 "
        "moe_routed_ms=2.000 moe_shared_ms=0.000 hc_norm_ms=0.000 rdma_ar_ms=0.000 "
        "lm_head_sample_ms=0.000 rollback_save_ms=0.000 unaccounted_gap_ms=0.750 "
        "errs=0 ovf=0 clamps=0\n";
    CHECK(lines == expected);

    // After reset=true, emitting again with no new steps produces nothing.
    lines.clear();
    prof.emit_summary_to([&](const char *line) { lines.append(line); }, 128, true);
    CHECK(lines.empty());

    // Small buffer formatting returns false cleanly without overflow.
    char tiny[16]{};
    BucketStats dummy{};
    CHECK(!format_bucket_line(tiny, sizeof(tiny), 1, Phase::Decode, 8, false, dummy, 0, 0, 0));

    prof.shutdown();
    CHECK(evs.destroy_calls == evs.create_calls);
}

void test_overflow_clamping_and_error_safety() {
    // 1. Backward clock jump clamps to 0; sat_add_u64 saturates without wrap.
    CHECK(sat_add_u64(std::numeric_limits<uint64_t>::max() - 5, 100) ==
          std::numeric_limits<uint64_t>::max());
    {
        FakeClock clk;
        clk.ticks = {5'000'000, 4'000'000, 3'000'000, 2'000'000};
        StepProfiler prof;
        CHECK(prof.init_host_only(&FakeClock::now, &clk));
        {
            StepScope step(&prof, Phase::Decode, 1, nullptr);
            { StageScope a(&prof, Stage::AttnMla); }
            CHECK(step.finish());
        }
        const BucketStats &b = prof.bucket(Phase::Decode, 1);
        CHECK(b.host_steps == 1u);
        CHECK(b.host_wall_ns == 0ULL);
        CHECK(b.host_stage_ns[size_t(Stage::AttnMla)] == 0ULL);
        CHECK(b.host_gap_ns == 0ULL);
    }

    // 2. Partial EventOps rejected fail-closed.
    {
        EventOps bad{};
        bad.create = &FakeEventState::create;
        StepProfiler prof;
        CHECK(!prof.init(bad));
        CHECK(!prof.initialized());
    }

    // 3. Partial init failure destroys every already-created event.
    {
        FakeEventState evs;
        evs.fail_create_at = 7;
        StepProfiler prof;
        CHECK(!prof.init(evs.ops()));
        CHECK(!prof.initialized());
        CHECK(evs.create_calls == 8u);
        CHECK(evs.destroy_calls == 7u);
    }

    // 4. Negative GPU elapsed_ms clamps to 0 and increments clamp counter.
    {
        FakeClock clk;
        FakeEventState evs;
        clk.ticks = {0, 1000, 2000, 3000};
        evs.force_neg_delta = -0.25;
        StepProfiler prof;
        CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
        {
            StepScope step(&prof, Phase::Decode, 1, nullptr);
            { StageScope a(&prof, Stage::AttnMla); }
            CHECK(step.finish());
        }
        const BucketStats &b = prof.bucket(Phase::Decode, 1);
        CHECK(b.gpu_steps == 1u);
        CHECK_NEAR(b.gpu_wall_ms, 0.0, 1e-9);
        CHECK_NEAR(b.gpu_stage_ms[size_t(Stage::AttnMla)], 0.0, 1e-9);
        CHECK_NEAR(b.gpu_gap_ms, 0.0, 1e-9);
        CHECK(prof.gpu_neg_clamps() >= 2u);
        prof.shutdown();
        CHECK(evs.destroy_calls == evs.create_calls);
    }

    // 5. NaN and Inf GPU elapsed_ms increment gpu_errors_ and never poison averages.
    for (bool use_inf : {false, true}) {
        FakeClock clk;
        FakeEventState evs;
        clk.ticks = {0, 1000, 2000, 3000};
        evs.force_nan = !use_inf;
        evs.force_inf = use_inf;
        StepProfiler prof;
        CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
        {
            StepScope step(&prof, Phase::Decode, 1, nullptr);
            { StageScope a(&prof, Stage::AttnMla); }
            CHECK(step.finish());
        }
        const BucketStats &b = prof.bucket(Phase::Decode, 1);
        CHECK(b.host_steps == 1u);
        CHECK(b.gpu_steps == 0u);
        CHECK(std::isfinite(b.gpu_wall_ms) && b.gpu_wall_ms == 0.0);
        CHECK(prof.gpu_errors() >= 1u);
        prof.shutdown();
        CHECK(evs.destroy_calls == evs.create_calls);
    }

    // 6. GPU sync failure returns false from finish(), logs error counter, skips bogus GPU commit.
    {
        FakeClock clk;
        FakeEventState evs;
        clk.ticks = {0, 1000, 2000, 3000};
        evs.fail_sync = true;
        StepProfiler prof;
        CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
        {
            StepScope step(&prof, Phase::Decode, 8, nullptr);
            { StageScope a(&prof, Stage::AttnMla); }
            CHECK(!step.finish());
        }
        const BucketStats &b = prof.bucket(Phase::Decode, 8);
        CHECK(b.host_steps == 1u);
        CHECK(b.gpu_steps == 0u);
        CHECK(prof.gpu_errors() == 1u);
        prof.shutdown();
        CHECK(evs.destroy_calls == evs.create_calls);
    }

    // 7. GPU event pool overflow keeps host timings exact and records overflow count.
    {
        FakeClock clk;
        FakeEventState evs;
        clk.ticks = {0};
        StepProfiler prof;
        CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
        {
            StepScope step(&prof, Phase::Prefill, 4096, nullptr);
            for (uint32_t i = 0; i < kMaxGpuEvents + 10u; ++i) {
                StageScope a(&prof, Stage::MoeRouted);
            }
            CHECK(step.finish());
        }
        const BucketStats &b = prof.bucket(Phase::Prefill, 4096);
        CHECK(b.host_steps == 1u);
        CHECK(b.gpu_steps == 0u);
        CHECK(prof.gpu_pool_overflows() >= 1u);
        CHECK(evs.sync_calls == 0u);
        prof.shutdown();
        CHECK(evs.destroy_calls == evs.create_calls);
    }

    // 8. Stack depth overflow does not corrupt outer frames.
    {
        FakeClock clk;
        clk.ticks = {0};
        StepProfiler prof;
        CHECK(prof.init_host_only(&FakeClock::now, &clk));
        {
            StepScope step(&prof, Phase::Decode, 24, nullptr);
            std::vector<StageScope> scopes;
            scopes.reserve(kMaxStackDepth + 4u);
            for (uint32_t i = 0; i < kMaxStackDepth + 4u; ++i) {
                scopes.emplace_back(&prof, Stage::HcNorm);
            }
            CHECK(prof.stack_overflows() == 4u);
            scopes.clear();
            CHECK(step.finish());
        }
        CHECK(prof.bucket(Phase::Decode, 24).host_steps == 1u);
    }

    // 9. GPU sum exceeding wall time due to FP32 rounding clamps gap to 0.0.
    {
        FakeClock clk;
        FakeEventState evs;
        clk.ticks = {0, 1000, 2000, 3000};
        evs.gpu_deltas = {0.0, 0.0, 2.0, 0.0};
        evs.wall_bias_ms = -0.05;
        StepProfiler prof;
        CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
        {
            StepScope step(&prof, Phase::Decode, 32, nullptr);
            { StageScope a(&prof, Stage::MoeRouted); }
            CHECK(step.finish());
        }
        const BucketStats &b = prof.bucket(Phase::Decode, 32);
        CHECK(b.gpu_steps == 1u);
        CHECK_NEAR(b.gpu_gap_ms, 0.0, 1e-9);
        CHECK(prof.gpu_neg_clamps() >= 1u);
        prof.shutdown();
        CHECK(evs.destroy_calls == evs.create_calls);
    }

    // 10. Error-path StepScope unwind performs zero sync and commits zero samples.
    {
        FakeClock clk;
        FakeEventState evs;
        clk.ticks = {0, 1000, 2000};
        StepProfiler prof;
        CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
        {
            StepScope step(&prof, Phase::Decode, 40, nullptr);
            { StageScope a(&prof, Stage::Draft); }
            // Destructor runs without finish().
        }
        CHECK(!prof.is_active_on_this_thread());
        CHECK(evs.sync_calls == 0u);
        CHECK(prof.bucket(Phase::Decode, 40).host_steps == 0u);

        // Next step runs cleanly.
        clk.ticks = {0, 1000, 3000, 4000};
        clk.idx = 0;
        {
            StepScope step(&prof, Phase::Decode, 40, nullptr);
            { StageScope a(&prof, Stage::Draft); }
            CHECK(step.finish());
        }
        CHECK(prof.bucket(Phase::Decode, 40).host_steps == 1u);
        CHECK(evs.sync_calls == 1u);
        prof.shutdown();
        prof.shutdown(); // idempotent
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
        StepScope step(&prof, Phase::Decode, 1, nullptr);
        const uint32_t rec_before = evs.record_calls;
        {
            CaptureSuppressGuard cap(&prof);
            StageScope a(&prof, Stage::AttnMla);
        }
        CHECK(evs.record_calls == rec_before);
        CHECK(step.finish());
    }
    const BucketStats &b = prof.bucket(Phase::Decode, 1);
    CHECK(b.host_steps == 1u);
    CHECK(b.host_stage_ns[size_t(Stage::AttnMla)] == 2000ULL);
    prof.shutdown();
    CHECK(evs.destroy_calls == evs.create_calls);
}

void test_worker_thread_isolation() {
    FakeClock clk;
    FakeEventState evs;
    clk.ticks = {0, 1000};
    StepProfiler prof;
    CHECK(prof.init(evs.ops(), &FakeClock::now, &clk));
    {
        StepScope step(&prof, Phase::Decode, 8, nullptr);
        CHECK(prof.is_active_on_this_thread());
        const uint64_t clk_before = clk.calls;
        const uint32_t rec_before = evs.record_calls;
        bool worker_active = true;
        std::thread worker([&] {
            worker_active = prof.is_active_on_this_thread();
            StageScope s(&prof, Stage::RdmaAr);
        });
        worker.join();
        CHECK(!worker_active);
        CHECK(clk.calls == clk_before);
        CHECK(evs.record_calls == rec_before);
        CHECK(step.finish());
    }
    prof.shutdown();
    CHECK(evs.destroy_calls == evs.create_calls);
}

void test_multi_bucket_and_409647_prefill() {
    FakeClock clk;
    clk.last = 0;
    StepProfiler prof;
    CHECK(prof.init_host_only(&FakeClock::now, &clk));

    for (uint32_t m : {1u, 8u, 9u, 24u, 32u, 40u}) {
        StepScope step(&prof, Phase::Decode, m, nullptr);
        StageScope s(&prof, Stage::MoeRouted);
        CHECK(step.finish());
    }
    // 409,647 tokens = 50 * 8192 + 47 (47 maps to m_bucket=64).
    uint32_t remaining = 409647u;
    while (remaining > 0u) {
        const uint32_t chunk = remaining > 8192u ? 8192u : remaining;
        StepScope step(&prof, Phase::Prefill, chunk, nullptr);
        StageScope s(&prof, Stage::AttnMla);
        CHECK(step.finish());
        remaining -= chunk;
    }

    for (uint32_t m : {1u, 8u, 9u, 24u, 32u, 40u}) {
        CHECK(prof.bucket(Phase::Decode, m).host_steps == 1u);
    }
    CHECK(prof.bucket(Phase::Prefill, 8192).host_steps == 50u);
    CHECK(prof.bucket(Phase::Prefill, 64).host_steps == 1u);
    CHECK(prof.bucket(Phase::Prefill, 8).host_steps == 0u);
}

} // namespace

int main() {
    run_test("env_parser_strict", test_env_parser_strict);
    run_test("disabled_zero_overhead", test_disabled_zero_overhead);
    run_test("bucket_mapping_and_phase", test_bucket_mapping_and_phase);
    run_test("nested_stack_exclusive_host_and_gpu", test_nested_stack_exclusive_host_and_gpu);
    run_test("exact_formatting_and_interval_emission", test_exact_formatting_and_interval_emission);
    run_test("overflow_clamping_and_error_safety", test_overflow_clamping_and_error_safety);
    run_test("capture_suppress_guard", test_capture_suppress_guard);
    run_test("worker_thread_isolation", test_worker_thread_isolation);
    run_test("multi_bucket_and_409647_prefill", test_multi_bucket_and_409647_prefill);
    std::fprintf(stdout, "SUMMARY: %d run, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
