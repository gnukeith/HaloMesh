// F05 blind interaction test. Host-only, synthetic data, no sockets opened.
// Drives the real step_profile.hpp / spec_telemetry.hpp headers from the
// composed patch and replicates the scope nesting the patch installs in
// kernels/runtime/src/{engine,forward,collectives,dspine2}.cpp.
#include "step_profile.hpp"
#include "spec_telemetry.hpp"

#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>
#include <thread>
#include <vector>

using namespace hmrt;
namespace sp = hmrt::step_profile;

// Values copied from kernels/include/halomesh_engine.h so this harness stays
// free of the HIP-dependent runtime headers.
enum : int { HM_ENGINE_OK = 0, HM_ENGINE_E_HIP = 2, HM_ENGINE_E_CAPACITY = 7 };

static int g_fail = 0, g_checks = 0;
#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        ++g_checks;                                                            \
        if (!(cond)) {                                                         \
            ++g_fail;                                                          \
            std::printf("  FAIL %s:%d  ", __FILE__, __LINE__);                 \
            std::printf(__VA_ARGS__);                                          \
            std::printf("\n");                                                 \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------- fake clock
static std::atomic<uint64_t> g_clock{0};
static std::atomic<uint64_t> g_clock_calls{0};
static uint64_t fake_clock(void *) noexcept {
    g_clock_calls.fetch_add(1, std::memory_order_relaxed);
    return g_clock.load(std::memory_order_relaxed);
}
static void set_clock(uint64_t v) { g_clock.store(v, std::memory_order_relaxed); }

// ---------------------------------------------------------------- fake events
struct FakeEvents {
    std::atomic<uint64_t> creates{0}, destroys{0}, records{0}, syncs{0}, elapseds{0};
    std::atomic<bool> record_ok{true};
    std::atomic<bool> sync_ok{true};
    std::atomic<bool> elapsed_ok{true};
    std::atomic<uint32_t> live{0};
    std::atomic<uint64_t> records_on_stream_a{0}, records_on_stream_b{0};
};
static FakeEvents g_ev;
static int kStreamA = 1, kStreamB = 2;

static bool ev_create(void *, void **out) noexcept {
    g_ev.creates.fetch_add(1);
    const uint32_t n = g_ev.live.fetch_add(1) + 1u;
    *out = reinterpret_cast<void *>(static_cast<uintptr_t>(n));
    return true;
}
static void ev_destroy(void *, void *) noexcept { g_ev.destroys.fetch_add(1); }
static bool ev_record(void *, void *event, void *stream) noexcept {
    g_ev.records.fetch_add(1);
    if (stream == &kStreamA) g_ev.records_on_stream_a.fetch_add(1);
    if (stream == &kStreamB) g_ev.records_on_stream_b.fetch_add(1);
    if (!event) return false;
    return g_ev.record_ok.load();
}
static bool ev_sync(void *, void *event) noexcept {
    g_ev.syncs.fetch_add(1);
    if (!event) return false;
    return g_ev.sync_ok.load();
}
static bool ev_elapsed(void *, void *start, void *end, float *out_ms) noexcept {
    g_ev.elapseds.fetch_add(1);
    if (!start || !end || !out_ms) return false;
    *out_ms = 1.0f;
    return g_ev.elapsed_ok.load();
}
static sp::EventOps fake_ops() {
    sp::EventOps o{};
    o.ctx = nullptr;
    o.create = &ev_create;
    o.destroy = &ev_destroy;
    o.record = &ev_record;
    o.sync = &ev_sync;
    o.elapsed_ms = &ev_elapsed;
    return o;
}
static void reset_ev() {
    g_ev.creates = 0; g_ev.destroys = 0; g_ev.records = 0;
    g_ev.syncs = 0; g_ev.elapseds = 0;
    g_ev.record_ok = true; g_ev.sync_ok = true; g_ev.elapsed_ok = true;
    g_ev.live = 0;
    g_ev.records_on_stream_a = 0; g_ev.records_on_stream_b = 0;
}

// ------------------------------------------------------- synthetic step shape
struct StepShape {
    unsigned layers = 61;
    unsigned parts = 2;
};

static void synth_layers(sp::StepProfiler *p, void *stream, const StepShape &s) {
    for (unsigned part = 0; part < s.parts; ++part)
        for (unsigned l = 0; l < s.layers; ++l)
            for (int ffn = 0; ffn < 2; ++ffn) {
                sp::StageScope norm(p, sp::Stage::Norm, stream);
                {
                    sp::StageScope stage(p, ffn ? sp::Stage::MoeRouted
                                                : sp::Stage::AttnMla, stream);
                    if (ffn) {
                        sp::StageScope route(p, sp::Stage::MoeRoute, stream);
                        sp::StageScope call(p, sp::Stage::MoeRoute, stream);
                        sp::StageScope routed(p, sp::Stage::MoeRouted, stream);
                        if (p) p->note_moe_shared_api_dispatch();
                    } else {
                        sp::StageScope attn(p, sp::Stage::AttnMla, stream);
                        sp::StageScope idx(p, sp::Stage::Index, stream);
                        sp::StageScope inner(p, sp::Stage::Index, stream);
                    }
                    sp::StageScope coll(p, sp::Stage::Collectives, stream);
                }
                sp::StageScope post(p, sp::Stage::Norm, stream);
            }
}

static void synth_step(sp::StepProfiler *p, void *stream, const StepShape &s) {
    sp::StepScope step(p, sp::Phase::Decode, 8, stream, 1);
    {
        sp::StageScope draft(p, sp::Stage::Draft, stream);
        synth_layers(p, stream, s);
    }
    {
        sp::StageScope lm(p, sp::Stage::LmHead, stream);
    }
    {
        sp::StageScope samp(p, sp::Stage::Sampling, stream);
    }
}

// =============================================================== TEST 1
static void test_disabled_is_free() {
    std::printf("[1] disabled path touches nothing\n");
    reset_ev();
    g_clock_calls = 0;
    sp::StepProfiler *nullp = nullptr;
    StepShape s;
    for (int i = 0; i < 4; ++i) synth_step(nullp, &kStreamA, s);
    CHECK(g_clock_calls.load() == 0, "clock read %" PRIu64 " times when profiler is null",
          g_clock_calls.load());
    CHECK(g_ev.creates.load() == 0 && g_ev.records.load() == 0 &&
          g_ev.syncs.load() == 0 && g_ev.elapseds.load() == 0,
          "event ops touched when profiler is null");

    sp::StepProfiler off;
    CHECK(!off.enabled(), "default profiler reports enabled");
    g_clock_calls = 0;
    reset_ev();
    for (int i = 0; i < 4; ++i) synth_step(&off, &kStreamA, s);
    CHECK(g_clock_calls.load() == 0, "clock read on uninitialised profiler");
    CHECK(g_ev.records.load() == 0, "event recorded on uninitialised profiler");

    spec_telem::SpecTelemetry t;
    uint64_t tclock = 0;
    t.set_clock([](void *c) -> uint64_t { ++*static_cast<uint64_t *>(c); return 7; }, &tclock);
    CHECK(!t.enabled(), "telemetry enabled without configure");
    spec_telem::HostPhase h1(t, spec_telem::Phase::Draft);
    spec_telem::HostPhase h2(t, spec_telem::Phase::Verify);
    h2.stop();
    t.begin_step();
    t.begin_plan(4);
    t.finalize_step_queued(1, 0, 0);
    t.maybe_emit_periodic_queued(128);
    t.emit_drain_queued(1, true);
    t.stop_output();
    CHECK(tclock == 0, "disabled telemetry read its clock %" PRIu64 " times", tclock);
}

// =============================================================== TEST 2
static void test_attribution_math() {
    std::printf("[2] deterministic wall attribution\n");
    sp::StepProfiler p;
    CHECK(p.init_host_only(&fake_clock, nullptr), "init_host_only failed");
    g_clock_calls = 0;
    set_clock(0);
    {
        sp::StepScope step(&p, sp::Phase::Decode, 8, nullptr, 1);
        set_clock(0);
        {
            sp::StageScope a(&p, sp::Stage::Draft, nullptr);
            set_clock(10);
            {
                sp::StageScope b(&p, sp::Stage::MoeRoute, nullptr);
                set_clock(60);
            }
            {
                sp::StageScope c(&p, sp::Stage::MoeRouted, nullptr);
                set_clock(100);
            }
            set_clock(100);
        }
        {
            sp::StageScope d(&p, sp::Stage::Sampling, nullptr);
            set_clock(150);
        }
        set_clock(150);
        CHECK(step.seal(), "seal failed on a balanced step");
    }
    sp::finish_publication(&p, true);
    const auto &b = p.bucket(sp::Phase::Decode, 8, 1);
    CHECK(b.host_steps == 1, "host_steps=%" PRIu64, b.host_steps);
    CHECK(b.host_wall_ns == 150, "wall=%" PRIu64, b.host_wall_ns);
    CHECK(b.host_stage_ns[size_t(sp::Stage::Draft)] == 10,
          "draft excl=%" PRIu64 " want 10", b.host_stage_ns[size_t(sp::Stage::Draft)]);
    CHECK(b.host_stage_ns[size_t(sp::Stage::MoeRoute)] == 50,
          "route excl=%" PRIu64 " want 50", b.host_stage_ns[size_t(sp::Stage::MoeRoute)]);
    CHECK(b.host_stage_ns[size_t(sp::Stage::MoeRouted)] == 40,
          "routed excl=%" PRIu64 " want 40", b.host_stage_ns[size_t(sp::Stage::MoeRouted)]);
    CHECK(b.host_stage_ns[size_t(sp::Stage::Sampling)] == 50,
          "sampling excl=%" PRIu64 " want 50", b.host_stage_ns[size_t(sp::Stage::Sampling)]);
    CHECK(b.host_overlap_ns == 0, "overlap=%" PRIu64 " want 0", b.host_overlap_ns);
    CHECK(b.host_gap_ns == 0, "gap=%" PRIu64 " want 0", b.host_gap_ns);
    CHECK(b.incomplete_steps == 0, "incomplete=%" PRIu64, b.incomplete_steps);
    p.shutdown();

    // Overlapping root frames must produce a non-zero overlap term.
    sp::StepProfiler q;
    CHECK(q.init_host_only(&fake_clock, nullptr), "init_host_only failed");
    set_clock(0);
    {
        sp::StepScope step(&q, sp::Phase::Decode, 8, nullptr, 1);
        set_clock(0);
        {
            sp::StageScope a(&q, sp::Stage::Draft, nullptr);
            set_clock(100);
        }
        set_clock(50);
        {
            sp::StageScope e1(&q, sp::Stage::Index, nullptr);
            set_clock(120);
        }
        set_clock(120);
        CHECK(step.seal(), "seal failed");
    }
    sp::finish_publication(&q, true);
    const auto &b2 = q.bucket(sp::Phase::Decode, 8, 1);
    CHECK(b2.host_steps == 1, "overlap case host_steps=%" PRIu64, b2.host_steps);
    CHECK(b2.host_overlap_ns > 0, "overlap accounting never fires (overlap=%" PRIu64 ")",
          b2.host_overlap_ns);
    q.shutdown();
}

// =============================================================== TEST 3
static void test_capture_suppression() {
    std::printf("[3] capture suppression and graph profile attribution\n");
    reset_ev();
    g_clock_calls = 0;
    sp::StepProfiler p;
    CHECK(p.init(fake_ops(), &fake_clock, nullptr), "init failed");
    set_clock(0);
    sp::GraphProperties gp{};
    {
        sp::StepScope step(&p, sp::Phase::Decode, 8, &kStreamA, 1);
        set_clock(0);
        {
            sp::StageScope outer(&p, sp::Stage::MoeRouted, &kStreamA);
            set_clock(5);
            {
                sp::CaptureSuppressGuard cap(&p);
                sp::StageScope s1(&p, sp::Stage::MoeRoute, &kStreamA);
                sp::StageScope s2(&p, sp::Stage::MoeRouted, &kStreamA);
                p.note_moe_route_api_dispatch();
                p.note_moe_route_api_dispatch();
                p.note_moe_shared_api_dispatch();
                set_clock(9);
                gp.route_api_dispatch = cap.route_api_dispatch();
                gp.shared_api_dispatch = cap.shared_api_dispatch();
                gp.observable = cap.observable();
                p.note_graph_capture();
            }
            set_clock(10);
        }
        set_clock(10);
        p.note_graph_replay(gp);
        CHECK(step.seal(), "seal failed");
    }
    sp::finish_publication(&p, true);
    const uint64_t records = g_ev.records.load();
    CHECK(records == 4,
          "expected 4 event records (step start/end + 1 unsuppressed frame), got %" PRIu64,
          records);
    CHECK(gp.observable, "guard did not report observable");
    CHECK(gp.route_api_dispatch == 2, "route_api_dispatch=%" PRIu64 " want 2",
          gp.route_api_dispatch);
    CHECK(gp.shared_api_dispatch == 1, "shared_api_dispatch=%" PRIu64 " want 1",
          gp.shared_api_dispatch);
    const auto &b = p.bucket(sp::Phase::Decode, 8, 1);
    CHECK(b.graph_captures == 1, "captures=%" PRIu64, b.graph_captures);
    CHECK(b.graph_replays == 1, "replays=%" PRIu64, b.graph_replays);
    CHECK(b.suppressed_frames == 2, "suppressed=%" PRIu64 " want 2", b.suppressed_frames);
    CHECK(b.moe_route_api_dispatch == 2,
          "replay did not carry route dispatches (%" PRIu64 ")",
          b.moe_route_api_dispatch);
    CHECK(b.moe_shared_api_dispatch == 1,
          "replay did not carry shared dispatches (%" PRIu64 ")",
          b.moe_shared_api_dispatch);
    CHECK(b.fusion_unobservable == 0, "observable graph marked unobservable");
    p.shutdown();
    CHECK(g_ev.destroys.load() == g_ev.creates.load(),
          "event leak: created %" PRIu64 " destroyed %" PRIu64, g_ev.creates.load(),
          g_ev.destroys.load());
    CHECK(g_ev.creates.load() == sp::kMaxGpuEvents,
          "init did not pre-create the whole event pool (%" PRIu64 ")",
          g_ev.creates.load());

    sp::StepProfiler p2;
    CHECK(p2.init_host_only(&fake_clock, nullptr), "init_host_only failed");
    set_clock(0);
    {
        sp::StepScope step(&p2, sp::Phase::Decode, 8, nullptr, 1);
        p2.note_graph_replay(sp::GraphProperties{});
        CHECK(step.seal(), "seal failed");
    }
    sp::finish_publication(&p2, true);
    CHECK(p2.bucket(sp::Phase::Decode, 8, 1).fusion_unobservable == 1,
          "unobservable graph not counted");
    CHECK(p2.bucket(sp::Phase::Decode, 8, 1).moe_route_api_dispatch == 0,
          "unobservable graph credited dispatches");
    p2.shutdown();
}

// =============================================================== TEST 4
static void test_publication() {
    std::printf("[4] seal / finish_publication split\n");
    sp::StepProfiler p;
    CHECK(p.init_host_only(&fake_clock, nullptr), "init_host_only failed");

    set_clock(0);
    {
        sp::StepScope step(&p, sp::Phase::Decode, 8, nullptr, 1);
        set_clock(10);
        CHECK(step.seal(), "seal failed");
    }
    CHECK(p.has_pending_publication(), "seal did not leave a pending publication");
    CHECK(p.bucket(sp::Phase::Decode, 8, 1).host_steps == 0,
          "sealed sample published before finish_publication");
    sp::finish_publication(&p, true);
    CHECK(!p.has_pending_publication(), "pending survived publication");
    CHECK(p.bucket(sp::Phase::Decode, 8, 1).host_steps == 1,
          "publication did not land in the bucket");

    set_clock(0);
    {
        sp::StepScope step(&p, sp::Phase::Decode, 8, nullptr, 1);
        set_clock(10);
        CHECK(step.seal(), "seal failed");
    }
    sp::finish_publication(&p, false);
    CHECK(p.bucket(sp::Phase::Decode, 8, 1).host_steps == 1,
          "discarded sample still reached the bucket");

    set_clock(0);
    {
        sp::StepScope step(&p, sp::Phase::Decode, 8, nullptr, 1);
        sp::StageScope leaked(&p, sp::Stage::Draft, nullptr);
        set_clock(10);
    }
    CHECK(p.bucket(sp::Phase::Decode, 8, 1).host_steps == 1,
          "aborted step published a sample");
    // The shipped early returns unwind every StageScope before the StepScope,
    // so the abort is clean: no sample, and no unfinished-scope charge either.
    CHECK(p.unfinished_scopes() == 0, "unfinished_scopes=%" PRIu64 " want 0",
          p.unfinished_scopes());
    CHECK(p.incomplete_steps() == 0, "clean abort counted as incomplete");
    p.shutdown();
}

// =============================================================== TEST 5
static void test_seal_failure_maps_to_step_failure() {
    std::printf("[5] seal failure mapping\n");
    sp::StepProfiler p;
    CHECK(p.init(fake_ops(), &fake_clock, nullptr), "init failed");
    reset_ev();
    g_ev.sync_ok = false;
    set_clock(0);
    {
        sp::StepScope step(&p, sp::Phase::Decode, 8, &kStreamA, 1);
        set_clock(10);
        const auto st = sp::seal_step(step, sp::Phase::Decode, 8, 1,
                                      HM_ENGINE_OK, HM_ENGINE_E_HIP);
        CHECK(st == HM_ENGINE_E_HIP,
              "sync fault did NOT map to the caller failure status (got %d)", int(st));
    }
    p.shutdown();

    sp::StepProfiler q;
    CHECK(q.init_host_only(&fake_clock, nullptr), "init_host_only failed");
    set_clock(0);
    {
        sp::StepScope step(&q, sp::Phase::Decode, 8, nullptr, 1);
        sp::StageScope open(&q, sp::Stage::Draft, nullptr);
        set_clock(10);
        const auto st = sp::seal_step(step, sp::Phase::Decode, 8, 1,
                                      HM_ENGINE_OK, HM_ENGINE_E_HIP);
        CHECK(st == HM_ENGINE_E_HIP, "open frame did NOT fail the step (got %d)", int(st));
    }
    q.shutdown();

    sp::StepProfiler r;
    CHECK(r.init_host_only(&fake_clock, nullptr), "init_host_only failed");
    set_clock(0);
    {
        sp::StepScope step(&r, sp::Phase::Decode, 8, nullptr, 1);
        for (uint32_t i = 0; i < sp::kMaxFrames + 16u; ++i)
            sp::StageScope f(&r, sp::Stage::Norm, nullptr);
        set_clock(10);
        const auto st = sp::seal_step(step, sp::Phase::Decode, 8, 1,
                                      HM_ENGINE_OK, HM_ENGINE_E_HIP);
        CHECK(st == HM_ENGINE_OK, "frame overflow failed the step (got %d)", int(st));
        CHECK(r.incomplete_steps() == 1, "overflow not recorded as incomplete");
        CHECK(r.frame_overflows() > 0, "frame overflow counter not incremented");
    }
    r.shutdown();
}

// =============================================================== TEST 6
static void test_both_enabled() {
    std::printf("[6] both enabled\n");
    sp::StepProfiler p;
    CHECK(p.init_host_only(&fake_clock, nullptr), "init_host_only failed");
    spec_telem::SpecTelemetry t;
    uint64_t tclock = 0;
    t.set_clock([](void *c) -> uint64_t { return ++*static_cast<uint64_t *>(c) * 1000u; },
                &tclock);
    CHECK(t.configure(true, 0xabcdu), "configure failed");
    CHECK(t.enabled(), "telemetry not enabled");

    set_clock(0);
    t.begin_step();
    {
        sp::StepScope step(&p, sp::Phase::Decode, 8, nullptr, 1);
        set_clock(1);
        {
            spec_telem::HostPhase draft(t, spec_telem::Phase::Draft);
            sp::StageScope dp(&p, sp::Stage::Draft, nullptr);
            set_clock(5);
        }
        {
            spec_telem::HostPhase verify(t, spec_telem::Phase::Verify);
            sp::StageScope vp(&p, sp::Stage::AttnMla, nullptr);
            set_clock(20);
        }
        t.begin_plan(4);
        CHECK(t.add_stream(0, 3, 4, true, spec_telem::DraftSource::DSpine2, 7),
              "add_stream rejected");
        const uint32_t drafts[3] = {11, 12, 13};
        const uint32_t emitted[4] = {11, 12, 13, 99};
        spec_telem::VerifierDecision d;
        d.valid = true;
        d.accepted = 3;
        d.rejected = false;
        const auto obs = spec_telem::observe_verify_decision(drafts, 3, emitted, 4, 4,
                                                             UINT32_MAX, 0, &d);
        CHECK(obs.outcome == spec_telem::StreamOutcome::AllAccepted,
              "all-accepted stream misclassified");
        {
            spec_telem::HostPhase rb(t, spec_telem::Phase::Rollback);
            sp::StageScope rp(&p, sp::Stage::Rollback, nullptr);
            set_clock(25);
        }
        CHECK(t.complete_stream(0, obs, false, 7), "complete_stream rejected");
        set_clock(30);
        CHECK(step.seal(), "seal failed");
    }
    sp::finish_publication(&p, true);
    const uint64_t verify_ns = t.phase_ns(spec_telem::Phase::Verify);
    const uint64_t draft_ns = t.phase_ns(spec_telem::Phase::Draft);
    t.finalize_step_queued(1, 0, 0);

    CHECK(verify_ns > 0, "verify phase not timed");
    CHECK(draft_ns > 0, "draft phase not timed");
    CHECK(p.bucket(sp::Phase::Decode, 8, 1).host_steps == 1, "profiler lost the step");
    CHECK(t.total_stats().steps == 1, "telemetry steps=%" PRIu64, t.total_stats().steps);
    CHECK(t.total_stats().spec_streams == 1, "spec_streams=%" PRIu64,
          t.total_stats().spec_streams);
    CHECK(t.total_stats().accepted == 3, "accepted=%" PRIu64, t.total_stats().accepted);
    CHECK(t.total_stats().committed == 4, "committed=%" PRIu64, t.total_stats().committed);
    CHECK(tclock > 0, "telemetry clock never read while enabled");
    t.configure(false, 0);
    p.shutdown();
}

// =============================================================== TEST 7
static void test_early_exit_asymmetry() {
    std::printf("[7] early-exit asymmetry\n");
    sp::StepProfiler p;
    CHECK(p.init_host_only(&fake_clock, nullptr), "init_host_only failed");
    spec_telem::SpecTelemetry t;
    CHECK(t.configure(true, 1u), "configure failed");

    set_clock(0);
    t.begin_step();
    {
        sp::StepScope step(&p, sp::Phase::Decode, 8, nullptr, 1);
        set_clock(3);
        {
            spec_telem::HostPhase verify(t, spec_telem::Phase::Verify);
            sp::StageScope vp(&p, sp::Stage::AttnMla, nullptr);
            set_clock(9);
        }
        t.begin_plan(4);
        CHECK(t.add_stream(0, 3, 4, true, spec_telem::DraftSource::DFly, 7),
              "add_stream rejected");
        set_clock(12);
        // no complete_stream and no seal: this is the early-return shape
    }
    t.finalize_step_queued(0, -3, 0);

    CHECK(t.total_stats().failed_steps == 1, "telemetry did not record the failed step");
    CHECK(t.total_stats().failed_streams == 1,
          "telemetry did not mark the dangling stream failed");
    CHECK(p.bucket(sp::Phase::Decode, 8, 1).host_steps == 0,
          "profiler published a sample for a step that never sealed");
    CHECK(p.unfinished_scopes() == 0, "clean early exit still counted unfinished scopes");
    CHECK(p.incomplete_steps() == 0, "clean early exit counted as incomplete");

    t.configure(false, 0);
    p.shutdown();
}

// =============================================================== TEST 8
static void test_one_enabled() {
    std::printf("[8] exactly one enabled\n");
    {
        sp::StepProfiler p;
        CHECK(p.init_host_only(&fake_clock, nullptr), "init_host_only failed");
        spec_telem::SpecTelemetry t;
        uint64_t tclock = 0;
        t.set_clock([](void *c) -> uint64_t { ++*static_cast<uint64_t *>(c); return 1; },
                    &tclock);
        set_clock(0);
        t.begin_step();
        {
            sp::StepScope step(&p, sp::Phase::Decode, 8, nullptr, 1);
            {
                spec_telem::HostPhase h(t, spec_telem::Phase::Verify);
                sp::StageScope s(&p, sp::Stage::AttnMla, nullptr);
                set_clock(11);
            }
            CHECK(step.seal(), "seal failed");
        }
        sp::finish_publication(&p, true);
        t.finalize_step_queued(1, 0, 0);
        CHECK(p.bucket(sp::Phase::Decode, 8, 1).host_steps == 1, "profile-only lost the step");
        CHECK(tclock == 0, "disabled telemetry read the clock %" PRIu64 " times", tclock);
        p.shutdown();
    }
    {
        reset_ev();
        g_clock_calls = 0;
        spec_telem::SpecTelemetry t;
        CHECK(t.configure(true, 2u), "configure failed");
        sp::StepProfiler *nullp = nullptr;
        t.begin_step();
        {
            sp::StepScope step(nullp, sp::Phase::Decode, 8, nullptr, 1);
            sp::StageScope s(nullp, sp::Stage::AttnMla, nullptr);
            spec_telem::HostPhase h(t, spec_telem::Phase::Verify);
            t.begin_plan(1);
            CHECK(t.add_stream(0, 0, 1, true, spec_telem::DraftSource::None, 1),
                  "add_stream rejected");
            CHECK(t.complete_plain(0, 1, false, 1), "complete_plain rejected");
        }
        t.finalize_step_queued(1, 0, 0);
        CHECK(t.total_stats().plain_streams == 1, "telemetry-only lost the plain stream");
        CHECK(g_clock_calls.load() == 0, "null profiler read the step-profile clock");
        CHECK(g_ev.records.load() == 0, "null profiler recorded events");
        t.configure(false, 0);
    }
}

// =============================================================== TEST 9
static void test_concurrent_lanes() {
    std::printf("[9] concurrent lanes on a shared profiler\n");
    sp::StepProfiler p;
    CHECK(p.init(fake_ops(), &fake_clock, nullptr), "init failed");
    reset_ev();
    set_clock(0);
    {
        sp::StepScope step(&p, sp::Phase::Prefill, 4096, nullptr, 1);
        std::atomic<bool> go{false};
        auto lane = [&](void *stream, unsigned n) {
            sp::LaneScope ls(&p);
            while (!go.load(std::memory_order_acquire)) {}
            for (unsigned i = 0; i < n; ++i) {
                sp::StageScope a(&p, sp::Stage::AttnMla, stream);
                sp::StageScope b(&p, sp::Stage::Collectives, stream);
            }
        };
        std::thread tb(lane, &kStreamB, 200u);
        std::thread ta(lane, &kStreamA, 200u);
        go.store(true, std::memory_order_release);
        ta.join();
        tb.join();
        set_clock(1000);
        CHECK(step.seal(), "seal failed after concurrent lanes");
    }
    sp::finish_publication(&p, true);
    const auto &b = p.bucket(sp::Phase::Prefill, 4096, 1);
    CHECK(b.host_steps == 1, "concurrent step lost");
    CHECK(g_ev.records_on_stream_a.load() == 800,
          "lane A records=%" PRIu64 " want 800", g_ev.records_on_stream_a.load());
    CHECK(g_ev.records_on_stream_b.load() == 800,
          "lane B records=%" PRIu64 " want 800", g_ev.records_on_stream_b.load());
    CHECK(p.frame_overflows() == 0, "frame overflow in a 400-frame step");
    CHECK(p.gpu_pool_overflows() == 0, "event pool overflow in a 400-frame step");
    CHECK(p.stack_overflows() == 0, "stack overflow in a 400-frame step");
    p.shutdown();
}

// =============================================================== TEST 10
// Frame/event budget for the largest legal step. A decode step is 61 layers x
// {attn,ffn}; a maximal 8192-row prefill is 2 parts x 61 layers x {attn,ffn}.
// The shipped nesting pushes 7 frames per target_stage call in this replica
// (norm, stage, 3 inner, collectives, post); the real code pushes 7-10.
static void test_capacity_headroom() {
    std::printf("[10] frame/event budget\n");
    {
        sp::StepProfiler p;
        CHECK(p.init(fake_ops(), &fake_clock, nullptr), "init failed");
        reset_ev();
        set_clock(0);
        uint64_t frames = 0;
        {
            sp::StepScope step(&p, sp::Phase::Prefill, 8192, nullptr, 1);
            StepShape s;
            s.layers = 61;
            s.parts = 2;
            synth_layers(&p, &kStreamA, s);
            frames = 61u * 2u * 2u * 7u;
            for (uint32_t r = 0; r < 8u; ++r)   // emitting rows, not plan rows
                sp::StageScope sample(&p, sp::Stage::Sampling, &kStreamA);
            frames += 8u;
            set_clock(2000);
            CHECK(step.seal(), "seal failed on a maximal step");
        }
        std::printf("     maximal prefill: %" PRIu64 " frames, %" PRIu64
                    " gpu events (kMaxFrames=%u, kMaxGpuEvents=%u)\n",
                    frames, g_ev.records.load(), sp::kMaxFrames, sp::kMaxGpuEvents);
        CHECK(p.frame_overflows() == 0, "maximal step overflowed kMaxFrames");
        CHECK(p.gpu_pool_overflows() == 0, "maximal step overflowed kMaxGpuEvents");
        CHECK(p.incomplete_steps() == 0, "maximal step marked incomplete");
        p.shutdown();
    }
    {
        // If the attention row-group chunk is small, per-row-group scopes push
        // the step past kMaxFrames. That must cost coverage, never the step.
        sp::StepProfiler p;
        CHECK(p.init_host_only(&fake_clock, nullptr), "init_host_only failed");
        set_clock(0);
        {
            sp::StepScope step(&p, sp::Phase::Prefill, 8192, nullptr, 1);
            for (uint32_t i = 0; i < sp::kMaxFrames + 512u; ++i)
                sp::StageScope s(&p, sp::Stage::AttnMla, nullptr);
            set_clock(2000);
            const auto st = sp::seal_step(step, sp::Phase::Prefill, 8192, 1,
                                          HM_ENGINE_OK, HM_ENGINE_E_HIP);
            CHECK(st == HM_ENGINE_OK, "budget exhaustion failed the step (got %d)", int(st));
        }
        CHECK(p.incomplete_steps() == 1, "exhaustion not recorded as incomplete");
        CHECK(p.bucket(sp::Phase::Prefill, 8192, 1).host_steps == 0,
              "exhausted step still published a partial sample");
        p.shutdown();
    }
}

// =============================================================== TEST 11
static void test_decision_math() {
    std::printf("[11] verifier decision math\n");
    struct Case {
        uint32_t drafts[4];
        uint32_t ndraft;
        uint32_t emitted[5];
        uint32_t ncommit;
        spec_telem::StreamOutcome want;
    };
    const Case cases[] = {
        {{1, 2, 3}, 3, {1, 2, 3, 9}, 4, spec_telem::StreamOutcome::AllAccepted},
        {{1, 2, 3}, 3, {1, 2, 7}, 3, spec_telem::StreamOutcome::Rejected},
        {{1, 2, 3}, 3, {1, 2}, 2, spec_telem::StreamOutcome::Truncated},
        {{1, 2, 3}, 3, {1, 2, 3}, 3, spec_telem::StreamOutcome::Truncated},
    };
    for (const auto &c : cases) {
        const auto viaTokens = spec_telem::observe_verify_decision(
            c.drafts, c.ndraft, c.emitted, c.ncommit, c.ndraft + 1u, UINT32_MAX, 0, nullptr);
        CHECK(viaTokens.outcome == c.want, "token path outcome=%d want %d",
              int(viaTokens.outcome), int(c.want));

        const auto d = spec_telem::decision_from_tokens(c.drafts, c.ndraft, c.emitted, c.ncommit);
        const auto viaDecision = spec_telem::observe_verify_decision(
            c.drafts, c.ndraft, c.emitted, c.ncommit, c.ndraft + 1u, UINT32_MAX, 0, &d);
        CHECK(viaDecision.outcome == c.want,
              "decision path outcome=%d want %d (accepted=%u rejected=%d)",
              int(viaDecision.outcome), int(c.want), d.accepted, int(d.rejected));
        CHECK(viaDecision.accepted == viaTokens.accepted,
              "accepted mismatch decision=%u tokens=%u", viaDecision.accepted,
              viaTokens.accepted);
        CHECK(viaDecision.reached == viaTokens.reached,
              "reached mismatch decision=%u tokens=%u", viaDecision.reached,
              viaTokens.reached);
    }

    const uint32_t drafts[3] = {5, 6, 7};
    const uint32_t emitted[4] = {5, 6, 7, 8};
    spec_telem::VerifierDecision d;
    d.valid = true;
    d.accepted = 3;
    d.rejected = false;
    const auto obs = spec_telem::observe_verify_decision(drafts, 3, emitted, 2,
                                                         4, UINT32_MAX, 0, &d);
    CHECK(obs.outcome != spec_telem::StreamOutcome::AllAccepted,
          "truncated emission classified all-accepted");
}

// =============================================================== TEST 12
static void test_disabled_cost() {
    std::printf("[12] disabled-path cost\n");
    sp::StepProfiler *nullp = nullptr;
    StepShape s;
    const int iters = 20000;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; ++i) synth_step(nullp, &kStreamA, s);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double scoped =
        (double(t1.tv_sec - t0.tv_sec) * 1e9 + double(t1.tv_nsec - t0.tv_nsec)) / iters;

    clock_gettime(CLOCK_MONOTONIC, &t0);
    volatile unsigned sink = 0;
    for (int i = 0; i < iters; ++i) {
        unsigned acc = 0;
        for (unsigned part = 0; part < s.parts; ++part)
            for (unsigned l = 0; l < s.layers; ++l)
                for (int ffn = 0; ffn < 2; ++ffn) acc += unsigned(ffn) + l + part;
        sink = sink + acc;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double bare =
        (double(t1.tv_sec - t0.tv_sec) * 1e9 + double(t1.tv_nsec - t0.tv_nsec)) / iters;
    std::printf("     %d synthetic steps: null-profiler scopes %.1f ns/step, "
                "loop-only baseline %.1f ns/step\n", iters, scoped, bare);
    CHECK(scoped < 20000.0, "null-profiler scope path is unexpectedly expensive");
}

int main() {
    test_disabled_is_free();
    test_attribution_math();
    test_capture_suppression();
    test_publication();
    test_seal_failure_maps_to_step_failure();
    test_both_enabled();
    test_early_exit_asymmetry();
    test_one_enabled();
    test_concurrent_lanes();
    test_capacity_headroom();
    test_decision_math();
    test_disabled_cost();
    std::printf("\n%d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}