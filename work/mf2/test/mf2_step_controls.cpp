// mf2_step_controls.cpp - F2 producer accounting controls (engine + forward).
// Every unit under test is real source sliced out of the tree being tested by
// extract.py: TokenSink, TokenSink::emit, the forward completion tail, the
// optional CallbackTimeScope, StepTelemetryState/StepLock, run_step and the
// hm_engine_step_batch ABI wrapper. The surrounding Engine/SeqState/stage
// functions are test scaffolding with injectable outcomes. Host only: no HIP,
// no device, no listener, no service.
#include "spec_telemetry.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

#define HM_RUNTIME_API
#include "gen_flags.inc"

// The extracted units come from inside namespace hmrt and name spec_telem::.
namespace spec_telem = hmrt::spec_telem;

typedef int hm_engine_status_t;
enum : int {
    HM_ENGINE_OK = 0,
    HM_ENGINE_E_INVALID = 1,
    HM_ENGINE_E_RDMA = 2,
    HM_ENGINE_E_PROTOCOL = 3,
    HM_ENGINE_E_CAPACITY = 4,
    HM_ENGINE_E_HIP = 5,
    HM_ENGINE_E_LOAD = 6,
};

struct hm_token_event_t {
    uint64_t seq_id;
    uint32_t slot_index;
    uint32_t token_id;
    uint32_t index;
    uint32_t flags;
    uint64_t step_id;
    const uint8_t *text;
    uint32_t text_len;
};
typedef int (*hm_token_cb_t)(void *, const hm_token_event_t *);

struct SampleParams { uint32_t eos_token_id = 0; };
struct History {
    std::vector<uint32_t> v;
    void append(uint32_t t, bool) { v.push_back(t); }
};
struct SeqState {
    SampleParams sp;
    uint64_t seq_id = 1;
    uint32_t emitted = 0;
    History history;
    bool finished = false;
    int slot = 0;
    uint64_t alloc_gen = 1;
};
struct SlotMeta { uint64_t seq_id = 1; uint32_t kind = 0; };
struct StepPlan { std::vector<SlotMeta> slots; uint64_t step_id = 0; };
struct hm_step_batch_t { uint64_t step_id = 0; };

struct StepProfiler { int published = 0; int discarded = 0; };

struct Engine {
    struct Cfg { uint32_t rank = 0; } cfg;
    bool fabric_ready = true;
    std::atomic<bool> fabric_fatal{false};
    std::mutex step_mu;
    std::mutex fabric_mu;
    hmrt::spec_telem::SpecTelemetry spec_telemetry;
    StepPlan plan;
    uint64_t last_step_id = 0;
    uint64_t step_counter = 0;
    bool decode_telemetry = false;
    bool omit_text = false;
    uint64_t suffix_limit = 0;
    StepProfiler prof_storage{};
    StepProfiler *prof = &prof_storage;
};
struct hm_engine : Engine {};
typedef hm_engine hm_engine_t;

static StepProfiler *step_prof(Engine &e) { return e.prof; }
namespace step_profile {
inline void finish_publication(StepProfiler *p, bool ok) noexcept {
    if (!p) return;
    if (ok) ++p->published; else ++p->discarded;
}
} // namespace step_profile

#include "gen_types.inc"

static void tokenizer_text(Engine &, SeqState &, uint32_t, std::string *out) { out->assign("t"); }
static int hipPeekAtLastError() { return 0; }
static hm_engine_status_t validate_engine(const hm_engine_t *) { return HM_ENGINE_OK; }

// ------------------------------------------------------------------- faults
struct Faults {
    int throw_stage = -1;     // 0 plan_build, 1 broadcast, 2 callback, 3 snapshot, 4 profile
    int throw_at_commit = -1; // callback throws at this commit index within the step
    int refuse_at = -1;       // callback returns non-zero at this commit index
    int fail_stage = -1;      // stage returns an error status after its work
    int commits = 3;          // commits per stream
    int streams = 1;          // runs in the step
    bool plain_path = false;  // no verify scope around the callbacks
    bool telemetry = true;
};
static Faults g_faults;
static uint64_t g_clock = 1000000;
static int g_callbacks = 0;
static uint32_t g_sink_acc = 0, g_sink_ref = 0, g_sink_sup = 0, g_sink_una = 0;
static uint64_t g_sink_cb_ns = 0;
static hm_engine_status_t g_sink_status = HM_ENGINE_OK;

struct TestThrow {};

static uint64_t fake_now(void *) { return g_clock; }

static int test_callback(void *, const hm_token_event_t *) {
    const int idx = g_callbacks++;
    if (g_faults.throw_at_commit == idx) throw TestThrow{};
    g_clock += 100000;                 // client callback wall time
    if (g_faults.refuse_at == idx) return 1;
    return 0;
}

static hm_engine_status_t step_plan_build(Engine &, const hm_step_batch_t &batch, StepPlan &plan) {
    if (g_faults.throw_stage == 0) throw TestThrow{};
    if (g_faults.fail_stage == 0) return HM_ENGINE_E_PROTOCOL;
    plan.step_id = batch.step_id;
    plan.slots.clear();
    for (int i = 0; i < g_faults.streams; ++i) {
        SlotMeta sm;
        sm.seq_id = 1u + uint64_t(i);
        sm.kind = 0u;
        plan.slots.push_back(sm);
    }
    return HM_ENGINE_OK;
}
static hm_engine_status_t step_plan_broadcast(Engine &, const StepPlan &, bool) {
    if (g_faults.throw_stage == 1) throw TestThrow{};
    if (g_faults.fail_stage == 1) return HM_ENGINE_E_RDMA;
    return HM_ENGINE_OK;
}
static hm_engine_status_t snapshot_publish(Engine &) {
    if (g_faults.throw_stage == 3) throw TestThrow{};
    return HM_ENGINE_OK;
}
static void maybe_emit_step_profile(Engine &) {
    if (g_faults.throw_stage == 4) throw TestThrow{};
}
static void emit_mr_ffn_telemetry(Engine &) {}

// The forward call site, shaped like forward.cpp's batch branch: planned
// records, a verify scope, the real TokenSink delivering the commits, the real
// completion with the per-run callback diff, then the real extracted tail.
static hm_engine_status_t execute_and_clear_images(Engine &e, const StepPlan &,
                                                   hm_token_cb_t cb, void *ctx) {
    const bool spec_telem_on = e.spec_telemetry.enabled();
#if defined(MF2_HAS_CB_SCOPE)
    CallbackTimeScope cb_time{e};
    cb_time.in_verify = !g_faults.plain_path;
#endif
    hmrt::spec_telem::HostPhase verify_phase(
        e.spec_telemetry,
        g_faults.plain_path ? hmrt::spec_telem::Phase::None : hmrt::spec_telem::Phase::Verify);
    TokenSink sink{e, cb, ctx};
#if defined(MF2_HAS_CB_SCOPE)
    cb_time.sink = &sink;
#endif
    if (spec_telem_on)
        e.spec_telemetry.begin_plan(uint32_t(g_faults.commits * g_faults.streams));
    for (int si = 0; si < g_faults.streams; ++si) {
        SeqState seq;
        seq.seq_id = 1u + uint64_t(si);
        seq.alloc_gen = 1u + uint64_t(si);
        const uint32_t slot = uint32_t(si);
        if (spec_telem_on)
            e.spec_telemetry.add_stream(slot, 0u, uint32_t(g_faults.commits), true,
                                        hmrt::spec_telem::DraftSource::None, seq.alloc_gen);
        const uint32_t acc0 = sink.delivered_accepted;
        const uint32_t ref0 = sink.delivered_refused;
        const uint32_t sup0 = sink.delivered_suppressed;
        const uint32_t una0 = sink.delivered_unattempted;
        uint32_t committed = 0;
        for (int i = 0; i < g_faults.commits; ++i) {
            sink.emit(seq, slot, 100u + uint32_t(i));
            ++committed;
        }
        if (spec_telem_on) {
            hmrt::spec_telem::TokenDelivery delivery;
            delivery.accepted = sink.delivered_accepted - acc0;
            delivery.refused = sink.delivered_refused - ref0;
            delivery.suppressed = sink.delivered_suppressed - sup0;
            delivery.unattempted = sink.delivered_unattempted - una0;
            e.spec_telemetry.complete_plain(slot, committed, false, seq.alloc_gen, &delivery);
        }
    }
    g_sink_acc = sink.delivered_accepted;
    g_sink_ref = sink.delivered_refused;
    g_sink_sup = sink.delivered_suppressed;
    g_sink_una = sink.delivered_unattempted;
    g_sink_cb_ns = sink.callback_ns;
    g_sink_status = sink.status;
    auto finish = [&]() { return sink.status != HM_ENGINE_OK ? sink.status : HM_ENGINE_OK; };
    if (g_faults.fail_stage == 2) return HM_ENGINE_E_HIP;   // early error exit after callbacks
#include "gen_tail.inc"
}

#include "gen_funcs.inc"

// ------------------------------------------------------------------ harness
static int g_checks = 0, g_fail = 0;
#define CHECK(c) do { ++g_checks; if (!(c)) { ++g_fail; \
    std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); } } while (0)

struct Result {
    hm_engine_status_t status = HM_ENGINE_OK;
    uint64_t steps = 0, failed_steps = 0, committed = 0, verify_ns = 0, callback_ns = 0;
    uint64_t del_acc = 0, del_ref = 0, del_sup = 0, del_una = 0, del_streams = 0;
    int published = 0, discarded = 0;
    int callbacks = 0;
    uint32_t sink_acc = 0, sink_ref = 0, sink_sup = 0, sink_una = 0;
    uint64_t sink_cb_ns = 0;
    hm_engine_status_t sink_status = HM_ENGINE_OK;
};

static Result run_scenario(const Faults &faults) {
    g_faults = faults;
    g_clock = 1000000;
    g_sink_acc = g_sink_ref = g_sink_sup = g_sink_una = 0;
    g_sink_cb_ns = 0;
    g_sink_status = HM_ENGINE_OK;

    auto e = std::make_unique<hm_engine>();
    e->spec_telemetry.set_clock(&fake_now, nullptr);
    e->spec_telemetry.configure(faults.telemetry, 0x1234abcdULL);
    int sv[2] = {-1, -1};
    if (faults.telemetry) {
        if (::socketpair(AF_UNIX, SOCK_SEQPACKET, 0, sv) != 0) { std::perror("socketpair"); std::exit(2); }
        ::fcntl(sv[0], F_SETFL, O_NONBLOCK);
        if (!e->spec_telemetry.start_output_fd(sv[0])) { std::printf("sink start failed\n"); std::exit(2); }
    }

    // Step 1: clean.
    Faults clean = faults;
    clean.throw_stage = -1; clean.throw_at_commit = -1;
    clean.refuse_at = -1; clean.fail_stage = -1;
    g_faults = clean;
    g_callbacks = 0;
    hm_step_batch_t b1; b1.step_id = 1;
    const hm_engine_status_t s1 = hm_engine_step_batch(e.get(), &b1, &test_callback, nullptr);

    // Step 2: the injected fault.
    g_faults = faults;
    g_callbacks = 0;
    hm_step_batch_t b2; b2.step_id = 2;
    const hm_engine_status_t s2 = hm_engine_step_batch(e.get(), &b2, &test_callback, nullptr);

    Result r;
    r.status = s2 != HM_ENGINE_OK ? s2 : s1;
    const auto &t = e->spec_telemetry.total_stats();
    r.steps = t.steps;
    r.failed_steps = t.failed_steps;
    r.committed = t.committed;
    r.verify_ns = t.verify_ns;
    r.callback_ns = e->spec_telemetry.callback_ns();
    const auto &d = e->spec_telemetry.delivery_census();
    r.del_acc = d.accepted; r.del_ref = d.refused; r.del_sup = d.suppressed;
    r.del_una = d.unattempted; r.del_streams = d.streams;
    r.published = e->prof->published;
    r.discarded = e->prof->discarded;
    r.callbacks = g_callbacks;
    r.sink_acc = g_sink_acc; r.sink_ref = g_sink_ref; r.sink_sup = g_sink_sup; r.sink_una = g_sink_una;
    r.sink_cb_ns = g_sink_cb_ns;
    r.sink_status = g_sink_status;

    e->spec_telemetry.stop_output();
    if (sv[1] >= 0) ::close(sv[1]);
    return r;
}

static void expect_steps(const char *what, const Result &r, uint64_t want) {
    if (r.steps != want)
        std::printf("  [%s] steps=%llu (want %llu)\n", what, (unsigned long long)r.steps,
                    (unsigned long long)want);
    CHECK(r.steps == want);
}

int main() {
    const uint64_t K = 3;
    const uint64_t CB = 100000;

    // ---- clean baseline.
    {
        Faults f; f.commits = int(K);
        const Result r = run_scenario(f);
        expect_steps("clean", r, 2);
        CHECK(r.status == HM_ENGINE_OK);
        CHECK(r.committed == 2 * K);
        CHECK(r.del_acc == 2 * K);
        CHECK(r.callback_ns == 2 * K * CB);
        CHECK(r.verify_ns == 0);
        CHECK(r.published == 2 && r.discarded == 0);
    }

    // ---- a throw at each stage before the step finalizes.
    for (int stage = 0; stage <= 3; ++stage) {
        if (stage == 2) continue;                     // callback throws swept below
        Faults f; f.commits = int(K); f.throw_stage = stage;
        const Result r = run_scenario(f);
        char what[64];
        std::snprintf(what, sizeof what, "throw-stage-%d", stage);
        expect_steps(what, r, 2);                     // exactly once, never erased
        CHECK(r.failed_steps == 1);
        CHECK(r.status == HM_ENGINE_E_CAPACITY);
        CHECK(r.published == 1 && r.discarded == 1);  // pending publication discarded
        if (stage >= 3) {
            // The stream had already completed: its commits and delivery survive.
            CHECK(r.committed == 2 * K);
            CHECK(r.del_acc == 2 * K);
        } else {
            CHECK(r.committed == K);
        }
    }

    // ---- a throw after the step finalized must not count it twice or rewrite it.
    {
        Faults f; f.commits = int(K); f.throw_stage = 4;
        const Result r = run_scenario(f);
        expect_steps("throw-after-finalize", r, 2);
        CHECK(r.failed_steps == 0);
        CHECK(r.committed == 2 * K);
        CHECK(r.published == 2 && r.discarded == 0);
        CHECK(r.status == HM_ENGINE_E_CAPACITY);
    }

    // ---- commits preserved when a LATER callback throws (stream 0 completed).
    // Step 1 runs the same two-stream shape and completes cleanly.
    for (int at = 0; at < int(K); ++at) {
        Faults f; f.commits = int(K); f.streams = 2; f.throw_stage = 2; f.throw_at_commit = int(K) + at;
        const Result r = run_scenario(f);
        char what[64];
        std::snprintf(what, sizeof what, "later-callback-throw-%d", at);
        expect_steps(what, r, 2);
        CHECK(r.failed_steps == 1);
        CHECK(r.status == HM_ENGINE_E_CAPACITY);
        CHECK(r.committed == 3 * K);                  // step 1 (2 streams) + completed stream 0
        CHECK(r.del_acc == 3 * K);
        CHECK(r.published == 1 && r.discarded == 1);
        CHECK(r.callback_ns == (3 * K + uint64_t(at)) * CB);
        CHECK(r.verify_ns == 0);
    }

    // ---- an early error exit after callbacks still publishes callback time.
    {
        Faults f; f.commits = int(K); f.fail_stage = 2;
        const Result r = run_scenario(f);
        expect_steps("early-error-exit", r, 2);
        CHECK(r.failed_steps == 1);
        CHECK(r.committed == 2 * K);
        CHECK(r.callback_ns == 2 * K * CB);
        CHECK(r.verify_ns == 0);
    }

    // ---- refusal before/after each commit: the model still commits.
    for (int at = 0; at < int(K); ++at) {
        Faults f; f.commits = int(K); f.refuse_at = at;
        const Result r = run_scenario(f);
        char what[64];
        std::snprintf(what, sizeof what, "refuse-at-%d", at);
        expect_steps(what, r, 2);
        CHECK(r.failed_steps == 1);
        CHECK(r.committed == 2 * K);
        CHECK(r.del_ref == 1);
        CHECK(r.del_sup == K - uint64_t(at) - 1);
        CHECK(r.del_acc == K + uint64_t(at));
        CHECK(r.sink_status == HM_ENGINE_E_PROTOCOL);
        CHECK(r.status == HM_ENGINE_E_PROTOCOL);
    }

    // ---- callbacks outside any verify scope are published, never subtracted.
    {
        Faults f; f.commits = int(K); f.plain_path = true;
        const Result r = run_scenario(f);
        expect_steps("plain-path", r, 2);
        CHECK(r.callback_ns == 2 * K * CB);
        CHECK(r.verify_ns == 0);
    }

    // ---- a disabled engine must not mutate the delivery census.
    {
        Faults f; f.commits = int(K); f.telemetry = false;
        const Result r = run_scenario(f);
        CHECK(r.steps == 0);
        CHECK(r.sink_acc == 0 && r.sink_ref == 0 && r.sink_sup == 0 && r.sink_una == 0);
        CHECK(r.sink_cb_ns == 0);
        CHECK(r.callbacks == int(K));
    }
    {
        Faults f; f.commits = int(K); f.telemetry = false; f.refuse_at = 0;
        const Result r = run_scenario(f);
        CHECK(r.sink_status == HM_ENGINE_E_PROTOCOL);   // the latch is engine state
        CHECK(r.sink_ref == 0);                          // but no census work
    }

    std::printf("mf2_step_controls checks=%d failures=%d\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
