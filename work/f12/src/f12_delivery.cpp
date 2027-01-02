// F12 delivery-honesty test. Drives the REAL TokenSink::emit body (verbatim
// slice of the supplied forward.cpp) plus the patched spec_telemetry.hpp.
// Expected values come from the scripted plan and an independent callback
// ledger, never from telemetry state. No device, no network, one job.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "f12_standin.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

using namespace hmrt;
using namespace hmrt::spec_telem;

static int g_checks = 0;
static int g_failures = 0;
#define CHECK(expr)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(expr)) {                                                           \
            std::printf("FAIL %d: %s\n", __LINE__, #expr);                       \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

static std::atomic<uint64_t> g_allocs{0};
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
void *operator new(std::size_t n) {
    ++g_allocs;
    if (void *p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void *operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void *p) noexcept { std::free(p); }
void operator delete[](void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }
void operator delete[](void *p, std::size_t) noexcept { std::free(p); }
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

// ---------------------------------------------------------------- scripted clock
static uint64_t g_now = 1'000'000'000ull;
static uint64_t script_clock(void *) { return g_now; }

// ---------------------------------------------------------------- injection stub
// Independent ledger: it records what the client saw, without reading the sink.
struct Stub {
    size_t calls = 0;
    size_t refuse_at = 0;      // 1-based call index that refuses; 0 = never
    uint64_t burn_ns = 0;      // scripted clock advance per call
    uint32_t real_burn_us = 0; // optional real busy-wait per call
    std::vector<uint32_t> tokens;
    std::vector<uint32_t> indices;
    std::vector<uint32_t> slots;
};

static int stub_cb(void *ctx, const hm_token_event_t *ev) {
    Stub *s = static_cast<Stub *>(ctx);
    ++s->calls;
    s->tokens.push_back(ev->token_id);
    s->indices.push_back(ev->index);
    s->slots.push_back(ev->slot_index);
    if (s->burn_ns) g_now += s->burn_ns;
    if (s->real_burn_us) {
        const auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::duration_cast<std::chrono::microseconds>(
                   std::chrono::steady_clock::now() - t0).count() < int64_t(s->real_burn_us)) {
        }
    }
    if (s->refuse_at && s->calls == s->refuse_at) return 1;
    return 0;
}

// ---------------------------------------------------------------- scripted plan
struct StreamPlan {
    unsigned slot = 0;       // plan slot index
    int telemetry_slot = 0;  // s->slot as telemetry sees it
    uint64_t gen = 0;
    uint32_t proposed = 0;
    uint32_t verify_rows = 1;
    std::vector<uint32_t> drafts;
    std::vector<uint32_t> tokens;
};

struct StepResult {
    std::string step_line;
    uint64_t verify_window_ns = 0;
};

static std::string read_tmp(FILE *fp) {
    std::fflush(fp);
    std::fseek(fp, 0, SEEK_END);
    const long n = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    std::string s(size_t(n > 0 ? n : 0), '\0');
    if (n > 0) s.resize(std::fread(s.data(), 1, size_t(n), fp));
    return s;
}

static bool has(const std::string &s, const char *needle) {
    return s.find(needle) != std::string::npos;
}

// Mirrors the production call order of forward.cpp: begin_step/begin_plan,
// add_stream per run, one shared verify HostPhase, per-run emit loop with sink
// deltas, complete_stream, verify stop, callback exclusion, finalize.
static StepResult replay_spec_step(Engine &e, TokenSink &sink, std::vector<SeqState> &seqs,
                                   const std::vector<StreamPlan> &streams, uint64_t engine_steps,
                                   int status, uint64_t compute_ns, FILE *out) {
    SpecTelemetry &t = e.spec_telemetry;
    StepResult res;
    t.begin_step_at(g_now);
    uint32_t rows = 0;
    for (const auto &s : streams) rows += s.verify_rows;
    t.begin_plan(rows);
    for (const auto &s : streams)
        t.add_stream(uint32_t(s.telemetry_slot), s.proposed, s.verify_rows, true,
                     DraftSource::DSpine2, s.gen);
    const uint64_t v0 = g_now;
    HostPhase verify(t, Phase::Verify);
    g_now += compute_ns; // target/verify compute, no callbacks
    for (const auto &s : streams) {
        SeqState &st = seqs[s.slot];
        const uint32_t acc0 = sink.delivered_accepted;
        const uint32_t ref0 = sink.delivered_refused;
        const uint32_t sup0 = sink.delivered_suppressed;
        const uint32_t una0 = sink.delivered_unattempted;
        uint32_t committed = 0;
        for (uint32_t tok : s.tokens) {
            sink.emit(st, s.slot, tok);
            ++committed;
            if (st.finished) break;
        }
        const VerifierDecision decision =
            decision_from_tokens(s.drafts.data(), s.proposed, s.tokens.data(), committed);
        const VerifyObservation obs = observe_verify_decision(
            s.drafts.data(), s.proposed, s.tokens.data(), committed, s.verify_rows,
            std::numeric_limits<uint32_t>::max(), st.sp.eos_token_id, &decision);
        TokenDelivery d;
        d.accepted = sink.delivered_accepted - acc0;
        d.refused = sink.delivered_refused - ref0;
        d.suppressed = sink.delivered_suppressed - sup0;
        d.unattempted = sink.delivered_unattempted - una0;
#ifdef F12_BUG_SUPPRESSED_AS_ACCEPTED
        d.accepted += d.suppressed;
        d.suppressed = 0;
#endif
#ifdef F12_BUG_UNATTEMPTED_AS_ACCEPTED
        d.accepted += d.unattempted;
        d.unattempted = 0;
#endif
        t.complete_stream(uint32_t(s.telemetry_slot), obs, false, s.gen, &d);
    }
    verify.stop();
    res.verify_window_ns = g_now - v0;
#ifndef F12_BUG_NO_EXCLUDE
    if (sink.callback_ns) t.exclude_phase_ns(Phase::Verify, sink.callback_ns);
#endif
    // status < 0 means "the engine status the sink actually latched".
    t.finalize_step(out, engine_steps, status < 0 ? int(sink.status) : status, g_now);
    if (out) res.step_line = read_tmp(out);
    return res;
}

// Plain (non-speculative) step: production builds the verify HostPhase with
// Phase::None, so there is no verify scope to exclude from.
static StepResult replay_plain_step(Engine &e, TokenSink &sink, std::vector<SeqState> &seqs,
                                    const std::vector<StreamPlan> &streams, uint64_t engine_steps,
                                    int status, FILE *out) {
    SpecTelemetry &t = e.spec_telemetry;
    StepResult res;
    t.begin_step_at(g_now);
    t.begin_plan(uint32_t(streams.size()));
    for (const auto &s : streams)
        t.add_stream(uint32_t(s.telemetry_slot), 0u, 1u, true, DraftSource::None, s.gen);
    const uint64_t v0 = g_now;
    HostPhase verify(t, Phase::None);
    for (const auto &s : streams) {
        SeqState &st = seqs[s.slot];
        const uint32_t acc0 = sink.delivered_accepted;
        const uint32_t ref0 = sink.delivered_refused;
        const uint32_t sup0 = sink.delivered_suppressed;
        const uint32_t una0 = sink.delivered_unattempted;
        sink.emit(st, s.slot, s.tokens.front());
        TokenDelivery d;
        d.accepted = sink.delivered_accepted - acc0;
        d.refused = sink.delivered_refused - ref0;
        d.suppressed = sink.delivered_suppressed - sup0;
        d.unattempted = sink.delivered_unattempted - una0;
        t.complete_plain(uint32_t(s.telemetry_slot), 1u, false, s.gen, &d);
    }
    verify.stop();
    res.verify_window_ns = g_now - v0;
    t.finalize_step(out, engine_steps, status < 0 ? int(sink.status) : status, g_now);
    if (out) res.step_line = read_tmp(out);
    return res;
}

static void init_engine(Engine &e, uint32_t slots, uint64_t step_id) {
    e.cfg.rank = 0;
    e.plan.step_id = step_id;
    e.plan.slots.resize(slots);
    for (uint32_t i = 0; i < slots; ++i) {
        e.plan.slots[i].seq_id = 9000u + i;
        e.plan.slots[i].kind = 0;
    }
    e.spec_telemetry.set_clock(&script_clock, nullptr);
}

static std::vector<SeqState> make_seqs(uint32_t slots) {
    std::vector<SeqState> v(slots);
    for (uint32_t i = 0; i < slots; ++i) {
        v[i].seq_id = 9000u + i;
        v[i].slot = int(i);
        v[i].alloc_gen = 0;
    }
    return v;
}

static uint32_t gen_index(const SpecTelemetry &t, uint32_t slot, uint64_t gen) {
    for (uint32_t i = 0; i < t.slot_gen_count(); ++i)
        if (t.slot_gen(i).slot == slot && t.slot_gen(i).alloc_gen == gen) return i;
    return UINT32_MAX;
}

// ---------------------------------------------------------------- T1
// A refusal in slot 1 must separate model commits from delivered callbacks,
// by slot and by slot-generation, and must not change the engine status.
static void test_refusal_separation() {
    Engine e; init_engine(e, 2, 42);
    CHECK(e.spec_telemetry.configure(true, 0xF1200001ULL));
    auto seqs = make_seqs(2);
    seqs[0].alloc_gen = 7;
    seqs[1].alloc_gen = 9;
    Stub stub;
    stub.refuse_at = 4; // slot 0 delivers 3, slot 1 refuses on its first token
    TokenSink sink{e, stub_cb, &stub};

    std::vector<StreamPlan> streams(2);
    streams[0] = {0u, 0, 7, 2u, 3u, {11u, 12u}, {11u, 12u, 13u}};
    streams[1] = {1u, 1, 9, 2u, 3u, {21u, 22u}, {21u, 22u, 23u}};

    FILE *fp = std::tmpfile();
    CHECK(fp != nullptr);
    const StepResult res = replay_spec_step(e, sink, seqs, streams, 1, -1, 0u, fp);
    std::fclose(fp);

    // Independent ledger: the client saw exactly 4 callbacks, in plan order.
    CHECK(stub.calls == 4u);
    CHECK(stub.tokens == std::vector<uint32_t>({11u, 12u, 13u, 21u}));
    CHECK(stub.indices == std::vector<uint32_t>({0u, 1u, 2u, 0u}));
    // The model still committed every token; the engine status is unchanged.
    CHECK(seqs[0].emitted == 3u && seqs[1].emitted == 3u);
    CHECK(seqs[1].history.tokens == std::vector<uint32_t>({21u, 22u, 23u}));
    CHECK(sink.status == HM_ENGINE_E_PROTOCOL);
    // Sink census: every commit is classified exactly once.
    CHECK(sink.delivered_accepted == 3u && sink.delivered_refused == 1u);
    CHECK(sink.delivered_suppressed == 2u && sink.delivered_unattempted == 0u);
    CHECK(sink.delivered_accepted + sink.delivered_refused + sink.delivered_suppressed +
              sink.delivered_unattempted == 6u);

    const SpecTelemetry &t = e.spec_telemetry;
    const DeliveryCensus &d = t.delivery_census();
    CHECK(d.accepted == 3u && d.refused == 1u && d.suppressed == 2u && d.unattempted == 0u);
    CHECK(d.streams == 2u && d.incomplete_streams == 1u);
    CHECK(!d.ok());
    CHECK(t.slot_delivery(0).accepted == 3u && t.slot_delivery(0).refused == 0u);
    CHECK(t.slot_delivery(1).accepted == 0u && t.slot_delivery(1).refused == 1u);
    CHECK(t.slot_delivery(1).suppressed == 2u);
    const uint32_t g0 = gen_index(t, 0u, 7u), g1 = gen_index(t, 1u, 9u);
    CHECK(g0 != UINT32_MAX && g1 != UINT32_MAX);
    if (g0 != UINT32_MAX && g1 != UINT32_MAX) {
        CHECK(t.gen_delivery(g0).accepted == 3u && t.gen_delivery(g0).suppressed == 0u);
        CHECK(t.gen_delivery(g1).refused == 1u && t.gen_delivery(g1).suppressed == 2u);
        CHECK(t.gen_delivery(g1).incomplete_streams == 1u);
    }
    // Model commits are not delivery.
    CHECK(t.total_stats().committed == 6u);
    CHECK(d.accepted != t.total_stats().committed);

    DiagnosticSnapshot snap;
    CHECK(t.diagnostics(snap));
    CHECK(snap.delivery_accepted == 3u && snap.delivery_refused == 1u);
    CHECK(snap.delivery_suppressed == 2u && snap.delivery_unattempted == 0u);
    CHECK(snap.delivery_incomplete_streams == 1u);

    // Observed bytes: the frame must say what the ledger says.
    CHECK(has(res.step_line, "\"event\":\"step\""));
    CHECK(has(res.step_line, "\"ok\":false,\"status\":9"));
    CHECK(has(res.step_line, "\"delivery\":{\"accepted\":3,\"refused\":1,\"suppressed\":2,"
                             "\"unattempted\":0,\"streams\":2,\"incomplete_streams\":1,"
                             "\"ok\":false}"));
    CHECK(has(res.step_line, "\"delivered_accepted\":0,\"delivered_refused\":1,"
                             "\"delivered_suppressed\":2,\"delivered_unattempted\":0"));
    CHECK(has(res.step_line, "\"phase_scope\":\"shared_batch_non_additive;"
                             "verify_excludes_client_callback\""));
    CHECK(res.step_line.find("nan") == std::string::npos);
    CHECK(res.step_line.find("inf") == std::string::npos);
    e.spec_telemetry.stop_output();
}

// ---------------------------------------------------------------- T2
// Callback wall time must leave the verify scope for every slot, and must be
// published, not silently dropped.
static void test_verify_excludes_callback_time() {
    Engine e; init_engine(e, 2, 43);
    CHECK(e.spec_telemetry.configure(true, 0xF1200002ULL));
    auto seqs = make_seqs(2);
    Stub stub;
    stub.burn_ns = 5'000'000ull; // 5 ms of client time per callback
    TokenSink sink{e, stub_cb, &stub};
    std::vector<StreamPlan> streams(2);
    streams[0] = {0u, 0, 1, 2u, 3u, {11u, 12u}, {11u, 12u, 13u}};
    streams[1] = {1u, 1, 1, 2u, 3u, {21u, 22u}, {21u, 22u, 23u}};
    const uint64_t compute_ns = 1'000'000ull;
    FILE *fp = std::tmpfile();
    CHECK(fp != nullptr);
    const StepResult res =
        replay_spec_step(e, sink, seqs, streams, 1, -1, compute_ns, fp);
    std::fclose(fp);

    CHECK(stub.calls == 6u);
    CHECK(sink.callback_ns == 30'000'000ull);
    CHECK(res.verify_window_ns == compute_ns + 30'000'000ull);
    const SpecTelemetry &t = e.spec_telemetry;
    CHECK(t.callback_ns() == 30'000'000ull);
    DiagnosticSnapshot snap;
    CHECK(t.diagnostics(snap) && snap.callback_ns == 30'000'000ull);
    // verify_ms is the compute scope only; callback_ms carries the rest.
    CHECK(has(res.step_line, "\"verify_ms\":1.000000"));
    CHECK(has(res.step_line, "\"callback_ms\":30.000000"));
    CHECK(has(res.step_line, "\"delivery\":{\"accepted\":6,\"refused\":0,"
                             "\"suppressed\":0,\"unattempted\":0,\"streams\":2,"
                             "\"incomplete_streams\":0,\"ok\":true}"));
    e.spec_telemetry.stop_output();
}

// ---------------------------------------------------------------- T3
// A slow callback in slot 0 must not be charged to the later slot's verify.
static void test_later_slots_not_charged() {
    Engine e; init_engine(e, 2, 44);
    CHECK(e.spec_telemetry.configure(true, 0xF1200003ULL));
    auto seqs = make_seqs(2);
    Stub stub;
    stub.refuse_at = 1;        // first callback refuses: everything later is suppressed
    stub.burn_ns = 7'000'000ull;
    TokenSink sink{e, stub_cb, &stub};
    std::vector<StreamPlan> streams(2);
    streams[0] = {0u, 0, 1, 2u, 3u, {11u, 12u}, {11u, 12u, 13u}};
    streams[1] = {1u, 1, 1, 2u, 3u, {21u, 22u}, {21u, 22u, 23u}};
    const uint64_t compute_ns = 2'000'000ull;
    FILE *fp = std::tmpfile();
    CHECK(fp != nullptr);
    const StepResult res =
        replay_spec_step(e, sink, seqs, streams, 1, -1, compute_ns, fp);
    std::fclose(fp);
    CHECK(stub.calls == 1u);
    CHECK(sink.callback_ns == 7'000'000ull);
    CHECK(sink.delivered_refused == 1u && sink.delivered_suppressed == 5u);
    const SpecTelemetry &t = e.spec_telemetry;
    CHECK(t.slot_delivery(1).suppressed == 3u && t.slot_delivery(1).accepted == 0u);
    // The shared verify scope keeps only compute; nothing leaks into slot 1.
    CHECK(has(res.step_line, "\"verify_ms\":2.000000"));
    CHECK(has(res.step_line, "\"callback_ms\":7.000000"));
    e.spec_telemetry.stop_output();
}

// ---------------------------------------------------------------- T4
// No callback configured, or a non-zero rank, is not successful delivery.
static void test_unattempted_is_not_success() {
    {
        Engine e; init_engine(e, 1, 45);
        CHECK(e.spec_telemetry.configure(true, 0xF1200004ULL));
        auto seqs = make_seqs(1);
        TokenSink sink{e, nullptr, nullptr};
        std::vector<StreamPlan> streams(1);
        streams[0] = {0u, 0, 1, 2u, 3u, {11u, 12u}, {11u, 12u, 13u}};
        FILE *fp = std::tmpfile();
        CHECK(fp != nullptr);
        const StepResult res = replay_spec_step(e, sink, seqs, streams, 1, -1, 0u, fp);
        std::fclose(fp);
        CHECK(sink.delivered_unattempted == 3u && sink.delivered_accepted == 0u);
        CHECK(!e.spec_telemetry.delivery_census().ok());
        CHECK(has(res.step_line, "\"unattempted\":3"));
        CHECK(has(res.step_line, "\"ok\":false}"));
        e.spec_telemetry.stop_output();
    }
    {
        Engine e; init_engine(e, 1, 46);
        e.cfg.rank = 1;
        CHECK(e.spec_telemetry.configure(true, 0xF1200005ULL));
        auto seqs = make_seqs(1);
        Stub stub;
        TokenSink sink{e, stub_cb, &stub};
        std::vector<StreamPlan> streams(1);
        streams[0] = {0u, 0, 1, 2u, 3u, {11u, 12u}, {11u, 12u, 13u}};
        replay_spec_step(e, sink, seqs, streams, 1, -1, 0u, nullptr);
        CHECK(stub.calls == 0u);
        CHECK(sink.delivered_unattempted == 3u);
        CHECK(!e.spec_telemetry.delivery_census().ok());
        e.spec_telemetry.stop_output();
    }
}

// ---------------------------------------------------------------- T5
// The same slot with two generations keeps two separate delivery censuses.
static void test_generations_are_separate() {
    Engine e; init_engine(e, 1, 47);
    CHECK(e.spec_telemetry.configure(true, 0xF1200006ULL));
    auto seqs = make_seqs(1);
    Stub stub;
    stub.refuse_at = 4; // first generation delivers 3, second refuses immediately
    TokenSink sink{e, stub_cb, &stub};
    std::vector<StreamPlan> a(1), b(1);
    a[0] = {0u, 0, 100, 2u, 3u, {11u, 12u}, {11u, 12u, 13u}};
    b[0] = {0u, 0, 200, 2u, 3u, {21u, 22u}, {21u, 22u, 23u}};
    replay_spec_step(e, sink, seqs, a, 1, -1, 0u, nullptr);
    replay_spec_step(e, sink, seqs, b, 2, -1, 0u, nullptr);
    const SpecTelemetry &t = e.spec_telemetry;
    const uint32_t ga = gen_index(t, 0u, 100u), gb = gen_index(t, 0u, 200u);
    CHECK(ga != UINT32_MAX && gb != UINT32_MAX && ga != gb);
    if (ga != UINT32_MAX && gb != UINT32_MAX) {
        CHECK(t.gen_delivery(ga).accepted == 3u && t.gen_delivery(ga).refused == 0u);
        CHECK(t.gen_delivery(gb).accepted == 0u && t.gen_delivery(gb).refused == 1u);
        CHECK(t.gen_delivery(gb).suppressed == 2u);
        CHECK(t.gen_delivery(ga).ok() && !t.gen_delivery(gb).ok());
    }
    // The slot aggregate holds both generations.
    CHECK(t.slot_delivery(0).accepted == 3u && t.slot_delivery(0).refused == 1u);
    e.spec_telemetry.stop_output();
}

// ---------------------------------------------------------------- T6
// Plain path: one commit, one callback, same separation.
static void test_plain_path() {
    Engine e; init_engine(e, 2, 48);
    CHECK(e.spec_telemetry.configure(true, 0xF1200007ULL));
    auto seqs = make_seqs(2);
    Stub stub;
    stub.refuse_at = 2;
    TokenSink sink{e, stub_cb, &stub};
    std::vector<StreamPlan> streams(2);
    streams[0] = {0u, 0, 5, 0u, 1u, {}, {31u}};
    streams[1] = {1u, 1, 6, 0u, 1u, {}, {32u}};
    FILE *fp = std::tmpfile();
    CHECK(fp != nullptr);
    const StepResult res = replay_plain_step(e, sink, seqs, streams, 1, -1, fp);
    std::fclose(fp);
    CHECK(stub.calls == 2u);
    CHECK(sink.delivered_accepted == 1u && sink.delivered_refused == 1u);
    CHECK(sink.delivered_suppressed == 0u);
    const SpecTelemetry &t = e.spec_telemetry;
    CHECK(t.delivery_census().accepted == 1u && t.delivery_census().refused == 1u);
    CHECK(t.slot_delivery(0).accepted == 1u && t.slot_delivery(1).refused == 1u);
    CHECK(t.total_stats().committed == 2u);
    CHECK(has(res.step_line, "\"outcome\":\"plain\""));
    CHECK(has(res.step_line, "\"delivery\":{\"accepted\":1,\"refused\":1"));
    e.spec_telemetry.stop_output();
}

// ---------------------------------------------------------------- T7
// Observed bytes against the delivery ledger, and no hot-path allocation.
static void test_bytes_and_allocations() {
    Engine e; init_engine(e, 2, 49);
    CHECK(e.spec_telemetry.configure(true, 0xF1200008ULL));
    auto seqs = make_seqs(2);
    Stub stub;
    stub.refuse_at = 5;
    TokenSink sink{e, stub_cb, &stub};
    std::vector<StreamPlan> streams(2);
    streams[0] = {0u, 0, 1, 2u, 3u, {11u, 12u}, {11u, 12u, 13u}};
    streams[1] = {1u, 1, 1, 2u, 3u, {21u, 22u}, {21u, 22u, 23u}};
    replay_spec_step(e, sink, seqs, streams, 1, -1, 0u, nullptr);

    FILE *fp = std::tmpfile();
    CHECK(fp != nullptr);
    const bool ok = e.spec_telemetry.emit_drain(fp, 1u, true);
    const std::string out = read_tmp(fp);
    std::fclose(fp);
    CHECK(ok);
    const OutputHealth h = e.spec_telemetry.output_health();
    CHECK(h.loss_consistent());
    CHECK(h.bytes_written == uint64_t(out.size()));
    CHECK(h.records_written == h.records_attempted);
    CHECK(has(out, "\"event\":\"drain\""));
    CHECK(has(out, "\"delivery\":{\"accepted\":4,\"refused\":1,\"suppressed\":1,"
                     "\"unattempted\":0,\"streams\":2,\"incomplete_streams\":1,"
                     "\"ok\":false}"));
    // Per-generation delivery rows travel in the aggregate detail frames.
    CHECK(has(out, "\"delivered_refused\":1"));
    CHECK(has(out, "\"delivered_suppressed\":1"));

    // Allocation control around a fresh emit loop with telemetry enabled.
    // The stand-in history ring and the independent stub ledger are pre-sized so
    // the window measures the sink, not the harness.
    Stub stub2;
    stub2.tokens.reserve(4096);
    stub2.indices.reserve(4096);
    stub2.slots.reserve(4096);
    Engine e2; init_engine(e2, 1, 50);
    CHECK(e2.spec_telemetry.configure(true, 0xF1200009ULL));
    auto seqs2 = make_seqs(1);
    seqs2[0].history.tokens.reserve(4096);
    TokenSink sink2{e2, stub_cb, &stub2};
    const uint64_t a0 = g_allocs.load();
    for (int i = 0; i < 200; ++i) sink2.emit(seqs2[0], 0u, uint32_t(100 + i));
    CHECK(g_allocs.load() == a0);
    CHECK(sink2.delivered_accepted == 200u);
    e2.spec_telemetry.stop_output();
    e.spec_telemetry.stop_output();
}

// ---------------------------------------------------------------- T8
// Real wall clock: a callback that actually burns time must be excluded from
// verify and reported as callback time (loose bounds, real clocks are noisy).
static void test_real_clock_exclusion() {
    Engine e; init_engine(e, 1, 51);
    // Real steady clock for this test: the sink and HostPhase must agree.
    e.spec_telemetry.set_clock(nullptr, nullptr);
    CHECK(e.spec_telemetry.configure(true, 0xF120000AULL));
    auto seqs = make_seqs(1);
    Stub stub;
    stub.tokens.reserve(64);
    stub.indices.reserve(64);
    stub.slots.reserve(64);
    stub.real_burn_us = 2000;
    TokenSink sink{e, stub_cb, &stub};
    SpecTelemetry &t = e.spec_telemetry;
    t.begin_step_at(spec_telem::now_ns());
    t.begin_plan(1u);
    CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, 1u));
    const uint64_t wall0 = spec_telem::now_ns();
    HostPhase verify(t, Phase::Verify);
    TokenDelivery d;
    const uint32_t acc0 = sink.delivered_accepted;
    sink.emit(seqs[0], 0u, 77u);
    d.accepted = sink.delivered_accepted - acc0;
    t.complete_plain(0u, 1u, false, 1u, &d);
    verify.stop();
    const uint64_t verify_before = t.phase_ns(Phase::Verify);
    if (sink.callback_ns) t.exclude_phase_ns(Phase::Verify, sink.callback_ns);
    const uint64_t verify_after = t.phase_ns(Phase::Verify);
    const uint64_t wall = spec_telem::delta_ns(wall0, spec_telem::now_ns());
    CHECK(sink.callback_ns >= 1'000'000ull);
    CHECK(verify_before >= sink.callback_ns);
    CHECK(verify_after == verify_before - sink.callback_ns);
    CHECK(verify_after < wall);
    t.finalize_step(nullptr, 1u, int(sink.status), spec_telem::now_ns());
    CHECK(t.callback_ns() == sink.callback_ns);
    e.spec_telemetry.stop_output();
}

// ---------------------------------------------------------------- T9
// Per-slot and per-generation partial-unreached counts, kept beside the
// run-wide census instead of only inside it.
static void test_partial_unreached_per_slot() {
    Engine e; init_engine(e, 1, 52);
    CHECK(e.spec_telemetry.configure(true, 0xF120000BULL));
    auto seqs = make_seqs(1);
    Stub stub;
    TokenSink sink{e, stub_cb, &stub};
    std::vector<StreamPlan> streams(1);
    // 3 proposals planned, 1 reached: a truncated stream.
    streams[0] = {0u, 0, 31, 3u, 4u, {11u, 12u, 13u}, {11u}};
    FILE *fp = std::tmpfile();
    CHECK(fp != nullptr);
    const StepResult res = replay_spec_step(e, sink, seqs, streams, 1, -1, 0u, fp);
    std::fclose(fp);
    const SpecTelemetry &t = e.spec_telemetry;
    CHECK(t.unverified_census().partial_streams == 1u);
    CHECK(t.unverified_census().partial_unreached == 2u);
    CHECK(t.slot_unverified_stats(0).partial_streams == 1u);
    CHECK(t.slot_unverified_stats(0).partial_unreached == 2u);
    const uint32_t g = gen_index(t, 0u, 31u);
    CHECK(g != UINT32_MAX);
    if (g != UINT32_MAX) {
        CHECK(t.gen_unverified_stats(g).partial_streams == 1u);
        CHECK(t.gen_unverified_stats(g).partial_unreached == 2u);
    }
    CHECK(has(res.step_line, "\"outcome\":\"truncated\""));
    CHECK(sink.delivered_accepted == 1u);
    e.spec_telemetry.stop_output();
}

int main() {
    test_refusal_separation();
    test_verify_excludes_callback_time();
    test_later_slots_not_charged();
    test_unattempted_is_not_success();
    test_generations_are_separate();
    test_plain_path();
    test_bytes_and_allocations();
    test_real_clock_exclusion();
    test_partial_unreached_per_slot();
    std::printf("f12_checks=%d failures=%d\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
