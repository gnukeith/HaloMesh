#include "types.inc"
#include <array>
#include <new>
#include <string>
#include <string_view>

struct FileTelemetry : spec_telem::SpecTelemetry {
    FILE *out = nullptr;
    bool finalize_step_queued(uint64_t n, int status, uint64_t end) {
        return finalize_step(out, n, status, end);
    }
    bool maybe_emit_periodic_queued(uint64_t n) { return maybe_emit_periodic(out, n); }
};

struct SlotMeta { uint64_t seq_id; uint32_t kind, draft_source; SampleParams sp; };
struct StepPlan {
    std::vector<SlotMeta> slots;
    uint64_t step_id;
    struct Row { uint32_t flags; }; std::vector<Row> rows;
    bool spec_verify = true;
    uint32_t spec_drafts[128]{};
};
#include "engine.inc"
using spec_telem::DiagnosticSnapshot;
struct Snapshot {
    FileTelemetry &t;
    uint64_t run_id;
#include "snapshot.inc"
};

constexpr unsigned HM_DRAFT_SOURCE_SUFFIX = 1, HM_DRAFT_SOURCE_TEMPLATE = 2;
static bool spec_greedy(const SampleParams &) { return true; }
static int step_plan_broadcast(Engine &, const StepPlan &, bool) { return HM_ENGINE_OK; }
static int snapshot_publish(Engine &) { return HM_ENGINE_OK; }
static void emit_mr_ffn_telemetry(Engine &) {}
static void maybe_emit_step_profile(Engine &) {}

static std::string_view mode;
static std::array<SeqState, 32> seq;
static unsigned planned_streams = 0;
static int fault, calls, ack, refused, prefill_calls;

// TokenSink is placed in static storage (by execute_and_clear_images) so its
// census can still be read after a callback exception unwinds the step.
alignas(TokenSink) static unsigned char g_sink_storage[sizeof(TokenSink)];
static TokenSink *g_sink = nullptr;

static int callback(void *, const hm_token_event_t *ev) {
    prefill_calls += !!(ev->flags & 8u);
    const int i = calls++;
    if (mode == "throw" && i == fault) throw i;
    if (mode == "refuse" && i == fault) { ++refused; return 1; }
    ++ack;
    return 0;
}

static int step_plan_build(Engine &e, const hm_step_batch_t &b, StepPlan &p) {
    p = {};
    p.step_id = b.step_id;
    unsigned n = mode == "split" ? 24 : mode == "throw" ? 2 : 1;
    planned_streams = n;
    for (unsigned i = 0; i < n; ++i) {
        auto &s = seq[i];
        s.slot = int(i);
        s.alloc_gen = b.step_id;
        s.seq_id = 100 * b.step_id + i;
        e.slot_seq[i] = &s;
        p.slots.push_back({s.seq_id, mode == "prefill", HM_DRAFT_SOURCE_SUFFIX, {}});
        for (unsigned j = 0; j < 4; ++j) {
            p.spec_drafts[4*i+j] = 11+j;
            p.rows.push_back({2});
        }
    }
    return HM_ENGINE_OK;
}

static int execute_and_clear_images(Engine &e, const StepPlan &plan, hm_token_cb_t cb, void *ctx) {
    struct Run { unsigned slot_index, seqslot, row0, count; };
    std::vector<Run> runs;
    for (unsigned i = 0; i < plan.slots.size(); ++i)
        runs.push_back({i,i,4*i,4});
    const bool spec_telem_on = e.spec_telemetry.enabled();
#include "plan.inc"
    CallbackTimeScope cb_time{e};
    cb_time.in_verify = true;
    spec_telem::HostPhase verify_phase(e.spec_telemetry, spec_telem::Phase::Verify);
    TokenSink &sink = *new (static_cast<void *>(g_sink_storage)) TokenSink{e, cb, ctx};
    g_sink = &sink;
    cb_time.sink = &sink;
    for (const auto &run : runs) {
        auto *s = e.slot_seq[run.seqslot];
        const auto &sp = s->sp;
        const bool prefill = plan.slots[run.slot_index].kind == 1;
        const unsigned count = run.count, valid_rows = count, remaining = 8;
        std::vector<uint32_t> emitted_tokens{11,12,13,21};
        if (prefill) emitted_tokens.resize(1);
        const auto decision = spec_telem::decision_from_tokens(
            plan.spec_drafts + run.row0, 3, emitted_tokens.data(), emitted_tokens.size());
#include "emit.inc"
    }
    auto finish = [&]() { return sink.status; };
#include "gen_tail.inc"
}
#include "gen_funcs.inc"

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    mode = argv[1];
    fault = std::stoi(argv[2]);
    hm_engine e;
    e.omit_text = true;
    auto &t = e.spec_telemetry;
    if (!t.configure(true, 42) || !(t.out = std::fopen("capture", "wb"))) return 2;
    const unsigned steps = mode == "reuse" ? 2 : 1;
    std::string step_entries;
    for (unsigned i = 1; i <= steps; ++i) {
        seq = {};
        planned_streams = 0;
        g_sink = nullptr;
        const int calls0 = calls, ack0 = ack, refused0 = refused, prefill0 = prefill_calls;
        hm_step_batch_t batch{i};
        const int status = hm_engine_step_batch(&e, &batch, mode == "absent" ? nullptr : callback, nullptr);
        unsigned committed = 0;
        std::string per_stream;
        for (unsigned j = 0; j < 32; ++j) {
            if (j) per_stream += ",";
            per_stream += std::to_string(seq[j].history.v.size());
            committed += static_cast<unsigned>(seq[j].history.v.size());
        }
        char buf[2048];
        std::snprintf(buf, sizeof buf,
            "%s{\"step_index\":%u,\"return_status\":%d,\"planned_streams\":%u,"
            "\"history_len\":%u,\"history_per_stream\":[%s],"
            "\"calls\":%d,\"ack\":%d,\"refused\":%d,\"prefill_calls\":%d,"
            "\"sink_accepted\":%u,\"sink_refused\":%u,\"sink_suppressed\":%u,"
            "\"sink_unattempted\":%u,\"sink_callback_ns\":%llu,\"sink_status\":%d}",
            step_entries.empty() ? "" : ",", i, status, planned_streams, committed,
            per_stream.c_str(), calls - calls0, ack - ack0, refused - refused0,
            prefill_calls - prefill0,
            g_sink ? g_sink->delivered_accepted : 0u,
            g_sink ? g_sink->delivered_refused : 0u,
            g_sink ? g_sink->delivered_suppressed : 0u,
            g_sink ? g_sink->delivered_unattempted : 0u,
            static_cast<unsigned long long>(g_sink ? g_sink->callback_ns : 0ull),
            g_sink ? static_cast<int>(g_sink->status) : -1);
        step_entries += buf;
    }
    const bool complete_arg = mode != "incomplete";
    const bool ok = t.emit_drain(t.out, e.step_counter, complete_arg);
    const bool closed = std::fclose(t.out) == 0;
    if (!closed || ok != complete_arg) return 2;
    Snapshot{t, 42}.write_snapshot("final");
    std::printf("{\"mode\":\"%.*s\",\"fault\":%d,\"engine_step_counter\":%llu,"
                "\"drain_complete_arg\":%s,\"drain_return\":%s,\"steps\":[%s]}\n",
                static_cast<int>(mode.size()), mode.data(), fault,
                static_cast<unsigned long long>(e.step_counter),
                complete_arg ? "true" : "false", ok ? "true" : "false",
                step_entries.c_str());
    return 0;
}
