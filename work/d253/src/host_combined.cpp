// d165 MF2/MF6 producer challenge harness: real slices from tree under test + injectable host.
#include "spec_telemetry.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <ctime>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#define HM_RUNTIME_API
#include "gen_flags.inc"
namespace spec_telem = hmrt::spec_telem;
typedef int hm_engine_status_t;
enum : int { HM_ENGINE_OK=0, HM_ENGINE_E_INVALID=1, HM_ENGINE_E_RDMA=2,
             HM_ENGINE_E_PROTOCOL=3, HM_ENGINE_E_CAPACITY=4, HM_ENGINE_E_HIP=5, HM_ENGINE_E_LOAD=6 };
constexpr unsigned HM_STEP_MAX_SLOTS = 32, kSpecSlots = 8, kMaxRows = 512;
constexpr unsigned HM_DRAFT_SOURCE_SUFFIX=1, HM_DRAFT_SOURCE_TEMPLATE=2;
struct hm_token_event_t { uint64_t seq_id; uint32_t slot_index, token_id, index, flags; uint64_t step_id;
                          const uint8_t *text; uint32_t text_len; };
typedef int (*hm_token_cb_t)(void *, const hm_token_event_t *);
struct SampleParams { uint32_t eos_token_id=0, flags=0; };
struct FaultThrow { int i; };
struct FaultAppend { int i; };
struct FaultTok { int i; };
static int g_append_fault=-1, g_append_calls=0, g_tok_fault=-1, g_tok_calls=0;
struct History {
    std::vector<uint32_t> v;
    void append(uint32_t t, bool=false) {
        int i=g_append_calls++;
        if (i==g_append_fault) throw FaultAppend{i};
        v.push_back(t);
    }
    uint32_t at(uint32_t i) const { return v[i]; }
    uint32_t end=0;
};
struct SeqState {
    SampleParams sp; uint64_t seq_id=1; uint32_t emitted=0; History history; bool finished=false;
    int slot=0; uint64_t alloc_gen=1; uint32_t processed=0, pending_draft_count=0;
    std::vector<float> pending_q_probs; bool pending_q_deterministic=false; bool host_prefill=false;
    void observe(uint32_t,uint32_t) {} uint32_t available_drafts() const { return 0; }
};
struct SlotMeta { uint64_t seq_id=1; uint32_t kind=0, draft_source=0; SampleParams sp; uint32_t token_count=0; };
struct RowPlan { uint64_t seq_id=0; uint32_t abs_pos=0, token_id=0, kind=0, slot_index=0, image_embed_row=0, flags=0; };
struct StepPlan { std::vector<SlotMeta> slots; std::vector<RowPlan> rows; uint64_t step_id=0; bool spec_verify=true;
                  uint32_t spec_replay=0; uint32_t spec_drafts[512]{}; };
struct hm_step_batch_t { uint64_t step_id=0; };
struct StepProfiler { int published=0, discarded=0; };
struct FileTelemetry : spec_telem::SpecTelemetry {
    FILE *out=nullptr;
    bool finalize_step_queued(uint64_t n,int st,uint64_t end){ return finalize_step(out,n,st,end); }
    bool maybe_emit_periodic_queued(uint64_t n){ return maybe_emit_periodic(out,n); }
};
struct Engine {
    struct Cfg { uint32_t rank=0; } cfg;
    bool fabric_ready=true; std::atomic<bool> fabric_fatal{false};
    std::mutex step_mu, fabric_mu; FileTelemetry spec_telemetry; StepPlan plan;
    uint64_t last_step_id=0, step_counter=0; bool decode_telemetry=false, omit_text=true;
    uint64_t suffix_limit=0; void *stream=nullptr; bool adaptive=false;
    struct { bool dspine2=false, dfly=false; } w;
    StepProfiler prof_storage{}; StepProfiler *prof=&prof_storage;
    SeqState *slot_seq[HM_STEP_MAX_SLOTS]{};
};
struct hm_engine : Engine {}; typedef hm_engine hm_engine_t;
static StepProfiler *step_prof(Engine &e){ return e.prof; }
namespace step_profile {
enum class Stage { Draft, Proposal, Verify, Rollback, LmHead, Sampling };
struct StageScope { StageScope(StepProfiler*, Stage, void*) {} };
inline void finish_publication(StepProfiler *p, bool ok) noexcept { if(!p) return; if(ok) ++p->published; else ++p->discarded; }
}
#include "gen_types.inc"
static void tokenizer_text(Engine &, SeqState &, uint32_t, std::string *out) {
    int i=g_tok_calls++; if (i==g_tok_fault) throw FaultTok{i}; out->assign("t");
}
static int hipPeekAtLastError(){ return 0; }
static hm_engine_status_t validate_engine(const hm_engine_t*){ return HM_ENGINE_OK; }
[[maybe_unused]] static void spec_q_release(Engine&, SeqState&) {}
static bool spec_greedy(const SampleParams&){ return true; }
static int step_plan_broadcast(Engine&, const StepPlan&, bool){ return HM_ENGINE_OK; }
static int snapshot_publish(Engine&){ return HM_ENGINE_OK; }
static void emit_mr_ffn_telemetry(Engine&) {}
static void maybe_emit_step_profile(Engine&) {}

static std::string_view g_mode; static int g_fault=-1;
static int g_calls=0, g_ack=0, g_refused=0, g_prefill_calls=0;
static std::array<SeqState,HM_STEP_MAX_SLOTS> g_seq;
static uint64_t g_clock=1000000;
struct PlanInfo { unsigned idx, kind; long slot; uint64_t gen; bool host_prefill; unsigned rows; };
static std::vector<PlanInfo> g_plans;
alignas(TokenSink) static unsigned char g_sink_storage[sizeof(TokenSink)];
static TokenSink *g_sink=nullptr;
static uint64_t fake_now(void*){ return g_clock; }

static int test_callback(void*, const hm_token_event_t *ev) {
    g_prefill_calls += !!(ev->flags & 8u);
    int i=g_calls++; g_clock += 100000;
    if (i==g_fault) {
        if (g_mode.find("refuse") != std::string_view::npos) { ++g_refused; return 1; }
        throw FaultThrow{i};
    }
    ++g_ack; return 0;
}

struct Cfg { unsigned decode=2, prefill=0, cancel=0, per_run=4; bool spec=true; int bad_idx=-1, bad_val=-1;
             bool cancel_emit=false, fill256=false; };
static Cfg cfg_for(unsigned step) {
    Cfg c; std::string_view m=g_mode;
    if (m=="d253_combined") {
        if (step==1) { c.decode=2; c.prefill=1; c.per_run=4; c.spec=true; }
        else if (step==2) { c.decode=2; c.prefill=0; c.per_run=4; c.spec=true; }
        else if (step==3) { c.decode=2; c.cancel=1; c.per_run=4; c.spec=true; }
        else { c.decode=2; c.prefill=0; c.per_run=4; c.spec=true; }
        return c;
    }
    if (m=="d253_healthy") {
        if (step==1) { c.decode=2; c.prefill=1; c.per_run=4; c.spec=true; }
        else { c.decode=2; c.per_run=4; c.spec=true; }
        return c;
    }
    if (m=="spec1") c.decode=1;
    else if (m=="spec4"||m=="throw_mid") c.decode=4;
    else if (m=="split_mixed") { c.decode=24; c.prefill=1; }
    else if (m=="split"||m=="split_throw") c.decode=24;
    else if (m=="plain") { c.decode=2; c.per_run=1; c.spec=false; }
    else if (m=="plain3"||m=="plain_throw"||m=="reentry_plain_throw"||m=="refuse_plain") { c.decode=3; c.per_run=1; c.spec=false; }
    else if (m=="mixed"||m=="mixed_throw"||m=="mixed_decode_throw") { c.decode=3; c.prefill=1; }
    else if (m=="prefill"||m=="prefill_throw"||m=="refuse_prefill"||m=="reentry_prefill_throw") { c.decode=0; c.prefill=1; }
    else if (m=="prefill_plain"||m=="nocb_prefill") { c.decode=0; c.prefill=1; c.per_run=1; c.spec=false; }
    else if (m=="cancel"||m=="cancel_throw"||m=="cancel_emit") { c.decode=2; c.cancel=1; c.per_run=1; c.spec=false; c.cancel_emit=(m=="cancel_emit"); }
    else if (m=="malformed_slot"||m=="malformed_oob") { c.bad_idx=1; c.bad_val=(m=="malformed_oob"?300:-1); }
    else if (m=="malformed_plain") { c.decode=2; c.per_run=1; c.spec=false; c.bad_idx=1; c.bad_val=-1; }
    else if (m=="malformed_prefill") { c.decode=0; c.prefill=1; c.bad_idx=0; c.bad_val=-1; }
    else if (m=="overflow_cap") { c.decode=1; c.fill256=true; }
    else if (m=="dup_slot"||m=="dup_slot_throw") { c.decode=2; }
    else if (m=="manygens") { c.decode=1; c.per_run=1; c.spec=false; }
    else if (m=="manygens_prefill") { c.decode=(step==258?0:1); c.prefill=(step==258?1:0); c.per_run=1; c.spec=false; }
    else if (m=="reentry_orphan") { if (step==1) { c.bad_idx=1; c.bad_val=-1; } }
    else if (m=="reentry_orphan_split") { if (step==1) { c.bad_idx=1; c.bad_val=-1; } else c.decode=24; }
    if (m=="reentry_prefill_throw" && step==1) { c.decode=0; c.prefill=1; }
    if (m=="reentry_throw" && step==2) { c.decode=2; }
    return c;
}

static void add_rows(StepPlan &p, unsigned slot_i, unsigned kind, unsigned n, bool spec) {
    auto &s=g_seq[slot_i];
    SlotMeta sm; sm.seq_id=s.seq_id; sm.kind=kind; sm.draft_source=HM_DRAFT_SOURCE_SUFFIX;
    sm.token_count=n; p.slots.push_back(sm);
    unsigned before=p.rows.size();
    for (unsigned j=0;j<n;++j) {
        RowPlan rp{}; rp.seq_id=s.seq_id; rp.abs_pos=j; rp.token_id=11+j; rp.slot_index=slot_i; rp.flags=1u|2u;
        if (spec && kind==0) p.spec_drafts[before+j]=11+j;
        p.rows.push_back(rp);
    }
    PlanInfo pi{slot_i,kind,s.slot,s.alloc_gen,s.host_prefill,n}; g_plans.push_back(pi);
}

static hm_engine_status_t step_plan_build(Engine &e, const hm_step_batch_t &b, StepPlan &p) {
    p=StepPlan{}; p.step_id=b.step_id; g_plans.clear();
    Cfg c=cfg_for(unsigned(b.step_id)); p.spec_verify=c.spec;
    unsigned idx=0;
    for (unsigned i=0;i<c.decode+c.prefill+c.cancel;++i) {
        bool is_prefill = i>=c.decode && i<c.decode+c.prefill;
        bool is_cancel = i>=c.decode+c.prefill;
        auto &s=g_seq[idx]; s=SeqState{}; s.slot=int(i); s.alloc_gen=b.step_id; s.seq_id=100*b.step_id+i;
        s.host_prefill=is_prefill;
        if (int(i)==c.bad_idx) s.slot=c.bad_val;
        if (g_mode=="dup_slot" && idx==1) { s.slot=0; s.alloc_gen=g_seq[0].alloc_gen; }
        if (g_mode=="dup_slot_throw" && idx==1) { s.slot=0; s.alloc_gen=g_seq[0].alloc_gen; }
        e.slot_seq[idx]=&s; ++idx;
        if (is_cancel) {
            SlotMeta sm; sm.seq_id=s.seq_id; sm.kind=3; unsigned n=c.cancel_emit?1:0; sm.token_count=n; p.slots.push_back(sm);
            PlanInfo pi{idx-1,3,s.slot,s.alloc_gen,false,n}; g_plans.push_back(pi);
            if (c.cancel_emit) {
                RowPlan rp{}; rp.seq_id=s.seq_id; rp.abs_pos=0; rp.token_id=11; rp.slot_index=idx-1; rp.flags=1u|2u;
                p.spec_drafts[p.rows.size()]=11; p.rows.push_back(rp);
            }
        } else if (!c.spec) {
            add_rows(p, idx-1, is_prefill?1u:0u, c.per_run, false);
        } else {
            add_rows(p, idx-1, is_prefill?1u:0u, is_prefill?1u:c.per_run, true);
            if (is_prefill) { // prefill row count metadata matches engine count (one row emitted by spec loop)
                // host spec loop resizes emitted to 1; run.count is per_run rows; keep slot token_count per_run? no: one emitted.
            }
        }
    }
    return HM_ENGINE_OK;
}

static hm_engine_status_t execute_and_clear_images(Engine &e, const StepPlan &plan, hm_token_cb_t cb, void *ctx) {
    struct Run { unsigned slot_index, seqslot, row0, count; };
    Run storage[HM_STEP_MAX_SLOTS]; unsigned run_count=0;
    for (unsigned i=0;i<plan.rows.size();) {
        unsigned si=plan.rows[i].slot_index, j=i+1;
        while (j<plan.rows.size() && plan.rows[j].slot_index==si) ++j;
        if (run_count<HM_STEP_MAX_SLOTS) storage[run_count++]={si,si,i,j-i};
        i=j;
    }
    const bool spec_telem_on=e.spec_telemetry.enabled();
    const uint32_t rows=uint32_t(plan.rows.size());
    uint32_t row_seqslot[kMaxRows]{};
    for (uint32_t r=0;r<rows && r<kMaxRows;++r) row_seqslot[r]=plan.rows[r].slot_index;
    if (spec_telem_on) {
        for (unsigned i=0;i<plan.slots.size();++i) if (plan.slots[i].kind==3) {
            SeqState *ss=e.slot_seq[i];
            e.spec_telemetry.note_cancel(ss?ss->slot:-1, ss?ss->alloc_gen:0u);
        }
        if (g_mode=="overflow_cap")
            for (unsigned i=0;i<256;++i)
                e.spec_telemetry.add_stream(i,1u,2u,true,spec_telem::DraftSource::None,100000u+i);
    }
#include "gen_plan.inc"
    CallbackTimeScope cb_time{e}; cb_time.in_verify=plan.spec_verify;
    spec_telem::HostPhase verify_phase(e.spec_telemetry, plan.spec_verify?spec_telem::Phase::Verify:spec_telem::Phase::None);
    TokenSink &sink=*new(static_cast<void*>(g_sink_storage)) TokenSink{e,cb,ctx};
    g_sink=&sink; cb_time.sink=&sink;
#if defined(MF6_HAS_OBS)
    StreamObservation observed{e,sink};
#endif
    if (plan.spec_verify) {
        for (const auto &run:runs) {
            auto *s=e.slot_seq[run.seqslot]; const auto &sp=s->sp;
            const bool prefill=plan.slots[run.slot_index].kind==1;
            const unsigned count=run.count, valid_rows=prefill?count:count, remaining=8;
            std::vector<uint32_t> emitted_tokens{11,12,13,21};
            if (prefill) emitted_tokens.resize(1);
            if (count<emitted_tokens.size()) emitted_tokens.resize(count);
            const uint32_t proposed=count>1u?count-1u:0u;
            const auto decision=spec_telem::decision_from_tokens(
                proposed?plan.spec_drafts+run.row0:nullptr, proposed,
                emitted_tokens.data(), uint32_t(emitted_tokens.size()));
#include "gen_emit_spec.inc"
        }
    } else {
        for (uint32_t r=0;r<rows;++r) {
            if (!(plan.rows[r].flags & 2u)) continue;
            SeqState *s=e.slot_seq[row_seqslot[r]];
            if (!s) return HM_ENGINE_E_PROTOCOL;
            const uint32_t token=11u+r;
#include "gen_emit_plain.inc"
        }
    }
    auto finish=[&](){ return sink.status; };
#include "gen_tail.inc"
}
#include "gen_funcs.inc"

#if defined(MF6_HAS_OBS)
#define OBS_FIELDS ",\"interrupted_streams\":%llu,\"interrupted_committed\":%llu,\"interrupted_accepted\":%llu,\"interrupted_refused\":%llu,\"interrupted_suppressed\":%llu,\"interrupted_unattempted\":%llu,\"interrupted_unknown\":%llu,\"prefill_streams\":%llu,\"prefill_committed\":%llu,\"prefill_accepted\":%llu,\"prefill_refused\":%llu,\"prefill_suppressed\":%llu,\"prefill_unattempted\":%llu,\"prefill_unknown\":%llu"
#define OBS_ARGS , (unsigned long long)ds.interrupted_streams,(unsigned long long)ds.interrupted_committed,(unsigned long long)ds.interrupted_accepted,(unsigned long long)ds.interrupted_refused,(unsigned long long)ds.interrupted_suppressed,(unsigned long long)ds.interrupted_unattempted,(unsigned long long)ds.interrupted_unknown,(unsigned long long)ds.prefill_streams,(unsigned long long)ds.prefill_committed,(unsigned long long)ds.prefill_accepted,(unsigned long long)ds.prefill_refused,(unsigned long long)ds.prefill_suppressed,(unsigned long long)ds.prefill_unattempted,(unsigned long long)ds.prefill_unknown
#else
#define OBS_FIELDS ""
#define OBS_ARGS
#endif

static void write_snapshot(FileTelemetry &t, const char *path) {
    spec_telem::DiagnosticSnapshot ds{}; const bool ok=t.diagnostics(ds);
    FILE *f=std::fopen(path,"wb"); if(!f) return;
    std::fprintf(f,
        "{\"diagnostics_ok\":%s,\"final\":%s,\"drain_ok\":%s,\"final_complete\":%s,"
        "\"steps\":%llu,\"failed_steps\":%llu,\"committed\":%llu,\"callback_ns\":%llu,"
        "\"drain_engine_steps\":%llu,\"delivery_accepted\":%llu,\"delivery_refused\":%llu,"
        "\"delivery_suppressed\":%llu,\"delivery_unattempted\":%llu,"
        "\"unsubmitted_known_bytes\":%llu,\"unsubmitted_unknown_records\":%llu,"
        "\"frames_dropped\":%llu,\"write_failures\":%llu,\"records_attempted\":%llu,"
        "\"records_written\":%llu,\"bytes_written\":%llu"
        OBS_FIELDS,
        ok?"true":"false",ds.final?"true":"false",ds.drain_ok?"true":"false",ds.final_complete?"true":"false",
        (unsigned long long)ds.steps,(unsigned long long)ds.failed_steps,(unsigned long long)ds.committed,
        (unsigned long long)ds.callback_ns,(unsigned long long)ds.drain_engine_steps,
        (unsigned long long)ds.delivery_accepted,(unsigned long long)ds.delivery_refused,
        (unsigned long long)ds.delivery_suppressed,(unsigned long long)ds.delivery_unattempted,
        (unsigned long long)ds.unsubmitted_known_bytes,(unsigned long long)ds.unsubmitted_unknown_records,
        (unsigned long long)ds.frames_dropped,(unsigned long long)ds.write_failures,
        (unsigned long long)ds.records_attempted,(unsigned long long)ds.records_written,
        (unsigned long long)ds.bytes_written
        OBS_ARGS);
#if defined(MF6_HAS_OBS)
    std::fputs(",\"slot_prefill\":[",f);
    for (unsigned s=0;s<32;++s) {
        const auto &c=t.slot_prefill_census(s);
        std::fprintf(f,"%s{\"streams\":%llu,\"committed\":%llu,\"accepted\":%llu,\"unknown\":%llu}",
            s?",":"",(unsigned long long)c.streams,(unsigned long long)c.committed,
            (unsigned long long)c.accepted,(unsigned long long)c.unknown);
    }
    std::fputs("]",f);
#endif
    std::fputs("}\n",f); std::fclose(f);
}

static int bench_cb(void*, const hm_token_event_t*) { return 0; }
static void bench_emit() {
    unsigned N = 5000000; if (const char *v=std::getenv("BENCH_EMIT_N"); v && *v) N = unsigned(std::atoi(v));
    for (int on = 0; on < 2; ++on) {
        hm_engine e; e.omit_text = true; auto &t=e.spec_telemetry;
        t.set_clock(&fake_now, nullptr); t.configure(on != 0, 42);
        g_append_fault=-1; g_tok_fault=-1; g_append_calls=0;
        TokenSink sink{e, bench_cb, nullptr};
        SeqState s; s.sp=SampleParams{}; s.history.v.reserve(4);
#if defined(MF6_HAS_OBS)
        StreamObservation obs{e, sink};
#endif
        uint64_t gen=1;
        struct timespec s0{}, s1{}; clock_gettime(CLOCK_THREAD_CPUTIME_ID,&s0);
        for (unsigned i=0;i<N;++i) {
            if ((i&3u)==0) {
                s.history.v.clear(); s.emitted=0; sink.status=HM_ENGINE_OK; s.seq_id=gen;
#if defined(MF6_HAS_OBS)
                if (on) obs.arm(0, gen, false);
#endif
            }
            sink.emit(s, 0, 11u + (i&3u));
#if defined(MF6_HAS_OBS)
            if (on && (i&3u)==3u) obs.complete();
#endif
            if ((i&3u)==3u) ++gen;
        }
        clock_gettime(CLOCK_THREAD_CPUTIME_ID,&s1);
        unsigned long long ns=(s1.tv_sec-s0.tv_sec)*1000000000ull+(s1.tv_nsec-s0.tv_nsec);
        if (on) t.stop_output();
        std::printf("{\"kind\":\"emit\",\"on\":%d,\"tokens\":%u,\"streams\":%u,"
                    "\"ns_total\":%llu,\"ns_tok\":%.2f,\"ns_stream\":%.2f}\n",
                    on, N, N/4u, ns, double(ns)/N, double(ns)/(N/4.0));
    }
}

static void bench_run() {
    g_mode = "normal"; g_fault = -1; g_append_fault = -1; g_tok_fault = -1;
    unsigned N = 30000; if (const char *v=std::getenv("BENCH_N"); v && *v) N = unsigned(std::atoi(v));
    for (int on = 0; on < 2; ++on) {
        hm_engine e; e.omit_text = true;
        auto &t=e.spec_telemetry; t.set_clock(&fake_now,nullptr);
        t.configure(on != 0, 42);
        if (on && !(t.out=std::fopen("/dev/null","wb"))) return;
        g_calls=0; g_ack=g_refused=g_prefill_calls=0; g_append_calls=0;
        for (unsigned i=1;i<=200;++i) {
            g_seq={}; for (auto *&s:e.slot_seq) s=nullptr;
            hm_step_batch_t b{i}; hm_engine_step_batch(&e,&b,test_callback,nullptr);
        }
        struct timespec s0{}, s1{}; clock_gettime(CLOCK_THREAD_CPUTIME_ID,&s0);
        for (unsigned i=201;i<=200+N;++i) {
            g_seq={}; for (auto *&s:e.slot_seq) s=nullptr;
            hm_step_batch_t b{i}; hm_engine_step_batch(&e,&b,test_callback,nullptr);
        }
        clock_gettime(CLOCK_THREAD_CPUTIME_ID,&s1);
        unsigned long long ns=(s1.tv_sec-s0.tv_sec)*1000000000ull+(s1.tv_nsec-s0.tv_nsec);
        if (on) { std::fclose(t.out); t.stop_output(); }
        std::printf("{\"kind\":\"step\",\"on\":%d,\"n\":%u,\"tokens\":%u,\"ns_total\":%llu,\"ns_step\":%.1f,\"ns_tok\":%.2f}\n",
                    on, N, N*8u, ns, double(ns)/N, double(ns)/(N*8.0));
    }
    bench_emit();
}

int main(int argc, char **argv) {
    if (argc!=4) { std::fprintf(stderr,"usage: host MODE FAULT OUTDIR\n"); return 2; }
    g_mode=argv[1];
    if (g_mode=="bench") { bench_run(); return 0; }
    g_fault=std::atoi(argv[2]); const std::string outdir=argv[3];
    if (const char *v=std::getenv("APPEND_FAULT"); v && *v) g_append_fault=std::atoi(v);
    if (const char *v=std::getenv("TOK_FAULT"); v && *v) g_tok_fault=std::atoi(v);
    g_append_calls=0; g_tok_calls=0;
    std::string mode(g_mode);
    unsigned steps=1;
    if (mode.rfind("reentry",0)==0) steps=2;
    if (mode=="d253_combined" || mode=="d253_healthy") steps=4;
    if (mode=="manygens") steps=257;
    if (mode=="manygens_prefill") steps=258;
    if (const char *v=std::getenv("STEPS"); v && *v) steps=unsigned(std::atoi(v));

    hm_engine e; e.omit_text=(g_tok_fault<0);
    auto &t=e.spec_telemetry; t.set_clock(&fake_now,nullptr);
    if (!t.configure(true,42)) return 2;
    const std::string capture=outdir+"/capture";
    if (!(t.out=std::fopen(capture.c_str(),"wb"))) return 2;
    hm_token_cb_t cb=(mode=="nocb_spec"||mode=="nocb_prefill")?nullptr:test_callback;
    std::string entries;
    for (unsigned i=1;i<=steps;++i) {
        g_plans.clear(); g_sink=nullptr; g_seq={}; for (auto *&slot:e.slot_seq) slot=nullptr;
        int c0=g_calls,a0=g_ack,r0=g_refused,p0=g_prefill_calls;
        hm_step_batch_t batch{i};
        int status=hm_engine_step_batch(&e,&batch,cb,nullptr);
        if ((mode=="d253_combined" || mode=="d253_healthy") && status!=0) e.fabric_fatal.store(false); // supervisor retry in same synthetic run
        unsigned committed=0, pref_hist=0;
        std::string per="[";
        for (unsigned j=0;j<HM_STEP_MAX_SLOTS;++j) {
            if(j) per+=",";
            per+=std::to_string(g_seq[j].history.v.size());
            committed+=unsigned(g_seq[j].history.v.size());
            if (g_seq[j].host_prefill) pref_hist+=unsigned(g_seq[j].history.v.size());
        }
        per+="]";
        std::string plans="[";
        for (size_t k=0;k<g_plans.size();++k) {
            const auto &x=g_plans[k];
            if(k) plans+=",";
            plans+="{\"idx\":"+std::to_string(x.idx)+",\"kind\":"+std::to_string(x.kind)+
                   ",\"slot\":"+(x.slot<0?"null":std::to_string(x.slot))+
                   ",\"gen\":"+std::to_string(x.gen)+",\"host_prefill\":"+(x.host_prefill?"true":"false")+
                   ",\"rows\":"+std::to_string(x.rows)+"}";
        }
        plans+="]";
        unsigned pd=0,pp=0,pc=0;
        for (auto &x:g_plans) { if(x.kind==0)++pd; else if(x.kind==1)++pp; else if(x.kind==3)++pc; }
        char buf[8192];
        std::snprintf(buf,sizeof buf,
            "{\"step_index\":%u,\"return_status\":%d,\"planned_streams\":%zu,"
            "\"planned_decode\":%u,\"planned_prefill\":%u,\"planned_cancel\":%u,"
            "\"history_len\":%u,\"prefill_history\":%u,\"history_per_stream\":%s,\"plans\":%s,"
            "\"calls\":%d,\"ack\":%d,\"refused\":%d,\"prefill_calls\":%d,"
            "\"sink_accepted\":%u,\"sink_refused\":%u,\"sink_suppressed\":%u,\"sink_unattempted\":%u,"
            "\"sink_callback_ns\":%llu,\"sink_status\":%d}",
            i,status,g_plans.size(),pd,pp,pc,committed,pref_hist,per.c_str(),plans.c_str(),
            g_calls-c0,g_ack-a0,g_refused-r0,g_prefill_calls-p0,
            g_sink?g_sink->delivered_accepted:0u,g_sink?g_sink->delivered_refused:0u,
            g_sink?g_sink->delivered_suppressed:0u,g_sink?g_sink->delivered_unattempted:0u,
            (unsigned long long)(g_sink?g_sink->callback_ns:0ull),g_sink?int(g_sink->status):-1);
        if(!entries.empty()) entries+=",";
        entries+=buf;
    }
    bool ok=t.emit_drain(t.out,e.step_counter,true);
    bool closed=std::fclose(t.out)==0; if(!closed) return 2;
    t.stop_output(); write_snapshot(t,(outdir+"/final").c_str());
    std::printf("{\"mode\":\"%s\",\"fault\":%d,\"append_fault\":%d,\"tok_fault\":%d,"
                "\"engine_step_counter\":%llu,\"drain_return\":%s,\"steps\":[%s]}\n",
                mode.c_str(),g_fault,g_append_fault,g_tok_fault,
                (unsigned long long)e.step_counter,ok?"true":"false",entries.c_str());
    return 0;
}
