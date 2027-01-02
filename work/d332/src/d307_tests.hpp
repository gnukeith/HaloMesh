#ifndef D307_TESTS_HPP
#define D307_TESTS_HPP
// D307 worst-case synthetic tests over the D294 integrated comparator.
// Synthetic data stays in memory; artifacts contain only aggregate verdicts,
// coordinates, counts and byte/time measurements (no raw IDs/scores/seeds/frames).

#include <sys/resource.h>

namespace d307 {

using d294::IResult;
using d294::IStage;
using d294::IntArm;
using d294::IntRow;
using d294::LogitGen;
using d294::ParsedDec;
using d294::FrameSlot;
using d289::Verdict;

struct OutRec {
    std::string name, verdict, stage, sub;
    int ordinal = -1, rank = -1, local = -1;
    uint64_t words = 0, n1 = 0, n2 = 0, n3 = 0;
};
static std::vector<OutRec> g_out;
static std::string g_outdir;
static const char *vname(Verdict v) { return d289::verdict_name(v); }
static const char *sname(IStage s) { return d294::istage_name(s); }

static void record(const char *name, IResult r, uint64_t n1 = 0, uint64_t n2 = 0,
                   uint64_t n3 = 0) {
    OutRec o;
    o.name = name;
    o.verdict = vname(r.verdict);
    o.stage = sname(r.stage);
    o.sub = r.sub ? r.sub : "-";
    o.ordinal = r.ordinal; o.rank = r.rank; o.local = r.local;
    o.words = r.words; o.n1 = n1; o.n2 = n2; o.n3 = n3;
    g_out.push_back(o);
}
static void record_info(const char *name, uint64_t n1, uint64_t n2, uint64_t n3) {
    OutRec o;
    o.name = name; o.verdict = "INFO"; o.stage = "none"; o.sub = "-";
    o.n1 = n1; o.n2 = n2; o.n3 = n3;
    g_out.push_back(o);
}
static void expect_result(const char *name, IResult got, Verdict ev, IStage es,
                          const char *esub, int eo, int er, int el) {
    bool ok = got.verdict == ev && got.stage == es && got.ordinal == eo &&
              got.rank == er && got.local == el &&
              (!esub || (got.sub && std::string(got.sub) == esub));
    CHECK(ok, "D308 %s expected %d/%d/%s/%d/%d/%d got %d/%d/%s/%d/%d/%d", name, int(ev),
          int(es), esub ? esub : "-", eo, er, el, int(got.verdict), int(got.stage),
          got.sub ? got.sub : "-", got.ordinal, got.rank, got.local);
}
static uint64_t pnow_ns() {
    timespec ts{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
}

// ------------------------- legal 8-stream burst -------------------------
struct StreamSpec {
    bool greedy = true;
    bool sharded = false;
    bool eos = false;
    int eos_idx = 5;
    bool reject = false;
    int reject_idx = 7;
    bool eos_id_diff = false;
    uint32_t eos_id = 1;
    uint32_t seed = 0x1234u;
    std::vector<uint32_t> tokens; // emitted tokens (truncated at EOS)
    std::vector<uint32_t> drafts; // 8 drafts
};
struct BurstOpts {
    uint64_t run_id = 0;
    bool all_greedy_full = false;
    bool independent_callbacks = false;
    int absent_stream = -1;
    int sharded_stream = -1;
    int eos_stream = -1;
    int reject_stream = -1;
    int reject_idx = 7;
    int early_flip = -1; // original history position flipped in stream 0
    int ring_flip = -1;  // original history position inside last 65536 ring
    bool eos_id_diff = false;
};
struct BurstMeta {
    uint32_t plan_rows = 0, frame_decisions = 0;
    size_t frame_bytes = 0, max_dec_len = 0;
    bool decisions_refused = false;
    uint64_t hist_bytes_per_arm = 0;
    uint64_t chain_lo0 = 0, chain_hi0 = 0;
    uint32_t d_accepted = 0, d_refused = 0, d_suppressed = 0, d_unattempted = 0;
    uint32_t emitted_rows = 0;
};
struct BurstArm {
    IntArm arm;
    BurstMeta meta;
};

static std::array<StreamSpec, 8> make_specs(const BurstOpts &o) {
    std::array<StreamSpec, 8> s{};
    for (int i = 0; i < 8; ++i) {
        s[i].drafts.resize(8);
        for (int j = 0; j < 8; ++j) s[i].drafts[j] = 200u + uint32_t(i) * 20u + uint32_t(j);
        s[i].eos_id = 1u;
    }
    if (o.all_greedy_full) {
        for (int i = 0; i < 8; ++i) {
            s[i].greedy = true; s[i].tokens = s[i].drafts;
            s[i].tokens.push_back(500u + uint32_t(i) * 20u);
        }
    } else {
        // mixed outcomes: greedy full, greedy correction, sampled OneHot full,
        // sampled (sharded when requested), greedy EOS (when requested),
        // sampled OneHot full, greedy late-reject (when requested), greedy full.
        s[0].greedy = true; s[0].tokens = s[0].drafts;
        s[0].tokens.push_back(500u);
        s[1].greedy = true;
        s[1].tokens = {s[1].drafts[0], s[1].drafts[1], s[1].drafts[2], 601u};
        s[2].greedy = false; s[2].tokens = s[2].drafts;
        s[2].tokens.push_back(540u);
        s[3].greedy = false; s[3].tokens = s[3].drafts; s[3].tokens.push_back(560u);
        s[4].greedy = true; s[4].tokens = s[4].drafts;
        s[4].tokens.push_back(580u);
        s[5].greedy = false; s[5].tokens = s[5].drafts;
        s[5].tokens.push_back(600u);
        s[6].greedy = true; s[6].tokens = s[6].drafts;
        s[6].tokens.push_back(620u);
        s[7].greedy = true; s[7].tokens = s[7].drafts;
        s[7].tokens.push_back(640u);
        if (o.sharded_stream >= 0 && o.sharded_stream < 8) {
            auto &x = s[o.sharded_stream];
            x.greedy = false; x.sharded = true;
            x.tokens = {x.drafts[0], x.drafts[1]};
        }
        if (o.eos_stream >= 0 && o.eos_stream < 8) {
            auto &x = s[o.eos_stream];
            x.eos = true; x.eos_idx = 5;
            x.tokens = x.drafts;
            x.tokens.resize(size_t(x.eos_idx) + 1u);
            x.eos_id = x.tokens.back();
        }
        if (o.reject_stream >= 0 && o.reject_stream < 8) {
            s[o.reject_stream].reject = true;
            s[o.reject_stream].reject_idx = o.reject_idx;
        }
    }
    if (o.eos_id_diff) {
        int tgt = (o.eos_stream >= 0 && o.eos_stream < 8) ? o.eos_stream : 0;
        s[tgt].eos_id = 2u; // no emitted token equals 2
    }
    return s;
}

struct CbLogEntry {
    uint32_t seq = 0, idx = 0;
    uint8_t outcome = 1; // 1 accepted, 2 refused
};
struct CbCtx {
    uint64_t reject_seq = 0;
    uint32_t reject_idx = UINT32_MAX;
    uint32_t attempts = 0, refusals = 0;
    std::vector<CbLogEntry> log; // in-memory ordered callback observations only
};
static int d307_cb(void *ctx, const hm_token_event_t *ev) {
    auto *c = static_cast<CbCtx *>(ctx);
    ++c->attempts;
    if (c->reject_idx != UINT32_MAX && ev->seq_id == c->reject_seq &&
        ev->index == c->reject_idx) {
        ++c->refusals;
        c->log.push_back({ev->seq_id, ev->index, 2u});
        return 1;
    }
    c->log.push_back({ev->seq_id, ev->index, 1u});
    return 0;
}

static BurstArm build_burst(const BurstOpts &o) {
    constexpr uint32_t kHist = 409600u; // HM_CONTEXT_MAX
    auto specs = make_specs(o);
    HostEngine he(0, o.run_id);
    std::array<SeqState, 8> seqs;
    std::array<SeqState, 8> pre;
    std::array<std::vector<uint32_t>, 8> actual;
    for (int i = 0; i < 8; ++i) {
        SampleParams sp{};
        if (specs[i].greedy) { sp.temperature = 0.0f; sp.top_k = 0; sp.top_p = 1.0f; }
        else { sp.temperature = 0.7f; sp.top_k = 5; sp.top_p = 0.9f; sp.seed = specs[i].seed; }
        sp.eos_token_id = specs[i].eos_id;
        make_seq(seqs[i], 7u + uint32_t(i), i, 3u + uint64_t(i), sp);
        seqs[i].processed = kHist;
        seqs[i].pages[0] = 10u + uint32_t(i);
        seqs[i].pending_q_deterministic = !specs[i].greedy;
        for (uint32_t p = 0; p < kHist; ++p) {
            uint32_t t = (37u * p + 11u) % 257u;
            if (i == 0 && int(p) == o.early_flip) t ^= 1u;
            if (i == 0 && int(p) == o.ring_flip) t ^= 1u;
            seqs[i].history.append(t, false, true);
        }
        he.e.slot_seq[size_t(i)] = &seqs[i];
        pre[i] = seqs[i];
        actual[i] = specs[i].tokens;
    }
    StepPlan plan;
    plan.step_id = 1;
    plan.spec_verify = 1;
    for (int i = 0; i < 8; ++i) {
        SlotMeta sm{};
        sm.seq_id = 7u + uint32_t(i);
        sm.pos = kHist;
        sm.kind = 0; sm.flags = 1; sm.token_count = 9;
        sm.sp = seqs[i].sp;
        plan.slots.push_back(sm);
        for (int j = 0; j < 9; ++j) {
            RowPlan rp{};
            rp.seq_id = 7u + uint32_t(i);
            rp.abs_pos = kHist + uint32_t(j);
            rp.token_id = j == 0 ? 100u + uint32_t(i) * 20u
                                 : (j <= 8 ? specs[i].drafts[size_t(j - 1)] : 600u);
            rp.kind = 0; rp.slot_index = uint32_t(i);
            rp.flags = 1u | 2u;
            plan.rows.push_back(rp);
            if (j < 8) plan.spec_drafts[size_t(i) * 9u + size_t(j)] = specs[i].drafts[size_t(j)];
        }
    }
    std::vector<Run> runs;
    std::vector<SeqState *> run_seqs;
    std::vector<std::pair<const SeqState *, Run>> run_pairs;
    for (int i = 0; i < 8; ++i) {
        Run r{uint32_t(i), uint32_t(i) * 9u, 9u, kHist, i};
        runs.push_back(r);
        run_seqs.push_back(&seqs[i]);
        run_pairs.push_back({&seqs[i], r});
    }
    begin_telemetry_step(he, plan, run_pairs, 1);
    init_dec_picks(he, 72);
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 9; ++j) {
            uint32_t row = uint32_t(i) * 9u + uint32_t(j);
            uint32_t target = (size_t(j) < specs[i].tokens.size())
                                  ? specs[i].tokens[size_t(j)]
                                  : specs[i].drafts[size_t(j < 8 ? j : 7)];
            set_fixture_row(row, target);
            if (specs[i].sharded) continue; // placeholder pick (no pick exchange)
            dec_cap::PickTrace p{};
            for (uint32_t rk = 0; rk < 3; ++rk) {
                const auto &it = pick_fixture().item[rk][row];
                p.tok[rk] = it.tok;
                p.score_bits[rk] = dec_cap::fbits(it.score);
                p.shard_chk[rk] = 0;
            }
            p.winner = merged_winner_from_pick(p);
            p.winner_rank = 0xffu;
            for (uint32_t rk = 0; rk < 3; ++rk)
                if (p.tok[rk] == p.winner) p.winner_rank = uint8_t(rk);
            p.ranks_present = 7u;
            he.e.dec_picks[row] = p;
        }
    }
    // D272 absent-peer control: missing link evidence clears trace for that exchange batch.
    bool absent_cleared[8]{};
    if (o.absent_stream >= 0 && o.absent_stream < 8) {
        int i = o.absent_stream;
        dec_cap::PickTrace tmp[9];
        for (int j = 0; j < 9; ++j) tmp[j] = he.e.dec_picks[size_t(i) * 9u + size_t(j)];
        hmrt::dec_cap::synthetic::RankEvidenceLog log;
        hmrt::dec_cap::synthetic::ExchangeEvidence ev{};
        ev.seq = 1; ev.expected_bytes = 9u * kPickBytes;
        ev.written_bytes[0] = ev.expected_bytes;
        ev.written_bytes[1] = 0u; // missing peer link
        ev.peer_rank[0] = 1; ev.peer_rank[1] = 2; ev.fresh = true;
        log.record(ev);
        const auto fst = hmrt::dec_cap::synthetic::finalize_pick_batch(
            HM_ENGINE_OK, log, he.e.fabric.peer_link, 0, 9u, kInlinePicks, tmp);
        CHECK(fst == HM_ENGINE_E_PROTOCOL, "d307 absent finalize st=%d", int(fst));
        for (int j = 0; j < 9; ++j) he.e.dec_picks[size_t(i) * 9u + size_t(j)] = tmp[j];
        absent_cleared[i] = true;
    }
    // callbacks: shared sink (engine behavior) or independent per-stream sinks
    CbCtx shared_ctx;
    shared_ctx.reject_seq = (o.reject_stream >= 0) ? 7u + uint32_t(o.reject_stream) : 0u;
    shared_ctx.reject_idx = (o.reject_stream >= 0) ? uint32_t(o.reject_idx) : UINT32_MAX;
    std::vector<CbCtx> indep_ctx(8);
    std::vector<std::unique_ptr<TokenSink>> indep_sink;
    std::vector<std::unique_ptr<StreamObservation>> indep_obs;
    std::unique_ptr<TokenSink> shared_sink;
    std::unique_ptr<StreamObservation> shared_obs;
    if (o.independent_callbacks) {
        for (int i = 0; i < 8; ++i) {
            indep_ctx[size_t(i)].reject_seq = (i == o.reject_stream) ? 7u + uint32_t(i) : 0u;
            indep_ctx[size_t(i)].reject_idx = (i == o.reject_stream) ? uint32_t(o.reject_idx) : UINT32_MAX;
            indep_sink.push_back(std::make_unique<TokenSink>(he.e, d307_cb, &indep_ctx[size_t(i)]));
            indep_obs.push_back(std::make_unique<StreamObservation>(he.e, *indep_sink.back()));
        }
    } else {
        shared_sink = std::make_unique<TokenSink>(he.e, d307_cb, &shared_ctx);
        shared_obs = std::make_unique<StreamObservation>(he.e, *shared_sink);
    }
    uint32_t ordinal = 0;
    for (int i = 0; i < 8; ++i) {
        std::vector<uint32_t> emitted = actual[size_t(i)];
        spec_telem::VerifierDecision dec{};
        SpecVerifyMode vmode = specs[i].greedy ? SpecVerifyMode::Greedy
                               : (specs[i].sharded ? SpecVerifyMode::Lossless
                                                   : SpecVerifyMode::OneHot);
        Run run = runs[size_t(i)];
        TokenSink &sk = o.independent_callbacks ? *indep_sink[size_t(i)] : *shared_sink;
        StreamObservation &ob = o.independent_callbacks ? *indep_obs[size_t(i)] : *shared_obs;
        CHECK(run_spec_emit_block(he, plan, run, &seqs[size_t(i)], false, 9u,
                                  uint32_t(emitted.size()), UINT32_MAX, emitted, dec, sk, ob,
                                  "d307_burst", ordinal, vmode, specs[i].greedy,
                                  specs[i].sharded) == HM_ENGINE_OK,
              "d307 emit i=%d", i);
    }
    std::array<std::vector<uint8_t>, 8> stream_outcomes;
    if (o.independent_callbacks) {
        for (int i = 0; i < 8; ++i) {
            const auto &log = indep_ctx[size_t(i)].log;
            size_t li = 0;
            bool latched = false;
            for (uint32_t j = 0; j < seqs[size_t(i)].emitted; ++j) {
                uint8_t oc = 0;
                if (latched) {
                    oc = 3u;
                } else {
                    CHECK(li < log.size() && log[li].seq == 7u + uint32_t(i) &&
                              log[li].idx == j,
                          "d307 indep callback log order i=%d j=%u", i, j);
                    if (li < log.size() && log[li].seq == 7u + uint32_t(i) &&
                        log[li].idx == j) {
                        oc = log[li].outcome;
                        ++li;
                        if (oc == 2u) latched = true;
                    }
                }
                stream_outcomes[size_t(i)].push_back(oc);
            }
            CHECK(li == log.size(), "d307 indep callback log consumed i=%d %zu/%zu", i, li,
                  log.size());
        }
    } else {
        const auto &log = shared_ctx.log;
        size_t li = 0;
        bool latched = false;
        for (int i = 0; i < 8; ++i) {
            for (uint32_t j = 0; j < seqs[size_t(i)].emitted; ++j) {
                uint8_t oc = 0;
                if (latched) {
                    oc = 3u;
                } else {
                    CHECK(li < log.size() && log[li].seq == 7u + uint32_t(i) &&
                              log[li].idx == j,
                          "d307 shared callback log order i=%d j=%u", i, j);
                    if (li < log.size() && log[li].seq == 7u + uint32_t(i) &&
                        log[li].idx == j) {
                        oc = log[li].outcome;
                        ++li;
                        if (oc == 2u) latched = true;
                    }
                }
                stream_outcomes[size_t(i)].push_back(oc);
            }
        }
        CHECK(li == log.size(), "d307 shared callback log consumed %zu/%zu", li, log.size());
    }
    BurstArm out;
    out.arm.step_id = plan.step_id;
    out.arm.step_seq = he.e.spec_telemetry.step_seq_public();
    out.arm.run = he.e.spec_telemetry.run_id_public();
    out.arm.frame = finalize_capture(he, 1, 0, 1000000ULL + 1000ULL);
    spec_telem::DiagnosticSnapshot snap{};
    he.e.spec_telemetry.diagnostics(snap);
    out.arm.cancelled = uint32_t(snap.cancelled);
    uint32_t committed = 0, finished = 0;
    for (int i = 0; i < 8; ++i) {
        committed += seqs[size_t(i)].emitted;
        finished |= seqs[size_t(i)].finished ? 1u : 0u;
    }
    out.arm.committed = committed;
    out.arm.finished = finished;
    uint32_t ref = 0, st_bad = 0;
    if (o.independent_callbacks) {
        for (int i = 0; i < 8; ++i) {
            ref += indep_sink[size_t(i)]->delivered_refused;
            st_bad |= (indep_sink[size_t(i)]->status != HM_ENGINE_OK) ? 1u : 0u;
            out.meta.d_accepted += indep_sink[size_t(i)]->delivered_accepted;
            out.meta.d_refused += indep_sink[size_t(i)]->delivered_refused;
            out.meta.d_suppressed += indep_sink[size_t(i)]->delivered_suppressed;
            out.meta.d_unattempted += indep_sink[size_t(i)]->delivered_unattempted;
        }
    } else {
        ref = shared_sink->delivered_refused;
        st_bad = shared_sink->status != HM_ENGINE_OK ? 1u : 0u;
        out.meta.d_accepted = shared_sink->delivered_accepted;
        out.meta.d_refused = shared_sink->delivered_refused;
        out.meta.d_suppressed = shared_sink->delivered_suppressed;
        out.meta.d_unattempted = shared_sink->delivered_unattempted;
    }
    out.arm.refused = ref;
    out.arm.status = st_bad ? uint32_t(HM_ENGINE_E_PROTOCOL) : uint32_t(HM_ENGINE_OK);
    out.meta.plan_rows = uint32_t(plan.rows.size());
    out.meta.chain_lo0 = pre[0].history.chain_lo;
    out.meta.chain_hi0 = pre[0].history.chain_hi;
    out.meta.frame_bytes = out.arm.frame.size();
    out.meta.decisions_refused = out.arm.frame.find("\"decisions_refused\"") != std::string::npos;
    size_t nd = 0, sumd = 0;
    out.meta.max_dec_len = max_decision_len(out.arm.frame, nd, sumd);
    auto decs = d294::parse_decisions(out.arm.frame);
    out.meta.frame_decisions = uint32_t(decs.size());
    d294::parse_frame_evidence(out.arm, decs.size());
    std::array<uint32_t, 8> seen{};
    for (const auto &d : decs) {
        int i = int(d.seq) - 7;
        CHECK(i >= 0 && i < 8, "d307 parsed stream seq");
        if (i < 0 || i >= 8) continue;
        uint32_t j = d.row - uint32_t(i) * 9u;
        CHECK(d.row == uint32_t(i) * 9u + seen[size_t(i)], "d307 preserved rank/row order i=%d", i);
        CHECK(j < actual[size_t(i)].size(), "d307 parsed row in emitted range");
        seen[size_t(i)]++;
        IntRow r;
        r.meta.seq_id = 7u + uint32_t(i);
        r.meta.abs_pos = kHist + j;
        r.meta.token_id = plan.rows[d.row].token_id;
        r.meta.kind = 0; r.meta.flags = 3u; r.meta.slot_index = uint32_t(i);
        r.meta.image_embed_row = UINT32_MAX;
        r.mask = 1u;
        r.mode = specs[i].greedy ? 0u : 1u;
        const uint32_t hend = kHist + j;
        r.epoch.step_id = plan.step_id;
        r.epoch.kv_generation = 5u + uint64_t(i);
        r.epoch.prefix_scope = d.scope;
        r.epoch.prefix_start = d.pstart;
        r.epoch.prefix_end = d.pend;
        r.epoch.token_end = hend;
        for (uint32_t c = 0; c < 7; ++c) r.epoch.cuts[c] = pre[size_t(i)].cuts[c];
        r.hist_tokens.resize(hend);
        for (uint32_t k = 0; k < kHist; ++k) r.hist_tokens[k] = pre[size_t(i)].history.at(k);
        for (uint32_t k = 0; k < j; ++k) r.hist_tokens[kHist + k] = actual[size_t(i)][k];
        r.hist.chain_state = pre[size_t(i)].history.chain_state;
        r.hist.begin = pre[size_t(i)].history.begin;
        r.hist.end = hend;
        r.hist.chain_owner = pre[size_t(i)].history.chain_owner;
        r.hist.tokens = r.hist_tokens.data();
        r.hist.tokens_len = uint32_t(r.hist_tokens.size());
        r.rank_evidence = absent_cleared[i] ? 0u : 7u;
        r.lgen = std::make_shared<LogitGen>();
        r.lgen->base_tag = 0xD307B000ULL ^ o.run_id ^
                           (uint64_t(out.arm.rows.size()) << 32) ^ (uint64_t(i) << 16);
        r.org = d.org; r.path = d.path; r.chosen = d.srow; r.sampled = d.sres;
        r.draws = d.draws; r.draw = d.draw; r.rel = d.rel; r.acc = d.acc; r.sflags = d.sflags;
        r.prs = d.prs; r.win = d.win; r.winrank = d.winrank;
        r.out_token = d.out; r.ev = d.ev;
        r.json_emitted = d.emitted; r.json_ems = d.ems; r.json_pl = d.pl;
        CHECK(j < stream_outcomes[size_t(i)].size(), "d307 callback outcome row i=%d j=%u", i, j);
        r.cb_present = true;
        r.cb_outcome = j < stream_outcomes[size_t(i)].size() ? stream_outcomes[size_t(i)][j] : 0u;
        r.stop_present = d.has_sp && d.has_ds;
        r.max_tokens = d.max_tokens; r.eos_id = d.eos_id; r.eos_hit = d.eos_hit;
        out.meta.hist_bytes_per_arm += uint64_t(r.hist_tokens.size()) * sizeof(uint32_t);
        out.meta.emitted_rows++;
        out.arm.rows.push_back(std::move(r));
    }
    for (int i = 0; i < 8; ++i) {
        CHECK(seen[size_t(i)] == actual[size_t(i)].size(), "d307 stream %d emitted rows %u != %zu",
              i, seen[size_t(i)], actual[size_t(i)].size());
        d294::bind_slot_final(out.arm, uint32_t(i), seqs[size_t(i)].finished,
                              seqs[size_t(i)].emitted);
    }
    d294::bind_cancelled_slots(out.arm);
    return out;
}

static uint64_t sum_fetch_calls(const IntArm &a) {
    uint64_t n = 0;
    for (const auto &r : a.rows) if (r.lgen) n += r.lgen->fetch_calls;
    return n;
}
static uint64_t sum_oob_calls(const IntArm &a) {
    uint64_t n = 0;
    for (const auto &r : a.rows) if (r.lgen) n += r.lgen->oob_calls;
    return n;
}

// ------------------------- 65536 frame boundary -------------------------
static dec_cap::DecisionRecord max_record(uint32_t row_idx, uint32_t variant) {
    dec_cap::DecisionRecord d{};
    d.run = UINT64_MAX; d.step_id = UINT64_MAX; d.step_seq = UINT32_MAX; d.rank = 2;
    d.seq_id = UINT32_MAX; d.slot = UINT32_MAX; d.engine_slot = UINT32_MAX;
    d.alloc_gen = UINT64_MAX; d.emitted = row_idx; d.emitted_in_run = UINT8_MAX;
    d.tier = UINT8_MAX; d.prior_len = UINT32_MAX; d.prior_lo = UINT64_MAX;
    d.prior_hi = UINT64_MAX; d.abs_pos = UINT32_MAX; d.in_token = UINT32_MAX;
    d.kind = UINT32_MAX; d.row_flags = UINT32_MAX; d.mask = UINT32_MAX;
    d.row_index = row_idx; d.rows = UINT32_MAX; d.slot_index = UINT32_MAX;
    d.nslots = UINT32_MAX; d.token_offset = UINT32_MAX; d.token_count = UINT32_MAX;
    d.plan_flags = UINT32_MAX; d.spec_cell = UINT32_MAX; d.pages_used = UINT32_MAX;
    d.page_last = UINT32_MAX; d.pages_lo = UINT64_MAX; d.pages_hi = UINT64_MAX;
    d.prefix_scope = UINT64_MAX; d.prefix_target = UINT32_MAX; d.prefix_id = UINT32_MAX;
    d.prefix_start = UINT32_MAX; d.prefix_end = UINT32_MAX;
    for (auto &c : d.prefix_cuts) c = UINT32_MAX;
    d.prefix_digest_lo = UINT64_MAX; d.prefix_digest_hi = UINT64_MAX;
    d.temp_bits = UINT32_MAX; d.top_p_bits = UINT32_MAX; d.top_k = UINT32_MAX;
    d.max_tokens = UINT32_MAX; d.eos_id = UINT32_MAX; d.sp_flags = UINT32_MAX;
    d.draft_source = UINT32_MAX; d.external_source = UINT32_MAX; d.seed = UINT64_MAX;
    for (uint32_t r = 0; r < 3; ++r) {
        d.pick.tok[r] = UINT32_MAX; d.pick.score_bits[r] = UINT32_MAX;
        d.pick.shard_chk[r] = UINT32_MAX;
    }
    d.pick.winner = UINT32_MAX; d.pick.winner_rank = UINT8_MAX;
    d.pick.ranks_present = UINT8_MAX;
    d.out_token = UINT32_MAX; d.event_flags = UINT32_MAX; d.eos_hit = UINT32_MAX;
    d.tier = UINT8_MAX; d.pad1 = UINT32_MAX;
    d.smp.draw_id = UINT64_MAX; d.smp.chosen_row = UINT32_MAX; d.smp.sampled = UINT32_MAX;
    d.smp.origin = UINT8_MAX; d.smp.path = UINT8_MAX; d.smp.relation = UINT8_MAX;
    d.smp.draws = UINT8_MAX; d.smp.accepted_before = UINT16_MAX; d.smp.flags = UINT16_MAX;
    if (variant == 0) { // absent peer: no affirmative ranks, no winner
        d.pick.ranks_present = 0; d.pick.winner = UINT32_MAX;
        for (uint32_t r = 0; r < 3; ++r) d.pick.tok[r] = UINT32_MAX;
    } else if (variant == 1) { // missing GPU word (sharded draw not host-visible)
        d.smp.path = 11; d.smp.draws = 0; d.smp.draw_id = 0;
        d.smp.relation = 3;
    } else if (variant == 2) { // late rejection
        d.smp.flags |= 8; d.smp.relation = 4; d.event_flags |= 4;
    }
    return d;
}
static uint64_t clk_fixed(void *) { return 123456u; }

static std::string frame_for_records(uint32_t n, uint32_t variant_shift, bool vary_diff) {
    spec_telem::SpecTelemetry t;
    t.set_clock(&clk_fixed);
    CHECK(t.configure(true, 0xD307F000ULL + variant_shift), "d307 frame configure");
    CHECK(t.enable_synthetic_decisions(), "d307 frame synthetic");
    t.begin_step_at(1000u);
    t.begin_plan(8u);
    for (uint32_t i = 0; i < 8; ++i)
        CHECK(t.add_stream(i, 8u, 9u, true, spec_telem::DraftSource::None, i + 1u),
              "d307 add_stream");
    for (uint32_t i = 0; i < 8; ++i)
        CHECK(t.complete_plain(i, 9u, false, i + 1u), "d307 complete_plain");
    for (uint32_t r = 0; r < n; ++r) {
        dec_cap::DecisionRecord d = max_record(r, r % 4u);
        if (vary_diff) d.out_token = (r == 0) ? 111u : 222u;
        t.note_decision(d);
    }
    return finalize_to_string(t, 1u, 0, 2000u);
}
static bool parse_marker(const std::string &f, uint32_t &count, uint64_t &need, uint32_t &limit) {
    size_t p = f.find("\"decisions_refused\":{");
    if (p == std::string::npos) return false;
    unsigned c = 0, l = 0; unsigned long long nb = 0;
    if (std::sscanf(f.c_str() + p, "\"decisions_refused\":{\"count\":%u,\"need_bytes\":%llu,"
                    "\"limit_bytes\":%u}", &c, &nb, &l) != 3) return false;
    count = c; need = nb; limit = l;
    return true;
}

// ------------------------- simple bounded window arm -------------------------
static IntArm make_window_arm(uint32_t ordinal, uint64_t tag, bool mutate, int mr, int ml) {
    IntArm a;
    IntRow r;
    r.meta.seq_id = 7; r.meta.abs_pos = ordinal;
    r.meta.token_id = (37u * ordinal + 11u) % 257u;
    r.meta.kind = 0; r.meta.flags = 3u; r.meta.slot_index = 0;
    r.meta.image_embed_row = UINT32_MAX;
    r.mask = 1u; r.mode = 0u;
    r.epoch.step_id = uint64_t(ordinal) + 1u;
    r.epoch.kv_generation = 5u;
    r.epoch.token_end = ordinal + 1u;
    r.hist_tokens.resize(ordinal + 1u);
    for (uint32_t i = 0; i <= ordinal; ++i) r.hist_tokens[i] = (37u * i + 11u) % 257u;
    r.hist.chain_state = 1; r.hist.begin = 0; r.hist.end = ordinal + 1u;
    r.hist.chain_owner = 0x307u;
    r.hist.tokens = r.hist_tokens.data();
    r.hist.tokens_len = uint32_t(r.hist_tokens.size());
    r.rank_evidence = 7u;
    r.lgen = std::make_shared<LogitGen>();
    r.lgen->base_tag = tag ^ (uint64_t(ordinal) << 32);
    if (mutate) { r.lgen->mut_rank = mr; r.lgen->mut_local = ml; r.lgen->mut_xor = 1u; }
    uint32_t tok = r.meta.token_id;
    r.org = 1; r.path = 1; r.chosen = 0; r.sampled = tok; r.draws = 0; r.draw = 0;
    r.rel = 1; r.acc = 0; r.sflags = 1; r.prs = 7; r.win = tok; r.winrank = 0;
    r.out_token = tok; r.ev = 0;
    r.cb_present = true; r.cb_outcome = 1;
    r.stop_present = true; r.max_tokens = 0; r.eos_id = 0; r.eos_hit = 0;
    a.rows.push_back(std::move(r));
    a.step_id = ordinal + 1u; a.step_seq = ordinal + 1u; a.run = tag;
    a.committed = 1; a.finished = 0; a.refused = 0; a.status = 0;
    a.frame_present = true;
    a.frame_decisions_present = true;
    a.frame_slots_present = true;
    a.frame_decision_count = 1;
    FrameSlot sl;
    sl.present = true;
    sl.slot_id_present = true; sl.slot_id = 0;
    sl.outcome_present = true; sl.outcome = 1; // plain
    sl.stop_present = true; sl.stop = 0;       // none
    sl.delivery_present = true; sl.d_accepted = 1;
    sl.final_present = true; sl.finished = false; sl.emitted = 1;
    a.slots.push_back(sl);
    d294::bind_slot_owner(a, 0u, 0x33200u);
    return a;
}

// ------------------------- test driver -------------------------
static int run_all(const std::string &outdir) {
    g_outdir = outdir;
    uint64_t t_start = pnow_ns();
    record_info("d307_struct_sizes", sizeof(IntRow), sizeof(LogitGen),
                sizeof(dec_cap::DecisionRecord));

    // T1: full legal 72-row burst, 409600 histories, equal arms + exact cost
    {
        BurstOpts o; o.run_id = 0xD3070001ULL; o.all_greedy_full = true;
        uint64_t t0 = pnow_ns();
        BurstArm A = build_burst(o);
        {
            BurstArm B = build_burst(o);
            uint64_t tbuild = pnow_ns() - t0;
            CHECK(A.arm.rows.size() == 72u, "d307 full rows=%zu", A.arm.rows.size());
            CHECK(A.meta.frame_decisions == 72u && !A.meta.decisions_refused,
                  "d307 full frame decisions=%u refused=%d", A.meta.frame_decisions,
                  int(A.meta.decisions_refused));
            CHECK(A.meta.frame_bytes <= 65536u, "d307 full frame bytes=%zu", A.meta.frame_bytes);
            uint64_t t1 = pnow_ns();
            IResult r = d294::compare_integrated(A.arm, B.arm);
            uint64_t tcmp = pnow_ns() - t1;
            record("burst_full72_equal", r, A.meta.frame_bytes, tcmp,
                   A.arm.rows.size() * 129280ULL);
            record_info("burst_full72_cost", A.meta.hist_bytes_per_arm, tbuild,
                        A.meta.max_dec_len);
            record_info("burst_full72_fetch", sum_fetch_calls(B.arm), sum_oob_calls(B.arm),
                        r.words * 8ULL);
            record_info("burst_full72_delivery", A.meta.d_accepted, A.meta.d_refused,
                        A.meta.d_suppressed);
        }
        {
            IntArm C = d294::clone_arm(A.arm);
            C.rows[71].lgen->mut_rank = 2; C.rows[71].lgen->mut_local = 43071;
            C.rows[71].lgen->mut_xor = 1;
            record("burst_last_row_rank2_43071", d294::compare_integrated(A.arm, C), 71, 2, 43071);
        }
        {
            IntArm D = d294::clone_arm(A.arm);
            D.rows[10].lgen->mut_rank = 1; D.rows[10].lgen->mut_local = 1024;
            D.rows[10].lgen->mut_xor = 1;
            record("burst_mid_row_rank1_1024", d294::compare_integrated(A.arm, D), 10, 1, 1024);
        }
    }

    // T3: mixed outcomes (no unknown): equal + first unknown fields
    {
        BurstOpts base; base.run_id = 0xD3070002ULL;
        {
            BurstArm M = build_burst(base);
            BurstArm M2 = build_burst(base);
            CHECK(M.meta.frame_decisions == M.meta.emitted_rows,
                  "d307 mixed decisions=%u emitted=%u", M.meta.frame_decisions, M.meta.emitted_rows);
            record("burst_mixed_no_unknown_equal", d294::compare_integrated(M.arm, M2.arm),
                   M.meta.frame_decisions, M.meta.frame_bytes, M.meta.max_dec_len);
            record_info("burst_mixed_delivery", M.meta.d_accepted, M.meta.d_refused,
                        M.meta.d_suppressed);
        }
        {
            BurstOpts sh = base; sh.sharded_stream = 3; sh.run_id = 0xD3070003ULL;
            BurstArm S = build_burst(sh);
            BurstArm S2 = build_burst(sh);
            record("burst_sharded_missing_gpu_word", d294::compare_integrated(S.arm, S2.arm),
                   S.meta.frame_decisions, S.meta.frame_bytes, 0);
        }
        {
            BurstOpts ab = base; ab.absent_stream = 1; ab.run_id = 0xD3070004ULL;
            BurstArm P = build_burst(ab);
            BurstArm P2 = build_burst(ab);
            record("burst_absent_peer", d294::compare_integrated(P.arm, P2.arm),
                   P.meta.frame_decisions, P.meta.frame_bytes, 0);
        }
        {
            BurstOpts both = base; both.absent_stream = 1; both.sharded_stream = 3;
            both.run_id = 0xD3070005ULL;
            BurstArm Q = build_burst(both);
            BurstArm Q2 = build_burst(both);
            record("burst_absent_and_sharded_priority", d294::compare_integrated(Q.arm, Q2.arm),
                   Q.meta.frame_decisions, Q.meta.frame_bytes, 0);
        }
    }

    // T4: shared vs independent callbacks with late rejection at stream6 row7
    {
        BurstOpts sh; sh.run_id = 0xD3070006ULL; sh.reject_stream = 6; sh.reject_idx = 7;
        sh.independent_callbacks = false;
        BurstOpts ind = sh; ind.independent_callbacks = true;
        BurstArm A = build_burst(sh);
        {
            BurstArm B = build_burst(ind);
            IResult r = d294::compare_integrated(A.arm, B.arm);
            bool census_diff = (A.meta.d_accepted != B.meta.d_accepted) ||
                               (A.meta.d_suppressed != B.meta.d_suppressed) ||
                               (A.meta.d_unattempted != B.meta.d_unattempted);
            bool frame_diff = A.arm.frame != B.arm.frame;
            record("burst_shared_vs_independent_callback", r,
                   census_diff ? 1u : 0u, frame_diff ? 1u : 0u,
                   (A.meta.d_suppressed > B.meta.d_suppressed ? A.meta.d_suppressed - B.meta.d_suppressed : B.meta.d_suppressed - A.meta.d_suppressed));
            record_info("burst_shared_callback_census", A.meta.d_accepted, A.meta.d_refused,
                        A.meta.d_suppressed);
            record_info("burst_indep_callback_census", B.meta.d_accepted, B.meta.d_refused,
                        B.meta.d_suppressed);
        }
        {
            BurstOpts no_rej = sh; no_rej.reject_stream = -1; // same run_id for same logits
            BurstArm N = build_burst(no_rej);
            record("burst_reject_vs_accept", d294::compare_integrated(A.arm, N.arm),
                   A.meta.d_refused, N.meta.d_refused, 0);
        }
    }

    // T5: sequence termination (EOS) + eos_id parameter difference
    {
        BurstOpts e; e.run_id = 0xD3070008ULL; e.eos_stream = 4;
        BurstArm E = build_burst(e);
        {
            BurstArm E2 = build_burst(e);
            record("burst_eos_equal", d294::compare_integrated(E.arm, E2.arm),
                   E.meta.frame_decisions, E.meta.frame_bytes, E.arm.finished);
        }
        {
            BurstOpts ne = e; ne.eos_stream = -1; // same run_id
            BurstArm NE = build_burst(ne);
            record("burst_eos_vs_no_eos", d294::compare_integrated(E.arm, NE.arm),
                   E.meta.frame_decisions, NE.meta.frame_decisions, 0);
        }
        {
            BurstOpts p1; p1.run_id = 0xD307000CULL;
            BurstArm P1 = build_burst(p1);
            BurstOpts p2 = p1; p2.eos_id_diff = true; // same run_id
            BurstArm P2 = build_burst(p2);
            IResult r = d294::compare_integrated(P1.arm, P2.arm);
            record("burst_eos_param_diff", r, P1.arm.frame != P2.arm.frame ? 1u : 0u,
                   P1.arm.finished, P2.arm.finished);
        }
    }

    // T6: 409600 original histories vs 65536 ring
    {
        BurstOpts base; base.run_id = 0xD307000BULL; base.all_greedy_full = true;
        BurstArm A = build_burst(base);
        {
            BurstOpts ef = base; ef.early_flip = 100;
            BurstArm B = build_burst(ef);
            bool chain_diff = (A.meta.chain_lo0 != B.meta.chain_lo0) ||
                              (A.meta.chain_hi0 != B.meta.chain_hi0);
            bool frame_diff = A.arm.frame != B.arm.frame;
            IResult r = d294::compare_integrated(A.arm, B.arm);
            record("burst_history_409600_early_flip", r,
                   chain_diff ? 1u : 0u, frame_diff ? 1u : 0u, A.meta.hist_bytes_per_arm);
        }
        {
            BurstOpts rf = base; rf.ring_flip = 400000;
            BurstArm C = build_burst(rf);
            IResult rc = d294::compare_integrated(A.arm, C.arm);
            record("burst_history_409600_ring_flip_coord", rc,
                   5u + 6784u, 5u + 400000u, A.meta.hist_bytes_per_arm);
        }
        {
            IntArm T = d294::clone_arm(A.arm);
            for (auto &row : T.rows) row.hist.tokens_len = 65536u;
            record("burst_history_tokens_len_truncated", d294::compare_integrated(A.arm, T),
                   65536u, A.meta.hist_bytes_per_arm, 0);
        }
    }

    // T7: full 65536 frame bound with mixed outcomes + refused-frame seam
    {
        uint32_t last_ok = 0, first_ref = 0, ref_count = 0, ref_limit = 0;
        uint64_t ref_need = 0;
        std::string ok_frame, ref_frame;
        bool found_ok = false, found_ref = false;
        for (uint32_t n = 30; n <= 90; ++n) {
            std::string f = frame_for_records(n, 0, false);
            auto decs = d294::parse_decisions(f);
            uint32_t mc = 0, ml = 0; uint64_t mn = 0;
            bool refused = parse_marker(f, mc, mn, ml);
            bool has_dec = f.find("\"decisions\":[") != std::string::npos;
            if (has_dec && !refused && decs.size() == n) {
                last_ok = n; ok_frame = f; found_ok = true;
            } else if (refused && !has_dec && decs.empty() && !found_ref) {
                first_ref = n; ref_frame = f; ref_count = mc; ref_need = mn; ref_limit = ml;
                found_ref = true;
            }
        }
        CHECK(found_ok && found_ref && first_ref == last_ok + 1u,
              "d307 boundary ok=%u ref=%u", last_ok, first_ref);
        CHECK(ok_frame.size() <= 65536u && ref_frame.size() <= 65536u,
              "d307 boundary frame bytes ok=%zu ref=%zu", ok_frame.size(), ref_frame.size());
        CHECK(ref_count == first_ref && ref_limit == 65536u,
              "d307 refused marker count=%u limit=%u", ref_count, ref_limit);
        auto ok_decs = d294::parse_decisions(ok_frame);
        bool order_ok = ok_decs.size() == last_ok;
        for (uint32_t i = 0; i < ok_decs.size(); ++i)
            order_ok &= (ok_decs[i].row == i) && (ok_decs[i].emitted == i);
        CHECK(order_ok, "d307 boundary preserved rank/row order");
        record_info("frame_boundary_65536", last_ok, first_ref, ref_need);
        record_info("frame_boundary_bytes", ok_frame.size(), ref_frame.size(),
                    ok_decs.empty() ? 0 : 1);
        std::string rf1 = frame_for_records(first_ref, 0, true);
        std::string rf2 = frame_for_records(first_ref, 1, true);
        CHECK(rf1 != rf2, "d307 refused frames differ");
        CHECK(d294::parse_decisions(rf1).empty() && d294::parse_decisions(rf2).empty(),
              "d307 refused frames parse empty");
        IntArm rfA, rfB;
        rfA.frame = rf1; rfB.frame = rf2;
        d294::parse_frame_evidence(rfA, 0);
        d294::parse_frame_evidence(rfB, 0);
        IResult rref = d294::compare_integrated(rfA, rfB);
        expect_result("refused_frame_false_equal", rref, Verdict::Unknown,
                      IStage::Completeness, "frame_refused", -1, -1, 3);
        record("refused_frame_false_equal", rref, rf1 != rf2 ? 1u : 0u, first_ref,
               ref_need);
    }

    // T8: simulated bounded 165/120 cold/cached first-divergence window
    {
        uint64_t t0 = pnow_ns();
        IResult cold{};
        uint32_t cold_steps = 0;
        for (uint32_t o = 0; o <= 165; ++o) {
            IntArm A = make_window_arm(o, 0xD307165ULL, false, 0, 0);
            IntArm B = make_window_arm(o, 0xD307165ULL, o == 165, 2, 43071);
            IResult r = d294::compare_integrated(A, B);
            cold_steps = o + 1;
            if (r.verdict != Verdict::Equal) { cold = r; break; }
        }
        uint64_t t_cold = pnow_ns() - t0;
        record("window_cold_165", cold, cold_steps, t_cold, 165u);
        t0 = pnow_ns();
        IResult cached{};
        uint32_t cached_steps = 0;
        for (uint32_t o = 0; o <= 120; ++o) {
            IntArm A = make_window_arm(o, 0xD307120ULL, false, 0, 0);
            IntArm B = make_window_arm(o, 0xD307120ULL, o == 120, 0, 17);
            IResult r = d294::compare_integrated(A, B);
            cached_steps = o + 1;
            if (r.verdict != Verdict::Equal) { cached = r; break; }
        }
        uint64_t t_cached = pnow_ns() - t0;
        record("window_cached_120", cached, cached_steps, t_cached, 120u);
        record_info("window_cost", t_cold, t_cached, 2u * 1024u * 4u);
    }

    // T9 D308: missing, same-count permutation, EOS-after-refusal, shared
    // instances, empty-vs-zero and truncated/refused fail-closed controls.
    {
        IntArm W = make_window_arm(0, 0xD3080001ULL, false, 0, 0);
        {
            IntArm M = d294::clone_arm(W);
            M.frame_present = false;
            M.frame_decisions_present = false;
            M.frame_slots_present = false;
            M.frame_decision_count = 0;
            IResult r = d294::compare_integrated(W, M);
            expect_result("d308_missing_frame", r, Verdict::Unknown,
                          IStage::Completeness, "frame_missing", 0, -1, 0);
            record("d308_missing_frame", r, 0, 0, 0);
        }
        {
            IntArm M = d294::clone_arm(W);
            M.rows[0].cb_present = false;
            IResult r = d294::compare_integrated(W, M);
            expect_result("d308_missing_callback", r, Verdict::Unknown, IStage::Delivery,
                          "callback_missing", 0, -1, 0);
            record("d308_missing_callback", r, 0, 0, 0);
        }
        {
            IntArm M = d294::clone_arm(W);
            M.rows[0].stop_present = false;
            IResult r = d294::compare_integrated(W, M);
            expect_result("d308_missing_stop", r, Verdict::Unknown, IStage::StopSettings,
                          "stop_settings_missing", 0, -1, 0);
            record("d308_missing_stop", r, 0, 0, 0);
            expect_result("d308_missing_vs_zero_stop", r, Verdict::Unknown,
                          IStage::StopSettings, "stop_settings_missing", 0, -1, 0);
            record("d308_missing_vs_zero_stop", r, 0, 0, 0);
        }
        {
            IntArm M = d294::clone_arm(W);
            M.slots[0].final_present = false;
            IResult r = d294::compare_integrated(W, M);
            expect_result("d308_missing_final", r, Verdict::Unknown, IStage::FinalState,
                          "final_state_missing", 0, -1, 0);
            record("d308_missing_final", r, 0, 0, 0);
        }
        BurstOpts sh;
        sh.run_id = 0xD3080002ULL;
        sh.reject_stream = 6;
        sh.reject_idx = 7;
        {
            BurstArm SH = build_burst(sh);
            IntArm P = d294::clone_arm(SH.arm);
            int ia = -1, is = -1;
            for (uint32_t i = 0; i < P.rows.size(); ++i) {
                if (ia < 0 && P.rows[i].cb_outcome == 1u) ia = int(i);
                if (is < 0 && P.rows[i].cb_outcome == 3u) is = int(i);
            }
            CHECK(ia >= 0 && is >= 0 && ia < is, "d308 permutation rows ia=%d is=%d", ia, is);
            if (ia >= 0 && is >= 0) std::swap(P.rows[ia].cb_outcome, P.rows[is].cb_outcome);
            IResult r = d294::compare_integrated(SH.arm, P);
            expect_result("d308_same_count_permutation", r, Verdict::Mismatch,
                          IStage::Delivery, "callback_outcomes", ia, -1, 0);
            record("d308_same_count_permutation", r, SH.meta.d_accepted, SH.meta.d_refused,
                   SH.meta.d_suppressed);
        }
        {
            BurstOpts si = sh;
            si.run_id = 0xD3080005ULL;
            BurstArm S1 = build_burst(si);
            {
                BurstArm S2 = build_burst(si);
                IResult r = d294::compare_integrated(S1.arm, S2.arm);
                expect_result("d308_shared_instances", r, Verdict::Equal, IStage::None,
                              nullptr, -1, -1, -1);
                record("d308_shared_instances", r, S1.meta.d_accepted, S1.meta.d_refused,
                       S1.meta.d_suppressed);
            }
            IntArm SW = d294::clone_arm(S1.arm);
            CHECK(SW.slots.size() == 8u && SW.slots[0].slot_id_present &&
                      SW.slots[0].slot_id == 0u && SW.slots[7].slot_id_present &&
                      SW.slots[7].slot_id == 7u,
                  "d308 shared slot order");
            if (SW.slots.size() == 8u) {
                FrameSlot &x = SW.slots[0], &y = SW.slots[7];
                std::swap(x.d_accepted, y.d_accepted);
                std::swap(x.d_refused, y.d_refused);
                std::swap(x.d_suppressed, y.d_suppressed);
                std::swap(x.d_unattempted, y.d_unattempted);
                std::swap(x.delivery_explicit_null, y.delivery_explicit_null);
                IResult rs = d294::compare_integrated(S1.arm, SW);
                expect_result("d308_shared_instance_census", rs, Verdict::Mismatch,
                              IStage::Delivery, "delivery_census", 0, -1, 0);
                record("d308_shared_instance_census", rs, S1.arm.slots[0].d_accepted,
                       S1.arm.slots[7].d_accepted, S1.meta.d_suppressed);
            }
        }
        {
            BurstOpts eo;
            eo.run_id = 0xD3080004ULL;
            eo.eos_stream = 4;
            eo.reject_stream = 4;
            eo.reject_idx = 2;
            BurstArm R2 = build_burst(eo);
            {
                BurstArm R2b = build_burst(eo);
                IResult req = d294::compare_integrated(R2.arm, R2b.arm);
                expect_result("d308_eos_after_refusal_equal", req, Verdict::Equal,
                              IStage::None, nullptr, -1, -1, -1);
                record("d308_eos_after_refusal_equal", req, R2.meta.frame_decisions,
                       R2.meta.frame_bytes, R2.arm.finished);
            }
            BurstOpts eo5 = eo;
            eo5.reject_idx = 5;
            BurstArm R5 = build_burst(eo5);
            IResult r = d294::compare_integrated(R2.arm, R5.arm);
            expect_result("d308_eos_after_refusal", r, Verdict::Mismatch,
                          IStage::Delivery, "callback_outcomes", 33, -1, 0);
            record("d308_eos_after_refusal", r, R2.meta.d_refused, R5.meta.d_refused,
                   R2.arm.finished);
        }
        {
            IntArm empty;
            IntArm zero;
            zero.frame_present = true;
            zero.frame_decisions_present = true;
            zero.frame_slots_present = true;
            zero.frame_decision_count = 0;
            IResult r = d294::compare_integrated(empty, zero);
            expect_result("d308_empty_vs_zero", r, Verdict::Unknown,
                          IStage::Completeness, "frame_missing", 0, -1, 0);
            record("d308_empty_vs_zero", r, 0, 0, 0);
            IResult rz = d294::compare_integrated(zero, zero);
            expect_result("d308_zero_equal", rz, Verdict::Equal, IStage::None, nullptr,
                          -1, -1, -1);
            record("d308_zero_equal", rz, 0, 0, 0);
        }
        {
            IntArm T;
            T.frame = "{\"decisions\":[{\"o\":0}";
            d294::parse_frame_evidence(T, 0);
            IResult r = d294::compare_integrated(T, T);
            expect_result("d308_truncated_frame", r, Verdict::Unknown,
                          IStage::Completeness, "frame_truncated", 0, -1, 0);
            record("d308_truncated_frame", r, 0, 0, 0);
            IntArm RF;
            RF.frame = "{\"decisions_refused\":{\"count\":55,\"need_bytes\":66169,"
                       "\"limit_bytes\":65536}}";
            d294::parse_frame_evidence(RF, 0);
            IntArm zero;
            zero.frame_present = true;
            zero.frame_decisions_present = true;
            zero.frame_slots_present = true;
            zero.frame_decision_count = 0;
            IResult rr = d294::compare_integrated(zero, RF);
            expect_result("d308_refused_vs_zero", rr, Verdict::Unknown,
                          IStage::Completeness, "frame_refused", -1, -1, 0);
            record("d308_refused_vs_zero", rr, 55, 66169, 65536);
            IntArm empty;
            IResult rm = d294::compare_integrated(empty, RF);
            expect_result("d308_refused_vs_missing", rm, Verdict::Unknown,
                          IStage::Completeness, "frame_missing", 0, -1, 0);
            record("d308_refused_vs_missing", rm, 55, 66169, 65536);
        }
    }

    uint64_t elapsed = pnow_ns() - t_start;
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    record_info("d307_total", elapsed, uint64_t(ru.ru_maxrss), g_checks);
    FILE *jf = std::fopen((g_outdir + "/d307_results.jsonl").c_str(), "w");
    if (!jf) return 2;
    for (const auto &o : g_out) {
        std::fprintf(jf, "{\"case\":\"%s\",\"verdict\":\"%s\",\"stage\":\"%s\","
                         "\"sub\":\"%s\",\"ordinal\":%d,\"rank\":%d,\"local\":%d,"
                         "\"words\":%llu,\"n1\":%llu,\"n2\":%llu,\"n3\":%llu}\n",
                     o.name.c_str(), o.verdict.c_str(), o.stage.c_str(), o.sub.c_str(),
                     o.ordinal, o.rank, o.local, (unsigned long long)o.words,
                     (unsigned long long)o.n1, (unsigned long long)o.n2,
                     (unsigned long long)o.n3);
    }
    std::fclose(jf);
    FILE *sf = std::fopen((g_outdir + "/d307_summary.txt").c_str(), "w");
    if (!sf) return 3;
    std::fprintf(sf, "D307 cases=%zu checks=%d failed=%d elapsed_ns=%llu peak_rss_kib=%llu "
                     "sizeof_IntRow=%zu sizeof_LogitGen=%zu sizeof_DecisionRecord=%zu\n",
                 g_out.size(), g_checks, g_failed, (unsigned long long)elapsed,
                 (unsigned long long)ru.ru_maxrss, sizeof(IntRow), sizeof(LogitGen),
                 sizeof(dec_cap::DecisionRecord));
    std::fclose(sf);
    std::printf("D307 cases=%zu checks=%d failed=%d elapsed_ns=%llu peak_rss_kib=%llu\n",
                g_out.size(), g_checks, g_failed, (unsigned long long)elapsed,
                (unsigned long long)ru.ru_maxrss);
    return g_failed ? 1 : 0;
}

} // namespace d307

#endif
