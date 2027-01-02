#ifndef D324_TESTS_HPP
#define D324_TESTS_HPP
// D324: joined full-original-history + output witness controls, simultaneous
// faults, missing history, unknown frames, duplicated/late status pin.
// Aggregate verdicts/coordinates/counts only; raw synthetic data stays in memory.

#include <memory>
#include <utility>

namespace d324t {

using d294::IResult;
using d294::IStage;
using d294::IntArm;
using d289::Verdict;

struct Rec {
    std::string name, verdict, stage, sub;
    int ordinal = -1, rank = -1, local = -1;
    uint64_t words = 0, n1 = 0, n2 = 0, n3 = 0;
};
static std::vector<Rec> g_rec;

static uint64_t now_ns() {
    timespec ts{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
}
static const char *vname(Verdict v) { return d289::verdict_name(v); }
static const char *sname(IStage s) { return d294::istage_name(s); }

static void record(const char *name, IResult r, uint64_t n1 = 0, uint64_t n2 = 0,
                   uint64_t n3 = 0) {
    Rec o;
    o.name = name;
    o.verdict = vname(r.verdict);
    o.stage = sname(r.stage);
    o.sub = r.sub ? r.sub : "-";
    o.ordinal = r.ordinal; o.rank = r.rank; o.local = r.local;
    o.words = r.words; o.n1 = n1; o.n2 = n2; o.n3 = n3;
    g_rec.push_back(o);
}
static void record_info(const char *name, uint64_t n1, uint64_t n2 = 0, uint64_t n3 = 0) {
    Rec o;
    o.name = name; o.verdict = "INFO"; o.stage = "none"; o.sub = "-";
    o.n1 = n1; o.n2 = n2; o.n3 = n3;
    g_rec.push_back(o);
}
static void expect_ctrl(const char *name, IResult got, Verdict ev, IStage es,
                        const char *esub, int eo, int er, int el,
                        uint64_t n1 = 0, uint64_t n2 = 0, uint64_t n3 = 0) {
    bool ok = got.verdict == ev && got.stage == es && got.ordinal == eo &&
              got.rank == er && got.local == el &&
              (!esub || (got.sub && std::string(got.sub) == esub));
    CHECK(ok, "D324 %s expected %d/%d/%s/%d/%d/%d got %d/%d/%s/%d/%d/%d", name, int(ev),
          int(es), esub ? esub : "-", eo, er, el, int(got.verdict), int(got.stage),
          got.sub ? got.sub : "-", got.ordinal, got.rank, got.local);
    record(name, got, n1, n2, n3);
}
static void record_residual(const char *name, IResult got, uint64_t n1 = 0, uint64_t n2 = 0,
                            uint64_t n3 = 0) {
    record(name, got, n1, n2, n3);
}

static void bind_single_frame(IntArm &a, uint32_t emitted = 1) {
    a.frame_present = a.frame_decisions_present = a.frame_slots_present = true;
    a.frame_decision_count = uint32_t(a.rows.size());
    a.slots.clear();
    a.slot_owner.clear();
    d294::FrameSlot sl;
    sl.present = true; sl.slot_id_present = true; sl.slot_id = 0;
    sl.outcome_present = true; sl.outcome = 1; sl.stop_present = true; sl.stop = 0;
    sl.delivery_present = true; sl.d_accepted = emitted;
    sl.final_present = true; sl.finished = false; sl.emitted = emitted;
    a.slots.push_back(sl);
    d294::bind_slot_owner(a, 0u, 0x33200u);
}

struct SmallPair {
    d309t::StreamFx fx;
    std::unique_ptr<d309t::TapeCtx> ca, cb;
    d309::Witness wa{}, wb{};
    IntArm a, b;
};

static SmallPair make_small_pair(uint32_t L, uint64_t tag, int flip_a = -1, int flip_b = -1) {
    SmallPair p;
    auto &s = p.fx;
    s.tag = tag; s.base_end = L; s.begin = 0; s.reused_tokens = 0;
    s.scope = 0x5C01ULL; s.req_target = 0; s.req_id = d309::kNoU32;
    s.build_ring();
    p.ca = std::make_unique<d309t::TapeCtx>();
    p.cb = std::make_unique<d309t::TapeCtx>();
    p.wa = d309t::row_witness(s, 0, 0, 0, 7, *p.ca);
    p.wb = d309t::row_witness(s, 0, 0, 0, 7, *p.cb);
    p.ca->flip_pos = flip_a;
    p.cb->flip_pos = flip_b;
    p.a = d309t::int_arm_from_witness(p.wa, 0, 7, 0xD324AAULL);
    p.b = d309t::int_arm_from_witness(p.wb, 0, 7, 0xD324AAULL);
    bind_single_frame(p.a);
    bind_single_frame(p.b);
    return p;
}

struct JoinedBurst {
    d307::BurstArm b;
    std::array<d309t::StreamFx, 8> fx;
    std::vector<std::unique_ptr<d309t::TapeCtx>> ctx;
    std::vector<d309::Witness> w;
};

static JoinedBurst make_joined_burst(const d307::BurstOpts &o) {
    JoinedBurst jb;
    jb.b = d307::build_burst(o);
    constexpr uint32_t kHist = 409600u;
    std::array<uint32_t, 8> cnt{};
    std::array<std::vector<uint32_t>, 8> outs;
    const size_t n = jb.b.arm.rows.size();
    std::vector<uint32_t> js(n, 0);
    for (size_t oo = 0; oo < n; ++oo) {
        const auto &r = jb.b.arm.rows[oo];
        const uint32_t i = r.meta.slot_index;
        if (i >= 8u) continue;
        js[oo] = cnt[i]++;
        outs[i].push_back(r.out_token);
    }
    for (uint32_t i = 0; i < 8u; ++i) {
        auto &s = jb.fx[i];
        s.tag = 400u + i; s.base_end = kHist; s.begin = 0; s.reused_tokens = 0;
        s.scope = 0x7A00ULL + i; s.req_target = 0; s.req_id = d309::kNoU32;
        s.outputs = outs[i];
        s.build_ring();
    }
    jb.ctx.resize(n);
    jb.w.resize(n);
    for (size_t oo = 0; oo < n; ++oo) {
        const auto &r = jb.b.arm.rows[oo];
        const uint32_t i = r.meta.slot_index;
        jb.ctx[oo] = std::make_unique<d309t::TapeCtx>();
        jb.w[oo] = d309t::row_witness(jb.fx[i], js[oo], uint32_t(oo), js[oo],
                                      r.meta.seq_id, *jb.ctx[oo]);
    }
    // Joined comparisons use the D309 witness at the history_state edge; the
    // legacy materialized ring-rebuilt hist_tokens are dead weight here.
    for (auto &r : jb.b.arm.rows) {
        std::vector<uint32_t>().swap(r.hist_tokens);
        r.hist.tokens = nullptr;
        r.hist.tokens_len = 0;
    }
    return jb;
}

static std::vector<d309::Witness> with_flips(
    const JoinedBurst &jb, const std::vector<std::pair<uint32_t, int>> &flips,
    std::vector<d309t::TapeCtx> &store) {
    std::vector<d309::Witness> w = jb.w;
    store.resize(flips.size());
    for (size_t k = 0; k < flips.size(); ++k) {
        store[k] = *jb.ctx[flips[k].first];
        store[k].flip_pos = flips[k].second;
        w[flips[k].first].src.ctx = &store[k];
    }
    return w;
}

static void run_all(const std::string &outdir) {
    const uint64_t t_start = now_ns();
    record_info("d324_sizes", sizeof(d294::IntRow), sizeof(d294::FrameSlot),
                sizeof(d309::Witness));
    record_info("d324_workspace", d309::fixed_workspace_bytes(), sizeof(d294::IntRow),
                sizeof(d309::Witness));

    // ================= Joined 72-row, 409600-token burst =================
    d307::BurstOpts bo;
    bo.run_id = 0xD3240001ULL;
    bo.all_greedy_full = true;
    JoinedBurst jbA = make_joined_burst(bo);
    JoinedBurst jbB = make_joined_burst(bo);
    CHECK(jbA.b.arm.rows.size() == 72u && jbA.w.size() == 72u,
          "d324 joined rows=%zu w=%zu", jbA.b.arm.rows.size(), jbA.w.size());

    // Equal joined compare (median of 3 CPU-time repeats).
    uint64_t eq_ns[3]{};
    IResult eqr{};
    for (int rep = 0; rep < 3; ++rep) {
        uint64_t t0 = now_ns();
        eqr = d294::compare_integrated_stream(jbA.b.arm, jbB.b.arm, jbA.w, jbB.w);
        eq_ns[rep] = now_ns() - t0;
        bool ok = eqr.verdict == Verdict::Equal && eqr.words == 72ULL * 129280ULL;
        CHECK(ok, "d324 burst72 joined equal rep=%d v=%d words=%llu", rep,
              int(eqr.verdict), (unsigned long long)eqr.words);
    }
    uint64_t med = eq_ns[0];
    if ((eq_ns[0] <= eq_ns[1] && eq_ns[1] <= eq_ns[2]) ||
        (eq_ns[2] <= eq_ns[1] && eq_ns[1] <= eq_ns[0])) med = eq_ns[1];
    else if ((eq_ns[1] <= eq_ns[0] && eq_ns[0] <= eq_ns[2]) ||
             (eq_ns[2] <= eq_ns[0] && eq_ns[0] <= eq_ns[1])) med = eq_ns[0];
    else med = eq_ns[2];
    const uint64_t hwords = 8ULL * (9ULL * 409600ULL + 36ULL);
    expect_ctrl("d324_burst72_joined_equal", eqr, Verdict::Equal, IStage::None, nullptr,
                -1, -1, -1, med, hwords, 72ULL * 129280ULL);
    record_info("d324_burst72_joined_cost", med, hwords * 4ULL, 72ULL * 129280ULL);

    // History-only faults through the joined comparator.
    {
        std::vector<d309t::TapeCtx> store;
        std::vector<d309::Witness> wm = with_flips(jbA, {{0u, 100}}, store);
        expect_ctrl("d324_hist_flip100_row0",
                    d294::compare_integrated_stream(jbA.b.arm, jbB.b.arm, jbB.w, wm),
                    Verdict::Mismatch, IStage::State, "history", 0, -1, 105);
    }
    {
        std::vector<d309t::TapeCtx> store;
        std::vector<d309::Witness> wm = with_flips(jbA, {{36u, 400000}}, store);
        expect_ctrl("d324_hist_flip400000_row36",
                    d294::compare_integrated_stream(jbA.b.arm, jbB.b.arm, jbB.w, wm),
                    Verdict::Mismatch, IStage::State, "history", 36, -1, 400005);
    }
    {
        std::vector<d309t::TapeCtx> store;
        std::vector<d309::Witness> wm = with_flips(jbA, {{18u, 0}}, store);
        expect_ctrl("d324_hist_flip0_row18",
                    d294::compare_integrated_stream(jbA.b.arm, jbB.b.arm, jbB.w, wm),
                    Verdict::Mismatch, IStage::State, "history", 18, -1, 5);
    }
    {
        std::vector<d309t::TapeCtx> store;
        std::vector<d309::Witness> wm = with_flips(jbA, {{63u, 409599}}, store);
        expect_ctrl("d324_hist_flip_last_row63",
                    d294::compare_integrated_stream(jbA.b.arm, jbB.b.arm, jbB.w, wm),
                    Verdict::Mismatch, IStage::State, "history", 63, -1, 409604);
    }
    {
        std::vector<d309t::TapeCtx> store;
        std::vector<d309::Witness> wm = with_flips(jbA, {{71u, 409607}}, store);
        expect_ctrl("d324_hist_last_appended_row71",
                    d294::compare_integrated_stream(jbA.b.arm, jbB.b.arm, jbB.w, wm),
                    Verdict::Mismatch, IStage::State, "history", 71, -1, 409612);
    }
    // Earliest actual ordinal wins across simultaneous history faults.
    {
        std::vector<d309t::TapeCtx> store;
        std::vector<d309::Witness> wm =
            with_flips(jbA, {{36u, 400000}, {10u, 100}}, store);
        expect_ctrl("d324_hist_earliest_ordinal_10",
                    d294::compare_integrated_stream(jbA.b.arm, jbB.b.arm, jbB.w, wm),
                    Verdict::Mismatch, IStage::State, "history", 10, -1, 105);
    }
    {
        std::vector<d309t::TapeCtx> store;
        std::vector<d309::Witness> wm = with_flips(jbA, {{63u, 409599}, {0u, 100}}, store);
        expect_ctrl("d324_hist_earliest_ordinal_0",
                    d294::compare_integrated_stream(jbA.b.arm, jbB.b.arm, jbB.w, wm),
                    Verdict::Mismatch, IStage::State, "history", 0, -1, 105);
    }

    // Missing history evidence must fail closed (never legacy fallback).
    {
        std::vector<d309::Witness> none;
        expect_ctrl("d324_missing_history_empty",
                    d294::compare_integrated_stream(jbA.b.arm, jbB.b.arm, none, none),
                    Verdict::Unknown, IStage::State, "history", 0, -1, -1);
        expect_ctrl("d324_missing_history_one_side",
                    d294::compare_integrated_stream(jbA.b.arm, jbB.b.arm, jbA.w, none),
                    Verdict::Unknown, IStage::State, "history", -1, -1, -1);
        std::vector<d309::Witness> shortw(jbA.w.begin(), jbA.w.end() - 1);
        expect_ctrl("d324_missing_history_row71",
                    d294::compare_integrated_stream(jbA.b.arm, jbB.b.arm, shortw, shortw),
                    Verdict::Unknown, IStage::State, "history", 71, -1, -1);
        std::vector<d309::Witness> extra = jbA.w;
        extra.push_back(jbA.w[0]);
        expect_ctrl("d324_extra_history_witness",
                    d294::compare_integrated_stream(jbA.b.arm, jbB.b.arm, extra, extra),
                    Verdict::Unknown, IStage::State, "history", 72, -1, -1);
        IntArm z1, z2;
        z1.frame_present = z1.frame_decisions_present = z1.frame_slots_present = true;
        z2.frame_present = z2.frame_decisions_present = z2.frame_slots_present = true;
        std::vector<d309::Witness> one{jbA.w[0]};
        expect_ctrl("d324_extra_history_zero_rows",
                    d294::compare_integrated_stream(z1, z2, one, one),
                    Verdict::Unknown, IStage::State, "history", 0, -1, -1);
        std::vector<d309::Witness> z;
        expect_ctrl("d324_zero_rows_no_history_equal",
                    d294::compare_integrated_stream(z1, z2, z, z),
                    Verdict::Equal, IStage::None, nullptr, -1, -1, -1);
    }
    // Missing/stale observer, source, short fetch, chain and request evidence.
    {
        std::vector<d309::Witness> wm = jbB.w;
        wm[10].fresh = false;
        expect_ctrl("d324_missing_stale_observer",
                    d294::compare_integrated_stream(jbA.b.arm, jbB.b.arm, jbA.w, wm),
                    Verdict::Unknown, IStage::State, "observer", 10, -1, 2);
        wm = jbB.w; wm[10].cancelled = true;
        expect_ctrl("d324_missing_cancelled_observer",
                    d294::compare_integrated_stream(jbA.b.arm, jbB.b.arm, jbA.w, wm),
                    Verdict::Unknown, IStage::State, "observer", 10, -1, 2);
        wm = jbB.w; wm[10].present = false;
        expect_ctrl("d324_missing_absent_observer",
                    d294::compare_integrated_stream(jbA.b.arm, jbB.b.arm, jbA.w, wm),
                    Verdict::Unknown, IStage::State, "observer", 10, -1, 0);
        wm = jbB.w; wm[10].src.fetch = nullptr;
        expect_ctrl("d324_missing_source",
                    d294::compare_integrated_stream(jbA.b.arm, jbB.b.arm, jbA.w, wm),
                    Verdict::Unknown, IStage::State, "observer", 10, -1, 5);
        wm = jbB.w; wm[5].ring.chain_state = 0;
        expect_ctrl("d324_history_chain_off",
                    d294::compare_integrated_stream(jbA.b.arm, jbB.b.arm, jbA.w, wm),
                    Verdict::Unknown, IStage::State, "observer", 5, -1, 4);
        wm = jbB.w; wm[3].req.id ^= 1u;
        expect_ctrl("d324_history_request_id",
                    d294::compare_integrated_stream(jbA.b.arm, jbB.b.arm, jbA.w, wm),
                    Verdict::Mismatch, IStage::State, "request", 3, -1, 3);
        std::unique_ptr<d309t::TapeCtx> shortctx =
            std::make_unique<d309t::TapeCtx>(*jbB.ctx[10]);
        shortctx->readable = 500u;
        wm = jbB.w; wm[10].src.ctx = shortctx.get();
        expect_ctrl("d324_history_short_fetch",
                    d294::compare_integrated_stream(jbA.b.arm, jbB.b.arm, jbA.w, wm),
                    Verdict::Unknown, IStage::State, "history", 10, -1, 505);
    }

    // Ordered inputs vs history: earliest row ordinal, field order within row.
    {
        std::vector<d309t::TapeCtx> store;
        std::vector<d309::Witness> wm = with_flips(jbA, {{0u, 100}}, store);
        IntArm am = d294::clone_arm(jbB.b.arm);
        am.rows[0].meta.abs_pos ^= 1u;
        expect_ctrl("d324_state_field_before_history_row0",
                    d294::compare_integrated_stream(jbA.b.arm, am, jbA.w, wm),
                    Verdict::Mismatch, IStage::State, "ordered_inputs", 0, -1, 1);
        IntArm am2 = d294::clone_arm(jbB.b.arm);
        am2.rows[5].meta.abs_pos ^= 1u;
        expect_ctrl("d324_state_row0_history_before_row5_meta",
                    d294::compare_integrated_stream(jbA.b.arm, am2, jbA.w, wm),
                    Verdict::Mismatch, IStage::State, "history", 0, -1, 105);
    }

    // Multiple simultaneous faults: stage priority + earliest ordinal.
    {
        IntArm full = d294::clone_arm(jbB.b.arm);
        full.rows[10].lgen->mut_rank = 2; full.rows[10].lgen->mut_local = 43071;
        full.rows[10].lgen->mut_xor = 1;
        full.rows[2].cb_outcome = 3;
        full.rows[3].eos_id ^= 1u;
        full.slots[2].emitted ^= 1u;
        std::vector<d309t::TapeCtx> store;
        std::vector<d309::Witness> wm = with_flips(jbA, {{36u, 400000}}, store);
        expect_ctrl("d324_multi_history_earliest_stage",
                    d294::compare_integrated_stream(jbA.b.arm, full, jbA.w, wm),
                    Verdict::Mismatch, IStage::State, "history", 36, -1, 400005);
        IntArm full2 = d294::clone_arm(full);
        full2.rows[50].meta.token_id ^= 1u;
        expect_ctrl("d324_multi_history_before_later_meta",
                    d294::compare_integrated_stream(jbA.b.arm, full2, jbA.w, wm),
                    Verdict::Mismatch, IStage::State, "history", 36, -1, 400005);
        IntArm full3 = d294::clone_arm(full);
        full3.rows[5].meta.token_id ^= 1u;
        expect_ctrl("d324_multi_earlier_meta_wins",
                    d294::compare_integrated_stream(jbA.b.arm, full3, jbA.w, wm),
                    Verdict::Mismatch, IStage::State, "ordered_inputs", 5, -1, 2);
        expect_ctrl("d324_multi_logits_before_delivery",
                    d294::compare_integrated_stream(jbA.b.arm, full, jbA.w, jbB.w),
                    Verdict::Mismatch, IStage::Logits, "logits", 10, 2, 43071);
    }
    {
        IntArm a2 = d294::clone_arm(jbB.b.arm);
        a2.rows[2].cb_outcome = 4;
        a2.rows[10].cb_outcome = 4;
        expect_ctrl("d324_delivery_earliest_ordinal",
                    d294::compare_integrated_stream(jbA.b.arm, a2, jbA.w, jbB.w),
                    Verdict::Mismatch, IStage::Delivery, "callback_outcomes", 2, -1, 0);
        a2.rows[5].cb_outcome = 4;
        expect_ctrl("d324_delivery_earliest_still_2",
                    d294::compare_integrated_stream(jbA.b.arm, a2, jbA.w, jbB.w),
                    Verdict::Mismatch, IStage::Delivery, "callback_outcomes", 2, -1, 0);
    }
    {
        IntArm a2 = d294::clone_arm(jbB.b.arm);
        a2.rows[2].cb_outcome = 3;
        a2.rows[0].eos_id ^= 1u;
        expect_ctrl("d324_delivery_before_stop_stage",
                    d294::compare_integrated_stream(jbA.b.arm, a2, jbA.w, jbB.w),
                    Verdict::Mismatch, IStage::Delivery, "callback_outcomes", 2, -1, 0);
    }
    {
        IntArm a2 = d294::clone_arm(jbB.b.arm);
        a2.rows[1].eos_id ^= 1u;
        a2.rows[5].max_tokens ^= 1u;
        a2.slots[0].finished = true;
        expect_ctrl("d324_stop_earliest_ordinal_before_final",
                    d294::compare_integrated_stream(jbA.b.arm, a2, jbA.w, jbB.w),
                    Verdict::Mismatch, IStage::StopSettings, "stop_settings", 1, -1, 1);
    }
    {
        IntArm a2 = d294::clone_arm(jbB.b.arm);
        a2.slots[2].emitted ^= 1u;
        a2.slots[5].outcome = 2;
        expect_ctrl("d324_final_earliest_slot",
                    d294::compare_integrated_stream(jbA.b.arm, a2, jbA.w, jbB.w),
                    Verdict::Mismatch, IStage::FinalState, "final_state", 2, -1, 1);
    }
    {
        // Earlier mismatch beats later unavailable evidence; missing earlier stage
        // beats later mismatch.
        IntArm missing_frame = d294::clone_arm(jbB.b.arm);
        missing_frame.frame_present = false;
        missing_frame.frame_decisions_present = false;
        missing_frame.frame_slots_present = false;
        missing_frame.frame_decision_count = 0;
        std::vector<d309t::TapeCtx> store;
        std::vector<d309::Witness> wm = with_flips(jbA, {{0u, 100}}, store);
        expect_ctrl("d324_history_mismatch_before_missing_frame",
                    d294::compare_integrated_stream(jbA.b.arm, missing_frame, jbA.w, wm),
                    Verdict::Mismatch, IStage::State, "history", 0, -1, 105);
        IntArm logitm = d294::clone_arm(jbB.b.arm);
        logitm.rows[10].lgen->mut_rank = 2;
        logitm.rows[10].lgen->mut_local = 43071;
        logitm.rows[10].lgen->mut_xor = 1;
        std::vector<d309::Witness> none;
        expect_ctrl("d324_missing_history_before_logits",
                    d294::compare_integrated_stream(jbA.b.arm, logitm, none, none),
                    Verdict::Unknown, IStage::State, "history", 0, -1, -1);
        IntArm cf = d294::clone_arm(jbB.b.arm);
        cf.frame_present = false;
        cf.frame_decisions_present = false;
        cf.frame_slots_present = false;
        cf.frame_decision_count = 0;
        cf.rows[0].cb_outcome = 3;
        expect_ctrl("d324_missing_frame_before_delivery",
                    d294::compare_integrated_stream(jbA.b.arm, cf, jbA.w, jbB.w),
                    Verdict::Unknown, IStage::Completeness, "frame_missing", 0, -1, 0);
    }

    // ================= Length/coordinate controls through joined path =================
    {
        const uint32_t lens[5] = {0u, 65535u, 65536u, 65537u, 409600u};
        for (uint32_t L : lens) {
            SmallPair p = make_small_pair(L, 500u + L);
            std::vector<d309::Witness> wa{p.wa}, wb{p.wb};
            char name[64];
            std::snprintf(name, sizeof(name), "d324_joined_len_%u_equal", L);
            expect_ctrl(name, d294::compare_integrated_stream(p.a, p.b, wa, wb),
                        Verdict::Equal, IStage::None, nullptr, -1, -1, -1);
            if (L > 0u) {
                SmallPair f0 = make_small_pair(L, 500u + L, -1, 0);
                std::vector<d309::Witness> fa{f0.wa}, fb{f0.wb};
                std::snprintf(name, sizeof(name), "d324_joined_len_%u_flip_first", L);
                expect_ctrl(name, d294::compare_integrated_stream(f0.a, f0.b, fa, fb),
                            Verdict::Mismatch, IStage::State, "history", 0, -1, 5);
                SmallPair fl = make_small_pair(L, 500u + L, -1, int(L - 1u));
                std::vector<d309::Witness> la{fl.wa}, lb{fl.wb};
                std::snprintf(name, sizeof(name), "d324_joined_len_%u_flip_last", L);
                expect_ctrl(name, d294::compare_integrated_stream(fl.a, fl.b, la, lb),
                            Verdict::Mismatch, IStage::State, "history", 0, -1,
                            int(5u + L - 1u));
            }
        }
        SmallPair p100 = make_small_pair(409600u, 777u, -1, 100);
        std::vector<d309::Witness> wa{p100.wa}, wb{p100.wb};
        expect_ctrl("d324_joined_409600_pos100",
                    d294::compare_integrated_stream(p100.a, p100.b, wa, wb),
                    Verdict::Mismatch, IStage::State, "history", 0, -1, 105);
        SmallPair p400 = make_small_pair(409600u, 778u, -1, 400000);
        std::vector<d309::Witness> wa2{p400.wa}, wb2{p400.wb};
        expect_ctrl("d324_joined_409600_pos400000",
                    d294::compare_integrated_stream(p400.a, p400.b, wa2, wb2),
                    Verdict::Mismatch, IStage::State, "history", 0, -1, 400005);
    }

    // ================= Unknown frame / output witness controls =================
    {
        SmallPair p = make_small_pair(64u, 901u);
        std::vector<d309::Witness> wa{p.wa}, wb{p.wb};
        IntArm B;
        B = d294::clone_arm(p.b);
        B.frame_present = false;
        B.frame_decisions_present = false;
        B.frame_slots_present = false;
        B.frame_decision_count = 0;
        expect_ctrl("d324_unknown_frame_missing",
                    d294::compare_integrated_stream(p.a, B, wa, wb),
                    Verdict::Unknown, IStage::Completeness, "frame_missing", 0, -1, 0);
        B = d294::clone_arm(p.b);
        B.frame = "{\"decisions\":[{\"o\":0}";
        d294::parse_frame_evidence(B, 0);
        expect_ctrl("d324_unknown_frame_truncated",
                    d294::compare_integrated_stream(p.a, B, wa, wb),
                    Verdict::Unknown, IStage::Completeness, "frame_truncated", 0, -1, 0);
        B = d294::clone_arm(p.b);
        B.frame = "{\"decisions_refused\":{\"count\":55,\"need_bytes\":66169,"
                  "\"limit_bytes\":65536}}";
        d294::parse_frame_evidence(B, 0);
        expect_ctrl("d324_unknown_frame_refused_vs_decisions",
                    d294::compare_integrated_stream(p.a, B, wa, wb),
                    Verdict::Unknown, IStage::Completeness, "frame_refused", -1, -1, 0);
        IntArm RF1, RF2;
        RF1.frame = "{\"decisions_refused\":{\"count\":55,\"need_bytes\":66169,"
                    "\"limit_bytes\":65536}}";
        RF2.frame = RF1.frame;
        d294::parse_frame_evidence(RF1, 0);
        d294::parse_frame_evidence(RF2, 0);
        expect_ctrl("d324_refused_same_marker_not_equal",
                    d294::compare_integrated(RF1, RF2),
                    Verdict::Unknown, IStage::Completeness, "frame_refused", -1, -1, 3);
        RF2.frame = "{\"decisions_refused\":{\"count\":55,\"need_bytes\":66170,"
                    "\"limit_bytes\":65536}}";
        d294::parse_frame_evidence(RF2, 0);
        expect_ctrl("d324_refused_marker_difference",
                    d294::compare_integrated(RF1, RF2),
                    Verdict::Unknown, IStage::Completeness, "frame_refused", -1, -1, 1);
        B = d294::clone_arm(p.b); B.frame_decisions_present = false;
        expect_ctrl("d324_unknown_frame_decisions_missing",
                    d294::compare_integrated_stream(p.a, B, wa, wb),
                    Verdict::Unknown, IStage::Completeness, "frame_decisions", 0, -1, 0);
        B = d294::clone_arm(p.b); B.frame_slots_present = false;
        expect_ctrl("d324_unknown_frame_slots_missing",
                    d294::compare_integrated_stream(p.a, B, wa, wb),
                    Verdict::Unknown, IStage::Completeness, "frame_slots", 0, -1, 0);
        B = d294::clone_arm(p.b); B.frame_decision_count = 2;
        expect_ctrl("d324_unknown_frame_count_mismatch",
                    d294::compare_integrated_stream(p.a, B, wa, wb),
                    Verdict::Unknown, IStage::Completeness, "frame_decisions", 1, -1, 0);
        B = d294::clone_arm(p.b); B.slots[0].present = false;
        expect_ctrl("d324_unknown_slot_missing",
                    d294::compare_integrated_stream(p.a, B, wa, wb),
                    Verdict::Unknown, IStage::Completeness, "stream_slots", 0, -1, 1);
        B = d294::clone_arm(p.b); B.slots[0].outcome_present = false;
        expect_ctrl("d324_unknown_outcome_missing",
                    d294::compare_integrated_stream(p.a, B, wa, wb),
                    Verdict::Unknown, IStage::Completeness, "stream_slots", 0, -1, 2);
        B = d294::clone_arm(p.b); B.slots[0].outcome = 6;
        expect_ctrl("d324_unknown_outcome_failed",
                    d294::compare_integrated_stream(p.a, B, wa, wb),
                    Verdict::Unknown, IStage::Completeness, "stream_incomplete", 0, -1, 0);
        B = d294::clone_arm(p.b); B.slots[0].stop_present = false;
        expect_ctrl("d324_unknown_slot_stop_missing",
                    d294::compare_integrated_stream(p.a, B, wa, wb),
                    Verdict::Unknown, IStage::Completeness, "stream_slots", 0, -1, 3);
        B = d294::clone_arm(p.b); B.rows[0].cb_present = false;
        expect_ctrl("d324_unknown_callback_missing",
                    d294::compare_integrated_stream(p.a, B, wa, wb),
                    Verdict::Unknown, IStage::Delivery, "callback_missing", 0, -1, 0);
        B = d294::clone_arm(p.b); B.slots[0].delivery_present = false;
        expect_ctrl("d324_unknown_delivery_missing",
                    d294::compare_integrated_stream(p.a, B, wa, wb),
                    Verdict::Unknown, IStage::Delivery, "delivery_census_missing", 0, -1, 0);
        B = d294::clone_arm(p.b); B.slots[0].delivery_explicit_null = true;
        expect_ctrl("d324_delivery_null_vs_zero",
                    d294::compare_integrated_stream(p.a, B, wa, wb),
                    Verdict::Mismatch, IStage::Delivery, "delivery_census", 0, -1, 4);
        B = d294::clone_arm(p.b); B.rows[0].stop_present = false;
        expect_ctrl("d324_unknown_stop_missing",
                    d294::compare_integrated_stream(p.a, B, wa, wb),
                    Verdict::Unknown, IStage::StopSettings, "stop_settings_missing", 0, -1, 0);
        B = d294::clone_arm(p.b); B.rows[0].eos_id ^= 1u;
        expect_ctrl("d324_stop_eos_mismatch",
                    d294::compare_integrated_stream(p.a, B, wa, wb),
                    Verdict::Mismatch, IStage::StopSettings, "stop_settings", 0, -1, 1);
        B = d294::clone_arm(p.b); B.slots[0].final_present = false;
        expect_ctrl("d324_unknown_final_missing",
                    d294::compare_integrated_stream(p.a, B, wa, wb),
                    Verdict::Unknown, IStage::FinalState, "final_state_missing", 0, -1, 0);
        B = d294::clone_arm(p.b); B.slots[0].finished = true;
        expect_ctrl("d324_final_finished_mismatch",
                    d294::compare_integrated_stream(p.a, B, wa, wb),
                    Verdict::Mismatch, IStage::FinalState, "final_state", 0, -1, 0);
        B = d294::clone_arm(p.b); B.slots[0].emitted ^= 1u;
        expect_ctrl("d324_final_emitted_mismatch",
                    d294::compare_integrated_stream(p.a, B, wa, wb),
                    Verdict::Mismatch, IStage::FinalState, "final_state", 0, -1, 1);
        B = d294::clone_arm(p.b); B.slots[0].outcome = 2;
        expect_ctrl("d324_final_outcome_mismatch",
                    d294::compare_integrated_stream(p.a, B, wa, wb),
                    Verdict::Mismatch, IStage::FinalState, "final_state", 0, -1, 2);
        B = d294::clone_arm(p.b); B.slots[0].stop = 1;
        expect_ctrl("d324_final_stop_mismatch",
                    d294::compare_integrated_stream(p.a, B, wa, wb),
                    Verdict::Mismatch, IStage::FinalState, "final_state", 0, -1, 3);
        // History mismatch beats later unknown frame; missing earlier history
        // beats later logit mutation.
        SmallPair flip = make_small_pair(64u, 902u, -1, 10);
        std::vector<d309::Witness> fa{flip.wa}, fb{flip.wb};
        IntArm fm = d294::clone_arm(flip.b);
        fm.frame_present = false;
        fm.frame_decisions_present = false;
        fm.frame_slots_present = false;
        fm.frame_decision_count = 0;
        expect_ctrl("d324_history_beats_missing_frame",
                    d294::compare_integrated_stream(flip.a, fm, fa, fb),
                    Verdict::Mismatch, IStage::State, "history", 0, -1, 15);
    }

    // ================= Duplicated / late statuses + residual false-equal pin =================
    {
        // Same-count callback permutation.
        IntArm B = d294::clone_arm(jbB.b.arm);
        B.rows[2].cb_outcome = 3; B.rows[10].cb_outcome = 1;
        expect_ctrl("d324_callback_same_count_permutation",
                    d294::compare_integrated_stream(jbA.b.arm, B, jbA.w, jbB.w),
                    Verdict::Mismatch, IStage::Delivery, "callback_outcomes", 2, -1, 0);
        IntArm C = d294::clone_arm(jbB.b.arm);
        C.slots[0].d_accepted += 1u;
        expect_ctrl("d324_delivery_census_duplicate",
                    d294::compare_integrated_stream(jbA.b.arm, C, jbA.w, jbB.w),
                    Verdict::Mismatch, IStage::Delivery, "delivery_census", 0, -1, 0);
        IntArm D = d294::clone_arm(jbB.b.arm);
        D.slots[7].finished = true;
        expect_ctrl("d324_late_final_status",
                    d294::compare_integrated_stream(jbA.b.arm, D, jbA.w, jbB.w),
                    Verdict::Mismatch, IStage::FinalState, "final_state", 7, -1, 0);
        IntArm E = d294::clone_arm(jbB.b.arm);
        E.slots[7].outcome = 5;
        expect_ctrl("d324_late_cancelled_outcome",
                    d294::compare_integrated_stream(jbA.b.arm, E, jbA.w, jbB.w),
                    Verdict::Mismatch, IStage::FinalState, "final_state", 7, -1, 2);
        IntArm F = d294::clone_arm(jbB.b.arm);
        F.frame_decision_count = 73;
        expect_ctrl("d324_duplicate_decision_count",
                    d294::compare_integrated_stream(jbA.b.arm, F, jbA.w, jbB.w),
                    Verdict::Unknown, IStage::Completeness, "frame_decisions", 72, -1, 0);
        IntArm G = d294::clone_arm(jbB.b.arm);
        G.slots.clear();
        expect_ctrl("d324_slot_count_mismatch",
                    d294::compare_integrated_stream(jbA.b.arm, G, jbA.w, jbB.w),
                    Verdict::Unknown, IStage::Completeness, "stream_slots", 0, -1, 0);
    }
    // Residual probes: record current behavior without weakening controls.
    {
        IntArm swap = d294::clone_arm(jbB.b.arm);
        std::swap(swap.slots[0].slot_id, swap.slots[7].slot_id);
        uint64_t t0 = now_ns();
        IResult r = d294::compare_integrated_stream(jbA.b.arm, swap, jbA.w, jbB.w);
        uint64_t dt = now_ns() - t0;
        record_residual("residual_slot_id_swap", r, dt, 72u, 8u);

        IntArm dup = d294::clone_arm(jbB.b.arm);
        dup.slots[7].slot_id = 0u;
        t0 = now_ns();
        r = d294::compare_integrated_stream(jbA.b.arm, dup, jbA.w, jbB.w);
        dt = now_ns() - t0;
        record_residual("residual_duplicate_slot_id", r, dt, 72u, 8u);

        IntArm e1 = d294::clone_arm(jbA.b.arm);
        IntArm e2 = d294::clone_arm(jbB.b.arm);
        e1.slots.clear();
        e2.slots.clear();
        t0 = now_ns();
        r = d294::compare_integrated_stream(e1, e2, jbA.w, jbB.w);
        dt = now_ns() - t0;
        record_residual("residual_nonempty_rows_empty_slots", r, dt, 72u, 0u);

        IntArm je = d294::clone_arm(jbB.b.arm);
        je.rows[0].json_emitted ^= 1u;
        je.rows[0].json_ems ^= 1u;
        je.rows[0].json_pl ^= 1u;
        t0 = now_ns();
        r = d294::compare_integrated_stream(jbA.b.arm, je, jbA.w, jbB.w);
        dt = now_ns() - t0;
        record_residual("residual_json_ordinal_fields_ignored", r, dt, 72u, 3u);
    }

    const uint64_t elapsed = now_ns() - t_start;
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    Rec tot;
    tot.name = "d324_total"; tot.verdict = "INFO"; tot.stage = "none"; tot.sub = "-";
    tot.n1 = elapsed; tot.n2 = uint64_t(ru.ru_maxrss); tot.n3 = uint64_t(g_checks);
    g_rec.push_back(tot);
    FILE *jf = std::fopen((outdir + "/d324_results.jsonl").c_str(), "w");
    if (!jf) return;
    for (const auto &o : g_rec)
        std::fprintf(jf, "{\"case\":\"%s\",\"verdict\":\"%s\",\"stage\":\"%s\",\"sub\":\"%s\","
                         "\"ordinal\":%d,\"rank\":%d,\"local\":%d,\"words\":%llu,"
                         "\"n1\":%llu,\"n2\":%llu,\"n3\":%llu}\n",
                     o.name.c_str(), o.verdict.c_str(), o.stage.c_str(), o.sub.c_str(),
                     o.ordinal, o.rank, o.local, (unsigned long long)o.words,
                     (unsigned long long)o.n1, (unsigned long long)o.n2,
                     (unsigned long long)o.n3);
    std::fclose(jf);
    FILE *sf = std::fopen((outdir + "/d324_summary.txt").c_str(), "w");
    if (!sf) return;
    std::fprintf(sf, "D324 cases=%zu checks=%d failed=%d elapsed_ns=%llu peak_rss_kib=%llu "
                     "joined_burst_median_ns=%llu\n",
                 g_rec.size(), g_checks, g_failed, (unsigned long long)elapsed,
                 (unsigned long long)ru.ru_maxrss, (unsigned long long)med);
    std::fclose(sf);
    std::printf("D324 cases=%zu checks=%d failed=%d elapsed_ns=%llu peak_rss_kib=%llu\n",
                g_rec.size(), g_checks, g_failed, (unsigned long long)elapsed,
                (unsigned long long)ru.ru_maxrss);
}

} // namespace d324t

#endif
