// a3_main.cpp -- A3 self-test, controls and A/B report.
//
// Every check is produced by a run. Each control is paired with a variant that
// must FAIL the property the control targets, so a passing control is evidence
// rather than an assertion.
#include "a3_harness.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace a3;

static int failures = 0;
static int checks = 0;
static void check(bool cond, const std::string &what) {
    ++checks;
    std::printf("  [%s] %s\n", cond ? "PASS" : "FAIL", what.c_str());
    if (!cond) ++failures;
}
static void section(const char *s) { std::printf("\n== %s ==\n", s); }

// ---------------------------------------------------------------- helpers
static bool same_decision(const Decision &a, const Decision &b) {
    // host_probes is deliberately excluded: it counts the exact comparisons
    // performed, which legitimately varies with the content of a refused seed
    // while the decision itself does not.
    return a.offer == b.offer && a.source == b.source && a.k == b.k &&
           a.tokens == b.tokens && a.prov == b.prov && a.position == b.position &&
           a.draft_rows == b.draft_rows && a.verify_rows == b.verify_rows &&
           a.exploration == b.exploration && a.score == b.score;
}

static bool same_committed(const RunResult &a, const RunResult &b) {
    if (a.seqs.size() != b.seqs.size()) return false;
    for (size_t i = 0; i < a.seqs.size(); ++i)
        if (a.seqs[i].committed != b.seqs[i].committed) return false;
    return true;
}

static bool ledger_conserves(const RunResult &r, std::string *why) {
    for (const auto &e : r.ledger.entries)
        if (!Ledger::entry_conserves(e, why)) return false;
    return true;
}

static bool budgets_respected(const RunResult &r, const Config &cfg, std::string *why) {
    // Group by step and check both row classes against the step's budgets.
    for (size_t i = 0; i < r.decisions.size(); ++i) {
        uint32_t draft = 0, verify = 0, n = 0;
        for (const auto &d : r.decisions[i]) {
            draft += d.draft_rows;
            verify += d.verify_rows;
            if (d.offer) ++n;
        }
        const uint32_t active = uint32_t(r.decisions[i].size());
        const uint32_t db = cfg.spec_batch_rows - std::max(active, 1u);
        const uint32_t vb = cfg.spec_batch_rows;   // total target rows per step
        if (draft > db) { if (why) *why = "draft rows over budget"; return false; }
        if (verify > vb) { if (why) *why = "verify rows over budget"; return false; }
        (void)n;
    }
    return true;
}

static uint32_t total_offered(const RunResult &r) {
    uint32_t t = 0;
    for (const auto &e : r.ledger.entries) t += e.offered;
    return t;
}
static uint32_t total_accepted(const RunResult &r) {
    uint32_t t = 0;
    for (const auto &e : r.ledger.entries) t += e.accepted;
    return t;
}

static std::vector<SeqFixture> workload_fixtures(const std::vector<Workload> &ws,
                                                 uint64_t seed, uint32_t prompt_len,
                                                 uint32_t gen_len) {
    std::vector<SeqFixture> fx;
    for (size_t i = 0; i < ws.size(); ++i) {
        SeqFixture f;
        f.seq_id = uint32_t(i + 1);
        f.workload = ws[i];
        StreamSpec sp = spec_for(ws[i], seed + 101u * uint64_t(i));
        sp.prompt_len = prompt_len;
        sp.gen_len = gen_len;
        f.stream = build_stream(sp);
        f.prompt_len = prompt_len;
        fx.push_back(std::move(f));
    }
    return fx;
}

// The brief's rule is c/(b*r) with commits per step b, c and whole-step time
// ratio r. With step time modelled as F + rho*rows (F fixed per step, rho per
// charged row), r < c/b becomes F < rho*(q*Rb - Rc)/(1-q) where q = c/b. This
// prints that bound. F and rho are unmeasured here, so this is a condition to
// test on hardware, not a speed claim.
static void win_condition(const char *label, const Ledger::Totals &b,
                          const Ledger::Totals &c) {
    if (!b.steps || !c.steps || !b.committed) return;
    const double q = (double(c.committed) / double(c.steps)) /
                     (double(b.committed) / double(b.steps));
    const double Rb = double(b.verify_rows + b.draft_rows) / double(b.steps);
    const double Rc = double(c.verify_rows + c.draft_rows) / double(c.steps);
    const double Pb = double(b.host_probes) / double(b.steps);
    const double Pc = double(c.host_probes) / double(c.steps);
    if (q >= 1.0) {
        std::printf("    %-10s c/b=%.4f rows/step b=%.2f c=%.2f probes/step b=%.0f c=%.0f"
                    " -> wins for any r < 1\n", label, q, Rb, Rc, Pb, Pc);
        return;
    }
    const double bound = (q * Rb - Rc) / (1.0 - q);
    if (bound <= 0.0)
        std::printf("    %-10s c/b=%.4f rows/step b=%.2f c=%.2f probes/step b=%.0f c=%.0f"
                    " -> cannot win: charged rows do not fall fast enough\n",
                    label, q, Rb, Rc, Pb, Pc);
    else
        std::printf("    %-10s c/b=%.4f rows/step b=%.2f c=%.2f probes/step b=%.0f c=%.0f"
                    " -> wins iff F/rho < %.2f\n", label, q, Rb, Rc, Pb, Pc, bound);
}

static void print_row(const char *label, const Ledger::Totals &t) {
    std::printf("  %-14s steps=%-5u offered=%-6u exec=%-6u acc=%-6u rej=%-5u "
                "disc=%-5u unused=%-6u committed=%-6u draft_rows=%-6u "
                "verify_rows=%-7u probes=%-8u unseen=%-5u rep=%-5u\n",
                label, t.steps, t.offered, t.executed, t.accepted, t.rejected,
                t.discarded, t.unused, t.committed, t.draft_rows, t.verify_rows,
                t.host_probes, t.unseen_positions, t.repetition_positions);
}

// ---------------------------------------------------------------- S1
// The baseline transcription must reproduce V's own oracle numbers from
// runtime/tests/test_runtime.cpp:8330 test_suffix_backoff_a19. If this fails,
// no comparison in this study stands.
static void s1_baseline_oracle() {
    section("S1 baseline transcription vs V's own A19 oracle");
    VerifiedPast h;
    for (uint32_t i = 0; i < 409308; ++i) h.append(777);
    for (uint32_t i = 0; i < 10; ++i) {
        for (uint32_t j = 0; j < 12; ++j) h.append(100 + i + j);
        for (uint32_t j = 0; j < 16; ++j) h.append(900 + i);
    }
    for (uint32_t j = 0; j < 12; ++j) h.append(100 + j);

    const uint32_t want_n[10] = {128, 128, 128, 128, 128, 128, 118, 91, 64, 37};
    const bool want_back[10] = {false, false, false, true, true, true, true, true, true, true};
    const uint32_t want_offer[10] = {16, 16, 16, 0, 0, 0, 1, 0, 0, 0};

    BaselineSeq s;
    std::vector<TokenId> drafts(128);
    unsigned total = 0, post = 0;
    bool ok_n = true, ok_b = true, ok_o = true;
    for (uint32_t i = 0; i < 10; ++i) {
        uint32_t src = 0, best = 0;
        const uint32_t n = ngram_draft_v(h, drafts.data(), 128, 4, kSpecMaxDrafts, &src, &best);
        if (n != want_n[i]) { ok_n = false;
            std::printf("    round %u ngram_draft=%u want %u\n", i, n, want_n[i]); }
        s.suffix_hit = true;
        if (s.backed_off() != want_back[i]) { ok_b = false;
            std::printf("    round %u backed_off=%d want %d\n", i, int(s.backed_off()),
                        int(want_back[i])); }
        const uint32_t cap = s.draft_cap(8, true, 3, 2);
        const uint32_t offer = std::min(n, cap);
        if (cap != want_offer[i] || offer != want_offer[i]) { ok_o = false;
            std::printf("    round %u cap=%u offer=%u want %u\n", i, cap, offer, want_offer[i]); }
        total += offer;
        if (s.backed_off()) post += offer;
        s.observe(offer + 1u, 1u);
        h.append(112 + i);
    }
    check(ok_n, "ngram_draft reproduces want_n {128x6,118,91,64,37}");
    check(ok_b, "backed_off reproduces want_back");
    check(ok_o, "draft_cap reproduces want_offer {16,16,16,0,0,0,1,0,0,0}");
    check(total == 49u && post == 1u, "total offered 49, post-backoff 1");
    check(s.backed_off() && s.backoff_steps == 3u, "backoff_steps == 3 after the storm");
    check(s.draft_cap(8, true, 3, 2) == 1u, "probe step offers 1 while backed off");
    s.observe(2, 2);
    check(!s.backed_off() && s.reject_streak == 0u && s.backoff_steps == 0u,
          "one accepted probe clears backoff");
    check(s.draft_cap(8, true, 3, 2) == 16u, "suffix cap returns to 16 at active 8");
    check(s.draft_cap(3, true, 3, 2) == kSpecMaxDrafts, "suffix cap is kSpecMaxDrafts at active 3");

    BaselineSeq learned;
    for (unsigned i = 0; i < kDraftBackoffRejects; ++i) learned.observe(2, 1);
    for (unsigned i = 0; i < kDraftProbeSteps - 1u; ++i) learned.observe(1, 1);
    check(learned.backed_off() && learned.backoff_steps == kDraftProbeSteps - 1u,
          "learned backoff probe clock matches V");
    check(learned.draft_cap(8, true, 3, 2) == 0u, "learned cap is 0 above max_active even on a probe");
    learned.suffix_hit = true;
    check(learned.draft_cap(8, true, 3, 2) == 1u, "suffix cap is 1 on the same probe step");

    BaselineSeq burst;
    burst.suffix_hit = true;
    bool burst_ok = true;
    for (int i = 0; i < 8; ++i) {
        if (burst.backed_off() || burst.draft_cap(8, true, 3, 2) != 16u) burst_ok = false;
        burst.observe(17, 17);
    }
    check(burst_ok, "a legitimate 17-row burst keeps 16 drafts at active 8");

    BaselineSeq sampled;
    sampled.suffix_hit = true;
    sampled.pending_draft_count = 16;
    for (unsigned i = 0; i < kDraftBackoffRejects; ++i) sampled.observe(17, 1);
    check(sampled.available_drafts() == 16u && sampled.draft_cap(8, true, 3, 2) == 0u,
          "available_drafts stays untrimmed while draft_cap backs off");
}

// ---------------------------------------------------------------- S2
static void s2_ledger(const std::vector<SeqFixture> &fx, const Config &cfg) {
    section("S2 ledger conservation and charging");
    for (int which = 0; which < 2; ++which) {
        std::string why;
        RunResult r;
        if (which == 0) { BaselinePolicy p(cfg); r = run(p, fx, cfg, RunOptions{}); }
        else { CandidatePolicy p(cfg); r = run(p, fx, cfg, RunOptions{}); }
        const char *nm = which == 0 ? "baseline" : "candidate";
        const bool ok = ledger_conserves(r, &why);
        check(ok, std::string(nm) + ": every ledger entry conserves" +
                  (ok ? std::string() : " -- " + why));
        const bool bud = budgets_respected(r, cfg, &why);
        check(bud, std::string(nm) + ": draft and verify rows stay inside the step budgets" +
                  (bud ? std::string() : " -- " + why));
        uint32_t zero_charge = 0;
        for (const auto &e : r.ledger.entries)
            if (e.executed && e.draft_rows + e.verify_rows + e.host_probes == 0u) ++zero_charge;
        check(zero_charge == 0u, std::string(nm) + ": no executed proposal carries a zero charge");
        uint32_t unverified_offered = 0;
        for (const auto &e : r.ledger.entries)
            if (e.prov == Prov::Unverified && e.offered) ++unverified_offered;
        check(unverified_offered == 0u,
              std::string(nm) + ": no proposal with unverified provenance was offered");
        uint32_t over = 0;
        for (const auto &e : r.ledger.entries)
            if (e.host_probes > cfg.host_probe_budget) ++over;
        check(over == 0u, std::string(nm) + ": host probes stay inside the declared budget");
    }
}

// ---------------------------------------------------------------- S3
static void s3_order_invariance() {
    section("S3 exact ties: order and slot independence");
    Config cfg;
    cfg.spec_batch_rows = 64;   // force real contention
    auto fx = workload_fixtures({Workload::Edits, Workload::Edits, Workload::Code,
                                 Workload::Edits, Workload::Edits, Workload::Debugging,
                                 Workload::Edits, Workload::Edits},
                                0xA11CEULL, 1024, 96);
    auto rev = fx;
    std::reverse(rev.begin(), rev.end());

    for (int which = 0; which < 2; ++which) {
        RunResult a, b;
        if (which == 0) {
            BaselinePolicy pa(cfg), pb(cfg);
            a = run(pa, fx, cfg, RunOptions{});
            b = run(pb, rev, cfg, RunOptions{});
        } else {
            CandidatePolicy pa(cfg), pb(cfg);
            a = run(pa, fx, cfg, RunOptions{});
            b = run(pb, rev, cfg, RunOptions{});
        }
        // Compare per sequence id, not per vector position.
        bool same = true;
        const size_t steps = std::min(a.decisions.size(), b.decisions.size());
        for (size_t t = 0; t < steps && same; ++t) {
            for (size_t i = 0; i < a.decisions[t].size() && same; ++i) {
                const uint32_t id = a.inputs[t][i].seq_id;
                for (size_t j = 0; j < b.decisions[t].size(); ++j)
                    if (b.inputs[t][j].seq_id == id &&
                        !same_decision(a.decisions[t][i], b.decisions[t][j])) { same = false; break; }
            }
        }
        const char *nm = which == 0 ? "baseline" : "candidate";
        if (which == 1)
            check(same, "candidate decisions are identical under a reversed request order");
        else
            check(!same, "CONTROL: baseline decisions DO change under a reversed request order");
        std::printf("    %s order-invariant: %s\n", nm, same ? "yes" : "no");
    }
}

// ---------------------------------------------------------------- S4
static void s4_state_exactness(const std::vector<SeqFixture> &fx, const Config &cfg) {
    section("S4 exact state: determinism and canonical serialisation");
    CandidatePolicy p1(cfg), p2(cfg);
    RunResult r1 = run(p1, fx, cfg, RunOptions{});
    RunResult r2 = run(p2, fx, cfg, RunOptions{});
    check(r1.state_hash == r2.state_hash, "two identical runs produce the same state hash");
    check(same_committed(r1, r2), "two identical runs commit the same tokens");
    bool same = true;
    for (size_t t = 0; t < r1.decisions.size() && same; ++t)
        for (size_t i = 0; i < r1.decisions[t].size() && same; ++i)
            if (!same_decision(r1.decisions[t][i], r2.decisions[t][i])) same = false;
    check(same, "two identical runs produce identical decisions");

    // A different fixture must move the hash, so the hash is not a constant.
    auto fx2 = workload_fixtures({Workload::Code, Workload::Debugging, Workload::Edits,
                                  Workload::Reasoning}, 0xFEEDULL + 7u, 2048, 256);
    CandidatePolicy p3(cfg);
    RunResult r3 = run(p3, fx2, cfg, RunOptions{});
    check(r3.state_hash != r1.state_hash, "a different fixture moves the state hash");

    const auto bytes = serialize_state(*p1.find(fx[0].seq_id));
    check(bytes.size() ==
              5u * 4u + kSourceCount * kWorkloadCount * (6u + 2u * (kSurvivalDepth + 1u)) * 4u,
          "state serialisation has the exact expected byte length");
    std::printf("    state hash %016llx, per-sequence state %zu bytes\n",
                (unsigned long long)r1.state_hash, bytes.size());
}

// ---------------------------------------------------------------- S5
static void s5_future_leak() {
    section("S5 future-leak control");
    Config cfg;
    auto fx = workload_fixtures({Workload::Reasoning, Workload::Reasoning}, 0xBEEF1ULL, 512, 128);
    for (auto &f : fx) { f.seed_mode = SeedMode::FutureLeak; f.seed_len = 8; f.seed_every = 1; }

    // Stream B: identical prompt, target diverges from the very first
    // generated position onward. The seed channel reads ahead of the commit,
    // so a policy that trusts seeds sees a different future at step 1.
    auto fx_b = fx;
    for (auto &f : fx_b)
        for (size_t i = f.prompt_len; i < f.stream.size(); ++i) f.stream[i] = 30000u + uint32_t(i % 977u);

    CandidatePolicy c1(cfg), c2(cfg);
    RunResult ca = run(c1, fx, cfg, RunOptions{});
    RunResult cb = run(c2, fx_b, cfg, RunOptions{});
    bool cand_same = !ca.decisions.empty() && !cb.decisions.empty() &&
                     same_decision(ca.decisions[0][0], cb.decisions[0][0]);
    check(cand_same, "candidate step-1 decision is invariant to the future");
    const CandidateSeq *cs = c1.find(fx[0].seq_id);
    check(cs && cs->refused_seeds > 0u, "candidate refused the future-leaking seed");
    uint32_t cand_admitted = 0;
    for (const auto &e : ca.ledger.entries)
        if (e.prov == Prov::DeclaredTrace && e.offered) ++cand_admitted;
    check(cand_admitted == 0u, "candidate never admitted a declared-trace seed");

    BaselinePolicy b1(cfg), b2(cfg);
    RunResult ba = run(b1, fx, cfg, RunOptions{});
    RunResult bb = run(b2, fx_b, cfg, RunOptions{});
    const bool base_same = !ba.decisions.empty() && !bb.decisions.empty() &&
                           same_decision(ba.decisions[0][0], bb.decisions[0][0]);
    check(!base_same, "CONTROL: baseline step-1 decision DOES change with the future");
    std::printf("    baseline accepts the leaking seed: %u accepted drafts on stream A, "
                "%u on stream B\n",
                total_accepted(ba), total_accepted(bb));
    std::printf("    candidate accepts: %u on stream A, %u on stream B\n",
                total_accepted(ca), total_accepted(cb));

    // The leaky accepts are not achievable by any legitimate policy, so this
    // is the size of the hole the provenance test closes, not a lost win.
    std::printf("    accepts from the leak: %u (not legitimately available) vs %u causal\n",
                total_accepted(ba), total_accepted(ca));
}

// ---------------------------------------------------------------- S6
static void s6_censoring() {
    section("S6 censored-choice controls");
    Config cfg;
    cfg.history_limit = 0;          // history off: the trained source is alone
    cfg.mtp_loaded = true;
    cfg.unknown_probe_period = 4;
    cfg.unknown_min_support = 8;
    // A periodic stream makes the synthetic labelled trace a perfect drafter,
    // so the source can actually scale and the control has something to move.
    std::vector<SeqFixture> fx(2);
    for (uint32_t i = 0; i < 2; ++i) {
        fx[i].seq_id = i + 1;
        fx[i].workload = Workload::Edits;
        fx[i].stream = periodic_stream(0xC0DEULL + i, 65, 512, 128);
        fx[i].prompt_len = 512;
        fx[i].mtp_mode = TraceMode::SyntheticPastCopy;
    }

    CandidatePolicy good(cfg);
    RunResult rg = run(good, fx, cfg, RunOptions{});
    Config naive_cfg = cfg;
    naive_cfg.naive_censoring = true;
    CandidatePolicy naive(naive_cfg);
    RunResult rn = run(naive, fx, naive_cfg, RunOptions{});

    const CandidateSeq *sg = good.find(fx[0].seq_id);
    const CandidateSeq *sn = naive.find(fx[0].seq_id);
    check(sg && sn, "both censoring variants produced state");
    if (sg && sn) {
        const SourceStat &a = sg->at(Source::NativeMtp, fx[0].workload);
        const SourceStat &b = sn->at(Source::NativeMtp, fx[0].workload);
        std::printf("    correct : offers=%u evidence=%u offered_at[1]=%u survived_at[1]=%u\n",
                    a.offers, a.evidence, a.offered_at[1], a.survived_at[1]);
        std::printf("    naive   : offers=%u evidence=%u offered_at[1]=%u survived_at[1]=%u\n",
                    b.offers, b.evidence, b.offered_at[1], b.survived_at[1]);
        check(a.evidence < b.evidence,
              "an unoffered step never enters the evidence count (correct < naive)");
        check(a.offered_at[1] < b.offered_at[1],
              "an unoffered step never enters the survival denominator");
    }
    check(same_committed(rg, rn), "both censoring variants commit identical tokens");
    bool differs = false;
    for (size_t t = 0; t < rg.decisions.size() && !differs; ++t)
        for (size_t i = 0; i < rg.decisions[t].size() && !differs; ++i)
            if (!same_decision(rg.decisions[t][i], rn.decisions[t][i])) differs = true;
    check(differs, "CONTROL: naive censoring changes the offered depths");
    check(rg.state_hash != rn.state_hash, "CONTROL: naive censoring changes the state");

    // Truncation censoring: a hard output cap leaves offered drafts that never
    // reach the target, and a mismatch leaves executed drafts never compared.
    Config cfg2;
    SeqFixture f;
    f.seq_id = 1;
    f.workload = Workload::Edits;
    f.stream = burst_stream(0xD00DULL, 24, 6, 1024, 256);
    f.prompt_len = 1024;
    f.max_tokens = 8;
    std::vector<SeqFixture> fx2{f};
    CandidatePolicy g2(cfg2);
    RunResult r2 = run(g2, fx2, cfg2, RunOptions{});
    uint32_t unused = 0, discarded = 0;
    for (const auto &e : r2.ledger.entries) { unused += e.unused; discarded += e.discarded; }
    std::printf("    capped fixture: unused=%u discarded=%u\n", unused, discarded);
    check(unused + discarded > 0u, "the capped fixture produces censored positions");
    const CandidateSeq *s2 = g2.find(fx2[0].seq_id);
    if (s2) {
        const SourceStat &st = s2->at(Source::History, fx2[0].workload);
        uint64_t expected = 0;
        for (const auto &e : r2.ledger.entries)
            if (e.source == Source::History)
                expected += std::min(e.accepted + e.rejected, kSurvivalDepth);
        uint64_t counted = 0;
        for (uint32_t d = 0; d <= kSurvivalDepth; ++d) counted += st.offered_at[d];
        std::printf("    survival denominator counted=%llu expected=%llu\n",
                    (unsigned long long)counted, (unsigned long long)expected);
        check(counted == expected,
              "the survival denominator counts exactly the determined positions");
        Config naive2 = cfg2;
        naive2.naive_censoring = true;
        CandidatePolicy n2(naive2);
        RunResult rn2 = run(n2, fx2, naive2, RunOptions{});
        const CandidateSeq *sn2 = n2.find(fx2[0].seq_id);
        check(sn2 && sn2->at(Source::History, fx2[0].workload).offered_at[1] > st.offered_at[1],
              "CONTROL: naive censoring counts censored positions as evidence");
        check(same_committed(r2, rn2), "both variants still commit identical tokens");
    }
}

// ---------------------------------------------------------------- S7
static void s7_repetition() {
    section("S7 genuine unseen positions vs repetition");
    Config cfg;

    // --- A19 storm: the context repeats, the continuation does not.
    {
        SeqFixture f;
        f.seq_id = 1;
        f.workload = Workload::Edits;
        auto h = a19_history();
        auto t = a19_target(64, 0x5EEDULL);
        f.stream = h;
        f.stream.insert(f.stream.end(), t.begin(), t.end());
        f.prompt_len = uint32_t(h.size());
        std::vector<SeqFixture> fx{f};

        BaselinePolicy b(cfg);
        RunResult rb = run(b, fx, cfg, RunOptions{});
        CandidatePolicy c(cfg);
        RunResult rc = run(c, fx, cfg, RunOptions{});
        const auto tb = rb.ledger.totals(), tc = rc.ledger.totals();
        print_row("A19 break", tb);
        print_row("A19 break", tc);
        win_condition("A19 break", tb, tc);
        check(same_committed(rb, rc), "A19 pattern break: both policies commit identical tokens");
        check(tb.offered > tc.offered,
              "A19 pattern break: the candidate offers fewer drafts than V");
        check(tc.offered == 0u || tc.accepted > 0u,
              "A19 pattern break: no candidate draft was wasted on an impossible copy");
        uint32_t contradicted = 0;
        for (const auto &e : rc.ledger.entries) if (e.contradicting) ++contradicted;
        check(contradicted > 0u || tc.offered == 0u,
              "A19 pattern break: the candidate saw contradicting past occurrences");
    }

    // --- A19 drift: the continuation keeps drifting, so copies are partly right.
    {
        SeqFixture f;
        f.seq_id = 1;
        f.workload = Workload::Edits;
        auto h = a19_history();
        f.stream = h;
        f.prompt_len = uint32_t(h.size());
        for (uint32_t i = 0; i < 64; ++i) f.stream.push_back(112 + (i % 4));
        std::vector<SeqFixture> fx{f};

        BaselinePolicy b(cfg);
        RunResult rb = run(b, fx, cfg, RunOptions{});
        CandidatePolicy c(cfg);
        RunResult rc = run(c, fx, cfg, RunOptions{});
        print_row("A19 drift", rb.ledger.totals());
        print_row("A19 drift", rc.ledger.totals());
        check(same_committed(rb, rc), "A19 drift: both policies commit identical tokens");
        std::printf("    drift: baseline offered %u accepted %u | candidate offered %u accepted %u\n",
                    total_offered(rb), total_accepted(rb), total_offered(rc), total_accepted(rc));
        win_condition("A19 drift", rb.ledger.totals(), rc.ledger.totals());
    }

    // --- genuine burst: the same region re-emitted verbatim.
    {
        SeqFixture f;
        f.seq_id = 1;
        f.workload = Workload::Edits;
        f.stream = burst_stream(0xB0B0ULL, 24, 4, 1024, 192);
        f.prompt_len = 1024;
        std::vector<SeqFixture> fx{f};

        BaselinePolicy b(cfg);
        RunResult rb = run(b, fx, cfg, RunOptions{});
        CandidatePolicy c(cfg);
        RunResult rc = run(c, fx, cfg, RunOptions{});
        print_row("burst", rb.ledger.totals());
        print_row("burst", rc.ledger.totals());
        win_condition("burst", rb.ledger.totals(), rc.ledger.totals());
        check(same_committed(rb, rc), "genuine burst: both policies commit identical tokens");
        check(total_accepted(rc) > 0u, "genuine burst: the candidate does not over-suppress");
        check(total_accepted(rc) * 100u >= total_accepted(rb) * 70u,
              "genuine burst: the candidate keeps at least 70% of V's accepted drafts");
    }
}

// ---------------------------------------------------------------- S8
static void s8_seed_provenance() {
    section("S8 external seed provenance");
    Config cfg;
    auto fx = workload_fixtures({Workload::Edits}, 0x5EED5ULL, 512, 128);
    for (auto &f : fx) { f.seed_mode = SeedMode::PastCopy; f.seed_len = 8; f.seed_every = 4; }
    CandidatePolicy c(cfg);
    RunResult rc = run(c, fx, cfg, RunOptions{});
    uint32_t verified = 0;
    for (const auto &e : rc.ledger.entries)
        if (e.prov == Prov::VerifiedPastCopy && e.offered) ++verified;
    check(verified > 0u, "a seed proven to be a copy of the verified past is admitted");

    auto fx2 = fx;
    for (auto &f : fx2) { f.seed_mode = SeedMode::FutureLeak; f.seed_every = 1; }
    CandidatePolicy c2(cfg);
    RunResult rc2 = run(c2, fx2, cfg, RunOptions{});
    const CandidateSeq *s = c2.find(fx2[0].seq_id);
    uint32_t admitted = 0;
    for (const auto &e : rc2.ledger.entries)
        if (e.prov == Prov::DeclaredTrace && e.offered) ++admitted;
    check(admitted == 0u, "a seed that is not a copy of the verified past is refused");
    check(s && s->refused_seeds > 0u, "the refusal is counted, not silently dropped");

    BaselinePolicy b(cfg);
    RunResult rb = run(b, fx2, cfg, RunOptions{});
    uint32_t base_admitted = 0;
    for (const auto &e : rb.ledger.entries)
        if (e.prov == Prov::DeclaredTrace && e.offered) ++base_admitted;
    check(base_admitted > 0u, "CONTROL: V admits the same seed without a provenance test");
}

// ---------------------------------------------------------------- S9
static void s9_source_binding() {
    section("S9 source eligibility binding");
    auto fx = workload_fixtures({Workload::Code}, 0x1234ULL, 512, 96);

    {   // no weights, no trace: nothing trained may ever be offered
        Config cfg;
        CandidatePolicy c(cfg);
        RunResult r = run(c, fx, cfg, RunOptions{});
        uint32_t trained = 0;
        for (const auto &e : r.ledger.entries)
            if (e.source == Source::NativeMtp || e.source == Source::DSpine2 ||
                e.source == Source::Dfly) ++trained;
        check(trained == 0u, "no trained source is offered without weights and a trace");
    }
    {   // native MTP bound: k <= 5, one drafter row per draft
        Config cfg;
        cfg.mtp_loaded = true;
        cfg.history_limit = 0;
        auto f2 = fx;
        for (auto &f : f2) f.mtp_mode = TraceMode::SyntheticPastCopy;
        CandidatePolicy c(cfg);
        RunResult r = run(c, f2, cfg, RunOptions{});
        bool ok = true, any = false;
        for (const auto &e : r.ledger.entries)
            if (e.source == Source::NativeMtp) {
                any = true;
                if (e.offered > cfg.mtp_max_k) ok = false;
                if (e.executed && e.draft_rows != e.executed) ok = false;
                if (e.executed && e.verify_rows != e.executed + 1u) ok = false;
            }
        check(any, "a synthetic labelled MTP trace produces MTP proposals");
        check(ok, "MTP proposals respect k<=5, draft_rows==k, verify_rows==k+1");
    }
    {   // DSpine2 bound: k <= 8, padded drafter rows
        Config cfg;
        cfg.dspine2_loaded = true;
        cfg.history_limit = 0;
        auto f2 = fx;
        for (auto &f : f2) f.dspine2_mode = TraceMode::SyntheticPastCopy;
        CandidatePolicy c(cfg);
        RunResult r = run(c, f2, cfg, RunOptions{});
        bool ok = true, any = false;
        for (const auto &e : r.ledger.entries)
            if (e.source == Source::DSpine2) {
                any = true;
                if (e.offered > cfg.dspine2_max_k) ok = false;
                if (e.executed && e.draft_rows != cfg.dspine2_rows_per_slot) ok = false;
            }
        check(any, "a synthetic labelled DSpine2 trace produces DSpine2 proposals");
        check(ok, "DSpine2 proposals respect k<=8 and the padded 8 drafter rows per slot");
    }
    {   // DSpine2 takes precedence over MTP, as in run_drafts
        Config cfg;
        cfg.mtp_loaded = true;
        cfg.dspine2_loaded = true;
        cfg.history_limit = 0;
        auto f2 = fx;
        for (auto &f : f2) { f.mtp_mode = TraceMode::SyntheticPastCopy;
                             f.dspine2_mode = TraceMode::SyntheticPastCopy; }
        CandidatePolicy c(cfg);
        RunResult r = run(c, f2, cfg, RunOptions{});
        uint32_t mtp = 0;
        for (const auto &e : r.ledger.entries) if (e.source == Source::NativeMtp) ++mtp;
        check(mtp == 0u, "with both loaded, DSpine2 takes precedence and MTP stays unused");
    }
    {   // DFly is present in V and deliberately unbound
        Config cfg;
        cfg.dfly_loaded = true;
        cfg.history_limit = 0;
        CandidatePolicy c(cfg);
        RunResult r = run(c, fx, cfg, RunOptions{});
        uint32_t dfly = 0;
        for (const auto &e : r.ledger.entries) if (e.source == Source::Dfly) ++dfly;
        check(dfly == 0u, "DFly is never eligible, even with its weights loaded");
    }
}

// ---------------------------------------------------------------- S10
static void s10_ab() {
    section("S10 A/B on the four workload classes");
    Config cfg;
    const Workload ws[4] = {Workload::Code, Workload::Debugging, Workload::Edits,
                            Workload::Reasoning};
    std::printf("  no model traces: only the history source can propose, so this\n"
                "  compares history policy against history policy. Nothing here is a\n"
                "  model, drafter or hardware claim. The F/rho bound counts device\n"
                "  rows only; the candidate's host probes are reported beside it and\n"
                "  must be measured before the bound means anything.\n");
    for (int w = 0; w < 4; ++w) {
        auto fx = workload_fixtures({ws[w]}, 0x1000ULL + uint64_t(w), 4096, 512);
        BaselinePolicy b(cfg);
        RunResult rb = run(b, fx, cfg, RunOptions{});
        CandidatePolicy c(cfg);
        RunResult rc = run(c, fx, cfg, RunOptions{});
        std::printf("\n  workload %s\n", workload_name(ws[w]));
        print_row("v8_shipped", rb.ledger.totals());
        print_row("a3_causal", rc.ledger.totals());
        check(same_committed(rb, rc),
              std::string(workload_name(ws[w])) + ": identical committed tokens");
        win_condition(workload_name(ws[w]), rb.ledger.totals(), rc.ledger.totals());
    }
}

// ---------------------------------------------------------------- main
int main(int argc, char **argv) {
    (void)argc; (void)argv;
    std::printf("A3 causal proposal policy -- host-only self test and A/B\n");
    std::printf("no model, no hardware, no services, token ids only\n");

    Config cfg;
    auto fx = workload_fixtures({Workload::Code, Workload::Debugging, Workload::Edits,
                                 Workload::Reasoning}, 0xFEEDULL, 2048, 256);

    s1_baseline_oracle();
    s2_ledger(fx, cfg);
    s3_order_invariance();
    s4_state_exactness(fx, cfg);
    s5_future_leak();
    s6_censoring();
    s7_repetition();
    s8_seed_provenance();
    s9_source_binding();
    s10_ab();

    std::printf("\n== %s (%d failing of %d checks) ==\n",
                failures ? "FAILURES" : "ALL CHECKS PASSED", failures, checks);
    return failures ? 1 : 0;
}
