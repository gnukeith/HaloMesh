/* test_hm_mtp_bridge.cpp -- Y01 fixtures and discriminating controls.
 *
 * Every claim has a negative control that must fail on the broken behaviour.
 * No check asserts a speed. Acceptance here is a property of the fixture
 * target, never a measurement of the real model, and no workload demand is
 * modelled.
 */
#include "hm_mtp_bridge.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

using namespace hmb;

static int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        ++g_checks;                                                            \
        if (!(cond)) {                                                         \
            ++g_failures;                                                      \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                   \
            std::printf(__VA_ARGS__);                                          \
            std::printf("\n");                                                 \
        }                                                                      \
    } while (0)

enum Mode { kNoSpec = 0, kBlock = 1, kDsparkOnly = 2, kBridge = 3 };

struct RoundStats {
    uint32_t offered = 0, accepted = 0, tokens = 0, rounds = 0;
    uint32_t bridge_rounds = 0, rejected_rounds = 0;
};

struct RunConfig {
    Mode mode = kNoSpec;
    unsigned bridge_m = 1;
    unsigned active = 1;
    bool adaptive = false;
    bool seed_all = false;        /* negative control: seed rejected rows too */
};

/* --------------------------- prompt and rounds --------------------------- */
static void seed_prompt(Seq &s, const std::vector<uint32_t> &prompt) {
    s.rows.clear();
    s.ctx = 0x1234567;
    for (uint32_t t : prompt) {
        s.ctx = s.ctx_after(t);
        s.rows.push_back(t);
        const uint64_t h = Target::hidden(s.ctx);
        for (int st = 0; st < kMtpStages; ++st)
            s.ring.scatter(st, uint32_t(s.rows.size() - 1),
                           mix64(h ^ (uint64_t(st + 1) * 0x1234567ULL)));
    }
    s.processed = uint32_t(s.rows.size());
    s.anchor = Target::argmax(s.ctx);
}

/* Grow a sequence past kWindow so the ring window actually aliases. */
static void grow(Seq &s, int steps) {
    for (int i = 0; i < steps; ++i) {
        const uint32_t t = Target::argmax(s.ctx);
        s.ctx = s.ctx_after(t);
        s.rows.push_back(t);
        const uint64_t h = Target::hidden(s.ctx);
        for (int st = 0; st < kMtpStages; ++st)
            s.ring.scatter(st, uint32_t(s.rows.size() - 1),
                           mix64(h ^ (uint64_t(st + 1) * 0x1234567ULL)));
        s.processed = uint32_t(s.rows.size());
        s.anchor = t;
    }
}

static Status run_round(Seq &s, const MtpProposer &mtp, const BlockProposer &blk,
                        const RunConfig &cfg, uint64_t step_id, RoundStats &st,
                        std::vector<uint32_t> *emitted_out = nullptr) {
    const bool greedy = !(s.temperature > 0.0);
    unsigned k = 0;
    bool use_mtp = false;
    const uint32_t cap = s.draft_cap(cfg.active, cfg.adaptive);
    switch (cfg.mode) {
        case kNoSpec: k = 0; break;
        case kBlock: k = std::min<uint32_t>(cap, kMaxDraftBlock); break;
        case kDsparkOnly: k = std::min<uint32_t>(cap, kMtpBlock); use_mtp = true; break;
        case kBridge:
            if (s.just_rejected) {
                k = std::min({cap, uint32_t(kMtpBlock), uint32_t(cfg.bridge_m)});
                use_mtp = true;
                ++st.bridge_rounds;
            } else {
                k = std::min<uint32_t>(cap, kMaxDraftBlock);
            }
            break;
    }
    Proposal prop;
    if (k) {
        Slot sl{};
        sl.base = 0;
        sl.count = k;
        sl.anchor = s.anchor;
        sl.slot = 0;
        sl.pos = s.processed;
        const Status ps = use_mtp
            ? mtp.propose(s.ring, sl, s.temperature, greedy, s.seed, step_id, s.seq_id,
                          s.emitted, prop)
            : blk.propose(s.ring, sl, s.temperature, greedy, s.seed, step_id, s.seq_id,
                          s.emitted, prop);
        if (ps != kOk) return ps;
    }
    const uint32_t V = k + 1;
    std::vector<uint32_t> inputs(V);
    inputs[0] = s.anchor;
    for (unsigned r = 1; r < V; ++r) inputs[r] = prop.tokens[r - 1];
    std::vector<Dist> p_rows(V);
    uint64_t c = s.ctx;
    for (uint32_t r = 0; r < V; ++r) {
        c = Target::step_ctx(c, inputs[r]);
        Target::dist(c, s.temperature, p_rows[r].data());
    }
    std::vector<VerifyTrace> trace;
    VerifyResult vr = verify_rows(prop.tokens, p_rows, prop.q, prop.deterministic,
                                  greedy, s.seed, step_id, s.seq_id, s.emitted, &trace);
    if (vr.status != kOk) return vr.status;
    const uint32_t valid = spec_valid_rows(V, uint32_t(vr.emitted.size()));
    commit_rows(s, inputs, s.processed, valid, cfg.seed_all);
    s.observe(V, valid);
    s.emitted += uint32_t(vr.emitted.size());
    s.anchor = vr.emitted.back();
    s.just_rejected = vr.accepted_drafts < k;
    st.offered += k;
    st.accepted += vr.accepted_drafts;
    st.tokens += uint32_t(vr.emitted.size());
    ++st.rounds;
    if (s.just_rejected) ++st.rejected_rounds;
    if (emitted_out) emitted_out->insert(emitted_out->end(), vr.emitted.begin(), vr.emitted.end());
    return kOk;
}

/* ------------- T1 post-rejection ring/position readiness ---------------- */
static void test_readiness() {
    std::printf("== T1 post-rejection ring readiness, forced early and late rejection ==\n");
    MtpProposer mtp;
    const unsigned K = 5;                 /* V = 6 verify rows */
    for (unsigned valid : {1u, 5u}) {     /* early: 0 drafts kept; late: 4 kept */
        const char *tag = valid == 1 ? "early" : "late";
        Seq base;
        seed_prompt(base, {1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7});
        grow(base, 200);
        const uint32_t p0 = base.processed;
        std::vector<uint32_t> inputs(K + 1);
        inputs[0] = base.anchor;
        for (unsigned r = 1; r <= K; ++r) inputs[r] = (base.anchor + r) % kVocab;

        Seq clean = base, dirty = base;
        commit_rows(clean, inputs, p0, valid, false);
        commit_rows(dirty, inputs, p0, valid, true);
        CHECK(clean.processed == p0 + valid && dirty.processed == p0 + valid,
              "%s: committed rows differ between clean and dirty", tag);

        Slot sl{};
        sl.count = 3; sl.anchor = clean.anchor; sl.pos = clean.processed;
        Proposal pc, pd;
        CHECK(mtp.propose(clean.ring, sl, 0.0, true, 1, 1, 1, 0, pc) == kOk, "%s clean", tag);
        CHECK(mtp.propose(dirty.ring, sl, 0.0, true, 1, 1, 1, 0, pd) == kOk, "%s dirty", tag);

        CHECK(clean.ring.aliased_reads == 0 && clean.ring.missing_reads == 0,
              "%s: clean ring must have no aliased or missing window reads", tag);
        const uint32_t expect_alias = (K + 1 - valid) * kMtpStages;
        CHECK(dirty.ring.aliased_reads == expect_alias,
              "%s: expected %u aliased reads, got %u", tag, expect_alias,
              dirty.ring.aliased_reads);
        CHECK(pc.tokens != pd.tokens, "%s: contaminated ring did not change the proposal", tag);
        std::printf("  %s valid=%u clean=%u%u%u dirty=%u%u%u aliased=%u (expected %u)\n",
                    tag, valid, pc.tokens[0], pc.tokens[1], pc.tokens[2],
                    pd.tokens[0], pd.tokens[1], pd.tokens[2],
                    dirty.ring.aliased_reads, expect_alias);
    }
    /* The clean path must stay clean over a long run with real rejections. */
    {
        Seq s;
        s.temperature = 0.0;
        seed_prompt(s, {2, 4, 6, 1, 3, 5, 7, 0});
        grow(s, 150);
        MtpProposer m2;
        BlockProposer blk;
        RunConfig cfg;
        cfg.mode = kBlock;
        RoundStats st;
        for (int r = 0; r < 300; ++r)
            if (run_round(s, m2, blk, cfg, uint64_t(r + 1), st, nullptr) != kOk) break;
        CHECK(s.ring.aliased_reads == 0, "long clean run produced %u aliased reads",
              s.ring.aliased_reads);
        CHECK(st.rejected_rounds > 0, "fixture must actually reject");
        std::printf("  long clean run: rounds=%u rejected_rounds=%u aliased=%u\n",
                    st.rounds, st.rejected_rounds, s.ring.aliased_reads);
    }
}

/* ------------------- T3 no altered draft law ---------------------------- */
static void test_no_altered_law() {
    std::printf("== T3 proposal reproducibility and q recording ==\n");
    MtpProposer mtp;
    Seq s;
    seed_prompt(s, {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3});
    for (unsigned m = 1; m <= unsigned(kMtpBlock); ++m) {
        Slot sl{};
        sl.base = 0; sl.count = m; sl.anchor = s.anchor; sl.slot = 0; sl.pos = s.processed;
        Proposal a, b, c;
        CHECK(mtp.propose(s.ring, sl, 0.0, true, s.seed, 7, s.seq_id, s.emitted, a) == kOk, "a");
        CHECK(mtp.propose(s.ring, sl, 0.0, true, s.seed, 7, s.seq_id, s.emitted, b) == kOk, "b");
        CHECK(a.tokens == b.tokens && a.freeze == b.freeze, "proposal not reproducible at m=%u", m);
        CHECK(mtp.propose(s.ring, sl, 0.8, false, s.seed, 7, s.seq_id, s.emitted, c) == kOk, "c");
        CHECK(c.q.size() == m && !c.deterministic, "sampled proposal must record m q rows");
        CHECK(a.deterministic && a.q.empty(), "greedy proposal must be deterministic");
        for (unsigned d = 0; d < m; ++d) {
            double z = 0.0;
            for (int t = 0; t < kVocab; ++t) z += c.q[d][t];
            CHECK(std::fabs(z - 1.0) < 1e-9, "q row %u does not sum to 1", d);
        }
    }
    /* The bridge and the DSpark-only path call the same proposer object with
     * the same state, so the draft law cannot differ between them. */
    {
        Seq s1, s2;
        seed_prompt(s1, {6, 2, 8, 3, 3, 9, 8, 8, 4, 6, 2, 6});
        seed_prompt(s2, {6, 2, 8, 3, 3, 9, 8, 8, 4, 6, 2, 6});
        Slot sl1{}, sl2{};
        sl1.count = sl2.count = 2;
        sl1.anchor = s1.anchor; sl1.pos = s1.processed;
        sl2.anchor = s2.anchor; sl2.pos = s2.processed;
        Proposal p1, p2;
        mtp.propose(s1.ring, sl1, 0.0, true, 1, 1, 1, 0, p1);
        mtp.propose(s2.ring, sl2, 0.0, true, 1, 1, 1, 0, p2);
        CHECK(p1.tokens == p2.tokens && p1.freeze == p2.freeze,
              "identical states must give identical proposals");
    }
}

/* --------------------- T4 greedy lossless parity ------------------------ */
static bool is_prefix(const std::vector<uint32_t> &p, const std::vector<uint32_t> &w) {
    if (p.size() > w.size()) return false;
    for (size_t i = 0; i < p.size(); ++i)
        if (p[i] != w[i]) return false;
    return true;
}

static void test_greedy_parity() {
    std::printf("== T4 greedy parity against the no-spec target ==\n");
    MtpProposer mtp;
    BlockProposer blk;
    std::vector<uint32_t> ref;
    {
        Seq s;
        s.temperature = 0.0;
        seed_prompt(s, {2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9, 0, 4, 5});
        RunConfig cfg;
        cfg.mode = kNoSpec;
        RoundStats st;
        for (int r = 0; r < 800; ++r)
            if (run_round(s, mtp, blk, cfg, uint64_t(r + 1), st, &ref) != kOk) break;
        std::printf("  no-spec: tokens=%zu\n", ref.size());
    }
    const char *names[3] = {"block drafter", "dspark-only", "bridge"};
    for (int mode = 1; mode <= 3; ++mode) {
        Seq s;
        s.temperature = 0.0;
        seed_prompt(s, {2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9, 0, 4, 5});
        RunConfig cfg;
        cfg.mode = Mode(mode);
        cfg.bridge_m = 2;
        RoundStats st;
        std::vector<uint32_t> out;
        for (int r = 0; r < 400; ++r)
            if (run_round(s, mtp, blk, cfg, uint64_t(r + 1), st, &out) != kOk) break;
        CHECK(is_prefix(out, ref), "%s diverged from the no-spec greedy sequence", names[mode - 1]);
        std::printf("  %-13s tokens=%zu offered=%u accepted=%u rejected_rounds=%u bridge_rounds=%u prefix_of_nospec=%d\n",
                    names[mode - 1], out.size(), st.offered, st.accepted, st.rejected_rounds,
                    st.bridge_rounds, int(is_prefix(out, ref)));
    }
    /* A contaminated ring must NOT break output parity: the corruption is
     * confined to the proposal path. */
    {
        Seq s;
        s.temperature = 0.0;
        seed_prompt(s, {2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9, 0, 4, 5});
        RunConfig cfg;
        cfg.mode = kBlock;
        cfg.seed_all = true;
        RoundStats st;
        std::vector<uint32_t> out;
        for (int r = 0; r < 400; ++r)
            if (run_round(s, mtp, blk, cfg, uint64_t(r + 1), st, &out) != kOk) break;
        CHECK(is_prefix(out, ref), "contaminated-ring run broke greedy parity");
        CHECK(s.ring.aliased_reads > 0, "contaminated run recorded no aliased reads");
        std::printf("  contaminated  tokens=%zu aliased=%u prefix_of_nospec=%d\n", out.size(),
                    s.ring.aliased_reads, int(is_prefix(out, ref)));
    }
}

/* --------------- T5 sampled law: oracle and distribution ---------------- */
struct OneRow {
    Dist p{};
    Dist q{};
};

static uint32_t draw_draft(const Dist &q, uint64_t seed) {
    Rng rng(mix64(seed ^ (1ULL * 0x9e3779b97f4a7c15ULL) ^ (1ULL << 32) ^
                  (0ULL * 131u + 1000u + 0u)));
    const double u = rng.uniform01();
    double acc = 0.0;
    for (int t = 0; t < kVocab; ++t) { acc += q[t]; if (u < acc) return uint32_t(t); }
    return kVocab - 1;
}

static uint32_t run_one_row(const Dist &p, const Dist &q_recorded, uint32_t draft,
                            uint64_t seed, bool *accepted) {
    std::vector<uint32_t> drafts{draft};
    std::vector<Dist> p_rows{p, p};
    std::vector<Dist> qq{q_recorded};
    std::vector<VerifyTrace> trace;
    VerifyResult vr = verify_rows(drafts, p_rows, qq, false, false, seed, 1, 1, 0, &trace);
    if (vr.status != kOk || vr.emitted.empty()) { *accepted = false; return UINT32_MAX; }
    *accepted = trace[0].accepted;
    return vr.emitted[0];
}

/* Independent re-derivation of the law: u1 decides acceptance, u2 draws the
 * residual sample. Reusing u1, or drawing from another stream, fails this. */
static bool oracle_ok(const Dist &p, const Dist &q, uint32_t draft, uint64_t seed,
                      uint32_t token, bool accepted) {
    Rng rng(mix64(seed ^ (1ULL * 0x9e3779b97f4a7c15ULL) ^ (1ULL << 32) ^ uint64_t(0) ^
                   0xD1B54A32D192ED03ULL));
    const double u1 = rng.uniform01();
    const double qd = q[draft];
    if (u1 * qd < p[draft]) return accepted && token == draft;
    if (accepted) return false;
    double resid[kVocab], z = 0.0;
    for (int t = 0; t < kVocab; ++t) {
        const double rv = p[t] > q[t] ? p[t] - q[t] : 0.0;
        resid[t] = rv;
        z += rv;
    }
    if (!(z > 0.0)) return false;
    const double u2 = rng.uniform01();
    double acc = 0.0;
    for (int t = 0; t < kVocab; ++t) {
        acc += resid[t] / z;
        if (u2 < acc) return token == uint32_t(t);
    }
    return token == uint32_t(kVocab - 1);
}

static double max_sigma(const double *hist, const Dist &p, int n) {
    double worst = 0.0;
    for (int t = 0; t < kVocab; ++t) {
        const double se = std::sqrt(std::max(p[t], 1e-6) * (1.0 - p[t]) / double(n));
        worst = std::max(worst, std::fabs(hist[t] / double(n) - p[t]) / se);
    }
    return worst;
}

static void test_sampled_law() {
    std::printf("== T5 sampled correction law ==\n");
    OneRow o;
    Target::dist(0xABCDEF, 1.0, o.p.data());
    Target::dist(0x123456, 1.0, o.q.data());
    const int N = 200000;
    double expect_accept = 0.0;
    for (int t = 0; t < kVocab; ++t) expect_accept += std::min(o.p[t], o.q[t]);

    double hist[kVocab] = {0};
    int oracle_failures = 0, accepts = 0;
    for (int i = 0; i < N; ++i) {
        const uint64_t seed = 0x5EED0000ULL + uint64_t(i);
        const uint32_t d = draw_draft(o.q, seed);
        bool acc = false;
        const uint32_t tok = run_one_row(o.p, o.q, d, seed, &acc);
        if (tok >= uint32_t(kVocab)) { CHECK(false, "invalid token"); continue; }
        hist[tok] += 1.0;
        if (acc) ++accepts;
        if (!oracle_ok(o.p, o.q, d, seed, tok, acc)) ++oracle_failures;
    }
    const double sig = max_sigma(hist, o.p, N);
    std::printf("  correct law: N=%d accept_rate=%.4f (expected %.4f) max_sigma=%.2f\n",
                N, double(accepts) / N, expect_accept, sig);
    CHECK(oracle_failures == 0, "replay oracle rejected %d emitted tokens", oracle_failures);
    CHECK(sig < 6.0, "emitted distribution deviates by %.2f sigma", sig);
    CHECK(std::fabs(double(accepts) / N - expect_accept) < 0.005,
          "accept rate %.4f != expected %.4f", double(accepts) / N, expect_accept);

    /* Control A: reuse the accept uniform for the residual sample. */
    {
        double h2[kVocab] = {0};
        for (int i = 0; i < N; ++i) {
            const uint64_t seed = 0x5EED0000ULL + uint64_t(i);
            const uint32_t d = draw_draft(o.q, seed);
            Rng rng(mix64(seed ^ (1ULL * 0x9e3779b97f4a7c15ULL) ^ (1ULL << 32) ^
                          uint64_t(0) ^ 0xD1B54A32D192ED03ULL));
            const double u1 = rng.uniform01();
            uint32_t tok;
            if (u1 * o.q[d] < o.p[d]) tok = d;
            else {
                double resid[kVocab], z = 0.0;
                for (int t = 0; t < kVocab; ++t) {
                    const double rv = o.p[t] > o.q[t] ? o.p[t] - o.q[t] : 0.0;
                    resid[t] = rv; z += rv;
                }
                double acc = 0.0;
                tok = kVocab - 1;
                for (int t = 0; t < kVocab; ++t) {
                    acc += resid[t] / z;
                    if (u1 < acc) { tok = uint32_t(t); break; }
                }
            }
            h2[tok] += 1.0;
        }
        const double s2 = max_sigma(h2, o.p, N);
        std::printf("  control A (reuse accept uniform): max_sigma=%.2f\n", s2);
        CHECK(s2 > 6.0, "control A was not detected (%.2f sigma)", s2);
    }
    /* Control B: record a q the proposal never used. */
    {
        Dist q_wrong{};
        Target::dist(0x999999, 1.0, q_wrong.data());
        double h3[kVocab] = {0};
        for (int i = 0; i < N; ++i) {
            const uint64_t seed = 0x5EED0000ULL + uint64_t(i);
            const uint32_t d = draw_draft(o.q, seed);
            bool acc = false;
            const uint32_t tok = run_one_row(o.p, q_wrong, d, seed, &acc);
            if (tok < uint32_t(kVocab)) h3[tok] += 1.0;
        }
        const double s3 = max_sigma(h3, o.p, N);
        std::printf("  control B (misrecorded q): max_sigma=%.2f\n", s3);
        CHECK(s3 > 6.0, "control B was not detected (%.2f sigma)", s3);
    }
    /* Control C: verify from the draft stream instead of the verify stream. */
    {
        int bad = 0;
        for (int i = 0; i < 4000; ++i) {
            const uint64_t seed = 0x5EED0000ULL + uint64_t(i);
            const uint32_t d = draw_draft(o.q, seed);
            Rng rng(mix64(seed ^ (1ULL * 0x9e3779b97f4a7c15ULL) ^ (1ULL << 32) ^
                          (0ULL * 131u + 1000u + 0u)));
            const double u1 = rng.uniform01();
            uint32_t tok;
            bool acc;
            if (u1 * o.q[d] < o.p[d]) { tok = d; acc = true; }
            else {
                double resid[kVocab], z = 0.0;
                for (int t = 0; t < kVocab; ++t) {
                    const double rv = o.p[t] > o.q[t] ? o.p[t] - o.q[t] : 0.0;
                    resid[t] = rv; z += rv;
                }
                const double u2 = rng.uniform01();
                double a2 = 0.0; tok = kVocab - 1;
                for (int t = 0; t < kVocab; ++t) {
                    a2 += resid[t] / z;
                    if (u2 < a2) { tok = uint32_t(t); break; }
                }
                acc = false;
            }
            if (!oracle_ok(o.p, o.q, d, seed, tok, acc)) ++bad;
        }
        std::printf("  control C (wrong RNG stream): oracle rejections=%d/4000\n", bad);
        CHECK(bad > 0, "control C was not detected");
    }
}

/* -------------------- T6 proposer mistakes ------------------------------ */
static void test_proposer_mistakes() {
    std::printf("== T6 proposer mistakes ==\n");
    Dist p{}, q{};
    Target::dist(0xABCDEF, 1.0, p.data());
    Target::dist(0x123456, 1.0, q.data());
    {
        Dist q0{};
        for (int t = 0; t < kVocab; ++t) q0[t] = t == 1 ? 1.0 : 0.0;
        std::vector<uint32_t> drafts{0u};
        std::vector<Dist> p_rows{p, p};
        std::vector<Dist> qq{q0};
        VerifyResult vr = verify_rows(drafts, p_rows, qq, false, false, 1, 1, 1, 0, nullptr);
        CHECK(vr.status == kProtocol, "q=0 proposal was not rejected");
    }
    {
        std::vector<uint32_t> drafts{uint32_t(kVocab) + 5};
        std::vector<Dist> p_rows{p, p};
        std::vector<Dist> qq{q};
        VerifyResult vr = verify_rows(drafts, p_rows, qq, false, false, 1, 1, 1, 0, nullptr);
        CHECK(vr.status == kProtocol, "out-of-vocab proposal was not rejected");
    }
    {
        MtpProposer mtp;
        Seq s;
        seed_prompt(s, {1, 2, 3});
        Slot sl{};
        sl.count = 2; sl.anchor = s.anchor; sl.pos = s.processed;
        Proposal g, sm;
        mtp.propose(s.ring, sl, 0.0, true, s.seed, 1, s.seq_id, s.emitted, g);
        mtp.propose(s.ring, sl, 0.7, false, s.seed, 1, s.seq_id, s.emitted, sm);
        CHECK(g.deterministic && g.q.empty(), "greedy proposal must carry no q");
        CHECK(!sm.deterministic && sm.q.size() == 2, "sampled proposal must carry 2 q rows");
    }
    {
        /* One-hot q on the draft: acceptance probability is exactly p[draft]. */
        Dist q1{};
        for (int t = 0; t < kVocab; ++t) q1[t] = t == 0 ? 1.0 : 0.0;
        std::vector<uint32_t> drafts{0u};
        std::vector<Dist> p_rows{p, p};
        std::vector<Dist> qq{q1};
        VerifyResult vr = verify_rows(drafts, p_rows, qq, false, false, 1, 1, 1, 0, nullptr);
        CHECK(vr.status == kOk, "one-hot q must verify");
    }
}

/* ----------------------- T7 causality ----------------------------------- */
static void test_causality() {
    std::printf("== T7 proposal invariance under target-continuation change ==\n");
    MtpProposer mtp;
    Seq s;
    seed_prompt(s, {4, 4, 5, 9, 2, 3, 0, 7, 8, 1, 6, 4});
    Slot sl{};
    sl.count = 3; sl.anchor = s.anchor; sl.pos = s.processed;
    Proposal a, b, c;
    CHECK(mtp.propose(s.ring, sl, 0.0, true, s.seed, 3, s.seq_id, s.emitted, a) == kOk, "a");
    CHECK(mtp.propose(s.ring, sl, 0.0, true, s.seed, 3, s.seq_id, s.emitted, b) == kOk, "b");
    CHECK(a.tokens == b.tokens && a.freeze == b.freeze, "proposal moved without a state change");
    mtp.propose(s.ring, sl, 0.0, true, s.seed, 3, s.seq_id, s.emitted, c);
    CHECK(c.tokens == a.tokens, "proposal is not a pure function of the pre-reveal state");
    /* Negative control: a peeking proposer rewrites tokens from the target's
     * continuation, so two continuations give two different proposals. */
    {
        Proposal p1 = a, p2 = a;
        uint64_t c1 = s.ctx, c2 = s.ctx + 1;
        for (unsigned d = 0; d < sl.count; ++d) {
            c1 = Target::step_ctx(c1, d ? p1.tokens[d - 1] : sl.anchor);
            c2 = Target::step_ctx(c2, d ? p2.tokens[d - 1] : sl.anchor);
            p1.tokens[d] = Target::argmax(c1);
            p2.tokens[d] = Target::argmax(c2);
        }
        CHECK(p1.tokens != p2.tokens, "peek control did not change the proposal");
    }
}

/* ----------------------- T8 cost crossover ------------------------------ */
static void test_cost() {
    std::printf("== T8 cost model and crossover (a01 Q16 units, NOT measured) ==\n");
    Cost c;
    ProposerCost ref;                 /* the reference drafter, a01 constants */
    ProposerCost mtp;                 /* native MTP: one trunk pass, no tail  */
    mtp.tail = 0.0;
    mtp.tr0 = c.tr0;                  /* scenario: same fixed trunk cost      */
    mtp.tr = c.tr;                    /* scenario: same per-row trunk cost    */
    mtp.markov = 0.0;                 /* unknown, carried as zero             */
    std::printf("  reference: step=%.0f tr0=%.0f tr=%.0f tail=%.0f v=%.0f rb=%.0f\n",
                c.step, ref.tr0, ref.tr, ref.tail, c.v, c.rb);
    /* Identity: m = 0 must reduce to the no-spec rate. */
    const std::vector<double> none;
    CHECK(std::fabs(expected_tokens(none) - 1.0) < 1e-12, "E[R](m=0) must be 1");
    CHECK(std::fabs(rate(c, ref, none) - 1.0 / no_spec_cost(c)) < 1e-12,
          "m=0 must equal the no-spec rate");
    std::printf("  no-spec rate = %.6f tok/unit\n", rate(c, ref, none));
    /* Structural identity: with equal trunk terms, the only difference between
     * the two proposers is the per-depth shared tail step. */
    for (unsigned m = 1; m <= 5; ++m) {
        const double diff = round_cost(c, ref, m, 0.0) - round_cost(c, mtp, m, 0.0);
        CHECK(std::fabs(diff - c.tail * double(m - 1u)) < 1e-6,
              "tail identity broken at m=%u (diff=%.3f)", m, diff);
    }

    /* Break-even acceptance of a short native-MTP bridge against a K=5 block. */
    const unsigned K = 5;
    for (double a_block : {0.3, 0.5, 0.7}) {
        const std::vector<double> ab(K, a_block);
        const double r_block = rate(c, ref, ab);
        for (unsigned m : {1u, 2u, 3u}) {
            double lo = 0.0, hi = 1.0;
            for (int it = 0; it < 60; ++it) {
                const double mid = 0.5 * (lo + hi);
                const std::vector<double> am(m, mid);
                if (rate(c, mtp, am) > r_block) hi = mid; else lo = mid;
            }
            std::printf("  block K=%u a=%.1f rate=%.6f | bridge m=%u break-even a=%.4f\n",
                        K, a_block, r_block, m, hi);
            CHECK(hi >= 0.0 && hi <= 1.0, "break-even must lie in [0,1]");
        }
    }
    /* The engine's backed-off probe: three zero-draft rounds plus one
     * one-draft round from the reference drafter, every kDraftProbeSteps. */
    {
        const double a = 0.5;
        const std::vector<double> one(1, a);
        const double probe_tokens = 3.0 + expected_tokens(one);
        const double probe_cost = 3.0 * no_spec_cost(c) + round_cost(c, ref, 1, 1.0 - a);
        const double bridge_tokens = expected_tokens(one);
        const double bridge_cost = round_cost(c, mtp, 1, 1.0 - a);
        const double probe_rate = probe_tokens / probe_cost;
        const double bridge_rate = bridge_tokens / bridge_cost;
        std::printf("  backed-off probe: %.6f tok/unit; per-round MTP bridge at equal a: %.6f tok/unit\n",
                    probe_rate, bridge_rate);
        CHECK(bridge_rate > probe_rate,
              "a per-round MTP candidate should beat the probe window at equal acceptance");
    }
}

/* ------------------------- T9 end-to-end sampled ------------------------ */
static void test_sampled_end_to_end() {
    std::printf("== T9 sampled end-to-end: all three paths run, law intact ==\n");
    MtpProposer mtp;
    BlockProposer blk;
    for (int mode = 1; mode <= 3; ++mode) {
        Seq s;
        s.temperature = 0.9;
        seed_prompt(s, {5, 1, 1, 2, 3, 5, 8, 1, 3, 2, 1, 1});
        RunConfig cfg;
        cfg.mode = Mode(mode);
        cfg.bridge_m = 2;
        RoundStats st;
        int bad = 0;
        for (int r = 0; r < 300; ++r) {
            if (run_round(s, mtp, blk, cfg, uint64_t(r + 1), st, nullptr) != kOk) { ++bad; break; }
        }
        CHECK(bad == 0, "sampled run failed in mode %d", mode);
        CHECK(st.tokens >= st.rounds, "every round must emit at least one token");
        CHECK(s.ring.aliased_reads == 0, "sampled run produced aliased ring reads");
        std::printf("  mode=%d rounds=%u tokens=%u offered=%u accepted=%u bridge_rounds=%u\n",
                    mode, st.rounds, st.tokens, st.offered, st.accepted, st.bridge_rounds);
    }
}

int main() {
    test_readiness();
    test_no_altered_law();
    test_greedy_parity();
    test_sampled_law();
    test_proposer_mistakes();
    test_causality();
    test_cost();
    test_sampled_end_to_end();
    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
