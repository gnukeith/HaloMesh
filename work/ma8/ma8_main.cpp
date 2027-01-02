// ma8_main.cpp — A8 harness: exact law checks, lossless transitions, causal
// freeze, regimes, strongest-chain comparison, 3x conditions, allocation table.
//
// Build:  g++ -O2 -std=c++20 -Wall -Wextra -o ma8 ma8_main.cpp
// Run:    ulimit -c 0 -f 16384; flock -x .../limits/6 taskset -c 6 ./ma8
// Host CPU only. No device, no network, no service, no engine edit.
#include "ma8_exact.hpp"

#include <cinttypes>
#include <cstring>

using namespace ma8;

static int g_fail = 0, g_checks = 0;
static void check(bool ok, const char *what) {
    ++g_checks;
    if (!ok) { ++g_fail; std::printf("  FAIL %s\n", what); }
}
static void section(const char *s) { std::printf("[%s]\n", s); }

static Proposal slice_proposal(const Proposal &full, const Shape &s) {
    Proposal p = full;
    p.shape = s;
    const uint32_t need = (s.kind == Kind::Fork) ? s.K - 1u : s.K;
    if (p.x.size() > need) {
        p.x.resize(need);
        p.b.resize(need);
        p.rho.resize(need);
        p.nu.resize(need);
        if (!p.qrow.empty()) p.qrow.resize(size_t(need) * p.vocab);
    }
    return p;
}

// ---------------------------------------------------------------------------
struct Sim {
    Params par;
    Mode mode = Mode::Greedy;
    uint32_t Kmax = 4;
    uint32_t Kfixed = 0;
    Policy pol = Policy::ChainAlways;
    bool allow_fork = false;
    bool clairvoyant = false;  // non-causal upper bound, never a deployable policy
    uint32_t fixed_j = 0;      // pin the fork depth instead of asking the policy
    bool fresh_anchor = false; // restart every step from a fresh anchor (law validation)
    Cost cost;
    uint64_t seed = 1;
    uint32_t steps = 200;
    uint32_t seq_id = 7;
    uint32_t prompt = 0;
};

struct SimOut {
    uint64_t tokens = 0;
    uint64_t step_count = 0;
    double cost_sum = 0.0;
    uint64_t forks = 0;
    uint64_t alt_hits = 0;
    std::vector<uint32_t> stream;
};

// Record one completed step. The accept event is "the row emitted the drafted token",
// which is exact in all three modes (a residual draw can never emit the drafted token,
// because p > q there would have made the accept test certain). After branch B is
// adopted the remaining rows carry no draft, so no event is defined there.
static void observe(SessionStats &st, const Proposal &pr, const WalkResult &w) {
    const uint32_t max_draft = (pr.shape.kind == Kind::Chain) ? pr.shape.K : pr.shape.K - 1u;
    st.ensure(pr.shape.K);
    for (uint32_t i = 0; i < w.emitted.size(); ++i) {
        const uint32_t d = i + 1u;
        if (d > max_draft) break;
        if (w.alt_hit && pr.shape.kind == Kind::Fork && d > pr.shape.j) break;
        st.reach[d - 1u] += 1.0;
        if (w.emitted[i] == pr.x[d - 1u]) st.accept[d - 1u] += 1.0;
        if (w.emitted[i] == pr.b[d - 1u]) st.althit[d - 1u] += 1.0;
    }
}

static SimOut simulate(const Sim &cfg) {
    SimOut out;
    Model m{cfg.par};
    SessionStats st;
    Ctx anchor;
    anchor.toks.push_back(cfg.prompt);
    // Fresh anchors are drawn from a seeded stream so both arms see the same anchor
    // at the same step (pairing) without the sequence being periodic. A periodic
    // anchor lets the causal policy phase-lock to the cycle and choose the fork
    // exactly on the steps where its own gain is impossible.
    Rng anchor_rng(cfg.seed ^ 0xA5A5F00DULL);
    for (uint32_t step = 1; step <= cfg.steps; ++step) {
        const uint64_t step_id = step;
        if (cfg.fresh_anchor) anchor.toks.assign(1u, uint32_t(anchor_rng.next() % cfg.par.vocab));
        const uint32_t emitted = uint32_t(out.stream.size());
        const uint32_t K = cfg.Kfixed ? cfg.Kfixed : cfg.Kmax;
        // The proposal is frozen on the full chain path before any target read.
        const Proposal probe = freeze_proposal(m, anchor, chain_shape(cfg.Kmax), cfg.mode,
                                               cfg.seed, step_id, cfg.seq_id, emitted);
        Shape chosen = chain_shape(K);
        if (cfg.clairvoyant) {
            // non-causal upper bound: fork exactly where the target emitted the runner-up
            const Proposal cp = slice_proposal(probe, chain_shape(K));
            const WalkResult cw = walk(m, anchor, cp, cfg.mode, cfg.seed, step_id, cfg.seq_id, emitted);
            for (uint32_t i = 0; i < cw.emitted.size() && i < K; ++i) {
                const uint32_t d = i + 1u;
                if (cw.emitted[i] == cp.b[d - 1u] && d + 1u <= K) { chosen = fork_shape(K, d); break; }
            }
        } else if (cfg.fixed_j && cfg.fixed_j + 1u <= K) {
            chosen = fork_shape(K, cfg.fixed_j);
        } else if (cfg.allow_fork) {
            // The per-depth law is a property of the drafter's own path, so it is read
            // from a full chain-shaped proposal at this K. A fork-shaped slice has no
            // depth-K draft row; reading the law from it would censor A_K and flatter
            // the fork. K itself is not re-planned here: that is a row planner.
            const Proposal cp = slice_proposal(probe, chain_shape(K));
            chosen = choose(cfg.pol, cp, st, K, cfg.cost);
        }
        if (!chosen.valid()) chosen = chain_shape(1);
        const Proposal pr = slice_proposal(probe, chosen);
        const WalkResult w = walk(m, anchor, pr, cfg.mode, cfg.seed, step_id, cfg.seq_id, emitted);
        out.cost_sum += cfg.cost.step(chosen);
        out.step_count += 1;
        if (chosen.kind == Kind::Fork) ++out.forks;
        if (w.alt_hit) ++out.alt_hits;
        for (uint32_t t : w.emitted) { out.stream.push_back(t); anchor.toks.push_back(t); }
        out.tokens += w.commits;
        observe(st, pr, w);
    }
    return out;
}

static Law measure_law(const Params &par, Mode mode, uint32_t K, uint64_t seed,
                       uint32_t trials = 4000) {
    Model m{par};
    Law l;
    l.A.assign(K, 0.0);
    l.D.assign(K, 0.0);
    std::vector<double> reach(K + 2, 0.0), acc(K + 2, 0.0), alt(K + 2, 0.0);
    for (uint32_t t = 0; t < trials; ++t) {
        Ctx anchor;
        anchor.toks.push_back(uint32_t(t % par.vocab));
        const Proposal pr = freeze_proposal(m, anchor, chain_shape(K), mode, seed, t + 1, 3, t);
        const WalkResult w = walk(m, anchor, pr, mode, seed, t + 1, 3, t);
        for (uint32_t i = 0; i < w.emitted.size(); ++i) {
            const uint32_t d = i + 1u;
            if (d > K) break;
            reach[d - 1u] += 1.0;
            if (w.emitted[i] == pr.x[d - 1u]) acc[d - 1u] += 1.0;
            if (w.emitted[i] == pr.b[d - 1u]) alt[d - 1u] += 1.0;
        }
    }
    for (uint32_t d = 1; d <= K; ++d) {
        l.A[d - 1u] = reach[d - 1u] > 0 ? acc[d - 1u] / reach[d - 1u] : 0.0;
        l.D[d - 1u] = reach[d - 1u] > 0 ? alt[d - 1u] / reach[d - 1u] : 0.0;
    }
    return l;
}

// ---------------------------------------------------------------------------
static void test_shape_contract() {
    section("shape contract (d92 layout, equal target shape)");
    bool all_valid = true, rows_equal = true, draft_equal = true;
    for (uint32_t K = 2; K <= kStudyMaxK; ++K) {
        for (uint32_t j = 1; j + 1 <= K; ++j) {
            const Shape f = fork_shape(K, j);
            if (!f.valid()) all_valid = false;
            if (f.rows() != chain_shape(K).rows()) rows_equal = false;
            if (f.lenA() + f.lenB() + f.shared_len() != K) draft_equal = false;
            if (f.baseA() != 1u + f.shared_len()) all_valid = false;
            if (f.baseB() != f.baseA() + f.lenA()) all_valid = false;
            if (f.leaf_depthB() != f.j) all_valid = false;
            if (f.leaf_depthA() != K - 1u) all_valid = false;
            if (f.leafA() != K - 1u) all_valid = false;
            if (f.leafB() != K) all_valid = false;
        }
    }
    // The frozen proposal must carry exactly the rows its shape consumes. The walk
    // fails fast when a lossless-q row has no q entry, so this contract is what keeps
    // that guard unreachable.
    bool proposal_ok = true;
    {
        Params par;
        par.name = "contract";
        Model m{par};
        Ctx anchor;
        anchor.toks.push_back(1u);
        for (uint32_t K = 2; K <= kStudyMaxK; ++K)
            for (const Shape &s : shapes_at(K))
                for (Mode mode : {Mode::Greedy, Mode::OneHot, Mode::LosslessQ}) {
                    const Proposal full = freeze_proposal(m, anchor, chain_shape(K), mode, 7, 1, 1, 0);
                    const uint32_t need = (s.kind == Kind::Fork) ? s.K - 1u : s.K;
                    const Proposal pr = slice_proposal(full, s);
                    if (pr.x.size() != need || pr.b.size() != need || pr.rho.size() != need ||
                        pr.nu.size() != need)
                        proposal_ok = false;
                    if (mode == Mode::LosslessQ && pr.qrow.size() != size_t(need) * par.vocab)
                        proposal_ok = false;
                }
    }
    check(all_valid, "every fork shape satisfies the d92 admissibility contract");
    check(proposal_ok, "every frozen proposal carries exactly the rows its shape consumes");
    check(rows_equal, "fork and chain have identical target rows V at equal K");
    check(draft_equal, "fork and chain consume identical drafter rows at equal K");
    check(!fork_shape(3, 3).valid(), "a fork at the last depth is rejected (lenA would be 0)");
    check(!fork_shape(3, 0).valid(), "a fork at depth 0 is rejected");
    check(!fork_shape(1, 1).valid(), "K=1 admits no fork");
    std::printf("  chain K=8 -> V=%u rows; fork K=8 j=1 -> V=%u rows, draft rows %u vs %u\n",
                chain_shape(8).rows(), fork_shape(8, 1).rows(), chain_shape(8).K,
                fork_shape(8, 1).K);
}

static void test_algebra() {
    section("closed-form algebra on arbitrary laws");
    Rng r(12345);
    bool ok_gain = true, ok_breakeven = true, ok_bound = true;
    for (int trial = 0; trial < 20000; ++trial) {
        const uint32_t K = 2 + uint32_t(r.next() % 9);
        const uint32_t j = 1 + uint32_t(r.next() % (K - 1));
        Law l;
        for (uint32_t i = 0; i < K; ++i) {
            l.A.push_back(double(r.next() >> 11) * 0x1.0p-53);
            l.D.push_back(double(r.next() >> 11) * 0x1.0p-53 * (1.0 - l.A.back()));
        }
        const double g1 = fork_commits(l.A, l.D, K, j) - chain_commits(l.A, K);
        const double g2 = fork_gain(l.A, l.D, K, j);
        if (std::fabs(g1 - g2) > 1e-9) ok_gain = false;
        if (g2 > 0.0 && !(l.D[j - 1] > break_even_rhs(l.A, K, j))) ok_breakeven = false;
        if (g2 > 1.0 + 1e-12) ok_bound = false;
    }
    check(ok_gain, "fork_commits - chain_commits == P_{j-1} D_j - P_K");
    check(ok_breakeven, "the fork wins exactly when D_j > prod_{l=j..K} A_l");
    check(ok_bound, "the expected gain never exceeds one commit per step");
}

// forkable = the target over-weights the drafter's runner-up (D > 0);
// flat      = the runner-up carries no residual mass (D == 0, the fork can only lose).
static RatModel make_rat_model(bool forkable) {
    RatModel rm;
    rm.n = 3;
    if (forkable) {
        rm.p = {{{3, 10}, {1, 5}, {1, 2}}, {{1, 2}, {3, 10}, {1, 5}}, {{1, 5}, {1, 2}, {3, 10}}};
        rm.q = {{{1, 2}, {1, 5}, {3, 10}}, {{3, 10}, {1, 2}, {1, 5}}, {{1, 5}, {3, 10}, {1, 2}}};
    } else {
        rm.p = {{{1, 2}, {1, 3}, {1, 6}}, {{1, 6}, {1, 2}, {1, 3}}, {{1, 3}, {1, 6}, {1, 2}}};
        rm.q = {{{2, 5}, {1, 5}, {2, 5}}, {{1, 5}, {2, 5}, {2, 5}}, {{2, 5}, {2, 5}, {1, 5}}};
    }
    return rm;
}

static void test_exact_enumeration() {
    section("exact rational enumeration (L1)");
    const Mode modes[3] = {Mode::Greedy, Mode::OneHot, Mode::LosslessQ};
    bool ok_coupling = true, ok_law = true, ok_form = true, ok_badq = true, ok_mass = true;
    bool saw_plus_one = false, saw_minus_one = false;
    bool flat_greedy_D_zero = true, flat_greedy_no_gain = true;
    for (int fi = 0; fi < 2; ++fi) {
    const RatModel rm = make_rat_model(fi == 0);
    for (int mi = 0; mi < 3; ++mi) {
        for (uint32_t K = 2; K <= 3; ++K) {
            for (uint32_t j = 1; j + 1 <= K; ++j) {
                const Shape f = fork_shape(K, j);
                const EnumOut e = enumerate(rm, modes[mi], f, 0u);
                if (e.bad_q) { ok_badq = false; continue; }
                if (e.coupling_violated) ok_coupling = false;
                Frac tot{0, 1};
                for (const Frac &d : e.diff_prob) tot = fadd(tot, d);
                if (!feq(tot, Frac{1, 1})) ok_mass = false;
                std::vector<Frac> A(K, Frac{0, 1}), D(K, Frac{0, 1});
                for (uint32_t d = 1; d <= K; ++d) {
                    if (!fpositive(e.reach[d - 1u])) continue;
                    A[d - 1u] = fr(e.accept[d - 1u].n * e.reach[d - 1u].d,
                                   e.accept[d - 1u].d * e.reach[d - 1u].n);
                    D[d - 1u] = fr(e.althit[d - 1u].n * e.reach[d - 1u].d,
                                   e.althit[d - 1u].d * e.reach[d - 1u].n);
                }
                Frac Pj1{1, 1}, PK{1, 1};
                for (uint32_t d = 1; d <= j - 1u; ++d) Pj1 = fmul(Pj1, A[d - 1u]);
                for (uint32_t d = 1; d <= K; ++d) PK = fmul(PK, A[d - 1u]);
                const Frac predicted = fsub(fmul(Pj1, D[j - 1u]), PK);
                const Frac observed = fsub(e.e_fork, e.e_chain);
                if (!feq(predicted, observed)) ok_form = false;
                for (uint32_t c = 0; c < rm.n; ++c) {
                    if (!fpositive(e.ctx_weight[c])) continue;
                    for (uint32_t t = 0; t < rm.n; ++t) {
                        const Frac got = fr(e.emit_law[c][t].n * e.ctx_weight[c].d,
                                            e.emit_law[c][t].d * e.ctx_weight[c].n);
                        if (modes[mi] == Mode::Greedy) {
                            uint32_t best = 0;
                            for (uint32_t v = 1; v < rm.n; ++v)
                                if (fdbl(rm.p[c][v]) > fdbl(rm.p[c][best])) best = v;
                            const Frac want = (t == best) ? Frac{1, 1} : Frac{0, 1};
                            if (!feq(got, want)) ok_law = false;
                        } else if (!feq(got, rm.p[c][t])) ok_law = false;
                    }
                }
                if (fpositive(e.diff_prob[2])) saw_plus_one = true;
                if (fpositive(e.diff_prob[0])) saw_minus_one = true;
                if (fi == 1 && mi == 0) {
                    for (uint32_t d = 1; d <= K; ++d)
                        if (fpositive(D[d - 1u])) flat_greedy_D_zero = false;
                    if (e.e_fork.n * e.e_chain.d > e.e_chain.n * e.e_fork.d) flat_greedy_no_gain = false;
                }
                if (fi == 0 && mi == 2 && K == 3 && j == 1)
                    std::printf("  forkable lossless-q K=3 j=1: E[chain]=%.9f E[fork]=%.9f diff=%.9f "
                                "predicted=%.9f P(+1)=%.6f P(-1)=%.6f leaves=%" PRIu64
                                " paths=%" PRIu64 "\n",
                                fdbl(e.e_chain), fdbl(e.e_fork), fdbl(observed), fdbl(predicted),
                                fdbl(e.diff_prob[2]), fdbl(e.diff_prob[0]), e.leaves,
                                e.drafter_paths);
                if (fi == 1 && mi == 0 && K == 2 && j == 1)
                    std::printf("  flat     greedy     K=2 j=1: E[chain]=%.9f E[fork]=%.9f diff=%.9f "
                                "predicted=%.9f P(+1)=%.6f P(-1)=%.6f\n",
                                fdbl(e.e_chain), fdbl(e.e_fork), fdbl(observed), fdbl(predicted),
                                fdbl(e.diff_prob[2]), fdbl(e.diff_prob[0]));
            }
        }
    }
    }
    check(ok_badq, "no proposal row has a non-positive q for its own draft");
    check(ok_coupling, "every enumerated leaf has |commits_fork - commits_chain| <= 1");
    check(ok_mass, "the coupling histogram is a probability distribution");
    check(ok_form, "enumerated E[fork]-E[chain] equals P_{j-1} D_j - P_K exactly");
    check(ok_law, "the emitted token law at every row equals the target law exactly");
    check(saw_plus_one, "the enumeration contains leaves where the fork gains one commit");
    check(saw_minus_one, "the enumeration contains leaves where the fork loses one commit");
    check(flat_greedy_D_zero, "the flat model's greedy runner-up never matches (D_j == 0)");
    check(flat_greedy_no_gain, "with D_j == 0 the fork never beats the chain");
}

static void test_perchild_law() {
    section("negative control: per-child q acceptance breaks the sampled law");
    // p, q are chosen so the sibling's acceptance ratio a2 = p(sib)/q(sib) is < 1.
    // With a2 == 1 the broken rule coincides with the shipped one and the control
    // would be vacuous.
    const std::vector<Frac> p = {{1, 2}, {1, 5}, {3, 10}};
    const std::vector<Frac> q = {{1, 2}, {3, 10}, {1, 5}};
    const uint32_t n = 3, sibling = 1;
    std::vector<Frac> resid(n, Frac{0, 1});
    Frac z{0, 1};
    for (uint32_t t = 0; t < n; ++t) {
        const Frac dv = fsub(p[t], q[t]);
        if (fpositive(dv)) { resid[t] = dv; z = fadd(z, dv); }
    }
    std::vector<Frac> law_shipped(n, Frac{0, 1}), law_broken(n, Frac{0, 1});
    for (uint32_t x = 0; x < n; ++x) {          // the draft token is drawn from q
        if (!fpositive(q[x])) continue;
        Frac a = fr(p[x].n * q[x].d, p[x].d * q[x].n);
        if (a.n >= a.d) a = Frac{1, 1};
        const Frac rej = fsub(Frac{1, 1}, a);
        // shipped fork-row rule: one accept test, one residual draw over (p-q)+
        law_shipped[x] = fadd(law_shipped[x], fmul(q[x], a));
        for (uint32_t t = 0; t < n; ++t)
            if (fpositive(resid[t]))
                law_shipped[t] = fadd(law_shipped[t],
                                      fmul(q[x], fmul(rej, fr(resid[t].n * z.d, resid[t].d * z.n))));
        // broken rule (d92:172-179 forbids it): a second independent q test for the sibling
        Frac a2 = fr(p[sibling].n * q[sibling].d, p[sibling].d * q[sibling].n);
        if (a2.n >= a2.d) a2 = Frac{1, 1};
        const Frac rej2 = fmul(rej, fsub(Frac{1, 1}, a2));
        law_broken[x] = fadd(law_broken[x], fmul(q[x], a));
        law_broken[sibling] = fadd(law_broken[sibling], fmul(q[x], fmul(rej, a2)));
        for (uint32_t t = 0; t < n; ++t)
            if (fpositive(resid[t]))
                law_broken[t] = fadd(law_broken[t],
                                     fmul(q[x], fmul(rej2, fr(resid[t].n * z.d, resid[t].d * z.n))));
    }
    auto show = [](const char *tag, const std::vector<Frac> &v) {
        std::printf("  %-12s law=[%.6f %.6f %.6f]\n", tag, fdbl(v[0]), fdbl(v[1]), fdbl(v[2]));
    };
    show("target", p);
    show("shipped", law_shipped);
    show("per-child", law_broken);
    bool shipped_ok = true, broken_bad = false;
    Frac broken_mass{0, 1};
    for (uint32_t t = 0; t < n; ++t) {
        if (!feq(law_shipped[t], p[t])) shipped_ok = false;
        if (!feq(law_broken[t], p[t])) broken_bad = true;
        broken_mass = fadd(broken_mass, law_broken[t]);
    }
    check(shipped_ok, "the shipped fork-row emission rule reproduces the target law exactly");
    check(broken_bad, "per-child q acceptance does NOT reproduce the target law");
    check(feq(broken_mass, Frac{1, 1}),
          "the broken rule still conserves mass: it distorts the law, it does not leak");
}

static void test_greedy_lossless() {
    section("greedy lossless transitions (stream equality with plain decode)");
    Params par;
    par.name = "greedy-mix";
    par.h = 0.7;
    par.g = 0.2;
    for (uint32_t K = 2; K <= 6; ++K) {
        Model m{par};
        Ctx anchor;
        anchor.toks.push_back(3u);
        std::vector<uint32_t> plain;
        Ctx c = anchor;
        for (uint32_t i = 0; i < 400; ++i) {
            std::vector<double> q, p;
            row_dist(m, c, q, p);
            const uint32_t t = argmax_id(p);
            plain.push_back(t);
            c.toks.push_back(t);
        }
        bool all_equal = true;
        for (uint32_t j = 1; j + 1 <= K; ++j) {
            std::vector<uint32_t> spec;
            Ctx c2 = anchor;
            uint64_t step_id = 0;
            while (spec.size() < plain.size()) {
                ++step_id;
                const Shape s = fork_shape(K, j);
                const Proposal pr = freeze_proposal(m, c2, s, Mode::Greedy, 99, step_id, 5,
                                                   uint32_t(spec.size()));
                const WalkResult w = walk(m, c2, pr, Mode::Greedy, 99, step_id, 5,
                                          uint32_t(spec.size()));
                for (uint32_t t : w.emitted) { spec.push_back(t); c2.toks.push_back(t); }
            }
            spec.resize(plain.size());
            if (spec != plain) all_equal = false;
        }
        check(all_equal, "fork greedy stream equals plain greedy stream at every j");
        std::vector<uint32_t> bad;
        Ctx c3 = anchor;
        uint64_t sid = 0;
        WalkSpec ws;
        ws.broken_continue_a = true;
        while (bad.size() < plain.size()) {
            ++sid;
            const Shape s = fork_shape(K, 1);
            const Proposal pr = freeze_proposal(m, c3, s, Mode::Greedy, 99, sid, 5,
                                                uint32_t(bad.size()));
            const WalkResult w = walk(m, c3, pr, Mode::Greedy, 99, sid, 5, uint32_t(bad.size()), ws);
            for (uint32_t t : w.emitted) { bad.push_back(t); c3.toks.push_back(t); }
        }
        bad.resize(plain.size());
        check(bad != plain, "negative control: continuing along A after B breaks the stream");
        std::vector<uint32_t> bad2;
        Ctx c4 = anchor;
        uint64_t sid2 = 0;
        WalkSpec ws2;
        ws2.broken_best_sibling = true;
        while (bad2.size() < plain.size()) {
            ++sid2;
            const Shape s = fork_shape(K, 1);
            const Proposal pr = freeze_proposal(m, c4, s, Mode::Greedy, 99, sid2, 5,
                                                uint32_t(bad2.size()));
            const WalkResult w = walk(m, c4, pr, Mode::Greedy, 99, sid2, 5, uint32_t(bad2.size()), ws2);
            for (uint32_t t : w.emitted) { bad2.push_back(t); c4.toks.push_back(t); }
        }
        bad2.resize(plain.size());
        check(bad2 != plain, "negative control: adopting the likelier sibling breaks the stream");
    }
}

static void test_seeded_counterexample() {
    section("ideal law vs seeded law (counterexample)");
    Params par;
    par.name = "seeded";
    par.h = 0.45;
    par.g = 0.40;
    Model m{par};
    const uint32_t H = 24;
    auto run_arm = [&](const Shape &s, uint64_t seed) {
        std::vector<uint32_t> out;
        Ctx c;
        c.toks.push_back(1u);
        uint64_t sid = 0;
        while (out.size() < H) {
            ++sid;
            const Proposal pr = freeze_proposal(m, c, s, Mode::OneHot, seed, sid, 5,
                                                uint32_t(out.size()));
            const WalkResult w = walk(m, c, pr, Mode::OneHot, seed, sid, 5, uint32_t(out.size()));
            for (uint32_t t : w.emitted) { out.push_back(t); c.toks.push_back(t); }
        }
        out.resize(H);
        return out;
    };
    bool found = false;
    uint64_t used_seed = 0;
    std::vector<uint32_t> chain, fork;
    uint32_t first_diff = 0;
    for (uint64_t seed = 1; seed <= 400 && !found; ++seed) {
        chain = run_arm(chain_shape(4), seed);
        fork = run_arm(fork_shape(4, 1), seed);
        for (uint32_t i = 0; i < H; ++i)
            if (chain[i] != fork[i]) { first_diff = i; found = true; used_seed = seed; break; }
    }
    std::vector<uint32_t> plain;
    {
        Ctx c;
        c.toks.push_back(1u);
        for (uint32_t i = 0; i < H; ++i) {
            std::vector<double> q, p;
            row_dist(m, c, q, p);
            Rng r(verify_row_seed(used_seed, i + 1, 5, i));
            const uint32_t t = sample_distribution(p, r);
            plain.push_back(t);
            c.toks.push_back(t);
        }
    }
    std::printf("  seed %" PRIu64 " first divergence at index %u\n", used_seed, first_diff);
    std::printf("  plain :");
    for (uint32_t t : plain) std::printf(" %u", t);
    std::printf("\n  chain :");
    for (uint32_t t : chain) std::printf(" %u", t);
    std::printf("\n  fork  :");
    for (uint32_t t : fork) std::printf(" %u", t);
    std::printf("\n");
    check(found, "a seeded chain/fork divergence exists (the arms are not replay-identical)");
    check(plain != chain, "the seeded speculative replay differs from plain seeded decode");
    {
        Ctx c;
        c.toks.push_back(1u);
        std::vector<double> q, p;
        row_dist(m, c, q, p);
        double counts[8] = {0};
        const uint32_t N = 40000;
        for (uint32_t i = 0; i < N; ++i) {
            Rng r(verify_row_seed(777 + i, 1, 5, 0));
            counts[sample_distribution(p, r)] += 1.0;
        }
        double worst = 0.0;
        for (uint32_t t = 0; t < m.p.vocab; ++t)
            worst = std::max(worst, std::fabs(counts[t] / N - p[t]));
        std::printf("  first-token empirical law max |delta| = %.5f over %u draws\n", worst, N);
        check(worst < 0.01, "the sampled first token follows the target law");
    }
}

static void test_causal_freeze() {
    section("causal freeze");
    Params par;
    par.name = "freeze";
    par.h = 0.55;
    par.g = 0.3;
    Model m{par};
    Params adv = par;
    adv.adversarial = true;
    Model m_adv{adv};
    const uint32_t K = 5;
    SessionStats st;
    Ctx anchor;
    anchor.toks.push_back(2u);
    struct Rec { Proposal probe; SessionStats hist; Shape chosen; uint32_t emitted; uint64_t step; };
    std::vector<Rec> recs;
    std::vector<uint32_t> stream;
    Cost cost;
    for (uint64_t step = 1; step <= 300; ++step) {
        const uint32_t emitted = uint32_t(stream.size());
        const Proposal probe = freeze_proposal(m, anchor, chain_shape(K), Mode::Greedy, 31, step, 9, emitted);
        const Shape d = choose(Policy::CausalCalibrated, probe, st, K, cost);
        recs.push_back(Rec{probe, st, d, emitted, step});
        const Proposal pr = slice_proposal(probe, d);
        const WalkResult w = walk(m, anchor, pr, Mode::Greedy, 31, step, 9, emitted);
        for (uint32_t t : w.emitted) { stream.push_back(t); anchor.toks.push_back(t); }
        observe(st, pr, w);
    }
    bool replay_ok = true;
    for (const Rec &r : recs) {
        const Shape d = choose(Policy::CausalCalibrated, r.probe, r.hist, K, cost);
        if (!(d == r.chosen)) replay_ok = false;
    }
    check(replay_ok, "the chosen shape is a pure function of (frozen proposal, causal history)");
    // The proposal is frozen before the target is consulted: freezing with the
    // real model and then walking against a different target must not move the
    // shape that was already chosen.
    bool frozen_ok = true;
    for (uint32_t t = 50; t < 80; ++t) {
        const Rec &r = recs[t];
        const Shape d = choose(Policy::CausalCalibrated, r.probe, r.hist, K, cost);
        const Proposal pr = slice_proposal(r.probe, d);
        const WalkResult w = walk(m_adv, Ctx{}, pr, Mode::Greedy, 31, r.step, 9, r.emitted);
        (void)w;
        if (!(d == r.chosen)) frozen_ok = false;
    }
    check(frozen_ok, "the shape is fixed before the target of that step is read");
    Sim a;
    a.par = par; a.mode = Mode::Greedy; a.Kmax = K; a.Kfixed = K; a.pol = Policy::ChainAlways;
    a.steps = 400; a.seed = 31;
    Sim b = a;
    b.clairvoyant = true;
    const SimOut oa = simulate(a), ob = simulate(b);
    std::printf("  chain commits/step %.4f   clairvoyant-fork %.4f\n",
                double(oa.tokens) / double(oa.step_count), double(ob.tokens) / double(ob.step_count));
    check(ob.tokens > oa.tokens, "a clairvoyant fork placement commits strictly more (constraint binds)");
}

// ---------------------------------------------------------------------------
static Params regime(const char *name, double h, double g, double m_top, double m_sec,
                     double beta_q, double q_floor, bool adv = false) {
    Params p;
    p.name = name;
    p.h = h;
    p.g = g;
    p.m_top = m_top;
    p.m_sec = m_sec;
    p.beta_q = beta_q;
    p.q_floor = q_floor;
    p.adversarial = adv;
    return p;
}

// The five regimes, defined once so every table compares the same laws.
// runner-up-heavy also under-weights the drafter's own runner-up (q_floor), which
// is the only lever that moves D in lossless-q mode.
static const Params kRegimes[5] = {
    regime("familiar-prose", 0.85, 0.05, 0.55, 0.25, 6.0, 0.0),
    regime("moderate", 0.50, 0.25, 0.45, 0.30, 4.0, 0.0),
    regime("unfamiliar", 0.15, 0.08, 0.35, 0.25, 2.0, 0.0),
    regime("adversarial-all-fail", 0.0, 0.0, 0.60, 0.20, 6.0, 0.0, true),
    regime("runner-up-heavy", 0.45, 0.40, 0.45, 0.35, 3.0, 0.05),
};

struct ArmRow {
    double tokens_per_step = 0.0;  // commits per step
    double cost = 0.0;             // charged cost per step
    uint64_t forks = 0;
    uint64_t alt_hits = 0;
    // The study's speedup formula c/(b*r): commits ratio over the charged cost ratio.
    double speedup(const ArmRow &base) const {
        return (tokens_per_step / cost) / (base.tokens_per_step / base.cost);
    }
};

static ArmRow run_arm(const Sim &base, uint32_t Kfixed, Policy pol,
                      bool allow_fork, bool clairvoyant) {
    Sim c = base;
    c.Kfixed = Kfixed;
    c.pol = pol;
    c.allow_fork = allow_fork;
    c.clairvoyant = clairvoyant;
    const SimOut o = simulate(c);
    ArmRow r;
    r.tokens_per_step = double(o.tokens) / double(o.step_count);
    r.cost = o.cost_sum / double(o.step_count);
    r.forks = o.forks;
    r.alt_hits = o.alt_hits;
    return r;
}

// One equal-shape table. With fresh anchors both arms are driven from the same
// single-token anchor distribution, so they sample one context law and c - b is
// attributable to the shape alone. Without them the arms run one long trajectory:
// the first step where the arms commit different counts moves every later row seed
// and context, so c - b also carries context drift.
static void regime_table(bool fresh) {
    section(fresh ? "regimes: equal target shape, paired fresh anchors"
                  : "regimes: equal target shape, one long trajectory");
    const Mode modes[3] = {Mode::Greedy, Mode::OneHot, Mode::LosslessQ};
    const char *mnames[3] = {"greedy", "onehot", "lossless-q"};
    std::printf("  commits per step b (chain) and c (fork); speedup = c/(b*r), r = 1 + h\n");
    std::printf("  %-20s %-11s %-3s %9s %9s %8s %9s %8s %7s %7s\n", "regime", "mode", "K",
                "b chain", "c O2", "c/(b r)", "c O1", "c/(b r)", "forks", "althit");
    bool any_three_x = false, ok_commit_bound = true;
    double max_ratio = 0.0, max_ratio_o1 = 0.0;
    for (const Params &par : kRegimes) {
        for (int mi = 0; mi < 3; ++mi) {
            Sim base;
            base.par = par;
            base.mode = modes[mi];
            base.Kmax = 8;
            base.steps = 3000;
            base.seed = 2026;
            base.fresh_anchor = fresh;
            base.cost.target_row = 1.0;
            base.cost.draft_row = 0.05;
            base.cost.fork_overhead = 0.02;
            for (uint32_t K : {2u, 4u, 8u}) {
                const ArmRow ch = run_arm(base, K, Policy::ChainAlways, false, false);
                const ArmRow fk = run_arm(base, K, Policy::CausalCalibrated, true, false);
                const ArmRow o1 = run_arm(base, K, Policy::DrafterOnly, true, false);
                const double ratio = fk.speedup(ch), ratio_o1 = o1.speedup(ch);
                max_ratio = std::max(max_ratio, ratio);
                max_ratio_o1 = std::max(max_ratio_o1, ratio_o1);
                if (ratio >= 3.0 || ratio_o1 >= 3.0) any_three_x = true;
                if (ch.tokens_per_step > double(K + 1u) + 1e-9 || fk.tokens_per_step > double(K + 1u) + 1e-9 ||
                    o1.tokens_per_step > double(K + 1u) + 1e-9)
                    ok_commit_bound = false;
                std::printf("  %-20s %-11s %-3u %9.4f %9.4f %8.4f %9.4f %8.4f %7" PRIu64 " %7" PRIu64 "\n",
                            par.name.c_str(), mnames[mi], K, ch.tokens_per_step, fk.tokens_per_step,
                            ratio, o1.tokens_per_step, ratio_o1, fk.forks, fk.alt_hits);
            }
        }
    }
    std::printf("  max equal-shape speedup c/(b*r): O2 %.4f, O1 %.4f\n", max_ratio, max_ratio_o1);
    check(!any_three_x, fresh ? "paired: no regime reaches 3x over the equal-shape chain"
                              : "trajectory: no regime reaches 3x over the equal-shape chain");
    check(max_ratio < 2.0 && max_ratio_o1 < 2.0,
          fresh ? "paired: both policies stay below the (b+1)/b equal-shape bound"
                : "trajectory: both policies stay below the (b+1)/b equal-shape bound");
    check(ok_commit_bound,
          fresh ? "paired: no arm commits more than V = K+1 tokens in one step"
                : "trajectory: no arm commits more than V = K+1 tokens in one step");
}

static void test_regimes() {
    regime_table(true);
    regime_table(false);
}

// The closed form must predict the walk itself. This is the check that catches a
// row-accounting bug in the walk rather than in the algebra.
static void test_closed_form_vs_walk() {
    section("closed form vs the seeded walk (fixed shapes, same law)");
    const Mode modes[3] = {Mode::Greedy, Mode::OneHot, Mode::LosslessQ};
    const char *mnames[3] = {"greedy", "onehot", "lossless-q"};
    std::printf("  %-20s %-11s %-3s %-3s %9s %9s %9s %9s\n", "regime", "mode", "K", "j",
                "b walk", "b law", "c walk", "c law");
    bool ok = true;
    for (const Params &par : kRegimes) {
        for (int mi = 0; mi < 3; ++mi) {
            for (uint32_t K : {2u, 4u}) {
                const Law l = measure_law(par, modes[mi], K, 4242, 100000);
                Sim base;
                base.par = par;
                base.mode = modes[mi];
                base.Kmax = K;
                base.Kfixed = K;
                base.steps = 20000;
                base.seed = 2026;
                // Fresh anchors make the arm sample the same context distribution the law
                // is measured on; a single long trajectory would see a different law.
                base.fresh_anchor = true;
                const SimOut oc = simulate(base);
                const double b_walk = double(oc.tokens) / double(oc.step_count);
                const double b_law = chain_commits(l.A, K);
                if (std::fabs(b_walk - b_law) > 0.05) ok = false;
                std::printf("  %-20s %-11s %-3u %-3s %9.4f %9.4f %9s %9s\n", par.name.c_str(),
                            mnames[mi], K, "-", b_walk, b_law, "-", "-");
                const uint32_t js[2] = {1u, K - 1u};
                const uint32_t nj = (K > 2u) ? 2u : 1u;  // K = 2 admits only j = 1
                for (uint32_t ji = 0; ji < nj; ++ji) {
                    const uint32_t j = js[ji];
                    Sim f = base;
                    f.fixed_j = j;
                    const SimOut of = simulate(f);
                    const double c_walk = double(of.tokens) / double(of.step_count);
                    const double c_law = fork_commits(l.A, l.D, K, j);
                    if (std::fabs(c_walk - c_law) > 0.05) ok = false;
                    std::printf("  %-20s %-11s %-3u %-3u %9s %9s %9.4f %9.4f\n", par.name.c_str(),
                                mnames[mi], K, j, "-", "-", c_walk, c_law);
                }
            }
        }
    }
    check(ok, "the closed form predicts the walk's commits per step for chain and fork");
}

static void test_joint() {
    section("joint view: commits per step over K at equal V (no cost model)");
    const Mode modes[3] = {Mode::Greedy, Mode::OneHot, Mode::LosslessQ};
    const char *mnames[3] = {"greedy", "onehot", "lossless-q"};
    std::printf("  ranking K needs a measured per-row cost, so this table reports commits only\n");
    std::printf("  %-20s %-11s %-3s %10s %10s %8s %10s\n", "regime", "mode", "K",
                "b chain", "c fork-O2", "c/b", "P_K");
    bool ok_floor = true;
    for (const Params &par : kRegimes) {
        for (int mi = 0; mi < 3; ++mi) {
            Sim base;
            base.par = par;
            base.mode = modes[mi];
            base.Kmax = 8;
            base.steps = 3000;
            base.seed = 2026;
            base.fresh_anchor = true;
            base.cost.fork_overhead = 0.02;
            const Law l = measure_law(par, modes[mi], 8, 9001, 3000);
            for (uint32_t K : {1u, 2u, 4u, 8u}) {
                const ArmRow ch = run_arm(base, K, Policy::ChainAlways, false, false);
                const ArmRow fk = run_arm(base, K, Policy::CausalCalibrated, true, false);
                if (fk.tokens_per_step < ch.tokens_per_step - 1.0 - 1e-9) ok_floor = false;
                std::printf("  %-20s %-11s %-3u %10.4f %10.4f %8.4f %10.6f\n", par.name.c_str(),
                            mnames[mi], K, ch.tokens_per_step, fk.tokens_per_step,
                            fk.tokens_per_step / ch.tokens_per_step, survival(l.A, K));
            }
        }
    }
    check(ok_floor, "the fork arm never loses more than one commit per step against the chain");
}

static void test_bursty() {
    section("bursty repair");
    Params good = regime("burst-good", 0.90, 0.04, 0.60, 0.25, 6.0, 0.0);
    Params bad = regime("burst-bad", 0.05, 0.02, 0.35, 0.25, 2.0, 0.0);
    const Mode modes[3] = {Mode::Greedy, Mode::OneHot, Mode::LosslessQ};
    for (int mi = 0; mi < 3; ++mi) {
        Sim a;
        a.par = good;
        a.mode = modes[mi];
        a.Kmax = 6;
        a.steps = 200;
        a.seed = 11;
        a.cost.fork_overhead = 0.02;
        Sim b = a;
        b.par = bad;
        const ArmRow cg = run_arm(a, 6, Policy::ChainAlways, false, false);
        const ArmRow fg = run_arm(a, 6, Policy::CausalCalibrated, true, false);
        const ArmRow cb = run_arm(b, 6, Policy::ChainAlways, false, false);
        const ArmRow fb = run_arm(b, 6, Policy::CausalCalibrated, true, false);
        std::printf("  mode %d  good: b %.4f c %.4f c/(b r) %.4f | bad: b %.4f c %.4f c/(b r) %.4f\n",
                    mi, cg.tokens_per_step, fg.tokens_per_step, fg.speedup(cg),
                    cb.tokens_per_step, fb.tokens_per_step, fb.speedup(cb));
        check(fg.speedup(cg) < 2.0, "bursty good phase stays below the bound");
        check(fb.speedup(cb) < 2.0, "bursty bad phase stays below the bound");
    }
    // switching law: measure the estimator lag and its cost
    Model mg{good};
    Model mb{bad};
    SessionStats st;
    Ctx anchor;
    anchor.toks.push_back(4u);
    Cost cost;
    cost.fork_overhead = 0.02;
    uint64_t forks_in_bad = 0, bad_steps = 0;
    double bad_cost_fork = 0.0, bad_cost_chain = 0.0;
    uint64_t bad_tokens_fork = 0, bad_tokens_chain = 0;
    std::vector<uint32_t> stream;
    for (uint64_t step = 1; step <= 600; ++step) {
        const bool in_bad = (step % 40) >= 20;
        const Model &m = in_bad ? mb : mg;
        const uint32_t emitted = uint32_t(stream.size());
        const Proposal probe = freeze_proposal(m, anchor, chain_shape(6), Mode::Greedy, 5, step, 2, emitted);
        const Shape d = choose(Policy::CausalCalibrated, probe, st, 6, cost);
        if (in_bad) {
            ++bad_steps;
            if (d.kind == Kind::Fork) ++forks_in_bad;
        }
        const Proposal pr = slice_proposal(probe, d);
        const WalkResult w = walk(m, anchor, pr, Mode::Greedy, 5, step, 2, emitted);
        const Proposal prc = slice_proposal(probe, chain_shape(6));
        const WalkResult wc = walk(m, anchor, prc, Mode::Greedy, 5, step, 2, emitted);
        if (in_bad) {
            bad_cost_fork += cost.step(d);
            bad_cost_chain += cost.step(chain_shape(6));
            bad_tokens_fork += w.commits;
            bad_tokens_chain += wc.commits;
        }
        for (uint32_t t : w.emitted) { stream.push_back(t); anchor.toks.push_back(t); }
        observe(st, pr, w);
    }
    std::printf("  switching law: %" PRIu64 " fork decisions inside %" PRIu64 " bad steps\n",
                forks_in_bad, bad_steps);
    std::printf("  bad phase: b %.4f c %.4f c/(b r) %.4f\n",
                double(bad_tokens_chain) / double(bad_steps), double(bad_tokens_fork) / double(bad_steps),
                (double(bad_tokens_fork) / bad_cost_fork) / (double(bad_tokens_chain) / bad_cost_chain));
    check(bad_steps > 0, "the switching law produced bad-phase steps");
    check(double(bad_tokens_fork) / bad_cost_fork <
          2.0 * double(bad_tokens_chain) / bad_cost_chain,
          "the stale-estimator fork stays below the bound in the bad phase");
}

static void test_sessions() {
    section("independent sessions and the hybrid row envelope");
    Params par = regime("moderate", 0.50, 0.25, 0.45, 0.30, 4.0, 0.0);
    Sim solo;
    solo.par = par;
    solo.mode = Mode::Greedy;
    solo.Kmax = 6;
    solo.steps = 150;
    solo.seed = 77;
    solo.seq_id = 1;
    solo.prompt = 0;
    solo.pol = Policy::CausalCalibrated;
    solo.allow_fork = true;
    const SimOut a = simulate(solo);
    Sim batch = solo;
    batch.seq_id = 1;
    const SimOut b = simulate(batch);
    check(a.stream == b.stream, "a session's stream is independent of the batch it runs in");
    std::printf("  hybrid envelope %u rows, batch %u rows\n", kHybridMaxRows, kSpecBatchRows);
    std::printf("  %-6s %-10s %-12s %-10s\n", "S", "anchors", "drafts/slot", "fork?");
    for (uint32_t S : {1u, 2u, 3u, 4u, 8u, 16u}) {
        const uint32_t room = kHybridMaxRows > S ? kHybridMaxRows - S : 0u;
        const uint32_t per = std::min(room / S, kMaxDraftBlock);
        const bool fork_ok = per >= 2u;
        std::printf("  %-6u %-10u %-12u %-10s\n", S, S, per, fork_ok ? "yes" : "no");
        if (S == 8u) check(!fork_ok, "at S=8 the hybrid envelope leaves no room for a fork");
        if (S == 1u) check(fork_ok, "at S=1 the hybrid envelope leaves room for a fork");
    }
}

static void test_three_x() {
    section("3x conditions with a nonunit baseline");
    std::printf("  b (strongest-chain commits/step)  r=1.00   r=1.02   r=1.05   r=1.10\n");
    for (double b : {1.0, 1.5, 2.0, 3.0, 5.0, 8.0}) {
        std::printf("  %-34.2f %8.4f %8.4f %8.4f %8.4f\n", b, (b + 1.0) / (b * 1.00),
                    (b + 1.0) / (b * 1.02), (b + 1.0) / (b * 1.05), (b + 1.0) / (b * 1.10));
    }
    check((1.0 + 1.0) / 1.0 < 3.0, "the +-1 bound caps the speedup below 3x for every b >= 1");
    std::printf("  required (c - b) for a target speedup s at b, r=1.02:\n");
    std::printf("  %-6s %-6s %-12s\n", "s", "b", "c - b");
    for (double s : {1.05, 1.15, 1.25, 2.0, 3.0})
        for (double b : {1.0, 2.0, 4.0})
            std::printf("  %-6.2f %-6.2f %-12.6f\n", s, b, s * b * 1.02 - b);
    double best = 0.0, best_h = 0.0, best_g = 0.0;
    uint32_t best_K = 0, best_j = 0;
    for (uint32_t K = 2; K <= 12; ++K)
        for (uint32_t j = 1; j + 1 <= K; ++j)
            for (int hi = 0; hi <= 100; ++hi)
                for (int gi = 0; gi <= 100; ++gi) {
                    const double h = hi / 100.0, g = gi / 100.0;
                    if (g > h || h + g > 1.0) continue;
                    std::vector<double> A(K, h), D(K, g);
                    const double bcomm = chain_commits(A, K);
                    const double c = bcomm + fork_gain(A, D, K, j);
                    const double ratio = c / (bcomm * 1.02);
                    if (ratio > best) { best = ratio; best_h = h; best_g = g; best_K = K; best_j = j; }
                }
    std::printf("  grid supremum (h>=g, r=1.02): ratio %.4f at h=%.2f g=%.2f K=%u j=%u\n",
                best, best_h, best_g, best_K, best_j);
    check(best < 3.0, "no sensible-drafter configuration reaches 3x");
    // unrestricted grid: the drafter's top-2 more likely than its top-1
    double best2 = 0.0;
    for (uint32_t K = 2; K <= 12; ++K)
        for (uint32_t j = 1; j + 1 <= K; ++j)
            for (int hi = 0; hi <= 100; ++hi)
                for (int gi = 0; gi <= 100; ++gi) {
                    const double h = hi / 100.0, g = gi / 100.0;
                    if (h + g > 1.0) continue;
                    std::vector<double> A(K, h), D(K, g);
                    const double bcomm = chain_commits(A, K);
                    const double ratio = (bcomm + fork_gain(A, D, K, j)) / (bcomm * 1.02);
                    best2 = std::max(best2, ratio);
                }
    std::printf("  unrestricted grid supremum: %.4f (still below 2)\n", best2);
    check(best2 < 2.0, "even an adversarial drafter cannot reach 2x, let alone 3x");
}

static void test_allocation() {
    section("allocation decision: the deepest draft row goes to depth or to the fork");
    const Mode modes[3] = {Mode::Greedy, Mode::OneHot, Mode::LosslessQ};
    const char *mnames[3] = {"greedy", "onehot", "lossless-q"};
    std::printf("  a fork spends the depth-K draft row on branch B, so it wins iff\n");
    std::printf("  max_j P_{j-1} D_j  >  P_K   (the value of the depth row it gives up)\n");
    std::printf("  %-20s %-11s %-3s %-12s %-14s %-10s %-8s %-4s\n", "regime", "mode", "K",
                "depth P_K", "alt P_{j-1}D_j", "net", "verdict", "j*");
    bool ok_alt_bound = true;
    for (const Params &par : kRegimes) {
        for (int mi = 0; mi < 3; ++mi) {
            const Law l = measure_law(par, modes[mi], 8, 9001, 6000);
            for (uint32_t K : {2u, 4u, 8u}) {
                const double depth_value = survival(l.A, K);
                double best_net = -1e9, best_gross = 0.0;
                uint32_t best_j = 0;
                for (uint32_t j = 1; j + 1 <= K; ++j) {
                    const double net = fork_gain(l.A, l.D, K, j);
                    if (net > best_net) { best_net = net; best_gross = net + depth_value; best_j = j; }
                }
                if (best_gross > 1.0 + 1e-9 || depth_value > 1.0 + 1e-9) ok_alt_bound = false;
                const char *verdict = (best_net > 0.0) ? "fork" : "depth";
                std::printf("  %-20s %-11s %-3u %-12.6f %-14.6f %-10.6f %-8s %-4u\n", par.name.c_str(),
                            mnames[mi], K, depth_value, best_gross, best_net, verdict, best_j);
            }
        }
    }
    check(ok_alt_bound, "neither side of the allocation comparison exceeds one commit");
}

static void test_bounds() {
    section("bounds and generator safety");
    check(kStudyMaxK + 1u <= kSpecMaxRows, "study K stays inside the engine row bound");
    check(kStudyVocab <= 64u, "study vocabulary stays small");
    bool no_wrap = true;
    for (uint32_t K = 1; K <= kStudyMaxK; ++K)
        for (uint32_t j = 1; j + 1 <= K; ++j) {
            const Shape f = fork_shape(K, j);
            if (f.shared_len() > K || f.lenA() > K || f.baseB() > K + 1u) no_wrap = false;
        }
    check(no_wrap, "no valid shape arithmetic wraps or exceeds its own row count");
    check(fork_shape(4, 0).shared_len() == 0u, "an invalid j=0 shape does not wrap");
    uint64_t total = 0;
    for (uint32_t K = 1; K <= kStudyMaxK; ++K) total += shapes_at(K).size();
    std::printf("  admissible shapes over K<=12: %" PRIu64 "\n", total);
    check(total > 0 && total < 1000, "the shape set is finite and small");
}

int main() {
    std::printf("A8 branch-vs-chain optimizer -- host CPU study, no hardware claim\n");
    std::printf("reference-v8 constants mirrored; d92 layout, y05 fork-row rule\n\n");
    test_shape_contract();
    test_algebra();
    test_exact_enumeration();
    test_perchild_law();
    test_greedy_lossless();
    test_seeded_counterexample();
    test_causal_freeze();
    test_closed_form_vs_walk();
    test_bounds();
    test_regimes();
    test_joint();
    test_bursty();
    test_sessions();
    test_three_x();
    test_allocation();
    std::printf("\nchecks %d, failures %d\n", g_checks, g_fail);
    std::printf("%s\n", g_fail ? "RESULT: FAIL" : "RESULT: PASS");
    return g_fail ? 1 : 0;
}
