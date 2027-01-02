// Y02 checks: shape/index, source-pick differential, freeze invariants, exactness with a
// negative control, target-stream invariance, cost crossover, held-out online scoring.
// Build: g++ -O2 -std=c++20 -Wall -Wextra -o y02_check y02_check.cpp
// Run:   taskset -c 13 ./y02_check
// Every acceptance number below is synthetic, under a stated rank law. None is a measurement.
#include "y02_second_leaf.hpp"

#include <cstdio>
#include <vector>

using namespace y02;

static int g_fail = 0, g_checks = 0;
static void check(bool ok, const char *what) {
    ++g_checks;
    if (!ok) { std::printf("  FAIL %s\n", what); ++g_fail; }
}
static void section(const char *s) { std::printf("[%s]\n", s); }

// ---- synthetic DSpine2 candidate row ---------------------------------------------------
struct CandBuf { std::vector<uint32_t> ids; std::vector<float> scores; };
static CandBuf make_cand(Rng &r, uint32_t n, uint32_t pad, bool ties, bool bad) {
    CandBuf b;
    b.ids.resize(n);
    b.scores.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        b.ids[i] = uint32_t(r.uniform01() * double(kVocab)) % kVocab;
        b.scores[i] = float(r.uniform01() * 20.0 - 10.0);
    }
    for (uint32_t i = 0; i < pad && i < n; ++i) b.ids[n - 1u - i] = kVocab + 1u; // padding
    if (ties && n > 3u) { b.scores[1] = b.scores[2]; }       // exact tie, id decides
    if (bad && n > 4u) { b.scores[3] = INFINITY; }           // non-finite is filtered out
    return b;
}
// Literal transcription of the dspine2_select_token greedy loop, dspine2.cpp:332-341.
static uint32_t ref_pick(const CandBuf &b, float *best_out) {
    uint32_t best_id = UINT32_MAX;
    float best_v = -INFINITY;
    for (size_t i = 0; i < b.ids.size(); ++i) {
        if (b.ids[i] >= kVocab || !std::isfinite(b.scores[i])) continue;
        if (best_id == UINT32_MAX || b.scores[i] > best_v ||
            (b.scores[i] == best_v && b.ids[i] < best_id)) {
            best_v = b.scores[i];
            best_id = b.ids[i];
        }
    }
    if (best_out) *best_out = best_v;
    return best_id;
}
// Brute-force best candidate with id != primary, (score desc, id asc).
static uint32_t ref_alt(const CandBuf &b, uint32_t primary, float *out) {
    std::vector<std::pair<float, uint32_t>> v;
    for (size_t i = 0; i < b.ids.size(); ++i)
        if (b.ids[i] < kVocab && std::isfinite(b.scores[i]) && b.ids[i] != primary)
            v.push_back({b.scores[i], b.ids[i]});
    if (v.empty()) { if (out) *out = -INFINITY; return 0; }
    std::sort(v.begin(), v.end(), [](const auto &a, const auto &c) {
        return a.first > c.first || (a.first == c.first && a.second < c.second);
    });
    if (out) *out = v[0].first;
    return v[0].second;
}

static void test_shape_and_picks() {
    section("1 shape, index and source-pick differential");
    check(kSpecMaxRows == kSpecMaxDrafts + 1u, "V = K + 1 for a single slot");
    check(kSpecBatchRows == 576u && kSpecMaxRows == 513u, "row budgets");
    check(kDspine2Block == 8u && kMaxDraftBlock == 8u, "per-session draft block");
    check(kDflyRows == 6u, "DFly rows per slot");
    check(dfly_shortlist_k() == 1366u, "DFly greedy shortlist width");
    check(uint64_t(kHeadRowsPerRank) * kWorldSize >= kVocab, "head shards cover the vocabulary");
    Rng r(20261230);
    uint32_t mism_pick = 0, mism_alt = 0, mism_score = 0;
    for (uint32_t it = 0; it < 4000u; ++it) {
        const uint32_t n = 8u + (it % 40u);
        const CandBuf b = make_cand(r, n, it % 3u, (it % 5u) == 0u, (it % 7u) == 0u);
        Dspine2Cand c{n, b.ids.data(), b.scores.data()};
        float ref_v = 0.f;
        const uint32_t ref = ref_pick(b, &ref_v);
        const Scan s = scan_dspine2(c, ref);
        if (!s.has_argmax || s.argmax != ref) ++mism_pick;
        if (!s.has_primary || s.primary_score != ref_v) ++mism_score;
        float ref_alt_v = 0.f;
        const uint32_t ra = ref_alt(b, ref, &ref_alt_v);
        if (s.has_alt != (ra != 0u) || (s.has_alt && (s.alt != ra || s.alt_score != ref_alt_v)))
            ++mism_alt;
    }
    check(mism_pick == 0u, "DSpine2 argmax equals dspine2_select_token's own pick");
    check(mism_score == 0u, "primary score recovered exactly");
    check(mism_alt == 0u, "DSpine2 alternative is the true runner-up");
    // DFly: the host sees three per-rank winners. inline_pick_batch (collectives.cpp:887-903)
    // already exchanges all three, so the best other winner costs nothing.
    uint32_t fly_mism = 0;
    for (uint32_t it = 0; it < 2000u; ++it) {
        DflyCand c;
        for (uint32_t i = 0; i < kWorldSize; ++i) {
            c.w[i].token = uint32_t(r.uniform01() * double(kVocab)) % kVocab;
            c.w[i].score = float(r.uniform01() * 20.0 - 10.0);
        }
        if ((it % 4u) == 0u) c.w[1].score = c.w[0].score; // tie, lower token wins
        uint32_t best = UINT32_MAX;
        float bv = -INFINITY;
        for (uint32_t i = 0; i < kWorldSize; ++i)
            if (best == UINT32_MAX || c.w[i].score > bv ||
                (c.w[i].score == bv && c.w[i].token < best)) { bv = c.w[i].score; best = c.w[i].token; }
        const Scan s = scan_dfly(c, best);
        if (s.argmax != best || s.primary_score != bv) ++fly_mism;
        if (s.has_alt && s.alt == best) ++fly_mism;
    }
    check(fly_mism == 0u, "DFly pick and alternative over the three per-rank winners");
    // The free DFly alternative is a cross-shard best, not the global runner-up.
    {
        DflyCand c;
        c.w[0] = {100u, 5.0f};
        c.w[1] = {70000u, 4.0f};
        c.w[2] = {90000u, 3.0f};
        const Scan s = scan_dfly(c, 100u);
        check(s.alt == 70000u && s.alt_score == 4.0f, "DFly alternative is the best other winner");
        std::printf("  DFly free alternative is cross-shard: a second candidate inside the winning\n"
                    "  shard with score > 4.0 is invisible to the host (no claim about its value).\n");
    }
}

static void test_freeze() {
    section("2 freeze invariants, gate and tree mask");
    Rng r(7);
    const uint32_t K = 4u, row_base = 100u;
    std::vector<CandBuf> bufs;
    std::vector<Dspine2Cand> cands;
    std::vector<uint32_t> primary(K);
    for (uint32_t j = 0; j < K; ++j) {
        bufs.push_back(make_cand(r, 32u, 1u, false, false));
        cands.push_back(Dspine2Cand{32u, bufs[j].ids.data(), bufs[j].scores.data()});
        float v = 0.f;
        primary[j] = ref_pick(bufs[j], &v);
    }
    ProposerOut out;
    out.seq_id = 11; out.slot_index = 3; out.drafts = K;
    out.primary = primary.data(); out.deterministic = true; out.ds = cands.data();
    const Frozen f = freeze(out, Gate{}, row_base);
    check(f.has_leaf, "a leaf is proposed from real-shaped candidate rows");
    check(f.rows == K + 2u, "one extra row");
    check(f.leaf_row == row_base + K + 1u, "leaf row sits after the bonus row");
    check(f.parent_row == row_base + f.leaf.depth - 1u, "parent is the row that produced p at depth");
    check(f.parent_row < f.leaf_row, "parent precedes the leaf");
    check(f.leaf_row < row_base + kSpecMaxRows, "leaf row inside the single-slot budget");
    check(f.leaf.depth >= 1u && f.leaf.depth <= K, "leaf depth inside the proposal");
    check(f.leaf.token != primary[f.leaf.depth - 1u] && f.leaf.token < kVocab, "leaf differs from primary");
    check(f.leaf.exact_runner_up, "DSpine2 alternative is exact");
    uint32_t dp = 0, dl = 0;
    check(tree_decode(f.tree_lo, f.tree_hi, dp, dl) && dp == f.parent_row && dl == f.leaf_row,
          "tree mask round-trips");
    check(f.tree_hi == kTreeValidHi && f.tree_lo == tree_encode_lo(f.parent_row, f.leaf_row),
          "tree mask uses the existing plan fields");
    uint64_t seen[8]{};
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint32_t p = uint32_t(r.uniform01() * 500.0), l = p + 1u + uint32_t(r.uniform01() * 12.0);
        seen[i] = tree_encode_lo(p, l);
        check(tree_encode_lo(p, l) != tree_encode_lo(p, l + 1u), "mask distinguishes children");
    }
    (void)seen;
    check(tree_encode_lo(511u, 512u) <= 0xffffffffULL, "mask fits the two 32-bit plan words");
    check(!tree_decode(f.tree_lo, 0ULL, dp, dl), "mask rejects a cleared valid word");
    // Gate off: the round must be bit-identical to today.
    const Frozen g0 = freeze(out, Gate{false, 8.f, 0u}, row_base);
    check(!g0.has_leaf && g0.rows == K + 1u && g0.leaf_row == UINT32_MAX, "gate off adds nothing");
    check(g0.digest != f.digest, "digest separates the two freezes");
    // Sampled DFly has no host-visible candidate row.
    ProposerOut fly = out;
    fly.ds = nullptr;
    std::vector<DflyCand> fc(K);
    std::vector<uint32_t> fly_primary(K);
    for (uint32_t j = 0; j < K; ++j) {
        uint32_t best = UINT32_MAX;
        float bv = -INFINITY;
        for (uint32_t i = 0; i < kWorldSize; ++i) {
            fc[j].w[i].token = uint32_t(r.uniform01() * double(kVocab)) % kVocab;
            fc[j].w[i].score = float(r.uniform01() * 20.0 - 10.0);
            if (best == UINT32_MAX || fc[j].w[i].score > bv ||
                (fc[j].w[i].score == bv && fc[j].w[i].token < best)) {
                bv = fc[j].w[i].score; best = fc[j].w[i].token;
            }
        }
        fly_primary[j] = best;
    }
    fly.primary = fly_primary.data();
    fly.fly = fc.data();
    fly.deterministic = false;
    check(!freeze(fly, Gate{}, row_base).has_leaf, "sampled DFly declines: no candidate row on the host");
    fly.deterministic = true;
    check(freeze(fly, Gate{}, row_base).has_leaf, "greedy DFly can propose");
    const Frozen fg = freeze(fly, Gate{}, row_base);
    check(!fg.leaf.exact_runner_up, "DFly alternative is not claimed to be the runner-up");
    // gap_cap gating
    const Frozen capped = freeze(out, Gate{true, 0.f, 0u}, row_base);
    check(!capped.has_leaf || capped.leaf.gap <= 0.f, "gap_cap is respected");
    // Zero drafts and a null candidate view
    ProposerOut none = out;
    none.drafts = 0;
    check(!freeze(none, Gate{}, row_base).has_leaf, "no drafts, no leaf");
    ProposerOut nullc = out;
    nullc.ds = nullptr;
    nullc.fly = nullptr;
    check(!freeze(nullc, Gate{}, row_base).has_leaf, "no candidate view, no leaf");
}

// ---- exactness -------------------------------------------------------------------------
static uint32_t sample_from(const std::vector<double> &w, Rng &r) {
    double z = 0.0;
    for (double v : w) z += v;
    double t = r.uniform01() * z, acc = 0.0;
    for (size_t i = 0; i < w.size(); ++i) { acc += w[i]; if (t < acc) return uint32_t(i); }
    return uint32_t(w.size() - 1u);
}
// Transcribed from forward.cpp:3150-3181 (sparse-q lossless branch).
static uint32_t verify_lossless(const std::vector<double> &p, const std::vector<double> &q,
                                uint32_t draft, Rng &r) {
    const double qd = q[draft];
    const double u = r.uniform01();
    if (u * qd < p[draft]) return draft;
    std::vector<double> res(p.size());
    for (size_t t = 0; t < p.size(); ++t) res[t] = p[t] > q[t] ? p[t] - q[t] : 0.0;
    return sample_from(res, r);
}
static uint32_t best_other(const std::vector<double> &q, uint32_t primary) {
    uint32_t best = UINT32_MAX;
    for (uint32_t t = 0; t < q.size(); ++t)
        if (t != primary && (best == UINT32_MAX || q[t] > q[best])) best = t;
    return best;
}

static void test_exactness() {
    section("3 exactness of the emitted law, with a negative control");
    const std::vector<double> p = {0.05, 0.50, 0.40, 0.05};
    const std::vector<double> q = {0.50, 0.30, 0.15, 0.05};
    const uint32_t N = 400000u;
    std::vector<double> base(4, 0.0), leaf(4, 0.0), naive(4, 0.0);
    double adv_base = 0.0;
    {
        Rng r(1);
        for (uint32_t i = 0; i < N; ++i) {
            const uint32_t x1 = sample_from(q, r);
            ++base[verify_lossless(p, q, x1, r)];
        }
    }
    uint64_t n_reject = 0, n_hit = 0;
    {
        // Predictor rule: the emitted token is produced by the unchanged procedure; the leaf
        // only widens the "may the cursor advance" predicate.
        Rng r(1);
        for (uint32_t i = 0; i < N; ++i) {
            const uint32_t x1 = sample_from(q, r);
            const uint32_t x2 = best_other(q, x1);
            const uint32_t tok = verify_lossless(p, q, x1, r);
            ++leaf[tok];
            if (tok == x1) { ++adv_base; }
            else { ++n_reject; if (tok == x2) { ++n_hit; ++adv_base; } }
        }
    }
    {
        // Tempting wrong rule: a second min(1, residual/q) acceptance test on the deterministic
        // alternative. Exact only if the alternative were a fresh draw from q.
        Rng r(1);
        for (uint32_t i = 0; i < N; ++i) {
            const uint32_t x1 = sample_from(q, r);
            const uint32_t x2 = best_other(q, x1);
            const double u1 = r.uniform01();
            if (u1 * q[x1] < p[x1]) { ++naive[x1]; continue; }
            std::vector<double> res1(4, 0.0);
            double z1 = 0.0;
            for (size_t t = 0; t < 4u; ++t) { res1[t] = p[t] > q[t] ? p[t] - q[t] : 0.0; z1 += res1[t]; }
            for (size_t t = 0; t < 4u; ++t) res1[t] /= z1;
            const double u2 = r.uniform01();
            if (u2 * q[x2] < res1[x2]) { ++naive[x2]; continue; }
            std::vector<double> res2(4, 0.0);
            for (size_t t = 0; t < 4u; ++t) res2[t] = res1[t] > q[t] ? res1[t] - q[t] : 0.0;
            ++naive[sample_from(res2, r)];
        }
    }
    double dev_base = 0.0, dev_leaf = 0.0, dev_naive = 0.0;
    for (size_t t = 0; t < 4u; ++t) {
        dev_base = std::max(dev_base, std::fabs(base[t] / N - p[t]));
        dev_leaf = std::max(dev_leaf, std::fabs(leaf[t] / N - p[t]));
        dev_naive = std::max(dev_naive, std::fabs(naive[t] / N - p[t]));
    }
    std::printf("  max |empirical - p|: native %.5f, leaf-predictor %.5f, naive-second-test %.5f\n",
                dev_base, dev_leaf, dev_naive);
    // Analytic advance and hit-given-reject for this p, q and this deterministic x2 rule.
    double accept_mass = 0.0, adv_cf = 0.0, hit_num = 0.0, z1 = 0.0;
    for (size_t t = 0; t < 4u; ++t) z1 += std::max(0.0, p[t] - q[t]);
    for (uint32_t x1 = 0; x1 < 4u; ++x1) {
        const double a = std::min(1.0, p[x1] / q[x1]);
        const uint32_t x2 = best_other(q, x1);
        const double r1x2 = std::max(0.0, p[x2] - q[x2]) / z1;
        accept_mass += q[x1] * a;
        adv_cf += q[x1] * (a + (1.0 - a) * r1x2);
        hit_num += q[x1] * (1.0 - a) * r1x2;
    }
    const double hit_cf = hit_num / (1.0 - accept_mass);
    std::printf("  predictor advance %.5f (analytic %.5f); hit given reject %.5f (analytic %.5f)\n",
                adv_base / N, adv_cf, double(n_hit) / double(n_reject), hit_cf);
    check(dev_base < 0.006, "native lossless verification reproduces p");
    check(dev_leaf < 0.006, "the leaf leaves the emitted law unchanged");
    check(dev_naive > 0.10, "NEGATIVE CONTROL: a second acceptance test breaks the law");
    check(std::fabs(adv_base / N - adv_cf) < 0.006, "advance rate matches the analytic value");
    check(std::fabs(double(n_hit) / double(n_reject) - hit_cf) < 0.01,
          "hit given reject matches the residual mass at x2");
    // Deterministic identity: same stream, same emitted token.
    {
        Rng a(99), b(99);
        const uint32_t x1a = sample_from(q, a), x1b = sample_from(q, b);
        check(x1a == x1b && verify_lossless(p, q, x1a, a) == verify_lossless(p, q, x1b, b),
              "the leaf cannot change the emitted token for a fixed stream");
    }
}

static void test_invariance() {
    section("4 no post-hoc target selection");
    Rng r(4242);
    const uint32_t rounds = 256u, K = 5u;
    std::vector<uint64_t> digests(rounds);
    std::vector<std::vector<CandBuf>> store(rounds);
    std::vector<std::vector<Dspine2Cand>> cands(rounds);
    std::vector<std::vector<uint32_t>> prim(rounds);
    for (uint32_t i = 0; i < rounds; ++i) {
        prim[i].resize(K);
        for (uint32_t j = 0; j < K; ++j) {
            store[i].push_back(make_cand(r, 24u, 1u, (i % 3u) == 0u, false));
            cands[i].push_back(Dspine2Cand{24u, store[i][j].ids.data(), store[i][j].scores.data()});
            float v = 0.f;
            prim[i][j] = ref_pick(store[i][j], &v);
        }
        ProposerOut out;
        out.seq_id = i; out.slot_index = i % 8u; out.drafts = K;
        out.primary = prim[i].data(); out.deterministic = true; out.ds = cands[i].data();
        digests[i] = freeze(out, Gate{}, i * 16u).digest;
    }
    // A different target stream, and a permuted round order, must not move any digest.
    Rng t1(1), t2(2);
    std::vector<uint32_t> order(rounds);
    for (uint32_t i = 0; i < rounds; ++i) order[i] = (i * 97u) % rounds;
    bool stable = true;
    for (uint32_t n = 0; n < rounds; ++n) {
        const uint32_t i = order[n];
        for (uint32_t j = 0; j < K; ++j) (void)t1.uniform01(), (void)t2.uniform01();
        ProposerOut out;
        out.seq_id = i; out.slot_index = i % 8u; out.drafts = K;
        out.primary = prim[i].data(); out.deterministic = true; out.ds = cands[i].data();
        if (freeze(out, Gate{}, i * 16u).digest != digests[i]) stable = false;
    }
    check(stable, "frozen proposals are invariant to the target stream and its order");
    std::printf("  freeze() takes no target argument; %u rounds re-frozen under a permuted order\n",
                rounds);
}

static void test_crossover() {
    section("5 cost crossover under controlled rank laws (synthetic)");
    // Closed form against Monte Carlo for the constant-h law.
    {
        RankLaw law;
        law.h = 0.7; law.alpha = 0.5;
        const uint32_t K = 4u;
        const uint32_t N = 200000u;
        Rng r(31337);
        double acc = 0.0;
        uint64_t hits = 0;
        (void)hits;
        for (uint32_t i = 0; i < N; ++i) {
            bool hit = false;
            acc += emitted_tokens(RoundSpec{K, 0u, 0.f}, law, r);
            (void)hit;
        }
        const double native_mc = acc / N;
        const double native_cf = expected_tokens_native(law, K);
        check(std::fabs(native_mc - native_cf) < 0.01, "native tokens/round matches the closed form");
        Rng r2(31337);
        double acc_leaf = 0.0;
        for (uint32_t i = 0; i < N; ++i) {
            bool hit = false;
            acc_leaf += emitted_tokens(RoundSpec{K, 2u, 0.f}, law, r2, &hit);
            if (hit) ++hits;
        }
        const double gain_mc = acc_leaf / N - native_cf;
        const double gain_cf = gain_leaf(law, 2u);
        check(std::fabs(gain_mc - gain_cf) < 0.01, "leaf gain matches the closed form");
        std::printf("  h=0.7 K=4: native %.4f tok/round, leaf(r=2) gain %.4f (analytic %.4f), "
                    "extra-draft gain %.4f, leaf hit rate %.5f\n",
                    native_cf, gain_mc, gain_cf, gain_extra_draft(law, K), double(hits) / double(N));
    }
    // Crossover table: break-even delta, where delta = cost(one drafter tail step)/cost(one
    // target row). delta = 0 is the row-neutral comparison.
    std::printf("  h     alpha  K  r  gain_leaf  gain_draft  break-even delta\n");
    const double hs[] = {0.9, 0.8, 0.7, 0.6, 0.5};
    for (double h : hs) {
        RankLaw law;
        law.h = h; law.alpha = 0.5;
        for (uint32_t K : {2u, 4u, 8u}) {
            const uint32_t r = K; // leaf at the last drafted position
            const double gl = gain_leaf(law, r), gd = gain_extra_draft(law, K);
            std::printf("  %.1f  %.1f    %u  %u  %.6f   %.6f    %+.3f\n", h, law.alpha, K, r, gl, gd,
                        gl > 0.0 ? gd / gl - 1.0 : 1e9);
        }
    }
    check(gain_leaf(RankLaw{0.8, 0.5, false, 0, 0}, 4u) < gain_extra_draft(RankLaw{0.8, 0.5, false, 0, 0}, 4u),
          "at h=0.8 the leaf loses to one more draft row even at delta=0");
    check(gain_leaf(RankLaw{0.4, 0.5, false, 0, 0}, 8u) > gain_extra_draft(RankLaw{0.4, 0.5, false, 0, 0}, 8u),
          "at h=0.4 the leaf wins");
    // With the leaf at the last drafted position the leaf wins iff (1-h)*alpha > h*h.
    std::printf("  leaf at the last position wins iff (1-h)*alpha > h^2; at alpha=0.5 that is h < 0.5\n");
    check(gain_leaf(RankLaw{0.5, 0.9, false, 0, 0}, 4u) > gain_extra_draft(RankLaw{0.5, 0.9, false, 0, 0}, 4u),
          "the boundary is alpha, not proposal length");
}

static void test_online() {
    section("6 causal online scoring with a held-out boundary (synthetic)");
    const uint32_t T = 4000u, B = 2000u, K = 4u;
    RankLaw law;
    law.margin_coupled = true;
    law.h_lo = 0.45; law.h_hi = 0.95; law.alpha = 0.5;
    OnlineScorer gated(0.0), nullsig(0.0);
    Rng r(555);
    struct Acc { double tokens = 0.0, rows = 0.0; uint64_t attached = 0, reached = 0, hit = 0; };
    Acc a_native, a_extra, a_always, a_gated, a_null, a_randpos;
    std::vector<uint32_t> seq_a, seq_g;
    uint32_t gate_off_mismatch = 0;
    for (uint32_t t = 0; t < T; ++t) {
        std::vector<float> m(K + 1u);
        for (uint32_t j = 0; j <= K; ++j) m[j] = draw_margin(r);
        uint32_t leaf_depth = 1u;
        for (uint32_t j = 2u; j <= K; ++j) if (m[j - 1u] < m[leaf_depth - 1u]) leaf_depth = j;
        const float leaf_margin = m[leaf_depth - 1u];
        const bool held = t >= B;
        // Control arm: the same leaf, at a position chosen without the margin signal.
        const uint32_t rand_depth = 1u + uint32_t(r.uniform01() * double(K)) % K;
        // Control arm: a margin drawn from the same law but independent of this round.
        Rng rsig(77777u + t);
        const float null_margin = draw_margin(rsig);
        // arm A: native single proposal
        {
            Rng ra(t);
            const uint32_t tok = emitted_tokens(RoundSpec{K, 0u, 0.f}, law, ra, nullptr, nullptr, m.data());
            seq_a.push_back(tok);
            if (held) { a_native.tokens += tok; a_native.rows += K + 1u; }
        }
        // arm B: one more draft row
        {
            Rng rb(t);
            const uint32_t tok = emitted_tokens(RoundSpec{K + 1u, 0u, 0.f}, law, rb, nullptr, nullptr, m.data());
            if (held) { a_extra.tokens += tok; a_extra.rows += K + 2u; }
        }
        // arm C: always attach the leaf
        {
            Rng rc(t);
            bool hit = false, reached = false;
            const uint32_t tok = emitted_tokens(RoundSpec{K, leaf_depth, leaf_margin}, law, rc, &hit,
                                                &reached, m.data());
            if (held) {
                a_always.tokens += tok; a_always.rows += K + 2u;
                ++a_always.attached;
                if (reached) { ++a_always.reached; if (hit) ++a_always.hit; }
            }
        }
        // arm R: leaf at a position chosen without the risk signal
        {
            Rng rr(t);
            bool hit = false, reached = false;
            const uint32_t tok = emitted_tokens(RoundSpec{K, rand_depth, m[rand_depth - 1u]}, law,
                                                rr, &hit, &reached, m.data());
            if (held) {
                a_randpos.tokens += tok; a_randpos.rows += K + 2u;
                ++a_randpos.attached;
                if (reached) { ++a_randpos.reached; if (hit) ++a_randpos.hit; }
            }
        }
        // arm G: gated by the causal scorer; arm N: same rule, uninformative signal
        {
            Rng rg(t);
            // Calibration before the boundary: always attach so every margin bucket gets
            // support. After the boundary the frozen gate decides. Without calibration the
            // scorer deadlocks at zero: no leaf, no hit observation, no estimate.
            const bool attach = t < B ? true : gated.decide(leaf_margin, leaf_depth, K);
            const bool attach_null = t < B ? true : nullsig.decide(null_margin, leaf_depth, K);
            bool hit = false, reached = false;
            const uint32_t tok_g = emitted_tokens(RoundSpec{K, attach ? leaf_depth : 0u, leaf_margin},
                                                  law, rg, &hit, &reached, m.data());
            Rng rn(t);
            bool hit_n = false, reached_n = false;
            const uint32_t tok_n = emitted_tokens(RoundSpec{K, attach_null ? leaf_depth : 0u, leaf_margin},
                                                  law, rn, &hit_n, &reached_n, m.data());
            seq_g.push_back(tok_g);
            if (!attach && tok_g != seq_a[t]) ++gate_off_mismatch;
            if (held) {
                a_gated.tokens += tok_g; a_gated.rows += K + (attach ? 2u : 1u);
                if (attach) { ++a_gated.attached; if (reached) { ++a_gated.reached; if (hit) ++a_gated.hit; } }
                a_null.tokens += tok_n; a_null.rows += K + (attach_null ? 2u : 1u);
                if (attach_null) { ++a_null.attached; if (reached_n) { ++a_null.reached; if (hit_n) ++a_null.hit; } }
            }
            // Causal update: the outcome of this round becomes visible only now.
            Observation o;
            o.drafts = K; o.accepted = 0;
            {
                Rng ro(t);
                for (uint32_t j = 1u; j <= K; ++j) {
                    const bool r1 = ro.uniform01() < h_at(law, m[j - 1u]);
                    const bool r2 = !r1 && ro.uniform01() < law.alpha;
                    if (j == leaf_depth && r2) { o.accepted = j - 1u; break; }
                    if (!r1) break;
                    o.accepted = j;
                }
            }
            o.leaf_attached = attach; o.leaf_depth = leaf_depth; o.margin_norm = leaf_margin;
            o.leaf_reached = reached; o.leaf_hit = hit;
            gated.observe(o);
            Observation on = o;
            on.leaf_attached = attach_null; on.leaf_reached = reached_n; on.leaf_hit = hit_n;
            nullsig.observe(on);
        }
        if (t + 1u == B) { gated.freeze_parameters(); nullsig.freeze_parameters(); }
    }
    const double n = double(T - B);
    const double native_tok = a_native.tokens / n, native_rows = a_native.rows / n;
    auto show = [&](const char *name, const Acc &a) {
        const double dt = a.tokens / n - native_tok;
        const double dr = a.rows / n - native_rows;
        std::printf("  %-24s tok/round %.4f  rows/round %.3f  gain %.4f  gain/extra row %.4f  "
                    "attach %.3f  hit|reach %.3f\n",
                    name, a.tokens / n, a.rows / n, dt, dr > 0.0 ? dt / dr : 0.0,
                    a.attached / n, a.reached ? double(a.hit) / double(a.reached) : 0.0);
    };
    show("native single", a_native);
    show("one more draft row", a_extra);
    show("always leaf, min gap", a_always);
    show("always leaf, random pos", a_randpos);
    show("scorer-gated leaf", a_gated);
    show("null-signal gated", a_null);
    check(a_native.rows / n == double(K + 1u), "native uses K+1 rows");
    check(a_extra.rows / n == double(K + 2u), "the extra draft uses K+2 rows");
    check(a_always.tokens / n > a_native.tokens / n, "an always-on leaf gains tokens under this law");
    check(a_gated.rows / n <= a_always.rows / n, "the gate never spends more rows than always-on");
    check(gate_off_mismatch == 0u, "gate off reproduces the native round exactly, bit for bit");
    check(a_gated.attached > 0u, "the calibrated gate attaches on the held-out segment");
    check(a_always.tokens / n > a_randpos.tokens / n,
          "choosing the smallest-gap position beats a random position");
    std::printf("  gate-off rounds in the stream: %u, mismatching the native round: %u\n",
                uint32_t(seq_a.size()), gate_off_mismatch);
    std::printf("  held-out rounds %u..%u, parameters frozen at %u; synthetic law, not a measurement\n",
                B, T - 1u, B);
}

static void test_cost_bounds() {
    section("7 structural cost bounds");
    ProposerOut out;
    const uint32_t K = 6u;
    std::vector<CandBuf> bufs;
    std::vector<Dspine2Cand> cands;
    std::vector<uint32_t> primary(K);
    Rng r(9);
    for (uint32_t j = 0; j < K; ++j) {
        bufs.push_back(make_cand(r, 16u, 0u, false, false));
        cands.push_back(Dspine2Cand{16u, bufs[j].ids.data(), bufs[j].scores.data()});
        float v = 0.f;
        primary[j] = ref_pick(bufs[j], &v);
    }
    out.seq_id = 1; out.slot_index = 0; out.drafts = K;
    out.primary = primary.data(); out.deterministic = true; out.ds = cands.data();
    const Frozen f = freeze(out, Gate{}, 0u);
    const CostDelta c = cost_delta(f, 0.5, 0.2);
    std::printf("  leaf: target rows +%u, drafter rows +%u, drafter messages +%u, plan words +%u\n",
                c.target_rows, c.drafter_rows, c.drafter_messages, c.plan_words);
    std::printf("  target row-scaled reduction payload +%llu elems (%llu B FP32 / %llu B BF16)\n",
                (unsigned long long)c.target_reduce_elems,
                (unsigned long long)c.target_reduce_bytes_fp32,
                (unsigned long long)c.target_reduce_bytes_bf16);
    std::printf("  deferred full-vocab gather on a hit +%llu elems; expected wasted leaf rows %.2f\n",
                (unsigned long long)c.deferred_logit_elems, c.rejected_row_fraction);
    check(c.target_rows == 1u && c.drafter_rows == 0u && c.drafter_messages == 0u,
          "one target row, no drafter row, no drafter message");
    check(c.plan_words == 8u, "one plan row is 7+1 words");
    check(c.target_reduce_elems == uint64_t(kTargetRowScaledSites) * kHidden, "row-scaled payload");
    check(std::fabs(c.rejected_row_fraction - 0.9) < 1e-12, "rejected fraction is 1 - reach*hit");
    const ExtraDraftCost e1 = extra_draft_cost(1u, false), e8 = extra_draft_cost(8u, false);
    std::printf("  one more draft row, bs=1: +%u target row, +%u tail step, %llu hidden + %llu score "
                "reduce elems, %u B agreement\n",
                e1.target_rows, e1.drafter_tail_steps, (unsigned long long)e1.tail_hidden_elems,
                (unsigned long long)e1.tail_score_elems, e1.agree_bytes);
    std::printf("  one more draft row, bs=8: +%u target row, +%u tail step, %llu hidden + %llu score "
                "reduce elems\n",
                e8.target_rows, e8.drafter_tail_steps, (unsigned long long)e8.tail_hidden_elems,
                (unsigned long long)e8.tail_score_elems);
    check(extra_draft_cost(8u, true).drafter_tail_steps == 0u,
          "a depth another session already runs costs no extra tail step");
    const Frozen none = freeze(out, Gate{false, 8.f, 0u}, 0u);
    const CostDelta z = cost_delta(none, 0.5, 0.2);
    check(z.target_rows == 0u && z.plan_words == 0u && z.target_reduce_elems == 0u,
          "gate off costs nothing at all");
}

int main() {
    test_shape_and_picks();
    test_freeze();
    test_exactness();
    test_invariance();
    test_crossover();
    test_online();
    test_cost_bounds();
    std::printf("\n%s: %d checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
