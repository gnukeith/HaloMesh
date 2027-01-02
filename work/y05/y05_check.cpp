// y05_check.cpp — runnable host check for y05_leaf_fork.hpp.
// Build: g++ -O2 -std=c++20 -Wall -Wextra -o y05_check y05_check.cpp
// Run:   taskset -c 0 ./y05_check
// Every probability below is synthetic and exact-arithmetic or explicitly stated; nothing here
// is a measurement and no hardware speed is inferred.
#include "y05_leaf_fork.hpp"

#include <cstdio>
#include <map>
#include <string>
#include <vector>

using namespace y05;

static int g_fail = 0, g_checks = 0;
static void check(bool ok, const char *what) {
    ++g_checks;
    if (!ok) { std::printf("  FAIL %s\n", what); ++g_fail; }
}
static void section(const char *s) { std::printf("[%s]\n", s); }

// ---- exact rational arithmetic ---------------------------------------------------------
using i128 = __int128;
struct Frac { i128 n = 0, d = 1; };
static i128 gcd128(i128 a, i128 b) {
    while (b) { const i128 t = a % b; a = b; b = t; }
    return a < 0 ? -a : a;
}
static Frac fr(i128 n, i128 d) {
    if (d < 0) { n = -n; d = -d; }
    if (n == 0) return {0, 1};
    const i128 g = gcd128(n < 0 ? -n : n, d);
    return {n / g, d / g};
}
static Frac fadd(Frac a, Frac b) { return fr(a.n * b.d + b.n * a.d, a.d * b.d); }
static Frac fmul(Frac a, Frac b) { return fr(a.n * b.n, a.d * b.d); }
static bool feq(Frac a, Frac b) { return a.n * b.d == b.n * a.d; }
static double fdbl(Frac a) { return double(a.n) / double(a.d); }
static void print_frac(const char *tag, Frac a) {
    std::printf("  %s = %lld/%lld (%.12f)\n", tag, (long long)a.n, (long long)a.d, fdbl(a));
}

// ---- scenario: K = 2 drafts, one leaf at draft position 2 (fork_row = 1) ----------------
static constexpr uint32_t kBase = 100;   // support ids 100..105
static constexpr int kN = 6;

struct Scenario {
    uint32_t K = 2;
    uint32_t leaf_depth = 2;
    uint32_t x2 = kBase + 0;      /* the drafter's own runner-up at the fork row */
    uint32_t drafts[2] = {kBase + 1, kBase + 2};
    std::vector<std::vector<i128>> pc;   // p weights per chain row 0..K
    std::vector<std::vector<i128>> qc;   // q weights per draft row 0..K-1
    std::vector<i128> pleaf;
    std::vector<i128> P, Q;
};

static Scenario make_scenario() {
    Scenario s;
    s.pc = {
        {30, 25, 15, 12, 10, 8},   // row 0
        {22, 20, 12, 16, 18, 12},  // row 1 (the fork row)
        {12, 14, 20, 18, 20, 16},  // row 2 (the bonus row)
    };
    s.qc = {
        {40, 32, 12, 6, 6, 4},     // q row 0: over-weights its own pick (draft = index 1)
        {18, 16, 28, 12, 16, 10},  // q row 1: rank1 = index 2 (28), runner-up = index 0 (18)
    };
    s.pleaf = {10, 30, 20, 15, 15, 10};
    for (auto &v : s.pc) { i128 t = 0; for (i128 x : v) t += x; s.P.push_back(t); }
    for (auto &v : s.qc) { i128 t = 0; for (i128 x : v) t += x; s.Q.push_back(t); }
    return s;
}

static Frac accept_prob(const Scenario &s, uint32_t r) {
    const uint32_t d = s.drafts[r] - kBase;
    const i128 num = s.pc[r][d] * s.Q[r];
    const i128 den = s.qc[r][d] * s.P[r];
    return num >= den ? Frac{1, 1} : fr(num, den);
}
static std::vector<Frac> residual_probs(const Scenario &s, uint32_t r) {
    std::vector<i128> num(kN);
    i128 Z = 0;
    for (int t = 0; t < kN; ++t) {
        const i128 v = s.pc[r][t] * s.Q[r] - s.qc[r][t] * s.P[r];
        num[t] = v > 0 ? v : 0;
        Z += num[t];
    }
    std::vector<Frac> out(kN);
    for (int t = 0; t < kN; ++t) out[t] = Z > 0 ? fr(num[t], Z) : Frac{0, 1};
    return out;
}

struct Stream {
    std::vector<uint32_t> tok;
    Frac pr;
    bool hit = false;   /* native stream that ended in a reject at fork_row with token == x2 */
    bool operator<(const Stream &o) const { return tok < o.tok; }
};

static void enum_native(const Scenario &s, uint32_t r, std::vector<uint32_t> cur, Frac pr,
                        std::vector<Stream> &out) {
    if (pr.n == 0) return;
    if (r == s.K) { /* bonus row: a pure target draw */
        for (int b = 0; b < kN; ++b) {
            Stream st;
            st.tok = cur;
            st.tok.push_back(kBase + uint32_t(b));
            st.pr = fmul(pr, fr(s.pc[r][b], s.P[r]));
            out.push_back(st);
        }
        return;
    }
    const Frac a = accept_prob(s, r);
    if (a.n != a.d) { /* accept branch */
        Stream st;
        st.tok = cur;
        st.tok.push_back(s.drafts[r]);
        const Frac p2 = fmul(pr, a);
        std::vector<uint32_t> nx = st.tok;
        enum_native(s, r + 1u, nx, p2, out);
    }
    if (a.n != 0) { /* reject branch: residual draw, then the round stops */
        const Frac rej = fr(a.d - a.n, a.d);
        const auto rho = residual_probs(s, r);
        for (int t = 0; t < kN; ++t) {
            if (rho[t].n == 0) continue;
            Stream st;
            st.tok = cur;
            st.tok.push_back(kBase + uint32_t(t));
            st.pr = fmul(fmul(pr, rej), rho[t]);
            st.hit = (r == s.leaf_depth - 1u) && (kBase + uint32_t(t) == s.x2);
            out.push_back(st);
        }
    }
}

// ---- host state model -------------------------------------------------------------------
static uint64_t hmix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static uint64_t hcomb(uint64_t h, uint64_t v) { return hmix(h ^ (v + 0x9e3779b97f4a7c15ULL)); }

static std::vector<uint64_t> row_digests(const LeafPlan &p, const KeyRanges *leaf_anc_override) {
    std::vector<uint64_t> d(p.rows, 0);
    for (uint32_t r = 0; r < p.rows; ++r) {
        const KeyRanges anc = (leaf_anc_override && r == p.leaf_row) ? *leaf_anc_override
                                                                     : p.mark[r].ancestors;
        uint64_t h = 0x1234abcdULL;
        for (uint32_t a = 0; a < r; ++a)
            if (anc.contains(a)) h = hcomb(h, d[a]);
        h = hcomb(h, (uint64_t(p.mark[r].token) << 32) ^ p.mark[r].abs_pos);
        d[r] = h;
    }
    return d;
}
/* The invariant: a fork commit must equal the state a purely linear plan over the SAME
 * realized token sequence would produce.  Same digest rule, same positions, no fork. */
static std::vector<uint64_t> linear_replay(const LeafPlan &p,
                                           const std::vector<uint32_t> &tok) {
    if (tok.empty()) return {};
    LeafInput in;
    in.step_id = p.step_id;
    in.seq_id = p.seq_id;
    in.slot_index = p.slot_index;
    in.p0 = p.p0;
    in.emitted = p.emitted_before;
    in.anchor_token = tok[0];
    in.sp = p.sp;
    in.K = uint32_t(tok.size() - 1u);
    for (uint32_t r = 0; r < in.K; ++r) in.drafts[r] = tok[r + 1u];
    in.want_leaf = false;
    LeafPlan lin;
    if (build_leaf_plan(in, lin) != PlanError::Ok) return {};
    return row_digests(lin, nullptr);
}

// ---- plan builders ----------------------------------------------------------------------
static uint32_t g_eos = 0; /* EOS token for the scenarios; 0 disables the EOS check */

static LeafInput base_input(const Scenario &s, uint64_t seed, float temperature, bool leaf) {
    LeafInput in;
    in.step_id = 7;
    in.seq_id = 3;
    in.slot_index = 0;
    in.p0 = 40;
    in.emitted = 11;
    in.anchor_token = kBase + 5;
    in.sp.temperature = temperature;
    in.sp.top_p = 1.0f;
    in.sp.top_k = 0;
    in.sp.seed = seed;
    in.sp.max_tokens = 0;
    in.sp.eos_token_id = g_eos;
    in.K = s.K;
    for (uint32_t r = 0; r < s.K; ++r) in.drafts[r] = s.drafts[r];
    in.want_leaf = leaf;
    in.leaf_depth = s.leaf_depth;
    in.leaf_token = s.x2;
    return in;
}
static void fill_rows(const Scenario &s, const LeafPlan &p, std::vector<std::vector<double>> &store,
                      std::vector<const double *> &p_rows, std::vector<const double *> &q_rows) {
    store.assign(p.rows + s.K, std::vector<double>(kVocab, 0.0));
    size_t si = 0;
    for (uint32_t r = 0; r < p.chain_rows; ++r) {
        auto &v = store[si++];
        for (int t = 0; t < kN; ++t) v[kBase + uint32_t(t)] = double(s.pc[r][t]) / double(s.P[r]);
        p_rows.push_back(v.data());
    }
    if (p.has_leaf) {
        auto &v = store[si++];
        i128 tot = 0;
        for (i128 x : s.pleaf) tot += x;
        for (int t = 0; t < kN; ++t) v[kBase + uint32_t(t)] = double(s.pleaf[t]) / double(tot);
        p_rows.push_back(v.data());
    }
    for (uint32_t r = 0; r < s.K; ++r) {
        auto &v = store[si++];
        for (int t = 0; t < kN; ++t) v[kBase + uint32_t(t)] = double(s.qc[r][t]) / double(s.Q[r]);
        q_rows.push_back(v.data());
    }
}

// =========================================================================================
static void test_plan_shape() {
    section("1 plan shape, row ownership and explicit rejection of unsupported states");
    check(kSpecMaxRows == kSpecMaxDrafts + 1u, "V = K + 1 for a single slot");
    check(kSpecMaxRows == 513u && kSpecBatchRows == 576u, "mirrored row budgets");
    check(kCyclicMaxRows == 18u && kLocalDecRows == 6u && kWorldSize == 3u, "mirrored dispatch caps");
    check(kMaxBatchLogitsRows == 20u, "mirrored gather row cap");
    check(kHybridMaxRows == 16u, "mirrored hybrid row cap");
    const Scenario s = make_scenario();
    LeafPlan p;
    check(build_leaf_plan(base_input(s, 1, 0.7f, true), p) == PlanError::Ok, "leaf plan builds");
    check(p.rows == s.K + 2u, "rows = K + 2 (Y02 Frozen::rows)");
    check(p.leaf_row == s.K + 1u, "leaf row sits after the bonus row (Y02 Frozen::leaf_row)");
    check(p.fork_row == s.leaf_depth - 1u, "fork row = leaf depth - 1 (Y02 Frozen::parent_row)");
    check(p.fork_row < p.leaf_row, "parent precedes the leaf");
    check(p.bonus_row == s.K, "bonus row is the last chain row");
    check(p.chain_rows == s.K + 1u, "chain rows = K + 1");
    check(p.trunk_len == p.fork_row, "trunk ends at the fork row");
    check(p.mark[p.leaf_row].ancestors.count == 1 &&
          p.mark[p.leaf_row].ancestors.begin[0] == 0 &&
          p.mark[p.leaf_row].ancestors.end[0] == uint16_t(p.fork_row + 1u),
          "leaf attends trunk rows [0, fork_row] only");
    bool no_branch_a = true;
    for (uint32_t a = 0; a < p.rows; ++a)
        if (p.mark[a].branch == kBranchA && p.mark[p.leaf_row].ancestors.contains(a))
            no_branch_a = false;
    check(no_branch_a, "leaf never attends a branch A row");
    check(p.mark[p.leaf_row].in_chain == 0, "leaf row is outside the chain walk");
    check(p.mark[p.bonus_row].has_draft == 0, "bonus row carries no draft");
    check(p.mark[p.fork_row].has_draft == 1, "fork row carries a draft");
    check(p.mark[p.leaf_row].token == s.x2, "leaf row token is x2");
    check(p.mark[p.leaf_row].abs_pos == p.p0 + s.leaf_depth, "leaf row absolute position");

    LeafPlan q;
    LeafInput in = base_input(s, 1, 0.7f, false);
    check(build_leaf_plan(in, q) == PlanError::Ok, "no-leaf plan builds");
    check(q.rows == s.K + 1u && !q.has_leaf && q.leaf_row == kNoRow, "no-leaf plan is the chain");
    check(q.trunk_len == s.K, "no-leaf trunk is the whole chain");

    // explicit rejections
    in = base_input(s, 1, 0.7f, true); in.K = 0; in.want_leaf = true;
    check(build_leaf_plan(in, p) == PlanError::BadLeaf, "K = 0 with a leaf is rejected");
    in = base_input(s, 1, 0.7f, true); in.leaf_depth = 0;
    check(build_leaf_plan(in, p) == PlanError::BadLeaf, "leaf_depth = 0 is rejected");
    in = base_input(s, 1, 0.7f, true); in.leaf_depth = s.K + 1u;
    check(build_leaf_plan(in, p) == PlanError::BadLeaf, "leaf_depth > K is rejected");
    in = base_input(s, 1, 0.7f, true); in.leaf_token = s.drafts[s.leaf_depth - 1u];
    check(build_leaf_plan(in, p) == PlanError::BadLeaf, "x2 == x1 is rejected");
    in = base_input(s, 1, 0.7f, true); in.leaf_token = kVocab;
    check(build_leaf_plan(in, p) == PlanError::BadToken, "x2 >= kVocab is rejected");
    in = base_input(s, 1, 0.7f, true); in.drafts[0] = kVocab;
    check(build_leaf_plan(in, p) == PlanError::BadToken, "draft >= kVocab is rejected");
    in = base_input(s, 1, 0.7f, true); in.K = kSpecMaxDrafts; /* 512 + 2 = 514 > 513 */
    check(build_leaf_plan(in, p) == PlanError::TooManyRows, "K = 512 with a leaf exceeds kSpecMaxRows");
    in = base_input(s, 1, 0.7f, true); in.K = kSpecMaxDrafts - 1u; /* 511 + 2 = 513 */
    check(build_leaf_plan(in, p) == PlanError::Ok, "K = 511 with a leaf fits exactly");
    in = base_input(s, 1, 0.7f, true); in.p0 = kContextMax - 2u;
    check(build_leaf_plan(in, p) == PlanError::ContextLimit, "context limit is enforced");
    std::printf("  K=511+leaf -> 513 rows (fits); K=512+leaf -> 514 rows (rejected)\n");
}

// =========================================================================================
static void test_exact_enumeration() {
    section("2 exact finite probability enumeration (rational arithmetic, no sampling)");
    const Scenario s = make_scenario();
    std::vector<Stream> nat;
    enum_native(s, 0, {}, Frac{1, 1}, nat);

    Frac sum_nat{0, 1};
    for (auto &st : nat) sum_nat = fadd(sum_nat, st.pr);
    check(feq(sum_nat, Frac{1, 1}), "native law sums to exactly 1");
    std::printf("  native streams: %zu\n", nat.size());

    // leaf law: identical to native except that a hit stream gains one bonus token
    i128 pleaf_tot = 0;
    for (i128 x : s.pleaf) pleaf_tot += x;
    std::map<std::vector<uint32_t>, Frac> leaf;
    std::map<std::vector<uint32_t>, Frac> natmap;
    std::map<std::vector<uint32_t>, bool> hits;
    for (auto &st : nat) {
        natmap[st.tok] = st.pr;
        hits[st.tok] = st.hit;
        if (!st.hit) { leaf[st.tok] = st.pr; continue; }
        for (int b = 0; b < kN; ++b) {
            std::vector<uint32_t> k = st.tok;
            k.push_back(kBase + uint32_t(b));
            leaf[k] = fmul(st.pr, fr(s.pleaf[b], pleaf_tot));
        }
    }
    Frac sum_leaf{0, 1};
    for (auto &kv : leaf) sum_leaf = fadd(sum_leaf, kv.second);
    check(feq(sum_leaf, Frac{1, 1}), "leaf law sums to exactly 1");
    std::printf("  leaf streams:   %zu\n", leaf.size());

    // E1: the leaf's marginal over the first |s| tokens equals the native law, exactly.
    uint32_t bad_marginal = 0, bad_bonus = 0, bad_hitmass = 0;
    for (auto &kv : natmap) {
        const std::vector<uint32_t> &s0 = kv.first;
        Frac acc{0, 1};
        for (auto &lv : leaf) {
            if (lv.first.size() < s0.size()) continue;
            bool pre = true;
            for (size_t i = 0; i < s0.size(); ++i)
                if (lv.first[i] != s0[i]) { pre = false; break; }
            if (pre) acc = fadd(acc, lv.second);
        }
        if (!feq(acc, kv.second)) ++bad_marginal;
    }
    check(bad_marginal == 0u, "leaf marginal over the emitted prefix equals native, exactly");

    // E2: on a hit the appended token's law is exactly p(. | prefix, x2).
    for (auto &kv : natmap) {
        if (!hits[kv.first]) continue;
        Frac tot{0, 1};
        for (int b = 0; b < kN; ++b) {
            std::vector<uint32_t> k = kv.first;
            k.push_back(kBase + uint32_t(b));
            const Frac got = leaf.count(k) ? leaf[k] : Frac{0, 1};
            const Frac want = fmul(kv.second, fr(s.pleaf[b], pleaf_tot));
            if (!feq(got, want)) ++bad_bonus;
            tot = fadd(tot, got);
        }
        if (!feq(tot, kv.second)) ++bad_hitmass;
    }
    check(bad_bonus == 0u, "bonus token law is exactly p(. | prefix, x2) on every hit stream");
    check(bad_hitmass == 0u, "hit streams carry exactly the native probability mass");

    Frac hit_mass{0, 1};
    for (auto &kv : natmap)
        if (hits[kv.first]) hit_mass = fadd(hit_mass, kv.second);
    print_frac("P(reject at fork row AND corrected token == x2)", hit_mass);
    check(hit_mass.n > 0, "the scenario has a non-empty hit event");
    const Frac a1 = accept_prob(s, 1);
    print_frac("accept probability at the fork row", a1);
    const auto rho1 = residual_probs(s, 1);
    print_frac("residual mass at x2 given rejection", rho1[s.x2 - kBase]);
    const Frac a0 = accept_prob(s, 0);
    print_frac("accept probability at the row before the fork", a0);
    check(feq(hit_mass, fmul(fmul(a0, fr(a1.d - a1.n, a1.d)), rho1[s.x2 - kBase])),
          "hit mass equals reach * (1 - a) * rho, exactly");
}

// =========================================================================================
static void test_empirical_law() {
    section("3 sampling implementation matches the enumerated law");
    const Scenario s = make_scenario();
    LeafPlan p;
    check(build_leaf_plan(base_input(s, 1, 0.7f, true), p) == PlanError::Ok, "plan for sampling");
    std::vector<std::vector<double>> store;
    std::vector<const double *> p_rows, q_rows;
    fill_rows(s, p, store, p_rows, q_rows);

    std::vector<Stream> nat;
    enum_native(s, 0, {}, Frac{1, 1}, nat);
    std::map<std::vector<uint32_t>, double> exact;
    for (auto &st : nat) exact[st.tok] += fdbl(st.pr);

    const uint32_t N = 4000;
    std::map<std::vector<uint32_t>, uint32_t> cnt;
    uint32_t leaf_hits = 0, chain_ok = 0;
    for (uint32_t i = 0; i < N; ++i) {
        LeafPlan pi;
        LeafInput in = base_input(s, 1000u + i, 0.7f, true);
        if (build_leaf_plan(in, pi) != PlanError::Ok) { check(false, "plan rebuild"); return; }
        WalkOut w;
        const LawError e = walk_leaf(pi, p_rows, q_rows, false, size_t(s.K) * kVocab, w);
        if (e != LawError::Ok) { check(false, "walk error"); return; }
        std::vector<uint32_t> key(w.emitted.begin(), w.emitted.begin() + w.chain_emitted);
        ++cnt[key];
        if (w.leaf_used) ++leaf_hits;
        /* the leaf must never perturb the tokens it does emit */
        LeafPlan pn;
        LeafInput inn = base_input(s, 1000u + i, 0.7f, false);
        if (build_leaf_plan(inn, pn) != PlanError::Ok) { check(false, "native plan"); return; }
        WalkOut wn;
        if (walk_leaf(pn, p_rows, q_rows, false, size_t(s.K) * kVocab, wn) != LawError::Ok) {
            check(false, "native walk"); return;
        }
        bool same = wn.emitted.size() == w.chain_emitted;
        for (size_t k = 0; same && k < wn.emitted.size(); ++k)
            if (wn.emitted[k] != w.emitted[k]) same = false;
        if (same) ++chain_ok;
    }
    check(chain_ok == N, "leaf chain tokens are bit-identical to native on every round");
    double maxdev = 0.0;
    for (auto &kv : exact) {
        const double emp = double(cnt[kv.first]) / double(N);
        maxdev = std::max(maxdev, std::fabs(emp - kv.second));
    }
    std::printf("  rounds %u, max |empirical - exact| over %zu streams = %.5f (bound 0.030)\n",
                N, exact.size(), maxdev);
    check(maxdev < 0.030, "empirical frequencies match the exact law within the stated bound");
    std::printf("  leaf hits observed: %u / %u\n", leaf_hits, N);
    check(leaf_hits > 0u, "the leaf fired in the sampled stream");
}

// =========================================================================================
static void test_greedy_and_onehot() {
    section("4 greedy and one-hot modes stay valid");
    const Scenario s = make_scenario();
    std::vector<std::vector<double>> store;
    std::vector<const double *> p_rows, q_rows;

    // greedy: no RNG at all, so leaf and native must agree token for token
    {
        LeafPlan p, pn;
        check(build_leaf_plan(base_input(s, 5, 0.0f, true), p) == PlanError::Ok, "greedy leaf plan");
        check(build_leaf_plan(base_input(s, 5, 0.0f, false), pn) == PlanError::Ok, "greedy native");
        fill_rows(s, p, store, p_rows, q_rows);
        WalkOut w, wn;
        check(walk_leaf(p, p_rows, q_rows, false, 0, w) == LawError::Ok, "greedy leaf walk");
        check(walk_leaf(pn, p_rows, q_rows, false, 0, wn) == LawError::Ok, "greedy native walk");
        check(w.mode == SpecVerifyMode::Greedy, "greedy mode selected");
        check(w.chain_emitted == wn.emitted.size(), "greedy chain length matches native");
        bool same = w.chain_emitted == wn.emitted.size();
        for (size_t k = 0; same && k < wn.emitted.size(); ++k)
            if (wn.emitted[k] != w.emitted[k]) same = false;
        check(same, "greedy chain tokens identical to native");
        if (w.leaf_used) {
            uint32_t best = 0;
            double bv = -1.0;
            for (uint32_t t = 0; t < kVocab; ++t)
                if (p_rows[p.leaf_row][t] > bv) { bv = p_rows[p.leaf_row][t]; best = t; }
            check(w.leaf_bonus == best, "greedy bonus is the leaf row argmax");
        }
        std::printf("  greedy: native %zu tokens, leaf %zu tokens, leaf_used=%d\n",
                    wn.emitted.size(), w.emitted.size(), int(w.leaf_used));
    }
    // one-hot: sample-and-match, still no q
    {
        LeafPlan p;
        check(build_leaf_plan(base_input(s, 9, 0.7f, true), p) == PlanError::Ok, "one-hot plan");
        WalkOut w;
        check(walk_leaf(p, p_rows, q_rows, true, 0, w) == LawError::Ok, "one-hot walk");
        check(w.mode == SpecVerifyMode::OneHot, "one-hot mode selected");
        std::printf("  one-hot: %zu tokens, leaf_used=%d\n", w.emitted.size(), int(w.leaf_used));
    }
    // greedy with a real leaf hit: the fork row rejects and the target argmax equals x2
    {
        LeafPlan p;
        check(build_leaf_plan(base_input(s, 77, 0.0f, true), p) == PlanError::Ok,
              "greedy leaf plan");
        std::vector<std::vector<double>> gs(p.rows, std::vector<double>(kVocab, 0.0));
        std::vector<const double *> gp;
        gs[0][kBase + 1] = 1.0;  /* row 0 argmax == drafts[0]  -> accept */
        gs[1][s.x2] = 1.0;       /* fork row argmax == x2      -> reject, corrected == x2 */
        gs[2][kBase + 3] = 1.0;  /* bonus row, unreachable here */
        gs[3][kBase + 4] = 1.0;  /* leaf row argmax             -> the bonus */
        for (uint32_t r = 0; r < p.rows; ++r) gp.push_back(gs[r].data());
        std::vector<const double *> gq;
        WalkOut w;
        check(walk_leaf(p, gp, gq, false, 0, w) == LawError::Ok, "greedy leaf walk");
        check(w.mode == SpecVerifyMode::Greedy, "greedy mode selected");
        check(w.rejected && w.reject_row == p.fork_row, "greedy rejects at the fork row");
        check(w.leaf_used, "greedy leaf fires when the corrected token equals x2");
        check(w.emitted.size() == 3u && w.emitted[2] == kBase + 4,
              "greedy bonus is the leaf row argmax");
        const CommitMap m = build_commit_map(p, w);
        check(verify_commit_map(p, m), "greedy leaf commit map verifies");
        check(m.keep[p.leaf_row] == 1 && m.predecessor_row == p.leaf_row,
              "greedy leaf commit adopts the leaf row");
        std::printf("  greedy leaf hit: emitted %zu tokens, bonus %u\n", w.emitted.size(),
                    w.leaf_bonus);
    }
    // mixed modes: verify mode is chosen per sequence, exactly as production does it
    {
        LeafPlan pg, ps;
        check(build_leaf_plan(base_input(s, 5, 0.0f, true), pg) == PlanError::Ok, "mixed greedy");
        check(build_leaf_plan(base_input(s, 5, 0.7f, true), ps) == PlanError::Ok, "mixed sampled");
        WalkOut wg, ws;
        std::vector<const double *> gq;
        check(walk_leaf(pg, p_rows, gq, false, 0, wg) == LawError::Ok, "mixed greedy walk");
        check(walk_leaf(ps, p_rows, q_rows, false, size_t(s.K) * kVocab, ws) == LawError::Ok,
              "mixed sampled walk");
        check(wg.mode == SpecVerifyMode::Greedy && ws.mode == SpecVerifyMode::Lossless,
              "one step carries two sequences with different verify modes");
        std::printf("  mixed: greedy=%d sampled=%d in the same step\n", int(wg.mode),
                    int(ws.mode));
    }
    // missing q must fail closed, never silently fall back
    {
        LeafPlan p;
        check(build_leaf_plan(base_input(s, 9, 0.7f, true), p) == PlanError::Ok, "missing-q plan");
        WalkOut w;
        const LawError e = walk_leaf(p, p_rows, q_rows, false, 0, w);
        check(e == LawError::Missing && w.mode == SpecVerifyMode::Missing,
              "missing q fails closed with LawError::Missing");
    }
}

// =========================================================================================
static void test_differential_state() {
    section("5 differential: fork commit and rollback against a linear chain replay");
    const Scenario s = make_scenario();
    std::vector<std::vector<double>> store;
    std::vector<const double *> p_rows, q_rows;
    LeafPlan p0;
    check(build_leaf_plan(base_input(s, 1, 0.7f, true), p0) == PlanError::Ok, "plan");
    fill_rows(s, p0, store, p_rows, q_rows);

    uint32_t rounds = 0, leaf_used = 0, state_ok = 0, map_ok = 0, gate_off_ok = 0;
    for (uint32_t i = 0; i < 240; ++i) {
        LeafPlan p, pn;
        if (build_leaf_plan(base_input(s, 5000u + i, 0.7f, true), p) != PlanError::Ok) continue;
        if (build_leaf_plan(base_input(s, 5000u + i, 0.7f, false), pn) != PlanError::Ok) continue;
        WalkOut w, wn;
        if (walk_leaf(p, p_rows, q_rows, false, size_t(s.K) * kVocab, w) != LawError::Ok) continue;
        if (walk_leaf(pn, p_rows, q_rows, false, size_t(s.K) * kVocab, wn) != LawError::Ok) continue;
        ++rounds;
        if (w.leaf_used) ++leaf_used;

        const CommitMap m = build_commit_map(p, w);
        if (verify_commit_map(p, m)) ++map_ok;

        /* the realized token sequence is the plan's committed input tokens */
        std::vector<uint32_t> realized;
        for (uint32_t d = 0; d < m.valid_rows; ++d) realized.push_back(m.ngram_tokens[d]);
        const auto fork_dig = row_digests(p, nullptr);
        std::vector<uint64_t> committed;
        for (uint32_t d = 0; d < m.valid_rows; ++d) committed.push_back(fork_dig[m.keep_rows[d]]);
        const auto replay = linear_replay(p, realized);
        bool ok = committed.size() == replay.size();
        for (size_t k = 0; ok && k < replay.size(); ++k)
            if (committed[k] != replay[k]) ok = false;
        /* a leaf row may only be committed when the leaf actually fired */
        if (p.has_leaf && m.keep[p.leaf_row] && !w.leaf_used) ok = false;
        if (ok) ++state_ok;

        /* gate off must reproduce the native round exactly; on a hit the fork must add
         * exactly one committed row, the leaf row, and nothing else. */
        const CommitMap mn = build_commit_map(pn, wn);
        bool same = true;
        if (!w.leaf_used) {
            /* the fork plan always carries one extra row, so only the COMMITTED state may be
             * compared; the unused leaf row must be rolled back, never kept */
            same = m.valid_rows == mn.valid_rows && m.emitted_count == mn.emitted_count &&
                   m.keep[p.leaf_row] == 0;
        } else {
            same = m.valid_rows == mn.valid_rows + 1u &&
                   m.keep_rows[m.valid_rows - 1u] == uint16_t(p.leaf_row) &&
                   m.emitted_count == mn.emitted_count + 1u;
        }
        for (uint32_t d = 0; same && d < mn.valid_rows && d < m.valid_rows; ++d)
            if (m.ngram_tokens[d] != mn.ngram_tokens[d]) same = false;
        if (same) ++gate_off_ok;
    }
    std::printf("  rounds %u, leaf fired %u, commit map verified %u, state replay matched %u, "
                "gate-off identical %u\n", rounds, leaf_used, map_ok, state_ok, gate_off_ok);
    check(rounds == 240u, "all differential rounds ran");
    check(map_ok == rounds, "every commit map passes verify_commit_map");
    check(state_ok == rounds, "fork commit state equals a linear chain replay");
    check(gate_off_ok == rounds, "gate off reproduces the native round exactly");
    check(leaf_used > 0u, "the differential exercised a real leaf commit");

    // journal bound: production clamps the restore span at kWindow
    {
        LeafPlan big;
        LeafInput in = base_input(s, 1, 0.7f, false);
        in.K = 300;
        for (uint32_t r = 0; r < in.K; ++r) in.drafts[r] = kBase + (r % kN);
        const PlanError pe = build_leaf_plan(in, big);
        check(pe == PlanError::Ok, "long chain plan builds");
        WalkOut w;
        w.keep_chain_rows = 5;
        w.chain_emitted = 5;
        w.emitted.assign(5, kBase);
        const CommitMap m = build_commit_map(big, w);
        const uint32_t rejected_trunk = big.trunk_len - 5u + 1u;
        check(rejected_trunk == 296u, "rejected trunk length is 296");
        check(m.ring_restore_count == 128u, "restore span is clamped to kWindow = 128");
        check(m.ring_restore_count == journal_restore_count(rejected_trunk),
              "code uses the production clamp");
        check(m.ring_restore_count != rejected_trunk,
              "an unclamped restore would differ (negative control)");
        std::printf("  journal: rejected trunk %u -> restore %u (unclamped would be %u)\n",
                    rejected_trunk, m.ring_restore_count, rejected_trunk);
    }
}

// =========================================================================================
static void test_counterexamples() {
    section("6 counterexamples: each mutated law, journal, prefix, seed or gate must differ");
    const Scenario s = make_scenario();
    std::vector<std::vector<double>> store;
    std::vector<const double *> p_rows, q_rows;
    LeafPlan p0;
    check(build_leaf_plan(base_input(s, 1, 0.7f, true), p0) == PlanError::Ok, "plan");
    fill_rows(s, p0, store, p_rows, q_rows);

    auto run = [&](const LawToggles &tg, float temp, uint32_t eos, std::string &sig) {
        sig.clear();
        g_eos = eos;
        for (uint32_t i = 0; i < 40; ++i) {
            LeafPlan p;
            if (build_leaf_plan(base_input(s, 9000u + i, temp, true), p) != PlanError::Ok) {
                sig += "PLANFAIL";
                return;
            }
            WalkOut w;
            const LawError e = walk_leaf(p, p_rows, q_rows, false, size_t(s.K) * kVocab, w, tg);
            if (e != LawError::Ok) { sig += std::string("ERR:") + law_error_name(e); return; }
            for (uint32_t t : w.emitted) { sig += std::to_string(t); sig += ','; }
            sig += w.leaf_used ? "|L" : "|n";
            sig += ';';
        }
    };

    struct Case { const char *name; LawToggles tg; float temp; uint32_t eos; bool must_differ; };
    const Case cases[] = {
        {"q row off by one", LawToggles{.q_off_by_one = true}, 0.7f, 0u, true},
        {"residual without the max(.,0) clamp", LawToggles{.no_residual_clamp = true}, 0.7f, 0u, true},
        {"bonus row decided by r+1 < count (sampled)", LawToggles{.bonus_by_count = true}, 0.7f, 0u, true},
        {"leaf bonus shares the fork row RNG", LawToggles{.leaf_shares_rng = true}, 0.7f, 0u, true},
        {"leaf bonus appended after an EOS corrected token", LawToggles{.leaf_skips_eos = true}, 0.7f, kBase + 0, true},
        {"mode gate fed the plan row count", LawToggles{.mode_gate_plan_rows = true}, 0.7f, 0u, true},
        {"in-loop EOS check on the bonus row (non-observable)", LawToggles{.bonus_in_loop_eos = true}, 0.7f, kBase + 3, false},
    };
    for (const auto &c : cases) {
        std::string base, mut;
        run({}, c.temp, c.eos, base);
        run(c.tg, c.temp, c.eos, mut);
        const bool differs = base != mut;
        check(differs == c.must_differ, c.name);
        std::printf("  %-52s %s\n", c.name,
                    c.must_differ ? (differs ? "differs (counterexample holds)"
                                             : "IDENTICAL (counterexample FAILED)")
                                  : (differs ? "DIFFERS (expected no observable change)"
                                             : "no observable change, as documented"));
    }
    g_eos = 0;

    // Greedy count mutation.  Feeding the PLAN row count to greedy_commit_count makes the
    // bonus row a draft row, so whatever sits past pending_drafts decides whether the LEAF
    // row is walked as a chain continuation.  Force that read to succeed to expose it.
    {
        /* A greedy scenario in which every draft is accepted, so the walk reaches the bonus
         * row and the mutation can act on it. */
        LeafPlan pg;
        LeafInput ing = base_input(s, 4242, 0.0f, true);
        ing.drafts[s.K] = kBase + 3; /* what an out-of-range read past pending_drafts returns */
        check(build_leaf_plan(ing, pg) == PlanError::Ok, "greedy count-mutation plan");
        std::vector<std::vector<double>> gstore(pg.rows, std::vector<double>(kVocab, 0.0));
        std::vector<const double *> gp;
        const uint32_t pick[4] = {kBase + 1, kBase + 2, kBase + 3, kBase + 4};
        for (uint32_t r = 0; r < pg.rows; ++r) {
            gstore[r][pick[r]] = 1.0; /* one-hot: argmax is exactly the draft */
            gp.push_back(gstore[r].data());
        }
        std::vector<const double *> gq;
        WalkOut wb, wm;
        LawToggles tg{};
        tg.bonus_by_count = true;
        check(walk_leaf(pg, gp, gq, false, 0, wb) == LawError::Ok, "greedy baseline");
        check(walk_leaf(pg, gp, gq, false, 0, wm, tg) == LawError::Ok, "greedy mutated");
        std::printf("  greedy bonus_by_count with a readable out-of-range draft: baseline %zu "
                    "tokens, mutated %zu tokens, mutated leaf_used=%d\n",
                    wb.emitted.size(), wm.emitted.size(), int(wm.leaf_used));
        check(wb.emitted.size() == 3u, "the correct greedy walk stops at the bonus row");
        check(wm.emitted.size() == 4u && wm.emitted[3] == pick[3],
              "greedy count mutation emits the leaf row's argmax unconditionally");
        check(!wb.leaf_used, "the correct greedy walk does not use the leaf here");
    }

    // The bonus-row in-loop EOS toggle changes only the reported stop flag, never the tokens.
    {
        g_eos = kBase + 3;
        uint32_t found = 0;
        for (uint32_t i = 0; i < 600u && !found; ++i) {
            LeafPlan p;
            if (build_leaf_plan(base_input(s, 9000u + i, 0.7f, true), p) != PlanError::Ok) continue;
            WalkOut wb, wm;
            LawToggles tg{};
            tg.bonus_in_loop_eos = true;
            if (walk_leaf(p, p_rows, q_rows, false, size_t(s.K) * kVocab, wb) != LawError::Ok)
                continue;
            if (walk_leaf(p, p_rows, q_rows, false, size_t(s.K) * kVocab, wm, tg) != LawError::Ok)
                continue;
            if (wb.eos_stop == wm.eos_stop) continue;
            check(wb.emitted == wm.emitted, "the bonus-row EOS check leaves the tokens unchanged");
            ++found;
        }
        check(found == 1u, "the bonus-row EOS toggle is live and changes only the stop flag");
        std::printf("  bonus-row in-loop EOS: changes the reported stop flag, not the tokens\n");
        g_eos = 0;
    }

    // prefix counterexample: a leaf that may attend branch A rows is a different distribution
    {
        LeafPlan p;
        check(build_leaf_plan(base_input(s, 1, 0.7f, true), p) == PlanError::Ok, "plan");
        const auto good = row_digests(p, nullptr);
        KeyRanges bad = p.mark[p.leaf_row].ancestors;
        bad.count = 2;
        bad.begin[1] = uint16_t(p.fork_row + 1u);
        bad.end[1] = uint16_t(p.leaf_row);
        const auto evil = row_digests(p, &bad);
        check(good[p.leaf_row] != evil[p.leaf_row],
              "a leaf attending branch A rows has a different context digest");
        LeafPlan mut = p;
        mut.mark[p.leaf_row].ancestors = bad;
        check(validate_leaf_plan(mut) == PlanError::BadAncestors,
              "validate_leaf_plan rejects the leaked-ancestor leaf");
        std::printf("  prefix: correct leaf digest %016llx, leaked %016llx\n",
                    (unsigned long long)good[p.leaf_row], (unsigned long long)evil[p.leaf_row]);
    }

    // seed counterexample: a chunk-local seed breaks chunk invariance
    {
        uint32_t differ = 0;
        for (uint32_t i = 0; i < 60; ++i) {
            const uint64_t a = verify_row_seed(1234u, 7u, 3u, 11u + 2u);
            const uint64_t b = verify_row_seed(1234u, 7u, 3u, 11u + 0u);
            if (a != b) ++differ;
        }
        check(differ == 60u, "row seeds differ across absolute row indices");
        const uint64_t leaf_seed = verify_row_seed(1234u, 7u, 3u, 11u + 3u);
        bool distinct = true;
        for (uint32_t r = 0; r <= s.K; ++r)
            if (verify_row_seed(1234u, 7u, 3u, 11u + r) == leaf_seed) distinct = false;
        check(distinct, "the leaf bonus seed is distinct from every chain row seed");
    }
}

// =========================================================================================
static void test_dispatch() {
    section("7 dispatch: 16/17 row boundary, ownership and slot mapping");
    for (uint32_t g = 1; g <= 18; ++g) {
        if (!dispatch_cyclic_ok(g)) { check(false, "g <= 18 must allow the cyclic path"); break; }
    }
    check(dispatch_cyclic_ok(16u) && dispatch_cyclic_ok(17u) && dispatch_cyclic_ok(18u),
          "16, 17 and 18 rows all take the cyclic verify path");
    check(!dispatch_cyclic_ok(19u) && !dispatch_cyclic_ok(20u),
          "19 and 20 rows do not take the cyclic verify path");
    check(dispatch_max_owned(16u) == 6u && dispatch_max_owned(17u) == 6u &&
          dispatch_max_owned(18u) == 6u, "max owned rows per rank is 6 for 16/17/18");
    uint32_t bad_g = 0;
    for (uint32_t r0 = 0; r0 < 4; ++r0)
        for (uint32_t g = 1; g <= 18; ++g)
            if (!dispatch_ownership_consistent(r0, g)) ++bad_g;
    check(bad_g == 0u, "ownership is consistent for every r0 and g in 1..18");
    uint32_t bad_big = 0;
    for (uint32_t g = 19; g <= 20; ++g)
        if (dispatch_ownership_consistent(0, g)) ++bad_big;
    check(bad_big == 0u, "ownership is NOT consistent for g = 19 or 20 (would overflow local_dec[6])");
    std::printf("  16 -> 17 rows: 17 <= 18, max_owned 6, cyclic path available\n");
    std::printf("  18 rows + leaf = 19: g > 18, cyclic path unavailable, must use the plain gather\n");

    // a simulated exchange must reproduce the direct decision sequence
    for (uint32_t g : {16u, 17u, 18u}) {
        for (uint32_t r0 = 0; r0 < 3; ++r0) {
            std::vector<RowDecision> dec(g);
            for (uint32_t j = 0; j < g; ++j) dec[j] = {1000u + r0 * 100u + j, (j & 1u)};
            DispatchSim sim;
            sim.r0 = r0;
            sim.g = g;
            for (uint32_t me = 0; me < kWorldSize; ++me) sim.fill(me, dec);
            uint32_t wrong = 0, unreadable = 0;
            for (uint32_t j = 0; j < g; ++j) {
                RowDecision got{};
                if (!sim.read(j, got)) { ++unreadable; continue; }
                if (got.tok != dec[j].tok || got.flags != dec[j].flags) ++wrong;
            }
            check(wrong == 0u && unreadable == 0u, "correct ownership reproduces every decision");
        }
    }
    // negative controls on the mapping
    for (uint32_t g : {16u, 17u, 18u}) {
        std::vector<RowDecision> dec(g);
        for (uint32_t j = 0; j < g; ++j) dec[j] = {1000u + j, (j & 1u)};
        LawToggles tg{};
        tg.owner_by_j = true;
        DispatchSim sim;
        sim.r0 = 1;
        sim.g = g;
        for (uint32_t me = 0; me < kWorldSize; ++me) sim.fill(me, dec);
        uint32_t wrong = 0;
        for (uint32_t j = 0; j < g; ++j) {
            RowDecision got{};
            if (sim.read(j, got, tg) && (got.tok != dec[j].tok || got.flags != dec[j].flags)) ++wrong;
        }
        check(wrong > 0u, "owner = j % 3 reads the wrong decision (negative control)");
        tg = LawToggles{};
        tg.idx_mod6 = true;
        for (uint32_t me = 0; me < kWorldSize; ++me) sim.fill(me, dec, tg);
        wrong = 0;
        for (uint32_t j = 0; j < g; ++j) {
            RowDecision got{};
            if (sim.read(j, got, tg) && (got.tok != dec[j].tok || got.flags != dec[j].flags)) ++wrong;
        }
        check(wrong > 0u, "slot = j % 6 reads the wrong decision (negative control)");
    }
}

// =========================================================================================
static void test_quantification() {
    section("8 when is one extra target row worth it (structural counts, never a time)");
    // Exact crossover: leaf at draft position j beats one more draft depth iff
    //   (1 - a_j) * rho_j  >  a_j * prod_{i=j+1..K+1} a_i
    // because reach(j) cancels on both sides.
    std::printf("  crossover: (1-a_j)*rho_j > a_j * prod_{i=j+1..K+1} a_i\n");
    std::printf("  with a uniform per-position accept a and leaf at the LAST draft position:\n");
    std::printf("    (1-a)*rho > a^2  ->  rho > a^2/(1-a)\n");
    for (double a : {0.5, 0.6, 0.7, 0.8, 0.9}) {
        const double need = a * a / (1.0 - a);
        std::printf("    a=%.2f needs rho > %.4f %s\n", a, need,
                    need > 1.0 ? "(impossible: rho <= 1)" : "(possible)");
    }
    {
        const double a = 0.8, need = a * a / (1.0 - a);
        check(need > 1.0, "at a = 0.8 no rho can make the leaf beat one more draft");
    }

    // The structural suppression: the residual law removes exactly the mass the drafter
    // over-weights, and x2 is the drafter's own runner-up.
    std::printf("  residual mass at x2 = max(p2 - q2, 0) / Z,  Z = 1 - sum min(p,q)\n");
    std::printf("  if q2 >= p2 the numerator is exactly zero and the leaf can never fire\n");
    {
        const double p[6] = {0.30, 0.25, 0.15, 0.12, 0.10, 0.08};
        const double rest_p = 1.0 - p[0] - p[1];
        bool any_fire = false, any_win = false, inflated_kills = true;
        std::printf("  two-parameter drafter: q1 = p1*(1+g1), q2 = p2*(1+g2), rest renormalised\n");
        std::printf("     g1     g2       a   reject      rho      hit  need rho>  verdict\n");
        for (double g1 : {0.2, 0.5, 1.0, 1.5, 2.0}) {
            for (double g2 : {-0.6, -0.5, -0.3, 0.0, 0.2}) {
                const double q0 = p[0] * (1.0 + g1), q1 = p[1] * (1.0 + g2);
                const double rest = 1.0 - q0 - q1;
                if (rest <= 0.0 || rest_p <= 0.0) continue;
                const double sc = rest / rest_p;
                const double q[6] = {q0, q1, p[2] * sc, p[3] * sc, p[4] * sc, p[5] * sc};
                const double a = std::min(1.0, p[0] / q[0]);
                double Z = 0.0, r2 = 0.0;
                for (int t = 0; t < 6; ++t) {
                    const double rv = std::max(p[t] - q[t], 0.0);
                    Z += rv;
                    if (t == 1) r2 = rv;
                }
                const double rho = Z > 0.0 ? r2 / Z : 0.0;
                const double hit = (1.0 - a) * rho;
                const double need = (1.0 - a) > 1e-12 ? a * a / (1.0 - a) : 1e30;
                const bool wins = (1.0 - a) > 1e-12 && rho > need;
                if (g2 >= 0.0 && rho != 0.0) inflated_kills = false;
                if (hit > 0.0) any_fire = true;
                if (wins) any_win = true;
                std::printf("  %5.2f %6.2f  %.4f  %.4f  %.4f  %.4f  %9.4f  %s\n",
                            g1, g2, a, 1.0 - a, rho, hit, need,
                            wins ? "LEAF WINS" : "extra draft wins");
            }
        }
        check(any_fire, "the firing regime (q1 > p1 and q2 < p2 together) exists on this grid");
        check(inflated_kills, "whenever q2 >= p2 the residual mass at x2 is exactly zero");
        std::printf("  any grid point where the leaf beats one more draft depth: %s\n",
                    any_win ? "yes (narrow: a <= ~0.4)" : "no");
    }
    // Structural cost of the extra row, from the mirrored constants.
    {
        LeafPlan p;
        const Scenario s = make_scenario();
        check(build_leaf_plan(base_input(s, 1, 0.7f, true), p) == PlanError::Ok, "plan");
        const LeafCost c = leaf_cost(p, 0.75, 0.25, 0.5);
        std::printf("  one extra target row: +%u target row, +%u drafter rows, +%u drafter "
                    "messages, +%u plan words\n",
                    c.target_rows, c.drafter_rows, c.drafter_messages, c.plan_words);
        std::printf("  row-scaled reduction payload +%llu elems (%llu B FP32)\n",
                    (unsigned long long)c.target_reduce_elems,
                    (unsigned long long)c.target_reduce_bytes_fp32);
        std::printf("  deferred full-vocab gather on a hit +%llu elems; wasted row fraction %.4f\n",
                    (unsigned long long)c.deferred_logit_elems, c.wasted_row_fraction);
        check(c.target_rows == 1u && c.drafter_rows == 0u && c.drafter_messages == 0u,
              "one target row, no drafter row, no drafter message");
        check(c.plan_words == 8u, "one plan row is 7 + 1 words");
        check(c.target_reduce_elems == uint64_t(kTargetRowScaledSites) * kHidden,
              "row-scaled payload is sites * kHidden");
        check(std::fabs(c.wasted_row_fraction - (1.0 - 0.75 * 0.25 * 0.5)) < 1e-12,
              "wasted fraction is 1 - reach*reject*rho");
        const LeafCost z = leaf_cost(p, 0.0, 0.0, 0.0);
        LeafPlan none;
        check(build_leaf_plan(base_input(s, 1, 0.7f, false), none) == PlanError::Ok, "no-leaf plan");
        const LeafCost zz = leaf_cost(none, 0.5, 0.5, 0.5);
        check(zz.target_rows == 0u && zz.plan_words == 0u && zz.target_reduce_elems == 0u,
              "gate off costs nothing at all");
        (void)z;
    }
    std::printf("  no timing, no arrival-based acceptance and no extrapolated performance "
                "is claimed anywhere in this file\n");
}

int main() {
    std::printf("Y05 leaf-as-bonus host check\n");
    test_plan_shape();
    test_exact_enumeration();
    test_empirical_law();
    test_greedy_and_onehot();
    test_differential_state();
    test_counterexamples();
    test_dispatch();
    test_quantification();
    std::printf("\n%s: %d checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
