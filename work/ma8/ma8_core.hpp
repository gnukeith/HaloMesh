// ma8_core.hpp — A8 causal branch-vs-chain optimizer: shapes, exact law math,
// verification walks, synthetic target/drafter laws and the causal policy.
//
// Host CPU only. No HIP, no device, no network, no engine edit, no model.
// Every mirrored engine constant and rule carries its reference-v8 line.
//
// Provenance (read-only inputs):
//   V = reference-v8/kernels
//   d92 = cycle/d92/single_fork_plan.hpp      (fork row layout; NOT re-planned here)
//   y05 = cycle/y05/y05_leaf_fork.hpp         (fork-row sample-and-match rule)
//   a107= cycle/a107/REPORT.md                (phase/row accounting, error-equivalence blocker)
#ifndef MA8_CORE_HPP
#define MA8_CORE_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace ma8 {

// ---------------------------------------------------------------------------
// Mirrored engine constants (V: runtime/src/runtime_internal.hpp)
// ---------------------------------------------------------------------------
constexpr uint32_t kSpecMaxDrafts = 512;     // :123
constexpr uint32_t kSpecMaxRows = 513;       // :124
constexpr uint32_t kSpecBatchRows = 576;     // :110
constexpr uint32_t kHybridMaxRows = 16;      // :86  kDspine2HybridMaxRows
constexpr uint32_t kMaxDraftBlock = 8;       // :102

static_assert(kSpecMaxRows == kSpecMaxDrafts + 1u);
static_assert(kSpecMaxRows <= kSpecBatchRows);
static_assert(kHybridMaxRows <= kSpecBatchRows);

// Study bounds. K is swept to 12 only inside the closed-form grid; every
// simulated regime uses K <= kMaxDraftBlock. No generator can wrap.
constexpr uint32_t kStudyVocab = 8;
constexpr uint32_t kStudyMaxK = 12;
static_assert(kStudyMaxK + 1u <= kSpecMaxRows);

// ---------------------------------------------------------------------------
// Deterministic helpers (V: forward.cpp:496 mix64; runtime_internal.hpp:375-380
// and math.cpp:190-199 Rng)
// ---------------------------------------------------------------------------
// V carries two splitmix64 variants and they are NOT interchangeable:
// forward.cpp:496 adds 0x9e3779b97f4a7c15 first, while dspine2.cpp:24 and
// spec.cpp:12 use the bare finalizer. Each seed below uses its own variant.
inline uint64_t fwd_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
inline uint64_t dspine_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform01() { return double(next() >> 11) * 0x1.0p-53; }
};
// forward.cpp:3139 — verify row seed: pure function of the ABSOLUTE plan row
// index r and the step id, never of the gather chunk.
inline uint64_t verify_row_seed(uint64_t sp_seed, uint64_t step_id, uint32_t seq_id,
                                uint32_t emitted_plus_row) {
    return fwd_mix64(sp_seed ^ (step_id * 0x9e3779b97f4a7c15ULL) ^ (uint64_t(seq_id) << 32) ^
                     uint64_t(emitted_plus_row) ^ 0xD1B54A32D192ED03ULL);
}
// dspine2.cpp:373-374 with the dspine2.cpp:24 mixer — drafter proposal RNG,
// keyed by step id, sequence and depth.
inline uint64_t draft_row_seed(uint64_t sp_seed, uint64_t step_id, uint32_t seq_id,
                               uint32_t emitted, uint32_t depth) {
    return dspine_mix64(sp_seed ^ (step_id * 0x9e3779b97f4a7c15ULL) ^ (uint64_t(seq_id) << 32) ^
                     (uint64_t(emitted) * 131u + 1000u + depth));
}
// math.cpp:674 shape — cumulative pick with the "last positive index" fallback.
inline uint32_t sample_distribution(const std::vector<double> &probs, Rng &rng) {
    double total = 0.0;
    for (double p : probs) total += p;
    if (!(total > 0.0)) return 0;
    double u = rng.uniform01() * total, acc = 0.0;
    uint32_t picked = 0, last = 0;
    bool found = false;
    for (uint32_t t = 0; t < probs.size(); ++t) {
        if (probs[t] > 0.0) last = t;
        acc += probs[t];
        if (!found && u < acc) { picked = t; found = true; }
    }
    return found ? picked : last;
}
// Argmax with the engine's tie rule (dspine2.cpp:334-335: equal score, lower id).
inline uint32_t argmax_id(const std::vector<double> &v) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < v.size(); ++i)
        if (v[i] > v[best] || (v[i] == v[best] && i < best)) best = i;
    return best;
}

// ---------------------------------------------------------------------------
// Shapes. A fork is d92's SingleForkPlan layout with lenB == 1; the chain is
// the production spec_verify_plan layout. Rows are NOT re-planned here.
// ---------------------------------------------------------------------------
enum class Kind : uint8_t { Chain, Fork };

struct Shape {
    Kind kind = Kind::Chain;
    uint32_t K = 0;  // draft rows; target rows V = K + 1 (spec.cpp:200-217)
    uint32_t j = 0;  // fork depth, 1..K-1 (Fork only)

    uint32_t rows() const { return K + 1u; }
    uint32_t shared_len() const { return (kind == Kind::Fork && j >= 1u) ? j - 1u : 0u; }
    uint32_t lenA() const { return kind == Kind::Fork ? K - j : 0u; }
    uint32_t lenB() const { return kind == Kind::Fork ? 1u : 0u; }
    uint32_t fork_row() const { return (kind == Kind::Fork && j >= 1u) ? j - 1u : UINT32_MAX; }
    uint32_t baseA() const { return j; }   // d92: branch[0].base_row = 1 + shared_len
    uint32_t baseB() const { return K; }   // d92: branch[1].base_row = baseA + lenA
    uint32_t leafA() const { return baseA() + lenA() - 1u; }
    uint32_t leafB() const { return baseB() + lenB() - 1u; }
    uint32_t leaf_depthA() const { return shared_len() + lenA(); }
    uint32_t leaf_depthB() const { return shared_len() + lenB(); }

    // d92 validate_single_fork_plan admissibility for the Fork case.
    bool valid() const {
        if (K > kStudyMaxK) return false;
        if (kind == Kind::Chain) return true;
        if (j < 1u || j > K - 1u) return false;             // lenA >= 1, shared >= 0
        if (lenA() < 1u || lenB() < 1u) return false;       // d92: both branches >= 1
        if (rows() != 1u + shared_len() + lenA() + lenB()) return false;
        if (fork_row() != shared_len()) return false;
        if (baseA() != 1u + shared_len()) return false;
        if (baseB() != baseA() + lenA()) return false;
        if (leafA() != baseA() + lenA() - 1u) return false;
        if (leafB() != baseB() + lenB() - 1u) return false;
        return true;
    }
    bool operator==(const Shape &o) const { return kind == o.kind && K == o.K && j == o.j; }
};

inline Shape chain_shape(uint32_t K) { return Shape{Kind::Chain, K, 0u}; }
inline Shape fork_shape(uint32_t K, uint32_t j) { return Shape{Kind::Fork, K, j}; }

// Every admissible shape at a fixed row budget (the equal-target-shape set).
inline std::vector<Shape> shapes_at(uint32_t K) {
    std::vector<Shape> out;
    out.push_back(chain_shape(K));
    for (uint32_t j = 1; j + 1 <= K; ++j) out.push_back(fork_shape(K, j));
    return out;
}

// ---------------------------------------------------------------------------
// Exact law math. A[i] = chain continuation probability at depth i+1.
// D[i] = probability that the row at depth i+1 emits the drafter's runner-up, which is
// exactly the extra continuation a fork row buys there (x = drafted token, b = runner-up):
//   greedy      : D = 1[argmax p == b]
//   onehot      : D = p(b)
//   lossless-q  : D = (1 - min(1, p(x)/q(x))) * (p(b)-q(b))+ / sum_t (p(t)-q(t))+
// D is measured, never derived from a formula: the estimator counts the alt-hit event and
// the exact enumeration divides it by the reach probability.
// ---------------------------------------------------------------------------
struct Law {
    std::vector<double> A;  // index i -> depth i+1
    std::vector<double> D;  // index i -> depth i+1
};

inline double survival(const std::vector<double> &A, uint32_t upto) {  // P_upto
    double p = 1.0;
    for (uint32_t i = 0; i < upto && i < A.size(); ++i) p *= A[i];
    return p;
}
inline double chain_commits(const std::vector<double> &A, uint32_t K) {
    double c = 1.0, p = 1.0;
    for (uint32_t i = 0; i < K && i < A.size(); ++i) { p *= A[i]; c += p; }
    return c;
}
inline double fork_commits(const std::vector<double> &A, const std::vector<double> &D,
                           uint32_t K, uint32_t j) {
    // 1 + sum_{i<j} P_i + P_{j-1} * (1 + A_j * S_{alpha-1} + D_j), alpha = K - j
    double c = 1.0, p = 1.0;
    for (uint32_t i = 0; i + 1 < j && i < A.size(); ++i) { p *= A[i]; c += p; }
    const double Pj1 = p;                       // P_{j-1}
    double S = 1.0, q = 1.0;                    // S_{alpha-1}
    for (uint32_t d = j + 1; d <= K - 1 && d - 1 < A.size(); ++d) {
        q *= A[d - 1];
        S += q;
    }
    const double Aj = (j - 1 < A.size()) ? A[j - 1] : 0.0;
    const double Dj = (j - 1 < D.size()) ? D[j - 1] : 0.0;
    return c + Pj1 * (Aj * S + Dj);
}
// Closed form: fork_commits - chain_commits == P_{j-1} * D_j - P_K.
inline double fork_gain(const std::vector<double> &A, const std::vector<double> &D,
                        uint32_t K, uint32_t j) {
    return survival(A, j - 1) * ((j - 1 < D.size()) ? D[j - 1] : 0.0) - survival(A, K);
}
// Break-even: the fork wins iff D_j > prod_{l=j..K} A_l.
inline double break_even_rhs(const std::vector<double> &A, uint32_t K, uint32_t j) {
    double p = 1.0;
    for (uint32_t l = j; l <= K && l - 1 < A.size(); ++l) p *= A[l - 1];
    return p;
}

// Charged step cost. Equal V and equal drafter rows K on both arms, so the
// only difference is the fork's fractional overhead h.
struct Cost {
    double target_row = 1.0;   // one target verify row, in arbitrary time units
    double draft_row = 0.05;   // one drafter row
    double fork_overhead = 0.0;  // h: extra fraction of the whole step
    double step(const Shape &s) const {
        return (double(s.rows()) * target_row + double(s.K) * draft_row) *
               (1.0 + (s.kind == Kind::Fork ? fork_overhead : 0.0));
    }
};

// ---------------------------------------------------------------------------
// Exact rational arithmetic for the enumeration tests (i128, reduced).
// ---------------------------------------------------------------------------
using i128 = __int128;
struct Frac {
    i128 n = 0, d = 1;
};
inline i128 gcd128(i128 a, i128 b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b) { i128 t = a % b; a = b; b = t; }
    return a ? a : 1;
}
inline Frac fr(i128 n, i128 d) {
    if (d < 0) { n = -n; d = -d; }
    if (n == 0) return Frac{0, 1};
    const i128 g = gcd128(n, d);
    return Frac{n / g, d / g};
}
inline Frac fadd(Frac a, Frac b) { return fr(a.n * b.d + b.n * a.d, a.d * b.d); }
inline Frac fsub(Frac a, Frac b) { return fr(a.n * b.d - b.n * a.d, a.d * b.d); }
inline Frac fmul(Frac a, Frac b) { return fr(a.n * b.n, a.d * b.d); }
inline bool feq(Frac a, Frac b) { return a.n * b.d == b.n * a.d; }
inline double fdbl(Frac a) { return double(a.n) / double(a.d); }
inline bool fpositive(Frac a) { return a.n > 0; }

// ---------------------------------------------------------------------------
// Synthetic target / drafter laws.
// ---------------------------------------------------------------------------
struct Params {
    std::string name;
    uint32_t vocab = kStudyVocab;
    double h = 0.8;        // greedy: P(argmax p == drafter top-1)
    double g = 0.1;        // greedy: P(argmax p == drafter runner-up)
    double m_top = 0.55;   // target mass on its own argmax
    double m_sec = 0.25;   // target mass on its own runner-up
    double beta_q = 6.0;   // drafter concentration
    double q_floor = 0.0;  // extra mass the drafter puts on its runner-up
    bool adversarial = false;  // target never picks a drafter token
};

struct Ctx {                       // ancestor token path of a plan row
    std::vector<uint32_t> toks;
    uint64_t hash() const {
        uint64_t h = 0x243f6a8885a308d3ULL;
        for (uint32_t t : toks) h = fwd_mix64(h ^ (uint64_t(t) + 0x9e3779b97f4a7c15ULL));
        return h;
    }
};

struct Model {
    Params p;
    // Drafter distribution at a context (its own top-1 / runner-up / probs).
    void drafter(const Ctx &c, std::vector<double> &q, uint32_t &top1, uint32_t &top2,
                 double &rho, double &nu) const {
        const uint32_t n = p.vocab;
        q.assign(n, 0.0);
        const uint64_t H = c.hash();
        double mx = -1e300;
        std::vector<double> s(n);
        for (uint32_t v = 0; v < n; ++v) {
            const uint64_t hv = fwd_mix64(H + 7919ull * (uint64_t(v) + 1u));
            s[v] = double(hv >> 11) * 0x1.0p-53;
            if (s[v] > mx) mx = s[v];
        }
        double z = 0.0;
        for (uint32_t v = 0; v < n; ++v) { q[v] = std::exp(p.beta_q * (s[v] - mx)); z += q[v]; }
        for (uint32_t v = 0; v < n; ++v) q[v] /= z;
        top1 = argmax_id(q);
        top2 = top1;
        double second = -1.0;
        for (uint32_t v = 0; v < n; ++v)
            if (v != top1 && q[v] > second) { second = q[v]; top2 = v; }
        rho = q[top1];
        nu = q[top2];
        if (p.q_floor > 0.0) {   // drafter deliberately under-weights its runner-up
            const double move = std::min(p.q_floor, rho * 0.9);
            q[top1] -= move;
            q[top2] += move;
            rho = q[top1];
            nu = q[top2];
        }
    }
    // Target distribution at a context. The winner class is hash-driven so the
    // per-depth agreement rates are exactly (h, g) across contexts.
    void target(const Ctx &c, const std::vector<double> &q, uint32_t top1, uint32_t top2,
                std::vector<double> &out) const {
        const uint32_t n = p.vocab;
        out.assign(n, 0.0);
        const uint64_t H = fwd_mix64(c.hash() ^ 0x5be0cd19137e2179ULL);
        const double u = double(H >> 11) * 0x1.0p-53;
        uint32_t winner = top1;
        if (p.adversarial) {
            // never a drafter token: pick the best non-drafter candidate
            winner = top1;
            double bestv = -1.0;
            for (uint32_t v = 0; v < n; ++v)
                if (v != top1 && v != top2 && q[v] > bestv) { bestv = q[v]; winner = v; }
        } else if (u < p.h) {
            winner = top1;
        } else if (u < p.h + p.g) {
            winner = top2;
        } else {
            winner = top1;
            double bestv = -1.0;
            for (uint32_t v = 0; v < n; ++v)
                if (v != top1 && v != top2 && q[v] > bestv) { bestv = q[v]; winner = v; }
        }
        uint32_t second = winner;
        double bestv = -1.0;
        for (uint32_t v = 0; v < n; ++v)
            if (v != winner && q[v] > bestv) { bestv = q[v]; second = v; }
        const uint32_t rest = n - 2u;
        const double each = rest ? (1.0 - p.m_top - p.m_sec) / double(rest) : 0.0;
        out[winner] = p.m_top;
        out[second] = p.m_sec;
        for (uint32_t v = 0; v < n; ++v)
            if (v != winner && v != second) out[v] = each;
        double z = 0.0;
        for (double x : out) z += x;
        for (double &x : out) x /= z;
    }
};

enum class Mode : uint8_t { Greedy, OneHot, LosslessQ };

// ---------------------------------------------------------------------------
// Proposal: frozen before the target sees any continuation.
// ---------------------------------------------------------------------------
struct Proposal {
    Shape shape;
    std::vector<uint32_t> x;   // drafter top-1 path, index i -> depth i+1
    std::vector<uint32_t> b;   // drafter runner-up, index i -> depth i+1
    std::vector<double> rho;   // drafter prob of x
    std::vector<double> nu;    // drafter prob of b
    std::vector<double> qrow;  // full drafter row (LosslessQ only), flat n*depths
    uint32_t vocab = kStudyVocab;
};

struct WalkResult {
    std::vector<uint32_t> emitted;
    uint32_t commits = 0;
    bool alt_hit = false;     // the fork row's emitted token was the runner-up
};

// Frozen proposal for a shape: the drafter walks its own top-1 path from the
// anchor and records its runner-up at every depth. Nothing here reads the target.
inline Proposal freeze_proposal(const Model &m, const Ctx &anchor, const Shape &s, Mode mode,
                                uint64_t seed, uint64_t step_id, uint32_t seq_id,
                                uint32_t emitted) {
    Proposal pr;
    pr.shape = s;
    pr.vocab = m.p.vocab;
    const uint32_t depth_max = (s.kind == Kind::Fork) ? s.K - 1u : s.K;  // A path depth
    std::vector<double> q;
    Ctx c = anchor;
    for (uint32_t d = 1; d <= depth_max; ++d) {
        uint32_t t1, t2;
        double rho, nu;
        m.drafter(c, q, t1, t2, rho, nu);
        uint32_t tok = t1;
        if (mode == Mode::LosslessQ) {
            Rng r(draft_row_seed(seed, step_id, seq_id, emitted, d));
            tok = sample_distribution(q, r);
            // runner-up of q excluding the sampled token
            t2 = tok;
            double bestv = -1.0;
            for (uint32_t v = 0; v < m.p.vocab; ++v)
                if (v != tok && q[v] > bestv) { bestv = q[v]; t2 = v; }
            rho = q[tok];
            nu = q[t2];
        }
        pr.x.push_back(tok);
        pr.b.push_back(t2);
        pr.rho.push_back(rho);
        pr.nu.push_back(nu);
        if (mode == Mode::LosslessQ)
            for (double v : q) pr.qrow.push_back(v);
        c.toks.push_back(tok);
    }
    return pr;
}

} // namespace ma8
#endif // MA8_CORE_HPP
