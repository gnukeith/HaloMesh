// D270 portable workload + proposal adapter (shared by d270 executable and A/D268).
// No V execution here; target arithmetic is support-exact and checked bit-for-bit
// against extracted V math/ngram/plan slices in d270.cpp.
#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace d270 {

static constexpr uint32_t VOCAB = 129280;
static constexpr uint32_t SUP = 8;
static constexpr uint32_t MAXD = 8;
static constexpr uint32_t kTreeMaxRows = 16; // attention.hip:385-386 m<=16, n-tree_start<=16

static inline uint64_t mix(uint64_t x) { // splitmix64 (V spec/fwd mix w/ gamma)
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline uint64_t h64(uint64_t a, uint64_t b) { return mix(a ^ (b * 0x9e3779b97f4a7c15ULL)); }
static inline double u01(uint64_t h) { return double(h >> 11) * 0x1.0p-53; }

enum class Family : uint8_t { Edit = 0, Code = 1, Reason = 2, Prose = 3 };
static constexpr int NFAM = 4;
static inline const char *fam_name(Family f) {
    static const char *n[] = {"edit", "code", "reason", "prose"};
    return n[int(f)];
}
enum class Arm : uint8_t { Ord = 0, Suffix, K2, K3, TC2, TC3, Tree4, Tree8, Tree16 };
static inline const char *arm_name(Arm a) {
    static const char *n[] = {"ord", "suffix", "k2", "k3", "tc2", "tc3",
                              "tree4", "tree8", "tree16"};
    return n[int(a)];
}
static inline bool is_tree(Arm a) { return a == Arm::Tree4 || a == Arm::Tree8 || a == Arm::Tree16; }
static inline uint32_t arm_rows(Arm a) {
    switch (a) {
    case Arm::Ord: return 1;
    case Arm::Suffix: return 4;
    case Arm::K2: return 3;
    case Arm::K3: return 4;
    case Arm::TC2: return 3;
    case Arm::TC3: return 4;
    case Arm::Tree4: return 4;
    case Arm::Tree8: return 8;
    case Arm::Tree16: return 16;
    }
    return 1;
}
static inline bool arm_learned(Arm a) { // dspine2 proposal packet (not suffix, not ord)
    return a != Arm::Ord && a != Arm::Suffix;
}
static inline bool arm_qchain(Arm a) { return a == Arm::K2 || a == Arm::K3 || a == Arm::TC2 || a == Arm::TC3; }

struct Range { double lo, hi; };
struct ParamSpec {
    const char *name;
    uint32_t motif_lo, motif_hi;
    Range g1, g2x, g3x, spread, qtemp, qnoise;
};
// explicit frozen ranges (also written to frozen.txt)
static constexpr ParamSpec kSpec[NFAM] = {
    {"edit",   6,  24, {2.6,4.5}, {0.5,1.8}, {1.2,4.0}, {0.2,2.5}, {0.85,1.15}, {0.10,0.50}},
    {"code", 200, 256, {0.25,0.70},{0.02,0.08},{0.15,0.50},{0.2,2.0},{3.00,6.00}, {0.00,0.10}},
    {"reason", 6, 16, {1.2,2.2}, {0.4,1.0}, {1.0,2.5}, {0.3,2.0}, {0.80,1.15}, {0.10,0.50}},
    {"prose",  5, 12, {0.8,1.6}, {0.25,0.8},{0.6,2.0}, {0.3,2.0}, {0.70,1.15}, {0.20,0.70}},
};
static inline double drange(Range r, uint64_t h) {
    return r.lo + (r.hi - r.lo) * u01(h);
}

struct TaskCtx {
    Family fam;
    uint64_t seed;
    ParamSpec ps;
    uint32_t motif_len;
    double g1, g2x, g3x, spread, qtemp, qnoise;
    std::array<uint32_t, 16> pal{};
    std::array<uint32_t, 256> motif{};
    uint32_t palette_n = 16;
};

static inline TaskCtx make_task(Family f, uint64_t seed) {
    TaskCtx t{};
    t.fam = f;
    t.seed = seed;
    t.ps = kSpec[int(f)];
    uint64_t h = mix(seed ^ (uint64_t(int(f) + 1) * 0xD1B54A32D192ED03ULL));
    t.motif_len = t.ps.motif_lo + uint32_t(h % (t.ps.motif_hi - t.ps.motif_lo + 1));
    h = mix(h);
    t.g1 = drange(t.ps.g1, mix(h + 1));
    t.g2x = drange(t.ps.g2x, mix(h + 2));
    t.g3x = drange(t.ps.g3x, mix(h + 3));
    t.spread = drange(t.ps.spread, mix(h + 4));
    t.qtemp = drange(t.ps.qtemp, mix(h + 5));
    t.qnoise = drange(t.ps.qnoise, mix(h + 6));
    // 16 distinct palette tokens in [100, 120000), avoiding eos/bos/pad/0.
    for (uint32_t i = 0; i < 16; ++i) {
        uint32_t tok;
        for (uint32_t tries = 0;; ++tries) {
            tok = 100u + uint32_t(mix(h ^ (0xABCD0000ULL + i * 977u + tries * 13u)) % 119000u);
            bool dup = false;
            for (uint32_t j = 0; j < i; ++j) dup |= (t.pal[j] == tok);
            if (!dup) break;
        }
        t.pal[i] = tok;
    }
    for (uint32_t i = 0; i < t.motif_len; ++i)
        t.motif[i] = t.pal[mix(h ^ (0x55550000ULL + i)) % 16u];
    return t;
}

struct RowLaw {
    uint32_t ids[SUP]{};   // ascending token id (V summation order)
    float logit[SUP]{};    // floor everywhere else: -1000 (hot_cut maxv-18)
    double p[SUP]{};       // V build_distribution(top_k=0,top_p=1) on this row
    uint32_t phase, prev;
};

// Candidate rank order (rank0 top) + logits, then sort by token id.
static inline void row_ranked(const TaskCtx &t, uint32_t phase, uint32_t prev,
                              uint32_t out_ids[SUP], float out_logits[SUP]) {
    uint64_t base = h64(t.seed ^ (uint64_t(int(t.fam) + 1) * 0x9E3779B97F4A7C15ULL),
                        (uint64_t(phase) << 32) ^ prev ^ (0x1234ULL << 20));
    uint32_t ids[SUP]{};
    uint32_t top;
    if (t.fam == Family::Code)
        top = t.pal[h64(base, 0x111ULL) % 16u];
    else
        top = t.motif[phase % t.motif_len];
    ids[0] = top;
    // distinct alternatives from palette, deterministic; rank1/2/3..7
    for (uint32_t r = 1; r < SUP; ++r) {
        uint32_t tok;
        for (uint32_t tries = 0;; ++tries) {
            tok = t.pal[h64(base, 0x900ULL + r * 131u + tries * 17u) % 16u];
            bool dup = false;
            for (uint32_t j = 0; j < r; ++j) dup |= (ids[j] == tok);
            if (!dup) break;
        }
        ids[r] = tok;
    }
    float lg[SUP]{};
    lg[0] = 0.f;
    lg[1] = -float(t.g1);
    lg[2] = -float(t.g1 + t.g2x);
    for (uint32_t r = 3; r < SUP; ++r) {
        double u = u01(h64(base, 0x777ULL + r));
        lg[r] = -float(t.g1 + t.g2x + t.g3x + t.spread * u);
    }
    // sort ascending token id (insertion, SUP=8)
    uint32_t ord[SUP];
    for (uint32_t i = 0; i < SUP; ++i) ord[i] = i;
    for (uint32_t i = 1; i < SUP; ++i) {
        uint32_t k = ord[i];
        int j = int(i) - 1;
        while (j >= 0 && ids[ord[j]] > ids[k]) { ord[j + 1] = ord[j]; --j; }
        ord[j + 1] = k;
    }
    for (uint32_t i = 0; i < SUP; ++i) {
        out_ids[i] = ids[ord[i]];
        out_logits[i] = lg[ord[i]];
    }
}

// Exact V build_distribution full-path arithmetic over support (id order).
static inline RowLaw make_row(const TaskCtx &t, uint32_t phase, uint32_t prev) {
    RowLaw r{};
    r.phase = phase;
    r.prev = prev;
    row_ranked(t, phase, prev, r.ids, r.logit);
    double maxv = double(r.logit[0]);
    for (uint32_t i = 1; i < SUP; ++i) maxv = std::max(maxv, double(r.logit[i]));
    double e[SUP], sum = 0.0;
    for (uint32_t i = 0; i < SUP; ++i) {
        e[i] = std::exp(double(r.logit[i]) - maxv);
        sum += e[i];
    }
    double inv = 1.0 / sum;
    for (uint32_t i = 0; i < SUP; ++i) r.p[i] = e[i] * inv;
    return r;
}

// exact V sample_logits(temp,top_k=0,top_p=1) hot-set path on support.
static inline uint32_t sample_row(const RowLaw &r, uint64_t seed, uint64_t step,
                                  uint32_t seq, uint32_t emit, float temp = 1.f) {
    // filtered_rng = fwd_mix64(fwd_mix64(seed^step) ^ seq<<32 ^ emit)
    uint64_t key = mix(mix(seed ^ step) ^ (uint64_t(seq) << 32) ^ emit);
    uint64_t state = key ? key : 0x9e3779b97f4a7c15ULL;
    auto next = [&]() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    double inv_t = 1.0 / double(std::max(temp, 1e-5f));
    double maxv = double(r.logit[0]) * inv_t;
    for (uint32_t i = 1; i < SUP; ++i) maxv = std::max(maxv, double(r.logit[i]) * inv_t);
    uint32_t ord[SUP];
    for (uint32_t i = 0; i < SUP; ++i) ord[i] = i;
    for (uint32_t i = 1; i < SUP; ++i) {
        uint32_t k = ord[i];
        int j = int(i) - 1;
        while (j >= 0) {
            double ka = double(r.logit[ord[j]]) * inv_t;
            double kb = double(r.logit[k]) * inv_t;
            bool less = (kb > ka) || (kb == ka && r.ids[k] < r.ids[ord[j]]);
            if (!less) break;
            ord[j + 1] = ord[j];
            --j;
        }
        ord[j + 1] = k;
    }
    double w[SUP], sum = 0.0;
    for (uint32_t i = 0; i < SUP; ++i) {
        w[i] = std::exp(double(r.logit[ord[i]]) * inv_t - maxv);
        sum += w[i];
    }
    double u = double(next() >> 11) * 0x1.0p-53 * sum;
    double acc = 0.0;
    for (uint32_t i = 0; i < SUP; ++i) {
        acc += w[i];
        if (u < acc) return r.ids[ord[i]];
    }
    return r.ids[ord[SUP - 1]];
}

// exact V sample_distribution over support row (id order).
static inline uint32_t sample_pmf(const RowLaw &r, uint64_t seed, uint64_t step,
                                  uint32_t seq, uint32_t emit) {
    uint64_t key = mix(mix(seed ^ step) ^ (uint64_t(seq) << 32) ^ emit);
    uint64_t state = key ? key : 0x9e3779b97f4a7c15ULL;
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    double word = double((z ^ (z >> 31)) >> 11) * 0x1.0p-53;
    double total = 0.0;
    for (uint32_t i = 0; i < SUP; ++i) total += r.p[i];
    if (!(total > 0.0)) return 0;
    double u = word * total, acc = 0.0;
    uint32_t last = 0;
    for (uint32_t i = 0; i < SUP; ++i) {
        if (r.p[i] > 0.0) last = r.ids[i];
        acc += r.p[i];
        if (u < acc) return r.ids[i];
    }
    return last;
}

struct QRow {
    uint32_t count = 0;
    uint32_t ids[SUP]{};
    double q[SUP]{};
    uint32_t top1 = 0, top2 = 0;
    double qtop1 = 0, qtop2 = 0;
};

// Drafter law: qlogit = true_logit * qtemp + qnoise * U(-2,2); frozen by key.
static inline QRow make_q(const TaskCtx &t, uint32_t phase, uint32_t prev, uint64_t pkey) {
    RowLaw r = make_row(t, phase, prev);
    QRow q{};
    q.count = SUP;
    double ql[SUP], maxv = -1e300;
    for (uint32_t i = 0; i < SUP; ++i) {
        double n = (u01(h64(pkey, 0xC0FFEEULL + i)) - 0.5) * 4.0 * t.qnoise;
        ql[i] = double(r.logit[i]) * t.qtemp + n;
        if (ql[i] > maxv) maxv = ql[i];
        q.ids[i] = r.ids[i];
    }
    double e[SUP], sum = 0.0;
    for (uint32_t i = 0; i < SUP; ++i) { e[i] = std::exp(ql[i] - maxv); sum += e[i]; }
    for (uint32_t i = 0; i < SUP; ++i) q.q[i] = e[i] / sum;
    // top1/top2 by (q desc, id asc)
    int b1 = -1, b2 = -1;
    for (int i = 0; i < int(SUP); ++i) {
        if (b1 < 0 || q.q[i] > q.q[b1] || (q.q[i] == q.q[b1] && q.ids[i] < q.ids[b1])) { b2 = b1; b1 = i; }
        else if (b2 < 0 || q.q[i] > q.q[b2] || (q.q[i] == q.q[b2] && q.ids[i] < q.ids[b2])) b2 = i;
    }
    q.top1 = q.ids[b1]; q.qtop1 = q.q[b1];
    q.top2 = q.ids[b2]; q.qtop2 = q.q[b2];
    return q;
}
static inline double q_of(const QRow &q, uint32_t tok) {
    for (uint32_t i = 0; i < q.count; ++i)
        if (q.ids[i] == tok) return q.q[i];
    return 0.0;
}
static inline uint32_t sample_q(const QRow &q, uint64_t h) {
    double u = u01(h) * (q.count ? 1.0 : 1.0);
    double acc = 0.0;
    for (uint32_t i = 0; i < q.count; ++i) {
        acc += q.q[i];
        if (u < acc) return q.ids[i];
    }
    return q.ids[q.count - 1];
}

struct ChainProp {
    uint32_t kind = 0; // 0 none/ordinary, 1 suffix one-hot, 2 q-chain, 3 u2-chain
    uint32_t k = 0;
    uint32_t draft[MAXD]{};
    QRow q[MAXD];
    uint64_t digest = 0;
    void freeze() {
        uint64_t d = 1469598103934665603ULL ^ kind ^ (uint64_t(k) << 32);
        for (uint32_t i = 0; i < k; ++i) {
            d = mix(d ^ draft[i]);
            for (uint32_t j = 0; j < q[i].count; ++j)
                d = mix(d ^ q[i].ids[j] ^ (uint64_t(0x9e3779b9ULL + j) << 32) ^
                        (uint64_t(std::llround(q[i].q[j] * 1e12)) << 1));
        }
        digest = d;
    }
};

struct TNode { uint32_t parent = UINT32_MAX, tok = 0, depth = 0, pos = 0; int ch[2] = {-1, -1}; };
struct TreeProp {
    uint32_t R = 0;
    std::vector<TNode> nodes; // creation/BFS order; root=0
    uint64_t digest = 0;
    void freeze() {
        uint64_t d = 1234567ULL ^ (uint64_t(R) << 16);
        for (const auto &n : nodes) d = mix(d ^ n.parent ^ (uint64_t(n.tok) << 20) ^
                                            (uint64_t(n.depth) << 40) ^ (uint64_t(n.ch[0] + 1) << 8));
        digest = d;
    }
};

// Best-first 2-ary tree (d163 best2 / d231 build_best2_shape): root + expand max
// q-mass node into up to 2 top-Q children until R rows.
static inline TreeProp build_best2(const TaskCtx &t, uint32_t phase0, uint32_t anchor,
                                   uint32_t R, uint64_t stepkey) {
    TreeProp tp;
    tp.R = R;
    tp.nodes.reserve(R);
    TNode root;
    root.parent = UINT32_MAX;
    root.tok = anchor;
    root.depth = 0;
    root.pos = 0;
    tp.nodes.push_back(root);
    std::vector<double> mass(1, 1.0);
    std::vector<bool> expanded(1, false);
    while (tp.nodes.size() < R) {
        int best = -1;
        for (int i = 0; i < int(tp.nodes.size()); ++i) {
            if (expanded[i]) continue;
            if (best < 0 || mass[i] > mass[best] || (mass[i] == mass[best] && i < best)) best = i;
        }
        if (best < 0) break;
        expanded[best] = true;
        uint32_t pdepth = tp.nodes[best].depth;
        uint32_t ptok = tp.nodes[best].tok;
        uint64_t pkey = h64(stepkey, 0xA17ULL + uint64_t(best) * 131u);
        QRow q = make_q(t, phase0 + pdepth, ptok, pkey);
        uint32_t ch[2] = {q.top1, q.top2};
        double qm[2] = {q.qtop1, q.qtop2};
        for (int ci = 0; ci < 2 && tp.nodes.size() < R; ++ci) {
            TNode c;
            c.parent = uint32_t(best);
            c.tok = ch[ci];
            c.depth = pdepth + 1;
            c.pos = pdepth + 1;
            int idx = int(tp.nodes.size());
            tp.nodes.push_back(c);
            tp.nodes[best].ch[ci] = idx;
            mass.push_back(mass[best] * qm[ci]);
            expanded.push_back(false);
        }
    }
    tp.freeze();
    return tp;
}

// Build frozen chain proposal for one step (before any target row is scored).
static inline ChainProp build_chain(const TaskCtx &t, Arm arm, uint32_t phase0, uint32_t anchor,
                                    uint32_t k, uint64_t stepkey, uint64_t seq_id) {
    ChainProp cp;
    cp.k = k;
    if (arm == Arm::K2 || arm == Arm::K3) {
        cp.kind = 2;
        for (uint32_t r = 0; r < k; ++r) {
            uint32_t prev = r ? cp.draft[r - 1] : anchor;
            uint64_t pkey = h64(stepkey, 0xB000ULL + r * 64u + seq_id);
            cp.q[r] = make_q(t, phase0 + r, prev, pkey);
            cp.draft[r] = sample_q(cp.q[r], h64(pkey, 0xD00DULL + r));
        }
    } else if (arm == Arm::TC2 || arm == Arm::TC3) {
        cp.kind = 3;
        for (uint32_t r = 0; r < k; ++r) {
            uint32_t prev = r ? cp.draft[r - 1] : anchor;
            uint64_t pkey = h64(stepkey, 0xB000ULL + r * 64u + seq_id);
            QRow full = make_q(t, phase0 + r, prev, pkey);
            QRow q2{};
            q2.count = 2;
            uint32_t ta = full.top1, tb = full.top2;
            if (tb < ta) std::swap(ta, tb);
            q2.ids[0] = ta; q2.q[0] = 0.5;
            q2.ids[1] = tb; q2.q[1] = 0.5;
            cp.q[r] = q2;
            cp.draft[r] = (h64(pkey, 0xD00DULL + r) >> 63) ? q2.ids[1] : q2.ids[0];
        }
    }
    cp.freeze();
    return cp;
}

} // namespace d270

// ---------------------------------------------------------------------------
// D268/A binding: exact d225::StepInput fields (Q/d225/caller.hpp:412-428) plus
// the D270 arm selector. Map a d225::StepInput by copying the common fields and
// setting arm/row_cap; propose() returns the frozen chain/tree + row count.
namespace d270 {
struct StepInput {
    // --- d225::StepInput verbatim ---
    uint64_t propose_step = 1, plan_step = 2;
    bool probe_only = false;
    bool swap_rank2 = false;
    bool sampler_change = false;
    std::vector<int> miss_rel;
    int eos_m = -1;
    bool sink_close = false;
    int sink_slot = 0;
    uint32_t sink_at = 0;
    bool cb_bad = false;
    int cb_slot = 0;
    uint32_t cb_at = 0;
    bool missing_rank = false;
    int missing_id = 2;
    bool expect_terminal = false;
    // --- D270 extension ---
    Arm arm = Arm::K3;
    uint32_t row_cap = 4;
};

struct StepProposal {
    Arm arm = Arm::Ord;
    bool is_tree = false;
    uint32_t rows = 1;      // scheduled target rows
    uint32_t k = 0;         // drafts (chain)
    ChainProp chain;        // frozen draft/q rows when !is_tree
    TreeProp tree;          // frozen best2 tree when is_tree
    uint64_t digest = 0;
    bool v_plan_ok = true;
    const char *refuse = "";
};

// Change-only with the chain proposal; suffix drafts are supplied by the
// caller from V::ngram_draft(history, buf, 128, 4) (hit iff n>=4, k=min(n,cap-1)).
static inline StepProposal propose(const TaskCtx &t, const StepInput &in, uint32_t emitted,
                                   uint32_t anchor, uint16_t seq_id,
                                   const uint32_t *suffix_drafts = nullptr,
                                   uint32_t suffix_n = 0) {
    StepProposal sp;
    sp.arm = in.arm;
    uint32_t cap = in.row_cap ? in.row_cap : arm_rows(in.arm);
    if (is_tree(in.arm)) {
        sp.is_tree = true;
        sp.rows = std::min(cap, arm_rows(in.arm));
        uint64_t stepkey = h64(t.seed ^ 0x7EE0ULL, uint64_t(in.propose_step));
        sp.tree = build_best2(t, emitted, anchor, sp.rows, stepkey);
        sp.digest = sp.tree.digest;
        sp.v_plan_ok = false;
        sp.refuse = sp.rows > kTreeMaxRows ? "attention m<=16" : "forward chain-only (pa.tree=nullptr)";
        return sp;
    }
    uint64_t stepkey = h64(t.seed ^ 0x570BULL, uint64_t(in.propose_step));
    if (in.arm == Arm::Ord) {
        sp.rows = 1;
        sp.chain.kind = 0;
        sp.chain.freeze();
        sp.digest = sp.chain.digest;
        return sp;
    }
    if (in.arm == Arm::Suffix) {
        if (suffix_drafts && suffix_n >= 4 && cap > 1) {
            sp.k = std::min(suffix_n, cap - 1);
            sp.chain.kind = 1;
            sp.chain.k = sp.k;
            for (uint32_t i = 0; i < sp.k; ++i) sp.chain.draft[i] = suffix_drafts[i];
            sp.chain.freeze();
            sp.rows = sp.k + 1;
        } else {
            sp.rows = 1;
            sp.chain.kind = 0;
            sp.chain.freeze();
        }
        sp.digest = sp.chain.digest;
        return sp;
    }
    uint32_t k_nom = (in.arm == Arm::K2 || in.arm == Arm::TC2) ? 2u : 3u;
    sp.k = std::min(k_nom, cap > 1 ? cap - 1 : 0u);
    if (sp.k == 0) {
        sp.rows = 1;
        sp.chain.kind = 0;
        sp.chain.freeze();
    } else {
        sp.chain = build_chain(t, in.arm, emitted, anchor, sp.k, stepkey, seq_id);
        sp.chain.freeze();
        sp.rows = sp.k + 1;
    }
    sp.digest = sp.chain.digest;
    return sp;
}
} // namespace d270
