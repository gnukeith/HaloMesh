// Y02 second leaf: proposer-side freeze of one extra candidate at the riskiest draft position.
// Host only. No HIP, no engine edits, no device, no network.
//
// Mirrors reference-v8/kernels/runtime/src/{runtime_internal.hpp,dspine2.cpp,spec.cpp,forward.cpp}
// so the freeze, its indices and its cost bounds can be checked for exactness without a GPU.
// Every mirrored constant carries its source line.
#ifndef Y02_SECOND_LEAF_HPP
#define Y02_SECOND_LEAF_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace y02 {

// ---- constants mirrored from runtime_internal.hpp -----------------------------------
constexpr uint32_t kVocab = 129280;            // :36
constexpr uint32_t kHidden = 5120;             // :36
constexpr uint32_t kDspine2Pass1TopK = 1024;   // :85
constexpr uint32_t kDspine2Block = 8;          // :71  padded rows per session
constexpr uint32_t kDspine2Slots = 16;         // :88
constexpr uint32_t kMaxDraftBlock = 8;         // :102
constexpr uint32_t kSpecMaxDrafts = 512;       // :123
constexpr uint32_t kSpecMaxRows = 513;         // :124 single-slot verify rows
constexpr uint32_t kSpecBatchRows = 576;       // :110 multi-slot verify row budget
constexpr uint32_t kDflyRows = 6;              // :70  rows per DFly slot
constexpr uint32_t kDflySlots = 16;            // :132
constexpr uint32_t kHeadRowsPerRank = 43104;   // :133 kSpecQMaxHeadRows
constexpr uint32_t kWorldSize = 3;             // HM_ENGINE_WORLD_SIZE
constexpr uint32_t kDefaultShortlist = 4096;   // :1521 e.shortlist
constexpr uint32_t kPlanWordsPerRow = 7;       // engine.cpp:1621 nrows*(7+spec_verify)
constexpr uint32_t kPlanSpecWord = 1;          // the extra per-row word when spec_verify
constexpr float kDspine2MinCumProb = 0.30f;    // :1518
// forward.cpp row-scaled reduction sites of rows*kHidden (1486,1524,1939,1949,2070).
constexpr uint32_t kTargetRowScaledSites = 5;
// dspine2.cpp:1985 tail step FP32 reduction of bs*kHidden; :1998 FP32 reduction of bs*k_cand.
constexpr uint32_t kTailStepHiddenSites = 1;
constexpr uint32_t kTailStepScoreSites = 1;
constexpr uint32_t kStepAgreeBytes = 4u + 4u * kDspine2Slots; // StepAgree, dspine2.cpp:1840

// DFly greedy shortlist width, spec.cpp:851  k = min(head.rows, (e.shortlist+2)/3).
constexpr uint32_t dfly_shortlist_k(uint32_t shortlist = kDefaultShortlist,
                                    uint32_t head_rows = kHeadRowsPerRank) {
    return std::min(head_rows, (shortlist + 2u) / 3u);
}
static_assert(dfly_shortlist_k() == 1366u, "DFly greedy shortlist width");

// ---- deterministic RNG (std distributions are not portable across libstdc++ builds) ----
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        s += 0x9e3779b97f4a7c15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform01() { return double(next() >> 11) * 0x1.0p-53; }
};
inline uint64_t mix64(uint64_t x) { // spec.cpp:12
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// ---- actual proposer outputs ---------------------------------------------------------
// DSpine2: the (ids, scores) slice dspine2_select_token consumes for one (session, depth):
// dspine2_merged_ids_pin/_vals_pin at depth 0, dspine2_step_ids_pin/_scores_pin for the tail
// (dspine2.cpp:1850, 2035). Padding is an id >= kVocab.
struct Dspine2Cand {
    uint32_t count = 0;               // k_cand <= kDspine2Pass1TopK
    const uint32_t *ids = nullptr;
    const float *scores = nullptr;
};
// DFly: the only per-row candidate information that reaches the host, namely the per-rank
// local argmax merged by inline_pick_batch (spec.cpp:894-903). Only the greedy path
// produces it; the sampled DFly path never fills it.
struct DflyWinner { uint32_t token = UINT32_MAX; float score = -INFINITY; };
struct DflyCand { DflyWinner w[kWorldSize]; };

// One sequence's drafter output for this round.
struct ProposerOut {
    uint32_t seq_id = 0;
    uint32_t slot_index = 0;           // plan slot index
    uint32_t drafts = 0;               // K = pending_draft_count
    const uint32_t *primary = nullptr; // pending_drafts[0..K-1]
    bool deterministic = false;        // pending_q_deterministic
    const Dspine2Cand *ds = nullptr;   // [K] when the DSpine2 drafter ran
    const DflyCand *fly = nullptr;     // [K] when the DFly drafter ran in greedy mode
};

// ---- scans over the proposer output ---------------------------------------------------
inline bool better(float a, uint32_t ai, float b, uint32_t bi) { // score desc, id asc
    return a > b || (a == b && ai < bi);
}
struct Scan {
    uint32_t valid = 0;                 // candidates that survived the padding filter
    bool has_primary = false;           // primary token is inside the candidate set
    float primary_score = -INFINITY;
    bool has_alt = false;
    uint32_t alt = 0;                   // best candidate with id != primary
    float alt_score = -INFINITY;
    bool has_argmax = false;
    uint32_t argmax = 0;                // the drafter's own favourite (source tie-break)
    float argmax_score = -INFINITY;
};
inline void scan_add(Scan &s, uint32_t id, float v, uint32_t primary) {
    ++s.valid;
    if (id == primary) { s.has_primary = true; s.primary_score = v; }
    else if (!s.has_alt || better(v, id, s.alt_score, s.alt)) {
        s.has_alt = true; s.alt = id; s.alt_score = v;
    }
    if (!s.has_argmax || better(v, id, s.argmax_score, s.argmax)) {
        s.has_argmax = true; s.argmax = id; s.argmax_score = v;
    }
}
// Same padding filter as dspine2_select_token (dspine2.cpp:332): id >= kVocab or non-finite.
inline Scan scan_dspine2(const Dspine2Cand &c, uint32_t primary) {
    Scan s;
    if (!c.ids || !c.scores || c.count > kDspine2Pass1TopK) return s;
    for (uint32_t i = 0; i < c.count; ++i) {
        if (c.ids[i] >= kVocab || !std::isfinite(c.scores[i])) continue;
        scan_add(s, c.ids[i], c.scores[i], primary);
    }
    return s;
}
inline Scan scan_dfly(const DflyCand &c, uint32_t primary) {
    Scan s;
    for (uint32_t i = 0; i < kWorldSize; ++i) {
        if (c.w[i].token >= kVocab || !std::isfinite(c.w[i].score)) continue;
        scan_add(s, c.w[i].token, c.w[i].score, primary);
    }
    return s;
}

// ---- the freeze ------------------------------------------------------------------------
// A leaf is one alternative token at one draft position. Its parent is the row that produced
// the target distribution for that position: row (depth-1) of the same sequence.
struct Leaf {
    uint32_t depth = 0;            // 1-based draft position r
    uint32_t token = 0;            // x2 != primary
    float score = -INFINITY;       // drafter score of x2
    float primary_score = -INFINITY;
    float gap = 0.f;               // primary_score - score; negative when the drafter's own
                                   // argmax is not the primary (sampled drafting)
    bool exact_runner_up = false;  // DSpine2 true; DFly cross-shard best only
};
struct Frozen {
    uint32_t seq_id = 0, slot_index = 0;
    uint32_t drafts = 0;           // K
    uint32_t rows = 0;             // V = K + 1, + 1 with a leaf
    uint32_t row_base = 0;         // run.row0 of this sequence
    uint32_t leaf_row = UINT32_MAX;
    uint32_t parent_row = UINT32_MAX;
    bool has_leaf = false;
    Leaf leaf;
    uint64_t tree_lo = 0, tree_hi = 0; // StepPlan::tree_lo/hi, already on the wire
    uint64_t digest = 0;           // over the frozen content only
};
// One (parent, child) edge in the existing 64-bit plan mask. A general tree needs per-row
// permission masks; a single edge fits, which is exactly the one-position scope.
constexpr uint64_t kTreeValidHi = 1ULL;
inline uint64_t tree_encode_lo(uint32_t parent_row, uint32_t leaf_row) {
    return (uint64_t(leaf_row) << 16) | uint64_t(parent_row);
}
inline bool tree_decode(uint64_t lo, uint64_t hi, uint32_t &parent_row, uint32_t &leaf_row) {
    if (hi != kTreeValidHi) return false;
    parent_row = uint32_t(lo & 0xffffu);
    leaf_row = uint32_t((lo >> 16) & 0xffffu);
    return leaf_row > parent_row;
}

struct Gate {
    bool allow = true;         // false => no leaf, the round is bit-identical to today
    float gap_cap = 8.f;       // only positions whose gap <= cap may carry a leaf
    uint32_t max_depth = 0;    // 0 => K
};

// Freeze. Takes no target input of any kind, so the proposal cannot depend on the
// continuation. Position choice is the smallest drafter gap between the drafter's own pick
// and its own best alternative, which is information the proposer already has.
inline Frozen freeze(const ProposerOut &out, const Gate &gate, uint32_t row_base) {
    Frozen f;
    f.seq_id = out.seq_id; f.slot_index = out.slot_index;
    f.drafts = out.drafts; f.row_base = row_base;
    f.rows = out.drafts + 1u;
    // Sampled DFly drafting leaves no host-visible candidate row, so no leaf is possible.
    if (!gate.allow || !out.primary || !out.drafts) return f;
    if (!out.ds && !out.fly) return f;
    if (out.fly && !out.deterministic) return f;
    const uint32_t k = out.drafts;
    const uint32_t depth_cap = gate.max_depth && gate.max_depth < k ? gate.max_depth : k;
    float best_gap = INFINITY;
    for (uint32_t j = 0; j < depth_cap; ++j) {
        const Scan s = out.ds ? scan_dspine2(out.ds[j], out.primary[j])
                              : scan_dfly(out.fly[j], out.primary[j]);
        if (!s.has_primary || !s.has_alt) continue;
        if (s.alt == out.primary[j] || s.alt >= kVocab) continue;
        const float gap = s.primary_score - s.alt_score;
        if (!std::isfinite(gap) || gap > gate.gap_cap) continue;
        if (gap < best_gap) {
            best_gap = gap;
            f.has_leaf = true;
            f.leaf.depth = j + 1u;
            f.leaf.token = s.alt;
            f.leaf.score = s.alt_score;
            f.leaf.primary_score = s.primary_score;
            f.leaf.gap = gap;
            f.leaf.exact_runner_up = out.ds != nullptr;
        }
    }
    if (f.has_leaf) {
        f.rows = k + 2u;
        f.leaf_row = row_base + k + 1u;             // after the bonus row
        f.parent_row = row_base + (f.leaf.depth - 1u);
        f.tree_lo = tree_encode_lo(f.parent_row, f.leaf_row);
        f.tree_hi = kTreeValidHi;
    }
    uint64_t h = 0x243f6a8885a308d3ULL;
    auto add = [&](uint64_t v) { h = mix64(h ^ v); };
    add(f.seq_id); add(f.slot_index); add(f.drafts); add(f.row_base); add(f.rows);
    add(uint64_t(f.has_leaf));
    if (f.has_leaf) {
        add(f.leaf.depth); add(f.leaf.token);
        add(uint64_t(f2u(f.leaf.score))); add(uint64_t(f2u(f.leaf.gap)));
        add(f.parent_row); add(f.leaf_row); add(f.tree_lo); add(f.tree_hi);
    }
    f.digest = h;
    return f;
}

// ---- structural cost bounds (rows, messages, rejected work; never a time) ---------------
struct CostDelta {
    uint32_t target_rows = 0;          // rows added to the verify batch
    uint32_t drafter_rows = 0;         // 0 by construction: no second backbone, no extra step
    uint32_t drafter_messages = 0;     // 0: DSpine2 scores are already AllReduced
    uint32_t plan_words = 0;           // extra words on the plan wire
    uint64_t target_reduce_elems = 0;  // added row * sites * kHidden
    uint64_t target_reduce_bytes_fp32 = 0, target_reduce_bytes_bf16 = 0;
    uint64_t deferred_logit_elems = 0; // leaf row full-vocab gather, only on a hit
    double rejected_row_fraction = 0.0;// expected fraction of rounds whose leaf row is wasted
};
// reach = P(prefix through depth-1 accepted), hit = P(target token at depth is x2 | reach).
// Candidate dependence on the predecessor is exactly the reach factor.
inline CostDelta cost_delta(const Frozen &f, double reach, double hit) {
    CostDelta c;
    if (!f.has_leaf) return c;
    c.target_rows = 1;
    c.plan_words = kPlanWordsPerRow + kPlanSpecWord;
    c.target_reduce_elems = uint64_t(kTargetRowScaledSites) * kHidden;
    c.target_reduce_bytes_fp32 = c.target_reduce_elems * 4u;
    c.target_reduce_bytes_bf16 = c.target_reduce_elems * 2u;
    c.deferred_logit_elems = kVocab;
    c.rejected_row_fraction = 1.0 - reach * hit;
    return c;
}
// The competing use of the same target row: one more draft depth. A tail step is per depth
// for the whole batch, not per session, so the marginal drafter cost is shared.
struct ExtraDraftCost {
    uint32_t target_rows = 1;
    uint32_t drafter_tail_steps = 0;
    uint64_t tail_hidden_elems = 0;    // bs * kHidden, FP32 reduction
    uint64_t tail_score_elems = 0;     // bs * k_cand, FP32 reduction
    uint32_t agree_bytes = 0;
    uint32_t plan_words = kPlanWordsPerRow + kPlanSpecWord;
};
inline ExtraDraftCost extra_draft_cost(uint32_t bs, bool depth_already_running) {
    ExtraDraftCost c;
    c.drafter_tail_steps = depth_already_running ? 0u : 1u;
    c.tail_hidden_elems = uint64_t(bs) * kHidden * kTailStepHiddenSites;
    c.tail_score_elems = uint64_t(bs) * kDspine2Pass1TopK * kTailStepScoreSites;
    c.agree_bytes = kStepAgreeBytes;
    return c;
}

// ---- controlled rank law (synthetic; never a measurement) ------------------------------
// At each draft position the drafter emits its own ranking. The target's token, if revealed,
// lands at rank 1 with probability h, at rank 2 with probability (1-h)*alpha, else deeper.
struct RankLaw {
    double h = 0.8;              // P(rank 1)
    double alpha = 0.5;          // P(rank 2 | not rank 1)
    bool margin_coupled = false; // h varies with the drafter's own margin
    double h_lo = 0.5, h_hi = 0.95;
};
constexpr float kMarginNorm = 8.f;   // a logit gap of 8 is a ~3000x odds ratio
inline float draw_margin(Rng &r) { return float(-std::log(1.0 - r.uniform01()) / 3.0); }
inline double h_at(const RankLaw &law, float margin_norm) {
    if (!law.margin_coupled) return law.h;
    return law.h_lo + (law.h_hi - law.h_lo) * double(std::min(1.f, margin_norm));
}

struct RoundSpec {
    uint32_t drafts = 0;      // K
    uint32_t leaf_depth = 0;  // 0 = no leaf
    float margin_norm = 0.f;  // drafter margin at the leaf position, when a leaf is present
};
// Emitted tokens for one round under a rank draw. The leaf is reachable only if the prefix
// through leaf_depth-1 was accepted, which is the predecessor dependence.
inline uint32_t emitted_tokens(const RoundSpec &rs, const RankLaw &law, Rng &r,
                               bool *leaf_hit = nullptr, bool *reached = nullptr,
                               const float *margins = nullptr) {
    if (leaf_hit) *leaf_hit = false;
    if (reached) *reached = false;
    uint32_t accepted = 0;
    for (uint32_t j = 1; j <= rs.drafts; ++j) {
        const float m = margins ? margins[j - 1u]
                                : (j == rs.leaf_depth ? rs.margin_norm : draw_margin(r));
        const bool rank1 = r.uniform01() < h_at(law, m);
        const bool rank2 = !rank1 && r.uniform01() < law.alpha;
        if (rs.leaf_depth == j) {
            if (reached) *reached = true;
            if (rank2) { if (leaf_hit) *leaf_hit = true; return j + 1u; } // x2 + leaf bonus
        }
        if (!rank1) break;
        ++accepted;
    }
    return accepted + 1u;
}

// Closed forms for the constant-h law. Depth r is 1-based.
inline double expected_tokens_native(const RankLaw &law, uint32_t k) {
    double e = 1.0, reach = 1.0;
    for (uint32_t j = 1; j <= k; ++j) { reach *= law.h; e += reach; }
    return e;
}
inline double gain_extra_draft(const RankLaw &law, uint32_t k) {
    double reach = 1.0;
    for (uint32_t j = 1; j <= k + 1u; ++j) reach *= law.h;
    return reach;
}
inline double gain_leaf(const RankLaw &law, uint32_t r) {
    double reach = 1.0;
    for (uint32_t j = 1; j < r; ++j) reach *= law.h;
    return reach * (1.0 - law.h) * law.alpha;
}

// ---- causal online scorer ---------------------------------------------------------------
// Observes an outcome only after a round is over; decides only from earlier rounds.
struct Observation {
    uint32_t drafts = 0;        // K of that round
    uint32_t accepted = 0;      // accepted prefix length
    bool leaf_attached = false;
    uint32_t leaf_depth = 0;
    float margin_norm = 0.f;
    bool leaf_reached = false;
    bool leaf_hit = false;
};
class OnlineScorer {
public:
    static constexpr uint32_t kBuckets = 8;
    static constexpr uint32_t kDepths = 16;
    static constexpr double kEta = 0.25;
    explicit OnlineScorer(double delta = 0.0) : delta_(delta) {
        reach_.assign(kDepths, 1.0);
        acc_.assign(kDepths, 0.8);
        hit_.assign(kBuckets, 0.0);
        hit_n_.assign(kBuckets, 0.0);
    }
    void set_delta(double d) { delta_ = d; }
    void freeze_parameters() { frozen_ = true; }
    bool frozen() const { return frozen_; }
    static uint32_t bucket(float margin_norm) {
        const uint32_t b = uint32_t(std::min(1.f, std::max(0.f, margin_norm)) * kBuckets);
        return b >= kBuckets ? kBuckets - 1u : b;
    }
    // Causal decision from recorded observations only. The leaf is attached when its
    // predicted gain beats the predicted gain of spending the same row on one more draft.
    bool decide(float margin_norm, uint32_t leaf_depth, uint32_t drafts) const {
        if (!leaf_depth || leaf_depth > drafts || leaf_depth >= kDepths || !drafts) return false;
        double reach = 1.0;
        for (uint32_t i = 1; i < leaf_depth; ++i) reach *= acc_[i];
        const double gain_leaf_hat = reach * hit_estimate(margin_norm);
        double all_k = 1.0;
        for (uint32_t i = 1; i <= drafts && i < kDepths; ++i) all_k *= acc_[i];
        const double gain_draft_hat =
            all_k * acc_[drafts < kDepths ? drafts : kDepths - 1u]; // acc_{K+1} proxied by acc_K
        return gain_leaf_hat * (1.0 + delta_) > gain_draft_hat && gain_leaf_hat > 0.0;
    }
    void observe(const Observation &o) {
        if (frozen_) return;
        for (uint32_t i = 1; i <= o.drafts && i < kDepths; ++i) {
            const bool reached = i <= o.accepted + 1u;   // position i was evaluated
            reach_[i] += kEta * ((reached ? 1.0 : 0.0) - reach_[i]);
            if (reached) acc_[i] += kEta * ((i <= o.accepted ? 1.0 : 0.0) - acc_[i]);
        }
        if (o.leaf_attached && o.leaf_reached) {
            const uint32_t b = bucket(o.margin_norm);
            hit_[b] += kEta * ((o.leaf_hit ? 1.0 : 0.0) - hit_[b]);
            hit_n_[b] += 1.0;
        }
    }
    double hit_estimate(float margin_norm) const {
        const uint32_t b = bucket(margin_norm);
        return hit_n_[b] > 0.0 ? hit_[b] : 0.0;
    }
    double accept_estimate(uint32_t depth) const { return acc_[depth < kDepths ? depth : kDepths - 1u]; }
    double reach_estimate(uint32_t depth) const { return reach_[depth < kDepths ? depth : kDepths - 1u]; }
    double bucket_support(uint32_t b) const { return hit_n_[b < kBuckets ? b : kBuckets - 1u]; }

private:
    double delta_ = 0.0;
    bool frozen_ = false;
    std::vector<double> reach_, acc_, hit_, hit_n_;
};

} // namespace y02
#endif
