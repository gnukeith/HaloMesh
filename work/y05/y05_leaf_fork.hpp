// y05_leaf_fork.hpp — D92 single-fork state plan united with the Y02 pre-frozen one-extra
// candidate, for GENERAL SAMPLED q.  Host only: no HIP, no device, no network, no engine edit.
//
// Sources read (read-only), every mirrored constant carries its line:
//   ../reference-v8/kernels/runtime/src/runtime_internal.hpp
//   ../reference-v8/kernels/runtime/src/forward.cpp
//   ../reference-v8/kernels/runtime/src/math.cpp
//   ../reference-v8/kernels/runtime/src/spec.cpp
//   ../reference-v8/kernels/include/halomesh_engine.h
//   cycle/d92/single_fork_plan.hpp, cycle/y02/y02_second_leaf.hpp
#ifndef Y05_LEAF_FORK_HPP
#define Y05_LEAF_FORK_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace y05 {

// ---- mirrored constants ----------------------------------------------------------------
constexpr uint32_t kVocab = 129280;          // runtime_internal.hpp:36
constexpr uint32_t kHidden = 5120;           // :36
constexpr uint32_t kLayers = 40;             // :37
constexpr uint32_t kExperts = 384;           // :46
constexpr uint32_t kTopK = 6;                // :47
constexpr uint32_t kWindow = 128;            // :58, == HM_PAGE_TOKENS (:1691)
constexpr uint32_t kSpecMaxDrafts = 512;     // :123
constexpr uint32_t kSpecMaxRows = 513;       // :124  single-slot verify rows
constexpr uint32_t kSpecBatchRows = 576;     // :110  multi-slot verify row budget
constexpr uint32_t kMaxRows = 8192;          // :107  HM_STEP_PREFILL_RING_TOKENS
constexpr uint32_t kAttnBatchRows = 4096;    // :109  kMaxRows / 2
constexpr uint32_t kQLora = 1280;            // :41
// :141  kGatherBytes/(kVocab*4) = (4096*1280*2)/517120 = 20.27 -> 20
constexpr uint32_t kMaxBatchLogitsRows = 20;
constexpr uint32_t kCyclicMaxRows = 18;      // :2576 use_cyclic_spec_verify: 1 <= g <= 18
constexpr uint32_t kLocalDecRows = 6;        // :2593 RowDecision local_dec[6]
constexpr uint32_t kWorldSize = 3;           // HM_RDMA_WORLD_SIZE (:2596)
constexpr uint32_t kHybridMaxRows = 16;      // :79   kDspine2HybridMaxRows
constexpr uint32_t kContextMax = 1048576;    // HM_CONTEXT_MAX = kPageTableStride(8192)*kWindow(128)
constexpr uint32_t kPlanWordsPerRow = 7;     // engine.cpp:1621
constexpr uint32_t kPlanSpecWord = 1;        // extra per-row word when spec_verify
constexpr uint32_t kTargetRowScaledSites = 5;// forward.cpp 1486,1524,1939,1949,2070

static_assert(kSpecMaxRows == kSpecMaxDrafts + 1u);
static_assert(kSpecMaxRows <= kSpecBatchRows);
static_assert(kCyclicMaxRows <= kMaxBatchLogitsRows);
static_assert(kWorldSize * kLocalDecRows >= kCyclicMaxRows);
static_assert(kHybridMaxRows <= kCyclicMaxRows);

// ---- mirrored host helpers -------------------------------------------------------------
// runtime_internal.hpp:1697
inline unsigned journal_restore_count(unsigned rejected) {
    return rejected < kWindow ? rejected : kWindow;
}
// runtime_internal.hpp:1671
inline uint32_t spec_valid_rows(uint32_t rows, uint32_t emitted) {
    uint32_t v = emitted;
    if (v == 0) v = 1;
    if (v > rows) v = rows;
    return v;
}
// runtime_internal.hpp:1664
inline uint32_t greedy_commit_count(const uint32_t *target, const uint32_t *drafts, uint32_t rows,
                                    uint32_t remaining, uint32_t eos) {
    const auto limit = std::min(rows, remaining);
    for (uint32_t r = 0; r < limit; ++r)
        if ((eos && target[r] == eos) || (r + 1 < rows && target[r] != drafts[r])) return r + 1;
    return limit;
}

// math.cpp:375-382 + 191-204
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
// forward.cpp:496 — the forward translation unit's own mix64 (NOT spec.cpp:12)
inline uint64_t fwd_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
// forward.cpp:3139 — the verify row seed.  A pure function of the ABSOLUTE plan row index,
// never of the gather chunk, which is what makes chunking irrelevant to the decisions.
inline uint64_t verify_row_seed(uint64_t sp_seed, uint64_t step_id, uint32_t seq_id,
                                uint32_t emitted_plus_row) {
    return fwd_mix64(sp_seed ^ (step_id * 0x9e3779b97f4a7c15ULL) ^ (uint64_t(seq_id) << 32) ^
                     uint64_t(emitted_plus_row) ^ 0xD1B54A32D192ED03ULL);
}

// runtime_internal.hpp:389
struct SampleParams {
    float temperature = 1.0f;
    float top_p = 1.0f;
    uint32_t top_k = 0;
    uint64_t seed = 0;
    uint32_t max_tokens = 0;
    uint32_t eos_token_id = 1;
    uint32_t flags = 0;
};
// spec.cpp:24
inline bool spec_greedy(const SampleParams &sp) { return !(sp.temperature > 0.f); }

// math.cpp:674 — exact mirror, including the "last positive index" fallback.
inline uint32_t sample_distribution(const std::vector<double> &probs, Rng &rng) {
    double total = 0.0;
    for (double p : probs) total += p;
    if (!(total > 0.0)) return 0;
    double u = rng.uniform01() * total;
    double acc = 0.0;
    uint32_t last = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) last = uint32_t(i);
        acc += probs[i];
        if (u < acc) return uint32_t(i);
    }
    return last;
}

// math.cpp:428.  The greedy one-hot path and the full-softmax path (top_k == 0, top_p >= 1)
// are mirrored line for line.  The top_k / top_p branch is a documented SURROGATE: no
// exactness claim in this work depends on it, and every exactness test uses top_k == 0 and
// top_p >= 1 (see REPORT.md, limitation L2).
inline void build_distribution(const float *logits, int n, float temperature, uint32_t top_k,
                               float top_p, std::vector<double> &probs) {
    probs.assign(size_t(n > 0 ? n : 0), 0.0);
    if (n <= 0) return;
    if (!(temperature > 0.f)) {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < n; ++i)
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        probs[size_t(best)] = 1.0;
        return;
    }
    const double inv_t = 1.0 / double(std::max(temperature, 1e-5f));
    double maxv = double(logits[0]) * inv_t;
    for (int i = 1; i < n; ++i) {
        const double v = double(logits[i]) * inv_t;
        if (v > maxv) maxv = v;
    }
    int keep = n;
    if (top_k > 0 && int(top_k) < keep) keep = int(top_k);
    if (keep < 1) keep = 1;
    const bool use_top_p = (top_p > 0.f && top_p < 1.f);
    if (!use_top_p && keep == n) {
        for (int i = 0; i < n; ++i)
            probs[size_t(i)] = std::exp(double(logits[i]) * inv_t - maxv);
        double sum = 0.0;
        for (int i = 0; i < n; ++i) sum += probs[size_t(i)];
        if (!(sum > 0.0)) {
            int best = 0;
            for (int i = 1; i < n; ++i)
                if (double(logits[i]) * inv_t > double(logits[best]) * inv_t) best = i;
            probs.assign(size_t(n), 0.0);
            probs[size_t(best)] = 1.0;
            return;
        }
        const double inv_sum = 1.0 / sum;
        for (int i = 0; i < n; ++i) probs[size_t(i)] *= inv_sum;
        return;
    }
    // SURROGATE top_k / top_p: order by scaled logit desc, id asc; cut by top_p; normalise.
    std::vector<int> order;
    order.reserve(size_t(n));
    for (int i = 0; i < n; ++i) order.push_back(i);
    std::partial_sort(order.begin(), order.begin() + keep, order.end(), [&](int a, int b) {
        const double va = double(logits[a]) * inv_t, vb = double(logits[b]) * inv_t;
        return va > vb || (va == vb && a < b);
    });
    std::vector<double> e(static_cast<size_t>(keep), 0.0);
    double sum = 0.0;
    for (int i = 0; i < keep; ++i) {
        e[size_t(i)] = std::exp(double(logits[order[size_t(i)]]) * inv_t - maxv);
        sum += e[size_t(i)];
    }
    if (!(sum > 0.0)) { probs[size_t(order[0])] = 1.0; return; }
    int cut = keep;
    if (use_top_p) {
        double cum = 0.0;
        for (int i = 0; i < keep; ++i) {
            cum += e[size_t(i)] / sum;
            if (cum >= double(top_p)) { cut = i + 1; break; }
        }
        if (cut < 1) cut = 1;
        double s2 = 0.0;
        for (int i = 0; i < cut; ++i) s2 += e[size_t(i)];
        for (int i = 0; i < cut; ++i) probs[size_t(order[size_t(i)])] = e[size_t(i)] / s2;
        return;
    }
    for (int i = 0; i < keep; ++i) probs[size_t(order[size_t(i)])] = e[size_t(i)] / sum;
}

// spec.cpp:188-199 — note the "rows" argument is the CHAIN row count, not the plan row
// count.  See LawError::Missing and the mutated-mode-gate counterexample.
enum class SpecVerifyMode : uint8_t { Greedy, OneHot, Lossless, Missing };
inline SpecVerifyMode spec_verify_mode(const SampleParams &sp, bool pending_deterministic,
                                       size_t q_probs_size, uint32_t rows,
                                       uint32_t q_sharded_count, uint32_t q_sparse_count) {
    if (spec_greedy(sp)) return SpecVerifyMode::Greedy;
    if (rows <= 1) return SpecVerifyMode::Lossless;
    if (pending_deterministic) return SpecVerifyMode::OneHot;
    if (q_sharded_count >= rows - 1u) return SpecVerifyMode::Lossless;
    if (q_sparse_count >= rows - 1u) return SpecVerifyMode::Lossless;
    if (q_probs_size < size_t(rows - 1) * kVocab) return SpecVerifyMode::Missing;
    return SpecVerifyMode::Lossless;
}

// ---- plan: D92 fork whose branch B is exactly the Y02 leaf --------------------------------
inline constexpr uint8_t kBranchShared = 0, kBranchA = 1, kBranchB = 2;
inline constexpr uint32_t kNoRow = UINT32_MAX;
inline constexpr uint16_t kNoRow16 = UINT16_MAX;

enum class RowKind : uint8_t { Anchor, Trunk, BranchA, Bonus, Leaf };

struct KeyRanges {
    uint8_t count = 0; /* 0..2 contiguous half-open plan-row ranges */
    std::array<uint16_t, 2> begin{};
    std::array<uint16_t, 2> end{};
    bool contains(uint32_t row) const {
        for (uint8_t i = 0; i < count && i < 2; ++i)
            if (row >= begin[i] && row < end[i]) return true;
        return false;
    }
    bool operator==(const KeyRanges &) const = default;
};

struct RowMark {
    RowKind kind = RowKind::Anchor;
    uint8_t branch = kBranchShared;
    uint16_t depth = 0;         /* absolute depth from p0; row 0 anchor = 0 */
    uint16_t parent_row = kNoRow16;
    uint8_t has_draft = 0;      /* EXPLICIT replacement for production's "r+1 < count" */
    uint32_t draft_token = 0;   /* drafts[r] when has_draft */
    uint32_t token = 0;         /* the row's own input token */
    uint32_t abs_pos = 0;       /* p0 + depth */
    uint8_t is_fork_row = 0;
    uint8_t in_chain = 0;       /* 0 for the leaf row: it is not part of the chain walk */
    KeyRanges ancestors{};
};

struct LeafInput {
    uint64_t step_id = 0;
    uint32_t seq_id = 0, slot_index = 0, p0 = 0, emitted = 0;
    uint32_t anchor_token = 0;
    SampleParams sp{};
    uint32_t K = 0;
    std::array<uint32_t, kSpecMaxDrafts> drafts{};
    bool want_leaf = false;
    uint32_t leaf_depth = 0;   /* 1-based draft position, Y02 Leaf::depth */
    uint32_t leaf_token = 0;   /* x2, the drafter's own runner-up */
};

enum class PlanError : uint8_t {
    Ok = 0, BadShape, TooManyRows, BadLeaf, BadToken, BadPosition, BadAncestors, ContextLimit,
    BadState,
};
inline const char *plan_error_name(PlanError e) {
    switch (e) {
    case PlanError::Ok: return "Ok";
    case PlanError::BadShape: return "BadShape";
    case PlanError::TooManyRows: return "TooManyRows";
    case PlanError::BadLeaf: return "BadLeaf";
    case PlanError::BadToken: return "BadToken";
    case PlanError::BadPosition: return "BadPosition";
    case PlanError::BadAncestors: return "BadAncestors";
    case PlanError::ContextLimit: return "ContextLimit";
    case PlanError::BadState: return "BadState";
    }
    return "?";
}

struct LeafPlan {
    uint64_t step_id = 0;
    uint32_t seq_id = 0, slot_index = 0, p0 = 0, emitted_before = 0;
    uint32_t anchor_token = 0;
    SampleParams sp{};
    uint32_t K = 0;
    std::array<uint32_t, kSpecMaxDrafts> drafts{};
    bool has_leaf = false;
    uint32_t leaf_depth = 0, leaf_token = 0;
    uint32_t rows = 0;        /* total V, including the leaf row */
    uint32_t chain_rows = 0;  /* K + 1: rows 0..K, the production chain */
    uint32_t fork_row = 0;    /* j = leaf_depth - 1; 0 when there is no leaf */
    uint32_t trunk_len = 0;   /* last shared row: j with a leaf, K without one */
    uint32_t bonus_row = 0;   /* K */
    uint32_t leaf_row = kNoRow;
    uint32_t max_depth = 0;
    std::vector<RowMark> mark;
};

inline PlanError validate_leaf_plan(const LeafPlan &p);

inline PlanError build_leaf_plan(const LeafInput &in, LeafPlan &out) {
    out = {};
    out.step_id = in.step_id;
    out.seq_id = in.seq_id;
    out.slot_index = in.slot_index;
    out.p0 = in.p0;
    out.emitted_before = in.emitted;
    out.anchor_token = in.anchor_token;
    out.sp = in.sp;
    out.K = in.K;
    out.drafts = in.drafts;
    if (in.K > kSpecMaxDrafts) return PlanError::TooManyRows;
    for (uint32_t r = 0; r < in.K; ++r)
        if (in.drafts[r] >= kVocab) return PlanError::BadToken;
    out.chain_rows = in.K + 1u;
    out.bonus_row = in.K;
    out.fork_row = 0;
    out.trunk_len = in.K;
    out.leaf_row = kNoRow;
    out.rows = out.chain_rows;
    out.max_depth = in.K;

    if (in.want_leaf) {
        if (!in.K) return PlanError::BadLeaf;                       // no draft position to fork
        if (!in.leaf_depth || in.leaf_depth > in.K) return PlanError::BadLeaf;
        if (in.leaf_token >= kVocab) return PlanError::BadToken;
        if (in.leaf_token == in.drafts[in.leaf_depth - 1u]) return PlanError::BadLeaf; // x2 != x1
        out.has_leaf = true;
        out.leaf_depth = in.leaf_depth;
        out.leaf_token = in.leaf_token;
        out.fork_row = in.leaf_depth - 1u;
        out.trunk_len = out.fork_row;
        out.leaf_row = in.K + 1u;
        out.rows = in.K + 2u;
        // The row cap is on the WHOLE plan: K+2 <= kSpecMaxRows, i.e. K <= 511.
        if (out.rows > kSpecMaxRows || out.rows > kSpecBatchRows) return PlanError::TooManyRows;
    }
    if (uint64_t(in.p0) + 1u + out.max_depth > uint64_t(kContextMax))
        return PlanError::ContextLimit;

    out.mark.assign(out.rows, RowMark{});
    auto fill = [&](uint32_t r, RowKind kind, uint8_t branch, uint32_t depth, uint32_t token,
                    uint16_t parent, uint8_t is_fork, uint8_t in_chain, uint32_t draft_tok) {
        auto &m = out.mark[r];
        m.kind = kind;
        m.branch = branch;
        m.depth = uint16_t(depth);
        m.parent_row = parent;
        m.token = token;
        m.abs_pos = in.p0 + depth;
        m.is_fork_row = is_fork;
        m.in_chain = in_chain;
        m.has_draft = 0;
        m.draft_token = 0;
        m.ancestors = {};
        (void)draft_tok;
    };
    // Row 0: the anchor at p0. Its logits predict position 0 of the draft run.
    fill(0, in.K ? RowKind::Anchor : RowKind::Bonus, kBranchShared, 0, in.anchor_token,
         kNoRow16, 0, 1, 0);
    out.mark[0].ancestors.count = 1;
    out.mark[0].ancestors.begin[0] = 0;
    out.mark[0].ancestors.end[0] = 0; /* the empty half-open range [0,0) */
    if (in.K) {
        out.mark[0].has_draft = 1;
        out.mark[0].draft_token = in.drafts[0];
    }
    for (uint32_t r = 1; r <= in.K; ++r) {
        const uint32_t depth = r;
        const bool fork = out.has_leaf && r == out.fork_row;
        const uint8_t branch = (out.has_leaf && r > out.fork_row) ? kBranchA : kBranchShared;
        const RowKind kind = (r == in.K) ? RowKind::Bonus
                                         : (branch == kBranchA ? RowKind::BranchA : RowKind::Trunk);
        fill(r, kind, branch, depth, in.drafts[r - 1u], uint16_t(r - 1u), fork ? 1 : 0, 1, 0);
        auto &m = out.mark[r];
        // Row r's own input token is drafts[r-1] at depth r; its logits predict position r.
        if (r < in.K) { m.has_draft = 1; m.draft_token = in.drafts[r]; }
        m.ancestors.count = 1;
        m.ancestors.begin[0] = 0;
        m.ancestors.end[0] = uint16_t(r); /* rows 0..r-1, contiguous */
    }
    if (out.has_leaf) {
        const uint32_t L = out.leaf_row;
        fill(L, RowKind::Leaf, kBranchB, out.leaf_depth, in.leaf_token,
             uint16_t(out.fork_row), 0, 0, 0);
        auto &m = out.mark[L];
        // TRUNK ONLY: rows 0..fork_row.  Branch A rows are excluded, which is exactly what
        // makes the leaf row's logits p(. | prefix, x2).
        m.ancestors.count = 1;
        m.ancestors.begin[0] = 0;
        m.ancestors.end[0] = uint16_t(out.fork_row + 1u);
    }
    return validate_leaf_plan(out);
}

inline PlanError validate_leaf_plan(const LeafPlan &p) {
    if (p.chain_rows != p.K + 1u) return PlanError::BadShape;
    if (p.bonus_row != p.K) return PlanError::BadShape;
    if (p.trunk_len != (p.has_leaf ? p.fork_row : p.K)) return PlanError::BadShape;
    if (p.trunk_len > p.K) return PlanError::BadShape;
    if (p.rows != p.chain_rows + (p.has_leaf ? 1u : 0u)) return PlanError::BadShape;
    if (p.mark.size() != p.rows) return PlanError::BadShape;
    if (p.has_leaf) {
        if (p.leaf_row != p.K + 1u || p.leaf_row >= p.rows) return PlanError::BadLeaf;
        if (p.fork_row != p.leaf_depth - 1u || p.fork_row >= p.K) return PlanError::BadLeaf;
        if (p.leaf_token == p.drafts[p.fork_row]) return PlanError::BadLeaf;
        if (p.leaf_token >= kVocab) return PlanError::BadToken;
    } else {
        if (p.leaf_row != kNoRow) return PlanError::BadLeaf;
        if (p.fork_row != 0) return PlanError::BadShape;
    }
    for (uint32_t r = 0; r < p.rows; ++r) {
        const auto &m = p.mark[r];
        if (m.abs_pos != p.p0 + m.depth) return PlanError::BadPosition;
        if (r < p.chain_rows) {
            if (!m.in_chain) return PlanError::BadShape;
            if (m.depth != r) return PlanError::BadPosition;
            if (m.parent_row != (r == 0 ? kNoRow16 : uint16_t(r - 1u)))
                return PlanError::BadAncestors;
            if (m.has_draft != (r < p.K ? 1 : 0)) return PlanError::BadShape;
            if (m.has_draft && m.draft_token != p.drafts[r]) return PlanError::BadToken;
            if (r == p.bonus_row && m.has_draft) return PlanError::BadShape;
            // Ancestors must be exactly rows 0..r-1.
            if (m.ancestors.count != 1 || m.ancestors.begin[0] != 0 ||
                m.ancestors.end[0] != uint16_t(r))
                return PlanError::BadAncestors;
        } else {
            if (m.in_chain) return PlanError::BadShape;
            if (m.kind != RowKind::Leaf || m.branch != kBranchB) return PlanError::BadShape;
            if (m.has_draft) return PlanError::BadShape;
            if (m.token != p.leaf_token) return PlanError::BadToken;
            if (m.parent_row != uint16_t(p.fork_row)) return PlanError::BadAncestors;
            if (m.depth != p.leaf_depth) return PlanError::BadPosition;
            // Trunk-only ancestors, and specifically NOT any branch A row.
            if (m.ancestors.count != 1 || m.ancestors.begin[0] != 0 ||
                m.ancestors.end[0] != uint16_t(p.fork_row + 1u))
                return PlanError::BadAncestors;
            for (uint32_t a = 0; a < p.rows; ++a)
                if (p.mark[a].branch == kBranchA && m.ancestors.contains(a))
                    return PlanError::BadAncestors;
        }
    }
    if (uint64_t(p.p0) + 1u + p.max_depth > uint64_t(kContextMax)) return PlanError::ContextLimit;
    return PlanError::Ok;
}

// ---- the exact original accept / reject / residual draw, run ONCE per chain row ----------
enum class LawError : uint8_t { Ok = 0, Missing, BadDraft, BadQ, ZeroResidual, BadState };
inline const char *law_error_name(LawError e) {
    switch (e) {
    case LawError::Ok: return "Ok";
    case LawError::Missing: return "Missing";
    case LawError::BadDraft: return "BadDraft";
    case LawError::BadQ: return "BadQ";
    case LawError::ZeroResidual: return "ZeroResidual";
    case LawError::BadState: return "BadState";
    }
    return "?";
}

struct LawToggles { /* every field false == the exact production law */
    bool q_off_by_one = false;      // read q row r+1 instead of r
    bool no_residual_clamp = false; // residual = p - q without max(.,0)
    bool bonus_by_count = false;    // production's "r+1 < count" instead of the row mark
    bool bonus_in_loop_eos = false; // add an in-loop EOS check to the bonus row
    bool leaf_shares_rng = false;   // leaf bonus continues the fork row's Rng
    bool leaf_skips_eos = false;    // append the bonus even when the corrected token is EOS
    bool mode_gate_plan_rows = false; // spec_verify_mode with plan rows, not chain rows
    bool owner_by_j = false;         // dispatch owner = j % 3 instead of (r0+j) % 3
    bool idx_mod6 = false;           // dispatch slot = j % 6 instead of j / 3
    bool ignore_g_cap = false;       // allow g > 18 into the cyclic exchange
};

// forward.cpp:3118-3200 (verify_one_row), dense-q branch, mirrored decision for decision.
inline LawError verify_lossless_row(const LeafPlan &p, uint32_t r, const RowMark &m,
                                    const std::vector<double> &probs, const double *q,
                                    Rng &vrng, std::vector<double> &residual, uint32_t &out_tok,
                                    bool &out_accepted, const LawToggles &tg = {}) {
    (void)p;
    (void)r;
    const bool as_draft = m.has_draft;
    if (!as_draft) {
        out_tok = sample_distribution(probs, vrng); /* pure target bonus */
        out_accepted = false;
        return LawError::Ok;
    }
    const uint32_t d = m.draft_token;
    if (d >= kVocab) return LawError::BadDraft;
    if (!q) return LawError::BadState;
    const double qd = q[d];
    if (!(qd > 0.0 && qd <= 1.0)) return LawError::BadQ;
    const double u = vrng.uniform01();
    if (u * qd < probs[d]) {
        out_tok = d;
        out_accepted = true;
        return LawError::Ok;
    }
    double z = 0.0;
    for (uint32_t t = 0; t < kVocab; ++t) {
        const double qv = q[t];
        const double rv = tg.no_residual_clamp ? (probs[t] - qv)
                                               : (probs[t] > qv ? probs[t] - qv : 0.0);
        residual[t] = rv;
        z += rv;
    }
    if (!(z > 0.0) || !std::isfinite(z)) return LawError::ZeroResidual;
    out_tok = sample_distribution(residual, vrng);
    out_accepted = false;
    return LawError::Ok;
}

struct WalkOut {
    std::vector<uint32_t> emitted;      /* chain tokens, then the leaf bonus when used */
    uint32_t chain_emitted = 0;         /* tokens produced by chain rows only */
    uint32_t keep_chain_rows = 0;       /* chain rows 0..keep_chain_rows-1 are committed */
    bool rejected = false;
    uint32_t reject_row = kNoRow;
    bool eos_stop = false;
    bool budget_stop = false;
    bool leaf_used = false;
    uint32_t leaf_bonus = 0;
    SpecVerifyMode mode = SpecVerifyMode::Missing;
    LawError err = LawError::Ok;
};

// Caller supplies p for EVERY plan row (including the leaf row) and q for the K draft rows.
inline LawError walk_leaf(const LeafPlan &p, const std::vector<const double *> &p_rows,
                          const std::vector<const double *> &q_rows, bool pending_deterministic,
                          size_t q_probs_size, WalkOut &out, const LawToggles &tg = {}) {
    out = {};
    const uint32_t plan_rows_for_gate = tg.mode_gate_plan_rows ? p.rows : p.chain_rows;
    out.mode = spec_verify_mode(p.sp, pending_deterministic, q_probs_size, plan_rows_for_gate, 0u,
                                0u);
    if (out.mode == SpecVerifyMode::Missing) { out.err = LawError::Missing; return out.err; }
    if (p_rows.size() < p.rows) { out.err = LawError::BadState; return out.err; }
    if (out.mode == SpecVerifyMode::Lossless && p.K && q_rows.size() < p.K) {
        out.err = LawError::BadState;
        return out.err;
    }
    uint32_t remaining = UINT32_MAX;
    if (p.sp.max_tokens != 0) {
        if (p.emitted_before >= p.sp.max_tokens) { out.err = LawError::BadState; return out.err; }
        remaining = p.sp.max_tokens - p.emitted_before;
    }
    std::vector<double> residual(kVocab, 0.0);
    std::vector<double> probs(kVocab, 0.0);
    const uint32_t eos = p.sp.eos_token_id;

    if (out.mode == SpecVerifyMode::Greedy) {
        // runtime_internal.hpp:1664 — target argmax per chain row, EOS checked on EVERY row
        // including the bonus row (production asymmetry against the sampled loop).
        std::vector<uint32_t> target(p.rows);
        for (uint32_t r = 0; r < p.rows; ++r) {
            const double *pr = p_rows[r];
            uint32_t best = 0;
            double bv = -1.0;
            for (uint32_t t = 0; t < kVocab; ++t)
                if (pr[t] > bv) { bv = pr[t]; best = t; }
            target[r] = best;
        }
        uint32_t accepted = 0;
        if (!tg.bonus_by_count) {
            /* exact mirror, runtime_internal.hpp:1664, with rows == the CHAIN row count */
            accepted = greedy_commit_count(target.data(), p.drafts.data(), p.chain_rows,
                                           remaining, eos);
        } else {
            /* MUTATION: production's "r+1 < rows" fed the PLAN row count, so the bonus row is
             * walked as a draft row and the leaf row becomes reachable without the hit test. */
            const uint32_t limit = std::min(p.rows, remaining);
            for (uint32_t r = 0; r < limit; ++r) {
                ++accepted;
                if (eos && target[r] == eos) break;
                if (r + 1u < p.rows) {
                    if (r >= kSpecMaxDrafts) break; /* would read past drafts[] */
                    if (target[r] != p.drafts[r]) break;
                }
            }
        }
        out.emitted.assign(target.begin(), target.begin() + accepted);
        out.chain_emitted = accepted;
        out.keep_chain_rows = std::min(accepted, p.chain_rows);
        for (uint32_t r = 0; r < accepted; ++r) {
            if (eos && target[r] == eos) { out.eos_stop = true; out.keep_chain_rows = r + 1u; break; }
            if (r + 1u < p.chain_rows && target[r] != p.drafts[r]) {
                out.rejected = true;
                out.reject_row = r;
                break;
            }
        }
        if (out.emitted.size() >= remaining) out.budget_stop = true;
        if (out.rejected && p.has_leaf && out.reject_row == p.fork_row && !out.eos_stop &&
            target[p.fork_row] == p.leaf_token && out.emitted.size() < remaining) {
            const double *pl = p_rows[p.leaf_row];
            uint32_t best = 0;
            double bv = -1.0;
            for (uint32_t t = 0; t < kVocab; ++t)
                if (pl[t] > bv) { bv = pl[t]; best = t; }
            out.leaf_used = true;
            out.leaf_bonus = best;
            out.emitted.push_back(best);
        }
        return LawError::Ok;
    }

    // Sampled: Lossless (exact accept/reject/residual) or OneHot (sample-and-match).
    for (uint32_t r = 0; r < p.chain_rows; ++r) {
        if (out.emitted.size() >= remaining) { out.budget_stop = true; break; }
        const RowMark &m = p.mark[r];
        const bool as_draft = tg.bonus_by_count ? (r + 1u < p.rows) : (m.has_draft != 0);
        if (as_draft && r >= kSpecMaxDrafts) { out.err = LawError::BadDraft; return out.err; }
        if (as_draft && out.mode == SpecVerifyMode::Lossless && r >= q_rows.size()) {
            out.err = LawError::BadState;
            return out.err;
        }
        const double *pr = p_rows[r];
        std::copy(pr, pr + kVocab, probs.begin());
        Rng vrng(verify_row_seed(p.sp.seed, p.step_id, p.seq_id, p.emitted_before + r));
        uint32_t tok = 0;
        bool acc = false;
        LawError e = LawError::Ok;
        if (out.mode == SpecVerifyMode::OneHot || p.chain_rows == 1) {
            // runtime_internal.hpp:1636 verify_one_hot: sample the target, match the draft.
            tok = sample_distribution(probs, vrng);
            acc = as_draft && tok == p.drafts[r];
            if (as_draft && p.drafts[r] >= kVocab) e = LawError::BadDraft;
        } else {
            const double *q = nullptr;
            if (as_draft) {
                const uint32_t qi = tg.q_off_by_one ? (r + 1u < q_rows.size() ? r + 1u : r) : r;
                q = q_rows[qi];
            }
            RowMark mm = m;
            mm.has_draft = as_draft ? 1 : 0;
            mm.draft_token = as_draft ? p.drafts[r] : 0u;
            e = verify_lossless_row(p, r, mm, probs, q, vrng, residual, tok, acc, tg);
        }
        if (e != LawError::Ok) { out.err = e; return e; }
        out.emitted.push_back(tok);
        out.chain_emitted = uint32_t(out.emitted.size());
        out.keep_chain_rows = r + 1u;
        if (as_draft) {
            if (acc) {
                if (eos && tok == eos) { out.eos_stop = true; break; }
                continue;
            }
            out.rejected = true;
            out.reject_row = r;
            break;
        }
        /* bonus row: production pushes it with NO in-loop EOS check (sink.emit handles it) */
        if (tg.bonus_in_loop_eos && eos && tok == eos) { out.eos_stop = true; break; }
        break;
    }

    if (out.rejected && p.has_leaf && out.reject_row == p.fork_row &&
        !out.emitted.empty() && out.emitted.back() == p.leaf_token) {
        const bool eos_blocked = eos && out.emitted.back() == eos && !tg.leaf_skips_eos;
        if (!eos_blocked && out.emitted.size() < remaining) {
            const double *pl = p_rows[p.leaf_row];
            std::copy(pl, pl + kVocab, probs.begin());
            Rng lrng(tg.leaf_shares_rng
                         ? verify_row_seed(p.sp.seed, p.step_id, p.seq_id,
                                           p.emitted_before + p.fork_row)
                         : verify_row_seed(p.sp.seed, p.step_id, p.seq_id,
                                           p.emitted_before + p.leaf_row));
            if (tg.leaf_shares_rng) {
                /* continue the fork row's stream: one accept uniform + one residual uniform */
                (void)lrng.uniform01();
                (void)lrng.uniform01();
            }
            out.leaf_used = true;
            out.leaf_bonus = sample_distribution(probs, lrng);
            out.emitted.push_back(out.leaf_bonus);
        }
    }
    return LawError::Ok;
}

// ---- commit map: the ONLY path into sequence state --------------------------------------
struct CommitMap {
    uint32_t rows = 0;
    std::vector<uint8_t> keep;
    std::vector<uint16_t> keep_rows;      /* in position order */
    uint32_t valid_rows = 0;
    uint32_t emitted_count = 0;
    std::vector<uint32_t> ngram_tokens;
    std::vector<uint8_t> ngram_valid;
    uint32_t ngram_rows = 0;
    uint32_t comp_replay_count = 0;
    std::vector<uint16_t> comp_replay_rows;
    uint32_t predecessor_row = 0, predecessor_pos = 0;
    std::vector<uint16_t> rollback_rows;
    uint32_t rollback_count = 0;
    std::vector<uint16_t> ring_restore_rows;
    uint32_t ring_restore_count = 0;
    uint32_t branch_keep_rows[2]{0, 0};
    uint32_t branch_reject_rows[2]{0, 0};
    uint8_t accepted_branch = kBranchB; /* kBranchB == "chain only, no branch adopted" */
    bool leaf_used = false;
    uint32_t processed_advance = 0;
};

inline CommitMap build_commit_map(const LeafPlan &p, const WalkOut &w) {
    CommitMap m;
    m.rows = p.rows;
    m.keep.assign(p.rows, 0);
    m.leaf_used = w.leaf_used;
    m.emitted_count = uint32_t(w.emitted.size());
    for (uint32_t r = 0; r < w.keep_chain_rows && r < p.chain_rows; ++r) {
        m.keep[r] = 1;
        m.keep_rows.push_back(uint16_t(r));
    }
    if (m.keep_rows.empty()) { m.keep[0] = 1; m.keep_rows.push_back(0); }
    if (w.leaf_used) {
        m.keep[p.leaf_row] = 1;
        m.keep_rows.push_back(uint16_t(p.leaf_row));
        m.accepted_branch = kBranchB;
    }
    m.valid_rows = uint32_t(m.keep_rows.size());
    m.processed_advance = m.valid_rows;
    for (uint32_t d = 0; d < m.valid_rows; ++d) {
        const uint32_t r = m.keep_rows[d];
        m.ngram_tokens.push_back(p.mark[r].token);
        m.ngram_valid.push_back(1u);
    }
    m.ngram_rows = m.valid_rows;
    m.comp_replay_count = m.valid_rows;
    m.comp_replay_rows = m.keep_rows;
    m.predecessor_row = m.keep_rows[m.valid_rows - 1u];
    m.predecessor_pos = p.mark[m.predecessor_row].abs_pos;
    for (uint32_t r = 0; r < p.rows; ++r) {
        if (m.keep[r]) {
            if (p.mark[r].branch == kBranchA) ++m.branch_keep_rows[0];
            else if (p.mark[r].branch == kBranchB) ++m.branch_keep_rows[1];
            continue;
        }
        m.rollback_rows.push_back(uint16_t(r));
        if (p.mark[r].branch == kBranchA) ++m.branch_reject_rows[0];
        else if (p.mark[r].branch == kBranchB) ++m.branch_reject_rows[1];
    }
    m.rollback_count = uint32_t(m.rollback_rows.size());
    /* Eager shared-trunk ring restore, D92's bound: only the rejected TRUNK suffix. */
    if (w.keep_chain_rows <= p.trunk_len) {
        const uint32_t first_rejected_trunk = w.keep_chain_rows;
        const uint32_t rejected_trunk = p.trunk_len - first_rejected_trunk + 1u;
        const uint32_t restore = journal_restore_count(rejected_trunk);
        for (uint32_t i = 0; i < restore; ++i)
            m.ring_restore_rows.push_back(uint16_t(first_rejected_trunk + i));
        m.ring_restore_count = restore;
    }
    return m;
}

inline bool verify_commit_map(const LeafPlan &p, const CommitMap &m) {
    if (m.rows != p.rows || m.keep.size() != p.rows) return false;
    if (m.valid_rows == 0 || m.valid_rows != m.keep_rows.size()) return false;
    if (m.valid_rows != m.emitted_count) return false;
    if (m.predecessor_row != m.keep_rows[m.valid_rows - 1u]) return false;
    if (m.predecessor_pos != p.mark[m.predecessor_row].abs_pos) return false;
    uint32_t kept = 0, rejected = 0;
    for (uint32_t r = 0; r < p.rows; ++r) {
        if (m.keep[r]) ++kept; else ++rejected;
    }
    if (kept != m.valid_rows || rejected != m.rollback_count) return false;
    for (uint32_t d = 0; d < m.valid_rows; ++d) {
        const uint32_t r = m.keep_rows[d];
        if (r >= p.rows || !m.keep[r]) return false;
        if (m.ngram_tokens[d] != p.mark[r].token || m.ngram_valid[d] != 1u) return false;
        if (m.comp_replay_rows[d] != m.keep_rows[d]) return false;
        if (d > 0 && p.mark[r].abs_pos != p.mark[m.keep_rows[d - 1u]].abs_pos + 1u) return false;
    }
    /* kept rows must be position-contiguous from p0 */
    if (p.mark[m.keep_rows[0]].abs_pos != p.p0) return false;
    if (m.ngram_rows != m.valid_rows || m.comp_replay_count != m.valid_rows) return false;
    /* the leaf row is kept only on a hit, and only as the LAST kept row */
    if (p.has_leaf) {
        const bool kept_leaf = m.keep[p.leaf_row] != 0;
        if (kept_leaf != m.leaf_used) return false;
        if (kept_leaf && m.predecessor_row != p.leaf_row) return false;
        if (kept_leaf && m.keep_rows[m.valid_rows - 1u] != uint16_t(p.leaf_row)) return false;
    } else if (m.leaf_used) {
        return false;
    }
    for (uint32_t i = 0; i < m.ring_restore_count; ++i) {
        const uint32_t r = m.ring_restore_rows[i];
        if (r >= p.rows || m.keep[r] || p.mark[r].branch != kBranchShared) return false;
    }
    for (uint32_t i = 0; i < m.rollback_count; ++i) {
        const uint32_t r = m.rollback_rows[i];
        if (r >= p.rows || m.keep[r]) return false;
    }
    return true;
}

// ---- structural cost of one extra target row (counts only, never a time) ----------------
struct LeafCost {
    uint32_t target_rows = 0;
    uint32_t drafter_rows = 0;
    uint32_t drafter_messages = 0;
    uint32_t plan_words = 0;
    uint64_t target_reduce_elems = 0;
    uint64_t target_reduce_bytes_fp32 = 0;
    uint64_t deferred_logit_elems = 0;
    double wasted_row_fraction = 0.0;
    double expected_extra_tokens = 0.0;
};
inline LeafCost leaf_cost(const LeafPlan &p, double reach, double reject, double rho) {
    LeafCost c;
    if (!p.has_leaf) return c;
    c.target_rows = 1;
    c.plan_words = kPlanWordsPerRow + kPlanSpecWord;
    c.target_reduce_elems = uint64_t(kTargetRowScaledSites) * kHidden;
    c.target_reduce_bytes_fp32 = c.target_reduce_elems * 4u;
    c.deferred_logit_elems = kVocab;
    c.expected_extra_tokens = reach * reject * rho;
    c.wasted_row_fraction = 1.0 - reach * reject * rho;
    return c;
}

// ---- dispatch ownership (runtime_internal.hpp:2599-2650) --------------------------------
inline uint32_t dispatch_max_owned(uint32_t g) { return (g + 2u) / 3u; }
inline bool dispatch_cyclic_ok(uint32_t g) { return g >= 1u && g <= kCyclicMaxRows; }
inline uint32_t dispatch_first_j(uint32_t rank, uint32_t r0) { return (rank + 3u - (r0 % 3u)) % 3u; }
inline uint32_t dispatch_owner(uint32_t r) { return r % 3u; }
inline uint32_t dispatch_idx(uint32_t j) { return j / 3u; }

// ---- dispatch ownership model (runtime_internal.hpp:2599-2650) -------------------------
// cyclic_verify_exchange: each rank fills local_dec[j/3] for the rows j it owns, one inline
// exchange carries max_owned = (g+2)/3 decisions, then row r = r0+j is read from owner r%3.
struct RowDecision {
    uint32_t tok = 0;
    uint32_t flags = 0; /* bit0 accepted, bit1 error */
};

inline bool dispatch_ownership_consistent(uint32_t r0, uint32_t g) {
    if (!g) return false;
    for (uint32_t j = 0; j < g; ++j) {
        const uint32_t owner = dispatch_owner(r0 + j);
        if (owner >= kWorldSize) return false;
        if ((j % 3u) != dispatch_first_j(owner, r0)) return false;
        if (dispatch_idx(j) >= kLocalDecRows) return false;
    }
    for (uint32_t me = 0; me < kWorldSize; ++me) {
        uint32_t n = 0;
        for (uint32_t j = dispatch_first_j(me, r0); j < g; j += 3u) ++n;
        if (n > kLocalDecRows) return false;
        if (n > dispatch_max_owned(g)) return false;
    }
    return true;
}

struct DispatchSim {
    uint32_t r0 = 0, g = 0;
    std::array<std::array<RowDecision, kLocalDecRows>, kWorldSize> local{};
    std::array<uint8_t, kWorldSize> filled{};

    void fill(uint32_t me, const std::vector<RowDecision> &dec, const LawToggles &tg = {}) {
        filled[me] = 1;
        for (uint32_t j = dispatch_first_j(me, r0); j < g; j += 3u) {
            const uint32_t idx = tg.idx_mod6 ? (j % kLocalDecRows) : dispatch_idx(j);
            if (idx >= kLocalDecRows) continue;
            local[me][idx] = dec[j];
        }
    }
    bool read(uint32_t j, RowDecision &out, const LawToggles &tg = {}) const {
        const uint32_t r = r0 + j;
        const uint32_t owner = tg.owner_by_j ? (j % 3u) : dispatch_owner(r);
        if (owner >= kWorldSize || !filled[owner]) return false;
        const uint32_t idx = tg.idx_mod6 ? (j % kLocalDecRows) : dispatch_idx(j);
        if (idx >= kLocalDecRows) return false;
        out = local[owner][idx];
        return true;
    }
};

} // namespace y05
#endif // Y05_LEAF_FORK_HPP
