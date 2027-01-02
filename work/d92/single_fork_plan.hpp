// single_fork_plan.hpp — extractable single-fork verification planning header.
//
// Grounded in reference-v8 production types/constants (runtime_internal.hpp):
//   RowPlan, SampleParams, SeqState, SpecPages, journal_restore_count,
//   kSpecMaxRows/kSpecBatchRows/kSpecMaxDrafts/kSpecCompMaxRows, kWindow
//   (== HM_PAGE_TOKENS), kLayers, kKVDim, kExperts, kTopK, HM_CONTEXT_MAX,
//   kVocab.  Include after "runtime_internal.hpp".  Host-compilable; contains
//   no device calls and no generic tree support: exactly a shared trunk plus
//   two candidate continuations (one fork).
//
// Contract:
//  * Layout order is always
//      row 0                         anchor token at p0 (depth 0)
//      rows 1..shared_len            shared trunk tokens at p0+1..p0+shared_len
//      rows baseA..baseA+lenA-1      branch A at p0+shared_len+1..+lenA
//      rows baseB..baseB+lenB-1      branch B at p0+shared_len+1..+lenB
//  * Shape-stable leaf positions: base rows, leaf rows, leaf depths/absolute
//    positions and the row count are pure functions of (p0, shared_len,
//    lenA, lenB), never of token values or target outcomes.
//  * Attention context: committed prefix positions < p0, plus the row's
//    explicit ancestor plan-row ranges (<=2 contiguous ranges).  Branch A
//    rows never include branch B rows; branch B rows never include branch A.
//  * Explicit isolation contract for every persisted state class:
//      KV          branch overlays only; shared prefix/trunk untouched until
//                  commit; rejected branch pages are never adopted/referenced.
//      n-gram      TokenHistory is not written during verification; eng_hist
//                  is rebuilt from snapshot + commit-map path tokens.
//      compressor  branch-local shadow state; commit replays only keep rows.
//      router      per-plan-row scratch; only predecessor_row may feed the
//                  drafter; rejected route rows never persist.
//      drafter     per-row x_norm/topk saves; commit installs only
//                  predecessor_row = keep_rows[valid_rows-1].
#ifndef HM_SFV_SINGLE_FORK_PLAN_HPP
#define HM_SFV_SINGLE_FORK_PLAN_HPP

#include "runtime_internal.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

namespace hmrt::sfv {

inline constexpr uint8_t kForkBranchShared = 0;
inline constexpr uint8_t kForkBranchA = 1;
inline constexpr uint8_t kForkBranchB = 2;
inline constexpr uint32_t kForkNone = UINT32_MAX;
inline constexpr uint16_t kForkNoRow = UINT16_MAX;
inline constexpr uint32_t kForkBranches = 2;

static_assert(kSpecMaxRows == kSpecMaxDrafts + 1);
static_assert(kSpecMaxRows <= kSpecBatchRows);
static_assert(kSpecCompMaxRows >= kSpecBatchRows);
static_assert(kWindow == HM_PAGE_TOKENS);
static_assert(kSpecMaxRows <= 65534, "row indices are uint16_t with kForkNoRow sentinel");

struct ForkKeyRanges {
    uint8_t count = 0; /* 0..2 contiguous half-open ranges of plan-row indices */
    std::array<uint16_t, 2> begin{};
    std::array<uint16_t, 2> end{};

    bool contains(uint16_t row) const {
        for (uint8_t i = 0; i < count && i < 2; ++i)
            if (row >= begin[i] && row < end[i]) return true;
        return false;
    }
};

struct ForkRowPlan {
    RowPlan row{};              /* production RowPlan-compatible descriptor */
    uint16_t depth = 0;         /* absolute depth from p0 (row0 anchor = 0) */
    uint16_t parent_row = kForkNoRow;
    uint8_t branch = kForkBranchShared;
    uint8_t leaf_owner = 0;     /* 0 none, 1 branch A leaf, 2 branch B leaf */
    ForkKeyRanges ancestors{};  /* plan-row keys this row may attend */
};

struct ForkBranchPlan {
    uint32_t len = 0;
    uint32_t base_row = 0;
    uint32_t leaf_row = 0;
    uint32_t leaf_depth = 0;    /* depth (and absolute position offset) of leaf token input */
    uint32_t leaf_pos = 0;      /* p0 + leaf_depth */
    std::array<uint32_t, kSpecMaxDrafts> tokens{};
};

struct SingleForkPlan {
    uint64_t step_id = 0;
    uint32_t seq_id = 0;
    uint32_t slot_index = 0;
    uint32_t p0 = 0;            /* SeqState::processed at plan anchor */
    uint32_t emitted_before = 0;
    uint32_t anchor_token = 0;  /* row 0 token */
    uint32_t max_tokens = 0;    /* 0 = unlimited (production SampleParams::max_tokens) */
    uint32_t shared_len = 0;
    std::array<uint32_t, kSpecMaxDrafts> shared_tokens{};
    ForkBranchPlan branch[kForkBranches]{};
    uint32_t rows = 0;          /* total V */
    uint32_t fork_row = 0;      /* row whose logits predict first branch token (= shared_len) */
    SampleParams sp{};
    std::array<ForkRowPlan, kSpecMaxRows> layout{};

    uint32_t row_at_depth(uint32_t depth, uint32_t accepted_branch) const {
        if (depth == 0) return 0;
        if (depth <= shared_len) return depth;
        if (accepted_branch >= kForkBranches) return kForkNone;
        const auto &b = branch[accepted_branch];
        const uint32_t off = depth - shared_len - 1;
        return off < b.len ? b.base_row + off : kForkNone;
    }
    uint32_t path_drafts(uint32_t b) const { return shared_len + branch[b].len; }
};

struct ForkShape {
    uint32_t p0 = 0, shared_len = 0, rows = 0, fork_row = 0;
    uint32_t len[kForkBranches]{};
    uint32_t base_row[kForkBranches]{};
    uint32_t leaf_row[kForkBranches]{};
    uint32_t leaf_depth[kForkBranches]{};
    uint32_t leaf_pos[kForkBranches]{};
    bool operator==(const ForkShape &) const = default;
};

inline ForkShape fork_shape(const SingleForkPlan &p) {
    ForkShape s;
    s.p0 = p.p0;
    s.shared_len = p.shared_len;
    s.rows = p.rows;
    s.fork_row = p.fork_row;
    for (uint32_t b = 0; b < kForkBranches; ++b) {
        s.len[b] = p.branch[b].len;
        s.base_row[b] = p.branch[b].base_row;
        s.leaf_row[b] = p.branch[b].leaf_row;
        s.leaf_depth[b] = p.branch[b].leaf_depth;
        s.leaf_pos[b] = p.branch[b].leaf_pos;
    }
    return s;
}

inline bool same_shape(const SingleForkPlan &a, const SingleForkPlan &b) {
    return fork_shape(a) == fork_shape(b);
}

enum class ForkPlanError : uint8_t {
    Ok = 0,
    BadShape,
    TooManyRows,
    BadToken,
    BadPosition,
    BadLeaf,
    BadAncestors,
    ContextLimit,
    BadState,
};

inline const char *fork_plan_error_name(ForkPlanError e) {
    switch (e) {
    case ForkPlanError::Ok: return "Ok";
    case ForkPlanError::BadShape: return "BadShape";
    case ForkPlanError::TooManyRows: return "TooManyRows";
    case ForkPlanError::BadToken: return "BadToken";
    case ForkPlanError::BadPosition: return "BadPosition";
    case ForkPlanError::BadLeaf: return "BadLeaf";
    case ForkPlanError::BadAncestors: return "BadAncestors";
    case ForkPlanError::ContextLimit: return "ContextLimit";
    case ForkPlanError::BadState: return "BadState";
    }
    return "?";
}

/* Fail-closed sampling mode gate: token-match single-fork walk is exact for
 * greedy and one-hot/sample-and-match (production deterministic/suffix drafts).
 * General q-distribution Lossless verification at a fork needs a joint proposal
 * distribution over the branch children; callers must keep the linear path for
 * that mode instead of approximating per-child acceptance. */
inline bool single_fork_supports_sampling(const SampleParams &sp, bool pending_deterministic) {
    return spec_greedy(sp) || pending_deterministic;
}

struct SingleForkInput {
    uint64_t step_id = 0;
    uint32_t seq_id = 0;
    uint32_t slot_index = 0;
    uint32_t p0 = 0;
    uint32_t emitted = 0;
    uint32_t anchor_token = 0;
    uint32_t max_tokens = 0;
    SampleParams sp{};
    uint32_t shared_len = 0;
    std::array<uint32_t, kSpecMaxDrafts> shared_tokens{};
    uint32_t branch_len[kForkBranches]{};
    std::array<uint32_t, kSpecMaxDrafts> branch_tokens[kForkBranches]{};
};

inline ForkPlanError validate_single_fork_plan(const SingleForkPlan &p,
                                               const SeqState *seq);

inline ForkPlanError build_single_fork_plan(const SingleForkInput &in, SingleForkPlan &out) {
    out = {};
    out.step_id = in.step_id;
    out.seq_id = in.seq_id;
    out.slot_index = in.slot_index;
    out.p0 = in.p0;
    out.emitted_before = in.emitted;
    out.anchor_token = in.anchor_token;
    out.max_tokens = in.max_tokens;
    out.sp = in.sp;
    out.shared_len = in.shared_len;
    if (in.shared_len > kSpecMaxDrafts) return ForkPlanError::BadShape;
    out.shared_tokens = in.shared_tokens;
    out.branch[0].len = in.branch_len[0];
    out.branch[0].tokens = in.branch_tokens[0];
    out.branch[1].len = in.branch_len[1];
    out.branch[1].tokens = in.branch_tokens[1];
    if (!in.branch_len[0] || !in.branch_len[1]) return ForkPlanError::BadShape;
    if (in.branch_len[0] > kSpecMaxDrafts || in.branch_len[1] > kSpecMaxDrafts)
        return ForkPlanError::TooManyRows;
    const uint64_t rows64 = 1ull + in.shared_len + in.branch_len[0] + in.branch_len[1];
    if (rows64 > kSpecMaxRows || rows64 > kSpecBatchRows) return ForkPlanError::TooManyRows;
    out.rows = uint32_t(rows64);
    out.fork_row = in.shared_len;
    out.branch[0].base_row = 1u + in.shared_len;
    out.branch[0].leaf_row = out.branch[0].base_row + in.branch_len[0] - 1u;
    out.branch[0].leaf_depth = in.shared_len + in.branch_len[0];
    out.branch[0].leaf_pos = in.p0 + out.branch[0].leaf_depth;
    out.branch[1].base_row = out.branch[0].base_row + in.branch_len[0];
    out.branch[1].leaf_row = out.branch[1].base_row + in.branch_len[1] - 1u;
    out.branch[1].leaf_depth = in.shared_len + in.branch_len[1];
    out.branch[1].leaf_pos = in.p0 + out.branch[1].leaf_depth;
    const uint32_t max_depth = out.branch[0].leaf_depth > out.branch[1].leaf_depth
                                   ? out.branch[0].leaf_depth
                                   : out.branch[1].leaf_depth;
    if (uint64_t(in.p0) + 1u + max_depth > uint64_t(HM_CONTEXT_MAX))
        return ForkPlanError::ContextLimit;

    auto fill_row = [&](uint32_t r, uint32_t depth, uint32_t token, uint8_t branch,
                        uint16_t parent, uint8_t leaf_owner) {
        auto &fr = out.layout[r];
        fr.row.seq_id = in.seq_id;
        fr.row.abs_pos = in.p0 + depth;
        fr.row.token_id = token;
        fr.row.kind = 0;
        fr.row.slot_index = in.slot_index;
        fr.row.image_embed_row = UINT32_MAX;
        fr.row.flags = 1u | 2u; /* engram valid | emit logits, as spec verify rows */
        fr.depth = uint16_t(depth);
        fr.parent_row = parent;
        fr.branch = branch;
        fr.leaf_owner = leaf_owner;
        fr.ancestors = {};
    };
    fill_row(0, 0, in.anchor_token, kForkBranchShared, kForkNoRow, 0);
    for (uint32_t d = 1; d <= in.shared_len; ++d) {
        fill_row(d, d, in.shared_tokens[d - 1], kForkBranchShared,
                 uint16_t(d - 1), 0);
        auto &fr = out.layout[d];
        fr.ancestors.count = 1;
        fr.ancestors.begin[0] = 0;
        fr.ancestors.end[0] = uint16_t(d);
    }
    for (uint32_t j = 0; j < in.branch_len[0]; ++j) {
        const uint32_t r = out.branch[0].base_row + j;
        const uint32_t depth = in.shared_len + 1u + j;
        const uint16_t parent = j == 0 ? uint16_t(out.fork_row)
                                       : uint16_t(r - 1u);
        fill_row(r, depth, in.branch_tokens[0][j], kForkBranchA, parent,
                 uint8_t(j + 1u == in.branch_len[0] ? 1 : 0));
        auto &fr = out.layout[r];
        /* Rows 0..r-1 are trunk + earlier A rows, contiguous. */
        fr.ancestors.count = 1;
        fr.ancestors.begin[0] = 0;
        fr.ancestors.end[0] = uint16_t(r);
    }
    for (uint32_t j = 0; j < in.branch_len[1]; ++j) {
        const uint32_t r = out.branch[1].base_row + j;
        const uint32_t depth = in.shared_len + 1u + j;
        const uint16_t parent = j == 0 ? uint16_t(out.fork_row)
                                       : uint16_t(r - 1u);
        fill_row(r, depth, in.branch_tokens[1][j], kForkBranchB, parent,
                 uint8_t(j + 1u == in.branch_len[1] ? 2 : 0));
        auto &fr = out.layout[r];
        /* Trunk rows 0..fork_row, then earlier B rows only; A rows excluded. */
        fr.ancestors.count = j == 0 ? 1 : 2;
        fr.ancestors.begin[0] = 0;
        fr.ancestors.end[0] = uint16_t(out.fork_row + 1u);
        if (j) {
            fr.ancestors.begin[1] = uint16_t(out.branch[1].base_row);
            fr.ancestors.end[1] = uint16_t(r);
        }
    }
    return validate_single_fork_plan(out, nullptr);
}

inline ForkPlanError validate_single_fork_plan(const SingleForkPlan &p,
                                               const SeqState *seq) {
    if (p.shared_len > kSpecMaxDrafts) return ForkPlanError::BadShape;
    const uint32_t la = p.branch[0].len, lb = p.branch[1].len;
    if (!la || !lb || la > kSpecMaxDrafts || lb > kSpecMaxDrafts) return ForkPlanError::BadShape;
    const uint64_t rows64 = 1ull + p.shared_len + la + lb;
    if (rows64 > kSpecMaxRows || rows64 > kSpecBatchRows) return ForkPlanError::TooManyRows;
    if (p.rows != uint32_t(rows64)) return ForkPlanError::BadShape;
    if (p.fork_row != p.shared_len) return ForkPlanError::BadShape;
    if (p.anchor_token >= uint32_t(kVocab)) return ForkPlanError::BadToken;
    if (p.branch[0].base_row != 1u + p.shared_len ||
        p.branch[1].base_row != p.branch[0].base_row + la)
        return ForkPlanError::BadShape;
    for (uint32_t b = 0; b < kForkBranches; ++b) {
        const auto &br = p.branch[b];
        if (br.leaf_row != br.base_row + br.len - 1u) return ForkPlanError::BadLeaf;
        if (br.leaf_depth != p.shared_len + br.len) return ForkPlanError::BadLeaf;
        if (br.leaf_pos != p.p0 + br.leaf_depth) return ForkPlanError::BadLeaf;
        for (uint32_t j = 0; j < br.len; ++j)
            if (br.tokens[j] >= uint32_t(kVocab)) return ForkPlanError::BadToken;
    }
    for (uint32_t j = 0; j < p.shared_len; ++j)
        if (p.shared_tokens[j] >= uint32_t(kVocab)) return ForkPlanError::BadToken;
    const uint32_t max_depth = p.branch[0].leaf_depth > p.branch[1].leaf_depth
                                   ? p.branch[0].leaf_depth : p.branch[1].leaf_depth;
    if (uint64_t(p.p0) + 1u + max_depth > uint64_t(HM_CONTEXT_MAX))
        return ForkPlanError::ContextLimit;
    if (p.max_tokens && p.emitted_before >= p.max_tokens) return ForkPlanError::BadPosition;

    auto expected_parent = [&](uint32_t r, uint8_t branch) -> uint16_t {
        if (r == 0) return kForkNoRow;
        if (branch == kForkBranchShared) return uint16_t(r - 1u);
        const auto &br = p.branch[branch - 1u];
        if (r == br.base_row) return uint16_t(p.fork_row);
        return uint16_t(r - 1u);
    };
    for (uint32_t r = 0; r < p.rows; ++r) {
        const auto &fr = p.layout[r];
        if (fr.row.seq_id != p.seq_id || fr.row.slot_index != p.slot_index ||
            fr.row.kind != 0 || fr.row.image_embed_row != UINT32_MAX ||
            fr.row.flags != 3u || fr.row.token_id >= uint32_t(kVocab))
            return ForkPlanError::BadToken;
        if (fr.row.abs_pos != p.p0 + fr.depth) return ForkPlanError::BadPosition;
        if (fr.parent_row != expected_parent(r, fr.branch))
            return ForkPlanError::BadShape;
        if (fr.branch == kForkBranchShared) {
            if (r == 0) {
                if (fr.depth != 0 || fr.row.token_id != p.anchor_token ||
                    fr.ancestors.count != 0)
                    return ForkPlanError::BadShape;
            } else {
                if (r > p.shared_len || fr.depth != r ||
                    fr.row.token_id != p.shared_tokens[r - 1u])
                    return ForkPlanError::BadShape;
                if (fr.ancestors.count != 1 || fr.ancestors.begin[0] != 0 ||
                    fr.ancestors.end[0] != uint16_t(r))
                    return ForkPlanError::BadAncestors;
            }
            if (fr.leaf_owner != 0) return ForkPlanError::BadLeaf;
        } else {
            const uint32_t b = fr.branch == kForkBranchA ? 0u : 1u;
            const auto &br = p.branch[b];
            if (r < br.base_row || r > br.leaf_row) return ForkPlanError::BadShape;
            const uint32_t j = r - br.base_row;
            if (fr.depth != p.shared_len + 1u + j ||
                fr.row.token_id != br.tokens[j])
                return ForkPlanError::BadShape;
            if (fr.leaf_owner != (j + 1u == br.len ? b + 1u : 0u))
                return ForkPlanError::BadLeaf;
            bool ok = false;
            if (b == 0) {
                ok = fr.ancestors.count == 1 && fr.ancestors.begin[0] == 0 &&
                     fr.ancestors.end[0] == uint16_t(r);
            } else {
                if (j == 0) {
                    ok = fr.ancestors.count == 1 && fr.ancestors.begin[0] == 0 &&
                         fr.ancestors.end[0] == uint16_t(p.fork_row + 1u);
                } else {
                    ok = fr.ancestors.count == 2 && fr.ancestors.begin[0] == 0 &&
                         fr.ancestors.end[0] == uint16_t(p.fork_row + 1u) &&
                         fr.ancestors.begin[1] == uint16_t(br.base_row) &&
                         fr.ancestors.end[1] == uint16_t(r);
                }
            }
            if (!ok) return ForkPlanError::BadAncestors;
            /* No sibling row may ever be an ancestor. */
            const uint32_t other = 1u - b;
            for (uint32_t s = p.branch[other].base_row;
                 s < p.branch[other].base_row + p.branch[other].len; ++s)
                if (fr.ancestors.contains(uint16_t(s))) return ForkPlanError::BadAncestors;
        }
    }
    if (seq) {
        if (seq->seq_id != p.seq_id || seq->processed != p.p0 ||
            seq->emitted != p.emitted_before)
            return ForkPlanError::BadState;
        if (seq->slot >= 0 && uint32_t(seq->slot) != p.slot_index)
            return ForkPlanError::BadState;
    }
    return ForkPlanError::Ok;
}

enum class ForkStopReason : uint8_t {
    Bonus = 0,     /* all drafts on the selected path accepted; bonus token from leaf row */
    Mismatch = 1,  /* target prediction differs from expected draft; corrected token emitted */
    Eos = 2,       /* emitted token is EOS */
    MaxTokens = 3, /* output budget reached */
    Invalid = 4,
};

struct ForkWalkInput {
    /* Target predicted next token for every plan row (in layout order): greedy
     * argmax or one-hot/sample-and-match target draw. */
    std::array<uint32_t, kSpecMaxRows> target_token{};
    uint32_t remaining = UINT32_MAX;
    uint32_t eos_token_id = kEosId;
};

struct ForkWalkResult {
    ForkStopReason reason = ForkStopReason::Invalid;
    uint32_t emitted_count = 0;
    std::array<uint32_t, kSpecMaxRows> emitted_tokens{};
    uint32_t accepted_branch = kForkNone; /* 0 A, 1 B, kForkNone if none */
    uint32_t accepted_drafts = 0;
    uint32_t valid_rows = 0; /* kept input rows = emitted_count */
    bool eos = false;
};

inline ForkWalkResult walk_single_fork(const SingleForkPlan &p, const ForkWalkInput &in) {
    ForkWalkResult out;
    if (validate_single_fork_plan(p, nullptr) != ForkPlanError::Ok) return out;
    if (in.remaining == 0) return out;
    uint32_t emitted = 0;
    auto emit = [&](uint32_t tok) -> bool {
        if (emitted >= in.remaining || emitted >= kSpecMaxRows) return false;
        out.emitted_tokens[emitted++] = tok;
        return true;
    };
    uint32_t accepted_drafts = 0;
    uint32_t accepted_branch = kForkNone;

    auto finish = [&](ForkStopReason reason, bool eos) {
        out.reason = reason;
        out.emitted_count = emitted;
        out.valid_rows = emitted; /* >0 assumed */
        out.accepted_drafts = accepted_drafts;
        out.accepted_branch = accepted_branch;
        out.eos = eos;
        return out;
    };

    /* Shared trunk: row d-1 predicts depth d, compared with shared_tokens[d-1]. */
    for (uint32_t d = 1; d <= p.shared_len; ++d) {
        if (emitted >= in.remaining || emitted >= kSpecMaxRows)
            return finish(ForkStopReason::MaxTokens, false);
        const uint32_t tok = in.target_token[d - 1];
        if (tok >= uint32_t(kVocab)) return out;
        if (!emit(tok)) return finish(ForkStopReason::MaxTokens, false);
        if (in.eos_token_id && tok == in.eos_token_id)
            return finish(ForkStopReason::Eos, true);
        if (tok != p.shared_tokens[d - 1])
            return finish(ForkStopReason::Mismatch, false);
        ++accepted_drafts;
        if (emitted >= in.remaining || emitted >= kSpecMaxRows)
            return finish(ForkStopReason::MaxTokens, false);
    }

    /* Fork decision row: p.fork_row predicts depth shared_len+1. */
    const uint32_t fork_pred = in.target_token[p.fork_row];
    if (fork_pred >= uint32_t(kVocab)) return out;
    uint32_t chosen = kForkNone;
    /* Identical first token on both branches: canonical branch A, no double count. */
    if (fork_pred == p.branch[0].tokens[0]) chosen = 0;
    else if (fork_pred == p.branch[1].tokens[0]) chosen = 1;
    if (chosen == kForkNone) {
        if (!emit(fork_pred)) return finish(ForkStopReason::MaxTokens, false);
        const bool eos = in.eos_token_id && fork_pred == in.eos_token_id;
        return finish(eos ? ForkStopReason::Eos : ForkStopReason::Mismatch, eos);
    }
    accepted_branch = chosen;
    const auto &br = p.branch[chosen];
    if (!emit(fork_pred)) return finish(ForkStopReason::MaxTokens, false);
    if (in.eos_token_id && fork_pred == in.eos_token_id)
        return finish(ForkStopReason::Eos, true);
    ++accepted_drafts;
    if (emitted >= in.remaining || emitted >= kSpecMaxRows)
        return finish(ForkStopReason::MaxTokens, false);

    /* Branch token j>=1 is predicted by the row holding token j-1. */
    for (uint32_t j = 1; j < br.len; ++j) {
        const uint32_t predicting_row = br.base_row + j - 1u;
        const uint32_t tok = in.target_token[predicting_row];
        if (tok >= uint32_t(kVocab)) return out;
        if (!emit(tok)) return finish(ForkStopReason::MaxTokens, false);
        if (in.eos_token_id && tok == in.eos_token_id)
            return finish(ForkStopReason::Eos, true);
        if (tok != br.tokens[j])
            return finish(ForkStopReason::Mismatch, false);
        ++accepted_drafts;
        if (emitted >= in.remaining || emitted >= kSpecMaxRows)
            return finish(ForkStopReason::MaxTokens, false);
    }
    /* Leaf row predicts the bonus token (not compared to a draft). */
    const uint32_t bonus = in.target_token[br.leaf_row];
    if (bonus >= uint32_t(kVocab)) return out;
    if (emitted >= in.remaining || emitted >= kSpecMaxRows)
        return finish(ForkStopReason::MaxTokens, false);
    emit(bonus);
    const bool eos = in.eos_token_id && bonus == in.eos_token_id;
    if (emitted >= in.remaining || emitted >= kSpecMaxRows)
        return finish(eos ? ForkStopReason::Eos : ForkStopReason::MaxTokens, eos);
    return finish(eos ? ForkStopReason::Eos : ForkStopReason::Bonus, eos);
}

struct ForkCommitMap {
    uint32_t rows = 0;
    uint32_t valid_rows = 0;   /* kept input rows (= emitted_count in valid walks) */
    uint32_t emitted_count = 0;
    uint32_t accepted_branch = kForkNone;
    uint32_t accepted_drafts = 0;
    uint16_t predecessor_row = 0; /* last kept row; drafter/router save source */
    uint32_t predecessor_pos = 0;
    bool eos = false;
    ForkStopReason reason = ForkStopReason::Invalid;
    std::array<uint32_t, kSpecMaxRows> emitted_tokens{};
    std::array<uint8_t, kSpecMaxRows> keep{}; /* per plan row */
    std::array<uint16_t, kSpecMaxRows> keep_rows{}; /* accepted path, depth order */
    std::array<uint16_t, kSpecMaxRows> rollback_rows{}; /* rejected plan rows */
    uint32_t rollback_count = 0;
    std::array<uint16_t, kSpecMaxRows> ring_restore_rows{}; /* eager-trunk journal restore */
    uint32_t ring_restore_count = 0;
    uint32_t branch_keep_rows[kForkBranches]{};
    uint32_t branch_reject_rows[kForkBranches]{};
    /* n-gram/eng_hist rebuild inputs: accepted path tokens in depth order. */
    std::array<uint32_t, kSpecMaxRows> ngram_tokens{};
    std::array<uint8_t, kSpecMaxRows> ngram_valid{};
    uint32_t ngram_rows = 0;
    /* compressor replay rows (same as keep_rows; kept explicitly for clarity) */
    std::array<uint16_t, kSpecMaxRows> comp_replay_rows{};
    uint32_t comp_replay_count = 0;
};

inline ForkCommitMap build_fork_commit_map(const SingleForkPlan &p,
                                           const ForkWalkResult &w) {
    ForkCommitMap m;
    m.rows = p.rows;
    if (w.reason == ForkStopReason::Invalid || !w.valid_rows ||
        w.valid_rows != w.emitted_count || w.valid_rows > p.rows)
        return m;
    m.valid_rows = w.valid_rows;
    m.emitted_count = w.emitted_count;
    m.accepted_branch = w.accepted_branch;
    m.accepted_drafts = w.accepted_drafts;
    m.eos = w.eos;
    m.reason = w.reason;
    for (uint32_t i = 0; i < w.emitted_count; ++i)
        m.emitted_tokens[i] = w.emitted_tokens[i];
    /* Kept rows are the contiguous prefix depths 0..valid_rows-1 on the
     * accepted path. They are not a contiguous slice of the plan layout when
     * branch B is accepted (branch A rows sit between trunk and B). */
    for (uint32_t d = 0; d < m.valid_rows; ++d) {
        const uint32_t r = p.row_at_depth(d, w.accepted_branch);
        if (r == kForkNone || r >= p.rows) return ForkCommitMap{};
        m.keep_rows[d] = uint16_t(r);
        m.keep[r] = 1;
        m.ngram_tokens[d] = p.layout[r].row.token_id;
        m.ngram_valid[d] = p.layout[r].row.kind == 0 ? 1u : 0u;
    }
    m.ngram_rows = m.valid_rows;
    m.comp_replay_count = m.valid_rows;
    for (uint32_t d = 0; d < m.comp_replay_count; ++d)
        m.comp_replay_rows[d] = m.keep_rows[d];
    m.predecessor_row = m.keep_rows[m.valid_rows - 1u];
    m.predecessor_pos = p.layout[m.predecessor_row].row.abs_pos;

    for (uint32_t r = 0; r < p.rows; ++r) {
        if (m.keep[r]) {
            if (p.layout[r].branch == kForkBranchA) ++m.branch_keep_rows[0];
            else if (p.layout[r].branch == kForkBranchB) ++m.branch_keep_rows[1];
            continue;
        }
        m.rollback_rows[m.rollback_count++] = uint16_t(r);
        if (p.layout[r].branch == kForkBranchA) ++m.branch_reject_rows[0];
        else if (p.layout[r].branch == kForkBranchB) ++m.branch_reject_rows[1];
    }
    /* Eager shared-trunk ring restore map. Trunk rows are 1..shared_len; row 0
     * is the anchor and is always kept when emitted_count>0.  Production
     * window_restore_span restores the first journal_restore_count(rejected)
     * rows of a contiguous rejected suffix; fork keeps the same bound for the
     * rejected trunk portion only. Branch overlays are dropped, not restored. */
    if (m.valid_rows <= p.shared_len) {
        const uint32_t first_rejected_trunk = m.valid_rows; /* row index == depth */
        const uint32_t rejected_trunk = p.shared_len - first_rejected_trunk + 1u;
        const uint32_t restore = journal_restore_count(rejected_trunk);
        for (uint32_t i = 0; i < restore; ++i)
            m.ring_restore_rows[m.ring_restore_count++] =
                uint16_t(first_rejected_trunk + i);
    }
    return m;
}

inline bool verify_commit_map(const SingleForkPlan &p, const ForkCommitMap &m) {
    if (m.valid_rows == 0 || m.valid_rows != m.emitted_count ||
        m.valid_rows > p.rows || m.rows != p.rows)
        return false;
    if (m.predecessor_row != m.keep_rows[m.valid_rows - 1u]) return false;
    if (m.predecessor_pos != p.layout[m.predecessor_row].row.abs_pos) return false;
    uint32_t kept = 0, rejected = 0;
    for (uint32_t r = 0; r < p.rows; ++r) {
        if (m.keep[r]) ++kept; else ++rejected;
    }
    if (kept != m.valid_rows || rejected != m.rollback_count) return false;
    if (m.accepted_branch >= kForkBranches) {
        for (uint32_t r = 0; r < p.rows; ++r)
            if (m.keep[r] && p.layout[r].branch != kForkBranchShared) return false;
    } else {
        const uint8_t allowed = uint8_t(m.accepted_branch + 1u);
        for (uint32_t r = 0; r < p.rows; ++r)
            if (m.keep[r] && p.layout[r].branch != kForkBranchShared &&
                p.layout[r].branch != allowed)
                return false;
    }
    for (uint32_t d = 0; d < m.valid_rows; ++d) {
        const uint32_t r = p.row_at_depth(d, m.accepted_branch);
        if (r == kForkNone || m.keep_rows[d] != uint16_t(r) || !m.keep[r]) return false;
        if (m.ngram_tokens[d] != p.layout[r].row.token_id ||
            m.ngram_valid[d] != uint8_t(p.layout[r].row.kind == 0 ? 1u : 0u))
            return false;
        if (d > p.shared_len && m.accepted_branch >= kForkBranches) return false;
        if (m.comp_replay_rows[d] != m.keep_rows[d]) return false;
    }
    if (m.ngram_rows != m.valid_rows || m.comp_replay_count != m.valid_rows) return false;
    for (uint32_t i = 0; i < m.ring_restore_count; ++i) {
        const uint32_t r = m.ring_restore_rows[i];
        if (r >= p.rows || m.keep[r] || p.layout[r].branch != kForkBranchShared) return false;
    }
    for (uint32_t i = 0; i < m.rollback_count; ++i) {
        const uint32_t r = m.rollback_rows[i];
        if (r >= p.rows || m.keep[r]) return false;
    }
    return true;
}

/* Linear chain equivalence descriptor for differential testing against the
 * unmodified production chain path.  Given a fork walk result, the reference
 * chain is:
 *   - Mismatch: drafts = emitted[0..n-2] + one rejected draft != emitted[n-1];
 *     rows = n+1, mismatch at prediction n-1, emitted n, valid_rows n.
 *   - Bonus/Eos/MaxTokens: drafts = emitted[0..n-2]; rows = n; all drafts
 *     accepted (or stop at EOS/budget), emitted n, valid_rows n.
 */
/* Explicit production-facing isolation contract for the five persisted state
 * classes.  Verification may write only plan-row scratch / branch overlays;
 * commit maps are the sole path into SeqState. */
struct ForkIsolationContract {
    static constexpr bool kv_branch_overlays_only = true;
    static constexpr bool kv_rejected_overlay_pages_released = true;
    static constexpr bool ngram_token_history_read_only_until_emit = true;
    static constexpr bool ngram_eng_hist_branch_shadow = true;
    static constexpr bool compressor_branch_shadow_state = true;
    static constexpr bool compressor_commit_replays_keep_rows_only = true;
    static constexpr bool router_route_rows_plan_scratch_only = true;
    static constexpr bool router_predecessor_row_from_commit_map = true;
    static constexpr bool drafter_saves_row_from_commit_map = true;
    static constexpr bool drafter_pending_q_cleared_after_commit = true;
};

inline bool materialize_row_plans(const SingleForkPlan &p, std::span<RowPlan> out) {
    if (out.size() < p.rows) return false;
    for (uint32_t r = 0; r < p.rows; ++r) out[r] = p.layout[r].row;
    return true;
}

struct LinearEquivalent {
    uint32_t rows = 0;
    uint32_t drafts = 0;
    std::array<uint32_t, kSpecMaxDrafts> draft_tokens{};
    uint32_t expected_valid_rows = 0;
    uint32_t expected_emitted = 0;
    bool rejects = false;
};

inline LinearEquivalent linear_equivalent(const SingleForkPlan &p, const ForkWalkResult &w) {
    LinearEquivalent e;
    if (w.reason == ForkStopReason::Invalid || !w.emitted_count) return e;
    e.expected_emitted = w.emitted_count;
    e.expected_valid_rows = w.valid_rows;
    e.rejects = w.reason == ForkStopReason::Mismatch;
    if (e.rejects) {
        if (!w.emitted_count || w.emitted_count > kSpecMaxDrafts) return LinearEquivalent{};
        for (uint32_t i = 0; i + 1 < w.emitted_count; ++i)
            e.draft_tokens[i] = w.emitted_tokens[i];
        uint32_t wrong = (w.emitted_tokens[w.emitted_count - 1u] + 1u) % uint32_t(kVocab);
        if (wrong == w.emitted_tokens[w.emitted_count - 1u]) ++wrong;
        e.draft_tokens[w.emitted_count - 1u] = wrong;
        e.drafts = w.emitted_count;
        e.rows = e.drafts + 1u;
    } else {
        if (w.emitted_count < 1 || w.emitted_count - 1u > kSpecMaxDrafts) return LinearEquivalent{};
        for (uint32_t i = 0; i + 1 < w.emitted_count; ++i)
            e.draft_tokens[i] = w.emitted_tokens[i];
        e.drafts = w.emitted_count - 1u;
        e.rows = e.expected_emitted;
    }
    if (e.rows > kSpecMaxRows) return LinearEquivalent{};
    (void)p;
    return e;
}

} // namespace hmrt::sfv

#endif // HM_SFV_SINGLE_FORK_PLAN_HPP
