// spec_leaf_fork.hpp — opt-in two-leaf speculative verify: one extra frozen
// alternative row at the same absolute position as the primary leaf.
//
// Host only. No device calls, no HIP, no change to any existing function.
// Every new symbol is additive; production call sites are new gated branches.
//
// Why this exists. A greedy verify forward whose last draft position is
// rejected emits V-1 tokens and needs a second full target pass to progress.
// One extra row carrying a frozen alternative token at that position scores
// both continuations of the fork row in the same pass: same total rows, one
// fewer full weight read. See PLAN.md for the cost model and the gaps.
//
// Contract.
//   rows 0 .. V-1   unchanged production rows, abs_pos = start_pos + k,
//                   token = (k==0 ? anchor : drafts[k-1]), flags = 1u|2u
//   row  V          alternative leaf, abs_pos = start_pos + V - 1 (the SAME
//                   position as the primary leaf row V-1), token = alt,
//                   flags = 1u|2u, parent row = V-2
//   fork row        V-2: its logits predict position start_pos + V - 1
// Shape is a pure function of (start_pos, V); it never depends on token
// values or on any target outcome.
//
// Ancestry of the alternative row: the committed prefix below start_pos
// (untouched), plan rows 0 .. V-2 (all strictly below its own position), and
// its own KV held in a tail bank slot. Its sibling row V-1 is never an
// ancestor: the newest window column is redirected to the tail slot, and any
// compressed group that contains the alternative position is dropped.
//
// Wire. The alternative token travels in the existing per-row journal word
// plan.spec_drafts[base + V - 1] (engine.cpp:1581 already keys row j to
// journal word base+j-1). The opt-in gate travels in the existing, currently
// unused tree_mask_lo/hi words (halomesh_engine.h:70, engine.cpp:1513/1610).
// No ABI change and no new wire word.
#ifndef HM_SPEC_LEAF_FORK_HPP
#define HM_SPEC_LEAF_FORK_HPP

#include "runtime_internal.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

namespace hmrt::lfk {

/* ------------------------------- gate ----------------------------------- */
// batch.flags bit2 already means "tree mask valid" (halomesh_engine.h:66).
inline constexpr uint32_t kGateFlag = 4u;
inline constexpr uint32_t kGateMagic = 0xAu;   /* tree_mask_lo bits 0..3   */
inline constexpr uint32_t kGateDepthShift = 4; /* bits 4..7  fork depth    */
inline constexpr uint32_t kGateRowsShift = 8;  /* bits 8..11 extra rows    */
inline constexpr uint32_t kGateDepthMask = 0xFu;
inline constexpr uint32_t kGateRowsMask = 0xFu;
inline constexpr uint32_t kGateReserved = 0xFFFFF000u; /* bits 12..31 zero  */

inline bool gate_enabled(uint32_t batch_flags, uint32_t tree_lo, uint32_t tree_hi) {
    if (!(batch_flags & kGateFlag)) return false;
    if (tree_hi != 0u) return false;
    if ((tree_lo & kGateReserved) != 0u) return false;
    if ((tree_lo & 0xFu) != kGateMagic) return false;
    return ((tree_lo >> kGateRowsShift) & kGateRowsMask) == 1u;
}
inline uint32_t gate_fork_depth(uint32_t tree_lo) {
    return (tree_lo >> kGateDepthShift) & kGateDepthMask;
}
inline uint32_t gate_encode(uint32_t fork_depth) {
    return kGateMagic | ((fork_depth & kGateDepthMask) << kGateDepthShift) |
           (1u << kGateRowsShift);
}

/* ------------------------------ limits ---------------------------------- */
// hm_sparse_mla rejects a tree mask when p.m > 16 or p.n - p.tree_start > 16
// (hip/attention.hip:385-387). The two-leaf verify therefore stays short.
inline constexpr uint32_t kMaxForkRows = 16;
inline constexpr uint32_t kExtraRows = 1;
// compress_ratio(layer) is 2 on layers 2..19 and 1 on layers 20..39
// (runtime_internal.hpp). A compressed group covers positions [g*cr, g*cr+cr-1].
inline constexpr uint32_t kCrPair = 2;
inline constexpr uint32_t kCrSingle = 1;

enum class ForkError : uint8_t {
    Ok = 0,
    GateOff,          /* no opt-in: caller must use the unmodified path     */
    BadGate,          /* opt-in word malformed                              */
    NotGreedy,        /* token-match walk is exact for greedy only          */
    TooManyRows,      /* V + 1 > kMaxForkRows                               */
    BadDepth,         /* fork depth is not V - 2                            */
    BadToken,         /* alt token out of vocabulary                        */
    SameAsPrimary,    /* alt equals the primary leaf token                  */
    ContextLimit,     /* alt position would exceed HM_CONTEXT_MAX           */
    OddAltPosition,   /* cr=2 pair containing the alt position is completed */
    PrefixCapture,    /* a prefix capture ends inside the run               */
    DeviceIncomplete, /* a device hook in device_gaps() is still missing    */
    BadState,         /* caller state does not match the request            */
};

inline const char *fork_error_name(ForkError e) {
    switch (e) {
    case ForkError::Ok: return "Ok";
    case ForkError::GateOff: return "GateOff";
    case ForkError::BadGate: return "BadGate";
    case ForkError::NotGreedy: return "NotGreedy";
    case ForkError::TooManyRows: return "TooManyRows";
    case ForkError::BadDepth: return "BadDepth";
    case ForkError::BadToken: return "BadToken";
    case ForkError::SameAsPrimary: return "SameAsPrimary";
    case ForkError::ContextLimit: return "ContextLimit";
    case ForkError::OddAltPosition: return "OddAltPosition";
    case ForkError::PrefixCapture: return "PrefixCapture";
    case ForkError::DeviceIncomplete: return "DeviceIncomplete";
    case ForkError::BadState: return "BadState";
    }
    return "?";
}

/* --------------------------- request and layout -------------------------- */
struct ForkRequest {
    uint32_t seq_id = 0;
    uint32_t slot_index = 0;
    uint32_t start_pos = 0;      /* SeqState::processed at plan anchor      */
    uint32_t emitted = 0;        /* SeqState::emitted at plan anchor        */
    uint32_t max_tokens = 0;     /* SampleParams::max_tokens, 0 = unlimited */
    uint32_t rows = 0;           /* V production verify rows                */
    uint32_t anchor_token = 0;   /* row 0 token                             */
    const uint32_t *drafts = nullptr; /* V - 1 pending drafts               */
    uint32_t alt_token = 0;
    uint32_t fork_depth = 0;     /* must equal V - 2                        */
    uint32_t row_base = 0;       /* first plan row of this slot             */
    SampleParams sp{};
    bool prefix_capture_in_run = false;
};

// Pure function of (start_pos, V). Never depends on tokens or target output.
struct ForkLayout {
    uint32_t rows = 0;              /* V + 1 plan rows                        */
    uint32_t ring_rows = 0;         /* V rows that own an absolute position   */
    uint32_t fork_row = 0;          /* V - 2                                 */
    uint32_t primary_leaf_row = 0;  /* V - 1                                 */
    uint32_t alt_row = 0;           /* V                                     */
    uint32_t alt_pos = 0;           /* start_pos + V - 1                     */
    uint32_t journal_alt = 0;       /* row_base + V - 1                      */
    uint32_t tail_index = 0;        /* bank index of the alt row's window KV */
    uint32_t tail_group_index = 0;  /* bank index of the alt row's latent    */
    uint32_t tree_start = 0;        /* == tail_index                         */
    bool operator==(const ForkLayout &) const = default;
};

// The tail slot is the bank row just past the window and compressed-group
// keys, so it is bound by the attention layer, not by the planner. Planning and
// validation never depend on it.
inline void fork_bind_bank(ForkLayout &l, uint32_t win_span, uint32_t n_run) {
    l.tail_index = win_span + n_run;
    l.tail_group_index = l.tail_index + 1u;
    l.tree_start = l.tail_index;
}

inline ForkLayout fork_layout(uint32_t start_pos, uint32_t v, uint32_t row_base) {
    ForkLayout l;
    l.rows = v + kExtraRows;
    l.ring_rows = v;
    l.fork_row = v - 2u;
    l.primary_leaf_row = v - 1u;
    l.alt_row = v;
    l.alt_pos = start_pos + v - 1u;
    l.journal_alt = row_base + v - 1u;
    return l;
}

/* ------------------------------- device gaps ----------------------------- */
// The device-side work this lane does NOT implement. plan_fork refuses to
// return Ok while any of these is outstanding, so no incomplete path can be
// enabled even by an explicit opt-in.
struct DeviceGaps {
    static constexpr bool ring_excludes_alt_row = false;   /* window_ring_update / ring_update_and_shared_indices must write ring_rows, not rows */
    static constexpr bool bank_tail_slot = false;          /* attention_kv_build_direct must append the alt row's packed window KV */
    static constexpr bool group_tail_slot = false;         /* the alt row's own latent needs a tail slot on cr == 1 layers */
    static constexpr bool fork_selector_in_kernels = false;/* k_shared_kv_indices / k_ring_update_and_shared_indices must call fork_key_index */
    static constexpr bool tree_mask_plumbed = false;       /* do_attention_layer must set pa.tree / pa.tree_start */
    static constexpr bool compressor_excludes_alt_row = false; /* gcount / compression_step / hm_kv_pack_pages must skip the alt row */
    static constexpr bool keep_set_rollback = false;       /* window_restore_span, compression_step replay, SpecPages::rollback, eng_hist_rollback, save_predecessor must take a keep-set */
    static constexpr bool alt_commit_writeback = false;    /* committing the alt branch must rewrite ring row V-1 and the alt group */
    static constexpr bool head_walk_fork = false;          /* greedy_verify_picks must use walk_two_leaf */
    static constexpr bool proposer_freeze = false;         /* the drafter must fill SeqState::pending_alt_* before planning */
    static constexpr bool complete() {
        return ring_excludes_alt_row && bank_tail_slot && group_tail_slot &&
               fork_selector_in_kernels && tree_mask_plumbed && compressor_excludes_alt_row &&
               keep_set_rollback && alt_commit_writeback && head_walk_fork && proposer_freeze;
    }
};
static_assert(!DeviceGaps::complete(), "close the enumerated device gaps before enabling");

ForkError plan_fork(const ForkRequest &in, ForkLayout &out);
ForkError validate_fork(const ForkRequest &in, const ForkLayout &l);
// Writes rows + the journal words for this slot. Row 0..V-1 are byte-identical
// to the unmodified production planner output; row V is the alternative leaf.
bool materialize_rows(const ForkRequest &in, const ForkLayout &l, RowPlan *rows,
                      uint32_t *journal, uint32_t journal_size);

// Cross-slot consistency of a fork inside a full StepPlan. The per-row journal
// plan.spec_drafts is a flat array indexed by absolute plan row, so a wrong
// row_base silently writes one slot's alternative token into another slot's
// journal word. This rejects that, plus a mislabelled alternative row, a
// non-contiguous slot layout, and two slots claiming the same sequence.
bool fork_plan_consistent(const StepPlan &plan, uint32_t slot_index);

/* --------------------------- ancestry / selection ------------------------ */
// Ancestry-aware replacement for ops::shared_kv_index on the alternative row.
// Production rows call ops::shared_kv_index unchanged and never see the tail
// slot, because the tail index is >= win_span + n_run for every production row.
//
// For the alternative row this returns exactly the production key set with two
// redirections, and never a key that belongs to its sibling:
//   * the window column whose absolute position is alt_pos resolves to
//     tail_index (its own window KV) instead of the sibling's ring slot;
//   * the compressed group covering alt_pos resolves to tail_group_index (its
//     own latent) instead of the sibling's group. Only cr == 1 layers can reach
//     this, because with cr == 2 and an even alt_pos the pair is still open and
//     production never offers the group.
// Nothing else changes, so the alternative row's context is the committed
// prefix plus plan rows 0..V-2 plus its own window KV and its own latent, and
// never its sibling. That is exactly the context a one-row decode forward would
// build for the same token at the same position.
#if defined(__HIP__)
__attribute__((host, device))
#endif
inline int32_t fork_key_index(uint32_t pos, uint32_t col, uint32_t w_start, uint32_t win_span,
                              uint32_t cr, const uint32_t *picks, const int32_t *unpacked,
                              bool alt_row, uint32_t alt_pos, uint32_t tail_index,
                              uint32_t tail_group_index) {
    const uint32_t lo = pos >= kWindow - 1u ? pos - (kWindow - 1u) : 0;
    const uint32_t count = pos + 1u - lo;
    if (col < count) {
        if (alt_row && lo + col == alt_pos) return int32_t(tail_index);
        return int32_t(lo - w_start + col);
    }
    const uint32_t t = col - count;
    const uint32_t available = cr ? (pos + 1u) / cr : 0u;
    if (t >= uint32_t(kIndexTopK) || t >= available) return -1;
    const uint32_t group = picks ? picks[t] : t;
    if (group >= available) return -1;
    if (alt_row && cr && alt_pos / cr == group) return int32_t(tail_group_index);
    return unpacked[win_span + group];
}

// Production tree mask: bit j permits key tree_start + j. tree_start is the
// first tail slot, so bit 0 is the alternative row's own window KV and bit 1 is
// its own latent. Every other row gets an all-zero word, which
// hm::attention_index (hip/pages.hpp:56) turns into -1, so no production row can
// ever resolve a tail key. The caller must set pa.n = tail_group_index + 1,
// which keeps p.n - p.tree_start == 2, inside the kernel's limit of 16.
inline void fork_tree_mask(const ForkLayout &l, uint32_t m, uint16_t *tree) {
    for (uint32_t r = 0; r < m; ++r) tree[r] = 0;
    if (l.alt_row < m) tree[l.alt_row] = 0b11u;
}

/* -------------------------------- walk ----------------------------------- */
enum class StopReason : uint8_t {
    Bonus = 0,     /* every draft on the taken path accepted; leaf bonus emitted */
    Mismatch = 1,  /* target disagreed with both branches; corrected token emitted */
    Eos = 2,
    MaxTokens = 3,
    Invalid = 4,
};

struct WalkResult {
    StopReason reason = StopReason::Invalid;
    uint32_t emitted_count = 0;
    std::array<uint32_t, kMaxForkRows> emitted_tokens{};
    uint32_t branch = UINT32_MAX;  /* 0 primary, 1 alternative               */
    uint32_t accepted_drafts = 0;
    uint32_t kept_depths = 0;      /* == emitted_count                      */
    bool eos = false;
};

// target[r] is the greedy argmax of plan row r, which predicts position
// start_pos + r + 1. Greedy only: a token-match walk over a fork is not exact
// for a general q distribution, because acceptance of a branch child needs a
// joint proposal over both children.
WalkResult walk_two_leaf(const ForkRequest &in, const ForkLayout &l, const uint32_t *target,
                         uint32_t remaining, uint32_t eos);

/* ------------------------------ commit map ------------------------------- */
struct CommitMap {
    uint32_t rows = 0;
    uint32_t ring_rows = 0;
    uint32_t kept_depths = 0;
    uint32_t branch = UINT32_MAX;
    std::array<uint8_t, kMaxForkRows> keep{};        /* per plan row          */
    std::array<uint16_t, kMaxForkRows> keep_rows{};  /* accepted path, depth  */
    std::array<uint16_t, kMaxForkRows> replay_rows{};/* compressor / hist     */
    uint32_t replay_count = 0;
    std::array<uint16_t, kMaxForkRows> rollback_rows{};
    uint32_t rollback_count = 0;
    // Production restores a contiguous rejected suffix starting at valid_rows.
    // With a fork the rejected ring rows are not a suffix of the plan layout,
    // so the span is stated explicitly.
    uint32_t ring_restore_start = 0;
    uint32_t ring_restore_rows = 0;
    uint32_t ring_restore_packed = 0;
    uint16_t predecessor_row = 0;
    uint32_t predecessor_pos = 0;
    bool alt_committed = false;  /* the alternative branch must be written back */
};

CommitMap commit_map(const ForkRequest &in, const ForkLayout &l, const WalkResult &w);
bool verify_commit_map(const ForkRequest &in, const ForkLayout &l, const CommitMap &m);

} // namespace hmrt::lfk

#endif // HM_SPEC_LEAF_FORK_HPP
