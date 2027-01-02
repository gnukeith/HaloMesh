// Minimal interface delta needed for V to issue the one-fork 1+2x3 shape at p0=127/128.
// This header is the exact contract referenced by d255's executable refusal.
// It is not wired into V by this study; V remains untouched.
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace hm::fork_state_interface {

constexpr unsigned kTreeRows = 7;
constexpr unsigned kTreeMaskBitsPerRow = 8;  // masks 0x01..0x55 fit in 7 bits
constexpr unsigned kTreeMaskPackedBits = kTreeRows * kTreeMaskBitsPerRow;  // 56 <= 64

// Existing hm_step_batch_t.tree_mask_lo/hi / StepPlan.tree_lo/hi (64 bits total):
// when flags bit2 is set for an <=8-row one-fork tree, pack row r's uint16 mask
// into bits [8*r, 8*r+8). Unpack to uint16_t[7] for hm_attention.tree before the
// kernel call. No ABI size/version change is required for the 7-row shape.
inline uint64_t pack_tree_masks(const uint16_t masks[kTreeRows]) {
    uint64_t packed = 0;
    for (unsigned r = 0; r < kTreeRows; ++r) {
        if (masks[r] > 0xffu) return 0;
        packed |= uint64_t(masks[r] & 0xffu) << (kTreeMaskBitsPerRow * r);
    }
    return packed;
}

inline bool unpack_tree_masks(uint64_t packed, uint16_t out[kTreeRows]) {
    if (packed >> kTreeMaskPackedBits) return false;
    for (unsigned r = 0; r < kTreeRows; ++r)
        out[r] = uint16_t((packed >> (kTreeMaskBitsPerRow * r)) & 0xffu);
    return true;
}

// Exact layout expected by the host tree-bank builder and D228 transaction.
struct TreeRowDelta {
    uint32_t abs_pos;
    uint32_t token_id;
    uint8_t depth;
    uint8_t branch;  // 0 root/trunk, 1 branch A, 2 branch B
    uint16_t tree_mask;
};
struct TreePlanDelta {
    uint32_t p0;
    uint32_t C;  // shared trunk suffix rows after root; 0 for the 1+2x3 shape
    uint32_t S;  // branch length; 3 for the 1+2x3 shape
    uint32_t tree_start;
    uint64_t packed_masks;
    std::array<TreeRowDelta, kTreeRows> rows;
};

// Missing state-interface hooks (call sites in pinned V):
// 1. engine.cpp:1888-1902 plan builder: emit BFS rows (abs_pos=p0+depth) and
//    pack masks into tree_mask_lo/hi instead of linear abs_pos=start_pos+k.
// 2. engine.cpp:1568-1595 valid_spec_batch: accept the 7-row one-fork layout
//    when tree_valid + one slot; it currently requires abs_pos==slot.pos+j.
// 3. forward.cpp:2815-2829 forward_execute: replace the linear abs_pos check
//    with TreeRowDelta lookup; Run/attention positions come from row.abs_pos.
// 4. forward.cpp:1330-1364 shared verify bank: build the D229 tree bank
//    (prefix window, shared/private compressed rows, 7 tree rows last), pass
//    unpacked uint16_t masks/tree_start and per-row positions to hm_attention.
// 5. forward.cpp:2835-2852,3239-3285 rollback: replace row-indexed journal,
//    comp snapshot/replay and row-span SpecPages with D228's first-touch ring
//    journal, private child comp parity slices, record journal, position-span
//    page snapshot and slot-granular winner scatter (offsets in fork_journal.hpp).
// 6. forward.cpp:3240 spec_valid_rows: preserve kept=0 cancellation (current
//    helper floors 0 to 1).
// 7. hip/attention.hip:380-392: reject p.tree && !p.kv (d229.patch) because
//    packed pages share one position/group record between siblings.

struct VIssue {
    bool accepted = false;
    std::string code;
    std::vector<std::string> blockers;
};

inline VIssue current_v_issue_one_fork(uint32_t p0) {
    VIssue out;
    out.accepted = false;
    out.code = "HM_ENGINE_E_PROTOCOL";
    if (p0 > 1048572u) out.blockers.push_back("p0+3 exceeds HM_CONTEXT_MAX");
    out.blockers.push_back(
        "engine.cpp:1589 valid_spec_batch requires row.abs_pos==slot.pos+j; fork siblings share p0+depth");
    out.blockers.push_back(
        "forward.cpp:2826 forward_execute requires plan.rows[k].abs_pos==run.p0+k-i");
    out.blockers.push_back(
        "runtime_internal.hpp:852 StepPlan/hm_step_batch_t carry only 64 mask bits; kernel tree[M] is uint16_t (needs packed-mask delta)");
    out.blockers.push_back(
        "forward.cpp:1330-1364 shared verify bank is position-indexed and sets pa.tree=nullptr");
    out.blockers.push_back(
        "forward.cpp:3239-3285 rollback is row-indexed/row-prefix; D228 fork transaction is absent");
    out.blockers.push_back(
        "runtime_internal.hpp:1671-1676 spec_valid_rows(0) floors to 1");
    out.blockers.push_back(
        "hip/attention.hip:380-392 tree with packed pages shares sibling record; guard required");
    return out;
}

}  // namespace hm::fork_state_interface
