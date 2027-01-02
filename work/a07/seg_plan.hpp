// A07 segmented draft-stage batch planner (host-only prototype, no HIP, no engine edits).
//
// Mirrors the shapes and dispatch thresholds of
//   ../reference-v8/kernels/runtime/src/{runtime_internal.hpp,dspine2.cpp,forward.cpp,runtime_ops.hip}
// so a plan can be checked for exactness without a device.
//
// Two tiers, both shape-locked (no M / kernel-variant change for any retained row):
//   Tier 1  device-side early exit for padded slots/rows in the row-proportional kernels.
//           Grid, M, collectives and layouts unchanged. Removes the DRAM traffic only.
//   Tier 2  compacted pass-1 output rows, so the D2H / AllGather / host merge and the
//           row-scaled FP32 AllReduce payloads shrink to the live rows.
#ifndef A07_SEG_PLAN_HPP
#define A07_SEG_PLAN_HPP

#include <cstddef>
#include <cstdint>

namespace a07 {

// ---- constants mirrored from runtime_internal.hpp -------------------------------
constexpr uint32_t kHidden = 5120;
constexpr uint32_t kVocab = 129280;
constexpr uint32_t kBlock = 8;        // kDspine2Block: rows padded per session
constexpr uint32_t kSlots = 16;       // kDspine2Slots
constexpr uint32_t kPass1TopK = 1024; // kDspine2Pass1TopK
constexpr uint32_t kTopM = 16;        // kDspine2TopM
constexpr uint32_t kSpineDim = 512;   // kDspine2SpineDim
constexpr uint32_t kSpineHeads = 8;   // kDspine2SpineHeads
constexpr uint32_t kHeadDim = 512;
constexpr uint32_t kWindow = 128;
constexpr uint32_t kSparseTopK = 768;
constexpr uint32_t kContextWidth = kWindow + kSparseTopK + kBlock; // 904
constexpr uint32_t kHeadRows = 43104;  // per-rank head shard rows
constexpr uint32_t kHybridMaxRows = 16;
constexpr uint32_t kMaxP1 = kSlots * kBlock * kPass1TopK;         // 131072
constexpr uint32_t kMaxTail = kSlots * (kBlock - 1) * kPass1TopK; // 114688
constexpr uint32_t kMaxScores = kSlots * kPass1TopK;              // 16384

// ---- dispatch thresholds, transcribed from the v8 sources ----------------------
// forward.cpp:57-89  rows == 1 selects a GEMV kernel instead of the GEMM kernel.
inline bool gemv_dispatch(uint32_t rows) { return rows == 1u; }
// runtime_internal.hpp:1863 ProjectionSlice::launch. Every dspine2 draft call site omits
// `original` (runtime_internal.hpp:1985-1990 default 0), and `live >= original` is then
// always true, so the draft path never pads M: launch == live.
inline uint32_t proj_launch(uint32_t original, uint32_t live, bool fp8) {
    const uint32_t limit = fp8 ? 64u : 16u;
    if (!live || live >= original || live > limit || (!fp8 && original <= limit)) return live;
    return original < limit + 1u ? original : limit + 1u;
}
// dspine2.cpp:1662 fused hc_proj_sinkhorn only at rows <= 16
inline bool hc_fused(uint32_t rows) { return rows <= 16u; }
// dspine2.cpp:76 fused topk3 dedup schedule only at rows <= 16
inline bool moe_fused(uint32_t rows) { return rows <= 16u; }
// dspine2.cpp:1772 paired GU_h GEMM only at snd_rows <= 16
inline bool gu_paired(uint32_t snd_rows) { return snd_rows <= 16u; }
// dspine2.cpp:1614 bs == 1 takes the per-slot M=1 linear path
inline bool ctx_up_solo(uint32_t bs) { return bs == 1u; }
// dspine2.cpp:186 bs > 1 needs the sender-slot compaction copies
inline bool hop_compact(uint32_t bs) { return bs > 1u; }

// ---- input ---------------------------------------------------------------------
struct SlotIn {
    uint32_t count = 0; // offered tokens for this session, 1..kBlock
    uint32_t slot = 0;  // engine sequence slot
    uint32_t pos = 0;   // absolute position of the anchor row
};

// One launch-signature sample: what a retained row's arithmetic depends on.
struct CallSig {
    uint8_t site = 0;     // call-site id
    uint8_t variant = 0;  // which kernel variant the row lands in
    uint32_t m = 0;       // M handed to that kernel
    uint32_t offset = 0;  // source row/element offset the row reads
    bool operator==(const CallSig &o) const {
        return site == o.site && variant == o.variant && m == o.m && offset == o.offset;
    }
};

enum Site : uint8_t {
    kSiteAttn = 0,   // dspine2_scores / normalize / attn_out
    kSiteTopk = 1,   // k_dspine2_topk_local
    kSitePass1 = 2,  // pass-1 D2H + AllGather + host merge
    kSiteEntry = 3,  // entry fusion + ctx_up
    kSiteBackbone = 4, // rows-shaped GEMMs, hc_sink, MoE
    kSiteSpine = 5,  // spine hop sender-shaped calls
    kSiteTail = 6,   // tail step calls
    kSiteCount = 7
};

// ---- plan ----------------------------------------------------------------------
struct SegPlan {
    uint32_t bs = 0;
    uint32_t padded_rows = 0;             // bs * kBlock, what the engine launches today
    uint32_t kept_rows = 0;               // rows that any consumer reads
    uint8_t keep[kSlots]{};               // rows kept per session, 1..kBlock
    uint32_t padded_slots = 0;            // padded_rows - kept_rows
    uint32_t tail_steps = 0;              // eff_max_count
    uint32_t tail_live_mask[kBlock]{};    // [j] sessions with tail work at step j
    uint32_t tail_live[kBlock]{};         // [j] popcount
    uint32_t tail_live_slots = 0;         // sum over j of tail_live[j]
    int32_t row_map[kSlots][kBlock]{};    // padded row -> compacted pass-1 row, -1 if dead
    uint32_t compact_rows = 0;            // == kept_rows
    // shape lock: values the engine must keep so no retained row changes variant
    uint32_t lock_rows = 0;               // M for rows-shaped calls
    uint32_t lock_snd = 0;                // M for sender-shaped calls
    uint32_t lock_bs = 0;                 // bs for bs-shaped calls
    bool capacity_ok = true;
};

// Build the plan. `target_k` is the agreed per-session draft length (dspine2.cpp:1804);
// pass nullptr to use the offered counts. `greedy_active` is the active mask after slot 0.
inline SegPlan plan(const SlotIn *in, uint32_t bs, const uint8_t *target_k,
                    uint32_t greedy_active = 0u, bool use_active = false) {
    SegPlan p;
    p.bs = bs;
    p.padded_rows = bs * kBlock;
    p.lock_rows = p.padded_rows;
    p.lock_bs = bs;
    p.lock_snd = bs * (kBlock - 1u);
    for (uint32_t b = 0; b < bs; ++b) {
        const uint32_t k = target_k ? uint32_t(target_k[b]) : in[b].count;
        const uint32_t keep = k < 1u ? 1u : (k > kBlock ? kBlock : k);
        p.keep[b] = uint8_t(keep);
        p.kept_rows += keep;
        p.compact_rows += keep;
    }
    p.padded_slots = p.padded_rows - p.kept_rows;
    uint32_t compact = 0;
    for (uint32_t b = 0; b < bs; ++b)
        for (uint32_t s = 0; s < kBlock; ++s)
            p.row_map[b][s] = s < p.keep[b] ? int32_t(compact++) : -1;
    // Tail: step j needs the hoisted sender row j-1 and a live session.
    uint32_t mask = 0u;
    for (uint32_t b = 0; b < bs; ++b)
        if (p.keep[b] > 1u) mask |= (1u << b);
    if (use_active) mask &= greedy_active;
    uint32_t steps = 0;
    for (uint32_t b = 0; b < bs; ++b)
        if (p.keep[b] > steps) steps = p.keep[b];
    p.tail_steps = steps;
    for (uint32_t j = 1; j < kBlock; ++j) {
        uint32_t live = 0u;
        for (uint32_t b = 0; b < bs; ++b)
            if (j < p.keep[b] && (mask & (1u << b))) live |= (1u << b);
        p.tail_live_mask[j] = live;
        p.tail_live[j] = uint32_t(__builtin_popcount(live));
        p.tail_live_slots += p.tail_live[j];
    }
    // Capacity gates the engine already enforces (dspine2.cpp:1757, 1920).
    if (size_t(p.padded_rows) * kPass1TopK > kMaxP1) p.capacity_ok = false;
    if (p.tail_steps > 1u &&
        size_t(p.tail_steps - 1u) * bs * kPass1TopK > kMaxTail) p.capacity_ok = false;
    if (size_t(bs) * kPass1TopK > kMaxScores) p.capacity_ok = false;
    return p;
}

// Signature a retained row (b, s) sees under the padded plan, per call site.
inline CallSig padded_sig(const SegPlan &p, uint32_t b, uint32_t s, uint8_t site) {
    CallSig c;
    c.site = site;
    const uint32_t row = b * kBlock + s;
    switch (site) {
    case kSiteAttn: c.variant = 0; c.m = p.lock_rows; c.offset = row; break;
    case kSiteTopk: c.variant = 0; c.m = p.lock_rows; c.offset = row; break;
    case kSitePass1: c.variant = 0; c.m = p.lock_rows; c.offset = row; break;
    case kSiteEntry:
        c.variant = uint8_t(ctx_up_solo(p.lock_bs));
        c.m = p.lock_bs;
        c.offset = b;
        break;
    case kSiteBackbone:
        c.variant = uint8_t((hc_fused(p.lock_rows) ? 1 : 0) | (moe_fused(p.lock_rows) ? 2 : 0) |
                            (gemv_dispatch(p.lock_rows) ? 4 : 0));
        c.m = proj_launch(0u, p.lock_rows, false); // original==0 at every draft call site
        c.offset = row;
        break;
    case kSiteSpine:
        c.variant = uint8_t((gu_paired(p.lock_snd) ? 1 : 0) | (hop_compact(p.lock_bs) ? 2 : 0) |
                            (gemv_dispatch(p.lock_snd) ? 4 : 0));
        c.m = p.lock_snd;
        c.offset = b * (kBlock - 1u) + (s ? s - 1u : 0u);
        break;
    case kSiteTail:
        c.variant = uint8_t(gemv_dispatch(p.lock_bs) ? 1 : 0);
        c.m = p.lock_bs;
        c.offset = b;
        break;
    default: break;
    }
    return c;
}

// Signature under a candidate plan. `m_rows`/`m_snd`/`m_bs` are what the candidate
// would hand the M-sensitive calls; Tier 1 keeps them equal to the locks.
inline CallSig candidate_sig(const SegPlan &, uint32_t b, uint32_t s, uint8_t site,
                             uint32_t m_rows, uint32_t m_snd, uint32_t m_bs) {
    CallSig c;
    c.site = site;
    const uint32_t row = b * kBlock + s;
    switch (site) {
    case kSiteAttn: c.variant = 0; c.m = m_rows; c.offset = row; break;
    case kSiteTopk: c.variant = 0; c.m = m_rows; c.offset = row; break;
    case kSitePass1: c.variant = 0; c.m = m_rows; c.offset = row; break;
    case kSiteEntry: c.variant = uint8_t(ctx_up_solo(m_bs)); c.m = m_bs; c.offset = b; break;
    case kSiteBackbone:
        c.variant = uint8_t((hc_fused(m_rows) ? 1 : 0) | (moe_fused(m_rows) ? 2 : 0) |
                            (gemv_dispatch(m_rows) ? 4 : 0));
        c.m = proj_launch(0u, m_rows, false); // original==0 at every draft call site
        c.offset = row;
        break;
    case kSiteSpine:
        c.variant = uint8_t((gu_paired(m_snd) ? 1 : 0) | (hop_compact(m_bs) ? 2 : 0) |
                            (gemv_dispatch(m_snd) ? 4 : 0));
        c.m = m_snd;
        c.offset = b * (kBlock - 1u) + (s ? s - 1u : 0u);
        break;
    case kSiteTail: c.variant = uint8_t(gemv_dispatch(m_bs) ? 1 : 0); c.m = m_bs; c.offset = b; break;
    default: break;
    }
    return c;
}

// ---- structural cost model (bytes and launches, never a time) -------------------
struct Cost {
    uint64_t attn_ctx_bytes = 0;   // context re-reads by scores + attn_out
    uint64_t topk_bytes = 0;       // radix passes over the local head shard
    uint64_t pass1_d2h_bytes = 0;  // ids+vals D2H
    uint64_t pass1_ag_bytes = 0;   // 3-rank AllGather of the same payload
    uint64_t pass1_merge_elems = 0;
    uint64_t coll_bytes = 0;       // row/bs-scaled FP32 AllReduce payloads
    uint64_t launches = 0;
    uint64_t d2d_copies = 0;
};

// groups_per_slot = local_heads / 4. 24 local heads on a 3-rank split of 64 heads.
constexpr uint32_t kLocalHeads = 24;
constexpr uint32_t kGroupsPerSlot = kLocalHeads / 4; // 6
constexpr uint32_t kAttnStages = 3;
constexpr uint32_t kRadixPasses = 7; // 6 radix passes + the final threshold pass

inline uint64_t attn_bytes_per_row() {
    // one (slot, 4-head group) block reads the whole context once, scores and attn_out
    return uint64_t(kGroupsPerSlot) * kContextWidth * kHeadDim * 2u * 2u * kAttnStages;
}

inline Cost cost_padded(const SegPlan &p) {
    Cost c;
    c.attn_ctx_bytes = uint64_t(p.padded_rows) * attn_bytes_per_row();
    c.topk_bytes = uint64_t(p.padded_rows) * kHeadRows * 4u * kRadixPasses;
    c.pass1_d2h_bytes = uint64_t(p.padded_rows) * kPass1TopK * 8u;
    c.pass1_ag_bytes = c.pass1_d2h_bytes * 3u;
    c.pass1_merge_elems = uint64_t(p.padded_rows) * kPass1TopK * 3u;
    const uint64_t rows = p.padded_rows, snd = uint64_t(p.bs) * (kBlock - 1u);
    c.coll_bytes = (3u * rows * kHidden            // wo_b per stage
                    + 3u * rows * kHidden          // MoE per stage
                    + 2u * snd * kHidden           // spine read_up
                    + 2u * rows * 3u * kSpineDim   // spine qkv
                    + 2u * snd * kHidden           // spine write_proj
                    + uint64_t(p.bs) * (kHidden + (kBlock - 1u) * 512u)
                    + snd * kHidden                // ctx_up
                    + uint64_t(p.tail_steps ? p.tail_steps - 1u : 0u) * p.bs * (kHidden + kPass1TopK)
                   ) * 4u;
    c.launches = 0;
    c.d2d_copies = uint64_t(p.bs) * (kBlock - 1u) * 2u + uint64_t(p.bs);
    return c;
}

// Tier 1: padded slots/rows exit early. Same grid, same M, same collectives.
inline Cost cost_tier1(const SegPlan &p) {
    Cost c = cost_padded(p);
    c.attn_ctx_bytes = uint64_t(p.kept_rows) * attn_bytes_per_row();
    c.topk_bytes = uint64_t(p.kept_rows) * kHeadRows * 4u * kRadixPasses;
    return c;
}

// Tier 2: Tier 1 plus compacted pass-1 rows and shrunk row-scaled collectives.
inline Cost cost_tier2(const SegPlan &p) {
    Cost c = cost_tier1(p);
    c.pass1_d2h_bytes = uint64_t(p.kept_rows) * kPass1TopK * 8u;
    c.pass1_ag_bytes = c.pass1_d2h_bytes * 3u;
    c.pass1_merge_elems = uint64_t(p.kept_rows) * kPass1TopK * 3u;
    const uint64_t rows = p.kept_rows;
    uint64_t snd = 0;
    for (uint32_t b = 0; b < p.bs; ++b) snd += p.keep[b] ? p.keep[b] - 1u : 0u;
    c.coll_bytes = (3u * rows * kHidden + 3u * rows * kHidden + 2u * snd * kHidden +
                    2u * rows * 3u * kSpineDim + 2u * snd * kHidden +
                    uint64_t(p.bs) * (kHidden + (kBlock - 1u) * 512u) + snd * kHidden) * 4u;
    uint64_t tail = 0;
    for (uint32_t j = 1; j < kBlock; ++j)
        tail += uint64_t(p.tail_live[j]) * (kHidden + kPass1TopK);
    c.coll_bytes += tail * 4u;
    return c;
}

} // namespace a07
#endif
