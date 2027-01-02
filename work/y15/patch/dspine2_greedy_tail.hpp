// dspine2_greedy_tail.hpp - GREEDY DSpine2 tail: owner-only shortlist gather.
//
// Replaces the dense bs*k_cand FP32 score allreduce of the greedy DSpine2 tail with a
// one-round byte-slice gather of only the candidate positions this rank owns, packed in
// original (slot-major, candidate-minor) shortlist order, delivered to the owner rank, which
// rebuilds the stock score vector bit-for-bit and then runs the EXISTING decision.
//
// The native sharded head kernel, the sampler, the weights and the precision are untouched.
// No replica, no distributed exp estimate, no per-step re-decision.
//
// Requires, before inclusion: the scalar constants kVocab, kDspine2Slots, kDspine2Pass1TopK and
// HM_RDMA_WORLD_SIZE, plus hm_engine_status_t.  No Engine dependency, so runtime_internal.hpp
// may include this to declare the cached head view.  Host-only; no HIP symbols.
#ifndef HM_RUNTIME_DSPINE2_GREEDY_TAIL_HPP
#define HM_RUNTIME_DSPINE2_GREEDY_TAIL_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace hmrt {

// ---- exactness -----------------------------------------------------------------------------
// transport/src/reduce3.hpp:20-22 pins this operand order so the first NaN wins and an sNaN is
// quieted with sign and payload preserved; the AVX-512 path pins the same order with an
// explicit vaddps operand list (reduce3.hpp:62-66).  hm_rdma_reduce3_fp32 documents the
// canonical rank-major reduction ((p0 + p1) + p2) (halomesh_transport.h:255).
inline float dspine2_rank_add(float a, float b) { return a != a ? a + a : a + b; }

// Value of stock reduce3 at a position owned by exactly one rank: the two non-owners wrote
// +0.0f (runtime_ops.hip:4541 for the dense kernel, dspine2.cpp:2004 memset for the compact
// one), so the shipped sum is this exact expression.  Reproducing it keeps -0.0f -> +0.0f,
// sNaN -> quieted NaN, and +-inf bit-identical to the allreduce result.
inline float dspine2_greedy_canonical(float v, uint32_t owner) {
    const float a = owner == 0u ? v : 0.0f;
    const float b = owner == 1u ? v : 0.0f;
    const float c = owner == 2u ? v : 0.0f;
    return dspine2_rank_add(dspine2_rank_add(a, b), c);
}

// ---- agreed head view ----------------------------------------------------------------------
// e.w.head_off / e.w.head_rows come from the model index (loader.cpp:1741-1742), so no rank can
// derive another rank's bounds.  They are exchanged once per engine and cached here.
struct Dspine2GreedyHeadView {
    uint32_t off[HM_RDMA_WORLD_SIZE]{};
    uint32_t rows[HM_RDMA_WORLD_SIZE]{};
    bool agreed = false;  // all three shards present, in range, pairwise disjoint
    bool capable = false; // all three ranks can carry a host-visible byte-slice gather
    bool valid = false;   // cache populated
};

// ---- per-step layout -----------------------------------------------------------------------
struct Dspine2GreedyTailPlan {
    uint32_t count[HM_RDMA_WORLD_SIZE]{};
    size_t offsets[HM_RDMA_WORLD_SIZE]{};
    size_t bytes[HM_RDMA_WORLD_SIZE]{};
    size_t total_bytes = 0;
};

inline bool dspine2_greedy_slot_active(uint32_t b, uint32_t j, uint32_t ran_mask,
                                       const uint8_t *target_k) {
    return ((ran_mask >> b) & 1u) != 0u && j < target_k[b];
}

// Disjoint shards, so at most one owner.  Returns -1 for an id no shard owns; stock leaves
// those at +0.0f and so does the gather fill.
inline int dspine2_greedy_owner_of(uint32_t id, const uint32_t off[HM_RDMA_WORLD_SIZE],
                                   const uint32_t rows[HM_RDMA_WORLD_SIZE]) {
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r)
        if (id >= off[r] && id - off[r] < rows[r]) return int(r);
    return -1;
}

// Pure function of replicated state (ids, ran_mask, target_k, agreed shards), so every rank
// derives the same table without extra communication.  Only slots the call site will read are
// counted: dspine2.cpp:2033 skips every other slot.
inline hm_engine_status_t dspine2_greedy_step_counts(const uint32_t *ids, uint32_t bs,
                                                     uint32_t k_cand, uint32_t j,
                                                     uint32_t ran_mask, const uint8_t *target_k,
                                                     const uint32_t off[HM_RDMA_WORLD_SIZE],
                                                     const uint32_t rows[HM_RDMA_WORLD_SIZE],
                                                     uint32_t count[HM_RDMA_WORLD_SIZE]) {
    if (!ids || !target_k || !bs || bs > kDspine2Slots || !k_cand || k_cand > kDspine2Pass1TopK)
        return HM_ENGINE_E_INVALID;
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) count[r] = 0u;
    for (uint32_t b = 0; b < bs; ++b) {
        if (!dspine2_greedy_slot_active(b, j, ran_mask, target_k)) continue;
        const uint32_t *row = ids + size_t(b) * k_cand;
        for (uint32_t c = 0; c < k_cand; ++c) {
            const uint32_t id = row[c];
            if (id >= uint32_t(kVocab)) continue;
            const int r = dspine2_greedy_owner_of(id, off, rows);
            if (r >= 0) ++count[r];
        }
    }
    return HM_ENGINE_OK;
}

inline void dspine2_greedy_step_offsets(const uint32_t count[HM_RDMA_WORLD_SIZE],
                                        Dspine2GreedyTailPlan &plan) {
    size_t cursor = 0;
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        plan.offsets[r] = cursor;
        plan.bytes[r] = size_t(count[r]) * sizeof(float);
        cursor += plan.bytes[r];
    }
    plan.total_bytes = cursor;
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) plan.count[r] = count[r];
}

// Pack this rank's owned values in original shortlist order.  Non-finite owned values are
// carried, not rejected: the kernel wrapper only reports launch errors (runtime_ops.hip:4903),
// so a non-finite dot reaches the host today and dspine2_select_token skips it (dspine2.cpp:331).
inline hm_engine_status_t dspine2_greedy_pack(const uint32_t *ids, uint32_t bs, uint32_t k_cand,
                                              uint32_t j, uint32_t ran_mask,
                                              const uint8_t *target_k,
                                              const uint32_t off[HM_RDMA_WORLD_SIZE],
                                              const uint32_t rows[HM_RDMA_WORLD_SIZE], uint32_t me,
                                              const float *local_dense, float *dst,
                                              uint32_t expect_count) {
    if (!ids || !target_k || !local_dense || (expect_count && !dst)) return HM_ENGINE_E_INVALID;
    uint32_t n = 0;
    for (uint32_t b = 0; b < bs; ++b) {
        if (!dspine2_greedy_slot_active(b, j, ran_mask, target_k)) continue;
        const uint32_t *row = ids + size_t(b) * k_cand;
        const float *scores = local_dense + size_t(b) * k_cand;
        for (uint32_t c = 0; c < k_cand; ++c) {
            const uint32_t id = row[c];
            if (id >= uint32_t(kVocab)) continue;
            if (dspine2_greedy_owner_of(id, off, rows) != int(me)) continue;
            dst[n++] = scores[c];
        }
    }
    // The plan and the pack traverse identical replicated state; a disagreement means the
    // replicated view is not replicated.
    return n == expect_count ? HM_ENGINE_OK : HM_ENGINE_E_PROTOCOL;
}

// Owner-side rebuild of the stock score vector.  Rows of slots the call site will not read are
// defined as +0.0f: stock computes them and never uses them.
inline hm_engine_status_t dspine2_greedy_reconstruct(const uint32_t *ids, uint32_t bs,
                                                     uint32_t k_cand, uint32_t j,
                                                     uint32_t ran_mask, const uint8_t *target_k,
                                                     const uint32_t off[HM_RDMA_WORLD_SIZE],
                                                     const uint32_t rows[HM_RDMA_WORLD_SIZE],
                                                     const Dspine2GreedyTailPlan &plan,
                                                     const void *full, float *out) {
    if (!ids || !target_k || !out || (plan.total_bytes && !full)) return HM_ENGINE_E_INVALID;
    const uint8_t *base = static_cast<const uint8_t *>(full);
    const float *slice[HM_RDMA_WORLD_SIZE];
    uint32_t used[HM_RDMA_WORLD_SIZE]{};
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r)
        slice[r] = reinterpret_cast<const float *>(base + plan.offsets[r]);
    for (uint32_t b = 0; b < bs; ++b) {
        const bool active = dspine2_greedy_slot_active(b, j, ran_mask, target_k);
        const uint32_t *row = ids + size_t(b) * k_cand;
        float *orow = out + size_t(b) * k_cand;
        for (uint32_t c = 0; c < k_cand; ++c) {
            const uint32_t id = row[c];
            if (!active) {
                orow[c] = 0.0f;
                continue;
            }
            if (id >= uint32_t(kVocab)) {
                orow[c] = -INFINITY;
                continue;
            }
            const int r = dspine2_greedy_owner_of(id, off, rows);
            if (r < 0) {
                orow[c] = 0.0f;
                continue;
            }
            if (used[r] >= plan.count[r]) return HM_ENGINE_E_PROTOCOL;
            orow[c] = dspine2_greedy_canonical(slice[r][used[r]++], uint32_t(r));
        }
    }
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r)
        if (used[r] != plan.count[r]) return HM_ENGINE_E_PROTOCOL;
    return HM_ENGINE_OK;
}

// Layout fingerprint carried in the existing per-step owner agreement payload, so every rank can
// confirm it derived the same table.  Costs no extra phase: it rides in the 96-byte inline
// message that already carries the owner's decision (dspine2.cpp:2064).
// The shard bounds are part of the fingerprint on purpose: two ranks that disagree about which
// positions a shard owns can still agree on every slice length, and only the mapping separates
// them.  Without it a permuted ownership would gather silently into the wrong positions.
inline uint32_t dspine2_greedy_layout_digest(const Dspine2GreedyTailPlan &plan,
                                             const Dspine2GreedyHeadView &view) {
    uint32_t h = 2166136261u;
    auto mix = [&h](uint32_t v) {
        h ^= v;
        h *= 16777619u;
    };
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        mix(plan.count[r]);
        mix(uint32_t(plan.offsets[r]));
        mix(view.off[r]);
        mix(view.rows[r]);
    }
    mix(uint32_t(plan.total_bytes));
    return h;
}

}  // namespace hmrt

#endif  // HM_RUNTIME_DSPINE2_GREEDY_TAIL_HPP
