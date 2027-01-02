#ifndef HM_RUNTIME_DSPINE2_GREEDY_TAIL_ENGINE_HPP
#define HM_RUNTIME_DSPINE2_GREEDY_TAIL_ENGINE_HPP

// dspine2_greedy_tail_engine.hpp - Engine-coupled half of the greedy DSpine2 tail gather.
// Requires runtime_internal.hpp (Engine, exchange_inline, kRdmaMaxPayload, kDspine2MaxScores)
// and the declaration of dspine2_greedy_gather_bytes().  Host-only; no HIP symbols.

#include "dspine2_greedy_tail.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace hmrt {
// ---- once-per-engine agreement ---------------------------------------------------------------
// The head shard bounds are per-rank model-index data, so they are exchanged exactly once and
// cached.  A rank whose capability later disagrees with the cached vote would desynchronise the
// collective choice, so that is a hard protocol error rather than a silent fallback.
constexpr uint32_t kDspine2GreedyTag = 0x59474d31u;

struct Dspine2GreedyVote {
    uint32_t tag;
    uint32_t status;
    uint32_t vote;
    uint32_t head_off;
    uint32_t head_rows;
};
static_assert(sizeof(Dspine2GreedyVote) == 20u &&
              sizeof(Dspine2GreedyVote) <= HM_RDMA_INLINE_MAX_BYTES);

inline bool dspine2_greedy_capable(const Engine &e) {
    return e.fabric.connected && e.rdma_zero_copy && !e.pipe && e.dspine2_step_scores_pin &&
           e.w.head_rows > 0u && e.cfg.rank < HM_RDMA_WORLD_SIZE;
}

inline bool dspine2_greedy_partition_ok(const uint32_t off[HM_RDMA_WORLD_SIZE],
                                        const uint32_t rows[HM_RDMA_WORLD_SIZE]) {
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        if (!rows[r] || off[r] > uint32_t(kVocab) || rows[r] > uint32_t(kVocab) - off[r])
            return false;
        for (uint32_t s = r + 1u; s < HM_RDMA_WORLD_SIZE; ++s) {
            const uint64_t a0 = off[r], a1 = uint64_t(off[r]) + rows[r];
            const uint64_t b0 = off[s], b1 = uint64_t(off[s]) + rows[s];
            if (a0 < b1 && b0 < a1) return false; // overlap: stock would sum two contributions
        }
    }
    return true;
}

inline hm_engine_status_t dspine2_greedy_agree_head(Engine &e) {
    Dspine2GreedyHeadView &view = e.dspine2_greedy_head;
    if (view.valid) {
        if (view.capable != dspine2_greedy_capable(e)) return HM_ENGINE_E_PROTOCOL;
        return HM_ENGINE_OK;
    }
    view = Dspine2GreedyHeadView{};
    if (!e.fabric.connected) {
        view.valid = true; // single rank: gather is impossible, stock path runs unchanged
        return HM_ENGINE_OK;
    }
    if (e.cfg.rank >= HM_RDMA_WORLD_SIZE) return HM_ENGINE_E_INVALID;
    Dspine2GreedyVote local{kDspine2GreedyTag, uint32_t(HM_ENGINE_OK),
                            dspine2_greedy_capable(e) ? 1u : 0u, e.w.head_off, e.w.head_rows};
    hm_rdma_inline_exchange_t ex{};
    ex.length = uint32_t(sizeof(local));
    std::memcpy(ex.local, &local, sizeof(local));
    const hm_engine_status_t st = exchange_inline(e, ex, 0);
    if (st != HM_ENGINE_OK) return st;

    Dspine2GreedyVote peers[HM_RDMA_WORLD_SIZE]{};
    peers[e.cfg.rank] = local;
    uint32_t links_seen = 0;
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        if (r == e.cfg.rank) continue;
        const int link = e.fabric.peer_link[r];
        if (link < 0 || unsigned(link) >= HM_RDMA_LINKS) return HM_ENGINE_E_PROTOCOL;
        std::memcpy(&peers[r], ex.peer[link], sizeof(Dspine2GreedyVote));
        if (peers[r].tag != kDspine2GreedyTag) return HM_ENGINE_E_PROTOCOL;
        links_seen |= 1u << unsigned(link);
    }
    if (links_seen != ((1u << HM_RDMA_LINKS) - 1u)) return HM_ENGINE_E_PROTOCOL;

    uint32_t statuses[HM_RDMA_WORLD_SIZE]{};
    bool all_capable = true;
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        statuses[r] = peers[r].status;
        view.off[r] = peers[r].head_off;
        view.rows[r] = peers[r].head_rows;
        if (!peers[r].vote) all_capable = false;
    }
    std::sort(statuses, statuses + HM_RDMA_WORLD_SIZE);
    for (uint32_t s : statuses)
        if (s != uint32_t(HM_ENGINE_OK)) return hm_engine_status_t(s);

    view.agreed = dspine2_greedy_partition_ok(view.off, view.rows);
    view.capable = all_capable;
    view.valid = true;
    return HM_ENGINE_OK;
}

// ---- step driver ---------------------------------------------------------------------------
// Decided once per engine by dspine2_greedy_agree_head(); never re-decided per step.
inline bool dspine2_greedy_gather_eligible(const Dspine2GreedyHeadView &view, const Engine &e,
                                           uint32_t bs, uint32_t k_cand) {
    if (!view.valid || !view.agreed || !view.capable) return false;
    if (!e.fabric.connected || !e.rdma_zero_copy || e.pipe) return false;
    if (!bs || bs > kDspine2Slots || !k_cand || k_cand > kDspine2Pass1TopK) return false;
    if (!e.dspine2_step_scores_pin) return false;
    return true;
}

// Gather capacity is a pure function of replicated state, so all ranks take the same branch.
inline bool dspine2_greedy_gather_fits(const Dspine2GreedyTailPlan &plan, uint64_t max_payload) {
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r)
        if (plan.bytes[r] > max_payload) return false;
    return plan.total_bytes <= max_payload;
}

inline hm_engine_status_t dspine2_greedy_gather_step(Engine &e, const Dspine2GreedyHeadView &view,
                                                     const uint32_t *ids, uint32_t bs,
                                                     uint32_t k_cand, uint32_t j, uint32_t ran_mask,
                                                     const uint8_t *target_k, float *local_dense,
                                                     float *out_scores, Dspine2GreedyTailPlan &plan,
                                                     bool &owner) {
    owner = false;
    // Shape first: a malformed call must report E_INVALID, not "not eligible".
    if (!bs || bs > kDspine2Slots || !k_cand || k_cand > kDspine2Pass1TopK)
        return HM_ENGINE_E_INVALID;
    if (e.cfg.rank >= HM_RDMA_WORLD_SIZE) return HM_ENGINE_E_INVALID;
    // Defensive: the call site must not enter here when the run-level decision said stock.
    if (!dspine2_greedy_gather_eligible(view, e, bs, k_cand)) return HM_ENGINE_E_PROTOCOL;

    uint32_t count[HM_RDMA_WORLD_SIZE]{};
    hm_engine_status_t st =
        dspine2_greedy_step_counts(ids, bs, k_cand, j, ran_mask, target_k, view.off, view.rows, count);
    if (st != HM_ENGINE_OK) return st;
    dspine2_greedy_step_offsets(count, plan);
    if (!dspine2_greedy_gather_fits(plan, uint64_t(kRdmaMaxPayload))) return HM_ENGINE_E_CAPACITY;

    // Producer barrier.  The sharded score kernel writes local_dense asynchronously on the
    // stream ops::set_ctx() bound, and the host is about to read it (pack) and, on the
    // owner, overwrite out_scores.  Wait on that producer stream itself: the gpu-spin flag
    // inside sync_producer is queued on e.stream and fires early whenever the two differ.
    // Nothing above this line touches producer memory, so the planning scan overlaps the
    // kernel.  A failed wait keeps the stock status and consumes nothing.
    if (!sync_producer_stream(e, ops::current_stream(), bs * k_cand)) return HM_ENGINE_E_HIP;

    // Scratch is sized once per thread and never empty: the transport rejects a null
    // destination before its zero-total shortcut, and reconstruct must never read bytes a
    // previous step left behind.
    static thread_local std::vector<float> full;
    if (full.size() < kDspine2MaxScores) full.resize(kDspine2MaxScores);

    const uint32_t me = e.cfg.rank;
    float *mine = plan.bytes[me] ? full.data() + plan.offsets[me] / sizeof(float) : nullptr;
    st = dspine2_greedy_pack(ids, bs, k_cand, j, ran_mask, target_k, view.off, view.rows, me,
                             local_dense, mine, count[me]);
    if (st != HM_ENGINE_OK) return st;

    st = dspine2_greedy_gather_bytes(e, plan.offsets, plan.bytes, mine, full.data());
    if (st != HM_ENGINE_OK) return st;

    if (me != 0u) return HM_ENGINE_OK; // only the owner reads the scores
    owner = true;
    return dspine2_greedy_reconstruct(ids, bs, k_cand, j, ran_mask, target_k, view.off, view.rows,
                                      plan, full.data(), out_scores);
}

}  // namespace hmrt

#endif  // HM_RUNTIME_DSPINE2_GREEDY_TAIL_ENGINE_HPP
