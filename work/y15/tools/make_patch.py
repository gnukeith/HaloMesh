#!/usr/bin/env python3
"""Build the y15 production patch against the read-only reference-v8 kernels.

Every edit is an exact-string replacement asserted to hit exactly once, so the emitted diff
cannot silently drift from the reference.  Nothing outside work/y15 is written.

Usage: python3 tools/make_patch.py
"""
import difflib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
REFBASE = "/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8"
PATCH_DIR = os.path.join(ROOT, "patch")
GEN = os.path.join(ROOT, "gen", "patched")

EDITS = {
    "kernels/runtime/src/dspine2.cpp": [
        ("""#include "dspine2_save_batch.hpp"
""",
         """#include "dspine2_save_batch.hpp"
#include "dspine2_greedy_tail_engine.hpp"
"""),
        ("""    struct StepAgree {
        uint32_t active_mask;
        uint32_t toks[kDspine2Slots];
    };
""",
         """    // Greedy tail gather state: decided once per engine, never re-decided per step.
    Dspine2GreedyHeadView &greedy_head = e.dspine2_greedy_head;
    Dspine2GreedyTailPlan greedy_plan;
    bool greedy_gather = false;
    bool greedy_owner = false;

    struct StepAgree {
        uint32_t active_mask;
        uint32_t toks[kDspine2Slots];
        uint32_t greedy_digest; // layout fingerprint, cross-checked on every step
    };
"""),
        ("""    static_assert(kDspine2Pass1TopK <= 1024u && kDspine2Slots <= 16u);
""",
         """    static_assert(kDspine2Pass1TopK <= 1024u && kDspine2Slots <= 16u);
    // Fallback decided before the tail loop, from replicated data plus the once-per-engine
    // agreed capability vote.  When false the tail runs the stock dense allreduce unchanged.
    if (greedy) {
        if (auto gst = dspine2_greedy_agree_head(e); gst != HM_ENGINE_OK) return gst;
        greedy_gather = dspine2_greedy_gather_eligible(greedy_head, e, bs, k_cand);
    }
"""),
        ("""        // 4. Score locally owned Top-1024 candidates directly into mapped RDMA FP32 buffer
        //    (zero global atomics, zero D2H copies) and select y_j on host.
        F32HostReduction score_red;
        st = score_red.begin(e, bs * k_cand);
        if (st != HM_ENGINE_OK) return st;
        if (compact_cand) {
            if (!score_red.slot.tx) return HM_ENGINE_E_PROTOCOL;
            float *tx = static_cast<float *>(score_red.slot.tx);
            std::memset(tx, 0, size_t(bs) * k_cand * sizeof(float));
            if (step_has_invalid[j - 1u]) {
                const uint32_t *sids = e.dspine2_step_ids_pin + step_id_off;
                for (uint32_t b = 0; b < bs; ++b) {
                    if (j >= target_k[b]) continue;
                    for (uint32_t c = 0; c < k_cand; ++c) {
                        if (sids[size_t(b) * k_cand + c] >= uint32_t(kVocab))
                            tx[size_t(b) * k_cand + c] = -INFINITY;
                    }
                }
            }
            std::atomic_thread_fence(std::memory_order_release);
            st = ops::dspine2_cand_score_shard_compact(
                e.w.head, h_corr, e.dspine2_cand_ids + step_compact_off[j - 1u],
                step_compact_cnt[j - 1u], k_cand, e.w.head_rows, tx);
        } else {
            st = ops::dspine2_cand_score_shard(e.w.head, h_corr, e.dspine2_cand_ids + step_id_off,
                                               bs, k_cand, e.w.head_off, e.w.head_rows,
                                               score_red.dest(e.dspine2_cand_vals));
        }
        if (st != HM_ENGINE_OK) return st;
        st = score_red.finish(e, e.dspine2_cand_vals, e.dspine2_step_scores_pin);
        if (st != HM_ENGINE_OK) return st;
""",
         """        // 4. Score locally owned Top-1024 candidates and select y_j on host.  Greedy gathers
        //    only this rank's owned FP32 positions to the owner in original shortlist order;
        //    sampled keeps the dense allreduce untouched.  No replica, no distributed exp.
        F32HostReduction score_red;
        if (!greedy_gather) {
            st = score_red.begin(e, bs * k_cand);
            if (st != HM_ENGINE_OK) return st;
        }
        float *local_scores =
            greedy_gather ? e.dspine2_step_scores_pin : score_red.dest(e.dspine2_cand_vals);
        if (compact_cand) {
            if (!greedy_gather && !score_red.slot.tx) return HM_ENGINE_E_PROTOCOL;
            std::memset(local_scores, 0, size_t(bs) * k_cand * sizeof(float));
            if (step_has_invalid[j - 1u]) {
                const uint32_t *sids = e.dspine2_step_ids_pin + step_id_off;
                for (uint32_t b = 0; b < bs; ++b) {
                    if (j >= target_k[b]) continue;
                    for (uint32_t c = 0; c < k_cand; ++c) {
                        if (sids[size_t(b) * k_cand + c] >= uint32_t(kVocab))
                            local_scores[size_t(b) * k_cand + c] = -INFINITY;
                    }
                }
            }
            std::atomic_thread_fence(std::memory_order_release);
            st = ops::dspine2_cand_score_shard_compact(
                e.w.head, h_corr, e.dspine2_cand_ids + step_compact_off[j - 1u],
                step_compact_cnt[j - 1u], k_cand, e.w.head_rows, local_scores);
        } else {
            st = ops::dspine2_cand_score_shard(e.w.head, h_corr, e.dspine2_cand_ids + step_id_off,
                                               bs, k_cand, e.w.head_off, e.w.head_rows,
                                               local_scores);
        }
        if (st != HM_ENGINE_OK) return st;
        if (greedy_gather) {
            st = dspine2_greedy_gather_step(e, greedy_head, e.dspine2_step_ids_pin + step_id_off,
                                            bs, k_cand, j, ran_mask, target_k, local_scores,
                                            e.dspine2_step_scores_pin, greedy_plan, greedy_owner);
            if (st != HM_ENGINE_OK) return st;
            if (greedy_owner != (e.cfg.rank == 0u)) return HM_ENGINE_E_PROTOCOL;
        } else {
            st = score_red.finish(e, e.dspine2_cand_vals, e.dspine2_step_scores_pin);
            if (st != HM_ENGINE_OK) return st;
        }
"""),
        ("""        const uint32_t ran_mask = active_mask;
        local_agree = {};
        hm_engine_status_t sel_st = HM_ENGINE_OK;
        for (uint32_t b = 0; b < bs; ++b) {
            if (j >= target_k[b] || !(ran_mask & (1u << b))) continue;
            auto &seq = *e.slot_seq[batch.slots[b].slot];
            uint32_t tok = 0;
            double pj = 1.0;
            st = dspine2_select_token(e, seq, e.dspine2_step_ids_pin + step_id_off + size_t(b) * k_cand,
                                      e.dspine2_step_scores_pin + size_t(b) * k_cand, k_cand,
                                      greedy, step, j, greedy ? nullptr : &seq.pending_q_sparse[j],
                                      &tok, (greedy && min_cum_prob > 0.0) ? &pj : nullptr);
            if (st != HM_ENGINE_OK) {
                sel_st = st;
                break;
            }
            local_agree.toks[b] = tok;
            seq.pending_draft_count = j + 1u;
            seq.pending_q_deterministic = greedy;
            step_probs[b] = pj;
            if (!greedy && j + 1u >= target_k[b]) active_mask &= ~(1u << b);
        }
        if (greedy && sel_st == HM_ENGINE_OK) {
""",
         """        const uint32_t ran_mask = active_mask;
        local_agree = {};
        hm_engine_status_t sel_st = HM_ENGINE_OK;
        // Only the owner holds the gathered scores, so only the owner decides; the rest adopt
        // the owner payload through the existing agreement below.
        const bool owner_decides = !greedy_gather || e.cfg.rank == 0u;
        local_agree.greedy_digest =
            greedy_gather ? dspine2_greedy_layout_digest(greedy_plan, greedy_head) : 0u;
        for (uint32_t b = 0; b < bs; ++b) {
            if (j >= target_k[b] || !(ran_mask & (1u << b))) continue;
            auto &seq = *e.slot_seq[batch.slots[b].slot];
            if (owner_decides) {
                uint32_t tok = 0;
                double pj = 1.0;
                st = dspine2_select_token(
                    e, seq, e.dspine2_step_ids_pin + step_id_off + size_t(b) * k_cand,
                    e.dspine2_step_scores_pin + size_t(b) * k_cand, k_cand, greedy, step, j,
                    greedy ? nullptr : &seq.pending_q_sparse[j], &tok,
                    (greedy && min_cum_prob > 0.0) ? &pj : nullptr);
                if (st != HM_ENGINE_OK) {
                    sel_st = st;
                    break;
                }
                local_agree.toks[b] = tok;
                step_probs[b] = pj;
                if (!greedy && j + 1u >= target_k[b]) active_mask &= ~(1u << b);
            }
            seq.pending_draft_count = j + 1u;
            seq.pending_q_deterministic = greedy;
        }
        if (greedy && sel_st == HM_ENGINE_OK && owner_decides) {
"""),
        ("""        if (agreed.active_mask & ~allowed) return HM_ENGINE_E_PROTOCOL;
        for (uint32_t b = 0; b < bs; ++b) {
            if (j >= target_k[b] || !(ran_mask & (1u << b))) continue;
""",
         """        if (agreed.active_mask & ~allowed) return HM_ENGINE_E_PROTOCOL;
        // Free cross-check: a rank whose derived layout differs from the owner's would have
        // gathered a different table, so fail fast before committing any token.
        if (greedy_gather && agreed.greedy_digest != local_agree.greedy_digest)
            return HM_ENGINE_E_PROTOCOL;
        for (uint32_t b = 0; b < bs; ++b) {
            if (j >= target_k[b] || !(ran_mask & (1u << b))) continue;
"""),
    ],
    "kernels/runtime/src/collectives.cpp": [
        ("""static hm_engine_status_t gather_bytes(Engine &e, const RawGather &g) {
    if (!e.pipe) {
        auto st = retire_next_slot(e);
        if (st != HM_ENGINE_OK) return st;
    }
    auto rc = hm_rdma_allgather_bytes(e.fabric.rdma,0,g.offsets,g.bytes,
                                       g.buffer+g.offsets[e.cfg.rank],g.buffer);
    return map_t_at(rc,"allgather",g.bytes[e.cfg.rank],0);
}
""",
         """static hm_engine_status_t gather_bytes(Engine &e, const RawGather &g) {
    if (!e.pipe) {
        auto st = retire_next_slot(e);
        if (st != HM_ENGINE_OK) return st;
    }
    auto rc = hm_rdma_allgather_bytes(e.fabric.rdma,0,g.offsets,g.bytes,
                                       g.buffer+g.offsets[e.cfg.rank],g.buffer);
    return map_t_at(rc,"allgather",g.bytes[e.cfg.rank],0);
}

// Greedy DSpine2 tail: one-round byte-slice gather of this rank's owned candidate scores.
// Retires the slot the next collective will use first, so the exchange never overlaps an
// occupied slot, and hm_rdma_allgather_bytes itself refuses while a collective is in flight.
hm_engine_status_t dspine2_greedy_gather_bytes(Engine &e,
                                               const size_t offsets[HM_RDMA_WORLD_SIZE],
                                               const size_t bytes[HM_RDMA_WORLD_SIZE],
                                               const void *local_src, void *full_dst) {
    if (!e.fabric.rdma || !e.fabric.connected) return HM_ENGINE_E_RDMA;
    if (!e.pipe) {
        auto st = retire_next_slot(e);
        if (st != HM_ENGINE_OK) return st;
    }
    auto rc = hm_rdma_allgather_bytes(e.fabric.rdma, 0, offsets, bytes, local_src, full_dst);
    return map_t_at(rc, "greedy_gather", uint32_t(bytes[e.cfg.rank]), 0);
}
"""),
    ],
    "kernels/runtime/src/runtime_internal.hpp": [
        ("""struct AttentionBatch;
struct Engine {
""",
         """struct AttentionBatch;
#include "dspine2_greedy_tail.hpp"
struct Engine {
"""),
        ("""    float *dspine2_step_scores_pin = nullptr;
""",
         """    float *dspine2_step_scores_pin = nullptr;
    /* Once-per-engine agreed head shard bounds for the greedy tail gather. */
    Dspine2GreedyHeadView dspine2_greedy_head;
"""),
        ("""hm_engine_status_t allgather_equal_bytes(Engine &e, const void *local_src, size_t per_rank_bytes,
                                         void *dst_3x);
""",
         """hm_engine_status_t allgather_equal_bytes(Engine &e, const void *local_src, size_t per_rank_bytes,
                                         void *dst_3x);
hm_engine_status_t dspine2_greedy_gather_bytes(Engine &e,
                                               const size_t offsets[HM_RDMA_WORLD_SIZE],
                                               const size_t bytes[HM_RDMA_WORLD_SIZE],
                                               const void *local_src, void *full_dst);
"""),
    ],
}

NEW_FILES = [
    ("kernels/runtime/src/dspine2_greedy_tail.hpp", "dspine2_greedy_tail.hpp"),
    ("kernels/runtime/src/dspine2_greedy_tail_engine.hpp", "dspine2_greedy_tail_engine.hpp"),
]


def apply(rel, text):
    for i, (old, new) in enumerate(EDITS[rel]):
        n = text.count(old)
        if n != 1:
            raise SystemExit("%s: edit %d matched %d times (want exactly 1)" % (rel, i, n))
        text = text.replace(old, new, 1)
    return text


def main():
    os.makedirs(GEN, exist_ok=True)
    diff = []
    for rel in sorted(EDITS):
        src = os.path.join(REFBASE, rel)
        old = open(src, "r", encoding="utf-8").read()
        new = apply(rel, old)
        out = os.path.join(GEN, os.path.basename(rel))
        open(out, "w", encoding="utf-8").write(new)
        diff.extend(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                         fromfile="a/" + rel, tofile="b/" + rel, n=3))
    for rel, name in NEW_FILES:
        text = open(os.path.join(PATCH_DIR, name), "r", encoding="utf-8").read()
        diff.extend(difflib.unified_diff([], text.splitlines(True),
                                         fromfile="/dev/null", tofile="b/" + rel, n=3))
    path = os.path.join(PATCH_DIR, "y15.patch")
    open(path, "w", encoding="utf-8").write("".join(diff))
    print("wrote %s (%d lines)" % (path, sum(1 for _ in open(path))))


if __name__ == "__main__":
    main()
