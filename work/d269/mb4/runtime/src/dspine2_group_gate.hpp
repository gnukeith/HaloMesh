// All-or-nothing admission for one dspine2 draft group.
//
// A group enters several collectives (Pass-1 full-packet allgather, per-step
// AllReduce, FP32 score reduction, inline agreement, hybrid suffix exchange).
// The transport reports a shape or participation mismatch only after the peers
// have posted, so a rank that declines locally used to leave its peers inside
// a group, and a rank with no work used to return success while the others
// worked. This gate publishes one explicit record per group before any group
// work: a fixed 96-byte header on the inline exchange, then the exact per-slot
// body on the equal-byte allgather whose length the header round already
// agreed. Every rank compares all three records word for word and takes the
// same decision. Equality is the comparison itself, never a digest.
#ifndef HM_DSPINE2_GROUP_GATE_HPP
#define HM_DSPINE2_GROUP_GATE_HPP

#include "runtime_internal.hpp"

#include <bit>

namespace hmrt {

inline constexpr uint32_t kDspine2GateMagic = 0x484d4731u; /* "HMG1" */
inline constexpr uint32_t kDspine2GateHeaderWords = 24u;    /* HM_RDMA_INLINE_MAX_BYTES / 4 */
inline constexpr uint32_t kDspine2GateSlotWords = 20u;
inline constexpr uint32_t kDspine2GateKindGroup = 1u;
inline constexpr uint32_t kDspine2GateKindTerminal = 2u;
inline constexpr size_t kDspine2GateMaxBodyBytes =
    size_t(kDspine2Slots) * kDspine2GateSlotWords * sizeof(uint32_t);

static_assert(kDspine2GateHeaderWords * sizeof(uint32_t) == HM_RDMA_INLINE_MAX_BYTES);
static_assert(kDspine2GateMaxBodyBytes * 3u <= HM_RDMA_MAX_PAYLOAD_BYTES);

/* One scope: the eager proposal of a step, or the deferred resolution of a
 * plan. Ordinals count groups inside the scope, so a rank with fewer groups,
 * no groups or a different order cannot line up with its peers. */
struct Dspine2GroupGate {
    uint64_t step = 0;
    uint32_t phase = 0;        /* 0 eager propose, 1 deferred resolve */
    uint32_t ordinal = 0;      /* next group index inside this scope */
    uint32_t rounds = 0;       /* published records, for framing accounting */
    uint32_t framed_bytes = 0; /* bytes this rank published */
    bool sealed = false;       /* a decline is already agreed; publish nothing more */
    hm_engine_status_t sealed_status = HM_ENGINE_OK;
};

struct Dspine2GateSlot {
    const SeqState *seq;
    uint32_t count, anchor, slot, pos;
    bool previous, picks;
    uint32_t slot_max_drafts;
};

inline bool dspine2_group_gate_active(const Engine &e) {
    return e.w.dspine2 && e.fabric.connected && e.fabric.rdma;
}

inline void dspine2_group_seal(Dspine2GroupGate &gate, hm_engine_status_t st) {
    gate.sealed = true;
    gate.sealed_status = st;
}

/* Live state only: nothing here may be captured once per scope or per step. */
inline void dspine2_gate_header(uint32_t *w, const Engine &e, const Dspine2GroupGate &gate,
                                uint32_t kind, hm_engine_status_t status,
                                const Dspine2GateSlot *slots, uint32_t bs, uint32_t rows,
                                bool greedy, uint32_t active, const Dspine2DraftBudget *budget,
                                bool custom_runner) {
    std::memset(w, 0, kDspine2GateHeaderWords * sizeof(uint32_t));
    w[0] = kDspine2GateMagic;
    w[1] = uint32_t(status);
    w[21] = kind;
    w[2] = gate.ordinal;
    w[3] = uint32_t(gate.step);
    w[4] = uint32_t(gate.step >> 32);
    w[5] = gate.phase | (uint32_t(custom_runner) << 8) | (HM_RDMA_WORLD_SIZE << 16);
    if (kind != kDspine2GateKindGroup || status != HM_ENGINE_OK || !bs) return;
    uint32_t max_count = 0;
    for (uint32_t i = 0; i < bs; ++i) max_count = std::max(max_count, slots[i].count);
    w[6] = bs;
    w[7] = rows;
    w[8] = uint32_t(greedy) | (max_count << 8);
    w[9] = active;
    if (budget) {
        w[10] = budget->global_room;
        w[11] = budget->hybrid_used;
        w[12] = budget->hybrid_reserved;
        w[13] = uint32_t(budget->has_slot_limits);
    }
    w[14] = e.suffix_limit;
    w[15] = e.suffix_min;
    w[16] = std::bit_cast<uint32_t>(e.dspine2_min_cum_prob);
    w[17] = uint32_t(e.adaptive) | (uint32_t(e.rdma_zero_copy) << 1) |
            (uint32_t(e.pipe != nullptr) << 2) | (uint32_t(e.tier1_fusions) << 3) |
            (uint32_t(e.fabric.connected) << 4) | (uint32_t(e.w.dspine2) << 5) |
            (e.dspine2_k << 8) | (e.spec_multi_k << 16) | (e.spec_max_active << 24);
    /* The head shard range is rank-local by design; only the predicates that
     * select the compact candidate path in dspine2_draft_batch must agree. */
    w[18] = uint32_t(e.w.head_rows <= 65536u) |
            (uint32_t(e.w.head_off <= uint32_t(kVocab)) << 1) |
            (uint32_t(e.w.head_off <= uint32_t(kVocab) &&
                      e.w.head_rows <= uint32_t(kVocab) - e.w.head_off)
             << 2);
    w[20] = bs * kDspine2GateSlotWords;
}

inline void dspine2_gate_body(uint32_t *w, const Dspine2GateSlot *slots, uint32_t bs) {
    for (uint32_t i = 0; i < bs; ++i) {
        uint32_t *o = w + size_t(i) * kDspine2GateSlotWords;
        std::memset(o, 0, kDspine2GateSlotWords * sizeof(uint32_t));
        const auto &x = slots[i];
        if (!x.seq) continue;
        const auto &s = *x.seq;
        o[0] = s.seq_id;
        o[1] = x.slot;
        o[2] = x.pos;
        o[3] = x.anchor;
        o[4] = x.count;
        o[5] = uint32_t(x.previous);
        o[6] = uint32_t(x.picks);
        o[7] = x.slot_max_drafts;
        o[8] = std::bit_cast<uint32_t>(s.sp.temperature);
        o[9] = std::bit_cast<uint32_t>(s.sp.top_p);
        o[10] = s.sp.top_k;
        o[11] = uint32_t(s.sp.seed);
        o[12] = uint32_t(s.sp.seed >> 32);
        o[13] = s.sp.max_tokens;
        o[14] = s.sp.eos_token_id;
        o[15] = s.sp.flags;
        o[16] = s.pending_draft_count;
        o[17] = s.processed;
        o[18] = s.emitted;
        o[19] = uint32_t(s.suffix_hit) | (uint32_t(s.backed_off()) << 1) |
                (uint32_t(s.finished) << 2) | (uint32_t(s.active) << 3) |
                (uint32_t(s.dfly_prev_valid) << 4);
    }
}

inline uint32_t dspine2_gate_slots(Dspine2GateSlot *out, const Engine &e, const Dspine2Batch &group,
                                   const Dspine2DraftBudget *budget) {
    for (uint32_t i = 0; i < group.size; ++i) {
        const auto &x = group.slots[i];
        out[i] = {x.slot < e.slot_seq.size() ? e.slot_seq[x.slot] : nullptr,
                  x.count,
                  x.anchor,
                  x.slot,
                  x.pos,
                  x.previous != nullptr,
                  x.picks != nullptr,
                  (budget && budget->has_slot_limits && x.slot < kMaxSeqSlots)
                      ? budget->slot_max_drafts[x.slot]
                      : 0u};
    }
    return group.size;
}

inline uint32_t dspine2_gate_slots(Dspine2GateSlot *out, const Engine &e, const DraftBatch &batch,
                                   const Dspine2DraftBudget *budget) {
    for (uint32_t i = 0; i < batch.size; ++i) {
        const auto &x = batch.slots[i];
        out[i] = {x.slot < e.slot_seq.size() ? e.slot_seq[x.slot] : nullptr,
                  x.count,
                  x.anchor,
                  x.slot,
                  x.pos,
                  false,
                  false,
                  (budget && budget->has_slot_limits && x.slot < kMaxSeqSlots)
                      ? budget->slot_max_drafts[x.slot]
                      : 0u};
    }
    return batch.size;
}

/* Publish one record and take the unanimous decision. Returns OK only when all
 * three ranks published an identical, error-free record of the same kind at the
 * same ordinal; a terminal record ends the scope, a group record admits it. */
inline hm_engine_status_t dspine2_group_publish(Engine &e, Dspine2GroupGate &gate,
                                                const Dspine2GateSlot *slots, uint32_t bs,
                                                uint32_t rows, bool greedy, uint32_t active,
                                                const Dspine2DraftBudget *budget,
                                                bool custom_runner, uint32_t kind,
                                                hm_engine_status_t local_st) {
    if (gate.sealed) return gate.sealed_status;
    if (!dspine2_group_gate_active(e)) return local_st;
    if (kind == kDspine2GateKindGroup && local_st == HM_ENGINE_OK) {
        if (!bs) local_st = HM_ENGINE_E_PROTOCOL;
        for (uint32_t i = 0; i < bs && local_st == HM_ENGINE_OK; ++i)
            if (!slots[i].seq) local_st = HM_ENGINE_E_PROTOCOL;
    }
    uint32_t header[kDspine2GateHeaderWords];
    dspine2_gate_header(header, e, gate, kind, local_st, slots, bs, rows, greedy, active, budget,
                        custom_runner);
    hm_rdma_inline_exchange_t ex{};
    ex.length = uint32_t(sizeof(header));
    std::memcpy(ex.local, header, sizeof(header));
    auto st = exchange_inline(e, ex, 0);
    if (st != HM_ENGINE_OK) {
        dspine2_group_seal(gate, st);
        return st;
    }
    gate.rounds += 1;
    gate.framed_bytes += uint32_t(sizeof(header));
    uint32_t codes[3] = {header[1], 0u, 0u};
    bool same = true;
    for (int p = 0; p < int(HM_RDMA_LINKS); ++p) {
        std::memcpy(&codes[p + 1], ex.peer[p] + sizeof(uint32_t), sizeof(uint32_t));
        same &= std::memcmp(ex.peer[p], header, sizeof(header)) == 0;
    }
    std::sort(codes, codes + 3);
    for (uint32_t c : codes) {
        if (c == uint32_t(HM_ENGINE_OK)) continue;
        dspine2_group_seal(gate, hm_engine_status_t(c));
        return gate.sealed_status;
    }
    if (!same) {
        dspine2_group_seal(gate, HM_ENGINE_E_PROTOCOL);
        return gate.sealed_status;
    }
    ++gate.ordinal;
    if (kind == kDspine2GateKindTerminal) return HM_ENGINE_OK;

    const size_t body_bytes = size_t(bs) * kDspine2GateSlotWords * sizeof(uint32_t);
    uint32_t local[kDspine2Slots * kDspine2GateSlotWords];
    uint8_t all[3u * kDspine2GateMaxBodyBytes];
    dspine2_gate_body(local, slots, bs);
    st = allgather_equal_bytes(e, local, body_bytes, all);
    if (st != HM_ENGINE_OK) {
        dspine2_group_seal(gate, st);
        return st;
    }
    gate.rounds += 1;
    gate.framed_bytes += uint32_t(body_bytes);
    const uint8_t *mine = all + size_t(e.cfg.rank) * body_bytes;
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        if (r == e.cfg.rank) continue;
        if (std::memcmp(all + size_t(r) * body_bytes, mine, body_bytes) != 0) {
            dspine2_group_seal(gate, HM_ENGINE_E_PROTOCOL);
            return gate.sealed_status;
        }
    }
    return HM_ENGINE_OK;
}

inline hm_engine_status_t dspine2_group_admit(Engine &e, Dspine2GroupGate &gate,
                                              std::span<const Dspine2GateSlot> slots, uint32_t rows,
                                              bool greedy, uint32_t active,
                                              const Dspine2DraftBudget *budget, bool custom_runner,
                                              hm_engine_status_t local_st) {
    return dspine2_group_publish(e, gate, slots.data(), uint32_t(slots.size()), rows, greedy,
                                 active, budget, custom_runner, kDspine2GateKindGroup, local_st);
}

/* Terminal record: every rank must reach it at the same ordinal with the same
 * status, so a rank that still has a group cannot enter it and a rank with no
 * work cannot return success while its peers work. */
inline hm_engine_status_t dspine2_group_close(Engine &e, Dspine2GroupGate &gate,
                                              hm_engine_status_t local_st) {
    return dspine2_group_publish(e, gate, nullptr, 0, 0, false, 0, nullptr, false,
                                 kDspine2GateKindTerminal, local_st);
}

} // namespace hmrt

#endif // HM_DSPINE2_GROUP_GATE_HPP
