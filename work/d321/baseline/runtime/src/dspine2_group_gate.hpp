// One-phase exact admission for one dspine2 draft group.
//
// Every publish (group or terminal) is one fixed-size canonical record sent on
// one equal-byte allgather. All ranks compare all three records word for word
// (memcmp), never a digest; length never varies with the local group shape.
// Group record = 24-word header + 16 fixed 17-word slot lanes (zero padded).
#ifndef HM_DSPINE2_GROUP_GATE_HPP
#define HM_DSPINE2_GROUP_GATE_HPP

#include "runtime_internal.hpp"

#include <bit>

namespace hmrt {

inline constexpr uint32_t kDspine2GateMagic = 0x484d4732u; /* "HMG2" */
inline constexpr uint32_t kDspine2GateHeaderWords = 24u;
inline constexpr uint32_t kDspine2GateSlotWords = 17u;
inline constexpr uint32_t kDspine2GateKindGroup = 1u;
inline constexpr uint32_t kDspine2GateKindTerminal = 2u;
inline constexpr uint32_t kDspine2GateWords =
    kDspine2GateHeaderWords + kDspine2Slots * kDspine2GateSlotWords;
inline constexpr size_t kDspine2GateBytes = size_t(kDspine2GateWords) * sizeof(uint32_t);
static_assert(kDspine2GateMagic == 0x484d4732u);

struct Dspine2GroupGate {
    uint64_t step = 0;
    uint32_t phase = 0;        /* 0 eager propose, 1 deferred resolve */
    uint32_t ordinal = 0;      /* next publish index inside this scope */
    uint32_t rounds = 0;
    uint32_t framed_bytes = 0;
    bool sealed = false;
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

/* Live state only; fixed layout, zero tail canonical. */
inline void dspine2_gate_record(uint32_t *w, const Engine &e, const Dspine2GroupGate &gate,
                                uint32_t kind, hm_engine_status_t status,
                                const Dspine2GateSlot *slots, uint32_t bs, uint32_t rows,
                                bool greedy, uint32_t active, const Dspine2DraftBudget *budget,
                                bool custom_runner) {
    std::memset(w, 0, kDspine2GateBytes);
    w[0] = kDspine2GateMagic;
    w[1] = uint32_t(status);
    w[2] = gate.ordinal;
    w[3] = uint32_t(gate.step);
    w[4] = uint32_t(gate.step >> 32);
    w[5] = gate.phase | (uint32_t(custom_runner) << 8) | (HM_RDMA_WORLD_SIZE << 16);
    w[21] = kind;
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
            (uint32_t(e.fabric.connected) << 4) | (uint32_t(bool(e.w.dspine2)) << 5) |
            (uint32_t(e.dspine2_k) << 8) | (uint32_t(e.spec_multi_k) << 16) |
            (uint32_t(e.spec_max_active) << 24);
    w[18] = uint32_t(e.w.head_rows <= 65536u) |
            (uint32_t(e.w.head_off <= uint32_t(kVocab)) << 1) |
            (uint32_t(e.w.head_off <= uint32_t(kVocab) &&
                      e.w.head_rows <= uint32_t(kVocab) - e.w.head_off)
             << 2);
    w[20] = bs * kDspine2GateSlotWords;
    for (uint32_t i = 0; i < bs; ++i) {
        uint32_t *o = w + kDspine2GateHeaderWords + size_t(i) * kDspine2GateSlotWords;
        const auto &x = slots[i];
        if (!x.seq) continue;
        const auto &s = *x.seq;
        o[0] = s.seq_id;
        o[1] = (x.slot & 0xffu) | ((x.count & 0xffu) << 8) | (uint32_t(x.previous) << 16) |
               (uint32_t(x.picks) << 17) | ((x.slot_max_drafts & 0x3ffu) << 18);
        o[2] = x.pos;
        o[3] = x.anchor;
        o[4] = std::bit_cast<uint32_t>(s.sp.temperature);
        o[5] = std::bit_cast<uint32_t>(s.sp.top_p);
        o[6] = s.sp.top_k;
        o[7] = uint32_t(s.sp.seed);
        o[8] = uint32_t(s.sp.seed >> 32);
        o[9] = s.sp.max_tokens;
        o[10] = s.sp.eos_token_id;
        o[11] = s.sp.flags;
        o[12] = s.pending_draft_count;
        o[13] = s.processed;
        o[14] = s.emitted;
        o[15] = uint32_t(s.suffix_hit) | (uint32_t(s.backed_off()) << 1) |
                (uint32_t(s.finished) << 2) | (uint32_t(s.active) << 3) |
                (uint32_t(s.dfly_prev_valid) << 4);
        o[16] = s.dfly_prev_pos;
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

/* Publish one fixed record on one allgather; compare all 3 records exactly. */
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
    uint32_t local[kDspine2GateWords];
    dspine2_gate_record(local, e, gate, kind, local_st, slots, bs, rows, greedy, active, budget,
                        custom_runner);
    uint8_t all[3u * kDspine2GateBytes];
    auto st = allgather_equal_bytes(e, local, kDspine2GateBytes, all);
    if (st != HM_ENGINE_OK) {
        dspine2_group_seal(gate, st);
        return st;
    }
    gate.rounds += 1;
    gate.framed_bytes += uint32_t(kDspine2GateBytes);
    uint32_t codes[3] = {local[1], 0u, 0u};
    bool same = true;
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        const uint8_t *peer = all + size_t(r) * kDspine2GateBytes;
        const uint32_t *pw = reinterpret_cast<const uint32_t *>(peer);
        codes[r] = pw[1];
        if (r != unsigned(e.cfg.rank) &&
            std::memcmp(peer, local, kDspine2GateBytes) != 0)
            same = false;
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

inline hm_engine_status_t dspine2_group_close(Engine &e, Dspine2GroupGate &gate,
                                              hm_engine_status_t local_st) {
    return dspine2_group_publish(e, gate, nullptr, 0, 0, false, 0, nullptr, false,
                                 kDspine2GateKindTerminal, local_st);
}

} // namespace hmrt

#endif // HM_DSPINE2_GROUP_GATE_HPP
