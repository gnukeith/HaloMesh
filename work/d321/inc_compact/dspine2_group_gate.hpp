// One-phase exact admission for one dspine2 draft group.
//
// Compact canonical packing of the D269 live semantic record: bit-exact
// equality of every live field, no digest/hash. Normal records fit a fixed
// 219-word/876 B record (one equal-byte allgather, identical round count).
// Values outside compact bit widths set a reserved "wide" bit in word 1 and
// trigger one extra exact full-domain allgather (313 words/1252 B), so no
// exceptional value aliases; the compact and wide layouts are canonical.
#ifndef HM_DSPINE2_GROUP_GATE_HPP
#define HM_DSPINE2_GROUP_GATE_HPP

#include "runtime_internal.hpp"

#include <bit>

namespace hmrt {

inline constexpr uint32_t kDspine2GateMagic = 0x484d4732u; /* "HMG2" */
inline constexpr uint32_t kDspine2GateKindGroup = 1u;
inline constexpr uint32_t kDspine2GateKindTerminal = 2u;
inline constexpr uint32_t kDspine2GateSlotBits = 421u;
inline constexpr uint32_t kDspine2GateHeaderBits = 263u;
inline constexpr uint32_t kDspine2GateBits =
    kDspine2GateHeaderBits + kDspine2Slots * kDspine2GateSlotBits;
inline constexpr uint32_t kDspine2GateWords = (kDspine2GateBits + 31u) / 32u;
inline constexpr size_t kDspine2GateBytes = size_t(kDspine2GateWords) * sizeof(uint32_t);
static_assert(kDspine2GateBits == 6999u && kDspine2GateWords == 219u);

inline constexpr uint32_t kDspine2WideSlotBits = 583u;
inline constexpr uint32_t kDspine2WideHeaderBits = 659u;
inline constexpr uint32_t kDspine2WideBits =
    kDspine2WideHeaderBits + kDspine2Slots * kDspine2WideSlotBits;
inline constexpr uint32_t kDspine2WideWords = (kDspine2WideBits + 31u) / 32u;
inline constexpr size_t kDspine2WideBytes = size_t(kDspine2WideWords) * sizeof(uint32_t);
static_assert(kDspine2WideBits == 9987u && kDspine2WideWords == 313u);

struct Dspine2GroupGate {
    uint64_t step = 0;
    uint32_t phase = 0;        /* 0 eager propose, 1 deferred resolve */
    uint32_t ordinal = 0;      /* next publish index inside this scope */
    uint32_t rounds = 0;       /* wire exchanges, for framing accounting */
    uint32_t framed_bytes = 0; /* bytes this rank published */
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

struct GateBitWriter {
    uint32_t *w;
    uint32_t bit = 0;
    bool fits = true;
    void put(uint64_t v, unsigned bits) {
        if (bits < 64u && (v >> bits) != 0u) fits = false;
        if (bits < 64u) v &= (uint64_t(1) << bits) - 1u;
        while (bits) {
            const uint32_t wi = bit >> 5;
            const uint32_t off = bit & 31u;
            const unsigned take = std::min(bits, 32u - off);
            const uint32_t mask = take == 32u ? 0xffffffffu : ((uint32_t(1) << take) - 1u);
            w[wi] |= (uint32_t(v) & mask) << off;
            v >>= take;
            bits -= take;
            bit += take;
        }
    }
    void zero(unsigned bits) { bit += bits; }
};

inline uint32_t gate_u32_bits(float f) { return std::bit_cast<uint32_t>(f); }

inline void dspine2_gate_slot_compact(GateBitWriter &bw, const Dspine2GateSlot &x) {
    if (!x.seq) {
        bw.zero(kDspine2GateSlotBits);
        return;
    }
    const auto &s = *x.seq;
    bw.put(s.seq_id, 32);
    bw.put(x.slot, 8);
    bw.put(x.count, 4);
    bw.put(uint32_t(x.previous), 1);
    bw.put(uint32_t(x.picks), 1);
    bw.put(x.slot_max_drafts, 4);
    bw.put(x.pos, 20);
    bw.put(x.anchor, 17);
    bw.put(gate_u32_bits(s.sp.temperature), 32);
    bw.put(gate_u32_bits(s.sp.top_p), 32);
    bw.put(s.sp.top_k, 32);
    bw.put(s.sp.seed, 64);
    bw.put(s.sp.max_tokens, 32);
    bw.put(s.sp.eos_token_id, 32);
    bw.put(s.sp.flags, 32);
    bw.put(s.pending_draft_count, 10);
    bw.put(s.processed, 21);
    bw.put(s.emitted, 21);
    bw.put(uint32_t(s.suffix_hit) | (uint32_t(s.backed_off()) << 1) |
               (uint32_t(s.finished) << 2) | (uint32_t(s.active) << 3) |
               (uint32_t(s.dfly_prev_valid) << 4),
           5);
    bw.put(s.dfly_prev_pos, 21);
}

inline void dspine2_gate_compact(uint32_t *w, const Engine &e, const Dspine2GroupGate &gate,
                                 uint32_t kind, hm_engine_status_t status,
                                 const Dspine2GateSlot *slots, uint32_t bs, uint32_t rows,
                                 bool greedy, uint32_t active, const Dspine2DraftBudget *budget,
                                 bool custom_runner) {
    std::memset(w, 0, kDspine2GateBytes);
    GateBitWriter bw{w};
    bw.put(uint32_t(status), 32);
    bw.put(0u, 1);
    bw.put(gate.ordinal, 16);
    bw.put(gate.step, 64);
    bw.put(gate.phase, 1);
    bw.put(uint32_t(custom_runner), 1);
    bw.put(HM_RDMA_WORLD_SIZE, 8);
    bw.put(kind, 2);
    if (kind != kDspine2GateKindGroup || status != HM_ENGINE_OK || !bs) {
        if (bw.fits == false) w[1] |= 1u;
        return;
    }
    uint32_t max_count = 0;
    for (uint32_t i = 0; i < bs && i < kDspine2Slots; ++i)
        max_count = std::max(max_count, slots[i].count);
    if (bs > kDspine2Slots) bw.fits = false;
    bw.put(bs, 5);
    bw.put(rows, 16);
    bw.put(uint32_t(greedy), 1);
    bw.put(max_count, 4);
    bw.put(active, 9);
    bw.put(budget ? budget->global_room : 0u, 10);
    bw.put(budget ? budget->hybrid_used : 0u, 10);
    bw.put(budget ? budget->hybrid_reserved : 0u, 10);
    bw.put(uint32_t(budget && budget->has_slot_limits), 1);
    bw.put(e.suffix_limit, 10);
    bw.put(e.suffix_min, 4);
    bw.put(gate_u32_bits(e.dspine2_min_cum_prob), 32);
    bw.put(uint32_t(e.adaptive), 1);
    bw.put(uint32_t(e.rdma_zero_copy), 1);
    bw.put(uint32_t(e.pipe != nullptr), 1);
    bw.put(uint32_t(e.tier1_fusions), 1);
    bw.put(uint32_t(e.fabric.connected), 1);
    bw.put(uint32_t(bool(e.w.dspine2)), 1);
    bw.put(e.dspine2_k, 4);
    bw.put(e.spec_multi_k, 4);
    bw.put(e.spec_max_active, 9);
    bw.put(uint32_t(e.w.head_rows <= 65536u), 1);
    bw.put(uint32_t(e.w.head_off <= uint32_t(kVocab)), 1);
    bw.put(uint32_t(e.w.head_off <= uint32_t(kVocab) &&
                    e.w.head_rows <= uint32_t(kVocab) - e.w.head_off),
           1);
    for (uint32_t i = 0; i < kDspine2Slots; ++i) {
        if (i < bs)
            dspine2_gate_slot_compact(bw, slots[i]);
        else
            bw.zero(kDspine2GateSlotBits);
    }
    if (bw.fits == false) w[1] |= 1u;
}

/* Full-domain exact layout used only when any live compact field overflows. */
inline void dspine2_gate_wide(uint32_t *w, const Engine &e, const Dspine2GroupGate &gate,
                              uint32_t kind, hm_engine_status_t status,
                              const Dspine2GateSlot *slots, uint32_t bs, uint32_t rows,
                              bool greedy, uint32_t active, const Dspine2DraftBudget *budget,
                              bool custom_runner) {
    std::memset(w, 0, kDspine2WideBytes);
    GateBitWriter bw{w};
    bw.put(uint32_t(status), 32);
    bw.put(gate.ordinal, 32);
    bw.put(gate.step, 64);
    bw.put(gate.phase, 32);
    bw.put(uint32_t(custom_runner), 1);
    bw.put(HM_RDMA_WORLD_SIZE, 8);
    bw.put(kind, 32);
    if (kind != kDspine2GateKindGroup || status != HM_ENGINE_OK || !bs) return;
    uint32_t max_count = 0;
    for (uint32_t i = 0; i < bs && i < kDspine2Slots; ++i)
        max_count = std::max(max_count, slots[i].count);
    bw.put(bs, 32);
    bw.put(rows, 32);
    bw.put(uint32_t(greedy), 1);
    bw.put(max_count, 32);
    bw.put(active, 32);
    bw.put(budget ? budget->global_room : 0u, 32);
    bw.put(budget ? budget->hybrid_used : 0u, 32);
    bw.put(budget ? budget->hybrid_reserved : 0u, 32);
    bw.put(uint32_t(budget && budget->has_slot_limits), 1);
    bw.put(e.suffix_limit, 32);
    bw.put(e.suffix_min, 32);
    bw.put(gate_u32_bits(e.dspine2_min_cum_prob), 32);
    bw.put(uint32_t(e.adaptive), 1);
    bw.put(uint32_t(e.rdma_zero_copy), 1);
    bw.put(uint32_t(e.pipe != nullptr), 1);
    bw.put(uint32_t(e.tier1_fusions), 1);
    bw.put(uint32_t(e.fabric.connected), 1);
    bw.put(uint32_t(bool(e.w.dspine2)), 1);
    bw.put(e.dspine2_k, 32);
    bw.put(e.spec_multi_k, 32);
    bw.put(e.spec_max_active, 32);
    bw.put(uint32_t(e.w.head_rows <= 65536u), 1);
    bw.put(uint32_t(e.w.head_off <= uint32_t(kVocab)), 1);
    bw.put(uint32_t(e.w.head_off <= uint32_t(kVocab) &&
                    e.w.head_rows <= uint32_t(kVocab) - e.w.head_off),
           1);
    for (uint32_t i = 0; i < kDspine2Slots; ++i) {
        if (i >= bs || !slots[i].seq) {
            bw.zero(kDspine2WideSlotBits);
            continue;
        }
        const auto &x = slots[i];
        const auto &s = *x.seq;
        bw.put(s.seq_id, 32);
        bw.put(x.slot, 32);
        bw.put(x.count, 32);
        bw.put(uint32_t(x.previous), 1);
        bw.put(uint32_t(x.picks), 1);
        bw.put(x.slot_max_drafts, 32);
        bw.put(x.pos, 32);
        bw.put(x.anchor, 32);
        bw.put(gate_u32_bits(s.sp.temperature), 32);
        bw.put(gate_u32_bits(s.sp.top_p), 32);
        bw.put(s.sp.top_k, 32);
        bw.put(s.sp.seed, 64);
        bw.put(s.sp.max_tokens, 32);
        bw.put(s.sp.eos_token_id, 32);
        bw.put(s.sp.flags, 32);
        bw.put(s.pending_draft_count, 32);
        bw.put(s.processed, 32);
        bw.put(s.emitted, 32);
        bw.put(uint32_t(s.suffix_hit) | (uint32_t(s.backed_off()) << 1) |
                   (uint32_t(s.finished) << 2) | (uint32_t(s.active) << 3) |
                   (uint32_t(s.dfly_prev_valid) << 4),
               5);
        bw.put(s.dfly_prev_pos, 32);
    }
}

/* Compatibility encoder for callers that only need the compact record. */
inline void dspine2_gate_record(uint32_t *w, const Engine &e, const Dspine2GroupGate &gate,
                                uint32_t kind, hm_engine_status_t status,
                                const Dspine2GateSlot *slots, uint32_t bs, uint32_t rows,
                                bool greedy, uint32_t active, const Dspine2DraftBudget *budget,
                                bool custom_runner) {
    dspine2_gate_compact(w, e, gate, kind, status, slots, bs, rows, greedy, active, budget,
                         custom_runner);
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

/* Publish one compact record on one allgather; wide overflow adds one exact
 * full-domain allgather. All ranks take the same decision. */
inline hm_engine_status_t dspine2_group_publish(Engine &e, Dspine2GroupGate &gate,
                                                const Dspine2GateSlot *slots, uint32_t bs,
                                                uint32_t rows, bool greedy, uint32_t active,
                                                const Dspine2DraftBudget *budget,
                                                bool custom_runner, uint32_t kind,
                                                hm_engine_status_t local_st) {
    if (gate.sealed) return gate.sealed_status;
    if (!dspine2_group_gate_active(e)) return local_st;
    if (kind == kDspine2GateKindGroup && local_st == HM_ENGINE_OK) {
        if (!bs || bs > kDspine2Slots) local_st = HM_ENGINE_E_PROTOCOL;
        for (uint32_t i = 0; i < bs && i < kDspine2Slots && local_st == HM_ENGINE_OK; ++i)
            if (!slots[i].seq) local_st = HM_ENGINE_E_PROTOCOL;
    }
    uint32_t local[kDspine2GateWords];
    dspine2_gate_compact(local, e, gate, kind, local_st, slots, bs, rows, greedy, active, budget,
                         custom_runner);
    uint8_t all[HM_RDMA_WORLD_SIZE * kDspine2GateBytes];
    auto st = allgather_equal_bytes(e, local, kDspine2GateBytes, all);
    if (st != HM_ENGINE_OK) {
        dspine2_group_seal(gate, st);
        return st;
    }
    gate.rounds += 1;
    gate.framed_bytes += uint32_t(kDspine2GateBytes);
    uint32_t codes[HM_RDMA_WORLD_SIZE] = {local[0], 0u, 0u};
    bool same = true;
    bool wide = (local[1] & 1u) != 0u;
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        const uint8_t *peer = all + size_t(r) * kDspine2GateBytes;
        const uint32_t *pw = reinterpret_cast<const uint32_t *>(peer);
        codes[r] = pw[0];
        wide |= (pw[1] & 1u) != 0u;
        if (r != unsigned(e.cfg.rank) &&
            std::memcmp(peer, local, kDspine2GateBytes) != 0)
            same = false;
    }
    std::sort(codes, codes + HM_RDMA_WORLD_SIZE);
    for (uint32_t c : codes) {
        if (c == uint32_t(HM_ENGINE_OK)) continue;
        dspine2_group_seal(gate, hm_engine_status_t(c));
        return gate.sealed_status;
    }
    if (!same) {
        dspine2_group_seal(gate, HM_ENGINE_E_PROTOCOL);
        return gate.sealed_status;
    }
    if (wide) {
        uint32_t wlocal[kDspine2WideWords];
        dspine2_gate_wide(wlocal, e, gate, kind, local_st, slots, bs, rows, greedy, active,
                          budget, custom_runner);
        uint8_t wall[HM_RDMA_WORLD_SIZE * kDspine2WideBytes];
        st = allgather_equal_bytes(e, wlocal, kDspine2WideBytes, wall);
        if (st != HM_ENGINE_OK) {
            dspine2_group_seal(gate, st);
            return st;
        }
        gate.rounds += 1;
        gate.framed_bytes += uint32_t(kDspine2WideBytes);
        uint32_t wcodes[HM_RDMA_WORLD_SIZE] = {wlocal[0], 0u, 0u};
        bool wsame = true;
        for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
            const uint8_t *wpeer = wall + size_t(r) * kDspine2WideBytes;
            const uint32_t *pw = reinterpret_cast<const uint32_t *>(wpeer);
            wcodes[r] = pw[0];
            if (r != unsigned(e.cfg.rank) &&
                std::memcmp(wpeer, wlocal, kDspine2WideBytes) != 0)
                wsame = false;
        }
        std::sort(wcodes, wcodes + HM_RDMA_WORLD_SIZE);
        for (uint32_t c : wcodes) {
            if (c == uint32_t(HM_ENGINE_OK)) continue;
            dspine2_group_seal(gate, hm_engine_status_t(c));
            return gate.sealed_status;
        }
        if (!wsame) {
            dspine2_group_seal(gate, HM_ENGINE_E_PROTOCOL);
            return gate.sealed_status;
        }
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
