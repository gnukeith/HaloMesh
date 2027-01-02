#ifndef HM_SYNTHETIC_RANK_EVIDENCE_ADAPTER_HPP
#define HM_SYNTHETIC_RANK_EVIDENCE_ADAPTER_HPP

// D272 synthetic-only rank-completeness adapter.
// Does not change any wire format, protocol, service, or production source.
// Requires affirmative per-exchange transport evidence before retaining
// PickTrace::ranks_present; clears the trace and fails closed otherwise.

#include <cstdint>

#include "decision_capture.hpp"
#include "halomesh_engine.h"
#include "halomesh_transport.h"

namespace hmrt::dec_cap::synthetic {

struct ExchangeEvidence {
    uint64_t seq = 0;
    uint32_t expected_bytes = 0;
    uint32_t written_bytes[HM_RDMA_LINKS] = {0, 0};
    uint8_t peer_rank[HM_RDMA_LINKS] = {0xff, 0xff};
    bool fresh = false; // completion observed for this exchange call
};

struct RankEvidenceLog {
    static constexpr uint32_t kMax = 64u;
    ExchangeEvidence ex[kMax]{};
    uint32_t count = 0;
    bool overflow = false;
    void clear() {
        count = 0;
        overflow = false;
    }
    void record(const ExchangeEvidence &e) {
        if (count < kMax) {
            ex[count++] = e;
        } else {
            overflow = true;
        }
    }
};

inline void clear_pick_trace(dec_cap::PickTrace *trace, uint32_t count) {
    if (!trace) return;
    for (uint32_t i = 0; i < count; ++i) {
        trace[i] = dec_cap::PickTrace{};
        for (uint32_t r = 0; r < dec_cap::kRanks; ++r) trace[i].tok[r] = UINT32_MAX;
        trace[i].winner = UINT32_MAX;
        trace[i].winner_rank = 0xFFu;
    }
}

// finalize_pick_batch: call after the real inline_pick_batch.
// inline_st is its return status; log holds the transport evidence observed
// for each exchange it performed. On any missing/ambiguous evidence or any
// inline error, all trace presence/winner fields are cleared (fail closed).
inline hm_engine_status_t finalize_pick_batch(
    hm_engine_status_t inline_st, const RankEvidenceLog &log,
    const int peer_link[3], uint32_t me, uint32_t count, uint32_t inline_picks,
    dec_cap::PickTrace *trace) {
    if (inline_st != HM_ENGINE_OK) {
        clear_pick_trace(trace, count);
        return inline_st;
    }
    if (!count) return HM_ENGINE_OK;
    if (!inline_picks || me >= HM_RDMA_WORLD_SIZE || !peer_link) {
        clear_pick_trace(trace, count);
        return HM_ENGINE_E_PROTOCOL;
    }
    const uint32_t exchanges = (count + inline_picks - 1u) / inline_picks;
    if (log.overflow || log.count != exchanges) {
        clear_pick_trace(trace, count);
        return HM_ENGINE_E_PROTOCOL;
    }
    const uint8_t full_mask = uint8_t((1u << HM_RDMA_WORLD_SIZE) - 1u);
    uint32_t off = 0;
    for (uint32_t k = 0; k < exchanges; ++k) {
        const ExchangeEvidence &e = log.ex[k];
        const uint32_t n = (count - off < inline_picks) ? (count - off) : inline_picks;
        const uint32_t need = n * kPickBytes;
        bool ok = e.fresh && e.expected_bytes == need && need != 0;
        if (ok && k != 0) ok = (e.seq == log.ex[k - 1].seq + 1u);
        uint8_t ex_mask = uint8_t(1u << me);
        if (ok) {
            for (uint32_t link = 0; link < HM_RDMA_LINKS; ++link) {
                if (e.written_bytes[link] != need) {
                    ok = false;
                    break;
                }
                int rank = -1;
                for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
                    if (peer_link[r] == int(link)) {
                        rank = int(r);
                        break;
                    }
                }
                if (rank < 0 || rank == int(me) || e.peer_rank[link] != uint8_t(rank)) {
                    ok = false;
                    break;
                }
                if (ex_mask & uint8_t(1u << rank)) {
                    ok = false;
                    break;
                }
                ex_mask |= uint8_t(1u << rank);
            }
        }
        if (ok && ex_mask != full_mask) ok = false;
        if (!ok) {
            clear_pick_trace(trace, count);
            return HM_ENGINE_E_PROTOCOL;
        }
        off += n;
    }
    if (trace) {
        for (uint32_t i = 0; i < count; ++i) {
            if (trace[i].ranks_present != full_mask) {
                clear_pick_trace(trace, count);
                return HM_ENGINE_E_PROTOCOL;
            }
            trace[i].ranks_present &= full_mask;
        }
    }
    return HM_ENGINE_OK;
}

} // namespace hmrt::dec_cap::synthetic

#endif
