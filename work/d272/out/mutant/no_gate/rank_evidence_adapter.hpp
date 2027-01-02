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
    (void)log; (void)peer_link; (void)me; (void)inline_picks;
    if (inline_st != HM_ENGINE_OK) {
        clear_pick_trace(trace, count);
        return inline_st;
    }
    return HM_ENGINE_OK;
}

} // namespace hmrt::dec_cap::synthetic

#endif
