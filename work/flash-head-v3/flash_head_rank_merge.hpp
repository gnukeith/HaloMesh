#pragma once

#include "flash_head_bf16_spec.hpp"
#include <array>
#include <type_traits>

namespace flash_head {

struct WirePick {
    float score;
    uint32_t local_id;
};
static_assert(std::is_trivially_copyable_v<WirePick> && sizeof(WirePick) == 8 &&
              offsetof(WirePick, local_id) == 4);

// Only the pick is on the data wire. The sender rank and per-row status are
// required metadata. A sentinel alone cannot distinguish masking from failure.
struct RankArrival {
    uint32_t rank = kTpRanks;
    WirePick pick{bits_to_f32(0xff800000u), kPickError};
    uint32_t status = kErrLaunchContract;
};

struct MergedPick {
    uint32_t status;
    uint32_t token = kPickError;
    float score = bits_to_f32(0xff800000u);
};

// The local finalizer emits global token IDs. Strip the shard offset once,
// keeping the sentinel and resolving the batch summary against this row.
inline RankArrival make_rank_arrival(uint32_t rank, uint32_t token, float score,
                                     uint32_t global_error, uint32_t row_error) {
    uint32_t status = (global_error & kErrGlobalMask) | row_error;
    if (rank >= kTpRanks || (global_error & ~(kErrGlobalMask | kErrRowFaultPresent)))
        return {rank, {score, kPickError}, status | kErrLaunchContract};
    const uint32_t base = kTp3ShardOffs[rank];
    if (token == kPickError) return {rank, {score, kPickError}, status};
    if (token < base || token - base >= kTp3ShardRows[rank])
        return {rank, {score, kPickError}, status | kErrLaunchContract};
    return {rank, {score, token - base}, status};
}

inline MergedPick merge_rank_picks(const std::array<RankArrival, kTpRanks> &arrivals) {
    constexpr uint32_t fatal = kErrGlobalMask | kErrNonFiniteInput |
                               kErrNonFiniteCorrection | kErrNonFiniteLogit;
    uint32_t seen = 0, errors = kErrNone;
    uint64_t best = kEmptyGreedyKey;
    for (const auto &[rank, pick, status] : arrivals) {
        errors |= status & fatal;
        if ((status & ~(fatal | kErrAllMasked)) || rank >= kTpRanks) {
            errors |= kErrLaunchContract;
            continue;
        }
        const uint32_t bit = 1u << rank;
        if (seen & bit) errors |= kErrLaunchContract;
        seen |= bit;
        if (status & fatal) continue;
        if (status == kErrAllMasked) {
            if (pick.local_id != kPickError || !is_neg_inf_f32(pick.score))
                errors |= kErrLaunchContract;
            continue;
        }
        if (pick.local_id >= kTp3ShardRows[rank] || !is_finite_f32(pick.score)) {
            errors |= kErrLaunchContract;
            continue;
        }
        const auto key = encode_greedy_key(pick.score, kTp3ShardOffs[rank] + pick.local_id);
        if (key > best) best = key;
    }
    if (errors) return {errors};
    MergedPick winner{kErrNone};
    if (!decode_greedy_key(best, 0, winner.token, winner.score)) winner.status = kErrAllMasked;
    return winner;
}

} // namespace flash_head
