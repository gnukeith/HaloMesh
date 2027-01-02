#pragma once
/* A81 reject-lane shadow. Host-only, header-only, no HIP, no engine types.
 *
 * Every constant and rule below is transcribed from v8 so the host check
 * exercises the production arithmetic, not a re-derivation:
 *   kVocab          runtime_internal.hpp:37
 *   kMaxDraftBlock  runtime_internal.hpp:102
 *   kPickBytes      runtime_internal.hpp:1995
 *   kInlinePicks    runtime_internal.hpp:1996 = HM_RDMA_INLINE_MAX_BYTES/kPickBytes
 *                   (halomesh_transport.h:73 -> 96/6 = 16)
 *   greedy_commit_count  runtime_internal.hpp:1664-1670
 *   head exchange   forward.cpp:2287-2337 (HeadProjection::prepare)
 *   single-slot     forward.cpp:527-547   (greedy_verify_picks)
 *   multi-slot      forward.cpp:3086-3089 (greedy_commit_count on picks)
 *
 * The shadow never selects, alters or commits a token. It only reads values the
 * target already computed and exchanged, freezes a proposal causally before the
 * next step's rows exist, and accounts matched / missed / unverifiable against
 * rows the target actually evaluated.
 */
#include <cstdint>
#include <cstddef>
#include <algorithm>

/* Mutation switch, test only. Production never defines it. host_check.cpp builds
 * mutated copies to prove each negative control actually discriminates.
 *   bit0 skip the generation key in score()   (stale / recycled lane)
 *   bit1 offer rows whose argmax was never exchanged   (occluded outputs)
 *   bit2 skip head-row identity in gather()   (row recycling in a reused buffer)
 */
#ifndef HM_A81_MUTANT
#define HM_A81_MUTANT 0
#endif

namespace hm_a81 {
constexpr uint32_t kVocab = 129280u;
constexpr uint32_t kMaxDraftBlock = 8u;
constexpr uint32_t kPickBytes = 6u;
constexpr uint32_t kInlinePicks = 96u / kPickBytes; /* 16 */

/* Verbatim v8 runtime_internal.hpp:1664-1670. */
inline uint32_t greedy_commit_count(const uint32_t *target, const uint32_t *drafts,
                                    uint32_t rows, uint32_t remaining, uint32_t eos) {
    const auto limit = std::min(rows, remaining);
    for (uint32_t r = 0; r < limit; ++r)
        if ((eos && target[r] == eos) || (r + 1 < rows && target[r] != drafts[r])) return r + 1;
    return limit;
}

/* Which verify rows already carry a global (all-rank) target argmax.
 *
 * multi  : HeadProjection::prepare(picks, exchange=true) runs inline_pick_batch over
 *          every head row (forward.cpp:2327-2333) before any acceptance is known, so
 *          all rows of the slot are exchanged.
 * single : prepare(picks, exchange=false) only reads back the local argmax;
 *          greedy_verify_picks exchanges kInlinePicks rows at a time and returns at the
 *          first stop, so only chunks up to and including the stop chunk are exchanged.
 *
 * rows     : V, verify rows of this slot
 * limit    : min(V, remaining), the greedy_verify_picks loop bound
 * accepted : committed token count
 */
inline uint32_t exchanged_rows(bool multi, uint32_t rows, uint32_t limit, uint32_t accepted) {
    if (multi) return rows;
    if (accepted >= limit) return limit;
    const uint32_t stop_row = accepted - 1u;
    return std::min(limit, (stop_row / kInlinePicks + 1u) * kInlinePicks);
}

/* Discarded rows at a correction. Row r has input drafts[r-1] (r>=1) or the anchor
 * (r==0) and prediction target[r]; committed = target[0..accepted). Rows
 * accepted..rows-1 were evaluated on the rejected branch and are discarded.
 * Their inputs are drafts[accepted-1..rows-2], their predictions target[accepted..rows-1].
 */
struct Lane {
    uint32_t count = 0;                          /* recorded edges, <= kMaxDraftBlock */
    uint32_t total = 0;                          /* edges the step actually discarded */
    bool truncated = false;                      /* total > count */
    uint32_t key[kMaxDraftBlock]{};              /* discarded input token */
    uint32_t pick[kMaxDraftBlock]{};             /* exchanged target argmax at that row */
    uint8_t avail[kMaxDraftBlock]{};             /* 1 = global argmax already exchanged */
};

enum class GatherStatus : uint8_t {
    Ok = 0,
    UnsupportedMode,   /* not greedy, or no speculative verify */
    BadGeometry,       /* head rows not contiguous with the slot's plan rows */
    NoDiscard,         /* accepted == rows: nothing was rejected */
    BadToken,          /* out-of-range token in the lane */
};

/* Reads only values the target already produced. Never writes drafts or picks.
 * head_base / head_source let the caller prove the picks really belong to this
 * slot's rows, which is the guard against row recycling in a reused buffer.
 */
inline GatherStatus gather(bool greedy, bool spec_verify, bool multi,
                           const uint32_t *target, const uint32_t *drafts,
                           uint32_t rows, uint32_t remaining, uint32_t accepted,
                           const uint32_t *head_source, uint32_t head_size,
                           uint32_t head_base, uint32_t slot_row0, uint32_t eos,
                           Lane &out) {
    out = Lane{};
    if (!greedy || !spec_verify) return GatherStatus::UnsupportedMode;
    if (!target || !drafts || !rows || accepted < 1u || accepted > rows)
        return GatherStatus::BadGeometry;
    /* Row identity: head row h must be plan row slot_row0 + (h - head_base). */
    if (head_source && !(HM_A81_MUTANT & 4)) {
        if (head_base > head_size || rows > head_size - head_base) return GatherStatus::BadGeometry;
        for (uint32_t j = 0; j < rows; ++j)
            if (head_source[head_base + j] != slot_row0 + j) return GatherStatus::BadGeometry;
    }
    if (accepted >= rows) return GatherStatus::NoDiscard;
    const uint32_t limit = std::min(rows, remaining);
    const uint32_t have = exchanged_rows(multi, rows, limit, accepted);
    out.total = rows - accepted;
    for (uint32_t r = accepted; r < rows; ++r) {
        const uint32_t i = r - accepted;
        const uint32_t input = drafts[r - 1u];
        const uint32_t pred = target[r];
        if (input >= kVocab || pred >= kVocab) return GatherStatus::BadToken;
        if (i >= kMaxDraftBlock) { out.truncated = true; continue; }
        out.key[i] = input;
        out.pick[i] = pred;
        out.avail[i] = r < have ? 1u : 0u;
        out.count = i + 1u;
    }
    (void)eos;
    return GatherStatus::Ok;
}

enum class Policy : uint8_t { None = 0, Chain = 1, Aligned = 2 };

/* Frozen offer. Keyed so a stale or recycled lane can never be scored. */
struct Offer {
    bool live = false;
    bool wrong_context = false;   /* Aligned only: measured, never promotable */
    uint32_t seq_id = 0;
    int32_t slot = -1;
    uint64_t step_id = 0;         /* step that produced the lane */
    uint32_t processed = 0;       /* sequence position after the commit */
    uint32_t anchor = 0;          /* last committed token == next step row 0 */
    uint32_t width = 0;
    uint32_t tokens[kMaxDraftBlock]{};
};

inline void clear(Offer &o) { o = Offer{}; }

/* Chain: walk discarded input -> prediction edges starting at the anchor. This is the
 * only policy whose first token has any support, because an edge keyed by the anchor
 * is the target's own prediction after a suffix ending in the committed token.
 * Aligned: the target's continuation along the rejected branch. Kept only so the
 * wrong-context hit rate can be measured; it is never promotable.
 */
inline bool freeze(Policy policy, const Lane &lane, uint32_t seq_id, int32_t slot,
                   uint64_t step_id, uint32_t processed, uint32_t anchor, Offer &out) {
    clear(out);
    if (policy == Policy::None || !lane.count || anchor >= kVocab) return false;
    out.seq_id = seq_id;
    out.slot = slot;
    out.step_id = step_id;
    out.processed = processed;
    out.anchor = anchor;
    if (policy == Policy::Aligned) {
        out.wrong_context = true;
        for (uint32_t i = 0; i < lane.count && out.width < kMaxDraftBlock; ++i) {
if (!lane.avail[i] && !(HM_A81_MUTANT & 2)) break; /* never offer an unexchanged row */
            out.tokens[out.width++] = lane.pick[i];
        }
        out.live = out.width > 0;
        return out.live;
    }
    /* Chain: exact-key lookup, conflict abstains. */
    uint32_t used[kMaxDraftBlock]{};
    uint32_t x = anchor;
    while (out.width < kMaxDraftBlock) {
        int hit = -1;
        for (uint32_t i = 0; i < lane.count; ++i)
if (!used[i] && (lane.avail[i] || (HM_A81_MUTANT & 2)) && lane.key[i] == x) {
                hit = int(i);
                break;
            }        if (hit < 0) break;
        used[hit] = 1u;
        x = lane.pick[hit];
        if (x >= kVocab) break;
        out.tokens[out.width++] = x;
    }
    out.live = out.width > 0;
    return out.live;
}

struct Score {
    bool scored = false;
    bool exact = false;             /* would_commit is exact, not a lower bound */
    uint32_t verifiable_rows = 0;   /* rows 0..verifiable_rows-1 are exact for the shadow */
    uint32_t matched = 0;           /* exact rows where shadow[i] == target[i] */
    uint32_t missed = 0;            /* exact rows where the shadow was rejected */
    uint32_t unverifiable = 0;      /* rows the target never evaluated for this proposal */
    uint32_t would_commit = 0;      /* commits if the shadow were promoted */
    uint32_t baseline_commit = 0;   /* what the real proposal committed */
};

enum class ScoreStatus : uint8_t {
    Ok = 0,
    Stale,          /* generation, position or anchor moved */
    UnsupportedMode,
    BadGeometry,
};

/* Next step, same slot. target/drafts are the rows the target actually evaluated.
 * A row i is exact for the shadow only while shadow[j] == drafts[j] for every j < i,
 * because row i is conditioned on drafts[0..i-1]. The first divergence ends exactness.
 */
inline ScoreStatus score(const Offer &o, bool greedy, bool spec_verify,
                         uint32_t seq_id, int32_t slot, uint32_t processed, uint32_t anchor,
                         const uint32_t *target, const uint32_t *drafts,
                         uint32_t rows, uint32_t remaining, uint32_t eos, Score &out) {
    out = Score{};
    if (!o.live) return ScoreStatus::Stale;
    if (!greedy || !spec_verify) return ScoreStatus::UnsupportedMode;
    if (!(HM_A81_MUTANT & 1) &&
        (o.seq_id != seq_id || o.slot != slot || o.processed != processed || o.anchor != anchor))
        return ScoreStatus::Stale;
    if (!target || !drafts || !rows) return ScoreStatus::BadGeometry;
    out.scored = true;
    out.baseline_commit = greedy_commit_count(target, drafts, rows, remaining, eos);
    /* Row i is conditioned on drafts[0..i-1]; row 0 only on the anchor. The first
     * index where the shadow and the real proposal diverge ends exactness, so rows
     * 0..p are exactly the rows a shadow proposal would have seen. */
    const uint32_t cap = std::min(o.width, rows - 1u);
    uint32_t p = 0;
    while (p < cap && o.tokens[p] == drafts[p]) ++p;
    out.verifiable_rows = p + 1u;
    out.unverifiable = rows > out.verifiable_rows ? rows - out.verifiable_rows : 0u;
    /* Row c can be compared only if a shadow draft exists for it and a real row c+1
     * exists, because target[c] is compared against the input of row c+1. */
    const uint32_t cmp = std::min({out.verifiable_rows, o.width, rows - 1u});
    const uint32_t full = std::min(rows, remaining);
    if (!cmp) {
        out.exact = true;
        out.would_commit = full;
        return ScoreStatus::Ok;
    }
    const uint32_t lim = std::min(cmp, remaining);
    uint32_t c = 0;
    while (c < lim) {
        if ((eos && target[c] == eos) || target[c] != o.tokens[c]) break;
        ++c;
    }
    out.matched = c;
    out.missed = c < lim ? 1u : 0u;
    out.exact = c < lim || cmp >= full;
    out.would_commit = c < lim ? c + 1u : std::min(cmp + 1u, full);
    return ScoreStatus::Ok;
}

/* Lifetime counters. Additive only; never read by the token path. */
struct Counters {
    uint64_t steps = 0, unsupported = 0, bad_geometry = 0, no_discard = 0, bad_token = 0;
    uint64_t offers = 0, chain_offers = 0, aligned_offers = 0, stale_drops = 0;
    uint64_t lane_edges = 0, lane_available = 0, lane_truncated = 0;
    uint64_t scored = 0, matched = 0, missed = 0, unverifiable = 0;
    uint64_t would_commit = 0, baseline_commit = 0;
    void add(const Lane &l) { lane_edges += l.total; for (uint32_t i = 0; i < l.count; ++i) lane_available += l.avail[i]; if (l.truncated) ++lane_truncated; }
    void add(const Score &s) { if (!s.scored) return; ++scored; matched += s.matched; missed += s.missed; unverifiable += s.unverifiable; would_commit += s.would_commit; baseline_commit += s.baseline_commit; }
};

} /* namespace hm_a81 */
