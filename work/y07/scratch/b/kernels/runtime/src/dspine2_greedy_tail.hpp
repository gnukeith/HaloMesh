// dspine2_greedy_tail.hpp -- Y07: predecessor-rank observation and same-shape
// bundle planner for the DSpine2 greedy tail.
//
// Pure host C++ (no HIP, no RDMA, no allocation, no I/O, no synchronization).
// Every constant below is mirrored from reference-v8 and is asserted at the
// include site in dspine2.cpp, so this header cannot drift from the engine.
//
// Nothing here changes inference. The observation is compiled out by default
// (HM_DSPINE2_GREEDY_TAIL_OBS). The planner is a pure function that no engine
// path calls; wiring it in is a separate, later change.
//
// No token id ever leaves this header: the planner emits candidate *slot*
// indices into the frozen Pass-1 shortlist, and the observation emits ranks and
// counts only.
#ifndef HM_DSPINE2_GREEDY_TAIL_HPP
#define HM_DSPINE2_GREEDY_TAIL_HPP

#include <cmath>
#include <cstdint>
#include <cstring>

namespace hmrt {
namespace dspine2_tail {

// ---------------------------------------------------------------- constants
// runtime_internal.hpp:37,71,83,85,90,95,144 ; dense.hip:287,690 ;
// collectives.cpp:15,16 ; halomesh_transport.h:64,73
constexpr uint32_t kBlock = 8u;              // kDspine2Block
constexpr uint32_t kSlots = 16u;             // kDspine2Slots
constexpr uint32_t kPass1TopK = 1024u;       // kDspine2Pass1TopK
constexpr uint32_t kVocabSize = 129280u;     // kVocab
constexpr uint32_t kInvalidId = 0xffffffffu;
constexpr uint32_t kHiddenSize = 5120u;      // kHidden
constexpr uint32_t kTailInterGlobal = 5120u; // kDspine2TailInter
constexpr uint32_t kRowDotMaxM = 16u;        // BF16 row-dots below, WMMA at 17
constexpr uint32_t kInlineMax = 96u;         // HM_RDMA_INLINE_MAX_BYTES
constexpr uint32_t kModeBytes = 65536u;      // kPrefillModeBytes / bf16_mode
constexpr uint32_t kScoreStageFloats = 16384u;         // kDspine2MaxScores
constexpr uint32_t kTailRows = kSlots * (kBlock - 1u); // 112
constexpr uint32_t kMaxTail = kTailRows * kPass1TopK;  // kDspine2MaxTail
constexpr uint32_t kMaxP = 4u;   // widest bundle this planner emits
constexpr uint32_t kModes = 2u;  // 0 = greedy, 1 = sampled
constexpr uint32_t kDepths = kBlock;
constexpr uint32_t kRankBuckets = 8u;
constexpr uint32_t kWidths = 3u; // R = 1, 2, 4
constexpr uint32_t kWidthR[kWidths] = {1u, 2u, 4u};

// math.cpp:19 -- rank-local extent of a 32-aligned dimension over 3 ranks.
constexpr uint32_t split32_extent(int dim, int rank) {
    return uint32_t(((dim / 32) / 3 + ((dim / 32) % 3 > rank ? 1 : 0)) * 32);
}
constexpr uint32_t kLocalInter[3] = {split32_extent(5120, 0), split32_extent(5120, 1),
                                     split32_extent(5120, 2)};

// ---------------------------------------------------------------- exact rank
// Rank of tok inside a frozen Pass-1 shortlist row under the same order
// dspine2_select_token uses for greedy ties: value descending, then id ascending.
// available is false when the rank is not exactly computable (token absent,
// duplicated id, or a limit violated). Array position is never used: the merged
// row is unordered (dspine2_merge_topk, ordered=false).
struct Rank {
    uint32_t rank = 0;
    bool available = false;
};

// Number of valid entries of a frozen row carrying this id.
inline uint32_t id_occurrences(const uint32_t *ids, const float *vals, uint32_t k, uint32_t tok) {
    if (!ids || !vals || !k || k > kPass1TopK) return 0u;
    uint32_t n = 0;
    for (uint32_t i = 0; i < k; ++i)
        if (ids[i] == tok && ids[i] < kVocabSize && std::isfinite(vals[i])) ++n;
    return n;
}

inline Rank exact_rank(const uint32_t *ids, const float *vals, uint32_t k, uint32_t tok) {
    Rank out;
    if (!ids || !vals || !k || k > kPass1TopK || tok >= kVocabSize) return out;
    if (id_occurrences(ids, vals, k, tok) != 1u) return out;  // absent or ambiguous
    float v_tok = 0.f;
    for (uint32_t i = 0; i < k; ++i)
        if (ids[i] == tok) { v_tok = vals[i]; break; }
    uint32_t rank = 0;
    for (uint32_t i = 0; i < k; ++i) {
        if (ids[i] >= kVocabSize || !std::isfinite(vals[i])) continue;
        if (vals[i] > v_tok || (vals[i] == v_tok && ids[i] < tok)) ++rank;
    }
    out.rank = rank;
    out.available = true;
    return out;
}

// Slot index of the exact greedy winner of a frozen Pass-1 row, or -1.
inline int winner_slot(const uint32_t *ids, const float *vals, uint32_t k) {
    if (!ids || !vals || !k || k > kPass1TopK) return -1;
    int best = -1;
    float best_v = 0.f;
    for (uint32_t i = 0; i < k; ++i) {
        if (ids[i] >= kVocabSize || !std::isfinite(vals[i])) continue;
        if (best < 0 || vals[i] > best_v || (vals[i] == best_v && ids[i] < ids[best])) {
            best = int(i);
            best_v = vals[i];
        }
    }
    if (best < 0 || id_occurrences(ids, vals, k, ids[best]) != 1u) return -1;
    return best;
}

// Top-P slots of a frozen Pass-1 row in exact (val desc, id asc) order.
// Returns P, or 0 when the row cannot supply P exact slots (fewer than P valid
// entries, or a duplicated id anywhere in the row). out receives slot indices.
inline uint32_t top_slots(const uint32_t *ids, const float *vals, uint32_t k, uint32_t P,
                          uint32_t *out) {
    if (!ids || !vals || !out || !P || P > kMaxP || !k || k > kPass1TopK) return 0;
    uint32_t chosen[kMaxP];
    uint32_t n = 0;
    for (uint32_t i = 0; i < k; ++i) {
        if (ids[i] >= kVocabSize || !std::isfinite(vals[i])) continue;
        uint32_t pos = n;
        while (pos > 0 && (vals[chosen[pos - 1]] < vals[i] ||
                           (vals[chosen[pos - 1]] == vals[i] && ids[chosen[pos - 1]] > ids[i]))) {
            if (pos < P) chosen[pos] = chosen[pos - 1];
            --pos;
        }
        if (pos < P) {
            chosen[pos] = i;
            if (n < P) ++n;
        }
    }
    if (n != P) return 0;
    for (uint32_t j = 0; j < P; ++j)
        if (id_occurrences(ids, vals, k, ids[chosen[j]]) != 1u) return 0;
    for (uint32_t j = 0; j < P; ++j) out[j] = chosen[j];
    return P;
}

inline uint32_t rank_bucket(const Rank &r) {
    if (!r.available) return 7u;
    if (r.rank == 0u) return 0u;
    if (r.rank == 1u) return 1u;
    if (r.rank == 2u) return 2u;
    if (r.rank == 3u) return 3u;
    if (r.rank < 8u) return 4u;
    if (r.rank < 64u) return 5u;
    return 6u;
}

// ---------------------------------------------------------------- observation
// depth-by-batch histogram of the rank of the previously chosen token inside the
// frozen Pass-1 shortlist, recorded only where a real successor consumes it.
struct RankObs {
    uint32_t rank_hist[kModes][kSlots + 1u][kDepths][kRankBuckets];
    uint32_t active_successors[kModes][kSlots + 1u][kDepths];
    uint32_t stopped[kModes][kSlots + 1u][kDepths];
    uint32_t unavailable[kModes][kSlots + 1u][kDepths];
    uint32_t groups[kModes][kSlots + 1u][kDepths];
    uint32_t groups_all_hit[kModes][kSlots + 1u][kDepths][kWidths];
    uint32_t warmup_excluded[kModes];  // depth-0 selections: rank is 0 by construction
    uint32_t calls;
};

inline void obs_reset(RankObs &o) { std::memset(&o, 0, sizeof(o)); }

// One observation per tail step, called after the step agreement exchange.
// j is the depth of the token just chosen; its Pass-1 row is (b, j).
// A successor exists for b iff b is still active and j+1 < target_k[b].
// Depth 0 is deliberately excluded: the slot-0 token is the Pass-1 argmax, so its
// Pass-1 rank is 0 by construction and would inflate every all-hit count.
inline void observe_step(RankObs &o, bool greedy, uint32_t bs, uint32_t j,
                         const uint32_t *merged_ids, const float *merged_vals, uint32_t k_cand,
                         const uint32_t *chosen, uint32_t active_mask, const uint8_t *target_k) {
    if (bs < 1u || bs > kSlots || j >= kDepths) return;
    if (!merged_ids || !merged_vals || !chosen || !target_k) return;
    if (!k_cand || k_cand > kPass1TopK) return;
    const uint32_t m = greedy ? 0u : 1u;
    ++o.calls;
    if (j == 0u) {
        ++o.warmup_excluded[m];
        return;
    }
    uint32_t active = 0, hit[kWidths] = {0u, 0u, 0u};
    for (uint32_t b = 0; b < bs; ++b) {
        const bool successor = ((active_mask >> b) & 1u) && (j + 1u < target_k[b]);
        if (!successor) {
            ++o.stopped[m][bs][j];
            continue;
        }
        ++o.active_successors[m][bs][j];
        ++active;
        const size_t off = (size_t(b) * kBlock + j) * k_cand;
        const Rank r = exact_rank(merged_ids + off, merged_vals + off, k_cand, chosen[b]);
        ++o.rank_hist[m][bs][j][rank_bucket(r)];
        if (!r.available) {
            ++o.unavailable[m][bs][j];
            continue;
        }
        for (uint32_t w = 0; w < kWidths; ++w)
            if (r.rank < kWidthR[w]) ++hit[w];
    }
    if (!active) return;
    ++o.groups[m][bs][j];
    for (uint32_t w = 0; w < kWidths; ++w)
        if (hit[w] == active) ++o.groups_all_hit[m][bs][j][w];
}

// ---------------------------------------------------------------- planner
enum PlanReason : uint32_t {
    kPlanOk = 0u,
    kPlanAbstainP = 1u,      // P outside 1..kMaxP
    kPlanBadArgs = 2u,       // null pointer, or bs / target_k / k_cand out of range
    kPlanBadShape = 3u,      // a row cannot supply P exact slots
    kPlanOverCapacity = 4u,  // rows exceed kTailRows or rows*k_cand exceeds kMaxTail
};

struct BundleRow {
    uint32_t b;
    uint32_t depth;  // depth of the row this bundle entry computes
    uint32_t slot;   // slot index into the frozen Pass-1 row of depth-1
    uint32_t exact;  // 1 = predecessor is the exact slot-0 winner, 0 = speculative
};

struct BundlePlan {
    uint32_t P = 0;
    uint32_t rows = 0;
    uint32_t exact_rows = 0;
    uint32_t spec_rows = 0;
    uint32_t max_depth = 0;
    uint32_t gemm_chunks = 0;        // ceil(rows / kRowDotMaxM), exactness bound
    uint32_t score_collectives = 0;  // ceil(rows*k_cand / kScoreStageFloats)
    uint32_t agree_exchanges = 0;    // ceil(payload / kInlineMax)
    uint32_t reason = kPlanAbstainP;
    BundleRow row[kTailRows];
};

// Build the bundle from the frozen Pass-1 shortlist alone, before any tail step
// runs. Depth 1 gets the exact slot-0 winner; depth >= 2 gets the top-P slots of
// row (b, depth-1). Every entry has the same per-row shape (local_inter act,
// kHidden h_corr, k_cand scores), so the whole bundle is one shape class.
inline uint32_t build_plan(BundlePlan &p, const uint32_t *merged_ids, const float *merged_vals,
                           uint32_t k_cand, uint32_t bs, const uint8_t *target_k, uint32_t P) {
    p = BundlePlan{};
    p.P = P;
    p.reason = kPlanAbstainP;
    if (P < 1u || P > kMaxP) return p.reason;
    if (!merged_ids || !merged_vals || !target_k) {
        p.reason = kPlanBadArgs;
        return p.reason;
    }
    if (bs < 1u || bs > kSlots || !k_cand || k_cand > kPass1TopK) {
        p.reason = kPlanBadArgs;
        return p.reason;
    }
    for (uint32_t b = 0; b < bs; ++b)
        if (!target_k[b] || target_k[b] > kBlock) {
            p.reason = kPlanBadArgs;
            return p.reason;
        }
    for (uint32_t b = 0; b < bs; ++b) {
        if (target_k[b] < 2u) continue;
        const size_t b0 = size_t(b) * kBlock * k_cand;
        const int s0 = winner_slot(merged_ids + b0, merged_vals + b0, k_cand);
        if (s0 < 0) {
            p.reason = kPlanBadShape;
            return p.reason;
        }
        p.row[p.rows] = {b, 1u, uint32_t(s0), 1u};
        ++p.rows;
        ++p.exact_rows;
        if (p.max_depth < 1u) p.max_depth = 1u;
        for (uint32_t j = 2u; j < target_k[b]; ++j) {
            const size_t off = (size_t(b) * kBlock + (j - 1u)) * k_cand;
            uint32_t slots[kMaxP];
            if (top_slots(merged_ids + off, merged_vals + off, k_cand, P, slots) != P) {
                p.reason = kPlanBadShape;
                return p.reason;
            }
            for (uint32_t s = 0; s < P; ++s) {
                p.row[p.rows] = {b, j, slots[s], 0u};
                ++p.rows;
                ++p.spec_rows;
            }
            if (p.max_depth < j) p.max_depth = j;
            if (p.rows > kTailRows || size_t(p.rows) * k_cand > kMaxTail) {
                p.reason = kPlanOverCapacity;
                return p.reason;
            }
        }
    }
    if (!p.rows) {
        p.reason = kPlanBadArgs;
        return p.reason;
    }
    p.gemm_chunks = (p.rows + kRowDotMaxM - 1u) / kRowDotMaxM;
    p.score_collectives = (p.rows * k_cand + kScoreStageFloats - 1u) / kScoreStageFloats;
    const uint32_t payload = 4u + 4u * bs * p.max_depth;  // mask + one token per row
    p.agree_exchanges = (payload + kInlineMax - 1u) / kInlineMax;
    p.reason = kPlanOk;
    return p.reason;
}

// Adoption: compare the actual predecessor of every speculative row against the
// bundle. Emits hit/miss counts and the repair set only -- never a token id.
struct Adoption {
    uint32_t hits = 0;
    uint32_t misses = 0;
    uint32_t unused = 0;  // bundle rows whose sequence no longer runs this depth
    uint32_t repair[kTailRows];
    uint32_t repair_count = 0;
    uint32_t matched_slot[kTailRows];
};

// needed_mask marks the sequences that actually run `depth`. Rows for a sequence
// that stopped early are over-provisioned by the frozen plan and are counted as
// unused, never as a miss: the plan cannot know a cum-prob stop in advance.
inline void adopt(Adoption &a, const BundlePlan &p, const uint32_t *merged_ids, uint32_t k_cand,
                  uint32_t depth, const uint32_t *prev_chosen, uint32_t needed_mask) {
    a = Adoption{};
    if (p.reason != kPlanOk || !merged_ids || !prev_chosen) return;
    if (depth < 2u || depth >= kBlock || !k_cand || k_cand > kPass1TopK) return;
    for (uint32_t i = 0; i < p.rows; ++i) {
        const BundleRow &r = p.row[i];
        if (r.depth != depth || r.exact) continue;
        if (!((needed_mask >> r.b) & 1u)) {
            ++a.unused;
            continue;
        }
        const size_t off = (size_t(r.b) * kBlock + (depth - 1u)) * k_cand;
        if (merged_ids[off + r.slot] == prev_chosen[r.b]) {
            a.matched_slot[a.hits] = r.slot;
            ++a.hits;
        } else {
            a.repair[a.repair_count++] = i;
            ++a.misses;
        }
    }
}

// ---------------------------------------------------------------- cost counts
// Counts only. No timing, no throughput, no synthetic speed.
struct Counts {
    uint32_t phases = 0;         // collective network phases
    uint32_t collectives = 0;
    uint32_t gemm_launches = 0;
    uint32_t score_launches = 0;
    uint32_t act_launches = 0;
    uint64_t down_payload = 0;   // bytes into the FP32->BF16 AllReduce
    uint64_t score_payload = 0;  // bytes into the FP32 score AllReduce
    uint64_t inline_bytes = 0;
    uint64_t gu_e_bytes = 0;     // tail_gu_e_cache bytes gathered
    uint64_t head_bytes = 0;     // owned head-weight bytes read
    uint64_t down_flops = 0;
    uint64_t score_flops = 0;
};

inline uint32_t ar_phases(uint64_t bytes) { return bytes >= kModeBytes ? 2u : 1u; }

// The current serial greedy tail: slot-0 agree + d*(down AR + score AR + agree)
// + the hybrid suffix exchange (counted only when suffix extension is enabled).
inline Counts count_baseline(uint32_t bs, uint32_t d, uint32_t rank) {
    Counts c;
    const uint64_t down = uint64_t(bs) * kHiddenSize * 4u;
    const uint64_t score = uint64_t(bs) * kPass1TopK * 4u;
    const uint32_t li = kLocalInter[rank];
    const uint32_t owned = (kPass1TopK + 2u) / 3u;
    c.phases = 2u;
    c.collectives = 2u;
    c.inline_bytes = 2ull * (4u + 4u * bs);
    for (uint32_t j = 0; j < d; ++j) {
        c.phases += ar_phases(down) + ar_phases(score) + 1u;
        c.collectives += 3u;
        c.gemm_launches += 1u;
        c.score_launches += 1u;
        c.act_launches += 1u;
        c.down_payload += down;
        c.score_payload += score;
        c.inline_bytes += 4u + 4u * bs + 4u;
        c.gu_e_bytes += uint64_t(bs) * 2u * li * 2u;
        c.head_bytes += uint64_t(bs) * owned * kHiddenSize * 2u;
        c.down_flops += uint64_t(bs) * kHiddenSize * li * 2u;
        c.score_flops += uint64_t(bs) * owned * kHiddenSize * 2u;
    }
    return c;
}

// The bundle, plus repair_rows exact single-row recomputations. Each repair is
// one dependent path, so repairs are sequential by construction.
// score_stage is the pinned host staging capacity in floats. The engine ships
// kDspine2MaxScores = 16384, which caps one score collective at 16 rows; a larger
// staging buffer is the only way to batch more, so it is a parameter here.
inline Counts count_plan(const BundlePlan &p, uint32_t bs, uint32_t rank, uint32_t repair_rows,
                         uint32_t score_stage = kScoreStageFloats) {
    Counts c;
    if (p.reason != kPlanOk) return c;
    if (!score_stage) score_stage = kScoreStageFloats;
    const uint32_t li = kLocalInter[rank];
    const uint32_t owned = (kPass1TopK + 2u) / 3u;
    const uint64_t down = uint64_t(p.rows) * kHiddenSize * 4u;
    const uint32_t score_chunks =
        (p.rows * kPass1TopK + score_stage - 1u) / score_stage;
    c.phases = 2u + ar_phases(down) + p.agree_exchanges;
    c.collectives = 2u + 1u + score_chunks + p.agree_exchanges;
    c.gemm_launches = p.gemm_chunks;
    c.score_launches = score_chunks;
    c.act_launches = 1u;
    c.down_payload = down;
    c.inline_bytes = 2ull * (4u + 4u * bs) + uint64_t(p.agree_exchanges) * kInlineMax;
    c.gu_e_bytes = uint64_t(p.rows) * 2u * li * 2u;
    c.head_bytes = uint64_t(p.rows) * owned * kHiddenSize * 2u;
    c.down_flops = uint64_t(p.rows) * kHiddenSize * li * 2u;
    c.score_flops = uint64_t(p.rows) * owned * kHiddenSize * 2u;
    uint32_t left = p.rows * kPass1TopK;
    for (uint32_t i = 0; i < score_chunks; ++i) {
        const uint32_t n = left > score_stage ? score_stage : left;
        left -= n;
        const uint64_t bytes = uint64_t(n) * 4u;
        c.phases += ar_phases(bytes);
        c.score_payload += bytes;
    }
    const uint64_t rdown = uint64_t(kHiddenSize) * 4u;
    const uint64_t rscore = uint64_t(kPass1TopK) * 4u;
    for (uint32_t i = 0; i < repair_rows; ++i) {
        c.phases += ar_phases(rdown) + ar_phases(rscore);
        c.collectives += 2u;
        c.gemm_launches += 1u;
        c.score_launches += 1u;
        c.act_launches += 1u;
        c.down_payload += rdown;
        c.score_payload += rscore;
        c.gu_e_bytes += uint64_t(2u) * li * 2u;
        c.head_bytes += uint64_t(owned) * kHiddenSize * 2u;
        c.down_flops += uint64_t(kHiddenSize) * li * 2u;
        c.score_flops += uint64_t(owned) * kHiddenSize * 2u;
    }
    return c;
}

// Engine-side accessors, defined in dspine2.cpp and only declared when the
// observation is compiled in. They exist so a measurement harness can read the
// accumulator; no engine path calls them.
#ifdef HM_DSPINE2_GREEDY_TAIL_OBS
const RankObs &greedy_tail_obs();
void greedy_tail_obs_reset();
#endif

}  // namespace dspine2_tail
}  // namespace hmrt

#endif  // HM_DSPINE2_GREEDY_TAIL_HPP
