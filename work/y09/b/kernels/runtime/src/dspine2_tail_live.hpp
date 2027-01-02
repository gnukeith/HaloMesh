// dspine2_tail_live.hpp -- Y09: exact live-row plan for the DSpine2 serial tail.
//
// Pure host C++ (no HIP, no RDMA, no allocation, no I/O, no synchronization).
// Every constant is mirrored from reference-v8 and static_asserted at the include
// site in dspine2.cpp, so this header cannot drift from the engine.
//
// The plan is a pure function of (bs, target_k). It never inspects a token, a
// score or a random draw; it only says which batch rows a tail step still needs.
// Ordering is ascending in b, so every loop order, tie-break and RNG draw
// sequence of the original loop is preserved exactly.
#ifndef HM_DSPINE2_TAIL_LIVE_HPP
#define HM_DSPINE2_TAIL_LIVE_HPP

#include <cstdint>

namespace hmrt {
namespace dspine2_tail {

// ---------------------------------------------------------------- constants
// runtime_internal.hpp:36,71,83,85,90 ; collectives.cpp:16 ; halomesh_transport.h
constexpr uint32_t kBlock = 8u;          // kDspine2Block
constexpr uint32_t kSlots = 16u;         // kDspine2Slots
constexpr uint32_t kPass1TopK = 1024u;   // kDspine2Pass1TopK
constexpr uint32_t kHidden = 5120u;      // kHidden
constexpr uint32_t kVocab = 129280u;     // kVocab
constexpr uint32_t kInlineMax = 96u;     // HM_RDMA_INLINE_MAX_BYTES
constexpr uint32_t kScoreStageFloats = 16384u;  // kDspine2MaxScores

// Compile-time A/B switch. false restores the original full-bs tail exactly:
// every plan becomes the identity over all bs rows and every dense index is b.
constexpr bool kLiveRows = true;

struct RowPlan {
    uint32_t row[kSlots];    // dense d -> batch row b
    uint32_t dense[kSlots];  // batch row b -> dense d, UINT32_MAX when not live
    uint32_t count;
    uint32_t mask;
};

inline uint32_t full_mask(uint32_t bs) {
    return bs >= 32u ? ~0u : ((1u << bs) - 1u);
}

// Rows whose planned depth still exceeds step j. target_k is the agreed
// Pass-1 prefix length (sampled) or the batch draft count (greedy).
inline uint32_t target_mask(uint32_t bs, uint32_t j, const uint8_t *target_k) {
    uint32_t m = 0;
    for (uint32_t b = 0; b < bs; ++b)
        if (j < target_k[b]) m |= (1u << b);
    return m;
}

inline RowPlan make_plan(uint32_t bs, uint32_t mask) {
    RowPlan p{};
    p.count = 0;
    p.mask = mask;
    for (uint32_t b = 0; b < kSlots; ++b) p.dense[b] = UINT32_MAX;
    for (uint32_t b = 0; b < bs && b < kSlots; ++b) {
        if (!(mask & (1u << b))) continue;
        p.dense[b] = p.count;
        p.row[p.count++] = b;
    }
    return p;
}

// FNV-1a over exactly the inputs that determine every plan: bs and target_k.
// Equal digests therefore prove equal membership on every peer for every step.
inline uint32_t plan_digest(uint32_t bs, const uint8_t *target_k) {
    uint32_t h = 2166136261u;
    auto mix = [&](uint32_t v) {
        for (int s = 0; s < 32; s += 8) {
            h ^= (v >> s) & 0xffu;
            h *= 16777619u;
        }
    };
    mix(bs);
    for (uint32_t b = 0; b < kSlots; ++b) mix(b < bs ? uint32_t(target_k[b]) : 0u);
    return h;
}

}  // namespace dspine2_tail
}  // namespace hmrt

#endif  // HM_DSPINE2_TAIL_LIVE_HPP
