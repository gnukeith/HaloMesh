// y07_callsite_check.cpp -- syntax/type check for the guarded hunks the patch adds
// to dspine2.cpp. It cannot include the real runtime_internal.hpp (HIP), so it
// reproduces only the declarations the hunks touch. This proves the added lines
// parse and type-check against those declarations; it is NOT a build of the engine.
#include <cmath>
#include <cstdint>
#include <cstring>

#define HM_RDMA_INLINE_MAX_BYTES 96u

namespace hmrt {
// Mirrors of the engine constants the guarded static_asserts bind to.
constexpr uint32_t kDspine2Block = 8u;
constexpr uint32_t kDspine2Slots = 16u;
constexpr uint32_t kDspine2Pass1TopK = 1024u;
constexpr int kVocab = 129280;
constexpr int kHidden = 5120;
constexpr uint32_t kDspine2TailInter = 5120u;
constexpr size_t kDspine2MaxScores = 16384u;
constexpr size_t kDspine2MaxTail = 114688u;

struct Engine {
    uint32_t *dspine2_merged_ids_pin = nullptr;
    float *dspine2_merged_vals_pin = nullptr;
};
struct StepAgree {
    uint32_t active_mask;
    uint32_t toks[kDspine2Slots];
};
}  // namespace hmrt

#define HM_DSPINE2_GREEDY_TAIL_OBS
#include "dspine2_greedy_tail.hpp"

namespace hmrt {

// ---- verbatim copy of the guarded block the patch inserts before
// ---- dspine2_select_token (indentation aside).
static_assert(dspine2_tail::kBlock == kDspine2Block);
static_assert(dspine2_tail::kSlots == kDspine2Slots);
static_assert(dspine2_tail::kPass1TopK == kDspine2Pass1TopK);
static_assert(dspine2_tail::kVocabSize == uint32_t(kVocab));
static_assert(dspine2_tail::kHiddenSize == uint32_t(kHidden));
static_assert(dspine2_tail::kTailInterGlobal == kDspine2TailInter);
static_assert(dspine2_tail::kInlineMax == HM_RDMA_INLINE_MAX_BYTES);
static_assert(dspine2_tail::kScoreStageFloats == kDspine2MaxScores);
static_assert(dspine2_tail::kTailRows * dspine2_tail::kPass1TopK == kDspine2MaxTail);
static_assert(dspine2_tail::kLocalInter[0] + dspine2_tail::kLocalInter[1] +
              dspine2_tail::kLocalInter[2] == kDspine2TailInter);
namespace {
dspine2_tail::RankObs g_greedy_tail_obs{};
}  // namespace
const dspine2_tail::RankObs &dspine2_tail::greedy_tail_obs() { return g_greedy_tail_obs; }
void dspine2_tail::greedy_tail_obs_reset() { dspine2_tail::obs_reset(g_greedy_tail_obs); }

// ---- verbatim copies of the two call sites, with the surrounding locals the real
// ---- function has at that point.
void call_site_depth0(Engine &e, bool greedy, const uint32_t bs, const uint32_t k_cand,
                      StepAgree &agreed, uint32_t active_mask, uint8_t *target_k) {
    dspine2_tail::observe_step(g_greedy_tail_obs, greedy, bs, 0u, e.dspine2_merged_ids_pin,
                               e.dspine2_merged_vals_pin, k_cand, agreed.toks, active_mask,
                               target_k);
}
void call_site_depth_j(Engine &e, bool greedy, const uint32_t bs, const uint32_t k_cand,
                       uint32_t j, StepAgree &agreed, uint32_t active_mask, uint8_t *target_k) {
    dspine2_tail::observe_step(g_greedy_tail_obs, greedy, bs, j, e.dspine2_merged_ids_pin,
                               e.dspine2_merged_vals_pin, k_cand, agreed.toks, active_mask,
                               target_k);
}

}  // namespace hmrt

int main() {
    static uint32_t ids[size_t(hmrt::kDspine2Slots) * hmrt::kDspine2Block *
                         hmrt::kDspine2Pass1TopK];
    static float vals[sizeof(ids) / sizeof(ids[0])];
    for (size_t i = 0; i < sizeof(ids) / sizeof(ids[0]); ++i) {
        ids[i] = uint32_t(i % hmrt::kVocab);
        vals[i] = -float(i);
    }
    hmrt::Engine e;
    e.dspine2_merged_ids_pin = ids;
    e.dspine2_merged_vals_pin = vals;
    hmrt::StepAgree a{};
    uint8_t tk[hmrt::kDspine2Slots]{};
    tk[0] = 8u;
    call_site_depth0(e, true, 1u, hmrt::kDspine2Pass1TopK, a, 0u, tk);
    a.toks[0] = ids[size_t(1) * hmrt::kDspine2Pass1TopK];
    call_site_depth_j(e, true, 1u, hmrt::kDspine2Pass1TopK, 1u, a, 1u, tk);
    const auto &o = hmrt::dspine2_tail::greedy_tail_obs();
    // depth 0 is excluded as warmup; depth 1 has a successor and is recorded.
    return (o.calls == 2u && o.warmup_excluded[0] == 1u &&
            o.active_successors[0][1][1] == 1u && o.groups[0][1][1] == 1u) ? 0 : 1;
}
