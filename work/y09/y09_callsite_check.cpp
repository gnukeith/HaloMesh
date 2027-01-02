// y09_callsite_check.cpp -- host syntax/type check for the hunks y09_tail_live.patch
// adds to dspine2.cpp and runtime_ops.hip.
//
// It cannot include the real runtime_internal.hpp (that needs HIP and the transport
// headers), so it compiles against y09_mirror.hpp, which y09_gen_mirror.sh extracts
// verbatim from the read-only reference and the patched tree. It also includes the
// shipped plan header itself, so the header and the engine declarations are checked
// against each other rather than against a hand-typed copy.
//
// What this proves: the added lines parse and type-check against the real engine
// declarations, Dspine2RowMap is a legal by-value kernel argument, StepAgree still
// fits the inline exchange, and the per-step plan and row map agree.
// What this does NOT prove: that the engine builds. No HIP, no Cargo, no device.
//
// build: g++ -O2 -std=c++20 -Wall -Wextra y09_callsite_check.cpp -o y09_callsite_check
// run:   taskset -c 1 ./y09_callsite_check
#include <cstdint>
#include <cstdio>
#include <type_traits>

#include "y09_mirror.hpp"
#include "b/kernels/runtime/src/dspine2_tail_live.hpp"

namespace hmrt {

// ---- verbatim from the patched dspine2.cpp include site.
static_assert(dspine2_tail::kBlock == uint32_t(kDspine2Block));
static_assert(dspine2_tail::kSlots == kDspine2Slots);
static_assert(dspine2_tail::kPass1TopK == kDspine2Pass1TopK);
static_assert(dspine2_tail::kHidden == uint32_t(kHidden));
static_assert(dspine2_tail::kVocab == uint32_t(kVocab));
static_assert(dspine2_tail::kInlineMax == HM_RDMA_INLINE_MAX_BYTES);
static_assert(dspine2_tail::kScoreStageFloats == kDspine2MaxScores);
static_assert(dspine2_tail::kSlots * dspine2_tail::kPass1TopK == kDspine2MaxScores);

// ---- verbatim from the patched dspine2.cpp, minus the enclosing function.
struct StepAgree {
    uint32_t active_mask;
    uint32_t plan_digest;
    uint32_t toks[kDspine2Slots];
};
static_assert(sizeof(uint32_t) + sizeof(StepAgree) <= 96u);

// ---- definitions so the verbatim call sites below link. The real ones launch
// ---- kernels; here they only have to accept the arguments.
namespace ops {
void dspine2_tail_step_act(const uint16_t *, Dspine2PrevToks, Dspine2RowMap, const uint16_t *,
                           const uint16_t *, uint32_t, uint32_t, uint16_t *, uint32_t) {}
void dspine2_tail_rms_align(const uint16_t *, const uint16_t *, float, const float *,
                            Dspine2RowMap, uint32_t, uint16_t *, uint32_t) {}
}  // namespace ops

// ---- the patched per-step prologue and both call sites, verbatim except that the
// ---- engine buffers are parameters here.
uint32_t tail_step(uint32_t bs, const uint8_t *target_k, uint32_t j, bool compact_cand,
                   Dspine2PrevToks prev_toks, uint32_t local_inter, uint16_t *act_buf,
                   uint16_t *h_corr, uint32_t *m_out, Dspine2RowMap *map_out) {
    const bool live_rows = compact_cand && dspine2_tail::kLiveRows;
    const dspine2_tail::RowPlan plan = dspine2_tail::make_plan(
        bs, live_rows ? dspine2_tail::target_mask(bs, j, target_k)
                      : dspine2_tail::full_mask(bs));
    const uint32_t m = plan.count;
    if (!m) return 2u;  // HM_ENGINE_E_PROTOCOL
    Dspine2RowMap row_map{};
    for (uint32_t r = 0; r < m; ++r) row_map.row[r] = plan.row[r];

    ops::dspine2_tail_step_act(nullptr, prev_toks, row_map, nullptr, nullptr,
                               j - 1u, local_inter, act_buf, m);
    ops::dspine2_tail_rms_align(nullptr, nullptr, 1.0f, nullptr, row_map, j, h_corr, m);

    *m_out = m;
    *map_out = row_map;
    return 0u;
}

}  // namespace hmrt

namespace {
int g_fail = 0, g_checks = 0;
void check(bool cond, const char *what) {
    ++g_checks;
    if (!cond) { ++g_fail; std::printf("  FAIL %s\n", what); }
}
}  // namespace

int main() {
    using namespace hmrt;
    std::printf("y09 callsite check\n\n");

    // ---- the row map must be a legal by-value kernel argument.
    check(std::is_trivially_copyable_v<Dspine2RowMap>,
          "Dspine2RowMap is trivially copyable (legal by-value kernel argument)");
    check(sizeof(Dspine2RowMap) == sizeof(uint32_t) * kDspine2Slots,
          "Dspine2RowMap is exactly 16 x uint32 with no padding");

    // ---- the agreement payload must still fit the inline exchange.
    check(sizeof(StepAgree) == sizeof(uint32_t) * (2u + kDspine2Slots),
          "StepAgree is 72 bytes: no padding from the added plan_digest");
    check(sizeof(uint32_t) + sizeof(StepAgree) <= HM_RDMA_INLINE_MAX_BYTES,
          "status + StepAgree still fits the 96-byte inline exchange");

    // ---- the plan and the row map must agree, for every step of a ragged shape.
    const uint8_t ragged[kDspine2Slots] = {8, 3, 2, 5, 1, 4, 2, 6};
    const uint32_t bs = 8;
    uint32_t eff = 0;
    for (uint32_t b = 0; b < bs; ++b) eff = eff > ragged[b] ? eff : ragged[b];
    Dspine2PrevToks prev_toks{};
    uint32_t prev_m = bs + 1u;
    for (uint32_t j = 1u; j < eff; ++j) {
        uint32_t m = 0;
        Dspine2RowMap map{};
        const uint32_t st = tail_step(bs, ragged, j, true, prev_toks, 5120u, nullptr,
                                      nullptr, &m, &map);
        check(st == 0u, "live-row step returns OK");
        const dspine2_tail::RowPlan plan =
            dspine2_tail::make_plan(bs, dspine2_tail::target_mask(bs, j, ragged));
        check(m == plan.count, "m equals the plan count");
        check(m >= 1u, "every step below eff_max_count has a non-empty plan");
        check(m <= prev_m, "the live set never grows as depth increases");
        prev_m = m;
        bool maps_agree = true, ascending = true, in_range = true;
        for (uint32_t r = 0; r < m; ++r) {
            maps_agree = maps_agree && (map.row[r] == plan.row[r]);
            in_range = in_range && (map.row[r] < bs) && (plan.dense[map.row[r]] == r);
            if (r) ascending = ascending && (map.row[r] > map.row[r - 1u]);
        }
        check(maps_agree, "row map matches the plan");
        check(in_range, "every mapped row is a real batch row with the matching dense index");
        check(ascending, "mapped rows are ascending in b (original visit order preserved)");
        if (m < kDspine2Slots)
            check(map.row[m] == 0u, "row-map entries past m are zero, not stale");
    }

    // ---- compact_cand == false must reproduce the original full-bs tail.
    {
        uint32_t m = 0;
        Dspine2RowMap map{};
        const uint32_t st = tail_step(bs, ragged, 1u, false, prev_toks, 5120u, nullptr,
                                      nullptr, &m, &map);
        check(st == 0u && m == bs, "compact_cand == false keeps all bs rows");
        bool identity = true;
        for (uint32_t r = 0; r < m; ++r) identity = identity && (map.row[r] == r);
        check(identity, "compact_cand == false maps every row to itself");
    }

    // ---- the digest must pin exactly the inputs the plans come from.
    {
        uint8_t other[kDspine2Slots];
        for (uint32_t b = 0; b < kDspine2Slots; ++b) other[b] = ragged[b];
        const uint32_t d0 = dspine2_tail::plan_digest(bs, ragged);
        check(d0 == dspine2_tail::plan_digest(bs, ragged),
              "digest is a pure function of (bs, target_k)");
        other[3] = 4u;
        check(d0 != dspine2_tail::plan_digest(bs, other),
              "a one-row target_k change changes the digest");
        check(d0 != dspine2_tail::plan_digest(7u, ragged), "a bs change changes the digest");
    }

    std::printf("\n%d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
