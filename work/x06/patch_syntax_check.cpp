/* patch_syntax_check.cpp - generated. Compiles the exact forward.cpp shadow block
 * from reject_lane_v8.patch against minimal stubs, so a typo in the patch is caught
 * without a HIP build. It proves the block type-checks; it is not a v8 build.
 * Regenerate with: python3 gen_patch_syntax_check.py
 */
#include "reject_lane.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

struct SampleParams { uint32_t eos_token_id = 0; };
struct PlanRow { uint32_t token_id = 0; };
struct StepPlan { uint64_t step_id = 0; std::vector<PlanRow> rows; };
struct Run { uint32_t row0 = 0; };
struct HeadRows { unsigned source[8192]{}; unsigned size = 0; };
struct SeqState {
    uint32_t seq_id = 0;
    int32_t slot = -1;
    uint32_t processed = 0;
    hm_a81::Offer a81_offer{};
};
struct Engine {
    uint32_t a81_picks[514]{};
    uint32_t a81_exchanged = 0;
    hm_a81::Counters a81_counters{};
};

void shadow_block(Engine &e, SeqState *s, const StepPlan &plan, const HeadRows &head,
                  const Run &run, bool multi, bool greedy, bool prefill,
                  const uint32_t *picks, const uint32_t *drafts, unsigned count,
                  unsigned first, uint32_t remaining, const SampleParams &sp,
                  std::vector<uint32_t> &emitted_tokens) {
    (void)e; (void)s; (void)plan; (void)head; (void)run; (void)multi; (void)greedy;
    (void)prefill; (void)picks; (void)drafts; (void)count; (void)first;
    (void)remaining; (void)sp; (void)emitted_tokens;
#if HM_A81_SHADOW
            if (!prefill) {
                /* A81 shadow. Reads only values the target already computed and
                 * exchanged. Selects no draft, changes no width, commits nothing. */
                ++e.a81_counters.steps;
                const uint32_t a81_rows = count;
                const uint32_t a81_acc = uint32_t(emitted_tokens.size());
                const uint32_t a81_anchor = plan.rows[run.row0].token_id;
                const uint32_t *a81_target = multi ? picks + first : e.a81_picks;
                hm_a81::Score a81_score;
                const auto a81_ss = hm_a81::score(s->a81_offer, greedy, true, s->seq_id,
                                                  s->slot, s->processed, a81_anchor, a81_target,
                                                  drafts, a81_rows, remaining, sp.eos_token_id,
                                                  a81_score);
                if (a81_ss == hm_a81::ScoreStatus::Ok) e.a81_counters.add(a81_score);
                else if (a81_ss == hm_a81::ScoreStatus::Stale) ++e.a81_counters.stale_drops;
                else if (a81_ss == hm_a81::ScoreStatus::UnsupportedMode) ++e.a81_counters.unsupported;
                else ++e.a81_counters.bad_geometry;

                hm_a81::Lane a81_lane;
                const auto a81_gs = hm_a81::gather(greedy, true, multi, a81_target, drafts,
                                                   a81_rows, remaining, a81_acc, head.source,
                                                   head.size, first, run.row0, sp.eos_token_id,
                                                   a81_lane);
                switch (a81_gs) {
                case hm_a81::GatherStatus::Ok: e.a81_counters.add(a81_lane); break;
                case hm_a81::GatherStatus::UnsupportedMode: ++e.a81_counters.unsupported; break;
                case hm_a81::GatherStatus::BadGeometry: ++e.a81_counters.bad_geometry; break;
                case hm_a81::GatherStatus::NoDiscard: ++e.a81_counters.no_discard; break;
                case hm_a81::GatherStatus::BadToken: ++e.a81_counters.bad_token; break;
                }
                /* Frozen before the next step's rows exist. Keyed by sequence, slot,
                 * position and anchor, so a stale or recycled lane cannot be scored. */
                hm_a81::clear(s->a81_offer);
                if (a81_gs == hm_a81::GatherStatus::Ok &&
                    hm_a81::freeze(hm_a81::Policy::Chain, a81_lane, s->seq_id, s->slot,
                                   plan.step_id, s->processed + std::max(a81_acc, 1u),
                                   emitted_tokens.back(), s->a81_offer)) {
                    ++e.a81_counters.offers;
                    ++e.a81_counters.chain_offers;
                }
            }
#endif
}
