/* hm_continue.hpp -- A01 minimal isolated continuation core.
 *
 * Header-only, no dependencies, no allocation, no clock, no libm on the
 * decision path. Every decision is integer fixed point, so all three ranks
 * compute bit-identical continue/offer bits with NO new collective: the
 * reference already exchanges a per-tail-step agreement payload
 * (dspine2_agree_error_and_payload), and an integer decision does not need it.
 *
 * What this is NOT: it is not a validated replacement for
 * dspine2_pass1_prefix_lengths / dspine2_update_greedy_active. It is the
 * smallest self-contained core that carries the two findings this lane can
 * defend, with the research parts (feature-conditioned hazard, two-timescale
 * mixture, option-value offer) deliberately left out:
 *
 *   1. The threshold must be a rate, not a constant. Optimal continuation is
 *      S(j+1) > lambda*(c_tail + c_v + c_rb) / (1 + lambda*c_rb), where lambda
 *      is committed tokens per unit cost. The reference uses a constant 0.30.
 *   2. Survival must be estimated on the censored risk set. Only depths
 *      d <= min(D, J) were verified; scoring deeper rows as "accepted" is what
 *      biases a per-round emitted-token summary low (measured: 3.34 against a
 *      true 5.00, a 33% bias).
 *
 * Costs are dimensionless and offline-calibrated: one unit is one engine
 * step's fixed target-forward floor. Nothing here is measured.
 */
#ifndef HM_CONTINUE_HPP
#define HM_CONTINUE_HPP

#include <cstdint>

namespace hmcont {

constexpr int kMaxK = 8;        /* kDspine2Block */
constexpr int kMaxSlots = 16;   /* kDspine2Slots */

struct Cost {
    uint32_t step_q16 = 65536;   /* fixed per engine step, shared          */
    uint32_t tr0_q16 = 3277;     /* draft trunk, fixed per step            */
    uint32_t tr_q16 = 1311;      /* draft trunk, per offered row (sunk)    */
    uint32_t tail_q16 = 6554;    /* one shared tail step, paid once        */
    uint32_t v_q16 = 6554;       /* marginal cost of one extra verify row  */
    uint32_t rb_q16 = 1311;      /* rollback per rejected row              */
    uint32_t kappa_q16 = 9830;   /* v growth per extra active stream       */
    uint32_t v_for(uint32_t streams) const {
        /* v * (1 + kappa*(streams-1)), Q16 */
        const uint64_t k = uint64_t(kappa_q16) * uint64_t(streams ? streams - 1u : 0u);
        return uint32_t((uint64_t(v_q16) * (65536u + k)) >> 16);
    }
};

struct Model {
    /* Discounted Kaplan-Meier per depth, Q16. reach[d] counts rounds in which
     * depth d was actually verified (d <= min(D, J)); acc[d] counts those in
     * which draft d was accepted. Discount is a shift, so it is exact and
     * identical on every rank. */
    uint32_t reach[kMaxK + 1];
    uint32_t acc[kMaxK + 1];
    uint32_t rounds = 0;

    void init() {
        for (int d = 0; d <= kMaxK; ++d) { reach[d] = 65536u; acc[d] = 39322u; }
        rounds = 0;
    }
    /* x -= x>>8 keeps 255/256 of the mass: ~256-round memory, integer exact. */
    void discount() {
        for (int d = 0; d <= kMaxK; ++d) {
            reach[d] -= reach[d] >> 8;
            acc[d] -= acc[d] >> 8;
        }
        ++rounds;
    }
    /* P(accept at depth d | reached depth d), Q16 */
    uint32_t marginal(int d) const {
        if (d < 1 || d > kMaxK || reach[d] == 0u) return 0u;
        const uint64_t r = (uint64_t(acc[d]) << 16) / reach[d];
        return r > 65535u ? 65535u : uint32_t(r);
    }
    void observe(int verified_depth, bool accepted) {
        if (verified_depth < 1 || verified_depth > kMaxK) return;
        reach[verified_depth] += 65536u;
        if (accepted) acc[verified_depth] += 65536u;
    }
};

/* lambda* = max over fixed depth K of E[R(K)] / E[T(K)], Q16 tokens per unit
 * cost. Shared terms are charged once; per-slot terms scale with the stream
 * count. Charging the shared terms per slot understates the aggregate rate,
 * which lowers the threshold and over-drafts (measured: 10-13% rate loss at
 * 4 and 8 streams). */
inline uint32_t lambda_star(const Model &m, const Cost &c, uint32_t streams) {
    const uint64_t v = c.v_for(streams);
    uint64_t best = 0;
    for (int K = 1; K <= kMaxK; ++K) {
        uint64_t S = 65536u, R = 65536u, rej = 0u;
        for (int d = 1; d <= K; ++d) {
            S = (S * m.marginal(d)) >> 16;
            R += S;
            rej += 65536u - S;
        }
        const uint64_t shared = uint64_t(c.step_q16) + c.tr0_q16 +
                                uint64_t(c.tail_q16) * uint64_t(K - 1);
        const uint64_t per = uint64_t(c.tr_q16) * uint64_t(K) +
                             v * uint64_t(K + 1) + ((uint64_t(c.rb_q16) * rej) >> 16);
        const uint64_t T = shared + uint64_t(streams) * per;
        if (T == 0) continue;
        const uint64_t rate = ((R * uint64_t(streams)) << 16) / T;
        if (rate > best) best = rate;
    }
    return uint32_t(best > 0xFFFFFFFFull ? 0xFFFFFFFFull : best);
}

/* Per-slot marginal value of reaching depth j+1, Q16, and the shared-tail
 * price. Extend the shared tail iff the sum of positive slot values exceeds
 * the price. Because the tail step is batched at bs rows for j < eff_max_count
 * in the reference, a per-slot stop saves verify rows but saves a tail step
 * only when every slot has stopped; this rule prices that exactly. */
struct Extend {
    uint32_t value_q16[kMaxSlots];
    uint32_t agg_q16;
    bool extend;
};

inline Extend decide_extend(const Model &m, const Cost &c, uint32_t streams,
                            const bool *slot_wants, int next_depth) {
    Extend out{};
    const uint64_t lam = lambda_star(m, c, streams);
    const uint64_t v = c.v_for(streams);
    uint64_t agg = 0;
    for (uint32_t b = 0; b < streams && b < uint32_t(kMaxSlots); ++b) {
        if (!slot_wants[b] || next_depth < 1 || next_depth > kMaxK) {
            out.value_q16[b] = 0;
            continue;
        }
        uint64_t S = 65536u;
        for (int d = 1; d <= next_depth; ++d) S = (S * m.marginal(d)) >> 16;
        /* g = S*(1 + lam*rb) - lam*(v + rb) */
        const uint64_t gain = (S * (65536u + ((lam * c.rb_q16) >> 16))) >> 16;
        const uint64_t cost = (lam * (v + c.rb_q16)) >> 16;
        const uint64_t g = gain > cost ? gain - cost : 0u;
        out.value_q16[b] = uint32_t(g > 0xFFFFFFFFull ? 0xFFFFFFFFull : g);
        agg += g;
    }
    out.agg_q16 = uint32_t(agg > 0xFFFFFFFFull ? 0xFFFFFFFFull : agg);
    out.extend = agg > ((lam * c.tail_q16) >> 16);
    return out;
}

}  // namespace hmcont

#endif /* HM_CONTINUE_HPP */
