# V02 plan | certified statistics, exact repair | 30 Dec 2026

Assignment: exact sampled decision with less serial depth than A88 (24 exchanges,
S1 K3, all-hit), keeping host/device arithmetic distinct, bit-equal to the dense
reference, with A92 loss-of-tail and D109 boundary controls.

## Current full path and cost (measured from source, not assumed)

Dense canonical (reference-v8 `build_distribution`+`sample_distribution`+
`verify_one_row`): per stream 3 draft all-gathers + 1 target all-gather + 1 cyclic
decision exchange = 5 rounds, 7V*8+96 payload bytes, and per row V host exps plus
four V-scans. Current device route: 8 rounds at S1 (spec.cpp:91-184,
collectives.cpp:956-1128), float products, expf, float32 target floor; disqualified
for dense equality by a92/d109 witnesses. A88: 24 rounds (S1 K3 hit), 32 (miss),
6 per draft row = max + norm fold (2) + draw fold (2) + token (1).

## Work to remove

Two serial folds per drawn row, and the round that distributes the normalization
total between them. Both folds are ordered sums of the same nonneg weights; the
second differs only by the rescale s = RN(1/T).

## Mechanism (three parts)

1. **Certified statistics.** After the max round each rank folds its own shard once
   (exact local subtotal M_r plus a 256-block prefix index) and sends M_r. From the
   grouped total alone, a provable interval for the exact ordered total T follows
   (both sums are V-1 RN additions of the same nonneg terms, so
   |T_ord - T_grp| <= 2*gamma_{V-1}*S). That interval gives an interval for
   s = RN(1/T), hence intervals for probs[i] = RN(w[i]*s) and for every ordered
   prefix, hence an interval for the cutoff RN(u*T'). A rank certifies token i when
   P_hi(i-1) <= cut_lo and cut_hi < P_lo(i). This is the dense scan's own test with
   both sides bracketed, so a hit is provably the reference token.
2. **Decision fused into the statistics round.** The token round carries the
   certificate outcome (token, or repair request). No separate decision message and
   no exact fold on the common path: 3 rounds per draft row (max, sums, token).
3. **Exact repair on a miss.** If no rank certifies, the row goes exact: one
   packet round for the normalization total (rank 1 sends its exact carry-out B1,
   rank 2 sends a translated-fold packet built from the grouped guess), one packet
   round for the rescaled total, then the owner scan and token. Packets are the
   A88 (even displacement, odd gap, one literal crossing) codes, re-derived and
   re-tested here; a failed packet application costs one further scalar round.

Verify stage: max (all K+1 rows), sums (all K+1 rows), then either the bonus token
(3 rounds, all drafts accepted) or the residual's sums + residual token (4 rounds).
Accept/reject is a certified interval test on u*qd vs pd, so no fold is needed for
a decision. Rows after the first rejection are never drawn from, which the cyclic
commit (runtime_internal.hpp:2585-2650) already ignores.

## Assumptions

Unfiltered finite FP32 rows, temperature > 0, host libm exp identical to the
reference build, RN-even, no contraction, 3 ranks, V=129280. Nonfinite rows (NaN,
+inf, or an all -inf row) take the reference's own one-hot fallback, computed
exactly from the NaN-safe argmax carried in the statistics rounds. Boxed arithmetic
uses nextafter widening so the intervals are rigorous regardless of box rounding.

## Conditional end-to-end opportunity

If a synchronous round costs R and the removed dense staging/host work is X, the
route wins iff the extra rounds cost less than X. Falsifiable condition for 3x on
the decision stage alone: 12 rounds (S1 K3 hit) against 5 dense rounds, so the
7 extra rounds must cost less than the dense route's 7V*8 payload plus 6V fewer
host exps. That is a measurement, not a claim here.

## Minimal disproof

A single row where a certified token differs from `sample_distribution`, or where
the repair path cannot reproduce it. Forced-miss controls disable the certificate
so every draw goes through the packet repair.

## Independent validation

Bit-equal token, accepted flag, per-row RNG entry-state trace, status and emitted
sequence against the extracted dense reference, plus a commit that mirrors the
cyclic exchange. Mutants of the certificate bound and of the scan test must fail.

## Future isolated hardware protocol

Only after paired review: same rows, three real ranks, inline exchange <= 96 bytes
per rank per round, measure round latency and the 7V*4 D2H staging.

## Retention and fallback

Keep A88's exact packet route as the repair; keep the dense cyclic route as the
semantic reference. If certificates miss more often than measured here, the
fallback is to promote the exact fold into the common path (4 rounds per draft row).
