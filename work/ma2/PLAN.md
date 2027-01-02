# A2 / MA2 plan - exact depth-conditioned survival denominators

Scope: derive, exercise and falsify the depth-conditioned survival denominators of the
pinned speculative-decode telemetry, then solve the 3x/5x verification-time and survival
conditions against the paired baseline's own commitments b. Sole output: work/ma2. Core 3.

## Decision this serves
Whether the paired comparison can attribute a low speculative yield to **bad acceptance**
(draft rows verified and rejected) or to **suppressed offers** (draft rows never produced,
never planned, or never verified), and what total verification time and what minimum
conditional survival a candidate must show for 3x and 5x.

## Current full path / cost (read from source, not measured)
Offer chain, one stream-step, in source order:
1. eligible request (finished, sp.flags&1, context room) - V/runtime/src/spec.cpp:1152-1159
2. cap: draft_cap(active, adaptive, spec_max_active=3, spec_multi_k=2) -
   V/runtime/src/runtime_internal.hpp:657-673 (solo -> 512; 2..3 active -> 2; >=4 active
   non-suffix -> **0**; suffix -> 16 or a 1-draft probe every 4 steps when backed off)
3. source width: dspine2_k=8 / dspark_k=5 / dfly kDflyRows-1 - spec.cpp:1185
4. quota: allocate_drafts(budget = kSpecBatchRows - max(active, requests)) - spec.cpp:1096-1117,1189
5. production: drafter output; DSpine2 early stop truncates to target_k by min_cum_prob -
   V/runtime/src/dspine2.cpp:382-421,1804-1823
6. plan rows: V = min(K+1, kSpecMaxRows=513, ctx_rem, out_rem) - spec.cpp:202-217
7. verify: greedy_commit_count / sampled rejection loop - runtime_internal.hpp:1664-1670,
   C/runtime/src/forward.cpp:3266-3476
8. rollback: valid_rows = spec_valid_rows(count, committed) - runtime_internal.hpp:1671-1676
Telemetry sees only step 6-8 (K = proposed, M = verify_rows, reached, accepted, committed).

## Work to remove
Nothing is removed from any engine. This task removes *ambiguity*: it replaces the pooled
"acceptance rate" with exact per-depth, per-source, per-class denominators, and shows by
executable counterexample which attributions the emitted telemetry can and cannot support.

## Assumptions (each falsifiable, none load-bearing for the identities)
A1. The pinned candidate's record semantics are as transcribed (observe_verify_decision,
    complete_stream clamps, by_pos fold). Falsified by the cross-checks in section B.
A2. No timing model: no phase fraction, no per-row cost, no overlap. Every solve is stated
    as an inequality in units of the baseline step time T_b.
A3. The paired baseline's own commitments b are a per-step, per-stratum quantity, not a
    scalar. The solver takes a sequence and a mean; both are reported.

## Conditional end-to-end opportunity
For a candidate with commits c per step and whole-step time ratio r, speedup = c/(b*r)
(brief.md). So the binding requirements are c >= X*b*r, total verification time
T_v <= T_b*c/(X*b) - T_other, and a minimum depth-conditioned survival per stratum. All
three are solved exactly; no speed claim is made.

## Counterargument to my own thesis
"The aggregate already emits cond_survival_by_pos, so the denominators are settled."
Rebuttal to test: cond_survival_by_pos is emitted only for depths < 16, only over streams
that *reached* that depth, and only pooled over sources and over greedy/sampled. Sections
C and D quantify what that cannot identify.

## Minimal disproof
A run whose row ledger and whose telemetry record disagree on any identity in section A,
or a counterexample pair that fails to be aggregate-identical, or a solve that fails to
reproduce c/(b*r) on a hand-checked case. Any one of these kills the artifact.

## Exactness
Integer counts and exact rationals for every denominator; doubles only for reported
ratios and for the bisection solve. The committed=0 edge (spec_valid_rows clamps to 1 while
wasted = M - 0) is carried explicitly instead of being assumed away.

## Independent validation
Section B reproduces the pinned candidate's own expected values (K=512 rejected at depth
500; S=8 with K=71) from this independent re-implementation, without executing upstream
code. Two independent reviewers remain mandatory under review policy; I do not
self-approve.

## Future isolated hardware protocol (not run here)
Paired arms, identical prior prefix, per-step rows logged with source and greedy flag, both
clocks (host wall and device event) for the same phase scope, per-session rolling-10s
delivery times, and a pre-registered survival profile per (depth, source) stratum.

## Retention and fallback
Keep the artifact and its outputs under work/ma2. If the identities cannot be reproduced
from the pinned sources, the fallback is to report the discrepancy and stop; no engine
edit, no runtime change, no device, no service.
