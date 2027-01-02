# D260 PLAN — exact task-length stopping, same tapes, no oracle (lock 2 / core 2)

## Scope / inputs (accessibility checked 14:44 UTC)
All referenced inputs accessible; manifests verified `sha256sum -c --quiet` rc=0:
`Q/ma16` (PASS), `Q/d247` (PASS), `Q/p8` (PASS), `Q/d220` (PASS), `Q/ma13` (PASS),
`Q/a154` (PASS); `H = reference-v8/control-plane`, `V = reference-v8/kernels` present.
No missing input. No other workspace read; inputs read-only. Output only `work/d260`.

## MA16 audit claims to check directly (from ma16 results/code)
A1 3200-row loop overshoots: g0 s8_default/s8_multi3 rows 3202; g0.2 s8_multi3 3243/best2 3391.
A2 `spec_verify_plan(..., max_tokens=0)` never clips; s8_default max stream 464 > 400.
A3 g0 slowest rolling 10s: s8_default 40 vs s8_multi3 54; report calls multi3 worse (contradiction);
   rolling grid 1.0s step despite full-window check; per-stream totals unequal (min77 max229).
A4 sampled mismatch 2003 sums 6 arms vs greedy gt; step-keyed V RNG makes arms draw different tapes.

## What I build (L2 sim, L1 predicates, L3 host report; no speed claim)
`work/d260/d260.cpp`, transcribed V `draft_cap/observe/ngram_draft/spec_verify_plan/allocate_drafts/plan_drafts`
order (suffix first incl. cap-0 continue, then learned), deferred plan-at-step-end / verify-next-step
(first step cold, no offer), async completion (finished removed from active + requests), exact stop
`spec_verify_plan(pending, emitted, max_tokens=N)` and plan_remaining = N-emitted-1.
5 arms, same fixed target tapes per (g,N-prefix) across arms; N=400 is exact prefix of N=1024 tape:
 ordinary (H default spec off), suffix_default (spec on, max_active3/multi_k2/dspine2_k8/learned on),
 learned_k3 (max_active8/multi_k3/dspine2_k3), best2 (same + Q top-2 normalized proposal true-Q),
 rotation (spec on defaults, suffix only, deficit subset 3).
Drafter Q reads committed tail4 only (table motif + frozen fallback); g sweep builds target p0 from the
frozen drafter with independent position coin (no future-token oracle in policy); policy signature has
no tape. Greedy exact; sampled position-keyed exact tape draws + general-Q lossless ratio/residual for
learned (suffix/one-hot exact tape) and V step-keyed mode for drift. Post-term: pending cleared, frozen.
Cost: ma16-style F,R,D,Qb with exact accounting (offered learned drafts charged D+qbytes*kVocab*8);
rho/draft/q sweeps + p8 y20full uniform merge medians as illustrative host add-on only.
Metrics: actual rows, rows/commit, ms/commit components, elapsed, tok/s aggregate & per-session,
worst complete rolling 10s per session active span (exact event sweep; 400 target, initial/final
silence + global trailing gap reported), p99/max gap incl initial, accepted/rejected/unused/refusal,
completion spread/tail, seeded drift pos vs step key, final state digest & snapshot(400 in 1024 == 400).

## Falsifiers (pre-registered; artifact FAILS if any)
F1 every stream ends at exactly N for both N=400,1024, all arms/modes; no token/row/proposal after finish.
F2 greedy committed stream == tape prefix for all arms; pos-keyed sampled suffix/ordinary == sampled tape;
   general-Q acceptance/residual mass sums to 1 exactly; identity offered=realized+clipped_unused,
   realized=accepted+rejected+unused, rows=committed+wasted_rows.
F3 no-oracle control: same committed history + two different future tapes => identical offers.
   step-mode drift ordinary=0, speculative>0 (V step key finding).
F4 rolling-10s event sweep matches brute boundary cases (start inclusive, end exclusive, initial silence,
   final window); post-termination snapshot mismatch=0, pending clear mutant mismatch>0;
   no-clip mutant overshoots N>0; K3-without-cap-lift learned offers at active8 = 0.
F5 "reachable path must beat strongest compatible control": report base elapsed/rate, worst10, tail, rows
   for all arms; declare beaten only if elapsed<=control and worst10>=control at same N/g/mode (no cost
   table conclusion before numbers; negative/trade-off accepted honestly).
