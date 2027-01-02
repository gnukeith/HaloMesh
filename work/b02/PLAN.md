# B02 — exact fair draft-row allocation for heterogeneous steady decode

[Local workflow details omitted.]
Inputs read: cycle brief.md, ../reference-wave8 (v3d control plane + v7b kernels), read-only.

## Current full path and cost
Steady decode with n>=2 slots is decided **inside the engine**, not the control plane:
`E:1678 batch_draft_counts` -> per slot `min(available_drafts, draft_cap(...))` (K:653)
-> `S:202 spec_verify_plan` (V = min(K+1, 513, ctx_rem, out_rem)) -> `S:1105 allocate_drafts`
(first row each, then argmax weight/(1+granted), budget 576 - prefill - decodes).
`C:1071 plan_ragged_batch` (DrrPlanner, per-slot cap 8, batch cap 512, lead cap 5) has exactly two
call sites, both on the admission path (C:1318) — it does **not** govern steady decode.
Cost of the current path: one shared step time T(rows) paid by every stream, and depth chosen from
an EMA plus two hard gates: `active > spec_max_active -> 0` drafts (learned), `16` (suffix) at
K:659, and `min(kMaxDraftBlock=8, multi_k=2)` at K:662. With defaults (K:1512) eight simultaneous
streams therefore get **0 learned drafts** and up to 16 suffix drafts.

## Work to remove
Static/EMA depth selection and the equal-assumption in `allocate_drafts` weights. Replace with a
per-step allocation that maximises the *worst* stream's requirement-normalised rate over the exact
feasible row set, using each stream's measured per-depth survival (censored, unpooled). Prototype
only — no engine edit in this lane.

## Assumptions (all falsifiable, all reported)
1. Step cost T = t_row*(phi + rows) + gamma*groups (+ dense-q fallback term). Shape from an affine
   fit to the archived 2/4/8-session K3 anchor (brief), which is **not** a validated cost breakdown.
2. Learned chains: per-depth conditional acceptance, independent across depths.
3. Suffix chain exists for L >= suffix_min(4); policies use it for L >= 6 (S:1188 dominant branch).
4. Steady decode only: no prefill, no EOS, contexts 409,600 (ctx_rem non-binding), outputs long.
5. Homogeneous per-row cost in the allocator; heterogeneous row cost is measured against the oracle.
6. dspine2 hybrid row growth (S:1283 slot_max_allowed) is bounded, not modelled.
7. Sampled = unfiltered (temp>0, top_k=0, no top_p) -> sharded q slab of 64 rows (K:134); overflow
   silently falls back to dense full-vocab q (S:546, forward.cpp:3038) — a soft cliff, cost swept.

## Conditional end-to-end opportunity and counterargument
Opportunity: worst-stream tok/s and the 400-token/10 s floor improve without touching weights,
precision or sampling, because rows move from over-deep high-acceptance streams to under-served
ones. Counterargument: at n=8 the 576-row budget is slack, so the entire win is *depth discipline*
under a shared step time; if phi dominates or acceptance is homogeneous, uniform K is near-optimal
and the allocator only adds estimation risk. If the archived anchor is right, no allocator reaches
40 tok/s at 8 streams — that gap is cost-side, not allocation-side. Stated as such in REPORT.md.

## Minimal disproof
- Oracle finds any feasible vector with a lexicographically larger normalised-rate vector than the
  allocator on small heterogeneous instances -> exactness claim dead.
- Per-stream (unpooled) estimation is not better than a pooled estimator on the worst stream ->
  "never assume equal acceptance" claim dead.
- A static policy keeps every rolling 10 s window >= 400 where the window-aware allocator does not
  -> window claim dead.

## Exactness
For fixed tables E_i(k) (concave: survival non-increasing in depth) and equal per-row cost, the
allocator is exact for leximin over the discrete feasible set: greedy "raise the lowest normalised
value" is leximin-optimal under a sum constraint plus the laminar q-slab constraint, and the outer
scan enumerates **every** feasible total row count with T computed from the rows actually used.
Aggregation-favouring comparison uses the same machinery with marginal-gain order.

## Independent validation
Exhaustive oracle (itertools.product over all depth vectors, own feasibility code, true expectations)
for n<=4; differential test on random heterogeneous instances; read-only re-parse of the reference
sources to check every ported constant; rolling-window metric checked against brute force.

## Future isolated hardware protocol (no target authorised now)
Instrument per-step rows, per-slot accepted prefix and step latency on one dev node; fit T(S) and the
dense-q penalty; replay the same eight-stream trace with reference vs allocator; require identical
greedy and sampled outputs (lossless parity) and no TTFT change. Needs an engine change (per-slot
depth vector from the control plane, or replacing draft_cap/allocate_drafts) -> mandatory pre-deploy
review gate, not this lane.

## Retention and fallback
Reference policy stays the default. Allocator ships behind one env switch, with a per-window guard:
if its worst-stream rate or window floor is worse than the reference over any 10 s window, revert for
that cohort. Estimation regret is reported so the guard threshold is evidence-based.
