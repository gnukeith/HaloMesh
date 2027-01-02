# B08 plan — learned draft counts under concurrency (planner trace + alternate planner)

Assignment: for each decoder architecture in the supplied kernels, find the path that actually
determines *learned* draft counts, how many of 8 concurrent sessions (S8) can receive them versus
a lone user, and whether a total "off" cliff can be avoided without touching target precision,
output or fairness. Deliver an executable CPU trace and a report under `work/b08`.

## 1. Current full path (read from source, both references)

Learned drafters: DSpark (MTP, `kMtpBlock=5`), DFly2 (`kDflyRows=6`, 16 slots/group),
DSpine2 (`kDspine2Block=8`, 16 slots/group, hybrid suffix extension). All three share one planner:

1. `plan_drafts` (reference-v8/kernels/runtime/src/spec.cpp:1134) resets each request, applies an
   external seed or an n-gram suffix hit, then computes
   `k = min(remaining, draft_cap(active, adaptive, spec_max_active, spec_multi_k), drafter k)`.
2. `SeqState::draft_cap` (runtime_internal.hpp:657) returns `kSpecMaxDrafts` (512) for a lone
   user, and `0` for every non-suffix stream when `active > spec_max_active` (default 3).
3. `allocate_drafts` (spec.cpp:1096) shares `kSpecBatchRows - max(active, requests)` rows by
   `weight/(1+granted)`; `pack_drafts` (spec.cpp:1119) packs only non-suffix slots with
   `granted > 0`.
4. `batch_draft_counts` (engine.cpp:1688) re-decides at verification time:
   `min(available_drafts(), draft_cap(...))` then `spec_verify_plan` (spec.cpp:202) and
   `allocate_drafts` with `kSpecBatchRows - prefill - decodes`; `counts[i] = 1 + granted`.
5. With `suffix_limit != 0` (default 128) `propose_batch` defers: `plan_drafts` only records
   `offer{step, anchor, k, sp}`; `resolve_drafts` (spec.cpp:1228) runs the drafter after the
   plan is frozen and enforces `pending_draft_count == granted` (DSpark/DFly) or
   `1 <= pending_draft_count <= max_allowed` (DSpine2, which may stop early).
6. Capacity constants: `kSpecBatchRows=576`, `kSpecSlots=HM_STEP_MAX_SLOTS=256`,
   `kMaxDraftBlock=8`, `kSpecMaxRows=513`, `kDspine2HybridMaxRows=16`.

Cost of the cliff: it is a *policy* wall, not a capacity wall. 576 rows admit
`N*(1+k) <= 576`: k>=1 for N<=256, k>=2 for N<=192, k>=8 for N<=63.

## 2. Work to do (nothing in the engine is edited)

- `work/b08/stub/hip/hip_runtime.h`: host-only declaration shim so the *unmodified* reference
  sources compile for CPU. No HIP toolchain, no device code, no network.
- `work/b08/src/trace.cpp`: links the real `spec.cpp`, `engine.cpp`, `dspine2.cpp`,
  `collectives.cpp` and drives real `plan_drafts`, `batch_draft_counts`, `pack_drafts`,
  `allocate_drafts`, `step_plan_build`, `valid_spec_batch`, `plan_parse_words`,
  `resolve_drafts` (injected host runner) and `dspine2_hybrid_suffix_extend`.
- `work/b08/src/alt_planner.hpp`: deterministic alternate planner (per-stream credits + rotation,
  exact capacity invariants for a frozen plan). It only chooses counts; verification is untouched.
- Matrix: 1/2/3/4/8/16 steady and staggered sessions; eager (`suffix_limit=0`) vs deferred;
  source defaults vs configured variants (explicitly labelled, see section 4); adversarial ragged
  and zero histories; all three architectures.

## 3. Assumptions

- A draft count is an *opportunity*, never throughput. Acceptance and device cost are unmeasured
  here, so the trace reports granted counts, rows, starvation runs and fairness of opportunities.
- Any acceptance process used to drive `SeqState::observe` is a labelled synthetic model; the
  planner never reads it before freezing its decision (proposal frozen before the scorer).
- The archived client's "K3" label is not documented in either reference; it is treated as an
  unknown and only *named, explicit* env-equivalent variants are run.

## 4. Source defaults versus configured variants (kept separate everywhere)

Source defaults (runtime_internal.hpp:1515-1530): `suffix_limit=128`, `suffix_min=4`,
`dspark_k=5`, `dspine2_k=8`, `spec_max_active=3`, `spec_multi_k=2`, `adaptive=true`.
Variants exercised, each named in the output: `multi_k=3`, `max_active=8`, `dspine2_k=3`,
`adaptive=0` (always-on), `suffix_limit=0` (eager).

## 5. Conditional end-to-end opportunity and counterargument

If at least one learned draft per eligible stream survives at S8 (instead of zero), the engine
regains the lossless speculative path for every session. Whether that is worth anything depends on
acceptance at k=1..2 and on drafter row cost, neither of which is measurable on this host.
Counterargument: with 8 streams each step already verifies 8 anchor rows, so per-step drafter
work grows from 0 to 8-16 rows; if the drafter costs more than the accepted tokens return, the
cliff is protecting throughput. The trace quantifies the extra rows and cutoffs, not the payoff.

## 6. Minimal disproof

If the real code grants zero learned drafts at 4/8/16 sessions under source defaults and the
alternate planner cannot keep `sum(1+granted) <= kSpecBatchRows - prefill - decodes` with every
eligible stream served in a bounded number of steps, the "avoid the cliff" claim fails. Both are
checked by the executable; the capacity invariant is asserted per step and per frozen plan.

## 7. Exactness

Draft counts do not touch the target: greedy verification accepts a draft only on exact equality,
sampled verification uses the draft's own q with rejection sampling. Changing *how many* drafts are
proposed cannot change the emitted distribution as long as (a) every proposal is verified, (b) the
frozen plan and the produced counts agree (`resolve_drafts`' `count_ok`), and (c) no path is
skipped silently. The alternate planner therefore only changes counts and keeps every check.

## 8. Independent validation

`build.sh` compiles from the read-only reference with pinned SHA-256 of every source file and of
the extracted regions; `run.sh` executes one job on core 9 under an 800 MiB cap and prints the
full matrix plus negative controls (a deliberately broken planner must trip the invariants).

## 9. Future isolated hardware protocol (not run here)

On one node, same weights: interleaved A/B of default vs alternate planner at 1/2/4/8 sessions,
greedy and temp>0, comparing token-for-token output, per-stream tok/s, slowest stream, ITL p99 and
drafter row cost; require identical outputs before any speed claim.

## 10. Retention and fallback experiment

Retention: the alternate planner is a host-side policy object; if it is rejected the engine source
is unchanged (this task writes only `work/b08`). Fallback: with `adaptive=0` the source already
offers "always-on" counts; the trace compares default, always-on and alternate on the same
workloads so the choice is measurable rather than assumed.
