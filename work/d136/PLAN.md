# A2 / D136 plan - recovery of depth-conditioned survival denominators

Scope: recover and complete the A2 denominator study for HaloMesh speculative-decode
telemetry, validate the accounting against the actual a110 count contract, and give
A and the coordinator executable step-accounting plus conditional 3x/5x requirements.
Sole writable destination: `work/d136` in this worktree. Assigned core/lock: core 3,
`flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/3 taskset -c 3 ...`.
[Local workflow details omitted.]

## Inputs inspected (read-only, SHA-256 recorded in REPORT.md)
- `V = /tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels`
  (`runtime/src/spec.cpp`, `engine.cpp`, `forward.cpp`, `runtime_internal.hpp`).
- `compare-v1/ma2` (M4 predecessor: PLAN.md, denominators.cpp, run.sh; 152 checks pass).
- `compare-v1/a110` (actual count contract: PLAN.md, REPORT.md, counts.cpp, examples.csv, run.sh).
- `compare-v1/b08` (learned draft counts under concurrency: PLAN.md, REPORT.md).

## Decision served
Attribute speculative yield to offer-chain suppression / cut rows versus target
acceptance, using claimed/reached denominators that cannot be fabricated from the
pooled aggregate; and derive exact conditional 3x/5x commit, timing and survival
requirements. This is accounting (L1 math + L2 synthetic fixtures), not a speed claim.

## Current full path / cost (read from pinned sources, not measured)
- Offer chain: eligible stream `V/runtime/src/spec.cpp:1152-1199` -> `draft_cap`
  `V/runtime/src/runtime_internal.hpp:657-673` -> `allocate_drafts` `spec.cpp:1096-1117`
  -> realized draft IDs / deferred `resolve_drafts` growth `spec.cpp:1228-1429`.
- Verify plan: `spec_verify_plan` `spec.cpp:202-217` gives rows = k+1 (anchor + k drafts)
  clamped by kSpecMaxRows=513, context and output remaining; k is resolved drafts, so
  realized-k rows are cut before verification.
- Commit contract (a110): `accepted + rejected + discarded == k`; first mismatch is
  rejected (correction token), later drafts are discarded; commits = accepted +
  correction + bonus + direct; commits + unused == k+1 (rows - valid_rows); EOS on an
  accepted draft emits no bonus; EOS as correction or bonus is counted once; a cancelled
  slot and a capacity error dispatch zero rows (no one-token anchor).
- Delivery contract (a110): per rank-zero sink, commits = ack + refused + suppressed +
  unattempted; a refusal latches across later callbacks/slots; client receipt, text
  visibility, completion and task success remain unknown.
- Current cost removed: ambiguity in the pooled telemetry. The pinned aggregate only
  exposes by_pos arrays for depth < 16, pooled over sources and greedy/sampled; it cannot
  see offered/eligible/granted/realized/cut/suppressed rows, censored depths, or per-source
  strata. No engine code or upstream binary is run here.

## Predecessor defects found by inspection (ma2 supplied snapshot)
1. Offer-chain model lacks offer/eligible/grant distinction and asserts granted >= produced;
   a110 allows realized > grant (deferred growth) and realized < grant (early stop), and
   offer/eligible/grant/realized widths differ.
2. Cancelled/failed rows can be turned into k/M values and unverified proposed/rows; a110
   requires cancelled slots and zero-budget capacity errors to dispatch zero rows.
3. Delivery fields (`del_*`) are folded but never checked; refusal latching, ack/refused/
   suppressed/unattempted conservation and unattempted workers are untested.
4. Rolling-window helper has broken censoring: `initial_silence_tokens` is always 0 and
   the `final_partial_tokens` loop only inspects the last event. No initial/final silence,
   max stall, p99 gap, completion/censored status, or boundary-at-active-start/end tests.
5. Per-source strata are only lightly touched (C6); zero-row/censored source strata,
   per-source overflow, and a full partition check over all sources are missing.
6. Bonus EOS / correction EOS / accepted EOS are not exhaustively checked against a110's
   actual count contract, and the aggregate-level contract equations are incomplete.
7. No `Denominators::add` member exists in the supplied snapshot; actual dead/untested
   items are `Row::pos/src`, `Rec::rollback`, `Raw::committed_override`, `Rng::below`,
   always-zero `inv_*`/`unmatched`/`clamps` serialized fields, and the broken censoring fields.

## Work to implement (all under `work/d136`)
1. Rebuild `Raw`/`Rec` accounting to the a110 contract: offer/eligible/grant/realized/
   plan_cap -> k/rows/cut/suppressed, accepted/rejected/discarded/correction/bonus/direct,
   commits/unused, EOS kinds, cancellation/failure zero rows, delivery split with refusal
   latch; remove dead fields and the per-row vector ledger (direct row-class census).
2. Update denominator accumulation: offered/eligible/granted/realized/cut/planned/verified/
   accepted per depth + overflow; per-source planned/verified/accepted + overflow maps
   created for every K>0 source (including zero-verified/zero-accepted strata); delivery
   conservation; updated exact identities (planned <= realized, never claim grant >= realized).
3. Add exhaustive bounded count-contract tests: k=0..16, all prefixes a=0..k, normal and
   EOS-as-correction/bonus/accepted-draft cases, budget cuts (cut=realized-k), deferred
   growth (realized > grant), drafter early stop (suppressed), mixed eligibility (plain,
   cancelled, failed/capacity zero rows, mixed sources/delivery/refusal), against an
   independent synthetic tape oracle derived from a110/V rules; retain negative controls.
4. Fix censoring: depth survival denominators are actual reaches (censored depths absent,
   never counted as rejections); rewrite rolling-window evaluator with active interval
   [start,end], half-open [s,s+10s), boundary and right-limit tests, initial/final silence,
   max stall, p99 gap, completion-unknown and duration<10s censoring; tests with exact ns.
5. Add exhaustive per-source strata checks and a pooled-source counterexample: identical
   pooled aggregate/by_pos with opposite per-source truth and different remediation;
   explicit hand-checked per-source arrays across Suffix, External, DSpark, DFly, DSpine2,
   including per-source depth overflow and zero-verified strata.
6. Verify 3x/5x solver: c/(b*r) >= X <=> c >= X*b*r, r <= c/(X*b), max commits K+1,
   necessary r <= (K+1)/(X*b), verification time budget T_v <= T_b*c/(X*b) - T_other;
   phase-only 1/(1-f+f/s+h) >= X <=> s >= f/(1/X-1+f-h) when denominator >0; constant
   depth survival inverse c=1+sum(s^i) checked independently; b never assumed 1. Emit
   verified solve table and summary.json for A and coordinator.
7. Clean run.sh with core 3 lock, 650 MiB RSS cap, 64 MiB scratch, ulimit -c 0 -f 16384,
   PYTHONDONTWRITEBYTECODE=1, TMPDIR=out; normal run + mutant negative-control run that
   must be rejected; SHA-256 of artifacts; no temporary leftovers.

## Assumptions (falsifiable)
- A1: V's transcribed count rules (`spec_verify_plan`, greedy_commit_count, spec_valid_rows,
  verify_one_hot) and a110's count contract match the synthetic tape oracle.
- A2: No timing model; step time T_c/T_b, phase fraction f, added cost h, overlap and
  baseline commits/step b are parameters or measured inputs, never assumed measured.
- A3: Constant-depth-solve s_min is a sufficient condition when every verified depth has
  survival >= s_min; unequal per-depth/per-source survival requires the prefix-product sum.
- A4: Synthetic timelines are accounting fixtures only; they do not establish hardware rate.

## Conditional end-to-end opportunity
For candidate commits/step c, baseline commits/step b>0 and whole-step time ratio r>0:
speedup = c/(b*r), so X-fold requires c >= X*b*r. With K resolved drafts max c=K+1;
at fixed c, total verification time must satisfy T_v <= T_b*c/(X*b) - T_other (including
misses, wasted/rolled-back rows, extra speculation and exchange on the matched path).
For constant depth survival s over K depths, c = 1+s+...+s^K; solve for s_min. A single
exposed phase f sped up by s with added cost h gives 1/(1-f+f/s+h) >= X. All conditions
are conditional on fixed overlap, exact parity, native weights, guard active and no
unmodeled work; no additive-overlap claim.

## Counterargument to own thesis
"The pooled emitted aggregate already has cond_survival_by_pos, so denominators are
settled." Rebuttal: by_pos is pooled over sources/greedy/sampled, stops at depth 16,
omits offer/eligible/grant/realized/cut/suppressed and censored rows, and has byte-identical
aggregates with opposite per-source truth (tests C1/C1b/C3/C4/C6/C7). Pooled-only
attribution can choose the wrong remediation.

## Minimal disproof
- Any synthetic case where derived counts disagree with the independent a110-style tape
  oracle, or any identity (accepted+rejected+discarded=k, commits=..., commits+unused=k+1,
  delivery partition, per-source partition, row-class census) fails.
- Any rolling-window case where boundary/right-limit, initial/final silence, or censored
  status disagrees with exact hand-computed ns expectations.
- A solver case whose s_min does not invert c(s) or whose commit/time/phase inequality
  fails at X=3 or 5.
- A pooled-source pair that is not byte-identical in aggregate, or whose per-source tables
  are not swapped/opposite.
Any one kills the artifact.

## Exactness
Integer counts everywhere; no floating point in denominators or timelines (ns int64).
Solver uses double bisection (200 iterations) only for s_min, independently checked by
polynomial identity/residual and closed-form/high-precision values; phase formula has
explicit domain condition (denominator >0; otherwise infeasible for any finite s).
All bounds/overflow checked before arithmetic; bounded generators; negative control must
fail at the specific expected check.

## Independent validation
Executable `run.sh` runs normal suite and a mutant negative control (bonus EOS double
count must be rejected), verifies inputs read-only, and writes report/summary/checksums.
Two fresh independent reviewers under review policy remain mandatory; I am an
[Local workflow details omitted.]

## Future isolated hardware protocol (not run)
Paired arms, identical prior prefix and matched histories, native weights/precision,
guard active, per-step rows with source + greedy/sampled + offer/eligible/grant/realized/
k/rows/accepted/rejected/discarded/correction/bonus/direct/commits/unused and local-clock
delivery timestamps; per-session rolling 10s delivery including stalls/silence; per-source
per-depth strata; cold/warm/queued TTFT, decode, prefill, tool continuation, slowest
stream, p99 gaps, completion and failure costs at 409600 independent tokens/session and
S=1,2,4,8,16+. Only matched L6/L7 lossless parity + speed qualifies.

## Retention and fallback
Retain `work/d136` artifacts and outputs. If identities or oracle comparisons fail, stop
and report the discrepancy; never paper over with synthetic values. No engine edits,
runtime changes, devices, services, or commits.
