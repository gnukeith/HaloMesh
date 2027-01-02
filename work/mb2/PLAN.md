# PLAN.md — mb2 (B2 critical scheduler comparison, cycle compare-v1)

## Decision this lane must inform
For eight concurrent decode streams at 409,600-token histories, when one stream's draft
misses at the **first** position, is a repair step worth taking, and if so is it cheaper to
repair **synchronized** (all eight slots in the repair step) or **isolated** (only the failing
slot), against the **already-supported no-retry baseline** (no extra step at all)?

## Source of truth (read, never edited)
- Pinned stack: `cycle/pinned/y10/candidate` (v8 kernels + the compact DSpine2 revision).
  Extracted with a local copy of `cycle/quotas/extract.py` whose `y` points explicitly at
  `cycle/pinned/y10`; line ranges, `#line` directives and the fixture-type substitution are
  byte-identical to the quotas lane. The same ranges do **not** extract the same functions from
  `pinned/y10/base` or from `reference-v8` (line numbers differ), so results are pinned to the
  candidate revision; the solo verify branch itself exists in v8 too
  (`reference-v8/kernels/runtime/src/engine.cpp:1867`).
- Production decisions exercised unchanged: `plan_drafts`, `allocate_drafts`, `pack_drafts`,
  `propose_batch`, `batch_draft_counts`, the slot/row plan builder, `resolve_drafts`,
  `dspine2_update_greedy_active`, `dspine2_stream_min_cum_prob`, `spec_verify_plan`,
  `greedy_commit_count`, `spec_valid_rows`, `SeqState::draft_cap/observe/backed_off`.
- Boundary stubs only (no HIP, no device, no network): the DSpine2 drafter body
  (`dspine2_draft_batch`) is re-hosted exactly as the quotas lane re-hosted it, with synthetic
  draft tokens and synthetic step probabilities; the verify outcome is injected as synthetic
  target picks. No model, no weights, no service.

## Work to remove / question
Nothing in the source is modified. The lane measures what the **existing** scheduler does under
the three repair compositions, so the result is a property of shipped decisions, not of a patch.

## Hypothesis vs rival
- H (isolated wins): an isolated repair step gives the failing stream a wider verify (production
  `draft_cap` returns `kSpecMaxDrafts` when `active <= 1`) at one slot's rows, while a
  synchronized step caps every stream at `spec_multi_k` and shares the batch row budget.
- R (synchronized wins or ties): the engine is lockstep, so an isolated step still costs every
  rank one step; the seven peers then pay a stall instead of progressing, and the failing stream's
  extra width is an artifact of `active <= 1` rather than a repair benefit.
- Baseline (no retry): the miss already costs only the failing stream's lost drafts; the adaptive
  EMA/backoff already reduces future width. Any repair must beat that.

## Minimal disproof
Run the three compositions through the unchanged decisions and count, per stream: steps in batch,
verify rows, draft packet rows, drafts offered/accepted/rejected/unused, committed tokens, stall
steps. If isolated repair never yields more committed tokens for the failing stream than no-retry,
or if its peer stalls exceed the synchronized arm's peer cost in every scenario, H is refuted.

## Negative control
A variant that **hides the failing stream** (drops it from the batch and from the reported
aggregate after its miss). The audit recomputes every per-stream total from the step log and
checks that each eligible stream appears in each base step; it must fail on the hidden variant
and pass on the honest one. If the audit passes on the hidden variant, the lane reports
NEGATIVE CONTROL BROKEN.

## Exactness
Greedy only (`temperature = 0`), so `greedy_commit_count` is exact integer work; no sampling
law is claimed. Draft and target tokens are synthetic and injected; no target distribution is
observed, and no proposal is ever selected using a future token.

## Evidence level
L2 deterministic simulation of shipped decisions, L3 host prototype of the decision core.
Not L4+: no device, no service, no elapsed-time claim. Counts only; service time is not modeled.

## Retention / fallback
Everything lives in `work/mb2`. No commits, no edits outside this directory, one core (0), one
job, `flock -x cycle/limits/0 taskset -c 0`, `ulimit -c 0 -f 16384`, TMPDIR = this directory.

## Next named consumer
Coordinator answer 4 (scheduler comparison). Follow-up results go only to the coordinator.
