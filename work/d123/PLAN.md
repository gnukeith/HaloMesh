# D123 plan: zero-extra-round shape safety for Y10 compact Pass-1 wire

## Inputs and invariants

- Read-only pinned input: `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/y10`.
- Verify `manifest.sha256` before use; do not modify pinned input.
- All outputs stay under `work/d123`; one CPU job on core 10 with <= 800 MiB.
- No HIP/Cargo/network/device/service/cluster/agents/global edits.
- No new floating-point environment assumptions: shape agreement uses integer fields and
  raw copied `SampleParams` bit patterns; mode bits come from the existing
  `spec_greedy()` result, not a new FP comparison.

## Current path and cost

Y10 changes `dspine2_draft_batch()` so Pass-1 ships only rows at depth
`j < max_count`, where `max_count = max(batch.slots[b].count)` and
`batch` is a locally reconstructed `Dspine2Batch` (up to 16 slots),
then merges back with `out_row_period=max_count`.

For a group of `bs` slots and depth `max_count < 8`, the per-rank Pass-1
AllGather slice is:

- eager (unchanged): `bs * 8 * 1024 * 8` bytes
- Y10 compact: `bs * max_count * 1024 * 8` bytes

The first variable-size collectives are actually earlier in
`dspine2_draft_batch()`: entry-fusion OutputReductions depend on `rows = bs * 8`.
Pass-1 depends on both `bs` and `max_count`. Therefore the compact decision
is safe only if all ranks enter the same `dspine2_draft_batch` call with the
same ordered `(plan slot, count)` sequence, same `bs`, same `max_count`, same
greedy mode, same draft step, and compatible `active_streams`. The existing
plan broadcast carries slot order, `token_count`, `deferred`, and current
slot sampling parameters, but not local offer step, historical `offer.sp`,
local `suffix_hit`/offer presence, local live grants, greedy grouping, or
active stream reconstruction.

## Hypothesis to disprove before implementation

Hypothesis H0: all peers necessarily share exact `dspine2_draft_batch` shape
from the existing `StepPlan` broadcast before the first variable-size
collective, so Y10 compact wire needs zero extra rounds.

Disproof targets:

1. `resolve_drafts()` groups deferred slots by rank-local `offer.step` and
   rank-local `offer.sp` (`spec_greedy(offer.sp)`) before calling
   `run_drafts_budgeted()`, neither of which is serialized in `StepPlan`.
2. Historical sampling parameters used for drafting can differ from the
   current broadcast slot parameters (`slot.sp`), so plan fields cannot
   determine the actual greedy group.
3. Local validation/offer absence, zero-offer paths, and rank-local failures
   return before the collective on one rank; call counts can diverge.
4. Greedy/sampled grouping, order, chunking at 16 slots, and active counts can
   change `bs`, `max_count`, or row/slot alignment across ranks.
5. In the non-deferred path (`suffix_limit == 0`), `propose_batch()` runs
   `dspine2_draft_batch()` from local `SeqState`/live grants before the next
   plan exists, so the current plan cannot certify next-step shape.
6. `fabric_preflight_mode()` bit 5 identifies Y10's revision but does not
   certify per-step shape; and a mixed Y10/patched peer would need a distinct
   preflight bit to fail before any drafter collective.

## Minimal disproof / executable artifact

Build an isolated CPU differential harness under `work/d123/harness` that:

- parses source constants/hashes from pinned Y10;
- compiles the real `dspine2_merge_topk()` extracted from pinned source;
- compiles the new pure shape-key encoder/digest header from the patched
  scratch copy used by the patch;
- models 3-rank plan broadcast and local draft-state reconstructions;
- covers equal shapes, mixed greedy modes, active-count divergence, mismatched
  per-rank `bs`/`max_count`/order/counts, offer-step divergence, historical
  `offer.sp` divergence, zero offers, extra/missing groups, rank-local
  validation errors, and live-grant changes;
- compares naive alternatives: always eager, Y10 unconditional local trim,
  and plan-fields-only compact decision;
- checks output equality via the real merge function for every accepted
  compact case, and rejects mismatches before any collective.

## Incremental patch design (conditional on disproof)

If H0 is false, add a fixed 96-byte inline agreement (`exchange_inline`) before
the earliest divergent drafting action:

- One group exchange before each `dspine2_draft_batch()` call.
- One terminal sentinel exchange at phase end, so an extra/missing group or a
  zero-group rank is detected by both sides instead of hanging or returning
  unilaterally.
- Descriptor carries: magic/version, status, phase, present flag, greedy mode,
  ordinal, active streams, `bs`, `max_count`, draft step, packed exact
  `(plan_slot, count, anchor)` for all 16 slots, plus a two-lane 64-bit
  digest over the shared/relevant per-slot state (including raw `SampleParams`
  bits) to catch historical sp/position/seq differences.
- Rank-local preflight errors are sent as explicit status in the same fixed
  exchange; all ranks select the same nonzero status, so no rank enters a
  collective alone.
- Compact wire is enabled only when agreement returned exact equality for the
  group. Otherwise `dspine2_draft_batch(..., shape_agreed=false)` uses the
  unchanged eager full-row wire. All existing checks and merge indexing stay.
- Add a distinct preflight capability bit so mixed old-Y10/patched revisions
  fail at readiness before any drafter collective.
- Account for added rounds: deferred phase with G groups uses G+1 inline
  exchanges; immediate phase uses G+1 (at least 1 even when empty); no-deferred
  deferred path skips the guard. Report exact bytes and rounds, not simulated
  hardware speed.

## Exactness and validation

- Correctness: real `dspine2_merge_topk` differential between eager and compact
  for accepted cases; negative controls for byte-count mismatch, order/count
  corruption, digest bit flip, and call-count/zero-offer divergence.
- No fusion of unrelated refactors; keep eager path and existing validation.
- CPU-only build/run on core 10, `ulimit -v 819200`, no network/devices.
- Preserve negative result if H0 could be shown true; if false, preserve the
  executable disproof scenarios and report exact source line evidence.

## Future isolated hardware protocol (not run here)

On an authorized 3-rank fabric test only later: inject divergent local offers
(step/sp/suffix/absence/active counts), verify preflight rejects mixed
revisions, verify agreement rejects every divergent case with identical error
on all ranks and zero post-guard collectives, verify matching shapes produce
bit-identical merge results to eager and reduced AllGather bytes, and measure
actual added inline round latency on the target link. No cluster, devices,
services, or hardware are used in this cycle.

## Fallback / retention

- Keep Y10 eager wire as the default when not explicitly agreement-gated; direct
  callers that do not enter the coordinated draft path get eager wire.
- Do not rely on plan-only compact unless exact shape is provably shared; if
  agreement cannot run (e.g., fabric disconnected unit path), retain eager.
- If reviewers find any unguarded dspine2 production call or unilateral return,
  fix before accepting; otherwise record blocker and retain eager-only behavior.
