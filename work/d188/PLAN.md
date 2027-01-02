# d188 PLAN — md1_controller pair-predicate fail-closed repair (core 1, D department)

Scope: only `md1_controller.py` delta against `cycle/pinned/md4/candidate` plus standalone
regressions in `work/d188`. No md4_gate.py, manifest, fixture, or other production changes.
Inputs read-only: pinned md4 candidate, Q/a146, Q/md4. Dev CPU only, core 1 lock, no network,
[Local workflow details omitted.]

## Current path and known failures (a146 finding 1 + frozen plan)

Pinned candidate `md1_controller.py` SHA256 `80254210...`:
- `pair_result` records pair gates false (shared history, shared cache, overlap, zero/negative
  interruption) but assigns `status="ok"` from arm statuses alone, computes `ratio`/`log_ratio`,
  and `run_comparison` counts all ten pairs usable. `run_full` negative control with zero gap
  likewise returns `no_change` and lets the candidate proceed.
- Matching omits per-stream prefill `input_count`, `reused`, `executed` and declared
  `history_tokens`; `history_tokens=1` candidate advances against 4096 baseline warm tokens.
- Per-stream history id/seed counts and uniqueness are not validated; arm prefill consistency
  with declared history is not validated.
- `pair_result` does not check frozen order-schedule parity or actual first/second temporal
  order; between-arm gap can be computed from unordered extents.
- `build_pair` resets every pair to offset 0, so the frozen `interruption_between_pairs` plan
  predicate has no observed gap and pairs overlap. Pair result is judged without any run-level
  between-pair check.
- Existing 41 md1 selftests only flag gate booleans for four failures, not final disposition.

Cost baseline: one 10-pair `run_comparison` is small CPU fixture work; no hardware/model.

## Work to remove

Remove the fail-open status path: set any failed pair predicate to `invalid` with no
`ratio`/`log_ratio` score, preserve arm `incomplete` precedence for existing incomplete
fixtures, exclude invalid pairs from usable scoring, and fail closed on negative controls.
Add matching of declared/prefill history counts across arms, per-arm count/uniqueness checks,
ordered overlap/interruption checks, frozen order-parity check, and deterministic pair spans
with a run-level between-pair interruption gap check.

## Assumptions

- Real schema is pinned fixture event schema: `declared.history_tokens` list per stream;
  `prefill_begin.input_count`; `prefill_end.input_count/reused/executed`;
  `history_ids`/`seeds`/`cache_keys` per stream; `prefix_lookup`/`restore` epoch/key.
- Positive/negative/regression fixtures at default interference remain valid and unchanged
  in verdict; no fixture or manifest file is edited.
- Separate author owns md4_gate.py; this patch must keep `build_pair`, `analyse_arm`,
  `pair_result` signatures and existing fields they consume.

## Conditional end-to-end opportunity and counterargument

Opportunity: a failed pair predicate can no longer produce `change`/`no_change` or feed the
noise band; a negative-control failure blocks the candidate run. Counterargument: this is an
instrument fix only (L2 fixture), cannot raise evidence or prove engine speed; stricter pair
rejection may move md4 gate failures earlier in `md4_gate.run_attempt`.

## Minimal disproof

Any of: valid default negative control not `no_change`, valid 18ms/22ms positive/regression
controls not `change`, any of shared_history/cross_arm_cache/zero_gap/negative_gap/
history_tokens=1 still produces improvement or usable pairs, negative control with zero gap
still reports `no_change`, or existing 41 md1 tests fail.

## Exactness

Counts are integer and exact; no tolerance is introduced. Pair gates are boolean conjunctions
over existing schema fields; scoring ratio/log_ratio are computed only when both arms are `ok`
and every pair gate is true. Interruptions use exact integer ns and ordered extents. Time
placement only shifts pair events by deterministic whole-pair strides; within-pair elapsed
metrics are unchanged.

## Independent validation

Standalone `work/d188/test_d188.py` runs first against baseline copy to reproduce each
failure, then against patched scratch copy to prove repair, including valid controls and
negative controls. Existing `md1_selftest.py` 41 tests run on patched copy. Optional one-pair
md4_gate `derive_pair` projection check ensures schema compatibility. No full md4 rehearsal.

## Future isolated hardware protocol (not executed)

Out of scope; synthetic L2 fixture only. Any later hardware comparison still requires
recorded events replacing the sealed recipe and independent review.

## Retention and fallback

Keep `work/d188/PLAN.md`, baseline and patched scratch copies, `test_d188.py`, logs, patch,
REPORT.md. Fallback if stricter pair rejection is rejected: revert only the pair-gate status
conjunction and history-match gates; keep count/identity validation or revert whole delta.
