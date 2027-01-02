# D67 DecodeWindow accounting fix plan

## Current full path / cost
`EngineWorker::run_mixed_batch` (`control-plane/src/ffi.rs`) calls
`DecodeWindow::begin_step(self.next_step_id)` for decode slots only inside the
`if let Some(cold) = cold` adaptive branch, and after a successful mixed step
calls `window.record(...)` only when `cold.is_some()`.
`EngineWorker::run_decode_batch` never calls `begin_step`; after a pure decode
step it calls `window.record_if_active(step_id, ...)`, which is a no-op because
the window still holds the previous step id (or 0 after pure decode only).
Consequence: pure decode tokens are omitted; when mixed resumes,
`begin_step` sees a step discontinuity and clears the window. The same omission
occurs for mixed steps without a cold primary (`cold == None`), and the
mixed-to-pure yield path relies on `begin_step` having already run before
`run_decode_batch`. The only cost is scheduler bookkeeping (no kernel, weight,
token, or protocol path changes).

## Work to remove
- Remove the reliance on step id accidentally matching in `record_if_active`
  without a preceding `begin_step`.
- Remove the `cold.is_some()` gate on decode-window begin/record so every
  actual decode token is accounted per session.
- Do not delete or weaken existing reset, prefill guard, admission, or adaptive
  schedule logic.

## Assumptions
- `DecodeWindow` records the last 400 committed decode tokens per sequence
  across all decode steps (pure and mixed) within the 10 s rolling window.
- Consecutive engine step ids for a sequence preserve history; a real step id
  gap (cancel step, excluded batch, lost step) resets it, as pinned by
  `adaptive_history_resets_after_a_pure_step_and_rejects_overflow`.
- Calling `begin_step` twice for the same step id is a no-op, not a reset: the
  mixed grant path pre-begins a step, then may yield into `run_decode_batch`,
  and a failed stage does not consume `next_step_id`.
- A decode step only records when the sequence is still non-terminal after the
  step, matching the existing mixed accounting condition.

## Conditional end-to-end opportunity and counterargument
Accurate per-session history can only make adaptive cold grants reflect
already-delivered decode service instead of treating a pure-decode break as a
reset. It may allow larger cold chunks when the 400-token floor has headroom,
without changing the floor, prefill guard, or cold eligibility.
Counterargument: this is mock-scheduler/CPU evidence only. Real wall-clock
timing, GPU step cost, and concurrency change EMA/slack behavior; no speed
claim is made. If a hidden caller depends on history being cleared after a
pure step, preserving history would change grant sizes. Existing contract for
a true step gap still resets.

## Minimal disproof
- Unmodified source must fail the original mixed-to-pure regression and the
  pure-to-mixed / late-join / reset witness tests under the existing mock
  scheduler.
- The same scenario harness run on unmodified and patched copies quantifies
  window entries, reset loss, first grant rows, and steps to complete a cold
  prefill.
- Patched source must pass all new tests and the existing adaptive/mixed tests
  without touching weights, outputs, or unsupported fields.

## Exactness
Only scheduler bookkeeping changes (`scheduler.rs` `DecodeWindow::begin_step`
conditional and `ffi.rs` decode-step call sites). No model math, token
sampling, native weights, precision, protocol fields, or API surface changes.
`begin_step` still clears on discontinuity; cold progress/prefill guards are
unchanged.

## Independent validation
Run the patch on a private temp copy of `reference-wave8/control-plane` with
CPU 5, offline locked Cargo, one job, local temp target under 750 MiB. Run
baseline red and patched green tests, existing reset test, and scenario
metrics. No self-approval; independent review remains required.

## Future isolated hardware protocol
Not authorized in this task. If later approved on an isolated dev cluster,
run the same wave-8 schedule with fixed EMA/timing, compare cold prefill and
slowest-stream decode metrics plus greedy/sampled parity against an unpatched
replica on the same build, and report only measured hardware numbers.

## Retention and fallback experiment
Retain the minimal patch in `work/d67/d67_decode_window.patch` if all green
and existing tests pass. If any existing guard fails, revert (no shared source
is edited) and record the negative result. The patch is isolated and can be
dropped without touching `reference-wave8`.
