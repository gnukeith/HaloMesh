# D67 DecodeWindow accounting across mixed and pure decode

Local mock-scheduler study on CPU 5 only. Inspected the D57 red witness in
`/tmp/hm-delivery-study.CoKUaGGX/review/cycle/d57/rust/d57_red_window_gap.rs`
and the read-only reference-wave8 control plane. No production source, shared
inputs, hardware, network, agents, commits, or approvals were used. No speed
claim.

## 1. Intended accounting

`DecodeWindow` is a per-session ring of the last 400 committed decode token
timestamps plus the step id that last owned it. `MixedBudget::grant` uses it to
hold the 10 s / 400-token per-session floor. The intended contract is:

- Every decode step (pure decode or mixed decode) begins the window with that
  actual engine `step_id` and records the committed tokens from a still
  non-terminal session.
- Consecutive step ids preserve history across mixed-to-pure and
  pure-to-mixed transitions.
- A real step-id discontinuity (cancel transport step, excluded batch, lost
  step) still clears history, matching the existing
  `adaptive_history_resets_after_a_pure_step_and_rejects_overflow` contract.
- `begin_step` for the step already begun is idempotent: `run_mixed_batch`
  pre-begins a step before the adaptive grant, may yield into
  `run_decode_batch` on the same step id, and a failed prefill stage does not
  consume `next_step_id`.
- A sequence still records only when `terminal.is_none()` after the step,
  matching the existing mixed accounting condition.

## 2. Patch (isolated, 53-line patch artifact)

`d67_decode_window.patch` against read-only reference-wave8 source
(`ffi.rs` SHA256 `f1dc4ff072cbd9303dfd8a8c9d7fe11e43bd46aa3d268cb1cec582355290985b`,
`scheduler.rs` SHA256 `7f115609e94dd11e87c0b2a1aec3838d22efe4dac5cfae27856ee18e78baf0e9`):

1. `run_decode_batch`: call `window.begin_step(step_id)` for every decode slot
   after `peek_step_id` succeeds, before the engine step. The existing
   `record_if_active(step_id, ...)` then records the real pure-decode tokens
   instead of no-oping.
2. `run_mixed_batch`: call `begin_step(self.next_step_id)` for decode slots
   before both adaptive and non-adaptive mixed branches, and record decoded
   tokens regardless of whether a cold primary exists (`cold.is_none()` no
   longer drops service).
3. `DecodeWindow::begin_step`: same-step re-entry does not clear the ring
   (`self.step != step && self.step.checked_add(1) != Some(step)`). True gaps
   still clear.

Unchanged: weights, precision, token sampling, protocol/ABI fields, admission,
cold eligibility, progress refresh, prefill minimum guard, `MixedBudget::grant`
math, retry/yield logic, and all existing tests.

## 3. Verification command and results

Command run after the last edit:

```
bash work/d67/run_d67.sh all
```

The runner verifies both reference SHA256 values, copies the control plane to
a private temp directory, injects only test read accessors
(`test_step`/`test_entries`) into `DecodeWindow`, uses a local temp Cargo home
and target, one compiler job, `taskset -c 5`, `cargo test --offline --locked
--lib`, and removes its temp directory on exit.

Final observed results:

- Disposable target: **464,770,307 bytes** (limit 786,432,000 bytes = 750 MiB).
- Unpatched baseline `d67_`: **2 passed; 8 failed** (expected red). Original
  regression failure: `pure decode step did not advance window step` at the
  mixed-to-pure assertion.
- Patched `d67_`: **10 passed; 0 failed**.
- Patched existing `adaptive_`: **24 passed; 0 failed** (includes the existing
  window reset test and both existing pure-decode yield recovery tests).
- Patched full control-plane lib: **133 passed; 0 failed** (including 123
  pre-existing tests plus 10 injected D67 tests).

## 4. Regression tests kept (under actual mock scheduler)

- Original regression mixed-to-pure:
  `d67_original_mixed_to_pure_records_decode_window`.
- Multiple sessions / per-session token counts:
  `d67_pure_to_mixed_preserves_per_session_history`.
- Reset and idempotence:
  `d67_step_gap_resets_window_and_same_step_is_idempotent` plus existing
  `adaptive_history_resets_after_a_pure_step_and_rejects_overflow`.
- Late join (new cold prompt and new decoder):
  `d67_late_join_preserves_existing_history_and_starts_new_window`.
- Partial final prefill and pure transition:
  `d67_partial_final_prefill_transitions_to_pure_decode`.
- Decode end/terminal no-record and no bleed:
  `d67_terminal_decode_step_does_not_record_or_bleed`.
- Cancellation and failed stage/decode step:
  `d67_cancellation_and_failed_stage_keep_other_sessions_consistent`.
- Mixed-yield double begin same step:
  `d67_mixed_yield_reuses_step_without_reset`.
- Non-adaptive mixed (cold `None`) to pure:
  `d67_nonadaptive_mixed_records_and_carries_to_pure`.
- Quantified decision scenario: `d67_scenario_decision_metrics`.

## 5. Quantified decision differences (mock scheduler, zero-delay mock)

Both scenarios drive the actual `EngineWorker::run_mixed_batch` /
`run_decode_batch` with `D67Mock`, pinning warm EMA (10 ms decode, 250 us/row,
1 token/step) before each decision. 400 pure/mixed steps fill or expose the
per-session ring; then a 5,680-token cold prefill is scheduled with normal
`tool_reserved = true`.

| Scenario | Metric | Unpatched | Patched | Change |
|---|---|---:|---:|---|
| A pure decode (400) then mixed | window step / entries before cold | 0 / 0 | 400 / 400 | pure tokens now counted |
| A | first mixed grant rows | 51 | 390 | +339 rows (7.65x) |
| A | mixed steps to finish 5,680 cold rows | 114 | 15 | 99 fewer steps |
| B mixed (400) then pure (5) then mixed | window step after pure | 400 | 405 | pure steps now advance |
| B | first mixed grant rows | 51 | 390 | +339 rows (7.65x) |
| B | mixed steps to finish 5,680 cold rows | 114 | 15 | 99 fewer steps |

Both sides received all 5,680 rows and completed the synthetic prefill. The
difference is scheduler decisions in the mock; it is not a hardware speed
measurement. The 390-row first grant is capped by the cold request's
`tool_reserved` tool cap (110 ms limit), not the 512-row chunk cap.

## 6. Checksums and artifacts

Relative to `work/d67/`:

- `PLAN.md` SHA256 `46a06ec9641321a479d07cdb47ea6524dab60fd6b10370d4c2a7fd8ead59c629`
- `d67_decode_window.patch` SHA256 `b99c9d01f757203293c43d231199aafe08197d9db553bc6e51d719183a5bbd36`
- `rust/d67_tests.rs` SHA256 `1c5a529a99558fa63ddb9a9350c9bf51b573775b034fa393a95ebe50ffff65c9`
- `rust/d67_scenario.rs` SHA256 `b661a30ed429cd3e2ab7d9396beb79b76d5a6f188335fc1250c8e0dcdc5dd282`
- `run_d67.sh` SHA256 `4cd4809e89cd3104e8c7b5e01fdb9341592b04ab56c46180075728cac0ead99c`

Read-only reference-wave8 source checksums rechecked unchanged after runs:
`ffi.rs` `f1dc4ff072cbd9303dfd8a8c9d7fe11e43bd46aa3d268cb1cec582355290985b`,
`scheduler.rs` `7f115609e94dd11e87c0b2a1aec3838d22efe4dac5cfae27856ee18e78baf0e9`.

## 7. Limitations and negative findings

- No hardware, wall-clock, GPU, native model, concurrency, sampler, or token
  parity measurement. Scenario rows-to-completion differences are synthetic
  mock decisions only.
- Pure-decode tracking reserves the existing 400-entry `DecodeWindow` ring on
  first decode step for each active sequence (about 6.4 KB per active
  sequence), including pure-only sessions.
- A failed prefill stage leaves the pre-begun `step_id` in the window with no
  record; idempotent `begin_step` lets the retry on the same id record normally.
  A true cancel transport step still creates the step-id gap that clears the
  ring, as the existing contract expects.
- No independent review or approval was performed. Independent review
  (including independent reviewer where reachable) remains required; no self-approval.
