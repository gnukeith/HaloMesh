# D88 independent review plan: DecodeWindow gap accounting

## Scope and current path

Read-only review of the cumulative patch `cycle/b06/b06_decode_window.patch`
against stock `reference-wave8/control-plane/src/{ffi.rs,scheduler.rs}` (also
inspect `reference-wave8/kernels` for the real callback contract). Own outputs
only under `work/d88/`. No Cargo, no network, no commits.

Patch under test:
- `run_decode_batch`: calls `window.begin_step(step_id)` for every decode slot
  after `peek_step_id()` succeeds; commits via `record_if_active(step_id, ...)`.
- `run_mixed_batch`: calls `begin_step(self.next_step_id)` for every decode slot
  before the adaptive/non-adaptive branch; records after a successful step
  whenever the decoder is still nonterminal (no `cold.is_some()` guard).
- `DecodeWindow`: adds `last_ok`; `begin_step(step)` clears timestamps unless
  `last_ok + 1 == step`; `record()` sets `last_ok = self.step`.

## Cost / work to remove

Per decoder, `DecodeWindow` grows by one `u64` and reserves 400 `Instant`s
(6,400 B on this host) on first prepare. No extra per-step allocation or copy.
Nothing to remove inside scope except verifying there is no dead field:
`step` remains used by `record_if_active`/`record`, `last_ok` by `begin_step`.

## Assumptions

1. `next_step_id` starts at 1, every successful engine step increments it by
   exactly 1, and `peek_step_id()` refuses `u64::MAX`; failed staging, yield,
   peek error and failed engine calls do not increment it.
2. A decoder is nonterminal after `apply_track(is_decode=true)` iff its slot
   produced at least one sink-accepted token and did not hit final/length/error;
   zero tokens, sink backpressure, range overflow and final/length are terminal.
3. Production `window.record()` is called only for slots that are in the same
   `decode_indices` prepared by `begin_step` in that successful step, and
   `record()` only advances `last_ok` to the step id just completed.
4. `HM_STEP_MAX_SLOTS = 256`; mixed reserves slot 0 so decode slots cap at 255,
   pure decode caps at 256; extra decoders miss those completed steps.

## Conditional end-to-end opportunity and counterargument

If every successful nonterminal pure/mixed/cold decode step is counted and any
completed step missed by a decoder clears stale timestamps, the adaptive cold
grant sees an honest 10 s window per stream and cannot be hidden by abandoned
preparations or unrelated cancel/prefill steps. Counterargument: clearing all
history on a miss is aggressive; a sequence temporarily excluded by the slot
cap or interleaved with a cancel/prefill can lose 400 timestamps and fall back
to pace-limited 25 ms/token grants. That is the stated contract (conservative
toward the floor), not a speed win by itself.

## Minimal disproof

Exhaustive/model test and an integration-flow harness that extracts the real
`DecodeWindow`, `MixedBudget`, `BatchSinkCtx`, `batch_token_callback`,
`apply_track`, `commit_slot_emitted`, `adaptive_chunk`, `choose_prefill`,
`select_adaptive_primary`, `run_decode_batch` and `run_mixed_batch` from the
patched sources, drives a mock engine that emits real `HmTokenEvent`s, and
checks against a contract ledger written from the brief:
- all successful nonterminal pure / adaptive-mixed / non-adaptive-mixed / yield
  steps recorded exactly once with the step's accepted tokens;
- abandoned staging and retries are idempotent; no engine call means no advance;
- any completed step missed by a decoder (standalone cancel, solo prefill,
  slot-cap exclusion, engine step for another batch) clears history on the next
  prepare, even if that prepare is itself abandoned/retried;
- terminal outcomes (final, length, sink backpressure, zero output, position
  overflow) never record and never advance `last_ok`;
- callback protocol rejection fails the whole step (engine returns protocol
  error per `kernels/runtime/src/forward.cpp`) and records nothing;
- parked/resume starts a fresh window; `u64::MAX` boundary does not overflow.

A b06 failure (or a stock/d67 pass on a case b06 should fix) is a blocking
finding. Also run the stock scheduler window tests against b06 excerpts to
check no regression.

## Exactness

No numeric/model math is changed. Contract is exact discrete step accounting;
timestamps only feed existing `slack`/`grant`. No randomness, no sampling
change, no weight/precision change.

## Independent validation

`rustc --test --edition 2024 -Dwarnings`, single job, `taskset -c 5`, scratch
under `work/d88/`, <=512 MiB working set. Compare b06 to stock and d67 on the
same tests; show b06 green and stock/d67 red where the contract requires.

## Future isolated hardware protocol

Not applicable to this CPU-only review. If the final patch ships, validate on
hardware under the existing four-dimensional contract (TTFT cold/warm/queued,
decode solo/concurrent/slowest-stream/p99, cold prefill, exact greedy/sampled
parity) and verify window length/distribution on real mixed traces.

## Retention and fallback

Keep if independent tests pass with no unresolved correctness finding; flag any
limitations (e.g. aggressive full clear on miss, missing `record_if_active`
gate in mixed commit, cost of 6.4 KB/decoder). Fallback to d67 only if b06
regresses a required contract case; d67 already has the abandoned-preparation
gap defect, so fallback would require a different fix.
