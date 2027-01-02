# D90 independent review plan: spec telemetry delivery honesty (F08 + F10)

## Role and inputs
- Department F independent preliminary reviewer. Read-only inputs: cycle brief, `combined_delta_vs_v8.patch`, `f08/f08_spec_telemetry.patch`, `f10/f10_delivery_honesty.patch`, `d84/hostile_test.cpp`, sibling `reference-v8/kernels`.
- Candidate = copy of reference-v8/kernels + combined delta + F08 + F10, under `work/d90/scratch/kernels`. Inputs untouched.
- CPU 4, one job, `ulimit -f 32768`, no hardware/network/agents/global edits/commits.
- Input SHA-256 recorded in `work/d90/input_checksums.sha256`.

## Current full path and cost (to confirm by reading)
- `SpecTelemetry` public API in `kernels/runtime/src/spec_telemetry.hpp`: per-step `begin_step_at` -> `begin_plan` -> `add_stream`/`complete_*` -> `finalize_step` -> `emit_aggregate_file` or `emit_aggregate_sink`.
- Delivery path: `OutputSink` (raw frame write/queue), aggregate serializer (`emit_aggregate_*`, `emit_one`), split aggregates (`summary` + `detail` chunks + `terminator`), diagnostic snapshot publish, periodic vs drain/terminal emission.
- Disabled telemetry must stay a pointer check; enabled step path must not gain allocation, locking, blocking I/O, or extra formatting on hot path; drain/stop may fail closed without changing hot path timing.

## Work to remove / review questions
- Identify truthfulness gaps in F10: any return value, diagnostic snapshot (`drain_ok`, `drain_written`), split census, or invalid/unverified census that still disagrees with bytes actually delivered.
- Determine the exact periodic vs terminal caller contract: what `emit_json(..., Periodic)`, `maybe_emit_periodic`, `emit_drain`, `emit_drain_queued`, `emit_aggregate_sink` promise, and whether a partial/missing terminator during a periodic call is a warning or must fail the call.
- Check endpoint transitions (`start_output_fd` active/inactive/post-final, validation failure, real restart, stop twice), descriptor ownership and dup aliases, socket saturation/send failures, accounting of first/last partial aggregate, drain idempotency, concurrent readers, protocol/frame validity, and absence of new hot path timing changes.

## Assumptions (to verify)
- Reference-v8 + combined delta + F08 + F10 is the intended candidate and applies cleanly (confirmed rc=0 for all three patches in scratch).
- Existing tests are frozen: never edit or weaken them. Any contradiction between an existing test and F10 must be resolved by the real caller contract, not by changing the test.
- `test_spec_telemetry_f10.cpp` and existing tests are deterministic under one CPU and bounded file size.

## Conditional end-to-end opportunity and counterargument
- Opportunity: F10's delivery honesty (fail-closed drain status, preserved sink/ledger on rejected restart, preserved refused/orphan census) enables downstream consumers to trust telemetry without losing per-step speculative detail.
- Counterargument: if F10 makes periodic emission fail or changes hot path behavior, it trades observability for a contract that callers cannot satisfy under normal socket backpressure. If "fail closed" conflicts with non-terminal periodic behavior, the fix is to separate periodic vs terminal verdicts, not to weaken honesty.

## Minimal disproof
- Compile and run existing `test_spec_telemetry` and `test_spec_telemetry_f10`, plus a blind bounded CPU regression (`work/d90/review_regression.cpp`) that exercises periodic vs terminal under socket saturation, refused/orphan accounting, restarts/aliases, drain idempotency, concurrent readers, and frame protocol validity. Failing assertions are the disproof.
- Also compile/run `d84/hostile_test.cpp` against the candidate to document which witnesses assert prior (buggy) behavior vs which still expose a defect.

## Exactness
- Telemetry must not alter model outputs, weights, precision, or inference behavior. Counts must be exact integer sums with saturating adds; delivery verdicts must be exact boolean AND of frame delivery outcomes; no lossy rounding.

## Independent validation
- Own blind regression at public API seam, deterministic controls for full delivery and forced saturation, checks against raw delivered frames; run under CPU 4, one job, bounded ulimit. Record exact commands and results in REPORT.md.
- Do not modify runner infrastructure or existing tests; candidate fixes are only proposals in REPORT.md.

## Future isolated hardware protocol (not run here)
- On isolated hardware, A/B measure disabled and enabled telemetry step latency and run a full delivery soak with socket backpressure; verify no hot path timing regression beyond noise and no missing/corrupt frames. No hardware in this review.

## Retention and fallback experiment
- Retain telemetry only if delivery can fail closed for terminal drain while preserving truthful periodic behavior and preserving descriptor/ledger on rejected restart without new hot path work. Fallback: keep F08-style census only if F10 cannot satisfy both terminal honesty and periodic contract; do not silently revert honesty checks.
