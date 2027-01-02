# PLAN — D232 · Challenge cohort reservations under a new arrival after first emission

Scope: test-only delta for H + MB8 (`reference-v8/control-plane/src/ffi.rs` + `mb8-cohort-finish.patch`), an independently executed integer oracle, and a negative mutant that disables one release guard. Owner `work/d232`, lock 0, one job. No Rust/Cargo build in this lane; coordinator B compiles the Rust delta. No production edits, no commits, no network, no hardware.

## Inputs checked first
- `Q/mb8` manifest: OK. `Q/b-worker` manifest: **FAILED**, missing `PLAN.md` in pinned `b-worker`; all eight other listed files checked OK individually. Recorded, not repaired. `H.sha256` and `Q.sha256`: OK.
- `H` and `V` exist and are readable. `limits/0` exists.
- Missing input affects only the prior `b-worker` packet's PLAN, not the assigned `mb8`/H/V analysis.

## Current full path / cost (source-traced)
- H `EngineWorker::run` admits jobs at top of each loop, then dispatches pure prefill, mixed prefill+decode, or decode.
- MB8 adds `planned_chunk`, `cohort_finish_reserved`, `release_finished_cohort`, `choose_prefill_reserved`, and defers `prefill_done` on the final pure chunk while at least two cold pure prompts remain.
- For eight 409,600-row cold prompts the reserved pure phase ends with final grants at batches 793..800, each emitting token 0 while the sequence stays out of the decoder set.
- The possible transition points are admission, cancellation/terminal drain, parked expiry/purge/orphan flush, `release_finished_cohort` at `run_prefill_batch` entry, `choose_prefill_reserved`, and the three batch dispatchers.
- A new arrival in batches 793..800 changes `cohort_finish_reserved`: short/non-cold/YOCO rows can disable it and release held rows into mixed; fresh cold keeps it true and extends the pure phase; a cancelling request may be rejected before admission or cancel an active row.
- `release_finished_cohort` has three guards: no held rows -> no-op; `rows_left && cohort_finish_reserved` -> wait; otherwise release held rows. The candidate negative mutant removes the middle wait guard.

## Work to remove / not change
- Do not edit H, V, Q/mb8, Q/b-worker, Cargo files, or existing MB8 test assertions (including the known 900th-call mock abort in `mb8_truncated_observation_never_reports_a_deadline_refusal`).
- The Rust delta appends only test code after the MB8 fixture; no production path added.

## Hypothesis and counterargument
- Hypothesis: MB8's release guard is safe at the pure->mixed boundary only if the test records every staged row, grant, cancellation, completion, delay, and rejection; short/non-cold arrivals must release the held row immediately (no deadline extension), while fresh cold arrivals must retain it and serve all rows at extra delay.
- Counterargument: fresh cold arrivals extend the held row's decoder entry by 100 engine calls (99 pure chunks for the new cold prompt plus one extra final grant), which is a real service delay and can be repeated indefinitely. The test reports that extension rather than hiding it.
- YOCO state disables the reserve; a new job cannot acquire `prefill_yoco` at the 793..800 boundary while a held row exists, so YOCO is tested at the release-predicate/transition seam with a `prefill_yoco` row and by asserting final-chunk late flags.
- No timing claim: all step counts use the synchronous mock and fixed request chunk sizes; EMA-dependent chunks are avoided by `prefill_chunk = 16` and default mixed-gate floor rejection.

## Minimal falsifier
- Positive: for each scheduled arrival case, every prompt row is staged exactly once in strict offset order, no `(seq, pos, count)` prefill grant repeats, every job gets exactly one completion callback, every required outcome/delay/rejection is reported, and no admission/reporting check is removed.
- Falsifier: any duplicate/missing staged row, replayed grant, duplicate/missing callback, changed deadline/progress timestamp, unexpected outcome, or a negative mutant that still passes.
- Negative mutant: change `release_finished_cohort`'s `if rows_left && Self::cohort_finish_reserved(active) { return false; }` guard so held rows release while rows remain; the oracle and Rust delta must show the resulting early release/rejections.

## Exactness / validation
- All model arithmetic is integer steps/rows; no floats, no rate inference, no hardware claims.
- Oracle runs under `flock -x .../limits/0 taskset -c 0` with `ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, TMPDIR=work/d232, and outputs deterministic expected schedules.
- Rust delta is statically checked by reading against pinned H+MB8 (no Cargo allowed here); coordinator B compiles and runs only the named `d232_` tests, then compares observed output with oracle/REPORT.
- Edge coverage: mixed (short and non-cold arrivals), fresh cold, YOCO release predicate, cancelling arrival before/after held row, purge parked + active/empty cohort, expiry boundary + orphan cancel, release guard matrix, empty cohort.
- Report statuses separately: source-level L1/L2 oracle executed; Rust L0 until coordinator compiles.

## Future isolated hardware protocol (not run here)
Coordinator/dev machine only, offline locked one-job Cargo test after clean patch application, with no hardware/service access. A real hardware protocol would replay the same arrivals against native engine steps and measure first-token-to-next-token delay, refusal count, staged row count, and completion duplicates; not authorized here.

## Retention / fallback
- Keep `oracle.py`, `results.txt`, `mutant_release.patch`, `d232-test.patch`, `REPORT.md`, and hashes in `work/d232`.
- Fallback if the Rust delta cannot compile: coordinator keeps MB8 unchanged and uses the executed oracle + mutant as the falsifier; do not weaken assertions or edit existing tests.
