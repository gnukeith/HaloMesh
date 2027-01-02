# PLAN — D288 · Explain the short-join timing discrepancies at 799

[Local workflow details omitted.]
Read-only inputs: `Q/d275-ready` (compiled D275 test log + MB8 patch + H hashes),
`Q/d275/calendar.py`, `Q/d232c`, `Q/d251`, `H/src/{ffi,scheduler,session,prefix}.rs`.
All referenced manifests/hashes verified OK at outset; no missing input. No Cargo/Rust build.
Evidence is source-trace + independent deterministic integer reproduction (L2) + additive Rust
instrumentation file for coordinator (L0 here). No KV changes (D287 owns memory).

## Decision under test
Explain the three real compiled D275 failures against the D275 calendar at the 799 cohort call:
1. `d275_8192_token_generation_capacity_wait_is_recorded`: returning stream `first_visible_batch`
   was `None` (calendar expected `Some(814)` for seq_id 1).
2. `d275_legal_capacity_boundary_holds_short_join_and_preserves_cohort`: returning `done_batch`
   was 809 (calendar expected 808).
3. `d275_nonprefix_newcomer_control_and_capacity_boundary`: newcomer `done_batch` was 881
   (calendar expected 869).
Also record the 3413422 `kv_used` failures as memory-accounting/test-ordering, not event ordering.

## Hypothesis / rival
- H1 (event ordering): the D275 mock emits turn-1 tokens 1000..1003, but the returning prompt's
  first 768 tokens are 7000..7767 (positions 764..767 are 7764..7767). `EngineWorker::parked_matches`
  hashes `input_tokens[..768]` against `ParkedSeq.state_hash` built from input + emitted tokens
  (`note_emitted`). The hash mismatches, so `admit_pending` rejects resume, pushes an orphan cancel
  for seq_id 1, assigns the returning stream a new seq_id, and the worker flushes that orphan as a
  standalone cancel step before dispatch. Calendar assumes resume by length only.
- H2 (refusal): gate-induced wall-clock EMA changes `MixedBudget::grant` and refuses a join where
  the calendar's fixed constants refuse too, or where they differ. Test whether refusal timing is
  sensitive to EMA; report first different grant either way.
- Rival: a production H+MB8 event-ordering bug independent of the mock token fixture. Rejected if
  changing only the fixture's returning prefix tokens to the emitted tokens makes the sequence match
  the calendar's resume/ordering model.

## Falsifier
Any of: the observed real-Rust batches are not reproduced by the actual worker sequence with the
hash-mismatch path; a first different grant/decision cannot be tied to a specific source line;
changing only the returning prefix tokens in an isolated fixture does not restore seq_id 1 resume
and the calendar-expected timing; an unreported non-fitting join can be deferred without deadline
or active-session loss; or the 8192-token cancellation case loses an active stream.

## Artifacts (in this folder)
- `repro.py`: independent integer event model of actual H+MB8 worker loop, calibrated to
  `d275-ready/coord.log`, with event-level diff and negative controls (one-step shift, 8192-token
  cancellation). Copy of `d275/calendar.py` is read-only reference; original remains unmodified.
- `d288_instrument.rs`: separate additive Rust instrumentation test for coordinator (no raw
  identifiers/content; arrivals relative to worker step, stream class, grant counts, decisions,
  timestamps, completions), plus session-prefix negative/edge controls.
- `REPORT.md`, `manifest.sha256`, outputs.

## Command
`bash run.sh` (locks `limits/2`, `taskset -c 2`, `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=$PWD`). No Cargo.

## Next named consumer
Coordinator B: verify manifest, run `repro.py` diff and compile/run `d288_instrument.rs` on private
H+MB8, and decide whether to fix D275 fixture prefix tokens or add an admission-deferral resource.
