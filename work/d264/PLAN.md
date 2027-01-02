# D264 plan — separate parked-user expiry from active service

Development test study only. L2 deterministic integer replay plus an additive
source-derived Rust test module for coordinator B. No Rust/Cargo build, no
runtime/source change, no network, service, target, commit or approval. Owner
lock 8, one job; all Python execution under
`flock -x .../cycle/limits/8 taskset -c 8`.

## Decision

The d221c 8192-token `NoGap` failures on H, D172 and D221B occur when the parked
15-token helper's 60-second session TTL expires during otherwise healthy active
decode. The old fixture treats `NoGap` as "parked entry exists forever", so its
`held` assertion fires at the first loop top whose time reaches
`parked_at(10,000 us) + 60,000,000 us = 60,010,000 us`. That is an expired
request, not a scheduler failure. The worker loop order (orphan flush before
`expire_parked`, expiry enqueue, next loop-top flush) is unchanged and must not
be confused with early `PurgeUser` (same-loop flush) or with extending the
timeout.

## Inputs (all accessible; hashes bound in `inputs.sha256`)

- `Q/d221c` manifest + `check.sh`, `coord.log`, `d221_policy.patch`,
  `d221_test.rs`, `rust_gen.py` (`manifest.sha256` verifies).
- `Q/d221` manifest + `supplement.sha256` (`d221_test.rs` verifies).
- `Q/b-worker` manifest (`PLAN.md` absent from directory, listed in manifest;
  all other entries verify; same note as d221 REPORT).
- `H/src/ffi.rs`, `H/src/scheduler.rs` via brief alias
  `H = ../reference-v8/control-plane`; pinned hashes match b-worker `H.sha256`.
  Literal `Q/H/src/ffi.rs` does not exist; the alias path is the intended input.

## Hypothesis vs rival

- H1 (test-expectation expiry): old `NoGap` lease assertion fails at the first
  eligible loop top after 60,010,000 us; active decoder service, rolling 10 s
  windows, cold progress/deadline decisions and final completions are unchanged
  except for the real 25 ms orphan-cancel step that the old panic prevented.
- Rival R1 (scheduler failure): expiry changes active grants, deadlines,
  rolling-window floor, 399 cancellation or first cold progress; or the parked
  lease release happens before/after a different event than source order.
- Falsifier: any mismatch between the independent event model and (a) all 12
  passing d221c purge/expiry rows in `coord.log`, (b) the first failing NoGap
  step/start/end for each arm, or (c) source-ordered event trace (purge vs
  expiry enqueue/flush/slot/lease/step ids). Also, any boundary test that
  releases the parked lease at age < 60 s or retains it at age >= 60 s, or any
  repeated-lease control that drops an active/shared lease.

## Work

1. `model.py`: independent source-derived integer event model for H, D172 and
   D221B (d221c patch) of the d221c four-job fixture, including worker loop-top
   order, purge control timing from the mock straddle, 1 s expiry, 60 s TTL
   expiry, orphan enqueue/flush step/slot, lease lifetime, parked completion
   time, decoder/cold deadlines, true rolling 10 s audit, 399 cancellation and
   first cold progress. Validate all passing rows and old failure stops.
2. `d264_test.rs`: additive Rust module (`mod d264`) for coordinator, leaving
   old d221c tests byte-unmodified. It models/asserts the same event order with
   the real `EngineWorker`, adds positive boundary just under/over 60 s and
   repeated-lease negative controls, and distinguishes an expired parked request
   from active service failure. No runtime/source change, no timeout extension.
3. `REPORT.md` + `manifest.sha256`: evidence, commands, expected vs observed,
   cost/uncertainty, gaps, integration and named next test.

## Evidence level

L2 deterministic integer model and static Rust review; L0 for uncompiled Rust.
No L3 host timing, hardware, native weights or performance claim.
