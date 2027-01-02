# PLAN — D275 · Prevent a short cached join from displacing an admitted decoder

[Local workflow details omitted.]
Inputs read-only: `Q/d251b-ready`, `Q/d251` (+ `supplement.sha256`), `Q/d232c`, `Q/mb8`,
`Q/b-worker`, `H = ../reference-v8/control-plane` (`src/ffi.rs`, `scheduler.rs`, `session.rs`).
All referenced manifests verified OK at outset; no missing input. `limits/7` present.
Evidence is dev-CPU only: independent deterministic integer calendar (L2) + additive Rust tests
for coordinator (L0 here). No hardware, network, model, service, target or real payload.

## Decision under test
At the genuine H+MB8 worker schedule (turn-1 session parked, 8 cold 409,600-row streams;
cohort final grants at steps 793..800; 7 held completions + last cold remaining 4,096 at cohort
call 799), a returned 932-token stream with 768 attached prefix tokens (`total = 164`) arrives.
MB8 releases the 7 held rows because the join is non-cold, `choose_prefill` picks the short join
(`164 <= SHORT_PREFILL`) over the admitted cold row, the mixed gate refuses, and the last cold
row is terminally deadline-denied. Question: can the short join be held only at a legal capacity
boundary with the smallest production change, or does reaching the goal require another resource?

## Hypothesis / rival
- Hypothesis A: holding the short cached join at an existing legal capacity boundary (worker
  `max_batch_seqs` or scheduler `max_seqs`) prevents displacement without changing prior cohort,
  deadlines, queued wait accounting or target step-id RNG.
- Rival B: at default capacity (`max_batch_seqs = 64`, `max_seqs = 256`, ample KV budget) active
  length is 8 (9 with join), far below every existing capacity boundary; no existing boundary
  defers the join. Lowering `max_batch_seqs` to 8 is legal but globally cuts capacity 8x and makes
  an 8192-token generation block the join for ~8191 decode steps. Avoiding both displacement and
  that wait needs another resource (explicit admission reservation/deferral policy).
- Strongest competitor: moving the refusal to the client side (`max_seqs` boundary returns
  `SchedulerError::Capacity`) or resetting `AdmissionLease::admitted_at` to hide queued wait.
  Both are rejected by the brief; tests must distinguish client refusal from preempted member and
  must expose queued wait without resetting time.

## Falsifier
Any of: cohort member denied/cancelled when not cancelled; a deadline/progress timestamp changed;
cohort emitted token step-ids (RNG seed) differ from MB8 control; queued wait not recorded or
reset; duplicate/missing completion or lease/prefix release; hidden extra engine step; or a legal
capacity boundary that already holds the join at default capacity.

## Artifacts (in this folder)
- `calendar.py` + `run.sh`: independent deterministic integer model of H+MB8 worker, calibrated to
  genuine d232c (`short` arrival emit step 857 / completion 858) and d251b logs; scenarios for
  default capacity, `max_batch_seqs=8`, scheduler `max_seqs=9`, nonprefix newcomer, cancel/expiry,
  8192-token generation, poisoned idle, and rejected mutants (time reset / moved refusal).
- `d275-test.patch`: additive integration tests (`tests/d275_short_join.rs`) for coordinator
  compile; no production source edit.
- `REPORT.md`, `manifest.sha256`, `calendar.out`, `hashes.txt`.

## Command
`bash run.sh` (wraps `flock -x .../limits/7 taskset -c 7`, `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=$PWD`). No Rust/Cargo build or run in this lane.

## Next named consumer
Coordinator B: verify manifest, run the additive Rust tests in the private H+MB8 fixture, compare
outcomes/first-visible/step-id/queued-wait with `calendar.out`, and decide whether to add the
named admission-reservation resource or accept the `max_batch_seqs` capacity trade-off.
