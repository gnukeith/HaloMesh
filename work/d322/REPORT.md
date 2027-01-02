# D322 REPORT: bind reservation expiry and restart to the actual idle clock

Status: **L2 deterministic integer model executed green**, **L3 independent host
condvar/steady_clock probe executed green**, **static Rust parse/format and
source extraction checks green**, **L0 for compiled/running Rust** (no Cargo or
rustc in this lane; coordinator builds). No production, pinned-input or D297
edit; no commit, approval, hardware, network, target or speed claim. Owner
`work/d322` only, lock/core 4, one job.

## 1. Inputs checked at outset (all accessible; none missing)

Verified from `Q` with `sha256sum -c --quiet` (bindings in `inputs.sha256`):
`Q/d297`, `Q/d258-ready`, `Q/d251b-ready`, `Q/d264`, `Q/d275-ready`,
`Q/d301`, `Q/d288`, `Q/b-worker`, and `../pinned/b21/manifest.sha256` plus its
base/candidate ffi. H alias `../../reference-v8/control-plane`:

- `src/ffi.rs` `f4f334933201e6c261fdf951282232e2d1381b189e49fce6bee4462a5baaa334`
- `src/scheduler.rs` `6cd7099d7885cbf0008ecb118cc724d6edc07966b398ea183f890783d1d0ce41`
- `src/session.rs` `4883b5e06d577f95a23fffa6d5e41c129282362efaf8ce8f03f9e43c1060ffc1`
- `src/prefix.rs` `f8a27cb09313b4d8882889fc6186a5fee2928d52804b4a85e237d2c2f2f4ac75`

Pinned B21 candidate ffi `26bf172a3728bf9722e149edf8118ea8d709f0d42204bb937bde0c2960eb50f2`
adds exactly the 3-line orphan guard before the idle wait. D301 patch
`642ee40a...9f05` adds `deferred`, `should_defer_newcomer`, `release_deferred`
and calls `release_deferred` before the active-empty branch. D297
`coordinator_fixed.rs` `7e676c9e...c53d` preserves the test-only `Job: Debug`
correction (`assert!(queue.push(..).is_ok())`, not `.expect`); this lane did not
edit it or the original D297 test.

## 2. Decision and falsifier

Decision: on the real `Scheduler + FfiBackend + EngineWorker` loop (mock FFI
only), bind parked-reservation expiry and idle restart to the actual host idle
clock, and pin the interaction with D301 held prefill reservations.

Hypothesis: H (no guard) strands the final orphan in `wait(None)` after idle
expiry (red). B21/D258-guarded candidate flushes one cancel before sleeping
(green). Idle timeout is `min(session_ttl, 1s)` per wait, so TTL > 1 s polls at
1 s (not due) and expires overdue on the next poll at 2 s. On H+MB8+D301 a
deferred short reservation keeps its slot/lease across T1 expiry, a same-tick
job, stale timestamps and partial cancellation, and never deadlines the cohort.

Falsifier: any idle test passes on unchanged H; a guarded candidate emits zero
or duplicate final-orphan cancel, wrong seq/pos, or leaks the parked lease; a
deferred reservation expires, loses its lease/slot, deadlines, or releases
another owner's lease on partial cancel; same-tick admission resumes expired
state or precedes the orphan cancel; due/overdue or stale timestamps change
expiry count/position; or the extracted clock/wait model disagrees with source
order or the host probe.

## 3. Artifacts and reproduce command

All in `work/d322/`:

- `d322_reservation_idle_clock.rs`: additive standalone integration test,
  real Scheduler/FfiBackend/EngineWorker, synchronous mock FFI, no model/GPU/
  network/private fields. 5 tests, formatted (`rustfmt --edition 2024 --check`
  rc 0). No `#[ignore]`, `#[allow]`, virtual-clock substitution or `d297_now`.
- `model.py` scenarios live in `scenarios.py` + unchanged local copy
  `d301_model.py` (`b1fb25e5...6b87`). Calibrates D301 baseline (H+MB8
  default64 R=816 cold8=deadline; capacity8 R=809) and prints exact D322
  expectations plus idle poll schedule and H/B21 orphan-flush control.
- `extract_clock.py`: verifies hashes, extracts EngineWorker vs JobQueue clock
  sites, idle timeout expression, B21 guard, D301 release point and static test
  properties. Output `extract.out`.
- `host_clock_probe.cpp`: independent C++/pthread/steady_clock probe mirroring
  `wait_until_work_or_closed(Some(min(ttl,1s)))`. Output `host_clock_probe.out`.
- `run.sh`, `run.log`, `run_time.txt`, `scenarios.out`, `inputs.sha256`,
  `manifest.sha256`.

Command (locks `limits/4`, taskset core 4, ulimit/TMPDIR; no Cargo):

```bash
cd work/d322
bash run.sh
```

Observed: `D322 RUN OK`, exit 0. Cost 2.76 s wall, 0.45 s user, 0.05 s sys,
181276 KiB max RSS (mostly g++ probe build); under 650 MiB / 64 MiB scratch
limits (host probe binary removed after run).

## 4. Which clock and wait timeout wakes the real loop

`extract.out` (source-verified, `extract_clock.py` rc 0):

- `EngineWorker` has 7 `Instant::now` and 1 `started.elapsed()` sites, the only
  sites D297's generator substitutes with `d297_now`. D322 uses no virtual
  clock: the integrated test runs the actual Scheduler/FfiBackend/EngineWorker.
- `JobQueue::wait_until_work_or_closed` is outside `EngineWorker` and uses host
  `Instant::now() + duration`, `Condvar::wait_timeout(state, deadline - now)`
  and `wait.timed_out()` in a loop. It is never substituted by D297.
- Idle branch: `let timeout = if self.parked.is_empty() { None } else {
  Some(self.session_ttl.min(Duration::from_secs(1))) };`
  then `wait_until_work_or_closed(timeout)`.
- Consequence: TTL <= 1 s wakes at the TTL poll (due); TTL > 1 s wakes at 1 s
  (not due), then waits another 1 s and expires overdue at 2 s. The default
  300 s TTL therefore can expire up to ~1 s past its deadline while idle.
- B21 guard: `if !self.orphan_cancels.is_empty() { continue; }` before the
  timeout/wait. Without it, expiry after the loop-top flush pushes an orphan
  after `expire_parked`, active/parked become empty, and H blocks in `wait(None)`
  with the cancel stranded. With it, the loop restarts and flushes one cancel
  before sleeping.
- D301 patch inserts `Self::release_deferred(&mut active);` before
  `if active.is_empty()`; active deferred reservations hold their lease/slot
  and are not parked, so parked TTL expiry cannot drop them.

Independent L3 host probe (C++ std::condition_variable + steady_clock, not Rust
execution; `host_clock_probe.out`):

```
due_120ms elapsed_ms=120.068 closed=0
poll_ttl_1200ms first_poll_ms=1000.059 second_poll_ms=2000.117 overdue_ms=800.117 closed=00
notify_before_deadline elapsed_ms=40.167
same_tick_notify elapsed_ms=95.102
overdue_zero_timeout elapsed_ms=0.000 closed=0
D322 HOST CLOCK PROBE OK
```

## 5. Integrated Rust tests and exact expected results

Model (`scenarios.py`, rc 0) and test assertions agree on:

1. `d322_idle_clock_due_expiry_wakes` (TTL 250 ms, no cohort)
   - T1 prompt 4, max_tokens 1 parks after batch 1; lease running=1,
     kv=ACTIVE_SEQ_STATE_BYTES held. No cancel at 50 ms. Idle timed wait wakes at
     ~250 ms, releases lease/KV, emits one CANCEL seq1 pos4 (batch 2).
   - Fresh user job (prompt 2, max_tokens 1) then gets seq2, PREFILL batch 3,
     completes Length 1, final CANCEL seq2 pos2 batch 4; cancel seq1 precedes
     fresh prefill; purge leaves running=0, kv=0. Expected H red (cancel
     timeout), B21/D258 green.
2. `d322_idle_clock_poll_misses_due_then_expires_overdue` (TTL 1100 ms)
   - Model polls `[(1_000_000 us, not due, -100_000), (2_000_000 us, due,
     +900_000)]`. No cancel at 1250 ms (>TTL) and running/KV still held; overdue
     cancel arrives at ~2 s (assert elapsed >= 1800 ms), seq1 pos4 once, lease
     released; purge leaves 0/0. Expected H red, B21/D258 green.
3. `d322_held_prefill_reservation_expiry_same_tick_job` (H+MB8+D301, TTL 500 ms)
   - T1 parks at batch 4; 8 cold cohort jobs run; block at batch 803, sleep
     900 ms (overdue/stale T1), submit fixed-prefix R and short newcomer N at
     the same expiry tick, release; hold batch 804 for 600 ms to stale R/N
     active leases.
   - Expected: T1 expiry at loop top after batch 803 releases only T1 lease;
     orphan CANCEL seq1 pos767 at batch 805 once; R fresh seq10 deferred, first
     grant batch 806 pos768 count16 flags2 n_decode8; N fresh seq11 deferred,
     first grant batch 817 pos0 count16 flags2 n_decode1; cold 1..8 Length 2
     done 807; R Length 2 done 817 parked; N Length 2 done 882; cancels seq1
     at805, cold2..9 at807, N11 at882; no deadline; hold before/after both
     running=10 kv=10*ACTIVE; step snapshots 804/805/806/808 running
     10/10/10/2; batches=882; after purge running=0 kv=0.
4. `d322_cancel_deferred_short_reservation_partially`
   - Same fixture; cancel N during batch 804 hold after 600 ms stale hold.
   - Expected: N untouched deferred completes Err(Cancelled) done batch 805,
     never prefills (no seq11 grant), no engine cancel for seq11; only N lease
     released: step snapshots 804/805/806/808 running 10/10/9/1 (kv 9/1
     ACTIVE respectively); cold all Length 2 done807; R Length 2 seq10 done817
     parked; orphan seq1 cancel once at805; batches=817; after purge 0/0.
5. `d322_not_due_same_tick_job_resumes_parked_state`
   - Same fixture; sleep 100 ms (<TTL 500 ms), submit fixed-prefix R at batch
     803, no newcomer.
   - Expected: no T1 expiry, no seq1 cancel; R resumes seq1 (no FIRST_PREFILL,
     first grant batch 805 pos768 count16 flags0 n_decode8), deferred with
     adopted T1 lease; cold 1..8 Length 2 done806; R Length 2 done816 parked;
     step805 running=9 kv=9*ACTIVE; batches=816; after purge 0/0.

Expected arm matrix (source/model-derived, not executed here):

| test | H | B21 (H+guard) | H+MB8 | H+MB8+D301 | H+MB8+D301+D258 |
|---|---|---|---|---|---|
| idle due | RED | GREEN | RED | RED | GREEN |
| idle overdue | RED | GREEN | RED | RED | GREEN |
| held expiry/same-tick | not target | not target | RED | GREEN | GREEN |
| partial cancel | not target | not target | RED | GREEN | GREEN |
| not-due resume | not target | not target | RED | GREEN | GREEN |

H+MB8 baseline calibration from D301 model: default64 cold8 deadline, R seq10
done816; capacity8 R done809. D311 repeated replacements are intentionally out
of scope; no overlap with D311.

## 6. Negative and edge controls

- H/B21 idle orphan control: `scenarios.py` asserts H leaves 1 stranded orphan
  and 0 cancels while B21 flushes 1 cancel and 0 stranded; `extract_clock.py`
  confirms the 3-line guard exists only in B21 candidate.
- Due/overdue: 250 ms due poll vs 1100 ms poll missing due and expiring overdue;
  not-due 100 ms control retains and resumes T1 with no cancel.
- Stale timestamps: T1 `last_used` stale by 900 ms while active; R/N active
  leases held across 600 ms > TTL with running/KV unchanged.
- Partial releases: T1 expiry leaves 10 leases; N cancel drops 10 to 9; cold
  completion drops to 2 (held) or 1 (cancel); final purge 0/0. No duplicate
  cancel per seq; untouched deferred N emits no engine cancel.
- Same-tick ordering: expiry runs at loop top before admission; orphan cancel
  batch 805 precedes R first grant 806; expired T1 state never resumes.
- D301 model calibration controls (D288 compiled numbers 809/881/None and
  default64 cold8 deadline) rerun green.

## 7. Gaps, uncertainty, cost, coordinator integration

- Rust test is L0: not compiled/typechecked/run here by rule. Expected numbers
  come from the D301-calibrated integer model plus source trace; coordinator
  must compile/run and report any first failing assertion/batch without
  weakening assertions. Host probe is C++/pthread, not Rust std; Rust idle wait
  timings use generous bounds (50 ms early window, 200 ms lower / 2 s upper for
  250 ms TTL; 1800 ms lower / 3500 ms upper for 1100 ms TTL).
- Tests are synthetic short/cohort prompts, no native model, weights, HTTP,
  hardware, network or speed claim. Total Rust suite wall time expected roughly
  2.2 s for the two idle tests plus < 2 s controlled sleeps for cohort tests.
- D297 original test not edited; its `coordinator_fixed.rs` correction is
  preserved and checked by `extract_clock.py`. No pinned input was modified.

Coordinator integration in a private copy (never pinned input):

```bash
patch --batch --fuzz=0 -p1 < Q/d275-ready/mb8-cohort-finish.patch
patch --batch --fuzz=0 -p1 < Q/d301/d301-runtime-defer.patch
patch --batch --fuzz=0 -p1 < Q/d258-ready/d258-runtime-repair.patch
cp work/d322/d322_reservation_idle_clock.rs tests/
cargo test --offline --locked -j1 --test d322_reservation_idle_clock \
  -- --test-threads=1 --nocapture
```

Expected: all 5 tests green on H+MB8+D301+D258. For the idle-clock pair only,
the same test file on H must be red on both idle tests and on B21 green on both;
the cohort tests are not targeted at H/B21 without D301/MB8. Named next test:
run this file on the private candidate copy and report the exact first failing
assertion/batch (especially step snapshots 804/805/806/808 and done batches
807/817/882) before integrating; if green, pair with unchanged D258, D251, D275
and D301 suites on the same build.
