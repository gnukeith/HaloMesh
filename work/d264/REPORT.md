# D264 — separate parked-user expiry from active service

Development test study only. **L2 deterministic integer model + static L0 Rust
module for coordinator.** No Rust/Cargo build, no runtime/source edit, no
timeout extension, no network/service/target/commit/approval. Owner lock 8,
single job; every Python run used
`flock -x .../cycle/limits/8 taskset -c 8`.

## 1. Decision

The d221c 8192-token `NoGap` failures on H, D172 and D221B are **expired parked
requests, not scheduler failures**. The parked 15-token helper completes and
parks at `10,000 us` with `last_used = 10,000`. With the fixture's 60-second
session TTL, the first loop top with
`now - last_used >= 60,000,000` is `now >= 60,010,000 us`. At that loop top
`expire_parked()` drops the parked lease and enqueues an orphan cancel; because
`expire_parked()` runs **after** the loop-top orphan flush, the active step
runs once and the orphan cancel is flushed at the **next** loop top as a
standalone `CANCEL` step (`slot 0`, `seq 1`, `pos 15`, width 1).

The old `NoGap` test asserts `parked_lease` is held for every step (it treats
`NoGap` as "parked forever"), so it panics at the first step after that loop
top. Active decoders, rolling windows, cold progress/refusal decisions and
completions are unaffected except for the real 25 ms orphan-cancel step and
its clock advance. No timeout was extended and no worker code was changed.

## 2. Inputs and accessibility

All assigned inputs were accessible and hashed in `inputs.sha256`:

- `Q/d221c` (`check.sh`, `coord.log`, `d221_policy.patch`, `d221_test.rs`,
  `rust_gen.py`, `manifest.sha256`) — manifest verifies.
- `Q/d221` (`d221_test.rs` via `supplement.sha256`, manifest, REPORT/PLAN/replay)
  — both manifests verify (`d221_test.rs` sha256 `4c2572da...16bf`).
- `Q/b-worker` — all manifest entries except `PLAN.md` verify; `PLAN.md` is
  absent from that directory (listed in `manifest.sha256`; same note as the
  d221 REPORT). D264 does not use it.
- `H/src/ffi.rs` and `H/src/scheduler.rs`: literal `Q/H/src/ffi.rs` does not
  exist; the brief aliases `H = ../reference-v8/control-plane`. That path is
  accessible and its hashes match `b-worker/H.sha256`
  (`ffi.rs f4f33493...a334`, `scheduler.rs 6cd7099d...ce41`).

No missing input blocks this task.

## 3. Independent exact event model (`model.py`)

`model.py` is a standalone source-derived integer-microsecond model of H,
D172 and D221B (`d221c` patch), including worker loop-top order:

`controls -> orphan flush -> expire_parked -> closed/broken -> cancel flags ->
drain_terminals -> admit_pending -> batch step`.

It models H's `begin_step` window clearing, D172/D221B retained history and
record sites, `MixedBudget::grant`, D221B door hold and `defer_mixed_for_decode`,
mock straddle purge queueing, purge vs TTL orphan enqueue/flush order, lease
release points, pending-cancel packing/completion, exact step/slot/pos/sequence,
`MIXED_GAP` progress age, and the true rolling 10 s audit (integer ns,
half-open plus right-limit successors, endpoints and terminal silence).

Run (lock 8):

```bash
cd work/d264
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD"
flock -x .../cycle/limits/8 taskset -c 8 python3 -B validate.py
flock -x .../cycle/limits/8 taskset -c 8 python3 -B model.py --all
flock -x .../cycle/limits/8 taskset -c 8 python3 -B model.py --simple
flock -x .../cycle/limits/8 taskset -c 8 python3 -B model.py --detail
```

`validation.txt`: `OK 27 rows (12 coord.log passing, 6 old failure stops,
6 NoGap actual, 3 boundary/purge)`. The model reproduces **every field** of all
12 passing H/D172/D221B Purge/Expiry rows in `d221c/coord.log` (steps, grants,
cold rows, cold completion, orphan tuple, next grant, emitted counts, per-stream
min/bad/p99/max-gap/done), and the exact first failing step/start/end of all
6 old `NoGap` failures (`independent_nogap_9750/10000` across the 3 arms).

## 4. Purge, expiry, orphan, lease, deadline and 399 checks

### 4.1 Early purge (`Purge`) vs 1 s expiry (`Expiry`) vs 60 s `NoGap`

- **Early purge**: the mock queues `PurgeUser` when a step straddles
  `1,010,000 us`; the worker processes it at the next loop top at the step's
  end time. `purge_parked_user` removes the parked entry, drops `lease1`,
  enqueues `(seq 1, pos 15)`, and the purge handler flushes it in the **same**
  loop top as a standalone `CANCEL` step (25 ms, one slot).
  H 9750: step 41 start `1,011,200`; D172 9750: step 41 start `1,011,200`;
  D221B 9750: step 99 start `1,012,450`.
- **1 s expiry**: `expire_parked` runs after the loop-top flush, drops `lease1`
  and enqueues the orphan; one active engine step runs, then the next loop top
  flushes the orphan as a standalone `CANCEL` step. H/D172 9750: orphan step 42
  start `1,036,200`; D221B 9750: step 100 start `1,022,200`.
- **60 s NoGap expiry** (old failing fixture): first eligible loop top is the
  first step start `>= 60,010,000`; lease is already gone at that step start.
  Orphan is enqueued there and flushed at the next loop top (step id + 1,
  start = active step end), slot 0 `(seq 1, pos 15, CANCEL)`, width 1:

| arm | decode | old fail step/start/end | expiry drop/enqueue | orphan cancel step/start |
|---|---:|---|---|---|
| H | 9750 | 5562 / 60,019,700 / 60,029,450 | 60,019,700 | 5563 / 60,029,450 |
| H | 10000 | 5708 / 60,014,685 / 60,024,685 | 60,014,685 | 5709 / 60,024,685 |
| D172 | 9750 | 5565 / 60,018,450 / 60,028,200 | 60,018,450 | 5566 / 60,028,200 |
| D172 | 10000 | 5708 / 60,014,685 / 60,024,685 | 60,014,685 | 5709 / 60,024,685 |
| D221B | 9750 | 2641 / 60,033,950 / 60,043,700 | 60,033,950 | 2642 / 60,043,700 |
| D221B | 10000 | 2637 / 60,030,200 / 60,040,200 | 60,030,200 | 2638 / 60,040,200 |

The old failure tuples exactly match `coord.log` lines 20/27, 37, 61/68, 78,
102/109, 119. Actual NoGap completion values (model and Rust tables):

| arm | decode | grants | cold rows | cold completion | streams D1 / D2 (min,bad,p99,maxgap,done) |
|---|---:|---:|---:|---:|---|
| H | 9750 | 377 | 19,202 | 9,514,700 | (435,0,25000,34750,85716450) / (436,0,25000,34750,85741450) |
| H | 10000 | 195 | 6,592 | 4,934,685 | (709,0,24857,35000,84909685) / (711,0,24852,35000,84934685) |
| D172 | 9750 | 375 | 19,100 | 9,464,700 | (438,0,25000,34750,85685950) / (439,0,25000,34750,85710950) |
| D172 | 10000 | 195 | 6,592 | 4,934,685 | (709,0,24857,35000,84909685) / (711,0,24852,35000,84934685) |
| D221B | 9750 | 2822 | 409,600 | 184,202,450 | (400,0,120000,120000,189428450) / (400,0,120000,120000,189453450) |
| D221B | 10000 | 2919 | 409,600 | 189,428,700 | (400,0,120000,120000,191718700) / (400,0,120000,120000,191743700) |

H/D172 cold was already refused at ~4.9–9.5 s (before 60 s) and decoders still
finish `Length` at 8192 tokens; D221B cold is still active at 60 s and later
completes all 409,600 rows with `Length`. In all six cases the only post-60 s
effect is the real 25 ms orphan-cancel step; no broken flag, no scheduler
failure, no timeout extension.

### 4.2 Exact sequence/slot, lease, deadline, 399 and true rolling 10 s

- **Lease order**: `lease1` (parked helper) is released by purge/expiry at the
  loop top before the active step (or in the purge handler before same-loop
  flush). Active job leases are released when `drain_terminals` drops the job
  into a pending cancel (before the pending cancel step), not by parked expiry.
  In D221B NoGap 9750/10000 `lease1` releases at 60 s while `lease4` (cold) and
  `lease2/lease3` remain live and later complete. All leases/running/KV are zero
  at shutdown.
- **Slots**: orphan cancel is a standalone step with one slot:
  `seq 1, kind CANCEL, pos 15` (width 1). Cold refusal on H/D172 queues a
  pending cancel packed into the next decode step (`seq 4`, width 3 slots:
  two decodes + one cancel). Final decoder pending cancels are one packed into
  the other decoder's last step and one standalone (`seq 3, pos 417791`, step
  8196); total steps 8196 for all 18 fixture rows.
- **Deadline**: `MIXED_GAP = 250,000 us`; `on_time_failures = 0` in all rows.
  At 9750 decode, max mixed-end progress age: H Purge/Expiry `50,000`, NoGap
  `25,000`; D172 `41,250` / `25,000`; D221B `139,500` / `129,750` (all
  `<= 250,000`). H/D172 refusals are `adaptive_chunk == None` (exact message
  `mixed prefill cannot meet decode or progress deadline`), not an exceeded
  progress age.
- **399 cancellation / rolling 10 s**: audit is integer-ns half-open windows
  plus right-limit successors `t+1ns`, both endpoints and terminal silence.
  H reproduces the 399 floor violation only in Purge/Expiry 9750
  (`min=399`, bad 18/17, p99 25,000, maxgap 50,000); D172 and D221B have
  `bad=0`, `min>=400` in every row. In the 60 s NoGap control H has no early
  cancel before refusal, so H 9750 is `min=435/436 bad=0` (no 399 witness) and
  the 60 s orphan cancel after refusal does not change the floor. D221B NoGap
  remains `min=400 bad=0`.
- **First cold progress**: H/D172 admit at `86,200`, first grant step 4
  (`51` rows at 9750, `50` at 10000) before refusal; D221B NoGap admits at
  `3,976,450`/`4,076,200` (25 ms earlier than early-purge/1 s expiry because
  no early cancel step precedes door admission), first grant step 403
  (`431`/`430` rows), first cold token `184,192,700`/`189,418,700` — all before
  the 60 s expiry. The 60 s cancel step later shifts D221B cold completion by
  `+41,500 us` versus Purge/Expiry at 9750 (and `+40,000 us` at 10000); it does
  not alter admission, first grant, or first cold progress.

## 5. Positive boundary and repeated-lease controls

`model.py --simple` and `d264_test.rs` implement three exact boundary controls
with a parked helper at 10,000 us and a 3-token decoder:

| mode | step starts | cancels (step,start,seq,pos,width) | lease order |
|---|---|---|---|
| Under (just below 60 s) | 0, 10000, 61200, 60,009,999, 119,958,798, 119,983,798 | step5 `(2,130,1)` decoder pending; step6 `(1,15,1)` TTL orphan | parked live at step4 start 60,009,999; expiry only at loop top 119,958,798; decoder pending before orphan |
| Over (at 60 s) | 0, 10000, 61200, 60,010,000, 119,958,800, 119,983,800 | step5 `(1,15,1)` TTL orphan; step6 `(2,130,1)` decoder pending | lease dropped at loop top 60,010,000 before step4; orphan flush before decoder pending |
| Early purge | 0, 10000, 61200, 1,061,200, 1,086,200, 2,086,200 | step4 `(1,15,1)` purge orphan; step6 `(2,130,1)` decoder pending | purge at loop top 1,061,200 drops and flushes same loop top before decoder step5 |

Under is strictly positive just under the boundary (`60,009,999` = threshold−1);
Over is exactly the eligibility boundary (`60,010,000`). Lease logs in the Rust
harness assert parked/active liveness per step, including that active lease
stays live through its pending step and is not dropped by parked expiry.
`repeated_lease_negative_controls` verifies Arc clone/drop does not release a
shared lease, repeated `release()` is idempotent (no underflow or double KV
release), and the full NoGap run asserts exactly one `seq 1` orphan cancel
across thousands of later loop tops.

## 6. Additive Rust module and integration

`d264_test.rs` is a standalone `mod d264` for insertion after the **unmodified**
d221c `mod d221` (`old_failing_tests` remain byte-identical; no runtime change).
Tests:

- `old_fixture_no_gap_60s_expiry` — full 8192-token fixture for H/D172/D221B at
  9750/10000, asserts expiry step/start/end, lease liveness before/after,
  exactly one orphan cancel at step+1, cold first grant/refusal/completion,
  emitted counts, true rolling audit and shutdown accounting.
- `ttl_60s_boundary_under_and_over` — positive boundary step/lease/cancel order.
- `early_purge_flushes_orphan_same_loop_top` — purge same-loop flush order.
- `repeated_lease_negative_controls` — shared/repeated lease negative controls.

`render.py` renders combined test files with the d221c pins (D221 ffi
`831f58e2...7294`, scheduler `b5dea15b...bab2`; H/D172 pins unchanged). Static
checks only (no Cargo/compile per wave-c): braces/parens/brackets balanced
(139/139, 688/688, 79/79); old d221c H render hash matches pinned
`a49f4efb...ccd`; combined H render sha256 `e0eb6d0e...0b8b` (14,293 lines);
combined D221 render sha256 `733ed471...b593`; old d221c test substring count 1
in both renders.

Coordinator command sketch (private copies; do not edit pinned inputs):

```bash
# H / D172 / D221 copies: apply the existing patches in private copies, then
python3 work/d264/render.py H   <H-copy>   Q/d221c/d221_test.rs work/d264/d264_test.rs > tests/d264_h.rs
python3 work/d264/render.py D172 <D172-copy> Q/d221c/d221_test.rs work/d264/d264_test.rs > tests/d264_d172.rs
python3 work/d264/render.py D221 <D221-copy> Q/d221c/d221_test.rs work/d264/d264_test.rs > tests/d264_d221.rs
# old tests unchanged (still expected to fail at the same lease assertion):
cargo test --offline --locked -j1 --test d264_h --test d264_d172 --test d264_d221 -- ffi::tests::d221:: --test-threads=1 --nocapture
# new D264 tests:
cargo test --offline --locked -j1 --test d264_h --test d264_d172 --test d264_d221 -- ffi::tests::d264:: --test-threads=1 --nocapture
```

## 7. Evidence level, cost, uncertainty, gaps, named next test

- **L2** deterministic integer model + source/static checks; **L0** for the
  uncompiled Rust module. No L3 host timing, hardware, native weights or
  performance claim.
- Cost: model validates 27 rows in well under a second per run; full Rust test
  is synthetic ~8196 steps per case. The 60 s expiry adds exactly one 25 ms
  standalone cancel step; no timeout extension.
- Uncertainty/gaps: Rust module was not compiled here by the lane restriction;
  coordinator must compile/run it. Model uses the existing synthetic FFI cost
  model; real engine timing and real session TTL wall clock are unmeasured.
  `Q/b-worker/PLAN.md` is absent from its directory (not used).
- **Integration/decision for coordinator B**: keep old failing tests untouched
  as the expiry-expectation witness; run `ffi::tests::d264::` to confirm the
  separated-expiry behavior; do not extend TTL. **Named next test**: on a dev
  build, run the unmodified d221 tests plus `d264` module for H/D172/D221B and
  verify old failures stop at the exact predicted step/start/end while all D264
  tests pass; then, in a separate approved test-only change, replace the old
  NoGap "held forever" assertion with the separated-expiry expectation if
  desired. No runtime change in this task.
