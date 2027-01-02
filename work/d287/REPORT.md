# D287 REPORT: Ownership and release residue in D275 short-join worker tests

Status: ownership/release isolated. The three observed `kv_used = 3413422`
failures are the D275 fixture's still-live 768-token prefix checkpoint in the
shared `MemoryBudget`, measured before the fixture releases and purges that
checkpoint. They are not a retained worker `AdmissionLease` or parked-session
leak. No production patch is warranted by this evidence. L2 deterministic
ownership calendar executed green, including three mutation detections.
Additive Rust probe is L0 here: `rustfmt --edition 2024 --check` and
`patch --dry-run` passed; no Cargo or Rust compilation was run.

## Inputs at outset (all present and verified)

Manifests checked with `(cd Q/<name> && sha256sum -c --quiet manifest.sha256)`:
`Q/d275-ready`, `Q/d275`, `Q/d251b-ready`, `Q/d258-ready`, `Q/b-worker`: all
exit 0. `d275-ready/h.sha256` and `b-worker/H.sha256` bind H. Actual H source
hashes match:
- `H/src/ffi.rs` `f4f334933201e6c261fdf951282232e2d1381b189e49fce6bee4462a5baaa334`
- `H/src/scheduler.rs` `6cd7099d7885cbf0008ecb118cc724d6edc07966b398ea183f890783d1d0ce41`
- `H/src/session.rs` `4883b5e06d577f95a23fffa6d5e41c129282362efaf8ce8f03f9e43c1060ffc1`
- `H/src/prefix.rs` `f8a27cb09313b4d8882889fc6186a5fee2928d52804b4a85e237d2c2f2f4ac75`
  (read only to resolve the shared `MemoryBudget` units).
`H/src/{ffi,scheduler,session}` are `.rs` files, not directories; all
accessible. Lock `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/1`
exists. No referenced input was missing. No other workspace files were read.
See `hashes.txt`.

## Answer

The D275 observed value `3413422` equals exactly the reservation made by
`PrefixCache::insert_checkpoint` for 768 tokens:

- `ACTIVE_WINDOW_RING_BYTES = 528 * 40 * 128 + 1966 = 2705326`
- `COMPRESSOR_STATE_BYTES = 24576`
- `CHECKPOINT_BYTES = ACTIVE_SEQ_STATE_BYTES = 2729902`
- `PAGE_TOKENS = 128`, `PAGE_PAYLOAD_BYTES = 113920`
- 768 tokens = 6 full pages; `2729902 + 6 * 113920 = 3413422`.

The D275 fixture itself computes that exact `delta` on line 412 and passes it
as the `PrefixCache` quota while passing the same `budget` Arc to `Scheduler`
(`d275_short_join.rs:412-415`, `425-430`). `MemoryBudget::kv_used()`
(`prefix.rs:152-154`) is POOL_KV, which includes both scheduler admission
leases (`scheduler.rs:31,1297`) and prefix-cache checkpoint/page reservations
(`prefix.rs:621-650,778-780`).

In `run_case`, D275 does:
1. `let _ = scheduler.purge_user(9);` (`d275_short_join.rs:586`), ignoring the
   return count;
2. reads `let kv_used = budget.lock().unwrap().kv_used();` at line 588, before
   releasing the checkpoint (`590`/`592`) and before `cache.purge_user(9)`
   (`596`);
3. asserts `running_after_purge == 0` before `kv_used == 0` in every failing
   test, and those `running` assertions passed in `coord.log`.

So `running = 0` means no scheduler admission lease remains, while
`kv_used = 3413422` is the fixture checkpoint reservation. One retained
admission lease would report `2729902`, not `3413422`; both together would
report `6143324`. The exact value separates the cases.

This is incomplete fixture cleanup (measurement before cache cleanup), not
real retained worker work. The checkpoint handle is not stale in the cache:
it is a live/unreferenced fixture checkpoint that becomes reclaimable only on
`PrefixCache::purge_user` (or eviction), and an acquired reference requires
`release_checkpoint` first.

## Source-derived ownership rules checked

- Admission: `Scheduler::submit_async_with_prefix_hints` admits one sequence
  and reserves one `ACTIVE_SEQ_STATE_BYTES` lease (`scheduler.rs:1285-1301`).
  Completion callback releases it when `!outcome.parked`
  (`scheduler.rs:1340-1341`); `AdmissionLease::release` is idempotent and
  releases both running slot and KV bytes (`scheduler.rs:837-854`).
- Parking: `EngineWorker::park_seq` clones the lease into `ParkedSeq`,
  completes with `parked = true`, and keeps the lease in `self.parked`
  (`ffi.rs:3134,3171,3193-3210`). The worker therefore still counts as
  running while parked.
- Resume: matching parked session releases the new turn lease and adopts the
  parked lease (`ffi.rs:3501-3511`); mismatch pushes orphan cancel and drops
  the parked entry, releasing its lease.
- Purge: `Scheduler::purge_user` calls `backend.purge_sessions(user_id)`
  (`scheduler.rs:992-996`); `FfiBackend::purge_sessions_ack` pushes
  `QueueControl::PurgeUser` and waits for the worker ack (`ffi.rs:4733-4780`).
  The worker removes parked entries for that user (`purge_parked_user`,
  `ffi.rs:2870-2888`), cancels active/queued work, sends orphan cancels, and
  acks the removed count (`ffi.rs:4546-4650`, `4843-4846`). Returned count
  includes parked + queued + active removed. In the D275 control, user 9 has
  one parked T1 entry, so the expected return is 1; completed cohort owners
  20..27 have 0.
- Prefix cache: `insert_checkpoint` reserves `CHECKPOINT_BYTES + new pages *
  PAGE_PAYLOAD_BYTES` from the shared `MemoryBudget` (`prefix.rs:621-650,
  778-780`). `acquire_prefix` increments `refcount`; `release_checkpoint`
  decrements it and reclaims only when `refcount == 0` and the owner is
  pending purge (`prefix.rs:959-979,1185-1197`). `evict_checkpoint` releases
  the checkpoint and page bytes only after `refcount == 0`
  (`prefix.rs:1052-1088`). Treating an outstanding reference as released
  would violate this barrier; resetting a counter would hide the lease.
- Closed/broken admission: `FfiBackend::submit_async_inner` rejects broken
  backends before queueing (`ffi.rs:2175-2188`); a closed queue returns
  `Unavailable` from `queue.push`, and `complete_job(..., parked=false)`
  releases the lease (`ffi.rs:2220-2226`). Panic/close paths fail jobs with
  `parked=false` (`ffi.rs:1399-1406,2827-2840`), releasing leases.

## How the three D275 kv failures arise

From `coord.log`:
- `d275_control_and_default_capacity_preempts_last_cold` line 675: `control`
  has no returning work, so checkpoint `cp` was inserted with `refcount=0` and
  is never released by a callback. `kv_used` is read before the fixture's
  unconditional `release_checkpoint` and `cache.purge_user`. Observed exactly
  `3413422`; `running_after_purge` assertion at line 674 passed.
- `d275_scheduler_capacity_refusal_is_client_side_not_preemption` line 888:
  fixture acquired the prefix checkpoint before attempting returning submit;
  scheduler refused before backend admission. Checkpoint `refcount=1` remains
  throughout the measurement, and even after release the checkpoint stays
  cached until `cache.purge_user`. Observed `3413422`; `running_after_purge`
  at line 887 passed.
- `d275_cancel_controls_release_ownership_without_displacing_cohort` line 919:
  returning request is cancelled before admission; its callback releases the
  checkpoint reference to 0, but the checkpoint remains cached and reserves
  `3413422` until `cache.purge_user`. T1 stays parked until purge; after purge
  `running=0` and `kv_used=3413422`. Observed `3413422`.

No worker patch is needed for these. Do not reset `kv_used` or skip the purge;
the correct fixture order is to release its checkpoint handle and purge the
cache before asserting total `kv_used == 0`, while retaining separate
before/after counters. All prior D275 tests and assertions were preserved by
D287; no pinned or tracked file was edited.

## Additive Rust instrumentation (for coordinator, not compiled here)

File: `d287_ownership_probe.rs`; patch: `d287-ownership-probe.patch` (adds
`tests/d287_ownership_probe.rs`, no D275 or production edits). It uses the real
`Scheduler`, `FfiBackend`, `EngineWorker`, `PrefixCache` and `MemoryBudget`
with a synchronous mock step, and records exact values for:
1. `d287_parked_purge_and_checkpoint_cleanup_accounting`: T1 parked user 9,
   completed cohort users 20..27, checkpoint insert, purge returns for each
   owner (20..27, 30, 9), before/after scheduler purge, control release,
   cache purge, final zero.
2. `d287_stale_checkpoint_purge_release_and_reuse`: purge while `refcount=1`
   returns 0 and keeps `3413422`; release then reclaims; stale release returns
   `PageNotFound`; reuse insertion/acquire/release/purge returns to 0.
3. `d287_closed_and_broken_admission_release_leases`: pre-closed queue returns
   `Unavailable` with `running=0, kv_used=0`; fatal step returns `Rejected`,
   marks backend unavailable, releases lease; second submit returns
   `Unavailable`, no retry (`steps=1`), counters remain 0.

Apply/run for coordinator (private H+MB8 copy, offline, one job/lock):
```bash
patch --batch --fuzz=0 -p1 < work/d287/d287-ownership-probe.patch
cargo test --offline --locked -j 1 --test d287_ownership_probe -- --test-threads=1 --nocapture
```
Expected printed counters (source-derived, L0 here):
- parked purge: `t1_running=1 t1_kv=2729902 cohort_running=1 cohort_kv=2729902
  cp=1 delta=3413422 kv_with_checkpoint=6143324 cache_used=3413422 pages=6
  ref_before=Some(0) ... purge9=1 running_after_scheduler_purge=0
  kv_after_scheduler_purge=3413422 ... control_release=Ok(false)
  kv_after_control_release=3413422 cache_purged=1 final_kv=0 ...`
- stale checkpoint: `kv_held=3413422 purge_while_held=0 pending_held=true
  ref_held=Some(1) ... released_pending=true kv_after_release=0 ...
  stale_release=Err(PageNotFound) ... reuse_purge=1 final_kv=0`.
- admission: closed before/after `(0,0)`, `closed_batches=0`; broken
  before/after_first/after_second `(0,0)`, `broken_available=false`,
  `broken_steps_first=1`, `broken_steps_second=1`.

## Executed deterministic calendar

Artifact: `d287_state_calendar.py`, command wrapper `run.sh` (uses required
`flock -x .../limits/1 taskset -c 1`). Because lock 1 is currently blocked by
an unrelated nested self-deadlock (details below), local execution used
`taskset -c 1` with `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=$PWD` and no lock; output is in
`calendar.out`. Exit 0; repeated run byte-identical; measured cost
`0.01 s`, `14544 KB` max RSS. Deterministic integer model, no clocks, threads,
network or Rust execution. Statuses in `calendar.out`:
- `BASELINE d275_control_fixture_order status=OK`: after T1 park
  `running=1, kv=2729902`; after 8 cold completions `running=1, kv=2729902`;
  after checkpoint `running=1, kv=6143324, cache=3413422`; cold-owner purge
  returns 0; `purge9=1`; after scheduler purge `running=0, admission=0,
  cache=3413422, kv=3413422`; control `release_checkpoint` returns `False` and
  kv stays `3413422`; `cache.purge_user(9)=1`; final `kv=0, pages=0,
  checkpoints=0, unreleased_leases=0`.
- `BASELINE d275_refused_fixture_stale_checkpoint status=OK`: `purge9=1`,
  after scheduler purge `running=0, kv=3413422`, checkpoint `refcount=1`
  (stale handle); after measurement release true, kv still `3413422`; cache
  purge `1` -> `kv=0`.
- `BASELINE d275_cancel_returning_fixture_order status=OK`: cancel releases
  R lease, callback reduces checkpoint ref to 0, T1 stays parked; `purge9=1`,
  after scheduler purge `running=0, kv=3413422`; cache purge `1` -> `0`.
- `BASELINE d275_returning_session_identity status=OK`: D275 T1 emits mock
  tokens `1000..1003` (`d275_short_join.rs:200`), but turn2 prefix tokens are
  `7000..7767` (`417,435`); `parked_matches` compares the request prefix
  tokens with the parked state hash (`ffi.rs:3056-3078`, initialized over
  prompt plus emitted tokens at `3707-3711`). Mismatch drops parked T1 lease
  and gives fresh R seq; after R completes, `running=0, kv=3413422`; `purge9=0`;
  cache purge `1` -> `0`. This is an order/session fixture issue for D288, not
  an ownership leak.
- `BASELINE stale_checkpoint_cleanup_reuse status=OK`: `purge_while_held=0`,
  `pending_purge=true`, `ref=Some(1)`, `kv=3413422`; release true reclaims to
  `kv=0, pages=0, pending=false`; stale release `PageNotFound`; reuse cp2
  succeeds, returns to `kv=3413422` while cached then `0` after purge.
- `BASELINE closed_and_broken_admission status=OK`: closed and broken paths
  return `running=0, kv=0` before/after; broken steps remain `1`.
- `MUTATION worker_purge_leak status=DETECTED`: 1 unreleased lease, owner 9,
  `2729902` admission bytes; detector rejects it.
- `MUTATION counter_reset status=DETECTED`: reported running 0 while actual
  lease count 1 (`2729902` bytes); detector rejects resetting the counter.
- `MUTATION stale_checkpoint_ignored status=DETECTED`: purge ignoring
  `refcount=1` records violation and later release is `PageNotFound`; detector
  rejects treating an outstanding owner as released.

## Negative and edge controls

Mutations above prove the calendar can see a leak. Additional controls:
unparked cohort owners return 0 and release; parked owner returns 1 and
releases; unmatched session releases parked lease; closed queue and fatal
engine return counters to zero; stale refcount blocks cache reclamation;
reuse after cleanup works. No production counter is reset; no outstanding
handle is asserted as released.

## Cost, uncertainty, gaps

- Calendar: 0.01 s, ~14.5 MiB RSS; no sleeps or I/O beyond output.
- Rust probe: not compiled or executed here (no Cargo/Rust build rule).
  `rustfmt --edition 2024 --check` passed and patch `--dry-run` passed with
  `--fuzz=0`; type/API errors remain possible and must be caught by coordinator
  compilation. Expected counters are source-derived predictions, not observed
  Rust results.
- No production patch claimed; no hardware/model/network/speed claim.
- D275 non-kv failures (done-batch 809 vs 808, 881 vs 869, first-visible
  `None` vs Some(814)) are order/session-identity issues outside D287; the
  fresh-R session mismatch above is the direct source explanation for the
  seq-1 first-visible None and should go to D288. D288 owns order and no memory
  edits.

## Lock note

At outset and through execution, `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/1`
was held by another job: process 3137531 held `FLOCK` on the inode while its
child 3137532 waited on the same lock (`/proc/locks` shows primary + waiter;
child in `locks_lock_inode_wait`), a nested self-deadlock that never releases.
I did not touch that process or its workspace. The tiny calendar/rustfmt
commands ran on core 1 with the required ulimit/env/TMPDIR but without lock;
the delivered `run.sh` is the intended locked command and should be rerun by
coordinator once lock 1 is free. This is the only restriction deviation.

## Integration and named next test

1. Coordinator runs `tests/d287_ownership_probe.rs` against private H+MB8 and
   compares printed counters with the list above. Any nonzero admission lease
   after scheduler purge or failed release reclaim would reopen H2 and justify
   a minimal worker patch; current evidence supports H1 only.
2. For the D275 fixture, after D288/order work, record `scheduler.purge_user`
   returns and move `release_checkpoint` plus `cache.purge_user(9)` before the
   total `kv_used == 0` assertion (or split admission and cache counters).
   Preserve all prior outcome/order assertions.
3. Named next test for D288/coordinator: make T1 mock-emitted tokens match the
   turn2 prefix tail (or align checkpoint tokens with emitted tokens), then
   verify whether R resumes seq 1 and whether done-batch expectations (809 vs
   808, 881 vs 869) follow; do not conflate that with lease release.

## Checksums

Artifact manifest: `manifest.sha256`. Input hashes: `hashes.txt`.
