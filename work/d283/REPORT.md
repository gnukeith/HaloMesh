# D283 independent review · B21 control-plane worker orphan-cancel fix

## Disposition

**APPROVE** for this exact development source pin (`candidate/src/ffi.rs` @ B21), with one non-blocking follow-up: add focused idle-expiry + eviction-orphan regression tests in the next test pin (existing tests do not catch the old behavior). No source/behavior blocker found.

## Pin / whole-candidate diff bindings

- `manifest.sha256` sha256 = `d227ef58122b2f52330837c439c2490b422d0c9018a305f58af7885f647431ba` ✅
- `candidate.patch` sha256 = `1b07df3a7465bfd36ffc54b0ec497f5853b2fd12c0add16835aeb9d6032bb38b` ✅
- `sha256sum -c --quiet manifest.sha256`: OK before review and re-run OK after review (79 manifest entries).
- Whole `diff -ru base candidate`: **only** `src/ffi.rs` +3 lines at candidate 4699-4701; base/candidate are otherwise byte-identical including all tests (`candidate/tests/*` hashes unchanged; no new test).
- `rustfmt --edition 2024 --check --config-path candidate/rustfmt.toml candidate/src/ffi.rs` exits 0 (syntax/format valid).

```diff
@@ -4696,6 +4696,9 @@
                     }
                     continue;
                 }
+                if !self.orphan_cancels.is_empty() {
+                    continue;
+                }
                 let timeout = if self.parked.is_empty() {
```

Candidate 4692-4709 context: after `drain_terminals` + `admit_pending`, if `active.is_empty()` and `pending_cancels` empty, new guard skips `wait_until_work_or_closed`; next loop top 4656-4662 takes `orphan_cancels` and calls `send_cancel_only`. This closes the exact original dead window: top flush 4656 runs **before** `expire_parked` 4663 and `admit_pending` 3469/3516 / `park_seq` 3174-3191; those can add a new orphan after 4656, then idle 4702 computes `timeout=None` once `parked` is empty and blocks at 4707 until submit/control/shutdown.

## Complete worker-loop trace (anchors candidate/src/ffi.rs)

- Loop order 4540-4731: controls 4541-4655 → orphan flush 4656-4662 → `expire_parked` 4663 → closed 4664-4670 (fail_everything+take_all+return) → broken 4672-4678 (fail_everything+take_all+blocking wait+continue) → per-seq cancel flag 4680-4684 → `drain_terminals` 4685 → `admit_pending` 4686-4691 → `active.is_empty()` 4692-4709 (pending cancel 4693 / **new orphan guard 4699-4701** / wait timeout `min(ttl,1s)` 4702-4707) → batch step 4710-4730.
- Orphan producers: expiry 2853-2868; purge 2870-2886; discard 2888-2896; park replace/evict 3174-3191; admit mismatch 3516; `fail_staged_cancels` 3354-3359; purge-control failure re-extend 4577-4586.
- Flush paths: purge control 4577-4586; top loop 4656-4662; new idle guard 4699-4701. `send_cancel_only` 3784-3817 sends one CANCEL step per ≤256 slots, sets `broken` on any step failure.
- Forward progress/deadlock: closed 4664 always exits; broken 4672 blocks with `None` after draining (no spin); guard fires only while `orphan_cancels` nonempty and top flush clears on success or sets `broken` on error, so no infinite loop. Pending cancels take priority over guard 4693-4698. `admit_pending` refuses while pending cancels 3474-3476; existing work never starved by orphan flush (orphan sent at top before admit).
- Expiry timing: wait `Some(ttl.min(1s))` 4702-4706; ttl≤1s wakes every ttl; ttl>1s polls each 1s (1.05s test cancelled at ~2.00s, ≤~1s overshoot, pre-existing).
- Error isolation: send_cancel failure → `broken=true` + requeue 4658-4660; purge failure → ack Err + fail_closed + broken 4577-4586,4639-4650; broken branch clears parked/orphans + fails active/pending/queued 2837-2851,4672-4678; subsequent submit rejected `submit_async_inner` 2180-2187. Closing drops parked/pending/orphans/pending jobs Unavailable 4664-4670; engine destroy only after `FfiBackend::drop` joins worker 1929-1959.
- Exactly-once: `std::mem::take` 4657/4577 removes before send; success drops batch; step failure sets broken and next attempt short-circuits at 3786 before touching engine; chunk-256 test = 1 CANCEL step of 256 slots, 256 cancels, 0 duplicates. No duplicate cancels in all race trials.
- Closing/failure schedule: idle close clears stranded orphan (no engine cancel needed; destroy reclaims); active/queued close returns Unavailable and joins <1s; failed cancel attempt = exactly 1, lease0/orphan0/parked0, live engine seq remains only under broken fail-closed until destroy.

## Engine ownership vs lease lifecycle (before/after drop)

- Active normal finish: `drain_terminals` 3241-3250 takes completion, drops `Job` (lease released) and queues `PendingCancel`; cancel step runs immediately active-empty 4693-4697 or packed next step 3332-3346; completion sent after cancel step 2345-2355/3306-3308. Engine seq live ↔ lease released only for that bounded one-step window (pre-existing).
- Park finish: 3171 clones lease; 3173 `complete_job` sends parked=true before 3193-3210 inserts `ParkedSeq`; worker serialization means queued continuation is admitted only after insert; lease clone in `ParkedSeq` keeps running=1 and engine seq live. Expiry 2863-2865 pushes orphan, `drop(entry)` releases the parked lease (`AdmissionLease::release/Drop` scheduler.rs 837-855) **before** cancel step; candidate guard bounds that unaccounted live-seq gap to next loop top (idle cancel at 35.1ms for 35ms ttl); original gap is unbounded on idle (observed live=[1], running=0, orphan=1, cancels=[] at 260ms with no submit).
- Resume 3502-3514: releases *new* lease, transfers parked lease clone into resumed job, reuses same engine seq, no stagger; mismatch 3515-3517 drops parked lease, cold seq; re-park refreshes `last_used` 3208.
- Evict-on-park 3179-3191 and park replace 3174-3177 also orphan while active can be empty; candidate guard flushes before wait too (candidate timing: cancel before wait; original capacity test had no cancel/extra live seq at 250ms; original would wait up to 1s tick here because parked nonempty). This is an extra real benefit of same guard, not just TTL.
- Purge/discard: remove parked (drop lease) then cancel orphan before purge ack/finish 4577-4586; resume invalidated (parked map gone); mismatch old cancel sent by next top (or guard if active empty) before second new step.

## Independent source-bound harness (no Cargo/network)

Files in `work/d283/`: `worker_harness.rs`, binaries `worker_harness`, logs `cand.out`, `orig.out`, `time_cand.log`. Rust std-only, real thread + Condvar + queue + lease + mock engine; asserts exact anchors (`4699-4701` guard, `4656/4658/4663`, base timeout@4699, base lacks guard, +3 lines). Same binary runs `candidate` vs `original` (guard removed).

Exact commands (all under assigned lock/core/limits):

```bash
cd work/d283
ulimit -c 0 -f 16384
TMPDIR=$PWD/tmp PYTHONDONTWRITEBYTECODE=1 flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/8 \
  taskset -c 8 rustc --edition=2024 -O worker_harness.rs -o worker_harness
TMPDIR=$PWD/tmp PYTHONDONTWRITEBYTECODE=1 flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/8 \
  taskset -c 8 ./worker_harness candidate | tee cand.out
TMPDIR=$PWD/tmp PYTHONDONTWRITEBYTECODE=1 flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/8 \
  taskset -c 8 ./worker_harness original  | tee orig.out
```

Results (`time_cand.log`: elapsed 4.04s, RSS 3960 KiB, scratch 4.8 MiB):

- **candidate**: source_anchor PASS; all 13 tests PASS; SUMMARY failures=0.
  - idle expiry no submit ttl35ms: cancel_elapsed 35.1ms, 3 steps, running0, live[], cancels[(1,9)]; 120ms loop/wait delta 0 (blocked, no spin).
  - multi staggered expiry: cancels [(1,6),(2,6)].
  - long ttl 1050ms: cancel_elapsed 2.00s, cancels[(1,5)].
  - active long job (18ms steps): expired parked seq cancelled mid-active: cancels [(1,5),(2,21),(3,5)] (seq2 normal finish, seq3 request cancel), 0 dup, lease0.
  - reuse before expiry: same seq resumed, no cancel; refreshed deadline survived old deadline (275ms sleep, ttl300ms) and turn3 resumed.
  - reuse after expiry: old cancelled once; cancel step2 < new prefill step3.
  - 11-offset reuse race (0..60ms around ttl22): each trial either resume/no-cancel or cold/new seq + old cancel exactly once; cold cancel before 2nd new step; 0 dup; lease1/live1.
  - cap-2 LRU evict: A cancel once, B/C live; mismatch B cancels B once, new seq live, leases2.
  - purge user7 Ok(1) cancel before ack; user8 purge with injected cancel status7 fails closed ack Err(1), attempt1, broken, lease0, no spin, submit rejected, clean join.
  - closing: idle pre-cancel [(1,5)] join <1s; active+queued close both Unavailable, join <1s.
  - idle expiry with cancel status7: attempt1 no retry spin, broken, orphan/parked0, lease0, live seq remains fail-closed, submit rejected.
  - discard parked: cancel once, live/lease/parked0.
  - 256 parked expiry: one CANCEL step 256 slots, 256 cancels, 0 dup, live[]/lease0.
- **original (catching negative control)**: source_anchor PASS; exit 1, 8 failures:
  - `idle_expiry_no_submit`: live=[1] running=0 orphan=1 cancels=[] at 260ms; note `ORIGINAL STRAND elapsed=260.09ms`.
  - `idle_expiry_multiple`, `long_ttl_poll_cap`, `immediate_reuse_after_expiry` pre-submit, `closing_idle_and_active` pre-close, `idle_expiry_cancel_failure` pre-submit all show no orphan cancel/attempt while idle.
  - `capacity_evict_and_mismatch`: cancels[] / live [1,2,3] at 250ms after eviction (orphan waits for wait tick).
  - Shared paths pass on original too (active expiry, reuse-before, race, purge, discard), isolating patch effect to idle/orphan-before-wait schedules. (Chunk-256 original enters its strand branch: live256/running0/cancels0.)

## Existing tests / missing focused test judgment

- Adjacent tests: `ffi.rs 10293-10323` (ttl20ms, sleep40ms, then submit t2) only checks wake-by-submit path; harness shows original already passes that order. `ffi.rs 10856/11248/11364` directly test `admit_pending` `orphan_cancels` vectors, not run-loop flush/wait. `live_components.rs 3151-3344` park/resume/mismatch/purge, no TTL; `ffi.rs 7296` purge ack/cancel; `ffi.rs 10293` only TTL. None asserts cancel/lease/live-balance before any submit while idle, and none asserts evict-orphan flush before wait. So a focused regression test is genuinely missing (would fail on base, pass candidate).
- Hold call: **not** holding this source pin for the test gap because the change is 3 exact lines, preserves all existing path semantics/ordering except flushing earlier (strictly stronger), and the independent harness reproduces candidate=all pass vs original=catches; add focused tests in the next test/commit pin so the guard cannot be deleted silently (assert CANCEL step arrives with no submit within ttl+poll, lease0+live0; LRU evict cancel before wait; cancel-failure exactly-once + broken fail-closed).

## Residual limits / risks

- ttl>1s expiry detected on 1s poll granularity (≤~1s late; observed 1.05s→2.0s) — pre-existing, bounded, not stranded once wake fires.
- Expiry drops `ParkedSeq`/lease before engine CANCEL step; candidate bounds gap to next loop top (or one step when expiry races admission in same iteration: harness asserts cancel before 2nd new step, not necessarily before 1st prefill). No KV/lease leak after cancel; scheduler running slot can be reused during that small gap (pre-existing ordering; not worsened).
- Broken fail-closed path intentionally does not send cancels for remaining parked/orphans; live engine seq/KV remains until destroy/restart (policy).
- No Cargo build/whole-test-suite run per brief; source verification is manifest + rustfmt parse check + harness; all mutable work only in `work/d283` (manifest re-check OK after).

## Files / evidence

- `work/d283/worker_harness.rs` — harness source
- `work/d283/cand.out`, `work/d283/orig.out` — exact runs
- `work/d283/time_cand.log` — elapsed/RSS
