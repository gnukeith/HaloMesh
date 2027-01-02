# D322 PLAN — bind reservation expiry and restart to the actual idle clock

Development-only additive Rust regression for coordinator B. Owner `work/d322`
[Local workflow details omitted.]
hardware, Cargo/Rust builds, or edits to pinned/tracked files.

## Inputs checked at outset

`Q/d297`, `Q/d258-ready`, `Q/d251b-ready`, `Q/d264`, `Q/d275-ready`, `Q/d301`,
`Q/d288`, `Q/b-worker`, `cycle/pinned/b21` manifests and H
`src/{ffi,scheduler,session,prefix}.rs` were read/verified from `Q`
(`sha256sum -c --quiet`). No referenced input is missing. `H =
../../reference-v8/control-plane` from Q: ffi `f4f33493...a334`, scheduler
`6cd7099d...ae41`, session `4883b5e0...ffc1`, prefix `f8a27cb0...ac75`.
Pinned B21 candidate ffi `26bf172a...50f2` adds only the 3-line orphan guard
before the idle wait. D301 candidate is H+MB8+D301 (`deferred` active
reservation). D297's original test expected `Debug` on `Job`; the coordinator
fix (`coordinator_fixed.rs`) replaces `queue.push(..).expect(..)` with
`assert!(..is_ok())` and is already tested H red/B21 green. This lane preserves
that correction and does not edit D297.

## Decision and falsifier

Decision: prove on the real `Scheduler + FfiBackend + EngineWorker` loop (mock
FFI only) that (1) the actual idle clock and `min(session_ttl, 1s)` wait timeout
wake the worker for due/overdue parked-reservation expiry and B21 guard flushes
the final orphan before sleeping, (2) a held D301 deferred prefill reservation
survives the final parked orphan's expiry and a same-tick job without losing its
lease/slot, (3) stale activity timestamps and partial releases are exact, and
(4) cancellation of one deferred short reservation releases only that lease and
never strands the other reservation or the cold cohort.

Hypothesis: H (no B21 guard) strands the last orphan in `wait(None)` after idle
expiry (red); B21/D258-guarded candidate flushes one cancel before sleep
(green). On H+MB8+D301, active deferred reservations are not expired by parked
TTL, T1 expiry happens at the loop top before same-tick admission, and lease
release is per-lease/idempotent. The idle wait timeout is fixed
`min(session_ttl, 1s)` per wait, so TTL > 1 s polls at 1 s (not due) and expires
overdue on the next poll.

Falsifier: any of (a) an idle-clock test passes on unchanged H, (b) a guarded
candidate emits zero or duplicate cancel for the expired final orphan, wrong
seq/pos, or leaves/leaks the parked lease, (c) a held deferred reservation
expires, loses its lease/slot, gets a deadline, or releases another owner's
lease on partial cancel, (d) same-tick admission resumes expired state or puts
the same-tick job before the orphan cancel, (e) due/overdue or stale timestamps
produce different expiry counts/positions, or (f) the extracted clock/wait
model disagrees with source order or the host condvar probe.

## Work

1. `model.py` — independent integer event model for the exact D322 fixtures,
   calibrated against D301's compiled model (809/881/None controls) and
   extended with: idle wait timeout min(ttl,1s), due/overdue polls, stale
   `last_used`/`admitted_at`, same-tick submissions during a blocked step,
   deferred R/J reservations, partial lease release and cancellation.
2. `d322_reservation_idle_clock.rs` — minimal additive integration test (real
   Scheduler/FfiBackend/EngineWorker, synchronous mock FFI, no sleeps except
   bounded host-clock waits; no model/network/GPU/private fields). Focused tests
   cover idle due/overdue clock wake, held prefill reservation at final orphan
   expiry with same-tick R/J, stale active short reservations, not-due resume
   control, and partial cancellation.
3. `extract_clock.py` — reads H/B21/D301 sources, verifies hashes, extracts the
   exact clock sites, idle timeout expression, guard placement and D301
   deferred release point; checks the Rust test uses the real loop and no
   virtual clock substitution; emits `extract.out`.
4. `host_clock_probe.cpp` — independent L3 host C++/pthread/steady_clock probe
   mirroring `wait_until_work_or_closed(Some(min(ttl,1s)))` to measure timeout
   lower/upper bounds, notify-at-deadline, overdue immediate return and 1 s cap.
5. `run.sh`, `manifest.sha256`, `inputs.sha256`, `REPORT.md` — commands, hashes,
   expected vs observed, cost/uncertainty, gaps, integration and named next test.

## Evidence level

L2 deterministic integer model + L3 host condvar probe (C++, not Rust) + static
Rust parse/format checks; L0 for compiled/running Rust (coordinator builds and
runs). No native model/weights, hardware, network, service or speed claim.
