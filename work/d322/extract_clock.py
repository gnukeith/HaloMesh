#!/usr/bin/env python3
"""D322 static extraction of the real loop's clocks, wait timeout and guards.

Reads pinned inputs only (no writes outside work/d322). Verifies hashes, then
extracts: EngineWorker clock sites vs JobQueue host clock sites, the idle wait
timeout expression, B21 orphan-guard placement, D301 deferred-reservation
release point, and static properties of the additive Rust test.
"""
from hashlib import sha256
from pathlib import Path
import os
import re
import sys

Q = Path(os.environ.get(
    "Q", "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1"))
CYCLE = Q.parent
H = CYCLE.parent / "reference-v8" / "control-plane"
B21 = CYCLE / "pinned" / "b21"
WORK = Path(__file__).resolve().parent

EXPECT = {
    H / "src" / "ffi.rs": "f4f334933201e6c261fdf951282232e2d1381b189e49fce6bee4462a5baaa334",
    H / "src" / "scheduler.rs": "6cd7099d7885cbf0008ecb118cc724d6edc07966b398ea183f890783d1d0ce41",
    H / "src" / "session.rs": "4883b5e06d577f95a23fffa6d5e41c129282362efaf8ce8f03f9e43c1060ffc1",
    H / "src" / "prefix.rs": "f8a27cb09313b4d8882889fc6186a5fee2928d52804b4a85e237d2c2f2f4ac75",
    B21 / "base" / "src" / "ffi.rs": "f4f334933201e6c261fdf951282232e2d1381b189e49fce6bee4462a5baaa334",
    B21 / "candidate" / "src" / "ffi.rs": "26bf172a3728bf9722e149edf8118ea8d709f0d42204bb937bde0c2960eb50f2",
    Q / "d301" / "d301-runtime-defer.patch": None,
    Q / "d297" / "coordinator_fixed.rs": "7e676c9e14f65f35a1119ccd92416e7bfdacd72a840c759124ff8dba8893c53d",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    for path, want in EXPECT.items():
        if not path.is_file():
            sys.exit(f"missing input {path}")
        got = digest(path)
        if want is not None and got != want:
            sys.exit(f"hash mismatch {path}: got {got} want {want}")
        try:
            label = path.relative_to(CYCLE.parent)
        except ValueError:
            label = path
        print(f"OK {label} {got}")

    ffi = (H / "src" / "ffi.rs").read_text()
    b21_ffi = (B21 / "candidate" / "src" / "ffi.rs").read_text()
    d301_patch = (Q / "d301" / "d301-runtime-defer.patch").read_text()
    test_path = WORK / "d322_reservation_idle_clock.rs"
    if not test_path.is_file():
        sys.exit(f"missing test {test_path}")
    test = test_path.read_text()

    marker = "impl EngineWorker {"
    assert ffi.count(marker) == 1
    head, rest = ffi.split(marker, 1)
    worker, tail = rest.split("\nimpl FfiBackend {", 1)
    n_worker_now = worker.count("Instant::now")
    n_worker_elapsed = worker.count("started.elapsed()")
    assert n_worker_now == 7, n_worker_now
    assert n_worker_elapsed == 1, n_worker_elapsed
    print(f"OK EngineWorker Instant::now={n_worker_now} started.elapsed={n_worker_elapsed} "
          "(D297 virtual-clock substitution sites)")

    # JobQueue::wait_until_work_or_closed is outside EngineWorker: host clock.
    jq_start = ffi.index("impl JobQueue {")
    jq_end = ffi.index("struct SeqTrack", jq_start)
    jq = ffi[jq_start:jq_end]
    wait_start = jq.index("fn wait_until_work_or_closed")
    wait_fn = jq[wait_start:jq.index("\n}\n", wait_start)]
    assert "Instant::now() + duration" in wait_fn
    assert "self.cv.wait_timeout(state, deadline - now)" in wait_fn
    assert "wait.timed_out()" in wait_fn
    print("OK JobQueue::wait_until_work_or_closed uses host Instant::now + "
          "Condvar::wait_timeout(deadline-now), loops on spurious wake")

    # Idle branch: timeout = None when parked empty, else min(ttl, 1s).
    idle = re.search(
        r"let timeout = if self\.parked\.is_empty\(\) \{\s*None\s*\} else \{\s*"
        r"Some\(self\.session_ttl\.min\(Duration::from_secs\(1\)\)\)\s*\};",
        ffi, re.S)
    assert idle is not None
    assert "self.queue.wait_until_work_or_closed(timeout)" in ffi
    print("OK idle timeout = if parked.is_empty() { None } else "
          "{ Some(min(session_ttl, 1s)) }; wait_until_work_or_closed(timeout)")

    # B21 candidate: one 3-line guard before the idle wait, nothing else changed.
    guard = "                if !self.orphan_cancels.is_empty() {\n                    continue;\n                }"
    assert b21_ffi.count(guard) == 1
    base_lines = (B21 / "base" / "src" / "ffi.rs").read_text().splitlines()
    cand_lines = b21_ffi.splitlines()
    assert len(cand_lines) == len(base_lines) + 3
    print("OK B21 candidate adds exactly 3 lines: orphan guard before idle wait")

    # D301 deferred reservation release point and predicates.
    for needle in ("deferred: bool", "fn should_defer_newcomer",
                   "fn release_deferred", "Self::release_deferred(&mut active);"):
        assert needle in d301_patch, needle
    assert "if active.is_empty()" in d301_patch
    rel = d301_patch.index("Self::release_deferred(&mut active);")
    empty = d301_patch.index("if active.is_empty()", rel)
    assert rel < empty
    print("OK D301 patch adds deferred reservation and calls release_deferred "
          "before the active-empty idle branch")

    # Static test checks: real Scheduler/FfiBackend, no virtual clock, no cargo.
    for needle in ("Scheduler::new(", "FfiBackend::new(",
                   "with_session_config(", "d322_idle_clock_due_expiry_wakes",
                   "d322_idle_clock_poll_misses_due_then_expires_overdue",
                   "d322_held_prefill_reservation_expiry_same_tick_job",
                   "d322_cancel_deferred_short_reservation_partially",
                   "d322_not_due_same_tick_job_resumes_parked_state"):
        assert needle in test, needle
    for banned in ("d297_now", "d297_clock_", "EngineWorker::new",
                   "wait_until_work_or_closed", "#[ignore]", "#[allow"):
        assert banned not in test, banned
    assert test.count("#[test]") == 5, test.count("#[test]")
    print("OK test static checks: 5 tests, real Scheduler+FfiBackend, "
          "no virtual-clock substitution, no ignore/allow")

    # D297 correction preserved: no Result::expect on JobQueue::push.
    fixed = (Q / "d297" / "coordinator_fixed.rs").read_text()
    assert "queue.push(job_parked).expect" not in fixed
    assert fixed.count("assert!(queue.push(") >= 8
    print("OK D297 coordinator_fixed.rs test-only Debug correction preserved "
          "(assert!(..is_ok()), not Job: Debug expect)")

    print("D322 EXTRACT OK")


if __name__ == "__main__":
    main()
