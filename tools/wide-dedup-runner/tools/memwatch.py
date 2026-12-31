#!/usr/bin/env python3
"""Fail-closed memory admission + live watch + bounded stop + post-run idle check.

Admission (before the child starts): `--admission-required-bytes` must be below
MemAvailable for every admission sample; else exit 10 without launching.

Live watch: samples /proc/meminfo MemAvailable every --interval seconds.
- A failed/unparsable read increments the stale counter; if no valid sample has
  been observed for --max-stale seconds the child is stopped (exit 11).
- Two consecutive valid samples below --min-available-bytes stop the child
  (exit 12). Bounded stop: SIGTERM, wait --stop-grace seconds, then SIGKILL.
- Every sample is appended as one JSON object to --log.

Post-run idle/identity check: after the child exits, confirm the child pid is
gone and that --post-idle-samples consecutive samples are >=
--post-idle-min-bytes (default 3 GiB + 64 MiB OS reserve floor); else exit 13.
If --expect-hostname is set and the hostname differs, exit 14.

Usage:
  python3 tools/memwatch.py --admission-required-bytes N --min-available-bytes N \
      --post-idle-min-bytes 3296722944 --log memwatch.jsonl -- \
      ./build/halo_wide_dedup_runner --output receipt.json
"""
import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

OS_FLOOR = (3 << 30) + (64 << 20)


def mem_available_bytes():
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    return int(parts[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def proc_alive(pid):
    return Path(f"/proc/{pid}").exists()


def proc_starttime(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        # comm may contain spaces/parens; fields after the last ')' are fixed.
        rest = stat[stat.rfind(")") + 2:].split()
        return rest[19]  # field 22 (starttime)
    except (OSError, IndexError):
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--admission-required-bytes", type=int, default=0)
    ap.add_argument("--admission-samples", type=int, default=3)
    ap.add_argument("--min-available-bytes", type=int, default=0)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--max-stale", type=float, default=3.0)
    ap.add_argument("--stop-grace", type=float, default=5.0)
    ap.add_argument("--post-idle-samples", type=int, default=3)
    ap.add_argument("--post-idle-min-bytes", type=int, default=OS_FLOOR)
    ap.add_argument("--expect-hostname", default=None)
    ap.add_argument("--log", required=True)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("memwatch: missing child command after --", file=sys.stderr)
        return 2
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "a", buffering=1)
    host = socket.gethostname()

    def emit(obj):
        obj["t"] = round(time.time(), 3)
        log.write(json.dumps(obj, sort_keys=True) + "\n")

    emit({"event": "start", "hostname": host, "cmd": cmd,
          "admission_required_bytes": args.admission_required_bytes,
          "min_available_bytes": args.min_available_bytes,
          "post_idle_min_bytes": args.post_idle_min_bytes})
    if args.expect_hostname is not None and host != args.expect_hostname:
        emit({"event": "hostname_mismatch", "expected": args.expect_hostname, "actual": host})
        print(f"memwatch: hostname {host} != expected {args.expect_hostname}", file=sys.stderr)
        return 14
    # Admission phase.
    for i in range(args.admission_samples):
        avail = mem_available_bytes()
        ok = avail is not None and avail >= args.admission_required_bytes
        emit({"event": "admission", "index": i, "mem_available_bytes": avail,
              "required_bytes": args.admission_required_bytes, "ok": ok})
        if not ok:
            print(f"memwatch: ADMISSION REFUSED mem_available={avail} "
                  f"required={args.admission_required_bytes}", file=sys.stderr)
            return 10
        if i + 1 < args.admission_samples:
            time.sleep(args.interval)
    # Launch child.
    child = subprocess.Popen(cmd)
    starttime = proc_starttime(child.pid)
    emit({"event": "child_started", "pid": child.pid, "starttime": starttime})
    last_valid = time.time()
    low_count = 0
    abort_reason = None
    while child.poll() is None:
        now = time.time()
        avail = mem_available_bytes()
        if avail is None:
            stale = now - last_valid
            emit({"event": "sample", "mem_available_bytes": None, "stale_seconds": round(stale, 3)})
            if stale > args.max_stale:
                abort_reason = f"stale memory samples for {stale:.1f}s (> {args.max_stale}s)"
                break
        else:
            last_valid = now
            ok = avail >= args.min_available_bytes
            low_count = 0 if ok else low_count + 1
            emit({"event": "sample", "mem_available_bytes": avail, "ok": ok,
                  "low_count": low_count, "pid": child.pid})
            if low_count >= 2:
                abort_reason = (f"MemAvailable {avail} below floor {args.min_available_bytes} "
                                f"for {low_count} consecutive samples")
                break
        time.sleep(args.interval)
    if abort_reason is not None:
        emit({"event": "abort", "reason": abort_reason, "pid": child.pid})
        print(f"memwatch: ABORT {abort_reason}; stopping pid {child.pid}", file=sys.stderr)
        child.send_signal(signal.SIGTERM)
        try:
            child.wait(timeout=args.stop_grace)
        except subprocess.TimeoutExpired:
            emit({"event": "sigkill", "pid": child.pid})
            child.kill()
            child.wait()
        emit({"event": "child_stopped", "pid": child.pid, "returncode": child.returncode})
        return 12 if "below floor" in abort_reason else 11
    rc = child.returncode
    emit({"event": "child_exited", "pid": child.pid, "returncode": rc})
    # Post-run idle / identity check.
    time.sleep(1.0)
    if proc_alive(child.pid):
        emit({"event": "post_idle_fail", "reason": "child pid still alive"})
        print(f"memwatch: post-run child pid {child.pid} still alive", file=sys.stderr)
        return 13
    for i in range(args.post_idle_samples):
        avail = mem_available_bytes()
        ok = avail is not None and avail >= args.post_idle_min_bytes
        emit({"event": "post_idle", "index": i, "mem_available_bytes": avail,
              "min_bytes": args.post_idle_min_bytes, "ok": ok})
        if not ok:
            print(f"memwatch: POST-RUN IDLE FAIL mem_available={avail} "
                  f"floor={args.post_idle_min_bytes}", file=sys.stderr)
            return 13
        if i + 1 < args.post_idle_samples:
            time.sleep(1.0)
    emit({"event": "summary", "returncode": rc, "hostname": host,
          "post_idle_ok": True})
    return rc if rc >= 0 else 128 - rc


if __name__ == "__main__":
    sys.exit(main())
