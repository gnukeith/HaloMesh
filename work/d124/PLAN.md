# F15 blind preflight review plan (d124)

Inputs pinned/f15 manifest + patch hashes, d90/validate_frames.py consumer. Worktree source untouched; writes only under work/d124.
Baseline: base = v8 runtime, candidate = F15 telemetry + step_profile integration.

Questions:
1. Full diff vs v8: runtime critical path, no silent overhead when flags off, async work & critical timing.
2. Counters/invariants: attempts/writes/drops/failures, delivered vs dropped, retries/EINTR, completion ordering, thread safety, per-slot/gen.
3. Exact v1 byte/accounting/summary boundaries, 4096 split summary, long-run overflow, missing terminal, numeric roundtrip.
4. Protocol compatibility with d90 validator + maintained tests + rollback.
5. Replay patch to base copy, build host-only real-source tests (core 1, <=800MiB, ulimit -f) targeting prior failure classes + new discriminators.

Artifacts: replay/, controls/, scripts, logs, REPORT.md.
