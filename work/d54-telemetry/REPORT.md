# D54 — dev telemetry capture experiment (pending review)

**Status:** dev-only experiment, pending independent review. No commits, no live
inference/hardware parity/throughput/TTFT claim, no expert-byte claim.

**Patch:** `delta_vs_v8.patch` (SHA-256
`49beb0ceb283afa2cbfdb2b24d0f3a0055560ab7fc790d793b4d9dce8acad1be`)
against `reference-v8/` (D50). Full modified files are mirrored in `overlay/`
for conflict-free re-review.

## J64 finding -> D54 design

1. **Blocking shutdown under backpressure** — deleted the queue, writer thread,
   and join path. Output is direct nonblocking `write(2)` on an inherited
   dedicated fd; large frames keep only the unread suffix, new frames drop
   whole while a suffix is pending, and `stop_output()` polls at most 25 ms
   then discards/counts the suffix. No stdio locks or `join()`.
2. **Lost wake** — `RecordQueue`/`wake`/atomics are gone. There is no consumer
   predicate to lose; producer writes directly. Repeated start/emit/stop
   lifecycle test (64 cycles) checks no loss/double-close.
3. **Invisible output error** — every write checks return length/errno; direct
   FILE* path checks `fflush` + `ferror`; terminal failure is sticky and
   exposed by `output_health()` (`failed`, `error_errno`, `write_failures`,
   `dropped_records`, pending/truncated) and in JSON (`output_failed`,
   `output_errno`, `write_failures`). `/dev/full` counts every attempted
   record as failed.
4. **Shared stderr corruption** — telemetry never uses `stderr`/`FILE*` on the
   inference path. Opt-in config requires `HALOMESH_SPEC_TELEMETRY_FD`; fd must
   be `>= 3`, writable, non-directory, already `O_NONBLOCK` (F_GETFL/F_GETFD
   validated, never mutated), owned/closed on stop. No path is opened and
   there is no fallback. EPIPE blocks SIGPIPE only around the one write,
   consumes the synthetic signal, restores the thread mask; no forced exit.
5. **Large aggregate drop** — full line is inline only when <=12 KiB;
   otherwise detail entries are emitted as bounded `aggregate_detail` frames
   (`kind`: `by_S`/`slot`/`generation`, each ~<400 B) followed by a small
   terminal periodic/drain summary carrying totals, buckets, empty detail
   lists, `aggregate_overflow`, `detail_chunks`, `detail_dropped`. At the
   full 256/256/256 table case: 768 detail frames + 3140 B summary, max frame
   3140 B, `detail_dropped=0` (logical full line was 331,415 B > old 262,144 B).
   Outage-dropped details are counted explicitly in summary+health.
6. **Observer/disabled cost** — `SpecTelemetry` facade is 24 bytes; all tables/
   buffers live in `SpecState` allocated only by `configure(true)`. Disabled
   step/finalize/HostPhase/forward verifier bookkeeping is pointer-gated: no
   clock, no alloc, no `decision_from_tokens`, no sharded counter increment,
   no cyclic decision pointer. Enabled steady state allocates nothing per step
   after the first 256 KiB work buffer; 256 KiB pending buffer only on partial
   frame. `run_step` stamps end only when enabled.

## Configuration contract (strict, no silent fallback)

- `HALOMESH_SPEC_TELEMETRY`: absent/`"0"` = off, `"1"` = on; anything else
  rejects startup.
- `HALOMESH_SPEC_TELEMETRY_FD`: decimal fd `>= 3` (no `01`, signs, spaces,
  trailing bytes). Required on rank 0 when telemetry is on; a stray fd while
  off rejects; rank>0 parses/validates syntax but allocates no state.
- `start_output_fd` validates open/writable/nonblocking/non-dir and takes
  ownership on success. Failures return false; `runtime_options` rejects the
  engine setup instead of falling back to stderr/file.
- Explicitly unsupported: blocking fd (also not modified), fd 0/1/2, read-only
  fd, directories, paths/env-file names.

## JSON contract additions

- step/aggregate add `output_failed`, `output_errno`, `write_failures`.
- aggregate adds `aggregate_overflow` (0/1), `detail_chunks`, `detail_dropped`.
- new `event:"aggregate_detail"` with `kind`, `key`, `value` (bounded frames).
- `validate_telemetry_json.py` validates detail shape/uniqueness, chunk count
  vs dropped/present, empty lists on split summary, full slot/gen/by_S
  reconciliation when no drop, total<->physical slot and total<->by_S sums,
  health consistency, dangling details, and has negative `--self-test` cases.
  Inline small aggregates keep the old fields; old validator compatibility only
  breaks on new `aggregate_detail` event lines (large split only).

## Red evidence (D50 header, disposable probes)

- Blocking full pipe: `timeout 2s ... full` -> **rc=124** (stuck in fflush/join);
  D54 same path: **0.007 ms** end-to-end emit+stop.
- `/dev/full`: D50 `emit_drain=1 dropped=0 ferror=1` (invisible); D54
  `failed=true errno=ENOSPC write_failures=1/2 drops=1/2`.
- Scaled 256/256/256 aggregate (6-digit counters): D50
  `emitted=0 bytes=0 dropped=1`; D54 splits bounded, `detail_dropped=0`.
- D54 partial frame backpressure stop: **24.06 ms** (25 ms deadline), suffix
  discarded/counted, no hang; full pipe 0.007 ms.
- Disabled D50 cost vs D54: facade/Engine delta 24 B now (D50 embedded state
  ~127 KiB + four 256 KiB queue slots + writer thread); D54 State 127,584 B on
  heap only enabled, 262,144 B lazy work buffer, pending lazy on partial.

## Verification (one CPU 14, bounded timeouts)

`repro.sh` (full log in `repro.log`):

- strict GCC 16.2 `-O2 -Wall -Wextra -Werror`: **87,462 checks, 0 fail**.
- strict Clang 23.1 same: **87,462 checks, 0 fail**.
- Clang ASan+UBSan: **87,462 checks, 0 fail**.
- GCC sanitizer: **SKIP** (local `libasan.so.8`/`libubsan.so.1` missing, same
  environment limit as J64); GCC normal strict run passes.
- JSON dump: **1,060 lines** -> validator self-test OK, dump OK
  (`steps=26 periodic=4 detail=1026 drain=4`).
- Patch apply onto fresh reference-v8: identical overlay (`cmp` all 4 files).
- Syntax: GCC and Clang strict `-fsyntax-only` pass for `engine.cpp` and
  `forward.cpp` against applied reference-v8.
- Bench (median 11x100, warm loop; disabled has per-op asm barrier to avoid
  folding): S=1/64/256 disabled **1/15/122 ns**, enabled formatting+accounting
  **1.35/13.44/63.00 us** in `repro.log` (earlier same-run repeats:
  1.29-1.42/13.24-13.72/61.53-63.42 us; D50 J64 baseline
  ~1.29/13.05/58.68 us; same class, run-to-run CPU noise). Large/split
  numbers above.
- Tests kept/strengthened: all D50 semantic/observer/JSON tests plus
  full-pipe drops+summary, partial suffix stop, /dev/full fd+FILE*, EPIPE
  (SIGPIPE survival), fd validation/no-mutation/ownership, 64 lifecycle cycles,
  large split 768 details + validation, disabled 0 clock/0 alloc/sizeof,
  1000 enabled steps 0 alloc, competing direct-descriptor noise, budget
  overflow/config parser negatives.

## Limits / unaddressed

- Host-only synthetic tests; no engine/HIP/RDMA run, no live output parity,
  no TTFT/decode throughput, no hardware overhead measurement.
- Expert traffic remains `unavailable`; row proxy remains verify_rows/committed.
- Enabled step line formatting/accounting still happens under `step_mu` after
  the wall end-stamp (measured above); not moved off-lock. `device_elapsed_ms`
  still null; verify phase still includes rollback overlap from D50.
- Large step lines (>PIPE_BUF) can still partially write; suffix is preserved
  and completed on next event/stop, or discarded+counted at deadline (honest
  `truncated_frames`/`pending_discarded_bytes`; no silent loss).
- Large aggregate emits up to 768 small lines (more syscalls, lower per-frame
  risk); periodic cadence every 128 steps unchanged.
- New detail event/fields require updated validator/consumer.
- Rank>0 telemetry stays disabled by design; no multi-rank output aggregation.
- No step-profile conflict proof by applying D47; hooks kept small/adjacent
  (`run_step` stamp/finalize, `HostPhase` blocks, separate header) but not
  rebased onto D47 in this delta.
