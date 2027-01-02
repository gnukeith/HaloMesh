# D62 bounded telemetry transport repair

## Attempt summary

Replaced D54's nonblocking-fd/pending-suffix transport with an atomic `AF_UNIX SOCK_SEQPACKET` record sink: one validated inherited endpoint, one bounded `send(MSG_DONTWAIT|MSG_NOSIGNAL)` path (2 attempts max), close-only stop, exact attempt/byte ledger, summary-first aggregates with `aggregate_id`/index/total/end and a seqlock snapshot published as `final` by `stop_output()`. Tests stay synthetic; strict GCC/Clang syntax, single-core CPU 14 release + sanitizers, validator self-test/dump and strict `reference-v8` apply check all pass.

## What changed

- **Transport validation/ownership** (`spec_telemetry.hpp:713-825`): fd >= 3, writable, O_NONBLOCK, unnamed connected AF_UNIX SOCK_SEQPACKET; rejects pipes/regular/stream/dgram/unconnected/abstract-bound/stdio/closed/dir/blocking; `/proc/self/fd` inode alias scan rejects dup (`EEXIST`); sets+verifies `FD_CLOEXEC` last so rejects leave caller flags untouched. Exclusive-writer contract documented in header (`spec_telemetry.hpp:1-18`).
- **Atomic bounded send/loss ledger** (`spec_telemetry.hpp:827-981`): `send(MSG_DONTWAIT|MSG_NOSIGNAL)`, no pending buffer, no poll/sigmask/sigtimedwait, no close blocking. Every `submit` does `attempt` then exactly one of `written`/`dropped`/`failed`; `records_attempted == records_written + frames_dropped + write_failures`, `bytes_attempted == bytes_written + bytes_dropped`, partial send counted as `partial_messages` + failure; `EAGAIN/EWOULDBLOCK/ENOBUFS/EMSGSIZE` and exhausted EINTR budget drop whole frame; terminal failure counts every later submission too. FILE* serializer shares ledger.
- **Independent snapshot/final delivery** (`spec_telemetry.hpp:191-360, 2099-2131` + engine `stop_output` at `engine.cpp:1506-1507`): `DiagnosticSnapshot` copied through bounded seqlock retries (`kDiagReadAttempts=8`, no allocation/blocking), includes loss ledger, totals, aggregate/detail counters, final/drain flags; `stop_output()` closes sink then publishes `final=true` once even when sink failed/drain submit failed; survives `configure(false)`.
- **Summary-first split aggregates** (`spec_telemetry.hpp:1637-1781`): unique `aggregate_id`; summary submitted first with `detail_dropped:null`, then detail frames carrying `aggregate_id/detail_index/detail_total`, then bounded `aggregate_end` with `detail_sent/detail_dropped/summary_written`; all detail submits attempted/tracked regardless of earlier drops.
- **Stop vs accepted** (`spec_telemetry.hpp:511-660, 1220-1255`): explicit EOS/remaining/other classification for rejected/all-accepted/truncated; k=512 overflow sums exact; no token text emitted; `device_elapsed_ms:null`, `expert_traffic:"unavailable"` preserved.
- **No default bookkeeping** (`engine.cpp:879`, `forward.cpp:3369-3395`): alloc_gen increment gated on enabled; disabled/prefill emit loop restored to original path without committed counter; sampling branch untouched except existing conditional decision counters.

## Validator

- Health gates: field shapes, `dropped_records == frames_dropped + write_failures`, attempt/byte equalities, partial<=failures, partial/failure consistency, exclusive-owner/config/active relations.
- Monotonic per-run health (all loss counters nondecreasing, failed/errno sticky).
- Summary-first/end reconciliation, monotone aggregate ids, detail index/total uniqueness, interrupted/orphan recovery, missing-detail count (`missing_detail` in output; end-dropped/interrupted counted), position+overflow sums, verify_rows==committed+wasted, stream outcome partitions, stop-by-outcome gates.
- Self-test covers rejected health mutations, partial/failure combos, interruption/orphan/end mismatch, duplicate index/id reuse, dangling order.

## Evidence (see validation.log; CPU 14 taskset, finite timeouts)

- GCC 16.2.1 strict `-O2 -Wall -Wextra -Werror -Wpedantic -Wshadow`: `checks=107451 failures=0`; dump `lines=1164 steps=30 periodic=5 detail=1121 end=3 drain=5 missing_detail=255`; validator self-test OK.
- GCC & Clang `-fsyntax-only -Wall -Wextra -Werror` on `engine.cpp`/`forward.cpp`: OK. GCC 64-bit ASan/UBSan runtime libs are absent (`/usr/lib64/libasan.so.8.0.0` missing), so GCC sanitized object was compiled with `-fsanitize=address,undefined` and linked with Clang ASan/UBSan runtime (`-fsanitize=address,undefined,vptr`): leak/ASan/UBSan run 0, `checks=107451 failures=0`. Clang 23.1.8 full ASan+UBSan+leak compile/run also 0.
- Strict patch: `git apply --check` + apply D62 `delta_vs_v8.patch` onto clean `reference-v8`; all 4 source files byte-identical (`PATCH_CHECK_OK`).
- Dump coverage includes realistic `S=1,2,4,8..32` rows (`plan_rows<=576`), K up to 512, 92 detail frames, 258/768 split frames, full/blocked/rejected/duplicate-alias/EPIPE/SIGPIPE/concurrency snapshots, interrupted aggregate followed by successful step.

## Source-derived limitations / pending design

- Synthetic host-only; no live GPU/HIP inference, no TTFT/decode/prefill parity or multi-rank run. Engine/forward only syntax-checked here; Rust ABI not changed/tested.
- Public C/Rust diagnostic export is **pending ABI design**: snapshot/final read is isolated in `SpecTelemetry` (`diagnostics`/`final_diagnostics`); `hm_engine_destroy` deletes Engine so a C caller needs an agreed optional symbol/out-struct or health callback (not guessed here). Existing `hm_engine_health` remains fatal-only.
- Linux-specific: relies on `AF_UNIX SOCK_SEQPACKET` message atomicity, `MSG_NOSIGNAL`, `SO_DOMAIN`, `/proc/self/fd` alias scan (fails closed if unavailable). `SOCK_SEQPACKET` peer itself must not be concurrently written (documented exclusive-writer contract); same fd number passed to two owners without dup is caller misuse (alias scan catches dup only).
- FILE* serializer remains synchronous for tmpfile dump/tests and uses same counters; runtime path is descriptor-only.
- Validator run-id scoping assumes one run id per output stream; same-id configure reset would look like counter decrease. Summary is bounded for realistic digits (~3370 B in 768-detail case; hard `kMaxRecordBytes=65536`), worst-case 20-digit counters could exceed 4096 and should split further if that is ever a gate.
- `size_t`/ATOMIC size: snapshot is internal seqlock (single writer from step/teardown lifecycle); readers retry <=8 and may get `false`, never block/allocate.
