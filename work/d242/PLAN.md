# D242 PLAN — contain per-token diagnostics to explicit synthetic calls; prove disabled behavior

Owner work: `work/d242` only. Lock/core: 11. Coordinator F is integration owner and consumer.
Inputs (read-only; manifests checked before work):

- `Q = /tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1`
- `Q/d222` + `extra.sha256` (manifest + extra both rc=0)
- `Q/md6`, `Q/mf1`, `Q/mf8` (manifests rc=0)
- `cycle/pinned/f19` (`manifest.sha256` sha256 `555b701914b87bfbe56cd230ab68b5df6d8361975831781afefdc7e0b1736c67`, checked rc=0; `candidate.patch` sha256 `9ff1d0b89f8930cd2c6285e2c58c89ccd9a595d985308fad460c72b0945e9b19`)
- common briefs read: `wave-b.md`, `wave-c.md`, `brief.md` (Q and parent cycle), `review policy`, `frontier.md`, `events.md`, D222/MD6/MF1/MF8 reports.

No real data, credentials, connections, network, target access, HIP/Cargo, or upstream execution. Host C++
control only, synthetic canaries only, offline `FILE*` renderer (`std::tmpfile` in `work/d242/out`).
Compile/run serialized with
`flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/11 taskset -c 11 ...`,
`ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/d242/out`,
C++ flags `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`.

## Hypothesis vs rival

H1 (privacy/resource finding): F19 candidate wires D222 per-token `DecisionRecord` capture into the
existing `HALOMESH_SPEC_TELEMETRY=1` path (`forward.cpp:3411`, `3060`, `3755`, `3781`, `3863`), so ordinary
accounting emits raw token ids (`in_token`, `out_token`, `pick.tok`), `seed`, `prefix_scope`, `seq_id`,
history chain/page/prefix digests, and upgrades the step frame from v1 to v2 `decisions[]`.
It also updates `TokenHistory::chain_lo/hi` unconditionally in `spec.cpp:964` even with tracing disabled.
Rival: F19's `decisions[]` is unreachable unless a separate synthetic opt-in is enabled, or all emitted
values are aggregate-only.

H2 (bounds/isolation): F19's fixed `char buf[640]` for `render_json` (`spec_telemetry.hpp:2348`) is smaller
than the worst-case record JSON (>1 KiB), so long/numeric-max records are silently truncated and corrupt
the frame; enough decisions (>~100 in one step) exceed `kMaxRecordBytes` and drop the whole step frame
(including existing accounting). Rival: renders are bounded/checked and optional decisions cannot reduce
existing accounting.

H3 (cleanup/allocation): `SpecState` destroys/frees `dec[]` and `work_buf` without scrubbing, and
`reset_stats()` does not clear `dec_n`; `Engine::dec_picks` is not scrubbed in `scrub_host_staging`.
Allocation failures (`LineBuffer::ensure`, `SpecTelemetry::configure`) are already fail-closed and need
no change. Rival: existing paths already zero and fail closed.

H4 (per-stream): at S=1/8/16 ordinary telemetry never contains any stream canary (after isolation), and
explicit synthetic capture binds each decision to its own slot/seq/generation with no cross-stream canary
and no change to aggregate accounting (`total_stats`, `by_s`, `slots`).

## Falsifiers (host control must discriminate)

1. Ordinary leak: configure baseline `SpecTelemetry(true,id)`, submit a step with S streams and synthetic
   canary `DecisionRecord`s via `note_decision`, render to `tmpfile`. Falsified if rendered bytes lack
   `"decisions"` or raw canary values. (Expected: leak present on baseline; absent on delta.)
2. Ordinary accounting identity: delta ordinary run with hostile `note_decision` calls must be byte-identical
   to baseline ordinary run with no `note_decision`; schema v1, same counters, `invariant_clamps==0`.
3. Record/truncation: baseline `render_json` with cap < need returns truncated bytes/embedded NUL; delta
   returns 0 and never writes partial bytes. Baseline step with enough decisions drops the accounting frame
   (`finalize_step=false`, `unsubmitted_unknown_records==1`); delta still emits a valid non-overflowing
   accounting frame with decisions fail-closed omitted and return true.
4. Record limit: 576 decisions accepted; 577+ dropped with explicit top-level accounting unchanged in
   ordinary mode; synthetic mode remains bounded at `kMaxDecisions`.
5. Cleanup: placement-new `SpecState`, fill `dec`/`work_buf` with canary, destroy; scan raw storage.
   Baseline canary remains; delta `scrub_sensitive()` zeroes it and clears `dec_n`; public `stop_output()`
   disables synthetic capture and subsequent notes are ignored.
6. Allocation failure: `LineBuffer::ensure` under failing `operator new(nothrow)` sets `overflow=true`,
   `data==nullptr`, emits nothing; `SpecTelemetry::configure(true,id)` under allocation failure returns
   false and stays `!enabled()`; note/render path performs zero heap allocations.
7. S=1/8/16 exclusion: for each S, ordinary delta rendered bytes contain none of the S stream canaries;
   synthetic delta emits exactly S records, record i contains only stream i's canary fields, and
   `total_stats`/`by_s(S)`/`slot_stats(i)` equal the ordinary control.

## Minimal isolation delta (offline, fail-closed, zero target assumption)

- `decision_capture.hpp`: fail-closed `render_json` (size query with `out==nullptr`; returns 0 if cap too
  small; no partial write), worst-case JSON bound constant sufficient for max field values.
- `spec_telemetry.hpp`: per-instance `enable_synthetic_decisions()` (default false, configure resets false,
  no environment variable); `note_decision` ignored unless enabled; decisions rendered only when enabled;
  schema v2 only for actually emitted v2 keys; frame-budget precheck omits all decisions rather than
  overflowing/dropping the existing accounting frame; `scrub_sensitive()` clears/zeroes `dec[]` and
  `work_buf`; `reset_stats()` clears `dec_n`; `stop_output()` disables capture and scrubs.
- `forward.cpp`, `collectives.cpp` (call unchanged), `spec.cpp`, `prefix.cpp`, `runtime_internal.hpp`,
  `engine.cpp`: gate all D222-only work (`dec_picks` alloc/fill, `build_decision`, `fold_pages`,
  `TokenHistory` chain update) on explicit synthetic enable; scrub `dec_picks` on teardown. Keep all
  existing aggregate telemetry accounting and env parsing untouched; no new env switch.

## Cost / uncertainty / gaps

Host run target: <5 s CPU, <100 MiB RSS, bounded synthetic records (<=576), <1 MiB output. No HIP/GPU/RDMA
or engine binary; `forward.cpp`/`spec.cpp`/`engine.cpp` changes are source-audited + syntax-consistent in
the patch but not compiled here (no HIP target permitted; coordinator owns full build/integration).
No socket/FD connection test (offline `FILE*` only; honors no-connections restriction). Tests are L3 host
for telemetry header behavior and L1/L2 source audit for engine wiring; no target or speed claim.

## Next named test / integration

Coordinator F applies `isolation_delta.patch` to pinned/f19 candidate, then runs stock F19 suites +
D241 semantic validity on explicit synthetic-enabled calls, confirming ordinary `HALOMESH_SPEC_TELEMETRY=1`
frames are v1/aggregate-only and byte-identical where decisions are not requested.
