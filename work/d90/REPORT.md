# D90 independent preliminary review: spec telemetry delivery honesty (F08 + F10)

## Verdict

F10 fixes the F08 delivery and census defects and makes terminal drain status
truthful, but the candidate is not ready as-is. Two blocking contract defects remain:

1. **F10 breaks the periodic emission contract and leaves the existing periodic test
   red** (`test_spec_telemetry.cpp:1261`, `checks=108440 failures=1`). F10's shared
   split-aggregate return value requires summary, every detail frame and the terminator
   for periodic calls too. Periodic emission is best-effort: true when the summary (or
   inline) frame was written, with detail/terminator losses disclosed through the split
   census and ledger. Terminal drain is fail-closed: true only when the whole aggregate
   was delivered.
2. **A rejected restart after the terminal snapshot still splits the view on a
   never-configured sink.** If no output endpoint ever succeeded, `ever_configured` stays
   false, so a post-final rejected `start_output_fd` overwrites
   `OutputSink::error_errno` while the already published final snapshot stays frozen.
   `output_health().error_errno` and `final_diagnostics().error_errno` disagree.

The minimal correction in `regression/minimal_fix.patch` (140 lines, header only) was
applied to a private copy and verified: existing `test_spec_telemetry` 108440 checks,
0 failures; `test_spec_telemetry_f10` 173 checks, 0 failures; independent regression
1509 checks, 0 failures; protocol validator 0 errors on 1155 frames. The separate
buffered `FILE*` partial-flush accounting limitation is documented under Finding 3.

## Scope, inputs, environment

Role: Department F independent preliminary reviewer. Inputs used read-only:

| Input | SHA-256 |
|---|---|
| `combined_delta_vs_v8.patch` | `4702d5449d4f8950ce1be18bd3aeae80ee96f7306e4518b279c836d799720a9c` |
| `f08/f08_spec_telemetry.patch` | `329d2e9576a1af2301bf5644d1aef869903710e587b0e59293464d3b74f642c4` |
| `f10/f10_delivery_honesty.patch` | `4f73e22086c3f88ccda0fdd3cb6c94175d473614f988645256d808255ddc52c2` |
| `d84/hostile_test.cpp` | `ad5bc9717085a92f530f86b4426e3a53bcb63af050bc51cfeb1f7ad99ac31377` |
| sibling `reference-v8/kernels` | read-only base |

Candidate copy: `scratch/` = reference-v8/kernels + combined delta + F08 + F10
(all three `patch -p1` rc=0; logs `patch_*.log`). Candidate
`scratch/kernels/runtime/src/spec_telemetry.hpp` SHA-256:
`588b371c6b48c454dd392206620dfdb5f852d81c9e13f0c33c97fcc3c6eabe60`.
Corrected private copy (removed after validation) SHA-256:
`d2e0094af82047766682ade08b32939ee1abcf66ce713b651bf1b97dcf3b10dd`.

Line references below are to candidate files under `scratch/kernels/` unless noted.

Environment: Linux x64, g++ 16.2.1, CPU 4 via `taskset -c 4`, one job,
`ulimit -f 32768`, `ulimit -v 614400`. Compile flags matched CMake test targets:
`-std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -pthread`.
No hardware, network, agents, global edits, approvals or commits. All writes are under
`work/d90/`.

## What F10 changes

- `OutputSink::start` (`spec_telemetry.hpp:1098-1122`) rejects self-fd before mutation,
  validates before closing/resetting, and preserves the live sink, counters and error on
  rejected restarts.
- `emit_aggregate_impl` (`spec_telemetry.hpp:2068-2145`) captures the terminator result
  and returns full delivery for split aggregates; `drain_written` / diagnostic
  `drain_ok` now mirror that verdict after the extra publish at lines 2400 and 2410.
- Empty non-emitting steps (`spec_telemetry.hpp:2151-2157`) fold refused/orphan invalid
  census into the cumulative census instead of dropping it with the step scratch.
- New `test_spec_telemetry_f10` target and file cover drain verdict, empty-step census,
  rejected restart preservation, aliases, and cancellation planned work.

F08 defects confirmed fixed on the candidate: H1 (partial drain no longer reports
success), H2 (empty-step refused/orphan census retained), H3/H3b (rejected restart no
longer wipes a live or failed sink ledger, and post-final rejection preserves the final
view for a previously configured sink). Running the d84 `hostile_test.cpp` harness
against the candidate gives 10 failures, all assertions of the old
buggy behavior (H1 `drained`/`fs.drain_ok`, H2 census lost, H3 health/diag wiped, H3b
split view); H4/H5 pass. Those witnesses are stale, not defects.

## Periodic vs terminal caller contract

| Caller path | Return true when | Loss disclosure | Evidence |
|---|---|---|---|
| `maybe_emit_periodic(_sink)` / `maybe_emit_periodic_queued` / `emit_json(Periodic)` | Summary frame (or inline aggregate) delivered | `split` census, ledger, next record | `spec_telemetry.cpp:1261`, `:2210`; header top contract; engine ignores return at `engine.cpp:2182` |
| `emit_drain(_sink)` / `emit_drain_queued` / `emit_json(Drain/Teardown)` | Summary + every detail + terminator delivered (or inline delivered) | False return and `drain_ok=false` immediately and in final snapshot | `spec_telemetry.hpp:2394-2411`, `:1273`; engine caller `engine.cpp:1572` |

Evidence for the periodic contract: `test_large_aggregate_split_bounded_frames` builds
257 generations (258 details), uses a 4096-byte socket buffer, confirms the summary and
some details arrive with `frames_dropped > 0`, and expects
`maybe_emit_periodic_queued(128u)` true (`test_spec_telemetry.cpp:1261`). F08's
`test_split_aggregate_missing_end_is_disclosed` ignores that return and checks the split
census on the next record (`:2210`). F10 changed the shared implementation to return
`summary_ok && dropped == 0 && end_ok`, so the original test fails while F10's own drain
tests still pass.

Independent deterministic reproduction (FILE cookie failing at a chosen write call)
gives the same boundary:
- Fail at terminator: periodic `maybe_emit_periodic`, `emit_json(Periodic)` return false
  under F10 despite summary + all 258 details accepted; expected true, F10 regression
  FAIL lines 452, 468.
- Fail at first/or mid detail: periodic returns false under F10 despite summary accepted;
  expected true, FAIL lines 524, 535.
- Fail at summary: periodic false is correct (summary missing).
- Bounded socket periodic: summary + 3 details arrived, end missing;
  `maybe_emit_periodic_queued` returned false under F10, expected true, FAIL line 963.
- Terminal drain in all partial shapes returns false and `drain_ok=false`; full FILE and
  full 1 MiB-buffer socket drains return true with complete frames. These passed on F10.

Minimal fix verified in `regression/minimal_fix.patch`: `emit_aggregate_impl` returns
`AggregateDelivery{summary_ok, summary_ok && dropped == 0 && end_ok}`; periodic callers
use `summary_ok`; drain callers and `emit_json(Drain/Teardown)` use `full_ok`. Inline
path returns `{ok, ok}`. All existing and new tests then pass.

## Findings

### Blocking 1: periodic return regressed, existing test red

`spec_telemetry.hpp:2145` returns full split delivery from the shared helper used by
`maybe_emit_periodic`/`maybe_emit_periodic_sink`/`emit_json(Periodic)`. Failure scenario:
bounded socket, summary and some details delivered, terminator dropped => periodic call
returns false, breaking `test_spec_telemetry.cpp:1261` (observed `FAIL line 1261`,
`checks=108440 failures=1`). Minimal fix is Finding 1 in `minimal_fix.patch`; validated
green on existing (`108440/0`), F10 (`173/0`), and independent regression (`1509/0`).
Do not change or weaken the existing test.

### Blocking 2: post-final rejected restart splits health vs final snapshot

`OutputSink::start` (`spec_telemetry.hpp:1098-1111`) records refusal reason when
`!ever_configured`. A sink that only ever received rejected starts has
`ever_configured == false`. Scenario: `configure(true)`, rejected `start_output_fd(pipe
write)` records `EINVAL`, `stop_output()` publishes final snapshot with `EINVAL`, then a
second rejected `start_output_fd(pipe read)` overwrites `OutputSink::error_errno` to
`EBADF` (or `EINVAL` after a clean configure+stop leaves 0), while
`SpecTelemetry::start_output_fd` (`:2504-2527`) does not republish because
`final_published` is true. Observed in regression FAIL lines 691 and 710:
`output_health().error_errno=9` vs `final_diagnostics().error_errno=22`, and for the
fresh configure+stop variant health `22` vs final `0`. This violates F10's own
"post-final rejected restart keeps one view" invariant; F10's test at
`test_spec_telemetry_f10.cpp:287` only covers a previously successful sink.

Minimal fix verified in `minimal_fix.patch`: pass `record_refusal = !final_published`
into `OutputSink::start` and only update `error_errno` when `record_refusal &&
!ever_configured`. Both regression scenarios pass and F10's rejection-reason test stays
green.

### Should fix (non-blocking for socket path): buffered FILE* partial flush accounting

`write_file_line` (`spec_telemetry.hpp:1240-1257`) computes
`got = flush_rc == 0 && wrote < size ? wrote : 0u` (line 1255). With a buffered FILE*
(cookie accepting 133427 of 133432 bytes, 5 bytes missing from the 574-byte terminator),
5 bytes were never accepted and 569 terminator bytes were accepted before error; health
reported `bytes_written=132858` (259 prior frames only), `bytes_dropped=574`,
`partial_messages=0`, while the unbuffered control reported `bytes_written=133427`,
`bytes_dropped=5`, `partial_messages=1`. Both pass `loss_consistent()` because the
ledger stays arithmetically balanced, but the buffered path misattributes accepted bytes
as dropped and misses the partial message. This code predates F10 and the production
`AF_UNIX SOCK_SEQPACKET` descriptor path cannot produce partial messages (atomic sends),
so it does not block the socket delivery contract. Exact generic byte accounting on
stdio flush failure is not available from `fwrite`/`fflush` return values alone; options
are to document the conservative rule for FILE* or serialize through an unbuffered or
offset-tracked stream if FILE* partial accounting must be exact.

### Minor: drain publishes twice, post-final drain counts 2 publishes

`emit_aggregate_impl` publishes at `spec_telemetry.hpp:2141` before `emit_drain` assigns
`drain_written`, then `emit_drain`/`emit_drain_sink` publish again at `:2400`/`:2410`.
Normal pre-stop drain: the intermediate snapshot has `final=false`, then the final
verdict is correct after return (F10's immediate-snapshot test passes). Post-final
drain after `stop_output`: `post_final_publishes` goes from 0 to 2 for one drain call,
and an intermediate `final=true` snapshot can carry the old `drain_ok`; a FILE* drain
after stop can transiently show final `drain_ok=false` then `true`. Minimal cleanup:
have `emit_drain` suppress the inner publish and publish once after assigning
`drain_written`. No blocking failure in normal drain order (drain then stop).

### Test gap: F10 saturation sweep does not exercise summary presence or true socket drain

`test_spec_telemetry_f10.cpp:148-162` fills the socket with dummy `'x'` packets that
have no newline, then drains `drain_now(p[0])` and splits on newline. Remaining dummy
bytes concatenate with the first schema frame (or form one dummy blob if summary is
dropped), so `classify` always counts one summary line and cannot detect missing
summary; `f.summary == 1` is not a real summary check. With 49 dummy packets filled and
only 0..6 freed, the 260-frame (~133 KB) split aggregate never reaches the terminator,
so `complete` is always false and the sweep never verifies a true socket drain. The
independent regression reads seqpacket boundaries, filters dummy payloads, covers
summary-only, summary+details, full 1 MiB-buffer socket drain, and concurrent-reader
trials. F10's test file is preserved unchanged per task.

### Performance / hot path timing

Source scan: F10 adds no locks, allocations, syscalls, logging or formatting to the
per-stream or emitting-step path. Changes are startup validation order
(`OutputSink::start`), split-aggregate verdict at periodic/drain cadence, drain publish,
and the empty non-emitting step census fold (`spec_telemetry.hpp:2151-2157`). The empty
branch adds `scratch.invalid.any()` (9-field OR); `clamps` delta is provably zero there
because `invariant_clamps` only changes on a matched completion, which requires a
record (`record_count > 0`) and cannot coexist with the empty early return.

Interleaved CPU 4 A/B, F08 base vs F10 candidate, 5 rounds, `-O2`:

| Metric | F08 median (range) ns | F10 median (range) ns | Delta |
|---|---|---|---|
| disabled empty step | 0 (0..1) | 0 (0..0) | 0 |
| disabled emit step S=1 | 1 (1..1) | 1 (1..2) | 0 |
| enabled empty non-emitting step | 92 (92..93) | 93 (92..93) | +1 ns |
| enabled emit step S=1 | 1555 (1527..1643) | 1552 (1511..1628) | -3 ns (noise) |
| enabled emit step S=8 | 2884 (2770..3115) | 2864 (2831..2933) | -20 ns (noise) |

Focused empty-step run (500k iterations/sample, 7 samples, 5 interleaved rounds):
F08 median 93 ns (93..94), F10 median 94 ns (93..96), mean 93.2 vs 94.0 ns, about
+1 ns (~1%) on the enabled non-emitting path, resolution limited. No measurable
regression on emitting paths. Allocation control in regression: 0 allocations across
200 disabled calls and 1000 enabled emitting + 1000 enabled empty steps. If strict
zero delta on empty steps is required, a cold `invalid_dirty` flag set only in
`note_refused_stream`/`note_unmatched_completion` can replace the 9-field `any()` check.

## Independent edge-case results (candidate)

- **Endpoint transitions/aliases**: fresh valid seqpacket accepted with FD_CLOEXEC,
  configured/active/exclusive; self-fd restart false with fd, counters and live sink
  intact; dup alias rejected with both fds open and counters intact; blocked/invalid
  restart rejected with flags untouched; failed-sink (EPIPE) rejected restart preserves
  failed/error/ledger and open fd; real restart closes old fd once, resets counters to 0,
  reopens non-final diagnostics, and sends again; post-final rejected restart after a
  configured sink preserves final snapshot and `post_final_publishes=0`; post-final
  valid restart reopens; repeated stop does not close a reused fd number. Peer endpoint
  handed to restart is accepted by descriptor validation, then writes fail closed
  (`failed=true`, `error_errno=EPIPE`); header contract already forbids caller writing
  on the peer.
- **Send saturation and first/last partial**: default socket filled 49 dummy packets;
  freeing 0..6 yields summary missing (`summary_missing=1`), summary only, summary plus
  4/7/10/14/17 details, and no terminator; drain false in every shape; split census
  `aggregates=1`, `summary_missing`, `end_written=0`, `end_missing=1` exact; ledger and
  detail counters consistent. 1 MiB socket full drain returns true with all 258 details
  and `end_written=1`; full periodic returns true. Cookie fail first frame: summary and
  end missing, 260 attempted/0 written/260 failures, 258 details attempted/0
  written/258 dropped, ledger consistent. Cookie fail mid-details: summary + 100
  details accepted, 158 details + end failed, counters exact. Terminal drain returns
  false and `drain_ok=false` in all partial shapes; full FILE drain true.
- **Drain idempotency**: second `emit_drain`/`emit_drain_queued` returns false, writes
  zero bytes, leaves split census/version/`drain_ok` unchanged; successful restart
  resets `drain_emitted`/`drain_written`, allowing a new drain; a failed first drain
  stays false until restart.
- **Concurrent readers**: 300 steps + periodic split emissions + drain with a spinning
  diagnostics reader showed no torn snapshots (ledger, detail counters, range
  invariants, monotonic counters/version/failed flag). 12 concurrent socket-reader
  drain trials: `drained == complete` every trial, `drain_ok` matches immediately and in
  final snapshot; when end delivered, `detail_sent`, `detail_dropped`,
  `summary_written` match captured frames; delivered detail indices strictly increase.
- **Empty step census**: refused slot stream (planned 2/3) + orphan completion on empty
  step emit nothing, total steps stay 0, invalid census/diagnostics preserve slot and
  unmatched counts, and periodic aggregate carries `"invalid":{"slot":1,...}`.
- **Protocol validity**: `validate_frames.py` parsed all frames and enforced schema,
  rank, run format, ledger sums, partial <= failures, census types, summary/detail/end
  ordering, detail index/total, `detail_sent + detail_dropped == detail_chunks`, and
  `summary_written` vs captured summary. Results: regression candidate 1155 frames,
  25 groups, 0 errors; fixed run 1155 frames, 25 groups, 0 errors; existing
  `--dump-json` output 1170 frames, 12 groups, 0 errors. End frame's split census
  excludes its own terminator as documented and expected by H4; next record or
  diagnostic snapshot carries updated counts.

## Commands run and results

| Command (CPU 4, ulimit applied) | Result |
|---|---|
| compile candidate `test_spec_telemetry` + run | `FAIL line 1261`, `checks=108440 failures=1` (`results/existing_test_candidate.out`) |
| compile fixed `test_spec_telemetry` + run | `checks=108440 failures=0` (`results/existing_test_fixed.out`) |
| compile/run `test_spec_telemetry_f10` candidate and fixed | `f10 checks=173 failures=0` both (`results/f10_test_*.out`) |
| compile/run d84 hostile witness on candidate | `hostile failures=10`, all old defect assertions; H4/H5 pass (`results/d84_hostile_candidate.out`) |
| `regression/run_regression.sh` candidate | `review_checks=1509 failures=7`, validator `validation_errors=0` (`results/runner_candidate.out`); failures lines 452, 468, 524, 535, 691, 710, 963 |
| same regression source built against minimal fixed private copy | `review_checks=1509 failures=0`, validator `validation_errors=0` (`results/review_regression_fixed.out`) |
| interleaved A/B timing F08 vs F10 | logs `results/bench_ab_f08_vs_f10.log`, `results/bench_empty_f08_vs_f10.log` |
| `validate_frames.py` on existing `--dump-json` output | 1170 frames, 12 groups, `validation_errors=0` |

Regression output logs are from the latest source edit; no candidate or existing test
assertions were modified.

## Minimal correction plan

1. Restore periodic vs terminal verdict split as in `regression/minimal_fix.patch`:
   add `AggregateDelivery{summary_ok, full_ok}`; inline returns `{ok, ok}`; split returns
   `{summary_ok, summary_ok && dropped == 0 && end_ok}`; `maybe_emit_periodic(_sink)`
   and `emit_json(Periodic)` return `summary_ok`; `emit_drain(_sink)` and
   `emit_json(Drain/Teardown)` return `full_ok`. Keep F10's fail-closed drain status and
   extra publish-after-verdict.
2. Freeze all rejection metadata once a final snapshot exists: only record
   `error_errno` on rejected start when `!ever_configured && !final_published`
   (`record_refusal` flag passed from `SpecTelemetry::start_output_fd`), so post-final
   rejected restarts cannot split health from final diagnostics.
3. Optional cleanup: publish once per drain after `drain_written` is assigned (suppress
   the inner publish in `emit_aggregate_impl` when called by `emit_drain`) and document
   the FILE* buffered partial-flush rule (or switch FILE* serializer to byte-tracked
   unbuffered writes if exact partial accounting is required). Add a full-buffer true
   socket drain and boundary-aware frame parsing to F10's test in a future change.

## Limitations and future hardware protocol

No hardware, GPU runtime, full CMake/HIP build, or CTest suite was run; verification is
header-only CPU tests under the stated resource limits. Timing resolution is 1 ns and
concurrent trials are schedule-dependent; protocol validation covers emitted JSON,
aggregate ordering, and ledger arithmetic, not downstream consumer behavior. The
buffered FILE* limitation and peer-endpoint caller responsibility remain outside the
socket delivery contract. If this telemetry is deployed on hardware, run an isolated
A/B of disabled vs enabled step latency and a socket-backpressure soak before enabling
by default; do not promote this CPU review as hardware evidence.

## Cleanup and artifacts

Removed after validation: `probe_cookie.cpp`, `probe_edges.cpp`, all probe/bench/test
binaries, `scratch_f08`, `scratch_fixed`, generated JSONL frame dumps, and the empty
`build/` directory created at worktree root. Kept under `work/d90/`:

- `PLAN.md`, `REPORT.md`, `input_checksums.sha256`, `patch_combined.log`,
  `patch_f08.log`, `patch_f10.log`
- `regression/review_regression.cpp`, `regression/validate_frames.py`,
  `regression/run_regression.sh`, `regression/minimal_fix.patch`
- `scratch/` (candidate copy used by runner; no source edits outside it)
- `results/` (candidate/fixed test and regression logs, hostile witness output, timing
  logs, checksums)
