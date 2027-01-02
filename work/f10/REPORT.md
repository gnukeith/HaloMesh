# F10 report — delivery honesty in `spec_telemetry.hpp`

[Local workflow details omitted.]

## Result

Four independently reproduced honesty holes in the F08 telemetry sink are fixed by a 4-hunk change to `kernels/runtime/src/spec_telemetry.hpp` plus one new test file. The new F10 regression suite is red on the F08 base (170 checks, 36 failures) and green on the fix (173 checks, 0 failures). The existing F08 suite keeps 108440 checks with exactly one failure, which is the check that pins the refuted claim; it was not edited. No weight, precision, sampling, arithmetic or engine control flow is touched.

## What was wrong, and what changed

1. **A split aggregate claimed full delivery when it was partial.** `emit_aggregate_impl` returned `summary_ok` only, so a drain whose detail chunks dropped and whose terminator never reached the sink still reported success, and `drain_ok` in the diagnostic inherited that. Now `spec_telemetry.hpp:2142` returns `summary_ok && dropped == 0u && end_ok`: the summary, every detail chunk and the terminator must all have reached the sink.
2. **The snapshot published by the drain carried the previous verdict.** `emit_aggregate_impl` publishes before the caller assigns `drain_written`, so a reader polling right after a drain saw a stale `drain_ok`. Both drain entry points now publish after the assignment (`spec_telemetry.hpp:2400` and `:2410`), so the final diagnostic and the drain return always agree.
3. **A rejected restart destroyed the ledger and the live sink.** `OutputSink::start` called `stop()` and `clear_counters()` before `validate_output_fd`, so a refused descriptor closed the endpoint the sink owned, erased the delivered-record ledger and dropped `configured`/`exclusive_owner`. Validation now happens first (`spec_telemetry.hpp:1099`): nothing is closed, adopted or cleared on refusal, and the refusal reason is recorded only on a sink that never owned a descriptor, so a live or previously failed sink keeps its own error state. The descriptor the sink already holds, and any `dup()` of it, are refused as in-process aliases; previously a `dup()` of the live endpoint could be adopted after the sink had closed its own copy.
4. **An otherwise empty step threw away refused and unmatched observations.** `build_step` early-returned and discarded `scratch.invalid`, so a refused `add_stream` and an orphan `complete_stream` vanished from the census, the aggregate and the diagnostic while the monotonic `invalid_streams` counter still said they happened. The census is now folded before the scratch record is cleared (`spec_telemetry.hpp:2152`). The step still emits nothing and adds nothing to the totals.

## Reproduction

Base: `../reference-v8/kernels` + `combined_delta_vs_v8.patch` + `f08/f08_spec_telemetry.patch`, applied in that order into a private scratch copy.

```
taskset -c 10 g++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
  -I tree/kernels/runtime/src tree/kernels/runtime/tests/test_spec_telemetry_f10.cpp -o bin/f10 -pthread
taskset -c 10 ./bin/f10
```

| Suite | F08 base | F10 patch |
|---|---|---|
| new `test_spec_telemetry_f10` | 170 checks, 36 failures | 173 checks, 0 failures |
| existing `test_spec_telemetry` | 108440 checks, 0 failures | 108440 checks, 1 failure |
| D84 `hostile_test.cpp` (read-only input) | 0 failures (it asserts the buggy behaviour) | 10 failures, all in its "current behaviour" branches |

The patch applies cleanly to a pristine F08 tree with both `patch -p1` and `git apply --check -p1`, and the resulting tree is byte-identical to the working tree. Compile peak RSS was 303 MiB and 235 MiB, one job at a time, pinned to core 10.

## Unresolved conflicts with earlier tests (explained, not edited)

- **`test_spec_telemetry.cpp:1261`** — `CHECK(t.maybe_emit_periodic_queued(128u))` in `test_bounded_serialized_output_and_drops`. On a 4096-byte seqpacket with 257 generations, that aggregate delivers its summary and 3 of 258 detail chunks, drops 255 chunks and loses the terminator, and the check demands `true`. That is exactly the claim refuted here, so the honest verdict is `false`. The test's own comment ("an interrupted stream still validates when the next step succeeds") is the older contract: interruption is disclosed by the census in the next record, not by the return value. Nothing else in the suite depends on the loose verdict.
- **D84 `hostile_test.cpp`** — its bug branches assert the pre-fix behaviour on purpose (H1 `CHECK(drained)`/`CHECK(fs.drain_ok)`, H2 census `== 0`, H3 `records_written == 0`, H3b `configured == 0 && error_errno == EINVAL`). All 10 now fail because the behaviour they pin was the defect. Its H4/H5 semantics checks still pass.

If the coordinator prefers the looser contract for mid-run aggregates, the alternative is to scope the completeness verdict to the terminal drain only and leave `maybe_emit_periodic_*` meaning "summary emitted". That would restore `test_spec_telemetry.cpp:1261` to green and still fix the reproduced drain hole. It is **not** implemented here, because the requirement as written covers any split aggregate.

## Semantics checked

- Cancelled planned work never enters the executed counters: with `note_cancel_planned(6, 1, 6, 7)` plus `note_cancel(5, 1)` and one plain stream, totals are `proposed == 0`, `verify_rows == 1`, `committed == 1`, `cancelled == 2`.
- `slot_unverified_stats(6)` keeps `streams == 0`, `planned_proposed == 6`, `planned_verify_rows == 7`; the generation entry for slot 6 keeps the same planned work with `cancelled == 1` and no executed proposed/rows.
- `cancelled_planned_unknown == 1` for the cancel whose planned work the caller did not supply.
- `invalid_streams` still counts refused streams only, not orphan completions (existing suite pins `invalid_streams == 1` with one refused stream plus one orphan).

## Slowdown scan

`perf_redflag_scan.py --files` on the base and patched headers gives an identical hit multiset (64 hits: 60 `LOGGING_IN_PATH`, 3 `ATOMIC_OR_VOLATILE`, 1 `BARRIER_ADDED`), so the patch adds no new hits. The logging hits are the JSON serializer formatting into a preallocated `LineBuffer`, not printing on a hot path. The new test file reports 3 hits (`printf` in the harness and one `std::atomic<bool>` in its reader thread): false positives, test-only.

No benchmark gate was run: this change touches no token, layer or kernel path. The two added statements on the non-emitting step path are a subtraction and an all-zero check, with no allocation, lock, syscall or log; the aggregate and sink changes run once per aggregate and once per sink start.

## Limitations and unverified

- The new `test_spec_telemetry_f10` CMake target was **not** configure-verified: `kernels/runtime/CMakeLists.txt` requires `hipcc`, `amdhip64`, `ibverbs` and a prebuilt kernel archive, which are outside a host-only build. The block is a copy of the adjacent `test_spec_telemetry` block with only the name changed, and the test was compiled and run directly with the same flags the target specifies.
- A deterministic "details dropped but terminator delivered" shape was not reachable through a non-blocking seqpacket sink: once the send queue is full, the terminator cannot land either. The property test therefore asserts, for every headroom shape it can produce (including one with a competing reader thread), that the verdict equals "every frame arrived"; it does not assert that a particular partial shape occurs.
- The folded census on an empty step becomes visible in the published diagnostic at the next publish (aggregate emit, emitting step or `stop_output`), because the non-emitting path still publishes nothing. `invalid_census()` is updated immediately.
- Rejection reasons are recorded in `error_errno` only on a sink that never owned a descriptor. A rejected restart on a live or previously configured sink is reported by the `false` return alone, so that a real failure errno is never overwritten.
- A second `emit_drain_*` call still returns `false` while the diagnostic keeps the first drain's verdict; the existing suite pins that, and it is a "already emitted" refusal rather than a delivery claim.

## Artifacts (relative to `work/f10/`)

- `f10_delivery_honesty.patch` — the deliverable, against F08. sha256 `4f73e22086c3f88ccda0fdd3cb6c94175d473614f988645256d808255ddc52c2`
- `tree/kernels/runtime/src/spec_telemetry.hpp` — patched header. sha256 `588b371c6b48c454dd392206620dfdb5f852d81c9e13f0c33c97fcc3c6eabe60`
- `tree/kernels/runtime/tests/test_spec_telemetry_f10.cpp` — new regression suite. sha256 `4112114f1dabbac7e79aa1541cfc1526a92a75940f10a36e5ab8ad69f3964cd1`
- `PLAN.md`, `REPORT.md`
- `logs_f10_red.txt` (F08 base, 36 failures), `logs_f10_green.txt` (F10, 0 failures), `logs_existing_f10.txt` (108440 checks, 1 failure), `logs_f08_test.txt` (F08 base, 0 failures), `logs_hostile_f08.txt` (base, 0 failures), `logs_hostile_f10.txt` (10 failures)
- `scan_base.txt`, `scan_f10.txt`, `scan_test.txt` — red-flag scan output
- `hostile_test_d84.cpp` — unmodified copy of the read-only D84 input used in the runs above
