# D47 Step Profile Repair (isolated delta vs v8)

## Result

Repairs all six independent J56 findings on the D41 per-stage timing prototype.
Default remains off (`HALOMESH_STEP_PROFILE=0|1`, absent = off, invalid rejected
by `runtime_options`). No per-layer synchronization, timer/TLS work on the
disabled path, or inference arithmetic change was added.

Finding mapping:

1. **Event pool sized for dual prefill.** `kMaxFrames` 2048 -> 4096 and
   `kMaxGpuEvents` 2048 -> 8192 (two events/frame). Dual prefill emits 14 stage
   scopes per layer per lane (2 x 40 x 14 = 1120) plus nested index, engram,
   collective and step-boundary events (~1,500 scopes in the worst ordinary
   lane schedule), well inside the pool. Frame/event exhaustion still marks
   GPU unavailable, skips sync, and keeps exact host timings.
2. **Interval-union coverage and explicit overlap.** `finish_step` computes
   interval-union coverage of root stage spans (nested children lie inside
   their root frame) on both host and GPU clocks. `unaccounted_gap_ms` is wall
   minus union coverage; new `overlap_ms` reports cumulative exclusive stage
   work minus union coverage. Scripted 10 ms step with spans [1,5] and [3,7]
   now reports gap 4 ms and overlap 2 ms on both clocks with zero clamps.
3. **Sync failure propagation.** Added `commit_step` helper publishing the
   final bucket and mapping `StepScope::finish()` false to the caller supplied
   failure status. `forward_execute`'s commit path now returns
   `HM_ENGINE_E_HIP` on end-event synchronization failure instead of ignoring
   it, flowing through the existing `run_step` failure path.
4. **No fusion double count on cold capture.** `note_moe_route_fused` and
   `note_moe_shared_fused` no-op while `CaptureSuppressGuard` is active, so
   graph capture does not count host-side capture work; warm/cold graph replay
   counts executed FFN work once.
5. **Consistent stage attribution.** Batched `compress_batch` now wraps index
   key projection, RMSNorm and key RoPE in `Stage::Index` (matching the
   single-run path; compressor `comp_latent` RoPE stays attention). Added
   `Stage::DeviceWait` / `device_wait_ms`; `check_device_error` now charges
   device synchronization/waits there instead of `collectives`, leaving
   `collectives` for transport operations. Output format adds
   `device_wait_ms=...` after `collectives_ms` and `overlap_ms=...` after
   `unaccounted_gap_ms`.
6. **Disabled path has no TLS work.** `StepScope` saves/restores
   `t_step_owner` only after `begin_step` succeeds, and `LaneScope` reads/writes
   TLS state only for an enabled profiler. Null and disabled paths touch no
   timer, event, allocation, log, or TLS variable.

Delta vs v8: 6 files, +1237/-92.

| File | + | - |
| --- | ---: | ---: |
| `kernels/runtime/src/step_profile.hpp` | 888 | 0 |
| `kernels/runtime/src/forward.cpp` | 260 | 92 |
| `kernels/runtime/src/engine.cpp` | 65 | 0 |
| `kernels/runtime/src/collectives.cpp` | 15 | 0 |
| `kernels/runtime/src/runtime_internal.hpp` | 8 | 0 |
| `kernels/runtime/src/dspine2.cpp` | 1 | 0 |

## Deliverables (SHA-256)

| File | Lines | SHA-256 |
| --- | ---: | --- |
| `d47_profile_delta_vs_v8.patch` | 1871 | `77205e9c31a5c654110f731a9a9abc19a17e1701db2f794850dbe7937f361b27` |
| `test_step_profile.cpp` | 1289 | `b00ee5c32dd20cacaf50c2c7ec8fda232fbd7bba0417e82e6a42fbdeb029e084` |
| `REPORT.md` | see `SHA256SUMS` | see `SHA256SUMS` |

`step_profile.hpp` alone is 888 lines, SHA-256
`06fc56439ed12738079470d88c38cd44d13731f8a0528a1c8ad1319fc776a9bb`.
Inputs verified by SHA-256: base
`db0143abed1c91c5c69f984f0cd69f7df934949d`; v8 overlay
`ef64204ebe3bf0d6d8b973dbbb2b15f665b152f182824eb7f21fa6e29b48d748`;
D41 delta `a57f5a8b15def9088dfbfbe654560982a207166364f77668022256f3428c5fb2`
(reconstructed D41 `step_profile.hpp` hash matched
`839c8fe7b10be29324d200779ffdb65f1a35928456f869a1e3f176ff4d4f886c`).

## Verification

Red probes against the unmodified D41 header (GCC 16.2.1, one CPU core):

```
CAP gpu_steps=0 unavailable=1 pool_ovf=1 frame_ovf=0
OVL host_wall_ns=10000000 host_gap_ns=2000000 host_stage_attn_ns=8000000 gpu_wall_ms=10.000 gpu_gap_ms=2.000 gpu_stage_attn_ms=8.000 host_clamps=0 gpu_clamps=0
CAPT captures=1 replays=1 route_fused=2 shared_fused=2 suppressed=1
```

The probes reproduce finding 1 (two-lane 40-layer multiplicity), finding 2
(2 ms gap instead of 4 ms on both clocks, zero clamps), and finding 4 (2/2
instead of 1/1 on one cold replay).

`test_step_profile.cpp` now has 17 tests (11 original updated + 6 new:
`union_overlap_reports_missing_time`,
`dual_prefill_stage_multiplicity_fits_pool`,
`capture_suppresses_execution_counters`,
`device_wait_separate_from_collectives`,
`runtime_commit_propagates_sync_failure`,
`single_and_multi_run_index_attribution_equivalent`). The dual-prefill test
opens two concurrent lanes x 40 layers with actual nested stage multiplicity
(including index, engram chunk and sharded-collective scopes; ~1,498 scopes /
~2,998 events) and asserts no pool/frame/stack overflow and one GPU sample.
The overlap test scripts host/GPU spans [1,5] and [3,7] ms over a 10 ms step
and asserts gap 4 ms, overlap 2 ms, zero clamps. Worker-lane test expectations
updated to union coverage (host gap 2 ms/overlap 1 ms; GPU gap 0.75 ms/overlap
0.25 ms).

Commands run after the last source/test edits:

```
taskset -c 0 g++ -std=c++20 -O2 -Wall -Wextra -Werror -Ikernels/runtime/src test_step_profile.cpp -o test_gcc && ./test_gcc
# SUMMARY: 17 run, 0 failed (stderr 0 bytes)
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
taskset -c 0 clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
  -fno-sanitize-recover=all -fno-omit-frame-pointer -g -Ikernels/runtime/src test_step_profile.cpp -o test_clang && ./test_clang
# SUMMARY: 17 run, 0 failed (stderr 0 bytes)
```

Runtime syntax checks (no links/GPU): GCC 16.2.1 `-std=c++20 -O2 -Wall -Wextra
-Werror -fno-fast-math -ffp-contract=off -fsyntax-only -D__HIP_PLATFORM_AMD__`
on `collectives.cpp`, `dspine2.cpp`, `engine.cpp` (`HM_TIER1_EAGER_FUSIONS=0`)
and `forward.cpp` both `0` and `1`; Clang 23.1.8 same flags on
`collectives.cpp`, `engine.cpp`, `forward.cpp`; GCC syntax on
`kernels/runtime/tests/test_runtime.cpp`. All exited 0.

Disabled-path TLS probe (GCC 16.2.1, `-std=c++20 -O3 -fPIC -S`) constructing
`StepScope`, `StageScope`, `LaneScope` from a pointer parameter:

- Old header function entry: `t_step_owner@TLSDESC` + `@TLSCALL` before
  `testq %rdi,%rdi` (TLS access retained on null path).
- New header: `testq %rdi,%rdi; je .L47` where `.L47` is `ret`; first TLS
  access occurs only after non-null and enabled checks. Disabled profiler and
  null pointer skip ownership/TLS work; `LaneScope` also skips it.

Patch algebra (strict forward/reverse):

```
git apply --check -C3 --whitespace=error d47_profile_delta_vs_v8.patch (on v8)  PASS
apply delta on v8; diff -rq vs edited tree                                        EMPTY
git apply --check -R -C3 --whitespace=error delta (on patched v8); apply -R;
  diff -rq vs v8                                                                  EMPTY
```

Static scans (whole-file scope via `--files`, so pre-existing runtime hits are
included):

- `perf_redflag_scan.py --files step_profile.hpp forward.cpp collectives.cpp`:
  40 hits (15 HIGH, 25 CHECK). Changed-line hits are the 14 profiler atomics
  (Justified: opt-in concurrent dual-lane frame/event cursors, relaxed atomics,
  no production-path change) and zero new sync/allocation/lock/log lines; all
  other hits are pre-existing runtime code outside the D47 changes. No new
  HIGH hit was introduced by this repair.
- `ml_redflag_scan.py --files ...`: 28 CHECK, 0 HIGH. New changed-line hits
  are 4 `std::isfinite` guards rejecting nonfinite GPU timing samples
  (Justified); remaining hits are pre-existing runtime NaN/seed/sample checks.

## Limitations

- No `hipcc`, GPU, target cluster, network, or linked `test_runtime` execution
  was performed. Runtime changes are syntax-checked only; stage numbers on
  silicon, observer overhead, output parity, and real hardware overlap remain
  unverified. Fake-event tests exercise the collector and the commit helper,
  not linked HIP kernels.
- `kMaxFrames=4096` / `kMaxGpuEvents=8192` cover the complete ordinary
  dual-prefill per-layer schedule with ~2.7x margin. Extreme schedules beyond
  4,095 non-suppressed scopes (e.g., many-tile multi-slot prefill or maximal
  YOCO multi-span batches) still take the existing overflow path: exact host
  timings, GPU marked unavailable, no end-event sync.
- GPU interval union adds one `hipEventElapsedTime` query per root frame after
  the single end-event sync. No extra synchronization or per-layer work is
  added, but profiled steps pay those host queries at finish time.
- `moe_shared_ms` remains zero where shared experts are fused into grouped /
  dedup / persistent target kernels (`shared_fused` counts calls/replays), as
  in D41.
- `DeviceWait` isolates `check_device_error` synchronization; transport
  collectives remain under `collectives_ms`.
