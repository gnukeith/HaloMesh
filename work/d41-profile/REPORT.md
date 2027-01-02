# D41 Step Profile (opt-in `HALOMESH_STEP_PROFILE=0|1`)

## Result

Added a header-only collector (`kernels/runtime/src/step_profile.hpp`) and 5 small call-site integrations. `HALOMESH_STEP_PROFILE` is strict (`0` or `1` only; absent = off, invalid value fails `runtime_options`). Off-path scopes are a null check only: no clock read, no `hipEvent*`, no heap allocation, no launch, no logging.

Per step, host wall is `steady_clock` from `forward_execute` entry (before `resolve_drafts`, i.e. before the first submission) to commit in `finish()` (after `propose_batch` + final `check_device_error` + sink status, before profiler sync). GPU spans are recorded on the owning stream at the same boundaries from the step start event through the commit event; `finish()` syncs the end event **once**, then computes elapsed spans. GPU time is never copied from host dispatch time. Warm graph replay is measured by outer stage events; capture inner events are suppressed (appended as host frames) while the outer stage still brackets capture+replay.

Output is stack-formatted, no per-step allocation, emitted every 128 committed steps and once more at teardown (bucket reset on emit). Buckets: phase `decode|prefill|mixed` x M buckets `{0,1,4,8,9,16,24,32,40,64,128,256,512,1024,2048,4096,8192,16384}` x S buckets `{0,1,2,3,4,5,6,7,8,16,32,64,128,256}`; fields are per-step averages over `n` in that bucket. Both host and GPU lines print `unaccounted_gap_ms`; if a bucket has host samples but no usable GPU sample, a `clock=gpu unavailable=1` line is printed instead of fake zero GPU spans.

## Deliverables and Hashes (SHA-256)

| File | Lines | SHA-256 |
| --- | ---: | --- |
| `d41_profile_delta_vs_v8.patch` | 1767 | `a57f5a8b15def9088dfbfbe654560982a207166364f77668022256f3428c5fb2` |
| `d41_profile_overlay_vs_b8.patch` | 25641 | `4dbb2d034fc1de692a84e7f29a75196a434bf1a9191171d6a51722cccfe995e3` |
| `test_step_profile.cpp` | 950 | `b5a136519bd8bc10d6b8a987a817b865d0ef2a6ddfd862c2df99a67bbbeeb583` |

Inputs: base `db0143abed1c91c5c69f984f0cd69f7df934949d`; v8 overlay
`cand_c_v8_overlay_vs_b8.patch` verified
`ef64204ebe3bf0d6d8b973dbbb2b15f665b152f182824eb7f21fa6e29b48d748`.
`step_profile.hpp` itself is 806 lines, `839c8fe7b10be29324d200779ffdb65f1a35928456f869a1e3f176ff4d4f886c`.

Delta vs v8 (6 files, +1145/-87):

| File | + | - |
| --- | ---: | ---: |
| `kernels/runtime/src/step_profile.hpp` | 806 | 0 |
| `kernels/runtime/src/forward.cpp` | 250 | 87 |
| `kernels/runtime/src/engine.cpp` | 65 | 0 |
| `kernels/runtime/src/collectives.cpp` | 15 | 0 |
| `kernels/runtime/src/runtime_internal.hpp` | 8 | 0 |
| `kernels/runtime/src/dspine2.cpp` | 1 | 0 |

Overlay vs b8: 42 files, +20219/-1228 (the 41 v8 files plus `step_profile.hpp`; zero ABI/header/control-plane/transport edits beyond v8).

## Stage Attribution (integrated, exclusive spans)

Nested spans subtract the **direct child's inclusive** span, so each stage field is exclusive and `sum(stage_exclusive) + gap == wall` (per side; overlapping siblings can push the sum past wall, then gap clamps to 0 and `clamps` increments).

| Field | Instrumented boundaries |
| --- | --- |
| `draft_ms` | `resolve_drafts` (deferred DSpine2/draft work), `propose_batch` in `finish()`, all `mtp_seed` seed blocks |
| `engram_ms` | n-gram hash + `prefetch.post`; `apply_engram` (wait, dequant, GEMM, AR, gate) |
| `index_ms` | `index_queries` (dense + dist), `idx_wq_b` q/weights prep, `idx_wk` key prep/rms/rope |
| `attn_mla_ms` | `do_attention_layer` (QKV front, window/compress, MLA, WoA/WoB), warm attention graph replay, kv-only prologue |
| `moe_route_ms` | gate linear + gate allgather, route/bucket/job setup, `OutputReduction::begin`, fused/graph-folded route calls |
| `moe_routed_ms` | grouped / dedup / persistent routed+shared expert body, warm FFN graph replay (outer stage) |
| `moe_shared_ms` | explicit separate-shared span (currently 0: all target MoE bodies fuse shared into the routed kernel/grouped grid; `shared_fused` counts those calls/replays) |
| `norm_ms` | HC projection/sinkhorn + pre-RMSNorm; post HC collapse/`hc_post` + final norm; kv-only normalize |
| `collectives_ms` | `OutputReduction::begin/finish`, `reduce` (all ARs), `gather_columns`/`allgather_columns`, `allgather_equal/index/engram`, `gather_full_logits*`, `F32HostReduction`, `exchange_inline/idle`, `check_device_error`, `dspine2_allgather_topk` (all subtract as nested children) |
| `lm_head_ms` | `projection.prepare` (head GEMM/argmax/readback/picks) and lazy `projection.load` |
| `sampling_ms` | `verify_sharded_unfiltered_batch`, verify/sample decision blocks, per-row sample+check+emit, token sink callbacks, `Heads::sample` |
| `rollback_ms` | spec snapshot journal, `valid_rows` rollback, predecessor saves (DFly/DSpine2 batch & per-run), `capture_prefix`, post-target DSpine2 save/capture |
| `target_graph_ms` | CP graph capture+replay whole-target bracket (`HALOMESH_CP_GRAPH=1`) |
| `unaccounted_gap_ms` | everything not above (embed rows, row metadata H2D, `record_consumed`, dispatch glue, launch gaps); explicit residual, clamped >= 0 |

Every stage scope passes `e.stream` (including lane B's own stream). `dual_prefill` attaches a `LaneScope` in both compute lanes so B's events land on stream B and frame allocation/records are atomic; `Stage::Norm/Collectives/...` frames from both lanes are siblings under the root and subtract correctly inside their own lane.

Graph/capture/replay accounting (`captures`, `replays`, `suppressed`, `route_fused`, `shared_fused`):

- `CaptureSuppressGuard` wraps `graph.begin ... launch ... graph.end`, `run_mr_ffn_stage` capture, and CP target capture. Inner `StageScope`s still log host frames (`suppressed_frames++`) but consume no events; the outer stage/graph scope records start before and end after replay+reduction so graph GPU cost is one honest outer span.
- Warm `DecodeGraph`/`MrFfn` replay bumps `replays`; FFN replays bump `route_fused`+`shared_fused` because norm/route/routed/shared are folded in the graph. CP replay (whole 40-layer target + engram waits) is `target_graph_ms`; its worker collectives are folded there.
- `capacity`: 2048 reusable timing events + 2048 frames + 16 nesting depth preallocated once at `workspace_init` (opt-in). Depth overflow -> `stack_overflows`; frame overflow -> `frame_overflows`; event exhaustion -> `gpu_pool_overflows`, marks GPU unavailable for that step, skips sync, keeps exact host timings. `init` partial failure destroys created events and returns false.

## Fake API / Error Coverage (`test_step_profile.cpp`)

`FakeClock` (scripted ticks) + `FakeEventState` (`create/destroy/record/sync/elapsed_ms`, per-record stream + delta timeline, failure injection). 11 tests:

`env_parser_strict`, `disabled_zero_overhead` (operator-new counter=0, clock/event calls=0; uninitialized prof idle), `bucket_mapping_and_phase` (all M/S cases, mixed phase), `nested_stack_exclusive_host_and_gpu` (nested Index/Collectives/Rollback/etc exact host+GPU and S bucket), `mixed_phase_sampling_target_graph_and_set_bucket` (set_bucket final M/S/phase; capture suppress; graph/fused counters), `exact_formatting_and_interval_emission` (exact two-line bytes, reset, tiny buffer false, n=2 averaging, explicit GPU unavailable line), `overflow_clamping_and_error_safety` (partial ops reject, null clock, partial init destroy 7/8, backward clock, negative GPU delta clamp, NaN/Inf, elapsed failure, sync failure, record failure, event-pool overflow, stack depth overflow 4, frame overflow 3, GPU sum>wall clamp, abort-no-sync then clean next step, idempotent shutdown), `capture_suppress_guard`, `worker_thread_isolation_and_lane_attach` (unattached worker ignored; LaneScope B events on B stream), `concurrent_lane_frames` (two LaneScope threads, 50 nested scope pairs each), `multi_bucket_and_409647_prefill` (50*8192+47 split).

Commands (all `taskset -c 12`):

```
g++ -std=c++20 -O2 -Wall -Wextra -Werror -Ikernels/runtime/src test_step_profile.cpp -o /tmp/.../test_gcc
./test_gcc        # 11 run, 0 failed
clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
  -fno-sanitize-recover=all -fno-omit-frame-pointer -g -Ikernels/runtime/src \
  test_step_profile.cpp -o /tmp/.../test_clang
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 ./test_clang
                  # 11 run, 0 failed, zero sanitizer/LSan diagnostics
```

Also syntax-checked every patched runtime `.cpp` with GCC 16.2.1 `-std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsyntax-only -D__HIP_PLATFORM_AMD__` (both `HM_TIER1_EAGER_FUSIONS=0` and `forward.cpp` with `=1`), plus `kernels/runtime/tests/test_runtime.cpp` syntax and Clang 23.1.8 syntax on the 4 edited `.cpp` files. All clean. (Pre-existing `tokenizer.cpp` doesn't build under this Clang/libstdc++ combo; untouched and not in delta.) No `hipcc`, GPU, cluster, cargo, commit, or tracked edits run.

## Patch Algebra (strict forward/reverse)

```
git apply --check -C3 --whitespace=error d41_profile_delta_vs_v8.patch  (on archived v8)     PASS
apply delta on v8; diff -rq vs edited tree                                                   EMPTY
git apply --check -R -C3 --whitespace=error delta (on patched v8); apply -R; diff vs v8       EMPTY
git apply --check -C3 --whitespace=error overlay_vs_b8.patch (on archived b8)                PASS
apply overlay on b8; diff -rq vs edited tree                                                 EMPTY
git apply --check -R -C3 --whitespace=error overlay (on patched b8); apply -R; diff vs b8     EMPTY
git diff --check v8                                                                          clean
```

## Static Scans (delta vs v8)

`perf_redflag_scan.py --base v8`: 21 hits (1 HIGH, 20 CHECK), all Justified/False positive:
- `HIGH HOST_SYNC` `engine.cpp:753` **Justified**: `step_prof_event_sync` = the single end-of-step `hipEventSynchronize` in `finish_step` for elapsed reads; opt-in only; zero per-layer syncs.
- `ATOMIC_OR_VOLATILE` x14 **Justified**: profiler-only counters needed for concurrent dual-lane scopes (frame/event cursor + pending/total counters); relaxed atomics, no lock in prod. Off path untouched.
- `BENCH_CODE_TOUCHED` (`step_profile.hpp` new) **False positive**: opt-in collector only; default off has no clock/event/alloc/log; no kernel/dispatch change.
- `REMOVED_FAST_PATH` x4 + `REMOVED_CORRECTNESS` x1 **False positive**: lines re-wrapped in braces/scopes (`fuse_hc_sink`, `cp.replay`, Engram hash/post, `verify_sharded_unfiltered_batch`); all calls/branches preserved verbatim.
- `find_litter.py --base v8`: 0 candidates. PII/local-path/trailer grep on deliverables: 0 hits.

## Unresolved Limits / Explicit Unavailable

- No `hipcc`, GPU run, or linked `test_runtime` execution here. Stage numbers on silicon are unmeasured; only host helpers + syntax were executed. No hardware performance or review claim.
- `moe_shared_ms` is only true when a separate shared kernel exists. In this checkpoint shared is fused inside grouped/dedup/persistent target kernels (and graph replays); `shared_fused` gives the count (calls/replays), not a separate ms split. `route_fused` likewise counts fused-route kernels and FFN graph replays where route is folded into `moe_routed_ms`.
- Inner stages inside a warm graph (Norm/Index/Route/etc.) do not emit per-layer scopes; their GPU time is in the outer `attn_mla`/`moe_routed` replay span (`replays` >0). Cold capture host frames are capture cost, not steady-state dispatch cost. CP graph folds all target work into `target_graph_ms`.
- GPU spans are event-to-event stream timeline spans; they include stream-idle waits between submissions (e.g. host spin/RDMA wait), not pure SM busy time. True overlap (A/B lanes) shows as larger exclusive sums; gap clamps to 0 and `clamps` increments rather than reporting negative residual/overlap ms.
- Profiled boundary: `forward_execute` entry -> sink commit. Rank-0 `step_plan_build`/broadcast and `snapshot_publish` are outside host wall; `resolve_drafts`/head/propose inside. `sink.emit` callback/tokenizer text is inside `sampling_ms`.
- `kMaxGpuEvents=2048`, `kMaxFrames=2048`, depth 16. Exhaustion makes GPU unavailable (`ovf`; host exact) instead of partial/guess. Frame/stack overflow marks host gap; GPU unavailable only if event pool/record/elapsed/end-sync fails.
- Periodic output at `step_counter % 128 == 0` and final teardown; counters (`errs/ovf/clamps/captures/replays/...`) cumulative since init, bucket ms fields reset to per-step averages. No acceptance counters added.

Cleanup: scratch `/tmp` repo/archives/binaries removed; only `work/d41-profile/` deliverables remain.
