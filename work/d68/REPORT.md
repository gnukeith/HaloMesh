# D68 report: composed d62 spec telemetry + d66 step profile delta vs reference-v8

Status: **preliminary development composition, not approved**. No GPU build/run, no target visit, no performance claim. Inputs: `cycle/d62/delta_vs_v8.patch` (`30c9841f…`) and `cycle/d66_profile_delta_vs_v8.patch` (`0f7460b8…`), baseline `../reference-v8` (read-only).

## Deliverables (all under `work/d68/`)
- `combined_delta_vs_v8.patch` — fresh reference-v8 → combined delta (10 files, `+8175/-117`).
- `CONFLICT_LEDGER.md` — per-hunk conflict ledger + preserved conditions.
- `PLAN.md`, `REPORT.md` — this record.
- `logs/` — full-suite and syntax outputs; `logs/patch_apply_check.txt`.

### Files changed in combined delta
`kernels/runtime/{CMakeLists.txt,src/{collectives.cpp,dspine2.cpp,engine.cpp,forward.cpp,runtime_internal.hpp},src/spec_telemetry.hpp,src/step_profile.hpp,tests/test_spec_telemetry.cpp,tests/test_step_profile.cpp}`.
- `spec_telemetry.hpp`, `step_profile.hpp`, `test_spec_telemetry.cpp` are verbatim inputs (hashes below); `test_step_profile.cpp` verbatim from d66.
- `collectives.cpp` +15, `dspine2.cpp` +1 = d66 hooks only; `CMakeLists.txt` adds both host-test targets (`-Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`, Threads).
- `include/halomesh_runtime.h` and `runtime.map` byte-identical → **no ABI/export expansion**.
- No target math/RNG/reduction/sampling/graph semantics changed. One composition fix: hoisted `uint32_t remaining = UINT32_MAX;` out of d66's inner sampling `{}` to run-item scope (same per-run init/assignment) because d62's post-rollback `observe_verify_decision` uses it; caught by syntax compile.

## Verification (CPU core 6, one job, no network/GPU)
Fresh copy of reference-v8 → `git apply --check` PASS, `patch -p1 --dry-run` PASS, `patch -p1` tree identical to composed tree. Commands:
```bash
cd work/d68/scratch/verify
git apply --check ../../combined_delta_vs_v8.patch
patch -p1 < ../../combined_delta_vs_v8.patch
# host suites (GCC 16.2.1 and Clang 23.1.8, -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -pthread)
g++/clang++ -I kernels/runtime/src kernels/runtime/tests/test_step_profile.cpp -o step
g++/clang++ -I kernels/runtime/src kernels/runtime/tests/test_spec_telemetry.cpp -o spec
taskset -c 6 ./step ; taskset -c 6 ./spec
./spec --dump-json | python3 -B cycle/d62/validate_telemetry_json.py   # file arg used in run
# syntax all modified TUs:
g++/clang++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
  -D__HIP_PLATFORM_AMD__ -DHM_TIER1_EAGER_FUSIONS=0 -Iinclude -Isrc -I../include -I../transport/include \
  src/{forward.cpp,engine.cpp,collectives.cpp,dspine2.cpp}
```
Results:
- `test_step_profile`: GCC + Clang **28 run, 0 failed** (`logs/step_profile_{gcc,clang}.txt`).
- `test_spec_telemetry`: GCC + Clang **checks=107451 failures=0** (`logs/spec_telemetry_{gcc,clang}.txt`); positive diagnostics use anonymous seqpacket socketpair/tmpfile, other cases only exercise fd rejection (pipe/memfd/abstract/stdio).
- `validate_telemetry_json.py`: **OK lines=1164 steps=30 periodic=5 detail=1121 end=3 drain=5 missing_detail=255** (`logs/telemetry_json_validate.txt`).
- GCC + Clang syntax on all 4 modified TUs: **OK** (`logs/syntax_g++.txt`, `logs/syntax_clang++.txt`).
- Both standalone input patches also dry-run clean on separate reference-v8 copies.

## Conflict summary (details/hashes in `CONFLICT_LEDGER.md`)
1. `runtime_internal.hpp`: keep both includes/fields/helper; `cyclic_verify_exchange` optional decision arg untouched.
2. `runtime_options`: both env parsers appended (profile then telemetry), both setters + telemetry configure/fd block; invalid flag still fails startup.
3. `run_step`: kept d62 lock/brace early-exit shape; `finish_publication(false/true)` placed immediately after each branch's d62 `stamp_end()` (preserves telemetry wall exactly; still after cleanup+snapshot and before failure log/emit); `maybe_emit_step_profile` after telemetry finalize/periodic. `run_worker` keeps d66 publication/emit; rank-0 telemetry only.
4. `forward_execute`: telemetry flags/phases/bookkeeping retained; d66 StageScopes wrap them: draft HostPhase outside resolve StageScope; proposal HostPhase inside Draft StageScope; rollback HostPhase inside Rollback StageScope; Sampling StageScope encloses `verify_sharded`+`track_decision`, decision sampling scope, and emit scope (with d62 committed-count/complete_stream vs plain branch inside); plain complete_plain inside row Sampling scope; `verify_phase.stop()` before `finish()`.
5. `engine_release_fabric`/`workspace_free`: d66 profile final flush/shutdown in `workspace_free`; d62 drain/stop + `drained` complete flag after it; retention early-returns unchanged.

## Timing / sync / early-exit / publication / overlap interactions
### Disabled/off
- Telemetry off: `parse_output_config` accepts unset/0; `configure(false)` leaves `state_/diag_` null; `begin_step`/`finalize_step_queued`/`maybe_emit_periodic`/`emit_drain`/`stop_output` are pointer no-ops; `HostPhase` sees `enabled()==false` → zero clocks; `seq_lookup` gen bump only if enabled; forward `spec_telem_on` gates plan/add/decision/observe/complete.
- Profiler off: no `StepProfiler`, no 8192 `hipEventCreate` pool; `step_prof(e)` returns null; Step/StageScope ctor no clock/event/frame; CaptureSuppressGuard still runs with null (no depth change); graph notes/finish_publication/maybe_emit null checks. Cost is pointer/branch calls per scope, no alloc/clock/event/log.
- Both off: run_step still does `begin_step()` pointer check, `finish_publication(null)`, `maybe_emit_step_profile` null check; nothing serialized.

### Sync / GPU clock
- Every StageScope/StepScope records 2 stream events when profile GPU mode on (pool 8192; overflow→incomplete step rejected). `finish_step` records end event then **`hipEventSynchronize(end_event)`** inside `seal_step` (forward_execute `finish()`); `end_ns_` host wall is captured before sync, so profile host wall excludes its own sync wait, but telemetry `stamp_end` is after forward_execute returns and **absorbs that sync + event-record overhead** when both enabled. `verify_phase` stops before `finish()` so it excludes seal sync; `proposal_phase`/finish includes profile Draft scope boundary only.
- Telemetry adds no sync (`timing_scope:"host_wall_no_added_sync"`): MSG_DONTWAIT atomic seqpacket sends, one retry, no poll/join/thread/signal change.
- Graph capture suppresses stage accounting (`CaptureSuppressGuard`), stores per-graph api-dispatch/observable properties; non-observable replay increments `fusion_unobservable` rather than attributing inner dispatch.
### Early exit / abort
- `StepScope` destructor aborts unsealed sample; open frames/guards count `unfinished_scopes`; seal failure (event sync or pool/stack/frame overflow) returns `HM_ENGINE_E_HIP` → run_step failure; pending profile discarded. `rows==0` after StepScope → abort, no publish. Graph/capture failures abort capture without publishing properties; `reset`/`begin` clear profile.
- Telemetry begins before `step_plan_build`; build/broadcast/forward/image-clear/snapshot failure stamps end and finalizes failed step (`failed_steps`, pending streams→failed); zero-record success/no-draft step is dropped (no record); kind==3 slot cancels recorded; `error` returns fail without periodic emit.
### Publication
- Profile sample sealed deferred in `finish()`; `finish_publication(ok)` after image cleanup+`snapshot_publish` publishes success, discards failure. Periodic summary every 128 engine steps after ++counter; normal teardown in `workspace_free` emits final summary + shutdown/reset (retention/wedged early paths skip this, same as d66). Buckets reset on emit.
- Telemetry finalizes step immediately; periodic aggregate every 128 steps; release emits drain (`complete=drained`) once + final diag snapshot then stop closes fd idempotently. Sink drops/failures accounted in health; diagnostic snapshot survives. Both cadences align at steps 128,256…; telemetry finalize+periodic precedes profile stderr summary, and profile publish happens before telemetry finalize, both after `stamp_end` so emission is outside both timed walls.
### Inclusive/exclusive overlap
- Profile: host stage = frame inclusive − host_child nested frames; union coverage of root spans; `overlap = Σexcl − union`, `gap = wall − union`; GPU same from event elapsed + start offsets; nested/parallel lane frames overlap explicitly.
- Telemetry: `wall` = begin_step→stamp_end includes plan build+broadcast+execute+image-clear+snapshot publish; `verify_phase` = target_layers through mtp_seed/save; `proposal_phase` = propose_batch only (inside `finish`), `Draft` HostPhase = resolve_drafts; JSON `draft_ms` = draft_ns includes proposal, `draft_gen_ms` = proposal subset (non-proposal draft = `draft_ms−draft_gen_ms`, matching `phase_ns(Draft)`); rollback HostPhase only per-run rollback block (other Rollback StageScopes unmeasured by telemetry).
- Both on: telemetry HostPhase clocks + decision/complete work land inside profile stage frames (never subtracted); profile StageScope ctor/dtor/clock/event record overhead lands inside telemetry phases (e.g., Proposal phase starts after Draft StageScope opens and stops before it closes). Profile host wall excludes snapshot/publish that telemetry wall includes; profile GPU elapsed can include d62 host-induced stream gaps only where events bracket stages, while host `gap` exposes between-stage time. Combined-on numbers are perturbed diagnostics; use off/off for speed.

## Direct telemetry vs modeled/derived data
**Direct measurements**
- d62: per-step `wall_ms` (host wall, no added sync), exact accepted/rejected/all-accepted/truncated/plain/cancelled/failed counts, per-position proposed/reached/accepted, reject depth hist, slot & allocation-generation counters, verify rows/waste, host phase accumulators (Draft/Proposal/Verify/Rollback); aggregate by S bucket/slot/generation; sink health bytes/attempts/drops; 128-step periodic + drain snapshots; live diag.
- d66: host `step_wall_ns` + per-stage exclusive ns; GPU event root/stage exclusive ms, gap/overlap; captures/replays/suppressed/unobservable counts; route/shared API dispatch counts; overflow/error/clamp/incomplete/stale/unfinished counters; exact bucket by phase/M/S; emitted summary reset per bucket.
**Modeled / derived (not raw hardware events)**
- d62 `committed_per_ms` = committed/wall (includes build/broadcast/publish), `row_proxy_value` = verify_rows/committed, `draft_ms` includes proposal unless subtracted, aggregate `detail_chunks`/`dropped` fold; `device_elapsed_ms:null`, `expert_traffic:"unavailable"`, `timing_scope:"host_wall_no_added_sync"`.
- d66 `overlap_ms`/`unaccounted_gap_ms` are interval-union arithmetic over root spans (nested lane overlap counted in sum-exclusive−union); GPU gap uses root elapsed vs stage union; `shared_ms_in_moe_routed=1` and `moe_shared_ms` are structurally zero (shared folded into routed APIs), `route_api_dispatch`/`replays` attribution via graph properties; host/GPU clamps mark negative/nonfinite corrections; bucket averages divide by `n` (host ns→ms via 1e-6, GPU ms directly).

## Missing direct telemetry (separate from modeled above)
- No TTFT/first-token, per-token ITL/timestamps, queue/enqueue-wait, scheduler or `step_mu`/`fabric_mu` wait (begin_step after lock), no batch arrival/visible/completion split, no streaming slowest-stream/p99.
- No breakdown of plan_build/broadcast/image_clear/snapshot_publish inside telemetry wall or profile wall; no `check_device_error`/proposal host split in CSV? (profile has stages, telemetry proposal; but build/publish absent).
- No expert activation traffic, DRAM/HBM bytes, bandwidth, FLOPs, cache hit/miss/KV eviction, RDMA/RDMA latency/bytes, NVMe engram latency, thermals/clocks; `expert_traffic` explicitly unavailable.
- No direct GPU stage timeline inside captured graph replay (only graph props/observable flag); `fusion_unobservable` says timing unavailable; no per-layer index/attn/MoE exact sublayer time when fused (MoeShared 0/folded).
- Worker ranks 1/2 have no spec telemetry (rank-0 only) and no profile emit in retention/wedged teardown; profile has no output file (stderr only), telemetry one-way socket no ack.
- Events dropped by 64 KiB record cap/backpressure and missing detail chunks (`missing_detail` in validator) are accounted but content unknown; `--dump-json` synthetic; no live engine integration test on target.

## Checksums (SHA-256)
```
30c9841f242098bcfb035e23fb8029d2dbdf6d84f7a21f696760f602555be417  cycle/d62/delta_vs_v8.patch
0f7460b8335fbbe0a6ed13563fa0e93e071f9234f278c619b1477bd4df4a4a5d  cycle/d66_profile_delta_vs_v8.patch
4702d5449d4f8950ce1be18bd3aeae80ee96f7306e4518b279c836d799720a9c  work/d68/combined_delta_vs_v8.patch
68d3e3327e4fe68de9a5d834e9acb87fad6593e197f296cb89978a81f974949d  spec_telemetry.hpp
1202a98c0e570ed6c978d7827bc0821dcdc4347899b53b6365d823ed5202b281  step_profile.hpp
20e7e0467ff865748c8c6b0a5533da25b1783a2720337fbbc26c98655fa42d23  test_spec_telemetry.cpp
c37ecfc132c7984ff19fbe2285998bed215066d01479bdafdf9fcfdb4d7773d3  test_step_profile.cpp
```
Also in `SHA256SUMS`.

## Limitations / unanswered
- Host-only: no gfx1151 compile/link, no HIP event timing measurement, no real socket fd from engine startup, no 3-rank RDMA, no 409,600-token parity/timing; CMake config not run (needs hipcc/kernel archive).
- Composition assumes reference-v8 exact tree; any drift requires fresh apply. `test_spec_telemetry` added to CMake beyond d62 patch (source verbatim) for both-suite parity; review should confirm scope.
- `step_profile` final flush skipped on workspace_free retention/wedged early returns; d62 drain still runs on `!drained` with `complete=false` (intentional preserved).
- Combined-on timing is perturbed (profiler end-event sync in telemetry wall; telemetry host phases inside profile frames); use single-feature/off controls for hardware comparison.
- Independent independent reviewer review still required; **not self-approved**.
