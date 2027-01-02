# Fair Chunked Prefill & Mixed Decode Scheduling at 128K on 3x `gfx1151`

> **Status: SIMULATION & DESIGN ONLY (not measured hardware tok/s).**
> All throughput, latency, and rolling-window figures below come from the reproducible CPU discrete-event simulator in [sim_scheduler.py](sim_scheduler.py) (`results.json`, 924 primary + 108 sensitivity configurations). No cluster node, desktop GPU, or tracked repository file was touched.

## Bottom Line

Token-axis chunked prefill alone cannot satisfy `PRIORITIES.md` on 3x `gfx1151` TP=3 sparse MoE models because distinct-expert reads explode immediately with chunk size: at `C = 64` tokens, DeepSeek V4.1 Flash (`384` experts, top-6) activates `243.8 / 384` experts (`62.53 GB/rank`, `295 ms` pure DRAM at `212 GB/s/rank`), and Mistral 5 Flash (`512` experts, top-10) activates `367.1 / 512` experts (`61.53 GB/rank`, `290 ms` DRAM). Small chunks (`C = 16..256`) collapse cold prefill to `84..552 tok/s` while still dropping decode to `8.4..20.8 tok/s/stream`; large chunks (`C = 1024..4096`) reach `2,168..3,666 tok/s` cold prefill but stall decode to `3.2..8.4 tok/s/stream` and blow the `500 ms` tool-return budget (`1.0..3.7 s`).

The best proven mechanism in primary-source engines is **Layered Prefill** (`arXiv:2510.08055`, implemented in Gufo `policy.rs:138-218`): keep the prefill chunk above the MoE compute ridge (`C = 2048`), split it vertically into `G = 8..10` layer groups (`~40..80 ms` each with YOCO on DeepSeek), interleave decode steps between groups, piggyback decode onto the final group, preempt cold prefills at the next layer-group boundary using a `~20..23 MB` scratch activation buffer, and run short cached tool returns (`<= 512` tokens) unsplit with overlapped prefix restore. On DeepSeek V4.1 Flash (`C_streams = 2, tau = 4.0, 636 GB/s, 150 TFLOPS, 10 ms` overhead), `yoco_layered_c2048_g8` cuts cold prefill wall time from `895.0 s+` (incomplete in `b8_mixed`) to `73.3 s` (`1,787.6 tok/s`, `21.3x` faster than `b8_mixed`), raises rolling-10s minimum decode from `20.8` to `26.8 tok/s` (`3.2x` faster than `piggyback_c512`'s `8.4 tok/s`), and cuts worst-case tool-return TTFT from `12,323 ms` (`b8_mixed`) to `620.5 ms` (`527.5..545.5 ms` at `THEORY.md`'s measured `730.8 GB/s, 5 ms` overhead).

**Honest hardware gap:** Hitting `>= 40 committed tok/s` simultaneously on `C = 2, 4, 8` independent 128K streams under uniform independent MoE routing is **not solvable by scheduler tuning alone** on `636 GB/s`. Even with zero prefill running, DeepSeek decode-only caps at `36.7 tok/s` (`C=2, tau=4.0`), `29.1 tok/s` (`C=4, tau=6.0`), and `19.3 tok/s` (`C=8, tau=6.0`); Mistral 5 Flash caps at `27.4 / 20.1 / 14.0 tok/s` (`C=2/4/8, tau=3.2`). Reaching `>= 40 tok/s/stream` at `C = 4..8` requires reducing bytes read per committed token via higher lossless speculative acceptance (and lifting `b8`'s `MAX_VERIFY_TOKENS_PER_SLOT = 8` for suffix/template hits), real routing skew (`alpha`), lossless compression on Mistral 5 Flash, or expert-locality batching.

---

## 1. Primary-Source Specialized-Engine Survey

All repositories were inspected at pinned HEAD commits on `2026-12-29` (except Kyojin/Atlas/DeepInfer at their latest commit dates below).

| Engine & Pinned Commit | Mechanism & Primary Citations | Adaptive Chunk `C` | Decode/Prefill Coupling | YOCO / Prefix-Restore Overlap | Transferability to 3x `gfx1151` TP=3 |
|---|---|---|---|---|---|
| **SGLang** (`4775d5672993`, `2026-12-29`) | [scheduler.py:1670-1695](https://github.com/sgl-project/sglang/blob/4775d5672993/python/sglang/srt/managers/scheduler.py#L1670-L1695), [:2592-2644](https://github.com/sgl-project/sglang/blob/4775d5672993/python/sglang/srt/managers/scheduler.py#L2592-L2644), [:4966-4995](https://github.com/sgl-project/sglang/blob/4775d5672993/python/sglang/srt/managers/scheduler.py#L4966-L4995), [:6019-6062](https://github.com/sgl-project/sglang/blob/4775d5672993/python/sglang/srt/managers/scheduler.py#L6019-L6062), [:6166-6202](https://github.com/sgl-project/sglang/blob/4775d5672993/python/sglang/srt/managers/scheduler.py#L6166-L6202), [:6442-6487](https://github.com/sgl-project/sglang/blob/4775d5672993/python/sglang/srt/managers/scheduler.py#L6442-L6487); [dynamic_chunk_sizer.py:41-110](https://github.com/sgl-project/sglang/blob/4775d5672993/python/sglang/srt/managers/scheduler_components/dynamic_chunk_sizer.py#L41-L110) | Profiled quadratic latency model `f(l) = al^2 + bl + c` predicting PP chunk size from `history_len` | Piggybacked unified batch (`mix_with_running` in `--enable-mixed-chunk`) + CPU/GPU `event_loop_overlap` | HiCache L2/L3 staged prefetch (`_prefetch_ready`, `_prepare_matched_prefetch`) retries on queue-time device eviction | Good template for `event_loop_overlap` and async prefix staging; **caveat:** token-axis mixed chunks still force generic prefill attention and cause full-MoE reloads on every chunk |
| **vLLM V1** (`36735366b897`, `2026-12-29`) | [scheduler.py:159-165](https://github.com/vllm-project/vllm/blob/36735366b897/vllm/v1/core/sched/scheduler.py#L159-L165), [:805-935](https://github.com/vllm-project/vllm/blob/36735366b897/vllm/v1/core/sched/scheduler.py#L805-L935), [:3597-3607](https://github.com/vllm-project/vllm/blob/36735366b897/vllm/v1/core/sched/scheduler.py#L3597-L3607) | Single `max_num_scheduled_tokens` budget; `_effective_long_prefill_threshold` floors cap at `max_num_batched_tokens // num_eligible_reqs` (disabled when solo) | Decode-first `running` loop; remaining `token_budget` fills waiting/chunked prefills (Sarathi-Serve `arXiv:2403.02310` style) | Mamba block-aligned split (`_mamba_block_aligned_split`); EC transfer pending skip | Fair-share threshold floor + solo uncap directly transferable; **caveat:** token-budget cap ignores quadratic context depth and MoE distinct-expert cliff |
| **DeepInfer** (`cdd32f0ce582`, `2026-12-16`) | [scheduler.hpp:340-386](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce582/csrc/engine/scheduler.hpp#L340-L386), [:515-587](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce582/csrc/engine/scheduler.hpp#L515-L587); [yoco.py:1-76](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce582/deepinfer/model_executor/input_metadata/yoco.py#L1-L76) | Token-capped `max_num_batched_tokens` aligned to `cp_align` | **Non-mixed** steps: DP ranks vote via `c10d::ReduceOp::MIN` at `ALL` (`prefill_attempt_interval`) and `ANY` (`prefill_any_attempt_interval`) decode-step cadences | YOCO `compaction` vs `mask` truncation modes (`yoco_consumer_*`, `yoco_mask_swa_index_pivots`) | YOCO compaction is already HaloMesh's strongest prefill lever on DeepSeek V4.1 Flash; DP ALL/ANY vote prevents single-rank straggler stalls, though HaloMesh TP=3 is already lockstep |
| **llama.cpp** (`3e9bf4a132b4`, `2026-12-29`) | [server-context.cpp:3889-4018](https://github.com/ggml-org/llama.cpp/blob/3e9bf4a132b4/tools/server/server-context.cpp#L3889-L4018), [:4709-4716](https://github.com/ggml-org/llama.cpp/blob/3e9bf4a132b4/tools/server/server-context.cpp#L4709-L4716), [:4872-4895](https://github.com/ggml-org/llama.cpp/blob/3e9bf4a132b4/tools/server/server-context.cpp#L4872-L4895) | Fixed logical `n_batch` sliced by physical `n_ubatch` (`min(n_batch, n_ubatch)` if non-causal) | Greedy unified slot batching in `update_slots()` / `pre_decode()` | Checkpoint split at `4 + n_ubatch` and `4` tokens before prompt end (`#20288`) | Checkpoint boundary split useful for multi-turn agent caches; **caveat:** greedy `n_batch` packing lets a long prompt delay decodes when `n_batch` is large |
| **Gufo** (`1738cc78d719`, `2026-12-29`, Strix Halo specialist) | [policy.rs:11-17](https://github.com/gufo-org/gufo/blob/1738cc78d719/src/serving/text/scheduler/src/policy.rs#L11-L17), [:129-245](https://github.com/gufo-org/gufo/blob/1738cc78d719/src/serving/text/scheduler/src/policy.rs#L129-L245); [prefill.rs:43-73](https://github.com/gufo-org/gufo/blob/1738cc78d719/src/serving/text/scheduler/src/prefill.rs#L43-L73); [prefill_rate.rs:69-95](https://github.com/gufo-org/gufo/blob/1738cc78d719/src/serving/text/scheduler/src/prefill_rate.rs#L69-L95); [stall.rs:31-55](https://github.com/gufo-org/gufo/blob/1738cc78d719/src/serving/text/scheduler/src/stall.rs#L31-L55) | `unit_tokens` / `pass_tokens` / `shared_pass_tokens`; **Theil-Sen median** depth-aware `PrefillRate` estimator subtracts `yield_ms` | **Vertical layer-group interleaving** (`arXiv:2510.08055` §4.4): keeps wide chunk `C`, splits into `G = ceil(est_ms / TARGET_DECODER_WAIT_MS)` groups (`250 ms`), runs `between_groups` decode rounds; SRF + `PREFILL_AGING = 2` | Short prompts jump ahead of aged long prefills (`rank = (0, rem, arr)`); atomic wakeup stall monitor never touches GPU | **Highest-value design match for HaloMesh.** Eliminates MoE chunk-reload tax while bounding decoder wait and letting short tool returns overtake long cold prefills |
| **Kyojin** (`116a883ff213`, `2026-11-23`, Strix Halo specialist) | [chunk_il.py:12-24](https://github.com/Yamz-Labs/kyojin/blob/116a883ff213/exllamav3/generator/chunk_il.py#L12-L24), [:100-116](https://github.com/Yamz-Labs/kyojin/blob/116a883ff213/exllamav3/generator/chunk_il.py#L100-L116), [:175-211](https://github.com/Yamz-Labs/kyojin/blob/116a883ff213/exllamav3/generator/chunk_il.py#L175-L211) | Dynamic `dprio_chunk = max(256, min(max, int(dprio_s / row_s) // 256 * 256))` (default `768` rows) | `EXL3_CIL_DECODE_PRIO=1`: leader chunk shares its step with all decode-ready jobs, alternating with `slice_s` decode-only rounds; bounded deferral `min(8s, 0.18 * est)` | Short prefills (`<= EXL3_CIL_SHORT_TOK`) preempt big leader up to deferral budget | Direct blueprint for dynamic `row_s`-driven chunk sizing and bounded deferral budget between long prefills and short tool returns |
| **FreeToken** (`8a56fe0dd260`, `2026-12-28`, tiered MoE) | [prefill.md:13-73](https://github.com/FlashML-org/FreeToken/blob/8a56fe0dd260/docs/performance/prefill.md#L13-L73); [prefill.py:32-106](https://github.com/FlashML-org/FreeToken/blob/8a56fe0dd260/python/freetoken/scheduler/prefill.py#L32-L106); [scheduler.py:353-362](https://github.com/FlashML-org/FreeToken/blob/8a56fe0dd260/python/freetoken/scheduler/scheduler.py#L353-L362) | Layer-major chunk (`--max-prefill-length`, default `8192`) sized to hide HtoD expert copy behind compute | Separate prefill/decode; `ChunkedReq` suppresses intermediate `cache_req` to avoid overlap double-free | 3-currency admission (KV + 3 GDN ping-pong state slots + SWA) directly relevant to **Mistral 5 Flash** hybrid GDP | Directly explains why `Mistral 5 Flash` admission must reserve GDP state slots + SWA + KV together, and why intermediate overlapped chunks must not publish half-built prefix entries |
| **Project Maya** (`8c9921baae81`, `2026-12-29`, HIP/CUDA tiered MoE) | [prefill_chunks.hpp:33-108](https://github.com/mw00/project-maya/blob/8c9921baae81/include/maya/core/prefill_chunks.hpp#L33-L108) | 256-aligned binary search `prefill_pool_fit` (`kPreMinT = 1024`, `kPreMinSlots = 16`); trims prestage ring before shrinking `C` | Equal-split chunks for multi-GPU pipelines vs full chunks + remainder on single GPU | Prestage ring carved from loaned pool rows | Useful rule: trim prestage/scratch buffers before shrinking `C` below `1024`, avoiding the MoE reload cliff |
| **Atlas** (`eae65c07a0da`, `2026-11-16`, pure Rust unified memory) | [ab_midchunk.sh:1-40](https://github.com/Avarok-Cybersecurity/atlas/blob/eae65c07a0da/scripts/mlperf-edge/ab_midchunk.sh#L1-L40) | Mid-chunk tail capture (`AVAROK_SSM_TAIL_MIDCHUNK`) splits only cheap GDN/conv1d kernels, **zero** extra full-weight pass | Avoids extra `~17.54 GB` (`~150 ms/turn`) weight re-read on turn 2+ | Enforces `session_hash` guard in `radix_tree/snapshot.rs` to block cross-request SSM state bleed (fixed `77.31 -> 84.54` BFCL regression) | Directly transferable to **Mistral 5 Flash** GDP recurrent tail checkpointing: never split the last prefill chunk just to save a checkpoint |

**Key papers verified:**
- **Sarathi-Serve** (`arXiv:2403.02310`): stall-free batching by piggybacking decode rows onto chunked prefills. Works well for dense models, but hits the expert-union wall on sparse MoE unified-memory APUs.
- **Layered Prefill** (`arXiv:2510.08055`, MLSys): shifts preemption from the token axis to contiguous layer groups, eliminating chunk-induced MoE expert reloads (paper reports up to `70%` lower TTFT and `41%` lower E2E latency vs token-axis chunked prefill on tested MoE setups).

**Counter-evidence / failure modes found in upstream trackers:**
- SGLang mixed-chunk kernels historically fell back to generic prefill attention across decode rows (PodAttention motivation) and skewed `total_prefill_uncached_tokens` accounting.
- vLLM users report severe TTFT regressions at low concurrency when chunked prefill splits prompts unnecessarily (hence vLLM V1 disabling `long_prefill_token_threshold` when only 1 request is eligible, `scheduler.py:870-876`).
- Atlas post-mortem (`ab_midchunk.sh:8-19`): mid-chunk SSM tail snapshots corrupted cross-request prefix reuse until gated by `session_hash`.

---

## 2. Bottlenecks Found in HaloMesh `b8` (`db0143abed1c91c5c69f984f0cd69f7df934949d`)

Directly verified from `HaloMesh-dspine2/control-plane/src/scheduler.rs`, `control-plane/core/src/budget.rs`, `control-plane/src/ffi.rs`, `control-plane/src/main.rs`, and `kernels/runtime/src/{engine.cpp,schedule.cpp}`:

1. **Disconnected `DrrPlanner` (`scheduler.rs:1091-1097`):** `submit_async_with_prefix_hints` calls `plan_ragged_batch` with a **1-element slice** containing `pending_prefill_tokens: pending_u32`, `active_decodes: running_before`, `acceptance_permille: 0`, and `coalesced_tool_prefill: false`. Concurrent users never compete inside `DrrPlanner::plan`; `credit`, `cursor`, and `service` state are polluted by single-request snapshots, and `k_star` is always `0` in the planner.
2. **Stale static caps ignore active decode wall time (`scheduler.rs:34, 48-65, 465-468`, `main.rs:138`, `ffi.rs:67-73`):** `HM_MIXED_PREFILL_CHUNK_MAX = 512` hard-caps mixed batches below the MoE compute ridge (`M* ≈ 1,790` on DeepSeek, `1,264` on Mistral 5 Flash). `DEFAULT_STEP_BUDGET_MS = 120.0` minus `DEFAULT_DECODE_STEP_MS = 70.4` leaves `49.6 ms` headroom, which collapses `mixed_chunk_for_budget` (`ffi.rs:1998-2019`) straight to `min_chunk = 16` once EMA hits `~7.4 ms/tok` (simulated `84.0 tok/s` cold prefill, **~26 min** for 128K!).
3. **No tool-return priority preemption (`ffi.rs:3050-3069`, `3074-3081`):** `run_mixed_batch` serves **one** prefill slot (`slot 0`) using a round-robin cursor across all `!prefill_done` sequences. A `512`-token cached tool return cannot overtake a `128K` cold prefill, adding `1..k` full cold chunks of queueing delay (and `> 12 s` under `b8_mixed` EMA collapse).
4. **YOCO solo latch conflicts with `run_mixed_batch` (`ffi.rs:3278-3296, 3399-3400, 3507-3508` vs `engine.cpp:1339-1342`):** When a cold prompt starts solo, `run_prefill_batch` sets `HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS` and latches `prefill_yoco = true`, which sets `s->pruned_target` in the C++ runtime. The runtime enforces `batch.n_slots == 1` and `SKIP_LATE_LAYERS` on every later chunk of that sequence (`engine.cpp:1339-1342`), returning `HM_ENGINE_E_PROTOCOL` if `n_slots > 1` or `late_flags == 0`. Yet when a decode request arrives mid-prefill with `mixed_batch_enabled = true`, `EngineWorker::run` (`ffi.rs:3507-3508`) enters `run_mixed_batch`, picks the YOCO sequence first (`!seq.prefill_yoco`), packs `1 + n_decode` slots, and leaves `late_flags = 0`. *(Note: verify whether live traffic ever hits a decode arriving during a multi-chunk solo YOCO prefill; source lines above conflict directly.)*
5. **No vertical layer-group preemption and no mid-step async overlap (`ffi.rs:2117-2122, 3506-3521`):** `call_engine_step` acquires `FabricGate::begin_step()` and blocks synchronously per full 40-layer pass. There is no `G`-group yield boundary, so even without EMA collapse, a compute-efficient `C = 2048` chunk freezes decode for `582 ms` (or `1,144 ms` at `C = 4096`). Meanwhile `MAX_VERIFY_TOKENS_PER_SLOT = 8` (`scheduler.rs:34`) caps suffix/template speculation width on coding bursts.
6. **Non-mixed fallback (`ffi.rs:3509-3515`) alternates 1:1 with no fairness governor:** When `mixed_batch_enabled = false`, `prefer_prefill` toggles blindly between one full standalone prefill chunk and one decode step, ignoring rolling 10-second per-stream token deficits.
7. **Depth-blind EMA (`ffi.rs:1983-1996, 2139-2156`):** `ema.decode_step_us` lumps all `n_decode` counts and context lengths into one scalar, and `MixedPrefill` subtracts that stale scalar from mixed-step wall time. Gufo's Theil-Sen depth-aware estimator (`prefill_rate.rs:69-95`) avoids this contamination.

---

## 3. Discrete-Event Simulator Design & Verification

- **Files:** [sim_scheduler.py](sim_scheduler.py), [test_sim.py](test_sim.py), [results.json](results.json)
- **Execution (CPU 6, 512 MiB cap, zero GPU):**
  `prlimit --as=536870912 --core=0 -- taskset -c 6 python3 -m unittest discover -s work/fair-chunk-sim -p 'test_*.py' -v` -> **13/13 PASS** (`0.024 s`).
- **Model parameters (all grounded in pinned repo/checkpoint metadata):**
  - **DeepSeek V4.1 Flash 1214:** `40` layers (`kCandidateLayer = 20` -> `21/40` YOCO active layers, verified `runtime_internal.hpp:54`), `384` experts top-6, `W_rank = 4.10059 + 0.239634 * U` decimal GB (`PERF_LEDGER.md:98,148`, `0.441 GB/rank` LM head), `12.66 GF/tok/rank` (`THEORY.md` `pp4096`), `22.87 MB/seq/rank` sparse KV+index at 128K, `1.13 GF/tok/rank` indexer+top-512 attn at 128K, `DSpark` draft `1.01 GB/rank`.
  - **Mistral 5 Flash 422B (`rev 5941d164`):** `92` layers (`40 M + 36 E + 12 * + 4 -`, **no YOCO**: `dsa.sharing` has `full` through L84), `512` experts top-10, `layout.table` exact totals (`215.621 GB` routed -> `0.140378 GB/rank` per expert slot; `29.988 GB` non-routed excl. `tok_embd` -> `9.996 GB/rank` optimistic TP=3 shard incl. `1.738 GB/rank` unembed), `15.28 GF/tok/rank`, `79.69 MB/seq/rank` optimistic sharded DSA KV+index at 128K, `1.34 GF/tok/rank` indexer+top-2048 attn.
  - **Hardware default:** `636.0 GB/s` cluster (`212.0 GB/s/rank`), `150.0 TFLOPS` cluster effective (`50.0/rank`), `10.0 ms` RDMA/launch overhead per step. Sensitivity sweep covers `{636.0, 730.8} GB/s` (`THEORY.md` measured), `{120, 150, 180} TFLOPS`, and `{5, 10, 15} ms`.
  - **Key assumptions disclosed:** `t_body = max(t_mem, t_cmp)` (perfect overlap); uniform independent routing `alpha = 0` in main sweep (routing skew `alpha = 0.5` tested separately); `0 ms` Engram NVMe miss stall; `restore_bw = 10 GB/s` (`11.7 ms` DeepSeek, `80 ms` Mistral 5 Flash); adversarial worst-case tool TTFT measured by injecting the 512-token tool return **1 ms after `cold_128k` begins its first chunk/group** in a separate simulation pass.
  - **Metric discipline:** `min_rolling_10s_tok_s` checks every complete `[t, t+10 s]` window across active generation per stream (never restarted on stalls); `p99_ms` and `maxgap` measure gaps between consecutive token-delivery events (not divided by `tau`).

---

## 4. Optimal Chunk-Policy Table (Simulation Projections Only)

### A. DeepSeek V4.1 Flash 1214 (`C_streams = 2, tau = 4.0, m = 6, 636 GB/s, 150 TFLOPS, 10 ms ovh`, decode-only ceiling `36.7 tok/s`)

| Policy | `min10s` (tok/s/stream) | `p99` gap (ms) | `maxgap` (ms) | Cold 128K (s) | Cold Prefill (tok/s) | Tool TTFT `t=12s` (ms) | Tool Worst (ms) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `unbounded_prefill` (Neg Ctrl #1) | **0.0** | 109.1 | **35,412.7** | 35.3 | 3,710.8 | 6,206.5 | 6,778.8 | FAIL (freezes decode 35.4 s) |
| `halomesh_b8_mixed` (`C_min=16, 120ms`) | 20.8 | 189.2 | 261.3 | 895.0* | **84.0** | 12,473.3 | 12,323.1 | FAIL (EMA collapses `C->16`) |
| `piggyback_c64` | 11.6 | 337.4 | 348.9 | 693.5 | 189.0 | 5,846.0 | 6,082.1 | FAIL (MoE reload thrash) |
| `piggyback_c128` | 9.2 | 420.6 | 432.2 | 432.4 | 303.1 | 3,963.8 | 4,216.4 | FAIL |
| `standalone_c256` | 6.8 | 562.8 | 574.4 | 289.2 | 453.3 | 2,488.6 | 2,717.4 | FAIL |
| `piggyback_c256` | 8.4 | 462.1 | 473.7 | 237.5 | 551.8 | 2,732.2 | 2,783.0 | FAIL |
| `standalone_c512` | 6.8 | 570.4 | 581.9 | 146.5 | 894.7 | 1,476.6 | 1,614.6 | FAIL |
| `piggyback_c512` | 8.4 | 468.4 | 480.0 | 120.4 | 1,088.7 | 1,458.8 | 1,883.9 | FAIL |
| `piggyback_prio_c512` | 8.4 | 468.4 | 468.4 | 120.4 | 1,088.8 | 510.5 | 935.7 | FAIL (full-chunk wait) |
| `piggyback_c1024` (Neg Ctrl #2) | 8.4 | 468.5 | 480.1 | 60.5 | 2,167.9 | 1,460.8 | 1,884.2 | FAIL (blows 500 ms tool) |
| `standalone_c2048` | 5.6 | 682.8 | 683.6 | 42.8 | 3,063.7 | 1,196.6 | 1,750.8 | FAIL |
| `piggyback_c2048` (Neg Ctrl #2) | 6.8 | 582.0 | 582.7 | 36.3 | 3,607.6 | 1,630.7 | 2,092.6 | FAIL (blows 500 ms tool) |
| `piggyback_c4096` (Neg Ctrl #2) | 3.2 | 1,143.5 | 1,146.4 | 35.8 | 3,666.4 | 3,112.9 | 3,658.0 | FAIL (blows 500 ms tool) |
| `adaptive_prio_c2048` | 6.8 | 582.0 | 582.7 | 36.3 | 3,608.8 | 525.3 | 1,004.5 | FAIL (unsplit wait) |
| `layered_c2048_g4` | 16.8 | 260.2 | 468.4 | 59.0 | 2,220.6 | 494.9 | 716.2 | Best non-YOCO prefill |
| `yoco_layered_c2048_g4` | 23.2 | 233.0 | 468.4 | 42.9 | 3,058.8 | 517.9 | 654.6 | Strong prefill + good floor |
| **`yoco_layered_c2048_g8`** | **26.8** | **176.0** | 468.4 | 73.3 | **1,787.6** | 525.6 | **620.5** | **Best balanced (`636 GB/s`)** |
| `yoco_layered_c2048_g10` | **28.0** | **164.6** | 468.4 | 88.6 | 1,480.0 | 579.4 | **613.7** | **Highest decode floor (`76%` of dec-only)** |
| `yoco_layered_auto_c2048_t150` | 18.4 | 266.7 | 468.4 | **28.1** | **4,662.5** | 720.2 | 722.7 | Highest cold prefill (YOCO + dynamic `G`) |

*\*`halomesh_b8_mixed` did not finish 128K within the `900 s` cap (`final_ema_pre_us = 7417`).*

**Note on `maxgap = 468.4 ms`:** Across all policies using unsplit `512`-token tool returns, `maxgap` bottoms at `468.4 ms` (`453.6 ms` DRAM for `U(512) = 383.9/384` experts + `10 ms` overhead at `636 GB/s`). At `THEORY.md`'s measured `730.8 GB/s, 5 ms` overhead, that drops to **`403.9 ms`** (DeepSeek) and **`350.1 ms`** (Mistral 5 Flash).

### B. DeepSeek V4.1 Flash at `C_streams = 1, 2, 4, 8` (`yoco_layered_c2048_g10`, `636 GB/s, 150 TFLOPS, 10 ms`)

| `tau` (`m`) | `C_streams` | Decode-only (tok/s) | `min10s` (tok/s) | `p99` (ms) | Cold 128K (s) | Cold Prefill (tok/s) | Tool Worst (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `4.0` (`6`) | 1 | 54.5 | 36.4 | 128.9 | 68.0 | 1,927.0 | 577.9 |
| `4.0` (`6`) | 2 | 36.7 | 28.0 | 164.6 | 88.6 | 1,480.0 | 613.7 |
| `4.0` (`6`) | 4 | 23.4 | 19.6 | 226.7 | 124.5 | 1,053.0 | 676.1 |
| `4.0` (`6`) | 8 | 15.1 | 13.6 | 320.8 | 178.6 | 733.8 | 770.7 |
| `6.0` (`8`) | 1 | 70.1 | **49.2** | 141.2 | 75.1 | 1,746.1 | 590.1 |
| `6.0` (`8`) | 2 | 45.8 | 36.6* | 186.6 | 101.3 | 1,294.0 | 635.7 |
| `6.0` (`8`) | 4 | 29.1 | 25.2 | 262.0 | 144.8 | 905.3 | 711.3 |
| `6.0` (`8`) | 8 | 19.3 | 18.0 | 366.2 | 205.0 | 639.3 | 816.1 |

*\*At measured **`730.8 GB/s, 5 ms` overhead**, `yoco_layered_c2048_g10` (`C=2, tau=6.0, m=8`) hits **`min10s = 43.2 tok/s` PASS**, `1,523.5 tok/s` prefill, `160.9 ms` p99, `545.5 ms` tool worst (`C=1, tau=6.0`: `58.2 tok/s`, `2,073.7 tok/s`, `505.9 ms` tool worst).*

### C. Mistral 5 Flash 422B (`C_streams = 2, tau = 3.2, m = 4, 636 GB/s, 150 TFLOPS, 10 ms`, decode-only `27.4 tok/s`, NO YOCO)

| Policy | `min10s` (tok/s) | `p99` (ms) | `maxgap` (ms) | Cold 128K (s) | Cold Prefill (tok/s) | Tool Worst (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `unbounded_prefill` | **0.0** | 42,565.1 | 42,565.1 | 42.5 | 3,086.8 | 8,077.7 |
| `halomesh_b8_mixed` | 16.0 | 195.2 | 274.9 | 895.1* | **81.5** | 12,757.1 |
| `piggyback_c256` | 7.7 | 404.6 | 484.3 | 208.0 | 630.2 | 2,505.3 |
| `piggyback_c512` | 7.7 | 406.5 | 486.1 | 104.5 | 1,254.1 | 1,703.8 |
| `piggyback_prio_c512` | 7.7 | 406.5 | 406.5 | 104.4 | 1,255.1 | 811.6 |
| `piggyback_c2048` | 4.5 | 702.4 | 738.6 | 43.7 | 2,997.9 | 2,433.0 |
| **`layered_c1024_g10`** | **19.8** | **164.4** | 406.5 | 198.2 | 661.4 | **569.9** |
| **`layered_c2048_g8`** | 16.0 | 211.6 | 406.5 | 100.2 | **1,308.1** | **610.4** |
| `layered_auto_c2048_t150` | 13.1 | 262.6 | 406.5 | 75.9 | **1,726.7** | 657.3 |

### D. Sensitivity Sweep (`yoco_layered_c2048_g8` vs `halomesh_b8_mixed`, DeepSeek `C=2, tau=4.0`)

- Across `{120, 150, 180} TFLOPS` and `{5, 15} ms` overhead at `636 GB/s`: `yoco_layered_c2048_g8` holds `23.6..30.4 tok/s` (`1,583.7..1,993.0 tok/s` prefill, `601.1..644.0 ms` tool worst); `b8_mixed` stays pinned at `20.0..21.2 tok/s` (`81.9..86.3 tok/s` prefill, `12,003.8..12,643.1 ms` tool worst).
- At `THEORY.md` measured `730.8 GB/s`: `yoco_layered_c2048_g8` reaches `25.2..33.2 tok/s`, `1,703.4..2,200.3 tok/s` prefill, and `527.5..571.7 ms` tool worst (`18.5..22.3x` better tool TTFT than `b8_mixed`).
- **Warm prefix (`64`-token uncached tail, `C=2` decoding):** At `636 GB/s, 10 ms` overhead, the `64`-token tail itself takes `310.2 ms` (DeepSeek) / `305.1 ms` (Mistral 5 Flash) due to MoE expert activation (`U(66) = 248/384`). Serialized restore adds `11.7 ms` (DeepSeek) or **`80.0 ms`** (Mistral 5 Flash). Overlapped restore removes the restore tax, leaving `266.3 ms` at `730.8 GB/s, 5 ms` (DeepSeek), still `16 ms` above the `250 ms` warm-prefix target unless routing locality or weight compression shrinks the `64`-token sweep.

### E. What It Takes to Hit `>= 40 tok/s/stream` at `C = 2, 4, 8` (Physical Feasibility Check, `730.8 GB/s, 5 ms ovh`)

| Model & Verify Width | `C=1` `req_tau` | `C=2` `req_tau` | `C=4` `req_tau` | `C=8` `req_tau` |
|---|---:|---:|---:|---:|
| DeepSeek `m=1` (no spec) | 1.11 | 1.35 | 1.81 | 2.69 |
| DeepSeek `m=6` (uniform `alpha=0`) | 2.41 | 3.65 | 5.81 | **9.09** |
| DeepSeek `m=8` (uniform `alpha=0`) | 2.83 | 4.41 | **7.04** | **10.67** |
| DeepSeek `m=8` (**hypothetical `alpha=0.5` skew**) | n/a | 2.73 | 4.05 | 5.87 |
| Mistral 5 Flash `m=1` (no spec) | 2.08 | 2.32 | 2.79 | 3.67 |
| Mistral 5 Flash `m=4` (MTP depth 3, uniform) | 3.07 | 3.91 | **5.41** | **7.79** |

Notice the `alpha = 0` vs `alpha = 0.5` gap: **measuring real routed expert union `U` per step on live coding/mixed traces is the single highest-leverage diagnostic missing from `PERF_LEDGER.md`.**

---

## 5. Recommended Chunk-Budget Policy & Piggyback Trigger to Prototype Next

1. **Fix the `b8` YOCO vs `run_mixed_batch` protocol conflict immediately** (`ffi.rs:3278-3508` vs `engine.cpp:1339-1342`): never enter `run_mixed_batch` (`n_slots > 1, late_flags = 0`) on a sequence whose `pruned_target` is latched, OR allow the runtime to execute YOCO-pruned layer groups independently of concurrent decode slots.
2. **Adopt `yoco_layered` (Gufo-exact `arXiv:2510.08055`) as the primary mixed prefill+decode path:**
   - **Chunk size `C`:** Keep `C = 2048` for cold prompts `>= 1024` tokens (above the MoE ridge, avoiding the `C = 16..512` reload cliff). Use `C = remaining` unsplit for short tool returns (`<= 512` tokens) so a `512`-token return never pays two `400 ms` expert sweeps.
   - **Dynamic layer groups `G`:** Size `G = clamp(ceil(est_chunk_ms / target_group_ms), 1, max_groups)` with `target_group_ms = 60..100 ms` when decodes are active (giving `G = 8..10` on DeepSeek full and `G = 4..8` on YOCO, avoiding Amdahl over-splitting when YOCO halves the layer count), and `G = 1` when solo.
   - **Piggyback trigger:** **Piggyback** all active decode streams onto: (a) **unsplit short tool returns (`<= 512` tokens)** and (b) **the final layer group (`g = G - 1`)** of a layered prefill chunk (saves one `decode_only` weight sweep per chunk for `< 1%` extra FLOPs). Run standalone `decode_only` between intermediate groups `g = 0..G - 2` (do **not** piggyback on `g = 0..G - 2`, which would stall emission across groups).
   - **Mid-group tool-return preemption:** Allocate one extra `[2048, hidden]` BF16 activation buffer (`~21 MiB` DeepSeek, `~23 MiB` Mistral 5 Flash) so a `<= 512`-token cached tool return preempts a cold 128K prefill at the **very next layer-group boundary** (`~45..90 ms` wait instead of `1.0..1.8 s`).
   - **Overlapped prefix restore:** Start restoring cached KV/prefix pages asynchronously (`io_uring`/RAM DMA) before entering the step loop; never block `decode_only` steps while waiting for restore, and never publish intermediate `ChunkedReq` prefix entries while a chunk is in flight (FreeToken `scheduler.py:353-362`).
   - **Hybrid Mistral 5 Flash state:** Add 3-currency admission (KV + 3 GDP ping-pong state slots + SWA, per FreeToken `prefill.py:94-106`) and mid-chunk GDP tail checkpointing (no split last chunk, per Atlas `ab_midchunk.sh`) guarded by `session_hash`.
   - **Replace `DrrPlanner`'s single-user dispatch call (`scheduler.rs:1091-1097`)** with a real live-queue planner tracking per-stream rolling 10-second commit deficit (`>= 400 tokens / 10 s`), boosting decode-only steps whenever any stream dips below `43 tok/s` (`+7.5%` margin), and replacing scalar `ema` with a depth-aware Theil-Sen estimator (Gufo `prefill_rate.rs`).
3. **Next deciding hardware test (lead operator only, after pre-deploy review gate):** Log per-step distinct active experts `U`, exact step wall time, and `decode_step_us` vs `(n_decode, ctx)` on 3x `gfx1151` during a `C = 2` 128K decode + cold 128K arrival + 512-token tool return, then A/B `yoco_layered_c2048_g8` (with `mid_group_preempt` + `short_tool_unsplit`) against `b8`.
