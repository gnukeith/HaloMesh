# HaloMesh `b8` Tier-0 131K Hot-Path Patch Report, Part 2

Dev-only work pinned to CPU 5 (`ulimit -v 524288` for `-O2` host tests, peak RSS `9.5 MiB`). No `hipcc`, GPU, remote host, or cluster access happened. No tracked files or `/workspace/HaloMesh-dspine2` were modified.

## Deliverables

All outputs live in `work/b8-tier0-131k-part2/`:

- Patch: [b8_tier0_131k_part2.patch](file:///workspace/HaloMesh/work/b8-tier0-131k-part2/b8_tier0_131k_part2.patch) (`658` lines, `9` files, `+214 / -66`, SHA-256 `2a259ad203dfa361754c1ab8a8ee57246858df25599fd18bd31c26cfa3f5f9fe`).
- Host tests: [test_tier0_part2.cpp](file:///workspace/HaloMesh/work/b8-tier0-131k-part2/test_tier0_part2.cpp) (`170 passed, 0 failed` under GCC 16.2.1 `-O2`, Clang 23.1.8 `-O2` with byte-identical output, and Clang ASan+UBSan `-O1 -g`).
- This report: [REPORT.md](file:///workspace/HaloMesh/work/b8-tier0-131k-part2/REPORT.md).

## Documented Base and Composition

This patch stacks directly on top of **`db0143abed1c91c5c69f984f0cd69f7df934949d` + `LH-DEC3` (`b8_tier0_131k_hotpath.patch`)**. Stacking avoids duplicating `graph_eligible`, `decode_row_shape`, `ffn_warmed`, and `long_graph` plumbing in `forward.cpp`, `engine.cpp`, and `runtime_internal.hpp`.

Verified patch application checks (`--whitespace=error-all`, zero fuzz, forward and reverse):

1. `db0143ab` + `LH-DEC3` -> `b8_tier0_131k_part2.patch`: **PASS** (forward and reverse).
2. `db0143ab` + `LH-DEC3` + `LA-DEC2` (`b8_decode_accel.patch`) -> `b8_tier0_131k_part2.patch`: **PASS** (forward and reverse). Note that `LH-DEC3` and `LA-DEC2` have one pre-existing 6-line overlap in `kernels/runtime/src/runtime_internal.hpp:983`; resolve it by keeping `LA-DEC2`'s `kDecodeRows[] = {1..16}` with `LH-DEC3`'s `decode_row_shape` and `decode_shape` (mathematically identical to `rows - 1` when `kDecodeRows` is `1..16`). Everything else in `LA-DEC2` (`k_compress_step`, `k_decode_groups`, `SuffixStats`, `gcount`, `control-plane/`) applies untouched and composes directly with `part2`.

## What Changed

```text
 kernels/hip/linear.hip                   | 53 +++++++++++++++------
 kernels/hip/router.hpp                   |  9 ++--
 kernels/include/halomesh_kernels.h       |  6 +++
 kernels/runtime/src/collectives.cpp      | 34 ++++++++++++--
 kernels/runtime/src/dspine2.cpp          | 19 ++++++--
 kernels/runtime/src/engine.cpp           | 10 ++++
 kernels/runtime/src/forward.cpp          | 57 ++++++++++++++---------
 kernels/runtime/src/runtime_internal.hpp | 13 +++++-
 kernels/runtime/src/runtime_ops.hip      | 79 ++++++++++++++++++++++++++------
 9 files changed, 214 insertions(+), 66 deletions(-)
```

### 1. Long-Context Sparse Attention HIP Graphs (`pos >= 512`, `ctx = 131,072`)

- `kernels/runtime/src/runtime_ops.hip`:
  - Extended `k_attn_kv_build<true>` so a non-null `topk` pointer gathers `desc->rows * (cr ? kIndexTopK : 0)` sparse picks per step directly through `desc->table` (`kPageTableStride = 8192`) instead of identity `0..groups(cr)-1` through `kDecodePages = 4`.
  - Checked per-row `avail = (desc->p0 + qrow + 1) / cr`: entries with `col >= avail` or `pos == -1` zero and mask cleanly to `-1`; corrupt picks (`pos < -1` or `pos >= avail` with `col < avail`) fail closed with `HM_INVALID_ARGUMENT` and zero the row.
  - Extended `k_decode_update` with optional `const uint32_t *topk = nullptr` to emit per-row sparse indices (`lo - d->start + i` for window columns, `row_idx[c]` when `c < avail && row_picks[c] < avail`, else `-1`) while keeping the ring update and rollback journal identical to eager attention.
  - Extended `decode_gather(..., bool reuse, bool sparse)` to launch the sparse grid (`kWindow + rows - 1 + (reuse ? 0 : rows * kIndexTopK)`) and pass `e.topk_pos`.
- `kernels/runtime/src/runtime_internal.hpp`:
  - Added `decode_sparse_width(cr) = kWindow + (cr ? kIndexTopK : 0)` (`640` for both `cr = 1` and `cr = 2`, `128` for `cr = 0`; short-context `decode_width(2) = 384` stays unchanged).
  - Added `static_assert` proofs that `M <= 16` fits inside `kSoloKvWidth` (`8,335 <= 148,760`) and `kAttnIdxBatchBytes` (`40,960 <= 10,485,760`).
  - Added a separate `e.long_attn_graphs` vector (`std::size(kDecodeRows) * kLayers * rc.slots`, `3.2 KiB` host metadata for `5` shapes or `10.2 KiB` for `16` shapes with `LA-DEC2`) and `bool long_attn_warmed[std::size(kDecodeRows)]{};` so short-context graphs (`e.graphs`) and long-context sparse graphs never alias across `short -> long -> short` transitions.
- `kernels/runtime/src/engine.cpp`: allocated `e.long_attn_graphs` alongside `e.graphs` and reset/cleared both in `workspace_free()`.
- `kernels/runtime/src/forward.cpp`:
  - Enabled `long_graph` in `target_layers` to call `ensure_pages` and upload `DecodeState` (`64 B` at `e.arg_host_buf[0..64)`, disjoint from `LH-DEC3`'s metadata tail at offset `64`), while keeping `cp_graph` short-context only.
  - Graphed all 32 non-indexer attention layers (`L0, L1` window-only; `8` rebuild layers `L3, L9, L15, L21, L25, L29, L33, L37`; `22` `reuse = true` layers) in `target_stage` and `do_attention_layer`, keeping the 8 indexer layers (`2, 8, 14, 20, 24, 28, 32, 36`) eager. Added a fail-closed guard returning `HM_ENGINE_E_PROTOCOL` if `long_attn` ever reaches an indexer or KV-source layer.
  - `e.topk_pos` and `e.decode` stay at fixed workspace pointers across replays; `d.table` and `d.ring` update dynamically per step inside `DecodeState`.
  - When `LA-DEC2` expands `kDecodeRows` to `{1..16}`, `M = 9` and all other odd widths automatically gain all 32 graphed non-indexer attention layers with zero `k_decode_groups` changes (non-indexer layers never call `k_decode_groups`).

### 2. Zero-`hipStreamSynchronize` `check_device_error()` via Coherent Mirror in `k_signal_seq`

- `e.device_error` stays in cached VRAM (`MTYPE_NC`), `e.device_error_host` stays `nullptr`, and `e.device_error_mapped` stays `false`, avoiding the 8.4x `MTYPE_UC` spin-poll slowdown documented in `engine.cpp:402-409`.
- `kernels/runtime/src/engine.cpp`: pointed `e.device_error_mirror` at byte offset `+64` inside the already-allocated 4,096-byte coherent `e.gpu_sync_flag` page (separate 64 B cache line, zero extra allocation), zeroed with `__ATOMIC_RELEASE` at init and cleared to `nullptr` in `workspace_free()`.
- `kernels/runtime/src/runtime_ops.hip`: updated `k_signal_seq` to accept optional `const uint32_t *device_error` and `uint32_t *device_error_mirror`. When both are non-null, it loads `*device_error` with `__hip_atomic_load(..., __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)`, stores non-zero error codes monotonically into `*device_error_mirror` (`__HIP_MEMORY_SCOPE_SYSTEM`), runs `__threadfence_system()`, and release-stores `seq` to `*flag`. Existing dual-prefill `ops::signal_seq` callers omit the optional arguments and are unchanged.
- `kernels/runtime/src/collectives.cpp`:
  - `sync_producer_impl` passes `e.device_error` and `e.device_error_mirror` to `ops::signal_seq` and reports `mirrored = true` only when the spin loop observes `flag == seq`.
  - `clear_device_error` zeros `*e.device_error_mirror` with `__ATOMIC_RELEASE` alongside the queued `hipMemsetAsync(e.device_error, 0, 4, stream)`.
  - `check_device_error` calls `sync_producer_impl(e, 0, &mirrored)` and loads `*e.device_error_mirror` with `__ATOMIC_ACQUIRE` when `mirrored` is true: **0 `hipStreamSynchronize`, 0 blocking `hipMemcpy`**. On spin timeout or when spin-sync is disabled/uninitialized, it retains the existing `hipStreamSynchronize` / `hipMemcpy` path and fails closed identically.

### 3. `TopK = 3` Fused `route_schedule_and_quant` Specialization for `dspine2_moe_top3`

- `kernels/hip/router.hpp`: templated `route_row<bool Bucket, unsigned TopK = 6>` with `static_assert(TopK >= 1 && TopK <= 8)`, replacing the three hardcoded `6` literals with `TopK` and preserving exact `sqrt(softplus(z))`, `!isfinite` rejection (`HM_NONFINITE`), ascending tie-break, and `route_weight` math.
- `kernels/hip/linear.hip`: templated `route_schedule`, `route_schedule_and_quant`, and `launch_dedup` on `unsigned TopK = 6`, and exported `hm_topk3_dedup_schedule` and `hm_topk3_dedup_schedule_u2` (`p.m` in `1..16`, `p.topk == 3`). `hm_topk6_dedup_schedule[_u2]` validation and behavior are unchanged.
- `kernels/include/halomesh_kernels.h`: declared `hm_topk3_dedup_schedule` and `hm_topk3_dedup_schedule_u2`.
- `kernels/runtime/src/dspine2.cpp`: updated `dspine2_moe_top3` to fail closed if `!L.gate_bias_all` and call `hm_topk3_dedup_schedule[_u2]` whenever `rows <= 16 && (e.tier1_fusions || !L.experts_u2_dev)` (covering `bs = 1`, `rows = 8` and `bs = 2`, `rows = 16`). `rows > 16` stays on the existing unfused loop.

## Exact Launch and Sync Reduction Table (`ctx = 131,072`)

All launch/sync counts below are exact code traces from `forward.cpp` (`pair_qkv = 1`, `p0 >= 512`), `dspine2.cpp` (3 stages per draft step), and `LH-DEC3/REPORT.md`. Modeled ms/step savings use `2.5 us` per eager launch (`~1.5-2.0 us` net per absorbed graph launch after `hipGraphLaunch` overhead). **No target GPU timings were measured in this session.**

Note on `L0` and `L1`: `L0` runs `hc_pre_rmsnorm` once under `t1=1` (no prior FFN); `L0` and `L1` have `cr = 0` (`defer_window_shared` at `M > 1`, `defer_window_m1` at `M = 1`). All other 30 non-indexer layers have `cr in {1, 2}` and fuse `hc_pre_rmsnorm` into the prior FFN under `t1=1`.

### Standalone (`part2` delta on top of `LH-DEC3`)

| Mechanism | `M=1` (`t1=1`) | `M=1` (`t1=0`) | `M=6/8/12/16` (`t1=1`) | `M=6/8/12/16` (`t1=0`) | `M=9` (`+LA-DEC2`) |
|---|---:|---:|---:|---:|---:|
| Target 1: 32 non-indexer attn HIP graphs | **-257** (`289 -> 32`) | **-480** (`512 -> 32`) | **-319** (`351 -> 32`) | **-482** (`514 -> 32`) | **-319** (`t1=1`) / **-482** (`t1=0`) |
| Target 2: `check_device_error` mirror (`forward.cpp:2420,2471`) | **-2 `hipStreamSynchronize`**, **-2 `hipMemcpy`** (+2 tiny `k_signal_seq`) | same | same (+`n_sampled` at `:2756`) | same | same |
| Target 3: `dspine2_moe_top3` (3 stages/draft step) | **-3** vs `t1=1` (`6 -> 3`); **-6** vs unfused 3-launch (`9 -> 3`) | **-3** (`9 -> 6`) | `bs=1..2`: **-3** vs `t1=1` / **-6** vs unfused | `bs=1..2`: **-3** | `bs=1` (`rows=8`): **-3** vs `t1=1` / **-6** vs unfused |
| **Modeled ms/step saved (Target 1 + 3 net)** | **`~0.39-0.53 ms`** | **`~0.73-0.97 ms`** | **`~0.49-0.65 ms`** | **`~0.73-0.97 ms`** | **`~0.49-0.65 ms`** |

### Stacked (`LH-DEC3` + `LA-DEC2` + `part2` vs stock `db0143ab`)

| Mechanism | `M=1` (`t1=1`) | `M=6 / M=8` (`t1=1`) | `M=8` (`t1=0`) | `M=9` (`+LA-DEC2`, `t1=1`) | `M=16` (`t1=1`) |
|---|---:|---:|---:|---:|---:|
| `LH-DEC3`: `select_local` gate (`L2/8/14/20`) | 0 | **-44** (`-54` at `p0=131K`) | **-44** (`-54` at `p0=131K`) | **-44** (`-54` at `p0=131K`) | 0 *(already on)* |
| `LH-DEC3`: 40 FFN/MoE HIP graphs | **-160** | **-280** | **-440** | **-280** *(unlocked by `LA-DEC2`)* | **-280+** |
| `LH-DEC3`: 5 pinned H2Ds + compact cand score | 5 pinned, `-66.4%` dead waves | 5 pinned, `-66.7%` dead waves | 5 pinned, `-66.7%` dead waves | 5 pinned, `-66.7%` dead waves | 5 pinned, `-66.7%` dead waves |
| `part2`: 32 non-indexer attn HIP graphs | **-257** | **-319** | **-482** | **-319** *(unlocked by `LA-DEC2`)* | **-319** |
| `part2`: `k_signal_seq` mirror (`check_device_error`) | **-2 sync, -2 memcpy** | **-2 sync, -2 memcpy** | **-2 sync, -2 memcpy** | **-2 sync, -2 memcpy** | **-2 sync, -2 memcpy** |
| `part2`: `TopK=3` fused `route_schedule_and_quant` | **-3** vs `t1=1` (**-6** vs unfused) | **-3** vs `t1=1` (**-6** vs unfused) | **-3** | **-3** vs `t1=1` (**-6** vs unfused) | **-3** vs `t1=1` (**-6** vs unfused) |
| **Combined host dispatches cut/step** | **-420** (and -2 sync/memcpy) | **-646** (`-656` at `p0=131K`) | **-969** (`-979` at `p0=131K`) | **-646** (`-656` at `p0=131K`) | **-602+** |
| **Modeled ms/step saved (net, excl. sync wait & Target 3 waves)** | **`~0.63-0.85 ms`** | **`~0.99-1.32 ms`** | **`~1.47-1.95 ms`** | **`~0.99-1.32 ms`** | **`~0.92-1.22 ms`** |

*(Modeled sync-wait savings from removing 2x `hipStreamSynchronize` + 2x blocking `hipMemcpy` are additional and depend on ROCm driver latency on `gfx1151`. On a `~30-83 ms` step at `131K`, total dispatch savings are roughly `1-2%` solo plus reduced command-processor gaps inside layers.)*

## Host Verification Results

Commands executed on CPU 5 (`taskset -c 5`):

- `g++ -std=c++20 -O2 -Wall -Wextra -Werror -I.../kernels/include -I.../kernels/hip test_tier0_part2.cpp` under `ulimit -v 524288`: **EXIT 0**, `SUMMARY: 170 passed, 0 failed`, `0.02s`, peak RSS `9,728 KiB`.
- `clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I.../kernels/include -I.../kernels/hip test_tier0_part2.cpp` under `ulimit -v 524288`: **EXIT 0**, `SUMMARY: 170 passed, 0 failed`, `0.02s`, peak RSS `9,720 KiB`.
- `diff -u out_gcc.txt out_clang.txt`: **EXIT 0 (byte-identical)**.
- `clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all` (`detect_leaks=1`, `halt_on_error=1`): **EXIT 0**, `SUMMARY: 170 passed, 0 failed`, 0 leaks, 0 UB. *(Run without `ulimit -v` because ASan reserves large virtual shadow memory.)*
- Note: one test bug was caught on the first run (`ignore_topk` mutant overflowed `kv_buf` because `d.groups(cr) = 131,073 > 640`), plus an unused constant (`kEngineErrProtocol`). Fixed by bounding `sim_attn_kv_build_decode` with `kv_cap` (recording `kHmInvalidArg` on overflow) and deleting the unused constant, then re-ran all three passes.

Coverage summary:
- Sparse long-context `k_attn_kv_build<true>` + `k_decode_update` vs eager reference: `pos in {0, 511, 512, 1024, 65536, 131072}`, `M in {1, 6, 8, 9, 12, 16}`, `cr in {0, 1, 2, 4}` (shuffled non-identity page tables, missing physical page masking, ring wraparound, rollback journal, `L3 -> L4` `reuse=true` parity, `1M` `logical = 8191` boundary, bad latent scale `HM_NONFINITE`, corrupt picks `-2` and `== avail`, stale entries past `col >= avail`). Note: `cr = 4` tests the generic `avail = (pos + 1) / cr` math; the model itself uses `cr in {0, 1, 2}`.
- Graph state machine: `short -> long -> short`, `M = 8` and odd `M = 9`, zero aliasing between `e.graphs` and `e.long_attn_graphs`.
- `k_signal_seq` mirror: `err = 0`, `HM_NONFINITE (3)`, `HM_INVALID_ARGUMENT (1)`, sticky first-error preservation, sticky mirror across subsequent `k_signal_seq`, `clear_device_error` reset, 20 ms timeout fallback, spin-sync disabled fallback, separate `+64 B` cache line, and `device_error_host == nullptr && !device_error_mapped`.
- `TopK = 3` fused `route_schedule_and_quant` vs unfused `k_moe_route` + `build_schedule`: all `M = 1..8` plus `M = 9, 12, 16` (`split = true`), `round_bf16 in {0, 1}`, ties (`{0, 1, 2}`), `softplus` boundary near `z = 20`, duplicate experts across all 16 rows (`long_count = 3`, ascending slot order), `NaN` logit / `-Inf` bias (`HM_NONFINITE` + valid deterministic IDs), and `TopK = 6` regression check.
- 11 negative controls (all proven failing on mutation): `use_decode_pages_4`, `ignore_topk`, `use_short_cr_width`, `drop_avail_guard`, `alias_short_long_graphs`, `skip_mirror_store`, `overwrite_mirror_with_zero`, `skip_clear_mirror`, `tie_prefer_larger`, `skip_isfinite`, `trunc_copyout`.

### Slowdown and PII Scan on Patch Added Lines

- `alloc`, `lock`, `log`, `debug_flag`, `fp64`, `wave64`, `sleep`, `pii_or_path`, `emdash`: **0 hits**.
- `sync` (`2` hits) and `blocking_copy` (`1` hit): pre-existing fallback lines in `collectives.cpp` (`device_error_mapped` / spin-disabled / spin-timeout branches); the hot path (`gpu_spin_sync && rdma_zero_copy && gpu_sync_flag && device_error_mirror`) executes **0** `hipStreamSynchronize` and **0** `hipMemcpy`.

## Unverified / Pending Qualification Steps

1. **`hipcc` cross-build (`gfx1151`, Release):** No `hipcc` compile was executed here. Apply `LH-DEC3` (+ optional `LA-DEC2` with the 1-hunk `runtime_internal.hpp:983` resolution) + `b8_tier0_131k_part2.patch` on the build host and run:
   - `cmake -B build -DTARGET_GPU_ARCH=gfx1151 -DCMAKE_BUILD_TYPE=Release -DHALOMESH_TIER1_EAGER_FUSIONS=ON` and `cmake --build build -j` (zero warnings/errors).
   - Run `qualify-kernels.sh` (or the repo's equivalent ISA audit) verifying wave32, `0` VGPR/SGPR spills, and `0` FP64 ops in `k_attn_kv_build<true>`, `k_decode_update`, `k_signal_seq`, `route_schedule<..., 3>`, and `route_schedule_and_quant<..., 3>`.
2. **Independent pre-deploy review gate (`ops/AGENTS.md`):** Require independent non-author model review plus verified rollback to signed `b8` before pushing any binary to cluster nodes.
3. **On-device correctness (`test_runtime` / `test_v16` / `fabric_parity`):**
   - Run `test_v16` checking `hm_topk6_dedup_schedule[_u2]` regression and add/run `hm_topk3_dedup_schedule[_u2]` device parity against `k_moe_route` + `hm_moe_decode_dedup[_u2]` across `M = 1..16`, `round_bf16 in {0, 1}`, ties, NaN logits, and duplicate experts.
   - Run `test_spin_sync` + a real `HM_NONFINITE` injection through `k_signal_seq` verifying `e.device_error_mirror == HM_NONFINITE` and `gpu_sync_timeouts == 0` on `gfx1151` (`__HIP_MEMORY_SCOPE_AGENT` load seeing L2 `atomicCAS` in `MTYPE_NC`).
   - Run `fabric_parity` / `eval9` comparing eager (`HALOMESH_HIP_GRAPHS=0`) vs graphed (`=1`) on `M in {1, 6, 8, 9, 12, 16}` at `pos in {0, 511, 512, 1024, 65536, 131072}`, including `short -> long -> short` transitions and speculative rollback journal checks, requiring 0 bit diffs on greedy SHA-256 and matching `temp > 0` draws.
4. **Cluster A/B gate (`perf_gate.py`):** Run `n >= 5` (`n >= 10` for `< 2%` deltas) interleaved ABBA pairs at fixed TDP/clocks tracking all four contract dimensions (TTFT cold/warm/queued, decode tok/s solo/aggregate/floor/ITL p99, cold prefill tok/s, exact lossless parity) at `ctx = 131,072` with `HALOMESH_TIER1_FUSIONS=1`, confirming `gpu_sync_timeouts == 0` and clean teardown.
