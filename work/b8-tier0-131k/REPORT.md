# HaloMesh `b8` Tier-0 131K Hot-Path Patch Report (`db0143ab`)

All work is dev-only (CPU 5, `ulimit -v 524288`, peak RSS `19.25 MiB`), zero GPU/hipcc/desktop access, zero tracked edits, zero edits to `/workspace/HaloMesh-dspine2`. Outputs live in `/workspace/HaloMesh/work/b8-tier0-131k/`.

- Patch: [b8_tier0_131k_hotpath.patch](/workspace/HaloMesh/work/b8-tier0-131k/b8_tier0_131k_hotpath.patch) (391 lines, 6 files, `+187 / -37`, applies cleanly with `git apply --check --whitespace=error` against `db0143ab`, zero fuzz).
- Host verifier: [test_tier0_131k.cpp](/workspace/HaloMesh/work/b8-tier0-131k/test_tier0_131k.cpp) (183/183 pass under both `g++ 16.2.1` and `clang++ 23.1.8` with `-std=c++20 -O2 -Wall -Wextra -Werror`).

## Exact Patch Diffstat & `file:line` Changes

```text
 kernels/hip/index.hip                    | 10 +++-
 kernels/runtime/src/dspine2.cpp          | 71 ++++++++++++++++++++++++----
 kernels/runtime/src/engine.cpp           |  1 +
 kernels/runtime/src/forward.cpp          | 79 ++++++++++++++++++++++----------
 kernels/runtime/src/runtime_internal.hpp | 15 ++++--
 kernels/runtime/src/runtime_ops.hip      | 48 +++++++++++++++++++
 6 files changed, 187 insertions(+), 37 deletions(-)
```

### 1. `select_scores` `M >= 10` cliff (`kernels/hip/index.hip:620-632`)
- **Audit result:** `select_local<512, 0, false, true>` (`index.hip:267-382`) is mathematically identical to `select_pass` (both token top-512 and block top-2048 passes), non-cooperative (30 VGPRs, 16,456 B LDS per CTA per `PERF_LEDGER.md:493`), strictly ascending in tie-breaking, and overflow-free up to `HM_CONTEXT_MAX` (`1,048,576`): `wave_winners` (`selection.hpp:68`) clamps `tied` to `rank <= 2048`, so 16 waves sum to at most `32,768 < 65,536`, while `above < 2048`.
- **Change:** Replaced `p.n <= 40960u || 2u * p.m >= HM_TARGET_WGPS` with proportional WGP occupancy tiers:
  - `p.n <= 40960u`: all `M >= 1` (unchanged).
  - `p.n <= 65536u + HM_TOP_TOKENS && 5u * p.m >= HM_TARGET_WGPS`: `M >= 4` on 20 WGPs (covers `L2/L8/L14` `cr=2` at `ctx = 131,072`, including `p0 = 131,072` + verify rows where `n = 65,540`).
  - `p.n <= 131072u + HM_TOP_TOKENS && 10u * p.m >= 3u * HM_TARGET_WGPS`: `M >= 6` on 20 WGPs (covers `L20` `cr=1` at `ctx = 131,072`, including `p0 = 131,072` + verify rows where `n = 131,080`).
  - `2u * p.m >= HM_TARGET_WGPS`: `M >= 10` for any `N <= HM_CONTEXT_MAX` (unchanged).
- **Why `M = 1..3` (65K) and `M = 1..5` (131K) stay on `select_pass`:** `PERF_LEDGER.md:494` measured `m=1, n=131072` via `select_pass` at `0.118 ms` and `m=26, n=65536` via `select_local` at `0.191 ms`. At `M = 1, N = 131,072`, `dim3(2, 1)` puts only 1 WGP on `512 KiB x 6 = 3.0 MiB` of logits, which risks regressing past `0.118 ms` without a silicon measurement. `test_tier0_131k.cpp` still proves `select_local` is bit-exact for `M = 1` as well, so the threshold can be widened once `halomesh_kernel_bench` measures `M = 1, 4` on `gfx1151`.
- **Reconciliation vs `AUDIT.md` launch count (`+41`):** Exact code trace of `index.hip:504-530` shows `select_pass(true, maxima)` takes the 1-launch `select_local<512, 32, true>` whenever `blocks = (n + 7) / 8 <= 16,384`.
  - At `p0 + M == 131,072`: `L2/8/14` (`n = 65,536`, `8,192` blocks) and `L20` (`n = 131,072`, `16,384` blocks) each drop from `12` launches (`11` token + `1` block) to `1` launch -> **`44` launches/step saved** (not `41`).
  - At `p0 == 131,072, M == 8`: `L20` hits `n = 131,080` (`16,385` blocks > `16,384`), so `select_pass(true, maxima)` also drops into the 11-launch radix path (`22` launches -> `1` launch) -> **`54` launches/step saved** (`3 * 11 + 21`).
  - At `M = 4, 5`: `L2/8/14` drop `12 -> 1` -> **`33` launches/step saved**.

### 2. Lifting the 512-token HIP graph cap & pinned step metadata (`runtime_internal.hpp:986-995,1295`, `engine.cpp:251-252`, `forward.cpp:1344-1356,1380,1460-1495,1614-1695,2353-2386`)
- **All 5 blockers preventing full-layer `pos > 512` HIP graph capture:**
  1. **Indexer bypassed in short-context graph (`forward.cpp:540-590,984`):** `decode_gather()` skips `index_queries()` entirely because `n <= 512`. Past 512 tokens, `hm_index_iu8[_with_maxima]` and `hm_select_tiled[_with_maxima]` run with host-side scalar `p.n = (p0 + cnt) / cr`, `stride`, and variable `gridDim` / `tiles` per token. Replaying them as a single graph requires either `hipGraphExecKernelNodeSetParams` updates each step or bucketed fixed-width graphs with masked lengths.
  2. **`kDecodePages = 4` page-table cap (`runtime_internal.hpp:1998`, `runtime_ops.hip:867-873`):** `k_decode_groups` only copies `kDecodePages = kIndexTopK / kWindow = 4` entries (`512` tokens) into `seq_page_table_tmp`, and `forward.cpp:969` passes `table_stride = 4`. At `131K`, `used_pages = 1,024` (`kPageTableStride = 8,192` at 1M).
  3. **`k_attn_kv_build<true>` identity-order gather (`runtime_ops.hip:1353-1382`):** Hardcodes `topk = nullptr` and reads groups `0..groups(cr)-1` directly from `desc->table`, instead of sparse `e.topk_pos`.
  4. **`k_decode_update` identity picks (`runtime_ops.hip:1387-1404`):** Writes `picks[i] = i <= pos ? i : -1` for DFly/DSpine2 and passes `picks = nullptr` to `shared_kv_index`.
  5. **`e.device_error` cannot be made coherent (`engine.cpp:402-409`, `collectives.cpp:966-979`):** `AUDIT.md` suggested replacing `check_device_error()`'s 2x `hipStreamSynchronize` with a coherent load of `e.device_error_host`. Source inspection shows `e.device_error_host` is intentionally `nullptr` (`device_error_mapped = false`): placing `device_error` in uncached coherent memory (`MTYPE_UC`) caused an **8.4x slowdown** (317 ms vs 38 ms per 40L) in cooperative MoE spin-polls. This patch leaves `device_error` cached in VRAM. A future follow-up should keep `device_error` cached and have `k_signal_seq` copy `*device_error` into a separate coherent word at step end.
- **Note on non-indexer attention layers (32 of 40 layers):** Once `pos >= 1023`, `win_span` and `topk_n = 512` are constant, so those 32 attention layers can also become graph-capturable in a follow-up patch that adds sparse `topk` + `kPageTableStride` support to `k_attn_kv_build<true>` and `k_decode_update`.
- **What this patch safely enables right now (zero KV padding, zero `hipGraphExecKernelNodeSetParams`, zero RDMA/`cp_graph`/`eval9` teardown change):**
  - Added `decode_row_shape(unsigned rows)` alongside untouched `decode_shape(unsigned rows, unsigned pos)` (preserving `test_runtime.cpp:3859,7036` and `fabric_parity.cpp:215`).
  - Added `bool ffn_warmed[std::size(kDecodeRows)]{};` (reset in `workspace_free()`) so long-first runs capture the 40 FFN/MoE graphs without prematurely marking short-context attention graphs warmed.
  - Enabled `long_ffn_graph` for `ffn == true` (all 40 FFN/MoE stages, which have zero dependence on `pos`, `kv_pages`, `topk_pos`, or `DecodeState`) when `!e.cp_graph && graph_eligible(e, rows, runs)`. Existing `e.graphs` slots are reused directly, and `eval9` teardown / `hm_engine_purge_scope` are untouched.
  - Eliminated the 5 pageable stack `hipMemcpyAsync` H2D transfers (`forward.cpp:2353-2369`: `pos`, `tok`, `kind`, `erow`, `valid`) for all `rows <= kAttnBatchRows (4096)` by staging them in the disjoint tail of the already-allocated coherent pinned `e.arg_host_buf` starting at `kDecodeMetaOff = (sizeof(DecodeState) + 15u) & ~size_t(15u)` (`64` bytes; max end offset `64 + 4096 * 14 = 57,408 <= 65,536`). `DecodeState` uses `[0, 64)` only, and `head.prepare()` / `verify_sharded_unfiltered_batch()` run after `check_device_error()` syncs the stream.
- **Note on `M = 4`:** `kDecodeRows` remains `{1, 6, 8, 12, 16}` to avoid breaking fixed-size assumptions in `test_runtime.cpp`. Adding `4` is a separate runtime-test follow-up.
- **Real bug caught during host testing:** Initial `is_warm` checked `long_ffn_graph ? (ffn_warmed || warmed) : warmed`, which caused a `long -> short` transition to miss reusing already-captured FFN graphs on short step 1. Fixed to `ffn ? (ffn_warmed || warmed) : warmed` before finalizing the patch.

### 3. Eliminating 2/3 dead waves in `k_dspine2_cand_score_shard` (`runtime_internal.hpp:1910-1913`, `runtime_ops.hip:4477-4505,4820-4838`, `dspine2.cpp:1435-1535`)
- **Change:** Added `k_dspine2_cand_score_shard_compact<Packed>` and `ops::dspine2_cand_score_shard_compact(...)`.
  - During the existing CPU copy loop (`dspine2.cpp:1441-1455`), each rank compacts only its own candidates (`gid in [head_off, head_off + head_rows)`) for active slots (`j < target_k[b]`) into pre-reserved `e.dspine2_rank_ids` (dead after `dspine2_allgather_topk` at line 1343; zero new allocations, zero extra VRAM).
  - Each `uint32_t` packs `(local_col:16 | cand_slot:10 | batch:4)` (fits `head_rows <= 65,536`, `k_cand == 1,024`, `bs <= 16`; `static_assert` guarded, with overflow-free runtime bounds check and fallback to the original uncompacted kernel if `!rdma_zero_copy` or `e.pipe`).
  - Before launching, the host calls `std::memset(slot.tx, 0, bs * k_cand * sizeof(float))` on the coherent mapped RDMA TX buffer (guaranteed idle by `F32HostReduction::begin()`), writes `-INFINITY` only when `step_has_invalid[j - 1]` is set (`gid >= kVocab`), issues `std::atomic_thread_fence(std::memory_order_release)`, and launches `dim3((entry_count + 3) / 4, 1)` (0 GPU launches if `entry_count == 0`).
  - Uploads only `compact_total * 4 B` instead of `(eff_max_count - 1) * bs * k_cand * 4 B` (**1/3 the H2D bytes**).
  - Reuses the exact same `dspine2_cand_dot<Packed>` device function, keeping bit-exact FP32 sums across all 3 ranks (`split32_extents(129280) = {43104, 43104, 43072}`).
- **Deferred item (`dspine2_moe_top3`):** `hm_topk6_dedup_schedule_u2` (`linear.hip:2489`) and `route_row` (`router.hpp:9`) are hardcoded to `topk == 6`, whereas `dspine2_moe_top3` uses `kMtpTopK == 3`. Fusing `route_schedule_and_quant` for `topk == 3` touches `linear.hip` and needs `hipcc` + GPU verification, so it is excluded from this inert patch.

## Launches, Waves & Modeled ms/step Saved at `ctx = 131,072`

All millisecond numbers below are **modeled sensitivity estimates** (using `AUDIT.md` / `hotpath_model.py` default `launch_us = 2.5 us`; graph replay saves `(k - 1)` host dispatches per segment, modeled net `~1.5-2.0 us` per absorbed launch after accounting for `hipGraphLaunch` dispatch itself). Zero target GPU timings were measured in this session.

| Mechanism | `M=1` (`t1=1`) | `M=4` (`t1=1`) | `M=6 / M=8` (`t1=1`) | `M=8` (`t1=0`) | `M=16` (`t1=1`) |
|---|---:|---:|---:|---:|---:|
| Target 1: `select_local` gate (`L2/8/14/20`) | 0 *(kept safe)* | **-33 launches** (`~0.08 ms`) | **-44** (`-54` at `p0=131K`) (`~0.11-0.14 ms`) | **-44** (`-54` at `p0=131K`) | 0 *(already on)* |
| Target 2a: 40 FFN HIP graphs (eager -> `hipGraphLaunch`) | **-160** host dispatches (`5->1` x 40, `~0.24-0.32 ms`) | 0 *(4 not in `kDecodeRows`)* | **-280** host dispatches (`8->1` x 40, `~0.42-0.56 ms`) | **-440** host dispatches (`12->1` x 40, `~0.66-0.88 ms`) | **-280+** host dispatches |
| Target 2b: 5 pageable stack H2Ds -> pinned `arg_host_buf` | 5 H2Ds pinned (`~0.01-0.03 ms` staging risk removed) | 5 H2Ds pinned | 5 H2Ds pinned | 5 H2Ds pinned | 5 H2Ds pinned |
| Target 3: `k_dspine2_cand_score_shard_compact` (`K=7` tail) | **-4,760 dead waves/rank** (`256->86` CTAs/step, `-66.4%`), H2D `28.7->9.5 KiB` | `-66.7%` dead waves | `-66.7%` dead waves, `bs=8` H2D `229->76 KiB` | `-66.7%` dead waves | `-66.7%` dead waves |
| **Combined host launches/step removed (exact code count)** | **160** | **33** | **324** (`334` at `p0=131K`) | **484** (`494` at `p0=131K`) | **280+** |

*(Note: Target 3 GPU wall-time saving depends on `e.w.head` HMZ3 DRAM vs MALL bandwidth utilization and tail early-stop depth; modeled `~0.05-0.25 ms/step` across `K=7` tail steps on `bs=1..8`. Target 2a's CPU dispatch savings also shrink GPU command-processor inter-kernel gaps inside each FFN layer.)*

## Host Verification Results

Commands executed on CPU 5 under `ulimit -v 524288` (512 MiB cap):

- `git apply --check --whitespace=error b8_tier0_131k_hotpath.patch` against fresh `git archive db0143ab` copies of all 6 files: **EXIT 0 (zero fuzz, zero whitespace errors)**.
- `g++ -std=c++20 -O2 -Wall -Wextra -Werror -I.../kernels/include -I.../kernels/hip test_tier0_131k.cpp -o test_gcc` -> **EXIT 0**, `taskset -c 5`: **`183 passed, 0 failed`**, `0.732 s`, peak RSS `19.25 MiB`.
- `clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I.../kernels/include -I.../kernels/hip test_tier0_131k.cpp -o test_clang` -> **EXIT 0**, `taskset -c 5`: **`183 passed, 0 failed`**, `0.563 s`, peak RSS `19.25 MiB`.
- Static diff scan (`hipDeviceSynchronize`, `hipStreamSynchronize`, blocking `hipMemcpy(`, `malloc(`, `new `, `mutex`, `lock_guard`, `printf(`, `fprintf(`, runtime `assert(`): **0 runtime hits** (3 `static_assert` only).

Negative controls verified failing when mutated (all caught):
- `select_scores`: `drop_zero_guard` (`final_rank = 510 != 0`), `flip_gt_to_ge` (buffer overflow flag / mismatch), `drop_pinned_block`, uncapped `wave_winners` (`4096 * 16` wraps to `0`), old `40960` gate missing `M=8, N=131072`.
- `arg_host_buf` metadata layout: `rows = 4677` overflows `65,536 B`, `rows = 4097` fails `<= kAttnBatchRows` policy, `offset = 0` collides with `DecodeState`, `offset = 66` unaligned.
- `cand_score_shard_compact`: `skip_memset` (stale `0x7fc0dead` NaN poison caught), `skip_invalid_write` (`gid >= kVocab` sentinel caught), `trunc_c_bit` (9-bit slot truncation caught), `wrong_rank1_rows` (`43072` vs `43104` at `gid = 86207` caught).

## Unverified (Needs `hipcc` Build & `gfx1151` Cluster A/B)

1. Zero `hipcc` compile was executed (task forbade GPU/hipcc access), so device-side syntax of `k_dspine2_cand_score_shard_compact` and the 6 edited `.hip`/`.cpp` files must be compiled with `-DTARGET_GPU_ARCH=gfx1151 -DCMAKE_BUILD_TYPE=Release` (plus ISA audit checking wave32, 0 spills, 0 FP64) before any cluster push.
2. No `gfx1151` timing or `perf_gate.py` run was done. Run the following matched A/B proofs on the cluster after the Mandatory Pre-Deploy Review Gate in `ops/AGENTS.md`:
   - **Target 1 kernel micro-bench (`M in {1, 4, 6, 8, 10, 16}`, `N in {65536, 131072}`):**
     ```sh
     ./halomesh_kernel_bench --v16 --cold --gate
     ```
     Compare `select_from_maxima` vs `select_from_maxima_separate` (`n=10`, ABBA, exact `max_abs = 0` token/block/mask parity) and measure whether `M = 1..3` at `65K` or `M = 1..5` at `131K` also win on silicon.
   - **Target 2 + Target 3 end-to-end `eval9` A/B (`ctx = 131,072`, `HALOMESH_TIER1_FUSIONS=1`, `HALOMESH_HIP_GRAPHS=0` vs `=1` for FFN graphs, plus base vs patched binary):**
     Run matched greedy + `temp=0.6` prompts at `M=1` and `M=8`, verify exact 3-rank greedy SHA-256 parity and `dspine2` acceptance parity, confirm `gpu_sync_timeouts == 0` and clean `eval9` teardown/scope-purge, and gate with `perf_gate.py` across TTFT, solo/aggregate decode tok/s, ITL p99, and cold prefill tok/s (`n >= 5` interleaved runs).
   - **Target 3 micro-check:** Verify `k_dspine2_cand_score_shard_compact` has 0 VGPR/SGPR spills, wave32, exact bitwise `memcmp` parity vs uncompacted `k_dspine2_cand_score_shard` on a real HMZ3 `e.w.head` shard across all 3 ranks, including a sentinel (`gid >= kVocab`) row and an `entry_count == 0` rank.
