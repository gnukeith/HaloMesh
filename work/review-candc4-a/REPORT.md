# Independent Stage 4 Pre-Deploy Review (Reviewer A, an independent reviewer): Candidate C v4 (`LH-DEC17`) C++/HIP Runtime Delta

## Verdict

**APPROVE** for deploying `cand-c-v4-cross`'s `libhalomesh_runtime.so` and `libhalomesh_kernels.so` paired with the separately-reviewed `cand-c-v3b` Rust control-plane binary for drained 3-node A/B benchmarking across `(HALOMESH_DIST_INDEX, HALOMESH_MULTIRUN_FFN_GRAPHS)` in `{(0,0), (1,0), (0,1), (1,1)}`.

Zero blocking defects were found across provenance, composition, ISA/binary hygiene, C ABI stability, `HALOMESH_DIST_INDEX` wire/DualPipe/error semantics, `HALOMESH_MULTIRUN_FFN_GRAPHS` graph capture/epoch/fail-fast invariants, or coexistence between the two opt-in features. Two non-blocking observations (one defense-in-depth note on `purge_rank` ordering and one minor hot-path sync note on `HALOMESH_DIST_INDEX=1`) are recorded below for future cleanup.

---

## What this change does

Candidate C v4 (`LH-DEC17`) adds two strictly opt-in, default-OFF runtime optimizations on top of Candidate C v3, scoped entirely to `kernels/runtime/`:

1. **`HALOMESH_DIST_INDEX` (`A31`/`A33`, default `0`):** Splits dense 400K/512K index scoring on layers 2, 8, 14 (half-rate, `cr=2`) and layer 20 (full-rate with 2048 candidate blocks, `cr=1`) evenly across the 3 tensor-parallel ranks, then gathers and validates the resulting top-512 token IDs (and top-2048 block IDs on layer 20) over RDMA via `allgather_index_chunk`. Compact layers (24, 28, 32, 36) continue running locally using layer 20's gathered candidate blocks.
2. **`HALOMESH_MULTIRUN_FFN_GRAPHS` (`A22` Phase A, default `0`):** Captures per-`(fabric_slot, layer)` HIP graphs for FFN/MoE stages on multi-run decode/verify batches (`runs in {2, 4, 8}`, `total_rows <= 64`, `grouped_min == 65`), leaving all attention/index/Engram stages and grouped MoE (`T >= 65`) eager.

Neither `control-plane/`, `kernels/hip/`, `kernels/transport/`, nor `kernels/runtime/include/halomesh_runtime.h` is modified vs Candidate C v3, preserving exact C ABI compatibility with the `cand-c-v3b` Rust control-plane binary.

## Changes and why

| File | What changed | Why |
|---|---|---|
| `kernels/runtime/src/dist_index.hpp` | New header defining 3-way row partition (`boundary`), balanced RDMA chunk planner (`build_chunk_plan`), local page validator (`pages_valid_for_row`), frame packer (`pack_frame`), and strict wire validator (`validate_chunk_frames`) | Isolates all distributed index math and validation into pure, unit-testable C++20 code |
| `kernels/runtime/src/collectives.cpp` | Added compile-time `static_assert` ABI/constant checks, `post_host_gather` for DualPipe, and `allgather_index_chunk` | Exchanges variable-length 4-byte-aligned rank slices in `kGatherBytes` (10 MiB) safely on both standard and DualPipe paths |
| `kernels/runtime/src/multirun_ffn_graph.hpp` | New header defining `MrFfnBatch`/`MrFfnStage`/`MrFfnKey`, strict eligibility gates (`check_mr_ffn_batch`, `check_mr_ffn_layer`), and bounded `(fabric_slot, layer)` graph table (`MrFfnTable`) | Enforces graph capture safety, non-evicting conflict handling, epoch invalidation, and fail-fast `slot.tx` verification |
| `kernels/runtime/src/forward.cpp` | Split `index_queries` into `index_queries_chunk` and `index_queries_dist`; wired `MrFfnStepState` admission, `run_mr_ffn_stage`, and post-fence cold warming into `target_layers`/`target_stage` | Activates both opt-in features only when explicitly enabled and eligible, with zero overhead when OFF |
| `kernels/runtime/src/engine.cpp` | Added `DecodeGraph::reset_checked()`, env parsing for both switches (default `0`), `fabric_readiness_signature` inclusion, `dist_idx_buf` allocation/scrubbing, `mr_ffn_graphs` init/teardown, and fenced epoch invalidation in `purge_rank` | Prevents cluster flag skew at startup, scrubs host staging on revoke/teardown, and retires captured graphs safely |
| `kernels/runtime/src/prefix.cpp` | Extended `purge_prefixes` stream-fence condition to cover `dist_idx_buf`, `lane_b->dist_idx_buf`, and live `mr_ffn_graphs` executables | Guarantees GPU streams are fenced before scrubbing host buffers or destroying graph executables |
| `kernels/runtime/src/runtime_internal.hpp` | Added `dist_index`, `dist_idx_buf`, `multirun_ffn_graphs`, `mr_ffn_epoch`, `mr_ffn_graphs`, `DecodeGraph::reset_checked`, `allgather_index_chunk`, and 8 `static_assert` guards | Exposes new state and enforces compile-time constant agreement |
| `kernels/runtime/tests/test_runtime.cpp` | Added `HALOMESH_MULTIRUN_FFN_GRAPHS` and `HALOMESH_DIST_INDEX` to `test_switches()` | Verifies both env switches default OFF and parse `0`/`1` cleanly |

---

## 1. Provenance, Permissions, and Composition

All 7 pinned artifacts were hashed at both the start and end of this review (verified bit-identical before and after; see Section 7 for end-of-review confirmation). All 4 cross-built binaries have mode `0555`.

| Artifact | Perms | Size (B) | Verified SHA-256 (Start = End = Pinned) |
|---|---|---|---|
| `cand_c_v3_overlay_vs_b8.patch` | `644` | 876,290 | `150897e0f8c8f53ea03a64b00eeb107d4e9462ba912ca1bdfff5eebc3c8c2e37` |
| `cand_c_v4_delta_vs_cand_c_v3.patch` | `644` | 78,790 | `8ffd20dcac8b8d3ba8d58e01c4373ae187ffeff94cad499e882f5ce44da3b6db` |
| `cand_c_v4_overlay_vs_b8.patch` | `644` | 948,569 | `8e6e138a0f43e2d3fecba99ab512b186ea4ca05b5d2707fd827815ac3a40ca7a` |
| `runtime/libhalomesh_runtime.so` | `555` | 14,291,328 | `4067ae5de3685a10c9a5dd6677369752686cf5cc407ea05e7fa6ee91d2257c97` |
| `kernel/libhalomesh_kernels.a` | `555` | 11,562,720 | `b790fb03a50c93e6e3c3036191b4953bd9a73d3d8b73e4f7dd7e9c0c18ff8924` |
| `kernel/libhalomesh_kernels.so` | `555` | 11,276,424 | `eda081b98a1a75d136a3a0656983d693fea617e08c13589f4f006d2058f81606` |
| `kernel/halomesh_kernel_bench` | `555` | 11,933,640 | `380827f6726389e8e645b7be055a9091297df3777fef449958f8e9e86269f4ac` |

Composition and patch checks (all pinned to CPU 2 in isolated `/tmp` scratch, removed before exit):
- **Base commit verified:** `db0143abed1c91c5c69f984f0cd69f7df934949d` in `/workspace/HaloMesh-dspine2`.
- **Delta scope verified:** `cand_c_v4_delta_vs_cand_c_v3.patch` modifies ONLY 8 files under `kernels/runtime/` (`1373 insertions(+), 40 deletions(-)`). Zero `control-plane/` files, zero `kernels/hip/` files, zero `kernels/transport/` files, and zero public header changes.
- **Forward and reverse patch hygiene:** Both `cand_c_v4_delta_vs_cand_c_v3.patch` (on top of `b8 + cand_c_v3`) and `cand_c_v4_overlay_vs_b8.patch` (on top of `b8`) passed `git apply --check -C3 --whitespace=error` and `git apply --reverse --check -C3 --whitespace=error`.
- **Byte-for-byte equivalence:** `diff -ruN` confirmed `(b8 + cand_c_v3 + delta) == (b8 + cand_c_v4_overlay)` byte-for-byte, and `$CROSS/overlay.patch` matches `cand_c_v4_overlay_vs_b8.patch` byte-for-byte.
- **Source manifest:** `sources.sha256` passed `sha256sum -c` on all **436/436** files against both `$CROSS/src` and the reconstructed `b8 + cand_c_v3 + delta` tree, with exact file-set equality (`find "$CROSS/src" -type f` matches all 436 entries, zero extras).
- **Release build flags verified:** `CMakeCache.txt` and `*-build.log` confirm `CMAKE_BUILD_TYPE=Release`, `-O3 -DNDEBUG`, `--offload-arch=gfx1151`, `-DHM_TIER1_EAGER_FUSIONS=1`, `-ffile-prefix-map` / `-fmacro-prefix-map`, zero `-g` or sanitizer flags. Recorded cross-build CTest logs pass `10/10` runtime, `15/15` kernel, and `3/3` transport tests.

---

## 2. ISA and Binary Hygiene

Re-ran `PATH="/usr/lib64/rocm/llvm/bin:/opt/rocm/bin:$PATH" python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py -v gfx1151` on CPU 2:

| Binary | Kernels | Wave Size | Spills / Scratch / FP64 | `index_513_shortlist_kernel` |
|---|---|---|---|---|
| `libhalomesh_runtime.so` | 1065 (7 images, 2104 wmma, 5028 bpermute, 2375 bfi) | wave32 | 0 / 0 / 0 | 27 VGPR, 51 SGPR, 44120 B LDS |
| `libhalomesh_kernels.so` | 829 (6 images, 2020 wmma, 4530 bpermute, 1997 bfi) | wave32 | 0 / 0 / 0 | 27 VGPR, 51 SGPR, 44120 B LDS |
| `halomesh_kernel_bench` | 840 (7 images, 2052 wmma, 4564 bpermute, 1997 bfi) | wave32 | 0 / 0 / 0 | 27 VGPR, 51 SGPR, 44120 B LDS |

Binary hygiene checks:
- **`ldd` & `readelf -d`:** Only expected system libraries (`libamdhip64.so.7`, `libibverbs.so.1`, `libcrypto.so.4`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`), proper `SONAME`, zero `RPATH` or `RUNPATH` entries.
- **`nm -D --defined-only`:** `libhalomesh_runtime.so` exports the exact 22 `hm_engine_*` C ABI functions, matching `cand-c-v3` with zero C++ symbol leaks.
- **`strings` PII/path/IP scan:** 0 hits for `/home/`, personal usernames, or RFC1918/CGNAT private IPs across all 4 binary artifacts (`libhalomesh_runtime.so`, `libhalomesh_kernels.so`, `libhalomesh_kernels.a`, `halomesh_kernel_bench`).

---

## 3. Deep Line-by-Line Audit

### 3A. `HALOMESH_DIST_INDEX` (`dist_index.hpp`, `collectives.cpp`, `forward.cpp`, `engine.cpp`, `prefix.cpp`)

- **Default-OFF zero overhead:** `Engine::dist_index` defaults `false`. When OFF, `dist_idx_buf` is never allocated (capacity `0`) on either lane, `dist_idx::eligible()` short-circuits immediately on `!enabled`, and `index_queries_chunk()` runs the exact same kernel launches and arguments as `cand-c-v3`.
- **`fabric_readiness_signature` distinctness:** Both `e.dist_index` and `e.multirun_ffn_graphs` are mixed into the startup readiness signature (`engine.cpp:1123-1129`). Verified all 4 `(dist_index, mr_ffn)` pairs produce distinct 32-bit signatures across all 4 `(hip_graphs, cp_graph)` combinations (for default `hip=1, cp=0`: `(0,0)=0x1b483a38`, `(1,0)=0x9fbc25a1`, `(0,1)=0xf55f78c3`, `(1,1)=0xc5a4e716`). Cluster rank skew fails closed at connect time (`HM_ENGINE_E_PROTOCOL`).
- **Row partitioning & `kGatherBytes` chunk bounds:** `boundary(R, i)` partitions `[0, R)` into 3 contiguous slices differing by at most 1 row (`own >= 1` for all `R >= 3`). `per_rank_cap(false) == 1703` (`1703 * 3 * 2052 = 10,483,668 <= 10,485,760`), `per_rank_cap(true) == 341` (`341 * 3 * 10244 = 10,479,612 <= 10,485,760`). Trailing chunks where a peer owns 0 rows still transmit a 4-byte status word (`len = sizeof(uint32_t)`), verified exhaustively for all `R in [1..8192]` to stay within `kGatherBytes`, remain 4-byte aligned, and never overlap. `kHostScratchWords` (`1,745,920` u32 words) fits both local D2H staging and 2 peer unpack slots without overlap or overflow.
- **In-place RDMA aliasing:** Verified `hm_rdma_allgather_bytes` -> `exchange_byte_slices` (`kernels/transport/src/rdma_fabric.cpp:4819`) checks `local_src != dst + rank_offsets[local_rank]` before `memmove`, so passing `g.buffer + g.offsets[rank]` as `local_src` and `g.buffer` as `full_dst` is safe and UB-free.
- **Local page validation & error propagation (zero fabric hangs):** Every rank validates `pages_valid_for_row` for ALL touched slots (including non-owned rows), matching `kernels/hip/pages.hpp::locate` (`((len - 1) * cr) / 128 + 1` == `(len - 1) / (128 / cr) + 1` for `cr in {1, 2}`). Within every `Run`, `forward.cpp:2762` enforces consecutive `abs_pos`, so `lengths[hi - 1 - row]` is guaranteed to be the max `len`. On page errors or sticky GPU `device_error` (`HM_NONFINITE`, `HM_INVALID_ARGUMENT`, or unknown fatal codes), the rank never exits before the collective; it packs `local_status` into its wire frame (even on 0-row trailing chunks), all 3 ranks OR all 3 rank statuses in `validate_chunk_frames`, and all 3 ranks abort synchronously with `HM_ENGINE_E_HIP` (setting `fabric_fatal` on protocol/unknown faults and unwinding into `run_step`/`run_worker` which sets `fabric_fatal = true`). Sticky `device_error` is read via `hipMemcpyAsync` + `hipStreamSynchronize` and is never cleared mid-step.
- **Layer-20 newest-block pin & `len == 0` edge cases:** `validate_chunk_frames` enforces bounds `< len`, strict ascending order, `kPad` (`UINT32_MAX`) in all tail slots `i >= valid_count`, and on `candidates == true` enforces `blks[min(2048, n_blocks) - 1] == (len - 1) / 8` when `len > 0` (and all `kPad` when `len == 0`). Matches `index_tile` (`emitted_key`), `index_513_shortlist_kernel`, `select_local`, and `select_pass` in `kernels/hip/index.hip`.
- **Balanced `index_chunk_step` + `index_513_shortlist_kernel` composition:** Verified `index_queries_chunk` passes `first = row + own_lo + off` cleanly to `ops::multi_tables` (`k_multi_tables<false>` indexes `id = first + blockIdx.x`), `ip.q`, `ip.weights`, `ip.lengths`, `e.topk_pos + (base + first) * 512`, and `e.cand_ids + (base + first) * 2048`. Verified `blocks * 5 <= 21.3 MiB < kTmpF32Bytes (32 MiB)` for all valid `n`. Verified `index_chunk_step(own, cap)` composes with `hm::shortlist_selection(m, n)` across all tested `(n, R)` shapes including the exact `N=40960/40961` and `N=131072/131073` boundaries.
- **DualPipe (`post_host_gather`) ordering & lane safety:** Verified `init_lanes` propagates `dist_index`, `device_error`, disjoint `gather_buf` halves, disjoint `dist_idx_buf`, and disjoint `signals` to `lane_b`; `workspace.cpp:172` sets `kv_page_slot_count` on both lanes; `dual_prefill` copies `slot_seq` after `ensure_pages` before launching both lanes. `index_queries_dist` calls `hipStreamSynchronize(stream)` before reusing `gather_buf` or `dist_idx_buf`, so prior GPU `signal_seq`/`copy_cols` on that lane have completed before `post_host_gather` writes `f.produced` on CPU. `post_host_gather` runs under `pipe.turns.submit`, drains any prior worker job (`drain_pipe`), advances `pipe.cursor` and waits on `old.consumed` to stay in lockstep with the RDMA wire ring, and `allgather_index_chunk` acquires `sig->done` before reading `wire_buf`.
- **Host staging scrub & revoke fence:** `scrub_host_staging` scrubs both `e.dist_idx_buf` and `e.lane_b->dist_idx_buf` across full capacity when `dma_safe`. `prefix.cpp:601` forces `hipStreamSynchronize(stream)` when either lane has allocated `dist_idx_buf` capacity, and `purge_rank` fences `lane_b->stream` before calling `purge_prefixes`.

### 3B. `HALOMESH_MULTIRUN_FFN_GRAPHS` (`multirun_ffn_graph.hpp`, `engine.cpp`, `forward.cpp`, `prefix.cpp`)

- **Default-OFF zero overhead:** `Engine::multirun_ffn_graphs` defaults `false`, leaving `e.mr_ffn_graphs == nullptr` (zero allocations, single null check per step, zero changes to eager path). Also safely inactive if `HALOMESH_HIP_GRAPHS=0` or `HALOMESH_CP_GRAPH=1`.
- **Strict exclusion of `T >= 65` grouped MoE path:** `check_mr_ffn_batch` requires `grouped_min == 65` (`kMrFfnGroupedMin`) and explicitly rejects `rows >= grouped_min` with `MrFfnDenyReason::GroupedPath` (so `R=8, M=9, T=72` is excluded while `R=8, M=8, T=64` is admitted). Verified all captured FFN kernels (`k_hc_proj_*`, `k_hc_proj_sinkhorn`, `hm_mhc_sinkhorn_fp32`, `ops::hc_pre_rmsnorm`, `hm_zip3_gemm`/`hm_bf16_gemm`, `ops::moe_route`, `launch_dedup` variants) contain zero `hipMemsetAsync`, zero `hipLaunchCooperativeKernel`, and zero host syncs.
- **Strict exclusion of `!ffn` / index / Engram stages:** `stage_mr_ffn` requires `ffn == true`, `stage_shape < 0`, `!e.cp_capture()`, `base == 0`, `batch.start == 0`, `n == batch.count == mr_ffn->rows`, and `source.original == n && source.offset == 0`. `check_mr_ffn_stage_common` additionally rejects `!s.ffn` (`NotFfnStage`) and `s.engram_in_stage` (`EngramInStage`). Zero interaction with `index_queries_dist`; even when `HALOMESH_DIST_INDEX=1` shifts RDMA `next_seq` modulo `fabric_slots`, `MrFfnTable` indexes by the actual acquired `(slot.slot, layer)` and validates `slot.tx`.
- **Complete key soundness & `slot.tx` fail-fast:** Every dynamic input to the captured FFN subgraph (`epoch`, `layer`, `slot`, `tx`, `normalized`, `buffer_b`, `tier1`, `u2`, `mapped`, `verify`, `counts_`) is encoded in `MrFfnKey`. Same-shape hits with a different `slot.tx` return `MrFfnLookup::TxMismatch` -> `HM_ENGINE_E_PROTOCOL`; `Hit` also double-checks `res.exec->tx != slot.tx` -> `HM_ENGINE_E_PROTOCOL`. Different-shape collisions return `MissConflict` and execute eagerly without evicting or destroying live executables during an unfenced step.
- **Cold warming, `DecodeGraph::reset_checked()`, and `purge_rank`:** Cold cells execute eagerly and are promoted `Empty -> Warm` only after `drain_reduction` + `hipStreamSynchronize` + `check_device_error` at the end of `target_layers` (zero extra syncs on warm/hit steps). `DecodeGraph::reset_checked()` propagates `hipGraphExecDestroy` errors as `HM_ENGINE_E_HIP` and clears `exec = tx = nullptr`. `purge_rank` disables admission immediately, fences `lane_b` and `e.stream` (also triggered in `prefix.cpp:602` when `executable_count() > 0`), and calls `invalidate_after_fence` with monotonic `mr_ffn_epoch + 1`; any destroy error leaves admission permanently disabled and propagates `HM_ENGINE_E_HIP`. `workspace_free` destroys all graphs after stream quiescence/sync.

---

## 4. Non-Blocking Observations (Should Fix Later / Low)

1. **`kernels/runtime/src/engine.cpp:2095-2127` (`purge_rank`, Low / Defense-in-depth):**
   `mr_ffn_graphs->invalidate_after_fence(...)` runs and re-enables admission when `local_st == HM_ENGINE_OK` *before* `e.snapshot_files->purge(scope)` (line 2123) and *before* the peer vote / transport scrub (`exchange_inline` / `merge_vote`). On a real 3-node cluster (`world_size == 3` enforced by `hm_engine_create`), any failure after line 2121 sets `fabric_fatal = true` on rank 0 (`dispatch_scope_op:2555`) and exits `run_worker` on ranks 1-2 (`engine.cpp:2272`), so no further steps can run after a failed purge or revoke. Still, disabling admission on any post-invalidation failure (or checking `local_st` after `snapshot_files->purge` and peer vote) would make the line 1973 invariant hold unconditionally even in standalone tests.
2. **`kernels/runtime/src/forward.cpp:711,743` (`index_queries_dist`, Low / Perf note):**
   When `HALOMESH_DIST_INDEX=1`, chunk 0 synchronizes `stream` once at line 711 (to read 4-byte `raw_err`) and a second time at line 743 (after D2H of `topk_pos`/`cand_ids`). Zero impact when OFF, and tiny relative to 400K index scoring; a future refinement could overlap the chunk-0 D2H with `raw_err` into a single sync (ignoring copied data if `raw_err != 0`).

---

## 5. Tests and Static Scans Executed (CPU 2)

### Unit & Adversarial Tests
- **`test_cand_c_v4_combined.cpp`** (with verbatim `fabric_readiness_signature` extracted from reconstructed `engine.cpp`):
  - GCC 16.2.1 (`-std=c++20 -O2 -Wall -Wextra -Werror`): **PASS** (`SIGS hip=1 cp=0: off=0x1b483a38 dist=0x9fbc25a1 mrffn=0xf55f78c3 both=0xc5a4e716`).
  - Clang 23.1.8 (`-std=c++20 -O2 -Wall -Wextra -Werror`): **PASS** (identical output).
- **Independent adversarial stress test** (written in `/tmp`, removed after run):
  - Exhaustive `boundary` + `build_chunk_plan` across all `R in [1..8192]` x `candidates in {false, true}` (disjointness, alignment, wire cap, exact row coverage).
  - Trailing empty-row chunk (`R=1024, candidates=true`, chunk 1 `[1, 0, 0]`) error propagation, missing layer-20 pin rejection, `len == 0` all-pad acceptance and non-pad rejection, unknown status bit protocol escalation, `pages_valid_for_row` exact page-crossing boundaries (`64/65` at `cr=2`, `128/129` at `cr=1`, max context `524288`/`1048576`).
  - `MrFfnTable` full state machine (`MissCold`, `warm_after_fence`, `Capture`, double-capture `Invalid`, `publish_capture`, `Hit`, `TxMismatch`, non-evicting `MissConflict`, `record_replay_failure`, monotonic epoch `invalidate_after_fence`, destroy-failure disablement).
  - GCC 16.2.1 & Clang 23.1.8 (`-std=c++20 -O2 -Wall -Wextra -Werror`): **PASS** on both compilers.

### Red-Flag, Litter, and Privacy Scans (v4 delta vs `cand-c-v3`)

- **`perf_redflag_scan.py`** (11 hits: 7 HIGH, 4 CHECK):
  1. `HIGH HOST_SYNC engine.cpp:2100` (`hipStreamSynchronize` in `purge_rank`) -> **Justified**: admin purge/revoke path only (never in token loop), required to fence GPU before `hipGraphExecDestroy`.
  2. `HIGH HOST_SYNC forward.cpp:711` (`hipStreamSynchronize` in `index_queries_dist`) -> **Justified**: opt-in `HALOMESH_DIST_INDEX=1` only (zero calls when OFF); fences dense index kernel before reading sticky `device_error` and reusing `gather_buf`.
  3. `HIGH HOST_SYNC forward.cpp:743` (`hipStreamSynchronize` in `index_queries_dist`) -> **Justified**: opt-in `HALOMESH_DIST_INDEX=1` only; fences D2H of local `topk_pos`/`cand_ids` before CPU `pack_frame` + RDMA allgather.
  4. `HIGH HOST_SYNC forward.cpp:786` (`hipStreamSynchronize` in `index_queries_dist`) -> **Justified**: opt-in `HALOMESH_DIST_INDEX=1` multi-chunk path (`c + 1 < n_chunks`) only; fences H2D from `dist_idx_buf` before next chunk overwrites it.
  5. `HIGH HOST_SYNC forward.cpp:2139` (`hipStreamSynchronize` in `target_layers`) -> **Justified**: opt-in `HALOMESH_MULTIRUN_FFN_GRAPHS=1` cold-miss steps (`pending_warm_count > 0`) only; fences before checking `device_error` and promoting cells to `Warm` (zero syncs on steady-state hit steps).
  6. `HIGH CORRECTNESS_SKIPPED forward.cpp:1596` (`bool verify = false;`) -> **False positive**: struct field caching `plan.spec_verify` in `MrFfnStepState`, not skipping correctness checks.
  7. `HIGH CORRECTNESS_SKIPPED multirun_ffn_graph.hpp:100` (`bool verify = false;`) -> **False positive**: struct field representing speculative verification mode in `MrFfnBatch`.
  8. `CHECK REMOVED_FAST_PATH engine.cpp:1095` -> **False positive**: adding `e.dist_index` to `fabric_readiness_signature` initializer list.
  9. `CHECK LOGGING_IN_PATH forward.cpp:764` (`std::fprintf(stderr, ...)`) -> **Justified**: error-only path (`if (gstat)`) immediately preceding `return HM_ENGINE_E_HIP`, never executed on success.
  10. `CHECK REMOVED_FAST_PATH forward.cpp:1723` -> **False positive**: forwarding optional `MrFfnStepState*` parameter to `target_stage`.
  11. `CHECK BENCH_FEW_RUNS multirun_ffn_graph.hpp:87` (`uint32_t runs = 0;`) -> **False positive**: batch run count field in `MrFfnBatch`, not benchmark iteration count.
- **`ml_redflag_scan.py`** (1 hit: 0 HIGH, 1 CHECK):
  1. `CHECK EVAL_CODE_TOUCHED kernels/runtime/tests/test_runtime.cpp` -> **Justified**: strictly adds default-OFF and `0`/`1` coverage for the two new env vars in `test_switches()` without weakening or removing any existing check.
- **`find_litter.py`:** **0 candidates** (clean).
- **`ops/check_privacy.py` & delta grep (PII/paths/private IPs/TODO/cooperative kernels):** **0 hits** (clean).

---

## 6. Security & Isolation Coverage

- **Audit depth:** Focused pre-deploy review covering all 8 modified files in the C++/HIP runtime delta (entry points: 2 new env switches `HALOMESH_DIST_INDEX` and `HALOMESH_MULTIRUN_FFN_GRAPHS`, RDMA wire framing in `allgather_index_chunk` / `validate_chunk_frames`, graph table lifecycle in `MrFfnTable` / `purge_rank`, host scratch scrubbing in `scrub_host_staging` / `prefix.cpp`).
- **Tenant isolation & revoke hygiene:** Both lanes' `dist_idx_buf` are scrubbed across full capacity under `dma_safe` after stream fencing; `mr_ffn_graphs` executables are retired behind stream fences on every purge/revoke with monotonic epoch bump; `MrFfnBatch` rejects sequences with active prefix attachments or captures.
- **Fail-closed wire & pointer safety:** `validate_chunk_frames` rejects any unknown status bit, misaligned offset, out-of-bounds/unsorted ID, missing tail padding, or missing layer-20 pin before copying peer slices; `MrFfnTable` fails fast (`HM_ENGINE_E_PROTOCOL`) on any `slot.tx` mismatch.
- **Not verified in this CPU-only dev review:** Live 3-node GPU silicon execution, real RDMA fabric A/B throughput/TTFT/ITL numbers, and live greedy/`temp > 0` token parity across `{(0,0), (1,0), (0,1), (1,1)}` (explicitly gated by the post-deploy drained 3-node benchmark stage).

---

## 7. End-of-Review Artifact Integrity & Cleanup

Verified at end of review (after writing this report):
- All 7 pinned artifact SHA-256 hashes remain byte-for-byte identical to Start SHA-256 and pinned values.
- All 4 cross-built binaries retain `0555` permissions.
- Zero files modified outside `./work/review-candc4-a/REPORT.md` (`git status --short` shows only `?? work/`).
- Zero `/tmp/neon-candc4*` scratch directories left behind.
