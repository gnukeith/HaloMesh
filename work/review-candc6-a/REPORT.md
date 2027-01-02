# Stage 4 Independent Pre-Deploy Review (Reviewer A): Track 1 `cand-c-v6`

- **Task ID:** `LN-REV-CANDC6`
- **Reviewer Role:** Independent Reviewer A (Correctness, Concurrency, DualPipe, Lossless Integrity, ISA/ABI, Security & Hygiene)
- **Target:** Track 1 `cand-c-v6` (`LH-DEC25` + 1-line `slot >= 2u` guard: opt-in 12.5x Engram RDMA wire cut `251.69 GB -> 20.13 GB` on approved `cand-c-v4b`)
- **Base Revision:** `db0143abed1c91c5c69f984f0cd69f7df934949d` (`feat/dspine2-b8`) + approved `cand-c-v4b` overlay
- **Audit Depth:** Pre-deploy deep review of all 8 changed files (`+446/-1`), surrounding callers, cross-built `gfx1151` ISA/ABI artifacts, and host verification suite (pinned to CPU 4, zero GPU/SSH/cluster access)
- **Author Narrative Isolation:** Reviewed solely from the pinned diffs, source tree, build logs, host test, and cross-built binaries. Did not read `lab/engram-allgather/REPORT.md`.

---

## Verdict: APPROVE

**APPROVE** `cand-c-v6` for drained 3-node Stage 5 A/B benchmarking (`HALOMESH_ENGRAM_ALLGATHER_EMBED=0` vs `1`, paired with approved `halomesh-control-plane-cand-c-v3d` or `cand-c-v3c`).

Zero Blocking (Critical or High) findings. The opt-in path is bit-for-bit lossless against the baseline FP32-to-BF16 RDMA AllReduce path across all `2^32` FP32 inputs, preserves exact `((y0 + y1) + y2)` rank-order addition and NaN/Inf/RNE semantics on `gfx1151`, stays race-free and deadlock-free under DualPipe (`e.pipe != nullptr`) and `HALOMESH_DIST_INDEX=1`, keeps `HALOMESH_ENGRAM_ALLGATHER_EMBED=0` at zero extra allocation and identical C ABI, and fails closed across heterogeneous ranks and `kCmdRevoke` scrubs.

Top watch item for Stage 5 A/B: with `HALOMESH_ENGRAM_ALLGATHER_EMBED=1` and `pingpong=1`, extra GPU memory is `256.20 MiB` (`0.2502 GiB`), which leaves `~3.040 GiB` on the tightest `3.29 GiB` node (`+41 MiB` above the `3.00 GiB` floor). Record live `MemAvailable` at startup and peak 128k prefill across all three nodes, and check short-prompt TTFT at `64..255` rows to validate `MIN_ROWS=64`.

---

## What This Change Does

When opted in via `HALOMESH_ENGRAM_ALLGATHER_EMBED=1` (default `0`), each rank replicates the two peers' static Engram `engram.wkv.weight` (FP8) and `engram.wkv.scale` (UE8M0) tensors for Layers 1 and 14 once at fabric connect (`200.20 MiB` total). On Engram prefill chunks with `rows >= HALOMESH_ENGRAM_ALLGATHER_MIN_ROWS` (default `64`, and never during `cp_capture`), each rank AllGathers the compact 2048-wide BF16 Engram embeddings (`8,192 B/row/rank` TX) instead of AllReducing the 25600-wide FP32 projection (`102,400 B/row/rank` TX, an exact `12.5x` wire reduction), then runs the three per-rank FP8 WMMA GEMMs locally and accumulates `((y0 + y1) + y2)` into BF16 with exact x86 `reduce3.hpp` parity. When disabled (`0`), zero extra GPU memory is allocated, no peer weight exchange runs, and execution stays on the existing AllReduce path.

## Changes and Why

| File (in `kernels/runtime/src/`) | Diff | What changed | Why |
|---|---:|---|---|
| `engram_allgather.hpp` | +157/-0 | Adds geometry constants, `peer_slot`/`peer_rank_from_slot`, `eligible()`, chunk/gather planners, `rank_add_f32()`, `f32_to_bf16_rne_rdma()`, and `sum3_to_bf16()` | Single shared header for host planners and GPU reduction math matching `reduce3.hpp` bit-for-bit |
| `engine.cpp` | +95/-1 | Adds `HALOMESH_ENGRAM_ALLGATHER_EMBED` and `HALOMESH_ENGRAM_ALLGATHER_MIN_ROWS`, copies flags to `lane_b`, adds `exchange_wkv_tensor()` and `setup_engram_wkv_peers()`, frees peer buffers in `workspace_free()`, and adds flags to `fabric_preflight_mode()` and `fabric_readiness_signature()` | Replicates peer weights once at connect, fails closed on rank config mismatch before any collective, and cleans up cleanly on teardown |
| `forward.cpp` | +65/-0 | Adds opt-in AG branch in `apply_engram()` with `ag_ready` fail-closed check, `previous` overlap drain, `slot >= 2u` guard, `padded_projection` support, and rank-0/1/2 GEMM + GPU accumulation | Cuts Engram prefill RDMA traffic by 12.5x while keeping decode, short chunks, and `cp_capture` untouched |
| `runtime_ops.hip` | +57/-0 | Adds `k_engram_accum_f32[_v4]` and `k_engram_sum_to_bf16[_v4]` plus alignment-aware launch wrappers | Performs exact rank-order FP32 add and BF16 RNE rounding on GPU with `float4`/`uint2` vectorization |
| `collectives.cpp` | +51/-0 | Adds `static_assert` invariants, `gather_engram_wkv_chunk()`, and `allgather_engram_embed()` (both serial and DualPipe `post_transfer` paths) | Exchanges peer weights in 3 MiB slices inside `gather_buf` and AllGathers BF16 embeddings safely on single-stream and DualPipe lanes |
| `runtime_internal.hpp` | +15/-0 | Adds scratch size constants/asserts, `Engine` fields (`eng_embed_all`, `eng_partial_f32`, `eng_wkv_peer_w/s`, options), and declarations | Wires per-lane scratch and root-only peer weight pointers into `Engine` |
| `prefix.cpp` | +4/-0 | Adds `eng_embed_all` and `eng_partial_f32` to non-arena `scrub_lane_scratch()` in `purge_prefixes()` | Ensures `kCmdRevoke` scrubs both lanes' new scratch buffers on both arena and non-arena paths |
| `workspace.cpp` | +2/-0 | Allocates per-lane `eng_embed_all` (`3 MiB`) and `eng_partial_f32` (`25 MiB`) inside the arena only when `e.engram_allgather_embed` is true | Isolates Lane A and Lane B scratch with zero footprint when disabled |

**Notable side effects:**
- `fabric_readiness_signature()` hashes two additional fields (`engram_allgather_embed`, `engram_allgather_min_rows`). All 3 nodes must run `cand-c-v6` with identical `HALOMESH_ENGRAM_ALLGATHER_EMBED` and `HALOMESH_ENGRAM_ALLGATHER_MIN_ROWS` values; mixing `cand-c-v4b` with `cand-c-v6` or mismatched settings fails closed at startup with `HM_ENGINE_E_PROTOCOL`.
- `HALOMESH_ENGRAM_ALLGATHER_EMBED` defaults to `0`, so default runtime behavior and memory footprint match `cand-c-v4b`.

---

## Findings

### Blocking
None.

### Should Fix (Before Upstream Merge; Non-Blocking for Stage 5 A/B)
1. **`lab/engram-allgather/test_engram_allgather_host.cpp:1-404`: Fold host tests and `kCmdRevoke`/preflight coverage into tracked `kernels/runtime/tests/` before merging to `main`.**
   - Failure scenario: The overlay leaves `kernels/runtime/tests/` untouched to keep the A/B diff minimal, so `ctest` in `kernels/runtime` does not yet exercise `engram_allgather.hpp` planners, `rank_add_f32`/`f32_to_bf16_rne_rdma` parity, `kCmdRevoke` scrubbing of `eng_embed_all`/`eng_partial_f32`, or `fabric_preflight_mode`/`fabric_readiness_signature` mismatch rejection.
   - Suggested fix: Before merging upstream, move `test_engram_allgather_host.cpp` into `kernels/runtime/tests/` (compiled with `-DHM_TEST_REAL_REDUCE3`) and add unit checks in `test_runtime.cpp` for `workspace_layout()` (disabled = 0 B, enabled = 28 MiB/lane), `purge_prefixes()` scrubbing of `eng_embed_all`/`eng_partial_f32`, and signature divergence on `engram_allgather_embed`/`engram_allgather_min_rows`.

### Nits / Stage 5 A/B Watch Items
1. **Live `MemAvailable` margin on tightest node (`workspace.cpp:112-113`, `engine.cpp:1049-1057`):**
   - Exact extra GPU RAM when `HALOMESH_ENGRAM_ALLGATHER_EMBED=1`:
     - Static peer `engram.wkv` weights + scales: `4 * (52,428,800 + 51,200) = 209,920,000 B` (`200.20 MiB`).
     - Per-lane scratch (`eng_embed_all` `3,145,728 B` + `eng_partial_f32` `26,214,400 B`): `29,360,128 B` (`28.00 MiB/lane`).
     - Total with DualPipe (`pingpong=1`): `268,640,256 B` (`256.20 MiB` = `0.2502 GiB`). With `pingpong=0`: `239,280,128 B` (`228.20 MiB`). With `EMBED=0`: `0 B`.
   - Against reported `3.29 - 3.90 GiB` live `MemAvailable` across the three nodes, remaining headroom is `3.040 - 3.650 GiB`. That stays above the `3.00 GiB` Stage-3 Pillar 4 floor, with `+41 MiB` margin on the `3.29 GiB` node. Stage 5 must log live `MemAvailable` before startup, after connect, and at peak 128k prefill on all three nodes.
2. **Short-prompt `MIN_ROWS` threshold (`forward.cpp:397-449`):**
   - For single-chunk prompts with `64 <= rows < 256` (below `pingpong_min = 256`, so `e.pipe == nullptr`), the AG path trades one `25 MiB` AllReduce for a `<= 2 MiB` AllGather plus two additional FP8 GEMMs and two elementwise passes without cross-chunk DualPipe overlap. Measure cold TTFT across `64, 128, 256, 4096, 128k` in Stage 5 A/B to confirm `MIN_ROWS=64` does not regress short-prompt cold TTFT (if it does, raise `HALOMESH_ENGRAM_ALLGATHER_MIN_ROWS` to `128` or `256` via env during A/B).
3. **Single-shot connect cleanup (`engine.cpp:1049-1065`):**
   - If `setup_engram_wkv_peers()` fails after allocating `li = 0` or `p = 0`, already-stored `e.eng_wkv_peer_w/s` pointers are freed cleanly in `workspace_free()` when `hm_engine_destroy()` runs (after `hipStreamSynchronize(e.stream)`). This matches the existing single-shot contract of `engine_connect_fabric()`.

---

## Detailed Verification Evidence (CPU 4)

### 1. Provenance, Permissions, Patch Algebra & ABI Parity

All 6 pinned artifacts verified at start and end of review (Start == End == Pinned SHA-256; `0555` permissions preserved on both `.so` binaries and `runtime/`/`kernel/` directories):

| Artifact | Mode | Bytes | Verified Start == End SHA-256 | Match |
|---|---:|---:|---|---|
| `cand_c_v4b_overlay_vs_b8.patch` | `644` | 941,644 | `67dbcdf4fce40740ac11ad202ed177bdf43bc8639bed1a8159ca10de6264cc8a` | PASS |
| `engram_allgather_delta_vs_cand_c_v4b.patch` | `644` | 33,935 | `abe1d349f055d3ee38789172c92d9df986a8b3ad712ba281f54e55ad987c0383` | PASS |
| `engram_allgather_overlay_vs_b8.patch` | `644` | 968,899 | `f65a07d5efea357e13044e013c95166bab33fb34967939ed053b8c47cb2b7e3a` | PASS |
| `test_engram_allgather_host.cpp` | `644` | 17,698 | `ce8349b88d9273d45c5050e9a819a86c6dd338b23c78518a693f5d5c5b939093` | PASS |
| `cand-c-v6-cross/runtime/libhalomesh_runtime.so` | `555` | 14,317,056 | `b3f3bee140819a5b865116e4cc61bcfa361e10de003701c6228f976019030fc7` | PASS |
| `cand-c-v6-cross/kernel/libhalomesh_kernels.so` | `555` | 11,276,424 | `eda081b98a1a75d136a3a0656983d693fea617e08c13589f4f006d2058f81606` | PASS |

- **Base repo freshness:** `/workspace/HaloMesh-dspine2` clean at `db0143abed1c91c5c69f984f0cd69f7df934949d` (`feat/dspine2-b8`), start and end.
- **Patch algebra:** Exported clean `db0143ab...` into `/tmp/rev-candc6/{tree_seq,tree_ov,tree_v4b}`. Forward and reverse `git apply --check -C3 --whitespace=error` passed for both `v4b + delta` and `overlay`. `diff -ruN` confirmed exact tree equality: `(b8 + v4b_overlay + delta) == (b8 + overlay) == cand-c-v6-cross/src`. All 458 entries in `cand-c-v6-cross/sources.sha256` passed against both `cand-c-v6-cross/src` and reconstructed `tree_seq`. `cand-c-v6-cross/overlay.patch` is byte-identical (`cmp -s`) to `engram_allgather_overlay_vs_b8.patch`.
- **Zero drift outside `kernels/runtime/src/`:** `diff -ruN` against `cand-c-v4b` confirmed zero differences in `control-plane/`, `kernels/hip/`, `kernels/include/`, and `kernels/transport/`. `cand-c-v6-cross/kernel/libhalomesh_kernels.so` is byte-identical (`cmp -s`) to `cand-c-v4b-cross/kernel/libhalomesh_kernels.so`.
- **Exact diffstat:** `8 files changed, 446 insertions(+), 1 deletion(-)` across `kernels/runtime/src/`.
- **C ABI & control-plane compatibility:** `nm -D --defined-only` (22 `T hm_engine_*` symbols) and `nm -D -u` on `/tmp` copies of `libhalomesh_runtime.so` are 100% identical between `cand-c-v4b` and `cand-c-v6`. All 16 `hm_engine_*` `dlsym` symbols referenced by both approved `halomesh-control-plane-cand-c-v3c` and `halomesh-control-plane-cand-c-v3d` are present and unchanged.
- **Build flags (`cand-c-v6-cross/runtime`):** `CMAKE_BUILD_TYPE=Release`, `TARGET_GPU_ARCH=gfx1151`, `hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fPIC -fvisibility=hidden -fno-fast-math -ffp-contract=off -DHM_TIER1_EAGER_FUSIONS=1`. `ctest` in `cand-c-v6-cross.log`: 10/10 passed.

### 2. ISA & Kernel Descriptor Audit (`gfx1151`, on `/tmp` copy)

- `audit_isa.py -v gfx1151` on `libhalomesh_runtime.so`: **PASS** (`1,069` wave32 kernels across `7` offload images, `0` VGPR/SGPR spills, `0` private scratch, `0` FP64 instructions; `wmma: 2104, bpermute: 5028, bfi: 2375`).
- `audit_isa.py -v gfx1151` on `libhalomesh_kernels.so`: **PASS** (`829` wave32 kernels across `6` offload images, `0` spills, `0` scratch, `0` FP64).
- `hipLaunchCooperativeKernel` added in delta: **0 hits**.
- All 4 new `k_engram_*` kernels inspected from offload image `.0.hipv4-amdgcn-amd-amdhsa--gfx1151`:

| Kernel | VGPR | SGPR | LDS | Spills | Priv | `rsrc1` | FRM32 | FDM32 | DX10_CLAMP | IEEE | WAVE32 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `k_engram_accum_f32_v4` | 14 | 8 | 0 | 0 | 0 | `0xe0af0001` | 0 (RNE) | 3 (preserve) | 1 | 1 | 1 |
| `k_engram_accum_f32` | 6 | 8 | 0 | 0 | 0 | `0xe0af0000` | 0 (RNE) | 3 (preserve) | 1 | 1 | 1 |
| `k_engram_sum_to_bf16_v4` | 12 | 10 | 0 | 0 | 0 | `0xe0af0001` | 0 (RNE) | 3 (preserve) | 1 | 1 | 1 |
| `k_engram_sum_to_bf16` | 8 | 10 | 0 | 0 | 0 | `0xe0af0000` | 0 (RNE) | 3 (preserve) | 1 | 1 | 1 |

- **Disassembly verification:**
  - Finite fast path uses `v_add_f32_e32` with `FRM32=0` (RNE), `FDM32=3` (FP32 denormals preserved in and out), and `IEEE=1`.
  - Special-exponent slow path (`(ua & 0x7f800000) == 0x7f800000 || (ub & 0x7f800000) == 0x7f800000`) checks `|a| >= 0x7f800001` first (`v_or_b32 0x400000, a`), then `|b| >= 0x7f800001` (`v_or_b32 0x400000, b`), then `|a| == 0x7f800000 && (a ^ b) == 0x80000000` (`v_mov_b32 0xffc00000`), matching x86 `vaddps` / `reduce3.hpp` bit-for-bit.
  - BF16 packing tests NaN via `v_cmpx_u_f32_e32 v, v`, emitting `(u >> 16) | 0x0040` (`v_or_b32 64` / `v_or_b16 ..., 64`) on NaN lanes and `(u + 0x7fff + ((u >> 16) & 1)) >> 16` (`v_bfe_u32` + `v_add3_u32(..., 0x7fff)`) on finite/Inf lanes, matching `hm_rdma_f32_to_bf16_rne` and `pack_rne()` bit-for-bit.
  - Accumulation order in `forward.cpp:440-447` computes `e.tmp_f32 = y0`, `e.eng_partial_f32 = y1`, `e.tmp_f32 = rank_add_f32(y0, y1)`, `e.eng_partial_f32 = y2`, `e.eng_kv_bf16 = f32_to_bf16_rne_rdma(rank_add_f32(tmp_f32, y2))`, preserving exact `((y0 + y1) + y2)` rank order.

### 3. Correctness, Concurrency, DualPipe & Security Audit

- **Startup peer `engram.wkv` replication (`engine.cpp:1000-1067`, `collectives.cpp:675-686`):**
  - Validates exact tensor shapes/dtypes/bytes for Layers 1 and 14 (`[25600, 2048]` FP8 = `52,428,800 B`; `[800, 64]` UE8M0 = `51,200 B`, matching `loader.cpp:638-641` and `ops/shard_model.py:1238-1265`).
  - `3 MiB` chunk loop: weights transfer in `17` chunks (`16 * 3 MiB + 2 MiB = 52,428,800 B`), scales in `1` chunk (`51,200 B`). `3 * 3 MiB = 9 MiB <= 10 MiB = kGatherBytes` (enforced by `static_assert`).
  - In-order `e.stream` ordering: chunk `c` copies `local_dev + off` into `e.gather_buf + me * len` (strictly after chunk `c-1`'s D2D reads from `e.gather_buf`), `hipStreamSynchronize(stream)` drains before `gather_engram_wkv_chunk()` runs RDMA, and a final `hipStreamSynchronize(stream)` finishes after the loop before returning.
  - `peer_slot(me, r)` and `peer_rank_from_slot(me, p)` form an exact bijection over `{0, 1}` for all `me in {0, 1, 2}`; `forward.cpp:418` adds an explicit `if (slot >= 2u) return HM_ENGINE_E_INVALID;` fail-closed guard.
  - Partial `hipMalloc` failure frees `pw`/`ps` immediately; earlier allocations are freed in `workspace_free()` (`engine.cpp:610-619`) after stream fence.
  - `HALOMESH_ENGRAM_ALLGATHER_EMBED=0` returns immediately at `engine.cpp:1029` (zero `hipMalloc`, zero RDMA, zero arena bytes in `workspace.cpp:112-113`).
- **DualPipe (`e.pipe != nullptr`) & `allgather_engram_embed()` (`collectives.cpp:688-718`, `forward.cpp:377-450`):**
  - **Per-lane scratch isolation:** Lane A and Lane B have separate `gather_buf` (`10 MiB` each), `eng_embed`, `eng_embed_all` (`3 MiB` each), `eng_partial_f32` (`25 MiB` each), `eng_kv_bf16`, `tmp_f32`, and `moe_grouped_scratch`. `g_stream` and `g_err` in `runtime_ops.hip:4583-4584` are `thread_local`, set per lane thread in `dual_prefill()`.
  - **Synchronization:** When `e.pipe != nullptr`, `post_transfer()` copies `local_dev -> lane.gather_buf + offsets[r]` on `lane.stream`, enqueues `k_signal_seq` (`__threadfence_system()` + system-scope release store to `f.produced`), wakes the RDMA worker (`gather_bytes()` waits on `f.produced`, writes all 3 slices to `lane.gather_buf`, releases `f.done`), and enqueues `k_wait_flag` (system-scope acquire wait on `f.done`) on `lane.stream`. `allgather_engram_embed()` then enqueues `hipMemcpyAsync(full_dev, g.buffer, plan.total_bytes, D2D, lane.stream)` strictly after `k_wait_flag` and before `run_rank_gemm(0/1/2)`. Subsequent `post_transfer()` calls on the same lane cannot signal `f.produced` until that D2D copy completes on `lane.stream`; `index_queries_dist()` (`dist_index=1`) also calls `hipStreamSynchronize(stream)` (`forward.cpp:776`) before touching `lane.gather_buf`.
  - **Deadlock freedom:** All 3 ranks execute the identical `StepPlan`, `batches[0]`/`batches[1]`, `engram_allgather_embed`, and `engram_allgather_min_rows`. `PipeTurns` deterministically interleaves `A[i], B[i]` and drains remaining lane ops at `cache_boundary()`/`turns.boundary()`, so uneven lane chunk counts or mixed AG/AR lanes stay in lockstep across ranks 0, 1, 2.
  - **Overlap pingpong transitions (`e.pipe == nullptr`, `overlap == true`):**
    - `AR -> AG`: `if (previous)` drains `Worker::Posted` via `drain_reduction(e)`, runs `gate(r0 - previous, previous)`, and clears `previous = 0` before `prefetch.wait()` or touching `e.tmp_f32`/`e.eng_kv_bf16`.
    - `AG -> AR`: queues `dequant` + `project` + `OutputReduction` strictly after `gate(r0, cnt)` on `e.stream` with `previous == 0`; `drain_reduction()` copies into `e.eng_kv_bf16` strictly after `gate(r0, cnt)` completes.
  - **`cp_capture()` and `padded_projection()`:** `eligible()` returns `false` when `cp_capture` is true and `forward.cpp:386` skips the `ag_ready` abort during `cp_capture()`. When `launch != cnt`, `run_rank_gemm` calls `padded_projection()` using per-lane `e.moe_grouped_scratch` (`~6.6 MiB` needed for `launch <= 65`), matching the baseline FP8 WMMA tile launch width identically.
- **Security & isolation audit (Coverage: 2 new env-var entry points, 2 new startup/runtime RDMA paths, 2 new per-lane GPU scratch buffers, 1 revoke/teardown scrub boundary; reviewed 100% of touched surfaces):**
  - **Env validation:** `HALOMESH_ENGRAM_ALLGATHER_EMBED` strictly bounded to `[0, 1]` and `HALOMESH_ENGRAM_ALLGATHER_MIN_ROWS` to `[1, kMaxRows]` via `std::from_chars` full-string parse (`engine.cpp:1137-1138`), failing closed on invalid input.
  - **Heterogeneous rank rejection:** `fabric_preflight_mode()` bit 3 (`engine.cpp:1197`) rejects `EMBED=0` vs `1` mismatch before `setup_engram_wkv_peers()` (preventing startup RDMA hang). `fabric_readiness_signature()` (`engine.cpp:1211`) hashes both `engram_allgather_embed` and `engram_allgather_min_rows` to reject `MIN_ROWS` or binary skew across ranks.
  - **`kCmdRevoke` and teardown scrub:** In arena mode (`e.ws && e.ws_bytes`), both lanes' `eng_embed_all` and `eng_partial_f32` sit between `e.gate_ids` and `e.gate_bias_buf` (`workspace.cpp:69-115`), so `purge_prefixes()` Step 6 `zero_span(e.gate_ids, e.gate_bias_buf)` (`prefix.cpp:506`) zeroes both lanes before stream fence. In non-arena mode, `scrub_lane_scratch()` (`prefix.cpp:588-591`) explicitly zeroes both lanes' `eng_embed_all` and `eng_partial_f32`. `scrub_vision()` zeroes both lanes' `gather_buf`. Static `eng_wkv_peer_w/s` weights remain intact across `kCmdRevoke` and are freed in `workspace_free()`, which also zeroes all of `e.ws` (`engine.cpp:477-484`) before `hipFree(e.ws)`.
  - **Skipped security checklist areas (not applicable to C++/HIP runtime delta):** web/HTML/XSS/CSRF, SQL/ORM, auth/session cookies, cloud/IaC/container configs.

### 4. Host Tests, Mutation Check & Hygiene Scans (CPU 4)

| Check | Command / Mode | Result |
|---|---|---|
| Host test (`g++` standalone) | `g++ -O2 -std=c++20 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off` | **PASS:** 624,791 checks |
| Host test (`g++` + real `reduce3.hpp` AVX-512) | `-DHM_TEST_REAL_REDUCE3` + real `libhalomesh_transport_pic.a` | **PASS:** 1,046,087 checks (210,648 triples verified against AVX-512 `reduce3.hpp`) |
| Host test (`clang++` UBSan standalone) | `clang++ -O2 -std=c++20 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all` | **PASS:** 624,791 checks, 0 UBSan faults |
| Host test (`clang++` UBSan + real `reduce3.hpp`) | `-DHM_TEST_REAL_REDUCE3 -fsanitize=undefined -fno-sanitize-recover=all` | **PASS:** 1,046,087 checks, 0 UBSan faults |
| Negative mutation control (two-edit check) | Mutated `0xffc00000u -> 0x7fc00000u` in `/tmp` copy of `engram_allgather.hpp` | **VERIFIED:** test failed immediately as expected |
| `ldd` dynamic dependencies | `diff -u` of `cand-c-v4b` vs `cand-c-v6` `libhalomesh_runtime.so` | **PASS:** 100% identical (18 entries, zero new deps) |
| Binary `strings -a` hygiene | Scanned `/tmp` copies of `libhalomesh_runtime.so` and `libhalomesh_kernels.so` for `/home/`, PII, hostnames, private IPs, secrets | **CLEAN:** 0 hits |
| Privacy guard | `python3 ops/check_privacy.py --files <delta> <test> <engram_allgather.hpp>` | **CLEAN:** exit 0, 0 hits |
| `ml_redflag_scan.py` | Run on `v4b -> v6` delta in temp git repo | **CLEAN:** 0 hits |
| `find_litter.py` | Run on `v4b -> v6` delta in temp git repo | **CLEAN:** 0 candidates |

#### `perf_redflag_scan.py` Disposition (10 hits in `engine.cpp`, 0 hot-path hits)

| Line (`kernels/runtime/src/engine.cpp`) | Pattern | Disposition | Reason |
|---:|---|---|---|
| 612, 616 | `ALLOC_IN_PATH` (`hipFree`) | **Justified** | Teardown only (`workspace_free`) |
| 1013, 1025 | `HOST_SYNC` (`hipStreamSynchronize`) | **Justified** | Cold startup only (`exchange_wkv_tensor`, runs once at fabric connect) |
| 1050-1053 | `ALLOC_IN_PATH` (`hipMalloc`/`hipFree`) | **Justified** | Cold startup only (`setup_engram_wkv_peers`, runs once at fabric connect) |
| 1122 | `REMOVED_FAST_PATH` (`cp_graph` line edit) | **False positive** | Appended `engram_allgather_embed` and `engram_allgather_min_rows` to `fabric_readiness_signature()` initializer list; `cp_graph` untouched |
| 1385 | `LOGGING_IN_PATH` (`fprintf(stderr)`) | **Justified** | Cold startup error log in `engine_connect_fabric()` |

---

## Not Verified Here (Deferred to Stage 5 Live 3-Node A/B)

- Live 3-node GPU execution, thermal/power-matched four-dimensional A/B benchmark (`HALOMESH_ENGRAM_ALLGATHER_EMBED=0` vs `1` across cold/warm/queued TTFT, solo + concurrent decode tok/s + ITL p99, short-to-128k prefill tok/s, and end-to-end greedy + `temp > 0` parity), and live `MemAvailable` residency on all three compute nodes.

## Cleanup

Deleted `/tmp/rev-candc6/` after binary/ISA/host-test verification and confirmed zero tracked edits in `/workspace/HaloMesh-dspine2` and this worktree. Only untracked `work/review-candc6-a/REPORT.md` was written.
