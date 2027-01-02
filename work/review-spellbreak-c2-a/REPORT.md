# Stage 4 Independent Pre-Deploy Review: `spellbreak-c-v2` (`LH-DEC27`)

- **Task ID:** `LN-REV-SPELLBREAK-C2`
- **Role:** Independent Stage 4 Pre-Deploy Reviewer (Reviewer A)
- **Target:** Track 2 `spellbreak-c-v2` (`spellbreak-c-v1` + `12.5x` Engram RDMA Wire Cut - Silicon-Rejected `BM=128` Dead Path, `+445/-563`, `-118` net LOC)
- **Paired Control Plane:** `halomesh-control-plane-spellbreak-c-v1-clean` (already approved, zero Rust changes)
- **Date:** 2026-12-30
- **Verdict:** **APPROVE** for drained 3-node Spellbreak A/B benchmarking (`HALOMESH_ENGRAM_ALLGATHER_EMBED=0` vs `1`, paired with `halomesh-control-plane-spellbreak-c-v1-clean`).

## What this change does

`spellbreak-c-v2` makes two clean changes on top of the approved `spellbreak-c-v1` baseline:

1. **Deletes the silicon-rejected `BM=128` grouped GEMM path** (`-562` LOC across `kernels/hip/grouped.hpp` and `kernels/hip/linear.hip`), removing the `HALOMESH_GROUPED_BM128` toggle and restoring both HIP files byte-for-byte to base commit `fb57e40b4e04c64790212a190717879d1accedd8`.
2. **Ports the opt-in Engram embedding AllGather path from `cand-c-v6`** (`+445/-1` LOC across 8 files in `kernels/runtime/src/`), defaulting OFF (`HALOMESH_ENGRAM_ALLGATHER_EMBED=0`, `HALOMESH_ENGRAM_ALLGATHER_MIN_ROWS=64`). When enabled on prefill chunks of at least `min_rows`, each rank gathers the other two ranks' compact `2048`-dim BF16 Engram embeddings (`8,192 B/row` TX per rank) instead of AllReducing `25600`-dim FP32 outputs (`102,400 B/row` TX per rank, an exact `12.5x` wire reduction), runs the three rank GEMMs locally using startup-replicated native FP8/UE8M0 `engram_wkv` weights, and reduces in exact global rank order `(y0 + y1) + y2` to BF16 bit-for-bit identically to `reduce3.hpp`. It also drops a duplicate `#include "multirun_ffn_graph.hpp"` in `runtime_internal.hpp`.

## Changes and why

| Area / file | Delta | What changed | Why |
|---|---:|---|---|
| `kernels/hip/grouped.hpp` | `-66` | Removed `grouped_bm128_*` geometry helpers; matches `fb57e40b` byte-for-byte | Deletes silicon-rejected dead code |
| `kernels/hip/linear.hip` | `-496` | Removed `HALOMESH_GROUPED_BM128`, `grouped_schedule_bm128`, `grouped_bm128_tile`, `grouped_project_bm128`; matches `fb57e40b` byte-for-byte | Deletes dead kernels and env toggle |
| `kernels/runtime/src/engram_allgather.hpp` | `+157` | New header (byte-identical to `cand-c-v6`): geometry constants, rank/slot bijection, eligibility guard, `3 MiB` Wkv chunk planner, embed gather planner, bit-exact `rank_add_f32` and `f32_to_bf16_rne_rdma` | Shared host/device invariants and exact RDMA reduction parity |
| `kernels/runtime/src/engine.cpp` | `+94` | Startup `setup_engram_wkv_peers` / `exchange_wkv_tensor`, teardown `hipFree`, `lane_b` flag copy, env parsing (`EMBED=0`, `MIN_ROWS=64`), `fabric_preflight_mode` bit 3, `fabric_readiness_signature` hash | Replicates peer Wkv once at connect; fails closed on rank config mismatch |
| `kernels/runtime/src/forward.cpp` | `+65` | Opt-in AG branch in `apply_engram`: drains any in-flight `OutputReduction`, allgathers embeddings, runs ranks `0, 1, 2` GEMMs (with `padded_projection` support), reduces via `engram_accum_f32` + `engram_sum_to_bf16` | Cuts prefill Engram RDMA volume `12.5x` while preserving bit-exact output |
| `kernels/runtime/src/runtime_ops.hip` | `+57` | Four new wave32 kernels (`k_engram_accum_f32{,_v4}`, `k_engram_sum_to_bf16{,_v4}`) and aligned `v4` launchers | Executes `(y0 + y1) + y2` and RDMA-exact BF16 RNE on GPU |
| `kernels/runtime/src/collectives.cpp` | `+51` | Compile-time `static_assert`s, `gather_engram_wkv_chunk` (startup), `allgather_engram_embed` (sync + DualPipe `post_transfer`) | Reuses existing `10 MiB` `gather_buf` with zero extra RDMA bounce buffers |
| `kernels/runtime/src/runtime_internal.hpp` | `+15/-1` | Added scratch sizing constants, `static_assert`s, `Engine` fields, and declarations; removed duplicate `#include "multirun_ffn_graph.hpp"` | Wires per-lane scratch and removes include litter |
| `kernels/runtime/src/prefix.cpp` | `+4` | Scrubs `eng_embed_all` and `eng_partial_f32` for both lanes during `kCmdRevoke` | Keeps tenant prompt activation scrub complete |
| `kernels/runtime/src/workspace.cpp` | `+2` | Allocates per-lane `eng_embed_all` (`3 MiB`) and `eng_partial_f32` (`25 MiB`) only when `engram_allgather_embed` is enabled | Zero RAM overhead when default OFF; disjoint lanes under DualPipe |

Notable side effects:
- Default runtime behavior (`HALOMESH_ENGRAM_ALLGATHER_EMBED=0`) adds `0 B` of RAM and `0` startup collectives. Because `fabric_readiness_signature` now hashes `engram_allgather_embed` and `engram_allgather_min_rows`, mixed `c-v1`/`c-v2` clusters fail closed at startup rather than drifting silently.
- Opt-in `HALOMESH_ENGRAM_ALLGATHER_EMBED=1` adds `209,920,000 B` (`~200.20 MiB`) of replicated peer FP8/UE8M0 Wkv weights plus `29,360,128 B` (`28.00 MiB`) of workspace scratch per lane (`56.00 MiB` with DualPipe), totaling `~256.20 MiB` per rank. Verify `>= 3 GiB` free per-rank RAM margin on the cluster during A/B testing.

## Verdict

**APPROVE.** Zero blocking, high, medium, or low findings were identified across artifact integrity, patch algebra, C ABI stability, `gfx1151` ISA and IEEE FP32 kernel descriptor flags, DualPipe/concurrency invariants, `kCmdRevoke` tenant scrubbing, security hygiene, or host test verification (`1,046,087` checks under GCC `-O2` and Clang UBSan).

## Findings

### Blocking
None.

### Should fix
None.

### Nits
None.

## Verification Evidence (CPU 1, Read-Only on Locked Artifacts)

### 1. Artifact Integrity (Start == End == Pinned SHA-256 + Permissions)

Every pinned artifact was hashed and `stat`-checked at the start and again at the end of the review. All seven matched bit-for-bit with zero drift.

| Artifact | Perms | Size (B) | Start == End == Pinned SHA-256 |
|---|---:|---:|---|
| `lab/spellbreak-c-v1/spellbreak_c_v1_overlay_vs_fb57e40b.patch` | `644` | `940,672` | `2f7ccf4d32db6bdcd77ec1469e969a55a1fc0f0cb7951b43707a81ac20d16655` |
| `lab/spellbreak-c-v2/spellbreak_c_v2_delta_vs_c_v1.patch` | `644` | `61,520` | `d288928d89225d7d9d68e178acc7e9bcd2df941d3c4691816365257c3cbdf942` |
| `lab/spellbreak-c-v2/spellbreak_c_v2_overlay_vs_fb57e40b.patch` | `644` | `937,733` | `a4a78b35492289a919e49fd68ed3552778d429696e38b6a922901a10dca184a9` |
| `research128/spellbreak-c-v2-cross/build-runtime/libhalomesh_runtime.so` | `555` | `12,607,496` | `9560bd3f8efaa9292bbcb26b6c9b02ea2b0a2f37a4fa7a102a8ea90f8fb20aab` |
| `research128/spellbreak-c-v2-cross/build-kernels/libhalomesh_kernels.so` | `555` | `10,713,576` | `f6de3ac51c89c04b854f261e1cbaf3bf21cec505499e5b12868ed8945465274c` |
| `research128/spellbreak-c-v2-cross/build-kernels/halomesh_kernel_bench` | `555` | `11,370,792` | `fc0731f95081481c395fb208b61034d7f3d631cb9b46601b5d215e7b8709999f` |
| `research128/cp-release-bins/halomesh-control-plane-spellbreak-c-v1-clean` | `555` | `9,857,264` | `20bed2cbe57e356e58f804b932bc4d0f467ca2a63e475f4941a26af042dd1d86` |

- Directory permissions verified `0555` on both `build-runtime/` and `build-kernels/` at start and end.
- Base repo `/workspace/HaloMesh-dfly2-fast` `HEAD` verified `fb57e40b4e04c64790212a190717879d1accedd8` at start and end (extracted cleanly via `git archive fb57e40b4e04c64790212a190717879d1accedd8` so local uncommitted edits in that checkout were excluded).
- `sources.sha256` inside `spellbreak-c-v2-cross/src` verified `457/457` files matching at start and end.
- `spellbreak-c-v2-cross/overlay.patch` verified byte-identical to `lab/spellbreak-c-v2/spellbreak_c_v2_overlay_vs_fb57e40b.patch`.

### 2. Patch Algebra, Zero-Drift Boundaries, and C ABI

- Forward and reverse `git apply --check -C3 --whitespace=error` passed for `spellbreak_c_v1_overlay_vs_fb57e40b.patch`, `spellbreak_c_v2_delta_vs_c_v1.patch`, and `spellbreak_c_v2_overlay_vs_fb57e40b.patch`.
- Exact tree equality via `diff -rq`:
  - `(fb57e40b + c_v1_overlay + v2_delta) == (fb57e40b + c_v2_overlay)` (0 differences)
  - `(fb57e40b + c_v2_overlay) == spellbreak-c-v2-cross/src` (0 differences)
- Zero drift between `spellbreak-c-v2` and `spellbreak-c-v1` in `control-plane/`, `kernels/include/`, and `kernels/transport/`.
- `kernels/hip/grouped.hpp` and `kernels/hip/linear.hip` in `spellbreak-c-v2` are byte-identical to `fb57e40b`.
- `nm -D --defined-only` on `/tmp` copies of `libhalomesh_runtime.so` (`v2` vs `v1`): **22/22** exported `hm_engine_*` C ABI symbols identical (and zero diff across all strong `T/D/B/R` dynamic symbols). All symbols resolved via `dlsym` in `control-plane/src/ffi.rs` are present in the 22 exports.

### 3. Independent `gfx1151` ISA & Kernel Descriptor Audit

Executed `audit_isa.py -v gfx1151` with ROCm LLVM (`AOMP-18.0-12`) on `/tmp/rev-sbc2/bins/v2/` copies:

| ELF (`/tmp` copy) | Wave32 Kernels | Images | Spills / Scratch / FP64 | WMMA | BPERMUTE | BFI | Matches Cross Log |
|---|---:|---:|---|---:|---:|---:|---|
| `libhalomesh_kernels.so` | `791` | `6` | `0 / 0 / 0` | `2020` | `4030` | `1997` | 100% identical |
| `halomesh_kernel_bench` | `802` | `7` | `0 / 0 / 0` | `2052` | `4064` | `1997` | 100% identical |
| `libhalomesh_runtime.so` | `917` | `7` | `0 / 0 / 0` | `2104` | `4371` | `2069` | 100% identical |

Spot-checked kernels:
- `index_513_shortlist_kernel`: `27` VGPRs, `51` SGPRs, `44120` B LDS, `0` spills/scratch/FP64 across all 3 ELFs.
- 4 new `k_engram_*` kernels in `libhalomesh_runtime.so`:
  - `k_engram_accum_f32_v4`: `14` VGPRs, `8` SGPRs, `0` LDS
  - `k_engram_accum_f32`: `6` VGPRs, `8` SGPRs, `0` LDS
  - `k_engram_sum_to_bf16_v4`: `12` VGPRs, `10` SGPRs, `0` LDS
  - `k_engram_sum_to_bf16`: `8` VGPRs, `10` SGPRs, `0` LDS
- `bm128` kernels remaining: **0** across all 3 ELFs (and 0 source references to `bm128`/`HALOMESH_GROUPED_BM128` in `kernels/`).
- **AMDGPU FP32 IEEE / denormal check on `k_engram_*` kernel descriptors (`.kd` `rsrc1`):** all four new kernels report `fp_round_32=0` (RNE), `fp_denorm_32=3` (IEEE preserve on input and output, no FTZ), `ieee_mode=1`, built with `-O3 -DNDEBUG -fno-fast-math -ffp-contract=off`. Combined with `rdma_fabric.cpp:3820-3840` confirming `reduce3(p[0], p[1], p[2], ...)` global rank order, this confirms bit-exact parity (`0` ULP, including subnormals, tie-to-even, sNaN/qNaN payload priority, and `+Inf + -Inf -> 0xffc00000`) between GPU `k_engram_*` and x86-64 `reduce3.hpp`.

### 4. Delta & Invariant Audit

- **`cand-c-v6` parity:** `engram_allgather.hpp` is byte-identical to `cand-c-v6` (`sha256: 05ee6bc80a6fb1567899e263f7485f63506c409e143598eeadad76fd2afa59d3`). Diffing all 8 runtime files in the delta against `lab/engram-allgather/engram_allgather_delta_vs_cand_c_v4b.patch` shows 100% identical logic (only line-wrapping of `kInlinePicks` in `engine.cpp` and removal of the duplicate `#include "multirun_ffn_graph.hpp"` in `runtime_internal.hpp`).
- **DualPipe and concurrency safety:** `workspace_layout` (`workspace.cpp:109-110`) allocates disjoint `eng_embed_all` and `eng_partial_f32` per lane when `dual = e.pingpong`, and `init_lanes` (`engine.cpp:630,646`) gives `lane_b` its own `10 MiB` `gather_buf`. In `allgather_engram_embed` (`collectives.cpp:607-621`), DualPipe queues `D2D(local -> gather_buf) -> signal_seq(produced) -> wait_flag(done) -> D2D(gather_buf -> full_dev)` strictly on `lane.stream`, so the next `post_transfer` on the same lane cannot overwrite `gather_buf` before `full_dev` is copied, and `dist_index` calls `hipStreamSynchronize(stream)` before writing `gather_buf` (`forward.cpp:762`). Mixed non-AG to AG tile transitions inside `apply_engram` (`forward.cpp:387-392`) call `drain_reduction(e)` and run `gate()` before reusing `eng_kv_bf16`.
- **Bounds and fail-closed guards:** `slot >= 2u` is checked in `apply_engram` (`forward.cpp:405`); `peer_rank_from_slot >= HM_RDMA_WORLD_SIZE` is checked in `exchange_wkv_tensor` (`engine.cpp:971`); `wkv_chunk_slice` enforces `3 MiB` chunks (`3 * 3 MiB = 9 MiB <= 10 MiB kGatherBytes`); `setup_engram_wkv_peers` validates exact tensor dtypes/shapes/sizes (`HM_ENGINE_E_LOAD`) and frees partial `hipMalloc` allocations on error (and `workspace_free` cleans up any previously completed layer/peer pointers).
- **Multi-rank protocol safety:** `fabric_preflight_mode` bit 3 (`engine.cpp:1140`) aborts mismatched `HALOMESH_ENGRAM_ALLGATHER_EMBED` before `setup_engram_wkv_peers` invokes RDMA collectives; `fabric_readiness_signature` (`engine.cpp:1152`) locks both `engram_allgather_embed` and `engram_allgather_min_rows` across all 3 ranks.
- **Spellbreak features intact:** `dfly2` `shortlist = 4096` (`runtime_internal.hpp:1403`, `spec.cpp:846`) and `sharded_softmax_prob` (`runtime_internal.hpp:1505`, `forward.cpp:2467`, `spec.cpp:170`) remain untouched and intact.

### 5. Host Test Verification (CPU 1)

Compiled and ran `lab/engram-allgather/test_engram_allgather_host.cpp` against `spellbreak-c-v2-cross/src/kernels/runtime/src/engram_allgather.hpp` and real `spellbreak-c-v2-cross/src/kernels/transport/src/reduce3.hpp` (`-DHM_TEST_REAL_REDUCE3`, `AVX-512=1`):

- **GCC 16.2.1 (`-std=c++20 -O2 -Wall -Wextra -Werror`):** `INFO: verified 210648 triples against real reduce3.hpp (AVX-512=1)` -> `PASS: 1046087 checks passed (test_engram_allgather_host)`
- **Clang 23.1.8 (`-std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all`):** `INFO: verified 210648 triples against real reduce3.hpp (AVX-512=1)` -> `PASS: 1046087 checks passed (test_engram_allgather_host)`

### 6. Security, Privacy, and Slowdown Scan Coverage

- **Audit depth:** Quick pre-deploy review of the `+445/-563` delta and all 4 release ELFs.
- **Entry points reviewed (3/3 touched in delta):**
  1. Env config parser `runtime_options` (`engine.cpp:1090-1091`): strict `std::from_chars` full-string parse with tight bounds (`[0, 1]` and `[1, kMaxRows]`); invalid input fails closed (`HM_ENGINE_E_INVALID`).
  2. Startup RDMA weight replication `setup_engram_wkv_peers` (`engine.cpp:953-1019`): executes only after preflight mode agreement and before accepting requests; bounded `3 MiB` chunks validated against `kGatherBytes / 3`; static model weights only.
  3. Runtime `kCmdRevoke` scrub (`prefix.cpp:570-573`): zeroes `eng_embed_all` (`3 MiB`) and `eng_partial_f32` (`25 MiB`) for both lanes (`&e` and `e.lane_b`) before stream sync and page release, matching `gather_buf` scrub in `scrub_vision`.
- **Skipped security checklist sections:** Web/HTTP/SQL/XSS/SSRF/authz/supply-chain (zero changes in `control-plane/`, `kernels/transport/`, or dependencies).
- **Binary hygiene across all 4 ELFs (`/tmp` copies):** `0` `/home/` strings, `0` username strings, `0` private/Tailscale IPs, `0` `/tmp/` or `Projects/` build paths, `0` `DT_RPATH`/`DT_RUNPATH`, `0` sanitizer symbols (`__asan`/`__ubsan`/`__tsan`/`__msan`), `0` `__assert_fail` refs. `hipLaunchCooperativeKernel` is only pre-existing in `linear.hip:1409` and `bench_v3.hpp:375` (0 added in delta).
- **Static slowdown scan (`perf_redflag_scan.py` on delta):** `22` hits (`15` HIGH, `7` CHECK), all justified:
  - `13` HIGH `REMOVED_FAST_PATH` (`grouped.hpp:148`, `linear.hip` 12 lines): **Justified** (intentional deletion of silicon-rejected opt-in `BM=128` dead path; default grouped path untouched).
  - `2` HIGH `HOST_SYNC` (`engine.cpp:966,978`): **Justified** (one-time startup weight replication in `exchange_wkv_tensor`, never in token/layer loop).
  - `6` CHECK `ALLOC_IN_PATH` (`engine.cpp:585,589,1003-1006`): **Justified** (one-time startup `hipMalloc` and teardown `hipFree`, never per-token/per-layer).
  - `1` CHECK `LOGGING_IN_PATH` (`engine.cpp:1308`): **Justified** (fatal startup error `fprintf` on `setup_engram_wkv_peers` failure).
- **Litter scan (`find_litter.py` on delta):** `0` candidates.

### 7. Not Yet Verified (Pending Cluster A/B Benchmark Run)

The following require live 3-node cluster execution during the approved drained A/B benchmark run (not runnable on this CPU-only review pass):
- Live silicon greedy and `temp > 0` sampled parity between `HALOMESH_ENGRAM_ALLGATHER_EMBED=0` and `1` on `spellbreak-c-v2`.
- Full 4D performance contract (cold/warm/queued TTFT, solo/concurrent decode tok/s + ITL p99, short-to-long cold prefill tok/s) and per-rank free RAM margin (`>= 3 GiB` headroom) under `EMBED=1`.
- Live `kCmdRevoke` end-to-end smoke with `EMBED=1`.

## Cleanup

Removed `/tmp/rev-sbc2/` completely (verified absent). Zero edits to tracked repo files or locked `0555` artifact directories. Only `work/review-spellbreak-c2-a/REPORT.md` was written.
