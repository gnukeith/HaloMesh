# Stage 4 Independent Pre-Deploy Review: `spellbreak-c-v2` (Reviewer B, independent review)

- **Verdict: `APPROVE`.** All four checklist gates pass on the pinned artifacts. Zero code/runtime/ISA/security/invariant blockers; the c1 control-plane remap blocker is fixed in the reused `-clean` binary (`/home/` 0, `/build/` 345).
- Target: `spellbreak-c-v1` + `cand-c-v6` Engram embed allgather (default OFF, `HALOMESH_ENGRAM_ALLGATHER_MIN_ROWS=64`, 12.5x wire cut) and clean removal of the silicon-rejected `A36 BM=128` path (`grouped.hpp`/`linear.hip` back to exact `fb57e40b`). Delta: 10 files, `+445 / -563` (net -118 LOC).
- Date: 2026-12-30. All CPU work pinned `taskset -c 2`. Artifacts read-only; scratch `/tmp/rev-sbc2-sec` removed after verification.

## What this change does

Adds the approved `cand-c-v6` Engram AG path on top of `spellbreak-c-v1`: each rank allgathers its 2048-wide BF16 column slice (`8,192 B/row` TX/rank vs `102,400 B/row` AR), runs the same FP8 WMMA GEMM against local + 2 replicated peer `wkv` shards, and sums `((y0+y1)+y2)` with RDMA-identical NaN/Inf/BF16 RNE rules; plus deletes the `A36 BM=128` grouped MoE code and the duplicate `multirun_ffn_graph.hpp` include. `control-plane/`, `kernels/include/`, `kernels/transport/` are byte-identical to `c-v1`, so the rebuilt c1-clean CP binary pairs directly.

| Area | Delta | What changed / why |
|---|---:|---|
| `kernels/hip/{grouped.hpp,linear.hip}` | -66 / -496 | Exact `fb57e40b` revert: `bm128` helpers, 6 project + 2 schedule specializations, `HALOMESH_GROUPED_BM128` |
| `kernels/runtime/src/engram_allgather.hpp` | +157 | New header, byte-identical to `cand-c-v6` (`sha 05ee6bc8...`): `peer_slot/rank`, `eligible`, `rank_add_f32`, `f32_to_bf16_rne_rdma`, 3 MiB chunk + embed planners |
| `kernels/runtime/src/{collectives,engine,forward,runtime_ops,workspace,prefix}.cpp/.hip`, `runtime_internal.hpp` | +288 / -1 | AG gather, startup peer weight exchange, per-chunk AG branch + fail-closed guards, 4 kernels, 28 MiB/lane scratch, revoke scrub, dup include removed |

## Evidence (all commands run by this reviewer on CPU 2)

### 1. Pins, modes, patch algebra, ABI

| Artifact | Mode | SHA-256 (start == end == pinned) |
|---|---:|---|
| `c_v1_overlay_vs_fb57e40b.patch` | 644 | `2f7ccf4d32db6bdcd77ec1469e969a55a1fc0f0cb7951b43707a81ac20d16655` |
| `c_v2_delta_vs_c_v1.patch` | 644 | `d288928d89225d7d9d68e178acc7e9bcd2df941d3c4691816365257c3cbdf942` |
| `c_v2_overlay_vs_fb57e40b.patch` | 644 | `a4a78b35492289a919e49fd68ed3552778d429696e38b6a922901a10dca184a9` |
| `build-runtime/libhalomesh_runtime.so` | **555** | `9560bd3f8efaa9292bbcb26b6c9b02ea2b0a2f37a4fa7a102a8ea90f8fb20aab` |
| `build-kernels/libhalomesh_kernels.so` | **555** | `f6de3ac51c89c04b854f261e1cbaf3bf21cec505499e5b12868ed8945465274c` |
| `build-kernels/halomesh_kernel_bench` | **555** | `fc0731f95081481c395fb208b61034d7f3d631cb9b46601b5d215e7b8709999f` |
| `cp-release-bins/halomesh-control-plane-spellbreak-c-v1-clean` | **555** | `20bed2cbe57e356e58f804b932bc4d0f467ca2a63e475f4941a26af042dd1d86` |

- `cross/overlay.patch` == lab overlay (`cmp`), `sha256sum -c cross/sources.sha256` from `cross/src`: **457/457 OK** (matches `find src -type f` 457).
- `git archive fb57e40b` + v1 overlay + delta == `fb57e40b` + v2 overlay == `cross/src`: all `git apply -C3 --whitespace=error` checks/apply OK; `diff -ruN` **0 lines** for both A==B and A==cross; reverse overlay == base and reverse delta == v1 both **0 lines**.
- `git diff --no-index --stat c1 av`: 10 files, **445+/563-**, exact report/REPORT.md figure.
- Zero drift vs `c-v1`: `diff -rq c1/{control-plane,kernels/include,kernels/transport}` -> **0** each.
- `grouped.hpp` / `linear.hip` vs `fb57e40b`: `cmp` **byte-identical**.
- `nm -D --defined-only` runtime: **22** `hm_engine_*` exports, byte-identical set (and full defined-dynamic diff empty) vs pinned `c-v1` runtime (`e1291e19...`). CP required symbols satisfied; v2 has no ABI change.
- Cross CMake: `Release` `-O3 -DNDEBUG`, `TARGET_GPU_ARCH=gfx1151`, `HALOMESH_TIER1_EAGER_FUSIONS=OFF`; pinned `LastTest.log`: kernels **15/15**, runtime **10/10** `Test Passed` (runtime_tests default-off workspace dual=0/1 included).

### 2. Independent ISA audit (`audit_isa.py -v gfx1151` on `/tmp` copies, ROCm LLVM)

| Binary copy | rc | Result |
|---|---:|---|
| `libhalomesh_kernels.so` | 0 | `791 kernels, 6 images, wave32, 0 spills/scratch/FP64` (v1 799: exactly the 8 `grouped_*_bm128` kernels gone) |
| `libhalomesh_runtime.so` | 0 | `917 kernels, 7 images, wave32, 0 spills/scratch/FP64` (v1 921: -8 `bm128`, +4 `k_engram_*`) |
| `halomesh_kernel_bench` | 0 | `802 kernels, 7 images, wave32, 0 spills/scratch/FP64` (v1 810: -8 `bm128`) |

- Kernel-name set diff vs c1 logs: `kernels`/`bench` only_v1 = the 8 BM128 kernels, only_v2 = none; `runtime` only_v1 = those 8, only_v2 = the 4 engram kernels. Nothing else moved.
- `bm128`/`BM128` in ISA log: **0**; `_f64`/`scratch_`: **0**.
- 4 new runtime kernels (all 0 LDS): `k_engram_accum_f32_v4` 14 VGPR / `k_engram_accum_f32` 6 / `k_engram_sum_to_bf16_v4` 12 / `k_engram_sum_to_bf16` 8. `k_engram_gate` unchanged 18/24/32.
- `index_513_shortlist_kernel` in all 3: **27 VGPR / 51 SGPR / 44120 LDS**, identical.

### 3. Delta, invariants, security, hygiene

- **Port fidelity vs `cand-c-v6`:** `engram_allgather.hpp` `cmp` identical (`05ee6bc8...`); extracted `exchange_wkv_tensor`+`setup_engram_wkv_peers`, `apply_engram`, `k_engram_*`+wrappers are byte-identical to v6; `collectives` differs only by v6's unused `allgather_equal_bytes`; `runtime_internal.hpp`/`prefix`/`workspace` AG lines identical; `engine.cpp` options/preflight/sig/setup lines identical modulo signature wrap.
- **Invariants:** `apply_engram` guard `engram_allgather_embed && !cp_capture && !ag_ready -> E_LOAD` (`forward.cpp:372`), `slot >= 2u -> E_INVALID` (`404-405`), mixed AR->AG does `drain_reduction` + `gate` before AG overwrite (`388-392`); eligibility clamps `rows<=256`, `min_rows=64`, rejects `cp_capture` (`engram_allgather.hpp`); rank-order math `y0->tmp`, `y1->partial`, `accum(tmp,partial)`, `y2->partial`, `sum_to_bf16` (`411-434`) matches `reduce3` order. DualPipe: `e.eng_embed_all`/`eng_partial_f32` via `scratch()` 2x lane offsets (`workspace.cpp:109-110`), lane_b `gather_buf` own half, options copied in `init_lanes` (`engine.cpp:643-644`), peer ptrs read via `root`; pipe lane uses existing `post_transfer` path (`collectives.cpp:607-610`).
- **Startup/scrub:** peer exchange `104,960,000 B`/layer pair in 3 MiB chunks (`17+1` calls, `3*3MiB<=10MiB`, `9MiB<=80MiB max_payload`); `hipMalloc`/free stored before exchange so teardown frees partial failures (`engine.cpp:583-592`); `HALOMESH_ENGRAM_ALLGATHER_EMBED` bit 3 preflight (`1140`) + both knobs in FNV readiness signature (`1152`), defaults OFF/64 (`1125-1126`, `runtime_internal.hpp:1407-1408`). `kCmdRevoke`: arena `zero_span(gate_ids, gate_bias_buf)` covers both new buffers both lanes (`prefix.cpp:467-489`), non-arena `uniq` added for `eng_embed_all`/`eng_partial_f32` (`570-573`).
- **BM=128 removal / dfly2:** `grouped_bm128`/`HALOMESH_GROUPED_BM128` = 0 under `kernels/` and all 3 ELFs; `SuffixStats|suffix_stats|verify_drafts` = 0; `dspine2` only the 2 pre-existing c1 `ffi.rs` test-name strings (kernels 0, ELFs 0); `shortlist=4096` + `HALOMESH_DFLY_SHORTLIST_K` clamp and all `shortlist`/`sharded_softmax_prob` lines in `runtime_internal/engine/forward/spec` identical to c1; `kDflyRows=6`, dup include count = 1.
- **Hygiene:** `ldd` expected (hip64/ibverbs/crypto/stdlib; CP only libc/gcc/m); RPATH/RUNPATH 0; **0** `/home/`, **0** emails/private-IP literals, 0 `hm1_` secrets in 3 C++/HIP ELFs; CP binary **0** `/home/`, 345 `/build/.cargo/...` (c1 remap fix), 4 expected `hm1_` prefix literals. Delta added lines: 445 lines, 0 `/home/`, user, email, priv-IP, em-dash; test file 0 same; patches LF only. Pre-existing base tree hits (13 em-dash, 8 `/home/user` armor tests, 23 RFC1918/test literals) identical in base/c1/v2, 0 in delta files.
- **Scans:** `perf_redflag_scan.py --base` = 22 hits (15 HIGH, 7 CHECK): 13 `REMOVED_FAST_PATH` all in deleted BM128 block (justified), 2 `HOST_SYNC` one-time startup `exchange_wkv_tensor` (`engine.cpp:966,978`), 6 `ALLOC_IN_PATH` startup `hipMalloc`/teardown free (`1003-1006`, `585-589`), 1 `LOGGING_IN_PATH` startup error (`1308`). `find_litter.py --base` = 0 candidates.

### 4. Host test (CPU 2)

Compiled lab `test_engram_allgather_host.cpp` (`ce8349b8...`) against staged `engram_allgather.hpp` + real `kernels/transport/src/reduce3.hpp` + `rdma_fabric.cpp` + `engram_io.cpp`, `-std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -libverbs -lcrypto -pthread`:

- GCC 16.2.1: `INFO: verified 210648 triples against real reduce3.hpp (AVX-512=1)` -> **`PASS: 1046087 checks passed`** (rc 0).
- Clang 23.1.8 `-fsanitize=undefined -fno-sanitize-recover=all` (`UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`): same INFO -> **`PASS: 1046087 checks passed`** (rc 0).
- Standalone (no `HM_TEST_REAL_REDUCE3`): GCC **624791**, Clang UBSan **624791**, both rc 0.

## Nits (non-blocking)

1. `HALOMESH_ENGRAM_ALLGATHER_MIN_ROWS` parses `1..kMaxRows` (8192) but chunks max at 256; `>256` silently stays on AR after paying the 200 MiB peer copy + 100 MB startup exchange. Clamp to `kEngramChunkRows` or document.
2. `EMBED=1` + `CP_GRAPH=1`: `eligible` rejects `cp_capture`, so AG never runs in graph mode while peers/scratch/startup exchange are still paid (`setup_engram_wkv_peers` could skip when `cp_graph`).
3. `test_engram_allgather_host.cpp` stays lab-only; not wired into cross ctest (overlay has no `kernels/tests/` entry).
4. Cross ctest covers default-off workspace dual=0/1; opt-in `EMBED=1` arena delta (+28 MiB/lane, +56 MiB dual) is proven by layout code + `static_assert`s, not a ctest print.

## Pending live gate (not reviewer-blocking)

Default-OFF parity vs `c-v1` and opt-in `EMBED=1` 3-node A/B (cold/warm/queued TTFT, solo/concurrent decode tok/s + ITL p99, cold prefill tok/s, greedy+sampled parity) remain hardware gates; `rank_add_f32`/BF16 RNE parity is host-proved vs `reduce3`/`rdma_fabric`.

## Cleanup

Removed `/tmp/rev-sbc2-sec` (copied bins, patch trees, host test builds, scan repo); locked build/cp/lab dirs untouched; worktree adds only `work/review-spellbreak-c2-sec/REPORT.md`. End re-hash/mode == start pins.
