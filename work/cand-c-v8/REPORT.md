# Track 1 `cand-c-v8` Unified Overlay Report (LH-DEC35)

## Result

Assembled the unified Track 1 `cand-c-v8` source overlay on top of base commit `db0143abed1c91c5c69f984f0cd69f7df934949d` by combining all four approved, silicon-proven Track 1 wins: `cand-c-v7b` (`HALOMESH_DSPINE2_BATCH_SAVE`, `HALOMESH_MULTIRUN_FFN_GRAPHS=0|1|2`, `HALOMESH_DECODE_TELEMETRY`), `cand-c-v6` (`HALOMESH_ENGRAM_ALLGATHER_EMBED=0|1`, `HALOMESH_ENGRAM_ALLGATHER_MIN_ROWS`), Dispatch #1 `index_tile16_v2c`, and Dispatch #2 `w13_bm64_v2b`. Zero `A36 BM=128` (`grouped.hpp`), zero `w2_bm64_v2b`, and zero edits to `control-plane/`, `kernels/include/`, `kernels/transport/`, or the public C ABI.

All 5 host unit test suites (12 binaries across GCC 16.2.1 `-O2 -Wall -Wextra -Werror` and Clang 23.1.8 `-O2` ASan+UBSan+LSan) passed with zero failures and zero diagnostics. All patch algebra checks passed forward and reverse with `-C3 --whitespace=error`.

## Deliverables and SHA-256 Digests

| File | Lines | SHA-256 |
| --- | ---: | --- |
| `cand_c_v8_delta_vs_cand_c_v7b.patch` | 1153 | `dba5006b7fbe9db67152501baf246c142d74ac5b7f9947cecfeaab845eecb32b` |
| `cand_c_v8_overlay_vs_b8.patch` | 24103 | `ef64204ebe3bf0d6d8b973dbbb2b15f665b152f182824eb7f21fa6e29b48d748` |

## Input Verification Notes

All locked input patches matched their published manifests:
- `cand_c_v7b_overlay_vs_b8.patch`: `db1438d6c749398cc32c3a34e46be6ba90c7e3d62afb8b749d13a8ae1278ec67` (`cand-c-v7b-cross/sources.sha256` OK; `db0143ab + v7b_overlay == cand-c-v7b-cross/src` byte-identical).
- `cand_c_v7b_delta_vs_cand_c_v7.patch`: `2c1c3dd10be49d91478e9289720f73b04a25787e5390da3b65a8af15c49b09bb`.
- `engram_allgather_delta_vs_cand_c_v4b.patch` (located in `lab/engram-allgather/`, paired with `test_engram_allgather_host.cpp`): `abe1d349f055d3ee38789172c92d9df986a8b3ad712ba281f54e55ad987c0383` (matches `cand-c-v6-cross/artifacts.sha256` and reproduces `cand-c-v6-cross/src` byte-for-byte from `cand-c-v4b-cross/src`; note the digest printed in the older `lab/engram-allgather/REPORT.md` table is stale).
- `index_tile16_v2_vs_cand_c_v4b.patch`: `0f31eb85550c0c9ae8b3eeb08ddd06aa4cfcc3430639b030af3cfbf292a23c90` (`index_tile16_v2c/SHA256SUMS` OK).
- `w13_bm64_lds_reuse_vs_cand_c_v4b.patch`: `952e070361f548ee388017127ee2eeb6c532d1543649a9899e11fd6f466248ec` (`w13_bm64_v2b/SHA256SUMS` OK).

## Composition and Overlap Resolution

9 of 10 delta files applied cleanly with `git apply -C3 --whitespace=error` directly onto `cand-c-v7b-cross/src`:
- `kernels/hip/index.hip` (Dispatch #1, byte-identical to `v4b + index_tile16_v2c`)
- `kernels/hip/linear.hip` (Dispatch #2, byte-identical to `v4b + w13_bm64_v2b`; `phased_weights = First && !Shared && Layout == Panel::padded && Rows == 64` at line 1634, W1/W3 only)
- `kernels/runtime/src/collectives.cpp`, `engram_allgather.hpp`, `prefix.cpp`, `runtime_ops.hip`, `workspace.cpp` (all 5 byte-identical to `cand-c-v6-cross/src`)
- `kernels/runtime/src/forward.cpp` (applied cleanly; `slot >= 2u` guard preserved at line 419; exact `+/-` lines match `v6` delta)
- `kernels/runtime/src/runtime_internal.hpp` (applied cleanly; exact `+/-` lines match `v6` delta)

Only `kernels/runtime/src/engine.cpp` had two 1-line context overlaps (both resolved manually with exact `+/-` line parity vs `v6` delta):
1. Include block: kept `"dspine2_save_batch.hpp"` and added `"engram_allgather.hpp"` right below it.
2. `fabric_readiness_signature` (`engine.cpp:1229-1249`): added `uint32_t(e.engram_allgather_embed), e.engram_allgather_min_rows,` right after `uint32_t(e.dist_index),` while keeping `uint32_t(e.dspine2_batch_save),` and `uint32_t(e.multirun_ffn_graphs),`.

All runtime flags coexist with their exact original strict parsers:
- `HALOMESH_ENGRAM_ALLGATHER_EMBED` (`engine.cpp:1160`, `number(..., 0, 1)`, bit 3 of `fabric_preflight_mode` at `engine.cpp:1225`, included in `fabric_readiness_signature` at `engine.cpp:1239`)
- `HALOMESH_ENGRAM_ALLGATHER_MIN_ROWS` (`engine.cpp:1161`, `number(..., 1, kMaxRows)`, included in `fabric_readiness_signature` at `engine.cpp:1239`)
- `HALOMESH_MULTIRUN_FFN_GRAPHS` (`engine.cpp:1165`, `parse_mr_ffn_mode` allowing `0|1|2`, included in `fabric_readiness_signature` at `engine.cpp:1245`)
- `HALOMESH_DECODE_TELEMETRY` (`engine.cpp:1166`, `dspine2_save_batch::parse_bool_flag`, intentionally excluded from `fabric_readiness_signature` because it is read-only stderr output)
- `HALOMESH_DSPINE2_BATCH_SAVE` (`engine.cpp:1201`, `dspine2_save_batch::parse_bool_flag`, included in `fabric_readiness_signature` at `engine.cpp:1241`)

`kernels/runtime/tests/test_runtime.cpp` is unchanged vs `cand-c-v7b-cross/src` (neither `v6` nor `v7` modified `test_runtime.cpp`), preserving all `v7b` assertions verbatim for `HALOMESH_MULTIRUN_FFN_GRAPHS` and `HALOMESH_DECODE_TELEMETRY`.

## Delta Diffstat (`cand-c-v7b` -> `cand-c-v8`)

10 files changed, 786 insertions(+), 90 deletions(-).

| File | + | - |
| --- | ---: | ---: |
| `kernels/hip/index.hip` | 220 | 8 |
| `kernels/hip/linear.hip` | 120 | 81 |
| `kernels/runtime/src/collectives.cpp` | 51 | 0 |
| `kernels/runtime/src/engine.cpp` | 95 | 1 |
| `kernels/runtime/src/engram_allgather.hpp` | 157 | 0 |
| `kernels/runtime/src/forward.cpp` | 65 | 0 |
| `kernels/runtime/src/prefix.cpp` | 4 | 0 |
| `kernels/runtime/src/runtime_internal.hpp` | 15 | 0 |
| `kernels/runtime/src/runtime_ops.hip` | 57 | 0 |
| `kernels/runtime/src/workspace.cpp` | 2 | 0 |

`cand_c_v8_overlay_vs_b8.patch` touches 41 files relative to `db0143abed1c91c5c69f984f0cd69f7df934949d`.

## Patch Algebra and Exclusion Proofs

- `git apply --check -C3 --whitespace=error` forward and reverse of `cand_c_v8_delta_vs_cand_c_v7b.patch` on a copy of `cand-c-v7b-cross/src`: PASS; reversing returns byte-identical `cand-c-v7b-cross/src`.
- `diff -rq --exclude=.git --exclude=build` between `db0143ab + v7b_overlay + v8_delta` and `db0143ab + v8_overlay`: empty (byte-identical).
- `git apply --check -C3` forward and reverse of `cand_c_v8_overlay_vs_b8.patch` on `db0143ab`: PASS.
- `diff -rq --exclude=.git --exclude=build` confirmed `v8 == v7b` for: `control-plane/`, `kernels/include/`, `kernels/transport/`, `kernels/hip/grouped.hpp`, `kernels/runtime/src/dspine2.cpp`, `kernels/runtime/src/dspine2_save_batch.hpp`, `kernels/runtime/src/multirun_ffn_graph.hpp`, and `kernels/runtime/tests/test_runtime.cpp`.
- Line-by-line `+/-` diff comparison of `forward.cpp`, `runtime_internal.hpp`, and `engine.cpp` against `engram_allgather_delta_vs_cand_c_v4b.patch`: exact match on all three files.

## Host Test Matrix (CPU 6 Only, No `hipcc` / GPU)

GCC 16.2.1 (`-std=c++20 -O2 -Wall -Wextra -Werror`) and Clang 23.1.8 (`-std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g`, `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`, `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`). `-fno-fast-math -ffp-contract=off` was passed for the runtime tests (matches their prior runs) and omitted for `test_w13_bm64_v2.cpp` and `test_index_tile16_v2.cpp` (matches their prior runs).

| Test | Source | GCC `-O2` | Clang `-O2` ASan+UBSan+LSan |
| --- | --- | --- | --- |
| `test_a22b_multishape.cpp` | `cand-c-v7b-cross` | `9577 checks, 0 failures` | `9577 checks, 0 failures` |
| `test_dspine2_save_batch.cpp` | `cand-c-v7-cross` | `1791 checks, 0 failures` | `1791 checks, 0 failures` |
| `test_engram_allgather_host.cpp` (standalone) | `lab/engram-allgather` | `624791 checks passed` | `624791 checks passed` |
| `test_engram_allgather_host.cpp` (`-DHM_TEST_REAL_REDUCE3 -march=native`, AVX-512=1, with `hm_rdma_f32_to_bf16_rne` shim copied verbatim from `rdma_fabric.cpp:1839-1848`) | `lab/engram-allgather` | `1046087 checks passed` (210648 triples) | `1046087 checks passed` (210648 triples) |
| `test_w13_bm64_v2.cpp` (`-DW13_SPEC_USE_UPSTREAM`) | `w13_bm64_v2b` | `190463 checks, 0 failures` | `190463 checks, 0 failures` |
| `test_index_tile16_v2.cpp` | `index_tile16_v2c` | `261 checks, 0 failures` | `261 checks, 0 failures` |

## Static Scans

- `perf_redflag_scan.py --base HEAD` (delta vs `v7b`, 19 hits: 2 HIGH, 17 CHECK):
  - `HIGH HOST_SYNC` x2 (`engine.cpp:1036`, `1048`): **Justified**. One-time startup `hipStreamSynchronize` in `exchange_wkv_tensor` during `engine_connect_fabric` when `HALOMESH_ENGRAM_ALLGATHER_EMBED=1`; never in decode or prefill hot loops.
  - `CHECK FP64_IN_KERNEL` x1 (`index.hip:232`): **False positive**. Comment text containing `double-buffered`; zero FP64 device ops.
  - `CHECK REMOVED_FAST_PATH` x8 (`linear.hip:1601, 1647, 1665, 1671, 1673, 1675, 1677, 1706`): **Justified**. Code refactored into `grouped_columns2` helper and `phased_weights` W1/W3 LDS-reuse path (`w13_bm64_v2b`); all `wmma_f32_16x16x16_bf16_w32`, `float4`, and `sched_barrier` constructs remain in the active path.
  - `CHECK ALLOC_IN_PATH` x6 (`engine.cpp:635, 639, 1073-1076`): **Justified**. One-time startup `hipMalloc` and teardown `hipFree` of static peer `wkv` weights/scales.
  - `CHECK REMOVED_FAST_PATH` x1 (`engine.cpp:1150`): **False positive**. Edited `fabric_readiness_signature` initializer list to include `engram_allgather_embed` and `engram_allgather_min_rows`.
  - `CHECK LOGGING_IN_PATH` x1 (`engine.cpp:1416`): **Justified**. One-time startup error `fprintf` inside `engine_connect_fabric`, matching `setup_engram`.
- `ml_redflag_scan.py --base HEAD`: 0 hits.
- `find_litter.py --base HEAD`: 0 candidates.
- PII / local-path / secret / agent-trailer grep on both patches: 0 hits.

## Not Verified Here (Containment Boundary)

- `hipcc --offload-arch=gfx1151` cross-compilation of the unified `cand-c-v8` tree (`libhalomesh_kernels.so`, `libhalomesh_runtime.so`, `test_runtime.cpp`, and runtime tests) was not run because this task forbids `hipcc` and GPU access.
- Combined 4-win end-to-end cluster verification (4D benchmark gate: TTFT cold/warm/queued, decode tok/s + ITL p99, cold prefill tok/s, exact greedy + sampled lossless parity) and mandatory pre-deploy independent review remain to be run before any cluster push.
