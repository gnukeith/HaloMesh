# Combined DeepSeek Flagship Candidate C v4 Report

Assembles Candidate C v4 by stacking both opt-in runtime boosters (`LH-DEC14` / `A22` Phase A multi-run `2..8`-stream FFN HIP graph caching and `LH-DEC16` / `A31` / `A33` Priority #1 3-way rank-distributed 400K dense index scoring) onto Candidate C v3 (`150897e0f8c8f53ea03a64b00eeb107d4e9462ba912ca1bdfff5eebc3c8c2e37`) over base commit `db0143abed1c91c5c69f984f0cd69f7df934949d` (`b8`).

Both opt-in switches (`HALOMESH_MULTIRUN_FFN_GRAPHS` and `HALOMESH_DIST_INDEX`) default to `0`. With both off, runtime behavior matches Candidate C v3 with zero extra allocations, zero extra syncs, and zero hot-path overhead. No `ssh`, `scp`, `hipcc`, GPU device, model weight, cluster node, or `hw-runs/` path was touched. No tracked repository file or global config was modified. All temporary staging directories created during this run were deleted.

## Deliverables and SHA-256 Digests

| Artifact | Lines | Bytes | SHA-256 |
|---|---:|---:|---|
| `cand_c_v4_delta_vs_cand_c_v3.patch` | 1,726 | 78,790 | `8ffd20dcac8b8d3ba8d58e01c4373ae187ffeff94cad499e882f5ce44da3b6db` |
| `cand_c_v4_overlay_vs_b8.patch` | 22,324 | 948,569 | `8e6e138a0f43e2d3fecba99ab512b186ea4ca05b5d2707fd827815ac3a40ca7a` |
| `test_cand_c_v4_combined.cpp` | 425 | 17,985 | `f8f3836ac857be4156979c66b5fd2dcbc4abfae68bbecf3e746d3ee5bb17728f` |

Pinned read-only inputs verified before assembly:

| Input | Ref / SHA-256 |
|---|---|
| Base commit (`b8`) | `db0143abed1c91c5c69f984f0cd69f7df934949d` |
| `cand_c_v3_overlay_vs_b8.patch` | `150897e0f8c8f53ea03a64b00eeb107d4e9462ba912ca1bdfff5eebc3c8c2e37` |
| `a22_ffn_graphs_delta_vs_cand_a_v2.patch` (`LH-DEC14`) | `635510cfe8adeae3f0d0abd700c1733dfc16b639fb3817de5f1e92b8f6999911` |
| `a31_dist_index_delta_vs_cand_a_v2.patch` (`LH-DEC16`) | `139cc4ef27caa6be568207b86634a6bcde32e228ba9feaad849fe72a5a39409c` |

In-tree added headers checked directly on the assembled tree:

- `kernels/runtime/src/multirun_ffn_graph.hpp`: `70ee4868691d2f0a7b40177706dc759c26f560dbd026d4f827e55980906ef089` (matches `LH-DEC14`)
- `kernels/runtime/src/dist_index.hpp`: `d3345252a1201c8a113b40731840569ea725bd9ab2b8c661f6b1b784a7ae1e8f` (verbatim from `LH-DEC16`)

Git tree IDs produced in the temporary assembly repo:

- `b8` tree: `e9d427789c4c149b3310e01754f024f99bed0211`
- `b8 + cand-c-v3` tree: `09a18ab58dd097c340b909b6123a48c03a0a051c` (matches Candidate C v3 report)
- `b8 + cand-c-v4` tree: `7f78708c666daa23da030a8dae4d9f2d9b8636f5`

## Diff Stats

Delta vs Candidate C v3 (`cand_c_v4_delta_vs_cand_c_v3.patch`):

```text
 kernels/runtime/src/collectives.cpp        |  86 +++++
 kernels/runtime/src/dist_index.hpp         | 282 ++++++++++++++++
 kernels/runtime/src/engine.cpp             |  70 +++-
 kernels/runtime/src/forward.cpp            | 445 ++++++++++++++++++++++++--
 kernels/runtime/src/multirun_ffn_graph.hpp | 496 +++++++++++++++++++++++++++++
 kernels/runtime/src/prefix.cpp             |   2 +
 kernels/runtime/src/runtime_internal.hpp   |  21 ++
 kernels/runtime/tests/test_runtime.cpp     |  11 +-
 8 files changed, 1373 insertions(+), 40 deletions(-)
```

Full overlay vs `b8` (`cand_c_v4_overlay_vs_b8.patch`):

```text
 38 files changed, 17569 insertions(+), 1041 deletions(-)
```

## Merge Decisions and Interaction Audit

`a22_ffn_graphs_delta_vs_cand_a_v2.patch` applied cleanly (`-C3 --whitespace=error`) directly on `cand-c-v3`. `a31_dist_index_delta_vs_cand_a_v2.patch` applied cleanly on `collectives.cpp` and `dist_index.hpp`, and needed manual context rebasing on `runtime_internal.hpp`, `engine.cpp`, `forward.cpp`, `prefix.cpp`, and `test_runtime.cpp` to preserve `cand-c-v3`'s `LH-A06` chunking and `dspine2_host_stage` layout.

| Interaction | Behavior in Candidate C v4 | Evidence / Verification |
|---|---|---|
| Default-OFF identity (`DIST_INDEX=0`, `MULTIRUN_FFN_GRAPHS=0`) | `e.mr_ffn_graphs` stays `nullptr`; `e.dist_idx_buf` stays empty (0 B allocated); `dist_idx::eligible` returns `false`; `target_layers` skips `MrFfn` in one null check; `index_queries` calls `index_queries_chunk` with `index_chunk_step` | Verified in `engine.cpp` (`init_lanes`, `engine_connect_fabric`), `forward.cpp`, and `test_cand_c_v4_combined.cpp` |
| `fabric_readiness_signature()` distinctness | `e.dist_index` hashed right after `e.tier1_fusions`; `e.multirun_ffn_graphs` hashed right after `e.hip_graphs`. All 4 `(dist_index, multirun_ffn_graphs)` states yield distinct 32-bit FNV-1a signatures across all `(hip_graphs, cp_graph)` combinations | Extracted verbatim from `engine.cpp`: `off=0x1b483a38`, `dist=0x9fbc25a1`, `mrffn=0xf55f78c3`, `both=0xc5a4e716`; mutations dropping either field caught |
| `MrFfn` vs `index_queries_dist` capture safety | `stage_mr_ffn` requires `ffn == true` and `!e.pipe`. `index_queries_dist` runs strictly eagerly on `!ffn` stages (`idx_src` at layers `2, 8, 14, 20`) and checks `in_graph || root.cp_capture()`. No capture-time host collectives | Verified in `forward.cpp:645,810,1678,1861` and `test_cand_c_v4_combined.cpp` (`NotFfnStage`) |
| Buffer / pointer non-aliasing | `MrFfn` captures `slot.tx` (or `e.moe_f32`) plus FFN scratch (`hc_*`, `x_norm`, `gate_*`, `moe_dedup_scratch`). `index_queries_dist` uses `e.gather_buf`, `e.dist_idx_buf`, `e.topk_pos`, `e.cand_ids`, `e.index_*`, and `e.tmp_f32` during `!ffn`, serialized on `e.stream` with stream sync before host staging reuse. Sticky `e.device_error` is read without clearing | Verified across `forward.cpp` and `do_ffn`; cold Step-1 `pending_warm` is skipped if `index_queries_dist` returns an error |
| `index_queries_dist` + `LH-A06` `index_chunk_step` + `LD-DEC9` `index_513_shortlist_kernel` | `index_queries_dist` calls `index_queries_chunk`, which preserves `LH-A06`'s `index_chunk_step(count, cap)` (rebased from `a31`'s un-balanced `off += cap`) and calls `hm_select_tiled_with_maxima` (`shortlist_selection(m, n)`). Layers `2, 8, 14` pass `sel.blocks`; layer `20` passes `sel.block_ids` with newest-block pin via `emitted_key` (`peaks[pin] = UINT32_MAX`) | Verified `forward.cpp:603`, `index.hip:227,859`, `selection.hpp:35`, `test_index_513.cpp`, and `test_cand_c_v4_combined.cpp` (exact `chunk_step` invariants `chunks == n_chunks`, `sum == own`, `max - min <= n_chunks - 1`, and 3-rank `pack_frame`/`validate_chunk_frames` parity for both `p.blocks` and `p.block_ids` + pin) |
| Boundary `R=3`, `n=131072` vs `131073` | At `R=3, n=131072`, each rank owns 1 row, so `shortlist_selection(1, 131072)` is `false` (runs `select_local`/`select_pass`, identical radix cutoff). At `R=3, n=131073` or `R=6, n=131072`, `shortlist_selection` is `true` on every rank | Verified in `test_cand_c_v4_combined.cpp` and `test_index_513.cpp` |
| Shape-by-shape coexistence (`T=2, 3, 32, 72`) | `R=4, M=8 (T=32)`: both `MrFfn` and `dist_index` active. `R=8, M=9 (T=72)`: `MrFfn` excludes `GroupedPath`, `dist_index` stays active. `R=2, M=1 (T=2)`: `MrFfn` active, `dist_index` stays replicated (`<3`). `R=3, M=1 (T=3)`: `MrFfn` rejects `BadRuns`, `dist_index` active for decode (`>=3`), off for prefill (`<4`) | Verified in `test_cand_c_v4_combined.cpp` |
| Revoke / purge / host-scrub fencing | `engine.cpp::scrub_host_staging` scrubs both `e.dist_idx_buf` and `e.lane_b->dist_idx_buf` alongside `e.dspine2_host_stage`. `prefix.cpp:601-602` fences `e.stream` when `e.dist_idx_buf`, `e.lane_b->dist_idx_buf`, or live `e.mr_ffn_graphs->executable_count()` is present. `engine.cpp::purge_rank` disables `mr_ffn_graphs` on entry, fences if needed, destroys executables via `reset_checked()`, advances `mr_ffn_epoch`, and stays disabled on any error | Verified in `engine.cpp:324-325,522-525,1974,2095-2115` and `prefix.cpp:601-602,654` |
| Preserved Candidate C v3 invariants | `cand-b-v3` (`Dspine2HybridBudget`, live `slot_max_allowed`, `use_cyclic_spec_verify` `g<=18`, `RowDecision local_dec[6]`, `run_drafts_budgeted`), `A16`, `A19` (`eng_hist_rollback`, `suffix_stats.observe`), `LH-A15` (`hm_engine_get_parked_state` in `engine.cpp`, `halomesh_runtime.h`, `runtime.map`), `A23`, `LD-DEC9` `index_513`, `kDecodeMetaOff = 8192u`, `device_error_mirror` | Verified by grep on the assembled tree |
| Env switch regression coverage | `kernels/runtime/tests/test_runtime.cpp::test_switches()` checks both `HALOMESH_MULTIRUN_FFN_GRAPHS` and `HALOMESH_DIST_INDEX` for invalid strings, `"1"`, `"0"`, and default-off | Syntax-checked under GCC and Clang (`T1=0` and `T1=1`) |

Note on `dist_index.hpp::validate_id_list`: matches `LH-DEC16` / `a31::receive` (`dist_index_spec.hpp`) verbatim. For valid dense index scores, `hm_index_iu8_with_maxima` emits finite sums (or raises `HM_NONFINITE`).

## Host Verification Results (CPU 8)

All commands ran pinned with `nice -n 19 ionice -c 3 taskset -c 8`. Non-ASan C++ test executables ran under `ulimit -v 1048576`.

### Patch Roundtrip and Byte Identity

- `git diff --check cand-c-v3..cand-c-v4` and `git diff --check b8..cand-c-v4`: exit 0.
- `cand_c_v4_delta_vs_cand_c_v3.patch` forward and reverse `git apply --check -C3 --whitespace=error` on `b8 + cand-c-v3`: `DELTA_FWD_REV_C3=OK`.
- `cand_c_v4_overlay_vs_b8.patch` forward and reverse `git apply --check -C3 --whitespace=error` on `b8`: `OVERLAY_FWD_REV_C3=OK`.
- `diff -ruN --exclude=.git` between `(b8 + cand-c-v3 + delta)`, `(b8 + overlay)`, and stage: `TREE_EQ_DELTA_OVERLAY=OK`, `TREE_EQ_STAGE=OK`.

### Rust (`control-plane`)

- `cargo fmt --check`: `FMT_OK` (exit 0).
- `cargo clippy --offline --all-targets -- -D warnings`: `CLIPPY_OK` (exit 0, 0 warnings).
- `cargo test --offline --lib`: `test result: ok. 105 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 12.08s`.

### C / C++ Syntax and Mock-HIP Checks

- `gcc -std=c11 -Wall -Wextra -Werror` and `g++ -std=c++20 -Wall -Wextra -Werror` on `kernels/runtime/include/halomesh_runtime.h`: `HEADER_OK`.
- GCC 16.2.1 (`-std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -D__HIP_PLATFORM_AMD__ -fsyntax-only`) across `collectives.cpp`, `engine.cpp`, `forward.cpp`, `prefix.cpp`, `dspine2.cpp`, `spec.cpp`, `math.cpp`, and `test_runtime.cpp`:
  - `HM_TIER1_EAGER_FUSIONS=0`: `SYNTAX_g++_T1=0_OK (8/8)`.
  - `HM_TIER1_EAGER_FUSIONS=1`: `SYNTAX_g++_T1=1_OK (8/8)`.
- Clang 23.1.8 (same flags):
  - `HM_TIER1_EAGER_FUSIONS=0`: `SYNTAX_clang++_T1=0_OK (8/8)`.
  - `HM_TIER1_EAGER_FUSIONS=1`: `SYNTAX_clang++_T1=1_OK (8/8)`.
- Clang 23.1.8 HIP host-only syntax check (`-x hip --cuda-host-only -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -Wno-unknown-attributes -DHM_TARGET_WGPS=20 -fsyntax-only`) on `kernels/hip/index.hip` using system HIP headers: `HIP_CLANG_SYSTEM=PASS`.

### Host Executable Tests (GCC 16.2.1, Clang 23.1.8, Clang ASan/UBSan)

- `test_a22_multirun_ffn_host.cpp`: `PASS a22_multirun_ffn_host: 1120 distinct keys, all guards & lifecycle checks OK` (all 3 builds, `A22_GCC_CLANG_IDENTICAL=OK`, `A22_ASAN_IDENTICAL=OK`).
- `test_a31_dist_index_host.cpp`: `PASS a31_dist_index_host: 2 shapes x 15 batches + boundaries + faults + sig` (all 3 builds, `A31_GCC_CLANG_IDENTICAL=OK`, `A31_ASAN_IDENTICAL=OK`).
- `kernels/tests/test_index_513.cpp`: `SUMMARY combos=30 shortlist_combos=23 baseline_combos=7 rows=770 mode_checks=2310 nonfinite_cases=60 invalid_cases=30` (all 3 builds, `I513_GCC_CLANG_IDENTICAL=OK`, `I513_ASAN_IDENTICAL=OK`).
- `work/cand-c-v4/test_cand_c_v4_combined.cpp`:
  - `SIGS hip=1 cp=0: off=0x1b483a38 dist=0x9fbc25a1 mrffn=0xf55f78c3 both=0xc5a4e716`
  - `PASS cand_c_v4_combined: 4x4 distinct sigs, chunk_step+shortlist+dist_index parity, coexistence OK` (all 3 builds, `COMB_GCC_CLANG_IDENTICAL=OK`, `COMB_ASAN_IDENTICAL=OK`).
  - Mutation checks: `MUT_DROP_DIST_INDEX=CAUGHT`, `MUT_DROP_MR_FFN=CAUGHT`.

## Slowdown, ML Integrity, Litter, and Privacy Scans

- `perf_redflag_scan.py --files work/cand-c-v4/cand_c_v4_delta_vs_cand_c_v3.patch`: 11 hits (8 HIGH, 3 CHECK), all accounted for:
  - Line 538 (`engine.cpp`, `HOST_SYNC`): **Justified** (`purge_rank()` non-strict purge fence when `can_retire && !synced && has_execs`).
  - Line 725 (`forward.cpp`, `HOST_SYNC`): **Justified** (`index_queries_dist()` sync before reading sticky `device_error` and reusing `gather_buf`).
  - Line 757 (`forward.cpp`, `HOST_SYNC`): **Justified** (`index_queries_dist()` sync after D2H copy of owned rows before CPU `pack_frame`).
  - Line 800 (`forward.cpp`, `HOST_SYNC`): **Justified** (`index_queries_dist()` sync only when `c + 1u < n_chunks` before reusing `dist_idx_buf`/`gather_buf`).
  - Line 865 (`forward.cpp`, `CORRECTNESS_SKIPPED`): **False positive** (`bool verify = false;` field in `MrFfnStepState`).
  - Line 1096 (`forward.cpp`, `HOST_SYNC`): **Justified** (cold Step-1 `pending_warm` warmup fence, only when `pending_warm_count > 0`).
  - Line 1211 (`multirun_ffn_graph.hpp`, `CORRECTNESS_SKIPPED`): **False positive** (`bool verify = false;` field in `MrFfnBatch`).
  - Line 1619 (`prefix.cpp`, `HOST_SYNC`): **False positive** (pre-existing context line in `purge_prefixes`).
  - Line 420 (`engine.cpp`, `LOGGING_IN_PATH`): **False positive** (pre-existing context line in `report_cleanup`).
  - Line 778 (`forward.cpp`, `LOGGING_IN_PATH`): **Justified** (error-abort path only inside `index_queries_dist()`).
  - Line 1198 (`multirun_ffn_graph.hpp`, `BENCH_FEW_RUNS`): **False positive** (`uint32_t runs = 0;` field in `MrFfnBatch`).
- `ml_redflag_scan.py --files work/cand-c-v4/cand_c_v4_delta_vs_cand_c_v3.patch`: **No red flags found.**
- `find_litter.py --base cand-c-v3` (inside temporary stage repo): **Total candidates: 0.**
- Privacy / secret / dash / debug scan across added lines of both patches and `test_cand_c_v4_combined.cpp`: `TOTAL_PRIVACY_HITS=0`.

## Not Verified Here / Pending Gates

1. **Cross-build and ISA audit (`gfx1151`):** `hipcc` is prohibited here. Cross-building `kernels/`, `kernels/transport/`, and `kernels/runtime/` with `--offload-arch=gfx1151` (both `HM_TIER1_EAGER_FUSIONS=0` and `=1`), running full `ctest` (including `test_index_513`, `test_index`, and `test_runtime` with the expanded `test_switches()`), and running `python3 kernels/tests/audit_isa.py gfx1151` remain pending on an authorized build host.
2. **HIP graph capture + replay on silicon:** real `hipStreamBeginCapture` / `hipGraphInstantiate` / `hipGraphLaunch` for all 14 admitted `MrFfn` shapes (`T in [2..64]`), `TxMismatch`, capture failure, purge/revoke epoch cycling, and teardown leak checks remain unverified on GPU.
3. **Multi-node RDMA + DualPipe + fault injection:** connect-time readiness mismatch rejection across all 4 `(HALOMESH_DIST_INDEX, HALOMESH_MULTIRUN_FFN_GRAPHS)` combinations, live 3-node `allgather_index_chunk` (both non-pipe and DualPipe paths), and `bad_page` / `nonfinite` / mid-step abort propagation remain unverified on hardware.
4. **4D silicon A/B parity and performance gate:** interleaved A/B measurements across `(0,0)`, `(1,0)`, `(0,1)`, and `(1,1)` covering cold/warm/queued TTFT, solo/aggregate/min-stream decode tok/s and ITL p99, short-to-long cold prefill tok/s, and exact greedy plus `temp > 0` sampled parity remain unmeasured.
5. **`revocation_purge_contract` Rust integration test:** not executed offline (requires `HALOMESH_TOKENIZER_PATH`).
6. **Independent Stage 4 review:** independent reviews must review `cand_c_v4_delta_vs_cand_c_v3.patch` and `cand_c_v4_overlay_vs_b8.patch` (zero self-approval) before any cluster push.
