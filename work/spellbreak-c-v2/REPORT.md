# Spellbreak `spellbreak-c-v2` (LH-DEC27) Report

Ports the approved `cand-c-v6` Engram embed allgather (`12.5x` RDMA wire cut, `251.69 GB -> 20.13 GB` cluster TX at `min_rows=1`, `20.16 GB` at default `min_rows=64` over `409,647` cold tokens) onto `spellbreak-c-v1`, deletes the silicon-rejected `A36` `BM=128` grouped MoE path (`+99.7 s` regression on `gfx1151`), and removes the duplicate `#include "multirun_ffn_graph.hpp"` in `kernels/runtime/src/runtime_internal.hpp`.

Only `kernels/` changed. `control-plane/`, `kernels/include/`, and `kernels/transport/` are byte-identical to `spellbreak-c-v1`, so the existing `halomesh-control-plane-spellbreak-c-v1-clean` binary can be reused without a Rust rebuild.

All assembly, tests, syntax checks, and scans ran on CPU 6 (`taskset -c 6`). Zero tracked repository files, global configs, `hipcc`, `ssh`, `scp`, `hw-runs/`, or GPU nodes were touched.

## Deliverables and SHA-256 Digests

| Artifact | Lines | Bytes | SHA-256 |
| --- | ---: | ---: | --- |
| `spellbreak_c_v2_delta_vs_c_v1.patch` | 1,271 | 61,520 | `d288928d89225d7d9d68e178acc7e9bcd2df941d3c4691816365257c3cbdf942` |
| `spellbreak_c_v2_overlay_vs_fb57e40b.patch` | 22,656 | 937,733 | `a4a78b35492289a919e49fd68ed3552778d429696e38b6a922901a10dca184a9` |

## Verified Input SHA-256 Digests

Base commit: `fb57e40b4e04c64790212a190717879d1accedd8` (archived cleanly via `git archive`; dirty working tree edits in the source repo were excluded).

| Input | SHA-256 |
| --- | --- |
| `spellbreak_c_v1_overlay_vs_fb57e40b.patch` | `2f7ccf4d32db6bdcd77ec1469e969a55a1fc0f0cb7951b43707a81ac20d16655` |
| `engram_allgather_delta_vs_cand_c_v4b.patch` | `abe1d349f055d3ee38789172c92d9df986a8b3ad712ba281f54e55ad987c0383` |
| `a36_grouped_bm128_v2_vs_b8.patch` | `bfebcb81db5c5329bf29c0231602c19825ec5bd4fb83d8f1a958719c3d416a49` |
| `test_engram_allgather_host.cpp` | `ce8349b88d9273d45c5050e9a819a86c6dd338b23c78518a693f5d5c5b939093` |

Note: `lab/engram-allgather/REPORT.md` still records an earlier digest (`11a1a4510a74c614ecf022d35cefd2044ec85d1d913bc0e0b922da72fd511461`); the actual `cand-c-v6` patch on disk matches the brief's `abe1d349f055d3ee38789172c92d9df986a8b3ad712ba281f54e55ad987c0383`.

## LOC Delta (Net -118 Lines)

`spellbreak_c_v2_delta_vs_c_v1.patch`: 10 files changed, 445 insertions(+), 563 deletions(-) (**net -118 LOC**).

| File | Delta | Purpose |
| --- | ---: | --- |
| `kernels/hip/grouped.hpp` | -66 | Reverted `A36` `BM=128` geometry helpers back to exact `fb57e40b` |
| `kernels/hip/linear.hip` | -496 | Reverted `A36` `BM=128` kernels and `HALOMESH_GROUPED_BM128` knob back to exact `fb57e40b` |
| `kernels/runtime/src/runtime_internal.hpp` | +15 / -1 | Removed duplicate `#include "multirun_ffn_graph.hpp"`; added Engram AG constants, `static_assert`s, `Engine` fields, and declarations |
| `kernels/runtime/src/engram_allgather.hpp` | +157 | New header, byte-identical to `cand-c-v6` (`rank_add_f32`, `f32_to_bf16_rne_rdma`, `3 MiB` chunk planner, `EmbedGatherPlan`) |
| `kernels/runtime/src/collectives.cpp` | +51 | Added `static_assert`s, `gather_engram_wkv_chunk`, and `allgather_engram_embed` |
| `kernels/runtime/src/engine.cpp` | +94 | Added `exchange_wkv_tensor`, `setup_engram_wkv_peers`, `hipFree` cleanup in `workspace_free`, `init_lanes` propagation, env parsing, `fabric_preflight_mode` bit 3, `fabric_readiness_signature` entries, startup hook |
| `kernels/runtime/src/forward.cpp` | +65 | Added `apply_engram` opt-in AG path, `slot >= 2u` fail-closed guard, `!ag_ready` fail-closed guard, mixed-chunk `drain_reduction` handoff |
| `kernels/runtime/src/runtime_ops.hip` | +57 | Added `k_engram_accum_f32*`, `k_engram_sum_to_bf16*`, and dispatch wrappers |
| `kernels/runtime/src/prefix.cpp` | +4 | Added `eng_embed_all` and `eng_partial_f32` to non-arena `scrub_lane_scratch` (arena mode already covers both inside `[gate_ids, gate_bias_buf)`) |
| `kernels/runtime/src/workspace.cpp` | +2 | Allocated per-lane `eng_embed_all` (`3.0 MiB`) and `eng_partial_f32` (`25.0 MiB`) only when `engram_allgather_embed` is enabled |

`spellbreak_c_v2_overlay_vs_fb57e40b.patch`: 37 files changed, 18,007 insertions(+), 1,210 deletions(-) (compared to `spellbreak-c-v1`: 37 files, 18,125 insertions(+), 1,210 deletions(-), exact net -118 lines; `grouped.hpp` and `linear.hip` exited while `workspace.cpp` and `engram_allgather.hpp` entered).

## Preserved Invariants

- Port conflicts vs `cand-c-v6` were strictly context-only in `collectives.cpp` (no `allgather_equal_bytes` in `c_v1`) and `engine.cpp` (no `e.w.dspine2` / `dspine2_k` / `dspine2_prob_bits` in `c_v1`). `engram_allgather.hpp` is byte-identical (`ENGRAM_AG_HDR_DIFF_VS_REF=0`).
- `HALOMESH_ENGRAM_ALLGATHER_EMBED=0` default (`engram_allgather_embed = false;`) and `HALOMESH_ENGRAM_ALLGATHER_MIN_ROWS=64` default (`engram_allgather_min_rows = 64u;`).
- `3 MiB` chunked startup replication (`52,428,800 B` weight + `51,200 B` scale x 2 layers) with `kWorldSize * kWkvChunkBytes <= kGatherBytes` (`9 MiB <= 10 MiB`).
- Per-lane DualPipe scratch isolation (`eng_embed_all`, `eng_partial_f32`) plus `kCmdRevoke` scrub coverage in both arena mode and non-arena `scrub_lane_scratch`.
- Fail-closed guards: `if (slot >= 2u) return HM_ENGINE_E_INVALID;` in `forward.cpp`, `if (r >= HM_RDMA_WORLD_SIZE) return HM_ENGINE_E_PROTOCOL;` in `engine.cpp`, `if (root.engram_allgather_embed && !e.cp_capture() && !ag_ready) return HM_ENGINE_E_LOAD;`, `fabric_preflight_mode` bit 3, and `fabric_readiness_signature` hashing both new knobs.
- `spellbreak-c-v1` checks:
  - `diff -rq` vs `spellbreak-c-v1`: `CONTROL_PLANE_DIFF=0`, `KERNELS_INCLUDE_DIFF=0`, `kernels/transport` identical.
  - `grouped.hpp` and `linear.hip`: byte-identical to `fb57e40b`.
  - `BM128_HITS=0` (`HALOMESH_GROUPED_BM128|bm128|BM128` across `kernels/` and full tree).
  - `DSPINE2_HITS=0` (`dspine2|SuffixStats|verify_drafts` in `kernels/`), `SUFFIXSTATS_ALL_HITS=0` across full tree.
  - `DUP_MULTIRUN_INC=1`, `KDFLY_ROWS_6=1`, `SHORTLIST_4096=1`, `SHARDED_SOFTMAX=9`.
  - `index_513`, `A31` `dist_index`, `A22` `multirun_ffn_graph.hpp`, and `HM_TIER1_EAGER_FUSIONS=0/1` compatibility untouched.

## Patch Algebra and Verification Logs (CPU 6, Host Only)

Toolchain: `g++ 16.2.1`, `clang++ 23.1.8`, `python3 3.15.2`, pinned with `taskset -c 6`.

### Patch Algebra

| Check | Result |
| --- | --- |
| `BASE_TREE` (`fb57e40b`) | `ef445c964e536d1dc0f74ee2c003d8d855071e31` |
| `C_V1_TREE` (`spellbreak-c-v1`) | `20634847ff8823099beb4f8c93fdd498d728a65b` |
| `C_V2_TREE` (`spellbreak-c-v2`) | `6a73b5d4c845b9e917203dcb2f0555b633ce4841` |
| `spellbreak_c_v2_delta_vs_c_v1.patch` fwd/rev `-C3 --whitespace=error` | `DELTA_FWD_REV_C3=OK` |
| `spellbreak_c_v2_overlay_vs_fb57e40b.patch` fwd/rev `-C3 --whitespace=error` | `OVERLAY_FWD_REV_C3=OK` |
| `(fb57e40b + c_v1_overlay + delta)` vs `(fb57e40b + c_v2_overlay)` | `ALGEBRA_A_EQ_B=EXACT` |
| `(fb57e40b + c_v1_overlay + delta)` vs staged `c_v2` | `ALGEBRA_A_EQ_C_V2=EXACT` |
| Reverse overlay vs `fb57e40b` | `OVERLAY_REV_EQ_BASE=EXACT` |
| Reverse delta vs `spellbreak-c-v1` | `DELTA_REV_EQ_C_V1=EXACT` |

### Host Tests

All compiled with `-std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off` (and `-fsanitize=undefined -fno-sanitize-recover=all` with `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1` for UBSan):

- `test_engram_allgather_host.cpp` (standalone, staged `engram_allgather.hpp`):
  - `g++`: `PASS: 624791 checks passed (test_engram_allgather_host)`
  - `clang++ -fsanitize=undefined`: `PASS: 624791 checks passed (test_engram_allgather_host)`
- `test_engram_allgather_host.cpp` (`-DHM_TEST_REAL_REDUCE3` linked with real `kernels/transport/src/reduce3.hpp`, `rdma_fabric.cpp`, `engram_io.cpp`, `-libverbs -lcrypto -pthread`):
  - `g++`: `INFO: verified 210648 triples against real reduce3.hpp (AVX-512=1)` -> `PASS: 1046087 checks passed (test_engram_allgather_host)`
  - `clang++ -fsanitize=undefined`: `INFO: verified 210648 triples against real reduce3.hpp (AVX-512=1)` -> `PASS: 1046087 checks passed (test_engram_allgather_host)`
- `kernels/tests/test_index_513.cpp`:
  - `g++`: `SUMMARY combos=30 shortlist_combos=23 baseline_combos=7 rows=770 mode_checks=2310 nonfinite_cases=60 invalid_cases=30`
  - `clang++ -fsanitize=undefined`: `SUMMARY combos=30 shortlist_combos=23 baseline_combos=7 rows=770 mode_checks=2310 nonfinite_cases=60 invalid_cases=30`

### C++20 Syntax Checks (20/20 OK)

Checked `collectives.cpp`, `engine.cpp`, `forward.cpp`, `prefix.cpp`, and `workspace.cpp` with `-fsyntax-only -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -D__HIP_PLATFORM_AMD__` across both `g++` and `clang++` and both `HM_TIER1_EAGER_FUSIONS=0` and `HM_TIER1_EAGER_FUSIONS=1`: `SYNTAX_CHECKS_OK=20/20`.

## Scans and Cleanup

- Privacy/PII/path/secret/em-dash scan across all added lines in both patches: `TOTAL_SCAN_HITS=0`.
- `find_litter.py --base HEAD` (`c_v2` vs `c_v1`): `Total candidates: 0`.
- `perf_redflag_scan.py --base HEAD` (`c_v2` vs `c_v1`): `22 hit(s): 15 HIGH, 7 CHECK, in 3 file(s)`:
  - 13 `REMOVED_FAST_PATH` (`grouped.hpp:148`, `linear.hip:1828,1852,1853,1865,1916,1993,2047,2056,2057,2237,2268,2269`): Justified, intentional deletion of silicon-rejected `A36` `BM=128` (`+99.7 s` regression on `gfx1151`), restoring `fb57e40b`.
  - 2 `HOST_SYNC` (`engine.cpp:966,978`): Justified, one-time startup `exchange_wkv_tensor` inside `engine_connect_fabric` when `HALOMESH_ENGRAM_ALLGATHER_EMBED=1`.
  - 6 `ALLOC_IN_PATH` (`engine.cpp:585,589,1003-1006`): Justified, one-time startup `hipMalloc` and teardown `hipFree` for static peer `wkv` weights/scales.
  - 1 `LOGGING_IN_PATH` (`engine.cpp:1308`): Justified, one-time startup error `fprintf` inside `engine_connect_fabric` matching `setup_engram` above it.
- Cleanup: `/tmp/sb-c-v2-src` deleted after verification; read-only base repo untouched at `fb57e40b4e04c64790212a190717879d1accedd8`; worktree contains only untracked `work/spellbreak-c-v2/`.

## Not Verified Here / Pending Gates

1. **Cross-build & ISA audit (`gfx1151`):** `hipcc` is prohibited here. Cross-build `libhalomesh_kernels.so` and `libhalomesh_runtime.so` (with `HM_TIER1_EAGER_FUSIONS=0` and `=1`), run `ctest`, and run `audit_isa.py gfx1151` on an authorized build host. Reuse `halomesh-control-plane-spellbreak-c-v1-clean` (zero Rust changes).
2. **Independent review:** Required before any cross-build deploy or cluster push.
3. **Live 3-node Spellbreak 4D A/B qualification:** Default-OFF parity (`EMBED=0`) vs `spellbreak-c-v1` and opt-in `EMBED=1` sweep (`min_rows=64` default and tuning) covering cold/warm/queued TTFT, solo/concurrent decode tok/s + ITL p99, cold prefill tok/s, and exact greedy/sampled parity.
