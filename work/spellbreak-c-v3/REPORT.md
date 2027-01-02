# Track 2 `spellbreak-c-v3` Source Overlay Report (LH-DEC36)

Unified Track 2 overlay combining `spellbreak-c-v2`, Track 1 `A22b` (`HALOMESH_MULTIRUN_FFN_GRAPHS=0|1|2` + `HALOMESH_DECODE_TELEMETRY=0|1`), Dispatch #1 `index_tile16_v2c`, and Dispatch #2 `w13_bm64_v2b`.

## Inputs Verified (Read-Only)

- Base repo commit: `fb57e40b4e04c64790212a190717879d1accedd8` (`HaloMesh-dfly2-fast`, archived directly from Git commit object; working tree edits ignored).
- Track 2 `spellbreak-c-v2` source tree: `spellbreak-c-v2-cross/src/` (`sources.sha256` verified `OK` before and after assembly).
- Track 2 `spellbreak-c-v2` overlay (`spellbreak-c-v2-cross/overlay.patch`, note filename on disk is `overlay.patch`): `22656` lines, SHA-256 `a4a78b35492289a919e49fd68ed3552778d429696e38b6a922901a10dca184a9`.
- `A22b` delta (`cand_c_v7b_delta_vs_cand_c_v7.patch`): SHA-256 `2c1c3dd10be49d91478e9289720f73b04a25787e5390da3b65a8af15c49b09bb`.
- `A22b` test (`test_a22b_multishape.cpp`): SHA-256 `d8f4ee3b31abb82a4cb2ca988a60fb0ee82e462be44fe39a679c6df693ffd6eb`.
- Dispatch #1 (`index_tile16_v2_vs_cand_c_v4b.patch`): SHA-256 `0f31eb85550c0c9ae8b3eeb08ddd06aa4cfcc3430639b030af3cfbf292a23c90`.
- Dispatch #2 (`w13_bm64_lds_reuse_vs_cand_c_v4b.patch`): SHA-256 `952e070361f548ee388017127ee2eeb6c532d1543649a9899e11fd6f466248ec`.

## Composition Notes

- `index_tile16_v2_vs_cand_c_v4b.patch` (`kernels/hip/index.hip`) and `w13_bm64_lds_reuse_vs_cand_c_v4b.patch` (`kernels/hip/linear.hip`) applied cleanly to `spellbreak-c-v2-cross/src` with `git apply -C3 --whitespace=error`.
- `multirun_ffn_graph.hpp` in `spellbreak-c-v2-cross/src` was byte-identical to `cand-c-v7`.
- `cand_c_v7b_delta_vs_cand_c_v7.patch` applied cleanly with `-C3 --whitespace=error`. Track 2 has no `dspine2_save_batch::parse_bool_flag` (or any other strict bool parser in `engram_allgather.hpp`), so `multirun_ffn_graph.hpp` adds a 13-line local `parse_strict_bool_flag(const char *, bool &)` helper right below `parse_mr_ffn_mode` (accepting unset -> `false`, `"0"`, `"1"`, rejecting `""`, `"01"`, `"+1"`, `"2"`, etc. without modifying `out`), and `engine.cpp` calls it for `HALOMESH_DECODE_TELEMETRY`. Zero `dspine2` references exist in `v3` (`grep -rn dspine2 kernels/`: 0 hits).
- `Engine::step_counter` already existed unused at `runtime_internal.hpp:1397` in Track 2; `A22b` increments it on each completed step in `run_step` (`engine.cpp:1977`) and `run_worker` (`engine.cpp:2348`) and emits opt-in stderr telemetry every 256 steps and in `workspace_free` before `destroy_all`.
- `e.multirun_ffn_graphs` stays hashed in `fabric_readiness_signature` (widened to `uint32_t`). `e.decode_telemetry` stays outside the signature as read-only stderr output.
- Track 2 `HALOMESH_TIER1_EAGER_FUSIONS` check: `spellbreak-c-v2-cross/build-kernels/CMakeCache.txt:225` and `build-runtime/CMakeCache.txt:231` were built with `HALOMESH_TIER1_EAGER_FUSIONS:BOOL=OFF`. The CMake option is already wired in `kernels/CMakeLists.txt` and `kernels/runtime/CMakeLists.txt`. Even when built with `-DHALOMESH_TIER1_EAGER_FUSIONS=ON`, `engine.cpp` defaults `tier1 = 0` (`HALOMESH_TIER1_FUSIONS=0`) and `linear.hip:21-29` returns `Tier1Gate::Default` when unset or `"0"`, preserving default Spellbreak parity unless `HALOMESH_TIER1_FUSIONS=1` is explicitly passed.

## Track 2 `run_mr_ffn_stage` / `do_ffn` Invariance Check

Checked directly against Track 2 `spellbreak-c-v2` source (`forward.cpp`, `runtime_ops.hip`, `linear.hip`, `runtime_internal.hpp`, `collectives.cpp`):
- `stage_mr_ffn` (`forward.cpp:1896-1906`) enforces `ffn == true`, `base == 0`, `batch.start == 0`, `n == batch.count == mr_ffn->rows`, `source.original == n`, and `source.offset == 0`.
- `e.last_span` is read only inside `do_attention_layer` under `if (e.pipe && !e.owner && e.last_span)`; `check_mr_ffn_batch` rejects `b.pipe` and `ffn` skips attention.
- `k_hc_proj_sinkhorn` (`runtime_ops.hip:233`), `project_hc` + `hm_mhc_sinkhorn_fp32`, `normalize()`, and `do_ffn` (`linear_bf16_to_f32`, `ops::moe_route`, `launch_dedup`) match Track 1's invariance properties (Track 2's `k_hc_proj_sinkhorn` computes `ss[j]` across all `m` instead of only `!m`, still depending only on `cur`, `L.hc_ffn_fn`, scale/base, and `n`).
- Zero dependence on `runs`, `counts_`, `seqslot`, or `verify_` inside `run_mr_ffn_stage` when `RowKeyed` mode is active.

## Strict Exclusions Verified

- Zero `A36 BM=128` changes (`BM128` / `Rows == 128`: 0 hits in delta).
- Zero `w2_bm64_v2b` changes (`w2_bm64`: 0 hits in delta; `phased_weights` is strictly `First && !Shared && Layout == Panel::padded && Rows == 64`).
- Untouched dirs byte-identical to `spellbreak-c-v2-cross/src`: `control-plane/`, `kernels/include/`, `kernels/transport/`, `kernels/runtime/include/`, `kernels/runtime/runtime.map`.
- Compared to `v2`'s 37 overlay files, `v3` touches 38 files (`kernels/hip/linear.hip` added, 0 removed).

## Diffstat (`spellbreak_c_v3_delta_vs_v2.patch`)

```text
 kernels/hip/index.hip                      |  228 +++++++++++++++++++++++++++-
 kernels/hip/linear.hip                     |  201 +++++++++++++++----------
 kernels/runtime/src/engine.cpp             |   34 ++++
 kernels/runtime/src/forward.cpp            |   13 +-
 kernels/runtime/src/multirun_ffn_graph.hpp |  169 +++++++++++++++++++--
 kernels/runtime/src/runtime_internal.hpp   |    4
 kernels/runtime/tests/test_runtime.cpp     |   36 ++++
 7 files changed, 568 insertions(+), 117 deletions(-)
```

Full overlay (`spellbreak_c_v3_overlay_vs_fb57e40b.patch`): `38 files changed, 18547 insertions(+), 1299 deletions(-)`.

## Patch Algebra Proof

- `git apply --check -C3 --whitespace=error` forward (on `v2/src` copy) and reverse (on `v3` stage) of `spellbreak_c_v3_delta_vs_v2.patch`: PASS.
- `git apply --check -C3` forward and reverse of `spellbreak_c_v3_overlay_vs_fb57e40b.patch` on clean `fb57e40b`: PASS.
- `diff -rq --exclude=.git`:
  - `fb57e40b + v2 overlay.patch` == `spellbreak-c-v2-cross/src`: EXACT MATCH.
  - `fb57e40b + v2 overlay.patch + v3 delta` == `fb57e40b + v3 overlay`: EXACT MATCH.
  - `v3 stage` == `fb57e40b + v3 overlay`: EXACT MATCH.
  - `v3 stage - v3 delta` == `spellbreak-c-v2-cross/src`: EXACT MATCH.

## Host Unit Tests (All Pinned to CPU 7 via `taskset -c 7`)

Clang sanitizer flags: `-std=c++20 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer` with `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1` and `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`.

| Test Suite | GCC `-O2 -Wall -Wextra -Werror` | Clang `-O2` ASan+UBSan+LSan | Notes |
|---|---:|---:|---|
| `test_a22b_multishape.cpp` vs `v3` headers | `9577 checks, 0 failures` | `9577 checks, 0 failures` | `/tmp` copy drops `dspine2_save_batch.hpp` and calls `parse_strict_bool_flag`; built with `-fno-fast-math -ffp-contract=off` |
| `test_engram_allgather_host.cpp` vs `v3` headers | `624791 checks passed` | `624791 checks passed` | Track 2 `v3` `engram_allgather.hpp`; built with `-fno-fast-math -ffp-contract=off` |
| `test_w13_bm64_v2.cpp` `-DW13_SPEC_USE_UPSTREAM` vs `v3` | `190463 checks, 0 failures` | `190463 checks, 0 failures` | Verified against `v3` `kernels/include/` and `kernels/hip/` (no `-ffp-contract=off`, matching upstream spec contract) |
| `test_index_tile16_v2.cpp` | `checks=261 failures=0 PASS` | `checks=261 failures=0 PASS` | Run from `/tmp` copy of `index_tile16_v2c/` |

Red -> Green and mutation checks:
- `test_a22b_multishape.cpp` against `spellbreak-c-v2-cross/src/kernels/runtime/src`: failed to compile as expected (`error: 'parse_mr_ffn_mode' was not declared in this scope`).
- Mutation dropping `value[1] == '\0'` in `parse_strict_bool_flag`: caught (`9577 checks, 3 failures`, rejecting `"01"`, `"1 "`, etc.).

## Red-Flag, Litter, and PII Scans

Run against the exact `v2 -> v3` delta (`--base HEAD` in a temporary Git repo containing `v2` as `HEAD` and `v3` staged):
- `perf_redflag_scan.py --base HEAD`: 0 HIGH, 10 CHECK:
  - `kernels/hip/index.hip:232` `FP64_IN_KERNEL`: **False positive** (matches the word `double-buffered` inside a comment; no FP64 in kernel).
  - `kernels/hip/linear.hip:1601,1647,1665,1671,1673,1675,1677,1706` `REMOVED_FAST_PATH` (8 hits): **Justified** (verbatim Dispatch #2 `w13_bm64_v2b` refactor moving identical WMMA/load instructions into `grouped_columns2`, `stage_activations`, and `phased_weights` to reuse one LDS panel across W1 then W3; silicon-proven `1.013x-1.080x` win).
  - `kernels/runtime/src/engine.cpp:366` `LOGGING_IN_PATH`: **Justified** (opt-in `HALOMESH_DECODE_TELEMETRY=1`, default off, stderr once every 256 completed steps or teardown, never in a GPU kernel or graph capture).
- `ml_redflag_scan.py --base HEAD`: 0 HIGH, 1 CHECK:
  - `kernels/runtime/tests/test_runtime.cpp` `EVAL_CODE_TOUCHED`: **Justified** (`A22b` updates `test_switches()` for the widened `0..2` range of `HALOMESH_MULTIRUN_FFN_GRAPHS` and adds strict parser checks for both new flags).
- `find_litter.py --base HEAD`: 0 candidates.
- PII / local-path grep on `spellbreak_c_v3_delta_vs_v2.patch` and added lines of `spellbreak_c_v3_overlay_vs_fb57e40b.patch`: 0 hits.

## Deliverable Checksums

| File | Lines | SHA-256 |
|---|---:|---|
| `spellbreak_c_v3_delta_vs_v2.patch` | 1001 | `830432a293adb7a47942fa8c393641eee1d1f08f5f7b015f177d2a139fac67dc` |
| `spellbreak_c_v3_overlay_vs_fb57e40b.patch` | 23338 | `103171bdcd09851ad6686be9bf90d8cc5363a3d6f5e793b7f75d3147a0fc912f` |
| `REPORT.md` | this file | (computed externally) |

## Not Verified Here (Containment Boundary)

- `hipcc` cross-compilation (including `-DHALOMESH_TIER1_EAGER_FUSIONS=ON` build qualification), `cargo`, `ssh`/`scp`, GPU execution, and `hw-runs/` were not run per containment rules.
- Live cluster A/B (`HALOMESH_MULTIRUN_FFN_GRAPHS=1` vs `2` with `HALOMESH_DECODE_TELEMETRY=1`), greedy/sampled parity, and mandatory pre-deploy review remain the next gates.
