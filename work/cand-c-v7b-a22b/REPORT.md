# Track 1 `cand-c-v7b` (`A22b`) Report: Row-Keyed Multi-Shape `MrFfnTable` + Opt-In Decode Telemetry

## Summary

`cand-c-v7b` stacks cleanly on Track 1 `cand-c-v7` (base commit `db0143abed1c91c5c69f984f0cd69f7df934949d` plus `cand_c_v7_overlay_vs_b8.patch`). It fixes the `MrFfnTable` single-cell conflict bug behind a new mode `HALOMESH_MULTIRUN_FFN_GRAPHS=2`, while keeping mode `0` (off) and mode `1` (legacy v7 behavior) unchanged so the exact same binary can run a clean A/B (`=1` vs `=2`). It also adds opt-in zero-hot-path-cost telemetry behind `HALOMESH_DECODE_TELEMETRY=0|1` (default `0`).

Root cause confirmed in `cand-c-v7`:
- `kernels/runtime/src/multirun_ffn_graph.hpp:338` allocates a single cell per `(fabric_slot, layer)` (`cells_.resize(std::size_t(epoch.fabric_slots) * kMrFfnLayers)`) and never evicts on `MissConflict`.
- `MrFfnKey` (`multirun_ffn_graph.hpp:208-219`) hashes `verify_` and the full 8-element `counts_` tuple, and `check_mr_ffn_batch` (`multirun_ffn_graph.hpp:164`) rejects `runs` in `{3, 5, 6, 7}`.
- Once the first multi-run shape (for example `S=2` `[5, 5]`) occupies `(slot, layer)`, every subsequent step with a different `counts_`, `verify_`, or row count (including `[6, 4]`, `[5, 4]`, `S=4`, `S=8`, and adaptive-`K` DSpine2 steps) hits `MissConflict` and falls back to eager launches across all 40 layers.

## Files Touched in Delta (`cand-c-v7` -> `cand-c-v7b`)

Strictly under `kernels/runtime/` (5 files, `+215 / -28` lines). Zero edits to `control-plane/`, `kernels/hip/`, `kernels/include/`, `kernels/transport/`, or the public C ABI.

- `kernels/runtime/src/multirun_ffn_graph.hpp` (`+139 / -17`): adds `kMrFfnMaxRowShapes = 24u`, `MrFfnMode` (`Off = 0`, `Legacy = 1`, `RowKeyed = 2`), strict `parse_mr_ffn_mode`, `make_mr_ffn_key_from_rows`, mode-aware `check_mr_ffn_batch` (`runs` in `[2, 8]` for mode `2`, `{2, 4, 8}` for mode `1`), `row_keyed_`/`rows_` key isolation, `shape_index_` (`int8_t[65]`) bounded multi-shape lookup inside `MrFfnTable`, `distinct_shapes()`, and epoch reset of `shape_index_`/`shape_count_` on `destroy_all` and `invalidate_after_fence`.
- `kernels/runtime/src/runtime_internal.hpp` (`+3 / -1`): widens `Engine::multirun_ffn_graphs` from `bool` to `uint32_t`, adds `bool decode_telemetry = false;`, and adds `static_assert(kMrFfnMaxRowShapes <= 32u);`.
- `kernels/runtime/src/engine.cpp` (`+32 / -2`): parses `HALOMESH_MULTIRUN_FFN_GRAPHS` (`0..2`) with `parse_mr_ffn_mode` and `HALOMESH_DECODE_TELEMETRY` (`0..1`) with `dspine2_save_batch::parse_bool_flag`; constructs `MrFfnTable<DecodeGraph>` with `MrFfnMode::RowKeyed` for `2` and `MrFfnMode::Legacy` for `1`; adds `emit_mr_ffn_telemetry` called only when `e.decode_telemetry` is true on `workspace_free` (before `destroy_all`) and every 256 completed steps in `run_step` and `run_worker` (outside any GPU graph capture). `e.multirun_ffn_graphs` remains hashed in `fabric_readiness_signature` so all ranks agree on mode `0`, `1`, or `2`. `e.decode_telemetry` stays out of the signature because it is read-only stderr output that does not affect collectives or execution.
- `kernels/runtime/src/forward.cpp` (`+9 / -4`): passes `e.mr_ffn_graphs->mode()` to `check_mr_ffn_batch`, sets `b.multirun_ffn_graphs = e.multirun_ffn_graphs != 0u && ...`, and calls `make_mr_ffn_key_from_rows` in `RowKeyed` mode vs `make_mr_ffn_key_from_counts` in `Legacy` mode.
- `kernels/runtime/tests/test_runtime.cpp` (`+32 / -4`): updates `test_switches()` because `HALOMESH_MULTIRUN_FFN_GRAPHS` now accepts `0..2`, and adds strict parser checks for both `HALOMESH_MULTIRUN_FFN_GRAPHS` and `HALOMESH_DECODE_TELEMETRY`.

## Source-Verified Invariance Proof for `run_mr_ffn_stage` and `do_ffn`

Every line executed inside the `launch(&reduction)` closure passed to `run_mr_ffn_stage` (`forward.cpp:1678-1747`, `forward.cpp:1817-1874`) was read in `cand-c-v7` source and checked for hidden dependence on `runs`, `counts_`, `seqslot`, `verify_`, `e.last_span`, `source.original`, `source.offset`, or `batch.start`.

Preconditions guaranteed before `run_mr_ffn_stage` executes:
- `stage_mr_ffn` (`forward.cpp:1862-1868`) requires `ffn == true`, `base == 0`, `batch.start == 0`, `n == batch.count`, `n == mr_ffn->rows`, `source.original == n`, `source.offset == 0`.
- `check_mr_ffn_batch` requires `!b.cp`, `!b.pipe`, `!b.yoco`, `!b.dual`, `!b.ordered`, `b.valid_plan`, `!b.image`, `!b.any_nonzero_row_kind`, `!b.spec_replay`, `b.replicated`, `!(b.tier1_requested && !b.tier1_compiled)`, `b.grouped_min == 65`, `b.runs == b.slots`, `b.base == 0`, `b.offset == 0`, `b.live == b.rows`, `b.original == b.rows`, `2 <= b.rows < 65`, per-run `r.kind == 0`, `!r.deferred`, `r.pos_matches_processed`, `!r.has_capture`, no prefix attached, unique active `seqslot`/`seq_id`, and `sum(r.count) == b.rows`.
- Because `b.ordered` is false and every slot has `kind == 0` (decode), `prompt_slice` (`runtime_internal.hpp:1873-1882`) returns `{}` and `prompt_shape` (`runtime_internal.hpp:1892-1901`) returns `{n, 0}`.

Step-by-step call trace inside `launch(&reduction)` (`ffn == true`):
1. `e.last_span`: written at `forward.cpp:1787`, read only at `forward.cpp:1409` inside the `if (e.pipe && !e.owner && e.last_span)` attention path. Never read in FFN (`pipe` is rejected).
2. `hc_proj_sinkhorn` (`forward.cpp:1828-1834`, `runtime_ops.hip:232`, `runtime_ops.hip:4963-4990`): depends on `cur` (`buffer_b_`), `L.hc_ffn_fn` (`layer_`, replicated 24 rows), `L.hc_ffn_scale`, `L.hc_ffn_base`, `e.hc_mix`, `mix = e.hc_ffn24`, `e.hc_partial`, `e.hc_counters`, `e.device_error`, and template parameter `R = n` (`1..16`). Zero dependence on `runs`, `counts_`, `seqslot`, or `verify_`.
3. `project_hc` + `hm_mhc_sinkhorn_fp32` (`forward.cpp:108-114`, `forward.cpp:1836-1843`, `runtime_ops.hip:4928-4962`, `kernels/hip/ops.hip:261-268`): depends on `cur`, `L.hc_ffn_fn`, `n`, `original` (always `n`), `e.hc_mix`, `L.hc_ffn_scale`, `L.hc_ffn_base`, `mix = e.hc_ffn24`, and fixed scratch. Zero dependence on `runs`, `counts_`, `seqslot`, or `verify_`.
4. `normalize()` / `hc_pre_rmsnorm` (`forward.cpp:1804-1809`, `runtime_ops.hip:594`, `runtime_ops.hip:5094-5098`): skipped when `batch.normalized` (`normalized_` is in `MrFfnKey`); otherwise launches `k_hc_pre_rmsnorm<<<n, 256>>>` on `(cur, e.hc_attn24, 24, L.ffn_norm, n, e.x_norm)`. Zero dependence on `runs`, `counts_`, `seqslot`, or `verify_`.
5. `do_ffn` (`forward.cpp:1435-1565`):
   - Router GEMM `linear_bf16_to_f32` (`forward.cpp:74-90`, `kernels/hip/dense.hip:680-780`): `L.gate_w.replicated` is required and `DType::F8` is rejected; `slice.original == n`, so `launch == n` (no padding branch). Depends only on `(e.stream, e.device_error, x_norm, L.gate_w, n, e.gate_logits)`.
   - `partial = reduction.dest(e.moe_f32)` (`runtime_internal.hpp:1777-1786`, `collectives.cpp:420-429`): returns `mapped ? slot.tx : e.moe_f32`; both `mapped_` and exact `tx_` pointer are in `MrFfnKey` (mismatch triggers `TxMismatch -> HM_ENGINE_E_PROTOCOL`).
   - `slice.original >= e.grouped_min` is always false (`n < 65` and `grouped_min == 65`).
   - `fused_dedup = (e.tier1_fusions || !L.experts_u2_dev) && !e.plan.n_image_rows && rows >= 2 && slice.original <= 16`: depends only on `(tier1_, u2_, rows_)` since `n_image_rows == 0` and `source.original == rows`. `fused_m1` is always false (`rows >= 2`).
   - Unfused `ops::moe_route` (`runtime_ops.hip:1497-1551`, `runtime_ops.hip:5375-5380`): takes `e.row_kind_dev + base` (`base == 0`), where every entry `0..n-1` is `0` because `b.image == false`, `b.any_nonzero_row_kind == false`, and every `r.kind == 0`. Grid dim is `(n + 3) / 4`.
   - `launch_dedup` (`kernels/hip/linear.hip:2370-2465`): checks `tier1_fusions_gate()` (static process-lifetime env parse) and `p.m == n` (`rows_`), plus `L.experts_dev`, `L.experts_u2_dev` (`layer_`, `u2_`), fixed scratch pointers, and `partial` (`slot.tx` or `e.moe_f32`).
   - `reserved != nullptr`, so `do_ffn` returns right before `reduction.finish(...)` (`forward.cpp:1560`).

Conclusion: inside `run_mr_ffn_stage`, every kernel launch, grid dim, buffer pointer, and offset is 100% invariant to `runs`, `counts_`, `seqslot`, and `verify_`, and determined strictly by `(epoch, layer, slot, tx, normalized, buffer_b, tier1, u2, mapped, rows)`.

## Read-Only Audit: `dspine2_save_predecessor` When `draft_cap == 0`

On plain `M=8` with `HALOMESH_SPEC_MAX_ACTIVE=3` and `active = 8` (no `suffix_hit`):
- `SeqState::draft_cap` (`runtime_internal.hpp:653-674`) returns `0u`, so `plan.spec_verify = 0` (`engine.cpp:1594-1604`).
- `dspine2_pre_save` (`forward.cpp:2888`) is `false`.
- `forward.cpp:3288-3306` does **not** skip `dspine2_save_predecessor` when `draft_cap == 0`. Instead:
  - With `HALOMESH_DSPINE2_BATCH_SAVE=1`, it collects all 8 decode runs into `saves[8]` and calls `dspine2_save_predecessor_batch` once (1 chunk of 8 rows).
  - With `HALOMESH_DSPINE2_BATCH_SAVE=0`, it calls `dspine2_save_predecessor` 8 times sequentially.
- `cand-c-v7b` leaves `HALOMESH_DSPINE2_BATCH_SAVE` behavior completely untouched.

## Memory Bound for `kMrFfnMaxRowShapes = 24`

Existing decode graph allocations (`engine.cpp:1197-1198`):
- `e.graphs`: `16 * 2 * 40 * rc.slots = 1,280 * rc.slots` (`10,240` slots at default `HM_RDMA_RING_DEPTH = 8`).
- `e.long_attn_graphs`: `16 * 40 * rc.slots = 640 * rc.slots` (`5,120` slots at `rc.slots = 8`).
- Combined existing table slots at `rc.slots = 8`: `15,360`.

New `MrFfnTable` (`kMrFfnMaxRowShapes = 24u`, `sizeof(MrFfnKey) = 80`, `sizeof(DecodeGraph) = 16`, approx `104 B/cell`):

| Mode | Formula | `rc.slots = 4` | `rc.slots = 8` (default) | `rc.slots = 64` (max) |
|---|---|---|---|---|
| `1` (`Legacy`) | `slots * 40` | `160` cells | `320` cells | `2,560` cells |
| `2` (`RowKeyed`, 24 shapes) | `slots * 40 * 24` | `3,840` cells | `7,680` cells (~`0.76 MiB` host) | `61,440` cells (~`6.09 MiB` host) |

`hipGraphExec_t` handles are created lazily only for warmed `(slot, layer, rows)` triples, and hard-capped at `24` distinct `rows` values per epoch (half of the existing `e.graphs + e.long_attn_graphs` slot count at default `rc.slots = 8`). A 25th distinct `rows` value returns deterministic `MissConflict` with zero mid-step eviction or destruction.

## Verification Results (Host CPU 13 Only)

### Red -> Green Reproduction

Against unmodified `cand-c-v7` `multirun_ffn_graph.hpp` (GCC `-std=c++20 -O2 -Wall -Wextra -Werror`):
- `[5, 5]` warmed and captured -> `[6, 4]` (same `rows=10`) returned `MissConflict` (4), `S=4 [1, 1, 1, 1]` returned `MissConflict` (4), `conflicts=2`, and `runs=3` `[5, 4, 1]` returned `BadRuns` (13).
- `test_a22b_multishape.cpp` failed to compile against unmodified `cand-c-v7` for the exact missing API (`parse_mr_ffn_mode`, `kMrFfnMaxRowShapes`, `MrFfnMode`, `MrFfnTable::mode`).

### Test, Sanitizer, Regression & Mutation Matrix

All commands pinned with `taskset -c 13`:
- GCC `-std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off` (`test_a22b_multishape.cpp`): `9577 checks, 0 failures`.
- Clang `-std=c++20 -O1 -g -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=address,undefined` (`ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`): `9577 checks, 0 failures`.
- Clang `-std=c++20 -O2 -g -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=address,undefined` (`ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`): `9577 checks, 0 failures`.
- `cand-c-v7` regression (`test_dspine2_save_batch.cpp` compiled against updated include dir, GCC `-O2 -Wall -Wextra -Werror`): `1791 checks, 0 failures`.
- Mutation checks (each confirmed failing loudly):
  1. `runs_ok_restrict` (revert mode 2 to `{2, 4, 8}`): caught (`2582` failures).
  2. `drop_tx_check_in_key`: caught (`7` failures).
  3. `drop_shape_cap_check` (in `lookup`): caught (`3` failures).
  4. `drop_shape_cap_in_warm` (in `warm_after_fence`): caught (`3` failures).
  5. `drop_shape_reset_in_destroy`: caught (`86` failures).
  6. `drop_cross_mode_both_guards`: caught (`3` failures).

### Patch Algebra & Integrity Checks

- `git apply --check -C3 --whitespace=error` forward and reverse of `cand_c_v7b_delta_vs_cand_c_v7.patch` on a copy of `cand-c-v7-cross/src`: PASS.
- `diff -rq --exclude=.git --exclude=build` between `v7_copy` (with delta applied) and `db0143ab + cand_c_v7_overlay_vs_b8.patch + cand_c_v7b_delta_vs_cand_c_v7.patch`: empty (byte-identical).
- `diff -rq --exclude=.git` between `db0143ab + cand_c_v7_overlay_vs_b8.patch + cand_c_v7b_delta_vs_cand_c_v7.patch` and `db0143ab + cand_c_v7b_overlay_vs_b8.patch`: empty (byte-identical).
- `git apply --check -C3` forward and reverse of `cand_c_v7b_overlay_vs_b8.patch` on `db0143ab`: PASS.
- Reversing `cand_c_v7b_delta_vs_cand_c_v7.patch` from `v7b` matches `cand-c-v7-cross/src` (excluding untracked `kernels/build`): empty.
- Untouched dirs (`control-plane/`, `kernels/hip/`, `kernels/include/`, `kernels/transport/`): identical to `cand-c-v7-cross/src`.
- Read-only `cand-c-v7-cross/sources.sha256`: `sha256sum -c --quiet` PASS.

### Static Red-Flag & Hygiene Scans

- `perf_redflag_scan.py --base HEAD`: 0 HIGH, 1 CHECK (`LOGGING_IN_PATH` at `kernels/runtime/src/engine.cpp:368` `std::fprintf`). **Justified**: gated off by default behind opt-in `HALOMESH_DECODE_TELEMETRY=1`, never inside any GPU kernel or graph capture, and emits at most once per 256 completed steps or once on `hm_engine_destroy`.
- `ml_redflag_scan.py --base HEAD`: 0 HIGH, 1 CHECK (`EVAL_CODE_TOUCHED` on `kernels/runtime/tests/test_runtime.cpp`). **Justified**: updated `test_switches()` for the widened `0..2` range of `HALOMESH_MULTIRUN_FFN_GRAPHS` and added strict parser tests for `HALOMESH_MULTIRUN_FFN_GRAPHS` and `HALOMESH_DECODE_TELEMETRY`.
- `find_litter.py --base HEAD`: 0 candidates.
- PII/local-path grep on delta patch and `test_a22b_multishape.cpp`: clean (0 hits).

## Not Verified Here (Containment Boundary)

- `hipcc` cross-compilation of `engine.cpp`, `forward.cpp`, and `test_runtime.cpp` was not run because this task forbids `hipcc` and GPU access.
- Live cluster A/B (`HALOMESH_MULTIRUN_FFN_GRAPHS=1` vs `2` with `HALOMESH_DECODE_TELEMETRY=1`), greedy/sampled parity, and mandatory pre-deploy independent review remain to be run in the build/cluster pipeline.

## Deliverable Checksums

| File | Lines | SHA-256 |
|---|---|---|
| `cand_c_v7b_delta_vs_cand_c_v7.patch` | 503 | `2c1c3dd10be49d91478e9289720f73b04a25787e5390da3b65a8af15c49b09bb` |
| `cand_c_v7b_overlay_vs_b8.patch` | 23084 | `db1438d6c749398cc32c3a34e46be6ba90c7e3d62afb8b749d13a8ae1278ec67` |
| `test_a22b_multishape.cpp` | 665 | `d8f4ee3b31abb82a4cb2ca988a60fb0ee82e462be44fe39a679c6df693ffd6eb` |
