# Stage 4 Independent Pre-Deploy Review: Track 1 `cand-c-v7b` (`LH-DEC33`)

- **Task ID:** `LN-REV-CANDC7B`
[Local workflow details omitted.]
- **Date:** 2026-12-30
- **Target Artifact Dir:** `/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v7b-cross/`
- **Base / Delta Lineage:** `b8` (`db0143abed1c91c5c69f984f0cd69f7df934949d`) + `cand-c-v7` overlay + `cand_c_v7b_delta_vs_cand_c_v7.patch`
- **Verdict:** **APPROVE** (for drained 3-node Stage 5 A/B: `HALOMESH_MULTIRUN_FFN_GRAPHS=1` vs `2`, paired with approved `cand-c-v3d` Control Plane)

---

## 1. What this change does

`cand-c-v7b` (`LH-DEC33`, A22b) adds a new opt-in mode `HALOMESH_MULTIRUN_FFN_GRAPHS=2` (`MrFfnMode::RowKeyed`) to the multi-run FFN HIP graph table, extends eligible multi-run decode/verify batches from `{2, 4, 8}` runs to all run counts `2..8` in mode 2, and adds opt-in counter telemetry via `HALOMESH_DECODE_TELEMETRY=1`.

In mode 1 (`Legacy`, unchanged from `cand-c-v7`), `MrFfnTable` holds one graph cell per `(fabric_slot, layer)` keyed by the exact per-run count vector `counts_` and `verify_`. In concurrent speculative decode, shifting draft lengths (e.g., `{5, 5}` vs `{6, 4}` vs `{5, 4, 1}`) all share the same total row count (`n = 10`) yet collided on the single cell and fell back to eager launches. Mode 2 keys each FFN graph strictly by canonical total `rows` (`2..64`) across up to `kMrFfnMaxRowShapes = 24u` distinct row shapes per `(fabric_slot, layer)`, without evicting live executables on overflow.

### Changes and why

| File (under `kernels/runtime/`) | Lines | What changed | Why |
|---|---:|---|---|
| `src/multirun_ffn_graph.hpp` | +139 / -17 | Adds `MrFfnMode` (`Off=0`, `Legacy=1`, `RowKeyed=2`), strict `parse_mr_ffn_mode`, `kMrFfnMaxRowShapes = 24u`, `make_mr_ffn_key_from_rows`, row-indexed `shape_index_` table layout in `MrFfnTable`, `distinct_shapes()`, and `runs in 2..8` admission for `RowKeyed` | Eliminates per-run split shape conflicts in multi-run FFN graphs while bounding graph memory and preventing mid-step eviction |
| `src/engine.cpp` | +32 / -2 | Wires `parse_mr_ffn_mode` for `HALOMESH_MULTIRUN_FFN_GRAPHS` (`0..2`) and `parse_bool_flag` for `HALOMESH_DECODE_TELEMETRY` (`0..1`), constructs `MrFfnTable` with `MrFfnMode`, adds `emit_mr_ffn_telemetry` every 256 completed steps and before `destroy_all` in `workspace_free` | Enables mode 2 selection, fail-closed env validation, and low-overhead telemetry outside graph capture |
| `src/forward.cpp` | +9 / -4 | Passes `e.mr_ffn_graphs->mode()` to `check_mr_ffn_batch`, dispatches `make_mr_ffn_key_from_rows` in `RowKeyed` mode vs `make_mr_ffn_key_from_counts` in `Legacy` mode, adapts `multirun_ffn_graphs != 0u` check | Routes mode 2 stages through canonical row keys while preserving mode 0/1 paths verbatim |
| `src/runtime_internal.hpp` | +3 / -1 | Widens `Engine::multirun_ffn_graphs` from `bool` to `uint32_t`, adds `bool decode_telemetry = false`, adds `static_assert(kMrFfnMaxRowShapes <= 32u)` | Stores tri-state mode (`0..2`) so `fabric_readiness_signature` automatically hashes all three modes |
| `tests/test_runtime.cpp` | +32 / -4 | Extends `test_switches()` to test `HALOMESH_MULTIRUN_FFN_GRAPHS` (`0`/`1`/`2` + 9 invalid inputs) and `HALOMESH_DECODE_TELEMETRY` (`0`/`1` + 8 invalid inputs) | Verifies strict allowlist parsing in `ctest` |

**Notable side effects:** Default behavior (both env vars unset or `0`) and mode `1` (`HALOMESH_MULTIRUN_FFN_GRAPHS=1`) are unchanged. Mixing `HALOMESH_MULTIRUN_FFN_GRAPHS` values (`0` vs `1` vs `2`) across cluster ranks now fails closed at fabric startup (`HM_ENGINE_E_PROTOCOL`) via `fabric_readiness_signature`.

---

## 2. Verdict and Findings

**Verdict: APPROVE** for drained 3-node Stage 5 A/B (`HALOMESH_MULTIRUN_FFN_GRAPHS=1` vs `2`, paired with approved `cand-c-v3d` Control Plane).

- **Blocking findings:** None (0).
- **Should fix:** None (0).
- **Informational notes (non-blocking):**
  1. `MrFfnTable::distinct_shapes()` (`kernels/runtime/src/multirun_ffn_graph.hpp:467-478`) is O(1) with zero allocation in `RowKeyed` mode (`return shape_count_;`). In `Legacy` mode it builds a small local `std::vector` over `cells_` (`<= 320` entries for `HM_RDMA_RING_DEPTH = 8`), called strictly off the hot path (only when `HALOMESH_DECODE_TELEMETRY=1`, once per 256 steps and at teardown, outside GPU graph capture, inside C ABI `try/catch`).
  2. When upstreaming `cand-c-v7b` into `main`, fold `test_a22b_multishape.cpp` (plus an explicit unit test asserting distinct `fabric_readiness_signature` values for modes `0`, `1`, and `2`) into `kernels/runtime/tests/test_runtime.cpp` so the full 9,577-check mode-2 suite runs automatically in `ctest`.

---

## 3. Detailed Verification Evidence

### 3.1 Artifact Integrity, Modes, Patch Algebra, Scope, and C ABI

All SHA-256 checksums and file modes were verified at both START and END of the review on CPU 7 (`taskset -c 7`), with zero modifications under `/workspace/HaloMesh-DSpine-study-20261228/`:

| Artifact | Mode | START == END == PINNED SHA-256 | Status |
|---|---:|---|---|
| `runtime/libhalomesh_runtime.so` | `0555` | `a782e902bf0777b7cba8de0905e8abfaf8f072dddd8aa40188b990d734a843fe` | MATCH |
| `kernel/libhalomesh_kernels.so` | `0555` | `eda081b98a1a75d136a3a0656983d693fea617e08c13589f4f006d2058f81606` | MATCH (byte-identical to `cand-c-v4b` and `cand-c-v7`) |
| `cand_c_v7b_delta_vs_cand_c_v7.patch` | `0644` | `2c1c3dd10be49d91478e9289720f73b04a25787e5390da3b65a8af15c49b09bb` | MATCH |
| `cand_c_v7b_overlay_vs_b8.patch` | `0644` | `db1438d6c749398cc32c3a34e46be6ba90c7e3d62afb8b749d13a8ae1278ec67` | MATCH |
| `test_a22b_multishape.cpp` | `0644` | `d8f4ee3b31abb82a4cb2ca988a60fb0ee82e462be44fe39a679c6df693ffd6eb` | MATCH |

- `artifacts.sha256`: `5/5 OK` (START and END).
- `sources.sha256`: `458/458 OK` against `cand-c-v7b-cross/src` with `0` extra or missing files (`diff -u` empty).
- **Patch algebra:** Reconstructed `b8` (`db0143abed1c91c5c69f984f0cd69f7df934949d`) in `/tmp/rev-candc7b-a`:
  - `b8 + cand_c_v7_overlay_vs_b8.patch + cand_c_v7b_delta_vs_cand_c_v7.patch` vs `b8 + cand_c_v7b_overlay_vs_b8.patch`: `diff -rq` empty (`ALGEBRA_EQ_1_OK`).
  - `b8 + cand_c_v7b_overlay_vs_b8.patch` vs `cand-c-v7b-cross/src`: `diff -rq` empty (`ALGEBRA_EQ_2_OK`).
  - Forward and reverse `git apply --check -C3 --whitespace=error` passed with exit `0` on both `cand_c_v7b_delta_vs_cand_c_v7.patch` and `cand_c_v7b_overlay_vs_b8.patch`.
- **Strict scope:** `diff -rq` between `cand-c-v7-cross/src` and `cand-c-v7b-cross/src` (ignoring build artifact dir in `v7`) shows ONLY the 5 files under `kernels/runtime/` changed (`+215 / -28` lines). Zero drift in `control-plane/`, `kernels/hip/`, `kernels/include/`, `kernels/transport/`.
- **C ABI and ELF parity (on `/tmp` copies):**
  - `nm -D --defined-only`: `22` defined dynamic symbols in `v7` vs `22` in `v7b`, `diff -u` empty (`DEFINED_DYNSYM_IDENTICAL_OK`).
  - `nm -D` (all dynamic symbols): `300` in `v7` vs `300` in `v7b`, `diff -u` empty (`ALL_DYNSYM_IDENTICAL_OK`).
  - `readelf -d`: identical 35 dynamic entries (`SONAME`, all `NEEDED` shared libs, `RELACOUNT=1165`, `FLAGS_1=NODELETE`); only section offsets shifted as expected.
  - Build configuration (`runtime/CMakeCache.txt`): `CMAKE_BUILD_TYPE=Release`, `CMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG`, `TARGET_GPU_ARCH=gfx1151`; zero sanitizer symbols (`nm -D` check clean).

---

### 3.2 Critical Correctness and Graph Safety Audit (`A22b`, `HALOMESH_MULTIRUN_FFN_GRAPHS=2`)

#### Line-by-line independence proof for `stage_mr_ffn`

When `stage_mr_ffn` fires (`kernels/runtime/src/forward.cpp:1866-1882`):

1. **Preconditions enforced before admission (`forward.cpp:1619-1676`, `2065-2085`, `multirun_ffn_graph.hpp:177-224`):**
   - `shape < 0 && !long_graph && !e.cp_graph && e.pipe == nullptr && !yoco.active() && !dual && !parts.ordered && parts.cut == rows`.
   - `e.plan.rows.size() == rows`, `e.plan.n_image_rows == 0`, `any_nonzero_row_kind == false` (every row `0..rows-1` has `plan.rows[r].kind == 0u`), `spec_replay == 0`, `replicated_decode == true`, `grouped_min == 65u`, `2 <= rows <= 64`, `runs == slots`, `runs in 2..8` (`RowKeyed`) or `{2, 4, 8}` (`Legacy`), every run has `kind == 0u`, contiguous `row` from `0` summing to `rows`, no deferred slots, no active captures, no attached prefixes, no duplicate `seqslot`/`seq_id`, no context overflow.
   - All 40 layers satisfy `check_mr_ffn_layer`: `hc_ffn_fn.replicated && hc_ffn_fn.rows == 24u && gate_w.replicated && gate_w.dtype != F8 && experts_count == 384u && moe_topk == 6u && experts_dev && gate_bias_all`.
   - Stage guard (`forward.cpp:1866-1872`): `ffn == true`, `base == 0`, `batch.start == 0`, `n == batch.count == mr_ffn->rows`, and fail-closed `if (source.original != n || source.offset != 0) return HM_ENGINE_E_PROTOCOL;`.
   - Because `kind == 0u` for all slots, `prompt_shape(e, 0, n, {n, 0})` (`runtime_internal.hpp:1894-1903`) always returns `{n, 0}` (`source.original == n`, `source.offset == 0`).

2. **OutputReduction (`collectives.cpp:403-468`, `forward.cpp:1873-1882`):**
   - `reduction.begin(e, n * kHidden, /*fp32=*/true)` runs OUTSIDE graph capture. Since `n * kHidden <= 64 * 5120 = 327,680 << kChunkElems (20,971,520)`, `reserve()` always executes and populates `slot.slot`, `slot.tx`, and `mapped = e.rdma_zero_copy`.
   - Inside capture, `reduction.dest(e.moe_f32)` returns `mapped ? slot.tx : e.moe_f32`. Both `mapped` and `slot.tx` (plus `slot.slot`) are key fields in `MrFfnKey`.
   - `reduction.finish(e, e.moe_f32, e.ffn_out_x, direct)` executes OUTSIDE graph capture.

3. **Every kernel call inside `launch(&reduction)` (`forward.cpp:1824-1863`):**
   - `if (!ffn)` block (`forward.cpp:1825-1834`) is skipped (`ffn == true`).
   - `fuse_hc_sink` (`forward.cpp:1836-1838`) depends only on `e.tier1_fusions` (in key), `fn.replicated`/`fn.rows == 24` (constant true), and `n == source.original <= 16` (in key).
   - `ops::hc_proj_sinkhorn` (`runtime_ops.hip:232-315`, `4963-4996`): templated on `R = n in 2..16`; reads only `cur` (`h_bf16` or `h_bf16_b`, keyed by `buffer_b_`), layer weights, and fixed workspace pointers (`hc_mix`, `hc_ffn24`, `hc_partial`, `hc_counters`, `device_error`); self-resets `counters[0..24]` to `0` before exit.
   - `project_hc` (`forward.cpp:108-114`) + `ops::hc_proj` (`runtime_ops.hip:4928-4962`) + `hm_mhc_sinkhorn_fp32` (`kernels/hip/ops.hip:261-268`): `fn.replicated == true` so no collective is called; dispatches `k_hc_proj_split<n>` (`n in 2..8`, self-resetting counters) or `k_hc_proj_rows<2>` + `k_hc_proj_finish` (`n in 9..64`), followed by `sinkhorn<<<(n+7)/8, 128>>>`. Depends solely on `layer`, `buffer_b_`, `n`, and fixed pointers.
   - `normalize()` (`forward.cpp:1809-1814`) -> `ops::hc_pre_rmsnorm` (`runtime_ops.hip:594-631`, `5094-5098`): gated by `batch.normalized` (in key `normalized_`). Launches `k_hc_pre_rmsnorm<<<n, 256>>>` reading `cur`, `e.hc_attn24`, `L.ffn_norm` and writing `e.x_norm`. Zero dependence on `runs`, `counts_`, `seqslot`, or `verify_`.
   - `do_ffn` (`forward.cpp:1435-1554`):
     - Gate projection (`forward.cpp:1443-1449`): `L.gate_w.replicated && dtype != F8`, calls `linear_bf16_to_f32(..., n, e.gate_logits, n)`. Because `live == original == n`, `ProjectionSlice{n}.launch(n, false) == n` (never calls `padded_projection`); invokes `hm_zip3_gemm` or `hm_bf16_gemm` for `rows = n >= 2`.
     - Grouped branch (`slice.original >= e.grouped_min`): unreachable (`n <= 64 < 65`).
     - Dedup branch (`forward.cpp:1503-1546`):
       - `fused_dedup = (e.tier1_fusions || !L.experts_u2_dev) && !e.plan.n_image_rows && n >= 2 && n <= 16`: every variable is either constant (`n_image_rows == 0`) or in `MrFfnKey` (`tier1_`, `u2_`, `rows_`).
       - `fused_m1`: unreachable (`n >= 2`).
       - When `!fused_dedup`: calls `ops::moe_route(e.gate_logits, L.gate_bias_all, L.gate_bias_vl_all, e.row_kind_dev, n, 384, 6, e.gate_ids, e.gate_routes)`. Before `target_layers` (`forward.cpp:2842-2850`), `e.row_kind_dev[0..rows-1]` is uploaded from `plan.rows[r].kind`, which is proven `0u` for all `r < n` on every admitted batch; `k_moe_route` (`runtime_ops.hip:1497-1542`) only reads `mask[r]` for `r < n` and deterministically selects `L.gate_bias_all`.
       - Tile loop (`forward.cpp:1512-1546`): `kDedupChunkRows == 64` and `source == {n, 0}`, so `cnt == n` in one single iteration, entering `tile.original > 1` and launching `hm_topk6_dedup_schedule{_u2}` or `hm_moe_decode_dedup{_u2}` (`kernels/hip/linear.hip:2371-2495`). Inspected `launch_dedup`: pure GPU kernel launches (zero `hipMemsetAsync`, zero host syncs), parameterized strictly by `p.m (= n)`, `layer`, `tier1_`, `u2_`, `mapped_`, `slot.tx`, and fixed workspace buffers.
     - Returns at `if (reserved) return HM_ENGINE_OK;` (`forward.cpp:1551`).

**Conclusion on graph invariance:** Every kernel, launch grid, template specialization, and device buffer address inside `run_mr_ffn_stage` has **0% dependence** on `runs`, `counts_`, `seqslot`, or `verify_`. Keying mode 2 by `(epoch, layer, slot, tx, normalized, buffer_b, tier1, u2, mapped, row_keyed=true, rows)` is mathematically exact and lossless for both greedy and `temp > 0` sampled decode.

#### Mode 0/1 preservation, mode 2 bounds, protocol safety, and telemetry

- **Mode `0` and `1` identity vs `cand-c-v7`:**
  - Mode `0` (unset or `"0"`): `e.multirun_ffn_graphs == 0u`, `e.mr_ffn_graphs == nullptr`, `fabric_readiness_signature` hashes `0u`. Identical to `cand-c-v7`.
  - Mode `1` (`"1"`): `MrFfnMode::Legacy`, `max_shapes_ == 1u`, `cells_.size() == rc.slots * 40`, `runs in {2, 4, 8}`, keys built via `make_mr_ffn_key_from_counts` (`row_keyed_ = false`, `rows_ = 0`). Identical to `cand-c-v7`.
- **Mode `2` (`RowKeyed`) bounds and lifecycle (`multirun_ffn_graph.hpp:395-614`):**
  - Hard bound `kMrFfnMaxRowShapes = 24u` (`static_assert` `<= 32u` and `<= 127u` for `int8_t shape_index_[65]`). With `HM_RDMA_RING_DEPTH = 8u`, max capacity is `8 * 40 * 24 = 7,680` cells (~800 KB table RAM).
  - Overflow (25th+ distinct `rows`) returns `MrFfnLookup::MissConflict` and executes eager without modifying `shape_index_`, `shape_count_`, or any live executable (zero mid-step eviction, zero UAF).
  - `TxMismatch` returns `HM_ENGINE_E_PROTOCOL` (`forward.cpp:1749-1751`), and `Hit` additionally validates `res.exec->tx != slot.tx -> HM_ENGINE_E_PROTOCOL` (`forward.cpp:1710`).
  - Cross-mode isolation: `key_matches_table` enforces `k.row_keyed_ == (mode_ == RowKeyed)`; `operator==` and `same_shape_except_tx` include `row_keyed_` and `rows_`.
  - `invalidate_after_fence` and `destroy_all` reset `shape_index_.fill(-1)`, `shape_count_ = 0u`, `exec_count_ = 0`, and leave admission disabled (`enabled_ = false`) on any destroy failure or invalid epoch.
  - `fabric_readiness_signature` (`engine.cpp:1141-1160`): hashes `uint32_t(e.multirun_ffn_graphs)` with bijective FNV-1a steps (`(sig ^ opt) * 16777619u`), producing 3 distinct signatures for modes `0`, `1`, `2` (`0x027afa1e`, `0xdc9238a9`, `0x752c6a98` on reference config). Any mixed-rank mismatch fails closed at startup barrier (`engine.cpp:1345 -> HM_ENGINE_E_PROTOCOL`).
- **Telemetry (`HALOMESH_DECODE_TELEMETRY`, `engine.cpp:363-382`, `543`, `1965-1966`, `2336-2337`):**
  - Default `0` (unset or `"0"`): adds one `++e.step_counter` and one predicted-not-taken branch per completed forward step (outside graph capture, zero per-layer/per-kernel cost).
  - Enabled (`"1"`): calls `emit_mr_ffn_telemetry` every 256 completed steps (`run_step` / `run_worker`) and once in `workspace_free` right before `destroy_all()`. Strictly outside GPU graph capture, zero GPU syncs, zero engine locks, zero PII/secrets/identifiers (10 integer counters only).

---

### 3.3 ISA Audit, Unit Tests, Sanitizers, and Static Scans (CPU 7)

All commands ran pinned via `taskset -c 7` on `/tmp/rev-candc7b-a` copies without touching the locked study directory:

| Check | Command / Config | Result |
|---|---|---|
| Runtime ISA audit | `audit_isa.py -v gfx1151 /tmp/.../v7b_runtime.so` | **PASS:** `1,065` kernels, `7` images, `wave32`, `0` spills, `0` scratch, `0` FP64 (`wmma=2104, bpermute=5028, bfi=2375`); kernel table byte-identical to `runtime-isa.log` |
| Kernel ISA audit | `audit_isa.py gfx1151 /tmp/.../v7b_kernels.so` | **PASS:** `829` kernels, `6` images, `wave32`, `0` spills, `0` scratch, `0` FP64 |
| `test_a22b_multishape.cpp` (GCC) | `g++ -std=c++20 -O2 -Wall -Wextra -Werror` | **PASS:** `9,577 checks, 0 failures` |
| `test_a22b_multishape.cpp` (Clang O1) | `/usr/bin/clang++ 23.1.8 -std=c++20 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined,leak` | **PASS:** `9,577 checks, 0 failures` (0 ASan/UBSan/LSan errors) |
| `test_a22b_multishape.cpp` (Clang O2) | `/usr/bin/clang++ 23.1.8 -std=c++20 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined,leak` | **PASS:** `9,577 checks, 0 failures` (0 ASan/UBSan/LSan errors) |
| Independent adversarial stress test | Clang `-O2` ASan+UBSan+LSan: 7,680 saturated execs (`8x40x24`) + shapes 25..64 overflow + replay-failure re-warm + partial-destroy failure + 127-char parser sweep + readiness signature injectivity | **PASS:** `ALL PASSED` |
| Runtime `ctest` | `ctest` on `cand-c-v7b-cross/runtime` binaries (via `/tmp` CTest dir) | **PASS:** `10/10` passed (`13.91 s`), including `runtime_tests` (`1.33 s`) |
| Cooperative kernel check | `nm -D` + `grep` across touched files | **PASS:** `0` `hipLaunchCooperativeKernel` symbols/calls |

#### Static Red-Flag and Security/Privacy Scans

1. **`perf_redflag_scan.py` (delta vs `cand-c-v7`):** `1` hit (`0 HIGH, 1 CHECK`).
   - `CHECK LOGGING_IN_PATH` at `kernels/runtime/src/engine.cpp:368` (`std::fprintf` inside `emit_mr_ffn_telemetry`): **Justified** (gated off by `if (!e.decode_telemetry) return;`, executed at most once per 256 completed steps and once at teardown, completely outside GPU graph capture and per-layer hot paths).
   - Whole-file scan across the 5 files reported `187` hits (`53 HIGH, 134 CHECK`), all pre-existing in `cand-c-v7` (startup weight copies, teardown/purge fences, heartbeat sleep). Zero new `HIGH` hits introduced by `cand-c-v7b`.
2. **`ml_redflag_scan.py` (delta vs `cand-c-v7`):** `1` hit (`0 HIGH, 1 CHECK`).
   - `CHECK EVAL_CODE_TOUCHED` at `kernels/runtime/tests/test_runtime.cpp`: **Justified** (added positive/negative allowlist parsing checks for `HALOMESH_MULTIRUN_FFN_GRAPHS` modes `0..2` and `HALOMESH_DECODE_TELEMETRY` `0..1`; zero existing assertions weakened or removed).
   - Whole-file scan across the 5 files reported `30` hits (`0 HIGH, 30 CHECK`), all pre-existing seed/`isfinite`/tolerance assertions in `cand-c-v7`.
3. **`find_litter.py` (delta vs `cand-c-v7`):** `0` candidates (`exit 0`).
4. **Security, privacy, and `strings -a` audit:**
   - Entry points audited (2/2 new inputs): `HALOMESH_MULTIRUN_FFN_GRAPHS` (`parse_mr_ffn_mode` strict single-char allowlist `{'0','1','2'}` or `nullptr -> 0`), `HALOMESH_DECODE_TELEMETRY` (`parse_bool_flag` strict single-char allowlist `{'0','1'}` or `nullptr -> false`). Invalid values fail closed in `runtime_options` -> `HM_ENGINE_E_INVALID`.
   - `strings -a` on `/tmp` copy of `libhalomesh_runtime.so`: confirms presence of `HALOMESH_MULTIRUN_FFN_GRAPHS`, `HALOMESH_DECODE_TELEMETRY`, and `[halomesh-telem] ...` format string; zero PII, usernames, `/home/` paths, private IPs, API keys, or secrets (`NO_PII_STRINGS`).
   - `ops/check_privacy.py` on `cand_c_v7b_delta_vs_cand_c_v7.patch` and `test_a22b_multishape.cpp`: clean (`0` hits).
   - Coverage notes: Web/SQL/XSS/SSRF/auth checklists skipped as not applicable to the C++/HIP runtime library; memory safety, integer overflow, resource bounds, fail-closed config, multi-rank protocol agreement, and logging/PII checklists audited in full.

---

## 4. Cleanup and Containment Verification

- `/tmp/rev-candc7b-a` deleted and verified absent (`TMP_ABSENT_OK`).
- Zero commands ran `hipcc`, `ssh`, `scp`, `cargo`, GPU execution, or touched `hw-runs/`.
- Zero tracked repo files modified; `git status` clean except untracked `work/review-candc7b-a/REPORT.md`.
- END SHA-256 and file modes on all 5 pinned artifacts match START == PINNED (`artifacts.sha256` `5/5 OK`).
