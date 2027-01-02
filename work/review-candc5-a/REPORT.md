# Independent Stage 4 Pre-Deploy Review: `cand-c-v5-cross` (Reviewer A, an independent reviewer)

[Local workflow details omitted.]
- **Target:** `cand-c-v5-cross` (`cand-c-v4b` + `LD-DEC16` `A36` opt-in Grouped-MoE `BM=128` column reuse v2)
- **Pairing target:** approved `halomesh-control-plane-cand-c-v3c` (`b865cba1...`)
- **Review depth:** Deep kernel, ABI, ISA, build-hygiene, host-parity, and test-harness audit (read-only on pinned artifacts; zero GPU/SSH execution; zero tracked repo edits)

---

## 1. What This Change Does

`cand-c-v5-cross` adds an opt-in (`HALOMESH_GROUPED_BM128=1`, default OFF) grouped-MoE prefill schedule and persistent WMMA tile-reuse kernel (`grouped_schedule_bm128`, `grouped_bm128_tile`, `grouped_project_bm128`) in `kernels/hip/grouped.hpp` and `kernels/hip/linear.hip`. When enabled on the padded grouped prefill path (`hm_moe_grouped_prefill`, `hm_moe_grouped_prefill_u2`, and `hm::bench::grouped(..., padded, padded)`), it groups up to 128 consecutive jobs per expert descriptor, overlays all four rounded row buckets (`R in {16, 32, 64, 128}`) in a single 26,112 B LDS arena at 4 CTAs/WGP, and runs `R=128` W13 as two sequential 64-row passes to stay spill-free on `gfx1151`. When `HALOMESH_GROUPED_BM128` is unset or `0`, execution stays on the unmodified baseline BM16/32/64 path.

| File | What changed | Why |
|---|---|---|
| `kernels/hip/grouped.hpp` | Adds constexpr BM=128 geometry, LDS sizing, scale/data index, and descriptor/unit helpers (`+66` lines) | Shared host/device geometry for schedule, projection, and host parity tests |
| `kernels/hip/linear.hip` | Adds `grouped_bm128_enabled()`, `grouped_schedule_bm128`, `grouped_bm128_tile`, `grouped_project_bm128`, and opt-in dispatch in `launch_grouped` (`+504` lines) | Opt-in column reuse up to `BM=128` at `<= 26,112 B` LDS and `<= 168` VGPRs with 0 spills |

---

## 2. Verdicts

### (a) Isolated `--v16b-check` on `framework-3`
- **With `HALOMESH_GROUPED_BM128=0` (or unset): GO.**
  The opt-in gate is OFF by default and leaves the baseline BM16/32/64 path untouched. All `grouped_checks` + `v16b_checks` paths are intact.
- **With `HALOMESH_GROUPED_BM128=1`: NO-GO (Blocked by Finding #1 in `bench_v16.hpp:33-39`).**
  Running `HALOMESH_GROUPED_BM128=1 ./halomesh_kernel_bench --v16b-check` (or `--grouped-check`) will deterministically abort inside `grouped_tails` (`kernels/tests/bench_v16.hpp:37`: `fail("invalid compact descriptor")`) before `expert_u2_checks` and `v16b_checks` run, because `grouped_tails` reads back internal scratch `layout.tiles` and asserts the baseline `hm::expert_rows(81, count)` split (64/32/16) rather than BM=128's 128-row descriptor.

### (b) Drained 3-Node A/B Benchmarking (`HALOMESH_GROUPED_BM128=0` and `=1`)
- **CONDITIONAL GO (for drained 3-node A/B benchmarking only; not production promotion).**
  The runtime kernels (`libhalomesh_runtime.so`) pass every correctness, barrier, LDS, overflow, error-propagation, ISA (`1073` kernels, wave32, 0 spills, 0 scratch, 0 FP64), ABI, PII, and host-model parity check. `forward.cpp:1498-1499` treats `e.moe_grouped_scratch` as opaque and never inspects `layout.tiles` or `layout.count`, so Finding #1 does not affect `libhalomesh_runtime.so`.
- **Mandatory gates before/during drained 3-node A/B:**
[Local workflow details omitted.]
  2. Run `HALOMESH_GROUPED_BM128=0 ./halomesh_kernel_bench --v16b-check` on `framework-3` first and confirm `{"correct": true}`.
  3. Snapshot live `.prev` binaries on all 3 nodes before atomic swap.
  4. Because `--v16b-check` cannot run to completion with `HALOMESH_GROUPED_BM128=1` as currently built, run a real-silicon exact parity check comparing `HALOMESH_GROUPED_BM128=0` vs `=1` across short/medium/long prompts (exercising `R=16, 32, 64, 128` on routed HMU2 and shared FP8, greedy + `temp > 0` sampled logits) before accepting A/B timing numbers, and abort/roll back on any parity diff or non-zero `device_error`.

---

## 3. Findings

### Finding #1 (Medium, Blocks `HALOMESH_GROUPED_BM128=1` on `--v16b-check` / `--grouped-check`): `grouped_tails` asserts baseline `expert_rows` descriptors on `Panel::padded`
- **Location:** `cand-c-v5-cross/src/kernels/tests/bench_v16.hpp:24-39` (called via `halomesh_kernel_bench.hip:477` -> `bench_v16.hpp:736` -> `bench_v9.hpp:74`), interacting with `cand-c-v5-cross/src/kernels/hip/linear.hip:2302-2321`.
- **Evidence level:** Level 3 (traced with exact input and `file:line`).
- **Failure scenario:**
  1. `halomesh_kernel_bench --v16b-check` calls `grouped_checks(b)`, which runs `grouped_errors(b, 81)` (`v9::tail_rows = 81`) and then `grouped_tails(b, p, experts, y)`.
  2. In `grouped_tails` for `count = 15`, `v9::tail_ids(15)` assigns `tail_counts[0] = 65` jobs to expert `14` (`v9_routes.hpp:27-35`).
  3. For `mode = Panel::padded`, `hm::bench::grouped(b.ctx, p, padded, padded)` dispatches `grouped_schedule_bm128` when `HALOMESH_GROUPED_BM128=1`, which emits 1 descriptor `{id=14, begin, rows=65}` (chunk size 128).
  4. `grouped_tails` (`bench_v16.hpp:33-39`) reads `layout.tiles` and `layout.count` back from device scratch and checks them against `height = hm::expert_rows(81, 15) = 64`, expecting 2 descriptors `{14, begin, 64}` and `{14, begin+64, 1}`. `t.rows (65) != 64` immediately triggers `fail("invalid compact descriptor")` (and would also mismatch for `count = 16` where `height = 32` and `count = 512` where `height = 16`).
  5. Because `grouped_tails` aborts inside `grouped_checks`, neither `expert_u2_checks` nor `v16b_checks` execute when `HALOMESH_GROUPED_BM128=1`.
- **Runtime impact:** None. `kernels/runtime/src/forward.cpp:1498-1499` never reads `GroupedScratch::tiles` or `GroupedScratch::count`.
- **Suggested fix (for follow-up before enabling `=1` in kernel bench CI):** In `bench_v16.hpp:33`, set `height = (mode == padded && bm128_enabled) ? 128u : hm::expert_rows(p.m, count);` so `--v16b-check` and `--grouped-check` validate both BM=128 descriptors and `expert_u2_checks` on real `gfx1151` silicon under `HALOMESH_GROUPED_BM128=1`.

### Finding #2 (Low / Informational): `grouped_bm128_enabled()` silently treats malformed env values as OFF
- **Location:** `cand-c-v5-cross/src/kernels/hip/linear.hip:33-39`.
- **Detail:** Unlike `parse_tier1_gate` (`linear.hip:21-26`), which flags values other than unset/`"0"`/`"1"` as `Invalid`, `grouped_bm128_enabled()` returns `false` for any value other than exact `"1"` (such as `"true"` or `"2"`). This fails safe to baseline OFF and does not break A/B benchmarking, though operators should make sure they export exact `HALOMESH_GROUPED_BM128=1` and verify env propagation.

---

## 4. Rigorous Checklist Verification

### 4.1 Pinned Artifacts: Start == End SHA-256 & Permissions
All 5 pinned artifacts were hashed before and after inspection with identical digests and expected permissions:

| Artifact | Mode | Size (B) | Start SHA-256 == End SHA-256 | Match |
|---|---:|---:|---|---|
| `a36_grouped_bm128_v2_vs_b8.patch` | `0644` | 27,720 | `bfebcb81db5c5329bf29c0231602c19825ec5bd4fb83d8f1a958719c3d416a49` | PASS |
| `test_a36_grouped_bm128_host.cpp` | `0644` | 57,685 | `5518c1f5b307313c07b11050980649e5089df007fe97015ba29b076b4e82fba8` | PASS |
| `libhalomesh_runtime.so` | `0555` | 14,740,936 | `68e70a0455eaca1793ccb2f9bd76ecc9edd79565cd5c83ad26a69b9247a6d759` | PASS |
| `libhalomesh_kernels.so` | `0555` | 11,730,136 | `16dcc3967ed37c08d697705506071a0a17ce03479397f22610a21048846b0c20` | PASS |
| `halomesh_kernel_bench` | `0555` | 12,387,344 | `445e4a5dd6a1c7cb1f0182950fe80c5331a355ca2980e86b83bc9cf5ddbfa917` | PASS |

### 4.2 Source Equivalence & C ABI Stability (`cand-c-v4b` vs `cand-c-v5`)
- `diff -ruN cand-c-v4b-cross/src cand-c-v5-cross/src`: touches ONLY `kernels/hip/grouped.hpp` and `kernels/hip/linear.hip` (zero drift elsewhere).
- Applying `a36_grouped_bm128_v2_vs_b8.patch` to a `/tmp` copy of `cand-c-v4b-cross/src` produced a tree bit-for-bit identical to `cand-c-v5-cross/src` (`diff -rq` exit `0`).
- `nm -D --defined-only`:
  - `libhalomesh_runtime.so`: **0** symbol differences vs `cand-c-v4b`.
  - `libhalomesh_kernels.so`: **0** `hm_*` C ABI differences vs `cand-c-v4b` (only the 6 compiler-generated `__hip_cuid_*` TU IDs changed).
- Compatible with `halomesh-control-plane-cand-c-v3c` (`b865cba1...`).

### 4.3 Deep Kernel Audit (`grouped.hpp` & `linear.hip`)
1. **Opt-in gate (`linear.hip:33-39`, `2302`):** Exact match `v && v[0] == '1' && v[1] == '\0'`, cached in a thread-safe `static const bool`. Default OFF takes the exact unmodified BM16/32/64 path.
2. **LDS budget & alignment (`grouped.hpp:154-159`, `linear.hip:1829`, `1978-1990`, `2237`):**
   - `arena` is `__align__(16)` and `26,112 B`.
   - `static_assert` verifies exact byte counts for every `(Rows, projections)` pair (`19008, 19584, 19584, 21760, 26112, 17408, 26112 B`, all `<= 26,112 B`).
   - All sub-panel offsets (`act_bytes = 68*Rows`, `weight_bytes = 68*bn`, `act.scale[half][base>>1]` for `load<float4>`, and `peaks_ptr` at `18496 B`) are strictly 16-byte aligned and in-bounds.
3. **Non-divergent barriers & zero cooperative launches:**
   - Every `__syncthreads()` and `sync_lds()` in `grouped_schedule_bm128`, `grouped_bm128_tile`, and `grouped_project_bm128` sits outside wave/lane predicates and depends only on CTA-uniform state (`z`, `R`, `blocks`, `tasks`, `!rows || x >= n`).
   - In `First && Rows == 16` (`linear.hip:2142`), `sync_lds()` sits outside both `for (d)` loops and outside `if (r >= tile.rows || col >= n)`. Because `n = p.hidden` is a multiple of 32 (`hm_moe_grouped_scratch_bytes`), aligned wave pairs `(wave, wave ^ 1)` are always both in-bounds or both out-of-bounds for `col < n`.
   - Zero `hipLaunchCooperativeKernel` launches added.
4. **Empty-band zero-fill skipping & weight loaders (`linear.hip:1999`, `2057-2111`):**
   - `staged = 16 * ((tile.rows + 15) / 16)` limits activation staging to active 16-row bands (zero-filling `[tile.rows, staged)` cleanly), while weight prefetch, weight staging, activation strip staging, and `sync_lds()` execute across all 256 threads unconditionally regardless of `wave` or `base >= tile.rows`.
   - `consume_pass` returns early on `base >= tile.rows` and `col >= n`, and breaks on `z + b >= blocks`, so no wave ever reads unstaged rows, clipped columns (`gcol >= n`), or trailing K slots (`z + b >= blocks`).
5. **`W13` `R=128` two sequential 64-row passes (`linear.hip:2274-2280`):**
   - Splits `rows in 65..128` into `{tile.id, tile.begin, 64}`, `sync_lds()`, `{tile.id, tile.begin + 64, rows - 64}`.
   - Accumulates K blocks in exact increasing order `0..blocks-1` using `grouped_dot<Shared>` (WMMA lo, WMMA hi, `__builtin_rintf` for routed, `* sx`, `fmaf(..., sw, total)`), matching baseline `grouped_tile` bit-for-bit.
   - Zero carryover between passes: fresh zero-initialized `result`, fresh `next_w`, explicit `sync_lds()` between passes, and `base >= tile.rows` prevents pass 1 from touching pass 0's stale LDS rows `[staged, 64)`.
6. **Schedule capacity, bounds, and 32-bit safety:**
   - Because `128 > 64 >= expert_rows(m, experts)`, BM=128 emits `<= tile_limit(m, experts) <= tile_capacity(m, experts)` descriptors and `<= 6 * p.m` unit ends (fitting in `s.ids[0..6*p.m-1]`, overwritten only after `__syncthreads()` completes all `expert_order` reads).
   - Shared arithmetic (`i = unit / 2`, `first = 2 * i`) matches `grouped_bm128_expert_units(p.m)` across all `rem in 0..127`.
   - Max contract (`m=65535, k=h=65536, experts=512`) stays well below `UINT32_MAX` for `tasks`, `x`, and `6*m`; all element/byte addresses promote to `size_t`.
7. **HMU2, raw MXFP4, FP8 shared, and error propagation:**
   - `bm128_uniform_matrix(hm_weights_u2)` scalarizes all 6 fields of `hm_weights_u2` (`data`, `codes`, `lut`, `pages`, `exceptions`, `values`) on CTA-uniform `tile.id`.
   - `bm128_fetch_weight` + `unpack_scale2` + `bm128_stage_weight` match baseline `fetch_weight` + `stage_weight` for raw MXFP4, HMU2 (including exception pages), and FP8 shared (`halves=2`, `col/32` scale index, scale written only on `!half`).
   - Invalid CSR/expert pointers set `*s.count = 0` and `HM_INVALID_ARGUMENT`; all four project kernels exit immediately on `!count`. `scale == 255`, FP8 NaN (`decode_weight<true>`), non-finite inputs/routes (`grouped_quant`), and non-finite `gate`/`up`/`mid`/`down`/`y` all call `reject(err)`.

### 4.4 ISA Audit (`audit_isa.py -v gfx1151`), Build Log, `ldd`, PII, and Slowdown Scan
Re-ran `audit_isa.py -v gfx1151` on CPU 1 across all three pinned ELF binaries:

| Binary | Exit | Kernels | Images | WMMA | bpermute | bfi | Wave32 / 0 Spills / 0 Scratch / 0 FP64 |
|---|---:|---:|---:|---:|---:|---:|---|
| `libhalomesh_runtime.so` | 0 | 1,073 | 7 | 2,392 | 5,028 | 2,375 | PASS |
| `libhalomesh_kernels.so` | 0 | 837 | 6 | 2,308 | 4,530 | 1,997 | PASS |
| `halomesh_kernel_bench` | 0 | 848 | 7 | 2,340 | 4,564 | 1,997 | PASS |

New BM=128 kernel register and LDS footprint (identical across all 3 binaries):

| Kernel | VGPR | SGPR | LDS (B) | WMMA | Spills / Scratch / FP64 |
|---|---:|---:|---:|---:|---|
| `grouped_schedule_bm128<hm_moe_grouped>` | 30 | 53 | 132 | 0 | 0 / 0 / 0 |
| `grouped_schedule_bm128<U2>` | 30 | 53 | 132 | 0 | 0 / 0 / 0 |
| `grouped_project_bm128<true, false, hm_moe_grouped>` | 154 | 71 | 26,112 | 60 | 0 / 0 / 0 |
| `grouped_project_bm128<true, true, hm_moe_grouped>` | 163 | 59 | 26,112 | 60 | 0 / 0 / 0 |
| `grouped_project_bm128<false, false, hm_moe_grouped>` | 150 | 60 | 26,112 | 36 | 0 / 0 / 0 |
| `grouped_project_bm128<false, true, hm_moe_grouped>` | 155 | 60 | 26,112 | 36 | 0 / 0 / 0 |
| `grouped_project_bm128<true, false, U2>` | 168 | 87 | 26,112 | 60 | 0 / 0 / 0 |
| `grouped_project_bm128<false, false, U2>` | 157 | 69 | 26,112 | 36 | 0 / 0 / 0 |

- **Build configuration & ctest (`cand-c-v5-cross.log` + `CMakeCache.txt`):** Release (`-O3 -DNDEBUG`), `--offload-arch=gfx1151`, `TARGET_WGPS=20`. `15/15` kernel ctests passed (24.89 s), `10/10` runtime ctests passed (13.36 s), `CAND_C_V5_CROSS=PASS`.
- **`ldd` / `readelf -d`:** Clean system libraries only; zero `RPATH` or `RUNPATH` entries.
- **`strings` / PII scan:** Zero `/home/`, username, private IP, hostname, email, or private-key hits in all 3 binaries, the patch, and the host test.
- **Slowdown scan (`perf_redflag_scan.py` on touched patch lines):**
  - `linear.hip:1919, 1950, 1956` (`__syncthreads()`), `1924, 1953` (`atomicOr(&bad, 1u)`), `1948` (`atomicExch(s.ids + j, t)`): **Justified** (exact same one-CTA CSR validation/synchronization barrier sequence as baseline `grouped_schedule`).
  - `linear.hip:1996` (`asm volatile("" : "+v"(t))`): **Justified** (zero-ISA compiler barrier preventing VGPR hoisting/spills across persistent loop, matching baseline `grouped_tile`; proven 0 spills and `<= 168` VGPRs in `audit_isa.py`).

### 4.5 Host Verification (`test_a36_grouped_bm128_host.cpp`, CPU 1)
Compiled with `-std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math` against `cand-c-v5-cross/src/kernels/{hip,include}`:

| Toolchain | Flags | Result |
|---|---|---|
| GCC 16.2.1 (Red Hat 16.2.1-3) | `-O2 -Wall -Wextra -Werror` | PASS (`OK host cases=18`, `u2-parity`, `u2-parity-r128`, 4/4 fault controls caught) |
| Clang 23.1.8 (Fedora 23.1.8-2.fc45) | `-O2 -Wall -Wextra -Werror` | PASS (`OK host cases=18`, `u2-parity`, `u2-parity-r128`, 4/4 fault controls caught) |
| Clang 23.1.8 UBSan | `-O1 -g -fsanitize=undefined -fno-sanitize-recover=undefined` | PASS (`OK host cases=18`, 0 UB violations) |
