# LH-DEC34B: `gfx1151` ISA Fixes for Exact FP32 Rank-3 Chunkwise WY (`flash_prefill_gdp_wy_v2`)

## Summary

This revision updates the `LH-DEC34` deliverable (`flash_prefill_gdp_wy`) to resolve all 3 compiler and ISA findings reported by `hipcc --offload-arch=gfx1151 -Werror` and `audit_isa.py`, with no change to the Rank-3 Chunkwise WY math, kernel launch geometry, LDS layout, or `flash_prefill_gdp_bench.hip`.

Because this task ran strictly CPU-only (no `hipcc`, no SSH/SCP, no GPU execution), all CPU unit, oracle, parity, Kahan `log1p` sweep, sanitizer, mutation, static-scan, and mock-header syntax checks passed here. Actual `hipcc` compilation, `audit_isa.py` verification (`0` warnings, `0` FP64, `private_segment_fixed_size == 0` across all 7 kernels, `0` VGPR spills), and on-silicon AB/BA timings remain to be executed on the build/target machine.

## Exact 3 Changes vs `LH-DEC34`

1. **Removed 2 non-unrollable pragmas (`-Werror,-Wpass-failed=transform-warning`):**
   - `flash_prefill_gdp_gfx1151.hip`: deleted `#pragma unroll` before `for (int bs = 3; bs <= 24; bs *= 2)` (multiplicative induction step, formerly line 537) and `#pragma unroll 4` before `for (int w = 0; w <= u; ++w)` (dynamic upper bound `u`, formerly line 580).
   - Verified all remaining `#pragma unroll` directives in `flash_prefill_gdp_gfx1151.hip` have compile-time constant trip counts; `flash_prefill_gdp_bench.hip` has none.
2. **Eliminated ROCm `ocml` `log1pf` FP64 path (`v_cvt_f64_f32` / `v_frexp_exp_i32_f64`):**
   - `flash_prefill_gdp_spec.hpp` (`wy_decay_checked`): replaced `::log1pf(::expf(x))` with pure-FP32 Kahan `log1p` using `::expf(x)`, `wy_mac(-0.5f * e, e, e)` for `e < 0x1p-12f`, and `(u == 1.0f) ? e : (::logf(u) * (e / wy_sub(u, 1.0f)))` for `e >= 0x1p-12f` (with `sp = x` for `x > 20.0f`).
   - Added `test_wy_decay_log1p_sweep()` in `test_flash_prefill_gdp.cpp` covering 2,321 cases across `[-100, 20]` (dense `0.1` step, `e = 2^-12` boundary, subnormal `e` at `-100/-95/-90/-88` under `-FLT_MAX`, `-103.5/-103`, `0`, `-0.0`, `20`, `nextafter(20, 21)`, `25`, `39`, `1e9`, `-1e9`, `-FLT_MAX`, finite-sum overflow `FLT_MAX + FLT_MAX`, and fail-closed `alpha = +Inf`).
3. **Eliminated `private_segment_fixed_size: 16` / `scratch_store_b96`:**
   - `flash_prefill_gdp_gfx1151.hip` (`device_advance_hist_head`): removed `const float win[3] = {h0, h1, h2};` and replaced `win[pos]` with `(pos == 0 ? h0 : (pos == 1 ? h1 : h2))`.
   - Audited all local array declarations across `flash_prefill_gdp_gfx1151.hip` and `flash_prefill_gdp_bench.hip`: every remaining local array (`qv[4]`, `kv[4]`, `x[4][4]`, `key[4]`, `g[4]`, `acc_a[9]`, `acc[8]`, `s_reg[V_TILE]`, `acc[4]`) is indexed solely by compile-time unrolled loop indices, and `scratch.{q_s,k_s,bv_s}` live in `__shared__` memory.

Note: `flash_prefill_gdp_bench.hip` is unchanged from `LH-DEC34` (exact same SHA-256).

## Verification Results (CPU 13 Only)

### 1. Full Test Suite (`-std=c++20 -Wall -Wextra -Werror -ffp-contract=off`)

All 3 builds ran under `taskset -c 13` and passed `7,225/7,225` checks:
- **GCC 16.2.1 `-O2`:** PASS (`7225` checks)
- **Clang 23.1.8 `-O1` ASan+UBSan+LSan:** PASS (`7225` checks, 0 leaks/UB)
- **Clang 23.1.8 `-O2` ASan+UBSan+LSan:** PASS (`7225` checks, 0 leaks/UB)

Key observed numbers (identical across all 3 builds):
- Oracle match vs `gdp_m4_spec.hpp` `evaluate()`/`commit_state()` (modes 0, 1, 2): Arm A bit-exact (`0.0`), Arm B `<= 1e-5` on `out` and `s`, bit-exact on `hist` and mode 2 head 3 subnormal state.
- `invert_unit_lower_48`: residual `8.702e-08`, `max|T| = 1.000000`.
- Parity matrix (`H=14`, `M in {1, 16, 17, 31, 64, 128, 256, 512}`, modes `0..6`):
  - Modes 0, 1, 3, 4, 5, 6: `max_out_strict = 3.099e-06` (tol `1e-5`), `max_s = 1.296e-06` (tol `1e-5`), `hist` bit-exact, `nonfinite = 0`.
  - Mode 2: `max_out_mode2 = 5.907e-05` (tol `1e-4`), `max_s <= 1.296e-06` (tol `1e-5`). Independent FP64 check at `M=128, t=0, h=0, v=1`: `|core_seq - f64| = 6.012e-11`, `|core_wy - f64| = 2.536e-10`.
- New `test_wy_decay_log1p_sweep()` (2,321 cases):
  - `a = -1.0f` across `[-100, 20]` plus explicit boundaries and `FLT_MAX + FLT_MAX`: `max_abs = 6.739e-08` (limit `1e-6`).
  - Scaled `a = -1 / sp_ref` across normal-`expf` range `[-87, 20]` and boundaries (comparing recovered `sp_rec = log(got) / a` against `std::log1p(std::exp(double(x)))` to avoid `exp(-x)` amplification for `x > 1`): `max_sp_ulp = 2` (limit `2`), `max_sp_rel = 1.747e-07`, `max_abs = 6.739e-08`. Note: directly comparing `expf(-sp)` in ULPs inflates rounding for `x > 1` (even `::log1pf(::expf(x))` hits `7` ULP at `x = 14.6` and `4` ULP at `x = 4.2` while `sp` itself is `0` ULP).
  - Subnormal `e` (`x in {-100, -95, -90, -88}` under `a = -FLT_MAX`): finite, `err == 0`, strictly `< 1.0f`, `abs_err <= 1e-6`.
  - `x = -1e9` returns exact `1.0f`; `alpha = +Inf` fails closed with `ERR_NONFINITE` and `0.0f`.
- Budget planner (`H=14, M=512, flush=64 MiB`): `host = 26.41 MiB`, `dev = 119.73 MiB`, `total = 146.14 MiB` (`< 240 MiB`), `ArmB_work = 8.20 MiB` vs `ArmA_rows = 21.11 MiB`.

### 2. Mutation Tests (Isolated `/tmp` Copy, Auto-Deleted)

All 4 mutations on `wy_decay_checked` in `flash_prefill_gdp_spec.hpp` were killed:
- `sp = wy_mac(-0.5f * e, e, e)` -> `sp = e`: **KILLED** (`FAIL log1p ulp alpha=-15.4 ... ulp=3`)
- `sp = (u == 1.0f) ? e : (::logf(u) * (e / wy_sub(u, 1.0f)))` -> `sp = ::logf(u)`: **KILLED** (`FAIL log1p ulp alpha=-8.3 ... ulp=1187`)
- `if (x > 20.0f)` -> `if (x > 200.0f)`: **KILLED** (`FAIL: wy_decay_checked returned finite value`)
- `sp = wy_mac(-0.5f * e, e, e)` -> `sp = 0.0f`: **KILLED** (`FAIL log1p abs alpha=-13.8 ... abs=1.016e-06`)

### 3. Mock-Header Host Syntax Check (NOT `hipcc`)

With `<<<...>>>` stripped and a mock `<hip/hip_runtime.h>` in `/tmp` (wrapping `gfx1151.hpp` in a 1-line `.cpp` include to avoid `-Wpragma-once-outside-header`):
- `clang++ -std=c++20 -O2 -Wall -Wextra -Werror -Wno-unknown-pragmas -Wno-unused-parameter -Wno-unused-variable -ffp-contract=off -fsyntax-only`
- `flash_prefill_gdp_gfx1151.hip`: **PASS** (0 errors, 0 warnings)
- `flash_prefill_gdp_bench.hip`: **PASS** (0 errors, 0 warnings)

## Red-Flag & Static Scans

- Targeted grep for `log1pf`, `win[`, `/home/`, and em-dashes across `spec.hpp`, `gfx1151.hip`, and `bench.hip`: **0 hits**.
- Device-code FP64 check: `0` `double` or `log1p` hits in `flash_prefill_gdp_gfx1151.hip` and lines `1..165` of `flash_prefill_gdp_spec.hpp`. (Two float-regex matches were comment text `~27.7 KiB` and `~9.4 KiB` on lines 303 and 608.)
- `perf_redflag_scan.py --files spec.hpp gfx1151.hip bench.hip`: 104 hits (9 HIGH, 95 CHECK), all in the same justified/false-positive categories as `LH-DEC34` (9 `HOST_SYNC` outside timed regions in `bench.hip`, 2 setup/teardown `ALLOC_IN_PATH`, 15 error-path-only `atomicOr`, uniform `__syncthreads()`, 5 launch-shape `__builtin_trap()`, 2 Arm A `#pragma clang loop unroll(disable)`, host-only `double` FLOP accounting and CLI `fprintf`). Zero new regressions introduced.
- `ml_redflag_scan.py --files spec.hpp gfx1151.hip bench.hip`: same justified fail-closed `wy_isfinite` checks and deterministic fixture seeds as `LH-DEC34` (0 HIGH).

## Build & ISA Audit Commands (Build Machine Only, Not Run Here)

```bash
hipcc -std=c++20 -O3 --offload-arch=gfx1151 -ffp-contract=off \
  -Wall -Wextra -Werror \
  work/flash-prefill-gdp-wy-v2/flash_prefill_gdp_bench.hip \
  -o work/flash-prefill-gdp-wy-v2/flash_prefill_gdp_bench

python3 kernels/tests/audit_isa.py gfx1151 work/flash-prefill-gdp-wy-v2/flash_prefill_gdp_bench
```

Expected audit gates: `0` warnings under `-Werror`, `0` FP64 instructions, `private_segment_fixed_size: 0` across all 7 kernels, and `0` VGPR spills.

## Not Verified (Out of Scope / Containment)

- `hipcc` compilation targeting `gfx1151` and ROCm `ocml` `::logf` codegen confirmation on the build machine.
- `audit_isa.py` VGPR/SGPR/LDS/scratch/spill/FP64 verification.
- On-silicon GPU parity and AB/BA timing measurements.

## SHA-256 Digests

```text
bf3dae366f527a8f5206e32334923440fc1b0e94f0416ed0ce39d389c2c97f03  work/flash-prefill-gdp-wy-v2/flash_prefill_gdp_spec.hpp
befac1919f25959f82dae81cd2f86f80f00d675f4a1890b59b7d0badb3ed62c5  work/flash-prefill-gdp-wy-v2/flash_prefill_gdp_gfx1151.hip
a13c14dcd857ba0ef9ecc05c4a5b6c50705355a7c5755a5a5cdce934e10c5893  work/flash-prefill-gdp-wy-v2/flash_prefill_gdp_bench.hip
4f5797ccb0f8a4ebe830738f7f509e76c2ee670defd152cc65f3a8a8fe0dd2c4  work/flash-prefill-gdp-wy-v2/test_flash_prefill_gdp.cpp
```
