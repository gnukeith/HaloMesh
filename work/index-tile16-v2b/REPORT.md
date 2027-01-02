# LD-DEC26: `index_tile16_v2` -> `index_tile16_v2b` host-harness fix

**Verdict: PASS (host-only fixes, device bodies byte-identical to v2).**

All five LA-REV-MICRO19 / LN-REV-MICRO19 host-harness findings are fixed, with red->green
proof. Every shell command ran under `taskset -c 5`. No `hipcc`, `cargo`, `ssh`/`scp`, GPU
run, `hw-runs/`, tracked repo file, global config, or locked v2 directory was touched.

## Deliverables and SHA-256

| File | Bytes | SHA-256 |
|---|---:|---|
| `index_tile16_v2_vs_cand_c_v4b.patch` | 11,229 | `0f31eb85550c0c9ae8b3eeb08ddd06aa4cfcc3430639b030af3cfbf292a23c90` (v2 byte-identical) |
| `index_tile16_v2_spec.hpp` | 26,117 | `711b41d254b4f8fd5d731251e73e14134256e03fac0d240890adacb351501cb7` (v2 byte-identical) |
| `index_tile16_v2_bench.hip` | 1734 lines | `27a32a42b00f3fad44a1cf4094e37d85e715cf0b7fd2481faceb8b60a6bedec7` |
| `test_index_tile16_v2.cpp` | 957 lines | `3428f55d89d5d4205317301d32cd1530547d7b59ab07b43eb65970da4cadc4f5` |
| `mock_hip/hip/hip_runtime.h` | 160 lines | `984870ec771b54b8b3c2aef8a8b58eabdd68504d605a7914eee8baeec74d07d3` |

`cmp -s` against the locked v2 directory: `PATCH_CMP_IDENTICAL`, `SPEC_CMP_IDENTICAL`.
Locked input perms/hashes rechecked unchanged (bench `7055e29d...`, bench.hip
`7055e29dabdf7fbdf38d1bfbc4dafa732519368457ee8263330daecc90086caf`, test `cc5780c9...`).

## Device identity proof

Extracted from the two files with matching markers and compared byte for byte:

| Device segment | Bytes | SHA-256 | v2 == v2b |
|---|---:|---|---|
| Shared device helpers (`using Bytes` .. `exchange`) | 4,144 | `6dc4901618a05db3f200873e5949c0b7ce5e080045d651afc4ce5af31dd8b19a` | IDENTICAL |
| `namespace arm_a` | 5,914 | `9543e2078bdb6c3c...` | IDENTICAL |
| `namespace arm_b` | 8,756 | `20787ed45a589bb5...` | IDENTICAL |
| `bench_flush_kernel` | 679 | `306cfb43e1cce84b...` | IDENTICAL |

`diff -u` hunks touching lines 1..505 are only the include/banner lines plus `#ifndef
IDX16_BENCH_NO_DEVICE` / `#endif` guards; the flush kernel has only its guard. Kernel launch
wrappers keep the triple-chevron path under `__HIPCC__` and use `tile_grid()` which computes
the same `((n+63)/64, (m+15)/16)` grid.

## Fixes

1. **Pre-allocation budget + exact 4-lifetime precheck (HIGH / SF #1).**
   - `HostBuf` now owns `std::unique_ptr<T[]>` (`new T[n]{}` exact payload), calls
     `tr.add(nbytes)` before allocating, rolls back `tr.sub(nbytes)` on any throw, and exposes
     `ptr()/size()/operator[]` instead of `std::vector`.
   - `shape_peaks(m,n,flush)` implements `I=2308m+68n`, `L=4m`, `W=4(n+ceil(n/8))`,
     `F=max(16,flush_bytes)+4`: upload fixture `2I+L`; parity after release
     `I+L+8+W*(m+min(m,16))+1048576`; timing upload `2I+L+F`; timing after release
     `I+L+8+W*m+F`. `precheck_shape` rejects `peak >= 251,658,240` (`fits_budget_peak`).
   - `main()` calls `validate_requested_shapes()` before creating `StreamGuard` or the edge
     suite, so `--m 54500 --n 1` exits `1` with `estimated=318899004` and zero HIP/alloc calls.
     Mock-trap end-to-end run printed `SIZE_BUDGET FAIL` and never hit `MOCK_HIP_ALLOC_CALLED`.
2. **Unsliced multi-tile GPU parity (MEDIUM / SF #2).**
   - `run_unsliced_case` launches Arm A and Arm B once each with `p.m = m` untouched for
     `{17,131}` and `{32,4096}` (`grid.y == 2`), reads full `m*n` logits and `m*blocks`
     maxima, compares all raw words and `err`, and runs `validate_slice` on both arms.
     Invoked in `main()` after edge suite and before sweep/timing. Host checks cover
     `tile_grid(17,131)=={3,2}`, `row_block` coverage, and a missing `blockIdx.y==1` row.
3. **Distinct poison bytes (MEDIUM).**
   - `kPoisonA=0xA5`, `kPoisonB=0x5A` used for Arm A and Arm B in `parity_shape` and
     `run_unsliced_case`; `parity_words_match` drives the chunk compare. Host test proves a
     shared missing word is caught (`0xA5A5A5A5` vs `0x5A5A5A5A` at index 37) while the
     same-poison control misses it.
4. **Strict unsigned decimal CLI (LOW).**
   - `parse_u32_span` accepts digits only (no spaces, `+`, `-`, trailing junk, empty, or
     overflow); `parse_u32`/`parse_list` share it; `--help`/`-h`, bounds, flush cap 256 and
     duplicate-last-wins behavior preserved. Tests reject ` 1`, `+1`, `-1`, `10x`, `1, 2`,
     empty fields, overflow, `m=65536`, `n=1048577`, `reps=0`, etc.
5. **Dead code + HIP cleanup failures (LOW).**
   - Removed unused `DevBuf::copy_to` and the unnamed `DevBuf<float>&` parameter.
   - `DevBuf::release`, `EventGuard::release`, `StreamGuard::release` record sticky failures via
     `check_hip_cleanup` (`hip_cleanup_errors()`), continue teardown, and `main()` explicitly
     releases the stream before `final_pass(budget_ok, speed_ok)` (which also requires zero
     cleanup errors) and prints `HIP_CLEANUP FAIL count=N` on stderr. Mock test fails each of
     `hipFree`, `hipEventDestroy`, `hipStreamDestroy` and proves both frees still run.

## Red -> green proof

Baseline `test_index_tile16_v2.cpp` on v2b: `SUMMARY checks=231 failures=0 verdict=PASS`.
Six targeted mutations of v2b (v2 behavior restored) each fail the new tests:

| Mutation | Result | Failing checks (sample) |
|---|---|---|
| Old v2 `precheck_shape` | 9 failures | `worst default shape peak`, `largest default peak is 213091208`, `m54500 n1 rejected`, `requested shape validation rejects before run` |
| `HostBuf` allocate before `tr.add` | 2 failures | `no ctor before budget reject`, `budget charged before ctor` |
| `kPoisonB = 0xA5` | 7 failures | `distinct poison catches shared missing store`, `missing word keeps distinct poison`, `unsliced m17 catches missing blockIdx.y=1 row` |
| `strtoul`-like whitespace/sign parse | 20 failures | `reject u32:  1`, `reject u32: +1`, `reject u32: -1`, `reject u32: 10x` |
| `tile_grid` collapses `grid.y` to 1 | 4 failures | `tile_grid(17,131)`, `tile_grid(32,4096)`, `all unsliced shapes have grid.y >= 2` |
| `check_hip_cleanup` ignores failures | 8 failures | `hipFree failure recorded`, `cleanup failure fails final_pass`, `hipEventDestroy/hipStreamDestroy failure recorded` |

## Verification (CPU 5)

- `g++ -std=c++20 -O2 -Wall -Wextra -Werror test_index_tile16_v2.cpp` -> `SUMMARY checks=231
  failures=0 verdict=PASS` (231 checks, 0 warnings).
- `clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
  -fno-sanitize-recover=all -fno-omit-frame-pointer test_index_tile16_v2.cpp` ->
  `SUMMARY checks=231 failures=0 verdict=PASS`, 0 sanitizer diagnostics, 0 leaks. Only expected
  GCC/Clang signed-NaN diff is `ADVERSARIAL ... pre_zero=0xffc00000` vs `0x7fc00000` (known
  from LA-REV-MICRO19).
- Host-stub strict syntax: `clang++ -x c++ -std=c++20 -O2 -Wall -Wextra -Werror -fsyntax-only
  -DIDX16_HOST_MOCK_ONLY index_tile16_v2_bench.hip` -> OK; `g++` same on the 3-line
  `= {}` -> `= Bytes{}` normalized copy -> OK; `g++ ... -DIDX16_BENCH_NO_DEVICE` direct -> OK.
- Key test output lines: `HOST_BUDGET worst=213091208 m54500=318899004 eq=251658240 ok`,
  `POISON A=0xA5A5A5A5 B=0x5A5A5A5A missing_idx=37 caught=1`,
  `CLI_STRICT parse_u32=ok parse_list=ok parse_options=ok`,
  `UNSLICED grid17=(3,2) grid32=(64,2) missing_row_caught=1`,
  `CLEANUP_STICKY free/event/stream failures surfaced=1`.
- Exact boundary: `fits_budget_peak(251658240)==false`, `fits_budget_peak(251658239)==true`;
  real `(94,444746,0)` peaks at `251658240` and rejects; `(40956,840,2)` peaks at `251658236`
  and passes; all 15 defaults pass, max `64x409647` at `213091208`; `--flush-mb 0` peaks at
  `176525508` (parity dominates) and passes.
- Mock end-to-end (`MOCK_TRAP_ALLOC`): `--m 54500 --n 1` rc=1
  `SIZE_BUDGET FAIL M=54500 N=1 estimated=318899004 limit=251658240`; `--m 94 --n 444746
  --flush-mb 0` rc=1 `estimated=251658240`; `--help` rc=0. No trap fired.
- `perf_redflag_scan.py --files` (5 files): 25 HIGH / 89 CHECK, 0 hits in patch. New HIGH/CHECK
  are host setup/unsliced readback syncs/copies, `stdout`/`stderr` diagnostics, host FP64 stats,
  existing kernel atomics/unroll/barriers, mock stubs and test asserts. **Justified**: none are
  inside the timed arm window; kernels unchanged. `ml_redflag_scan` not re-run (NaN-mask lines
  in spec unchanged; kernel lines untouched).
- `find_litter.py work/index-tile16-v2b`: 3 pre-existing/justified hits: versioned test filename,
  2 explanatory math comments in byte-identical spec. No scratch/litter left; `/tmp/halomesh`
  scratch deleted below.

**Not verified here:** hipcc rebuild / ISA audit / GPU run (forbidden in this task). Since the
four device segments are byte-identical and the launch grid is identical, the gfx1151 ISA is
expected unchanged (`arm_b`: 144 VGPR / 39 SGPR / 19,392 B LDS / 8 WMMA); rebuild on the dev
host repins it.
