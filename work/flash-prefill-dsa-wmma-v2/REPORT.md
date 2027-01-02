# LD-DEC32: `flash_prefill_dsa_wmma` -> `v2` (host-bench fixes for LA-REV-MICRO23 + LN notes)

Untracked deliverables in `work/flash-prefill-dsa-wmma-v2/`. CPU 9 only; no hipcc,
GPU, ssh, cargo, tracked edits, or `hw-runs/`. Kernel + spec are byte-identical to v1.
New `flash_prefill_dsa_gate.hpp` holds pure-host gate/plan/traffic/verdict helpers so
the bench and the host tests run the same gate.

| File | Role | SHA-256 |
|---|---|---|
| `flash_prefill_dsa_spec.hpp` | unchanged v1 | `48904f908f4d04abbbdb86d19f8ca379ca176faca10181041e06418e184e32ed` |
| `flash_prefill_dsa_gfx1151.hip` | unchanged v1 (11 kernels) | `8a6375e1eca36fef5f817993a81a21803266f89aebc0a64876c50facba311cc4` |
| `flash_prefill_dsa_gate.hpp` | shared strict gate / plan / metrics | `6232ed408d70b94a3c36b3318a04e0d05a7a57944e52769a143cf62b01da69c6` |
| `flash_prefill_dsa_bench.hip` | fixed bench | `104cdfd8fd54b515412398e2741358ee29abd2813a7f582eb5ca57560f95fae9` |
| `test_flash_prefill_dsa.cpp` | +4 regression groups | `2e6e97108725aab1973f2f3dfe202b8bfaee6b65e43b8e8b4f341c632f0b5e13` |

`cmp -s` vs v1: `SPEC_IDENTICAL`, `KERNEL_IDENTICAL`.

## Fixes

1. **Strict parity / NaN poisons (LA HIGH #1 + LN #2/#3).** Four distinct quiet-NaN
   words via `hipMemsetD32`: A `0x7fc15501`, B1 `0x7fc23302`, B4 `0x7fc36603`,
   states `0x7fc47704`. `finalize_positive()` requires finite+non-poison on all 3
   outputs, `compare_arrays` returns false on any nonfinite pair (all 5 ref/cross
   compares folded into `cmp_ok` + per-compare `nf_*`), FP64 token-0 ref must run and
   succeed with finite values, `states` raw words poison-checked and each split is
   finite-stats (`sum>0`, finite out[]) or exact `{-inf,+0,+0s}` identity, sticky errs
   0. OOB check requires all `M*H*D` B1 words finite/non-poison plus `invalid`.
   `SUB_PROBE` requires `e==0 && nf==0 && poison==0`, else `bad/FAIL`.
2. **Timing pool reseed + honest traffic (LA HIGH #2 + LN #1).** After `run_specials`
   `fill_kv_ptr(0x1000)` is re-run, fingerprint (`fnv64`) compared to pre-special seed and printed as `KV_SEED ... fp=... match=1
   kv_pool_note=MALL_resident`. Old `kv_unique/b1_dram_gbps/b1_dram_pct` replaced by
   `b1_modeled_list_gbps` (list-scan) and `distinct_kv_rows/distinct_kv_bytes/
   b1_distinct_gbps` from the real index lists; roofline labels are `modeled_*`.
   Output prints both `speedup_b1`/`speedup_b4`, `primary=B1|B4`,
   `primary_parity`, `b1_parity`/`b4_parity`, `b1_speed_ok`/`b4_speed_ok`; speed
   requires both variants >1.0 and parity requires all 3 arms + primary.
3. **Whole-run preflight (LA MEDIUM #3).** `plan_tracked(flush_mb)` sums all 9 host +
   10 device allocations before any alloc in `main()`; `total >= 251658240` rejects
   with `MEM_PREFLIGHT_ERROR` + `BENCH_ALLOC_FAILED` before CONFIG/buffers.
   `alloc_buffers()` asserts `mem.cur == plan.total`; per-allocation `MemTracker`
   guards kept.
4. **Teardown verdict (LA MEDIUM #4).** `StickyTeardown` + `note_teardown` on
   `hipFree`/`hipEventDestroy` failures (cleanup continues, tracker still released);
   `final_verdict()` needs `teardown_errors==0`; printed in `BENCH_SUMMARY`. No
   explicit stream exists (null stream, so no `hipStreamDestroy` site; helper is
   generic for any teardown status).

## Red -> Green proof

- **Parity (the operator 3 trials, M=16 row, old fixture order).** `test_positive_gate_trials`
  asserts legacy gate PASS + strict gate FAIL with exact counters for `A[0]=NaN`,
  `B4[1]=+Inf`, `B1[min_idx]=0x7fc23302`; min_idx pins `21459/26708/15656` (old byte
  poison max diff `4.0516154e-7 / 1.5559496e-7 / 8.7515875e-8` match LA table).
  States poison/NaN/nonzero-identity rejected; exact identity accepted; missing/failed
  FP64 rejected; `compare_arrays` nonfinite returns false. Mutating strict gate to old
  lax checks makes test fail 9 checks (3 trials x 3 formats).
  Mock corrupt run (`MOCK_CORRUPT=1`: A[0]=NaN, B1[min]=poison, B4[1]=INF): exit 1,
  `parity=FAIL`, sample `a_nf=1 b1_nf=1 b4_nf=1 b1_poison=1 cmp_nf=7`, 37 FAIL
  verdicts, `SUB_PROBE denorm=bad`, OOB `written_check=FAIL`.
- **Fixture/traffic.** `test_timing_fixture_and_traffic`: sharp changes exactly 8 rows
  and dirty fp != seed fp; reseed restores byte-identical pool/fp. Bench mock sweep
  prints `KV_SEED` match=1 for all 3 fmts (`F16 cf6e8f1a0799bbf2`, `FP8-row
  549d49ea3c4ba946`, `FP8-block 1f78eb22ad635d28`). Distinct rows match LA table:
  row 4093/4095/4095/4095; tile 2048/3073/3840/4080 (F16 bytes 4,191,232..4,193,280,
  tile 2,097,152..4,177,920; pool 4,194,304 / 2,129,920 / 2,162,688 B).
- **Budget.** Unit test pins total `83,099,656 + flush_mb*1,048,576`: 64 =
  `150,208,520` (143.2500076 MiB = 143.250 MiB rounded), 160 = `250,871,816` PASS;
  161 = `251,920,392`, 256 = `351,535,112` reject with 0 host/0 dev (flow counts).
  Mock `--flush-mb 161`/`256`: exit 1, `MEM_PREFLIGHT_ERROR`, `hipMalloc=0/0`.
  Old v1 mock `--flush-mb 161`: exit 1 after `hipMalloc=9 hipFree=9` (red).
- **Teardown.** Mock `MOCK_FAIL_FREE_AT=1`: exit 1, `HIP_TEARDOWN_ERROR during
  hipFree`, `teardown_errors=1`, `parity=PASS speed=PASS verdict=FAIL`, all 10 frees
  attempted. `MOCK_FAIL_EVDESTROY_AT=1`: exit 1, same with `hipEventDestroy`. Old v1
  mock `MOCK_FAIL_FREE_AT=1`: exit 0 `verdict=PASS` with no error (red).

## Verification (CPU 9)

- `test_flash_prefill_dsa.cpp` GCC 16.2.1 `-O2 -std=c++20 -Wall -Wextra -Werror
  -ffp-contract=off -fno-fast-math`: exit 0, stderr 0 B, `HOST_TESTS_PASS` (9.2 s).
  Clang 23 `-O1` and `-O2` `-g -fsanitize=address,undefined,leak
  -fno-sanitize-recover=all -fno-omit-frame-pointer` (`ASAN_OPTIONS=detect_leaks=1:
  halt_on_error=1`): both exit 0, stderr 0 B, stdout byte-identical to GCC (`cmp`).
  New output lines: `BUDGET_PLAN`, `TEARDOWN_GATE`, 3x `POS_GATE ... baseline=PASS
  trials=3/3_REJECT`, 3x `TIMING_FIXTURE`.
- HIP syntax: clang 23 host-only `-x hip --offload-host-only --offload-arch=gfx1151
  -Wall -Wextra -Werror` clean; ROCm amdclang 22 device-only `-O3 -DNDEBUG
  --cuda-device-only --offload-arch=gfx1151 --rocm-path=/usr` clean object.
  Mock host stub (`clang++ -O2 -x hip --offload-host-only -nogpuinc -nogpulib
  -Wall -Wextra -Werror`) clean.
- Mock-HIP full sweep `--reps 1 --warmup 0 --flush-mb 64`: 47.8 s, exit 0, stderr 0 B,
  24 `RESULT` lines all `verdict=PASS`, 78 total `verdict=PASS`, `SIZE_BUDGET
  tracked_peak_mib=143.250 cap_mib=240.000 preflight_total=150208520`,
  `BENCH_SUMMARY ... teardown_errors=0 parity=PASS speed=PASS verdict=PASS`,
  `MOCK_COUNTS hipMalloc=10 hipFree=10 evCreate=2 evDestroy=2`, fake timing
  `speedup_b1=2.00 speedup_b4=1.33 primary=B1` (synthetic, not silicon).
- CLI: `--help` exit 0; `--reps 0` exit 2 `BENCH_ARG_ERROR`. `--reps 2 --warmup 1`
  not rerun after cache change; loop covers warmup/rep rotation.

## Scans

- `find_litter.py .`: `0` candidates.
- `perf_redflag_scan.py --files` (5 files): `158` hits = 22 HIGH + 136 CHECK.
  HIGH: 2 `DEBUG_BUILD` false pos (header comment `-fno-gpu-flush-denormals-to-zero`),
  10 `BLOCKING_COPY` justified (poison/upload/download/err readback outside timed
  brackets), 10 `HOST_SYNC` justified (parity/final/event sync). CHECK: 49 `FP64`
  host only (device object has 0), 46 `LOGGING` bench/test printf, 18
  `ATOMIC_OR_VOLATILE` kernel flags/schedule fences, 13 `BARRIER_ADDED`, 3
  `KERNEL_CHECKS`, 3 `WAVE64`, 2 `ALLOC_IN_PATH`, 2 `UNROLL_OFF` (all as v1; new
  gate header 0 hits).
- `ml_redflag_scan.py --files` (5 files): `24` CHECK (23 `NAN_MASK` + 1 `SEED`) all
  deliberate nonfinite/poison/identity checks or the `KV_SEED` print; no suppression.

## Limitations / not run

No hipcc/GPU/silicon parity/timing/subnormal observation; mock timings are synthetic
(2.0/1.0/1.5 ms) and verify flow/wiring only. Fixture is 4 MiB MALL-resident pool,
not 400K context; modeled list bytes != measured DRAM traffic.
