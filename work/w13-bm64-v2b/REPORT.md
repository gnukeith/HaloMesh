# LD-DEC27: w13_bm64_v2 -> w13_bm64_v2b host-harness fix

Replaces only the host harness and test files. Device kernels, LDS schedule, spec header and upstream patch are byte-identical to v2 (`154 VGPR / 43 SGPR / 35,072 B LDS / 32 WMMA / 0 spills` unchanged by construction).

## What changed

| Finding | Fix | Location |
|---|---|---|
| LN #1 / LA #1 pre-check summed all shapes and used `+4096` | `compute_mem_plan()` = exact persistent bytes (`arena + table 55,296 + flush + sink 1,024 + d_err 4 + count 4`) + `max` single shape (M=4096 tile upper bound). Defaults: `147,037,192 + 87,499,872 = 234,537,064 B` (`223.672 MiB`), reject `>= 251,658,240 B` before `hipGetDeviceProperties` / any `hipMalloc` | `w13_bm64_v2_host.hpp:41-58`, `w13_bm64_v2_bench.hip:748-756` |
| LN #2 / LA #2 leak check ran with 5 DevBufs alive | 5 persistent owners + Phases 1-2 live in inner `{ ... }` scope in `main()`; mem stats, event destroy and `tracker.clean()` check run after scope closes | `w13_bm64_v2_bench.hip:794-902` |
| LN #3 / LA #3 `d_err` cleared per launch | `hipMemsetAsync(d_err.p, 0, ...)` hoisted once per `(m, routing)` shape before warmup; `timed_run` never clears. `final_err` catches warmup + all A/B reps via sticky device `atomicCAS(err,0,code)` | `w13_bm64_v2_bench.hip:858,863-875` |
| LA MEDIUM CLI/raw samples | `parse_u32_strict` whole-token digits with overflow check; bounds `reps [1,1000]`, `warmup [0,100]`, `flush_mb [1,128]`, `arena_experts [1,64]`; usage lists `--arena-experts`; `summarize()` copies raw samples before sorting for median/min/max, `samples_ms` stays chronological | `w13_bm64_v2_host.hpp:60-128,216-243`, `w13_bm64_v2_bench.hip:743-747,761-768` |
| LN #4 / LA #4 Clang FP contraction | `#pragma STDC FP_CONTRACT OFF` (clang only: GCC rejects it as `-Wunknown-pragmas` under `-Werror`, `volatile float prod = s * w` forces the rounding on both) + `fmaf` for `fused`, both assertions kept | `test_w13_bm64_v2.cpp:416-451` |
| LN #5 LUT 0x7e != 2^127 | `0x7e7e7e7eu` -> `0xfefefefeu`; added `scale_u8(254) == 0x1p127f`, `par.err_stock == kHmNonfinite`, `par.err_v2 == kHmNonfinite` | `test_w13_bm64_v2.cpp:287,768-783` |
| Host unit tests | New `test_w13_bm64_v2_host.cpp` (121 checks) + `hoststub/hip/hip_runtime.h` makes the full `main()` runnable on CPU | `test_w13_bm64_v2_host.cpp`, `hoststub/hip/hip_runtime.h` |

## Device invariance proof

- `cmp -s` vs v2: `w13_bm64_lds_reuse_vs_cand_c_v4b.patch` IDENTICAL, `w13_bm64_v2_spec.hpp` IDENTICAL.
- Device region `namespace w13bench {` through end of `flush_kernel`: 18,719 bytes, byte-identical (`sha256 cc31dfd4169f7da43119f973c6911dfcbfc4439e81fbb75a55ea9d608f7f03f8`). Everything before `// Host harness` matches v2 once the single added `#include "w13_bm64_v2_host.hpp"` line is removed.
- `diff -u` bench hunks: `@@ -32,6 +32,7 @@` (include only), then `@@ -491...` onward (host harness only). Zero device lines touched.

## Memory plan and leak proof (hoststub run, CPU 6)

Stub builds and runs the real `main()` from `w13_bm64_v2_bench.hip` with `-DW13_HOST_STUB -I hoststub`.

| Run | rc | Key output |
|---|---:|---|
| no args (defaults) | 0 | `props=1 mallocs=89 frees=89 launches=156`, `mem_peak_bytes=234534568` (`223.670 MiB`), `mem_current_bytes=0`, `{"correct":true}` |
| `--reps 10 --warmup 2 --flush-mb 64 --arena-experts 20` | 0 | same, plan `234,537,064 B` (bound >= actual by 2,496 B) |
| `--flush-mb 128` | 1 | plan `301,645,928 B >= 251,658,240 B`, `props=0 mallocs=0` |
| `--arena-experts 25 --flush-mb 64` | 1 | plan `254,505,064 B >= 251,658,240 B`, `props=0 mallocs=0` |
| `--reps 10x` / `--flush-mb junk` | 1 | `invalid unsigned value ...`, `props=0 mallocs=0` |
| `--bogus 1` | 1 | `unknown option '--bogus'; usage: ... [--arena-experts 1..64]` |
| `W13_STUB_REJECT_LAUNCH=12 --reps 2 --warmup 1` | 1 | `FAIL: device error after timing runs` (warmup Arm A error survives 5 clean launches) |
| `W13_STUB_REJECT_LAUNCH=15 --reps 2 --warmup 1` | 1 | `FAIL: device error after timing runs` (rep 0 Arm B error survives) |
| `--reps 20 --warmup 0` | 0 | 12/12 arms have non-monotonic chronological `samples_ms`; min/max/median match sorted copy |
| `--arena-experts 24 --flush-mb 64` | 0 | plan `250,511,464 B < limit`, fits |

Plan breakdown at defaults: arena `20 * 3,993,600 = 79,872,000`; table `384 * 144 = 55,296`; flush `67,108,864`; sink `1,024`; `d_err + count = 8`; persistent `147,037,192`; max shape M=4096 `87,499,872`; total `234,537,064` (`223.672 MiB < 240 MiB`, limit `251,658,240`, slack `17,121,176 B`).

## Verification matrix (all CPU 6)

Toolchain: g++ 16.2.1, clang++ 23.1.8. Sanitizers: `-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g`, `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`, `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`. No `-ffp-contract=off` anywhere.

| Build | standalone | cand-c-v4b-cross upstream | spellbreak-c-v2-cross upstream |
|---|---:|---:|---:|
| g++ `-O2 -Wall -Wextra -Werror` | 34,311 / 0 | 190,463 / 0 | 190,463 / 0 |
| clang++ `-O1` ASan+UBSan | 34,311 / 0 | 190,463 / 0 | 190,463 / 0 |
| clang++ `-O2` ASan+UBSan | 34,311 / 0 | 190,463 / 0 | 190,463 / 0 |

Host harness tests (`test_w13_bm64_v2_host.cpp`): g++ `-O2` 121/0; clang++ `-O1` ASan+UBSan 121/0; clang++ `-O2` ASan+UBSan 121/0.

Syntax/type checks:
- `clang++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror -DW13_HOST_STUB -I hoststub -x c++ w13_bm64_v2_bench.hip` -> 0.
- `clang++ -x hip --cuda-host-only -fsyntax-only --offload-arch=gfx1151 -std=c++20 -O2 -Wall -Wextra -Werror w13_bm64_v2_bench.hip` -> 0.
- `g++ -std=c++20 -O2 -Wall -Wextra -Werror -DW13_HOST_STUB -I . -I hoststub bench_host_tu.cpp` (exact bench host harness: lines 46-161 scalar helpers + flush_kernel + full host section, regenerated from the file) builds and runs: rc 0, `mem_peak=234534568`, `mem_current=0`, `correct:true`.
- g++ cannot parse Clang's `ext_vector_type` device aliases in v2 lines 205-209, so full-file g++ check is not applicable; clang full-file + g++ host-TU cover it.
- Input v2 dir `sha256sum -c SHA256SUMS`: 5/5 OK. `git status --short`: `?? work/` only.

## Red -> Green evidence

| Proof | Red (before/mutation) | Green (current) |
|---|---|---|
| Baseline clang `-O1` ASan+UBSan on v2 test | `FAIL :443 fused != separate`, `FAIL :445 separate == 0.0f`, `2 failures`, rc 1 | `34311 checks, 0 failures`, rc 0 |
| Scale 254 LUT: add `err == kHmNonfinite` while still `0x7e` | `FAIL :777/:778`, `TOTAL 2 failures` (0x7e = 0.5, no overflow) | `0xfefefefe` -> `34311 checks, 0 failures`; `scale_u8(254) == 0x1p127f` asserted |
| M1 `max_shape -> sum` | host test `def.total == 234537064` etc 6 FAIL; stub defaults fail `300167848 B >= 240 MiB` | 121/0; stub `correct:true` |
| M2 old `+4096` persistent | host test `def.persistent == 147037192` + 4 FAIL (total `234484832`) | 121/0 |
| M3 leak check inside scope | stub default rc 1 `memory leak detected` | stub default rc 0 `mem_current_bytes:0`, `correct:true` |
| M4 `d_err` clear moved into `timed_run` | stub `REJECT_LAUNCH=12` rc 0 `correct:true` (bug hidden) | rc 1 `device error after timing runs` |
| M5 `strtoul` parser | test rejects `10x/junk/-1/+1/spaces/overflow` 12 FAIL; stub `--reps 10x` rc 0 | test 121/0; stub `--reps 10x` rc 1 |
| M6 `summarize` sorts `st.samples` | `odd.samples == raw`, `even.samples == raw` FAIL | chronological preserved, `121 checks, 0 failures` |

## Slowdown / litter scans

- `perf_redflag_scan.py --files` (7 files): 67 hits = 19 HIGH (17 `BLOCKING_COPY` + 2 `HOST_SYNC`), 48 CHECK. All Justified: bench setup/parity/memcpy, event sync, stub `hipMemcpy/Memset/EventSynchronize`; host fprintf/printf reporting; `hipMalloc/hipFree` in tracker hooks; cold-path `atomicCAS` first-error; spec CPU barrier/atomic model; `FP64_IN_KERNEL` x3 are host FLOPs/MiB (device region unchanged, 0 FP64).
- `ml_redflag_scan.py --files`: 9 hits = 2 HIGH (`MOCK_IN_PIPELINE` stubbed HIP header + stub launch comment; test-only stub, real path is `#else` HIP launch), 7 CHECK `NAN_MASK` (fail-closed `!isfinite` rejection / finite-domain filter in tests, same as v2).
- `find_litter.py`: 2 candidates, both justified: versioned test filename `test_w13_bm64_v2.cpp`, and v2's arithmetic explanation at lines 608-609 (not disabled code). No scratch files/binaries left in repo.

## SHA-256

| File | Bytes | SHA-256 |
|---|---:|---|
| `w13_bm64_lds_reuse_vs_cand_c_v4b.patch` | 11,556 | `952e070361f548ee388017127ee2eeb6c532d1543649a9899e11fd6f466248ec` |
| `w13_bm64_v2_spec.hpp` | 41,510 | `5dd2f0c436471a3ee706d2722d0ce7148c1a6258c3a095f5071bdf15e7f21fd4` |
| `w13_bm64_v2_bench.hip` | 39,389 | `2abfe7b9953f3ffc23a46883ea619dc01f0cda69d63132d0e2aee318511b3f9f` |
| `w13_bm64_v2_host.hpp` | 8,975 | `a06db0fba5dd7f684aa3cce8d7ce0e83be97707a28adbe25e539bcccc64b359c` |
| `test_w13_bm64_v2.cpp` | 33,167 | `905b9c53d16e8a39d342ff712fae2af142b044e7c493f666f93158e704eefca0` |
| `test_w13_bm64_v2_host.cpp` | 12,434 | `a4be08c10166b02fd92faac7b490b6a2d2f76df393e2a22af8594a951d269377` |
| `hoststub/hip/hip_runtime.h` | 4,759 | `826036e50e4e134c673457832a06080fcf2dc2b4018e42cc5cc970f8199095f3` |
| `REPORT.md` | this file | (self-reference omitted) |

## Not done (containment)

No `hipcc`, `ssh`, `scp`, `cargo`, GPU execution, or `hw-runs/` access. Binaries were built only with host g++/clang++; real `gfx1151` rebuild and silicon ABBA remain the next gate. `w13_bm64_v2_bench.hip` still needs the same `hipcc --offload-arch=gfx1151 -std=c++20 -O3` rebuild alongside `w13_bm64_v2_host.hpp` in the same directory.
