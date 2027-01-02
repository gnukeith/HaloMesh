# Stage 4 Independent Pre-Deploy Review (Reviewer A: an independent reviewer)

- **Task ID:** `LN-REV-MICRO23`
- **Target:** Track 3 `flash_prefill_dsa_wmma` (`LD-DEC29`, Mistral 5 Flash 400K Prefill Sparse Attention WMMA, `gfx1151`)
- **Locked Target Dir:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/flash_prefill_dsa_wmma/`
- **Verdict:** **APPROVE**
- **Approved Silicon CLI Command (from target `REPORT.md`):**
  ```sh
  ./flash_prefill_dsa_bench --reps 10 --warmup 2 --flush-mb 64
  ```
- **Containment:** All shell commands pinned to CPU 4 (`taskset -c 4`); zero edits to tracked repo files, global configs/skills, or locked target directory; zero `hipcc`/`ssh`/`scp`/`cargo`/GPU/`hw-runs/` execution; all `llvm-objdump` and `audit_isa.py` work ran solely on `/tmp/rev-micro23-a`, which was deleted and verified absent (`TMP_ABSENT_OK`).

## What This Change Does

`flash_prefill_dsa_wmma` adds a standalone `gfx1151` (RDNA 3.5, wave32) sparse-attention prefill microbenchmark and parity suite for Mistral 5 Flash geometry (`H=32` heads/rank, `D=256`, `K=2048` selected sparse KV rows per query token, shared K/V row across all 32 heads). It pairs a scalar/DPP reference kernel (Arm A, matching `dsa_m4_splitk` lane reduction order) against a 2-wave F16 WMMA kernel (Arm B, supporting `S=1` and `S=4` split-K with deterministic left-fold merge) across three KV row formats (`F16`, `FP8<256>`, `FP8<128>`) and two index modes (`row` and 16-row `tile`).

| File | Role | Audit Status |
|---|---|---|
| `flash_prefill_dsa_spec.hpp` | Geometry, `F16`/`FP8<256>`/`FP8<128>` layouts, `half`/`e4m3`/`f32_to_f16_bits`, deterministic `splitk_exp`/`splitk_step`/`splitk_join`, Arm A/B host emulators, FP32/FP64 refs, fixtures, strict `parse_u32_strict` | PASS |
| `flash_prefill_dsa_gfx1151.hip` | 6 WMMA kernels (`{F16,FP8<256>,FP8<128>} x {row,tile}`), 3 DPP kernels, deterministic `merge` kernel, host launchers | PASS |
| `flash_prefill_dsa_bench.hip` | CLI parser, `< 240 MiB` `MemTracker` + RAII buffers, `bench_flush_kernel`, positive/sharp/negative/subnormal parity suite, interleaved A/B1/B4 timing | PASS |
| `test_flash_prefill_dsa.cpp` | Exhaustive host conversion tests, `splitk_exp` error bounds, DPP tree checks, family/tail/split/sharp/negative CPU tests | PASS |
| `flash_prefill_dsa_bench` | Cross-compiled `x86-64` PIE host + embedded `gfx1151` code object (11 kernels) | PASS |

## 1. Integrity: Checksums and Permissions (START == END == PINNED)

Verified `sha256sum -c SHA256SUMS` (`5/5 OK`), file modes (`0555` binary, `0444` sources/docs), and exact SHA-256 equality at both start and end of review:

| File | Mode | Pinned / Start / End SHA-256 | Match |
|---|---|---|---|
| `flash_prefill_dsa_bench` | `0555` | `b8a13d2aa88c4b21265a90d0220a315f844522c352640a3548c29c1881586ea8` | OK |
| `flash_prefill_dsa_spec.hpp` | `0444` | `48904f908f4d04abbbdb86d19f8ca379ca176faca10181041e06418e184e32ed` | OK |
| `flash_prefill_dsa_gfx1151.hip` | `0444` | `8a6375e1eca36fef5f817993a81a21803266f89aebc0a64876c50facba311cc4` | OK |
| `flash_prefill_dsa_bench.hip` | `0444` | `c15a39a19f162d713cb588784805a3fe68d384a2baea5eab6f3eeb8251fa2d64` | OK |
| `test_flash_prefill_dsa.cpp` | `0444` | `d023ecbd8a498333ca3d220c12a944bbde5403c96e8c395ca36b00b4e94b8349` | OK |

Cross-check against sibling `dsa_m4_splitk/dsa_m4_splitk_spec.hpp` confirmed byte-for-byte row layout parity (`F16=1024 B`, `FP8<256>=520 B`, `FP8<128>=528 B`, `State=1032 B`), identical `kScoreScale = 0x1p-4f`, and identical `splitk_exp` constants.

## 2. Device ISA, `.kd` Descriptors, Softmax Contraction, Barriers, and Fail-Closed Audit

Ran `audit_isa.py -v gfx1151` and `/usr/lib64/rocm/llvm/bin/llvm-objdump --offloading` + `-d --mcpu=gfx1151` strictly inside `/tmp/rev-micro23-a/work_disasm`:

- **`audit_isa.py -v gfx1151`:** Passed with `{'kernels': 11, 'images': 1, 'wmma': 54, 'bpermute': 0, 'bfi': 0}`, `wave32`, zero spills, zero scratch (`scratch_*`), and zero FP64 (`_f64`).
- **All 11 AMDHSA `.kd` descriptors (`.rodata` `0x2c0 = 11 * 64 B`):** Every descriptor decoded to:
  - `float_mode = 0xf0` (`round32=0`, `round16_64=0`, `denorm32=3`, `denorm16_64=3`)
  - `ieee=1`, `dx10_clamp=1`, `wgp=1`, `mem_ord=1`, `fwd_prog=1`
  - `kernel_code_properties = 0x0408` (`wave32=1`, `priv_en=0`), `private_segment_fixed_size = 0`

| Kernel | VGPR | SGPR | LDS (B) | WMMA | Barriers | Traps | `ds_store_b16` | `ds_rmw` | `fma_kScoreScale` | `sub_f32` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `merge_kernel` | 12 | 23 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 1 (`s_sub_f32`) |
| `bench_flush_kernel` | 7 | 14 | 1,024 | 0 | 9 | 0 | 0 | 0 | 0 | 0 |
| `dpp_kernel<F16>` | 65 | 23 | 16,388 | 0 | 3 | 1 | 0 | 0 | 0 | 1 (`v_sub_f32`) |
| `dpp_kernel<FP8<256>>` | 65 | 25 | 16,388 | 0 | 3 | 1 | 0 | 0 | 0 | 1 (`v_sub_f32`) |
| `dpp_kernel<FP8<128>>` | 65 | 25 | 16,388 | 0 | 3 | 1 | 0 | 0 | 0 | 1 (`v_sub_f32`) |
| `wmma_kernel<F16,{true,false}>` (x2) | 136 | 39 | 16,964 | 9 ea | 8 ea | 1 ea | 23 ea | 0 | 0 | 4 ea (`v_sub_f32`) |
| `wmma_kernel<FP8<256>,{true,false}>` (x2) | 141 | 41 | 16,964 | 9 ea | 8 ea | 1 ea | 23 ea | 0 | 0 | 4 ea (`v_sub_f32`) |
| `wmma_kernel<FP8<128>,{true,false}>` (x2) | 143 | 41 | 16,964 | 9 ea | 8 ea | 1 ea | 23 ea | 0 | 0 | 4 ea (`v_sub_f32`) |

### Key Device-Side Proofs from Disassembly

1. **Zero `v_fma_f32` contraction in softmax subtraction or score scaling:**
   - In all 6 WMMA kernels (`wmma<F16, false>` verified at `0xFD20..0xFD94`, `0xFE74`, `0xFF88`), `sc[j] * 0x1p-4f + 0.0f` lowers to separate `v_dual_mul_f32` / `v_mul_f32_e32` (`0x3d800000`) and `v_dual_add_f32 0, ...`, and both `mx[j] - newmax` (`0xFE74`) and `sj - newmax` (`0xFF88`) emit explicit `v_sub_f32_e32`.
   - In all 3 DPP kernels (`dpp<F16>` at `0x7DEC`, `0x7E04`, `0x7E30`), score scaling and `s - next_max` emit separate `v_mul_f32_e32`, `v_add_f32_e32`, and `v_sub_f32_e32`.
   - In `merge_kernel` (`0x6D28`), `a.max - b.max` emits `s_sub_f32`.
   - Every FMA in the entire code object is accounted for: explicit `__builtin_fmaf` inside `splitk_exp`, `lsum` update, `splitk_combine`, DPP dot, and correctly-rounded FP32 divide (`-fhip-fp32-correctly-rounded-divide-sqrt`).
2. **Uniform `s_barrier` CFG and zero LDS races (`16,964 B` LDS):**
   - `wmma_kernel` LDS budget: `s_q` (8,192 B) + `s_buf` K/V union (8,192 B) + `s_p` (512 B) + `s_alpha` (64 B) + `s_bad` (4 B) = `16,964 B`.
   - All 8 `s_barrier` sites in `wmma<F16, false>` were traced in machine code: (1) `0xEE68` after `s_bad` write, (2) `0xF204` after Q staging, (3) `0xFAC4` Barrier A after `load_k_block`, (4) `0xFAE0` Barrier B for wave 1 only (`v_cmp_lt_u32_e32 vcc_lo, 31, v0` at `0xF310` partitions wave 0 vs wave 1 cleanly), (5) `0xFB68` Barrier B for wave 0 only after its 16-step QK WMMA loop, (6) `0xF5D8` Barrier C after both waves reconverge at `+0x17a8`/`+0x1840` to run `load_v_block`, (7) `0xF818` Barrier D after PV WMMA, and (8) `0x132FC` in the `S==1` epilogue after wave 0 stores `1.0f / lsum[j]` into `s_alpha`.
   - Between Barrier B and Barrier C, wave 0 runs softmax (touching only registers, `list`, `s_p`, `s_alpha`; never `s_buf`), then joins wave 1 in `load_v_block`. Wave 0 writes even keys (`0,2,...,14`) and wave 1 writes odd keys (`1,3,...,15`) to disjoint halfwords of `s_buf` using native `ds_store_b16` (0 LDS RMW instructions).
   - `dpp_kernel` has 3 uniform barriers (`s_bad`, tile load, tile compute); `bench_flush_kernel` has 9 uniform barriers (initial + 8 unrolled reduction halves); `merge_kernel` has 0 barriers and no LDS.
3. **WMMA fragment layout and DPP 16-lane reduction math:**
   - Verified `v_wmma_f32_16x16x16_f16` wave32 mapping: `A[m,k]` duplicated across lanes `0..15` and `16..31`, `B[k,n]` duplicated across lanes `0..15` and `16..31`, output `D[2*j + half, l16]` matches both QK (`head = 2*j + half`, `key = l16`) and PV (`head = 2*j + half`, `dim = (wave*8 + t)*16 + l16`).
   - All `v_add_f32_dpp` and `v_max_f32_dpp` trees (`row_ror:8`, `quad_perm:[1,0,3,2]`, `quad_perm:[2,3,0,1]`, `row_ror:4`) operate strictly within each 16-lane half-wave without cross-head bleed.
4. **Deterministic left-fold split-K (`S=4`) merge:**
   - `split_block_bounds` partitions `ceil(n/16)` 16-key blocks deterministically across `[0, S)`. Empty splits emit identity `{-inf, 0.0f}`.
   - `merge_kernel` folds `r = 0..S-1` sequentially via `splitk_join`/`splitk_combine`, skipping identity splits, setting `invalid` on corrupt/nonfinite split states, `empty` when no valid keys exist (zero-filling output), and `nonfinite` if any accumulated/normalized output is non-finite.
5. **OOB index, NaN/Inf, FP8 bad scale, and launch-shape fail-closed handling:**
   - All kernels enforce `warpSize == 32`, `blockDim`, and `gridDim` via `s_trap 2` on mismatch.
   - `M < 1 || S < 1 || n < 0 || n > K || rows < 0` exits early with `atomicOr(error, invalid)` via uniform `s_bad`.
   - `p < 0 || p >= rows` (with `p != -1`) never dereferences `kv[p]`, flags `invalid`, and masks the key out of softmax and PV.
   - Non-finite scores in WMMA set `lsum[j] = qNaN`, `a_j = 1.0f`, `p_j = 0.0f`; FP8 scales `<= 0` or `>= +Inf` / NaN emit `0x7e00u` (F16 qNaN); final outputs check `!finite_bits` and flag `nonfinite`.

## 3. Host `main()` Disassembly, Harness Safety, and Binary Hygiene

Disassembled `main`, `DevBuf<float>::alloc`, `HostBuf<float>::alloc`, `run_format<F16>`, and `run_positive_parity<F16>` from `/tmp/rev-micro23-a/flash_prefill_dsa_bench`:

- **Strict CLI parser (`0x42a81..0x42c08`):** Defaults `reps=10`, `warmup=2`, `flush_mb=64`. Accepts only `--help`/`-h`, `--reps` (`1..1000`), `--warmup` (`0..1000`), `--flush-mb` (`0..256`). Rejects null/empty/non-digit/overflow/out-of-range/unknown/missing values via `arg_error` (`exit(2)`).
- **Pre-alloc `< 240 MiB` budget before every allocation (`0x42ce6..0x43022`, `0x4ec04..0x4ec47`, `0x4e678..0x4e6b4`):** `MemTracker` initialized to `0x0f000000` (240 MiB). Every host `new(nothrow)` and device `hipMalloc` checks `bytes >= limit || cur > limit - bytes` BEFORE allocating, rolls back `mem.cur` on alloc failure, and branches immediately to cleanup (`~DevBuffers`, `~HostBuffers`, `return 1`) with zero unchecked failed-alloc dereferences. Calculated peak at default `--flush-mb 64`: `42.125 MiB` host + `101.125 MiB + 8 B` device = `143.250 MiB`.
- **Inner scope destructors BEFORE leak check (`0x43177..0x431c2`):** `hipEventDestroy` (`ev_e`, `ev_s`), `DevBuffers::~DevBuffers()`, and `HostBuffers::~HostBuffers()` execute before `movq 0x20(%rsp), %rdx; testq %rdx, %rdx` (`mem.cur != 0` -> `MEM_LEAK`).
- **Sticky `d_err` hoisted before warmup (`0x453c8..0x45dc7`):** `hipMemset(d.err.p, 0, 4)` executes once before the warmup loop, never inside timed reps, and is read after warmup (`0x45b3d`) and after reps (`0x45dc7`).
- **Distinct A/B/S/state poisons (`0x4f3a4..0x4f56e`):** `out_a = 0x55`, `out_b = 0x33`, `out_s = 0x66`, `states = 0x77`.
- **Binary hygiene:**
  - `file`: `ELF 64-bit LSB pie executable, x86-64, dynamically linked`
  - `readelf -d` / `ldd`: 5 standard `DT_NEEDED` libraries (`libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`), zero `RPATH`/`RUNPATH`.
  - `strings -a`: `0` `user`, `0` `/home/`, `0` `/tmp/`, `0` private IPs/secrets (`ZERO_SENSITIVE_STRINGS`).
  - Source privacy scan across all 4 source files + `REPORT.md`: `0` hits.

## 4. CPU Host Tests and Sanitizer Runs

Compiled and ran `/tmp/rev-micro23-a/test_flash_prefill_dsa.cpp` on CPU 4:

| Build | Compiler & Flags | Exit | Stderr | Stdout Parity | Key Calibration Lines |
|---|---|---:|---:|---|---|
| GCC Release | `g++ 16.2.1 -O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math` | 0 | 0 B | Baseline | `CAL_EXP max_rel=7.463e-08 max_ulp=1`; `F16 max_B_A=3.335e-05`; `FP8-row 8.102e-06`; `FP8-block 9.296e-06`; `SHARP 0.000e+00`; `HOST_TESTS_PASS` |
| Clang `-O1` San | `clang++ 23.1.8 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all` (`detect_leaks=1`) | 0 | 0 B | Byte-identical (`cmp`) | `HOST_TESTS_PASS` |
| Clang `-O2` San | `clang++ 23.1.8 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all` (`detect_leaks=1`) | 0 | 0 B | Byte-identical (`cmp`) | `HOST_TESTS_PASS` |

## 5. Red-Flag and Litter Scans

- **`find_litter.py` (4 source files):** `0` candidates.
- **`perf_redflag_scan.py --files` (4 source files): 147 hits (23 HIGH, 124 CHECK) - all triaged:**
  - `DEBUG_BUILD` (2 HIGH, `flash_prefill_dsa_bench.hip:6,12`): **False positive** - regex matched `-fno-gpu-flush-denormals-to-zero` inside header build comments; actual binary is compiled `-O3 -DNDEBUG`.
  - `BLOCKING_COPY` (11 HIGH, `flash_prefill_dsa_bench.hip:254..994`): **Justified** - benchmark setup, buffer poisoning, error flag clear/readback, and parity upload/download strictly outside timed GPU event brackets.
  - `HOST_SYNC` (10 HIGH, `flash_prefill_dsa_bench.hip:377..1005`): **Justified** - parity syncs, warmup/rep/final syncs, and post-launch `hipEventSynchronize` outside `ev_s..ev_e` timing window.
  - `FP64_IN_KERNEL` (49 CHECK): **False positive** - host `double` statistics, FP64 reference, and `printf` in bench/spec; device `.text` contains `0` FP64 instructions.
  - `LOGGING_IN_PATH` (34 CHECK): **False positive** - host CLI/bench/test `printf`/`fprintf` only.
  - `ATOMIC_OR_VOLATILE` (18 CHECK): **Justified** - cold-path device error-flag `atomicOr`, flush sink `atomicXor`, and `asm volatile("" : "+v"(acc[t]))` register scheduling fence keeping 0 spills.
  - `BARRIER_ADDED` (13 CHECK): **Justified** - required CTA pipeline barriers in WMMA/DPP/flush kernels.
  - `WAVE64` (3 CHECK): **False positive** - `-mno-wavefrontsize64` compiler flag comments and `#error` guard.
  - `KERNEL_CHECKS` (3 CHECK): **False positive** - launch-geometry `s_trap` guards at kernel entry.
  - `ALLOC_IN_PATH` (2 CHECK): **False positive** - one-time pre-allocation in `HostBuf`/`DevBuf`.
  - `UNROLL_OFF` (2 CHECK): **Justified** - `#pragma unroll 1` on Q-stage and QK loops prevents VGPR spill (136-143 VGPR, 0 scratch).
- **`ml_redflag_scan.py --files` (4 source files): 14 CHECK (`NAN_MASK`) - all triaged:**
  - **False positive / Justified**: explicit NaN/Inf detection and verification checks in `compare_arrays`, `count_nonfinite`, `serial_ref_fp64`, and `test_flash_prefill_dsa.cpp` (zero silent NaN masking or row dropping).

## 6. Findings Summary

### Blocking
None.

### Should Fix / Non-Blocking Observations (Informational for Silicon Analysis)
1. **`flash_prefill_dsa_bench.hip:45, 911` (MALL-resident KV table vs `b1_dram_gbps` accounting):** `kKvRows = 4096` caps the backing KV table to 4 MiB (`F16`) / 2.03-2.06 MiB (`FP8`) to fit the 240 MiB memory cap. Although `flush_mb=64` clears the 32 MiB MALL before every launch, `kv_unique = nlists * n * sizeof(Row)` counts up to 256 MiB in `row` mode at `M=128`, whereas tokens reuse the same 4 MiB table inside MALL. On silicon, interpret `b1_dram_gbps` at large `M` in `row` mode as effective L2/MALL-assisted bandwidth rather than cold DRAM bandwidth.
2. **`flash_prefill_dsa_bench.hip:477` (`out_b` poison magnitude):** `0x33` produces `4.172e-8f`, which is close to zero compared to `0x55` (`1.47e13f`) and `0x66` (`2.72e23f`). Normal and sharp-peak fixtures (`V in [1..7]`) plus the OOB bit-inequality check still detect unwritten outputs, though a larger byte pattern (like `0x5a` or `0x44`) would fail louder on near-zero outputs in future revisions.
3. **`flash_prefill_dsa_bench.hip:494-496, 552` (`compare_arrays` nonfinite count):** `gates` verifies `err_a == 0 && err_b1 == 0 && err_b4 == 0 && nf_b1 == 0`. Explicitly asserting `dab.nonfinite == 0 && db41.nonfinite == 0` would remove reliance on device error-flag reporting for `out_a` and `out_s`.
4. **`flash_prefill_dsa_gfx1151.hip:459` (`launch_wmma` null guard):** Rejects `M <= 0 || S < 1` but does not check `S > 1 && states == nullptr` at the launcher boundary (safe in this benchmark since all `S=4` calls pass `d.states.p`).

## 7. Verification Scope & Limitations

- **Verified in this session:** Checksums, permissions, offline `gfx1151` ISA + `.kd` + disassembly across all 11 kernels, host `main()` and harness disassembly, binary hygiene, red-flag and litter scans, and CPU tests under GCC 16.2.1 (`-O2 -Werror`) and Clang 23.1.8 (`-O1`/`-O2` ASan+UBSan+LSan).
- **Not verified here (by containment):** Real-silicon `gfx1151` execution, timing, and live F16 WMMA subnormal behavior (`SUB_PROBE`). The binary is cleared for controlled silicon testing using the approved CLI command above.
