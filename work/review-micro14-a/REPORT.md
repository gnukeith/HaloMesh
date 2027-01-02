# Independent Stage 4 Pre-Deploy Review: `w1_relu2_fused_v3_bench` (`LD-DEC18`)

- **Task ID:** `LN-REV-MICRO14`
[Local workflow details omitted.]
- **Target Artifact:** `w1_relu2_fused_v3_bench` and source bundle (`w1_relu2_fused_v3_spec.hpp`, `w1_relu2_fused_v3_gfx1151.hip`, `w1_relu2_fused_v3_bench.hip`, `test_w1_relu2_fused_v3.cpp`)
- **Review Date:** 2026-12-30
- **Verdict:** **APPROVE** (zero Blocking, Critical, High, or Medium findings; safe for isolated `framework-3` silicon parity and AB/BA benchmark execution)

---

## What this change does

`w1_relu2_fused_v3` replaces the branchless integer E2M1 nibble decoder in `v2` with a 2 KiB read-only LDS byte-pair lookup table (`256 x float2`). Each CTA initializes all 256 byte-pair entries once before a workgroup barrier (`__syncthreads()`), then each wave reads two exact FP32 E2M1 values per `ds_load_b64`, applies the exact power-of-two UE8M0 scale multiply for scales `1..252`, and keeps the strict ascending-`k` FP32 FMA chain, activation (`relu(16 * tanh(y / 16))^2`), wave32 ballot masks, and slow-path error semantics unchanged. The benchmark binary pairs an embedded `v2` fused baseline (Arm A) against `v3` fused (Arm B) and `v3` unfused + standalone bitmask builder under cold-cache AB/BA timing and poisoned-output bit-exact parity checks.

## Changes and why

| File | What it provides | Why |
|---|---|---|
| `w1_relu2_fused_v3_spec.hpp` | Geometry constants, `w1_e2m1_valu_bits`, `w1_e2m1_pair_from_byte`, `kLutEntries = 256`, `kLutBytes = 2048`, deterministic FP32 `tanh`/`relu2`, validators, and host reference | Shared single source of truth for bit-exact host and device E2M1/UE8M0 decoding and activation math |
| `w1_relu2_fused_v3_gfx1151.hip` | Wave32 fused and unfused `v3` kernels with 2 KiB LDS table init + `ds_load_b64` fast path, unchanged slow path, and standalone bitmask builder | Cuts CT=1 block VALU issue pressure (`270 -> 86` slots) while keeping 100% bit-exact parity with `v2` |
| `w1_relu2_fused_v3_bench.hip` | Embedded `v2` baseline, cold-cache AB/BA timing harness, output poisoning, saturating diff counters, CLI parser, and `< 200 MiB` memory cap | Honest paired A/B silicon gate on identical buffers with L2/MALL eviction before every timed launch |
| `test_w1_relu2_fused_v3.cpp` | Exhaustive host verification suite (4096 pairs, 256x252 LUT proof, specials, negative controls, v3 fast/slow emulation, Flash geometry) | Proves exact arithmetic, layout, route, and launch contracts on CPU before touching target silicon |
| `w1_relu2_fused_v3_bench` | Cross-compiled `gfx1151` wave32 PIE benchmark executable | Pre-built artifact locked `0555` for direct execution on `framework-3` (zero compiling on compute nodes) |

## Verdict

**APPROVE** for isolated execution on `framework-3` using the exact safe CLI command below. All six required Stage 2/3/4 verification gates passed with zero drift, zero ISA violations, zero UB/ASan findings, zero binary hygiene leaks, and verified bit-exactness across all 256 packed byte pairs and all 256 UE8M0 scales. Two minor non-blocking notes are listed under Nits below.

**Not verified here (per containment):** Live GPU silicon parity and AB/BA timing on `framework-3`. Running the binary on `framework-3` is the next gate; every `RESULT` and `SPECIAL` line must report `verdict=PASS` and exit code `0` before promoting `v3` over `v2`.

---

## Exact Safe CLI Command for `framework-3`

After deploying the locked artifact to an isolated working directory on `framework-3` (never compiling on the compute node), verify the SHA-256 digest first and run with the default 64 MiB MALL/L2 flush (`~135.1 MiB` total explicit GPU + host allocation, well below the `200 MiB` ceiling):

```bash
sha256sum -c <<< "7c888c262e09f658fd50258d28bf17b4b4ccf9e24a2afd887122c26449c5b67f  ./w1_relu2_fused_v3_bench" && \
./w1_relu2_fused_v3_bench --reps 10 --warmup 2 --flush-mb 64
```

**Expected acceptance criteria on silicon:**
- Exit code `0`.
- `BENCH_DEVICE arch=gfx1151... N=2400 K=1536 NG=75 G=48 arena=36 flush_mb=64 reps=10 warmup=2`.
- 8 `RESULT` lines (`M=4 U=36` and `M=1 U=10` across `s in {0.00, 0.70, 0.85, 0.90}`) with all `mid_diffs=0/0/0`, `active_diffs=0/0/0`, `force_diffs=0/0/0`, `mask_diffs=0/0/0`, `v2v3_diffs=0/0/0/0`, `uf_v3_diffs=0/0/0/0`, `err_oracle=0 err_v2=0 err_v3=0 err_unfused=0`, `speed_ok=1`, and `verdict=PASS`.
- 2 `SPECIAL` lines (`M=4 U=36`, `M=1 U=10`) with `err_oracle=0x0e err_v2=0x0e err_v3=0x0e err_unfused=0x0e err_bits_ok=1`, all diff counters `0`, and `verdict=PASS`.
- `SWEEP_END parity_points=10 parity=PASS size_budget_gpu_mib=195.66 size_budget_host_mib=3.52 size_budget_total_mib=199.18`.
- Do not run with `--flush-mb 0` for cold-cache claims; `--flush-mb 64` (2x the 32 MiB MALL) is required to evict L2 + MALL before every timed launch.

---

## Stage 2 / 3 / 4 Verification Evidence

### 1. Start == End == Pinned SHA-256 & File Mode Verification

Checked at review start and re-checked after all `/tmp/rev-micro14*` temporary copies were removed:

| File | Mode | Size (B) | Pinned == Start == End SHA-256 | Match |
|---|---:|---:|---|---|
| target directory | `0555` (`dr-xr-xr-x`) | 318 | read-only directory locked | PASS |
| `w1_relu2_fused_v3_bench` | `0555` (`-r-xr-xr-x`) | 165,480 | `7c888c262e09f658fd50258d28bf17b4b4ccf9e24a2afd887122c26449c5b67f` | PASS |
| `w1_relu2_fused_v3_spec.hpp` | `0444` (`-r--r--r--`) | 38,215 | `1febf7e58a60c951ea402fe3086e61c919e71ae65bc35812dad88c66125bef64` | PASS |
| `w1_relu2_fused_v3_gfx1151.hip` | `0444` (`-r--r--r--`) | 29,253 | `d6cd30c28fea815a8cb1e9672eb6c350bb1330e30c78589d93a5281f357093d7` | PASS |
| `w1_relu2_fused_v3_bench.hip` | `0444` (`-r--r--r--`) | 64,534 | `b6ed12f898341809a8b6bdf013f513e8df6f02b857d03c1324a325f0d92ceb42` | PASS |
| `test_w1_relu2_fused_v3.cpp` | `0444` (`-r--r--r--`) | 55,309 | `819d064322e1b49f223567c2e76d469c866c12c69a650943ebcf51a2947aef29` | PASS |

`sha256sum -c SHA256SUMS` reported `OK` for all 5 files at end. Zero drift.

### 2. Independent ISA Audit & `.kd` Metadata Verification (`/tmp` copy)

Ran `audit_isa.py -v gfx1151` on `/tmp/rev-micro14/w1_relu2_fused_v3_bench` with `/usr/lib64/rocm/llvm/bin` on `PATH`, then diffed directly against `audit.log`:

- **`diff -u audit.log my_audit.log`:** `0` bytes difference (`EXACT_DIFF_ZERO`).
- **Summary:** `5` kernels, `1` `gfx1151` image, `wave32`, `0` VGPR spills, `0` SGPR spills, `0` private scratch bytes, `0` FP64 instructions, `0` `ds_bpermute`, `0` `ds_permute`, `0` `flat_` instructions, `0` `v_rcp_f32` instructions (`__fdiv_rn` lowers to full IEEE correctly-rounded `v_div_scale_f32` / `v_div_fmas_f32` / `v_div_fixup_f32`).

Decoded all five 64-byte `amdhsa_kernel_descriptor_t` (`.kd`) structs directly from the extracted `gfx1151` offload bundle:

| Kernel | VGPR | SGPR | LDS (B) | Private (B) | `FLOAT_ROUND_MODE_32` | `FLOAT_DENORM_MODE_32` | `IEEE_MODE` | `WAVEFRONT_SIZE32` | `ds_store_b64` / `s_barrier` / `ds_load_b64` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `w1_relu2_fused_v3_kernel` | 39 | 96 | 2048 | 0 | 0 (RN) | 3 (IEEE, no FTZ) | 1 | 1 | 2 / 1 / 28 |
| `w1_relu2_unfused_v3_kernel` | 39 | 87 | 2048 | 0 | 0 (RN) | 3 (IEEE, no FTZ) | 1 | 1 | 2 / 1 / 28 |
| `w1_bitmask_build_v3_kernel` | 22 | 32 | 0 | 0 | 0 (RN) | 3 (IEEE, no FTZ) | 1 | 1 | 0 / 0 / 0 |
| `v2base::v2_fused_baseline_kernel` | 42 | 96 | 0 | 0 | 0 (RN) | 3 (IEEE, no FTZ) | 1 | 1 | 0 / 0 / 0 |
| `w1_flush_kernel` | 6 | 9 | 0 | 0 | 0 (RN) | 3 (IEEE, no FTZ) | 1 | 1 | 0 / 0 / 0 |

All five kernels also have `FLOAT_DENORM_MODE_16_64=3`, `DX10_CLAMP=1`, `WGP_MODE=1`, `MEM_ORDERED=1`, `FWD_PROGRESS=1`.

### 3. Mathematical & Bit-Exactness Audit of the 2 KiB LDS Byte-Pair E2M1 Table

- **Independent exact-rational Python proof (`fractions.Fraction` + IEEE binary32):**
  - Verified all `256` packed byte values (`low nibble = even k`, `high nibble = odd k`) against OCP MXFP4 E2M1 values `{0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}` with canonical nibble `0x0` and `0x8` -> `+0.0f` (`0x00000000`).
  - Verified all `256 bytes x 252 fast scales (1..252) x 2 nibbles = 129,024` fast-path decodes match `w1_weight_bits` bit-for-bit, produce `0` error flags, and equal the exact rational product `E2M1 * 2^(sc - 127)` (including scale `1` subnormal `0.5 * 2^-126 = 2^-127 = 0x00400000`, which stays exact because `FLOAT_DENORM_MODE_32=3`, and scale `252` max finite `6.0 * 2^125 < FLT_MAX`).
  - Verified all `4 slow scales {0, 253, 254, 255} x 16 nibbles = 64` slow-path decodes: scale `0` two-step `0x1p-64f * 0x1p-63f` exact (`err=0`, nibble `8` -> `+0.0f`); scales `253`/`254` exact when finite and exact signed `+-Inf` + `kErrNonFiniteCompute` on overflow; scale `255` -> canonical qNaN `0x7FC00000` + `kErrScaleNaN`.
  - Verified mixed-wave slow-path gating (`!__any(w1_scale_bad(cur_sc) ? 1 : 0)` in `w1_relu2_fused_v3_gfx1151.hip:299`): when another lane triggers the slow path, normal-scale (`1..252`) lanes in the same wave execute `w1_weight_bits`, which produces bit-identical weights and zero spurious error bits.
- **LDS initialization, barrier safety, and zero OOB indexing (source + gfx1151 ISA):**
  - Pre-barrier returns (`bad_launch`, `dim_err`, `wave32_ok_dev` in `w1_relu2_fused_v3_gfx1151.hip:404-419`) depend exclusively on grid-uniform kernel arguments, `blockDim`, `gridDim`, and compile-time wavefront size, and enforce `blockDim.x == 128`.
  - `w1_init_lut_dev` writes `s_lut[tid]` and `s_lut[tid + 128]` for `tid in 0..127` (256 disjoint entries, zero write-write race, zero unwritten entries).
  - Disassembly of `w1_relu2_fused_v3_kernel` confirms exact machine-level ordering: `ds_store_b64` at lines 219 and 226 (`offset:0` and `offset:1024`) -> `s_waitcnt lgkmcnt(0)` at line 234 -> `s_barrier` at line 235 -> `task >= total` early wave exit at line 237 -> first `ds_load_b64` at line 868. `w1_relu2_unfused_v3_kernel` matches (`ds_store_b64` at 187, 194 -> `s_waitcnt lgkmcnt(0)` at 202 -> `s_barrier` at 203 -> first `ds_load_b64` at 832).
  - Every `ds_load_b64` byte index is masked by `& 0xFFu` in source (`w1_relu2_fused_v3_gfx1151.hip:166, 199`) and lowers in ISA to `((w & 0xFF) << 3)` or `((w >> {5,13,21}) & 0x7F8)`, strictly within `[0, 2040]` (8-byte aligned inside the 2048 B `__align__(8)` LDS array). Zero OOB LDS access is possible.
  - Verified strict ascending-`k` FMA ordering (`s8..s15` for `k+0..k+7` in CT=1 disassembly) matching `v2` and CPU reference bit-for-bit.
- **Deterministic `tanh` / `relu2` math:** Checked `FastTwoSum` preconditions (`|r| <= 0.35 < 1.0`, `e = exp(-2|x|) <= e^-1 < 0.37 < 1.0`), exponent subtraction (`exp - k in [100, 126]`, no underflow), saturation threshold `9.02f > 9.010913f` (`26 * ln(2) / 2`), and special values (`+0, -0, +-Inf, qNaN, sNaN`). Max observed error vs `double` and `glibc tanhf` is `1 ULP`.

### 4. Benchmark Honesty & Memory Safety

- **Explicit GPU + host peak allocation `< 200 MiB`:** Independently summed every `hipMalloc` in `DeviceBuffers::alloc` (`w1_relu2_fused_v3_bench.hip:551-583`) and every `std::vector` / local buffer in `HostBuffers` and `main()`:
  - Worst case (`--flush-mb 128 --reps 4096`): GPU `205,163,840 B` (`195.66 MiB`) + Host `3,687,792 B` (`3.52 MiB`) = `208,851,632 B` (`199.18 MiB < 200 MiB`), matching the compile-time `static_assert`.
  - Default run (`--flush-mb 64 --reps 10`): GPU `138,054,964 B` (`131.66 MiB`) + Host `~3.47 MiB` = `~135.13 MiB`.
  - Partial allocation failure cleans up via `~DeviceBuffers()` RAII (`hipFree` on `nullptr` is a no-op).
- **`parse_args` (`w1_relu2_fused_v3_bench.hip:483-534`):** Strict `strtol` parsing with `end == val || *end != '\0'` and closed range checks (`--reps 1..4096`, `--warmup 0..4096`, `--flush-mb 0..128`); rejects empty strings, trailing garbage, negative numbers, `long` overflows (`LONG_MAX > 4096`), missing values, and unknown flags with exit code `2`.
- **`poison_parity_outputs` & `prepare_parity_arm` (`w1_relu2_fused_v3_bench.hip:667-677`):** Fills all of `mid`, `active_mask`, and `force_mask` with `0xFF` (NaN / all-ones) before every parity arm, zeroes `err`, and synchronizes before launching the kernel under test.
- **`sat_add_u32` (`w1_relu2_fused_v3_bench.hip:465-469`):** Overflow-safe saturating addition clamping at `0xFFFFFFFFu`, used across all diff and `-0.0f` counters (`float_bits_diffs`, `u32_diffs`, `count_neg_zero`, `w2_mask_diffs`, `diffs.neg_zero`), eliminating sentinel wraparound.
- **Arm A (`v2`) vs Arm B (`v3`) fairness:**
  - Normalized source diff between `v2base::v2_fused_baseline_kernel` in `w1_relu2_fused_v3_bench.hip` and standalone `w1_relu2_fused_v2/w1_relu2_fused_v2_gfx1151.hip` confirms 100% semantic identity (`kFused=true` specialization) and identical ISA register footprint (`42 VGPR / 96 SGPR / 0 LDS / 10 BFI`).
  - Both arms run on identical device inputs (`x`, `nibbles`, `scales`, `force_static`, `route`), identical launch geometry, alternating AB/BA order per rep (`v2 -> v3` on even reps, `v3 -> v2` on odd reps), warmup launches before timing, and a 64 MiB `w1_flush_kernel` + `hipDeviceSynchronize()` before every timed launch.

### 5. Host Test Execution on CPU 0 (`taskset -c 0`)

Compiled and ran `test_w1_relu2_fused_v3.cpp` in `/tmp/rev-micro14-host` (deleted immediately after):

| Compiler & Flags | Warnings | Exit | Output Match |
|---|---:|---:|---|
| `g++ 16.2.1 -std=c++20 -O2 -Wall -Wextra -Werror` | 0 | 0 | `HOST_TESTS_PASS` (`hash_tanh=0x3f46d5d7f70ad7f2`, `hash_relu2=0x18c041085a4284cd`) |
| `g++ 16.2.1 -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math` | 0 | 0 | Byte-identical, `HOST_TESTS_PASS` |
| `clang++ 23.1.8 -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math -fsanitize=undefined -fno-sanitize-recover=all` | 0 | 0 | Byte-identical, `HOST_TESTS_PASS`, 0 UBSan errors |
| `clang++ 23.1.8 -std=c++20 -O1 -g -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math -fsanitize=address,undefined -fno-sanitize-recover=all` | 0 | 0 | Byte-identical, `HOST_TESTS_PASS`, 0 ASan/UBSan errors |

### 6. Binary Hygiene, Security Coverage & Red-Flag Scans

- **Dynamic linkage (`ldd`, `readelf -d`):** Only `libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`. Zero `RPATH`/`RUNPATH`.
- **Dynamic imports (`nm -D -u`):** Zero network, subprocess, `exec*`, `popen`, `system`, `dlopen`, filesystem write, `getenv`, or `hipLaunchCooperativeKernel` imports. Only standard HIP runtime calls (`hipMalloc`, `hipFree`, `hipMemcpy`, `hipMemset`, `hipLaunchKernel`, `hipEvent*`, `hipDeviceSynchronize`, `hipGetDevice*`, `hipSetDevice`, `hipGetLastError`).
- **Strings & DWARF scan (`strings -a`, `readelf --debug-dump=info,str,line`):** Zero `/home/`, zero PII, zero hostnames, zero private IPs, zero secrets in host ELF, DWARF (297 B `.debug_info` comes solely from glibc's static `atexit.c`), extracted `gfx1151` code object, and all 4 source files.
- **Security audit coverage (quick review depth):**
  - Entry points enumerated: `1` (`main(argc, argv)` -> `parse_args`, plus 5 GPU kernel launch ABIs). Reviewed `1/1` CLI parser + `5/5` kernel entry validators.
  - Checked: CLI bounds/overflow, pointer alignment & null checks, buffer bounds, integer overflow (`sat_add_u32`, grid math), binary symbols/PII/secrets, OOM cap `< 200 MiB`.
  - Skipped (N/A): HTTP/auth/SQL/XSS/SSRF/TLS (standalone offline GPU microbenchmark with no network, auth, or file I/O).
- **Red-flag scan triage:**
  - `performance/scripts/perf_redflag_scan.py` (4 source files: 29 HIGH, 96 CHECK):
    - `DEBUG_BUILD` (4 hits in comments citing `-ffp-contract=off` / `-fno-fast-math`): **False positive** (release build is `-O3 -DNDEBUG`, non-contracted FP32 is required for lossless parity).
    - `BLOCKING_COPY` / `HOST_SYNC` (25 HIGH hits in `w1_relu2_fused_v3_bench.hip`): **Justified** (harness setup, output poisoning, readback, and flush-before-timed-launch; zero copies or syncs inside timed kernel execution).
    - `LOGGING_IN_PATH` / `ALLOC_IN_PATH` / `FP64_IN_KERNEL` (89 CHECK hits in bench/test host code): **False positive** (host-side `printf`, setup `hipMalloc`/`hipFree`, host `double` statistics; device ISA confirms 0 FP64, 0 logging, 0 alloc).
    - `WAVE64` (3 CHECK hits): **False positive** (`-mno-wavefrontsize64` flag and `#error` guard enforcing wave32).
    - `ATOMIC_OR_VOLATILE` (`w1_relu2_fused_v3_gfx1151.hip:77`): **Justified** (rare error-only path gated by `bits != kErrNone` and wave `__any`).
    - `UNROLL_OFF` (`w1_relu2_fused_v3_gfx1151.hip:191, 261`; `w1_relu2_fused_v3_bench.hip:156, 175`): **Justified** (prevents SGPR spills at `CT >= 2` and mirrors `v2` slow-path loop; ISA confirms 96 SGPR / 0 spills).
    - `BARRIER_ADDED` (`w1_relu2_fused_v3_gfx1151.hip:425`): **Justified** (single CTA-start `__syncthreads()` after 256-entry LUT build; required for cross-wave visibility, outside hot loop).
  - `integrity/scripts/ml_redflag_scan.py` (4 source files: 0 HIGH, 8 CHECK):
    - `NAN_MASK` (6 hits in `test_w1_relu2_fused_v3.cpp`): **Justified** (explicit tests asserting exact NaN/Inf/finite handling; no rows dropped).
    - `SEED` (2 hits in `w1_relu2_fused_v3_bench.hip:1121, 1386`): **Justified** (fixed deterministic sweep and special fixtures matching `v2`; all points reported).

---

## Findings

### Blocking
None.

### Should fix
None.

### Nits (non-blocking)
1. **`w1_relu2_fused_v3_bench.hip:667-671`: unchecked `hipMemset` return codes in `poison_parity_outputs`.**
   - Failure scenario: if one of the three `hipMemset` calls returned a synchronous error, `prepare_parity_arm` would overwrite or miss it because it only checks `hipMemset(db.err, 0, 4u)` and `hipDeviceSynchronize()`. Not triggered on valid `DeviceBuffers::alloc` allocations, and async errors still surface at `hipDeviceSynchronize()`.
   - Suggested fix (future cleanup, do not rebuild locked binary for this): have `poison_parity_outputs` return `bool` via `bench_hip_ok(...)`.
2. **`w1_relu2_fused_v3_bench.hip:1296-1299` and `1442`: `SWEEP_END parity=FAIL` conflates speed miss with parity failure.**
   - Failure scenario: if all 10 points have `0` bit diffs (`parity_ok == true`) but one point has `v3_med >= v2_med` (`speed_ok == 0`), `all_parity_ok` becomes `false` and `SWEEP_END` prints `parity=FAIL` (exit `1`). This fails closed and never hides a regression, and each `RESULT` line prints `speed_ok` and every diff field separately, so operators just need to inspect `speed_ok` vs diff fields if exit code is `1`.
   - Suggested fix (future cleanup): track `all_speed_ok` separately in `SWEEP_END` while keeping exit code `1` if either fails.
