# LN-REV-MICRO16: Stage 4 Pre-Deploy Review Report (Reviewer A, an independent reviewer)

- **Target:** Track 3 Mistral 5 Flash `flash_prefill_mxfp4_bench` (`LD-DEC20`: Register-Fused MXFP4 WMMA `W1 + relu^2` with 1 KiB Packed-BF16 LDS LUT)
- **Target Directory (read-only `0555`):** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/flash_prefill_mxfp4_wmma/`
[Local workflow details omitted.]
- **Execution Environment:** Dev machine only, CPU 0 pinned (`taskset -c 0`), zero `ssh`/`scp`/`hipcc`/GPU/tracked edits

## Verdict

**APPROVE** for controlled silicon benchmark execution on `framework-3`.

There are **zero Critical or High findings** and **zero blocking defects** in the GPU kernels, compiled `gfx1151` code object, mathematical decode/activation paths, barrier synchronization, memory budget, CLI validation, or binary hygiene. Two Medium and two Low non-blocking test-fixture observations in `flash_prefill_mxfp4_bench.hip` are recorded under **Should Fix (v2 / Follow-Up)** so the lead interprets the `dense_tp3` `EXACT` saturation and `TIMING` epilogue branch rates honestly and tightens the fixtures before any production integration.

### Exact Safe CLI Command for `framework-3`

First confirm the deployed binary matches the pinned SHA-256 on `framework-3`, then run with the explicit audited defaults (no `HSA_OVERRIDE_GFX_VERSION`, tracked peak `229.066 MiB < 240 MiB` cap):

```bash
sha256sum -c <<< "4e805e59f0d65f4aa48ba454e038a6dad23412d319f0b8c946f13577cfc1a862  ./flash_prefill_mxfp4_bench" \
  && ./flash_prefill_mxfp4_bench --reps 10 --warmup 2 --flush-mb 64
```

Expected pass criteria on silicon:
- Exit code `0`
- Every `RESULT` line reports `parity=PASS` with `exact_a_diffs=0 exact_b_diffs=0 exact_ab_diffs=0 special_ab_diffs=0 timed_ab_diffs=0`
- `SIZE_BUDGET` reports `tracked_peak_mib=229.066` (`<= 229.07 MiB`, `< 240.000 MiB` cap)
- Final line reports `BENCH_SUMMARY shapes=8 parity=PASS speed=PASS verdict=PASS`

---

## What This Artifact Does

This package compares an unfused 3-kernel MXFP4 prefill baseline (**Arm A**: `dequant_mxfp4_to_bf16_kernel` -> `bf16_wmma_gemm_kernel` -> `relu2_act_kernel`) against a single-pass register-fused kernel (**Arm B**: `mxfp4_wmma_relu2_kernel`) on `gfx1151` (RDNA 3.5, wave32) across 8 Mistral 5 Flash prefill shapes (`routed_expert` `N=7168, K=1536` and `dense_tp3` `N=7552, K=5632` for `M in {64, 128, 160, 256}`). Arm B loads native MXFP4 nibbles and UE8M0 scales directly into registers without modifying weights, decodes normal scales (`2..252`) via a 1 KiB packed-BF16 LDS LUT plus packed 16-bit exponent addition, routes special scales (`0, 1, 253..255`) through a wave-uniform exact slow path, runs the same ascending-K `v_wmma_f32_16x16x16_bf16` sequence as Arm A, and fuses deterministic FP32 `relu2` in registers before a single FP32 store.

| File | Purpose | Verified Perms |
|---|---|---|
| `flash_prefill_mxfp4_bench` | Linked `x86_64` + `gfx1151` HIP benchmark binary (`118,352 B`) | `0555` |
| `flash_prefill_mxfp4_spec.hpp` | Geometry, memory-budget `static_assert`s, MXFP4 fast/slow decode, deterministic `tanh_f32`/`relu2_f32`, launch validators, CPU WMMA reference model | `0444` |
| `flash_prefill_mxfp4_gfx1151.hip` | 4 inference kernels (`dequant`, `bf16_wmma_gemm`, `mxfp4_wmma_relu2`, `relu2_act`) and launch wrappers | `0444` |
| `flash_prefill_mxfp4_bench.hip` | CLI parser, `MemTracker`, RAII host/device buffers, `bench_flush_kernel`, parity poisoning, EXACT/SPECIAL/TIMING fixtures, AB/BA harness | `0444` |
| `test_flash_prefill_mxfp4.cpp` | Standalone CPU host verification suite (exhaustive decode, `relu2`, CPU WMMA simulation, negative controls, validators) | `0444` |

---

## Stage 2 / 3 / 4 Verification Evidence

### 1. Integrity: Start == End == Pinned SHA-256 and Permissions

Target directory permission verified as `0555` at start and end. All 5 pinned artifacts matched byte-for-byte at both start and end (`sha256sum -c SHA256SUMS`: 5/5 `OK`):

| File | Mode (Start/End) | Pinned / Start / End SHA-256 | Match |
|---|---|---|---|
| `flash_prefill_mxfp4_bench` | `0555` / `0555` | `4e805e59f0d65f4aa48ba454e038a6dad23412d319f0b8c946f13577cfc1a862` | Exact |
| `flash_prefill_mxfp4_spec.hpp` | `0444` / `0444` | `6e5b8d4dd33741b4095ca15ad9b9cb08f1f1e02632ba1c1080935634c00b7561` | Exact |
| `flash_prefill_mxfp4_gfx1151.hip` | `0444` / `0444` | `94f5b41592210858ed9e8b3733361f5b48ed7a2cd2c6467ba01bd39b068bf098` | Exact |
| `flash_prefill_mxfp4_bench.hip` | `0444` / `0444` | `95ffc1519873b24b9184c82826bb4a5f06f8f91fd6aebdd3a620bafd0fdaf6d3` | Exact |
| `test_flash_prefill_mxfp4.cpp` | `0444` / `0444` | `f6a5496e48e274b63ede2db7f841c2ebe5d05b771db02c14aef36e057cf8272e` | Exact |

### 2. Independent ISA Audit and `.kd` Descriptor Audit (on `/tmp/rev-micro16/` Copy)

Ran `PATH=/usr/lib64/rocm/llvm/bin:$PATH python3 .../audit_isa.py -v gfx1151 /tmp/rev-micro16/flash_prefill_mxfp4_bench` and independently unbundled `hipv4-amdgcn-amd-amdhsa--gfx1151` with `llvm-objcopy` + `clang-offload-bundler`, then decoded every 64-byte `.kd` descriptor against `/usr/lib64/rocm/llvm/include/llvm/Support/AMDHSAKernelDescriptor.h`:

| Kernel | VGPR | SGPR | LDS (B) | WMMA | Spills / Scratch / FP64 / bpermute / bfi | `rsrc1` (`ieee`, `denorm32`, `denorm16_64`, `rnd32`, `wgp`) | `props` (`wave32`, `dyn_stack`, `flat_scratch`) |
|---|---:|---:|---:|---:|---|---|---|
| `dequant_mxfp4_to_bf16_kernel` | 27 | 14 | 0 | 0 | `0 / 0 / 0 / 0 / 0` | `0xe0af0003` (`1, FLUSH_NONE, FLUSH_NONE, NEAR_EVEN, 1`) | `0x0408` (`1, 0, 0`) |
| `bf16_wmma_gemm_kernel` | 90 | 16 | 8192 | 8 | `0 / 0 / 0 / 0 / 0` | `0xe0af000b` (`1, FLUSH_NONE, FLUSH_NONE, NEAR_EVEN, 1`) | `0x0408` (`1, 0, 0`) |
| `mxfp4_wmma_relu2_kernel` | 87 | 20 | 9216 | 8 | `0 / 0 / 0 / 0 / 0` | `0xe0af000a` (`1, FLUSH_NONE, FLUSH_NONE, NEAR_EVEN, 1`) | `0x0408` (`1, 0, 0`) |
| `relu2_act_kernel` | 13 | 9 | 0 | 0 | `0 / 0 / 0 / 0 / 0` | `0xe0af0001` (`1, FLUSH_NONE, FLUSH_NONE, NEAR_EVEN, 1`) | `0x0408` (`1, 0, 0`) |
| `bench_flush_kernel` | 7 | 14 | 1024 | 0 | `0 / 0 / 0 / 0 / 0` | `0xe0af0000` (`1, FLUSH_NONE, FLUSH_NONE, NEAR_EVEN, 1`) | `0x0408` (`1, 0, 0`) |

- Exact match with `audit.log`: `5` kernels, `1` device image (`gfx1151`), `16` total `v_wmma_f32_16x16x16_bf16` sites, `0` spills, `0` scratch, `0` FP64, `0` `ds_bpermute_b32`, `0` `v_bfi_b32`.
- All 5 `.kd` descriptors explicitly set `ENABLE_IEEE_MODE=1`, `FLOAT_DENORM_MODE_32=FLUSH_NONE(3)`, `FLOAT_DENORM_MODE_16_64=FLUSH_NONE(3)`, `FLOAT_ROUND_MODE_32=NEAR_EVEN(0)`, `ENABLE_DX10_CLAMP=1`, `WGP_MODE=1`, `MEM_ORDERED=1`, `FWD_PROGRESS=1`, `ENABLE_WAVEFRONT_SIZE32=1`, `USES_DYNAMIC_STACK=0`, `private_segment_fixed_size=0`.

### 3. Mathematical and Compiled Kernel Correctness Audit

Verified both source (`flash_prefill_mxfp4_spec.hpp`, `flash_prefill_mxfp4_gfx1151.hip`) and the actual disassembled `gfx1151` machine instructions:

- **Exhaustive `256 bytes x 256 scales` MXFP4 -> BF16 proof:** Built an independent exact rational (`fractions.Fraction`) + IEEE-754 RNE BF16 Python oracle and tested both the slow path and the exact compiled GFX1151 fast-path instruction sequence (`v_lshlrev_b16 7`, `v_add_nc_u16 0xc080`, `v_pk_add_u16 op_sel_hi:[1,0]`, `v_cmp_ne_u16`, `v_cndmask_b16`):
  - Slow path (`dequant_weight_bf16_slow`): **`0 / 4,096`** mismatches across all `16 nibbles x 256 scales`.
  - Fast ISA path (`scales 2..252`): **`0 / 64,256`** mismatches across all `256 bytes x 251 scales`.
  - Special scales (`{0, 1, 253, 254, 255}`): negative control confirms **`687 / 1,280`** mismatches if fast path were wrongly used.
  - Spot checks verified: `nib=1 (0.5), sc=0 -> 0x0020` (FTZ-safe `0x1f800000 * 0x20000000` confirmed in disassembly of both `dequant` and `mxfp4_wmma_relu2`), `nib=1, sc=1 -> 0x0040` and `nib=9, sc=1 -> 0x8040` (exact BF16 subnormals), `nib=8 -> 0x0000` (`+0.0` for all `sc in 0..254`), `sc=253/254` overflow to `+-Inf` (`0x7f80`/`0xff80`), `sc=255 -> 0x7fc0` for all nibbles.
- **Wave-uniform slow-path guard:** Confirmed in `mxfp4_wmma_relu2_kernel` disassembly (`0x496c..0x49b8` and `0x562c..0x56a4`): computes `(uint32_t)(sc - 253) < 0xffffff05` (exact match for `{0, 1, 253, 254, 255}`), sets `vcc_lo`, and executes a single scalar `s_cbranch_vccz`. When `vcc_lo == 0`, the wave jumps straight to the fast LUT path (`0x56a8`); when any lane has a slow scale, all 32 lanes run `decode_b_slow` and branch cleanly around the fast path to `0x58b0` with matching output VGPR assignment (`v61..v68`).
- **LDS LUT init barrier and double-buffered `64x32` A-tile synchronization:**
  - `init_lut` populates `s_lut` at LDS offset `0x2000` (`8192..9215 B`) across all 128 threads (`tid` and `tid+128`), followed by `stage_a` into `s_a[0]` (`0..4095 B`), then `s_waitcnt lgkmcnt(0); s_barrier` (`0x49b0..0x49b4`) strictly BEFORE any `ds_load_b32 ..., offset:8192` (`0x56e8`) or `ds_load_b128` (`0x597c`).
  - Single-barrier-per-K32 double buffering is race-free: `s_a[b & 1]` is written before `s_barrier(b)`; every `ds_load_b128` of `s_a[b & 1]` completes via `s_waitcnt lgkmcnt(0)` before the final `v_wmma` (`0x5b74..0x5b78`) prior to the loop back-edge; a fast wave entering `b+1` writes only `s_a[(b+1) & 1]` and stalls at `s_barrier(b+1)` until all 4 waves finish reading `s_a[b & 1]`; therefore `s_a[b & 1]` is never overwritten in `b+2` while any wave still reads it.
  - Swizzle `row ^ (2 * j)` is an involution on `{0..63}` (verified bijective across all `128 threads x 2 strips`), yielding 0 bank conflicts on `ds_store_b128` and broadcast-replicated 16-lane `ds_load_b128` reads matching `load_a_frag`.
- **WMMA B-fragment layout and Arm A / Arm B K-tile order:**
  - Half 0 (`lane 0..15`) loads/decodes `K 0..15` and Half 1 (`lane 16..31`) loads/decodes `K 16..31`. Both arms exchange via `v_permlanex16_b32 ..., s12(0x76543210), 0xfedcba98 op_sel:[0,1]` (checked against `/usr/lib64/rocm/llvm/include/llvm/IR/IntrinsicsAMDGPU.td:2878`: `fi=false, bound_control=true`) and select with `v_cndmask_b32` (`half == 0` predicate) into replicated `b0` (`K0..15`) and `b1` (`K16..31`).
  - Both `bf16_wmma_gemm_kernel` and `mxfp4_wmma_relu2_kernel` execute identical ascending `b = 0..G-1`, `kh = 0, 1`, `m = 0..3` (`v[25:32], v[17:24], v[9:16], v[1:8]`) `v_wmma_f32_16x16x16_bf16` sequences.
  - Out-of-range M rows clamp `x` reads to `M - 1` (safe for all `M >= 1`) and guard all `32` `global_store_b32` stores with `row < M`.
- **In-register deterministic `tanh_f32` / `relu2_f32`:**
  - Independently swept **every single FP32 value** in `[0.499f, 9.03f]` (`34,668,020` values) plus all positive subnormals and `[1e-6f, 0.501f]` against `static_cast<float>(std::tanh(double(x)))`: **`max_ulp = 1`**, `0` values `> 1 ULP`, `0` monotonicity violations, `0` `-0.0f` outputs.
  - Disassembly confirms `mxfp4_wmma_relu2_kernel` epilogue executes the exact same strict IEEE-754 FP32 sequence (`v_fma`, `v_div_scale_f32`, `v_div_fmas_f32`, `v_div_fixup_f32`, canonical `0x7fc00000` NaN, zero FP64) as `relu2_act_kernel`.

### 4. Memory Budget, Harness Safety, and Security Audit

- **Memory budget (`< 240 MiB`):**
  - Static upper bound (`flash_prefill_mxfp4_spec.hpp:130`): `kGpuBoundBytes = 193,124,352 B` (`184.178 MiB`), `kHostBoundBytes = 47,138,816 B` (`44.955 MiB`), `kTotalBoundBytes = 240,263,168 B` (`229.133 MiB < 240 MiB`, `static_assert`-enforced).
  - Exact `MemTracker` runtime peak at max `--flush-mb 64`: `193,120,260 B` (`184.174 MiB`) GPU + `47,073,280 B` (`44.893 MiB`) host = **`240,193,540 B` (`229.066 MiB <= 229.07 MiB`)**.
  - Untracked host `std::vector`s (`ta`, `tb` at max `--reps 1000` + `part_a`, `part_b` at max 16 threads): `16,128 B`, well inside `kHostSmallBytes = 65,536 B`.
  - Both `HostBuf::alloc` and `DevBuf::alloc` invoke `tr.add(nbytes)` strictly BEFORE `new (std::nothrow)` / `hipMalloc`, roll back `tr.sub(nbytes)` on failure, and release in RAII destructors.
- **Parity poisoning & diff accounting:**
  - `poison_parity_outputs` runs `hipMemset` + `hipDeviceSynchronize` with distinct patterns (`0xFF`, `0xAA`, `0x55`) on `y0` and `y1` before every Arm A and Arm B parity launch across `EXACT`, `SPECIAL`, and `TIMING` (and poisons `w_bf16` before `EXACT` and `SPECIAL`).
  - `sat_add_u32` saturates safely at `0xFFFFFFFFu` sentinel without wrap-around.
- **CLI & error-handling safety:**
  - `parse_args` + `parse_u32_strict` enforce strict ASCII decimal digits, reject empty strings, signs, suffixes, overflow, unknown args, and out-of-range values (`--reps 1..1000`, `--warmup 0..1000`, `--flush-mb 0..64`), exiting with code `2`.
  - Every `time_arm` call synchronizes on `stop.ev` and checks `hipGetLastError()`, and `main()` gates exit status on `runs_ok && all_parity_ok && all_speed_ok`.
- **AB/BA timing fairness:**
  - Identical input buffers (`d.x`, `d.nibbles`, `d.scales`), symmetric alternating warmup (`(A,B)` / `(B,A)`), alternating timed reps (`AB` on even reps, `BA` on odd reps), and a 64 MiB `bench_flush_kernel` L1/L2/MALL sweep before EVERY timed arm launch.
  - Both `bf16_wmma_gemm_kernel` and `mxfp4_wmma_relu2_kernel` emit identical `ds_load_b128 -> s_waitcnt lgkmcnt(0) -> v_wmma` inner-loop schedules (neither arm is handicapped).
- **Security Coverage (Quick/Pre-Deploy Audit):**
  - **Entry points enumerated (9/9 reviewed):** CLI flags `--reps`, `--warmup`, `--flush-mb`, `--help` (`flash_prefill_mxfp4_bench.hip:134-169`); 4 launch validators `dequant_launch_error`, `gemm_launch_error`, `fused_launch_error`, `relu2_launch_error` (`flash_prefill_mxfp4_spec.hpp:337-377`); 5 GPU kernels (`dequant`, `bf16_wmma_gemm`, `mxfp4_wmma_relu2`, `relu2_act`, `bench_flush`).
  - **Skipped checklist areas:** Web/HTTP/SQL/XSS/CSRF/auth/tenant/SSRF/cloud/containers (not applicable; standalone offline CLI benchmark with zero network, filesystem writes, auth, or subprocesses).
  - **Static scans run:** `perf_redflag_scan.py` (82 hits: 8 HIGH, 74 CHECK; all 8 HIGH are strict-FP compile flags in comments or benchmark harness setup/sync/poison calls, zero kernel hot-path regressions; 74 CHECK are host `double` ceilings, host `printf`, `-mno-wavefrontsize64`, test references, required LDS double-buffer/flush barriers, and justified cold slow-path `asm volatile` VGPR cap); `ml_redflag_scan.py` (`0` hits); PII/secret grep on all 4 source files (`0` hits).

### 5. Host Tests on CPU 0 (Built and Run in `/tmp/rev-micro16/host_tests/`)

All three compiler/sanitizer builds compiled cleanly with zero warnings and exited `0` with byte-identical stdout:

1. `g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math`: `HOST_TESTS_PASS`
2. `clang++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math -fsanitize=undefined -fno-sanitize-recover=all`: `HOST_TESTS_PASS`
3. `clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math -fsanitize=address,undefined -fno-sanitize-recover=all`: `HOST_TESTS_PASS`

Observed output (identical across all 3 builds):
```text
DECODE bytes=256 scales=256 pairs=65536 nibbles=16 nib_mismatch=0 lut_init_mismatch=0 slow_mismatch=0 f32_mismatch=0 fast_mismatch=0 fast_tested=64256 special_mismatch=0 special_tested=1280 fast_on_special_mismatch=687
RELU2 special_mismatch=0 formula_mismatch=0 neg_zero=0 max_ulp_double=1 tanh_ulp_mismatch=0 hash_relu2=0x6c32e107fa8f3d7d
WMMA_SIM exact_shapes=4 exact_mismatch=0 partial_mismatch=0 special_ab_diffs=0 fast_wrong_diffs=185 order_difference=1
MISC validators_ok=1 sat_add_ok=1 diff_ok=1 gpu_bound_mib=184.178 host_bound_mib=44.955 total_bound_mib=229.133 cap_mib=240.000
HOST_TESTS_PASS
```

### 6. Binary Hygiene (`ldd`, `nm -D -u`, `strings`)

- `ldd`: Links only standard system and ROCm libraries (`libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`, `libhsa-runtime64.so.1`, `libdrm_amdgpu.so.1`, `libelf.so.1`, `libdrm.so.2`, `libnuma.so.1`, `libz.so.1`, `libzstd.so.1`).
- `nm -D -u`: Imports only C/C++ runtime (`printf`, `fprintf`, `fwrite`, `strcmp`, `memcpy`, `memmove`, `memset`, `fmaf`, `exit`, `std::thread`) and basic HIP runtime (`hipMalloc`, `hipFree`, `hipMemcpy`, `hipMemset`, `hipLaunchKernel`, `hipEvent*`, `hipDeviceSynchronize`, `hipGetLastError`, `hipGetErrorString`). Zero `hipLaunchCooperativeKernel`, zero sockets/networking, zero `system`/`popen`/`exec*`/`fork`.
- `strings` (host binary and extracted `device_gfx1151.co`): Zero `/home/`, `/tmp/`, emails, URLs, private IPs, personal hostnames, or PII.

---

## Findings

### Blocking

None.

### Should Fix (Non-Blocking, For v2 / Production Integration)

1. **[Medium] `flash_prefill_mxfp4_bench.hip:399-419`: `EXACT` fixture saturates 100% of `dense_tp3` (`K=5632`) outputs to `256.0f`**
   - **Evidence (verified by C++ run on CPU 0):** With `svals = {119..124}` (`2^-8 .. 2^-3`), `routed_expert` (`K=1536`) is 100% non-saturated (`acc in [42.83, 113.48]`, `0/1024` saturated), but on `dense_tp3` (`K=5632`, `M=64`), all `32,768 / 32,768` checked elements have `acc in [164.78, 348.16] >= 144.32` (`16 * 9.02`), saturating `relu2_f32(acc)` to constant `256.0f` (`0x43800000`).
   - **Failure scenario:** On `dense_tp3` shapes, a hypothetical small dot-product error in `EXACT` that leaves `acc >= 144.32` would still clamp to `256.0f` and pass the CPU reference check. (Mitigated for this run because all 4 `routed_expert` shapes test the exact same kernels 100% in the non-saturated regime against CPU, and `TIMING` tests Arm A vs Arm B across ~13,500 active `dense_tp3` elements at `M=256`.)
   - **Suggested fix (v2):** Shift `svals` down by 2 (e.g., `{117..122}`) when `sc.K > 2048u`, keeping `acc` exact in FP32 (`<= 2^23 * 2^-13`) while bringing `dense_tp3` `acc` into `[40, 90]` (100% active).

2. **[Medium] `flash_prefill_mxfp4_bench.hip:474-490`: `TIMING` fixture scales (`118..134`) skip the active `tanh_f32` epilogue branch on ~99% of outputs**
   - **Evidence (verified by simulation on CPU 0):** With `x` exponent `122..129` and `scales` `118..134` (`2^-9 .. 2^7`), `TIMING` outputs break down as `49.4% <= 0`, `49.4% >= 144.32` (`ax >= 9.02f` fast exit), and only **`1.2%` active** at `K=1536` (`0.7%` active at `K=5632`). Across a 32-lane wave, only ~32% (`K=1536`) / ~20% (`K=5632`) of epilogue evaluations enter the rational `tanh_f32` path vs ~100% for realistic `O(1)` LLM pre-activations.
   - **Impact:** Both arms run the identical fixture, and the full rational `tanh_f32` epilogue costs ~4-6 us at `M=64, K=1536` (small relative to Arm A's `262 us` DRAM floor, so it does not compromise the headline 3x-7x fusion validation, though Arm B absolute latency on the smallest shape could read ~4 us optimistic compared to realistic `O(1)` pre-activations).
   - **Suggested fix (v2):** Lower `TIMING` weight scales to `116..123` (or `x` exponent to `119..124`) so ~40-50% of elements land in `(0, 144.32)` and exercise the real `tanh_f32` epilogue under load.

3. **[Low] `flash_prefill_mxfp4_bench.hip:462-471`: `SPECIAL` forced subnormal rows (`sc=0, 1`) are numerically swamped by random `b >= 1` scales**
   - **Evidence (verified by C++ run on CPU 0):** Row `n=0` (`b0_sc=0`) has `max_other_b_sc = 247` and row `n=1` (`b0_sc=1`) has `max_other_b_sc = 250` across `b = 1..47`, so `2^-127`/`2^-126` subnormals at `b=0` are absorbed by `2^120` terms from later blocks (`0.0%` active outputs in `SPECIAL`).
   - **Impact:** Wrong fast-path routing on `sc=0/1` still produces `-Inf`/`NaN` and would fail `SPECIAL`, and the CPU host test exhaustively checks all 65,536 pairs, but a subtle subnormal rounding mismatch on `sc=0/1` alone would be masked in the GPU `SPECIAL` check.
   - **Suggested fix (v2):** Zero nibbles (or set scales to `0`/`1`) on `b >= 1` for forced rows `n=0, 1` so `sc=0` and `sc=1` outputs survive to `y`.

4. **[Low] `flash_prefill_mxfp4_bench.hip:388, 674-679`: Minor harness tidiness**
   - Section 3 (`TIMING`) poisons `y0`/`y1` before parity but does not explicitly re-poison `w_bf16` (safe because `w_bf16` holds distinct `SPECIAL`-fixture bytes, not `TIMING` weights).
   - `d.flush` and `d.sink` are not `hipMemset`-zeroed after `hipMalloc` (safe on Linux/AMDGPU KFD and unused in any reported output).

---

## Verified vs. Not Verified

- **Verified in this session (CPU 0):** Start/end SHA-256 & permissions (`5/5` exact); independent `audit_isa.py -v gfx1151` (`5` kernels, exact match vs `audit.log`); all 5 AMDHSA `.kd` binary descriptors against LLVM header; disassembly of all 5 kernels (barriers, LUT offset, wave-uniform guard, `v_permlanex16`, WMMA order, epilogue); independent exact-`Fraction` proof of all `65,536` `(byte, scale)` pairs; exhaustive `34.67M`-point FP32 `tanh_f32` sweep (`max_ulp=1`); host tests under GCC `-O2`, Clang UBSan, and Clang ASan+UBSan; static + runtime memory budget (`229.066 MiB` tracked / `229.133 MiB` bound `< 240 MiB`); `ldd`, `nm -D -u`, `strings`, `perf_redflag_scan.py`, `ml_redflag_scan.py`.
- **Not verified in this session:** Live silicon execution, throughput, and on-device parity on `framework-3` (deferred to lead's Stage 5 controlled run per containment rules).

## Cleanup

- Removed temporary working directory `/tmp/rev-micro16/` (verified absent).
- Target directory remains untouched (`0555`/`0444`, end SHA-256 == start SHA-256 == pinned).
- Zero tracked repository files modified; only untracked `work/review-micro16-a/REPORT.md` created.
