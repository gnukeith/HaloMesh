# LN-REV-MICRO17B: Stage 4 Re-Review of Track 3 `flash_prefill_ffn_bench` v2

[Local workflow details omitted.]
- **Target directory:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/flash_prefill_ffn_wmma_v2`
- **Verdict:** **`APPROVE`**

## What this change does

v2 updates the `SPECIAL_H` and `SPECIAL_Y` test fixtures and checks in `flash_prefill_ffn_spec.hpp`, `flash_prefill_ffn_bench.hip`, and `test_flash_prefill_ffn.cpp` to account for real `gfx1151` hardware BF16-input FTZ inside `v_wmma_f32_16x16x16_bf16`, without touching the GPU kernels (`flash_prefill_ffn_gfx1151.hip` is byte-identical to v1). It keeps every Arm A vs Arm B bit-exact parity check, mask check, and NaN/Inf guard strict, adds isolated normal-BF16 `sc=0/1` (`nib=0x77`) checks that survive WMMA hardware FTZ, and closes all three `LN-REV-MICRO17` low hardening notes.

## Changes and why

| File | What changed (v1 -> v2) | Why |
|---|---|---|
| `flash_prefill_ffn_gfx1151.hip` | No change (byte-identical to v1; extracted `gfx1151` device disassembly 100% identical) | Kernels already passed 8/8 `EXACT` and 56/56 `RESULT` bit-exact on silicon |
| `flash_prefill_ffn_spec.hpp` | Added `is_normal_f32`, `is_normal_bf16_bits`, `sc01_y_pair_ok`; added `sc=0/1 nib=0x77` normal-BF16 rows in `fill_special_w1_h` (rows 5,6) and `fill_special_w2_guard` (rows 0,1) while keeping `nib=0x11` rows (W1 rows 0,1; W2 rows 7,8); rounded `w1_fused_launch_error` `mask_bytes` up to 4 bytes; added `d > hi` guard in `parse_u32_strict` | Separates normal `sc=0/1` verification from `gfx1151` BF16-input subnormal FTZ, prevents 32-bit `atomicOr` OOB on unrounded masks, and prevents unsigned underflow in `parse_u32_strict` when `hi < 9` |
| `flash_prefill_ffn_bench.hip` | Updated `SPECIAL_H` and `SPECIAL_Y` checks to require `norm_bad == 0` / `subnormal_ratio_bad == 0` on `nib=0x77` normal rows while observing `hw_wmma_bf16_ftz=1` on `nib=0x11` rows with `h_ab_diffs == 0` / `y_ab_diffs == 0`; separated poison bytes (`h_bf16` `0xAA`/`0x66`, `arm_b_y` `0x33`, `y_a` `0x55`, `w_bf16`/`tile_nz` `0xFF`) | Eliminates false fails from hardware BF16 WMMA FTZ without loosening parity, and stops unwritten rows from matching across arms |
| `test_flash_prefill_ffn.cpp` | Added tests for `sc=0/1` `0x77` normal rows, `sc01_y_pair_ok`, `CAL_SPECIAL_NORM` bit literals + WMMA CPU sim, 4-byte rounded `w1_fused_launch_error` (4 ok, 3 and 2 rejected), and `parse_u32_strict` with `hi=0` | Locks down v2 fixture semantics and all three hardening fixes on CPU |

## 1. Pinned Artifact Integrity (`START == END == PINNED`)

All checks were run pinned to CPU 1 (`taskset -c 1`) against `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/flash_prefill_ffn_wmma_v2` (mode `0555`):

| File | Mode | Pinned == Start == End SHA-256 | Status |
|---|---|---|---|
| `flash_prefill_ffn_bench` | `0555` | `5f01175f15effc01187aa9dde1936d5eb4c925ddce35decaabe0b2dab5d10a09` | MATCH |
| `flash_prefill_ffn_spec.hpp` | `0444` | `7e3058a7e13ad7aea47750353ab01b52495d79a54539fb8b3af3395f86bbd1a6` | MATCH |
| `flash_prefill_ffn_gfx1151.hip` | `0444` | `f26f44763ebebf024fe21ba407b36fdb4535c53549cbbfd3130ba76204722277` | MATCH |
| `flash_prefill_ffn_bench.hip` | `0444` | `ba0951754d0ffa5f1446bd5a5528d5125b984e928c6bc7713f53f25cfd141dff` | MATCH |
| `test_flash_prefill_ffn.cpp` | `0444` | `6db42461976e5d3440cef099dcaec03d311c49df65eec989ad66d66c4f4fed05` | MATCH |

- `sha256sum -c SHA256SUMS`: 5/5 `OK` at start and end.
- `cmp -s` vs v1 (`flash_prefill_ffn_wmma/flash_prefill_ffn_gfx1151.hip`): `GFX1151_BYTE_IDENTICAL_OK`.
- Extracted `gfx1151` device ELF disassembly (`llvm-objdump -d --mcpu=gfx1151`) v1 vs v2: `DEVICE_ISA_100PCT_IDENTICAL_OK` (zero instruction diffs across all 6 kernels).

## 2. ISA Audit & Device Code Verification

Ran `audit_isa.py -v gfx1151` on `/tmp/rev-micro17b-a/flash_prefill_ffn_bench` (with `/usr/lib64/rocm/llvm/bin` on `PATH`, CPU 1):

```text
VGPR SGPR LDS WMMA BPERMUTE BFI KERNEL
27 14 0 0 0 0 flashprefill::dequant_mxfp4_to_bf16_kernel(unsigned char const*, unsigned char const*, unsigned short*, unsigned int, unsigned int)
90 16 8192 8 0 0 flashprefill::bf16_wmma_gemm_kernel(unsigned short const*, unsigned short const*, float*, unsigned int, unsigned int, unsigned int)
18 9 0 0 0 0 flashprefill::relu2_bf16_act_kernel(float const*, unsigned short*, unsigned long)
89 24 9216 8 0 0 flashprefill::mxfp4_w1_relu2_bf16_tilemask_kernel(unsigned short const*, unsigned char const*, unsigned char const*, unsigned short*, unsigned int*, unsigned int, unsigned int, unsigned int)
88 25 9216 8 0 0 flashprefill::mxfp4_w2_wmma_skip_kernel(unsigned short const*, unsigned char const*, unsigned char const*, unsigned int const*, float*, unsigned int, unsigned int, unsigned int, unsigned int)
7 14 1024 0 0 0 (anonymous namespace)::bench_flush_kernel(unsigned int const*, unsigned long, unsigned int*)
/tmp/rev-micro17b-a/flash_prefill_ffn_bench gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 6, 'images': 1, 'wmma': 24, 'bpermute': 0, 'bfi': 0}
```

Disassembly of all three MXFP4 kernels additionally confirms exact `scale_is_slow(sc)` (`sc <= 1 || sc >= 253`) routing and the FTZ-safe two-step `2^-64 * 2^-63` (`0x1f800000`, `0x20000000`) `sc=0` multiply:
- `dequant_mxfp4_to_bf16_kernel`: `(sc + 3) & 0xff > 4` (`v_add_nc_u16 +3`, `v_and_b16 0xff`, `v_cmp_lt_u16 4, v0.l`), 8x `0x1f800000` / 8x `0x20000000`.
- `mxfp4_w1_relu2_bf16_tilemask_kernel`: `(sc - 253) < 0xffffff05` (`v_add_nc_u32 0xffffff03`, `v_cmp_gt_u32 0xffffff05`), 16x `0x1f800000` / 16x `0x20000000`, 1 `global_atomic_or_b32`.
- `mxfp4_w2_wmma_skip_kernel`: identical `(sc - 253) < 0xffffff05` slow check, 16x `0x1f800000` / 16x `0x20000000`, 0 `global_atomic_or_b32`.

## 3. Focused Delta Audit (v1 -> v2)

### Zero parity weakening
- `phase_exact` (`flash_prefill_ffn_bench.hip:907-911`): unchanged. Strictly enforces `h_a_diffs == 0`, `h_b_diffs == 0`, `mask_diffs == 0`, `y_a_ref_diffs == 0`, `y_b_ref_diffs == 0`, `y_ab_diffs == 0`, `h_pre_zero == 0`, `h_pre_sat == 0`, `h_pre_active == M*N_mid`.
- `phase_special_h` (`flash_prefill_ffn_bench.hip:951-974`): strictly enforces `h_ab_diffs == 0`, `mask_diffs == 0`, `sub_bad == 0`, `norm_bad == 0`, `nan_bad == 0`.
- `phase_special_y` (`flash_prefill_ffn_bench.hip:1061-1084`): strictly enforces `y_ab_diffs == 0`, `mask_diffs == 0`, `guard_block_zero == 1`, `guard_nan_bad == 0`, `finite_bad == 0`, `subnormal_ratio_bad == 0` (rejects zero pairs), and `sub_bad == 0`.
- `run_timing_phase` (`flash_prefill_ffn_bench.hip:1182-1197`): unchanged (`y_ab_diffs == 0`, `mask_diffs == 0`, `sb.median < sa.median` across all 56 shape x mode cases).

### Mathematical & FTZ-simulation audit of `sc=0/1` (`nib=0x77` vs `nib=0x11`)

An important clarification on the checklist wording:
- **Exact exhaustive proof across all 4,096 `(sc, nib)` pairs:** For `sc in {0, 1}` and `nib=0x7` (`+6.0`, BF16 base `0x40C0`), `dequant_weight_bf16_slow` produces normal BF16 `0x0140` (`sc=0`) and `0x01C0` (`sc=1`), and `scale_pair_fast` produces the **exact same bits** (`0x0140` and `0x01C0`). More generally, for every `sc in {0, 1}` and every nibble `0..15`, **zero** normal-BF16 outputs differ between slow decode and `scale_pair_fast`, because biased exponent `E_base + (sc - 127) >= 1` never underflows or borrows from the sign bit. The author's own `REPORT.md` (line 31) and `test_flash_prefill_ffn.cpp:1084-1086` explicitly document and assert this equality.
- **What `sc=0/1 nib=0x77` (`0x0140`/`0x01C0`) genuinely proves on real `gfx1151` WMMA silicon:** It proves `sc=0` uses the FTZ-safe two-step multiply (`2^-64 * 2^-63`) rather than naive `e * bits_to_f32(sc << 23)` (which yields `0x0000` at `sc=0`, tripping `norm_bad` and `subnormal_ratio_bad`), and verifies exact `2x` normal FP32 (`Y[:,1] == 2*Y[:,0]`, simulated `0x071c0000` / `0x079c0000`) and distinct normal BF16 `relu^2` (`0x064e` / `0x074e`, exact `4x`) through real `v_wmma_f32_16x16x16_bf16`.
- **How buggy fast exponent-add (`0xFF80`/`0x0000`) IS caught:**
  - At `sc=0`, our HW-FTZ simulation (`verify_ftz_sim`) confirms `SPECIAL_Y` row 7 (`sc=0, nib=0x11`) produces `0xFFC00000` (NaN from `0xFF80` `-Inf`!) under buggy fast decode vs `0x00000000` under slow+FTZ, tripping `finite_bad`, `sub_bad`, and `y_ab_diffs` even if both Arm A and Arm B share the bug. In `SPECIAL_H`, random rows `n >= 7` (where `sc=0, nib=0x9` wraps to `+Inf` `0x7F80` -> `relu2 = 0x4380`) produce `584` mismatches on row 0 alone (`h_ab_diffs` catches any single-arm bug).
  - At `sc=1`, the only differing nibbles are `0x1` (`slow=0x0040`, `fast=0x0000`) and `0x9` (`slow=0x8040`, `fast=0x8000`). Because `gfx1151` `v_wmma_f32_16x16x16_bf16` unconditionally flushes BF16 subnormal inputs (`0x0040`/`0x8040`) to `0x0000`/`0x8000`, `sc=1` fast vs slow is physically indistinguishable through `v_wmma_f32_16x16x16_bf16` for finite inputs. Instead, `sc=1` slow-path routing is proved by exhaustive CPU `test_decode()` (all 65,536 pairs, `fast_on_special_mismatch=687`) and the `gfx1151` ISA check above.
- **Honest `nib=0x11` FTZ handling:** `SPECIAL_H` rows 0,1 and `SPECIAL_Y` rows 7,8 still require bit-exact `Arm A == Arm B` (`h_ab_diffs == 0`, `y_ab_diffs == 0`) while setting `hw_wmma_bf16_ftz=1` when all rows flush to `+0.0`.

### Closure of all 3 `LN-REV-MICRO17` low hardening notes
1. **`parse_u32_strict` `d > hi` (`flash_prefill_ffn_spec.hpp:570`):** `if (d > hi || v > (hi - d) / 10u) return false;` prevents unsigned underflow for `hi < 9` and overflow up to `UINT_MAX`. Regression-tested in `test_flash_prefill_ffn.cpp:1235-1239` (`hi=0` with `"4294967296"`, `"0"`, `"1"`).
2. **4-byte rounded `mask_bytes` (`flash_prefill_ffn_spec.hpp:528-531`):** `alloc_bytes = (tile_nz_required_bytes(M, N_mid) + 3u) & ~3u` prevents 32-bit `atomicOr` OOB on trailing partial words; cannot overflow `uint32_t` given `gemm_dim_error` bounds (`max 2^31 + 3`). Regression-tested in `test_flash_prefill_ffn.cpp:1194-1202` (`4` ok, `3` and `2` rejected).
3. **Distinct poison bytes (`flash_prefill_ffn_bench.hip:846-862, 887-895, 936-945, 1007-1013, 1182-1188`):** `w_bf16=0xFF`, `h_bf16=0xAA` (Arm A) / `0x66` (Arm B), `tile_nz=0xFF`, `y_a=0x55`, `arm_b_y=0x33`. Confirmed present in compiled binary host disassembly (`mov $0x66, %r9d`).

### Memory bound (`< 240 MiB` at `--flush-mb 64`)
Independently recomputed for worst-case `M=256, Kin=5632, Nmid=7552, Nout=5632, flush=64 MiB`:
- GPU bound: `211,853,328 B = 202.039 MiB`
- Host tracked: `36,120,576 B = 34.447 MiB` (+ `131,072 B` slack = `34.572 MiB` host bound)
- Tracked peak: `247,973,904 B = 236.486 MiB`
- Total bound (`kTotalBoundBytes`): `248,104,976 B = 236.611 MiB < 240.000 MiB` (`static_assert` enforced + pre-allocation `MemTracker` checks with rollback).

## 4. Host Tests, Binary Hygiene, Security & Red-Flag Scans

### Host verification suite (CPU 1 pinned)
- **GCC (`g++ -O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math`):** exit 0, 0 warnings, 0 stderr, `HOST_TESTS_PASS`.
- **Clang ASan+UBSan (`clang++ -O1 -g ... -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -fdenormal-fp-math=ieee`, `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`, `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`):** exit 0, 0 warnings, 0 stderr, `HOST_TESTS_PASS`.
- `cmp -s` GCC vs Clang ASan+UBSan stdout: `STDOUT_BYTE_IDENTICAL_OK`. Key lines:
  - `DECODE ... pairs=65536 ... slow_mismatch=0 fast_mismatch=0 special_mismatch=0 fast_on_special_mismatch=687 bf16_rne_mismatch=0`
  - `WMMA_SIM ... sp_sub_bad=0 sp_norm_bad=0 sp_nan_bad=0 sp_y_ab=0 sp_y_guard_bad=0 sp_y_finite_bad=0 sp_y_ratio_bad=0 sp_y_sub_bad=0 sp_y_guard_bug_diffs=3072`
  - `CAL_SPECIAL_NORM w77=0x0140/0x01c0 w11=0x0020/0x0040 x16_k32_dot77=0x05c00000/0x06400000 dot11=0x04000000/0x04800000 fast11=0xff800000/0x00000000 wmma_y=0x05c00000/0x06400000/0x04000000/0x04800000 norm_bad=0 wmma_norm_bad=0`
  - `MISC validators_ok=1 parse_ok=1 sat_add_ok=1 diff_ok=1 gpu_bound_mib=202.039 host_bound_mib=34.572 total_bound_mib=236.611 cap_mib=240.000 tracked_buffers_mib=236.486`

### Binary hygiene
- `file`: ELF 64-bit LSB PIE executable, x86-64, dynamically linked.
- Hardening (`readelf -h -lW -d`): PIE (`FLAGS_1: PIE`), `GNU_RELRO`, non-executable `GNU_STACK` (`RW`), zero `RPATH`/`RUNPATH`.
- `ldd` / `DT_NEEDED`: standard system libraries only (`libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`).
- `strings` on host binary, `readelf --debug-dump=str`, and `strings` on extracted `gfx1151` device ELF: `0` hits for `/home/user/`, `/home/`, `user`, `HaloMesh-DSpine`, `/tmp/`, private LAN/Tailscale IPs, or key headers.

### Security quick review (Coverage: 3/3 entry-point classes reviewed)
- **CLI parsing (`parse_args` / `parse_u32_strict`):** allowlisted flags (`--reps` 1..1000, `--warmup` 0..1000, `--flush-mb` 0..64, `--help`/`-h`); strict decimal parsing with overflow/underflow guards; exit 2 on bad args.
- **Memory & launch boundaries (`MemTracker`, `HostBuf`, `DevBuf`, `*_launch_error`):** pre-allocation budget checks under 240 MiB cap; non-null, alignment, dimension, and 4-byte rounded `mask_bytes` validation.
- **Attack surface:** no network, file I/O, shell execution, env parsing, or credentials. (Auth/XSS/SQLi/SSRF checklist sections do not apply.)

### Red-flag scans
- `ml_redflag_scan.py --files` (all 4 source files): **0 hits**.
- `perf_redflag_scan.py --files` (all 4 source files): **126 hits** (21 HIGH, 105 CHECK), all triaged as justified or false positive:
  - 2 HIGH `DEBUG_BUILD`: `-ffp-contract=off -fno-fast-math` in compile comments (required strict-FP flags).
  - 15 HIGH `BLOCKING_COPY` + 4 HIGH `HOST_SYNC`: host benchmark upload/poison/readback/warmup/final syncs outside timed loops; zero syncs or copies inside timed kernel paths.
  - 57 CHECK `FP64_IN_KERNEL`: host `double` statistics/ceiling math in `bench.hip`; device ISA audit proves 0 FP64 instructions in kernels.
  - 30 CHECK `LOGGING_IN_PATH`: host `printf`/`fprintf` in bench and test harness.
  - 9 CHECK `SLOW_IMPL_SELECTED`: host reference/oracle helpers in `spec.hpp` and `test_flash_prefill_ffn.cpp`.
  - 3 CHECK `WAVE64`: `-mno-wavefrontsize64` comments and `#error` wave32 guard.
  - 2 CHECK `ATOMIC_OR_VOLATILE`: 1 `atomicOr` per wave in Stage 1 epilogue mask emit; `asm volatile` VGPR cap in cold slow decode.
  - 2 CHECK `BARRIER_ADDED`: `bench_flush_kernel` shared reduction barriers (`__syncthreads`).
  - 2 CHECK `ALLOC_IN_PATH`: one-time buffer setup before benchmark sweep.

## Low / Non-Blocking Observations

1. **`flash_prefill_ffn_bench.hip:958-972` & `1072-1080` (Low):** `sub_ftz_rows` increments per row, so if rows were ever mixed *across* rows (`0 < sub_ftz_rows < M`), `hw_ftz` reports `0` while `sub_bad` stays `0` and `parity_ok` passes. Adding `sub_ftz_rows == 0u || sub_ftz_rows == M` would catch cross-row inconsistency too. Not blocking because real silicon runs uniform hardware across all rows and `h_ab_diffs == 0` / `y_ab_diffs == 0` still holds.
2. **`flash_prefill_ffn_bench.hip:477, 493` (Informational):** `run_arm_b_full`/`run_arm_b_w1` pass `tile_nz_required_bytes(sc.M, sc.Nmid)` directly to `launch_mxfp4_w1_relu2_bf16_tilemask`. Safe for all 8 current shapes (`Nmid` 7168 and 7552 give `G = 224` and `236`, both multiples of 4), but rounding to 4 bytes there would future-proof any `Nmid % 128 == 64` shape.
3. **`flash_prefill_ffn_spec.hpp:1233-1240` (Informational):** In `SPECIAL_H`, forced row 0 (`sc=0, nib=0x11`) maps buggy fast `-Inf` through `relu2(-Inf) == 0x0000`, matching FTZ `0x0000`. A forced `sc=0, nib=0x99` row would wrap to `+Inf -> relu2 = 0x4380` even if both arms had the bug. Not blocking because `SPECIAL_Y` row 7 (`sc=0, nib=0x11`) already catches a shared `sc=0` fast-path bug (`Y[:,7] = NaN`), and `SPECIAL_H` random rows catch any single-arm bug (`584` diffs on row 0).

## Final Verdict & Safe Silicon Command

- **Verdict:** **`APPROVE`** (zero blocking findings; ready for lead-orchestrated controlled silicon verification on `framework-3`).
- **Exact safe CLI command (on target node after lead deploy):**

```bash
./flash_prefill_ffn_bench --reps 10 --warmup 2 --flush-mb 64
```

## Cleanup & Integrity Proof

- Temp directory `/tmp/rev-micro17b-a/` deleted and verified absent: `TMP_ABSENT_OK`.
- Tracked repository files untouched (`git status --short` clean; only this untracked report exists under `work/review-micro17b-a/REPORT.md`).
- No `hipcc`, `ssh`, `scp`, `cargo`, GPU execution, or `hw-runs/` access occurred; all CPU commands were pinned to CPU 1 (`taskset -c 1`).
- End SHA-256 checksums and permissions (`0555`/`0444`) match Start and Pinned values 5/5 (`START == END == PINNED`).
