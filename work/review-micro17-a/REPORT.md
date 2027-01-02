# LN-REV-MICRO17: Independent Stage 4 Pre-Deploy Review (Reviewer A, an independent reviewer)

- **Target:** Track 3 `flash_prefill_ffn_bench` (cold-prefill MXFP4 FFN `W1 -> relu^2 -> W2` with exact 16x16 activation-tile zero-K skipping on `gfx1151`)
- **Author:** DeepSeek (`LD-DEC21`)
[Local workflow details omitted.]
- **Date:** 2026-12-30
- **Containment:** CPU 6 pinned (`taskset -c 6`), zero edits to tracked repo files or global config/skills, zero writes to locked pinned directory, zero `hipcc`/`ssh`/`scp`/`cargo`/GPU/`hw-runs/` access.
- **Verdict:** **`APPROVE`** (zero Critical or High findings; three Low/Should-Fix items noted for future production header integration and follow-up benchmark hardening).

## What this change does

This standalone benchmark and kernel suite implements a two-kernel `gfx1151` wave32 MXFP4 prefill FFN (`Arm B`) and checks it bit-for-bit against an unfused five-kernel dequant-plus-BF16-WMMA baseline (`Arm A`) across eight target shapes (routed expert and dense TP3, `M in {64, 128, 160, 256}`) and seven sparsity modes. Stage 1 fuses MXFP4 `W1` dequantization, `v_wmma_f32_16x16x16_bf16`, deterministic `relu^2 -> BF16` conversion, and exact 16x16 nonzero tile mask emission (`tile_nz`). Stage 2 skips entire 64x32 CTA blocks in `W2` only when `w2_finite != 0` (all `W2` UE8M0 scale bytes `< 253`) and the block's `tile_nz` mask byte is `0`, preserving `0 * Inf = NaN` and `0 * NaN = NaN` whenever any `W2` scale byte is `>= 253`.

## Verdict

**`APPROVE`** for controlled silicon execution of the pinned `flash_prefill_ffn_bench` binary. Every start/end SHA-256 hash and file mode matches the pinned manifest, the `gfx1151` ISA and `.kd` descriptors satisfy every constraint (wave32, 0 spills, 0 scratch, 0 FP64, 0 `ds_bpermute`, 8 WMMA per GEMM/W1/W2 kernel, `ieee=1, round32=0, denorm32=3, denorm16_64=3`, 9,216 B LDS strictly in bounds, CTA-uniform skip control flow with a single non-divergent `s_barrier`), exact mathematical and lossless invariants hold, all host tests pass under GCC `-O2`, Clang UBSan, and Clang ASan+UBSan, peak memory stays at `236.486 MiB` tracked (`236.611 MiB` static bound) `< 240 MiB` at `--flush-mb 64`, and the binary passes `ldd`, `readelf -h`, and privacy `strings` checks cleanly.

**Exact safe CLI command for controlled silicon run:**

```bash
./flash_prefill_ffn_bench --reps 10 --warmup 2 --flush-mb 64
```

Expected pass gate on silicon: exit code `0`, `8/8` `EXACT` `PASS` (`h_pre_zero=0 h_pre_sat=0 h_pre_active=M*N_mid w2_finite=1`), `8/8` `SPECIAL_H` `PASS`, `8/8` `SPECIAL_Y` `PASS` (`w2_finite=0`, `guard_block_zero=1`, `guard_nan_bad=0`, `finite_bad=0`, `subnormal_ratio_bad=0`), `56/56` `RESULT` `PASS` (`y_ab_diffs=0 mask_diffs=0`), `SIZE_BUDGET ... tracked_peak_mib=236.486 cap_mib=240.000`, and `BENCH_SUMMARY shapes=8 modes=7 cases=56 parity=PASS speed=PASS verdict=PASS`.

---

## Findings

### Blocking

None.

### Should fix (non-blocking for pinned bench run; fix before production header reuse)

1. **`flash_prefill_ffn_spec.hpp:533`: Unsigned underflow in `parse_u32_strict` when `hi < 9` (Low, Level 4 verified)**
   - **Failure scenario:** Line 533 checks `if (v > (hi - d) / 10u) return false;` without first checking `d > hi`. When a caller passes `hi < 9` and an input whose digits are all `> hi`, `hi - d` wraps around `uint32_t`. Reproduced directly: `parse_u32_strict("4294967296", 0u, 0u, out)` returns `true` with `out = 0`.
   - **Why non-blocking here:** Every call in `flash_prefill_ffn_bench.hip` uses `hi in {64, 1000}` (`>= 9`), so `hi - d` can never underflow for any decimal digit `d in 0..9`. Verified across all invalid bench CLI inputs including `4294967296`, `4294967295`, `999999999999`, `65`, `1001`, `-1`, `+1`, `10x`, and empty strings (`BENCH_BAD_PASS=0`).
   - **Suggested fix:** Change line 533 to `if (d > hi || v > (hi - d) / 10u) return false;`.

2. **`flash_prefill_ffn_spec.hpp:502` and `flash_prefill_ffn_gfx1151.hip:691`: `tile_nz` byte-size validator allows non-4-byte-multiple buffers despite 32-bit `atomicOr` (Low, Level 3 traced)**
   - **Failure scenario:** `w1_fused_launch_error` only requires `mask_bytes >= tile_nz_required_bytes(M, N_mid)`. For a valid dimension such as `M = 64, N_mid = 64` (`N_mid % 64 == 0`), `tile_nz_required_bytes(64, 64) == 2` bytes. `launch_mxfp4_w1_relu2_bf16_tilemask` calls `hipMemsetAsync(tile_nz, 0, 2, stream)` and `mxfp4_w1_relu2_bf16_tilemask_kernel` executes 32-bit `atomicOr(&tile_nz[0], ...)`, which reads/writes 2 bytes past a tightly sized 2-byte buffer.
   - **Why non-blocking here:** All eight shapes in `flash_prefill_ffn_bench.hip` have `N_mid in {7168, 7552}` (both multiples of 128, so `mask_bytes in {224, 448, 672, 896, 236, 472, 708, 944}` are all exact multiples of 4) and allocate `d.tile_nz` as 4,096 bytes (`1024 uint32_t`). Zero out-of-bounds access can occur in the benchmark binary.
   - **Suggested fix:** Require `const uint32_t alloc_bytes = (tile_nz_required_bytes(M, N_mid) + 3u) & ~3u;` in `w1_fused_launch_error` and pass `alloc_bytes` to `hipMemsetAsync`.

3. **`flash_prefill_ffn_bench.hip:849,882,987,1139`: Arm A `y_a` and Arm B `y_b` share the identical poison byte `0x55u` (Low, Level 4 verified)**
   - **Failure scenario:** `poison_common` fills `arm_b_y(d)` with `0x55u` and callers fill `d.y_a` with the same `0x55u`. In our no-op mock run, all 56 `TIMING` `RESULT` lines reported `y_ab_diffs=0` (though all 56 still failed closed via `mask_diffs > 0`, `EXACT` failed via `yref`, and `SPECIAL_Y` failed via `guard_nan_bad`/`ratio_bad`). If W1 succeeded and a shared bug caused both Arm A W2 and Arm B W2 to leave an output row unwritten in `TIMING`, `0x55555555 == 0x55555555` would mask that unwritten row in `y_ab_diffs`.
   - **Why non-blocking here:** `EXACT` checks every element of both `y_a` and `y_b` against an independent CPU `yref` on every shape, and `SPECIAL_Y` verifies non-poisoned NaN and `2x` subnormal outputs across every row `0..M-1`.
   - **Suggested fix:** Poison `arm_b_y(d)` with a distinct byte (for example `0x33u`) so any shared unwritten element fails `y_ab_diffs` immediately.

### Nits

1. **Author `REPORT.md:154` typo:** The author's pasted `audit_isa.py` snippet lists `17` VGPR for `relu2_bf16_act_kernel`, whereas both `audit.log` and the pinned binary metadata report `18` VGPR.

### Silicon verification note (not verifiable offline)

- `SPECIAL_H` and `SPECIAL_Y` isolate `sc=0` and `sc=1` with nibble `0x11` (`0.5 * 2^-127 = 2^-128` -> BF16 `0x0020`, and `0.5 * 2^-126 = 2^-127` -> BF16 `0x0040`), which are BF16 subnormals. The `.kd` descriptors correctly set `denorm32=3` and `denorm16_64=3` (preserve input/output denormals) so VALU decode preserves them bit-exactly. Whether `gfx1151` hardware `v_wmma_f32_16x16x16_bf16` preserves or flushes BF16 input subnormals cannot be proven offline without silicon. Both `SPECIAL_H` (`sub_bad`) and `SPECIAL_Y` (`subnormal_ratio_bad`) fail closed if hardware flushes BF16 WMMA subnormal inputs to zero, so the first silicon run will resolve this unambiguously.

---

## Checklist Verification Evidence

### 1. Integrity and permissions (`START == END == PINNED`)

Pinned directory: `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/flash_prefill_ffn_wmma` (mode `555` at start and end).

| File | Mode (start / end) | Verified SHA-256 (start == end == pinned) | `sha256sum -c` |
|---|---|---|---|
| `flash_prefill_ffn_bench` | `555` / `555` | `d882d6575ea700371c3e5ebaa0e8ddcf7d3b89a1883ccbd69c230ba90f2c52e4` | OK |
| `flash_prefill_ffn_spec.hpp` | `444` / `444` | `39acb70931f85f2323a454c33c7e7c584961a8b99825eb0b4bf688385c023c5e` | OK |
| `flash_prefill_ffn_gfx1151.hip` | `444` / `444` | `f26f44763ebebf024fe21ba407b36fdb4535c53549cbbfd3130ba76204722277` | OK |
| `flash_prefill_ffn_bench.hip` | `444` / `444` | `41edd4b0eff990d2abdec9642aa783691bae9d22baff0f0f472988d4ba741994` | OK |
| `test_flash_prefill_ffn.cpp` | `444` / `444` | `63715f0c9e2773f3f476481eb335e50e8ed0c1ab2020973306bb6e790ae982a1` | OK |

### 2. Independent `gfx1151` ISA, `.kd`, LDS, and Disassembly Audit

Ran `PATH="/usr/lib64/rocm/llvm/bin:$PATH" taskset -c 6 python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py -v gfx1151 /tmp/rev-micro17-a/flash_prefill_ffn_bench` and diffed against `audit.log`:

- Diff against `audit.log`: **identical** except for the expected `/tmp/rev-micro17-a/flash_prefill_ffn_bench` path prefix on the final summary line.
- Summary: `6` kernels, `1` `gfx1151` image, `24` WMMA (`8` each in `bf16_wmma_gemm_kernel`, `mxfp4_w1_relu2_bf16_tilemask_kernel`, `mxfp4_w2_wmma_skip_kernel`), `0` `ds_bpermute_b32`, `0` `v_bfi_b32`, `0` VGPR spills, `0` SGPR spills, `0` dynamic stack, `0` private segment (scratch), `0` FP64 instructions, all `wave32`, zero `hipLaunchCooperativeKernel` calls.

Decoded `.kd` kernel descriptors from `.rodata` of extracted `image.0.hipv4-amdgcn-amd-amdhsa--gfx1151`:

| Kernel | VGPR | SGPR | LDS (B) | Priv | WMMA | `rsrc1` | `float_mode` | `round32` | `denorm32` | `denorm16_64` | `ieee` | `wave32` |
|---|---:|---:|---:|---:|---:|---|---|---|---|---|---|---|
| `dequant_mxfp4_to_bf16_kernel` | 27 | 14 | 0 | 0 | 0 | `0xe0af0003` | `0xf0` | 0 | 3 | 3 | 1 | 1 |
| `bf16_wmma_gemm_kernel` | 90 | 16 | 8192 | 0 | 8 | `0xe0af000b` | `0xf0` | 0 | 3 | 3 | 1 | 1 |
| `relu2_bf16_act_kernel` | 18 | 9 | 0 | 0 | 0 | `0xe0af0002` | `0xf0` | 0 | 3 | 3 | 1 | 1 |
| `mxfp4_w1_relu2_bf16_tilemask_kernel` | 89 | 24 | 9216 | 0 | 8 | `0xe0af000b` | `0xf0` | 0 | 3 | 3 | 1 | 1 |
| `mxfp4_w2_wmma_skip_kernel` | 88 | 25 | 9216 | 0 | 8 | `0xe0af000a` | `0xf0` | 0 | 3 | 3 | 1 | 1 |
| `bench_flush_kernel` | 7 | 14 | 1024 | 0 | 0 | `0xe0af0000` | `0xf0` | 0 | 3 | 3 | 1 | 1 |

Disassembly checks on `mxfp4_w1_relu2_bf16_tilemask_kernel` (`6,379` instr) and `mxfp4_w2_wmma_skip_kernel` (`1,517` instr):

- **LDS bounds (`9,216 B`):**
  - `s_a[2]` double buffer occupies `[0, 8192)`: `ds_store_b128` writes at `slot*4096 + aj*1024 + swizzled_row*16` (`max = 8176 + 16 = 8192`); all 16 `ds_load_b128` instructions read within `[0, 8192)` (`max offset 3840 + base 4096 + 240 = 8176`, `+16 = 8192`).
  - `s_lut[256]` occupies `[8192, 9216)`: `init_lut` writes `0x2000 + 4*tid` and `0x2200 + 4*tid` covering `[8192, 9216)`; all 8 fast-path `ds_load_b32 ..., offset:8192` mask their VGPR index to `0x3fc`, keeping reads strictly inside `[8192, 9216)`. Zero overlap or OOB access.
- **`s_barrier` placement and double-buffer safety:**
  - `w1`: Single static `s_barrier` at `0x6AB8` preceded by `s_waitcnt lgkmcnt(0)` (`0x6AB4`), after `init_lut` and `stage_a` (`ds_store_b128`) and strictly before any LUT `ds_load_b32` (`0x77E4+`) or A-tile `ds_load_b128` (`0x7A78+`). Loop trip count `G = K >> 5` is CTA-uniform; alternating `slot = b & 1` ensures `s_a[slot]` is never overwritten until all waves pass the prior iteration's barrier.
  - `w1` tilemask epilogue: Full `exec_lo` is restored before each wave `__any(nz)` check (`m = 0..3`), out-of-bounds rows (`row >= M`) contribute `0`, and lane 0 (`v52 == 0`) issues one `global_atomic_or_b32` (`0xF0E4`) only when `tile_nibble != 0`, at byte offset `((nib_idx >> 1) & 0x7FFFFFFC) == (nib_idx >> 3) * 4` with shift `(nib_idx & 7) << 2`.
  - `w2`: Single static `s_barrier` at `0xF868` preceded by `s_waitcnt lgkmcnt(0)` (`0xF864`), after `init_lut` and `stage_a` (`ds_store_b128`) and strictly before LUT `ds_load_b32` (`0x105A4+`) and A-tile `ds_load_b128` (`0xF644+`).
- **`w2` zero-block skip uniformity and guard condition:**
  - `mask_row = tile_nz + (K >> 5) * blockIdx.x` is held in scalar pair `s[19:20]` (CTA-uniform); `w2_finite` is in scalar `s11` (inverted into `s16`).
  - Both skip loops load `mask_row[b]` via `global_load_u8` with zero VGPR offset (`v1 == 0` at `0xF2DC`; `v56 == 0` at `0x10824`, verified never clobbered anywhere in `w2.s`). Because `tile_nz` is read-only throughout `w2`, all 4 waves see identical bytes and follow the exact same sequence of active blocks and `slot ^= 1` flips.
  - When `have == false` (all blocks zero while `w2_finite != 0`), all 4 waves bypass prefetch and the `s_barrier` loop together (`0xF420 -> 0xF4A4 -> 0xF55C -> 0x108FC`) and write `+0.0f` to `y`. Zero barriers exist inside divergent control flow.
  - Skip only triggers when `w2_finite != 0` (`s11 != 0`) AND `mask_row[b] == 0`. When `w2_finite == 0`, `s0`/`s16` bypass both skip scans (`0xF278..0xF294`, `0x107D8..0x107E4`) so every block executes on the standard ascending-K WMMA path.
- **Wave-uniform slow/fast scale guard:** Both `w1` (`0x6A70..0x6ABC`) and `w2` (`0xF824..0xF86C`) test `(uint32_t)(sc - 253) < 0xFFFFFF05` across all 32 lanes via `vcc_lo` and `s_cbranch_vccz`, taking the slow canonical decode whenever any lane in the wave has `sc in {0, 1, 253, 254, 255}`.

### 3. Exact Mathematical, Lossless Parity, Memory Budget, and Security Audit

- **Bit-exact `tile_nz` and impossibility of `-0.0`:**
  - `relu2_f32(y)` returns canonical `0x7FC00000` on NaN, `+0.0f` (`0x00000000`) on `!(y > 0.0f)`, and `r * r` (non-negative product, sign bit `0 XOR 0 = 0`) on `y > 0.0f`. `f32_bits_to_bf16_rne` preserves sign bit 0 and maps NaN to `0x7FC0` (nonzero). Independently checked across all 65,536 BF16 inputs and 200,000 near-zero FP32 subnormals/normals (`RELU2_NEGZERO_CHECK negzero_bf16=0`). Thus a 64x32 block has `mask_row[b] == 0` iff every valid `(row < M)` entry in `H_bf16` is bit-exact `+0.0` (`0x0000`).
- **`w2_finite` guard (`sc >= 253`):**
  - Exhaustively verified across all `16 x 256 = 4,096` `(nib, sc)` pairs (`W2_FINITE_BOUNDARY lt253_nonfinite=0 ge253_has_nonfinite_count=3/3`): `sc <= 252` always decodes to finite BF16 (max `6 * 2^125 = 1.5 * 2^127 = 0x7F40`), while `sc in {253, 254, 255}` all produce `+-Inf` or `qNaN`.
  - `scales_all_finite_for_skip` checks `scales[i] >= 253u` across every `W2` scale byte (`N_out * (N_mid / 32)`). Under RNE (`round32=0`), with initial `acc = +0.0f`, `acc` cannot become `-0.0f` by induction, so skipping a `+0.0 * finite` block is bit-exact; whenever any `W2` scale is `>= 253`, `w2_finite = 0` disables skipping so `0 * Inf = NaN` and `0 * NaN = NaN` are never dropped.
- **Fixture calibration and exactness (independently verified on full `M = 256` shapes):**
  - `EXACT` W1 uses `svals {119..124}` (`K <= 2048`) and `{117..122}` (`K > 2048`):
    - `routed_expert` (`M=256, K=1536`): `min_acc=23.4966, max_acc=123.9849`, `zero=0, active=1,835,008, sat=0`, `H_bf16` strictly integers in `[207, 256]` (`h_lt_128=0, h_nonint=0`).
    - `dense_tp3` (`M=256, K=5632`): `min_acc=44.6118, max_acc=90.2924`, `zero=0, active=1,933,312, sat=0`, `H_bf16` strictly integers in `[252, 256]` (`h_lt_128=0, h_nonint=0`).
    - W1 worst-case units: `1152 * 2^11 = 2.36M < 2^24` (`K=1536`), `1056 * 2^13 = 8.65M < 2^24` (`K=5632`); W2 worst-case units: `7552 * 256 * 4 * 2 = 15.47M < 2^24`. Every product and partial sum is FP32-exact regardless of accumulation order.
  - `SPECIAL_H` and `SPECIAL_Y`: Verified isolated `sc=0/1` `0x11` subnormal rows (`SPECIAL_Y_FULL M=256`: `ratio_bad=0` on both routed `min_y0=8.28e-36` and dense `min_y0=6.77e-36`), `sc=255/254/253` guard rows in the zero-mask last K32 block with `w2_finite=0`, explicit `w_bf16` poisoning before parity arms, zeroed `flush`/`sink`, strict `parse_args`, and post-arm / post-shape / final `hipGetLastError()` checks.
- **Memory budget (`< 240 MiB` at `--flush-mb 64`, zero off-by-one overflow):**
  - `kGpuBoundBytes = 211,853,328 B` (`202.039 MiB`)
  - `kHostBoundBytes = 36,251,648 B` (`34.572 MiB`, including `128 KiB` slack for timing vectors/stack `<= 32 KiB`)
  - `kTotalBoundBytes = 248,104,976 B` (`236.611 MiB < 240.000 MiB`, `3.389 MiB` headroom)
  - Verified live via ASan+UBSan mock bench at `--flush-mb 64`: `tracked_peak_mib=236.486` (`247,973,904 B`), zero sanitizer errors, `MemTracker::add` rejects overflow/cap exceedance before every `new` / `hipMalloc` with rollback on failure.
- **Security audit coverage (Quick/Pre-Deploy Review depth):**
  - **Entry points enumerated (7/7 reviewed):** `main`/`parse_args` CLI (`flash_prefill_ffn_bench.hip:148`), plus 5 host launch wrappers (`launch_dequant_mxfp4_to_bf16`, `launch_bf16_wmma_gemm`, `launch_relu2_bf16_act`, `launch_mxfp4_w1_relu2_bf16_tilemask`, `launch_mxfp4_w2_wmma_skip`) and `parse_u32_strict` (`flash_prefill_ffn_spec.hpp:526`).
  - **Applicable checklists reviewed:** Input validation, integer overflow, memory safety/bounds, resource/OOM caps (`< 240 MiB`), secrets/PII hygiene. Network/auth/SQL/XSS/SSRF/filesystem checklists are N/A (standalone local compute microbenchmark with zero network, auth, or file I/O).
  - **Scans run:**
    - `ml_redflag_scan.py --files` (4 source files): **0 hits** (clean).
    - `perf_redflag_scan.py --files` (4 source files): `125` hits (`21 HIGH`, `104 CHECK`), all triaged:
      - `HIGH DEBUG_BUILD` (2): `-ffp-contract=off -fno-fast-math` in build-command comments (False positive; strict-FP release flags).
      - `HIGH BLOCKING_COPY` (15) + `HOST_SYNC` (4): host parity setup/poison/readback and warmup/final/event syncs outside kernel hot paths (Justified).
      - `CHECK FP64_IN_KERNEL` (57): host `double` ceiling/stats/test code; device ISA has `0` FP64 instructions (False positive).
      - `CHECK LOGGING_IN_PATH` (29): host benchmark/test `printf`/`fprintf` (Justified).
      - `CHECK SLOW_IMPL_SELECTED` (9): CPU test/reference oracle (Justified).
      - `CHECK WAVE64` (3): `-mno-wavefrontsize64` and `#error` wave32 guard (False positive).
      - `CHECK ATOMIC_OR_VOLATILE` (2): one lane-0 `atomicOr` per 64x64 tile in W1 epilogue; `asm volatile` VGPR cap in cold slow decode (Justified).
      - `CHECK BARRIER_ADDED` (2): flush reduction `__syncthreads()` in non-timed cache-flush kernel (Justified).
      - `CHECK ALLOC_IN_PATH` (2): startup `hipMalloc`/`hipFree` in `DevBuf` before timing loop (Justified).

### 4. Independent Host Tests and Binary Hygiene (CPU 6)

- **GCC `-O2 -Wall -Wextra -Werror`:** compiled with 0 warnings, exited `0`, `HOST_TESTS_PASS`.
- **Clang `-O1 -g -fsanitize=undefined -fno-sanitize-recover=all`:** compiled with 0 warnings, exited `0`, stdout byte-identical to GCC (`cmp` OK).
- **Clang `-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all`:** compiled with 0 warnings, exited `0`, stdout byte-identical to GCC (`cmp` OK).
- **Mock-HIP ASan+UBSan bench run (`flash_prefill_ffn_bench.hip` at `--reps 1 --warmup 0 --flush-mb 64`):** compiled with `-Wall -Wextra -Werror`, `0` stderr lines, `0` ASan/UBSan violations, all 13 invalid CLI flags exit `2` with `BENCH_ARG_ERROR`, `SIZE_BUDGET` confirmed `tracked_peak_mib=236.486`, all 8 `EXACT` shapes report `h_pre_zero=0 h_pre_sat=0 h_pre_active=M*N_mid w2_finite=1`, all 8 `SPECIAL_Y` shapes report `w2_finite=0`, and no-op mock kernels fail closed (`parity=FAIL`, exit `1`).
- **Binary hygiene on `/tmp/rev-micro17-a/flash_prefill_ffn_bench`:**
  - `readelf -h`: ELF64 x86-64 `DYN` (PIE), System V ABI.
  - `ldd`: standard ROCm and system shared libraries only (`libamdhip64.so.7`, `libhsa-runtime64.so.1`, `libdrm_amdgpu.so.1`, `libstdc++.so.6`, `libm.so.6`, `libc.so.6`, etc.).
  - `strings` privacy check: `STRINGS_PRIVACY_CLEAN` (zero `/home/`, username, private IP, personal hostname, or secret strings). `.debug_str`/`.debug_line_str` contain only Fedora distro glibc `atexit.c` startup object metadata; `.comment` shows `clang version 22.0.0.rocm`, `LLD 22.0.0`, and Red Hat GCC `16.2.1`.

---

## Cleanup Verification

- Removed `/tmp/rev-micro17-a/` (copied artifacts, ISA dumps, test binaries, mock HIP header) -> verified **`TMP_ABSENT_OK`**.
- Re-ran `stat` and `sha256sum -c SHA256SUMS` on the locked pinned directory at end -> **`END SHA-256 == START SHA-256 == PINNED`**, all modes unchanged (`0555`/`0444`).
- Worktree `git status`: zero modified tracked files; only requested untracked `work/review-micro17-a/REPORT.md` created.
