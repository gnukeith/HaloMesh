# LN-REV-MICRO17C: Stage 4 Re-Review (Reviewer A) of Track 3 `flash_prefill_ffn_bench` v3 (`LD-DEC25`)

**Verdict: `APPROVE`**

## What this change does

v3 is a small fixture and validator hardening update on top of v2 (`LD-DEC24`) with zero GPU kernel changes. It closes the `LA-REV-MICRO17B` blocker by adding an isolated `sc=0, nib=0x99` negative-weight row in `SPECIAL_H` that exposes fast-only decode even under gfx1151 WMMA BF16 input FTZ, rejects partial mixed-row FTZ outcomes in both `SPECIAL_H` and `SPECIAL_Y`, and standardizes 4-byte word rounding for `tile_nz` via `tile_nz_word_bytes()` across the launch validator and benchmark harness.

## Changes and why

| File | What changed | Why |
|---|---|---|
| `flash_prefill_ffn_spec.hpp` | Added `sub_ftz_rows_ok(M, ftz_rows)`, `tile_nz_word_bytes(M, n_mid)` (+ `static_assert`), wired `w1_fused_launch_error` to `tile_nz_word_bytes`, added isolated `n=7` (`sc=0, nib=0x99`) in `fill_special_w1_h` and shifted canonical-zero nibble pattern row `7 -> 8`. | Makes fast-only decode observable on `sc=0` even when HW WMMA flushes BF16 subnormals to zero, enforces uniform FTZ behavior across all M rows, and unifies 32-bit `atomicOr` mask sizing. |
| `flash_prefill_ffn_bench.hip` | Added `neg_sc0_bad` (`hp[7] != 0x0000`) to `phase_special_h` parity gate and output log (`row0_h_neg_sc0`), wired `sub_ftz_rows_ok` into `phase_special_h` and `phase_special_y`, switched all 6 `tile_nz` byte-count call sites to `tile_nz_word_bytes`. | Fails fast on correlated fast-only decode bugs, rejects partial FTZ rows, and ensures future `Nmid % 128 == 64` shapes stay aligned to 4-byte `atomicOr` words. |
| `test_flash_prefill_ffn.cpp` | Added `SPECIAL_H` col 7 slow/fast bit checks and 64-row fast-only negative control (`CAL_SPECIAL_NEG`), `sub_ftz_rows_ok` uniform/mixed unit checks, and `M=64, Nmid=7232` (`226 -> 228 B`) word-rounding validator tests. | Proves every v3 guard fails when its underlying behavior breaks. |
| `flash_prefill_ffn_gfx1151.hip` | Unchanged (byte-identical to v1 and v2). | Zero kernel churn; preserves prior silicon parity and register budget. |

## Findings

### Blocking

None.

### Should fix

None.

### Nits (informational, non-blocking)

1. **`flash_prefill_ffn_bench.hip:691,734` (`scan_h_and_mask`)**: `res.mask_bytes_total` and `res.zero_mask_bytes` count up to `mask_bytes = tile_nz_word_bytes(M, Nmid)` rather than `tile_nz_required_bytes(M, Nmid)`. For all 8 shapes in `kShapes` (`Nmid=7168` gives `G=224`, `Nmid=7552` gives `G=236`), both values are exact multiples of 4 so there is zero effect on any current shape or parity check. If a future shape ever adds `Nmid % 128 == 64` with odd `ceil(M/64)`, splitting `req_bytes = tile_nz_required_bytes(M, Nmid)` for `skip_k32_pct` stats while keeping `tile_nz_word_bytes` for memcpy/poison/compare will avoid counting the 2 trailing zeroed padding bytes as skipped K32 blocks.

## Verification evidence (CPU 1 pinned, no hipcc/ssh/scp/cargo/GPU/hw-runs)

1. **Pinned artifacts, modes, and kernel identity (`START == END == PINNED`)**:
   - Directory mode `0555`; binary `0555`; all 4 source files `0444`.
   - `sha256sum -c SHA256SUMS`: 5/5 OK at both start and end, matching all 5 pinned digests:
     - `flash_prefill_ffn_bench`: `ddf0548e32b940abe634d9d3029e429aea77619f06295e40bca9a78d052121bf`
     - `flash_prefill_ffn_spec.hpp`: `e66f13658e7244dba7ff32338b397555223221a27d1282d9a938918a2ebcfcc6`
     - `flash_prefill_ffn_gfx1151.hip`: `f26f44763ebebf024fe21ba407b36fdb4535c53549cbbfd3130ba76204722277`
     - `flash_prefill_ffn_bench.hip`: `16e1715c9e91ecfdb6b0b67f12aa6a718f302c2432babe3308736640d6371846`
     - `test_flash_prefill_ffn.cpp`: `4993f22a43eac9fef1d7b4309d8a904777da8b3fbda5f77225705a869fb9ed97`
   - `cmp -s` of `flash_prefill_ffn_gfx1151.hip` vs `flash_prefill_ffn_wmma` (v1) and `flash_prefill_ffn_wmma_v2` (v2): IDENTICAL.
   - Offline `llvm-objdump -d --mcpu=gfx1151` and `llvm-readelf -n` on the extracted `gfx1151` device offload bundle vs v2: `ASM_IDENTICAL`, `NOTES_IDENTICAL`, zero section header diffs.
   - Host strings inside `flash_prefill_ffn_bench` contain `neg_sc0_bad=%u` and `row0_h_neg_sc0=0x%04x`, confirming the binary was built from v3 source.

2. **ISA audit (`audit_isa.py -v gfx1151` on `/tmp/rev-micro17c-a/flash_prefill_ffn_bench`)**:
   - `{'kernels': 6, 'images': 1, 'wmma': 24, 'bpermute': 0, 'bfi': 0}`: `gfx1151` wave32, zero VGPR/SGPR spills, zero scratch/dynamic stack/private segment, zero FP64.
   - Kernel table matches `audit.log` identically: `dequant` (27 VGPR, 14 SGPR, 0 LDS, 0 WMMA), `bf16_wmma_gemm` (90, 16, 8192, 8), `relu2_bf16_act` (18, 9, 0, 0), `mxfp4_w1_relu2_bf16_tilemask` (89, 24, 9216, 8), `mxfp4_w2_wmma_skip` (88, 25, 9216, 8), `bench_flush` (7, 14, 1024, 0).

3. **Delta math and mutation checks**:
   - `sc=0, nib=0x99`: slow decode yields `0x8020` (`-2^-128`); both non-FTZ (`dot < 0`) and gfx1151 HW-FTZ (`dot == +-0`) yield `relu2 -> 0x0000` on 100% of rows (`neg_sc0_bad=0`). Buggy fast-only decode wraps `0xBF00 + 0xC080` to `0x7F80` (`+Inf`, immune to FTZ), yielding `relu2(+Inf) = 0x4380` on 64/64 rows (`CAL_SPECIAL_NEG sc99_slow_w=0x8020 fast_w=0x7f807f80 slow_h=0x0000 fast_h=0x4380 fast_bad_rows=64/64 neg_sc0_bad=0`).
   - Three temp-copy mutations confirmed red-to-green sensitivity:
     - M1 (force `simulate_w1_fused_cpu` fast-only): exit 1, `neg_sc0_bad=64`, 2 failures.
     - M2 (`sub_ftz_rows_ok` always true): exit 1, fails `sub_ftz_rows partial mixed rows rejected`.
     - M3 (`tile_nz_word_bytes` unrounded): exit 1, 4 validator/rounding failures.

4. **Host tests and sanitizers**:
   - GCC (`g++ -O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math`): exit 0, 0 stderr, `HOST_TESTS_PASS`.
   - System Clang 23.1.8 (`/usr/bin/clang++ -O1 -g -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math -fsanitize=address,undefined -fno-sanitize-recover=all -fdenormal-fp-math=ieee`, `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`, `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`): exit 0, 0 stderr, stdout byte-identical to GCC (`GCC_EQ_ASAN_STDOUT: IDENTICAL`).

5. **Binary hygiene and slowdown scan**:
   - `ldd`: links only standard `/lib64/` system libraries (`libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`, transitive ROCm/system libs); zero `RPATH`/`RUNPATH`.
   - `strings -a` on `flash_prefill_ffn_bench` and `grep` across all 4 source files + v3 `REPORT.md`: zero `/home/user/` or `/home/` hits.
   - `performance` slowdown scan (`perf_redflag_scan.py`): zero kernel changes vs v1/v2; `flash_prefill_ffn_gfx1151.hip` has 0 HIGH hits and 3 CHECK hits (line 32 wave32 `#error` guard: false positive; line 181 `asm volatile` in cold `decode_b_slow`: justified, unchanged from v1/v2; line 390 epilogue `atomicOr` on `tile_nz`: justified, unchanged from v1/v2). All bench hits are host harness/parity/reporting code outside GPU hot loops.

## Safe CLI command (target gfx1151 node)

```bash
./flash_prefill_ffn_bench --reps 10 --warmup 2 --flush-mb 64
```

(Static memory cap `< 240 MiB`: `total_bound_mib=236.611`, `tracked_buffers_mib=236.486`.)

## Cleanup proof

- `TMP_ABSENT_OK`: `/tmp/rev-micro17c-a` deleted and verified absent.
- `git status`: zero modified or staged tracked files (only untracked `work/review-micro17c-a/REPORT.md`).
- `END SHA == START SHA == PINNED`: all 5/5 `sha256sum -c SHA256SUMS` checks pass and file/directory modes (`0555`/`0444`) are unchanged.
