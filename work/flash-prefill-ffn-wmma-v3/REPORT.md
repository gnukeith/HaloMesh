# LD-DEC25: Track 3 `flash_prefill_ffn_bench` v3 (v2 -> v3 polish)

Closes `LA-REV-MICRO17B` blocker (fast-only `sc=0, nib=0x99` decode invisible in `SPECIAL_H`) and the three `LN-REV-MICRO17B` low/informational notes. No kernel changes: `flash_prefill_ffn_gfx1151.hip` stays byte-identical to v1/v2.

## Changes

1. **`SPECIAL_H` isolated `sc=0, nib=0x99` row (H col 7)**
   - `flash_prefill_ffn_spec.hpp:fill_special_w1_h`: forced row `n=7` is `sc=0`, first K32 block bytes all `0x99` (nibbles `0x9 = -0.5`), isolated (`b>=1` nibbles 0, scale 120). Canonical-zero nibble pattern row moved `7 -> 8`.
   - Slow BF16 weight `0x8020` (`-2^-128`) -> negative dot -> `relu^2` = `+0.0` (`0x0000`) (HW-FTZ flush also gives `+0.0`). Buggy fast pair `0x7F807F80` (`+Inf`) -> dot `+Inf` -> `relu^2` clamps to `256.0` = `0x4380` (nonzero), so fast decode fails every row.
   - `flash_prefill_ffn_bench.hip:phase_special_h`: requires `hp[7] == 0x0000` for all rows; `neg_sc0_bad` added to `parity_ok` and log (`row0_h_neg_sc0`).
   - `test_flash_prefill_ffn.cpp`: checks slow/fast weight bits (`0x8020` / `0x7F807F80`), slow H col 7 = `0x0000`, and fast WMMA negative control `fast_bad_rows=64/64` (`CAL_SPECIAL_NEG`).

2. **Reject partial mixed `sub_ftz_rows`**
   - `sub_ftz_rows_ok(M, rows)` (`rows == 0 || rows == M`) in `spec.hpp`.
   - `phase_special_h` and `phase_special_y` both do `if (!sub_ftz_rows_ok(M, sub_ftz_rows)) ++sub_bad;`, so a partial flush fails `sub_bad` / `parity_ok`.
   - Unit checks accept `(64,0)` / `(64,64)`, reject `(64,1)` / `(64,63)`.

3. **Word-rounded `mask_bytes`**
   - `tile_nz_word_bytes(M, Nmid) = (tile_nz_required_bytes + 3) & ~3`; `w1_fused_launch_error` and all bench mask sites (`run_arm_b_full`, `run_arm_b_w1`, `scan_h_and_mask`, `poison_common`, `phase_special_y`, `run_timing_phase`) use it.
   - Future-proof test: `M=64, Nmid=7232 (Nmid%128==64)` -> required 226 B, word-rounded 228 B; launch accepts 228, rejects 226.

## Verification (CPU 7 only, no hipcc/ssh/scp/cargo/GPU/hw-runs)

- `flash_prefill_ffn_gfx1151.hip` SHA-256 `f26f44763ebebf024fe21ba407b36fdb4535c53549cbbfd3130ba76204722277`; `cmp -s` vs v2 OK.
- GCC `-O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math`: exit 0, 0 stderr, `HOST_TESTS_PASS`.
- Clang ASan+UBSan `-O1 -g ... -fsanitize=address,undefined -fno-sanitize-recover=all -fdenormal-fp-math=ieee`, `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`: exit 0, 0 stderr, stdout `cmp` byte-identical to GCC.
- Key lines:
  - `CAL_SPECIAL_NEG sc99_slow_w=0x8020 fast_w=0x7f807f80 slow_h=0x0000 fast_h=0x4380 fast_bad_rows=64/64 neg_sc0_bad=0`
  - `SIZE_BUDGET ... total_bound_mib=236.611 tracked_buffers_mib=236.486 cap_mib=240.000` (host `MISC` agrees `total_bound_mib=236.611`).
- Mutations (temp copies):
  - A: force `simulate_w1_fused_cpu` fast-only -> `CAL_SPECIAL_NEG ... neg_sc0_bad=64`, failures `special-H Arm A vs B H bits` + `special-H sc=0 0x99 H == 0x0000 all rows`.
  - B: `sub_ftz_rows_ok` always true -> `TEST_FAIL: sub_ftz_rows partial mixed rows rejected`.
  - C: `tile_nz_word_bytes` unrounded -> 4 failures (future rounding + 2/3-byte mask rejects).
- Mock-HIP (`clang++ -x c++ -Wall -Wextra -Werror`): clean compile; full sweep `--reps 1 --warmup 0 --flush-mb 64`: 84 lines, 0 stderr, exit 1 expected (no-op kernels leave poison), 8 SPECIAL_H / 8 SPECIAL_Y with `neg_sc0_bad=M` fields, `SIZE_BUDGET gpu_bound_mib=202.039 host_bound_mib=34.572 total_bound_mib=236.611 tracked_peak_mib=236.486 cap_mib=240.000`; `--reps 0` exits 2.

## Files (5)

| File | SHA-256 |
|---|---|
| `flash_prefill_ffn_spec.hpp` | `e66f13658e7244dba7ff32338b397555223221a27d1282d9a938918a2ebcfcc6` |
| `flash_prefill_ffn_gfx1151.hip` | `f26f44763ebebf024fe21ba407b36fdb4535c53549cbbfd3130ba76204722277` |
| `flash_prefill_ffn_bench.hip` | `16e1715c9e91ecfdb6b0b67f12aa6a718f302c2432babe3308736640d6371846` |
| `test_flash_prefill_ffn.cpp` | `4993f22a43eac9fef1d7b4309d8a904777da8b3fbda5f77225705a869fb9ed97` |
| `REPORT.md` | this file |

## Cleanup

`/tmp/ffn-v3-*` deleted; tracked files untouched (`git status --short` only `?? work/`).
