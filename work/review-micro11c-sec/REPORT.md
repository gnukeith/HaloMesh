# Stage 4 Pre-Deploy Re-Review — `LD-DEC14` (`flash_combined_layer_v3`)

[Local workflow details omitted.]
Scope: `research128/flash/round-aa-cross/flash_combined_layer_v3/flash_combined_layer_bench`
Read-only study artifacts; CPU work pinned to CPU 7; zero tracked edits.

## Verdict: APPROVE

## Evidence

### 1. Pinned hashes / modes / v2 byte-identity (start == end)
All five files matched expected SHA-256 at start and end of review; `flash_combined_layer_bench` mode `0555`.

```
1ea408a4a63a6b1fff717a9b845c3841704b925f3fca93e1c044dedad400fc5a  flash_combined_layer_bench
4eef1d0f9335c0399542485ee6c9d93a457b4478ae202a60314f11bac230bbbe  flash_combined_layer_spec.hpp
015d791859206675f81cba33341cc23acaf3015c77f42e75f0be225bf47fe8a0  flash_combined_layer_gfx1151.hip
489c697fe091c00aa2568d7bd66efd35cefb53ef1057109d151d4688eb6821d3  flash_combined_layer_bench.hip
f5d218a7cbae0ff93d85bcffc26d2163a2d2664f291cde80a2f04788c67ea00e  test_flash_combined_layer.cpp
```
- `cmp` vs v2: `flash_combined_layer_spec.hpp` IDENTICAL; `flash_combined_layer_gfx1151.hip` IDENTICAL.
- `flash_combined_layer_bench` mode `555`.
- v3 `SHA256SUMS` matches all five expected hashes.

### 2. Diff audit vs v2 (`bench.hip` + `test.cpp`)
Only the intended sentinel-saturation hunks changed (bench.hip diff: +`sat_add_u32` helper + all diff combination sites converted; test.cpp: +helper + 3 combined-sum assertions + BRIDGE_PREFIX fields).

- `sat_add_u32`: sentinel-preserving (`-1 + x == -1`), carry-checked saturation (`s < a ? 0xFFFFFFFF : s`), mathematically correct for unsigned 32-bit wraparound.
- Every previously unsafe diff sum now saturates:
  - `capture_arm`: `prep` (3 terms, incl. dsa q), legacy mixer, split-K mixer (`md` + split + merged + counts; count-size mismatch now assigns sentinel directly instead of `+= 0xFFFFFFFF`; count loops accumulate local `c_diff` then `sat_add_u32`), M=1 mixer, GDP state+hist, W1 active+force masks, bridge `sat_add_u32(sat_add_u32(m_diff, c_diff), gl_diff)`.
  - `ab_direct_diff`: all 7 base vectors + optional mixer + GDP state/hist via `sat_add_u32`.
- Grep of entire file found no remaining `+` / `+=` combining `uint32_t` diff/sentinel values (remaining `+=` are GPU flush accumulator, allocation bytes, gcd step, `gl_diff`/`c_diff`/`vec_diff`/`f32_diff` counters bounded well below 2^32, double timing sums). `df.errs |= e` is an OR word, not a diff sum.
- x86-64 disassembly matches source: `sat_add_u32` fully inlined; blocks show `add; cmovb/cmovae 0xffffffff; cmp $0xffffffff; cmove` patterns in `capture_arm` (e.g. 0x6b1bd–0x6b1d5, 0x6b6f0–0x6b705) and `ab_direct_diff` in main (0x652b3 onward, etc.).
- Prior v2 fixes intact: `poison_parity_outputs` present and called before both arms + A32 probe; Arm A baseline skips fused mask/bridge builders and dense W2 path; `parse_args` validates missing/bad/unknown args, reps 1..1000, warmup 0..1000, flush 1..kMaxFlushMb; `RESULT` prints `a_min/a_max/b_min/b_max` + `A_stdstage/B_stdstage`.

### 3. ISA audit / ldd / strings PII check
- Re-ran `audit_isa.py -v gfx1151` on v3 bench with ROCm PATH: exit 0; output **exact match** (`diff` empty) with `v3/audit.log`:
  `gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 44, 'images': 1, 'wmma': 0, 'bpermute': 415, 'bfi': 28}`.
- `ldd`: only expected HIP/runtime/system libs (`libamdhip64.so.7`, `libstdc++`, `libm`, `libgcc_s`, `libc`, HSA/drm/elf/numa/z/zstd). No dev/build paths.
- `strings` PII/path scan: zero hits for `/home/`, `/Users/`, `user`, `DSpine`, `research128`, `round-aa`, emails, keys/passwords/tokens; binary contains no source paths in `strings` (only normal kernel mangled names/format strings/gfx1151).

### 4. Host tests (GCC 16, Clang 23, Clang UBSan) on CPU 7
Built with `-std=c++20 -O2 -Wall -Wextra -Werror` (UBSan: Clang `-O1 -g -fsanitize=undefined -fno-sanitize-recover=all`), `-I v3 -I round-aa-cross`, all exit 0, zero stderr:
- `g++ 16.2.1`: `HOST_TESTS_PASS`
- `clang++ 23.1.8`: `HOST_TESTS_PASS`
- `clang++ 23.1.8 UBSan`: `HOST_TESTS_PASS` (no UB reports)
- stdout byte-identical across all three (`cmp` clean).
- Combined-sum sentinel line:
  `BRIDGE_PREFIX poisoned_tail=0 stale_tail=0 corrupted_prefix=1 count_mismatch=1 count_gt_G=1 combined_count_plus=4294967295 combined_count_minus=4294967295 combined_poison=4294967295`
  (intact case passes; count+1, count-1, poisoned-count all saturate to 0xFFFFFFFF rather than wrap to PASS).

## Findings
- Blocking: none.
- Should-fix: none.
- Notes: `sat_add_u32(0xFFFFFFFE, 1)` saturates to sentinel (4.29B diffs impossible here; fail-closed is correct). Audit table column `44` is `BPERMUTE` count (header: VGPR SGPR LDS WMMA BPERMUTE BFI), not scratch; summary line confirms zero spills/scratch/FP64 across all 44 kernels, identical to v2. Binary is unstripped with symbols/debug info but contains no source paths/PII in `strings`.
