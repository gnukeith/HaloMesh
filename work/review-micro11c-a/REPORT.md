# Stage 4 Independent Pre-Deploy Re-Review Report (Reviewer A, an independent reviewer)

- **Target:** `flash_combined_layer_v3/flash_combined_layer_bench` (`LD-DEC14`, re-review of `LN-REV-MICRO11B` fixes)
- **Pinned artifact directory (read-only):** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/flash_combined_layer_v3/`
- **Verdict:** **`APPROVE`**

## What this change does
`flash_combined_layer_v3` keeps `flash_combined_layer_spec.hpp` and `flash_combined_layer_gfx1151.hip` byte-identical to v2 (and v1), adds a saturating unsigned 32-bit helper `sat_add_u32` in `flash_combined_layer_bench.hip`, and routes every multi-term diff sum in `capture_arm` and `ab_direct_diff` through it. It also fixes the non-blocking DSA Split-K counts mismatch path (`md = 0xFFFFFFFFu;` plus `sat_add_u32(md, c_diff)`) and extends `test_bridge_glist_prefix` in `test_flash_combined_layer.cpp` to assert the combined `df.bridge` sum for single-lane `ref_cnt + 1`, `ref_cnt - 1`, and `0xFFFF` count failures.

## Changes and why
| File | What changed | Why | Status |
|---|---|---|---|
| `flash_combined_layer_spec.hpp` | Byte-identical to v2 (`cmp` exit 0) | Keep spec contract pinned | PASS |
| `flash_combined_layer_gfx1151.hip` | Byte-identical to v2 (`cmp` exit 0) | Keep device kernels pinned | PASS |
| `flash_combined_layer_bench.hip` | Added `sat_add_u32` (`lines 215-219`) and applied it across `df.prep`, `df.mixer`, `df.gdp_state`, `df.w1_masks`, `df.bridge`, and `ab_direct_diff` (`lines 948-1176`) | Close `LN-REV-MICRO11B` Blocker #1: prevent `0xFFFFFFFFu` sentinel or overflow wraparound modulo 2^32 back to `0u` (`PASS`) | PASS |
| `flash_combined_layer_bench.hip` | Replaced `md += 0xFFFFFFFFu;` and `++md` with `md = 0xFFFFFFFFu;` and `sat_add_u32(md, c_diff)` (`lines 1004-1010`) | Close `LN-REV-MICRO11B` Should-Fix #1 (eliminate sentinel wraparound in DSA Split-K counts check) | PASS |
| `test_flash_combined_layer.cpp` | Added `sat_add_u32`, `bridge_vec_diff`, `bridge_total_diff`, and combined-sum assertions for `count+1`, `count-1`, `0xFFFF`, and intact inputs (`lines 320-445`) | Regression-test the exact combined `df.bridge` wraparound scenario | PASS |

## Verdict
**APPROVE.** `flash_combined_layer_v3/flash_combined_layer_bench` (`1ea408a4a63a6b1fff717a9b845c3841704b925f3fca93e1c044dedad400fc5a`, mode `0555`) cleanly closes both the blocking `uint32_t` wraparound bug and the non-blocking Should-Fix from `LN-REV-MICRO11B`, preserves all prior v2 fixes (`poison_parity_outputs`, zero `w1_launch_bitmask_build` in Arm A, `parse_args` empty-string rejection, `RESULT` spread fields), matches `audit.log` byte-for-byte on gfx1151 ISA audit, passes binary/PII hygiene, and passes host tests identically across GCC 16, Clang, and Clang UBSan.

## Blocking Findings
None.

## Should Fix
None.

## Detailed Checklist Verification

### 1. Pinned Artifact Integrity (Start == End SHA-256 + Mode `0555` + Byte-Identity)
All 5 files are regular files. `(cd "$V3" && sha256sum -c SHA256SUMS)` returned `OK` for all 5 entries, `cmp` confirmed `flash_combined_layer_spec.hpp` and `flash_combined_layer_gfx1151.hip` are byte-identical to v2, and start/end SHA-256 digests matched identically:

| File | Mode | Size (B) | Pinned SHA-256 | Start == End | vs v2 | Status |
|---|---:|---:|---|---|---|---|
| `flash_combined_layer_bench` | `0555` | 599,976 | `1ea408a4a63a6b1fff717a9b845c3841704b925f3fca93e1c044dedad400fc5a` | Match | Rebuilt | PASS |
| `flash_combined_layer_spec.hpp` | `0644` | 36,436 | `4eef1d0f9335c0399542485ee6c9d93a457b4478ae202a60314f11bac230bbbe` | Match | Byte-identical (`cmp` 0) | PASS |
| `flash_combined_layer_gfx1151.hip` | `0644` | 25,629 | `015d791859206675f81cba33341cc23acaf3015c77f42e75f0be225bf47fe8a0` | Match | Byte-identical (`cmp` 0) | PASS |
| `flash_combined_layer_bench.hip` | `0644` | 69,567 | `489c697fe091c00aa2568d7bd66efd35cefb53ef1057109d151d4688eb6821d3` | Match | Diff audited | PASS |
| `test_flash_combined_layer.cpp` | `0644` | 27,687 | `f5d218a7cbae0ff93d85bcffc26d2163a2d2664f291cde80a2f04788c67ea00e` | Match | Diff audited | PASS |

### 2. Diff & Disassembly Audit (`sat_add_u32` + All Prior v2 Fixes)
- **Mathematical verification of `sat_add_u32(a, b)` (`flash_combined_layer_bench.hip:215-219`):**
  - If `a == 0xFFFFFFFFu || b == 0xFFFFFFFFu`, returns `0xFFFFFFFFu`.
  - Otherwise `a, b <= 2^32 - 2`; `s = a + b` overflows iff `s < a`, in which case it returns `0xFFFFFFFFu`.
  - Therefore `sat_add_u32(a, b) == 0u` iff `a == 0u && b == 0u`. For `m_diff = 0u`, `c_diff = 1u`, `gl_diff = 0xFFFFFFFFu` (covering `ref_cnt + 1`, `ref_cnt - 1`, and poisoned `0xFFFF`), `sat_add_u32(sat_add_u32(0u, 1u), 0xFFFFFFFFu) == 0xFFFFFFFFu`.
- **Exhaustive diff-sum check in `flash_combined_layer_bench.hip`:** `grep` confirmed zero remaining raw `+` or `+=` on `vec_diff`, `f32_diff`, `f32_diff_ptr`, or `0xFFFFFFFFu` sentinels. Every multi-term diff (`df.prep`, all 3 `df.mixer` branches including DSA Split-K counts, `df.gdp_state`, `df.w1_masks`, `df.bridge`, and all 10 terms of `ab_direct_diff`) uses `sat_add_u32`, and `run_a32_probe` checks `ranks_ok && any_err == 0u && m14 == 0u && gpu_diffs == 0u` independently.
- **Compiled binary x86-64 disassembly (`objdump -dC`):**
  - `capture_arm` (`0x6acc0`) emits saturating `add` + `cmovb`/`cmovae` + `cmp $0xffffffff` + `cmove` on every multi-term diff store:
    - `df.bridge` (`0x18(%rax)` at `0x6dcd7`): `%edx = 0xffffffff` (`0x6dbe4`), `sat_add_u32(m_diff, c_diff)` at `0x6dca6..0x6dcb9`, `sat_add_u32(sum, gl_diff)` at `0x6dcbc..0x6dccc`.
    - `df.prep` (`0x8(%rax)`/`0x8(%rcx)` at `0x6b1f1`, `0x6b711`), `df.mixer` (`0xc(%rdi)`/`0xc(%rax)` at `0x6c2e3`, `0x6c4d1`, `0x6c5c1`), `df.w1_masks` (`0x14(%rax)` at `0x6cbe0`), `df.gdp_state` (`0x2c(%rax)` at `0x6c61c`).
  - `ab_direct_diff` (inlined in `0x64810`): every chained diff uses `cmovb` + `cmp $0xffffffff` + `cmove` (`0x652b5..0x65bc7`).
  - Prior v2 fixes verified intact in the v3 binary:
    - `poison_parity_outputs` (`0x68000`) called at `0x5fca8` (A32 probe, immediately followed by `hipMemcpy(d.dsa_q, ..., 0x20000)` at `0x5fcc4` and `hipMemset(d.errs, 0, 0x40)` at `0x5fce5`), `0x64dcd` (Arm A parity), and `0x64e54` (Arm B parity); zero calls in `timed_arm` (`0x68960`), `breakdown_arm` (`0x68e10`), or `launch_layer_body` (`0x69590`).
    - Zero calls to `w1_bitmask_build_kernel` anywhere in the binary (`w1_launch_bitmask_build` has 0 occurrences in `flash_combined_layer_bench.hip`).
    - `parse_args` `end == val` check intact in `main` (`0x5cfcb: cmp %r14,%rax; je 63083`).
    - `RESULT` spread format string intact (`RESULT layer=%s M=%u U=%u s=%.2f A_ms=%.5f B_ms=%.5f a_min=%.5f a_max=%.5f b_min=%.5f b_max=%.5f speedup=%.3fx A_stdstage=%.5f B_stdstage=%.5f`).

### 3. ISA Audit, ELF Links, and PII/Path Hygiene
- **ISA audit (`audit_isa.py -v gfx1151`, CPU 5):** Exit 0, `diff -u` against `flash_combined_layer_v3/audit.log` returned 0 differences:
  `gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 44, 'images': 1, 'wmma': 0, 'bpermute': 415, 'bfi': 28}`.
- **ELF dynamic links (`ldd`, `readelf -d`):** Only standard system libraries (`libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`); zero `RPATH`/`RUNPATH`.
- **Debug strings (`readelf -p .debug_str -p .debug_line_str`):** Only glibc startup (`atexit.c` under `/usr/src/debug/glibc-2.44-2.fc45.x86_64/stdlib`); zero user build paths.
- **PII / path scan (`strings -a` on binary + `grep -rnE` on all 4 v3 sources):** Zero `/home/`, username, `/Users/`, or private IP matches (`BINARY_PII_CLEAN`, `SOURCE_PII_CLEAN`).

### 4. Red-Flag Scans (Perf & ML Integrity)
- **`perf_redflag_scan.py --files flash_combined_layer_bench.hip`:** 142 whole-file hits (65 `HIGH`, 77 `CHECK`), unchanged from v2.
  - All `HIGH` hits (`HOST_SYNC` in parity/setup/flush, `BLOCKING_COPY` in `poison_parity_outputs`/`read_dev`/uploads, `DEBUG_BUILD` in `-DNDEBUG` comment): **Justified / False positive** (strictly outside timed/breakdown kernel paths).
  - All `CHECK` hits (`FP64_IN_KERNEL` on host `double` vars, `LOGGING_IN_PATH` on host `printf`, `ALLOC_IN_PATH` in `alloc_all`, `WAVE64` in `-mno-wavefrontsize64` comment): **False positive** (`audit_isa.py` confirms 0 FP64 and wave32 on all 44 device kernels).
- **`ml_redflag_scan.py --files flash_combined_layer_bench.hip test_flash_combined_layer.cpp`:** 3 `CHECK` hits, 0 `HIGH` (`SEED` at `test_flash_combined_layer.cpp:138` deterministic unit-test seed; `NAN_MASK` at lines 463 and 558 are `require(std::isfinite(v))` fail-closed assertions). **Justified / False positive.**

### 5. Host Unit Tests (`test_flash_combined_layer.cpp`, CPU 5)
Compiled with `-std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math` and executed cleanly under GCC 16.2.1 (`-O3`), Clang 23.1.8 (`-O3`), and Clang 23.1.8 UBSan (`-O2 -g -fsanitize=undefined -fno-sanitize-recover=all`), with byte-identical stdout across all 3 builds (`GCC_EQ_CLANG=OK`, `GCC_EQ_UBSAN=OK`):
```text
FLASH_COMBINED_LAYER_HOST_TESTS
BUDGET gpu_bytes=212508120 host_bound=33554432 total_bytes=246062552 total_mib=234.66
QO lut_head=122 inv130=15 layout_bytes=47624448 csr=1 small_raw_pk_diffs=0
W1W2 U=10 zeros=86400 active_pop=2400 w2_hash=d72f2fc591e4269d bridge_mismatch=0 underflow_groups=4
BRIDGE_PREFIX poisoned_tail=0 stale_tail=0 corrupted_prefix=1 count_mismatch=1 count_gt_G=1 combined_count_plus=4294967295 combined_count_minus=4294967295 combined_poison=4294967295
SHARED_W2 active=365 zeros=2067 hash=5528ce742625c028 sample_rows=4 parity=0
RESIDUAL hash=17a2dc6deaac2b45 negative_control=1
A32 dense=0 M1_M4_diffs=0 hash=2dc8fe567a0772d4
A32 dense=1 M1_M4_diffs=0 hash=364a716c96ae58e6
GDP h=4 M1_M4_diffs=0 hash=7c0a889594cf466e
HOST_TESTS_PASS
```

## Safe CLI Invocation (Compute Node)
Approved for deployment of pinned binary `1ea408a4a63a6b1fff717a9b845c3841704b925f3fca93e1c044dedad400fc5a` (`mode 0555`):
```bash
./flash_combined_layer_bench --reps 10 --warmup 2 --flush-mb 64
```
(Valid CLI bounds enforced by `parse_args`: `--reps 1..1000`, `--warmup 0..1000`, `--flush-mb 1..64`; explicit GPU + host budget is `234.66 MiB < 240 MiB`.)
