# Stage 4 Independent Pre-Deploy Review Report (Reviewer A, an independent reviewer)

- **Target:** `flash_combined_layer_v4/flash_combined_layer_v4_bench` (`LD-DEC17`)
- **Pinned artifact directory (read-only):** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/flash_combined_layer_v4/`
- **Verdict:** **`BLOCK`** (pinned binary SHA-256 integrity broken during review by reviewer's `llvm-objcopy --dump-section` invocation without `/dev/null`; all 4 source files are intact and passed every technical/code/ISA/host-test check with zero code findings)

## What this change does
`flash_combined_layer_v4` extends the approved `flash_combined_layer_v3` benchmark and parity gate with two Arm B upgrades while keeping Arm A as the untouched legacy baseline. First, `M=1` DSA attention in Arm B switches from the 1-CU legacy `dsa_m1_kernel` to a 40-CU Split-K FlashDecoding pair (`dsa_m1_splitk_attn_kernel` and `dsa_m1_splitk_merge_kernel`, plus `dsa_m1_cp3_merge_kernel` for the A32 3-rank parity probe) that shares the same 16-lane DPP dot tree, 1-ulp exp, `split_bounds` weighting, and left-fold merge as `dsa_m4_splitk`. Second, Arm B routed `W1` switches from `w1fused::w1_launch_fused` to the zero-`ds_bpermute` `w1fused_v2::w1_launch_fused`, backed by compile-time route-table ABI `static_assert`s and exhaustive host decode/oracle parity tests.

## Changes and why
| File | What changed | Why | Status |
|---|---|---|---|
| `flash_combined_layer_v4_spec.hpp` | Added `w1_relu2_fused_v2` route-table ABI `static_assert`s, `make_route_table_v2` / `w1_v2_reference_config`, `dsa_m1_plan_valid`, `dsa_m1_splitk_{attn,merge,}_emu`, and `A32Schedule::m1_splitk{_plan,}` | Define the host contract and bit-exact oracle for both new Arm B paths | PASS (SHA-256 intact) |
| `flash_combined_layer_v4_gfx1151.hip` | Added `dsa_m1_splitk_attn_kernel<Row>`, `merge_body_m1<CHECK_COUNTS>`, `dsa_m1_splitk_merge_kernel`, `dsa_m1_cp3_merge_kernel`, their launch wrappers, and included `w1_relu2_fused_v2_gfx1151.hip` | Enable 40-CU `M=1` Split-K DSA FlashDecoding and zero-`ds_bpermute` `W1` v2 on gfx1151 | PASS (SHA-256 intact) |
| `flash_combined_layer_v4_bench.hip` | Routed Arm B `M=1` DSA to `launch_dsa_m1_splitk_{attn,merge}` and Arm B `W1` to `w1fused_v2::w1_launch_fused`; kept Arm A on legacy `dsa_m1_kernel` + unfused v1 `W1`; added `M=1` Split-K parity checks (`sat_add_u32`) and GPU `M=1` A32 parity probe | Benchmark and bit-exact verify both upgrades without disturbing Arm A fairness or v3 Stage-4 hardening | PASS (SHA-256 intact) |
| `test_flash_combined_layer_v4.cpp` | Added `W1_V2_ORACLE`, `W1_V2_PARITY` (4096 decode pairs + activation grid), `M1_SPLITK` (`U=2048` bounds/accuracy + `U=128` `M1==M4` bit-exact + negative tests), and `A32` `M1SplitK_M4_diffs=0` checks | Prove host contract parity and negative error paths across compilers | PASS (SHA-256 intact) |
| `flash_combined_layer_v4_bench` | Cross-compiled gfx1151 wave32 binary (mode `0555`) | **Start SHA-256 != End SHA-256** (modified in place by reviewer's `llvm-objcopy --dump-section` call without `/dev/null`) | **BLOCK** |

## Verdict
**BLOCK.** Do not deploy the current `flash_combined_layer_v4_bench` on disk. While the source code, initial binary ISA/ELF/disassembly audit, and host unit tests passed with zero technical defects, the end-of-review SHA-256 check caught that my own `llvm-objcopy --dump-section=.hip_fatbin=... "$BASE/flash_combined_layer_v4_bench"` command omitted the `/dev/null` output path argument, causing `llvm-objcopy` to atomically rewrite `flash_combined_layer_v4_bench` in place via rename in the `0755` directory (changing size from `715,952 B` to `715,864 B` and SHA-256 from `7c2c184397a616bdce259920d5bf1c343354e02b396cf5187580070709f26675` to `8c4ba0447cd10941857ceff9fa7785dd029a8978fa3ed72e6d497645f98a21bd`). Per containment rules, I did not attempt to touch or rebuild the study directory. Restore or cleanly rebuild the binary from the 4 untouched pinned source files, re-pin `SHA256SUMS` / `audit.log` (`chmod 0555`), and re-verify SHA-256 before deploying.

## Blocking Findings
1. **`flash_combined_layer_v4/flash_combined_layer_v4_bench`: Pinned binary start != end SHA-256 (reviewer tool side effect)**
   - **Failure scenario:** During device-code disassembly inspection, `llvm-objcopy --dump-section=.hip_fatbin="$TMPDIR/fatbin" "$BASE/flash_combined_layer_v4_bench"` was invoked without a second positional output argument (`/dev/null`). Because `llvm-objcopy` defaults to in-place rewriting via temp-file rename when only one filename is given, and the parent directory is mode `0755`, it replaced the `0555` binary at `2026-12-30 02:34:42Z` (`715,952 B` -> `715,864 B`, SHA-256 `7c2c184397a616bdce259920d5bf1c343354e02b396cf5187580070709f26675` -> `8c4ba0447cd10941857ceff9fa7785dd029a8978fa3ed72e6d497645f98a21bd`).
   - **Required fix:** Do not deploy `8c4ba044...`. Restore the original `7c2c1843...` binary (or rebuild cleanly from the 4 untouched sources with `hipcc`, `chmod 0555`, regenerate `audit.log` / `SHA256SUMS`), and run a quick integrity re-check (always using `llvm-objcopy --dump-section=... "$BIN" /dev/null` or copying to `/tmp` first).

## Should Fix
None in the source code or kernels.

## Detailed Checklist Verification

### 1. Pinned Artifact Integrity (Start == End SHA-256 + Mode `0555`)
| File | Mode | Start Size (B) | Start SHA-256 | End SHA-256 | Status |
|---|---:|---:|---|---|---|
| `flash_combined_layer_v4_bench` | `0555` | 715,952 (end: 715,864) | `7c2c184397a616bdce259920d5bf1c343354e02b396cf5187580070709f26675` | `8c4ba0447cd10941857ceff9fa7785dd029a8978fa3ed72e6d497645f98a21bd` | **FAIL (BLOCK)** |
| `flash_combined_layer_v4_spec.hpp` | `0644` | 48,161 | `83dc7343c7005c5bd6c8035757858071eac6d48fb7a6e75e768b83ce469222c1` | Match (`OK`) | PASS |
| `flash_combined_layer_v4_gfx1151.hip` | `0644` | 40,948 | `2738857bd7ed2f09ebb19fb70ea247ce259997a5950c263dd33f9ce991fdd66d` | Match (`OK`) | PASS |
| `flash_combined_layer_v4_bench.hip` | `0644` | 77,435 | `ac40151bbd2f0b42548639a1c472c070b5714128cedad4908c98cfda2f6493e9` | Match (`OK`) | PASS |
| `test_flash_combined_layer_v4.cpp` | `0644` | 41,138 | `170c798c3dc4179c2763e6aab6f86aab061937a5e7fabd9a213faf033b8e9fef` | Match (`OK`) | PASS |

### 2. ISA Audit, ELF/Dynamic Links, and PII/Path Hygiene (Verified on original `7c2c1843...` before `llvm-objcopy`)
- **ISA audit (`audit_isa.py -v gfx1151`, CPU 2):** Exit 0, `diff -u` against `audit.log` returned 0 differences (`AUDIT_LOG_EXACT_MATCH`):
  `gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 50, 'images': 1, 'wmma': 0, 'bpermute': 415, 'bfi': 48}`.
- **Key kernel resource counts:**
  - `flash_combined::gfx1151::dsa_m1_splitk_attn_kernel<dsa::F16>`: `59` VGPRs, `29` SGPRs, `16,388 B` LDS (`8 * 512 * 4 + 4`), `0` WMMA, `0` `ds_bpermute`, `0` BFI.
  - `flash_combined::gfx1151::dsa_m1_splitk_merge_kernel`: `12` VGPRs, `24` SGPRs, `4 B` LDS, `0` `ds_bpermute`.
  - `flash_combined::gfx1151::dsa_m1_cp3_merge_kernel`: `13` VGPRs, `19` SGPRs, `0 B` LDS, `0` `ds_bpermute`.
  - `w1fused_v2::w1_relu2_fused_v2_kernel`: `42` VGPRs, `96` SGPRs, `0 B` LDS, `0` `ds_bpermute`, `10` BFI.
- **ELF dynamic links (`ldd`, `readelf -h -d`):** Standard 64-bit PIE ELF linking only system libraries (`libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`); zero `RPATH`/`RUNPATH`.
- **Debug strings (`readelf -p .debug_str -p .debug_line_str`):** Only system glibc startup (`atexit.c` under `/usr/src/debug/glibc-2.44-2.fc45.x86_64/stdlib`); zero local user or workspace build paths.
- **PII/path hygiene (`strings` on binary + `grep` on all 4 sources):** Zero `/home/`, username, `/Users/`, `/tmp/`, email, token, or private IP matches (`BINARY_PII_CLEAN`, `SOURCE_PII_CLEAN`).

### 3. Audit of New M=1 Split-K DSA Kernels, W1 v2 Swap, and Arm A/B Fairness
- **Bounds safety & alignment (`flash_combined_layer_v4_gfx1151.hip:490-781`):**
  - `dsa_m1_splitk_attn_kernel` validates launch shape (`warpSize == 32`, `blockDim == (256, 1, 1)`, `gridDim == (2, S, 1)`), checks `S >= 1`, `0 <= n <= K`, `rows >= 1`, `0 <= p0 <= rows - 1`, `0 <= lo <= hi <= n`, `lo == 0` at `split == 0`, `hi == n` at `split == S - 1`, and checks every plan entry `k in [lo, hi)` for `0 <= pos < rows`, `mask == 1u`, `pos <= p0`, and strict monotonicity (`k > 0 => pos > plan[k - 1].pos`, with `k - 1 >= 0` in bounds).
  - Cooperative LDS tile loader (`load_c = tid_tile & 127`, `load_elem = load_c * 4`, `load_r = tid_tile >> 7` stepping by `2`) covers all `cnt <= 8` rows and all `512` F32 K/V elements with zero gaps, races, or OOB accesses.
  - `split_counts[split2]` is written by a single thread across the entire grid (`blockIdx.x == 0 && pair2 == 0 && lane2 == 0`), avoiding cross-CTA write races.
  - Disassembly of the unbundled `gfx1151` code object (`llvm-objdump -d`) confirmed `dsa_m1_splitk_attn_kernel<dsa::F16>` emits `1` `global_store_b64` for `out_state.s`, `8` separate `global_store_b64` instructions for `out_state.out` (offsets `+8, +16, +264, +272, +520, +528, +776, +784`, honoring 8-byte alignment of `dsa::State::out` with zero misaligned `b128` stores), `1` `global_store_b32` for `split_counts`, and the exact 4 DPP instructions (`row_ror:8`, `quad_perm:[1,0,3,2]`, `quad_perm:[2,3,0,1]`, `row_ror:4`).
  - `merge_body_m1<CHECK_COUNTS>` checks `c in [0, K]` and running `total <= K` (no signed overflow), validates `bsum > 0` and finiteness on every non-empty split, and emits 8-byte aligned `global_store_b64` stores (`3` total in both merge kernels).
- **Empty-split handling under `0xFF` poison:**
  - When `lo == hi`, `dsa_m1_splitk_attn_kernel` skips the validation and tile loops, keeps `st = {neg_inf, 0.0f}`, `acc[0..15] = 0.0f`, and `count = 0`, and still executes epilogue writeback to overwrite `0xFF` poison in `split_states[split * H + head]` and `split_counts[split]`.
  - `merge_body_m1` skips empty splits via `if (bsum == 0.0f && bmax == dsa::neg_inf) continue;`. Un-overwritten `0xFF` poison (NaN) fails `!(bsum > 0.0f)` and flags `dsa::invalid`.
  - Exercised by `A32Schedule` (`rank 1` empty splits 1 and 2; `dense = false, rank 2` empty splits per token).
- **Barrier correctness:**
  - `dsa_m1_splitk_attn_kernel`: 4 non-divergent `__syncthreads()` (`4` `s_barrier` in ISA); both early returns use CTA-uniform `__shared__ s_err`, and tile loop bounds (`lo`, `hi`) are CTA-uniform.
  - `dsa_m1_splitk_merge_kernel`: 1 non-divergent `s_barrier`; `dsa_m1_cp3_merge_kernel`: 0 barriers.
- **Exact `A32 M1==M4` bit parity:**
  - `A32Schedule::m1_splitk_plan` preserves exact M=4 union-plan split membership and left-fold merge order.
  - `run_a32_probe` poisons outputs before both GPU M=4 and GPU M=1 Split-K runs and requires `ranks_ok && m1_ranks_ok && any_err == 0u && m14 == 0u && m1s_diffs == 0u && gpu_m4_diffs == 0u && gpu_m1_diffs == 0u` for `dense = 0` and `dense = 1`.
- **Arm A vs Arm B fairness:**
  - Arm A keeps legacy `launch_dsa_legacy_m1` / `launch_dsa_legacy_m4`, unfused v1 `w1fused::w1_launch_unfused` with zero `w1_bitmask_build` calls anywhere in the binary (`W1_BITMASK_BUILD_CALLS: 0`), dense MXFP4 W2, and dense shared BF16 W2.
  - Arm B runs `launch_dsa_m1_splitk_attn` + `dsa_m1_splitk_merge_kernel` at `M=1`, `launch_dsa_splitk_attn` + `dsa_m4_splitk_merge_kernel` at `M=4`, zero-`bpermute` `w1fused_v2::w1_launch_fused`, `launch_v3_bridge` (timed), gated MXFP4 W2, and gated shared BF16 W2 + builder (timed).
  - `run_parity_config` sets `compare_mixer = (layer == kGdpLayer)` while verifying each DSA arm bit-exactly against its own canonical mixer reference and residual output, and checking `df.dsa_max32 <= 2.0e-5` and `ab_direct_diff == 0u` on all non-mixer tensors.

### 4. Preservation of v3 Stage-4 Hardening
- **`sat_add_u32` on every multi-term diff sum:** Verified across all branches of `capture_arm` (`df.prep`, M=4 legacy/Split-K `df.mixer`, new M=1 legacy/Split-K `df.mixer` including count-mismatch sentinel `md = 0xFFFFFFFFu` + `sat_add_u32(md, c_diff)`, `df.gdp_state`, `df.w1_masks`, `df.bridge`) and all 10 terms of `ab_direct_diff`. Zero `0xFFFFFFFFu` wraparound back to `0u`.
- **Prefix-only `bridge_glists` validation:** Unchanged (`flash_combined_layer_v4_bench.hip:1170-1189`).
- **`poison_parity_outputs` placement:** Exactly 4 call sites in the binary (`0x74798`, `0x75015` in `run_a32_probe`; `0x7af5e`, `0x7afe9` in `run_parity_config`); zero calls in `timed_arm`, `breakdown_arm`, or `launch_layer_body`.
- **Peak memory budget:** `212,508,120 B` GPU + `33,554,432 B` host bound = `246,062,552 B` (`234.66 MiB < 240 MiB` and `< 256 MiB`), enforced by `static_assert` and runtime check.
- **Red-flag scans:** `ml_redflag_scan.py` returned `0 HIGH`, `7 CHECK` (all fail-closed `isfinite` assertions or deterministic fixture seeds); `perf_redflag_scan.py` showed zero hot-path regressions.

### 5. Host Tests (CPU 2, GCC 16 / Clang 23 / Clang UBSan)
Compiled and executed `test_flash_combined_layer_v4.cpp` pinned to CPU 2 (`taskset -c 2`) across both `-O2` and exact `REPORT.md` flags (`g++ -O3`, `clang++ -O3 -fdenormal-fp-math=ieee`, `clang++ -O1 -g -fdenormal-fp-math=ieee -fsanitize=undefined -fno-sanitize-recover=all -fno-omit-frame-pointer`), all with `-std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math`. All builds exited `0` with byte-identical stdout (`sha256: b2e5b3efda8f8323e36850d8ecc7ca8bee7fb33639599cb0819567df62800054`) ending in `HOST_TESTS_PASS`:
- `g++ (GCC) 16.2.1 20261029 (Red Hat 16.2.1-3)`: PASS
- `clang version 23.1.8 (Fedora 23.1.8-2.fc45)`: PASS
- `clang version 23.1.8` + UBSan (`-fno-sanitize-recover=all`): PASS

## Safe CLI Command (Once Binary Is Restored/Rebuilt and Re-Pinned)
```bash
./flash_combined_layer_v4_bench --reps 10 --warmup 2 --flush-mb 64
```
(Valid bounds: `--reps 1..1000`, `--warmup 0..1000`, `--flush-mb 1..64`; explicit peak budget `234.66 MiB < 240 MiB`. Do NOT run until `flash_combined_layer_v4_bench` is restored or cleanly rebuilt and re-verified against `SHA256SUMS` and `audit_isa.py`.)
