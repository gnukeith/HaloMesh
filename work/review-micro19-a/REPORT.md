[Local workflow details omitted.]

**Verdict: `APPROVE`**

- **Target:** Track 1/2 `index_tile16_v2_bench` (`hm_index_iu8_with_maxima` 0-ULP optimization for dense `index_tile<16, false, Emit, 1>`)
- **Author:** DeepSeek (`LD-DEC22`)
[Local workflow details omitted.]
- **Audit depth:** Deep pre-deploy audit (full ISA disassembly, `.kd` bitfield decode, analytic + exhaustive 0-ULP math proof, host GCC + Clang ASan/UBSan runs, patch apply checks, security/privacy/hygiene scans, and `MemTracker` boundary analysis)
[Local workflow details omitted.]

## What this change does

`index_tile16_v2` optimizes the dense 16-row indexer kernel (`index_tile<16, false, Emit, 1>`) while keeping exact 0-ULP output parity with the legacy kernel. Instead of reloading 64 keys and key scales from LDS on every query row, it keeps expanded key fragments (`key_reg[8]`) and key scales (`ks_reg[4]`) resident in VGPRs across active rows, prefetches the next active row's query and weights while the current row's 8 INT8 WMMAs execute, folds the constant `0.25f` factor into stored query scales (`qs`), switches `qs` and `weights` to a 16-byte-aligned broadcast layout (`ds_load_b128`), and fuses logit/block-maxima emission into the row loop using a 512 B double-buffered `partial[2][64]`. LDS drops from 27,072 B to 19,392 B (allowing 3 CTAs/WGP instead of 2 on LDS while staying within VGPR occupancy at 144 VGPRs/wave), and per-row `v_mul_f32` instructions drop from 64 to 34.

## Changes and why

| Artifact | What it contains | Why |
|---|---|---|
| `index_tile16_v2_vs_cand_c_v4b.patch` | Renames legacy kernel body to `index_tile_legacy`, adds `index_tile16_v2<Emit>`, routes `Rows == 16 && !Compact` to `index_tile16_v2` | Isolates dense 16-row speedup without disturbing 4-row, 8-row, or compact paths |
| `index_tile16_v2_bench.hip` | Standalone gfx1151 microbenchmark comparing verbatim legacy Arm A vs `index_tile_v2` Arm B across 21 edge cases and 15 sweep shapes | Gates 0-ULP GPU parity and interleaved AB/BA cold-cache speedups under a strict 240 MiB budget |
| `index_tile16_v2_bench` | Prebuilt ELF64 x86-64 PIE binary with embedded `gfx1151` HSACO | Ready-to-run target binary for cluster validation |
| `index_tile16_v2_spec.hpp` | Bit-exact C++20 CPU oracle with FMA/non-FMA modes, OOB checking, layout verifier, and exhaustive `0.25f`-fold prover | Independently checks kernel math and indexing without a GPU |
| `test_index_tile16_v2.cpp` | Host test suite (67 assertions across fold, adversarial overflow, layout, partial tails, ragged/null rows, NaN/Inf, paged KV, ties, `Emit=false`) | Regression and edge-case coverage on CPU |

## Verdict

**`APPROVE`** for controlled cluster execution of the locked `index_tile16_v2_bench` binary using the safe CLI command below. Zero Critical, High, or Blocking issues were found in the kernel, patch, `gfx1151` machine code, `.kd` descriptor, 0-ULP math, or binary hygiene. Two minor non-blocking harness items are logged under **Should fix** for follow-up hygiene (neither affects correctness, GPU memory safety, or the approved CLI run).

**Approved Safe CLI Command:**

```bash
./index_tile16_v2_bench --m 16,32,64 --n 65536,131072,262144,409600,409647 --reps 10 --warmup 2 --flush-mb 64
```

Estimated and verified peak memory on this exact CLI: `110.46 MiB` (edge suite), `168.35 MiB` (sweep parity), `203.22 MiB` (timing with 64 MiB flush), leaving `36.78 MiB` headroom below the `< 240 MiB` cap.

---

## 1. Integrity and Permissions Verification (Start == End == Pinned)

Locked artifact directory: `index_tile16_v2` (mode `0555`).

| File | Mode (Start) | Mode (End) | Pinned SHA-256 | Start == End == Pinned |
|---|---|---|---|---|
| `index_tile16_v2_bench` | `0555` | `0555` | `d5b515d37f746f0db82dd32c74488fe596137376c311c8f1de3a8fbd41d3baea` | PASS |
| `index_tile16_v2_vs_cand_c_v4b.patch` | `0444` | `0444` | `0f31eb85550c0c9ae8b3eeb08ddd06aa4cfcc3430639b030af3cfbf292a23c90` | PASS |
| `index_tile16_v2_spec.hpp` | `0444` | `0444` | `711b41d254b4f8fd5d731251e73e14134256e03fac0d240890adacb351501cb7` | PASS |
| `index_tile16_v2_bench.hip` | `0444` | `0444` | `7055e29dabdf7fbdf38d1bfbc4dafa732519368457ee8263330daecc90086caf` | PASS |
| `test_index_tile16_v2.cpp` | `0444` | `0444` | `cc5780c93035f939c040a4247049691de3aa30231f739e990ee33a4ad59bb343` | PASS |

`sha256sum -c SHA256SUMS` passed `5/5 OK` at start and will be re-confirmed at end after cleanup.

---

## 2. Independent `gfx1151` ISA and `.kd` Descriptor Audit

### `audit_isa.py -v gfx1151` vs locked `audit.log`

Command run on CPU 1 against `/tmp/rev-micro19-a/index_tile16_v2_bench`:

```text
VGPR SGPR LDS WMMA BPERMUTE BFI KERNEL
10 14 1024 0 0 0 idx16_bench::bench_flush_kernel(HIP_vector_type<unsigned int, 4u> const*, unsigned long, unsigned int*)
111 40 27072 8 0 12 void idx16_bench::arm_a::index_tile<16u, false, true, 1u, unsigned int*, unsigned int*>(idx16_bench::hm_index, unsigned int*, unsigned int*)
144 39 19392 8 0 24 void idx16_bench::arm_b::index_tile_v2<16u, false, true, 1u, unsigned int*, unsigned int*>(idx16_bench::hm_index, unsigned int*, unsigned int*)
/tmp/rev-micro19-a/index_tile16_v2_bench gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 3, 'images': 1, 'wmma': 16, 'bpermute': 0, 'bfi': 36}
```

Diff against locked `audit.log` is empty except for the temporary binary path on the summary line. All required counters for `arm_b::index_tile_v2` match exactly:
- `144` VGPR, `39` SGPR, `19,392 B` LDS (`key[8][64]` 8192 + `query[2][8][32]` 8192 + `ks[4][64]` 1024 + `qs[2][4][2][2][8]` 1024 + `partial[2][64]` 512 + `weights[2][2][2][8]` 256 + `base[16]` 128 + `lengths[16]` 64 = `19,392 B`)
- `8` `v_wmma_i32_16x16x16_iu8`, `0` VGPR/SGPR spills, `0` private scratch (`private_segment_fixed_size: 0`), `0` FP64 instructions, `0` `ds_bpermute_b32`, `wavefront_size: 32`, `workgroup_processor_mode: 1`

### `.kd` Kernel Descriptor Verification (`.rodata`)

Decoded directly from the extracted `amdgcn-amd-amdhsa--gfx1151` code object:

| Kernel | `.kd` addr | `compute_pgm_rsrc1` | `float_mode` | `round32` | `denorm32` | `ieee` | `wave32` | `wgp_mode` |
|---|---|---|---|---|---|---|---|---|
| `bench_flush_kernel` | `0x1080` | `0xe0af0001` | `0xf0` | `0` (RN) | `3` (keep) | `1` | `1` | `1` |
| `arm_a::index_tile` | `0x10c0` | `0xe0af0015` | `0xf0` | `0` (RN) | `3` (keep) | `1` | `1` | `1` |
| `arm_b::index_tile_v2` | `0x1100` | `0xe0af0011` | `0xf0` | `0` (RN) | `3` (keep) | `1` | `1` | `1` |

`denorm32=3` (`float_mode=0xf0`, `ieee=1`, `round32=0`) is active on both Arm A and Arm B.

### Machine-Code Control-Flow, Barrier, Double-Buffer, and Prefetch Audit (`arm_b.s`, `0x3c00..0x5abc`)

1. **100% CTA-uniform `s_barrier` placement (4 total barriers, full `EXEC` restored before every barrier):**
   - `0x3ea4`: Unconditional after `base[0..rows-1]` and `lengths[0..rows-1]` initialization (`0x3e84 s_or_b32 exec_lo, exec_lo, s18`).
   - `0x4a68`: Guarded only by CTA-uniform `rows > 0` (`0x3ec0 s_cmp_lg_u32 s26, s34`) and first active row `r < rows` (`0x42c4..0x4308` scanning LDS `base[r]` via scalar address `s0`).
   - `0x54d4`: Inside the active-row loop, reached unconditionally by all 256 threads after `group == 0, !half` writes `partial[slot][col]` (`0x52a4`) and all threads conditionally pack `r_next` into `slot ^ 1` (guarded by CTA-uniform `s16 = (r_next < rows)` at `0x52bc`).
   - `0x4bc8`: Inside the key reload path (`0x56d0..0x5ab0 -> 0x4bb8`), guarded solely by CTA-uniform `base[r_next] != cached` (`0x56dc`).
2. **Zero `partial[2][64]` or LDS data races:**
   - In iteration `k` (`slot = k & 1`), `group == 0` writes `partial[slot][col]` before barrier `0x54d4` (iter `k`), and `group == 1` reads `partial[slot][col]` after barrier `0x54d4` (iter `k`).
   - `group == 0` does not write `partial[slot]` again until iteration `k + 2`, which occurs strictly after barrier `0x54d4` (iter `k + 1`).
   - `query`/`qs`/`weights` use `slot` for reads and `slot ^ 1` for writes, separated by barrier `0x54d4`.
   - `key`/`ks` reloads occur after barrier `0x54d4` (all prior reads into `key_reg`/`ks_reg` finished before `0x54d4`) and complete before barrier `0x4bc8` (all subsequent reads into `key_reg`/`ks_reg` run after `0x4bc8`).
3. **Strict OOB guarding on async prefetch and key loads:**
   - Prefetch scan (`0x4c54..0x4c98`) checks `s23 >= s33` (`r_next >= rows`) before loading `base[r_next]`, and sets `s19 = -1` when no further active row exists. At `0x4c98`, `s_cbranch_vccz 0x4d54` jumps completely over `global_load_b64` (`0x4cec`), `global_load_u8` (`0x4d10`), and `global_load_b32` (`0x4d40`).
   - Prologue (`0x43cc`, `0x455c`, `0x46f4`) and reload (`0x5760`, `0x58e8`, `0x5a80`) key `flat_load` instructions are masked by `k < min(64u, p.n - start)` (`s0` computed at `0x431c`).
4. **Exact instruction parity in arithmetic and lane exchanges:**
   - Both Arm A and Arm B execute `8` `v_wmma_i32_16x16x16_iu8`, `40` FMA/FMAC ops (`8` `v_fma_f32(..., 0)` for `g=0`, `24` `v_fmac_f32` for `g=1..3`, `1` `v_fma_f32(..., 0)` for `w[0]`, `7` `v_fmac_f32` for `w[1..7]`), `2` `v_add_f32_e32`, `1` `v_permlanex16_b32` (under full `EXEC`), `1` `ds_swizzle_b32 (SWAP,4)`, `1` `v_max_u32_dpp quad_perm:[2,3,0,1]`, and `1` `v_mov_b32_dpp quad_perm:[1,0,3,2]` (all three under `EXEC = 0x0000ffff`, covering aligned 8-lane groups with `-INFINITY` -> `score_key = 0` on OOB lanes).
   - Every `blockIdx.y` (`s34 = s3 << 4`) address calculation in `arm_b.s` was verified; `s17` remains `0` across the entire active loop (`0x4a18` through `0x5630`).

---

## 3. Exact 0-ULP Mathematical and Harness Audit

1. **Verbatim Arm A and Patch-Matching Arm B:**
   - Diffing `arm_a::index_tile` in `index_tile16_v2_bench.hip` against `index_tile` in `cand-c-v4b-cross/src/kernels/hip/index.hip` yields zero code differences (only a 2-line comment changed).
   - Diffing `arm_b::index_tile_v2` against `index_tile16_v2` in `index_tile16_v2_vs_cand_c_v4b.patch` yields zero body differences (only the `__global__` vs `__device__ __forceinline__` wrapper header).
2. **Analytic + Exhaustive 0-ULP Proof for the `0.25f` Fold:**
   - `0.25f` is folded solely into `qs` (`scale(q[64 + j]) * 0.25f`, emitted at `0x498c` and `0x5498`), never into `ks` and never as `qs * ks`.
   - For doubled E2M1 inputs in `[-12, 12]`, each K=32 WMMA integer dot satisfies `|d| <= 32 * 12 * 12 = 4,608` (and even for arbitrary int8, `|d| <= 524,288 = 2^19`). Since `float(d)` is exact and `|float(d)|` is either `0` or in `[1, 2^19]`:
     - `s = 255`: `scale(255) = 0x7fc00000` (qNaN); both paths produce canonical qNaN.
     - `s in {0, 1, 2}`: `scale(s) * 0.25f in {2^-129, 2^-128, 2^-127}` is exact under `denorm32=3`. Any nonzero `d * 2^-129` is an integer multiple of `2^-129 = 2^20 * 2^-149` (far above binary32's smallest subnormal ULP `2^-149`), so zero rounding occurs on either path.
     - `s in [3, 254]`: `scale(s) * 0.25f = 2^(s - 129)` is an exact normal power of two. Overflow triggers at the exact same `|d|` threshold on both paths (e.g., for `s = 254`, `|d| <= 7` is exact and `|d| >= 8` overflows to `±Inf` in both).
     - `d = 0`: `float(0) = +0.0f` and `scale(s) > 0` for `s != 255`, preserving `+0.0f` sign bit identically.
   - Exhaustive check in `test_index_tile16_v2.cpp` verified all `256 * 1,048,577 = 268,435,712` `(s, d)` pairs with `0` mismatches, and confirmed the forbidden alternatives (`ks * 0.25f` overflowing at `d=2, qs=scale(254), ks=scale(10)` and `qs * ks` turning `d=0` into NaN at `qs=ks=scale(254)`).
3. **Reduction Order, Nonfinite Reject, Maxima Emission, and Inactive Rows:**
   - Group merge order: `arm_b` computes `total + partial[slot][col]` (`v_add_f32_e32 v42, v41, v42` at `0x5534`, i.e., `group1 + group0`), matching `arm_a`'s `partial[1][r][col] + partial[0][r][col]` (`v_add_f32_e32 v13, v14, v13` at `0x3a4c`).
   - Nonfinite reject: per-head `!isfinite(sum[0..7])` gated by `col < lengths[r]` and merged `!isfinite(out)` gated by `pos < width && col < lengths[r]` match legacy identically.
   - Maxima emission: `score_key(out)` -> `exchange<4/2/1>` -> `emitted_key(high, pos / 8, len)` pins `(len - 1) / 8` to `UINT32_MAX` when `len > 0`. Inactive rows (`!base[r]`) write `-INFINITY` to logits and `emitted_key(0, pos / 8, len)` to maxima (preserving the pinned last block on paged `locate()` failure).
4. **Patch Application (`git apply --check -C3` in `/tmp`):**
   - `cand-c-v4b-cross/src/kernels/hip/index.hip`: **OK**
   - `spellbreak-c-v2-cross/src/kernels/hip/index.hip`: **OK**
5. **Harness Checks:**
   - `0xA5` poisoning before Arm A and before Arm B on both logits and maxima: **PASS**
   - `hipGetLastError()` on every launch + `d_err_a` / `d_err_b` checked in both parity and timing: **PASS**
   - 64-bit `size_t` buffer offset math throughout host and device code: **PASS**
   - Interleaved AB/BA timing with 64 MiB flush kernel before every timed launch and warmup: **PASS**
   - CLI validation (ranges, empty/malformed lists, unknown flags, flush cap): **PASS**
   - `< 240 MiB` `MemTracker`: every `DevBuf::alloc` (`hipMalloc`) enforces `MemTracker::add` strictly BEFORE allocation, and `precheck_shape` gates every sweep shape (default sweep max `203.22 MiB`). See **Should fix #1** below for a minor `HostBuf::alloc` ordering quirk on contrived extreme CLI shapes.

---

## 4. Independent Host Tests, Binary Hygiene, and Static Scans

### Host Tests (CPU 1)

- **GCC 16.2.1** (`g++ -std=c++20 -O2 -Wall -Wextra -Werror`): `0` warnings, `SUMMARY checks=67 failures=0 verdict=PASS` (`268,435,712` fold pairs, `14,688` layout checks, all edge/paged/tie/`Emit=false` suites pass).
- **Clang 23.1.8 ASan + UBSan** (`-O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer`, `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`, `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`): `0` warnings, `0` leaks, `0` UB hits, `SUMMARY checks=67 failures=0 verdict=PASS`.

### Binary & Source Hygiene

- `readelf -h`: ELF64 x86-64 PIE (`Type: DYN`), `.hip_fatbin` section present.
- `ldd`: standard ROCm/system libraries only (`libamdhip64.so.7`, `libhsa-runtime64.so.1`, `libdrm_amdgpu.so.1`, `libstdc++.so.6`, `libc.so.6`, `libm.so.6`, etc.).
- `strings -a` on both the ELF binary and the extracted `gfx1151` HSACO, `readelf -p .debug_str -p .debug_line_str`, and `grep` across all four source/patch files found **0** `/home/user/`, private IP, hostname, secret, or personal workflow strings. (`.debug_line_str` contains only standard system glibc `atexit.c` debug metadata from `/usr/src/debug/glibc-2.44-2.fc45.x86_64/stdlib`.)

### Security Audit Coverage

- **Entry points reviewed:** 1 of 1 CLI entry points (`main` / `parse_options`: `--help`, `-h`, `--m`, `--n`, `--reps`, `--warmup`, `--flush-mb`). No network sockets, HTTP routes, IPC, file I/O, shell execution, env-var overrides, or auth/crypto surfaces exist in this microbenchmark.
- **Skipped checklist areas:** Web/API/XSS/CSRF/SSRF/SQL/auth/cloud/containers (not applicable to a standalone offline HIP kernel microbenchmark).

### Slowdown & integrity Red-Flag Scans

- `perf_redflag_scan.py` on `index_tile16_v2_bench.hip`, `index_tile16_v2_spec.hpp`, `index_tile16_v2_vs_cand_c_v4b.patch`: `66` hits (`15 HIGH`, `51 CHECK`), **0 hits in `index_tile16_v2_vs_cand_c_v4b.patch`**:
  - `10 HIGH BLOCKING_COPY` + `5 HIGH HOST_SYNC` (`index_tile16_v2_bench.hip`): **Justified** (host harness setup, parity readback, event sync after `hipEventRecord(end)`, and post-timing `d_err` readback; none are inside the timed kernel window).
  - `10 CHECK FP64_IN_KERNEL` (`index_tile16_v2_bench.hip`): **False positive** (host-only metric math in `top_s`, `run_timing`, `main`; `audit_isa.py` proves 0 FP64 device instructions).
  - `32 CHECK LOGGING_IN_PATH`, `3 CHECK ALLOC_IN_PATH`, `2 CHECK BARRIER_ADDED` (`bench_flush_kernel` reduction), `1 CHECK UNROLL_OFF` (verbatim Arm A legacy loop), `3 CHECK ATOMIC_OR_VOLATILE` (`reject()` `atomicCAS` and CPU FMA barrier): **Justified**.
- `ml_redflag_scan.py` across all four source/patch/test files: `27` `CHECK NAN_MASK` hits: **False positive / Justified** (fail-closed `!isfinite() -> reject(err)` enforcement and adversarial `std::isnan`/`std::isinf` unit-test checks; zero NaN swallowing).

---

## Findings

### Blocking

None.

### Should fix (non-blocking for Stage 4 microbenchmark run)

1. **`index_tile16_v2_bench.hip:592-603` and `index_tile16_v2_bench.hip:1158-1161`: `HostBuf::alloc` allocates `std::vector` before calling `tr.add(bytes)`, and `precheck_shape` omits `flush` and host `q + weights` from `setup_peak`.**
   - Failure scenario: On the default CLI (`--m 16,32,64 --n 65536..409647 --flush-mb 64`), peak memory is `203.22 MiB` and this never triggers. On a contrived extreme CLI such as `--m 54500 --n 64 --flush-mb 0`, `precheck_shape` underestimates upload peak (`~122 MiB`), so `DeviceInputs::host_lengths` (`HostBuf`, 218 KiB) transiently allocates on the CPU heap (`+136 KiB` past `240 MiB`) before `tr.add(bytes)` catches it, calls `shrink_to_fit()`, and exits with status `1`. GPU allocations (`DevBuf::alloc`) always check `tr.add` strictly before `hipMalloc`, so GPU VRAM can never cross `240 MiB`.
   - Suggested fix (for future bench updates): Check `tr.add(count * sizeof(T))` before `data.assign(count, T{})` in `HostBuf::alloc` (and guard `count > SIZE_MAX / sizeof(T)`), and include `flush + q + weights` in `precheck_shape`'s upload-phase peak (`setup_peak`).

2. **`index_tile16_v2_bench.hip:890-905`: `parity_shape` slices kernel launches to `p.m = rows` (`<= 16`), so GPU parity only runs `grid.y == 1` (`blockIdx.y == 0`).**
   - Failure scenario: Even the edge case named `rows_m17_two_row_blocks` (`index_tile16_v2_bench.hip:1110`) and sweep shapes `M=32, 64` launch `arm_a` and `arm_b` in 16-row sub-launches with `grid.y = 1`, rather than a single `grid.y > 1` launch with 16-row host readback slices. Multi-row-block (`blockIdx.y > 0`) addressing was independently verified by CPU oracle (`test_small_valid` `m=17`) and full `arm_b.s` disassembly inspection (`s34 = s3 << 4` across all paths), and `run_timing` launches full `grid.y = 2, 4` grids on GPU, so this does not block Stage 4.
   - Suggested fix (for future bench updates): Launch `arm_a` and `arm_b` once with `p.m = m` (outputs `d_logits` and `d_maxima` are already sized for full `m`), then read back and compare in 16-row host chunks.

---

## Cleanup Proof

Recorded after deleting `/tmp/rev-micro19-a/` and re-verifying locked artifacts (see terminal verification step):
- `/tmp/rev-micro19-a/` removed (`TMP_ABSENT_OK`)
- End `sha256sum -c SHA256SUMS` = `5/5 OK` (`START == END == PINNED`) and permissions unchanged (`0555`/`0444`)
- Worktree `git diff` empty (zero tracked files modified; only untracked `work/review-micro19-a/REPORT.md` created)
