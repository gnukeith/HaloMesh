# LN-REV-MICRO15: Independent Stage 4 Pre-Deploy Review (Reviewer A, an independent reviewer)

- **Target:** Track 3 Mistral 5 Flash `index_2049_bench` (`LD-DEC19` + 3 `-Werror` compile fixes)
- **Target Directory (read-only `0555`):** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/index_2049/`
- **Reviewed Binary SHA-256:** `ab5751591389cd50c7f5b2dabdea2d58f57cffcbd6878168012294bd6ee4d86b`
- **Review Date (UTC):** 2026-12-30
[Local workflow details omitted.]
- **Audit Depth:** Standard/Deep pre-deploy binary, ISA, math/A37, memory, benchmark-honesty, and security review (CPU 0 only, zero GPU execution, zero edits to target or tracked files)

---

## Verdict: BLOCK

Do not deploy `index_2049_bench` (`ab5751591389cd50c7f5b2dabdea2d58f57cffcbd6878168012294bd6ee4d86b`) to `framework-3` as built.

The GPU kernels in `index_2049_gfx1151.hip`, the reference/contract in `index_2049_spec.hpp`, the `gfx1151` ISA and `.kd` descriptors, the A37 mathematics (including Stage-1 and Stage-2 `cta_scatter` call sites), the host test suite (`30,933/30,933` pass under `g++ -Werror` and `clang++ -fsanitize=undefined`), and binary hygiene all pass cleanly.

However, the benchmark and parity harness (`index_2049_bench.hip`, compiled into `index_2049_bench`) has two blocking defects that require a code fix, clean `hipcc` rebuild, fresh `audit_isa.py`, and Stage 4 re-review before any `framework-3` run:

1. **CRITICAL (Blocking #1): 1-row `d_scratch` allocation causes a multi-MiB out-of-bounds GPU heap write on every `m > 1, n > 16384` case**, starting immediately inside `run_edge_suite()` (`mixed_n65536_m4`) even with default CLI flags. Proven in both source (`index_2049_bench.hip:199,617`) and x86-64 disassembly of the pinned binary (`0x16d30..0x16d50` and `0x1fba5..0x1fbc7`). On `gfx1151` (no XNACK), this triggers GPU memory corruption or a VM page fault.
2. **HIGH (Blocking #2): Zero output/buffer poisoning before or between sequential parity launches** in `parity_case` (`index_2049_bench.hip:183-250`). `select_2048_shortlist` and `select_2048_e2e` write into the exact same `d_out_scores`, `d_out_idx`, and `d_block_max` buffers that `select_2048_full` and `block_max_extract` just filled with the exact ground-truth outputs, so partial writes or silent no-ops can pass parity falsely.

---

## What This Deliverable Does

`index_2049` implements and benchmarks the A37 8-token block-maxima shortlist algorithm for Mistral 5 Flash top-2048 selection on `gfx1151` (RDNA 3.5, wave32), comparing a production-matched multi-pass full-scan radix baseline (`full`) against the precomputed 2049-block shortlist (`shortlist`) and end-to-end block-max extraction plus shortlist (`e2e`).

| File | Role | Audit Status |
|---|---|---|
| `index_2049_spec.hpp` | Constants, `sat_add_u32`, `score_key`, memory budget `static_assert`, dense and A37 host references, adversarial fixtures | Pass |
| `index_2049_gfx1151.hip` | Wave32 `block_max_extract_kernel`, `select_2048_full_cta_kernel`, `select_2048_shortlist_kernel`, and 6-kernel streaming baseline | Pass |
| `test_index_2049.cpp` | 30,933 host unit, wave-emulation, streaming-baseline, error-path, and negative-control tests | Pass (`30933/30933`, 0 UBSan) |
| `index_2049_bench.hip` | GPU parity suite (`run_edge_suite`), timed cache-flushed sweep (`run_sweep`), `MemTracker`, CLI parser | **BLOCK** (2 blocking, 2 should-fix, 2 minor) |
| `index_2049_bench` | Cross-compiled `gfx1151` ELF binary (`0555`) | **BLOCK** (contains Blocking #1 and #2; ISA/hygiene clean) |

---

## Findings (Prioritized)

### Blocking

#### 1. [CRITICAL] `index_2049_bench.hip:199` and `index_2049_bench.hip:617`: `d_scratch` allocates 1 row instead of `m` rows, causing up to 3.13 MiB out-of-bounds GPU heap writes

- **Plain-language impact:** Any run with more than 1 row (`m > 1`) and context length `n > 16384` writes gigabytes-per-second of histogram and tile metadata far past the end of `d_scratch` on the GPU. Because `run_edge_suite()` always runs `m in {1, 4, 9}` across `n in {65536..409647}` before the benchmark sweep, even running `./index_2049_bench` with no flags hits this bug immediately. On `gfx1151` (which has no XNACK), an out-of-bounds GPU write either corrupts neighboring allocations (`d_err`, `d_out_idx`, `d_scores`) or faults the GPU.
- **Verification level:** **Level 4 (Ran / Disassembled compiled binary).**
- **Evidence (source):**
  - `index_2049_spec.hpp:118-124` defines `baseline_scratch_words(unsigned n)` for **one row** (`2 + tiles * 256`), and `baseline_scratch_bytes(unsigned m, unsigned n)` as `size_t(m) * baseline_scratch_words(n) * sizeof(uint32_t)`.
  - All five multi-row baseline kernels (`index_2049_gfx1151.hip:538, 565, 599, 625, 664`) index per-row scratch at:
    ```cpp
    const u32 stride = 2u + tiles * 256u;
    u32 *state = scratch + size_t(r) * stride; // r in [0, m - 1]
    ```
  - Both `parity_case` (`index_2049_bench.hip:199`) and `run_sweep` (`index_2049_bench.hip:617`) omit `size_t(m) *`:
    ```cpp
    !d_scratch.alloc(mem, idx2049::baseline_scratch_words(n))
    ```
- **Evidence (compiled binary `index_2049_bench`, `llvm-objdump -d -C`):**
  - `parity_case` (`0x16d30..0x16d50`): computes `edx = (((n + 0x3ff) >> 2) & 0x3fffff00) | 2` and passes `%rdx` directly to `DevBuf<unsigned int>::alloc` with zero `imulq %r15, %rdx` (unlike `d_scores` at `0x16c8c`, which multiplies by `m` in `%r15`).
  - `run_sweep` (`0x1fba5..0x1fbc7`): identical `(((n + 0x3ff) >> 2) & 0x3fffff00) | 2` passed directly to `DevBuf<unsigned int>::alloc` with zero multiplication by `m`.
- **Concrete failure scenarios (exact byte overshoot):**
  - First hit in `run_edge_suite()` (`mixed_n65536_m4`): `d_scratch` allocates `65,544 B` (1 row), while rows `1..3` write `196,632 B` (`0.188 MiB`) past the end of `d_scratch`.
  - Default Flash shape (`n = 409600, m = 9`): `409,608 B` allocated, `3,686,472 B` written (**`3,276,864 B` = `3.125 MiB` OOB**).
  - Default Flash tail (`n = 409647, m = 9`): `410,632 B` allocated, `3,695,688 B` written (**`3,285,056 B` = `3.133 MiB` OOB**).
  - Max context (`n = 524288, m = 9`): `524,296 B` allocated, `4,718,664 B` written (**`4,194,368 B` = `4.000 MiB` OOB**).
- **Variant analysis:** Checked all 25 `.alloc(` calls across `index_2049_bench.hip` (`grep -n "\.alloc("`). Every other multi-row buffer (`d_scores`, `d_lengths`, `d_block_max`, `d_out_scores`, `d_out_idx`, `h_block_max`, `h_os_*`, `h_oi_*`) correctly scales by `m`; only lines `199` and `617` (`d_scratch`) are missing `size_t(m) *`.
- **Suggested fix:** Change both `index_2049_bench.hip:199` and `index_2049_bench.hip:617` to:
  ```cpp
  !d_scratch.alloc(mem, size_t(m) * idx2049::baseline_scratch_words(n))
  ```
  (Alternatively, add `baseline_scratch_words(unsigned m, unsigned n)` to `index_2049_spec.hpp` so callers cannot make this mistake.) With this fix, peak memory at `M = 9, L = 524288, flush = 64 MiB` is `128,737,528 B` (`122.7737 MiB`), still well below the `240 MiB` cap and matching `kBudgetTotalBytes`.

#### 2. [HIGH] `index_2049_bench.hip:183-250`: Missing output and intermediate buffer poisoning before parity runs

- **Plain-language impact:** In `parity_case`, all four GPU paths (`block_max_extract`, `select_2048_full`, `select_2048_shortlist`, `select_2048_e2e`) reuse the exact same device output buffers (`d_block_max`, `d_out_scores`, `d_out_idx`) without poisoning them between launches. If `select_2048_shortlist` or `select_2048_e2e` silently skipped writing a row, skipped padding slots, or no-oped on `d_block_max`, the readback would pick up the valid outputs left by `select_2048_full` and `block_max_extract` and report a false `PARITY ... ok`.
- **Verification level:** **Level 3 (Traced) + exhaustive grep proof.** `grep -nE "hipMemset|poison" index_2049_bench.hip` returns only 3 calls across the entire file: `d_err` reset (`line 210`), `d_flush`/`d_sink` zeroing (`lines 584-585`), and `d_err` reset in `run_sweep` (`line 623`). Neither `d_out_scores`, `d_out_idx`, `d_block_max`, nor `d_scratch` is ever poisoned.
- **Concrete failure scenario:**
  1. `launch_select_2048_full` (`line 226`) writes valid top-2048 scores and indices into `d_out_scores` and `d_out_idx`.
  2. `launch_select_2048_shortlist` (`line 235`) launches into the same unpoisoned `d_out_scores` and `d_out_idx`. Any unwritten slot or silently skipped CTA reads back `full`'s exact ground truth.
  3. `launch_select_2048_e2e` (`line 244`) launches into the same unpoisoned `d_block_max`, `d_out_scores`, and `d_out_idx` already holding exact ground truth.
- **Suggested fix:** Add a poisoning helper in `parity_case` (`hipMemsetAsync(..., 0xA5, bytes, stream)`, where `0xA5A5A5A5` is neither a valid `kPad = 0xFFFFFFFF`, nor `kNegInfBits = 0xFF800000`, nor any valid token index `< 524288`):
  - Before `launch_block_max_extract`: poison `d_block_max`.
  - Before `launch_select_2048_full`: poison `d_out_scores`, `d_out_idx`, and `d_scratch`.
  - Before `launch_select_2048_shortlist`: poison `d_out_scores` and `d_out_idx` (leaving `d_block_max` intact as input).
  - Before `launch_select_2048_e2e`: poison `d_block_max`, `d_out_scores`, and `d_out_idx`.

---

### Should Fix

#### 3. [MEDIUM] `index_2049_bench.hip:115-125`: `HostBuf::alloc` allocates host memory before enforcing `MemTracker`'s 240 MiB cap

- **Plain-language impact:** Passing valid CLI bounds like `--n 524288 --m 65535` attempts to allocate `137.4 GiB` of host RAM via `std::vector::assign` before `MemTracker::add` rejects it, which can trigger `std::bad_alloc` or the Linux OOM killer on a headless unified-memory node instead of cleanly printing `"memory budget exceeded"` and exiting.
- **Verification level:** **Level 3 (Traced).** `DevBuf::alloc` (`index_2049_bench.hip:69-82`) checks `tr.add(nbytes)` before `hipMalloc`, while `HostBuf::alloc` (`lines 115-125`) calls `data.assign(count, T{})` on line 117 before `if (!tr.add(bytes))` on line 119.
- **Suggested fix:** Compute `req = count * sizeof(T)` (with overflow guard `count > SIZE_MAX / sizeof(T)`) and check `if (!tr.add(req)) return false;` before allocating `data`, then release or adjust if `data.capacity() > count`.

#### 4. [MEDIUM] `index_2049_bench.hip:674-695`: `run_sweep` hardcodes `correct=1` without reading back `d_err` after the timed loop

- **Plain-language impact:** While `parity_case` validates the inputs before timing starts, the timed loop never checks `d_err == 0` afterward and always prints `,1` in the CSV `correct` column (`line 690`). If a kernel bug or memory corruption sets `d_err` during the timed reps, the CSV still reports `correct=1`.
- **Suggested fix:** After the timed loop finishes (outside timed events, zero hot-path overhead), read `d_err` back to host (`d_err.copy_to(&sweep_err, 1)`) and fail the sweep if `sweep_err != 0`.

---

### Minor / Nits

1. **`index_2049_bench.hip:480-508` (`parse_list` / `parse_u32`):** `std::strtoul` accepts leading whitespace and `"-0"` (which passes for `--warmup` and `--flush-mb`, while negative nonzero values wrap to `ULONG_MAX` and are rejected by `v > max_value`). Adding `if (*p < '0' || *p > '9') return false;` tightens CLI input parsing to strict unsigned decimal digits.
2. **`index_2049_bench.hip:356-462` (`run_edge_suite`):** All 9 nonfinite/invalid GPU parity cases only run at `n = 409647` (the multi-kernel baseline path). Adding one small-shape (`n = 4097 <= kBaselineLocalMax`) NaN case exercises both `select_2048_full_cta_kernel`'s `kNonfinite` path and `select_2048_shortlist_kernel`'s `n_blocks <= 2049` (`rank == 0`) NaN fallback on GPU too.

---

## Stage 2 / 3 / 4 Check Ledger

### Check 1: Pinned SHA-256 Digests & Permissions (Start == End == Pinned)

All 5 files and directory permissions were verified on CPU 0 (`taskset -c 0`) at start and again at end after deleting `/tmp/rev-micro15/`. Zero drift.

| Path | Mode (Start == End) | Pinned SHA-256 | Start == End Match |
|---|---|---|---|
| `index_2049/` (dir) | `0555` (`dr-xr-xr-x`) | n/a | Exact |
| `index_2049_bench` | `0555` (`-r-xr-xr-x`) | `ab5751591389cd50c7f5b2dabdea2d58f57cffcbd6878168012294bd6ee4d86b` | Exact |
| `index_2049_spec.hpp` | `0444` (`-r--r--r--`) | `125197d75a3e8ae08584982bd8759a4007eb7de8b13a3371116647966f48c3bf` | Exact |
| `index_2049_gfx1151.hip` | `0444` (`-r--r--r--`) | `50e0401e96992a03c16bd67510d31f6c09e628ca250ad18f49f33b921c42fc9f` | Exact |
| `index_2049_bench.hip` | `0444` (`-r--r--r--`) | `1656424ca10f24df2d0901acf1ee8aaffe4f454703a4ed850d9061efb072944e` | Exact |
| `test_index_2049.cpp` | `0444` (`-r--r--r--`) | `1eed63286e84edefcc55f2a3bc750d0902d217202024a5d9f25cab77bdaa92e2` | Exact |

### Check 2: Independent `audit_isa.py -v gfx1151` & `.kd` Descriptor Audit

Copied `index_2049_bench` to `/tmp/rev-micro15/index_2049_bench` and ran `audit_isa.py -v gfx1151` with `/usr/lib64/rocm/llvm/bin` on `PATH` pinned to CPU 0.

- **Exact match vs `audit.log`:** `diff -u` differs only in the binary path prefix (`/tmp/rev-micro15/index_2049_bench` vs `index_2049_bench`):
  - `10` kernels, `1` image (`hipv4-amdgcn-amd-amdhsa--gfx1151`), `wave32`, `0` VGPR/SGPR spills, `0` private/scratch bytes, `0` dynamic stack, `0` FP64 instructions, `0` WMMA, `12` `ds_bpermute_b32` (in `baseline_tile_offsets_kernel`), `0` `v_bfi_b32`.
  - `select_2048_shortlist_kernel`: `52` VGPR, `38` SGPR, `25,692` B LDS (exact `sizeof(SelectShared) = 16384 + 8196 + 1024 + 88 = 25692` B; 2 CTAs = `51,384 B <= 64 KiB`).
  - `block_max_extract_kernel`: `5` VGPR, `16` SGPR, `0` B LDS.
  - `select_2048_full_cta_kernel`: `32` VGPR, `23` SGPR, `25,692` B LDS.
- **AMDHSA `.kd` kernel descriptor verification** (verified byte offsets directly against `/usr/lib64/rocm/llvm/include/llvm/Support/AMDHSAKernelDescriptor.h`, `sizeof(kernel_descriptor_t) == 64`):
  - All 10 kernels have identical float/mode flags: `props = 0x0408` (`ENABLE_WAVEFRONT_SIZE32 = 1`, `SGPR_KERNARG_SEGMENT_PTR = 1`, `USES_DYNAMIC_STACK = 0`), `rsrc1` high bits `0xe0af....`:
    - `ENABLE_IEEE_MODE = 1`
    - `ENABLE_DX10_CLAMP = 1`
    - `FLOAT_DENORM_MODE_32 = 3` (preserve FP32 denorms in and out, zero FTZ)
    - `FLOAT_DENORM_MODE_16_64 = 3` (preserve FP16/FP64 denorms in and out)
    - `FLOAT_ROUND_MODE_32 = 0` (RN), `FLOAT_ROUND_MODE_16_64 = 0` (RN)
    - `WGP_MODE = 1`, `MEM_ORDERED = 1`, `FWD_PROGRESS = 1`, `private_segment_fixed_size = 0`.
- **Full disassembly check (`llvm-objdump -d --mcpu=gfx1151`, 7,665 lines):**
  - **Zero floating-point ALU instructions** across all 10 kernels (`grep -E "v_(add|sub|mul|fma|mac|max|min|cmp|cvt|rcp|rsq|sqrt|div)_f(16|32|64)"` returned 0 hits). All ordering and masking use pure integer bit operations on IEEE-754 bit patterns.
  - `block_max_extract_kernel` emits `ds_swizzle_b32 offset:swizzle(SWAP,4)` (`0x101F`, `lane ^ 4`), `v_max_u32_dpp quad_perm:[2,3,0,1]` (`0x4e`, `lane ^ 2`), and `v_mov_b32_dpp quad_perm:[1,0,3,2]` (`0xb1`, `lane ^ 1`) with full wave32 `EXEC` restored beforehand (`0x40f8..0x4120`).
  - `bench_flush_kernel` (`0xdd00..0xdf00`) genuinely streams all 64 MiB via `global_load_b32` + `v_xor_b32` + `s_barrier` + `global_atomic_xor_b32` (not dead-code eliminated).
  - Zero wave64 ballot/popcount artifacts (`33` `s_bcnt1_i32_b32`, `0` `s_bcnt1_i32_b64`).

### Check 3: Mathematical & A37 Runtime-Boundary Audit

Checked directly against the Lean 4 A37 formal proof (`/workspace/HaloMesh-DSpine-study-20261228/lab/a37-lean4-flash2049-a35-proofs/HaloMeshFlash2049AndA35.lean`):

- **Block geometry (`B = 8`) & non-divisible tail (`L = 409,647`):**
  - `kBlockSize = 8` (`static_assert` in `index_2049_gfx1151.hip:23`), `block(i) = i / 8`.
  - For `L = 409,647`: `n_blocks = ceil(409647 / 8) = 51,206`, `pin = (409647 - 1) / 8 = 51,205`, `tail_span = 409647 - 51205 * 8 = 7`. Both `block_max_extract_kernel` (`tok < eff`) and `select_2048_shortlist_kernel` (`ci < full_span` vs `(pin << 3) + (ci - full_span)`) stay strictly within `[0, eff - 1]` and never read index `409,647`.
- **Ascending block-ID tie-breaking (A37 `ahead` match):**
  - In `HaloMeshFlash2049AndA35.lean`, `ahead` breaks score ties by strictly ascending ID (`score j = score i /\ j < i`), and `shortlist` selects `insert pin (topK 2048 ((ids.image block).erase pin) peak)`.
  - In `select_2048_shortlist_kernel`, `peak_at(pin) = kPad = 0xFFFFFFFF` strictly exceeds every finite `score_key` (`[0x00800000, 0xFF7FFFFF]`). When `sh.bad == 0`, `pin` is unique at `kPad`, so Stage 1 selects `pin` plus the top 2,048 non-pinned blocks.
  - `cta_scatter` traverses `i = wave * items * 32 + j * 32 + lane` in strictly ascending `(wave, j, lane)` order across `[0, width)`. Tied elements at `prefix` are kept iff `seen + popc(tie_mask & lower) < rank`, which keeps the exact lowest `rank` block IDs (ascending block-ID tie-breaking, avoiding `descending_block_tiebreak_fails`).
  - Furthermore, `cta_scatter` writes emitted items into `sh.blocks[0 .. sel_count - 1]` in strictly ascending block-ID order, so `sh.blocks[0] < ... < sh.blocks[sel_count - 2] < pin = sh.blocks[sel_count - 1]`. Consequently, Stage 2's candidate stream `tok(ci)` is strictly ascending in token ID, so Stage-2 `cta_scatter` breaks token ties by strictly ascending token ID.
- **Exact `tau` lower bound proof:**
  - `tau` is enabled only when `sel_count == kShortlistBlocks (2049)` (`index_2049_gfx1151.hip:476`), where `sh.min_peak` was reduced via `atomicMin` over all 2,048 distinct non-pinned selected blocks (all `< pin`, all having `0 < peak < kPad`).
  - Under the emitted block-max contract, each of those 2,048 disjoint blocks contains at least one reachable finite token with `score_key >= tau`, yielding 2,048 distinct eligible witness tokens with `key >= tau`.
  - Therefore any token with strict `key < tau` has at least 2,048 strictly better tokens ahead of it and cannot enter the top-2048. Tokens with `key == tau` are NOT pruned (`if (tau && key < tau) return 0u;`), preserving exact tie-breaking at `tau`.
- **`-0.0` / `+0.0` canonicalization & bit-exact output:**
  - `score_key` (`index_2049_spec.hpp:55-62`, `index_2049_gfx1151.hip:49-56`) maps both `+0.0f` (`0x00000000`) and `-0.0f` (`0x80000000`) to `kZeroKey = 0x80000000u` (`if (!mag) return kZeroKey;`), so `-0.0` and `+0.0` tie identically during selection and break by ascending token ID.
  - `write_ranked_output` (`index_2049_gfx1151.hip:343-358`) restores exact source float bits via `bits(row_scores[tok])` when `key == kZeroKey`, matching dense reference `select_2048_full` bit-for-bit.
- **Fail-closed `NaN` / `+Inf` and error precedence:**
  - `-Inf` maps to `0` (masked/ineligible). `+Inf` and every NaN payload (`qNaN`, `sNaN`, `-qNaN`, `-sNaN`, `0x7fffffff`) map to `kPad = 0xFFFFFFFF`.
  - Non-pinned NaN blocks leave `kPad` in `block_max[b]`, setting `sh.bad = 1` in Stage 1 and falling back to full scan (`fallback_full()`) with `reject(err, kNonfinite)`.
  - Pinned-block NaNs are caught in Stage 2 `token_at` before the `tau` check, setting `reject(err, kNonfinite)` and `sh.bad = 1` and falling back to `fallback_full()`.
  - `reject()` (`index_2049_gfx1151.hip:72-82`) uses a strictly monotonic `atomicCAS` lattice (`0 -> 3 -> 1`), guaranteeing `kInvalidArgument (1)` always outranks `kNonfinite (3)` with zero livelock risk across CTAs or lanes.
- **Stage-1 (`:461`) and Stage-2 (`:502`) `cta_scatter` slot bounds proof (4-arg form after removing extra `kTopK` arg):**
  - `cta_scatter(SelectShared &sh, u32 width, KeyAt key_at, Emit emit)` takes 4 arguments at all 3 call sites (`index_2049_gfx1151.hip:366, 461, 502`).
  - `radix_cutoff(sh, width, limit, key_at)` establishes `(prefix, rank)` in `sh.state[0..1]` before every `cta_scatter`:
    1. If `width <= limit`: `prefix = 0, rank = 0`, so `cta_scatter` emits `<= width <= limit` items (`slot < width <= limit`).
    2. If `width > limit` and total nonzero keys `< limit`: pass `sh_i = 24` hits `!found`, setting `prefix = 0, rank = 0`, so `cta_scatter` emits `< limit` items (`slot < limit`).
    3. If `width > limit` and total nonzero keys `>= limit`: by induction over passes `sh_i in {24, 16, 8, 0}`, either `select_bin` hits `need == count` (returning `{low ? low - 1 : 0, 0}`, giving `total_above == limit, ties_kept == 0`), or reaches `sh_i = 0` with `total_above + rank == limit` and `total_ties > rank` (giving `total_above + min(total_ties, rank) == limit`).
  - Because `key_at` is deterministic on read-only inputs (and `sh.bad` aborts before Stage-2 `cta_scatter` whenever `cand_count > kTopK`, while `cand_count <= kTopK` already bounds `slot < cand_count <= kTopK`), every emitted `slot` satisfies `0 <= slot < 2049` (Stage 1, `sh.blocks[2049]`) and `0 <= slot < 2048` (Stage 2 and `cta_select_ordered`, `sh.data.pairs[2048]`).
  - Also verified `SelectShared` union safety: `sh.blocks[2049]` is separate from `union Data { bins; pairs; }`, and `sync_lds()` separates `radix_cutoff` (`bins`) from `cta_scatter` (`pairs`).

### Check 4: Memory Budget & Benchmark Honesty

| Configuration | `spec kBudgetTotalBytes` | Actual Sweep Peak (Current Buggy 1-row `d_scratch`) | Actual Sweep Peak (Fixed `m`-row `d_scratch`) | `d_scratch` OOB Overshoot (Current Binary) |
|---|---:|---:|---:|---:|
| `M=9, L=524288, flush=64 MiB` (`static_assert`) | `128,737,532 B` (`122.7737 MiB`) | `124,543,160 B` (`118.7736 MiB`) | `128,737,528 B` (`122.7737 MiB`) | `4,194,368 B` (`4.000 MiB`) |
| `M=9, L=409647, flush=64 MiB` (Flash tail) | `115,447,980 B` (`110.0998 MiB`) | `112,162,920 B` (`106.9669 MiB`) | `115,447,976 B` (`110.0998 MiB`) | `3,285,056 B` (`3.133 MiB`) |
| `M=9, L=409600, flush=64 MiB` (Flash 400K) | `115,433,724 B` (`110.0862 MiB`) | `112,156,856 B` (`106.9611 MiB`) | `115,433,720 B` (`110.0862 MiB`) | `3,276,864 B` (`3.125 MiB`) |
| `M=4, L=65536` (first `run_edge_suite` OOB) | `71,917,740 B` (`68.5861 MiB`) | `71,721,104 B` (`68.3986 MiB`) | `71,917,736 B` (`68.5861 MiB`) | `196,632 B` (`0.188 MiB`) |

- `static_assert(kBudgetTotalBytes < kMemoryCapBytes)` (`122.7737 MiB < 240 MiB`) is verified exact.
- `sat_add_u32` absorbs `UINT32_MAX` cleanly on both host and device (`test_sat_and_key` passes).
- Benchmark fairness in `run_sweep`: `full`, `shortlist`, `e2e`, and `block_max` all run on identical `d_scores`/`d_lengths`/`d_block_max`/`d_out_*` buffers, interleaved in rotating order `(mi + rep) % 4` with `2` warmups and `10` reps (reporting median, min, and max), preceded before every timed launch by a `64 MiB` cache-flush kernel (`2x` the `32 MiB` gfx1151 MALL).
- **Failures in Check 4:** Blocking #1 (`d_scratch` 1-row OOB), Blocking #2 (no output poisoning before parity), Should-Fix #3 (`HostBuf::alloc` check-after-allocate), Should-Fix #4 (hardcoded `correct=1` without post-sweep `d_err` check).

### Check 5: Host Tests on CPU 0 (in `/tmp/rev-micro15`)

- `taskset -c 0 g++ -std=c++20 -O2 -Wall -Wextra -Werror test_index_2049.cpp -o test_gxx && ./test_gxx`
  - Result: **exit 0, 0 warnings, `SUMMARY cases=30933 fails=0`**.
- `taskset -c 0 clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all test_index_2049.cpp -o test_ubsan && ./test_ubsan`
  - Result: **exit 0, 0 warnings, 0 UBSan errors, `SUMMARY cases=30933 fails=0`**.

### Check 6: Binary Hygiene, Security Coverage & Red-Flag Scans

- **ELF / `ldd` / `nm -D -u` / `strings` / `readelf`:**
  - `ldd`: only standard system libraries and ROCm runtime (`libamdhip64.so.7`, `libhsa-runtime64.so.1`, `libdrm_amdgpu.so.1`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`, `libelf.so.1`, `libnuma.so.1`, `libz.so.1`, `libzstd.so.1`).
  - `nm -D -u`: zero network/socket, zero `system`/`popen`/`exec*`/`fork`, zero `hipLaunchCooperativeKernel`, zero `__assert_fail` (`-DNDEBUG` confirmed).
  - `strings` and `readelf --debug-dump=str` / `--debug-dump=info`: zero `/home/`, zero username/PII, zero private IPs (`192.168.*`, `100.*`, `10.*`), zero hostnames. (The `with debug_info` note from `file` comes solely from glibc's `atexit.c` startup stub under `/usr/src/debug/glibc-2.44-2.fc45.x86_64/stdlib`.)
  - All 4 source files scanned cleanly for PII, `/home/`, private IPs, hostnames, `ssh`/`scp`, and `hipLaunchCooperative`.
- **Security Audit Coverage:**
  - Entry points enumerated and reviewed: **5/5 CLI options** (`--n`, `--m`, `--reps`, `--warmup`, `--flush-mb` plus `-h`/`--help` in `index_2049_bench.hip:510-559`) and **4/4 GPU launcher APIs** (`launch_block_max_extract`, `launch_select_2048_full`, `launch_select_2048_shortlist`, `launch_select_2048_e2e` in `index_2049_gfx1151.hip:721-788`).
  - Applicable checklists: memory safety (caught Blocking #1 OOB GPU write), DoS/resource bounds (caught Should-Fix #3 `HostBuf::alloc` OOM bypass), input validation (Minor #1 `strtoul`), secrets/PII hygiene (clean).
  - Skipped checklists (N/A for offline standalone HIP microbenchmark binary with no network, HTTP, DB, auth, or filesystem writes): auth/authz, SQL/XSS/CSRF/SSRF, path traversal, containers/CI.
- **`performance/scripts/perf_redflag_scan.py --files <4 sources>`:** 48 hits (`6 HIGH`, `42 CHECK`).
  - `6 HIGH` (`hipMemcpy` H2D/D2H at `index_2049_bench.hip:98,102`; `hipStreamSynchronize` at `:213,586,628`; `hipEventSynchronize` at `:663`): **Justified** (all are in the standalone benchmark/parity harness outside kernel execution; timed regions use `hipEventRecord(start)` -> kernel -> `hipEventRecord(stop)` -> `hipEventSynchronize(stop)`).
  - `32 CHECK` (`LOGGING_IN_PATH`, `ALLOC_IN_PATH`, `BARRIER_ADDED` in `index_2049_bench.hip` and `test_index_2049.cpp`): **Justified** (CLI/parity reporting, load-time buffer allocation outside timed loops, and LDS reduction barrier in `bench_flush_kernel`).
  - `8 CHECK` (`ATOMIC_OR_VOLATILE` and `BARRIER_ADDED` in `index_2049_gfx1151.hip:73,77,88,218,453,464,490,553`): **Justified** (rare error-path `atomicCAS` in `reject()` and `sh.bad`, per-wave LDS histogram `atomicAdd`, Stage-1 `atomicMin(&sh.min_peak, k)`, and `#else __syncthreads()` fallback when not `__HIPCC__`).
  - `1 CHECK` (`TINY_LAUNCH` on `kBlockSize = 8` at `index_2049_spec.hpp:19`): **False positive** (A37 data block size `B = 8`, not a GPU launch block size; GPU kernels launch `kThreads = 256` or `32` wave32).
- **`integrity/scripts/ml_redflag_scan.py --files <4 sources>`:** 5 `CHECK` hits (`0 HIGH`).
  - `3 CHECK` (`SEED` at `index_2049_bench.hip:360,601`, `test_index_2049.cpp:669`): **Justified** (deterministic per-shape/per-row SplitMix64 fixture seeds; all shapes and rows reported, no cherry-picking).
  - `2 CHECK` (`SUBSET` on `u32 rank = width > limit ? limit : 0u;` at `index_2049_gfx1151.hip:207` and `test_index_2049.cpp:36`): **False positive** (exact radix selection rank initialization when `width <= limit`, not dataset subsetting).

---

## Safe `framework-3` CLI Command (ONLY After Fixing Blocking #1 & #2 + Rebuild + Re-Review)

**Do NOT run the currently pinned binary `ab5751591389cd50c7f5b2dabdea2d58f57cffcbd6878168012294bd6ee4d86b` on `framework-3`.** Even with default arguments, `run_edge_suite()` hits `m = 4, n = 65536` and `m = 9, n = 409647` and writes up to `3.133 MiB` past the end of `d_scratch`.

Once Blocking #1 (`size_t(m) * idx2049::baseline_scratch_words(n)` at `index_2049_bench.hip:199,617`) and Blocking #2 (buffer poisoning in `parity_case`), plus Should-Fix #3 and #4, are applied, rebuilt cleanly with:

```bash
hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror \
  index_2049_bench.hip -lamdhip64 -o index_2049_bench
```

re-audited with `audit_isa.py -v gfx1151`, and re-approved under Stage 4, the exact safe CLI command for `framework-3` is:

```bash
./index_2049_bench --n 409600,409647 --m 1,4,9 --reps 10 --warmup 2 --flush-mb 64
```

- Runs all 46 edge parity cases + 6 Flash sweep parity cases (with poisoned buffers before every path) followed by the interleaved 64 MiB MALL-flushed timing sweep (`full` vs `shortlist` vs `e2e` vs `block_max`).
- Guaranteed peak tracked GPU + host + flush + reference memory: `110.100 MiB` (`< 240 MiB` cap, leaving `> 129 MiB` inside the benchmark cap and full multi-GiB cluster headroom).
