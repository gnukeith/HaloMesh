# LDU-REV-MICRO15: Stage 4 pre-deploy review (Reviewer B)

## Verdict: BLOCK

One two-line bench bugs allocates one row of baseline scratch for `m` rows, so the default
`m=4/9` edge suite and sweep write 0.5 to 3.3 MiB past `d_scratch` on GPU. The kernels,
contract, host refs, ISA, `.kd`, hygiene and host tests are clean. Fix the allocation, rerun
the bench once on silicon, then this is APPROVE.

## Scope / artifacts

Target (read-only): `.../research128/flash/round-aa-cross/index_2049/`
All checks pinned to `taskset -c 3`; binary copied to `/tmp/rev-micro15-sec` for objcopy/objdump.

## 1. SHA-256 + perms (start == end == pinned)

| file | sha256 | perms |
|---|---|---|
| `index_2049_bench` | `ab575159...ee4d86b` | `555` |
| `index_2049_spec.hpp` | `125197d7...f48c3bf` | `444` |
| `index_2049_gfx1151.hip` | `50e0401e...c42fc9f` | `444` |
| `index_2049_bench.hip` | `1656424c...b072944e` | `444` |
| `test_index_2049.cpp` | `1eed6328...daa92e2` | `444` |

All five match the pinned digests; directory `index_2049/` is `555`; start == end.

## 2. ISA audit (independent `audit_isa.py -v gfx1151` on `/tmp` copy)

```
VGPR SGPR  LDS  KERNEL
  5   16     0  block_max_extract
 32   23 25692  select_2048_full_cta
 52   38 25692  select_2048_shortlist
 12   18  1024  baseline_histogram
  6   14  1024  baseline_cutoff
  8   18     0  baseline_count_tiles
 17   19     0  baseline_tile_offsets (12 ds_bpermute)
  9   22     0  baseline_scatter_tiles
 16   14 16384  baseline_sort
  7   14  1024  bench_flush
index_2049_bench gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 10, 'images': 1, 'wmma': 0, 'bpermute': 12, 'bfi': 0}
```

Matches `audit.log`. Shortlist max = 52 VGPR / 38 SGPR / 25,692 B LDS, 0 WMMA; `SelectShared`
fits 2 CTAs (51,384 B < 64 KiB). Source also has `#error` on wave64 for both wave-size macros.

`.kd` decode (all 10 descriptors, gfx1151 v4 code object): `FLOAT_DENORM_MODE_32 = 3`,
`FLOAT_DENORM_MODE_16_64 = 3`, `ENABLE_IEEE_MODE = 1`, `ENABLE_DX10_CLAMP = 1`,
`WGP_MODE = 1`, `kernel_code_properties = 0x0408` (wave32 + kernarg SGPR ptr), private
segment 0, dynamic stack false, `wavefront_size = 32`, group segment equals metadata.

## 3. Exactness + security audit

- **Stage 1 tie order:** `cta_scatter` enumerates stream i in ascending block id (wave chunks,
  then j, then lane) and writes slots in that order; radix cutoff picks descending key, ties
  kept first-N in stream order. Pin is forced `kPad` (unique max), so pin is last; explicit
  `blocks[sel_count-1] == pin` check falls back if violated. `adv_block_peak_ties` produces
  ids `8*i+7` for `i=0..2047`; threshold tie produces ascending `8*i`.
- **Tau lower bound:** only when `sel_count == 2049` (2048 non-pinned peaks); `min_peak` takes
  min peak over kept non-pin blocks (`atomicMin`, pin excluded), so 2048 distinct witness
  tokens have key `>= tau`; filter is `< tau` (keeps `== tau`). Host ref matches. `skewed`
  filters 0.5, exact match, reads <= 16,392.
- **Signed zero:** `score_key(±0) = 0x80000000`, tie by ascending id; `write_ranked_output`
  reloads original bits from `row_scores[tok]`; `raw_bits_from_key(kZeroKey)` defaults to
  `+0.0`. `adv_zero_signs` checks ids 0..2047 and alternating `0x80000000/0` bits.
- **Fail-closed NaN:** NaN/+inf -> `kPad`; extractor sets `reject(kNonfinite)` and leaves
  `kPad` peak (pin forced separately); shortlist sees bad peak or hits NaN in Stage 2 and
  runs exact full fallback (`reject` CAS keeps `invalid=1` above `nonfinite=3`). Covered by
  6 patterns + pin NaN + sNaN inside/outside len + zero len; `len > n` yields `1` with exact
  `eff=n` output. All pass in host tests.
- **Tail L=409,647:** blocks=51,206, pin=51,205, tail_span=7, full shortlist max cand=16,391
  (409,600 => 16,392, 4.002%); extractor writes only `b < n_blocks`, pin overwrite correct.
- **Memory budget:** static `kBudgetTotalBytes = 128,737,532 B = 122.773678 MiB` (M=9,
  L=524,288, flush 64 MiB), `static_assert < 240 MiB`; L=409,647/M=9 = 110.100 MiB.
  `MemTracker::add` enforces strict `< 240 MiB`; `--flush-mb` cap 128 MiB (max envelope
  ~186.8 MiB). See finding #1 for runtime scratch under-accounting.
- **Hygiene:** `ldd` only `libamdhip64.so.7`, libstdc++/libm/libgcc/libc (no RPATH/RUNPATH).
  Host + device strings: zero `/home/`, PII, URL/socket/exec/fork/system/popen/reset/coop.
  Imports only hipMalloc/Memcpy/MemsetAsync/Stream*/Event*/LaunchKernel + fatbin registration;
  no cooperative launch, no `hipDeviceReset`/`hipCtxReset`.
- **Host tests (CPU 3):**
  - `g++ -std=c++20 -O2 -Wall -Wextra -Werror` -> `SUMMARY cases=30933 fails=0`
  - `clang++ -std=c++20 -fsanitize=undefined -fno-sanitize-recover=all -Wall -Wextra -Werror`
    -> `SUMMARY cases=30933 fails=0`
  - Extra independent CPU fuzz (14 widths x 24 distributions/lens, 350 cases):
    `shortlist == full`, format OK, 0 fails.

## Findings

### BLOCKING 1. Baseline scratch allocated for 1 row, used for `m` rows
`index_2049_bench.hip:199` (`parity_case`) and `index_2049_bench.hip:617` (`run_sweep`)
allocate `baseline_scratch_words(n)` words, but all five baseline kernels index
`scratch + r*stride` with `stride = 2 + tiles*256` (`index_2049_gfx1151.hip:538,565,599,625,664`).
Default edge suite hits this at `n=65536, m=4/9` (n>16,384 baseline path):
- n=65,536: stride=16,386 words (65,544 B), m=9 needs 589,896 B, alloc 65,544 B -> OOB 524,352 B.
- n=409,647: stride=102,658 words (410,632 B), m=9 needs 3,695,688 B, alloc 410,632 B -> OOB 3,285,056 B.
Writes past `d_scratch` land on adjacent HIP allocation (`d_err`/others) or unmapped VA, and
peak_mib under-reports by ~3.13 MiB vs the 110.100 MiB table.
Fix (both sites): `d_scratch.alloc(mem, size_t(m) * idx2049::baseline_scratch_words(n))`.

### MEDIUM 2. `HostBuf::alloc` allocates before the memory cap check
`index_2049_bench.hip:115-126`: `data.assign(count, T{})` runs before `tr.add(bytes)`.
`--m 65535 --n 524288` parses OK; the first per-shape `HostBuf<float>` asks
`65535*524288*4 = 137,436,856,320 B` (131,070 MiB) before the tracker sees it:
`bad_alloc`/OOM-kill instead of a clean budget reject.
Fix: pre-check `count` (overflow-safe `count*sizeof(T)`) against `MemTracker` before
`assign`/`reserve`, or cap `m*n` from the remaining budget.

### NIT 3. Reference scratch formula is 8 KiB shy
`reference_scratch_bytes` budgets `kTopK*(2*4+4) = 24,576 B` for RowResult temporaries, while
`exp_full` + `exp_short` carry `2*2048*(4+4) = 32,768 B`. Immaterial (margin > 100 MiB).

## Cleanup

`/tmp/rev-micro15-sec` deleted; target unchanged (`555`, hashes re-verified); only this
untracked report written.
