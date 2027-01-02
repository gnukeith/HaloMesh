# index_513_gfx1151 report

Status: host verification complete; device compilation (`hipcc`) and GPU execution are pending. No tracked repository file or global config was modified. Every deliverable is inside `work/index-513-gfx1151/`.

## Deliverables

- `index_513_spec.hpp`: canonical host reference matching `selection.hpp` and A09, production radix selector, A09 sorted selector, sparse shortlist model with score-read accounting, edge-case generators, format and parity checkers.
- `index_513_gfx1151.hip`: production-matched dense radix baseline kernels plus the single-CTA 513-block shortlist kernel and peak emission kernel.
- `index_513_bench.hip`: standalone GPU microbenchmark with host edge parity, device sweep parity, AB/BA timing, 64 MiB flush per timed call, JSON result lines, and a hard 300 MiB tracked allocation guard.
- `test_index_513.cpp`: host parity suite, wave32 CTA layout simulator, mutation self-check, and boundary/shape coverage.
- `mock_hip/hip/hip_runtime.h`: host mock HIP declarations for CPU syntax checks.
- `run.sh`: pinned CPU 15 check runner (GCC, Clang, Clang UBSan, Clang ASan compile plus attempt, mock HIP syntax checks, static guards).
- `REPORT.md`: this file.

## Algorithm and exactness

Production helpers are mirrored exactly: `score_key` signed-zero, `-inf`, `+inf`/NaN mapping, `matches`, `select_bin`, `block_key` with the newest reachable block pinned to `UINT32_MAX`, and radix order by decreasing key then increasing ID. `-inf` maps to key 0 and is excluded; `+0.0` and `-0.0` both map to `0x80000000`; NaN of either sign and `+inf` map to `UINT32_MAX` and reject with `HM_NONFINITE` in the token ranking.

The shortlist kernel runs one CTA per row, 256 threads (8 wave32 waves), one launch total:

1. Radix cutoff and ascending scatter select the top 2048 blocks from `peaks[0..ceil(N/8)-1]`, writing `block_ids` and keeping the selected `(key, id)` pairs in LDS.
2. A second LDS-only radix selects the top 513 blocks from the selected 2048. The pin is strictly highest on valid rows and is last after ascending ID sort.
3. The kernel gathers at most `512*8 + trailing = 4104` logits from the 513 blocks in ascending token ID order, using the pin's trailing length `((len-1)%8)+1` for incomplete or short rows. Unselected blocks are never read.
4. A local LDS-only radix selects the top 512 tokens in ascending token ID order and writes `positions` with `-1` padding. `block_ids` uses `UINT32_MAX` padding.
5. Invalid peaks outside the pin (`UINT32_MAX`), or an invalid gathered token, switch that row to a full reachable-score scan for production-identical diagnostic token output and error flag. `len > n` sets `HM_INVALID_ARGUMENT` and behaves as reachable length `n`, matching production.

The host model enforces at most 4104 score reads on every valid path. The largest observed valid-path read count is 4104; `N=409603` full-length reads 4099 = 512*8+3 because its trailing block has 3 tokens.

Baseline dispatch matches `select_scores` with emitted peaks (`HM_TARGET_WGPS=20`):

| N | M | Baseline dispatch | Baseline launches | Shortlist launches |
|---:|---:|---|---:|---:|
| 131072 | 1, 8, 9 | separate token streaming + block local (B=16384) | 12 | 1 |
| 131072 | 16, 64, 72 | combined streaming local | 1 | 1 |
| 409600, 524288 | 1, 8, 9 | separate token streaming + block streaming | 22 | 1 |
| 409600, 524288 | 16, 64, 72 | combined streaming local | 1 | 1 |

Kernel containment: no FP64 tokens, no `hipLaunchCooperativeKernel`, no global scratch in the shortlist (all state is 44,120 B static LDS in `ShortlistShared`, below 64 KiB), target <=64 VGPRs and 0 spills pending `hipcc`/ISA audit. Wave32 guard uses `#error` when wave-size macros report 64; final wavefront size 32 is also checked by the ISA audit.

## Byte reduction and bandwidth model

No device timing was run. The A09 source-work table below uses the read-only A09 cost model (`lab/a09-deepseek-400k-index-attn/index_400k_cost.py`) on the all-tied trace, covering the four dense index layers (layers 2, 8, 14 at half-rate and layer 20 at full rate). `ms` values are bandwidth floors at 212 GB/s, the low end of measured gfx1151 GPU read bandwidth in the Strix Halo reference; they are models, not measurements. `peak` is block-maxima metadata read by block ranking; both baseline and shortlist emit top-2048 block IDs, and both read peaks 6 times in streaming dispatch.

### A09 decode, M=9 x 8 streams (72 rows per batched forward step)

| N | Dense token logits B | Shortlist candidate B | Peak metadata B | Dense / candidate | Total arrays baseline B | Total arrays shortlist B | Total ratio | Floor ms dense token | Floor ms baseline token+peak | Floor ms shortlist candidate+peak |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 409600 | 1,769,453,568 | 4,724,992 | 221,184,000 | 374.49x | 1,990,637,568 | 225,908,992 | 8.81x | 8.3465 | 9.3898 | 1.0656 |
| 524288 | 2,264,905,728 | 4,724,992 | 283,115,520 | 479.35x | 2,548,021,248 | 287,840,512 | 8.85x | 10.6835 | 12.0190 | 1.3577 |

If the peak array stays in the 32 MiB MALL after the first pass (per-layer peak storage is 7.03 to 14.06 MiB at 409600 and 9 to 18 MiB at 524288), the modeled DRAM traffic falls to 1,806,317,568 -> 41,588,992 B (43.43x) at 409600 and 2,312,091,648 -> 51,910,912 B (44.54x) at 524288, equivalent to 8.5204 -> 0.1962 ms and 10.9061 -> 0.2449 ms at 212 GB/s. Actual cache residency and kernel time are pending the GPU benchmark.

### A09 cold prefill, 32 heads, chunk 2048, all 40 layers (whole prompt)

| N | Dense token logits B | Shortlist candidate B | Peak metadata B | Dense / candidate | Total arrays baseline B | Total arrays shortlist B | Total ratio | Floor ms baseline token+peak | Floor ms shortlist candidate+peak | Per prompt token ms baseline -> shortlist |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 409600 | 5,014,379,069,440 | 26,637,647,776 | 629,764,673,024 | 188.24x | 5,644,143,742,464 | 656,402,320,800 | 8.60x | 26623.3195 | 3096.2374 | 0.064998 -> 0.007559 |
| 524288 | 8,227,552,854,016 | 34,162,098,080 | 1,032,292,027,904 | 240.84x | 9,259,844,881,920 | 1,066,454,125,984 | 8.68x | 43678.5136 | 5030.4440 | 0.083310 -> 0.009595 |

For cold prefill the peak metadata dominates any cache-resident estimate because live row batches exceed MALL, so the conservative all-passes floor above is the relevant byte model. Full scoring and attention bytes are outside this table and unchanged.

### Fixed benchmark sweep (single selection call, all rows length N)

`dense` = 6 passes over N logits; `candidate` = M * 4104 * 4 at full length; `peak6` = 6 passes over ceil(N/8) block peaks; cache model reads peaks once.

| N | M | Dense token B | Candidate B | Peak 6-pass B | Dense / candidate | All-pass total ratio | Peak-cache total ratio | Floor ms baseline all-pass | Floor ms shortlist all-pass |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 409600 | 9 | 88,473,600 | 147,744 | 11,059,200 | 598.83x | 8.88x | 45.36x | 0.4695 | 0.0529 |
| 409600 | 64 | 629,145,600 | 1,050,624 | 78,643,200 | 598.83x | 8.88x | 45.36x | 3.3386 | 0.3759 |
| 409600 | 72 | 707,788,800 | 1,181,952 | 88,473,600 | 598.83x | 8.88x | 45.36x | 3.7560 | 0.4229 |
| 524288 | 9 | 113,246,208 | 147,744 | 14,155,776 | 766.50x | 8.91x | 46.11x | 0.6010 | 0.0675 |
| 524288 | 64 | 805,306,368 | 1,050,624 | 100,663,296 | 766.50x | 8.91x | 46.11x | 4.2734 | 0.4798 |
| 524288 | 72 | 905,969,664 | 1,181,952 | 113,246,208 | 766.50x | 8.91x | 46.11x | 4.8076 | 0.5398 |

At N=131072, M=9 separate-path baseline block selection caches its 16384 peaks in registers and reads them once, while the shortlist reads peaks 6 times; the extra metadata is 2.95 MB against 28.31 MB of dense logits and is included in the timing kernel.

## Peak GPU and host memory budget

The benchmark tracks every device allocation and benchmark host buffer, refuses any allocation that would cross 300 MiB, and frees all buffers through RAII on every exit path. The maximum default configuration is N=524288, M=72, 64 MiB flush:

| Item | Bytes |
|---|---:|
| Flush buffer (64 MiB) plus sink | 67,108,868 |
| Scores [72, 524288] float | 150,994,944 |
| Peaks [72, 65536] uint32 | 18,874,368 |
| Baseline scratch [72, 131074 words] uint32 | 37,749,312 |
| Device positions, 2 buffers [72, 512] int32 | 294,912 |
| Device block IDs, 2 buffers [72, 2048] uint32 | 1,179,648 |
| Host positions copies, 2 buffers | 294,912 |
| Host block-ID copies, 2 buffers | 1,179,648 |
| Device plus host lengths and error words | 592 |
| Total tracked peak | **277,677,204 = 264.8136 MiB** |

Remaining headroom is 35.1864 MiB below 300 MiB. N=524288, M=64 is 254,280,724 B = 242.5010 MiB. The host edge suite (including multi-row parity at 131072 x 9 and 65537 x 16) peaks below 12 MiB tracked and completes before the sweep. `--flush-mb` is capped at 256; combinations that would exceed 300 MiB fail cleanly instead of over-allocating. The default sweep includes both 64 (production dense logits cap) and 72 (M=9 x 8 total rows, still under 300 MiB); production splits 72 scoring rows into 64+8, so M=72 here is a kernel stress case. Pass `--m 1,8,9,16,64` for the 64-capped sweep only.

## Host verification logs

Command run under the mandated pin: `ulimit -v 1048576 && nice -n 19 ionice -c 3 taskset -c 15 ./run.sh`

```text
[1/7] GCC test
SUMMARY cases=478 diffs=0 error_cases=42 max_valid_reads=4104 last_reads=717
[2/7] Clang test
SUMMARY cases=478 diffs=0 error_cases=42 max_valid_reads=4104 last_reads=717
[3/7] Clang UBSan
SUMMARY cases=478 diffs=0 error_cases=42 max_valid_reads=4104 last_reads=717
[4/7] Clang ASan+UBSan compile and attempt
ASAN_RUNTIME_BLOCKED: clang ASan requests 15,392,894,357,504 bytes (about 14 TiB) of virtual shadow; mandated ulimit -v 1048576 prevents the mapping.
ASAN_BINARY_COMPILED=yes Clang_UBSAN_PASSED=yes; run the ASan binary without the virtual cap on an authorized runner.
[5/7] Mock HIP syntax (GCC)
[6/7] Mock HIP syntax (Clang)
[7/7] Static guards
RUN_SH_CHECKS_PASSED
```

Exact ASan failure observed under the 1 GiB virtual cap: `AddressSanitizer failed to allocate 0xdfff0001000 (15392894357504) bytes ... ReserveShadowMemoryRange failed` (15,392,894,357,504 bytes is 14.0 TiB). GCC ASan is also unavailable on this host because `libasan.so.8.0.0` is missing for the GCC toolchain. Clang UBSan passed all 478 cases; Clang ASan compilation and linking succeeded. Running Clang ASan execution requires a runner authorized to raise the virtual address-space limit.

Test coverage in `test_index_513.cpp`: 478 cases with 42 error cases, including N=409600, N=409603 (B=51201, pin 51200, trailing 3 tokens), and N=524288; ties in tokens and blocks, +0.0/-0.0, -inf, +inf, quiet and signaling NaN of both signs, pin-block NaN, invalid-beyond-length, len > n, partial reachable lengths, len=0, small boundary widths, adversarial 512 high tokens in distinct blocks, 128 deterministic random cases, parity-checker mutation self-checks, and 168 wave32 CTA layout comparisons against production radix.

Mock HIP syntax checks passed with both GCC and Clang (`-x c++ -std=c++20 -Wall -Wextra -Werror -I mock_hip -fsyntax-only`) for `index_513_gfx1151.hip` and `index_513_bench.hip`. Static guards confirm no cooperative launch and no FP64 token in the deliverables.

## Red-flag scan outcomes

- `ml_redflag_scan.py --files ...`: 7 hits. `run.sh: trap rm -rf` is justified: it removes only the private `mktemp -d` directory created by the script. Seeds in bench/test are justified deterministic inputs; all grid shapes run and no seed is selected post hoc. The four SUBSET hits on radix `rank = width > limit ? limit : 0` are false positives from top-k selection, not data subsetting.
- `perf_redflag_scan.py --files ...`: 71 hits. Blocking copies, host syncs, allocations, and logging are in benchmark setup, parity readback, event timing, test output, or the mock header; none are in the kernels' timed path. Sanitizer flags in `run.sh` apply only to host test binaries; the benchmark build command uses `-O3 -DNDEBUG`. Atomics and barriers in the kernels are required for histogram counts and CTA-visible radix ordering. Remaining mock/header hits are false positives.

## Pending hipcc, GPU parity/timing, and review

[Local workflow details omitted.]
  `hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG index_513_bench.hip -o index_513_bench`
  then execute `./index_513_bench` (defaults: N 131072/409600/524288, M 1/8/9/16/64/72, reps 10, warmup 2, flush 64 MiB).
- The bench must print `PARITY ... ok` for every edge and multi-row case, `correct: true` for every sweep shape, and `PEAK_TRACKED_MIB=264.814` (or lower) with `PASS`.
- ISA audit pending: run the repository ISA audit against the built binary, confirming wavefront_size 32, `vgpr_spill_count=0`, `sgpr_spill_count=0`, `private_segment_fixed_size=0`, no `_f64` instructions, and inspecting `vgpr_count <= 64`; shortlist LDS should be 44,120 B plus alignment.
- review pending: independent reviews must review the untracked diff before any production integration or deploy. No production changes, commits, or GPU deployments were made.
