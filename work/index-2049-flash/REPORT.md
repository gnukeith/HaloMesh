# LD-DEC19: Mistral 5 Flash `index_2049` (A37 eight-token shortlist) for `gfx1151`

## Result

Implemented the CPU specification and tests, `gfx1151` wave32 HIP kernels, and standalone
benchmark harness under `work/index-2049-flash/`. The shortlist uses the exact A37 block size
`B = 8` and keeps at most `2049` blocks (`pin + top 2048 non-pinned blocks`), which gives at most
`16,392` candidate tokens at `L = 409,600` or `L = 524,288`. Host tests pass with zero failures
under both GCC and Clang UBSan. Per containment rules, no `hipcc`, GPU, SSH, or `hw-runs/`
command was executed; cross-compile, ISA audit, review, and silicon timing remain
for the lead orchestrator.

## Deliverables and containment

Files created only under untracked `work/index-2049-flash/`:

- `index_2049_spec.hpp`: C++20 contract, exact CPU references, `sat_add_u32`, adversarial
  fixtures, compile-time memory budget.
- `index_2049_gfx1151.hip`: wave32 HIP kernels (block-max extractor, exact shortlist selector,
  production full-scan baseline, end-to-end composition).
- `index_2049_bench.hip`: standalone parity gate and A/B interleaved timing harness.
- `test_index_2049.cpp`: host tests and negative controls.
- `REPORT.md`: this file.

No tracked repository file was edited. Build/test binaries and `/tmp` outputs created during
verification were removed in cleanup.

## Exact contract

`B = 8`, `k = 2048`, `kShortlistBlocks = 2049`, `kContextMax = 524288`.

`score_key(float)` is the production order-preserving key:

| Input | Key | Selected? | Error |
|---|---:|---|---|
| `-inf` | `0` | No (masked bottom) | No |
| finite `x` | `x` bits mapped so order is monotonic | Yes | No |
| `+0.0f`, `-0.0f` | `0x80000000` (equal key) | Yes, tie by ascending index | No |
| `+inf`, NaN patterns | `0xFFFFFFFF` (`kPad`) | No | `kNonfinite = 3` |

Tie order is descending key, then ascending token index. For block selection it is descending
peak, then ascending block id. Outputs per row are length-`2048` arrays:

- `scores`: original IEEE-754 bits of the selected token (preserves `-0.0f` versus `+0.0f`), in
  exact rank order.
- `indices`: selected token ids in rank order. Padding slots use score `-inf` bits and index
  `0xFFFFFFFF`.

`lengths[r]` has effective length `eff = min(len, n)`. `len > n` uses `eff = n`, sets
`kInvalidArgument = 1`, and invalid outranks nonfinite in every race. Unreachable positions are
ignored, including nonfinite bits beyond `len`.

`block_max` contract: per-block maximum key over reachable positions; the pinned newest
reachable block `floor((eff - 1) / 8)` is forced to `0xFFFFFFFF`; unreachable blocks remain `0`;
nonfinite in a non-pinned block leaves `0xFFFFFFFF` there, which signals a full-scan fallback.
Nonfinite inputs trigger an exact full-scan fallback that still returns the exact finite
top-2048 selection and sets error `3`; this matches the dense reference.

## Exact pruning math

A37 (`lab/a37-lean4-flash2049-a35-proofs/HaloMeshFlash2049AndA35.lean`) defines
`block(i) = i / 8`, so `B = 8` is the formally proved object. At `L = 409,600`, there are
`51,200` blocks; at `L = 409,647`, `51,206` blocks with a 7-token pinned tail; at `L = 524,288`,
`65,536` blocks.

1. **Peak witness.** Let `x` be a dense top-2048 token in block `b`. Every block `c` that
   outranks `b` in `(peak desc, block id asc)` supplies a distinct token `y_c` whose key equals
   `peak(c)`. If `peak(c) > peak(b)`, then `key(y_c) > key(x)`. If `peak(c) == peak(b)` and
   `c < b`, then `y_c` is in an earlier block, hence has smaller token index and wins the tie
   against `x`. Distinct blocks supply distinct tokens, so if `b` were outside the top-2048
   non-pinned blocks, at least 2048 tokens would strictly precede `x`, contradicting `x` being
   top-2048. Therefore every dense winner's block is among the top-2048 non-pinned blocks.
2. **Pinning.** Let `S = {pin} union topK(2048, blocks without pin)`. If the pin block is absent
   from the top-2048 blocks, removing it does not change the top 2048; if it is present,
   reinserting it preserves containment. Hence `|S| <= 2049`, and every dense winner's block is
   in `S`. Reranking eligible tokens inside `S` reproduces the dense top 2048 exactly, including
   tie order and arbitrary traversal restoration from A37.
3. **Implementation of pin plus 2049 blocks.** The kernel forces `block_max[pin] = 0xFFFFFFFF`
   and selects the top `2049` keys by radix (`descending key, ascending block id`). Since the
   pin key is unique in a valid finite row, selected blocks are `pin` plus the top 2048
   non-pinned positive blocks, identical to A37. Blocks with key `0` (all `-inf`/empty) are not
   selected. A non-pinned `0xFFFFFFFF` sets `bad` and triggers the exact full-scan fallback.
4. **Candidate bound.** At most `2048 * 8 + 8 = 16,392` tokens are scanned:
   - `L = 409,600`: `16,392 / 409,600 = 4.002%`, 25.0x candidate reduction.
   - `L = 409,647`: at most `2048 * 8 + 7 = 16,391` candidates, 25.0x reduction.
   - `L = 524,288`: `16,392 / 524,288 = 3.125%`, 32.0x reduction.
5. **Lossless token lower bound `tau`.** If the shortlist is full (`2049` selected blocks, so
   `2048` non-pinned blocks), let `tau` be the minimum peak among the `2048` selected non-pinned
   blocks. Each selected non-pinned block attains its peak at one distinct token, so at least
   `2048` distinct tokens have key `>= tau`. Any token with key `< tau` is strictly outranked by
   those 2048 tokens and cannot be in the top 2048. Filtering `key < tau` is therefore exact;
   `key == tau` is retained for tie handling. The 8-token pin block is excluded from `tau`, and
   its tokens below `tau` are also safely filtered because the 2048 non-pinned witnesses all
   have smaller ids. This filtering reduces radix histogram work; reported `score_reads` still
   counts all unique candidate tokens loaded (`<= 16,392`).
6. **Why other pruning ideas are unsafe.**
   - Keeping `ceil(2048 / B)` blocks is unsound: a block of size `B` may contain one large value
     and `B - 1` tiny ones, so 2048 winners can occupy 2048 distinct blocks (tested by
     single-spike-per-block and high-distinct-block fixtures).
   - `block_min` is not a lower bound on the 2048th element; the same sparse-block case has low
     minima.
   - `block` second-largest values are not a threshold lower bound either, and adding order
     statistics adds metadata traffic without reducing the worst-case 2048 required blocks.
   - Dropping `key == tau` is unsound because ties at the cutoff can win by smaller index.
7. **Block-size tradeoff.** Correctness holds for any `B >= 1` with the same `k + 1` block
   argument. Candidate fraction is at most `min(1, (k + 1) B / L)`, while block metadata and
   phase-1 radix work scale as `L / B`:

   | `B` | blocks at 409,600 | max candidates | metadata/row | candidate bound |
   |---:|---:|---:|---:|---:|
   | 4 | 102,400 | 8,196 | 400 KiB | 50.0x |
   | **8 (A37)** | **51,200** | **16,392** | **200 KiB** | **25.0x** |
   | 16 | 25,600 | 32,784 | 100 KiB | 12.5x |
   | 32 | 12,800 | 65,568 | 50 KiB | 6.25x |
   | 64 | 6,400 | 131,136 | 25 KiB | 3.12x |
   | 256 | 1,600 | all 409,600 | 6.25 KiB | 1x |

   `B = 8` is selected because it matches A37 directly and gives 4x fewer candidate tokens than
   `B = 32`, at 4x metadata/phase-1 keys. `B = 1` degenerates to storing the full score array and
   selecting top-2048 elements. The block extractor computes four 8-token maxima per wave32 with
   a 3-shuffle segmented reduction (`xor 4, 2, 1`), zero LDS.

## Kernel and resource design

All kernels enforce wave32 at compile time (`__AMDGCN_WAVE_SIZE__ == 32`), use
`__launch_bounds__(256)` where applicable, contain no FP64, no explicit local arrays, and no
scratch spills by construction. The lead orchestrator must still confirm VGPR/SGPR counts in the
ISA audit; no silicon ISA or timing claim is made here.

- **`block_max_extract_kernel`**: grid `(ceil(n / 256), m)`, 256 threads, 0 B LDS. Each wave
  loads 32 consecutive scores, computes four 8-token maxima with `exchange<4/2/1>` DPP/swizzle
  primitives, and writes four block maxima (pin and nonfinite rules applied). Completely
  coalesced 128 B score loads.
- **`select_2048_shortlist_kernel`**: one CTA per row, 256 threads (8 waves).
  1. Phase 1 runs shared-memory radix cutoff + ballot scatter over `n_blocks` (`B = 8`) peaks,
     limit `2049`, pin forced to `kPad`, detecting non-pinned `kPad` sentinels and computing
     `min_peak`.
  2. Selected block ids are ascending across wave chunks, so the pinned block is last and compact
     candidate index maps directly to a global token id. `tau` is computed when the shortlist is
     full.
  3. Phase 2 runs radix cutoff + ballot scatter over the candidate tokens, limit `2048`, with
     `key < tau` filtered out and nonfinite triggering full fallback.
  4. Winners are sorted by the 2048-element bitonic network in LDS (`descending key, ascending
     id`) and emitted with bit-exact score reconstruction (`0x80000000` zero keys reload original
     zero sign bits).
  5. Any bad sentinel, pin-order violation, or nonfinite invokes an in-kernel single-CTA exact
     full selector fallback.
- **`select_2048_full_cta_kernel`**: one CTA per row, same LDS structure, exact fallback and
  small-shape baseline (`n <= 16,384`).
- **Production full-scan baseline** (`n > 16,384`): 12 launches per shape batch matching the
  proven streaming radix baseline: 4 x (per-tile histogram + cutoff), count, tile offsets,
  scatter, and final rank sort. Scratch per row is `2 + ceil(n/1024) * 256` `u32` words.
- **`launch_select_2048_e2e`**: end-to-end composition of `block_max_extract` followed by
  `select_2048_shortlist` in two launches on one stream. This is intentionally not a
  cooperative-grid single kernel: keeping the extractor grid at `ceil(n / 256)` CTAs saturates
  all 40 CUs, and avoiding a grid-wide barrier keeps the implementation portable and exact. The
  benchmark separately reports `block_max_ms` so its cost is transparent.

### LDS budget (`SelectShared` = 25,692 bytes)

| Field | Bytes |
|---|---:|
| Union: per-wave radix bins `8 x 256 u32` OR rank pairs `2 x 2048 u32` | 16,384 |
| Selected block ids `2049 u32` | 8,196 |
| Per-bin totals `256 u32` | 1,024 |
| Per-wave above/ties `2 x 8 u32` | 64 |
| Radix state `4 u32` | 16 |
| `bad`, `min_peak` | 8 |
| **Total** | **25,692 (25.1 KiB)** |

`2 x 25,692 = 51,384 B < 64 KiB`, so two CTAs fit per CU by LDS; single-CTA usage is below the
32 KiB target. `SortShared` is `2 x 2048 u32 = 16,384 B`. Histogram and cutoff kernels use
`256 u32 = 1,024 B`. Block-max extractor uses 0 B LDS.

## Memory budget

Compile-time `static_assert(kBudgetTotalBytes < 240 MiB)` covers GPU buffers, host buffers,
reference-row scratch, and the default 64 MiB flush for the maximum supported envelope
`M = 9, L = 524,288`:

| Component | Bytes | MiB |
|---|---:|---:|
| GPU scores (`9 x 524288 x 4`) | 18,874,368 | 18.000 |
| GPU block max (`9 x 65536 x 4`) | 2,359,296 | 2.250 |
| GPU outputs + lengths + err + sink | 147,500 | 0.141 |
| GPU baseline scratch (`9 x (2 + 512 x 256) x 4`) | 4,718,664 | 4.500 |
| Host scores + block max + 3 parity output copies + metadata | 21,676,072 | 20.672 |
| Reference-row scratch (worst fallback full scan) | 13,852,768 | 13.211 |
| Flush buffer (64 MiB, device) | 67,108,864 | 64.000 |
| **Static total** | **128,737,532** | **122.774** |

At the required maximum `L = 409,647`, `M = 9`, `flush = 64 MiB`, the static total is
`115,447,980 B = 110.100 MiB`, under the task's 120 MiB guidance. The harness `MemTracker`
accounts all GPU and host buffers live at once plus a conservative reference scratch allowance,
enforces the strict `< 240 MiB` limit at runtime, and fails if a requested shape exceeds it.
`--flush-mb` is capped at 128 MiB.

## Benchmark harness

Default command:

```bash
hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG index_2049_bench.hip -lamdhip64 -o index_2049_bench
./index_2049_bench --reps 10 --warmup 2 --flush-mb 64
```

Supported options: `--n` (comma list, default `409600,409647`), `--m` (comma list, default
`1,4,9`), `--reps` (default 10), `--warmup` (default 2), `--flush-mb` (default 64, cap 128),
`--help`.

Before any timing, `run_edge_suite` performs bit-exact GPU-vs-CPU parity for:

- All required `L in {2048, 2049, 4097, 65536, 131072, 262144, 409600, 409647}` crossed with
  `M in {1, 4, 9}` on mixed finite rows (zeros, both zero signs, `-inf`, finite bit patterns).
- Tail `L = 409647`, `M = 1` adversarial cases: zero signs, all `-inf`, all equal, ties,
  high-distinct blocks, block-peak ties, threshold ties (full and partial), single spike per
  block, reverse sorted, random finite, skewed, partial pin-tail high, `+inf`, quiet/signaling
  and negative signaling NaN, NaN beyond `len`, negative sNaN inside `len`, `len > n`,
  `len > n` with NaN priority, and zero-length with NaN unreachable.

For each case the gate compares emitted `block_max` word-for-word, checks errors, verifies format,
and compares `scores` bits and `indices` bit-for-bit for the full baseline, the shortlist using
precomputed device `block_max`, and the end-to-end pipeline against the CPU references. Every
sweep shape repeats the parity gate before timing. `correct=1` is printed only after parity
passes; any parity failure aborts before timing.

Timing runs four modes per shape, each preceded by the flush kernel outside the event interval
and all interleaved in rotated order across `reps` after `warmup`:

- `full_ms`: `launch_select_2048_full` on `scores` (production full scan baseline).
- `shortlist_ms`: `launch_select_2048_shortlist` with precomputed `block_max`.
- `e2e_ms`: `launch_select_2048_e2e` (`block_max_extract + shortlist`).
- `block_max_ms`: `launch_block_max_extract` alone.

Stdout prints parity lines, then a clean CSV table with header:

`n,m,reps,warmup,flush_mb,full_ms,shortlist_ms,e2e_ms,block_max_ms,speedup_shortlist,speedup_e2e,full_min_ms,full_max_ms,shortlist_min_ms,shortlist_max_ms,e2e_min_ms,e2e_max_ms,block_max_min_ms,block_max_max_ms,peak_mib,correct`

followed by `SUMMARY parity_cases=... parity_failures=0 peak_mib=... limit_mib=240.000 PASS`.

## Host verification

Commands executed with CPU affinity pinned to CPU 5:

```bash
taskset -c 5 g++ -std=c++20 -O2 -Wall -Wextra -Werror test_index_2049.cpp -o /tmp/test_index_2049_gcc
taskset -c 5 /tmp/test_index_2049_gcc
taskset -c 5 clang++ -std=c++20 -O1 -g -fsanitize=undefined -fno-omit-frame-pointer -Wall -Wextra -Werror test_index_2049.cpp -o /tmp/test_index_2049_ubsan
taskset -c 5 /tmp/test_index_2049_ubsan
```

Observed:

```text
GCC:   SUMMARY cases=30933 fails=0
Clang: SUMMARY cases=30933 fails=0
```

Coverage includes: `sat_add_u32` saturation, `score_key` semantics and bit reconstruction, block
max pin/tail/unreachable/nonfinite contract, host emulation of the 8-wave radix cutoff and
ballot scatter across 16 widths, 5 key modes, and 4 limits, host emulation of the streaming
baseline (counts, tile offsets, scatter, sort), all required `L x M` mixed shapes, adversarial
distributions and special values across all required lengths plus tail-specific cases, error
priority, and negative controls that mutate outputs/block-max metadata and assert the checkers
catch false drops and format violations.

## Integrity and freshness scans

- `cleanup/scripts/find_litter.py` on the four source files: `Total candidates: 0`. On the five deliverables it reports one `suspicious-file` hit for `REPORT.md`; justified because `REPORT.md` is an explicitly requested deliverable.
- `integrity/scripts/ml_redflag_scan.py --files ...`: 5 `CHECK` hits, 0 HIGH. All justified:
  deterministic fixture seeds (fixed for reproducible parity, not cherry-picked runs) and
  `width > limit ? limit : 0` is the top-`limit` radix selection cutoff, not data subsampling.
- `performance/scripts/perf_redflag_scan.py --files ...`: 48 hits (6 HIGH, 42 CHECK).
  All are harness-only or required kernel mechanics: synchronous copies and stream/event syncs
  are outside the timed event window or setup/parity, host logging is not in kernels, barriers
  are required for LDS reductions/flush, errors `atomicCAS` and per-wave radix bin atomics are
  necessary, `atomicMin` runs once per selected block, and the `TINY_LAUNCH` hit is a false
  positive on the `kBlockSize = 8` metadata constant (launches use 256 threads / 32 threads for
  one-wave metadata kernels). No double-precision operation exists in any file after cleanup.

## Not verified here / handoff

- `hipcc` compilation, `-Wall` clean build on the lead's ROCm toolchain, and `-lamdhip64`
  link were not run (containment).
- ISA audit for VGPR/SGPR count, spills, LDS occupancy, wave32 code object, and absence of FP64
  must be run by the lead.
- Silicon parity/benchmark on `framework-3` was not run; no performance numbers or speedup
  claims are asserted in this report.
- review is pending per repository rules.
