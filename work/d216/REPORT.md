# D216 REPORT — bounded reuse removes streaming gather rereads

Assignment C D216, owner `work/d216` only, lock 5, core 5. Private development study;
no network, agents, real I/O, hardware, deployment, or tracked edits. Coordinator C
is the consumer. Inputs are the pinned MC13 originals/patch/harness and V source;
`mc13/manifest.sha256` and `mc8/manifest.sha256` were checked with `sha256sum -c --quiet`
and both passed before work.

## 1. Decision

Implemented a distinct two-tier bounded reuse scheme in a **352-line delta against
MC13** (`d216.patch`, +263/-19 lines in `engram_io.cpp` and `engram_reader.hpp`;
`halomesh_transport.h` untouched):

1. **Completed-block page reuse (dense chunks only).** A validated page is copied
   into reader-owned storage before its staging slot can be recycled. Later chunks
   scatter directly from that owned page, with no read, no pending-count increment,
   and no mutation of ordered landing buffers. Capacity is fixed per step at
   `min(1024, qd * (num_chunks - 1))` pages (max 4 MiB virtual reserve; only touched
   pages are resident). Eviction explicitly invalidates the old owner.
2. **Bounded row representatives (sparse chunks).** A lazy fixed-size open-addressed
   table (`16384` slots, max `8192` live entries; keys+vals+generation = 256 KiB
   touched only when enabled) maps a local row to the sink slot of an
   already-scattered request. Duplicate rows in a completed block reuse that exact
   272-byte payload from the landing buffer; no whole-page copy. A miss falls back
   to MC13's top-up read. Enabled only for `num_chunks > 1`, request count
   `>= 16384`, and chunks with reuse density `requests * 10 >= block_groups * 11`
   (cold sparse chunks do zero row work; dense/page-retained blocks skip row recording).
3. **No new read ordering or status policy.** Per-chunk prepare, sort, grouping,
   late refs, stub-drain, timeout/cancel, Tier-1 merge/publish and checked layout
   paths remain MC13's. No persistent cache survives a gather; tables are cleared
   or generation-bumped at entry.

The concrete target case is fixed: **`dup8192` baseline 547 blocks / MC13 2,531
reads / D216 547 reads** (2,240,512 B; top-ups 1,984 → 0). `dup512`, `dupx8192`,
`allsame512`, `collide*`, and dense `evict8192/qd64` also match the original block
set; `bound8192` falls 5,982 → 4,357 reads (-27.2%) with 261 residual top-ups.
`cold8192` remains 65,272 reads (+6 vs original, same as MC13; no page copies and no
row-table allocation). All success-path landing bytes, `ready_rows`, callback
sequences, Tier-1 state and statuses match original V; all 69 cases match MC13 too.

## 2. Exactness and edge controls

Final suite: **69 cases at each of qd=1, 64, 128; 0 defects vs original V and 0
defects vs MC13** (`logs/d216_vs_orig_qd*_final.txt`, `logs/d216_vs_mc13_qd*_final.txt`,
`logs/suite_*_final.txt`). Strict fields include status, final `ready_rows`,
published `ready_rows` sequence, cancel flag, oracle absolute payload check on every
nonzero row slot, byte-identical full/per-chunk landing digests, Tier-1 state digest,
distinct submitted blocks and first-occurrence submit order.

Covered fixtures/cases: cold/bound/dup/dupx/allsame/onechunk/odd/tiny; row and flat
sinks; Tier-0 and Tier-1 (including small eviction cache); `chunk0cached`,
`allcached`, poisoned reader with/without reads; cancel before, at first/middle/last
publish and cached; short read, EIO, bad trailing/slot pad at first/later offsets,
timeout, invalid layout at first row and chunk-1 row; null reader; and new
`collide512`/`collide8192` (16 colliding blocks, duplicate rows across chunks),
`evict8192` (32 dense chunks spanning 4,096 blocks > cap 1,024, forcing eviction and
fallback top-ups), plus `dup8192` fault/cancel/tier1-evict cases and
`evict8192/fault_err500`.

Negative controls (`make_mutants.py`, built and run by `run.sh`):

| Mutant | Bug | Defects qd64 | Defects other |
|---|---|---:|---:|
| `mut_stale_stage` | retain staging slot index and read `staging` directly instead of copied page | 9/69 (`dup8192`, `evict8192`, fault/cancel cases; oracle wrong rows 48,343 / 13,312 / 768) | 18/69 at qd1 |
| `mut_evict_stale` | eviction overwrites slot without clearing old owner's retain slot | 3/69 (`evict8192` row/flat/tier1, oracle bad=3,072 each) | 3/69 at qd128 |

Inherited MC13 layout-timing note (not a retention defect): a development probe with
the first invalid row at chunk 1 after chunk 0 had already completed (`collide512`,
bad row at index 2,048) showed MC13 and D216 both publish chunk 0 (`ready=256`,
`pub_seq=256`) before returning `HM_TRANSPORT_E_BAD_LAYOUT` status 22, while original
V validates all rows first and publishes nothing. D216 preserves MC13's status,
ready_rows and callback sequence on that path; D217 owns the non-OK layout policy.
The final 69-case suite keeps layout checks where original and MC13 agree
(`layout/bad_first_collide`, `layout/bad_chunk1_dup`, existing `fault/badlayout`).

## 3. Measured costs (dev CPU, L3 host; synthetic io_uring only)

**Method.** 9 interleaved rounds x 2 reps (rep 0 cold first call, rep 1 warm) x
{orig, mc13, d216}, arm order alternating each round, one core 5 under exclusive
lock 5, strict `clang++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror
-fno-fast-math -ffp-contract=off`, synthetic `io_uring` boundary only, no real I/O.
Every rep printed; medians and min/med/max are in `logs/measurement_final.txt`;
paired d216/mc13 per-round ratios are in `logs/paired_final.txt`. Timings are real
dev-host times; `chunk0_vnow` at `L=100000` uses the fake device's virtual clock
(L2), not a hardware claim. "host" is wall minus synthetic device-call time and
includes preparation, sorting, maps, scatter, Tier-1 publish, checks and cleanup.

### 3.1 Submitted blocks/bytes and memory charge (exact integers, L=0)

| case | orig blocks/B | MC13 blocks/B | D216 blocks/B | D216 reader vec B | D216 retained used/cap B | D216 row reps | peak RSS KB (orig/MC13/D216) |
|---|---|---|---|---:|---:|---:|---|
| cold512 | 4,095 / 16,773,120 | 4,095 / 16,773,120 | 4,095 / 16,773,120 | 315,690 | 0 / 0 | 0 | 8,140 / 8,276 / 8,276 |
| cold8192 | 65,266 / 267,329,536 | 65,272 / 267,354,112 | 65,272 / 267,354,112 | 5,050,980 | 0 / 0 | 0 | 31,730 / 33,360 / 33,360 |
| bound512 | 2,596 / 10,633,216 | 2,622 / 10,739,712 | 2,622 / 10,739,712 | 332,058 | 0 / 0 | 0 | 31,704 / 33,424 / 33,424 |
| bound8192 | 4,096 / 16,777,216 | 5,982 / 24,502,272 | **4,357 / 17,846,272** | 4,235,876 | 0 / 0 | 3,699 | 31,704 / 33,424 / 33,424 |
| dup512 | 35 / 143,360 | 70 / 286,720 | **35 / 143,360** | 429,146 | 143,360 / 262,144 | 0 | 31,704 / 33,424 / 33,424 |
| dup8192 | 547 / 2,240,512 | 2,531 / 10,366,976 | **547 / 2,240,512** | 6,895,204 | 2,240,512 / 4,194,304 | 0 | 31,704 / 33,424 / 33,612 |

Max D216 peak RSS is 33,612 KB against the 450/650 MiB caps; total retained page
reserve cap is 4,194,304 B (1024 pages); row table is 262,144 B lazy; staging is
262,144 B unchanged. `vec_bytes` counts capacity, `retained_used` counts touched
pages, and both are reported so virtual reserve is not mistaken for RSS. Whole
`meas/` scratch is well under 64 MiB.

### 3.2 Timing medians of all 18 reps, L=0 (µs for 512; ms for 8192)

| case | orig first / ch0 / host / wall | MC13 first / ch0 / host / wall | D216 first / ch0 / host / wall |
|---|---|---|---|
| cold512 | 403.1 / 480.4 / 557.4 / 1018.6 µs | 137.0 / 347.0 / 424.9 / 869.7 µs | 129.6 / 324.6 / 392.1 / 830.5 µs |
| cold8192 | 8.183 / 8.311 / 12.973 / 19.877 ms | 0.295 / 5.128 / 9.121 / 16.288 ms | 0.272 / 4.732 / 8.831 / 15.858 ms |
| bound512 | 309.5 / 400.6 / 440.5 / 734.4 µs | 109.9 / 293.5 / 326.3 / 623.2 µs | 112.0 / 304.3 / 336.7 / 629.8 µs |
| bound8192 | 4.549 / 5.864 / 7.709 / 8.184 ms | 0.177 / 3.453 / 7.983 / 8.645 ms | 0.182 / 4.116 / 7.562 / 8.036 ms |
| dup512 | 217.5 / 273.2 / 273.4 / 279.6 µs | 91.8 / 118.9 / 227.2 / 239.5 µs | 94.2 / 127.7 / 232.9 / 237.6 µs |
| dup8192 | 4.946 / 7.914 / 7.991 / 8.059 ms | 0.141 / 1.257 / 5.630 / 5.924 ms | 0.144 / 1.883 / 5.807 / 5.875 ms |

Paired warm d216/MC13 ratio medians at L=0 (9 pairs; <1 = D216 faster):
`cold512  first 0.989, host 0.975, wall 0.965, ch0 0.966`;
`cold8192  0.919 / 0.919 / 0.944 / 0.915`;
`bound512  1.031 / 1.050 / 1.034 / 1.046`;
`bound8192 0.961 / 0.957 / 0.938 / 1.193` (ch0 worse in 9/9 pairs);
`dup512   1.027 / 1.038 / 1.020 / 1.059`;
`dup8192  0.985 / 1.011 / 0.976 / 1.414` (ch0 worse in 9/9 pairs).
At L=100000 the paired warm medians for host/wall are noisy but of the same scale
(`logs/paired_final.txt`: cold512 host 0.971/wall 0.974, bound8192 host 1.107/wall
1.074/ch0 1.153, dup8192 host 1.259/wall 1.213/ch0 1.319; paired intervals are
wide, e.g. dup8192 host [0.875,1.470]). Cold rep-0 first calls were not discarded
(e.g. cold8192 first 438.0 µs D216 vs 459.2 µs MC13; bound8192 210.3 vs 191.7 µs);
hybrid medians and full min/med/max are in `logs/measurement_final.txt`.

### 3.3 Interpretation / overhead gate

- **First useful read:** not deferred. Paired warm first-submit medians are
  0.919–1.031x MC13 at L=0 and 0.980–1.060x at L=100000; cold rep 0 overlaps too.
  Cold/bound512 paths with reuse disabled are at parity with MC13.
- **Read elimination:** D216 removes all `dup*`/dense top-ups (dup8192 -78.4% reads,
  -78.4% submitted bytes; bound8192 -27.2% reads, -27.2% bytes). Cold8192 keeps
  MC13's +6 reads (0.0092%) because eliminating six isolated new-row collisions
  would require copying all completed pages and was rejected as unhelpful overhead.
- **Chunk-0 publish cost:** page copies and row copies happen before chunk 0 can
  publish. Consistent paired regressions: `dup8192` ch0 +41.4% at L=0 (1.257→1.883
  ms) and +31.9% at L=100000 (2.141→2.865 ms); `bound8192` ch0 +19.3% at L=0
  (3.453→4.116 ms) and +15.3% at L=100000. This is the measured trade for eliminating
  the rereads; total host/wall is neutral-to-better in warm L=0 and the paired
  intervals are wide. If C treats chunk-0 publish as the hard first-useful ceiling,
  the fallback is to disable retention (cap 0) and keep MC13's 2,531/5,982 reads;
  no scheme that copies after completion can avoid this without larger registered
  staging or device-side reuse.
- **Bound/cold residual:** bound8192 still has 261 top-ups (density ~1.13 sparse
  chunks, row reps cover duplicate rows; remaining are first-seen rows in completed
  blocks). Cold8192 has 6. Row table is intentionally gated off for 512-request
  steps and cold chunks to avoid paying 256 KiB allocation/lookup for no benefit.

## 4. Uncertainty, deviations, limitations

- Host timing has material run-to-run spread (min/med/max in
  `logs/measurement_final.txt`); paired ratios are the primary comparison, but even
  paired host ratios range widely. No claim is made about target hardware speed;
  chunk0 virtual clocks are L2 device-model outputs. Next L4 test on an authorized
  node: measure 4 KiB random-read latency at QD64 for one Engram step and substitute
  into the real target TTFT/decode timing.
- `clang++ 23` was used with the exact strict flags and no warning suppressions.
  GCC 16 emits pre-existing `-Wsubobject-linkage` on V's anonymous-namespace cache
  types even for the unchanged original; `-Wno-subobject-linkage` was not used.
- Design deviation from pre-implementation `PLAN.md`: row representatives were added
  after the first page-only prototype showed unhelpful page-copy overhead on
  cold/bound; the page pool was narrowed to dense chunks and capped at 1024 pages.
  PLAN's falsifiers still govern the delivered result.
- Row table lifetime is per gather (generation bump/clear); page pool is cleared at
  entry and capacity stays bounded by 4 MiB per reader; no cache persists across steps.
- Inherited MC13 mid-chunk layout publish behavior above is unchanged; D217 owns it.
- Only `engram_io.cpp` and `engram_reader.hpp` change; `halomesh_transport.h` and all
  public signatures are unchanged.

## 5. Integration / next named test for coordinator C

1. Apply `d216.patch` to the MC13-patched tree (`patch -p1 < d216.patch`) and run
   `bash run.sh` (or individual `build.sh`, `build_mutants.sh`, suite loops,
   `measure.sh 9 2`, `aggregate_measure.py`, `paired.py`). `run.sh` was run after the
   final source edit and completed with `replay done`: all 6 suite comparisons
   `cases=69 defects=0`, mutant defects 9/18/3/3, measurement complete.
2. Decide with D217 and the owner whether the chunk-0 publish regression on
   `dup8192` (+41% L=0) is acceptable for -78% reads; if not, do not take the page
   tier, and revisit larger registered staging or device-side reuse rather than
   silently accepting rereads.
3. Next named test (target): one 8192-row and one 512-row step on the dedicated
   Engram NVMe at QD64, measuring actual first-read, chunk-0-ready and full-step
   times with and without `d216.patch`, plus exact greedy parity; also initialize
   the row table at reader open if startup allocation is preferred over first
   completed block (synthetic harness cannot exercise open without real I/O).

## 6. Artifacts and hashes

- `d216.patch` — unified diff against MC13 (`transport/src/engram_io.cpp`,
  `transport/src/engram_reader.hpp`); verified by `patch -p1` onto a copy of
  `mc13/src` producing byte-identical files.
- `d216/src/`, `mc13/src/`, `orig/` — source trees used; `mc13/src` built from
  `orig/` + MC13 `new_gather.inc`/`make_patch.py`.
- `harness/harness.cpp`, `harness/compare.py` — strict synthetic harness (real
  included source; fake syscall boundary) and exact comparison.
- `make_mutants.py`, `build_mutants.sh`, `build.sh`, `measure.sh`, `aggregate_measure.py`,
  `paired.py`, `run.sh`.
- `logs/` — final run output, 69-case suites/comparisons at qd 1/64/128, mutant
  runs, `measurement_final.txt`, `paired_final.txt`, `run_final.txt`; `meas/` —
  every raw rep (54 files, nothing discarded).
- `PLAN.md` — pre-implementation plan (left unedited); `manifest.sha256` — checksums
  of delivered artifacts. Input hashes checked before work:
  `orig/engram_io.cpp 5a8505e7…`, `orig/engram_reader.hpp a5bb4862…`,
  `orig/halomesh_transport.h 0acd887d…`, MC13 `new_gather.inc f0e8f9bc…`,
  MC13 original harness `26139e7e…`.
