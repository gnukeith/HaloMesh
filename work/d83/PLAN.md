# D83/C06 failover plan: per-call guard + exact compact peak-replay selector

Scope: dense index score replay only (half-rate layers 2/8/14). No layer-20
exchange, HIP build, hardware, network, private data, or production edit.
CPU 14, one job, <=512 MiB RSS per child, <=128 MiB disk. Work only in work/d83.
Read-only inputs: review/cycle/c06/*, a63/*, reference-v8/kernels.

## Failover finding (recovered C06 state)

The recovered C06 Python models ran, but `keycheck.cpp` was not proven to exit:
its raw-bit `for (u = 0x7f800000; u != 0; u += 0x001fffff)` sweep is a
near-2^32 iteration printing loop. Executed once here it wrote 27 GB in 60 s
before timeout; the output was removed immediately. The replacement bounds
every generator and streams output with 50,000-line / 8 MiB caps (19,453 lines,
383,123 bytes).

Source recheck found and fixed these C06 defects:
- `keycheck.cpp` read a 6-word page table out of bounds for r>0/stride>1;
  `keycheck.py` parsed LO/PO incorrectly and never tested aligned/non-null
  `valid_pages` cases.
- `selector.py` located/read every position instead of the v2 16-row kernel's
  64-key tile locate/load; ignored `table_stride`; assumed replay read only
  reachable keys instead of loading selected 8-key blocks; did not model raw
  `length > n`; production-width tests never varied effective length and only
  shape-checked shorter lengths; missed the candidate-PAD dense fallback.
- `guard.py` defaulted safety flags to true; `row_delta` omitted the old
  `table_fill_rows` per-row write (`4*stride` bytes) and one of the two global
  512-ID-list accesses (write+read = `8*512` bytes); replicated-copy scores/
  bytes were not multiplied by 3; break-even binary search used a non-monotone
  eff=n span oscillation.
- `counts.py` modeled only ping-pong lane splits, not `prompt_block`/
  `prompt_partition`; step 1000/4097 lanes and the 47-row tail schedule were
  wrong. A63's aggregate launch gate admits per-call regressions, including the
  tail (9 old vs 12 new launches).

## Current full path and cost (read from source)

`index_queries` (forward.cpp:859) -> `index_queries_chunk` (forward.cpp:663).
Per chunk: `table_fill_rows` + `hm_index_iu8_with_maxima` +
`hm_select_tiled_with_maxima` = 3 launches. Cap = `index_chunk_rows(n,false,cr)`
(runtime_internal.hpp:279) = min(4096, kSeqPageTableTmpBytes/(4*stride),
128MiB/(4n), 36MiB/scratch). `row_words`/`tile` at index.hip:723,726;
`shortlist_selection` (selection.hpp:31) is true for n>40960 and m>=2, so long
calls use one `index_513_shortlist_kernel` launch. Distributed ownership is
`boundary` (dist_index.hpp:88); ranks validate all pages for all rows
(forward.cpp:739-757), then score own rows. Solo-prefill lanes come from
`prompt_partition`/`PrefillSchedule` (runtime_internal.hpp:1767-1950) and
`target_layers` dual/ordered branches (forward.cpp:2100-2205); ping-pong is
default on (engine.cpp:1140-1218), distributed indexing is default off.

## Work to remove

Dense FP32 score stores (4n bytes/row), byte-mask writes (ceil(n/8) bytes/row),
per-row page-table replication write (4*stride bytes/row), and old candidate
logit reads (4*cand bytes/row). Everything visible stays: peak pass computes
every reachable score, sticky-checks every reachable head/total/page, ranks top
512 blocks unpinned, replays selected blocks with identical arithmetic, writes
ascending positions with -1 padding.

## Assumptions (each is a guard gate)

1. Single slot per call (`batch == nullptr`), so the persistent slot page table
   is read at row 0; `table_fill_rows`'s per-row copy is redundant.
2. Every old and new chunk has m >= 9, keeping both paths in the 16-row kernel
   family and matching a63's stated eligibility. Note: c06 claimed legacy and
   v2 arithmetic differ by association. Source shows v2 folds 0.25f into a
   query scale that is an e8m0 power of two; 0.25 is an exact power of two, so
   modeled finite products are bit-identical (exhaustive scale test in report).
   Without HIP codegen evidence the gate is conservative, not a proven
   arithmetic difference.
3. Peak pass finiteness/page-checks every reachable score, including losers;
   replay repeats sticky checks on reachable positions and masks the last
   partial block by row length. Reachable -inf head groups reject even when the
   total is finite. Never publish an error row.
4. Peak maxima and replay scores reuse the dead 128 MiB logit arena with a
   private launcher, since `launch_index` rejects maxima overlapping `p.logits`.
   Peak layout is ceil(n/8) words/row; replay layout is 8*512=4096 words/row;
   512-ID list uses 512*4 bytes/row in the 36 MiB scratch.
5. Both paths pay peak key/query/weight reads, peak-word stores and 512
   position stores; those cancel. Differential bytes/row (OLD-NEW):
   `4n + ceil(n/8) + 4*cand + 4*stride - 8*512 - 8*C - w*68*C -
   2304*ceil(C/64)`, C=8*min(512, reachable_blocks), cand =
   min(513, reachable_blocks)*8 - 8 + last_span. `4*stride` credits only the
   removed table-fill write (source read may hit cache); `8*512` charges both
   write and read of the ID list. Token ranking assumes 4096 replay scores are
   staged once into LDS (like the shipped 513-block kernel); global re-reads
   per digit would add up to 16*C bytes/row. QW per tile assumes a 64-key-tiled
   replay grid like v2; one-CTA-per-row query reuse would remove
   2304*63 bytes/row and lower byte break-even sharply. Neither is hardware
   measured.

## Conditional end-to-end opportunity and counterargument

Worst-row byte break-even (span=1, >=513 reachable blocks):
w=1 -> n=106,618 groups; w=1.25 -> 123,246; w=1.5 -> 139,874; w=2 ->
173,131; w=3 -> 239,646; w=4 -> 306,160. A63 admits n>=65,536, so its admitted
band 65,536..106,618 regresses up to 172,028 B/row. The 409,647-token scenario
has max half-rate n=204,823, so w>=3 rejects the entire scenario on bytes.

On the full input, the guard accepts only calls with rows ~4096 and large n:
step 8192 distributed accepts 111/210 a63-eligible calls (105/111 also pass a
strict per-rank 4x launch test; accepted n=122,880..196,608, launch gate binds
before bytes); step 4096/2048/1024/1000 accept 0 (per-call launch ratio <4x and
byte regressions); step 4097 accepts 114 large boundary lanes (rows 3999..4036,
n=124,928..200,704) while rejecting all 1..99-row tails; the 47-row tail is
rejected in every step on launches 9 vs 12 despite a positive byte delta. With
distributed off, step 8192 accepts 144 calls (n=108,544..204,800). At w=1.5,
2, 3, 4 accepted calls fall to 84, 36, 0, 0. Aggregate a63 savings hide 63
byte-regressing and 99 launch-regressing calls at w=1; the guard falls back to
the original path for every one. Bytes are not time: replay key reads are
scattered while peak reads stream, and no weight w is measured.

## Minimal disproof and corner cases

- Exact host C++ differential against real `hip/selection.hpp` and
  `hip/pages.hpp`: all helper functions, bounded raw-bit patterns, keys,
  cutoffs, matches, counts, positions, width, shortlist dispatch, page
  locate/ratio/complete/valid_pages.
- Selector differential vs full dense ranking and shipped pinned 513 path:
  exhaustive signed/tied small cases, production widths through 204,823 groups,
  varied reachable lengths, both +/-0, all-equal and block-cutoff ties, partial
  last blocks, unreachable poison, bad pages, nonfinite losers, -inf head group
  with finite total, raw length>n, page permutations/sources, read counts
  bounded by peak + 8*512, ascending/range/-1 padding, 4097-key pin
  counterexample, candidate-PAD fallback.
- Guard: every gate rejects its own counterexample; clean call accepts;
  capacity/overflow/ownership sweep; coherence; fail-closed flags; tail and
  tiny-lane rejections; corrected bytes/weights; exact monotone break-even.
- Full input: exact schedule for all 409,647 tokens across steps
  8192/4096/2048/1024/1000/4097, distributed on/off, chunk/launch/score
  distributions, tails, error-path rescan cost, hardware applicability limits.

## Exactness

Replay must reproduce `score_key` order, earlier-position ties, ascending IDs,
-1 padding and the sticky first error code for every reachable failure. One
changed ID, lost rejection, or unpublished arithmetic change fails the model;
device arithmetic/ISA parity requires a future HIP build and parity test.

## Independent validation

Read-only reviewers rerun scripts with bounded output and compare against their
own blind selector and schedule model. No self-approval.

## Future isolated hardware protocol

Interleave baseline / peak-only / replay / both, five runs after warmup, with
per-call p50/p99 exposed time for cold/warm/queue, tails and sticky-error paths;
falsify scattered 68-byte key weight, 2304 B/tile QW reads, 4-launch count, and
occupancy/barriers against measured exposed cycles. Inspect generated ISA for
v2 contraction/denormal parity. Out of scope here.

## Retention and fallback

Retain only as a conditional, per-call-guarded prototype: no accepted
regressions in modeled bytes/launches/scores on the modeled solo cold prefill;
every rejection runs original path unchanged with explicit reasons. Do not
promote to production or any hardware claim until exact HIP differential,
compile/ISA parity, and interleaved hardware timing exist. Open issues:
per-call aggregate gate accepts 6/111 calls where one rank has only 3.375x
launches (strict per-rank 4x would reject them); replay kernel/private launcher
is not written; replay score LDS staging and query-residency assumptions
change byte break-even; no measured scatter weight; batched/multi-slot and
decode paths are excluded by gates; distributed indexing is default off.
