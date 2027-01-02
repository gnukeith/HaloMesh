# D83/C06 failover report: compact peak-replay selector and per-call guard

Research-only CPU model. No HIP build, hardware, network, private data, service,
commit, global edit, approval, or production integration. All work is under
`work/d83`; inputs were read-only `review/cycle/c06/*`, `a63/*`, and
`review/reference-v8/kernels`.

## Failover recovery and corrected source review

The recovered C06 `keycheck.cpp` hung at execution: its unsigned-wrap loop
`for (u = 0x7f800000; u != 0; u += 0x001fffff)` runs near 2^32 iterations
while printing. One 60-second attempt wrote 27 GB; the file was deleted
immediately. Its compile had succeeded, but exact exit was never confirmed.
The replacement generator is bounded and `keycheck.py` streams stdout with
50,000-line / 8 MiB caps.

Other recovered defects corrected in `work/d83`: out-of-bounds 6-word page
table reads in `keycheck.cpp`; broken LO/PO/VALID_PAGES parsing and missing
aligned `valid_pages` cases in `keycheck.py`; per-position page modeling instead
of v2 64-key tile locate/load, ignored `table_stride`, reachable-only replay
read count, unmodeled `length > n`, missing variable-length production tests
and missing candidate-PAD dense fallback in `selector.py`; unsafe default-true
guards, omitted table-fill write and ID-list read bytes, omitted 3x replicated
copy accounting, and non-monotone break-even binary search in `guard.py`;
missing `prompt_block`/`prompt_partition` boundary lanes for steps 1000/4097
and incomplete tail/error accounting in `counts.py`.

## Commands run (cwd `work/d83`, CPU 14, one job)

```bash
R=<read-only reference-v8>/kernels
taskset -c 14 python3 -B guard.py
taskset -c 14 python3 -B selector.py
taskset -c 14 python3 -B assoc.py
taskset -c 14 c++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$R/hip" -I"$R/include" \
  keycheck.cpp -o keycheck
taskset -c 14 python3 -B keycheck.py
taskset -c 14 python3 -B counts.py
```

Verification after the last edit:
- `guard.py`: PASS 16 counterexamples, capacity/ownership sweep, byte components.
- `selector.py`: PASS pin counterexample, exhaustive 29,524 small cases,
  27 widths / 87 effective-length cases, ties, sticky/error codes, page
  permutations 44 effective lengths, read counts. 5.7 s, RSS 89.8 MiB.
- `assoc.py`: PASS 845,325 finite e8m0 scale-pair products bit-identical;
  FP32 NaN payloads excluded as hardware-specific.
- `keycheck.py`: PASS header differential, 19,453 lines, 383,123 bytes
  (BK 6656, CM 32, EK 144, KB 20, LO 1320, MT 32, PB0 64, PB1 16, PN 8, RT 5,
  SB 64, SK 6656, SS 20, SW 18, VP 192, WC 9, WW 36).
- Clang UBSan/ASan `-O1` build and run exited 0 with identical output SHA-256
  `3d26d915bb9a6d803e1949abccc57cf52141881133044957635f1a175067deff`.
- Negative check: monkeypatching `keycheck.score_key` to 0 exited 1 with 20
  mismatches, proving the differential detects a model break.
- `counts.py`: exit 0, 8.3 s, RSS 14.3 MiB, 164 lines; reproduces a63 published
  8192/4096 totals (21462/12906 launches, 218,839,807,308/107,679,226,017 score
  slots, 11,232/2,676 and 12,033/4,968 half-rate launches).

## Full-input schedule and tail results

Exact solo-prefill schedule from `prompt_partition`/`PrefillSchedule` for
409,647 tokens, ping-pong default on:
- Steps 8192/4096/2048/1024 match C06's naive lane split (`lanes=101/201/401/801`).
- Step 1000 differs: 50 lanes have rows <256 (rows 8..248), exact lane rows
  8..992 vs naive 263..512.
- Step 4097 differs: 100 lanes have rows 1..99, exact lane rows 1..4096 vs
  naive 1996..2049.
- In every step, the final 47-row lane has `n=204823`, `old_launch=9`,
  `new_launch=12`, `delta=+19,328,877 B` per half-layer call. A63 admits it;
  the guard rejects it with `launches: per-call 9 < 4x12` and runs original.

## Old vs proposed chunk/cost distributions (distributed on, w=1)

| step | calls/half | a63 elig / guard accept | dense launches orig/a63/guard | half launches orig/a63/guard | score slots orig/a63/guard |
|---|---:|---:|---:|---:|---:|
| 8192 | 404/303 | 210 / 111 | 21462 / 12906 / 15795 | 13311 / 4755 / 7644 | 218,839,807,308 / 107,679,226,017 / 148,073,510,220 |
| 4096 | 804/603 | 414 / 0 | 23133 / 16068 / 23133 | 14562 / 7497 / 14562 | 218,059,666,764 / 107,704,391,841 / 218,059,666,764 |
| 2048 | 1604/1203 | 822 / 0 | 26328 / 22710 / 26328 | 16911 / 13293 / 16911 | 217,669,596,492 / 107,716,974,753 / 217,669,596,492 |
| 1024 | 3204/2403 | 1638 / 0 | 33771 / 37812 / 33771 | 22500 / 26541 / 22500 | 217,474,561,356 / 107,723,266,209 / 217,474,561,356 |
| 1000 | 3280/2460 | 1665 / 0 | 34794 / 38583 / 34794 | 23346 / 27135 / 23346 | 217,470,335,852 / 107,813,684,609 / 217,470,335,852 |
| 4097 | 800/600 | 414 / 114 | 24591 / 16779 / 18777 | 15714 / 7902 / 9900 | 218,791,644,177 / 107,663,668,647 / 146,126,752,785 |

Step 8192 details: corrected bytes saved a63 101,438,041,671, guard
101,152,776,192; a63 per-call regressions bytes<=0 63, launch<4x 99, either 99;
a63 aggregate launch gate 11232/2676=4.197, guard accepted 14022/2688=5.217.
Guard fallback reasons: eligibility 93, bytes 156, launches 192. Resolved chunk
sizes: orig n=4437 min=15 max=4096; a63 n=1362 min=15 max=4096; guard n=2436
min=15 max=4096. Accepted per-call: old chunks [16,18,21,24,27,27], new chunks
[3,3,3,3,4,4]; launch ratio [4,4.5,5.25,6,6,6], min-rank ratio
[3.375,4.5,5.25,6,6,6] (strict per-rank 4x count 105/111); worst-row delta
[68,100,93,828,222,468,351,108,376,836,376,836] B; saved/call
[2.79e8,3.84e8,9.11e8,1.44e9,1.54e9,1.54e9] B; accepted rows 454,656/1,228,941
(37.0%), all rows 4096, n=122,880..196,608. Calls with n=198,656..204,800 are
rejected on launches: the new arena cap drops below 1,366 rows so each owner
needs 2 chunks (24 new launches vs 81 old, ratio 3.375).

Step 4097 accepts 114 large boundary lanes (rows 3999..4036, n=124,928..200,704,
old chunks 18..24 vs new 3, ratio 4.5..6, strict4x 114/114, worst delta
76,676..393,988 B, accepted rows 457,995/1,228,941=37.3%); all 1..99-row
tails are rejected (arithmetic 57 calls, launches 486, bytes 312).

Distributed off (3 replicas), step 8192: guard accepts 144/210, dense launches
59022/33579/38385, half launches 35667/10224/15030, score slots
635,581,456,356/302,099,712,483/365,602,496,484, saved bytes
304,314,125,013/370,913,181,696, accepted n=108,544..204,800, rows
589,824/1,228,941=48.0%, strict4x 144/144. A63 per-call regressions: bytes 63,
launch 24, either 66.

## Scatter-weight sensitivity and byte break-even

Corrected worst-row (span=1, >=513 blocks) break-even n groups:
w=1 106,618; 1.25 123,246; 1.5 139,874; 2 173,131; 3 239,646; 4 306,160.
Sensitivity at w=1: omitting table-fill write credit -> 108,233; charging only
one ID-list access -> 106,128. Worst-row delta at n=65,536 is -172,028 B/row;
at n=131,072 is +102,404 B/row.

Step 8192 distributed sweep:
- w=1.00: accept 111 (strict4x 105), saved 101,152,776,192, a63 byte regress 63.
- w=1.25: accept 108 (105), saved 69,512,822,784, regress 87.
- w=1.50: accept 84 (81), saved 41,910,435,840, regress 111.
- w=2.00: accept 36 (33), saved 7,542,964,224, regress 159.
- w=3.00/4.00: accept 0, saved 0, regress 210 (all a63-eligible).

## Errors

Reachable nonfinite total, reachable nonfinite head group with finite total,
reachable bad page, and raw `length > n` reject sticky first code (model tests
verify isolated and mixed allowed race codes); unreachable poison/bad page is
masked. Old shortlist fallback reads stored dense logits up to 4 cutoff passes
+ 1 scatter pass: <= 5*eff*4 bytes/row, i.e. <= 1,310,720 B/row at eff=65,536
and <= 4,096,460 B/row at eff=204,823. New peak pass rejects in pass 1 and has
no dense rescan; error rows are never published. Mixed bad-page/nonfinite
first-code order can race across concurrent tiles; only isolated codes are
claimed exact.

## Association check

C06 assumption 2 claimed legacy 4/8-row and v2 16-row arithmetic differ by
association. Source expressions differ syntactically, but 0.25f and all finite
e8m0 scales are exact powers of two; `assoc.py` finds 845,325 modeled products
bit-identical. Without HIP codegen/ISA evidence, `m >= 9` remains a conservative
gate matching a63 eligibility, not a proven arithmetic difference. NaN payload
propagation is hardware-specific; both paths reject nonfinite results.

## Hardware applicability and open objections

- No HIP kernel was written or built; peak-only, block-rank, replay and
  token-rank private kernels do not exist. `shortlist_selection` is calibrated
  for gfx1151, and occupancy, barriers, scattering, cache reuse, launch latency
  and exposed timing are unmeasured. Bytes are not time.
- Replay token ranking assumes 4096 score keys are staged once into LDS. If
  read from global per digit, add up to 16*C bytes/row (~64 KiB/row), moving
  break-even higher. Replay QW assumes v2-like 64-key tiled grid (2304 B/row/
  tile); keeping query/weights resident per row would remove 2304*63 =
  145,152 B/row and sharply lower byte break-even. Neither is measured.
- The guard's per-call launch gate is aggregate across 3 ranks; 6/111 accepted
  calls at w=1 have one rank at 3.375x launches. A strict per-rank 4x gate would
  reject them (105/111 remain). Accepted calls still reject very long
  distributed calls (n>196,608) and all 47-row tails despite positive bytes.
- C06/A63 aggregate accounting hides per-call regressions: at w=1, 63 a63
  byte-regressing and 99 launch-regressing calls; at w=2 159/210 byte regress.
  The guard falls back per call, preserving original path and reasons.
- Guard rejects multi-slot batch (`batch != nullptr`), HIP graph, non-prefill,
  layer 20/cr=1, n<65,536, rows>8192, chunks with m<9, and distributed rows<4.
  Distributed indexing is default off; ping-pong is default on. Batched/decode
  paths, layer-20 exchange, full model parity, greedy/sampled parity and
  hardware timing remain untested.
- No approval, promotion, or production claim. Retain only as a conditional
  guarded prototype pending independent review, HIP compile/ISA parity and the
  isolated hardware protocol in PLAN.md.

## Checksums (SHA-256)

Work files:
```
2cc5ff737a944531a07b987ef4ab7e2e70662be7e60bd6a1489caff46a1c620f  PLAN.md
d010d486e392c7d3fdc377e885ccb4ca738088dbdfeaa970854541c3df2bfe29  selector.py
eef6ee9f2270bd5ee96306cf927c15cabfa1a7b6563733e0e09a517deed30ebf  guard.py
78918e40be540fd3a4c51573ac14a387b27b4b51b9ad1fcfec645b4db0bd6bfa  counts.py
d2b85dacc504e9087ed52a3c1d7e6ba2f9024d7e91d2659d580f6b490b98ef49  keycheck.py
f8a9382cdcf7114560eb36504704cf1062667ade9028320ecf9586aacbfa789e  keycheck.cpp
29092031094ab55deacf7b33024f2335f9c4c2d128e777ff0201710bf8b3e2d9  assoc.py
```
Read-only reference inputs (paths relative to reference-v8/kernels):
```
7d1ab8899c073c2065d9387801dd336721c6c9a1854acf839ff48725a0408e67  hip/selection.hpp
f4058ff1b66f2b7960c2a08efd3a7847e0bc417eeddbaf887410cada75428543  hip/pages.hpp
85caadd8a1af6d32bdc397868bba559b3c5b82c1c4ddcb82acaee5cd8e1b9d60  hip/index.hip
345477d29bb5c3efbe6d4840e652ce84704443dda711e418a645ca72efadb666  hip/formats.hpp
aeea90688448b1ba5e5c7384c640a66b749a0ae18deed24f28e2567748ef6f7c  runtime/src/runtime_internal.hpp
3096e654fba7dd8eb1a1b8935c353a6ef9a3c0dd310170e239d891cc2078b3e8  runtime/src/dist_index.hpp
49c99a732e3fc027f06b29b3f3ef09ea1f3099652b137bc9bc00fff9d03dd718  runtime/src/forward.cpp
891af0af8897c3b757b8dd909f43ba1d3b7467be61fe0ba15da0b31056213cf3  runtime/src/runtime_ops.hip
d79114df96ad668d8490edee3700014c4be031dd3e6ac7fd9d13b86b2388364a  runtime/src/schedule.cpp
eb9c89ef5e40ffde99cbb50b4823812b1f2629c07af6baf882927bf2a618c5b8  runtime/src/engine.cpp
```
