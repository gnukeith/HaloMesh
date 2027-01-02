# d137 independent review — pinned q06 (grouped panel staging share)

**Verdict: code/path PASS at host-proof level; shipped counter evidence must be replaced; no deployment approval.**

Exact pin verified:
- `pinned/q06/manifest.sha256` = `31a811ec681eb6bbdc9b2389b5b9a40702dfd022f8787f349a2314fa839bd9e7` (253/253 OK: 126 base + 126 candidate).
- `candidate.patch` = `ad5f882b32faa12b2cd8fe172c092c26072f03b1b5d887294720a82520d2afc7`; apply to `base` == `candidate` byte-for-byte.
- `pinned/q06/base` == `pinned/q05/base` (stock); `pinned/q06/candidate` == `pinned/q05/candidate` + `compare-v1/q06/q06.patch`; q06-only delta touches only `hip/linear.hip` (grouped_tile; +src[Chain], shared non-phased stage/fetch, jobs hoist). `compare-v1/q06` manifest 3/3 OK.

## Reproduction (core 0, exclusive limits/0, ulimit -f 16384, TMPDIR=scratch)
```
cd work/d137 && ./run.sh
# logs: out/pin_verify.log, out/indep_counter.log, out/summary.txt,
#       out/order_proof.log, out/author_counter.log, out/author_probe.log,
#       out/sched_test.log, out/tile_syntax.log
```
`run.sh` runs: pin verify; independent counter (31 shape keys incl full/tail rows, 6 mutants); summary assertions + bytes; arithmetic-order proof; shipped counter + probe; `sched_test` (real candidate `grouped.hpp` via g++); clang++ syntax proof of exact extracted grouped section (all reachable instantiations).

## Independent results (per tile; CTA L2, norm=2; bytes logical LDS/fetch payload)
| case (k5120/h4096 unless tailK) | variant | stagePl | panel LDS B | act LDS B | fetch B | barrier | wmmaOps | jobs | unpack(u2) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| routed F R32 padded split (nonphased) | stock | 80 | 350720 | 348160 | 327680 | 80 | 640 | 9 | – |
| | q05 | 80 | 350720 | 348160 | 163840 | 81 | 640 | 48 | – |
| | q06 | **40** | **175360** | 348160 | 163840 | 81 | 640 | **9** | – |
| routed S R32 padded wide2 | stock/q05/q06 | 40/40/**20** | 349440/349440/**174720** | 348160 | 327680/163840/163840 | 79/79.5/79.5 | 2560 | 8 | – |
| routed F R64 padded phased | stock/q05/q06 | 80/80/80 | 350720 | 696320 | 327680/163840/163840 | 159/159.5/159.5 | 1280 | 17/**56**/17 | – |
| routed F R32 padded split, u2 | stock/q05/q06 | 80/80/40 | | | | | | 9/48/9 | 80/80/**40** |
| shared F R64 padded full | stock/q05/q06 | 160/160/**80** | 701440/701440/**350720** | 696320 | 655360/327680/327680 | 159/159.5/159.5 | 1280 | 8 | – |
| shared S R64 padded | stock/q05/q06 | 80/80/**40** | 350720→**175360** | 696320 | 327680/163840/163840 | 159/159.5/159.5 | 640 | 0 | – |
| routed F R16 compact128 narrow | stock/q05/q06 | 4/4/4 | equal | equal | equal | 4 | 20 | 9/10/9 | – |
| routed F R64 compact64 (guard) | stock/q05/q06 | 6/6/6 | equal | equal | equal | 5 | 40 | 17/19/17 | – |
| routed F R16 padded tailK (k160 h96, tail rows) | stock/q05/q06 | 4/4/2 | | | | 4 | 20 | 9/10/9 | – |
| routed F R64 phased tailK | stock/q05/q06 | 4/4/4 | | | | 7/7.5/7.5 | 40 | 17/18/17 | – |
| shared F padded tail rows [64,1] | q06 | 3 | 13152 | 26112 | 12288 | 5.5 | 40 | 4.5* | – |

`*` tail rows skip jobs for `r>=tile.rows`; equal to stock's same tail classification (host assertion skips only those 4 tail averages; full-row jobs all equal).
- Nonphased chain2: panel stage/decode/unpack halved vs q05; fetch already halved by q05; activation rematerialization (stage_act/load) unchanged; barrier unchanged vs q05 (+1/tile vs stock inherited q05); wmma/rintf/scale/fma order unchanged.
- Phased Rows64 First matches q05 stage/fetch/barrier; q06 only restores job lookup 56→17 (stock 17). Compact/len1: core counts identical stock, jobs restored.
- `order_proof.py`: per-C ordered wmma trace (`buf,is_cols,q,b,z`) identical stock/q05/q06 on 8 shapes incl tail/compact/guard/shared len1; 0 failures.
- Sync: clean variants hazards=0 across 62 variant-runs; mutants all caught: remove `if(z) sync` → 2279 LDS_WAR events (25/31 keys); remove `if(C) sync` → 650 WAR A (16/31); remove publish sync → 37660 RAW (25/31); stage every C → stage 80/40 double + REG_WRONG_STEP (16/31); fetch before stage → 2646 REG_OVERWRITE_UNUSED (25/31); jobs in loop → jobs_k 0→4 (14/31).
- `sched_test`: 3134 routed shapes (m to 65535, experts 6..512, empty/skew/random) + shared chain1/2: partition exactly once, no expert-cross, heads/tails, tile_limit≤capacity; scratch end exact (production 2048,5120,768,384 = 149,295,108 B; +3,072 B vs 12B stride); negative controls caught (misaligned head, Chain1 stamp under Chain2, no-id chain_length crossing, shared tail underflow, old 12B scratch overflow). 0 failures.
- Syntax: extracted candidate grouped_tile/project/schedule/launch (launches stripped) clang++ -std=c++20 -fsyntax-only clean (0 log lines); covers Rows 16/32/64 × padded/compact128/compact64 × First/Second × Shared/u2.

## Findings (locations)
1. **Shipped evidence counter is not valid evidence** (`compare-v1/q06/q06_counter.py`, hash `72c1cb…` matches author manifest):
   - `block()` (`:486-488`) takes unbraced `for` body to first `;`; nested `for q ... for j` (columns==1 / wide1 / shared Second) crashes `unbalanced ()` on 3/7 configs (`out/author_counter.log`; probe `out/author_probe.log`). `main()` crashes before printing PASS.
   - Hazard model (`:558-563`) treats intra-panel write-write as WAW: stock/q05/q06 all report 280–640 hazards; own `check(not s["hazards"])` (`:717-719`) can never pass.
   - `collect_lambdas` keyed by name (`:278-285`) overwrites phased `accumulate<Q>` with non-phased `accumulate`: q06 phased wmma/tile reported 640 vs true 320 (q05 320).
   - Missing reachable shapes/tails/rows/u2 unpack/bytes; no next_w register lifetime check.
   - `indep_counter.py` + `probe_author.py` are the replacement; assertions `summarize.py` 0 failures.
2. **Code review:** no correctness defect found in q06 path.
   - `linear.hip:1459,1490-1492,1912` head stamping & head-only claim exact (Chain=2 padded, Chain=1 compact; schedule always stamps 2 harmless for compact).
   - `linear.hip:1606-1607,1802-1803,1905-1914`: length=min(2, remaining) routed-guarded/head<count, shared blockIdx guard; `if(!length) return` unreachable from launches (uniform safe).
   - `linear.hip:1662-1674,1716-1724`: `src[C]` u32 bound: First routed `jobs/6 < m`, First shared `<m`, Second shared `< m+Rows-1+6m = 7m+Rows-1`; m≤65535 enforced `:1447-1453`. `row≥rows` keeps begin+row (<6m+64) and load is predicated `valid`.
   - `linear.hip:1728-1800`: nonphased C0 `if(z) sync` before stage_plane/act; publish sync; C1 `if(C) sync` before act overwrite; panel held; fetch after stage_panel before C1; phased retains per-entry stage + mid barrier. Barriers/order match model; `accumulate` returns only lambda.
   - Epilogue `:1808-1894`: `chain[C]` rows mask jobs/stores; narrow peaks reuse keeps `if(C) sync`.
   - Layout `:1637-1656,1689-1705`: depth=WeightPanel<Shared,loaders>::depth, W=Tile<bn>/CompactTile<bn,loaders> matches bk64 loaders=2 guard (active 128 threads), planes=projections except phased planes=1.
3. **Minor/dead:** `wide_n && columns==4` (`:1791`) compile-dead (wide_n⇒Rows≤32⇒columns≤2); Shared compact_bk64 never launched (launcher picks compact_bk128 for Shared); schedule head stamp costs one shift/add per tile for compact (tiny, q05 unchanged); `src[2]` adds ~2 live VGPRs vs q05 over K loop (phased holds 64 accum VGPRs; scratch risk unmeasured).
4. **Tests gap:** `tests/test_v16.cpp:185-245` checks tile partition without `.head`/chain; `tests/bench_v16.hpp:4-115` has device tails/variants exact_bits padded/compact but same-revision, no q05-vs-q06 pinned A/B. Add `sched_test` host invariants + pinned exact_bits.

## Unverified / blockers before deploy
- No HIP compile/ISA: actual VGPR count/spills/occupancy for phased 64-accum + chain/src registers; run cross-compile resource report.
- Device bitwise parity q05 vs q06 and irregular tail outputs (existing bench exact_bits compares modes in one build, not pinned q05). Needs `correct:true` A/B.
- Hardware timing/TTFT/decode on 3-rank K3: phased Rows64 routed first must be reported separately (zero stage win); predicted work cut panel ~50% (~20% staged bytes chain2); no speed claim here.

**Disposition:** q06 logic/rematerialization assessment: sound, exact-order, zero hazards, tail/shared/routed bounds proven; accept patch conditional on (a) replacing counter with `indep_counter.py`/equivalent, (b) HIP resource + device exact_bits gate. No deployment approval.
