# D211 REPORT — whole-expert W2 memory issue counts from compiled instructions

## Status / verdict

**Status: COMPLETE for static / L2 CPU simulation scope.** No HIP build, target, hardware, network, or timing claim was made. Inputs and output are sha256-bound; locked core 11 run elapsed 3.63 s, maxrss 4820 KiB (`time.log`).

**Verdict:**
- **Reject dense2 as a memory-issue justification at N=1536, G=224, K=7168 without a measured occupancy/timing model.** Its lower compiled register footprint is real (67 VGPR / 2048 B LDS vs dense 108 VGPR / 4096 B LDS; both 0 spills), but it does **not** reduce weight/scale issued sectors vs dense, doubles wave load instructions (354,816 vs 177,408), and doubles 128B line transactions (354,816 vs 177,408). It also has higher VGPR/LDS than both w2 (36 VGPR / 2048 B LDS) and D5 (49 VGPR / 2048 B LDS).
- **Reject the source-savings claim that disappears in branchless load issue:** dense2 has no mask argument and compiled branchless weight loads; all densities (dead through all-live) issue the same 354,816 wave loads and 172,032 weight loads. Its two-row-per-lane source reduction does not survive compiled load issue.
- **w2 and D5(33) mask savings survive compiled branch issue:** `.s` shows per-j conditional branches around weight `global_load_u8`/`global_load_d16_u8`, gated by live mask or preserve-zero. At 1/8 scattered density w2/D5(33) issue 21,504 weight loads vs dense2's 172,032 (8x less), total 209,664 vs 354,816 (40.9% less), issued 32B bytes 6,881,280 vs 11,526,144.
- **Reject enabling D5 dense_threshold<=32 unconditionally:** at the same 50% total live bits, scattered groups trigger the branchless dense path (cnt>=min(threshold,used)) and issue 360,192 total / 172,032 weight loads; clustered full-live groups issue 274,176 total / 86,016 weight loads. D5 threshold 33 matches w2 exactly on the aligned actual slot. Tail K_live also triggers dense branch loading all 32 j for a 1-live-j tail group.
- **Testable discriminant for E:** see section 7.

## 1. Inputs, hashes, command, evidence level

Q = `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1` (parent of dispatch).
[Local workflow details omitted.]

Pinned manifests verified before use (`inputs.check.log`, all OK):
- `Q/isa224/manifest.sha256` = `8b2e4fc6bf128e896967a34113ba47ec1f423582a7e34f411f26b43c2a7f3d82`
  - `w2.s` `d7666765925d11f3d65550c2add3ad015c4860424cca70456c4d16b042c88f7c`
  - `dense2.s` `58cf55405aafcf4c817a51ccdfca3ec26bc007b70116ccf9b5dbc168ae3d225b`
  - `dense.s` `f523a08dfc3e53356419dc2a4321e2e0138b6f3038b324b31620c4afea0533ce`
  - `d5.s` `bc8e216aebb603cbe4c8f46732835fbb2d052b964005d046ad4a422a6bc03a47`
- `Q/e-match/manifest.sha256` = `8967babe0004f07530708aa2e63eb4988717cc0ff8207665e2c9ac9e3c2fdfcb` (all 20 inputs OK)
- `Q/e224/manifest.sha256` = `35009d2a8b5ccdbc1f2ae9b4fb7e918a5ec42570d0e3de00ff4ddd9473de50cb` (all 20 inputs OK)

Artifact and pinned outputs are in `work/d211/`; `outputs.sha256`:
```
fdfa63b743152491b0ba8a04146603214df8dd8131cb943c0853e5218a9d7594  w2mem.cpp
830b1ea02a79cd0baf393e0097cc599ef0dd464a66d0af16160db55ee107968e  run.sh
66f41d755ca0ef96aeceb8a2421f708176c7f600a4835ed7b3a97b69fce94429  ledger.tsv
3b0e32bbb3d4851264c3393695f39d0dc642d7423c95e64df466004ca37c609c  run.log
755429ada0abfcc2450f2c8d7f95db704c0b0096d8c9c89f84081b2ba421720c  time.log
ab31ebb925ae53ea6975c9d0c41a0d18e94dffa92e555cff0e899206bc16dbfa  inputs.check.log
2a6fd10bec6eaac74de3646c8f910a2b9b8390c16ab7c8c15181101e78e71ad1  manifest-files.sha256
```
Reproduce (locked core 11, no HIP build; run from checkout root):
```
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/11 \
  taskset -c 11 bash work/d211/run.sh
```
`run.sh` verifies all three manifests, compiles only CPU C++20 with
`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`,
runs the self-contained counter, and leaves `ledger.tsv`, `run.log`, `time.log`, hashes. It sets `ulimit -c 0 -f 16384`, `TMPDIR=$PWD`, `OMP_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`, and deletes the temporary binary via trap.

**Evidence level: L2 static/CPU simulation only.** It is not L3 target measurement, not bandwidth, not occupancy, not speed. No HIP build/run and no target access occurred.

## 2. Compiled ISA audit (static, PASS)

`run.log` audit output (all PASS):
| kernel | wave | VGPR | SGPR | LDS B | spills (V/S) | private B | denorm32 | compiled global-load sites | loop tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| w2 (`hm_w2_nm_fast8<224>`) | 32 | 36 | 40 | 2048 | 0/0 | 0 | 3 | b32=11, u16=1, u8=8 | 8 sites x 4 passes = 32 j |
| dense2 (`hm_w2_dense2<224>`) | 32 | 67 | 36 | 2048 | 0/0 | 0 | 3 | b32=10, u16=2, u8=8 | 8 sites x 4 passes = 32 j |
| dense (`hm_w2_dense<224>`) | 32 | 108 | 40 | 4096 | 0/0 | 0 | 3 | b32=11, u16=8 | 8 sites x 4 passes = 32 j |
| D5 (`hm_w2_d5_fast8<224>`) | 32 | 49 | 49 | 2048 | 0/0 | 0 | 3 | b32=11, d16_b16=2, d16_hi_u8=8, d16_u8=9 | 8 sites x 4 passes = 32 j |

Every kernel also has 1 `global_store_b32` (finish) and 1 `global_atomic_cmpswap_b32` (error path). Error-path `global_load_b32`/atomic, scalar kernel-arg `s_load_*`, LDS partial-reduction `ds_*`, and finish store are outside the per-slot **global load** ledger; all ledgers in this report count valid-path global loads only.

Compiled load-site roles verified against source/assembly:
- w2: per group-wave 1 asc b32, 1 scale u16, 1 mask b32, 32 act b32, up to 32 weight u8 (branch skipped when live=0 and preserve-zero=false); 64-row tile.
- dense2: 1 scale u16 (+1 pad sibling u16 only when odd block count and last tile), 1 asc b32, 32 act b32, 32 weight u8; all weight/act loads branchless; 64-row tile.
- dense: 1 asc b32, 1 scale b32, 32 act b32, 32 weight u16; all branchless; 128-row tile.
- D5: 1 asc b32, 1 mask b32, 32 act b32; scale pair d16_b16 (full block line 320; tail pair line 295), odd-row scale d16_u8 (line 264); weight pair d16_u8 and odd nibble d16_hi_u8, split by region and dense/sparse paths.

## 3. Ledger definitions (issued vs theoretical bytes)

Per actual W2 slot: N=1536, G=224, K_live=7168, U=1, slot=0. HMNL `ss=1536`, `cs=768`, block stride=26112, native/layout body=5,849,088 B, record=5,849,216 B (128 B header is never read by the compiled kernel). D5 full tile stride=1088 B, F=24, slot stride=5,849,088 B, no record header read.

- `wave_load_insts`: wave-level global load instructions issued. A load site with zero active lanes is skipped (compiled branch).
- `lane_req`: sum of active lanes over issued wave loads. `lane_B`: sum of active_lanes x load width.
- `seg32` / `issued32_B`: unique 32-byte sectors touched per wave instruction, summed across instructions, times 32 B. `seg128` / `issued128_B`: unique 128-byte lines per wave instruction summed, times 128 B. No inter-instruction cache reuse assumed.
- `native_body_B = N*G*17 = 5,849,088` (weight N*G*16 + scale N*G). `shared_unique_B`: act `G*32*4=28,672` + asc `G*4=896` + mask `G*4=896` for masked kernels = 30,464; dense2/dense have no mask => 29,568.
- `theory_dense_B = native_body_B + shared_unique_B` (5,879,552 masked; 5,878,656 dense).
- `theory_live_B = N*G scales + ((N+1)/2)*live_bits weights + shared_unique_B`; for N=1536 equals `344,064 + 768*live_bits + shared_unique_B`, i.e. p*5,505,024 + shared at uniform density p.
- Ratios (`ratio32_dense`, `ratio128_dense`, `ratio32_live`) are issued transaction bytes divided by theoretical unique bytes per slot; they are **not** bandwidth, time, or speed.
- Masks are indexed by group `a=slot*G+g` and are wave-uniform: all 32 lanes in a wave see the same live bits and same x. Therefore per-wave scattered/clustered lane permutations do not create partial-lane mask divergence in these kernels; the meaningful clustered-vs-scattered distinction is **across groups** for D5's popcount threshold (and synthetic lane-subset controls below).

## 4. Main ledger — actual W2 slot, aligned ABI bases

Aligned means `lay` 128 B aligned (required by `Q/e224/d169_bridge.hpp` `ptr_ok(b.lay,128)`), asc/act/mask at least 4 B aligned. Full 194-row `ledger.tsv` has every density/pattern/tail/alignment row and all class columns. Key summary rows (exact from `ledger.tsv`):

| case | VGPR/SGPR/LDS | wave_load_insts | lane_req | lane_B | seg32 | issued32_B | seg128 | issued128_B | inst_weight | seg32_weight |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| w2_dead | 36/40/2048 | 188160 | 6021120 | 23740416 | 193536 | 6193152 | 188160 | 24084480 | 0 | 0 |
| w2_1_8_scattered | 36/40/2048 | 209664 | 6709248 | 24428544 | 215040 | 6881280 | 209664 | 26836992 | 21504 | 21504 |
| w2_1_8_clustered | 36/40/2048 | 209664 | 6709248 | 24428544 | 215040 | 6881280 | 209664 | 26836992 | 21504 | 21504 |
| w2_1_4_scattered | 36/40/2048 | 231168 | 7397376 | 25116672 | 236544 | 7569408 | 231168 | 29589504 | 43008 | 43008 |
| w2_1_2_scattered | 36/40/2048 | 274176 | 8773632 | 26492928 | 279552 | 8945664 | 274176 | 35094528 | 86016 | 86016 |
| w2_all_live | 36/40/2048 | 360192 | 11526144 | 29245440 | 365568 | 11698176 | 360192 | 46104576 | 172032 | 172032 |
| dense2_dead | 67/36/2048 | 354816 | 11354112 | 28557312 | 360192 | 11526144 | 354816 | 45416448 | 172032 | 172032 |
| dense2_1_8_scattered | 67/36/2048 | 354816 | 11354112 | 28557312 | 360192 | 11526144 | 354816 | 45416448 | 172032 | 172032 |
| dense2_1_2_scattered | 67/36/2048 | 354816 | 11354112 | 28557312 | 360192 | 11526144 | 354816 | 45416448 | 172032 | 172032 |
| dense2_all_live | 67/36/2048 | 354816 | 11354112 | 28557312 | 360192 | 11526144 | 354816 | 45416448 | 172032 | 172032 |
| dense_dead | 108/40/4096 | 177408 | 5677056 | 17203200 | 271488 | 8687616 | 177408 | 22708224 | 86016 | 172032 |
| dense_1_8_scattered | 108/40/4096 | 177408 | 5677056 | 17203200 | 271488 | 8687616 | 177408 | 22708224 | 86016 | 172032 |
| dense_1_2_scattered | 108/40/4096 | 177408 | 5677056 | 17203200 | 271488 | 8687616 | 177408 | 22708224 | 86016 | 172032 |
| dense_all_live | 108/40/4096 | 177408 | 5677056 | 17203200 | 271488 | 8687616 | 177408 | 22708224 | 86016 | 172032 |
| d5_t33_dead | 49/49/2048 | 188160 | 6021120 | 23740416 | 193536 | 6193152 | 188160 | 24084480 | 0 | 0 |
| d5_t33_1_8_scattered | 49/49/2048 | 209664 | 6709248 | 24428544 | 215040 | 6881280 | 209664 | 26836992 | 21504 | 21504 |
| d5_t33_1_2_scattered | 49/49/2048 | 274176 | 8773632 | 26492928 | 279552 | 8945664 | 274176 | 35094528 | 86016 | 86016 |
| d5_t33_all_live | 49/49/2048 | 360192 | 11526144 | 29245440 | 365568 | 11698176 | 360192 | 46104576 | 172032 | 172032 |
| d5_t16_dead | 49/49/2048 | 188160 | 6021120 | 23740416 | 193536 | 6193152 | 188160 | 24084480 | 0 | 0 |
| d5_t16_1_8_scattered | 49/49/2048 | 209664 | 6709248 | 24428544 | 215040 | 6881280 | 209664 | 26836992 | 21504 | 21504 |
| d5_t16_1_4_scattered | 49/49/2048 | 231168 | 7397376 | 25116672 | 236544 | 7569408 | 231168 | 29589504 | 43008 | 43008 |
| d5_t16_1_2_scattered | 49/49/2048 | 360192 | 11526144 | 29245440 | 365568 | 11698176 | 360192 | 46104576 | 172032 | 172032 |
| d5_t16_1_2_clustered | 49/49/2048 | 274176 | 8773632 | 26492928 | 279552 | 8945664 | 274176 | 35094528 | 86016 | 86016 |
| d5_t16_all_live | 49/49/2048 | 360192 | 11526144 | 29245440 | 365568 | 11698176 | 360192 | 46104576 | 172032 | 172032 |

Issued vs theoretical bytes (selected; theoretical definitions in section 3):
| case | theory_dense_B | theory_live_B | ratio32_dense | ratio128_dense | ratio32_live |
|---|---:|---:|---:|---:|---:|
| w2_dead | 5879552 | 374528 | 1.0533 | 4.0963 | 16.5359 |
| w2_1_8_scattered | 5879552 | 1062656 | 1.1704 | 4.5645 | 6.4755 |
| w2_1_4_scattered | 5879552 | 1750784 | 1.2874 | 5.0326 | 4.3234 |
| w2_1_2_scattered | 5879552 | 3127040 | 1.5215 | 5.9689 | 2.8607 |
| w2_all_live | 5879552 | 5879552 | 1.9896 | 7.8415 | 1.9896 |
| dense2_all_live | 5878656 | 5878656 | 1.9607 | 7.7257 | 1.9607 |
| dense2_dead | 5878656 | 373632 | 1.9607 | 7.7257 | 30.8489 |
| dense_all_live | 5878656 | 5878656 | 1.4778 | 3.8628 | 1.4778 |
| dense_dead | 5878656 | 373632 | 1.4778 | 3.8628 | 23.2518 |
| d5_t16_1_2_scattered | 5879552 | 3127040 | 1.9896 | 7.8415 | 3.7410 |
| d5_t16_1_2_clustered | 5879552 | 3127040 | 1.5215 | 5.9689 | 2.8607 |

All class counts reconcile: e.g. w2_all_live: weight 172032 instr/seg32/seg128, scale 5376/10752/5376, asc 5376/5376/5376, mask 5376/5376/5376, act 172032/172032/172032; sum inst/seg32/seg128 = 360192/365568/360192.

## 5. Key comparisons and edge controls

### 5.1 dense2 lower footprint does not change load-issue conclusion

- Footprint (compiled `.s` metadata): dense2 67 VGPR / 36 SGPR / 2048 B LDS / 0 spills vs dense 108 VGPR / 40 SGPR / 4096 B LDS / 0 spills vs w2 36/40/2048/0 vs D5 49/49/2048/0.
- dense2 vs dense: wave load issues 354,816 vs 177,408 = **2.00x**; lane_req 11,354,112 vs 5,677,056 = **2.00x**; issued 32B bytes 11,526,144 vs 8,687,616 = **1.327x**; issued 128B bytes 45,416,448 vs 22,708,224 = **2.00x**. Weight and scale **sector bytes are identical** (172,032 sectors-weight and 10,752 sectors-scale each), while weight/scale 128B line transactions are 2x (172,032 vs 86,016 and 5,376 vs 2,688). Asc/act issue and segments are also 2x by tile count.
- dense2 is invariant across every mask density (354,816 instr / 360,192 sectors / 354,816 lines at dead, 1/8, 1/4, 1/2, all-live), confirming branchless load issue.
- Neither dense2's 67 VGPR nor dense's 108 VGPR can be converted to occupancy or speed under the no-occupancy/no-bandwidth rule. On memory issue, dense2 is strictly worse than dense (except equal weight/scale sectors) and worse than w2/D5 at every density below all-live. The lower footprint relative to dense is not enough to justify dense2, and dense2 is not the lowest-footprint kernel (w2 36 VGPR, D5 49 VGPR).

### 5.2 w2 vs dense2 vs D5(33): compiled mask savings survive

- At all-live, dense2 saves only one mask b32 load per group vs w2: 354,816 vs 360,192 instructions (1.49%), 360,192 vs 365,568 sectors, 354,816 vs 360,192 lines; both issue 172,032 weight loads and the same weight/scale bytes.
- At 1/8 scattered: w2/D5(33) issue 209,664 loads vs dense2 354,816 (1.692x less), 21,504 weight loads vs 172,032 (**8x less**), 215,040 vs 360,192 sectors, 209,664 vs 354,816 lines. Class breakdown: weight 21,504, scale 5,376 (10,752 sectors), asc 5,376, mask 5,376, act 172,032. The fixed act/scale/asc/mask stream (188,160 instr) dominates at low density; weight savings are real but bounded by the broadcast act load stream.
- At 1/4 scattered: w2/D5 231,168 vs dense2 354,816; at 1/2: 274,176 vs 354,816; at all-dead: 188,160 vs 354,816. At 1/2, dense2 still issues 2x weight loads (172,032 vs 86,016).
- D5(33) equals w2 on every aligned full-block actual-slot row (self-test asserts all-live and all-dead exact equality; full ledger confirms all densities): same instruction, lane, sector, and line totals. Layout differs (D5 packs 1088 B tiles; HMNL pads scales/columns to 128 B) but for N=1536/G=224 aligned, both resolve to identical 32B/128B segment counts.

### 5.3 Preserve-zero edge: valid tiny activations erase sparse weight savings

Valid input with only j=0 live in every group and tiny activation 2^-103 at that live j, zeros on dead j, forces preserve-zero across the rest of each group. Observed (`edge` rows):
- w2_tiny_live1: 360,192 instructions, 172,032 weight loads, 365,568/360,192 sectors/lines — identical to all-live, despite live fraction 1/32 and theory_live_B=546,560.
- d5_t33_tiny_live1: same 360,192/172,032; d5_t16_tiny_live1 same (cnt=1<16 sparse path, preserve-zero forces all j).
- dense2/dense unchanged (branchless), 354,816/177,408.
This is required for exact signed-zero/subnormal behavior; sparse savings must not be presumed for tiny activations.

### 5.4 D5 dense_threshold sweep: clustered vs scattered masks

Threshold sweep (`threshold` section; full 36 rows) at fixed total live bits:
| threshold | density k/group | pattern | wave_load_insts | inst_weight | seg32_weight | issued32_B | ratio32_live |
|---:|---:|---|---:|---:|---:|---:|---:|
| 4 | 4/32 (1/8) | scattered | 360192 | 172032 | 172032 | 11698176 | 11.0084 (live_bits 896) |
| 4 | 4/32 (1/8) | clustered | 209664 | 21504 | 21504 | 6881280 | 6.4755 |
| 8 | 8/32 (1/4) | scattered | 360192 | 172032 | 172032 | 11698176 | 6.6817 |
| 8 | 8/32 (1/4) | clustered | 231168 | 43008 | 43008 | 7569408 | 4.3234 |
| 16 | 16/32 (1/2) | scattered | 360192 | 172032 | 172032 | 11698176 | 3.7410 (live_bits 3584) |
| 16 | 16/32 (1/2) | clustered | 274176 | 86016 | 86016 | 8945664 | 2.8607 |
| 17 | 16/32 (1/2) | scattered/clustered | 274176 | 86016 | 86016 | 8945664 | 2.8607 |
| 32/33 | 16/32 (1/2) | scattered/clustered | 274176 | 86016 | 86016 | 8945664 | 2.8607 |

Mechanism: D5 computes `dense = threshold<=32 && cnt>0 && cnt >= min(threshold, used)` from the group mask popcount. When true, the compiled dense path loads all 32 j weights regardless of dead bits. Scattered groups with `k>=threshold` pay full 32 weight loads; clustered groups with whole-live/whole-dead groups only load live groups' 32 columns (equal to live bits) or 0. At threshold 33 (disabled), both patterns match w2 exactly. Reject adaptive threshold<=32 without proving mask popcount distribution bounds.

### 5.5 K tail edge (used=1 and used=4 in last group, 1/8 scattered otherwise)

`edge_tailK` rows:
- w2_K7137: 209,592 instr / 21,432 weight loads; d5_t33 same.
- d5_t16_K7137: **210,336 instr / 22,176 weight loads** — extra 744 weight loads (31 x 24 blocks) because last group used=1, cnt=1, need=min(16,1)=1 causes dense=true and loads all 32 j including 31 padding j.
- K7140 (used=4): w2/d5_t33 209,664 instr/21,504 weight; d5_t16 210,336/22,176 (+672 instr = 28 x 24).
This is a concrete tail regression of dense path; dense2/dense unchanged at 354,816/177,408.

### 5.6 N tails and wave tail

- N=1535 (odd, te=62 tail): HMNL w2/dense2/dense counts are **identical to N=1536** (360192/354816/177408 all-live; 209664/354816/177408 scattered) because HMNL stage rounds/loads padded rows to 128-row/256-column blocks. D5(33) all-live rises to 367,584 instr (+2.05%), 379,876 sectors (+3.91%), 369,369 lines (+2.55%) because tail block splits region0 pair and region1 odd instructions and tail layout straddles lines; scattered 210,784 instr/217,196 sectors/211,098 lines.
- N=1537 (odd-only tail, F=24 blocks25): w2 all-live 375,200 instr/380,800 sectors/375,200 lines (+4.17% vs actual); dense2 369,824/375,648/369,824 (+4.23%); dense 192,192/294,112/192,192 (+8.33%); D5(33) 375,200 instr but lane_req 11,777,248 vs w2 12,006,400 and sectors 380,576 vs 380,800 (-224 sectors, because one odd-tail lane loads one scale byte/weight byte per instruction instead of 32 lanes).
- N=1538 (even pair tail, blocks25): HMNL same counts as N=1537; D5 375,200 instr/380,576 sectors/375,200 lines all-live, with lane_B 30,227,904 and lane_req 11,777,248 (one active pair lane in tail block for scale/weight).
- G=75 wave tail (waves own 10,10,10,9,9,9,9,9 groups): no extra load-issue overhead; totals scale with G. G75 all-live: w2/D5 120,600 instr, dense2 118,800, dense 59,400; G75 1/8 scattered: w2/D5 70,200, dense2 118,800, dense 59,400. All 8 waves participate; imbalance is a scheduling/occupancy issue, not counted here.

### 5.7 Unaligned inputs

Aligned baseline lay offset 0: w2/D5 seg32=365,568, issued32_B=11,698,176, seg128=360,192, issued128_B=46,104,576; dense2 360,192 / 11,526,144 / 354,816 / 45,416,448; dense 271,488 / 8,687,616 / 177,408 / 22,708,224.
- Non-32B-aligned lay offset (observed identical for mod32 in {1,4,15,16,31,127}): w2/D5 seg32=542,976 (**1.485x** aligned), issued32_B=17,375,232, seg128=405,888 (1.127x); dense2 seg32=537,600 (**1.493x**), issued32_B=17,203,200, seg128=400,512 (1.129x); dense seg32=360,192 (**1.327x**), issued32_B=11,526,144, seg128=223,104 (1.258x). Cause: contiguous 32/64-byte ranges straddle 32B sector boundaries; some straddle 128B lines.
- lay offset 32 (mod32=0): seg32 returns to aligned values for all kernels, but scale 64B ranges straddle 128B lines for w2/D5 (seg128 362,880 vs 360,192) and dense2 (357,504 vs354,816); dense seg128 remains 223,104 (weight u16/scale b32 layouts align differently).
- lay offset 64: w2/D5 seg32/seg128 return exactly to aligned baselines (360,192/360,192 all-live), showing layout phase matters modulo 128.
- Misaligned shared pointers (lay aligned; asc_off=3, act_off=1, mask_off=2): w2/D5 seg32=388,416 (+6.25% vs aligned365,568), seg128=365,904 (+1.59%); dense2 seg32=382,368 (+6.16%), seg128=360,360 (+1.56%); dense seg32=282,576 (+4.08%), seg128=180,180 (+1.56%). ABI requires asc/act/mask 4B alignment (`d169_bridge.hpp`), so this is a stress/sensitivity case; lay 128B alignment is ABI-required and should not be relaxed.

### 5.8 Negative and counter controls (expected vs observed, all PASS)

From `run.log`:
| control | expected | observed | status |
|---|---|---|---|
| contiguous_u8 (32 lanes, 1B) | inst1, lanes32, laneB32, seg32=1, seg128=1 | same | PASS |
| contiguous_u32 | inst1, lanes32, laneB128, seg32=4, seg128=1 | same | PASS |
| broadcast_u32 (32 lanes same 4B) | inst1, lanes32, laneB128, seg32=1, seg128=1 | same | PASS |
| unaligned broadcast 4B at offset30 | seg32=2, seg128=1, laneB128 | same | PASS |
| bijective lane permutation (bit-reverse) on contiguous 32B | seg32=1/1, seg128=1/1, laneB=32/32 | same | PASS |
| negative uncoalesced permutation: lane l -> stride-16B element p(l)=(7l mod 32), same 32 active lanes/4B width | coalesced seg32=4, seg128=1 vs uncoalesced seg32=16, seg128=4; laneB128/128 | (4,1)/(16,4), laneB128/128 | PASS |
| sparse lane scatter on 64B scale window (u16, 4 active lanes): lanes0..3 vs lanes0,8,16,24 | cluster seg32=1,seg128=1 vs scatter seg32=2,seg128=1; laneB8/8 | (1,1)/(2,1), laneB8/8 | PASS |
| aligned actual selftest | dense2 354816, dense 177408, w2_dead188160, w2_live360192, dense2_seg32 360192, dense_seg32 271488, d5_16_half_sc360192, d5_33_half_sc274176, d5_16_half_cl274176 | same | PASS |

Note: a pure bijective permutation of lanes over a fixed contiguous 32-byte address set leaves the address set (and hence sector/line counts) invariant; the uncoalesced control therefore changes lane-to-element spacing (stride 16 B in a 512 B span) to prove the segment counter detects uncoalescing while lane_req/lane_B stay fixed. Sparse lane scatter shows why partial-lane subsets can change sectors for 64B scale windows; in the actual kernels masks are wave-uniform, so this divergence does not occur except through D5 tail/region lane subsets, which are modeled explicitly.

## 6. Gaps / uncertainty / scope

- No target, no HIP build, no hardware performance counter; all numbers are deterministic static/ISA-grounded L2 simulation. Cache reuse across instructions, L1/L2 policies, wave occupancy, instruction issue latency, HBM/LPDDR bandwidth, and timing are deliberately excluded.
- Only valid-path global loads are counted; error-path global atomic/load, scalar kernel-argument loads, LDS partial-reduction accesses, and output stores are audited statically but excluded from the per-slot ledger. If E requires an all-memory-op ledger including LDS/global stores, that is a small extension; current unit matches the assignment's "loads per actual W2 slot."
- Sector/line model uses requested 32B sectors and 128B lines per wave instruction; actual gfx1151 coalescer/cache behavior and cross-instruction line reuse are unverified without target access.
- Mask clustering across groups is modeled as whole live/dead groups vs every-group-k live; within-group contiguous vs strided bits produce identical counts for these kernels (verified in ledger: `scattered` and `scattered_strided` rows equal for w2/D5).
- For odd N edge rows, `theory_live_B` uses layout column bytes `ceil(N/2)*live_bits`; native odd-row padding means the theoretical byte figure is nominal, and the main actual-slot N=1536 even case is exact.
- Unaligned pointer stress violates the documented 128B lay ABI check in `d169_bridge.hpp`; it is included as requested sensitivity, not a recommended caller configuration.

## 7. Integration and named next test for Coordinator E

**Named consumer: Coordinator E (integration owner).** Use `work/d211/ledger.tsv` as the single issued-vs-theoretical ledger. Disposition:
1. Do not select dense2 for memory-issue minimization at N=1536/G=224; its lower 67 VGPR / 2048 B LDS is not a load/segment win, and w2/D5 have lower VGPR (36/49) as well.
2. Keep w2 or D5(33) for masked sparse work on full blocks; they match in aligned issue/segment counts and skip dead weight load instructions as compiled.
3. Treat D5 dense_threshold<=32 as distribution- and tail-dependent: require bounded group popcount evidence (scattered partial groups trigger full-j branchless loads; K tail used<32 can trigger dense=true); default threshold 33 unless E proves the actual mask popcount distribution is clustered.
4. Preserve FP exactness edge: valid tiny live activations wipe sparse weight savings through preserve-zero; do not claim density-scaled weight reads for tiny-input workloads.
5. Enforce lay 128B alignment; unaligned layout offsets cause 1.33x-1.49x 32B sector inflation in the model.

**Named next test (testable discriminants to E):** on any future authorized target run with exact N=1536, G=224, K=7168, lay 128B aligned, U=1, zero dead x unless tiny-edge test:
1. At 1/8 scattered mask: w2/D5(33) must show 209,664 wave load issues / 21,504 weight loads / 6,881,280 issued32B bytes / 26,836,992 issued128B bytes; dense2 must show 354,816 / 172,032 / 11,526,144 / 45,416,448. If target instrumentation shows w2/D5 still issuing 172,032 weight loads (no skip), the branch-skip model is falsified and dense2 source-savings rejection logic must be revisited; if it matches, dense2 is rejected on issue.
2. dense2 vs dense: predicted wave issue ratio 2.00x (354,816 vs 177,408), weight/scale 32B sector equality (172,032 / 10,752 each), weight/scale 128B line ratio 2.00x (172,032 vs 86,016; 5,376 vs 2,688). Any target measurement showing dense2 lower weight/scale sector bytes refutes this ledger.
3. D5 threshold16 at 1/2 density: scattered must give 360,192 instr / 172,032 weight loads vs clustered 274,176 / 86,016; threshold33 must give 274,176 / 86,016 for both. Same total live bits makes this a clean distribution discriminant.
4. K tail test (G=224, K_live=7137, last group one live j): D5 threshold16 must show 210,336 instr /22,176 weight loads vs threshold33/w2 209,592 /21,432 (extra 744 last-group weight issues across 24 blocks).
5. If target permits a single unaligned-lay probe, lay offset16 predicts w2/D5 seg32 542,976 vs aligned 365,568; dense2 537,600 vs 360,192; dense 360,192 vs 271,488. If target reports aligned values regardless, verify pointer/address phase assumption first.
