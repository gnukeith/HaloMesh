# D208 REPORT — deterministic shared-expert panel scheduler across W2 panel/window boundaries

Level **L3 host** (strict replay of pinned `d189/w2_panel_224.hip` + independent row +
D187 inverse oracle + sector/staging/list price). RC 0, `checks=3845 fails=0`,
**2,160 route entries / 3,317,760 output floats bit-equal** union vs independent;
**344,064 inverse floats bit-equal** token/k order; 28 scenarios; `net` favorable in 19,
neutral (all-C1) in 9, negative in 0. **Accept / deliver scheduler.**

Artifacts in `work/d208`: `d208_sched.hpp` (scheduler+audit+price), `test_d208.cpp`
(replay/matrix/negatives), `run.sh`, `results.txt`, `manifest.sha256`, `inputs_used.sha256`.

## 1. Deliverable API to E (header-only, deterministic)

```cpp
d208::SchedPlan sp; d208::build_schedule(plan /*d187::Plan*/, d208::kWindowLocal, sp);
// kPlanMerged: buffer whole-plan slots and merge one expert across windows;
// kForceRows: independent S=1 row list (rival/price arm).
u32 err = d208::verify_schedule(plan, sp, mode);   // 0 = exact cover/route/deterministic
d208::Price pr = d208::price_schedule(plan, sp, slot_masks); // sectors/staging/lists/LDS
```
`PanelJob`: `{window, rank, expert, local_rec, stage_off, S in 1/2/4, gslot[4], rec[4]}`.
Order: window asc -> rank asc -> expert asc -> panel seq (window-local); merged rank/expert/gslot.
Split one run C: `C>=4 -> 4`, rem `>=2 -> 2`, odd tail -> `1`:
`1:[1] 2:[2] 3:[2,1] 4:[4] 5:[4,1] 6:[4,2] 7:[4,2,1] 8:[4,4]`; C=16 merged `[4,4,4,4]`.
S=1 residue = direct A139 row (0 staging); S=2/4 = D189 panel (one record, union load gate).
`verify_schedule` rejects: missing/duplicate gslot, wrong expert/rank/local_rec/rec/window,
non-monotone tuple, duplicate/mixed expert, wrong `stage_off`, non-identical rebuild.

## 2. Inputs / pinned hashes
`d187_router.hpp 9c402910...78005`, `d189/w2_panel_224.hip 2ce7b280...f432bb`
(`d189-hip.sha256` OK), `d189/test_d189.cpp c7161e68...451dc`,
`e224/d168_mapper.hpp 0d752be7...490ec`, `e224/d169_bridge.hpp 8755a4e7...2a1`,
`public/params.json 3221b7d5...b7fc65`. `run.sh` checks all + `d187/manifest.sha256`.
Record pool: 16 distinct synthetic full HMNL bodies (5,849,216 B each, 93.6 MB, scales
116..134, random nibbles, r0..r2 bucket via D187 `expert&15`). Activations: synthetic
finite E4M3 (254-code table; 3,749,100 live bits, 3,515,405 nonzero, 233,695 live signed
zero, dead ±0; `min nonzero 2^-9 > 25<<23 preserve floor` so no preserve injection).
Masks: independent per-slot `r32()&r32()` (~25% bits) + every 37th group empty.
Asc: positive powers of two 2^-3..2^1. Weights/routes: real D187 router `plan_and_route`
(seeds 1371,37) or crafted logits; inverse oracle strict `fadd(fmul)` k asc.

## 3. Status vs expected (all 28 scenarios PASS)

- Random seeds 1371/37 x S=1/2/4/8/16 top10 w4 (+ S8/S16 w8): exact bits, inverse exact,
  audit 0, merged replay exact on `rnd_s1371_S16_w4` and `mixed_S16_w8`.
- Adversarial: all-shared S1..16 (w8 for >=8, C=8 -> 4+4 per window; S16 2 windows),
  all-disjoint S1..16, boundary 170/171/341/342/511 at S4/S16, mixed S16 w4/w8 with 4
  empty/pad tokens + runs C=12,7,5,3,1,2,6 (w8: S4=4,S2=7,S1=90; w4: 4 windows, S2=12,
  S1=96). S=1/all-C1 cases emit all S1 rows: union==independent (net 0, no pretending).
- Rank buckets (`boundary_S16`): r0 4 runs/32 ent/8 S4; r1 8/64/16 S4; r2 8/64/16 S4;
  `mixed_S16_w8`: r0 13e/5j [2,2,1], r1 99e/92j [1,4,87], r2 8e/4j [1,1,2].
  Boundaries verified: 170->(r0,170), 171->(r1,0), 341->(r1,170), 342->(r2,0), 511->(r2,169).
- Inverse: every scenario `slot==strict oracle`; cancellation witness
  `slot=3f4a3d71 ` vs `expert=00000000 rank=00000000`; FMA witness
  `slot=cb401ef4 vs fma=cb401ef3`. Padding tokens produce exact `+0`; empty/all-pad plan
  0 jobs, inverse zeros.

## 4. Assembled price (window-local vs force-row; KiB=1024B; full in results.txt)

| scenario | S | win | jobs 4/2/1 (mrg) | indepSec | unionSec | savedKB | netKB | stageKB | listU/listI B | fav |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|:--:|
| rnd1371 S2 w4 | 2 | 4 | 0/2/16 (18) | 1,041,504 | 999,960 | 1,298 | 1,060 | 238 | 1,744/1,920 | Y |
| rnd1371 S4 w4 | 4 | 4 | 0/6/28 (34) | 2,093,448 | 1,968,984 | 3,889 | 3,176 | 714 | 3,312/3,840 | Y |
| rnd1371 S8 w8 | 8 | 8 | 0/11/58 (69) | 4,191,840 | 3,958,944 | 7,278 | 5,969 | 1,309 | 6,712/7,680 | Y |
| rnd1371 S16 w8 | 16 | 8 | 0/21/118 (129) | 8,373,456 | 7,929,024 | 13,888 | 11,391 | 2,499 | 13,512/15,360 | Y |
| rnd37 S16 w8 | 16 | 8 | 0/17/126 (128) | 8,377,752 | 8,017,152 | 11,268 | 9,247 | 2,023 | 13,864/15,360 | Y |
| shared S16 | 16 | 8 | 40/0/0 (40) | 8,395,944 | 4,991,184 | 106,398 | 96,889 | 9,520 | 4,800/15,360 | Y |
| disjoint S16 | 16 | 8 | 0/0/160 (160) | 8,376,888 | 8,376,888 | 0 | 0 | 0 | 15,360/15,360 | N |
| boundary S16 | 16 | 8 | 40/0/0 (40) | 8,388,384 | 4,986,480 | 106,309 | 96,799 | 9,520 | 4,800/15,360 | Y |
| mixed S16 w4 | 16 | 4 | 0/12/96 (98) | 6,297,696 | 6,045,984 | 7,866 | 6,439 | 1,428 | 10,464/11,520 | Y |
| mixed S16 w8 | 16 | 8 | 4/7/90 (98) | 6,297,696 | 5,811,912 | 15,180 | 13,397 | 1,785 | 9,848/11,520 | Y |

`savedKB` = 32B-sector bytes saved before assembly; `netKB = saved - (2x mask/asc/act staging
copy + delta list+launch)`. 19 favorable; 9 neutral = exactly all S1/C1 rows
(`rnd*_S1`, `rnd37_S2_w4` no overlap, `disjoint_*`) where scheduler emits rows; **no negative
net regime**. Caching-bound floor `seq unique` shown in table (same for both arms invariant).

**Assembly detail (`mixed_S16_w8`)**: 101 jobs (4 S4/7 S2/90 S1) for 120 entries.
Stage in 30,464 B/token (`mask 896 + asc 896 + act 28,672`), copy traffic 2x; y 6,144 B/token;
total stage copy 1,827,840 B (30 staged tokens); peak single S4 buffer 146,432 B + LDS 8,192 B.
List: `24 B hdr + 8 B/entry + 64 B launch` -> union desc 3,384 B + launch 6,464 B, sched ops 952
vs rows 3,840+7,680 B, ops 1,028; per-entry list 82.07 B vs 96.00 B. LDS traffic equal
11,796,480 B; extra union OR = 104.5M lane-ops (S4 3 ORs, S2 1 OR per j/token).
Sectors: indep 6,297,696 -> union 5,811,912 (`scale 1,290,240->1,085,952`,
`nib 5,007,456->4,725,960`); seq unique 5,271,744. Raw lines 643.18 MiB vs unique 177.37 MiB
(nib 24 tiles/col raw vs 6 lines/col = 4x request line overfetch), indep raw 690.01 / uniq 192.19.
One S4 panel: saved scale 3*10,752 sec = 1,032,192 B vs staging copy 4*2*30,464 = 243,712 B
(4.2x before nibble dedup and list savings).

**Merged across windows** (only when E buffers whole-plan slots): jobs 148->129 / 152->128
(rnd S16 w4), 101->98 mixed, saved/net rnd1371 S16w4 7,975/6,548 -> 21,078/17,510 KiB;
mixed 15,180/13,397 -> 18,494/16,592 KiB. Cost: map init/sort ops 952->2,470; list bytes lower.
Default `kWindowLocal` matches D187 per-ring window slots; merged is optional.

## 5. Negative / edge controls (all caught)
Wrong record on job0: 6,144 mismatching floats (`first gslot=0 n=0 c796e0d3 vs 471c9e02`);
swapped S4 route entries: 3,072 mismatches + audit `kSchedMap|kSchedCover`; dropped job ->
`kSchedCover`; corrupt `stage_off` -> `kSchedOrder`; split-shape sweep C=1..8 + merged C16;
all-empty plan 0 jobs/+0; E4M3 ±0/subnormal/448/NaN codes; padding sentinel never read.

## 6. Gaps / uncertainty / conditional step formula
- No hardware timing: sectors/copy/list bytes are exact; f (W2 routed phase), speedup s,
  staging bandwidth, launch latency, L2 cross-panel/line reuse unknown. Use
  `1/(1-f+f/s+h)`; h from charged bytes (e.g. S4 staging copy 244 KB vs saved 1.03 MB scale
  + dup nibble), not a claimed speed. If staging copy is eliminated by D202 (panel-ordered
  mid/mask/asc), h drops to lists (~10 KB/step) and favorable expands.
- Synthetic pool/masks; real skew may create more/fewer C>1; packing is max-panel greedy and
  uses no dummy S=4 (C=3 -> S2+row); dummy-S4 alternative not priced (adds validation/LDS for
  negligible launch saving at 40+ slots).
- Merged requires full-plan slot staging (>40 slots, D187 win8 already extends); per-window
  path stays D169 40-slot compatible. Dense control not repriced here (D189 owns dense).
- `kForceRows`/independent uses direct slot arrays; panel S>=2 pays 2x copy. y writes staged
  then inverse reads via gslot map (no extra copy charged); if E instead copies y back,
  add 6,144 B/token (720 KiB for mixed -> +12.7 MiB net; S4 still >3x).

## 7. Integration + named next test
1. E: use `build_schedule(plan, kWindowLocal)` per window; launch rank buckets in job order
   (S4/S2 -> `hm_w2_panel224_fast8<4/2,224,false>` with staged contiguous mask/asc/act/y;
   S1 -> A139 row); feed `y_slots[gslot]` to D187 `scatter_inverse` unchanged.
2. **Named next test (D202/E, L3+L?):** D202 writes E4M3/mid per `PanelJob` stage order
   (or scheduler supplies slot->stage map) and reprice: expect removal of 60,928 B/staged token
   copy, list/sched ops unchanged; then device A/B on one rank: panels+residues vs 120-row
   independent with real route histogram, exact bit/status parity + TTFT/decode/ITL.
3. Fallback: if staging/launch overhead fails on device, keep S4/S2 for C>=2 and S1 direct;
   disable merged if window-ring buffers win (numbers above let E choose).

Reproduce: `cd work/d208 && bash run.sh` (locks limits/8, core 8, GCC 16.2.1, 54.5s wall,
166 MiB RSS, warnings 0). Quick audit: compile + `./test_d208 --quick`.
