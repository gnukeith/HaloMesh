# D187 REPORT — stable rank-aware many-session router + exact inverse scatter

Level **L3 host** (9093 checks, 0 fails; 64-batch cost matrix; ~20 ms / 5.3 MiB).
Inputs: Q/e224 d168 geometry + d169 bridge/Plan, M loader whole-expert split (owners
`hm_ml5_loader.cpp:1063`), official-moe routing, Q/d151 union/window/overlap, d175 shared.
Artifacts: `d187_router.hpp`, `d187_test.cpp`, `run.sh`, `all.log`, `matrix.log`,
`selftest.log`, `all.time`, `run.time`, `inputs_used.sha256`, `artifacts.sha256`.

## 1. Answer / disposition

One canonical plan does S=1/2/4/8, top-k=1..10, window=4 (or 8) with zero reorder:
- **Router**: native key `logit+bias` -> ordered int32 (NaN->+inf, +0>-0, id-asc tie),
  sorted insertion top-k (charged cmp/move), sigmoid from logits, sum k asc, `w/sum*3.16`,
  padding `id=-1,w=0`. `S=8` = two 4-token windows (`U` mean 72.3/batch vs 63.4 single
  win8; d151 uniform analytic 77.03 vs 74.13).
- **Group**: per window, canonical `z = expert asc`; `U` runs, `C` slots/run,
  `rec[slot]=(local_rec<<16)|z` (`local_rec=expert-lo`, lo=0/171/342, 171/171/170),
  one `G`-word union mask/run: `U*G` copy + `(slots-U)*G` OR; one whole record read/run
  (5,849,216 B: `ss=1536 cs=768 stride=26112 G=224`). Per-rank `RankPlan.launch_*`
  flat run->slot/rec/z for D182; `compat_entries()` matches D169 M<=4 entry view.
- **Inverse**: identity `gslot=m*topk+k`, no inverse sort; strict
  `acc=+0; for k: acc=fadd(acc,fmul(w[k],y[gslot]));`. Mode 1/2/3 (expert-id asc,
  per-rank partial then rank asc, FMA) are implemented+charged mutants.
- **Messages** (home=`token%3`): x/token to each non-home rank with an expert
  (3072 B BF16 latent); run meta 12 B/run + 8 B/slot; y rows remote packetized
  per `(win,src,dst)` 16 B hdr + `rows*1536*4` B. Shared dense BF16 W2 charged once
  per window (`80,740,352 B`) and excluded from routed weight sum/inverse.

## 2. Native cost table (whole record; avg 64 iid batches, win=4)

`slots=U+dup`; `invMA=S*topk*1536*2`; `invKB=(y+out)`; messages B; `recMB=U_runs*5.58`.

| S | tk | slots | U runs | dup | xwin | rcmp | gsort | maskW | invMA | invKB | actB/metaB/resKB | recMB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 10 | 10.0 | 0 | 0 | 738 | 29 | 6720 | 30720 | 66 | 5904/200/41 | 55.8 |
| 2 | 10 | 20 | 19.3 | 0.7 | 0 | 1484 | 105 | 13282 | 61440 | 132 | 12192/392/81 | 107.6 |
| 4 | 10 | 40 | 36.2 | 3.8 | 0 | 2940 | 351 | 26026 | 122880 | 264 | 23952/754/162 | 201.9 |
| 8 | 10 | 80 | 72.3 | 7.7 | 8.0 | 5926 | 702 | 52031 | 245760 | 528 | 48672/1507/319 | 403.2 |
| 8W8 | 10 | 80 | 63.4 | 16.6 | 0 | 5908 | 1074 | 50043 | 245760 | 528 | 48384/1401/320 | 353.7 |

All topk 1/2/4/8/10 rows in `matrix.log`; raw S=1/2/4/8 sample in `all.log`:
S8K10 win4: runs r0/r1/r2=18/28/26, slots 18/33/29, rec 72 = 421,143,552 B;
act 16 msgs 49,152 B; meta 6 msgs 1,504 B; result local 26/remote 54,
12 packets 192 B hdr + 331,776 B payload = 331,968 B; shared 161,480,704 B.
Costs rise linearly in S: router ~720 compares/session, group sort ~O(U²) <700 for
K10, inverse 30,720 mul+add/session = 61.4 KB y+6 KB out; mask ops ~6.5k words/
session; control traffic <0.4% of routed+shared record bytes here.

**S=8 window-4 vs window-8**: win8 cuts routed records 403.2->353.7 MB (-49.5),
shared dense 161.5->80.7 MB (-80.7, half), meta 1.5->1.4 KB; pays dup
7.7->16.6, mask words 702->1074 (+372 words=1.5 KB), one 80-slot launch (rec z<=80
fits 16 bit; exceeds D169 `kMaxSlots=40`/M4 so D182 needs extended U). Same 528 KB
inverse and ~same result rows/packets. Decision: keep win4 default for D169-compatible
launch; enable win8 when D182 accepts U<=80 (saves ~18% routed + 50% shared W2 bytes,
control unchanged).

Rank split check: 171/171/170 spans; boundaries 170->(r0,rec170), 171->(r1,rec0),
341->(r1,rec170), 342->(r2,rec0), 511->(r2,rec169); runs balanced ~1/3 each;
home rank 3 gives ~2/3 remote rows coalesced into <=6 packets/window (S8 12 pkts/2win).

## 3. Exactness / adversarial witnesses (all in `all.log`)

- Slot order vs mutants on route k=[170(r0),171(r1),342(r2),341(r1)] all equal
  w=0.79: y=[2^27,1,-2^27,1] col0 -> slot `3f4a3d71`, expert-asc `00000000`,
  rank-partial `00000000` (both mutants lose the trailing eps after cancel).
  FMA witness y=[-118.722,9954.33] w=0.79: slot `45f2d10d` vs FMA `45f2d10c`.
- 75/75/74 K-shard counterexample (224 groups): g0=2^24, g75..149=0.5*75,
  g150=-2^24 -> whole asc `00000000`, shard `42180000` (=38.0). Whole record wins.
- Tiny whole-record replay (N=8,K=64,G=2, U=6 C={1,2,3,4}, 6 boundary experts):
  union mask OR exact; C>1 run output == per-slot independent oracle bits for every
  slot; dropped live union bit -> activity error + bit diff; reused slot-0 weight
  mutant differs; union mask cost copy=U*G, OR=(slots-U)*G, store=U*G.
- Shared C=2 experts vs independent: identical slots4 -> independent U=4 dup=0
  rec_reads4 maskOR0 vs shared U=2 dup2 shared_runs2 C_hist[2]=2 rec_reads2
  maskOR=2*G (same G=2 ->4); record saved, mask OR paid; weights/y differ per slot.
- Shared dense BF16: once/window, 80.74 MB, excludes routed normalization (routed
  weights sum=3.16 checked); combine `shared_add_routed_bf16` exact fadd(expand).
- Router parity vs std::stable_sort for K=1/2/4/8/10 random, ties (id asc),
  +0>-0 packed order (key=logit+bias; -0 preserved only -0+-0), NaN key->+inf + NaN
  weight, padding (-1/0 -> inverse +0 no ops), validation duplicate/pad/limit errors.
- Plan audit 9093 checks: sorted z/runs, owner/local_rec, entries gslot asc,
  token_mask, rec pack, slot_z/rank, launch views cover nonpad slots once, C hist,
  cross-window rereads = runs-globalU, mask/record/shared/inv writes, independent
  act/meta/result message recomputation, home_mode=0/1, S1/2/4/8 x K1/2/4/8/10,
  win8, compat entries.

## 4. Overhead / risk / unknowns

- Fixed host convention: sigmoid fp64 exp/div->f32 (me10), sum sequential k asc
  (Triton `tl.sum` tree over 16 lanes may differ 1 ulp — unpinned on target, weight
  parity must be checked once on gfx1151); no score-space variant (params logit).
- Message model assumes x BF16 3072 B per token/remote rank, meta 20 B/run-ish,
  packet 16 B; link time/latency, DMA coalescing, and D182 launch overhead unknown.
- Occupancy sample has fixed per-expert bias across 64 batches -> U 72.3 vs uniform
  analytic 77.03 for S8x2; real route skew/empty experts unknown; worst-case all
  tokens same 10 experts: U=10, dup=70, one run read/C=8, mask OR 70*224 words,
  inverse unchanged; all-token unique: dup=0 rec_reads=slots.
- Mask union count is per-window W1 active|force word OR; if W1 already writes
  per-expert union directly, drop `copy+OR` but keep stores. D151 sparse row reads
  still scale with active words; router only charges maskOps.
- No hardware/full-step timing; controller <0.4% implies gain is from avoiding
  cross-window rereads (win8) / shared rereads, not from router micro-opt.

## 5. Handoff / next decision

- ME12/coordinator: use `RankPlan` per window; S=8 choose win4 (2 launches) or win8
  (1 launch, U<=80, rec z 16b; extend D169 entry table M/token_mask to 8; 40->80
  slots) based on D182 launch-table cost; numbers above.
- D182: validate per-rank `launch_wslot/gslot/rec/z`, union masks `U*G`, rec pack
  `(local_rec<<16)|z`; W2 kernel slot rows are ragged runs (C entries share mask/rec).
- D185: rank map `lo` 0/171/342, `Rlay` 171/171/170, record stride 5,849,216 B;
  `record_offset()`.
- D175 shared: `shared_w2_bytes_per_window=80,740,352 B`; once per window, no route
  weighting; keep separate from routed N=1536 inverse.
- Fallback: drop win8 if U>80; fixed home rank0 (`home_mode=1`) trades act/result
  balance for 1 coordinator; header API unchanged.

## 6. Reproduce

```
cd work/d187
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384 -v 665600
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/0 taskset -c 0 bash -c '
  g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror \
    -o d187_test d187_test.cpp && ./d187_test --all
'
```
Or `./run.sh`. Compile warnings 0; selftest 9093 checks fails=0; all.log 44 lines;
matrix.log 39 lines; run.time 19900069 ns; all.time RSS 5324 KiB, elapsed 0.01 s.
No tracked edits, no commits, only `work/d187/`. Inputs pinned in
`inputs_used.sha256` (Q/e224 d168+d169+w2+test_d169+d175, M loader h/cpp, N official-moe+
params, Q/d151 REPORT+tx_audit); artifacts in `artifacts.sha256`.
