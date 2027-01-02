# d179 — A/D independent cost engineering: R32/R63 branch vs chain

**Decision for coordinator A/D.** Equal target verify width `R` does **not** make R32/R63
branch and chain width-equivalent in V. Target cost is determined by `(S,R,m,route
histogram,dispatch path)` and by source row/stage caps, not by `R` alone. The largest
deterministic effects found here are:

1. **Branch is not a legal V shape at R32/R63.** Plan rows are a linear chain
   (`engine.cpp:1880-1912`); the target forward passes `pa.tree=nullptr` on every path
   (`forward.cpp:1357,1404,1446`); the attention kernel accepts a tree mask only for
   `p.m<=16` and `p.n-p.tree_start<=16` (`attention.hip:385-386`).
2. **The dispatch boundary is at 65 total verify rows.** `do_ffn` selects grouped prefill
   at `slice.original >= grouped_min` (default 65; `forward.cpp:1530`,
   `runtime_internal.hpp:1521`) and decode dedup below it. Thus S=2 R32 (m=64) is decode
   dedup, while S=2 R63 (m=126) is grouped: at equal per-traversal elapsed cost the
   R63/R32 traversal ratio is **1.0026 (spread)** or **7.1429 (hot6)** — neither is the
   naive width ratio **1.96875** — and LDS barrier counts jump **432x** and **101x**.
3. **Expert routing concentration changes tile and padding counts at equal m.** At m=126
   grouped stock, spread routes give 384 routed tiles/5388 padded job slots, hot6 gives
   48 tiles/12 padded slots; full-expert traversals/rank/layer are 386 vs 50. Rank
   traversals are identical on all three ranks (V is TP/channel-sharded; `loader.cpp:442-460,
   601-639`), so route concentration cannot create rank imbalance in V.
4. **q06 is only a grouped-padded chain=2 change** (`q06/candidate/hip/linear.hip:1459,
   1937,1947`). It halves full-expert traversals in hot6 m=126 (50→25) but adds barriers
   (74,701→76,329 per layer/rank); spread m=126 saves only **1 shared traversal** (routed
   savings 0) and adds 92 barriers; decode path is unchanged. Weight-only max speedup from
   q06 traversals is 2.0 (hot6) and 1.0026 (spread), below 3x before any barrier or other
   phase cost.
5. **S-dependent caps and correction/debt dominate all-miss behavior.** S=1 production
   never backs off (`draft_cap` returns `kSpecMaxDrafts` for `active<=1`;
   `runtime_internal.hpp:657-662`), spending width 63 for all 12 steps; S=8 production
   backs off after 3 misses to widths `63,63,63,1,1,1,2,1,1,1,2,1`. Verified-prefix
   packing (VPP, a proposed alternative) cuts all-miss rows sharply early, but its +1
   probe spends 2 rows/slot/step forever; for S=8 R63 production becomes cheaper in row
   work after **165 equal-horizon steps** (production 3136 vs VPP 3144 at H=166).
6. **VPP can lose on elapsed time even when rows fall by ~48%.** On the mixed S=8 R63
   trace VPP rows fall 5492→2858 (-48.0%) and commits fall 3096→2486 (-19.7%), but under
   spread routing grouped expert traversals fall only 563,400→559,440 (-0.70%) because
   ~384 experts remain active. VPP needs `T_vpp/T_prod < 0.80297` to win per committed
   token; under hot6 traversals fall 261,000→138,240 (-47.0%), ratio 0.5297, so the same
   commit loss is much easier to pay. This is routing-dependent, not a width-only result.

Evidence level: **L1 math + L2 deterministic host simulation**. No hardware, device,
model, weights, service, network, or upstream code execution. Every ratio is counts or a
symbolic elapsed-time threshold, never a measured throughput claim.

## 1. Source ground truth (read-only)

All paths are relative to `cycle/compare-v1` aliases unless marked.

| Fact | Source |
|---|---|
| 384 experts, top-6, 1 shared; inter=2304 (768/rank) | `reference-v8/kernels/runtime/src/runtime_internal.hpp:50-53,71-87` |
| Verify rows `V=min(K+1,513,ctx_rem,out_rem)` | `spec.cpp:202-217` |
| `kSpecBatchRows=576`, `kSpecMaxDrafts=512`, `kSpecMaxRows=513`, `kMaxDraftBlock=8` | `runtime_internal.hpp:102,110,123-124` |
| DSpine2 block=8 rows/slot, hybrid cap=16 rows, 16 slots | `runtime_internal.hpp:71-87,808-813` |
| `suffix_limit=128`, `spec_max_active=3`, `spec_multi_k=2`, `dspine2_k=8`, `grouped_min=65` | `runtime_internal.hpp:1515,1520-1521`; `engine.cpp:1171,1174-1175` |
| `draft_cap`: `active<=1 -> 512`; suffix 16 above max_active; learned 0 above max_active; `multi_k` cap; backoff probe every 4 zero-draft steps | `runtime_internal.hpp:630-677` |
| `observe`: miss streak/EMA; `spec_valid_rows` clamp [1,rows] | `runtime_internal.hpp:636-655,1671-1677` |
| `plan_drafts`/`pack_drafts`/`allocate_drafts`/`resolve_drafts` width logic and row cap | `spec.cpp:1096-1198,1228-1388`; `engine.cpp:1688-1725,1869-1900` |
| grouped iff `slice.original >= grouped_min` | `forward.cpp:1530`; `runtime_internal.hpp:1521` |
| Decode dedup reads each active expert once (even 64 jobs) | `hip/linear.hip:2181-2260,2399-2520` |
| Grouped row tile `expert_rows=16` for `m<=576`; tile/chain formulas | `hip/grouped.hpp:107-116`; `hip/linear.hip:1455-1500,1580-1790` |
| Gate shard 128/rank via `rowsany`; expert weights row/col split across ranks | `loader.cpp:442-460,601-639` |
| Target forward never wires tree mask; attention tree limit `m<=16` | `forward.cpp:1357,1404,1446`; `hip/attention.hip:385-386` |
| Rollback/compressor/page/history cost; `observe` after verify | `forward.cpp:3240-3295` |
| q06 padded-only `grouped_chain=2`; shared staging + added sync | `cycle/pinned/q06/candidate/hip/linear.hip:1459,1491,1599-1607,1733-1830,1937-1947`; `candidate/hip/grouped.hpp:73-100` |
| DSpine2 draft rows=8/slot; pass-1 sync; allgather; slot0/tail agreements; hybrid exchange | `dspine2.cpp:1514,1762,1769-1791,1811,1868,1884-1916,2063,2079`; `runtime_internal.hpp:808-813` |

## 2. Row limits, dependencies and first unattainable shape

`d179.cpp` reproduces the width caps, then reports source-feasible rows. Default config =
`spec_max_active=3, spec_multi_k=2, dspine2_k=8, suffix_limit=128, grouped_min=65`.
Full config = `spec_max_active=8, spec_multi_k=8` (all else default), needed only to
raise the multi-slot suffix cap for S=4/8.

| S | R | suffix default rows | suffix full rows | learned default rows | learned full rows | branch | total rows (full) | fits 576 |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 32 | 32 | 32 | 9 | 9 | 0 | 32 | yes |
| 1 | 63 | 63 | 63 | 9 | 9 | 0 | 63 | yes |
| 2 | 32 | 32 | 32 | 3 | 7 | 0 | 64 | yes |
| 2 | 63 | 63 | 63 | 3 | 7 | 0 | 126 | yes |
| 4 | 32 | **17** | 32 | 1 | 7 | 0 | 128 | yes |
| 4 | 63 | **17** | 63 | 1 | 7 | 0 | 252 | yes |
| 8 | 32 | **17** | 32 | 1 | 7 | 0 | 256 | yes |
| 8 | 63 | **17** | 63 | 1 | 7 | 0 | 504 | yes |

Learned rows never exceed 9: in the full config initial `ema_accept=3.0` gives
`draft_cap=6` drafts for multi-slot (`min(8,multi_k=8,max(2,6))=6`), hence 7 rows, and 8
drafts for S=1, hence 9 rows. Hybrid extension is bounded by the batch-global
`kDspine2HybridMaxRows=16` total-row envelope; it never reaches R32/R63.

**First unattainable shapes by source, in requested-grid order:**

1. **S=1, R=32 branch (any multi-node branch):** no tree plan representation; forward
   passes `pa.tree=nullptr`; attention tree path requires `m<=16` and a 16-bit mask.
2. **S=1, R=32 learned chain:** DSpine2 max 8 drafts = 9 rows, hybrid ≤16 rows; suffix/
   external deterministic proposals can reach R32/R63.
3. **S=4, R=32 suffix chain under default config:** active=4 > `spec_max_active=3`, so
   `draft_cap` gives suffix 16 drafts = 17 rows (`runtime_internal.hpp:665-670`). With
   `spec_max_active=8`, suffix chains reach R32/R63 at all requested S.
4. **First requested-grid total-row failure beyond these:** S=8, R=73 (584 > 576);
   requested S=8 R63 = 504 fits. No elapsed-time change can make an unattainable shape
   legal; only source/config/proposer changes can.

Row/dependency accounting (per slot; branch depth is a hypothetical balanced binary tree):

| S | R | planned | roots | dependent | chain depth | branch min depth | branch internal min | all-miss commits | rollback |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 32 | 1 | 31 | 31 | 5 | 16 | 1 | 31 |
| 2 | 32 | 64 | 2 | 62 | 31 | 5 | 16 | 2 | 62 |
| 4 | 32 | 128 | 4 | 124 | 31 | 5 | 16 | 4 | 124 |
| 8 | 32 | 256 | 8 | 248 | 31 | 5 | 16 | 8 | 248 |
| 1 | 63 | 63 | 1 | 62 | 62 | 5 | 31 | 1 | 62 |
| 2 | 63 | 126 | 2 | 124 | 62 | 5 | 31 | 2 | 124 |
| 4 | 63 | 252 | 4 | 248 | 62 | 5 | 31 | 4 | 248 |
| 8 | 63 | 504 | 8 | 496 | 62 | 5 | 31 | 8 | 496 |

Branch depth reduction is not free: the 32-node tree has 16 minimum internal branching
points, the 63-node tree 31, and V has no tree proposer/plan path; chain suffix costs zero
DSpine2 draft waves. Branch/chain equality would require both identical source reach and
identical elapsed time per committed token, which is false here.

## 3. Routing, dispatch, padding and rank counts

Definitions: **full expert traversal** = one complete routed/shared expert block per rank
(w1+w3 and w2), i.e. 344 K-group fetches (`2*160+24`) per layer/rank. **Padding** is
grouped job slots `16*tiles - 6*m`; decode dedup has no per-expert row tile padding.
**LDS barriers** are total workgroup `sync_lds()` operations across all CTAs of the four
projection kernels plus 5 schedule barriers, per layer/rank (not elapsed time).

Representative requested-shape rows (per layer/rank; full table in `results.txt`):

| S,R | m | route | dispatch | active | max load | routed tiles | q06 chains | shared tiles/chains | padding | trav stock/q06 | LDS stock/q06 |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,32 | 32 | spread | dedup | 192 | 1 | - | - | - | 0 | 193/193 | 633/633 |
| 1,32 | 32 | seeded | dedup | 150 | 4 | - | - | - | 0 | 151/151 | 647/647 |
| 1,32 | 32 | hot6 | dedup | 6 | 32 | - | - | - | 0 | 7/7 | 375/375 |
| 1,32 | 32 | cluster | dedup | 24 | 8 | - | - | - | 0 | 25/25 | 321/321 |
| 1,63 | 63 | spread | dedup | 378 | 1 | - | - | - | 0 | 379/379 | 1243/1243 |
| 2,32 | 64 | spread | dedup | 384 | 1 | - | - | - | 0 | 385/385 | 1261/1261 |
| 2,32 | 64 | hot6 | dedup | 6 | 64 | - | - | - | 0 | 7/7 | 739/739 |
| 2,63 | 126 | spread | grouped | 384 | 2 | 384 | 384 | 2/1 | 5388 | 386/385 | 545101/545193 |
| 2,63 | 126 | seeded | grouped | 321 | 8 | 321 | 321 | 2/1 | 4380 | 323/322 | 456901/456993 |
| 2,63 | 126 | hot6 | grouped | 6 | 126 | 48 | 24 | 2/1 | 12 | 50/25 | 74701/76329 |
| 2,63 | 126 | cluster | grouped | 96 | 8 | 96 | 96 | 2/1 | 780 | 98/97 | 141901/141993 |
| 4,63 | 252 | spread | grouped | 384 | 4 | 384 | 384 | 4/2 | 4632 | 388/386 | 552597/552781 |
| 4,63 | 252 | hot6 | grouped | 6 | 252 | 96 | 48 | 4/2 | 24 | 100/50 | 149397/152653 |
| 8,63 | 504 | spread | grouped | 384 | 8 | 384 | 384 | 8/4 | 3120 | 392/388 | 567589/567957 |
| 8,63 | 504 | hot6 | grouped | 6 | 504 | 192 | 96 | 8/4 | 48 | 200/100 | 298789/305301 |

Dispatch boundary m=64→65 (same source gate, default `grouped_min=65`):

| route | m=64 dedup trav | m=65 grouped trav | m=64 LDS | m=65 LDS | m=65 padding |
|---|---:|---:|---:|---:|---:|
| spread | 385 | 386 | 1,261 | 545,101 | 5,754 |
| seeded | 237 | 239 | 1,229 | 339,301 | 3,402 |
| hot6 | 7 | 32 | 739 | 49,501 | 90 |
| cluster | 49 | 56 | 733 | 83,101 | 474 |

Launches per layer: decode dedup **8** kernels (route + schedule + quant + 2 routed +
2 shared + reduce); grouped **9** kernels + **1** async memset (3 route kernels + schedule
+ quant + 4 projections). MoE logical collectives per layer are **2** (gate all-gather +
MoE output reduction) under the non-replicated gate path; they are common to rows/arms
and do not drive dispatch thresholds. Full target figures = ×40 layers (×3 ranks for
traversals/barriers/padding since ranks are identical).

**Rank concentration:** all ranks hold all 384 routed experts with intermediate-channel
shards (768 channels each; 2304/32=72 blocks split 24/24/24) and all see the same gathered
gate logits. Rank traversals are therefore equal (`min/max=1`). A hypothetical contiguous
expert-parallel split would put all hot6 experts on rank 0 (active `[6,0,0]`), but that is
not V; no routing axis in V can create rank imbalance.

## 4. Synchronization and padding findings

- Grouped q06 reduces traversal count only on padded path (`Layout==padded`,
  `linear.hip:1947`), and pairs up to 2 tiles of the same expert. Every chain entry adds
  activation staging and `sync_lds()` barriers (`linear.hip:1759-1770,1808-1830`).
  For a two-tile chain vs two stock tiles:
  - routed first Rows=16: 162 vs 2×80 = +2 CTA barriers per chain,
  - routed down: 23 vs 2×11 = +1,
  - shared first: 319 vs 2×159 = +1,
  - shared down: 47 vs 2×23 = +1.
  Multiplied by 12/40/12/80 column CTAs per projection and expert counts, hot6 m=126
  q06 adds **1,628** LDS barriers/layer/rank while saving 25 traversals; spread m=126
  adds 92 barriers while saving only the 1 shared traversal.
- Decode dedup counts: schedule has 4 LDS barriers; short lists (≤3 jobs) use 1–3 rows
  templates with 2/6 First and 1 down barriers; heavy lists use `dedup_long` slabs
  (Limit=32 for m≤32, Limit=64 for 33..64). At m=64 spread has 1,261 barriers vs
  grouped m=65 545,101 — a **432x** barrier-count jump at the dispatch boundary even
  when full-expert traversals are nearly flat (385→386).
- Padding: grouped `expert_rows=16` means every active expert pays a full tile regardless
  of load. Spread m=126 wastes **5,388** job slots (≈87.5% of tile capacity); hot6 wastes
  **12**. At m=504 spread wastes 3,120; hot6 wastes 48. Decode dedup has no such row
  padding because one dedup schedule handles each active expert once up to 64 jobs.

## 5. Cold draft

Cold draft = no prior target predecessor/suffix hit; all slots request learned drafts
(desired R=63; VPP cold policy is anchor-only). DSpine2 always allocates **8 rows per
participating slot** (`Dspine2Batch::rows() = size*kDspine2Rows`, `runtime_internal.hpp:810`),
even for count 1; it runs 3 stages and 2 spine hops, pass-1 D2H sync + all-gather,
slot-0 agreement, depth tail steps, and a hybrid inline exchange (fabric connected).

| cfg | S | planned rows total | wave slots | wave rows (8×ws) | stage row passes | spine row passes | tail hoist rows | draft A spread/hot3 | draft traversals/rank spread/hot3 | tail steps | pass1 sync+allgather | agreement rounds | VPP cold rows/wave |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| default | 1 | 9 | 1 | 8 | 24 | 16 | 7 | 24/3 | 75/12 | 7 | 1+1 | 9 | 1/0 |
| default | 2 | 6 | 2 | 16 | 48 | 32 | 14 | 48/3 | 147/12 | 1 | 1+1 | 3 | 2/0 |
| default | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0/0 | 0 | 0 | 0 | 4/0 |
| default | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0/0 | 0 | 0 | 0 | 8/0 |
| full | 1 | 9 | 1 | 8 | 24 | 16 | 7 | 24/3 | 75/12 | 7 | 1+1 | 9 | 1/0 |
| full | 2 | 14 | 2 | 16 | 48 | 32 | 14 | 48/3 | 147/12 | 5 | 1+1 | 7 | 2/0 |
| full | 4 | 28 | 4 | 32 | 96 | 64 | 28 | 96/3 | 291/12 | 5 | 1+1 | 7 | 4/0 |
| full | 8 | 56 | 8 | 64 | 192 | 128 | 56 | 128/3 | 387/12 | 5 | 1+1 | 7 | 8/0 |

Draft traversals are per rank across 3 stages: `3*(active_draft_experts+1)`. Cold
learned R32/R63 is unattainable at every S; full config still gives at most 7 rows
(S>1) or 9 rows (S=1), hybrid cap 16. Default S=4/8 does no learned drafting at all
(`active>spec_max_active`). Desired threshold for production learned cold vs VPP
anchor-only at S=1: with all 8 drafts accepted production commits 9 vs VPP 1, so
`(T_prod-T_vpp)/T_vpp < 8` is required to win per token (3x requires
`T_prod/T_vpp < 3`); with all misses commits are 1 vs 1 and any positive cold draft cost
loses (`ΔT<0`). S=2 default: all-accept 6 vs 2, threshold `ΔT/T_vpp < 2`
(3x threshold `T_prod/T_vpp < 1`); S=4/8 default widths already 1, no draft wave either
arm.

## 6. Scheduler: all misses, correction/debt, and VPP

All-miss trace (12 steps, full config suffix, spread, pattern=spread):
each slot commits exactly 1 token per step (`spec_valid_rows` preserves 1; all rejected
drafts are rollback rows). Production state uses `observe()`; VPP uses proposed
verified-prefix + one continuation probe (`min(R, prev_verified+1)`), packed under 576.

| R | S | arm | planned rows | commits | rollback | decode/grouped steps | trav stock L40R3 | LDS stock L40R3 | step row totals |
|---:|---:|---|---:|---:|---:|---|---:|---:|---|
| 32 | 1 | prod | 384 | 12 | 372 | 12/0 | 277,920 | 911,520 | 32×12 |
| 32 | 1 | vpp | 54 | 12 | 42 | 12/0 | 40,320 | 75,960 | 32,2×11 |
| 63 | 1 | prod | 756 | 12 | 744 | 12/0 | 545,760 | 1,789,920 | 63×12 |
| 63 | 1 | vpp | 85 | 12 | 73 | 12/0 | 62,640 | 149,160 | 63,2×11 |
| 63 | 8 | prod | 1600 | 96 | 1504 | 9/3 | 205,560 | 204,332,040 | 504,504,504,8,8,8,16,8,8,8,16,8 |
| 63 | 8 | vpp | 680 | 96 | 584 | 11/1 | 175,080 | 68,110,680 | 504,16×11 |
| 32 | 8 | prod | 856 | 96 | 760 | 9/3 | 204,120 | 198,934,920 | 256,256,256,8,8,8,16,8,8,8,16,8 |
| 32 | 8 | vpp | 432 | 96 | 336 | 11/1 | 174,600 | 66,311,640 | 256,16×11 |

Production S=8 width sequence is exactly
`63,63,63,1,1,1,2,1,1,1,2,1` (first 3 misses build streak, then probe every 4th
zero-draft step); S=1 is `63` every step because `active<=1` bypasses backoff entirely.
VPP after the first miss drops to 2 rows/slot (`prev_verified+1`), crossing below
`grouped_min=65` (S=8 m=16 → decode path for 11 of 12 steps). Row-work crossover for S=8
R63 all-miss: at H=165 production and VPP both total 3128 rows; at H=166 production 3136
< VPP 3144, so VPP wins only for horizons H≤165 under equal per-row cost. S=1 has no
crossover under production's never-backoff policy.

Mixed deterministic survival trace (S=8, 12 steps): slots 0-1 accept all, 2-3 half, 4-5
alternate full/miss by step parity, 6 accepts up to2, 7 always misses. This is a
deterministic counterexample trace, not a probability law or model measurement.

| R | route | arm | planned | commits | rollback | trav stock L40R3 | q06 L40R3 | LDS stock L40R3 | padding L40R3 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | spread | prod | 2795 | 1596 | 1199 | 558,720 | 555,840 | 795,739,680 | 6,834,960 |
| 32 | spread | vpp | 1514 | 1296 | 218 | 556,200 | 554,640 | 786,294,720 | 7,757,280 |
| 32 | hot6 | prod | 2795 | 1596 | 1199 | 137,520 | 72,000 | 206,059,680 | 95,760 |
| 32 | hot6 | vpp | 1514 | 1296 | 218 | 73,080 | 40,560 | 109,926,720 | 27,360 |
| 63 | spread | prod | 5492 | 3096 | 2396 | 563,400 | 558,720 | 813,280,320 | 4,893,120 |
| 63 | spread | vpp | 2858 | 2486 | 372 | 559,440 | 556,200 | 798,438,240 | 6,789,600 |
| 63 | hot6 | prod | 5492 | 3096 | 2396 | 261,000 | 131,040 | 389,920,320 | 54,720 |
| 63 | hot6 | vpp | 2858 | 2486 | 372 | 138,240 | 73,080 | 208,758,240 | 50,400 |

Spread VPP cuts rows ~48% but expert traversals <1%; hot6 traversals fall ~47%. This is
the direct counterexample to treating row count as cost.

## 7. Elapsed-time thresholds and counterexamples

All thresholds are conditional unit-time ratios; none is an ms or tok/s measurement.
For any candidate vs baseline with commits `c,b` and elapsed ratio `r=T_candidate/T_baseline`,
the rate ratio is `c/(b*r)`; per-token parity requires `r < c/b`, and 3x requires
`r < c/(3b)` (added overhead `h=r-1` requires `h < c/(3b)-1`). No additive overlap or
unmeasured phase fraction is assumed. Let `tw` = elapsed per full expert traversal/rank/
layer, `tb` = elapsed per LDS barrier operation; `tb/tg` uses one K-group load `tg`
(`tw=344*tg`).

| Mechanism | Exact threshold / counterexample |
|---|---|
| **Width/dispatch equivalence** | Width-only equality predicts `T(R63,S2)/T(R32,S2)=63/32=1.96875`. At m64 (dedup) vs m126 (grouped stock): traversal count ratio is **1.00260 (spread)** and **7.14286 (hot6)**; LDS barrier ratio **432.28x** and **101.08x**. A model with time proportional to rows is falsified by counts alone; equality can hold only if other components cancel exactly. Dispatch flips at fixed source gate `m>=65`, independent of elapsed time. |
| **q06 vs stock** | Candidate-stock delta `ΔT = -tw*saved + tb*bar_delta` ignoring common work. At m126 hot6: saved=25, bar_delta=1628 → q06 wins iff **`tb/tw < 0.015356`** (or `tb/tg < 5.2826`). At m126 spread: saved=1 (shared only; routed saved=0), bar_delta=92 → wins iff **`tb/tw < 0.010870`** (`tb/tg <3.7391`). At m64 decode q06 is a no-op. Weight-only max speedup = stock/q06 traversals = **2.0000** hot6, **1.00260** spread, so q06 target MoE alone cannot reach 3x even at zero barrier/fixed cost (finite barriers reduce it). NC4 flips win/lose between `(tw,tb)=(1000,1)` and `(1,1000)`. |
| **Concentration** | m126 grouped stock: hot6 vs spread saves 336 traversals and also lowers barriers by 470,400 and padding 5388→12. Hot6 wins for every positive `tw` (no barrier tradeoff). At m32 decode, active experts spread192/cluster24/hot6 6 → traversal counts 193/25/7 at equal rows. |
| **Rank concentration** | V source TP model has rank traversals `[386,386,386]` (min/max=1); route concentration cannot make rank time asymmetric in this stack. A naive contiguous EP split predicts rank active `[6,0,0]` for hot6 and is rejected. No elapsed threshold exists in V to flip rank routing imbalance. |
| **S caps / first failure** | S=1 R32 branch and learned chain are source-unattainable; S=4 R32 suffix default is capped to 17 rows; first row-cap failure beyond requested grid is S=8 R73 (584>576). No elapsed-time threshold can legalize them. |
| **VPP mixed** | VPP wins per committed token iff `T_vpp/T_prod < C_vpp/C_prod`; 3x iff `< C_vpp/(3*C_prod)` (equivalent `h_max=C_vpp/(3C_prod)-1`). R32 spread: **0.81203** (3x **0.27068**, hmax −0.72932); R32 hot6 same commit threshold, traversal ratio0.5314. R63 spread: **0.80297** (3x **0.26766**, hmax −0.73234); R63 hot6 traversal ratio0.5297. Under spread, traversal/barrier ratios ~0.993/0.982 fail the 0.803 threshold if no other phase shrinks; under hot6 ~0.53 passes the count proxy. |
| **All-miss/debt** | S=8 R63 VPP vs production row work equal at H=165, production cheaper at H≥166 (3136 vs3144 at 166); S=1 production never backs off so VPP row cost wins at every H. All-miss default-config no-VPP counterexample: S=1 production rows63/step forever; VPP 2/step after first miss. |
| **Cold draft** | S=1 default learned all-accept: production commits 9 vs VPP1, wins per token iff `(T_prod-T_vpp)/T_vpp < 8`; 3x iff `T_prod/T_vpp < 3`. All-miss: commits1 vs1, any added cost loses (`ΔT<0`). S=2 default all-accept: `ΔT/T_vpp<2`, 3x requires `T_prod/T_vpp<1`. S=4/8 default: no learned draft, width1 tie (no threshold gain). |
| **Branch/chain** | Branch wins per token iff `T_branch/T_chain < C_branch/C_chain`; 3x iff `< C_branch/(3C_chain)`. Any extra branch round/barrier `delta_rel` requires `C_branch/C_chain > 1+delta_rel` for parity and `>3(1+delta_rel)` for 3x. V has no branch arm at R32/R63; width-only equivalence is refuted by tree-mask gate, dependency depth 31 vs 5, and proposal-node gaps (31 nodes vs learned cap8; 32 vs16 internal min). |

## 8. Negative results and negative controls

Kept negative results:

- q06 does **not** reduce routed traversals in spread grouped m=126 (all routed experts
  have ≤2 jobs < tile capacity 16); its only saving is 1 shared-expert traversal, while
  LDS barriers rise 92/layer/rank. At m=64 decode q06 does nothing.
- q06 cannot reach 3x from target MoE traversals alone: maximum traversal ratio is 2.0.
- VPP's row reduction does not imply expert-traversal reduction under spread routing;
  mixed threshold requires VPP to be ≥19.7% faster than production for R63.
- VPP's fixed +1 probe loses to production backoff in long all-miss horizons for S=8
  after H=165; VPP is not dominant.
- Branch R32/R63 and learned R32/R63 are unattainable; no branch speed/cost is claimed.
- S=1 production adaptive backoff is inert due to the early `active<=1` return.
- Cold full config still cannot reach R32/R63 (max 7 rows for S>1, 9 for S=1).

Eight executable negative controls pass (`CHECKS failures=0`):
NC1 blind width equivalence contradicted at equal m; NC2 concentration changes
padding/traversals; NC3 naive EP rank imbalance vs source TP equality; NC4 q06
path-specific/no-op and barrier-vs-weight sign flip; NC5 all-miss commits 1 and VPP
probe recovery; NC6 cold draft caps and VPP anchor-only; NC7 branch source gate and R32
suffix feasibility; NC8 VPP elapsed-threshold verdict flips (0.5 wins, 1.5 loses) for
fixed counts.

## 9. Limitations and explicit unknowns

- **No real elapsed time, hardware, model, weights, native context distribution, or
  target/draft P/Q.** Counts depend only on pinned source constants/formulas and
  deterministic synthetic route/survival traces. No toy P/Q or passed verifier is
  converted to throughput.
- **Count scope.** Kernel launches and logical collectives count MoE dispatch only
  (route/gate and MoE output reduction, non-replicated gate path), not attention/HC/
  projection kernels; LDS barriers are summed over CTAs per layer/rank, not critical-path
  latency and not exposed time. md2's hidden-vs-exposed rule applies: any overlap must be
  measured from per-step ordinals/DAG; these counts cannot be added across phases.
- **Assumed source options:** non-replicated gate (`gate_w.replicated=false`), connected
  3-rank fabric for draft hybrid inline exchange, FP8 shared-expert path (the native
  BF16 path changes decode barrier constants), default `grouped_min=65`, no image rows,
  decode-only verify batches. A replicated gate drops one uniform collective/layer; a
  different `grouped_min` moves the dispatch boundary.
- **Draft tail optimism:** DSpine2 probability pruning (`min_cum_prob`,
  `dspine2_update_greedy_active`) is not modeled; tail steps are the full granted depth
  bound. Actual early stopping can reduce tail work, not increase it; no timing claim.
- **Decode dedup barrier model** is exact for Size=64/M=3 templates used at m=17..64;
  other shapes are outside the study. Shared-expert native BF16 path would change
  barrier constants.
- **VPP is not shipped.** It requires a deterministic suffix/external proposer able to
  supply `R-1` proposals; learned DSpine2 cannot supply widths >9. Its packing priority
  under the 576 cap does not bind for S≤8 requested equal-width shapes (max 504) and
  will differ for larger S; that regime is untested here.
- **No parity, sampling law, or task success claim.** d163's target-only draw tree was
  not implemented or validated here; branch remains a source-level gap.

## 10. Reproduce and artifacts

From `work/d179` (one job, one core, lock `cycle/limits/4`, CPU only, no network):

```sh
bash run.sh
```

`run.sh` sets `ulimit -c 0 -f 16384 -v 665600`, `PYTHONDONTWRITEBYTECODE=1`, verifies
`inputs.sha256` twice from `/tmp/hm-delivery-study.CoKUaGGX/review`, compiles with
`g++ -O2 -std=c++20 -Wall -Wextra -ffp-contract=off -fno-fast-math`, runs under
`flock -x .../limits/4 taskset -c 4`, writes `results.txt`, and removes the binary.
Two consecutive runs produced byte-identical `results.txt` (sha256 verified); exit 0;
`CHECKS failures=0; RESULT: PASS`. `bash run.sh` took ~1.6 s including compile; the
executed binary under the stated limits reported maxrss **4516 KiB** (run time below the
0.01 s timer resolution). Both are far below the 650 MiB / 64 MiB scratch limits.

Artifacts: `PLAN.md`, `d179.cpp`, `run.sh`, `results.txt`, `inputs.sha256`,
`manifest.sha256`, `REPORT.md`. `manifest.sha256` hashes the delivered artifacts in this
directory and verifies with `sha256sum -c manifest.sha256`. `inputs.sha256` lists the
read-only inputs consumed (common cycle briefs, V source, Q references, q06 candidate)
relative to the review root and verifies there. No commit, engine edit, global write,
network, service, device, or hardware action was performed.

**Next named consumer:** coordinator A/D (cost engineering decision); subsequent
independent reviewers under `review policy`. Follow-up results go only to the
coordinator.
