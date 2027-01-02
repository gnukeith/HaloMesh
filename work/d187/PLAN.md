# D187 — rank-aware many-session whole-W2 router + inverse scatter

## Decision to settle
Can one stable host router produce, for S=1/2/4/8 and top-k, (a) rank-local expert
runs over **whole** HMNL W2 records (N=1536, K=7168, G=224, 171/171/170 experts/rank)
and (b) an inverse route-gather scatter whose per-token FP32 sum stays in native
top-k slot order, with every sort/inverse/duplicate/message charged and no hidden
reorder on rank or window boundaries? Strongest references: Q/e224 d168 geometry +
d169 bridge/Plan (rec=(lay<<16)|z, union mask, slot order), M loader whole-expert
split 171/171/170, Q/d151 C-union/footprint + window S=8=2xM4, official-moe sigmoid
logit-bias topk (id-asc tie, padded -1) + routed_scale 3.16, d175 shared dense W2
once/window. Hypothesis: canonical z=expert asc + rank contiguous runs + slot-order
scatter is exact and cheap (~O(E+M*K) router, O(U*G) mask union, 1 y-row message per
remote slot, no inverse sort). Rival: rank/window-local pre-sum or expert-asc scatter
is cheaper messages but changes bits; measure it as a charged mutant.

## Current full path / cost (from inputs)
- e224 d169 W2: grid.y=S=M*topk rows, rec[slot]=(local_rec<<16)|z, union mask per
  unique z, one whole record read per z per launch; y[slot][1536]. Compact limits
  M<=4 tokens, S<=40, topk=10 -> S=8 = windows 4+4; repeated expert re-read across
  windows (d151 U/window 9.91/19.63/38.51/77.03 vs single 74.13).
- Whole record per expert: stride=1536+32*768=26112, G=224, rec=128+224*26112=
  5,849,216 B; rank r local_rec=expert-lo (lo 0/171/342, 171/171/170).
- Native routing: key=logit+bias (NaN->+inf, int32 ordered bits, +0>-0, id asc tie),
  topk descending key; w=sigmoid(logit), sum k asc, w=w/sum*3.16; padding id=-1,w=0.
- Inverse: token m, k=0..topk-1: acc=+0; acc=fadd(acc,fmul(w,y[m*topk+k])); +0 init
  matches me10 bridge; rank partial pre-sum / expert-id order / FMA are mutants.

## Work to remove / replace
- K-shard 75/75/74 across ranks (changes bits) -> one whole record on owner rank.
- Per-slot rec/mask duplication -> canonical z asc run table + one union mask/run.
- Any expert-id/rank-order scatter or inverse sort -> direct identity slot map
  (m*topk+k), only remote result rows packed per (win,src,dst).
- Silent linear scans charged as zero -> counters for topk cmp/move, group map E
  init/lookup, U insertion-sort cmp/move, C-1 mask OR, rec/launch writes, inv map,
  act/meta/result msgs+bytes, duplicate/C-hist, record reads/bytes, shared windows.

## Assumptions / limits
- Host FP32 strict add/mul (-ffp-contract=off -fno-fast-math), RNE; W2 slot timings
  are D182/D151, shared dims D=5632/K=7168; no hardware, no payloads.
- x broadcast = routed latent input 1536 BF16 = 3072 B/token/remote expert-rank;
  meta wire = 12 B/run + 8 B/entry; result packet = 16 B + rows*1536*4 B; home
  rank=token%3; shared dense W2 = one window read (5632*7168*2 B) independent of
  routes; unknown: real logit distribution/U mean (matrix averages 64 synthetic
  iid batches + d151 analytic), GPU sigmoid libm, inter-rank link cost.

## Conditional end-to-end opportunity + counterargument
If routing/group/inverse is <~1% of W2 slot bytes, exact slot-order scatter removes
any need to constrain rank placement or window boundaries; S=8 single window saves
reread of ~2.9 experts (~29% of runs?) vs 2xM4 but needs U<=80 mask/rec tables,
mask OR extra (slots-U)*G. Counterargument: window 4 overlap already small at S8;
extra mask precompute/union traffic (slots*G read, U*G write) and result rows (remote
slots*6KB) may dominate control, though W2 record 5.85 MB/run still dwarfs them.
Measure both; keep window_tokens configurable (4 default, 8 compare).

## Minimal disproof / tests (L3 host, core 0)
1. Router parity vs [[sorted exact ordered_key]] for ties/+0/-0/NaN/padding; topk sweep.
2. S1/2/4/8 x topk 1/2/4/8/10 invariant audit: sorted z/runs, rank ownership
   170/171/341/342/511 boundaries, rec pack, mask union C=2+, messages, dup/C_hist,
   cross-window rereads, slot/launch coverage; 64-batch average cost matrix.
3. Adversarial cancellation witnesses: mode slot vs expert-id, rank-partial, FMA;
   assert mode0 == independent oracle, mutants differ (exact bits shown).
4. Whole-record tiny W2 replay: group run union mask vs per-slot independent oracle,
   shared C=2 run with different masks/weights, dropped-bit/wrong-weight mutants fail;
   shared dense excluded from routed normalization/inverse; 75/75/74 shard bits !=
   whole 224 on constructed 2^24/0.5 witness; production geometry sizes.
5. Negative-control counters: miscount msg/sort/mask changes printed estimate.

## Exactness / validation / handoff
- Exact: strict fadd(fmul) k asc, +0 init, z canonical asc, rec=(local_rec<<16)|z,
  wslot=m_local*topk+k, gslot=m*topk+k; mask union OR; rank spans contiguous.
- Independent oracle + mutants in d187_test.cpp; checksums/logs; no weights.
- Future isolated hardware protocol: run ME12 on gfx1151 3 ranks: measure router
  host time, mask union kernel, remote y packet bytes vs W2 time; vary S 1/2/4/8,
  topk 10, window 4 vs 8; check exact header parity vs slot oracle.
- Retention: header only; tests/run.sh stay small. Fallback: window_tokens=4,
  home=token%3, no shared combine in router (D175 handles); if msg cost dominates,
  home=0 shortcut or all-gather; inverse API unchanged (slot order).
- Next consumer: ME12/coordinator; D182 per-rank launch uses RankPlan.launch_*;
  D185 maps expert->local_rec*rec_bytes; D175 shared uses shared counters only.
