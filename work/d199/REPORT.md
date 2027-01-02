# D199 REPORT — cross-branch routed+shared combine at ownership boundary

Lane `work/d199`, core 11, one job, `ulimit -c 0 -f 16384 -v 614400`, dev CPU only.
Verdict: **PASS** (PASS checks=2401106 failures=0). H1 holds on all S/T/route/misplacement
controls; pinned ordering is `reduce_splits` tree -> ascending rank FP32 -> BF16 shared ->
`wide_write_fused(primary=update, extra=other)` f32 add+FMA -> one BF16 store; fold adds
**0 launches**, one BF16 load + one f32 add per owned `(t,n)` row. No hardware speed claim.

## Artifacts / reproduction
```
cd work/d199
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/11 taskset -c 11 \
  bash -c 'ulimit -c 0 -f 16384 -v 614400; bash run.sh'
```
`run.sh` checks sha of Q/e224 packet, M loader, params, official docs, bench, then strict
`g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror` builds and runs.
Files: `d199_combine.hpp` (contract/impl), `d199_combine_test.cpp` (source-bound test),
`d175_layout.hpp` (verbatim Q/e224 copy sha c1e4fd…), `inputs.sha256`, `d199_test.log`,
`run.sh`, `PLAN.md`. Outputs hashes in `outputs.sha256`.

## Bound ordering (lines read)
1. M `hm_ml5_loader.cpp:434-465` ownership: down_proj col-split; up_proj row-split;
   shared_w1 row-split; shared_w2 col-split; experts `OWN_EXPERT_SPLIT`. `:1063-1075` gives
   rank r `base+(r<rem)`; `:1149-1160` rejects split expert. Production R=3:
   experts **171/171/170** [0,171) [171,342) [342,512); routed up_proj rows
   **1878/1877/1877** [0,1878) [1878,3755) [3755,5632).
2. d175 BF16 shared: `d175_layout.hpp:22-27` shards **2432/2432/2304** = blocks **76/76/72**
   (sum 224); `:827-849` split tree S=1/2/4/8 (adjacent pair tree); `:851-879` /
   `d175_bf16_gfx1151.hip:180-191` ascending rank p0+p1+p2 f32 -> one BF16 RNE.
   Full shared_out `[T][5632]` replicated on every rank after rank reduce.
3. Routed branch (D187): whole-expert MXFP4 W1/W2 -> per-token inverse routing -> latent
   allreduce/norm/up_proj BF16 row slice `[T][nrows_r]` owned by rank r (official-moe
   `:421-429,:447-453`). D199 consumes that slice; owns combine only.
4. Combine slot order official-model `:664-667`: `reduce_update=true` ->
   `update=shared, extra=routed`; false -> `update=routed, extra=shared`. Wide fused
   official-wide `:164-187`: `f32(update)+f32(extra)`, then per stream `fma(upd, write,
   f32(x)*retention)` -> one BF16 store. Pinned by `d175::wide_write_fused:1028-1047`.
   Do not BF16-preadd, do not per-branch FMA, do not short-circuit `routed==+0`.

## Which shared contributions coexist with skipped routed groups
Routed skip is MXFP4 per `(expert 0..511, group 0..223)`; shared skip is per-rank BF16
activation-group mask of its own shared W1 mid (`glen_r` = 76/76/72). They are independent
tensors/activations. For any token t and owned hidden row n on rank r:

| rank | experts owned | routed rows owned | shared W2 K shard | blocks | shared group×row terms/token | owned stream-row updates/token |
|---|---|---|---|---|---|---|
| 0 | 0..170 (171) | 0..1877 (1878) | [0,2432) | 76 | 76×5632 = 428,032 | 1878×3 = 5,634 |
| 1 | 171..341 (171) | 1878..3754 (1877) | [2432,4864) | 76 | 428,032 | 5,631 |
| 2 | 342..511 (170) | 3755..5631 (1877) | [4864,7168) | 72 | 72×5632 = 405,504 | 5,631 |
| all | 512 | 5632 | 7168 | 224 | **1,261,568** | **16,896** |

Every shared rank partial (3×T×5632 f32), every 224 group→row sum per token, and all 3
wide-residual stream updates **survive every routed skip**, including:
- all topk experts skipped/dead on owner rank (skipped routed group contributes its exact
  zero; shared still enters the same f32 add);
- padding route id=-1/weight=0 (shared still runs on ffn_input; padding only zeroes route);
- a rank owning 0 selected experts for that token (observed T=8: zero-token counts
  1/2/1 for ranks 0/1/2; dropping rank2 shared partial changed **43,368** of 45,056 rows);
- both `reduce_update` modes and all 3 streams.
In T=8 coexist test: 78 selected routes×224 = **17,472** routed groups skipped; survivors:
135,168 shared partial row vectors, 10,092,544 group-row terms, 135,168 stream updates;
omitting shared gave 135,168/135,168 stream-row differences (45,056/45,056 rows).
A skipped routed expert's *own* rank still owes its shared 76/72-group partial for all
N=5632 rows; no rank-local shared group is gated by routed mask.

## Evidence / discriminators
- **Ownership** R=1..8 partition sum + boundaries verified; prod table = 171/171/170,
  1878/1877/1877, 76/76/72 (224).
- **Sweep** T∈{1,2,4,8} × S∈{1,2,4,8}: 16 shared-reduce cases 0 diffs vs scalar contract;
  32 prod distributed combine cases (both reduce_update) bitwise == global full
  `wide_write_fused`; slice shapes T×1878/T×1877/T×1877. Local routed selects 38/12/26.
- **Small full source-bound model** D=64,N=96,K=768 (3×256), real `make_shared_model` +
  `run_shared_expert_from_post_write` (dense/gated), 32 cases, dense==gated 0 diffs;
  modes across all cases dense=196/sparse=140/skipped=48 blocks; local combine reconstructs
  global wide_write bitwise both reduce_update modes.
- **Witnesses (pinned vs mutant)**:
  - S=4 & S=8 tree `[1,2^-25,-1,2^-25]` -> `0x0000` vs sequential `0x3300` (2^-25).
  - rank rotate `p=[1,2^-25,-1]` -> ascending `0x0000` vs rotated `0x3300`.
  - BF16 pre-add `a=0x3f80,b=0x3b80,logit=0.5`: pinned `0x3fa0` vs preadd `0x3f9f`.
  - signed-zero skipped routed: shared=`-0`, routed=`+0`, x=`-0`: pinned stream `0x0000`;
    skip-extra mutant `0x8000`; reverse shared=`+0`,routed=`-0` -> `0x0000`.
- **Misplaced shared negative controls** 8/8 rejected, combine fail-closed untouched:
  shared row_offset=routed start, width=routed width, reduced=false/partial rank_mask,
  stride=N-1, pointer aliasing routed slice, kind swapped, routed wrong rank, wrong rows;
  plus shifted-shared value differs.
- **Output flags**: `RESULT: PASS checks=2401106 failures=0`.

## Cost (exact recurring, T=8, S=4, streams=3, sparse shared; model counts not speed)
`split_wr/rd 2,162,688 B each; mask_rd 116,480 B (build 115,584 + compute 896), mask_wr 896 B;
rank_rd 540,672 B; shared_wr 90,112 B; combine branch_rd 180,224 B (shared slice 90,112 +
routed slice 90,112); stream_rd/wr 270,336 B each; f32 adds 45,056; fmas 135,168;
extra launches 0`. Fused vs single-update wide write adds **90,112 B + 45,056 adds, no
launch**. Separate combine mutant adds **180,224 B + 3 rank launches**. Shared W2 rank
reduce remains 1 barrier/launch; W1/shared W2/sparse build are pre-existing d175 costs.
Host L3 timing (noisy, allocations included; warmup=20 reps=100, 3 ranks):
warm 7.746 ms, timed 30.510 ms, incl 38.256 ms; unfused incl 37.669 ms ratio 0.985 —
**synthetic software only**, no hardware claim.

## Timed BF16 vs MXFP4, timed vs synthetic
- **Timed gfx1151 BF16 shared W2** (`bf16_relu2_w2_v2_bench.txt`, N=5632, **S=16 fixed**,
  K=2432 rank shape, reps=10 warmup=2 flush64; s=.90 rho=.85):
  T=1 dense_mean **0.139837 ms** (27,394,048 B) vs gated_mean **0.058212 ms** (2,861,056 B);
  T=4 dense_mean **0.158039 ms** vs gated_mean **0.083251 ms** (3,908,608 B). K=7552 is dense
  FFN shard (T=1 dense_mean 0.388140 ms), not MoE shared. Rank2 K=2304 has **no timed point
  = UNKNOWN**; do not scale 2×K2432 (`54,788,096 B` known) into a rank2 time claim.
- **MXFP4 routed** (separate): 512 experts × 224 groups = 114,688 group masks; one W2 expert
  1536×3584 + 1536×224 = **5,849,088 B** native. No E8M0 scale/mask in BF16 shared combine.
- **Synthetic** host sweep S=1/2/4/8 is L3 ordering/ownership evidence only; bench is S=16.
  No cross-inference between S=16 timed and S=1/2/4/8 synthetic.

## Limits / unknowns / next decision
- Hand-only, no gfx1151 HIP compile/run: extra register/VGPR/spill cost of folding the
  2nd BF16 load + f32 add into `wide_write` unknown; L2 residency of shared_out after rank
  reduce unknown; actual checkpoint shared activation rho/s unknown; rank2 K=2304 timed
  unknown. Official fused-allreduce-wide op source absent: pinned control is d175
  `reduce_ranks` -> BF16 shared -> `wide_write_fused`; if that op changes cast point re-pin.
- D187 handoff contract: deliver per rank `[T][nrows_r]` BF16 routed up_proj slice +
  `reduce_update` flag + shared full `[T][5632]` BF16 (rank-reduced, rank_mask all bits);
  call `combine_rank_fused` (or port its loop to wide-write) and reject non-all-ranks
  shared mask/offset/alias. Next decision: implement this fold in gfx1151 wide-write epilogue;
  hardware A/B T=1..8, S=1..8 + S=16 bench control, mixed skip + signed-zero witness,
  bitwise vs split `reduce_ranks`->`wide_write_fused`; if register cost regresses, fallback is
  the already-pinned split path with same validator.
