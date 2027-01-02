# D199 PLAN — routed+shared combine at the ownership boundary (core 11)

## Scope and inputs (read-only)
- Q/e224: `d175_layout.hpp` (sha c1e4fd…, copied verbatim here), `d175_bf16_gfx1151.hip` (sha 841670…),
  `d169_bridge.hpp`, `test_d169.cpp`, `reference.hip`, `w2.hip`, `panels.log`.
- M: `cycle/e09/kernels/runtime/src/hm_ml5/hm_ml5_loader.{h,cpp}` (sha ea1389…): whole routed expert per
  rank 171/171/170, up_proj row split 1878/1877/1877, shared W2 col split d175 2432/2432/2304 (76/76/72
  blocks), shared out full N=5632 after ascending-rank FP32 reduce then one BF16 cast.
- P/params.json (sha 3221b7…), official-model/moe/wide_residual/mlp txt.
- `cycle/neurons/runs/bf16_relu2_w2_v2_bench.txt` (sha 9934a7…): gfx1151 BF16 W2 timed points,
  S=16 fixed, K=2432/7552, N=5632, T=1/4. MXFP4 routed W2 has no timed point in this file.

## Current path / cost to remove
Per MoE layer (T tokens):
1. Shared BF16 W1 shard -> clamped relu2 -> W2 shard (N=5632, K_s=2432/2432/2304, S block splits,
   optional union skip) -> split tree -> rank reduce ascending f32 -> BF16 `shared_out[t][n]` full N on
   all ranks.
2. Routed MXFP4 W1/W2 (512 experts owned whole 171/171/170) -> D187 inverse-route per token ->
   latent allreduce/norm/up_proj BF16 row-split (rank owns hidden rows r: 1878/1877/1877).
3. Combine: `upd = f32(primary) + f32(extra)`; primary=shared/extra=routed when `reduce_update`
   (official-model 664–667), else primary=routed/extra=shared. Then fused wide-residual write:
   `f32_fma(upd, write_s, f32(x_s)*retention_s)` -> one BF16 store per stream s=0,1,2.
Cost removed: a separate combine kernel (extra launch + T*N BF16 write+read) and any BF16 pre-add
(`bf16(shared+routed)`) that changes bits under cancellation. Combine folds into wide write: +1 BF16
extra load + 1 f32 add per owned (t,n); no extra launch. Shared rank reduce remains 1 barrier/launch.

## Ordering contract (bound)
- Split tree S=1/2/4/8: d175 `reduce_splits` adjacent pair tree `(v0+v1)+(v2+v3)` etc, f32 per split.
- Rank: ascending r0+r1+r2 f32 (`d175::reduce_ranks`, `rank_reduce` kernel: p0+p1+p2), one BF16 RNE.
- Branch combine: exact `d175::wide_write_fused(update=primary, extra=other)`: BF16->f32 both, add once,
  fma with per-stream write/retention f32, one BF16 store. Do **not** pre-round sum to BF16; do **not**
  fuse per-branch fma. Keep `reduce_update` slot order explicit.
- Ownership: shared full N replicated after rank reduce; routed local slice only. Rank r combines its
  own rows [r0,r0+nrows) against shared rows [r0,r0+nrows). Validate and fail closed on misplaced
  shared (wrong offset/width/alias/unreduced rank mask/wrong stride).
- Coexistence: routed skip mask is per routed expert (512 x 224 groups); shared mask is per rank shard
  (76/76/72 of its own 224 shared intermediate groups). Every token/row/stream gets the full shared
  contribution (all 224 shared group sums across 3 rank partials) even when all routed groups are
  skipped or a rank owns zero selected experts. Skipped routed contributes exact signed-zero producing
  the 2-branch add; `-0` shared + `+0` routed -> `+0`, so cannot short-circuit `routed==0`.

## Hypothesis vs rival
- H1: folding f32 add into wide write at rank row ownership is bit-exact vs global dense reference across
  S=1/2/4/8, T=1/2/4/8, uneven 171/171/170 experts and 1878/1877/1877 rows.
- Rival: BF16 pre-add or per-branch fma; split/rank rotation; shared rank partial used un-reduced;
  shared skipped along with routed group; shared sliced at routed ownership offset. All must differ on
  sign/cancellation/signed-zero witnesses or fail validator.

## Discriminating experiment (work/d199, core 11, one job)
Source-bound C++20 host test includes real `d175_layout.hpp` + M `hm_ml5_loader.cpp`:
1. Ownership table (R=1..8): 512 E -> 171/171/170; 5632 N -> 1878/1877/1877; shared blocks 76/76/72.
2. Split/rank ordering sweep S∈{1,2,4,8}, T∈{1,2,4,8}: match scalar contract; witnesses
   `[1,2^-25,-1,2^-25]` (tree 0 vs sequential 2^-25) and rank rotate `p=[1,2^-25,-1]`
   (ascending 0 vs rotated 2^-25). Pinned bits hardcoded after first run.
3. Small full `make_shared_model` (D=64,N=96,K=128,lens 64/32/32) dense+gated S=1..8 -> real
   `run_shared_expert_from_post_write` -> combine ranks -> reconstruct vs global `wide_write_fused`.
4. Production T/S sweep: synthetic shared partials [R][S][T][5632], whole-expert 171/171/170 routes
   top10, rank-slice combine vs global reference; tokens with all experts on one rank; all-routed-skip.
5. Sign witnesses: BF16 pre-add, per-branch fma, signed-zero skipped routed (`shared=-0, routed=+0,
   x=-0` -> pinned +0 vs skipped-extra -0), rank/split cancellation.
6. Misplaced shared controls: offset/routed-width/alias/partial-rank-mask/stride/swap all rejected with
   nonzero error and outputs untouched; valid passes.
7. MXFP4/BF16 + timed/synthetic separation: assert M spec from params.json; routed 512*224 vs shared
   224 group masks; parse bench file K=2432 T=1/4 S=16 gfx1151 timings separately (rank2 K=2304 exact
   unknown); host synthetic timing with explicit warmup/reps, no hardware claim.

## Minimal disproof
If distributed rank-slice combine != global reference bitwise on any (S,T,row), or any outlier witness
fails to distinguish mutant, or validator accepts a misplaced shared branch, H1 is falsified -> keep
separate global combine or fix boundary contract; do not ship fuse.

## Exactness / limits
- Strict IEEE f32 (`-ffp-contract=off -fno-fast-math`), d175 canonical NaN + BF16 RNE.
- MXFP4 routed expert arithmetic is D187's; this lane treats per-round routed slice as opaque BF16 but
  checks ownership/skip provenance counts. Shared is BF16 d175 only.
- Unknowns: real checkpoint shared sparsity rho/s, L2 residency of shared BF16 across reduce->combine,
  rank2 K=2304 timed, actual PCIe/wire barrier latency, FMA denorm mode on gfx1151 (benches gated).

## Next decision / consumer
Return to E: accept `d199_combine.hpp` ordering+validator as the cross-branch contract, hand D187 its
per-token/Latent -> rank row-slice output, and implement fused combine inside wide-write epilogue; if
host witnesses reject any config, fall back to explicit `reduce_ranks` -> BF16 shared -> wide write
already pinned. Hardware protocol: 3 gfx1151 ranks, T=1..8, S=1..8, S=16 timed bench control, mixed
routed skip + -0 witness, compare combined wide write vs split kernels bitwise and elapsed.
