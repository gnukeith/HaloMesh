# D281 PLAN — join ME16 rank partials -> affine 5632 -> ME14 write -> D262 read

Owner `work/d281`, lock 5 (`flock -x <cycle>/limits/5 taskset -c 5 COMMAND`), one job,
`ulimit -c 0 -f 16384 -v 665600`, `TMPDIR=$PWD`, `PYTHONDONTWRITEBYTECODE=1`.
Strict flags `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`.
Dev CPU only, no HIP/Cargo/network/services/targets/real weights/approvals/commits/delegation.
Evidence level L1 math/ordering + L3 host. Native parity is not claimed.

## 1. Decision

D281 joins the actual in-process ME16 rank-partial reduce (D243 whole-expert W2 rows,
`T=1,8`, `topk=10`, 3 ranks) to the rest of the Mistral FFN path:

1. `ME16` per-rank partial inverse + transport rank sum (`me16::reduce_span`, F32_F32
   ascending `((p0+p1)+p2)`) -> `[T][1536]` latent.
2. affine projection to 5632: `me14::latent_norm` (BF16 [1536] weight, host-double rsqrt)
   -> `me14::up_proj_rows` (BF16 [5632][1536], 1878/1877/1877 rank slices).
3. shared branch: `d199::shared_reduce` on 3 ranks x S split partials (S=1 and S=8,
   where ME14/D199 support it) -> BF16 [T][5632].
4. real ME14 write: per-rank `d199::combine_rank_fused` -> `d175::wide_write_fused`
   (f32 shared+routed, f32 FMA, one BF16 store) -> `[T][3][5632]` streams_out.
5. real D262 read: `d262::read_norm_single` (sigmoid factor BF16 cast, fma mix,
   BF16 mix cast, RMSNorm) + `d262::indep::run` cross-check.

Frozen stage checks: latent word-exact vs the two `Q/me16/d262_input_*.hex` files;
normed/routed_full/shared_out/streams_out word-exact vs real `me14::join` on the same
y_slots with policy `inverse=kRankPartialOrder, latent=kF32`; write exact vs
`d262::fused_write_ref`; read exact vs `d262::indep::run`.

## 2. Falsifiers / negative controls

* rank order: slot order must reproduce 964/1536 and 5746/12288 latent diffs; rotated and
  descending differ; propagate each through affine/shared/write/read and name earliest row.
* wire precision: ME16 BF16_F32, F32_BF16, BF16_BF16 vs baseline F32_F32, separately.
* RMS reduction: D262 `sum_sq_variant` seq vs tree8192, pair, warp512 (+ rsqrt double/float)
  on the joined streams, separately; earliest differing token/row.
* scale: E8M0 weight scale byte mutation changes row+latent first row; scale 255 sets
  oracle err bit 4.
* mask: D187 `build_union_masks` equals independent OR; dropping one live union bit is
  detected; dropping one live group changes the masked W2 row.
* layout: stream-major `[S][T][H]` reinterpretation differs for T=8 (T=1 invariant).
* shared: S=1 and S=8 exact vs ME14; dropping shared changes streams+read; reduce_update
  swap; ME14 default pinned policy (slot+BF16) as the frozen competitor.
* hex replay: parse `d262_input_t{1,8}-k10.hex`, compare latent words and full tail/read.

## 3. Native refusal

Refuse native qualification if any operation is unresolved: wire mode (4 fabric modes
differ), RMSNorm variance reduction order (a real joined diff if observed), device
exp/rsqrt, routed_expert_up_proj GEMM order. Return earliest differing row per unresolved
mode, input contract, and `run.sh` + `--from-hex` replay.

## 4. Artifacts

`d281.cpp`, `run.sh`, `inputs.sha256`, `results.txt`/`results_clang.txt`, `REPORT.md`,
`manifest.sha256`, `time.txt`. Build-only transitive includes hashed and disclosed.
