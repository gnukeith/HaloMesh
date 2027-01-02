# d163 · Competing target-only draw tree vs exact chain

**Decision.** A target-only draw verifier over an arbitrary deterministic trie
is exact and tape-identical to serial native sampling at fixed `(step,emit)`
state; its per-node hit is `P(children)`. It recovers exact-q acceptance exactly
when the drafter is `Q=P|S` (measured `b=0.9619 = top4=0.9619`), beats exact-q
when Q is overconfident (1.30x at R=32) and beats the strongest chain on a
3x cell (`skew_flat8` R63: 5.463 vs 1.403 commits, 3.89x, up to +29.8% step
overhead; R32 4.648 vs 1.403 = 3.31x, +10.4%). It loses to exact-q when Q
really covers 8 modes (`plateau8` 1.98 vs 24.69) or full flat P (`flat_oracleQ`
1.03 vs 32). Branching spends rows; depth is free to a q-distribution chain.
No speed claim; L1 math + L2 sim + L3 host binding, device unmeasured.

## 1. What changed vs V

V verifies a chain: row r accepts draft `d` with `u*q_d < p_d` (forward.cpp
3139-3200 filtered; 2493-2540 sharded unfiltered), then residual draw (`+1`
draw), bonus is one P draw. Target-only tree: build a sorted token trie of
arbitrary deterministic proposals (root + `R-1` nodes = `R` target rows). For
each visited node depth d take **one native draw** with key
`(step+d, emit+d)` (V `sample_row`/`gumbel`/`sample_logits`/greedy tie), emit it;
if it is a child token, descend, else stop (internal miss=correction; leaf=bonus
unconditional). Advance `step+=commits, emit+=commits`. No Q storage, no ratio,
no residual. Visited row = commit; unused = `R-commits`.

Binding copied from V: `mix64`/splitmix64, `filtered_rng`, `sample_logits`
sort key/id + hot/fallback sum, `build_distribution` hot multiply path,
3-shard `split32_extents`, per-token gumbel `splitmix(seed^(counter*K)^rank<<48^t)`
+ float `gumbel_noise`, shard merge tie lower id, verify-local `block_sum`
doubles (shfl 16/8/4/2/1 per warp, then 8 warp sums in the same half tree),
`combine_sharded_softmax_stats`, `select_sharded_owner`, sample/residual scan:
warp Hillis-Steele 1/2/4/8/16, `tile_total` summed k=0..7 sequential, tiles
sequential, hit `inc > local_target`. Precomputed scan == direct kernel loop
0/6000; reordering the tile half sum flips token 255→256 at
`tile_total 1316.59656 vs 1316.59644`; tree vs sequential block_sum bits differ
`0.0032895999 vs 0.0032896006`.

## 2. Exact laws and conditions for total improvement

Let `E(u)` = expected commits from visited node u. Node emits one token always;
child c is entered with prob `P_u(c)`, then emits its subtree:
`E(u)=1+Σ_c P(c)E(c)`, leaf `E=1` (bonus). Chain K=R-1: iid `E=Σ_{0..K}a^k`
with `a=P(top1)` (onehot) or `a=Σ min(P,Q)` (lossless q). Both bonuses are the
last term. Fixed R/1 round: rate `c/(b*r)`, `r=1+h`; 3x needs
`h ≤ c/(3b)-1`. A tree with full w-ary depth D has `E=Σ_{0..D}a_w^k` at rows
`R=1+(w^{D+1}-w)/(w-1)`. Rival exact-q has depth K=R-1 at same `a_q`; it wins
when `a_q≈a_w` (same support = free Q width) — measured `peaked_top4` R32:
q 18.67 vs bfs2 3.73; `plateau8` 24.69 vs 1.98. Tree wins when `a_w≫a_q`
(Q mismatch/undercoverage) or vs onehot when `a_2≫p_top1`:
* recover theorem: `Q=P|S ⇒ Σ_i min(P_i,Q_i)=P(S)=tree root hit`; measured
  0.9619=0.9619. (Proof: `Q_i=P_i/Z≥P_i` on S; zero outside.)
* 3x witness `skew_flat8` (`P` two dominant IDs, Q flat 8): `b=0.2873`,
  top2=0.9624, onehot top1 P≈0.278; R32 best2 4.648 (bfs2 4.639), strongest
  law 1.403 (onehot law1.385) → 3.31x, hmax +10.4%; R63 bfs2 5.463 → 3.89x,
  hmax +29.8%. Q–P gap is what buys it; no drafter P peek used (children are
  Q top-w).
* phase form if only verifier phase f speeds by s with added h:
  `1-f+f/s+h ≤ 1/3`; unchanged overlap assumed, h here whole-step.

## 3. Measured host results (steps unless noted)

**Tape/state parity (serial reference same prefix/counters).** 1024-vocab 120
steps + 129280-vocab 18 (unfiltered 10 steps and 350/450 sim steps):
mode | commits small/full | target draw mism | V-fixed-step key mism | lossless-q tape mism
greedy | 473/75 | 0/0 | 0/0 | 0/0
filt-full | 258/35 | 0/0 | 93/17 | 258/44
filt-top8 | 274/39 | 0/0 | 94/12 | 263/35
unfilt | 282/19 | 0/0 | 82/5 | 253/21
Target draw matches every serial token at both vocabs including tree hits,
misses, EOS/budget; V fixed-step key differs as expected; lossless-q law is exact
but its tape differs (1 accept vs 2 reject draws).

**Order/tie/edge controls.** permuted+reversed proposal list same paths/commits
(mean 2.5962); shorter paths rows 3 mean 1.846 vs rows7 2.596; filtered tie
star2 1.500 vs q 1.750 (law 1.5/1.75); greedy tie target lowest id7, Q top1
id900 chain 1.000, star4 2.000; crafted gumbel float tie at emit0
(`logit1=.236890152`) pick id0 lower; EOS token1 2.167 vs no-EOS 2.746
(stops .378, bonus .194 vs .541); remaining 1/2/3 commits 1.00/1.83/2.56,
waste 7/6.17/5.44 of R8; pre-cancel rows0/commits0; in-flight rows8/commits0/
waste8 (`spec_valid_rows(8,0)=1` is not a commit); disjoint filtered all-fail
tree 1.0 (7 waste, 1 draw) vs chainq 1.0 (2 draws).

**Fixed R comparison** (`results.txt`, full lines incl. waste/bonus/corr/rej/
disc/draws; max |mean-law| 2.56 SE over 133 nonzero-SE cells, 3>2σ).
case (mode filtered=unfiltered) | R | onehot | exact-q | best tree | ratio
peaked_top4 | 32 | 2.60 | 18.67 | best2 3.87 | 0.21x
flat_top4 | 32 | 1.00 | 1.004 | star 1.030 | 1.03x
flat_oracleQ | 32 | 1.00 | 32.00 | star 1.030 | 0.032x
plateau8_trunc | 32 | 1.20 | 24.69 | star 1.983 | 0.080x
skew_flat8 | 16 | 1.385 | 1.403 | best2 3.816 | 2.72x
skew_flat8 | 32 | 1.385 | 1.403 | best2 4.648 | 3.31x
skew_flat8 | 63 | 1.385 | 1.403 | bfs2 5.463 | 3.89x
overconf_sharp | 32 | 2.60 | 2.863 | bfs2 3.733 | 1.30x
unfamiliar_disjoint | 8 | 1.00 | 1.00 | all 1.00 | 1.00x
greedy_spread | 32 | 1.00 | 1.00 | bfs2 5.00 | 5.00x (greedy tie coverage)
Seeded matches law (e.g. plateau q 24.81/24.69, overconf 2.80/2.77, flat oracle
32.0/32.0). Waste/bonus: peaked R32 q waste29.4/bonus0 vs best2 waste28.1/
bonus.45; skew R63 best2 waste57.6/bonus.81/rej.38/disc57.2 vs q waste61.6/
bonus0/draws2.38 (tree5.43 draws, R=63 rows). Return = one commit/token.

## 4. Overhead and missing runtime

Same R rows, same 1 forward/batch; actual V sync differs and is **not**
credited: target gumbel batch needs 1 inline-pick exchange +1 readback; V
sharded q does stats xchg, residual-sum readback+xchg, residual sample xchg,
bonus readback+xchg (3-4); filtered both 1 gather batch (≤20 rows) + host work.
Q storage: filtered `K*N*8` B (K31 N1024=254KB; at 129280=32.1MB/session); q
sharded slab 64*43104*4=11.03MB/rank + per-row stats; trie ~16-24B/node no
vocab factor. Proposal tokens equal R-1; drafter branching extra passes
#internal unmeasured. Draws/step: tree=commits (or R if all node draws batched),
exact-q=commits+corr (~1.0-1.4 extra), onehot=commits. Host expf/logf may
differ 1 ulp from HIP device; tie/scan order mirrored but device kernels for
batched trie + `block_sum` shfl tree not run; no weights/real context, no GPU
sync/launch/TTFT/prefill/concurrency/p99/guard/task-success; no hardware.

## 5. Negative results kept

* depth beats width at equal Q=P|S rows (q/onehot rows/commit lower); tree
  only wins with Q mismatch or vs deterministic top1.
* flat full support: fan needs R-1 branches for tiny coverage; oracle q 32x.
* gumbel scan half-order flip is real (one ulp tile_total changes token);
  naive reordered sum would break tape parity.
* V fixed-step key fails serial tape (93/258 etc); must use `(step+d,emit+d)`
  and `step+=commits`.
* lossless-q tape ≠ serial even with sequential key (residual/accept draw
  budget differs); only law parity.
* periodic repeated proposal tokens can duplicate children: trie merges token
  once, order invariance holds only if identical child token shares subtree.

## 6. Reproduce / artifacts

`./run.sh` (locks core2, ulimit -c0 -f16384 -v665600, TMPDIR=out, sha256 inputs,
g++ -O2 C++20 -ffp-contract=off -fno-fast-math, runs 1.3s, peak RSS 63.9MiB,
exits0 failures=0, byte-identical twice). Files: PLAN.md, d163.cpp, run.sh,
results.txt, inputs.sha256, manifest.sha256, REPORT.md.
Reproduce negative controls in results.txt: crafted half flip line, tape mismatch
0, tie/gumbel/order/EOS/budget/cancel/all-fail checks `CHECKS failures=0`.

## 7. Consumers A and F

A: use balanced trie on medium-entropy spread where top2+≫top1 and Q known only
as ranked candidates (overconfident/underconfident drafter); chain/q when Q is
sharp and full support (peaked), star only for wide root uncertainty; depth from
R and desired 3x h budget. Smallest next: replay 200 real contexts' native
serial draws through a synthetic 2-ary trie, log per-depth child coverage and
`h` (extra drafter passes + draw cost), check 3x hmax before engine wiring.
F: contract table above: one native draw per visited node, key `(step+d,emit+d)`,
canonical sorted child map, leaf bonus/internal miss correction, EOS/budget stop,
cancellation rows0 vs in-flight R rows/0 commits, unused=R-commits, rejected=
child count, discarded=proposed-accepted-rej; seed tape test is the oracle.
