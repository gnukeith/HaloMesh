# D231 report: cost-matched DP for chain, two-choice, single-fork and <=16-row tree verification

**Decision for coordinator A.** The reference 4.506584 (U2 chain) vs 4.647719 (D163 best2)
comparison is only an equal-row expected-commit comparison. Once the required cost dimensions
are counted, a **mixed single-fork plus U2 branch schedule** beats both in expected commits
and in reference cost at R=16 (attention tree gate m<=16, hypothetical because V never wires a
tree plan): E=4.737226, C=3.342895 vs U2 chain R16 E=4.426545, C=3.484511 and vs D163 best2
R32 E=4.647719, C=6.334969. At R=32 (source-unattainable branch in V) the same hybrid gives
E=5.257598 raw / 5.253533 at lambda=1, C=5.011379 or 4.993354. Pure target-only single-fork
without U2 loses (R16 E=3.885864, R32 E=4.039661), so the win needs both the one fork and the
two-choice exact-Q branches. Under reference cost weights, truncating tails also beats full
rows: best single-fork is R=11 with fork at depth 8 and two leaf children (E=4.165746,
C=2.727788, E-C=1.437958), above full single R16 (1.394331) and full U2 chain R32 (-0.876592).
These are L1 math and L2 deterministic cost-model results only. No real workload timing,
hardware speed, or qualified engine baseline is claimed.

## Inputs verified at outset

All referenced inputs were present and hash-verified (`inputs.sha256`, 44 files):
Q/a149, Q/d163, Q/a154, Q/d179, Q/d197, V=`../reference-v8/kernels` source files
(`runtime_internal.hpp`, `spec.cpp`, `forward.cpp`, `hip/attention.hip`), and common briefs
(`review policy`, `frontier.md`, `brief.md`, `wave-b.md`, `wave-c.md`, `events.md`,
`dispatch/d231.md`). No missing input. No network, hardware, device, model, service, upstream
execution, tracked/global edits, commits or approvals. Work only in `work/d231`, core lock 10.

## V shape constraints used

- chain rows per slot `V=min(K+1,kSpecMaxRows=513,ctx_rem,out_rem)`, batch `kSpecBatchRows=576`,
  `kSpecMaxDrafts=512`; learned drafter <=9 rows (S=1) or 7 (S>1 full config); suffix/external
  deterministic proposals reach larger R (`spec.cpp:206-213`, `runtime_internal.hpp:110,123-124,630-677`).
- attention tree mask only for `p.m<=16` and `n-tree_start<=16` (`hip/attention.hip:385-386`);
  V passes `pa.tree=nullptr` on every path (`forward.cpp:1357,1404,1446`), so branch schedules
  are hypothetical even at m<=16 and source-unattainable for m>16.
- dispatch flips at `grouped_min=65` (`forward.cpp:1530`). Routing/traversal/LDS/padding counts
  reimplemented from d179 source formulas and reproduce the published anchors exactly
  (spread m=32 193/633, m=63 379/1243, m=64 385/1261, m=65 386/545101/5754, m=126 386/545101/5388;
  hot6 m=32 7/375, m=64 7/739, m=65 32/49501/90, m=126 50/74701/12).
- first unattainable requested shapes: S=1 R32 branch; S=1 R32 learned (<=9 rows);
  S=4 R32 suffix under default `spec_max_active=3` (17 rows); S=8 R73 (584>576 rows).
  For S>1, total rows m=S*R must also be <=16 for the attention tree gate, so S=1 R16 is the
  only kernel-legal branch shape in the requested grid.

## Executable model

`dp.py` implements:
- depth-dependent conditional target law over 8 candidate tokens + EOS + outside mass, with
  independent fixtures matching a149/d163 exactly;
- node actions `chain_det` (target-only/onehot), `chain_u2` (Q=(1/2,1/2) over top-2 candidates),
  `chain_q` (exact-Q with the actual frozen Q law, overlap `sum min(P,Q)`), `fork` (two
  deterministic children for single-fork, or wide/binary tree <=16 rows), and `leaf`;
- exact expected commits recurrence `E=1+sum w_i E_i`, censored output length `L` (scheduled
  rows <=L and path depth <L), EOS termination (EOS mass removed from continuation, commit
  still counted once), and ordinary greedy as the degenerate one-hot target with zero draws;
- cost vector over all eight required dimensions: age (round/depth/branch passes), proposal
  (nodes/branch passes), preparation (Q/trie bytes, journal/comp/page bytes, peak bytes,
  launches), communication (MoE collectives, verify exchange/gather rounds, branch rounds),
  verification (rows, grouped flag, launches, traversals, LDS barriers, padding), correction
  (total/residual draws, rollback/promotion bytes, launches, D2D copies), delivery (tokens,
  callbacks), cleanup (rows, step launches). State-path bytes/launches are calibrated to d197
  base and worst points within about 2 percent (V contiguous formula vs new fork path), and
  multi-fork state scaling beyond B=1 is an explicit unknown.
- `solve_chain` and `solve_single_fork` are exact scalar DP for fixed lambda and fixed row
  count in filtered mode (q bytes additive per node; other scheduled terms depend only on
  fixed shape features). `solve_lambda` is the general fixed-lambda frontier DP for
  chain/single/tree, exact via dominance in `(m=E-lambda*V_outcome, feat)` and root exact
  cost. Cost-matched comparisons use lambda=1 with reference weights scaled by 1/20
  (arbitrary dimensionless units, not timing) plus per-metric crossover thresholds.
- unfiltered mode's sharded-slab flag and comm-round flag are not included in scalar action
  choice inside `solve_chain/solve_single_fork`; main results use filtered mode. This is a
  stated gap, not a qualified result.

## Exact anchors and exhaustive validation

Anchors reproduced with exact rationals:
- skew p0=0.278175, p1=0.684200, top2=0.962375, overlap=0.287338, U2 R32=4.506584,
  raw Q=1.403190, rank2=3.166544, D163 best2 R32=4.647719 (BFS2 queue variant 4.639308).
- plateau8 exact-Q=24.688050, star31=1.982964 (top8 star8=1.982569), peaked exact-Q=18.667400,
  overconf exact-Q=2.863060, flat_oracle exact-Q=32.0, star31=1.030273.
- `EXHAUSTIVE checks=17 failures=0`: all small schedules up to R=4..6 enumerated over
  chain/single/tree in qrank and oracle modes, lambda in {0,0.1,1}, skew/miss-prone/late-pivot,
  and exact objective matched DP in every case. 17 checks include 2304 single-fork shapes at R6.

## Main skew results (reference weights, S=1, filtered, spread)

| schedule | E | C_ref | E-C | notes |
|---|---:|---:|---:|---|
| U2 chain R16 | 4.426545 | 3.484511 | 0.942034 | B=0, H=16, n_u2=15 |
| U2 chain R32 | 4.506584 | 5.383176 | -0.876592 | raw 4.507 anchor |
| D163 best2 R16 | 3.816084 | 3.894077 | -0.077993 | B=7, H=5 |
| D163 best2 R32 | 4.647719 | 6.334969 | -1.687250 | B=15, H=6, raw 4.648 anchor |
| single-fork+U2 R16 | 4.737226 | 3.342895 | 1.394331 | forkC=0, l=(6,9), tokens (0,1) |
| single-fork+U2 R32 | 5.257598 (raw) / 5.253533 (lam1) | 5.011379 / 4.993354 | 0.246220 | forkC=0, l=(14,17)/(15,16) |
| single-fork+U2 truncated R11 | 4.165746 | 2.727788 | 1.437958 | forkC=8, l=(1,1), leaves |
| V max chain R513 | 4.508058 | 49.8877 | -45.38 | 0.0015 commits over R32 for huge cost |

Pure target-only single-fork (no U2) gives E=3.885864 at R16 and 4.039661 at R32, so it loses
to U2 chain; the hybrid fork+U2 is the winner. Dimension cost deltas for single-fork+U2 R16
minus U2 chain R16: age +0.0220, proposal +0.0250, preparation -0.1330, communication +0.0050,
verification 0.0000, correction -0.0622, delivery +0.0016, cleanup 0.0000. The fork wins the
reference cost comparison mostly because the d197 single-fork state path is cheaper than the
V contiguous rollback path; it also wins raw E at equal rows. At R32 deltas are age +0.0180,
proposal +0.0250, preparation -0.3260, communication +0.0050, verification 0, correction
-0.0975, delivery +0.0038, cleanup 0.

Fork position sweep: at R16 and R32, best fork depth is C=0 for both lambda=0 and lambda=1
(R32 lam1 top: C=0 obj 0.26018, C=1 0.10121, C=2 -0.02932). Moving the fork deeper only wins
when tails are truncated: best R11 uses C=8. Under late pivot, optimal qrank fork depth tracks
the pivot: D=2->C=2, D=4->C=4, D=8->C=8, D=16->C=16, D=31->C=29 (max C for R32).

Cost-budget DP (max E with C<=B, reference weights): B=2.0 -> chain R3 E=2.383731 C=1.935405;
B=3.0 -> single R12 C0 E=4.345609 C=2.926890; B=4.0 -> single R22 C0 E=5.040886 C=3.959100;
B=6.0 -> single R32 raw E=5.257598 C=5.011379. Tail truncation saves large verification and
preparation cost at small E loss; e.g. V cap R513 costs 49.89 vs R32 5.38 for +0.0015 E.

## Executable crossover thresholds (reference weights, lambda=1)

Linear tie condition: `E_A - E_B = sum_k (count_A[k]-count_B[k]) * w[k]`. Thresholds below vary
one weight with all others at reference; all are in commits per unit count.

- single-fork+U2 R32 vs U2 chain R32: dE=+0.751014, dC_ref=-0.371798, E/C ratio 1.2532.
  tie w[prep_page_bytes]=3.37e-05 (ref 5e-07), w[prep_trie_bytes]=0.001811 (ref 5e-07),
  w[prep_launches]=1.1278, w[comm_branch]=1.1278, w[age_branch]=1.1478, w[prop_branch]=1.1478,
  w[deliv_tokens]=1.5001, w[corr_draws]=1.6280. Fixed-overhead F*=-7.61 (single wins for all F>=0).
- single-fork+U2 R16 vs U2 chain R16: dE=+0.310680, dC_ref=-0.141616, E/C ratio 1.1155.
  tie w[prep_page_bytes]=2.36e-05, w[prep_trie_bytes]=0.001508, w[prep_launches]=0.45730,
  w[comm_branch]=0.45730, w[age_branch]=0.47730, w[prop_branch]=0.47730, w[deliv_tokens]=1.4608,
  w[corr_draws]=3.6235. Fixed-overhead F*=-5.50 (single wins for all F>=0).
  Solver re-runs flip at w[prop_branch]=0.477297 and w[prep_trie_bytes]=0.001508, matching
  the analytic pair ties; fixed-pair checks at +/-1e-6 give +/-1e-6 objective difference.
- single-fork+U2 R16 vs D163 best2 R32: dE=+0.089507, dC_ref=-2.992074, E/C ratio 1.9316.
  tie w[prep_journal_bytes]=3.70e-05, w[prep_q_bytes]=0.02963, w[age_depth]=0.77090,
  w[corr_draws]=3.5023, w[corr_residual_draws]=3.8983, w[deliv_tokens]=34.4334.
  Fixed-overhead F*=-161.70 (single R16 wins for all F>=0 under reference weights).
- single-fork+U2 R32 vs D163 best2 R32: dE=+0.609879, dC_ref=-1.323591, E/C ratio 1.4300.
  tie w[prep_journal_bytes]=8.13e-06, w[prep_q_bytes]=0.008334, w[age_depth]=0.16162,
  w[corr_draws]=1.2505, w[corr_residual_draws]=2.0609, w[deliv_tokens]=3.1752.
- truncated single-fork R11 vs U2 chain R32: dE=-0.340838, dC_ref=-2.655389, E/C ratio 1.8242.
  Fixed-overhead crossover F*=29.7265: truncated R11 has higher commits per cost when fixed
  per-step overhead F<29.73, while U2 chain R32 wins raw E and wins rate for F>29.73.

A should replace reference weights with measured per-metric costs; the linear formulas and
`sweep_weight_flip` in `dp.py` are the executable thresholds.

## Adversarial, EOS, censored, greedy and negative cases

- miss_prone_root (root top2 mass 0.10, deep token1 mass 0.9): qrank R8 single-fork E=3.50694
  C=2.5139 obj=0.9930 vs chain E=2.86013 C=2.5352 obj=0.3249; oracle chain R8 E=5.43448.
  Truncation sweep qrank single: R4 obj=0.6019, R8 0.9930, R12 0.6794, R16 0.3129, so R8 is
  optimal; tail beyond R8 wastes rows.
- late_pivot D={1,2,4,8,16,31} qrank R32 fork depths track D as above; minimax single-fork
  over D gives worst objective -1.170 and worst E=3.795 invariant across D (U2 pair covers
  both tokens symmetrically), while oracle best-response reaches E up to 16.13.
- adv_plateau_Qtop2 (P uniform8, Q uniform top2): chain E=1.3333; <=16-row tree DP finds a
  wide root fork with 8 leaf children at R9: E=2.0, C=2.5149, obj=0.5149 at lambda=0 and
  -0.5149 at lambda=1. It beats chain raw E by 50 percent at similar cost (chain R8 C=2.5194).
- EOS: skew eos=0.1 R16 single E=4.08731 vs chain 3.96527; eos=0.3 single E=3.05613 at
  forkC=13 vs chain 3.05880; miss_prone_root eos=0.1 R16 single E=3.39592 vs chain 2.84595.
  EOS-aware schedule at skew eos=0.1 R16 has objective 0.76754 vs no-EOS schedule under EOS
  0.76659, obj gain 0.00095 (no-EOS schedule has E=4.10451 but higher cost C=3.33792).
- Censored lengths: L=1,2,4,8 allow only chain (single fork needs >=3 rows and fork gate);
  E=1.0,1.77818,2.85496,3.90187. At L=8 optimal R8 chain C=2.5378 vs uncensored R32 C=5.3832,
  wasted-row cost delta 2.8454.
- Ordinary greedy: token1-path oracle chain R16 E=16.0 C=3.5264 with corr_draws=0; qrank
  token1 path chain E=2.0 (U2 cap 0.5) and single E=2.9922; greedy pivot D=4 qrank R16
  single E=6.9688 forkC=4 vs chain 5.9995, oracle chain E=16.0. Sampled skew R16 is
  chain 4.42655 / single 4.73723, clearly distinct from greedy path counts.
- Greedy selector loser (retained, strict dominance): skew qrank single R10 lambda=1.
  Greedy E=4.061002 C=2.650206 obj=1.410795 with fork at d6 (one leaf + one chain);
  DP E=4.068167 C=2.632849 obj=1.435318 with fork at d7 (two leaves). DP dominates:
  dE=+0.007166, dC=-0.017357, dobj=+0.024523.
- Negative results kept: pure target-only single-fork loses to U2 chain; D163 best2 R16
  (E=3.816084) loses to U2 chain R16 (E=4.426545); EOS-aware schedule can have slightly lower
  E than a no-EOS schedule while winning cost-matched objective; R513 chain gives negligible
  E gain for 9x cost; branch schedules at R>16 and multi-fork state path costs are not V-legal
  or not established by d197.

## Gaps and explicit unknowns

- No real timing, bandwidth, launch latency, sync, device kernel or native weight measurement.
  All weights are arbitrary reference units; A must substitute measured costs or use the
  linear threshold formulas.
- Single-fork+U2 requires both a tree plan (V passes `pa.tree=nullptr` and only the attention
  kernel has an m<=16 tree mask) and a proposal-policy change from frozen Q to U2; a149 notes
  U2 is ineligible for unchanged V seed replay. This schedule is not wired in V.
- Fork state path cost is calibrated from d197 single-fork base/worst; multi-fork B>1 scaling
  is an explicit unknown, so tree DP cost beyond B=1 is approximate in that dimension.
- Unfiltered sharded-Q mode is not optimized inside scalar action choice; main results are
  filtered. Q storage for dense filtered Q uses K*N*8; unfiltered slab uses 11,034,624 B/rank.
- EOS is modeled as target termination with no proposed EOS child; ordinary greedy is modeled
  as one-hot target with zero RNG draws; mixed target-only/exact-Q at fork node plus branches
  is a modeled verifier design, not an implemented V path.
- Attention tree m<=16 gate applies to total target rows m=S*R; S>1 branch shapes in the
  requested grid exceed it. Verification LDS for m<17 is outside d179's modeled domain and is
  set to 0 in routing counts (explicit unknown for tiny-row verification cost).

## Reproduce and artifacts

```
cd work/d231 && ./run.sh
```
`run.sh` sets `ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, TMPDIR=$PWD, verifies
`inputs.sha256` before and after from the review root, runs `python3 dp.py` under
`flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/10 taskset -c 10`, writes
`results.txt`, removes `__pycache__`. Artifacts: PLAN.md, REPORT.md, dp.py, run.sh,
results.txt, inputs.sha256, manifest.sha256. Peak process RSS and runtime are dev-harness
costs only, not inference speed. No files outside `work/d231` retained.

**Named next consumer:** coordinator A. Next test: supply measured per-metric unit costs from
authorized native runs (age, proposal branch pass, preparation bytes/launches, communication
rounds, verification row/dispatch, correction draws/state bytes, delivery, cleanup) and check
the linear crossover thresholds; then, only with separate authorization and independent paired
review, test a single-fork+U2 or truncated-tail shadow arm at m<=16 with native logits and
full parity/replay checks before any engine wiring.
