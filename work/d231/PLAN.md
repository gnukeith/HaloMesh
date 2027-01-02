# D231 plan — cost-matched adaptive verification DP (one fork / two-choice / chain)

## Assignment and inputs

Task: execute `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1/dispatch/d231.md`
under the `wave-c.md` / `wave-b.md` / `brief.md` rules, core lock 10, work dir `work/d231`.
Assigned read-only inputs were checked present and hash-verified before use:

- `Q/a149` (U2 4.507 vs D163 best2 4.648 at skew R32; `rival.py`, `results.txt`, `REPORT.md`)
- `Q/d163` (target-only draw tree; fixtures; R32/R63 results; EOS/cancel/budget controls)
- `Q/a154` (serial coordinate / consecutive ordinary draws contract)
- `Q/d179` (V shape caps, dispatch boundary m=65, routing/traversal/barrier/padding counts, draft caps)
- `Q/d197` (single-fork state path bytes, copies, launches; V contiguous rollback)
- `V = ../reference-v8/kernels` (read-only source: `runtime/src/runtime_internal.hpp`,
  `runtime/src/spec.cpp`, `runtime/src/forward.cpp`, `hip/attention.hip`)
- common briefs (`brief.md`, `wave-b.md`, `wave-c.md`, `review policy`, `frontier.md`, `events.md`)

No missing input. No network, hardware, device, model, service, upstream execution, edits to
tracked/global files, commits or approvals. CPU-only synthetic math/simulation (L1+L2);
every `run.sh`/python invocation is serialized with
`flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/10 taskset -c 10`.

## Decision under test

Does the best **cost-matched** schedule among:
(a) chain, (b) two-choice exact-Q law (U2) chain, (c) single-fork (one branch point)
with any fork position / asymmetric tail lengths, and (d) hypothetical tree schedules
within V's attention tree gate (`m<=16` target rows), plus hypothetical R=32/63 branch
comparison, beat the a149/d163 expected-commit reference **4.506584 (U2) vs 4.647719
(best2)** once launch, state-path, Q-storage, draw/correction and delivery costs count?
Can moving the fork position or truncating tails win at equal cost, under stationary and
adversarial depth-dependent target laws, EOS, censored lengths, greedy and sampled cases?

## V shape constraints grounded in source (read-only)

- chain rows per slot `V = min(K+1, kSpecMaxRows=513, ctx_rem, out_rem)`; batch rows
  `kSpecBatchRows=576`; `kSpecMaxDrafts=512` (`spec.cpp:206-213`, `runtime_internal.hpp:110,123-124`).
- learned drafter cap: 8 drafts / 9 rows (S=1) or 7 rows (S>1 full config);
  suffix/external deterministic proposals reach larger R (`runtime_internal.hpp:630-677`).
- tree attention mask only for `p.m<=16` and `n-tree_start<=16` (`hip/attention.hip:385-386`);
  V never wires a tree proposer (`forward.cpp:1357,1404,1446`), so branch schedules are
  hypothetical even at m<=16, and source-unattainable for m>16.
- dispatch boundary `grouped_min=65`: dedup for m<=64, grouped for m>=65
  (`forward.cpp:1530`, `runtime_internal.hpp:1521`); routing/traversal/barrier/padding
  counts reimplemented from d179 source formulas (spread/hot6, S=1 and multi-slot).
- state path: V contiguous journal `40*528*R` B; single-fork exact path journal only
  `min(Smax,128)*40*528` B, private comp `3*24,576` B, page records, no D2D copies
  (`d197` measured base/worst values used to calibrate the count model within a few %).

## Model and cost-matched DP

Target law `P_d` is a conditional distribution over 8 candidate tokens plus EOS at depth
`d` (depth-dependent prefix law covers stationary skew/plateau, miss-prone root, late
pivot, EOS, censored lengths; stationary token identity is included as depth-independent).
Proposal/verification node actions:

- `chain_det`: deterministic one-child chain (target-only draw / onehot), edge weight `P_d(c)`,
  no Q storage, no residual draw.
- `chain_u2`: two-choice exact-Q law `Q=(1/2,1/2)` over top-2 Q ranks, edge weights
  `min(P_d(c_i), 1/2)`, Q IDs storage + residual correction draws.
- `chain_cal`: calibrated exact-Q `Q=P_d|S` over candidate set `S`, edge weights `P_d(c_i)`.
- `fork`: two deterministic children (single fork allowance or tree cap), edge weights
  `P_d(c1), P_d(c2)`, extra branch pass / tree metadata / state path.
- `leaf`: terminal row (bonus/correction), `E=1`.

Expected commits recurrence `E=1+sum_i w_i E_i` (leaf `E=1`) exactly matches D163's
target-only tree law and the exact-Q chain `sum a^j` under stationary laws; ordinary
greedy is the degenerate one-hot `P_d` case with zero RNG draws. Censoring enforces
`scheduled rows <= out_rem` and path depth `< out_rem`.

Cost vector has the eight required dimensions, each with known source counts and explicit
unknown unit weights: age (round, depth, branch passes), proposal (nodes, branch passes),
preparation (Q/trie bytes, journal/comp/page bytes, peak bytes, launches),
communication (MoE collectives, verify exchange/gather rounds, branch rounds),
verification (rows, grouped flag, launches, traversals, LDS barriers, padding),
correction (total/residual draws, rollback/promotion bytes, launches, D2D copies),
delivery (commits, callbacks), cleanup (discarded rows, step launches).
`S(T)` scheduled cost and `V(T)` arrival-weighted outcome cost are kept separate in the
DP because child scheduled costs are paid for the full batch while child outcome costs are
weighted by visit probability. Reference unit weights are arbitrary dimensionless numbers
(no timing claim); crossover thresholds are exact linear inequalities in the unknown
weights and are sweep-verified by rerunning the DP.

## Falsifier

1. If DP optimum disagrees with exhaustive enumeration of all small schedules
   (R<=7/8) under the same weights/token set, the DP is falsified.
2. If no fork position or tail truncation changes the ranking of U2 chain (4.507),
   best2 tree (4.648) and single-fork+U2 once full costs are charged at any feasible
   weight vector, the "cost-matched fork/truncation can beat" hypothesis is falsified
   and the baseline 4.507/4.648 stands.
3. If a retained myopic greedy selector never loses to DP, the greedy-loser requirement
   is falsified.
4. Anchors must reproduce a149/d163 values (U2 R32 = 4.506584, best2 R32 = 4.647719,
   plateau exact-q 24.688, peaked exact-q 18.667, flat_oracle 32, star 1.98296/1.03027).

## Deliverables

`work/d231/dp.py` (executable DP + exhaustive validation + adversarial/EOS/censored/greedy
cases + thresholds), `run.sh` (lock 10, taskset 10, ulimit, sha256 inputs, results),
`results.txt`, `REPORT.md`, `manifest.sha256`, `inputs.sha256`. No timing claim; tested
artifacts returned to coordinator A only.
