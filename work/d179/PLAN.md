# PLAN d179 — A/D independent cost engineering for R32/R63 branch vs chain

Destination: `work/d179` only. Lock/core: `flock -x cycle/limits/4 taskset -c 4`.
Inputs read only: `V=reference-v8/kernels`, `cycle/compare-v1/{d163,ma8,md2,mb2}`,
`cycle/pinned/q06`. No network, no model, no hardware, no services, no upstream code
execution, no edits outside `work/d179`, no commit. Evidence level target: L1 math +
L2 deterministic host simulation. No throughput or hardware-speed claim.

## 1. Decision and current production path
Test whether R32/R63 tree ("branch") and linear-chain verifier rows are cost-equivalent
at fixed target row count. In V they are not, because target cost is a function of the
whole batch shape and routing, not only R:

1. **Plan width.** A slot's verify rows are `V=min(K+1,513,ctx_rem,out_rem)`
   (`spec.cpp:202-217`). Learned DSpine2 produces at most `dspine2_k <= 8` drafts
   (`runtime_internal.hpp:71-86,102`; `spec.cpp:1178-1181`), so learned rows are <=9.
   Suffix/external deterministic proposals can reach 128 drafts by default
   (`suffix_limit=128`, `runtime_internal.hpp:1515`) subject to `draft_cap`.
   `draft_cap` returns 512 for `active<=1`, uses `spec_multi_k=2` and
   `spec_max_active=3` for multi-slot learned proposals, and caps non-backed-off
   suffix proposals at 16 when `active>spec_max_active`
   (`runtime_internal.hpp:630-677,1520-1521`). Multi-slot total verify rows are capped
   at `kSpecBatchRows=576` (`runtime_internal.hpp:110`; `engine.cpp:1620-1622,1710-1723`).
2. **Dispatch boundary.** `do_ffn` uses the grouped prefill MoE path when
   `slice.original >= grouped_min` (default 65; `forward.cpp:1530`), else the decode
   dedup/persistent path (`forward.cpp:1565-1620`). The threshold is on total batch rows
   for decode verification, not per slot. `grouped_min` is configurable 17..4096
   (`engine.cpp:1171`), default 65 (`runtime_internal.hpp:1521`).
3. **Native routing.** V has 384 routed experts, top-6 per row, 1 shared expert
   (`runtime_internal.hpp:50-53`). Gate weights are row-sharded 128 logits/rank then
   all-gathered; expert weights are intermediate-channel sharded across all ranks, so
   every rank executes the identical full route histogram and expert tile set
   (`loader.cpp:442-460,601-639`; `forward.cpp:1510-1564`). There is no expert-parallel
   route-to-rank partition in V.
   - Decode path (`m<=64`): dedup schedule groups all jobs by expert and reads each
     active expert weight once per projection, including a 64-job expert
     (`linear.hip:1935-2240,2360-2520`).
   - Grouped path (`m>=65`): `expert_rows(m,384)` selects row tile 16 for all verify
     batches `m<=576` (`grouped.hpp:107-110`), and each expert tile fetches/stages its
     weights independently in stock V. q06 candidate chains up to 2 padded tiles of the
     same expert to share weight staging (`cycle/pinned/q06/candidate/hip/linear.hip:1459,
     1925-1947`; `grouped.hpp` chain helpers), adding chain-entry activation/barrier work.
4. **Synchronization.** Stock grouped path launches schedule/quant/four projections and
   route/scatter kernels; decode path launches route/schedule/quant/projections/reduce.
   q06 shares weight panels but adds `sync_lds()` barriers per chain entry. Rollback cost
   is `count-valid_rows` rows plus compressor/page/history restore (`forward.cpp:3240-3295`);
   adaptive debt is `observe()`/`draft_cap()` (`runtime_internal.hpp:630-677`).
5. **Branch feasibility.** V's attention kernel accepts an optional tree mask only when
   `p.m<=16` and `p.n-p.tree_start<=16` (`attention.hip:385-386`), and V's target forward
   passes `pa.tree=nullptr` on all paths (`forward.cpp:1357,1404,1446`). Plan rows for a
   slot are one linear chain (`engine.cpp:1879-1925`). A multi-child R32/R63 branch tree
   is therefore unattainable in V without new plan/kernel/proposer work, not a width-tweak.

## 2. Work to build (not engine edits)
A standalone deterministic C++20 host executable `d179.cpp` implementing:

- Exact source constants and row-limit gates; source-feasibility annotations for chain
  (learned vs suffix/seed) and branch at R in {32,63}, S in {1,2,4,8}.
- Deterministic route histograms (spread, seeded-uniform, hot6, clustered) over 384
  experts/top-6 and draft 128/top-3. Counters: active experts, max load, expert tiles
  (capacity 16), stock/q06 chains, padded job slots, shared-expert tiles/chains,
  full-expert weight traversals and K-group fetches (344 per traverse), rank equality.
- Dispatch/routing tables for every requested (S,R) and route pattern, comparing decode
  dedup vs grouped stock vs grouped q06, including exact `m=64` vs `m=65` boundary.
- Production-shape scheduler simulation of `spec_verify_plan`, `allocate_drafts`,
  `draft_cap`, `observe`, `spec_valid_rows`, row packing, all-miss debt and VPP
  (alternative verified-prefix packing): causal next width `min(R, prev_verified+1)`
  (the already-verified prefix plus one continuation probe), packed under the same
  576-row cap; no recovery is possible from a width-1 arm without the +1 probe. Cold-draft
  scenario includes
  learned DSpine2 rows `8*S`, 3 stages, 2 spine hops, pass-1 sync/allgather, tail depth
  syncs, and the source caps that prevent R32/R63 learned cold drafting.
- Row/dependency/padding counters: planned target rows, root rows, draft-dependent rows
  (`R-1` per chain/tree), chain depth vs binary-tree minimum depth/internal nodes,
  commits, unused rows, rollback rows, expert padding.
- Synchronization counters with explicit scope: host MoE collectives per layer/step,
  signed kernel launches, grouped per-CTA LDS barriers (stock vs q06), decode schedule/
  dedup LDS barriers, draft pass-1/tail/exchange rounds.
- Symbolic elapsed-time thresholds, never absolute throughput: q06 break-even
  weight-vs-barrier cost ratio; hot6-vs-spread fixed-overhead ratio; dispatch-boundary
  equivalence threshold; VPP per-committed-token threshold; cold-draft payback threshold;
  and `c/(b*r)` 3x overhead ceilings `hmax=c/(3b)-1` per production shape.

## 3. Hypothesis, rival, and falsifiers
- Hypothesis H: equal R does not imply equal cost because dispatch, expert tile/chains,
  sync, padding, S-dependent draft caps, acceptance/debt and branch reachability change
  counts per committed token.
- Rival R: R rows cost R times a constant row unit and branch/chain are interchangeable
  once row count is equal.
- Falsifiers (must fail if model/claims wrong): a case where equal-R spread/hot6 shapes
  have identical expert traversals and barriers; q06 changing decode-path counts or
  spread grouped counts with no duplicate expert tiles; rank histogram differing across
  ranks 0/1/2 for identical routes; all-miss committing 0 in V; V accepting an R32 tree
  or learned R32 chain; `spec_valid_rows` returning anything other than 1 on all-miss
  rollback; q06 beating stock when its added barrier cost exceeds saved fetch cost.

## 4. Exactness and negative controls
No weights, sampling law, or target distribution are simulated. Route histograms and
survival schedules are explicit deterministic counterexample inputs, not model laws.
The executable must pass built-in checks and discriminating negative controls:
1. Blind width-equivalence model (cost ∝ rows only) is contradicted by dispatch/routing
   counts at equal R.
2. Ignoring concentration predicts equal grouped cost for spread vs hot6; actual
   tile/chain/padding counts differ.
3. Naive expert-parallel rank assignment predicts rank imbalance; source-shaped V
   model must show identical rank counts (ratio 1).
4. q06-is-always-faster check: q06 must be identical on decode path, neutral when no
   expert has >=17 jobs, and winning/losing by weight-vs-barrier threshold in hot cases.
5. Debt sequence: S=1 production never backs off (draft_cap early return), S=2/4/8
   backs off after 3 misses and probes every 4 zero-draft steps; VPP shrinks immediately.
6. Cold draft caps: S=1 DSpine2 rows=8 with <=8 drafts; S=4/8 default no learned drafts;
   hybrid rows <=16, so R32/R63 cold learned chain is unattainable.
7. Branch gate: tree mask m>16 or null pa.tree rejects R32/R63 branch; mark unattainable.
8. Threshold sign test: two synthetic unit-cost regimes must flip q06 win/lose and
   VPP/production per-token verdicts without changing counts.

## 5. Conditional total improvement and counterargument
A scheduler/shape wins per committed token only if
`T_candidate/T_baseline < commits_candidate/commits_baseline`; for 3x it requires
`T_candidate/T_baseline < c/(3b)` (fixed overlap not assumed). Changing width/dispatch
can add fixed overhead/padding/barriers/synchronization; q06's fetch reduction can be
offset by extra barriers; VPP's row removal can lose accepted commits and can cross the
dispatch threshold downward into a different path. Branching can reduce dependency depth
but is not actually supported at R32/R63 and needs extra proposer/tree-mask work.

## 6. Minimal disproof
A single executable run whose check list includes: (a) row-limit rejection of unattainable
shapes, (b) unequal production counters for equal-R branch/chain or route patterns,
(c) q06 path-specific effect with barrier reversal, (d) all-miss commit/rollback/debt
trace, (e) negative-control failure messages for blind/EP models. Any failed assertion
voids the result.

## 7. Future isolated hardware protocol (not run here)
After independent review and separate authorization: fixed pinned V vs reviewed shape
candidate on separate dev build, same model/native weights/guards, S=1,2,4,8 at 409600
contexts; interleave cold/warm/queued; measure complete step elapsed time, target rows,
per-expert traversal counts from device counters, collectives/syncs, TTFT, decode,
slowest stream, ITL p99, exact greedy/sampled parity and verified task success. Gate
hardware changes on elapsed complete matched work only.

## 8. Retention and fallback
Retain source, executable, results, checksums and report in `work/d179`. No engine code
is changed; fallback is unchanged V. q06 remains an input comparison, not deployed.
