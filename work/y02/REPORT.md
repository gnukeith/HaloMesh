# Y02 REPORT — a second proposal at one high-risk position, frozen before verification

Lane: `work/y02` in this worktree only. Proposer side only: this task ends at the **freeze**
of the proposal set and its correction probabilities. No device, no network, no engine edit,
no build of engine code, no deployment, no approval. Core 13, one job.

## 1. What was built

One extra candidate token at the single riskiest draft position, attached as a **leaf** whose
parent is the row that already produced the target distribution for that position. No second
drafter backbone, no extra drafter row, no extra correction step.

- [y02_second_leaf.hpp](/workspace/HaloMesh/work/y02/y02_second_leaf.hpp)
  — mirrored v8 constants, adapters for the real proposer outputs, `freeze()`, tree-mask
  encoding, row/message/rejected-work bounds, synthetic rank law, causal online scorer.
- [y02_check.cpp](/workspace/HaloMesh/work/y02/y02_check.cpp)
  — 65 checks: shape/index, source-pick differential, freeze invariants, exactness with a
  negative control, target-stream invariance, crossover, held-out online scoring, cost bounds.
- [run.log](/workspace/HaloMesh/work/y02/run.log)
  — full output of the run quoted below.

Command: `g++ -O2 -std=c++20 -Wall -Wextra -o y02_check y02_check.cpp && taskset -c 13 ./y02_check`
Result: `PASS: 65 checks, 0 failures`.

sha256:
```
18834638bc408a8a7bf9ea80892935c7b769fb796c7ec51d34f30e529ed456cb  y02_second_leaf.hpp
3fb6385e43593726f592393482415203eb74a484a821f030ad4c71caf56c4489  y02_check.cpp
6ed9b3f4fbdb3fc99d903933b74ebe3257cdf8c57b37bb15a8046fe51ba5225c  run.log
```

## 2. Where the second candidate comes from, and what it costs

Read from the source, not assumed:

- **DSpine2** re-scores the pass-1 top `kDspine2Pass1TopK=1024` ids against the corrected
  hidden state, AllReduces the scores, and `dspine2_select_token` scans all 1024 **on the
  host** (dspine2.cpp:1996-2035, 323-380). The true runner-up is therefore already on the host
  at every depth: **zero added device work, zero added messages**.
- **DFly2** greedy mode reaches the host only through `logits_local_argmax` +
  `inline_pick_batch`, and `inline_pick_batch` already exchanges all three per-rank
  (score, token) records for every row (collectives.cpp:887-903). So the best *other* per-rank
  winner is free too — but it is a **cross-shard best, not the global runner-up**, and the
  artifact records `exact_runner_up=false`. A second candidate inside the winning shard is
  invisible. Sampled DFly drafting has no host-visible candidate row at all, so the adapter
  declines there.

Cost of one leaf, per sequence per round (structural units, never a time):

| item | delta |
|---|---|
| target verify rows | **+1** |
| drafter rows / drafter collectives | **0 / 0** |
| plan wire words | +8 (7 + 1 for `spec_verify`, engine.cpp:1621) |
| tree mask bytes | **0** — `tree_lo/hi` are already on the wire (engine.cpp:1513/1610/1737) |
| target row-scaled reduction payload | +25,600 elements (102,400 B FP32 / 51,200 B BF16) |
| full-vocab gather for the leaf row | +129,280 elements, **only on a hit** |
| expected wasted leaf rows | `1 - reach * hit` (0.90 at reach 0.5, hit 0.2) |

The competing use of the same target row is one more draft depth, which additionally costs a
whole drafter tail step for the batch: an FP32 reduction of `bs*kHidden` plus an FP32
reduction of `bs*k_cand` plus a 68-byte rank-agreement payload (dspine2.cpp:1985, 1998, 1840).
At `bs=8` that is 40,960 + 8,192 elements against the leaf's zero.

## 3. Exactness, and the restriction that had to be imposed

The leaf **never enters the distributional math**. It only widens "may the verify cursor
advance?", so the emitted token at that position still comes from the mode's own procedure.

| mode | why the law is unchanged |
|---|---|
| Greedy | `greedy_commit_count` (runtime_internal.hpp:1664) emits the target's argmax in both arms |
| OneHot | `verify_one_hot` (runtime_internal.hpp:1636) emits the target's own sample and breaks unless it matches |
| Lossless | `u*q(x1) < p(x1)` then `max(0,p-q)` (forward.cpp:3150-3181) is untouched; the residual sample is only *compared* with x2 |

Measured on a 4-token p/q with 400,000 draws: max |empirical − p| is 0.00120 for native and
0.00120 with the leaf. Advance rate 0.75115 against an analytic 0.75000; hit-given-reject
0.44562 against 0.44444.

**Restriction (necessary, and the negative control proves it).** The alternative must *not* be
used as a second `min(1, residual/q)` acceptance test. x2 is deterministic, not a draw from q,
so the claimed mass does not balance; the same p/q gives max |empirical − p| = **0.25006**.
The exact two-candidate rule would require a *fresh independent sample from q* as the second
candidate, which is a different mechanism with a different cost.

## 4. Cost crossover (synthetic rank laws; no real acceptance anywhere)

Leaf at the last drafted position: `gain_leaf = h^(r-1) (1-h) alpha`,
`gain_extra_draft = h^(K+1)`, so the leaf wins iff `(1-h) alpha > h^2` — **the boundary is the
runner-up capture and the acceptance rate, not the proposal length.** At alpha=0.5 that is
h < 0.5. Break-even delta, where delta = cost(one drafter tail step)/cost(one target row):

| h | break-even delta |
|---|---|
| 0.9 | +15.200 |
| 0.8 | +5.400 |
| 0.7 | +2.267 |
| 0.6 | +0.800 |
| 0.5 | 0.000 |

Since delta is the cost of a *drafter tail step* over a *target row* and is almost certainly
below 1, the leaf is only competitive when the per-position acceptance rate is below roughly
0.6, and only if the runner-up actually captures a large share of the misses. At the
acceptance regime the DSpine2 stopping rule targets (`dspine2_min_cum_prob=0.30`), blocks are
short and h is high, so **this mechanism is most likely incremental there.** It is a
low-acceptance / long-proposal lever.

## 5. Causal online scoring with a held-out boundary

4,000 synthetic rounds, K=4, boundary at 2,000; parameters frozen at the boundary; metrics on
the held-out half only. Law: h rises with the drafter's own margin (0.45..0.95), alpha=0.5.

| arm | tok/round | rows/round | gain | gain per extra row | attach | hit given reach |
|---|---|---|---|---|---|---|
| native single | 2.3425 | 5.000 | — | — | 0.000 | — |
| one more draft row | 2.4200 | 6.000 | 0.0775 | 0.0775 | — | — |
| always leaf, smallest gap | 2.4965 | 6.000 | 0.1540 | 0.1540 | 1.000 | 0.261 |
| always leaf, random position | 2.4510 | 6.000 | 0.1085 | 0.1085 | 1.000 | 0.196 |
| scorer-gated leaf | 2.4790 | 5.809 | 0.1365 | **0.1686** | 0.809 | 0.254 |
| null-signal gated | 2.4700 | 5.763 | 0.1275 | 0.1670 | 0.763 | 0.266 |

Three findings, including a negative one:

1. **The causal position choice is where the value is.** Smallest-gap beats a random position
   by 0.1540 vs 0.1085 gain per extra row, and raises hit-given-reach from 0.196 to 0.261.
2. **The online gate improves row efficiency but lowers absolute tokens** (0.1686 vs 0.1540
   gain per extra row, but 2.4790 vs 2.4965 tokens). Which is better depends on whether the
   576-row budget is binding; with a single sequence it is not, and always-on wins.
3. **Negative result:** an uninformative gate signal reaches 0.1670 gain per extra row against
   the informative gate's 0.1686. In this law the *withhold* decision carries almost no
   information; the *position* decision carries all of it. Do not fund work on the gate
   before the position rule is validated.

A real flaw was found and fixed: with no leaf attached there is no hit observation, so the
scorer deadlocked at zero and never attached. Calibration before the boundary is mandatory.

Also verified: with the gate off, 4,000 rounds reproduce the native round **bit for bit**
(0 mismatches), and the frozen proposals are invariant under a permuted target stream and
order — `freeze()` takes no target argument at all.

## 6. Hand-off to the branch-target task (not done here)

1. The leaf row is appended after the bonus row, so `run.count` becomes K+2 and the verify
   cursor must jump from row r-1 to the leaf row. `tree_lo/tree_hi` carry the single
   (parent, child) edge and are already broadcast, but **nothing consumes them today**.
2. The leaf row must attend to rows `[row_base, row_base+r-1]` and to itself, never to the
   main-path rows r..K. `hm_attention.tree[M]` is a per-row permission mask and a 64-bit global
   mask cannot express a general tree — which is exactly why one leaf is the right scope.
3. Unused leaf rows must roll back their KV. `kSpecBatchRows=576` is shared with drafts
   (`allocate_drafts`, engine.cpp:1723), so leaf rows must be reserved **before** draft
   allocation or they silently shorten other sequences' proposals.
4. The leaf decision must be agreed across ranks. `freeze()` is a pure function, so identical
   proposer outputs give identical freezes, but any online gate state must ride an agreement
   payload the way `dspine2_agree_error_and_payload` already does.

## 7. Limitations and what is unverified

- **No real acceptance rate is known or claimed.** Every acceptance number here is synthetic
  under the stated rank law. `h`, `alpha` and delta are all unmeasured.
- The target-row reduction payload count (5 sites of `rows*kHidden`) is a grep count of
  `reduction.begin` in forward.cpp, not a line-by-line audit of which sites a verify batch hits.
- Byte figures are element counts times 4 or 2; `bf16_mode` chooses per call and was not traced.
- The DFly exact runner-up would need one extra reduction over the k=1366 compact columns.
  Not built, not costed beyond that statement.
- Extending the leaf by one more token would need a correction-step row. Out of scope, and it
  is the point where "no second drafter backbone" stops being true.
- The online scorer's per-margin hit estimates are updated only on rounds where a leaf was
  attached and reached, which is a selection bias inside a bucket.

[Local workflow details omitted.]

Applies to any drafter that exposes more than one candidate per position to the host before
verification (a top-k head with a host merge). It does not apply to a drafter that exposes only
its single pick, or only a sampled pick with no candidate list.

Smallest next step: in `dspine2_draft_batch`, after `dspine2_select_token` returns, call the
freeze over the candidate row already in `dspine2_step_scores_pin` and store `{depth, token}`
in `SeqState`. No kernel, no collective, no plan change. That alone makes the proposal
available; the branch target state is the other task's.
