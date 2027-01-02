# Y02 PLAN — one extra leaf at the riskiest draft position

Scope: proposer side only. Owns `work/y02` in this worktree. Ends at the **freeze** of the
proposal set and its correction probabilities. Branch target state (tree-aware attention, KV
rollback of an unused branch row, plan/row wiring) belongs to another task. No device, no
network, no build of engine code, no deployment, no approval.

## 1. Current full path / cost (read from source, not assumed)

Draft → verify round for one sequence (reference-v8/kernels):

1. DSpine2 `dspine2_draft_batch` (dspine2.cpp:1746-2085): one padded block of
   `kDspine2Block=8` rows per session, `kDspine2Slots=16` sessions. Pass 1 = local top
   `kDspine2Pass1TopK=1024` per row, D2H, 3-rank AllGather, `dspine2_merge_topk` →
   `dspine2_merged_ids_pin/_vals_pin`. Depth 0 selects straight from pass 1
   (dspine2.cpp:1850). Depths 1..K-1 re-score **the same 1024 ids** against the corrected
   hidden state and AllReduce the scores (dspine2.cpp:1996-2033), then
   `dspine2_select_token` scans all `k_cand` **on the host** (dspine2.cpp:323-380).
2. DFly2 `dfly_draft_batch` (spec.cpp:846-942): one `backbone` (3 layers) for all
   `kDflyRows=6` rows/slot; greedy mode builds a native shortlist of
   `k = min(head.rows, (e.shortlist+2)/3) = min(43104, 1366) = 1366` ids per noise row
   (spec.cpp:851-862); each depth runs `correct_depth` then a compact head over those ids
   and only the **per-rank local argmax** (token, score) reaches the host
   (`logits_local_argmax` + `readback_args` + `inline_pick_batch`, spec.cpp:894-903).
3. Verify (forward.cpp:3047-3230): `V = min(K+1, kSpecMaxRows=513, ctx_rem, out_rem)` rows
   per sequence; `V-1` draft rows plus one bonus row. Modes: `Greedy`,
   `OneHot` (deterministic draft, sampled target), `Lossless` (sampled draft, sampled
   target). Row budget for a multi-sequence batch is `kSpecBatchRows=576`, and
   `allocate_drafts` hands that same budget to drafts (engine.cpp:1723).

Work this task removes: **nothing** on the hot path. It adds an optional *zero-drafter-cost*
second candidate at one position, and asks whether that beats the only other legal use of the
same target row (one more draft depth).

## 2. Mechanism

At the single riskiest draft position r (smallest drafter score gap between its own pick and
its own best alternative), attach **one** alternative token x2 as a leaf whose parent is row
r-1. No second drafter backbone, no extra drafter row, no extra correction step:

- DSpine2: x2 = true runner-up of the already-AllReduced corrected scores. **Zero added
  device work, zero added messages** — the host already scans all 1024 candidates.
- DFly2: x2 = best *non-primary* per-rank winner already on the host from
  `inline_pick_batch`. Zero added work, but it is a cross-shard best, not the global
  runner-up (recorded as `exact_runner_up=false`). The exact runner-up would need one
  extra reduction over the k=1366 compact columns; that is the only variant with added
  device work and it is out of scope here.

Value: if the shared prefix r-1 is accepted and the target's token at r is x2, the cursor
moves onto the leaf row and emits **+1 token** (x2 plus the bonus from the leaf row's own
target logits). Cost: exactly **+1 target row**, taken from the same 576-row budget as
drafts, plus the leaf row's rejected work whenever the leaf is not taken.

## 3. Assumptions

A1. One leaf only. The plan already carries a 64-bit tree mask (`StepPlan::tree_lo/hi`,
runtime_internal.hpp:852, already on the wire at engine.cpp:1513/1610/1737) and **nothing
consumes it**. A 64-bit mask cannot express a general tree (per-row permission masks would be
needed) but can encode exactly one (parent, child) edge. The "one high-risk position"
constraint and the existing wire format agree.
A2. The alternative never enters the distributional math. It only widens the "may the cursor
advance?" predicate, so the emitted token at row r is still produced by the mode's own exact
procedure (argmax / target sample / residual sample).
A3. Real acceptance is unknown. Every number here is under a **stated synthetic rank law**,
never a measurement.
A4. δ = cost(one drafter tail step) / cost(one target row) is unknown and unmeasured. It only
enters as a sensitivity parameter.

## 4. Conditional end-to-end opportunity and counterargument

Opportunity: a leaf costs no drafter work at all, while the competing use of the same target
row (one more draft) costs a full drafter tail step (row-scaled FP32 AllReduce of
`bs*kHidden`, plus an FP32 AllReduce of `bs*k_cand` scores, plus host select and a rank
agreement payload). So the leaf is preferred whenever
`gain_leaf * (1 + δ) > gain_extra_draft`.

Counterargument (the reason this may be incremental): the leaf's gain is
`P(reach r-1) * P(target = x2 | reach)`, i.e. it needs a *miss* that lands exactly on the
runner-up. An extra draft's gain is `P(reach K+1)`. With per-position hit rate h and
runner-up capture α, `gain_leaf = h^{r-1}(1-h)α` and `gain_extra = h^{K+1}`. For short
proposals and high acceptance the leaf loses outright (h=0.8, r=K, α≤1 ⇒
`0.2α < 0.64`). The mechanism is a **low-acceptance / long-proposal lever**, and only if the
drafter's own margin actually predicts where the target lands.

## 5. Minimal disproof

A single-token-per-round gain that is negative after the row budget is charged. Concretely:
on the crossover table, if for the acceptance regime the operator actually runs
(h from the DSpine2 `min_cum_prob=0.30` stopping rule, i.e. short blocks) the leaf's
predicted gain is below the extra draft's gain even at δ=0, the mechanism is dead. Second
disproof: if the drafter's margin carries no information about the target's rank (null
control), the position choice is worthless and only the δ saving survives.

## 6. Exactness

- Greedy: pure argmax comparison; the emitted token at row r is the target's argmax in both
  arms. Law unchanged.
- OneHot: `verify_one_hot` (runtime_internal.hpp:1636-1647) emits the target's own sample
  and breaks unless it matches; matching x2 only continues. Law unchanged.
- Lossless: `u*q(x1) < p(x1)` then residual `max(0,p-q)` (forward.cpp:3145-3181) is
  untouched; the residual sample is compared against x2 as a *predictor*. Law unchanged.
- **Restriction**: x2 must **not** be used as a second `min(1, residual/q)` acceptance test.
  x2 is deterministic, not a draw from q, so the claimed mass does not balance. Proof and a
  numeric counterexample are in the artifact. This is the explicit applicability restriction.

## 7. Independent validation

`y02_check` is a host-only differential against the transcribed v8 rules: the DSpine2 pick
must equal the source's (score desc, id asc) argmax over the padded candidate row; the DFly
pick must equal the argmax over the three per-rank winners; row/parent/leaf indices and the
tree mask must satisfy the capacity and injectivity invariants; the freeze must be
bit-identical under an arbitrary permutation of the target stream (no post-hoc selection);
the exactness tests must pass for the predictor rule and fail for the naive rule.

## 8. Future isolated hardware protocol (not executed here)

On the dev machine only, with a real drafter+target pair and one sequence: measure (a) the
emitted-token count per round for arms A/B/C at fixed K, (b) the leaf hit rate by margin
bucket, (c) δ from a tail-step-only timing against a one-row target verify. Nothing is
deployed; no cluster node is touched.

## 9. Retention and fallback

Fallback is trivial and total: drop the leaf and the round is bit-identical to today
(`has_leaf=false` ⇒ zero added rows, zero added messages). Retention: keep only if the
held-out online scorer shows a positive gain at δ=0 on the operator's own acceptance regime.

## 10. Artifacts

- `work/y02/y02_second_leaf.hpp` — mirrored constants, proposer-output adapters, freeze,
  row/message/rejected-work bounds, rank-law generator, online scorer.
- `work/y02/y02_check.cpp` — shape/index tests, exactness tests with a negative control,
  target-stream invariance, crossover table, held-out online scoring.
- `work/y02/REPORT.md` — results, command, checksums, limitations.
