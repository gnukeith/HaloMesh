# A04 plan — causal competing proposals for CPU-side drafting

[Local workflow details omitted.]
All artifacts under work/a04/. Upstream snapshots read-only, never executed.
Inputs read: cycle/brief.md and cycle/upstream/{gufo,DeepInfer,atlas,exllamav3} (revisions in REPORT.md).

## 1. Current full path and cost (what the four engines actually do)

Speculative decode step = propose -> verify -> accept prefix -> rollback -> commit.

- gufo (cc8a9bf): drafter (DFlash2/MTP/DSpark) plus context "lookup" copy drafts, up to 64 copied
  tokens a step; adaptive draft length on a 16-step rolling window toward 0.70 acceptance;
  sampled verification takes draft candidate ids + probabilities; timings split
  `draft_n/_accepted` from `lookup_n/_accepted`.
- atlas (2d67d6f): DFlash2 plus copy drafts from an incremental host n-gram index
  (newest end per gram, per-position prev link, MAX_HOPS 32, INDEX_BUDGET 1<<14,
  0.2-0.3 ms a step on an M-series core, 0.1 us per committed decode token on GB10).
  Merge is fixed priority: a differing copy replaces the drafter block. Copy drafts carry their
  own confidence constants (prompt vs reply) so the confidence-width rule prices them by their
  own acceptance. Adaptive suspend/re-probe per sequence. Tree verify (spine + hedge) with a
  best-first builder.
- exllamav3 (a7c9ad): model-free drafting from a frozen suffix-automaton bank plus a live
  per-session history SAM; longest match wins, live history preferred on ties, continuations
  clamped at document ends; a decayed-bin confidence calibrator truncates a block where the
  running product of conditional accept estimates falls under a target.
- DeepInfer (cdd32f0): MTP draft pool, rejection-sampling accept with golden-token overrides,
  prefix acceptance, and predicted accept rates from confidence prefix products.

Cost shape: the GPU verify rows dominate; the CPU proposal path is 2-5% of one verify row on the
machines those engines measured (atlas: 13.6 ms propose+bookkeeping against 5.6-6.5 ms a verify
row for a GPU drafter; a host copy index is ~0.1-0.3 ms).

## 2. Work to remove

1. The fixed-priority merge (copy always overrides the drafter when it differs). Nothing prices
   the two sources against each other, so a copy with a short, ambiguous match can displace a
   better drafter block.
2. The hand-tuned guards that stand in for that missing price: `reply_match` (a reply occurrence
   must match longer, because "code replies repeat short boilerplate whose continuations differ"),
   `miss_max` (narrow after a missed copy).
3. Per-source constant confidences. A single number per source cannot express that a source is
   reliable in one context and useless in another.
4. Conflating trivial copies with informative predictions. Counters today split prompt-copy from
   reply-copy, not copy from prediction, so a copy-heavy workload cannot be told apart from a
   genuinely predicted one.

## 3. Mechanism under test (same-contract, proposal path only)

Sources compete per position; the target still verifies every token.

- Sources (all causal, all prefix-only, all CPU): context copy (latest occurrence with a
  continuation, self-overlap), online in-request backoff n-gram LM, frozen prior bank built from a
  corpus disjoint from every evaluated task, verify byproducts from the previous step (needs row
  logits; flagged dependency), and a drafter stand-in with a stated top-1 agreement parameter.
- Selector: deterministic, no RNG. Per-source reliability = decayed (tested, accepted) counts
  binned by the source's own evidence strength, labelled only from positions a past verify
  actually tested. Nodes are admitted best-first into a prefix tree under a row budget by reach
  probability (the running product of conditional estimates along the path), ties broken by
  shallower then lower token id. Trivial-copy nodes are tagged and can be capped as a share of rows.
- No future information: sources and selector see only committed tokens plus the pending token and
  past verify outcomes. Enforced by construction and by a truncation test.

## 4. Assumptions (explicit, each one falsifiable)

A1. Per-row verify logits are bit-identical to serial decode's logits at the same position,
    whatever else is in the batch. atlas documents the opposite hazard (verify numerics depend on
    the window; greedy text can differ at near-ties). Exactness is conditional on A1.
A2. A drafter stand-in with top-1 agreement a in [0.4, 0.9] is a fair proxy for DFlash2/MTP. Not
    measured here; swept, not fixed.
A3. The frozen prior bank is built only from the dev corpus, never from a held-out task.
A4. CPU proposal work does not contend with the control plane at the concurrency that matters.
A5. Task mixture weights are unknown to the mechanism and differ between dev and held-out.

## 5. Conditional end-to-end opportunity, and the counterargument

Opportunity: at an equal verify-row budget, calibrated competition should raise non-trivial
commitments per verify step above the best single source and above the fixed-priority merge, most
where sources disagree (novel code after a decoy repeat, tool schemas unseen in this request).
Expressed as tau = mean accepted + 1 against the caller's break-even rho = verify(M)/serial.

Counterargument: (a) real acceptance is dominated by the learned drafter, and copy sources only
pay on repetitive text, so competition may collapse to "use the drafter" and add nothing;
(b) the calibrator needs labels and state; (c) A1 may not hold on real kernels, which would make
the exactness claim vacuous; (d) under concurrency the CPU proposal path may not be free.

## 6. Minimal disproof

At an equal row budget on held-out tasks, if the competing selector's non-trivial commitments per
step do not exceed max over single sources and the fixed-priority merge, the mechanism is
worthless and I report that. Second disproof: if the label-permutation control matches the real
selector, the gain is priority bias, not reliability.

## 7. Exactness

Greedy: emitted sequence must equal serial greedy token for token, every task, config and seed.
Sampled: the emitted path distribution must match the brute-forced target path distribution.
Both are conditional on A1; a window-dependent perturbation is included to show the failure mode.

## 8. Independent validation

[Local workflow details omitted.]
protocol; an independent reviewer must write their own test against the same artifacts before any
of this is believed. Self-approval is not accepted.

## 9. Future isolated hardware protocol (not run here)

On one target node, fixed power profile, one job: measure tau and per-row verify cost at a fixed
row budget for baseline / best single source / fixed-priority merge / competing selector, with
(a) greedy parity on the four scored cases, (b) a window-invariance probe (same positions verified
at two row counts, compare logits), (c) solo and 8-session decode with the slowest-stream floor.
Nothing deploys without the pre-deploy gate.

## 10. Retention and fallback

Fallback is today's behaviour: the fixed-priority merge with constant confidences, selectable by
one flag, so a failed experiment costs nothing. Keep the competing selector only if it clears the
disproof bar on held-out tasks.
