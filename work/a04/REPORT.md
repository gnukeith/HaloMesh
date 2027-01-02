# A04 — causal competing proposals for CPU-side drafting

Lane: CPU 1 (`taskset -c 1`), one job, 120 KiB scratch (limit 256 MiB), no target, no
agents, no network services.
Level: **L2 simulation + L3 host prototype**. Nothing here is a hardware speedup and nothing is
approved. The target is a surrogate; acceptance numbers describe the surrogate and the sources,
not a real model.

## Result

On held-out synthetic tasks (4 families x 5 tasks, shifted mixture) at an equal **8-row verify
budget**, a deterministic prefix-only selector that prices competing proposal sources commits
**4.04 accepted tokens per verify step** (tau = 5.04):

| control | tau | accepted/step | vs ccp |
| --- | --- | --- | --- |
| no speculation | 1.000 | 0.000 | — |
| best single source (drafter stand-in) | 3.518 | 2.518 | ccp +60.3% accepted/step |
| fixed-priority merge (copy > bank > lm > recycle > draft) | 3.297 | 2.297 | ccp +75.8% |
| **unpriced merge of all sources** | 3.175 | 2.175 | **ccp +85.6%, and worse than the best single source** |
| merge priced by each source's self-report | 4.920 | 3.920 | ccp +3.0% |
| **priced competing selector (this work)** | **5.037** | **4.037** | — |
| oracle ceiling (uses the future; non-causal) | 5.188 | 4.188 | ccp reaches 96.4% of it |

Cost of the proposal path: **22.17 us per step** median (sources 7.30 us, selector 14.87 us),
5 repetitions, 5875 measured steps, per-repetition median spread 6.99-7.91 us and 14.81-15.15 us.
Pure Python, one core.

The mechanism clears the PLAN.md disproof bar (it beats every single source and the
fixed-priority merge at equal rows). The **learned** part of the pricing does not clear a
stronger bar: it adds only **+2.4% tau** over pricing by each source's self-reported evidence
strength. Most of the gain is the pricing, not the learning.

## Mechanism

- **Sources** (all causal, all prefix-only, all CPU): context copy (incremental n-gram index,
  latest occurrence with a continuation, self-overlap); online in-request backoff n-gram LM;
  frozen prior bank built from a corpus disjoint from every scored task; verify byproducts from
  the previous step keyed by the row's last token; a drafter stand-in; a null source.
- **Selector**: deterministic, no RNG. Each node's reach is the running product along its path of
  the best supporting source's calibrated conditional acceptance, binned by that source's own
  evidence strength, shrunk toward the self-report until labels arrive. Nodes are admitted
  best-first under a row budget; ties break shallower, then lower token id.
- **Trivial copies are distinguished**: a node is *copy-only* if every supporting source is a
  copy source, and *copy-covered* if any is. Both are counted separately from predictive credit.
- **Labels** come only from rows a past verify settled. The candidate-set rule gives a free
  negative for every sibling of an accepted child, which is what makes tree labelling cheap.

## What the four designated engines already do (read-only, never executed)

- **gufo** `cc8a9bf5b535a0092a792d7c1238849bcbdcc888` — drafter plus context "lookup" copies, up
  to 64 copied tokens a step, with `draft_n/_accepted` and `lookup_n/_accepted` reported
  separately (`docs/speculative.md:1-113`, timings table at `:95-104`). Adaptive draft length on
  a 16-step window toward 0.70 acceptance
  (`src/runtime/speculative/speculative_verifier.hpp:21-30`). Sampled verification takes draft
  candidate ids and probabilities (`speculative_verifier.hpp:145-151`).
- **atlas** `2d67d6f829d963a5cfe90fe5be197fabc1358ba4` — copy drafts beside DFlash2 from an
  incremental host index, `MAX_HOPS 32`, `INDEX_BUDGET 1<<14`, measured 0.2-0.3 ms a step and
  0.1 us per committed decode token (`crates/spark-server/src/scheduler/copy_drafts.rs:92-102`).
  The merge is **fixed priority**: "A copy that differs from DFlash2's block replaces it"
  (`:43-45`), with per-source confidence constants so the width rule prices copies by their own
  acceptance (`:46-49`) and a hand-tuned `reply_match` guard because "code replies repeat short
  boilerplate whose continuations differ" (`:54-56`). Break-even is tau > step/serial, about 3.5
  at 222 ms gamma-16 verify vs 63 ms serial; code runs tau 5.7 (+30%), prose tau 2.3 (-20%)
  (`scheduler/adaptive_spec.rs:5-9`). Best-first tree measured +11%/+12%/+22% over a 7-draft chain
  (`spark-model/src/speculative/draft_tree.rs:13-15`), with the byte-identical-to-greedy argument
  in `speculative/tree_shape.rs:147-153`.
- **exllamav3** `a7c9ade2940f58281d77a556699ccb3c1bfe8454` — model-free drafting from a frozen
  suffix-automaton bank plus a live per-session SAM: "longest match that supplies a
  continuation, prefers live history on equal match lengths, stops corpus continuations at
  document boundaries" (`util/build_sam.md:33-38`, `exllamav3/generator/ngram.py:1-120`). A
  decayed-bin confidence calibrator truncates a block where the running product of conditional
  accept estimates falls under a target, labelled only from tested positions
  (`exllamav3/generator/draft_confidence.py:1-101`).
- **DeepInfer** `cdd32f0ce5827ccdb817745d961d27c5353ec61e` — rejection-sampling accept with
  golden-token overrides and prefix acceptance, plus predicted accept rates from confidence
  prefix products
  (`deepinfer/model_executor/layers/tilelang_ops/sampler.py:138-171`,
  `layers/target_sampling.py:83`).

The shared gap: sources are merged by fixed priority or by a constant threshold, not priced
against each other by measured reliability, and copy credit is not separated from prediction.

## Public research (unauthenticated reads only; nothing downloaded or run)

1. **SAM-Decoding**, arXiv:2411.10666v3 (v1 16 Nov 2024, v3 16 Dec 2024; ACL 2025).
   <https://arxiv.org/abs/2411.10666>. Read the abstract and the hyperparameter paragraph: it
   "adaptively select[s] the drafts offered by the automaton or the auxiliary SD method based on
   the match length", against a **fixed virtual match length** `l_threshold`, with `l_bias` and
   `l_threshold` both 5, draft size 40 (16 for code), on one A6000 at fp16, greedy, batch 1.
   Mechanism: suffix automaton, O(1) amortised update and retrieval. Limitation for our purpose:
   the competition rule is a constant, not a measured reliability.
2. **DraftBridge**, arXiv:2612.23924v1 (15 Dec 2026). <https://arxiv.org/abs/2612.23924>.
   **Closest prior art.** Read the abstract and method summary: it "merges the retrieved
   continuations with the host's candidates into one shared-prefix tree under a common
   verification budget", with "a best-first allocation [that] selects nodes by estimated
   acceptance mass", and a cost-aware gate using drafting and verification times measured during
   decoding, so "one fixed rule, selected on development data, serves every host"; five hosts on
   Llama-3.1-8B-Instruct and Qwen3-8B, CanItEdit and HumanEvalFix. I did **not** extract its
   acceptance-mass formula, so I cannot say whether my estimate is better or worse than theirs.
   What this work adds beyond it: pricing by measured per-source conditional acceptance, a
   trivial-copy accounting split, and explicit causality and window-invariance tests.
3. **Understanding Target Probability Reuse in Speculative Decoding**, arXiv:2610.29210v1
   (21 Oct 2026). <https://arxiv.org/abs/2610.29210>. Read the abstract and body snippets: reuse
   of a verification row is exact only when "the row was computed at the next round's complete
   context, which we call its address"; retained rows "can therefore guide tree selection,
   provided selection does not depend on the verifier's future random draws"; and "directly
   sampling from a row at another address can change the output distribution". This is the formal
   statement of the causality constraint enforced here, and the reason the recycle source is
   proposal-only and never a sampling shortcut.
4. **AgSpec**, arXiv:2610.01108v2 (1 Oct 2026, rev 6 Oct 2026).
   <https://arxiv.org/abs/2610.01108>. Retrieval drafting for coding-agent pipelines over
   session, workspace and global corpora, with an offline-profiled draft-length cap and online
   adaptation from verification. Relevant to the task families here (code, debugging, tools).
5. **Token Recycling**, arXiv:2408.08696 (ACL 2025) — adjacency of top-k next tokens per token,
   tree verification; the basis for the recycle source. <https://arxiv.org/abs/2408.08696>
6. **EAGLE-2**, arXiv:2406.16858v1 (EMNLP 2024) — context-dependent acceptance rate and a
   dynamic draft tree, 60/50/48 draft tokens at depth 6. <https://arxiv.org/abs/2406.16858>
7. **Lookahead decoding**, arXiv:2402.02057 (ICML 2024) — exact parallel decoding from a Jacobi
   n-gram pool, with an output-distribution proof. <https://arxiv.org/abs/2402.02057>
8. **REST**, arXiv:2311.08252 (NAACL 2024) — datastore retrieval into a token tree, 0.1 ms
   retrieval at 465 MB. <https://arxiv.org/abs/2311.08252>
9. **Sequoia**, arXiv:2402.12374v3 (NeurIPS 2024) — hardware-aware tree by dynamic programming
   over t(n) = verify(n)/verify(1), which is "roughly constant for low values of n" then linear.
   That ratio is exactly the parameter beta used below. <https://arxiv.org/abs/2402.12374>

## Held-out results (deterministic; `results_sweep.json` -> `heldout`)

`beta*` is the largest marginal verify-row cost, as a fraction of a serial decode step, at which
the configuration still beats serial decoding: `tau > 1 + beta*(rows-1) + cpu_frac`.

| mode | tau | acc/step | copy-covered | copy-only | rows | acc/row | beta* |
| --- | --- | --- | --- | --- | --- | --- | --- |
| single:draft | 3.518 | 2.518 | 0.000 | 0.000 | 8.00 | 0.315 | 0.360 |
| single:copy | 1.424 | 0.424 | 0.000 | 0.424 | 2.54 | 0.167 | 0.275 |
| fixed | 3.297 | 2.297 | 0.000 | 0.675 | 8.00 | 0.287 | 0.328 |
| ccp_flat | 3.175 | 2.175 | 0.652 | 0.002 | 8.00 | 0.272 | 0.311 |
| ccp_prior | 4.920 | 3.920 | 1.007 | 0.004 | 8.00 | 0.490 | 0.560 |
| **ccp** | **5.037** | **4.037** | 1.001 | 0.006 | 8.00 | 0.505 | 0.577 |
| oracle | 5.188 | 4.188 | 0.951 | 0.004 | 5.19 | 0.807 | 1.000 |

Per-family tau (ccp): code 4.99, debug 5.21, reason 4.75, tools 5.24; oracle 5.26/5.28/4.85/5.40.
Accepted-by-source per step (credited to the best-estimated supporter, so not unique):
draft 1.933, bank 0.917, recycle 0.788, lm 0.354, copy 0.045, **null 0.000**.

**Trivial copies.** Only 0.006 accepted tokens per step were copy-only, but 1.001 (24.8% of
accepted) were also proposed by a copy source. A copy source alone commits 0.424 per step; inside
the priced tree, copy-covered tokens are accepted 2.4x as often, because copy proposals no longer
occupy the whole row budget when they are wrong.

### Assumption sweeps (dev, 12 tasks)

Drafter fidelity A2 — tau:

| a | single:draft | ccp_flat | ccp_prior | ccp |
| --- | --- | --- | --- | --- |
| 0.3 | 1.69 | 2.64 | 3.48 | 3.62 |
| 0.5 | 2.28 | 2.87 | 3.87 | 4.13 |
| 0.7 | 3.58 | 3.14 | 4.77 | 4.97 |
| 0.9 | 5.70 | 3.72 | 6.54 | 6.68 |

The weaker the drafter, the more the competition pays (+114% at a=0.3, +17% at a=0.9), and the
more an unpriced merge hurts (ccp_flat is 35% below single:draft at a=0.9).

Row budget M — tau:

| M | fixed | ccp_flat | ccp_prior | ccp | oracle |
| --- | --- | --- | --- | --- | --- |
| 4 | 2.63 | 2.13 | 3.10 | 3.18 | 3.39 |
| 8 | 3.65 | 3.14 | 4.77 | 4.97 | 5.23 |
| 12 | 3.99 | 4.07 | 5.30 | 5.50 | 5.66 |
| 16 | 3.99 | 4.68 | 5.50 | 5.63 | 5.66 |

`fixed` saturates at M>=12 (a single chain cannot use more rows); ccp keeps 94-99.5% of the
oracle ceiling across the range.

## Falsification tests (`tests.py`, all pass)

| test | result |
| --- | --- |
| T1 no future information | a 100-token run, which has no future, is a token-exact prefix of the 200-token run (220 tokens compared) |
| T2 greedy exactness | 36 runs (4 families x 3 seeds x budgets 4/8/16), **0** mismatches against serial greedy |
| T3a sampled path distribution | total variation **0.0119** against the brute-forced exact path distribution over 40000 draws, 185 distinct paths |
| T3b rejection rule with real q | chi2 = 25.3, df = 23 (critical ~64) |
| T3c conditional correctness | worst conditional TV **0.0186** at every emitted prefix |
| T4 window-dependent numerics | **7/12** runs diverge from serial greedy once verify numerics depend on row count; 0 diverge at eps=0 |
| T6 null source | 0.0000 accepted per step over 150 steps |

T2 is an exact claim — deterministic, no sampling error — but conditional on A1. T3a-T3c
are statistical: they report a distance and a chi-square against an exactly enumerated
distribution rather than asserting equality, so they carry finite-sample error by construction.

T4 is the important one: it demonstrates the hazard atlas documents
(`copy_drafts.rs:12-27`) — greedy equality is **conditional on per-row logits being independent
of how many rows are verified together**. On real kernels that must be measured, not assumed.

## Negative findings (kept)

1. **Merging without pricing is harmful.** `ccp_flat` (3.175) is below the best single source
   (3.518) on held-out, and 35% below it at a=0.9. A shared-prefix tree is not automatically
   better than a chain; it wastes rows on breadth.
2. **Learning adds little over self-report.** +2.4% tau (4.920 -> 5.037). The value is in pricing
   sources against each other at all, not in the online calibration.
3. **The mislabel control does not discriminate.** `ccp_mislabel` is identical to `ccp`.
   `probe_calibrator.py` shows why: forcing extreme beliefs changes 100% of admitted trees, so
   the selector is price-sensitive, but permuting source labels changes 0%, because the learned
   per-source rates are uniformly high (0.85-1.0) and the rule takes the max over supporters.
   This control was the wrong test; `ccp` vs `ccp_prior` is the right one.
4. **A static mixture cannot model a drafter.** `probe_drafter.py` measures the derangement
   mixture at agreement 0.000 / 0.246 / 1.000 / 1.000 for a = 0.3/0.5/0.7/0.9 — anti-predictive
   at low fidelity and perfect at high. The stand-in must sample from q, which measures
   0.378 / 0.560 / 0.730 / 0.896.
5. **A fixed proposal breaks the rejection rule.** Reusing one sampled draft across trials gave
   chi2 = 10742 (df 23). The proposal must be drawn from q inside the rule. Caught by T3b.
6. **Labels are censored by admission.** The calibrator only ever sees nodes it chose to admit,
   so it cannot learn that an un-admitted node type is bad. Inherent to tree drafting.

## Conditional end-to-end opportunity

`speedup = tau / (1 + beta*(M-1) + cpu_frac)`, with ccp tau = 5.037, M = 8, cpu_frac ~ 0.0009:

| beta (marginal row cost / serial step) | ccp | fixed |
| --- | --- | --- |
| 0.10 | 2.96x | 1.94x |
| 0.157 (atlas's measured ratio) | 2.40x | 1.57x |
| 0.25 | 1.83x | 1.20x |

beta is the caller's to supply; it is not measured here. The 25.4 ms/token figure implied by the
archived 39.37 tok/s solo prose measurement is an archived client number, not something this lane
measured; at that scale 22.17 us is 0.09% of a serial token.

## Limitations

- The surrogate target is mine, and one segment type (decoy) was chosen to reproduce a
  documented copy failure mode. That flatters a calibrated selector. The other segment types cut
  the other way (copy is the only good source on copy and repeat spans), and the null source
  still scores 0.000.
- No real model, no hardware, no concurrency, no target. Python timings are an upper bound for a
  compiled implementation, not a measurement of one.
- Source credit is assigned to the best-estimated supporter, so per-source numbers are not
  unique contributions.
- The held-out shift is my own construction; it tests robustness to a mixture change, not to real
  text.
- I did not extract DraftBridge's acceptance-mass formula, so no comparative claim against it is
  supported.

## Independent validation

[Local workflow details omitted.]
should write their own blind test against `ccp.py` plus `tests.py` without reading this report's
conclusions. Two things worth attacking first: whether the priced selector still beats
`ccp_prior` when the sources' self-reports are made deliberately misleading, and whether the
decoy segment is doing the work.

## Commands

```
cd work/a04
taskset -c 1 python3 tests.py            # falsification tests, exit 0
taskset -c 1 python3 sweep.py            # held-out + assumption sweeps -> results_sweep.json
taskset -c 1 python3 probe_drafter.py    # drafter stand-in construction measurement
taskset -c 1 python3 probe_calibrator.py # does the calibrator change what is verified
```

## Artifacts and checksums (sha256, relative to `work/a04/`)

```
d107545087f17d67077e0f0fcbf3f3aa88021e0ae82e98a13417179ed1697553  PLAN.md
216339473664f1ae6fd06240b4c978bea0fc97bcdcdcbbacca7fa03333dadafb  ccp.py
91ec6e4759970843135c4d57485f81f5e5bcd4ee9f52e2d1c3a8e47f25d52860  run.py
dc19324f7bef7f9cea6a2c7de4d0711129eb9fcc1708ccf74db25905f8c623ce  tests.py
3027ee7a7eb4576665309ced3cf0ce0b1d80377c3004e77abf831909ffc6a884  sweep.py
fd3321004cfead6bb4525e2a842c7fecf7fa2b386bf72b7fb6621654c8d271a3  probe_drafter.py
80a173e1eb346ffb940d355b265375f041079123be649a47bca7fe7256f69b40  probe_calibrator.py
```

`results_sweep.json` holds every number above but is not byte-stable: it embeds wall-clock
overhead timings. The simulation numbers in it are byte-identical across runs (verified by
diffing two consecutive runs; only the timing block differed).

## Retention and fallback

The fallback is today's behaviour — the fixed-priority merge with constant confidences —
selectable by one flag, so a failed experiment costs nothing. Keep the priced selector only if it
clears the bar on held-out tasks at the caller's beta; on this surrogate it does. Treat the
learned calibration as unproven until an independent test separates it from self-report pricing.