# A10 REPORT — causal proposal race on decontaminated held-out human code

Lane: Department A (decode), frontier role. Everything below is a host-only
offline study on one pinned core. **No claim is made about any real model's
acceptance rate and no number here is a speed.** The fixtures are human-written
public source files, not model draws; the target is the fixture itself, so there
are no target logits anywhere in this lane and none are borrowed.

## 1. Verdict

On 60 held-out requests (49,856 emitted tokens) drawn from 5 upstream repos that
share no file, no fork and no surviving line with the training repos, an
inexpensive causal proposal race reaches **1.0535 emitted tokens per unit cost**
against **0.9707** for the best fixed alternative (dev-selected `fixed copy K=1`)
and **0.9086** for no-draft. Bootstrap 95% CI of the difference over requests:
**race − best fixed = [+0.0740, +0.0926]** (+8.5% relative); **race − no-draft =
+16.0%**; **race − best adaptive single source = [+0.0246, +0.0385]** (+3.1%).
Across the 20-cell cost grid the race beats the dev-selected best fixed in
**20 of 20 cells with the CI excluding zero in all 20**, margin +0.0320 to
+0.1081.

The mechanism is real and it is measurable: the evidence signal separates
survival by 7x to 11x across evidence bins, and destroying the evidence
(shuffled-evidence control) drops the arm **below no-draft** (0.9063 vs 0.9086).

This is an **L2 simulation-level** result on a cost model, not a hardware win.
Section 11 states what it does not show.

## 2. Why the prior study was invalid, and what this lane changed

The prior A10 claim was invalid because its toy drafter called the target's own
next-token distribution — it read the unseen continuation, so the "speed" it
measured was the leak. `a04/ccp.py:401-402` (`DraftSource.q` calling
`target.dist(ctx)`) has the same shape and is read-only context here, never a
source.

This lane enforces causality two ways:

1. **Structurally.** A source receives a `Prefix` view (`race.py`) that raises
   `IndexError` at the causal boundary. It never receives the fixture, the
   target, a target distribution, or any target parameter.
2. **Behaviourally.** `tests.py` T1 builds two fixtures that share a prefix and
   differ only after position `p`, and requires identical proposals from all four
   sources *and* identical `(source, K, rows, emitted, first_mismatch)` step
   decisions for every step whose verification stays inside the shared prefix.
   0 mismatches over 1008 compared steps.

A test that cannot fail is not a test, so T2 installs a source that *does* read
the continuation and requires T1 to fail on it. It does.

## 3. Fixture protocol and decontamination

Read-only over `../upstream` (11 public snapshots). Rules fixed in `PLAN.md`
section 11 before any number was looked at.

| step | rule | effect |
|---|---|---|
| D1 | drop vendored / third-party / `archive` / `ref` / `test_data` / `baselines` / `docs` subtrees, files < 512 B or > 64 KiB, generated-file markers, and any subdirectory named after a *different* upstream repo | 17,879 candidates |
| D2 | exact content dedup by sha256 | 62 duplicates dropped (a pre-D1 probe, `scan_corpus.py`, found 422 duplicate groups of which 211 spanned two repos; 196 of those were the `exllamav3`↔`kyojin` fork pair, which is why `kyojin/exllamav3` is excluded outright) |
| D3 | strip a leading comment block carrying a licence notice | — |
| D4 | drop every normalised line that appears in >= 2 distinct repos | 9,662 of 610,559 distinct lines (1.58%); mean 32.4 of 260.0 lines per file (12.5%) |
| D5 | disjoint repo split | TRAIN: exllamav3, kyojin, DeepInfer, gufo, ktransformers. TEST: Strata, project-maya, FreeToken, atlas, lemonade, halogen-flash-server |
| D6 | verify, do not assume | 0 test files share a content hash with a train file; post-D4 train-line coverage **0.0000**; pre-D4 coverage mean **0.1720**, max **0.4333** — i.e. the filter removed real overlap, it was not vacuous |

Split sizes: 100 survival-training files (136,057 tokens), 24 dev files, 60 test
files (76,284 stored tokens, 49,856 emitted). Vocabulary 58,602 built from train
repos only; held-out OOV 7.44%. Frozen cross-request n-gram table: 922,742
contexts from 1,087 train files, **disjoint from the 100 files used to measure
the survival prior** (see section 9).

Persisted artefacts carry file identity, counts and hashes only. `tests.py` T12
checks the manifest against a field whitelist and searches 8,147 held-out source
lines of length >= 30 in every artefact: 0 hits.

## 4. Mechanism

Sources (all causal, all per-request state):
`copy` (longest-match suffix copy inside this request's committed prefix, up to
8-gram), `ngram` (in-request backoff n-gram, order 4), `prior` (frozen order-3
table from train repos), `null` (context-free negative control).

At each step the policy scores every `(source, K)`, including **K = 0 = do not
draft**, by `E[R] − λ·E[T]` with `λ` the request's running emitted/cost ratio,
where `E[R(K)] = Σ_{m=1..rows} S_m` and `S` is the censored survival product.
Cost structure follows `a01/hm_continue.hpp`: `c_step` fixed per step, `c_v` per
verify row (all rows of the batch are charged), `c_rb` per discarded row,
`c_tr0 + c_tr·K + c_tail·max(0,K−1)` of draft work scaled by `ds`. `ds` and
`c_v` are swept; nothing is measured.

## 5. Headline result (test set, default cost `c_step=1, c_v=0.10, c_rb=0.02, ds=1`)

Rate = emitted tokens per unit cost. Dimensionless. **Not tokens per second.**

| arm | rate | tok/step | steps | drafted | rows | discarded | horizon-capped | labels / censored depths |
|---|---|---|---|---|---|---|---|---|
| no-draft | 0.9086 | 0.999 | 49,885 | 0 | 49,885 | 0 | 0 | 0 / 0 |
| best fixed (dev-selected `copy K=1`) | 0.9707 | 1.197 | 41,659 | 30,014 | 71,654 | 21,769 | 142 | 0 / 0 |
| adaptive horizon, copy only | 1.0031 | 1.226 | 40,662 | 25,436 | 66,098 | 16,213 | 71 | 22,799 / 2,637 |
| adaptive horizon, ngram only | 1.0222 | 1.237 | 40,290 | 23,178 | 63,468 | 13,583 | 74 | 21,711 / 1,467 |
| adaptive horizon, prior only | 0.9905 | 1.135 | 43,942 | 10,502 | 54,444 | 4,559 | 32 | 9,924 / 578 |
| adaptive horizon, null only (control) | 0.9086 | 0.999 | 49,885 | 0 | 49,885 | 0 | 0 | 0 / 0 |
| **race** | **1.0535** | **1.314** | 37,947 | 28,557 | 66,504 | 16,619 | 81 | 25,583 / 2,974 |
| race, shuffled evidence (control) | 0.9063 | 1.342 | 37,161 | 67,480 | 104,641 | 54,756 | 121 | 44,680 / 22,800 |
| *DIAGNOSTIC, non-causal oracle* | *1.2971* | *1.574* | *31,681* | *18,217* | *49,885* | *0* | *0* | — |

Every arm emits **exactly the same 49,856 tokens in the same order**; this is
asserted in `study.py:check_exact`, which raises otherwise, and all nine arms
agree. 29 requests end by end-of-fixture, 31 by horizon. Race
first-mismatch histogram: depth 1 = 12,484, depth 2 = 848, depth 3 = 298,
depth 4 = 15; 7,034 drafting steps accepted every offered token. Race source
choice: copy 7,422, ngram 8,848, prior 4,409.

The oracle row is a non-causal upper bound (it proposes exactly the matching
prefix, so it discards nothing). It is never a candidate and is labelled as such
in code and in `results.json`.

## 6. Controls

- **null source**: depth-1 survival 0.00006. Forced drafting from it costs
  0.7748 at K=1 and 0.3371 at K=8, the best and worst entries in the whole fixed
  grid. The measurement can tell a bad proposer from a good one.
- **shuffled evidence** (fixed derangement of the evidence bins, everything else
  identical): 0.9063, *below* no-draft, while drafting 2.4x as many tokens and
  discarding 3.3x as many rows. The evidence signal is load-bearing.
- **adaptive horizon on the null source**: 0.9086, exactly no-draft. The policy
  correctly declines to draft from a useless source.

## 7. Does the evidence predict survival? (measured, train side)

P(draft token at depth 1 accepted | depth 1 verified), by evidence bin, from the
frozen table:

| source | bin 0 | bin 1 | bin 2 | bin 3 | spread |
|---|---|---|---|---|---|
| copy | 0.069 | 0.196 | 0.460 | 0.774 | 11.2x |
| ngram | 0.082 | 0.373 | 0.824 | 0.942 | 11.5x |
| prior | 0.128 | 0.290 | 0.614 | 0.894 | 7.0x |
| null | 0.0001 | 0.000 | 0.500 (n=10) | — | — |

Bin support at depth 1: copy 22,607 / 26,027 / 24,304 / 38,184; ngram 54,048 /
50,721 / 18,495 / 12,693; prior 26,885 / 16,467 / 10,465 / 22,611. Survival
decays with depth inside every bin (copy bin 3: 0.774 → 0.690 → 0.617), which is
exactly why a fixed K is the wrong shape.

## 8. Censoring, measured exactly (a01's finding, on real data)

The race arm's per-depth risk set. "Offered denominator" is the naive estimator
that scores a depth as failed whenever the step stopped before reaching it;
"risk set" is the censored estimator that scores only verified depths.

| depth | offered | verified | censored | naive estimate | risk-set estimate | ratio |
|---|---|---|---|---|---|---|
| 1 | 20,679 | 20,679 | 0 | 0.3963 | 0.3963 | 1.00x |
| 2 | 4,810 | 3,224 | 1,586 | 0.4940 | 0.7370 | 1.49x |
| 3 | 2,778 | 1,459 | 1,319 | 0.4179 | 0.7958 | 1.90x |
| 4 | 236 | 172 | 64 | 0.6653 | 0.9128 | 1.37x |
| 5 | 54 | 49 | 5 | 0.9074 | 1.0000 | 1.10x |

Depth 1 is identical because every offered depth-1 token is verified — the
mechanism only bites once a policy stops blocks early, which is exactly when
early stopping starts paying. `tests.py` T7 asserts `verified <= offered` and
`accepted <= verified` at every depth.

## 9. Two defects found in this lane's own harness (kept, because they matter)

1. **Self-contamination of the survival prior.** The first version measured the
   frozen survival table on the same 100 train files that fed the frozen n-gram
   table. The `prior` source therefore had partly memorised the files it was
   being scored on and looked ~2x better than it is, so the race over-selected it
   and the headline was *race 1.0046 < adaptive-ngram 1.0222*. After excluding
   those 100 files from the table build (overlap now 0, asserted), the ordering
   reverses: *race 1.0535 > adaptive-ngram 1.0222*. Any lane that trains a
   proposal source and calibrates it on the same files will hit this.
2. **The policy could not choose "no draft".** With K = 0 off the menu, a policy
   restricted to a useless source was forced to draft and landed below no-draft
   (0.7748). Adding K = 0 to the scored set makes `adaptive null` exactly equal
   no-draft and lifted the race from 0.9794 to 1.0535.

A third defect (the engine compared `(token, strength)` tuples against token
ids, so nothing was ever accepted) was found by the smoke run, not by a test —
worth recording that T6 would have caught it, and did once written.

## 10. Parameterised break-even

Swept grid `c_v ∈ {0.02, 0.05, 0.10, 0.20, 0.40}` × `ds ∈ {0.05, 0.25, 1.0, 4.0}`,
`c_step = 1`, `c_rb = 0.02`. Best fixed re-selected **on dev at every cost
point** (the pool includes no-draft). Full table in `results.json`.

- Race − best fixed is **positive in all 20 cells**, +0.0320 (c_v 0.40, ds 4.0)
  to +0.1081 (c_v 0.02, ds 0.25). Bootstrap CI over 60 requests excludes zero in
  all 20.
- Race − no-draft is positive in all 20 cells, +0.0320 to +0.3261.
- Race beats `adaptive ngram` in 20 of 20 cells and `adaptive copy` in 18 of
  20. The two exceptions are both at `ds = 4.0`: `c_v = 0.05` (race 1.0001 vs
  adaptive copy 1.0010) and `c_v = 0.10` (race 0.9482 vs adaptive copy 0.9525).
- 1-D bisection: at `c_v = 0.10` the race stops beating the best fixed at
  **ds ≈ 13.1**; at `ds = 1.0` it stops at **c_v ≈ 11.3**. **Both crossovers lie
  outside the swept grid and outside the range where the cost model means
  anything** (`c_v` is the marginal cost of one extra verify row and cannot
  exceed `c_step`, the whole step floor). Read this as *no break-even was found
  inside the measured region*, not as a measured break-even. The region beyond
  the grid is unmeasured.
- The race does **not** dominate the adaptive single-source arms everywhere:
  `adaptive copy` edges it at `ds = 4.0` for `c_v ∈ {0.05, 0.10}`. Expensive
  drafting removes most of the source-switching benefit, and source switching is
  the smaller half of the win anyway (+3.1% over adaptive ngram, against +8.5%
  over the best fixed).

## 11. Negative findings and limitations

- **The cost model is not measured.** `c_v/c_step`, `ds` and `c_rb` are a swept
  operating point borrowed in structure from `a01`. Nothing here places real
  hardware on the grid.
- **The proposer's own CPU cost is not in the cost model.** It is a hash lookup,
  not a draft network, so `ds` stands in for it. If `ds` for a model-free source
  is not small, the mechanism's advantage shrinks; the grid covers `ds` up to 4.
- **Exploration cost is real and unmitigated.** The race only labels the source it
  verifies, so each source's cells receive roughly a quarter of the labels an
  adaptive single-source arm gets. That is the most likely reason the race's
  margin over `adaptive ngram` (+3.1%) is much smaller than its margin over the
  best fixed (+8.5%). Cheap probing of losing sources is an untried lever.
- **The frozen survival prior is measured on train repos and applied to held-out
  repos.** The evidence-to-survival map is domain dependent, so the policy's
  estimates can be miscalibrated on a new domain. Before the section 9 fixes the
  same sweep had the race losing to the best fixed at `c_v = 0.40, ds = 4.0`; the
  fixed version wins there, but the margin is the smallest in the grid
  (+0.0320), which is where a miscalibrated policy would show first.
- **Requests are whole files of public source code.** Tokenisation is
  non-whitespace lexical tokens (no indentation signal), so the fixtures are
  harder than real code in one respect and unrepresentative in others.
- **`halogen-flash-server` contributes 1 dev file and 0 test files** (it has 46
  files total). The held-out test set is 5 repos, not 6.
- **The survival training set is 100 files / 136k tokens.** Cells are well
  populated (12k–54k observations per bin at depth 1) but the tail bins for
  `null` are not.
- **Greedy `E[R] − λ·E[T]` is a heuristic**, not the optimum of `ΣR/ΣT`.
- **Only one tokeniser, one horizon (1024) and one `KMAX` (8)** were run.

## 12. Falsification suite

`taskset -c 8 python3 tests.py` — 13 checks, all PASS:

T1 no access to the unseen continuation · T2 the causality test discriminates
(leaky source makes it fail) · T3 the causal view refuses to cross the boundary ·
T4 determinism · T5 per-request isolation + frozen table immutable · T6
exactness (7 arms emit byte-identical token sequences of identical length) · T7
censoring is exact · T8 horizon never exceeded · T9 decontamination · T10
negative controls · T11 the two rate paths agree (1.6e-15) · T12 no source text
in the artefacts · T13 RAM budget.

## 13. Reproduce

    cd work/a10 && ./run.sh            # ~10 min, one core, no network
    taskset -c 8 python3 study.py --quick   # ~20 s smoke

Peak RSS 259.9 MiB across three runs (budget 384 MiB, enforced: `study.py` aborts
above it and `tests.py` T13 fails). Wall 553–591 s on `taskset -c 8`, one job.
No downloads, no network, no devices, no commits, no children. Only `work/a10/`
is written; the worktree has no tracked-file modifications.

**Reproducibility, checked not assumed.** Two full `study.py` runs produced
**0 differing leaves** in `results.json` once `wall_s` and `peak_rss_mib` are
excluded — every rate, count, sweep cell, bootstrap interval and break-even
value is bit-identical. `manifest.json` is byte-identical across runs.

    703573abf870af45f0a44ea92ac55714b3bbfad1c1c0d4f72068639dc43cd3e5  manifest.json
    ceb99d57fe28f745d8b31f6edc89cf82cb2d55b9f25770b788c26de30fece6b3  results.json

Artefacts, relative to the worktree root:

- `work/a10/PLAN.md` — plan written before the work
- `work/a10/fixture.py` — decontamination protocol D1–D6, tokeniser, frozen table
- `work/a10/race.py` — causal `Prefix`, sources, censored survival, policy
- `work/a10/engine.py` — step loop with exact work accounting, arms, bootstrap
- `work/a10/study.py` — driver, sweep, break-even
- `work/a10/tests.py` — falsification suite
- `work/a10/scan_corpus.py` — pre-D1 duplicate probe that motivated D1/D2
- `work/a10/run.sh` — single command
- `work/a10/manifest.json` — file identities, counts, hashes (no source text)
- `work/a10/results.json` — every number in this report

## 14. Future isolated hardware protocol (not executed, needs owner approval)

Nothing in this lane substitutes for placing real hardware on the cost grid. On a
cluster node, with approval: (1) time one target forward at batch 1 versus batch
9 to get `c_v/c_step`; (2) time one model-free proposer pass at K=1 versus K=8
to get `ds`; (3) feed both into the sweep in section 10 and read off whether the
mechanism pays *for that machine*. Until then the break-even in section 10 is a
statement about the cost model, not about gfx1151.
