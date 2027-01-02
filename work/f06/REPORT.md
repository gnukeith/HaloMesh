# F06 report — three numerical errors in the published d63 offline comparator

Lane F01 correctness. Input `review/cycle/d63` only. Work area `work/f06`.
CPU core 8, one job, no network, no hardware, no live execution, no git
changes outside `work/f06`. **Not approved: independent review is still
required.**

## Result

All three assigned numerical errors reproduce on the published file and are
fixed in a local copy. The 84 published tests are untouched and still pass; five
new adversarial tests are red on the published file (22 subtest failures) and
green on the fixed copy. A 400-case randomized differential shows the fix
changes no verdict and no reported metric outside the targeted knife-edge cases.

| Check | Command | Result |
|---|---|---|
| Published file, published tests | `python3 -m unittest test_replay_gate` in `redcheck/` (published gate) | 84 tests, OK |
| Fixed copy, all tests | `python3 -m unittest test_replay_gate` in `src/` | 89 tests, OK |
| New tests against published gate | `python3 -m unittest test_replay_gate.F06NumericalRegressionTests` in `redcheck/` | FAILED, 22 subtest failures |
| Randomized differential | `python3 probe/differential.py <dir> cases` | 400 cases, 0 differing lines |
| min_p exactness sweep | `python3 probe/minp_exactness.py` | 60,000 cases, 0 mismatches |
| Residual vs real arithmetic | `python3 probe/residual.py` | see below |

## The three errors, with evidence

**1. Normalization destroys strict rank.** `_parse_logprobs` stored
`lp - shift` rounded to binary64. For `[-1.0, -0.9999999999999999,
-1.330892889761888]` the recorded mass sum is `1.0000001`, the shift is
`9.999999505838704e-08`, and the stored vector becomes
`[-1.000000099999995, -1.000000099999995, -1.3308929897618829]`: entries 0 and
1 collide although entry 1 is the recorded argmax. The published gate therefore
accepts emitted token 0 in greedy mode, selects token 0 under `top_k=1`, and
orders token 0 first under `top_p`. Random 1-ULP pairs collapse only rarely
(1 of 200,000 random pairs with a random shift in `(0, 1e-6)`), but when it
happens the gate is unsound, and the assigned vector triggers it.

**2. min_p decided in rounded log space.** `max(logprobs) + math.log(min_p)`
rounds twice. At `min_p = 0.5` the published threshold is
`-1.1896316870552783`, exactly equal to entry 1 of
`[-0.49648450649533293, -1.1896316870552783, -2.4418471603275536]`, so the
gate keeps entry 1 and also keeps the same vector with entry 1 raised one ULP.
Both the exact real predicate (`l1 - l0 = -0.6931471805599453972...` versus
`-ln 2 = -0.6931471805599453094...`) and the exact integer ratio on the finite
probabilities say exclude for the first vector and include for the second. The
published gate returns include for both.

**3. Total variation accumulated in index order.** `full_tv += difference` is
order dependent. Over all 5040 permutations of the pair `[a,b,x,y,x,z,w]` /
`[b,a,y,x,z,x,w]`, the published gate returns three distinct values:
`9.999999999999997e-07` (1064 permutations, PASS), `1e-06` (1344, PASS) and
`1.0000000000000002e-06` (2632, FAIL). The correctly rounded value is
`1.0000000000000002e-06`, so the published verdict is both order dependent and
wrong. Among products of disjoint pair swaps, 110 give PASS and 122 give FAIL
for the same pair of distributions. The effective (post-filter) TV has the same
three values.

## The fix

`src/replay_gate.py`, 107 changed lines, no change to any tolerance, limit,
schema, verdict field or public entry point.

- Recorded logprobs are stored exactly; the mass shift is applied only where
  probabilities are formed. Ranking, the greedy argmax test and the min_p
  ordering therefore use the recorded values, whose order equals the order of
  the exact normalized values because subtracting a constant is strictly
  monotone in the reals. A per-position `shifts` array (8 bytes per position)
  lets `_distribution_metrics` rebuild the same probabilities bit for bit.
- min_p is decided as `p >= min_p * max(p)` exactly. `_min_p_limit` forms the
  exact product as an integer mantissa/exponent pair and `_at_least` compares
  without rounding. `_min_p_filter` uses the rounded product as a band: since
  `fl(min_p * max_p)` bounds the exact limit strictly inside
  `(nextafter(t,-inf), nextafter(t,+inf))`, only a probability equal to `t` is
  ambiguous, and only that case falls through to the exact comparison.
- Both TV sums use `math.fsum`, the exact sum rounded once, so the metric
  depends on the multiset of terms and not on vocabulary order. `max` was
  already order independent.

## Precise finite model

- Inputs: recorded logprobs `l_i`, binary64, each `<= 0`; `s = fsum(exp(l_i))`
  with `|s - 1| <= 1e-6`.
- Finite normalized mass: `p_i = fl(exp(fl(l_i - fl(log s))))`, bit identical to
  the published construction.
- Ordering: recorded `l_i` descending, ties by lower token id.
- Greedy: the emitted token must equal `max(l_i)`; ties are true recorded ties.
- top_k: first k in that order. top_p: smallest prefix whose exact cumulative
  `p`-mass reaches `top_p` times the full `p`-mass, decided in exact integers
  (unchanged code).
- min_p: keep `i` when `p_i >= min_p * max_j p_j`, decided exactly.
- TV: `0.5 * fsum(|p_i - q_i|)`; effective TV the same after dividing by the
  support mass.

## Independent validation

- **Exact small-vocabulary oracle** (`test_f06_05`): ten vectors over
  vocabularies 2 to 4 with ties, near ties and combined controls; the expected
  support is computed with `fractions.Fraction` over the same doubles and every
  token id is checked through the public `verify` path. This case set is not
  knife-edge, so it passes on the published file too; it guards the fixed copy
  against over-correction.
- **min_p exactness sweep** (`logs/minp-exactness.log`): 60,000 random and
  boundary-targeted triples, 12,943 of them with `p == fl(min_p * max_p)`. The
  shipped filter, the pure exact integer path and a `Fraction` oracle agree on
  every case.
- **Assigned pair, end to end**: base vector keeps `{0}`, one-ULP-raised vector
  keeps `{0, 1}`, matching the `Fraction` oracle.
- **Randomized differential** (`logs/diff-*.jsonl`): 400 deterministic cases
  (random vocabulary, ties, top_k/top_p/min_p combinations, deterministic and
  sampled kinds, perturbed candidate vectors). Status, reasons and all three
  reported metrics are identical between the published and the fixed gate; 95
  of the cases carry a non-null TV metric.
- **Residual measurement** (`logs/residual.log`): against an 80-digit `Decimal`
  evaluation of the ideal real predicate `l_i - l_max >= ln(min_p)`, the fixed
  finite model disagrees on 4.04% of 200,000 boundary-targeted samples (within
  3 ULP of the threshold) and the published rounded-log rule on 6.38%; both
  disagree on 0 of 200,000 generic random samples.

## Cost

Isolated best-of-7 at vocabulary 200,000 (`logs/microbench.log`): the min_p step
is 0.0050 s fixed versus 0.0051 to 0.0054 s published, so the exact decision
costs nothing measurable. `_distribution_metrics` is 0.0836 to 0.0871 s fixed
versus 0.0795 to 0.0826 s published, about 4 to 6 percent, which is the price of
`fsum`. Whole-bundle `verify()` on that vocabulary is 0.8 to 1.6 s on both sides
and the spread is dominated by contention on the shared core, so no end-to-end
claim is made from it. Memory grows by 8 bytes per completion position.

## Limitations and residual uncertainties

- The min_p model decides on rounded probabilities, which is what the published
  `LIMITATIONS` string specifies (`p >= min_p * max_p` on recorded mass). It is
  not identical to ideal real arithmetic near the threshold: 4.04% disagreement
  on boundary-targeted samples, 0% on generic samples. Removing that residual
  would need a transcendental comparison that integer arithmetic cannot decide.
- Because TV is now correctly rounded, evidence whose true TV sits within one or
  two ULP of `1e-6` can move from PASS to FAIL. The tolerance itself is
  unchanged; the assigned pair is exactly such a case.
- The fix makes the gate stricter in the rank-collapse case: a token that was
  accepted only because rounding hid a strict recorded difference is now
  rejected.
- Verification used synthetic vectors and the published fixtures only. No real
  recorded evidence, gateway, cluster, device or network was used, and no
  cross-platform or non-CPython run was made.
- The `min_p` path keeps every element when every probability underflows to
  zero. That state is unreachable through the gate, because parsing rejects a
  mass sum that is not within `1e-6` of 1.
- Red-flag scan (`logs/redflag-scan.log`): 10 hits, none inside the changed
  regions; all are pre-existing published code (non-finite input validation,
  seed parsing, one `except Exception` in the CLI entry point, an empty
  `Evidence(dict)` subclass, one test that subsets `repeat_seeds`). No hit was
  introduced by this change.

## Artifacts (relative to `work/f06`)

- `PLAN.md`, `REPORT.md`, `SHA256SUMS`
- `orig/replay_gate.py`, `orig/test_replay_gate.py` — pristine read-only copies
  of the supplied input
- `src/replay_gate.py` — fixed copy (sha256 `10781083b15ae...`)
- `src/test_replay_gate.py` — 84 published tests plus `F06NumericalRegressionTests`
- `redcheck/` — published gate with the new tests, used for the red evidence
- `probe/probe.py`, `probe2.py`, `probe3.py`, `probe_fixed.py`,
  `probe/differential.py`, `probe/minp_exactness.py`, `probe/residual.py`,
  `probe/microbench.py`
- `logs/probe-original.log`, `probe2-original.log`, `probe3-original.log`,
  `probe-fixed.log`, `redcheck-published.log`, `diff-published.jsonl`,
  `diff-fixed.jsonl`, `minp-exactness.log`, `residual.log`, `microbench.log`,
  `cost.log`, `redflag-scan.log`

Input digests: `replay_gate.py` `cec5c2b792dd36e4d5710a83a295dec1821c529e7de5e665d73843c90b56bdfc`,
`test_replay_gate.py` `801488e6743bbae469a196aaeb249e5e870c18e4e78438c02d8772dfab4910ad`.