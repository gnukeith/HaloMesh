# F06 plan — numerical correctness of the published d63 offline comparator

Lane: F01 correctness support. Input: `review/cycle/d63` (`replay_gate.py`,
`test_replay_gate.py`, 84 tests). Work area: `work/f06`. CPU core 8, one job.

## Current full path and cost

`replay_gate.py` validates a replay evidence bundle. Per completion position it
parses a full-vocabulary recorded logprob vector, normalizes it, checks that the
emitted token lies in the effective support (greedy / top_k / top_p / min_p), and
later compares baseline vs candidate distributions with max-abs and total
variation (TV) metrics. Cost is O(count x vocab) float work, bounded by
`MAX_LOGPROB_WORK = 8_000_000`. Three steps in that path are numerically
unsound; all three are confirmed by direct probe against the published file
(`logs/probe-original.log`, `logs/probe2-original.log`, `logs/probe3-original.log`).

## Work to remove

1. **Normalization destroys strict rank.** `_parse_logprobs` stores
   `lp - shift` rounded to binary64. Two distinct recorded logprobs 1 ULP apart
   round onto the same double, so greedy argmax, top_k and top_p ordering all
   change. Probe: `[-1.0, -0.9999999999999999, -1.330892889761888]` normalizes to
   `[-1.000000099999995, -1.000000099999995, -1.3308929897618829]`; the emitted
   token index 0 is accepted although index 1 is the recorded argmax.
2. **min_p decided in rounded log space.** `max(logprobs) + math.log(min_p)`
   rounds twice and cannot separate a 1-ULP pair. Probe at min_p = 0.5: the
   published gate keeps both `[-0.49648450649533293, -1.1896316870552783, ...]`
   and the same vector with entry 1 raised one ULP, while the exact decision
   (real arithmetic and exact integer ratio on the finite probabilities) is
   exclude / include.
3. **TV accumulated in index order.** `full_tv += difference` is
   order-dependent. Probe over all 5040 permutations of the same pair
   `[a,b,x,y,x,z,w]` / `[b,a,y,x,z,x,w]`: 1064 give 9.999999999999997e-07
   (PASS), 1344 give exactly 1e-06 (PASS), 2632 give 1.0000000000000002e-06
   (FAIL). The correctly rounded value is 1.0000000000000002e-06, so the
   published verdict is both wrong and permutation dependent.

## Assumptions

- The documented contract in `LIMITATIONS` is the specification: recorded
  logprobs are the full conditional distribution before truncation; greedy
  emitted token must be an argmax; sampled emitted token must lie in the
  intersection of top_k, top_p (smallest descending prefix whose exact
  cumulative recorded mass reaches top_p times full recorded mass, no epsilon)
  and min_p (`p >= min_p * max_p`), ties ordered by lower token id.
- "Recorded mass" means the finite normalized probability the gate already
  forms; I keep that construction bit-identical so existing tests and the
  existing tolerance contract are untouched.
- Ranking is a property of the recorded inputs: subtracting a constant shift is
  strictly monotone in the reals, so the order of the recorded values equals the
  order of the exact normalized values, and only the rounded normalized doubles
  lose it.

## Conditional end-to-end opportunity and counterargument

This is a correctness lane, not a speed lane: no decode, prefill or TTFT claim
is made and no engine path is touched. The end-to-end effect is that a replay
gate stops accepting a wrong emitted token and stops returning a verdict that
depends on vocabulary ordering. Counterargument: all three inputs are knife-edge
(1 ULP separations and a TV exactly 1 ULP above tolerance), so on ordinary
evidence the published gate and the fixed gate agree; the fix matters only where
the gate is used to adjudicate a disagreement, which is exactly its purpose.

## Minimal disproof

Each error is falsified by a test that fails on the published file and passes on
the fixed file: rank survival through normalization for greedy/top_k/top_p; the
1-ULP min_p pair with an independent exact integer-ratio oracle; TV permutation
invariance over every permutation of the given pair. If any of the three still
reproduces after the fix, the fix is wrong.

## Exactness

Finite model, stated precisely:
- recorded logprobs `l_i` are the parsed binary64 values, used for all ordering
  (descending, ties by lower token id) and for the greedy argmax test;
- finite normalized probabilities stay `p_i = fl(exp(fl(l_i - fl(log s))))` with
  `s = fsum(exp(l_i))`, bit-identical to the published construction;
- top_p threshold stays an exact integer comparison, unchanged;
- min_p becomes an exact integer-ratio decision of `p_i >= min_p * max_j p_j`;
- TV becomes `0.5 * fsum(|p_i - q_i|)`, the correctly rounded sum, which is a
  function of the multiset of terms and therefore permutation invariant.

Ideal (real arithmetic) and finite results differ only where a comparison lands
within a few ULP of a threshold; that residual is measured, not assumed.

## Independent validation

- All 84 published tests, unchanged, on the fixed copy.
- New adversarial tests through the public `verify_evidence` path and at unit
  level, each red on the published file.
- An exact small-vocabulary oracle built from `fractions.Fraction` over the same
  doubles, independent of the implementation's mantissa-shift arithmetic.
- An 80-digit `Decimal` real-arithmetic oracle to measure how often the finite
  min_p model and the ideal real predicate disagree.

## Future isolated hardware protocol

None. No cluster, network, device or live inference access is used or proposed;
the gate is an offline CPU diagnostic and this change is pure Python arithmetic.

## Retention and fallback experiment

Keep the fix only if the 84 published tests stay green, the three adversarial
tests go red to green, and no published verdict for non-knife-edge evidence
changes. Fallback: revert to the published file and record the three errors as
findings; no partial or feature-flagged variant is kept.