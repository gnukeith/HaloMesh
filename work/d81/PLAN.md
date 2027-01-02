# D81 review plan: finite probability comparator f06 vs d63

## Scope and inputs (read-only)
- `cycle/f06/replay_gate.py` and `cycle/f06/test_replay_gate.py` (new)
- `cycle/d63/replay_gate.py` and `cycle/d63/test_replay_gate.py` (old)
- All scratch/artifacts under `work/d81/`; synthetic local data only; CPU 6; one job;
  no sockets, network, private inputs, hardware calls, approvals, or input writes.

## Current path and cost
- d63 normalizes recorded logprobs in place (`lp - shift`) and uses normalized
  doubles for greedy/top_k/top_p/min_p ordering and thresholds; min_p threshold
  is `max(lp) + log(min_p)`; TV sums are sequential.
- f06 stores raw recorded logprobs plus per-position shift, applies shift only when
  forming binary64 probabilities `exp(lp - shift)`, orders by raw logprobs with
  lower-id tie break, decides min_p boundary with exact integer mantissa/exponent
  comparison, and sums TV terms with `math.fsum`.
- Cost: O(vocab) per compared position for probabilities, differences, support
  selection, and mass normalization; O(vocab log vocab) for sort when top_k>0 or
  top_p<1; memory O(vocab) per position plus O(count) shifts. Persistent scratch
  limit 256 MiB.

## Assumptions / chosen finite semantics to test
1. A recorded vector is binary64 logprobs <= 0; raw mass is
   `abs(fsum(exp(lp)) - 1) <= 1e-6`, shift is `log(fsum(exp(lp)))`, and finite
   normalized probability is `p_i = fl(exp(lp_i - shift))` (binary64).
2. Ranking for greedy, top_k, and top_p prefix order uses raw recorded logprobs
   descending, ties by lower token id; normalization must not collapse strict
   rank of distinct recorded logprobs.
3. top_p support is the smallest prefix in that order whose exact sum of finite
   p_i reaches `top_p * sum_i p_i` exactly (no epsilon).
4. min_p keeps `p_i >= min_p * max_j p_j` decided on exact binary64 values of
   p_i, min_p, and max_j p_j (not rounded product or log space).
5. TV = `0.5 * fsum(|p_i - q_i|)` and effective TV after support
   renormalization are invariant to vocabulary permutation when both sides are
   permuted together; subnormal probability differences are included.

## Review work / what to remove
- Diff d63 -> f06 and inspect all changed call paths and internal callers.
- Run/verify all 84 existing tests plus 5 new tests in f06 under CPU 6 with
  `TMPDIR=work/d81/tmp`, `PYTHONDONTWRITEBYTECODE=1`, one job; confirm d63
  behavior on new tests as control.
- Build an independent exact-rational oracle script in `work/d81/` for small
  finite vectors: raw-rank checks, exact top_p/min_p boundary decisions using
  `Fraction.from_float` over the gate's valid finite probabilities (and an
  independent high-precision check of exp/log rounding where feasible), TV
  permutation/subnormal tests including adjacent doubles/subnormals.
- Search adversarially for the smallest falsifying witness to f06 claims:
  normalization rank collapse, min_p rounded-product/equality boundary,
  top_p threshold ceil/ordering/zero-probability edge, TV permutation or
  subnormal order dependence, support mass zero/empty, shift array bounds.
- Inspect elapsed time and memory scaling of `_parse_logprobs`,
  `_effective_support`, `_distribution_metrics`, and `verify` on synthetic
  bounded witnesses.

## Conditional end-to-end opportunity and counterargument
- If f06 is exact for the chosen finite semantics, it can replace d63's
  probability comparator without changing tolerances (1e-6) or the 84 existing
  tests. Counterargument: exact thresholds can expose legacy fixtures or
  d63-specific artifacts; any mismatch must be reported, not silently tolerated.

## Minimal disproof / exactness / independent validation
- Minimal disproof: one small synthetic vector + controls + emitted token where
  f06 verdict differs from the exact rational oracle, or a permutation/subnormal
  witness where TV or support changes. Exactness checked with integer/Fraction
  arithmetic on binary64 values; independent of f06's helper implementations.
- Also verify d63 fails the same witnesses (control showing revision fixes them)
  and check no overfit to the five added tests.

## Future isolated hardware protocol / retention / fallback
- Offline CPU-only comparator; no hardware protocol needed. Report exact command,
  checksums, elapsed/memory measurements, verdict, and bounded-support limits.
  Fallback: if a f06 defect is found, retain d63? no: report falsifying witness
  and smallest suggested fix in REPORT.md; do not edit shared inputs.
