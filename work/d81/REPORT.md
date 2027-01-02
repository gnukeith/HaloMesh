# D81 review report: finite probability comparator f06 vs d63

## Scope and constraints

- Inputs (read-only): `cycle/f06/replay_gate.py`, `cycle/f06/test_replay_gate.py`,
  `cycle/d63/replay_gate.py`, `cycle/d63/test_replay_gate.py`.
- Review copy under `work/d81/copies/`; original input hashes rechecked with
  `sha256sum -c work/d81/input_checksums.txt` (all OK). No input writes.
- Synthetic local data only, CPU 6 (`taskset -c 6`), one job at a time, no
  sockets, network, private inputs, hardware calls, or approvals.
- Python 3.15.2, Linux x86-64, glibc.

## What the revision changes

1. `replay_gate.py:527-530` adds exact binary64 mantissa/exponent extraction.
2. `replay_gate.py:533-565` adds exact `min_p` support filtering on finite
   normalized probabilities (`p >= min_p * max(p)`), using a rounded-product
   fast path and exact integer comparison only when `p == fl(min_p * peak)`.
3. `replay_gate.py:568-616` uses recorded raw logprobs for greedy/top_k/top_p
   ordering and exact integers for top_p prefix mass. Greedy/top_k/top_p order
   is no longer taken from pre-normalized doubles.
4. `replay_gate.py:658-702` stores raw recorded logprobs plus a per-position
   shift instead of storing `lp - shift`; probabilities are formed later as
   `math.exp(lp - shift)`.
5. `replay_gate.py:1169-1215` computes full and effective TV with `math.fsum`
   (`0.5 * fsum(differences)`) so metric values are invariant to vocabulary
   permutation.
6. `test_replay_gate.py` adds 5 tests (`F06NumericalRegressionTests`); the 84
   existing tests and all tolerances (`1e-6`) are unchanged.

## Verdict

Core numerical revision passes all 89 f06 tests (84 existing + 5 added), all 84
d63 baseline tests, and independent exact-rational-oracle checks on the chosen
finite semantics. No falsifying witness against the f06 numerical revision was
found in the tested scope.

One inherited boundary/contract mismatch remains worth a decision: `top_p=1.0`
is treated as "no filter", which accepts a zero-normalized-probability token
that the literal `LIMITATIONS` prefix definition would exclude. Smallest
2-token witness is below. This behavior is identical in d63 and is not introduced
by f06's arithmetic changes, but it is a top_p boundary edge.

## Findings

### Should fix / clarify contract: `top_p = 1.0` accepts zero-probability tails

- Location: `replay_gate.py:579`, `replay_gate.py:583`, `replay_gate.py:624-629`,
  compared with `LIMITATIONS` at `replay_gate.py:81`.
- Failure scenario: vector `[0.0, -1000.0]`, temperature `0.7`, `top_k=0`,
  `min_p=0.0`, `top_p=1.0`. Raw mass is exactly `1.0`, normalized
  probabilities are `[1.0, 0.0]`. Emitted token `1` is accepted as PASS
  (`top_p_one_witness.log`). The literal limit wording ("smallest descending
  prefix whose exact cumulative recorded mass reaches top_p times full recorded
  mass") yields prefix support `{0}`, so token 1 should be outside support.
- Boundary proof: with `top_p = nextafter(1.0, 0.0)`, the same token is rejected
  (`sampled_selection_outside_support`); with `top_p=1.0` and `min_p=5e-324`, it
  is also rejected. Only the exact `top_p=1.0` special case skips the filter.
- d63 control: same PASS for the same witness (inherited, not a regression).
- Suggested fix: either document explicitly that `top_p=1.0` disables top_p
  truncation (and decide whether zero-probability emitted tokens are allowed
  when all filters are disabled), or make the top_p prefix active at `1.0` and
  reject zero-mass emissions. Update `LIMITATIONS` to match the chosen rule.

### Should fix (performance, non-blocking): extra O(V) TV difference lists

- Location: `replay_gate.py:1189-1208`.
- Failure/risk: f06 materializes `differences` and `effective_differences` as
  full Python float lists. At V=1,000,000 full-filter `_distribution_metrics`,
  peak process VmHWM is 353,452 kB vs 298,544 kB in d63 (+54.9 MiB), while
  elapsed is slightly better (0.392 s vs 0.478 s). At V=1,000,000 wide-exponent
  top_p, f06 peaks at 441,308 kB and 1.375 s. Extrapolating linearly to
  `MAX_VOCAB=2,000,000` gives roughly 700-880 MiB peak per comparison call.
  `MAX_LOGPROB_WORK=8,000,000` bounds entries, not per-vector peak memory.
- Suggested fix: feed a generator/two-pass loop into `math.fsum` while tracking
  the max, or at least avoid both full difference lists simultaneously. Keep
  `math.fsum` for multiset/permutation invariance.
- Minor parse note: `replay_gate.py:630` builds the normalized probability list
  for any active filter, including top_k-only where it is unused. V=200k
  `_parse_logprobs` top_k=1 was 0.0638 s vs d63 0.0601 s (about 6% slower);
  no-filter and top_p paths were faster/no worse and lower memory
  (`bench_parse.log`).

### Portability / exactness limitation: binary64 primitives are platform libm

- Chosen finite semantics used by the oracle: recorded logprobs are binary64;
  `probability_sum` is the binary64 result of `math.fsum(math.exp(lp))`; shift is
  binary64 `math.log(probability_sum)`; finite normalized probability is
  binary64 `math.exp(lp - shift)`; all threshold, ordering, and TV decisions are
  then compared with exact rationals (`Fraction`).
- Verified on this platform: `math.fsum` matched exact rational rounded sums in
  all tested lists including subnormal-heavy permutations. However CPython's
  docs note possible non-Windows extended-precision double rounding in `fsum`.
- `math.log` and `math.exp` on this system are not always correctly rounded
  relative to high-precision Decimal (1 ulp examples in `check_libm2.log`: log
  of `0.26928806563431096`, exp of `-174.80063604775833`; 3,000 near-1 log
  samples had 0 mismatches). Exact boundary verdicts are therefore exact
  relative to the computed binary64 probabilities, but at a 1-ulp boundary two
  libm/platform implementations could disagree. No f06 arithmetic bug follows;
  this should be documented as part of the finite-semantics contract.

### Test notes (non-blocking)

- Control: running the 5 new f06 tests against d63 produces 22 subtest failures
  in tests 01-04 (`d63_vs_f06tests.log`). `test_f06_05_exact_small_vocabulary_oracle`
  passes on d63 too; the class docstring that "this class is red on the
  published file" is true only at class level, not per test.
- `test_replay_gate.py:3586-3596` `_oracle_support` returns a single lowest-id
  argmax for `temperature == 0`, while the documented greedy validation accepts
  any argmax (`replay_gate.py:620-623` and existing greedy tie test). Current f06
  tests only call this oracle at temperature 0.7, so it is latent; future
  temperature-0 oracle tests would contradict the chosen greedy contract.

## Independent oracle results

Exact rational oracle scripts and logs are listed below. All use `Fraction`
for sums, thresholds, products, and comparisons; raw-mass sums are checked
against exact rounded `Fraction` sums.

- `adversarial_helpers.py` / `helpers.log`:
  - `_scaled_exact`: 20,002 values (normal/subnormal/zero/random bit patterns),
    0 mismatches against `Fraction(m)*2**e`.
  - `_at_least`: 50,000 random boundary-rich comparisons, 0 mismatches.
  - `_effective_support`: 67,239 cases (random vectors plus targeted top_p
    exact-ratio and min_p exact-ratio/rounded-product boundaries, subnormals,
    zeros, ties), 0 mismatches.
- `oracle_public.py` / `public_support.log`: 9,419 public `verify_evidence`
  selection checks across 180 generated valid vectors and boundary controls,
  0 failures.
- `min_witness_search.py` / `min_witness_search.log`:
  - 200,000 random 2-token valid-distribution searches found 0 normalization
    rank collapses (3 tokens were required for the independent witness).
  - 113,496 cases where `p == fl(min_p*peak)` but exact predicate disagrees
    with naive `p > limit`; f06 matched exact support in all sampled examples.
- `oracle_rank_boundary.py` / `oracle_rank_boundary.log`:
  - Independent 3-token rank-collapse witness
    `[-2.0, -1.9999999999999998, -0.3156297512066176]`, raw mass
    `1.0000000000000002`, shift `2.2204460492503128e-16`; subtracting shift
    collapses the top two raw values to `-2.0` in d63. f06 raw order is
    `[2, 1, 0]`; oracle supports: full `{0,1,2}`, top_k=1 `{2}`, top_k=2 `{1,2}`,
    top_p=5e-324 `{2}`, top_p=0.8 `{1,2}`, top_p=0.5 `{2}`, min_p=0.5 `{2}`.
    f06 matches on every emitted token and all 7 control sets; 0 failures.
  - `d63_control_witness.py` / `.log`: d63 wrongly accepts emitted token 0 and
    rejects token 1 for top_k=2 and top_p=0.8 on the same witness.
- `oracle_metrics.py` / `oracle_metrics.log`: 89 pair-metric checks (explicit
  subnormal, shift-difference, support-mismatch, TV-boundary cases plus random
  pairs), 0 failures; all four reported metrics match Fraction oracle fields.
- `perm_subnormal.py` / `perm_subnormal.log`:
  - All 5,040 permutations of the f06 TV fixture give one distinct metric tuple
    `(9.999999999732445e-07, 1.0000000000000002e-06, 9.999999999732445e-07,
    1.0000000000000002e-06, False)`, exactly equal to the rational oracle.
  - Random permutation/subnormal metrics all match; explicit subnormal pair
    `([0.0, log(5e-324), log(5e-324)], [0.0, log(1e-323), -1000.0])` gives
    full and effective TV both `5e-324` (0.5 * fsum = 5e-324).
- `oracle_multiposition2.py` / `.log`: multi-position evidence with three
  different vectors, different raw mass shifts, and min_p=0.2 gives expected
  max fields `0.04999999999999999` and passes/fails exactly as oracle; greedy
  multi-position argmax checks reject bad position 0 and position 1.
- `top_p_one_witness.py` / `top_p_one_witness.log`: boundary witness described
  in Findings.
- `boundary_checks.py` / `boundary_checks.log` boundary observations:
  - Nonuniform dyadic vector derived from logs `[log .5, log .25, log .125,
    log .125]` has finite normalized probabilities
    `[0.5, 0.25, 0.12500000000000003, 0.12500000000000003]`, exact total
    `18014398509481985/18014398509481984 > 1`; f06 matches exact prefix support
    at top_p `0.75`, `nextafter(0.75,0)`, `nextafter(0.75,1)`, `0.5` and below,
    `0.875`, subnormal top_p `5e-324`; 0 mismatches.
  - Subnormal min_p example with raw mass `1.0000005`, `peak=0.99999950000025`
    and token `p=5e-324`: exact limit `5e-324*peak < 5e-324` so token is
    included; f06 includes it, and excludes it at min_p=1e-323.

## Existing tests and tolerances (mandatory)

- `f06_suite.log`: `Ran 89 tests in 1.085s`, OK (84 existing + 5 added).
- `d63_suite.log`: `Ran 84 tests in 1.081s`, OK.
- Tolerances unchanged: `PROBABILITY_TOLERANCE=1e-6`,
  `TOTAL_VARIATION_TOLERANCE=1e-6`, `LOGPROB_SUM_TOLERANCE=1e-6`.
- Existing 84 tests in `test_replay_gate.py` are untouched by the diff (only
  the F06 class is appended).

## Elapsed and memory complexity

- Parsing: O(W) entries; raw values stored as `array('d')` (8 bytes/entry), plus
  one shift per completion position (8 bytes/position). Validation is O(V) per
  position; sampled filters build O(V) probability lists, add O(V log V) sort
  for top_k/top_p, and exact top_p big-int work bounded by the binary64 exponent
  span (at most about 1,127 bits; measured linear in V).
- Metrics: O(V) time per aligned position (two probability lists, two raw
  slices, support sets, TV difference lists, optional sort O(V log V)); peak
  O(V). Measured direct `_distribution_metrics` (`bench_metrics.log`):

| V | case | f06 elapsed / VmHWM | d63 elapsed / VmHWM |
|---|---|---|---|
| 500,000 | full | 0.231 s / 182,880 kB | 0.230 s / 155,360 kB |
| 500,000 | min_p | 0.166 s / 135,116 kB | 0.215 s / 123,396 kB |
| 500,000 | top_k | 0.295 s / 197,948 kB | 0.327 s / 186,020 kB |
| 500,000 | top_p | 0.698 s / 226,712 kB | 0.664 s / 214,980 kB |
| 500,000 | wide-subnormal top_p | 0.704 s / 226,748 kB | 0.711 s / 215,012 kB |
| 1,000,000 | full | 0.392 s / 353,452 kB | 0.478 s / 298,544 kB |
| 1,000,000 | wide-subnormal top_p | 1.375 s / 441,308 kB | not run |

Parse checks at V=200,000 (`bench_parse.log`): top_k=1 f06 0.0638 s / 72,720 kB
vs d63 0.0601 s / 72,648 kB; no-filter f06 0.0245 s / 23,836 kB vs d63 0.0358 s
/ 31,644 kB; top_p=0.9 f06 0.1264 s / 77,896 kB vs d63 0.1319 s / 84,452 kB;
min_p=0.5 f06 0.0608 s / 48,740 kB vs d63 0.0621 s / 47,984 kB.

## Commands run (CPU 6, scratch under work/d81)

```text
sha256sum cycle/f06/* cycle/d63/* > work/d81/input_checksums.txt
cd work/d81/copies/f06 && TMPDIR=.../work/d81/tmp PYTHONDONTWRITEBYTECODE=1 \
  taskset -c 6 python3 test_replay_gate.py > ../../f06_suite.log 2>&1
cd work/d81/copies/d63 && TMPDIR=... PYTHONDONTWRITEBYTECODE=1 \
  taskset -c 6 python3 test_replay_gate.py > ../../d63_suite.log 2>&1
cd work/d81/copies/control_d63_f06tests && PYTHONDONTWRITEBYTECODE=1 \
  TMPDIR=... taskset -c 6 python3 -m unittest -v \
  test_replay_gate.F06NumericalRegressionTests > ../../d63_vs_f06tests.log 2>&1
cd work/d81 && for s in adversarial_helpers oracle_public oracle_rank_boundary \
  d63_control_witness top_p_one_witness perm_subnormal min_witness_search \
  check_libm2 oracle_metrics oracle_multiposition2 boundary_checks; do \
  PYTHONDONTWRITEBYTECODE=1 taskset -c 6 python3 "$s.py"; done
# plus bench_metrics2.py and bench_parse.py loops in bench_metrics.log/bench_parse.log
sha256sum -c work/d81/input_checksums.txt
```

## Input and artifact checksums

Input checksums (`work/d81/input_checksums.txt`):

```text
10781083b15ae4a0d3231b3ff6c4a644d3e324b1bfaf1e546765728fe3cc07c3  cycle/f06/replay_gate.py
1f5618d983287253e65152456001dd09885b2ea34bdbc9db687610dfba9a842e  cycle/f06/test_replay_gate.py
cec5c2b792dd36e4d5710a83a295dec1821c529e7de5e665d73843c90b56bdfc  cycle/d63/replay_gate.py
801488e6743bbae469a196aaeb249e5e870c18e4e78438c02d8772dfab4910ad  cycle/d63/test_replay_gate.py
```

Relative artifacts under `work/d81/`:

- `PLAN.md`, `REPORT.md`, `input_checksums.txt`, `artifact_checksums.txt`
- `replay_gate.diff`, `test_replay_gate.diff`
- `f06_suite.log`, `d63_suite.log`, `d63_vs_f06tests.log`
- `helpers.log`, `public_support.log`, `oracle_metrics.log`,
  `oracle_rank_boundary.log`, `d63_control_witness.log`,
  `perm_subnormal.log`, `min_witness_search.log`, `check_libm2.log`,
  `top_p_one_witness.log`, `boundary_checks.log`, `oracle_multiposition2.log`
- `bench_metrics.log`, `bench_parse.log`
- scripts: `adversarial_helpers.py`, `oracle_public.py`, `oracle_metrics.py`,
  `oracle_rank_boundary.py`, `d63_control_witness.py`, `perm_subnormal.py`,
  `min_witness_search.py`, `check_libm2.py`, `top_p_one_witness.py`,
  `oracle_multiposition2.py`, `bench_metrics2.py`, `bench_parse.py`
- private read-only copies: `copies/f06/`, `copies/d63/`,
  `copies/control_d63_f06tests/`

## Limitations and fallback

- Bounded support, not exhaustive proof over all binary64 vectors/controls;
  fuzz/targeted bounds are the counts above. All data synthetic.
- One Python/glibc build; fsum/libm portability limits described above.
- No live inference, hardware, network, sockets, private inputs, or approvals.
- Fallback: retain f06's raw-rank, exact min_p, and fsum TV changes; do not
  revert to d63, which fails rank, min_p boundary, and TV permutation tests.
  Resolve the top_p=1.0 contract decision before treating that boundary as
  finalized.
