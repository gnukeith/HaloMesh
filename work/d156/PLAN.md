# d156 plan: greedy certificate pruning on the real F6 head

## Decision

Can a per-row `(pivot = w[0], tail = sum_{j=1..5119}|w[j]|)` certificate safely prune
logit rows before the real F6 `k_head_gemv_argmax` packed dot product, and where does
validation force reading the skipped bytes?

## Inputs and references

- V = `reference-v8/kernels`: F6 kernel and dispatch in
  `runtime/src/runtime_ops.hip`, caller gate in `runtime/src/forward.cpp`,
  Markov `AddMain` caller in `runtime/src/spec.cpp`, key/tie rules in
  `runtime/src/runtime_internal.hpp`, packed decode in `hip/packed.hpp`,
  reduction in `hip/wave.hpp` and `hip/formats.hpp`, sharding in
  `runtime/src/math.cpp` and `runtime/src/loader.cpp`.
- `compare-v1/a134/proof.cpp` and `replay.sh` as executable sources only.
  Author reports/results are not read before deriving these tests.

## Hypothesis and rival

- H1: With valid per-row and per-activation summaries, the interval bound in
  `a134/proof.cpp` encloses the exact F6 FP32 dot product for every rotation and
  all `Rows` shapes of the normal all-greedy head, so the skip rule preserves
  the selected token/score and error status.
- Rival: the bound or its application fails under actual packed decode, shape
  switches, rounding, signed zero, ties, nonfinite values, stale metadata, or
  sampled/AddMain consumers.

## Independent tests to derive and run

1. Compare two independently written host models of F6 arithmetic:
   lane/group/rotation accumulation plus `dense_sum` and `sum_wave` tree.
2. Test all 80 rotation classes at K=5120, local rows 43104/43104/43072,
   adversarial exponents, cancellation, signed zero, ties, nonfinite inputs,
   valid-summary rare/full cycles, and stale metadata.
3. Test shape switches: raw vs packed values, `Rows` 1..16 (including padded
   rows and block-of-4 waves), `Exact`, `SmNt`, skipped-wave initialization,
   `AddMain` Markov bias, and sampled/mixed bypass.
4. Include mutation controls: wrong rotation, wrong reduction, broken zero
   canonicalization, wrong tie comparison (`>=`), stale metadata, and ignoring
   `AddMain` bias must each make a control fail.
5. Calculate exact byte costs and the first byte that must be read to validate
   a skipped row without trusting load-time metadata.

## Conditions and exclusions

No hardware, network, HIP/Rust builds, checkout source edits, upstream execution,
or delegation. Only native host C++ under `work/d156`, one core lock 7, bounded
memory/scratch. Evidence level is L1 math + L2 host simulation; no speed claim.

## Next named consumer

Consumer A: normal all-greedy F6 head path (`HeadProjection::prepare` ->
`head_gemv_local_argmax` -> `k_head_gemv_argmax<..., AddMain=false, ...>`).
Markov `AddMain` and sampled paths are treated separately.
