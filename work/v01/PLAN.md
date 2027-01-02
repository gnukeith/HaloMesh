# V01 PLAN - independent reachability audit of the D86 sharded-sampling mismatches

Role: verification lead V01. Lane: correctness of the sharded speculative sampling path.
Writable: work/v01/ only. CPU 8, one job. No device, no approvals, no repo edits.

## Current full path / cost

Unfiltered positive-temperature speculative decode with more than one row per run:

1. spec.cpp:546 / spec.cpp:874 spec_q_reserve enables the sharded route iff spec_unfiltered(sp)
   (runtime_internal.hpp:1621: temperature > 0, top_k == 0, top_p not in (0,1)).
2. spec.cpp:68-186 draft_sample_sharded_depth: k_logits_softmax_stats<<<n,256>>> (FP32
   per-thread sum, local max, saves the raw row into the Q slab) -> exchange_softmax_stats
   -> combine_sharded_softmax_stats (collectives.cpp:928) -> host Rng(mix64_spec(seed ^
   step*PHI ^ seq<<32 ^ (emitted*131+1000+depth))) -> select_sharded_owner
   (collectives.cpp:956) -> owner-only k_logits_sample_shard<<<n,256>>> ->
   exchange_sharded_samples -> q_d = exp(double(logit)*double(inv_t) - double(max_v)) /
   sum_v, guarded 0 < q_d <= 1.
3. forward.cpp:2354-2735 verify_sharded_unfiltered_batch: k_logits_verify_stats -> same
   combine/owner helpers -> per row Rng(mix64_fwd(seed ^ step*PHI ^ seq<<32 ^ (emitted+r) ^
   DOM)); accept iff u*q_d < p_d; on reject one k_logits_residual_sum plus
   k_logits_sample_residual, or the CPU all-gather fallback when the FP32 residual total
   is 0; if every draft row accepted, one bonus k_logits_sample_shard.
4. Dense host law this is contractually equal to: forward.cpp:3133-3199 build_distribution
   + sample_distribution (math.cpp:428, math.cpp:674) on the same mix64_fwd seed and the
   same draw indices (accept = draw 1, residual = draw 2, bonus = draw 1).

## Work to remove

D86 asserts four full-vocabulary host-reconstructed mismatch classes against the dense
host law: draft draw, bonus draw, residual draw, acceptance. Per class I decide whether
it is a real production defect, a fixture artifact, or a launch-order artifact, and rank
them by expected incidence.

## Assumptions I will not grant

- That D86's CPU kernel simulation is faithful. I re-derive it from runtime_ops.hip and
  check reduction order, tile gate, ballot/ctz reduction, last-positive fallback, casts.
- That a flat row is irrelevant because it is unrealistic. Reachability is a property of
  the code path; I separately quantify incidence on a realistic-shaped row.
- That host expf and device expf agree. All my witnesses use exact integer or
  power-of-two weights (expf(0) = 1, expf(-1000) = 0, flat ties), so no transcendental
  library difference can move them.

## Conditional end-to-end opportunity

If the dominant defect is one pure rounding step with a zero-cost exact fix, the sharded
draw becomes exact against the float-prefix bucket structure at no device cost, and the
remaining question collapses to a stated precision contract instead of a per-draw
disagreement.

## Counterargument I must survive

A reviewer could say the FP32 prefix sums already lose mass, so fixing one cast buys
nothing. I therefore measure the cast effect and the prefix-absorption effect separately.

## Minimal disproof

For each claimed class: one arithmetic-only input plus one production-legal parameter
tuple (seed, step_id, seq_id, emitted, depth/row) that reproduces it, the same input
with the proposed correction, and the same input with a deliberately wrong correction.

## Exactness

Decisive quantities are reported as raw IEEE bit patterns, not formatted decimals.

## Independent validation

Production host functions are extracted verbatim by line range against a SHA256 of the
source files rather than retyped. Only the four HIP kernels are simulated, and each
simulation line cites its runtime_ops.hip line.

## Future isolated hardware protocol

Staged and read-only, no approvals from me: replay the exact witness vectors on device
with pinned binary, libm, ISA and wave mode, and compare raw bits. Not run here.

## Retention and fallback experiment

Negative findings are kept. Where a class turns out to be a fixture artifact I say so
explicitly and keep the evidence rather than deleting it.

## Inputs actually used

- reference-v8/kernels/runtime/src: runtime_ops.hip, collectives.cpp, spec.cpp,
  forward.cpp, math.cpp, runtime_internal.hpp (read); loader.cpp (grep for head_rows /
  head_off only).
- cycle/d86: ref_indep.hpp, review_test.cpp (read; review_test.cpp compiled read-only
  to record its own output, not used as a dependency of my verdicts).
- cycle/a75: REPORT.md (read, designated input). probe.cpp and run.sh hashed for
  provenance only, not compiled or linked, to keep this audit independent.
- Not read: any J*-review.md, any other cycle/* directory, reference-db0143,
  reference-wave8, reference-v8/control-plane, reference-v8/kernels/transport,
  reference-v8/kernels/hip, reference-v8/kernels/tests, runtime/tests/test_runtime.cpp,
  any other runtime/src file, CMakeLists.txt, AGENTS.md, PERF_LEDGER.md.
- No network.
