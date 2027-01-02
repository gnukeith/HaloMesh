# D129 PLAN: F challenger, production random-tape indexing

## Decision
Judge A111's fixed-seed sampled mismatch claim by independently deriving V's
production RNG key/index equations, executing one-reject/seven-successes under
two valid schedules, and separating target-law identity from seed replay,
host-model assumptions, and wrong-ID errors. No review authority; no approval.

## Current path / cost
No engine change. Read-only source derivation from V (../reference-v8/kernels):
- forward.cpp:496-506 (mix64, filtered_rng), 550-579 (sample_row),
  2491-2532 (sharded lossless verify), 3034-3040 (propose at end of step),
  3133-3200 (dense lossless verify rows), 3293-3322 (emit before propose)
- spec.cpp:12-19 (spec mix64 without +G), 129-130 (sharded DFly draft key),
  846-940 (DFly dense draft loop; line 930-931 key), 1134-1224 (plan/propose)
- math.cpp:191-199 (Rng::next/uniform01), 674-687 (sample_distribution)
- runtime_internal.hpp:375-381 (Rng seed==0 fallback), 605 (emitted),
  657-678 (draft_cap), 750-758 (kDflyRows=6 => max k=5), 1662-1676 (plan/rows)
Input fixture/claim from compare-v1/a111 (PLAN.md, REPORT.md, recovery.py,
results.txt). The coordinator's lock is core 5; all execution uses
`flock -x .../limits/5 taskset -c 5` in this directory.

## Work to remove
Nothing in V or a111. This study adds only work/d129 artifacts; no engine,
global, input, or other checkout edit. Delete scratch before finishing.

## Assumptions (stated as test conditions, not production facts)
- Lossless general-q dense or sharded verification path (forward.cpp DOMAIN).
- Synthetic 2-token dyadic law from a111/recovery.py:58-60; q=p except the
  designated bad row where supports are disjoint.
- All 8 lanes active, emitted starts at 1, step ids consecutive 101..103,
  permissive DFly caps (k<=5), no EOS/max_tokens/context clipping, no suffix
  hits/deferred offers, no other batches between steps.
- A111 quota() is an experimental schedule, not production draft_cap().

## Conditional end-to-end opportunity and counterargument
A111 says a changed schedule failed fixed-seed sampled comparison and therefore
keeps original schedule for schedule-critical seed replay. Counterargument:
production keys are per (seq_id, step_id, emitted/r, depth, domain), so fixed-seed
token identity across schedules is not a target-distribution invariant; exact
rejection sampling preserves the target law. Only a proof that production
indexing forces a *different* first divergence or that A111 used wrong IDs/keys
would refute its host claim; only a real target-law change would refute safety.

## Minimal disproof / test
Implement production Rng/mix/key equations directly from cited lines, plus the
a111 one-reject (lane 0, row r=1 / j=2) at H=10 fixture under K3 and recovery
schedules. Compare per-lane outputs/tapes; locate first unequal output; inspect
row role and keys at that output. Add negative controls with unchanged counters
(slot-order/packing permutation; identical peer lanes; unchanged-key prefix),
wrong-ID counterfactuals, q!=p and alternative-domain/step-shift sensitivity.
Refute A111 if first unequal output != 6, if peers differ, if A111 key formulas
differ from production for the modeled path, or if the divergence is target-law.

## Exactness
Integer hashing/masking exact mod 2^64/2^32; uniform01 is 53-bit exact;
dyadic law exact with Fractions; acceptance inequality and residual sampling
checked alternately by exact rational enumeration and production cumulative
sample order. No floating-point model claims beyond these fixtures.

## Independent validation
Single self-contained script, inputs re-hashed, affinity/core check, bounded
generators, deterministic output diff. No import of a111 code at runtime.
No upstream code executed; source read only.

## Future isolated hardware protocol (not run)
Only after authorized, independently reviewed native test with identical step
plans/seeds on real target weights could confirm real-model seed divergence and
parity. This study makes no hardware, rate, or deployment claim.

## Retention / fallback
Retain schedule-specific fixed-seed replay tests where a seed tape is mandatory;
do not claim cross-schedule seed identity. Target-law equivalence tests must be
distributional (or exact-rational for fixture laws), not fixed-seed token equality.
Fallback to original schedule on any required seed-replay gate failure.
