# D95 review plan — independent challenge of A79

## Question
Are A79's fast decision enclosure and bounded exact repair (cycle/a79/check.cpp) sound for every dense binary64 CPU full-support decision case, and does cycle/a79/cost.py honestly cover exchange fields, serial phases, and fallbacks against reference-v8/kernels and A77?

## Scope and inputs
Read-only inputs only: `cycle/a79/{PLAN.md,check.cpp,cost.py,run.sh,inputs.sha256}`, `cycle/a77/*`, `cycle/d86/*`, `reference-v8/kernels/*`. Scratch and artifacts only under `work/d95`. No writes to inputs, no HIP/Cargo/network/listeners/agents.

## Current path / cost (from source)
- Host dense binary64 path (`runtime/src/math.cpp` build_distribution/sample_distribution; `forward.cpp` verify_one_row) computes `maxv=max double(x)*inv_t`, scalar `std::exp(x*inv_t-maxv)`, sequential sum, `probs[i]*=1/sum` (same sequential sum for total), strict `u*total < acc`, residual `max(p-q,0)` sequential, one/two RNG draws.
- Device sharded unfiltered path (`collectives.cpp`, `runtime_ops.hip`, `spec.cpp`, `forward.cpp`) uses FP32 max/sum/residual and exchanges small inline packets; D86 exposed parity divergences.
- A79 avoids full-vector exchange/ordered handoff on easy rows: exchange local max (4-byte float logit suffices by monotonicity), local sum (8-byte double), tolerances 4g (`at`), 16g (CDF/total), 32g (residual); repair computes dense sequential sum/residual when a bound is inconclusive or candidate misses.

## Assumptions to falsify or narrow
1. A79 grouped-vs-sequential sum, reciprocal/normalization, and interval boxes 4g/16g/32g contain production dense values on flat, subnormal, adversarial-sum, cancellation, and boundary rows.
2. Fast accept (`u*b.hi<a.lo`), fast reject (`u*b.lo>=a.hi`), residual candidate guard, rank-boundary skip, and exact replay preserve token, accepted flag, status, and exact RNG draw trace.
3. `max` can be exchanged as 4-byte float logit; local sums as 8-byte doubles; zero-support, invalid qd, subnormal qd, residual zero/underflow, and miss/repair paths match production.
4. `cost.py` phases cover all fields, chunking, and serial dependencies for A79 and device paths; undercharged phases/fallbacks identified.
5. Scope: unfiltered full-support, finite logits, temperature>0, K=3 drafts/target rows. Filtered (top_k/top_p), greedy, nonfinite logits, device FP32 parity not covered by A79 evidence.

## Work to remove / avoid
No engine changes. Reject any claim of hardware speed. Delete scratch outputs after preserving compact results.

## Minimal disproof / executable validation
- Build a blind C++ differential harness in `work/d95` that includes verbatim A79 `check.cpp` definitions (`#define main a79_main`) plus extracted reference production functions from `reference-v8/kernels` (same sed extraction as A79 run.sh, run in scratch), with release FP flags `-O3 -fno-fast-math -ffp-contract=off -std=c++20` and assertions enabled.
- Directed rows: small n=3/6, full V flat, one-hot + -745/-1000, near-boundary tail rows, ties, ±0, subnormal exp, 256-big + tiny mass hostile rows, cancellation p≈q/disjoint residual, zero-residual, forced invalid/zero qd, u near 0/1/unit ulps.
- Differential vs reference build_distribution/sample_distribution/verify_one_row: token, accepted, status, RNG state/draw count; report stat accFix/miss/repair counts and any assertion/bound violation.
- Synthetic-weight worst-case summation/bound search for `at()`/audit constants; max-float-exchange bitwise test vs production maxv.
- Cost audit script: recompute A79/device/A77 phase bytes and calls from source call shapes, including mixed reject/hit, chunking, and repair serial handoffs; identify undercharges.
- Negative controls: deliberately mutated candidate guards must fail assertions; verify baseline passes.

## Exactness / independent validation
Strict IEEE binary64, FE_TONEAREST, no fast math/FMA contraction; compare against extracted production code. Reviewer verdict separate from A79's reported 24616 cycles.

## Future hardware protocol (not run here)
Only after independent review/independent reviewer: matched libm/FP flags, field layout, packet replay, error/EOS/rollback, bracketed warm controls across solo/8-stream 409600-token contexts, TTFT/decode/prefill/task success. No deployment/sign-off.

## Retention / fallback
Keep A79 common-max enclosure only if bounds and RNG/status parity survive hostile cases; otherwise retain the separating example and narrow alternative. Any ordered repair must be charged as serial rank handoff. A79 all-hit model already exceeds device path in phases, so no production default is justified by this study.
