# PLAN — RC1 sharded strict-CDF threshold narrowing (reference-v8)

## Scope and current full path / cost

Target: reference-v8 `kernels/runtime/src`, read-only; all outputs live under
`work/d106/`. No HIP, network, service/config changes, hardware, agents.

Current sampling paths that consume a double uniform draw:

1. **Draft (sharded)**: `spec.cpp::draft_sample_sharded_depth` draws one
   `rng.uniform01()` per sequence/depth (spec.cpp:127-133), calls
   `select_sharded_owner`, then launches `ops::logits_sample_shard`
   (`runtime_ops.hip:1800-1872`) with `float local_target`. Two callers:
   `spec.cpp:621` (main speculative draft) and `spec.cpp:904` (DSpark/DFly
   depth draft).
2. **Bonus (sharded verify)**: `forward.cpp::verify_sharded_unfiltered_batch`
   draws one `vrng.uniform01()` per bonus row (forward.cpp:2530-2533), calls
   `select_sharded_owner`, then `ops::logits_sample_shard`
   (forward.cpp:2679-2739).
3. **Residual (sharded verify)**: acceptance consumes one draw; on rejection a
   second draw is stored as `u_res` (forward.cpp:2509-2527). For each residual
   row with finite positive total, `forward.cpp:2586-2591` calls
   `select_sharded_owner` and launches `ops::logits_sample_residual`
   (`runtime_ops.hip:1893-1970`, forward.cpp:2620).
4. **Fallbacks (double, no float threshold)**: CPU residual path when GPU total
   is non-positive/non-finite (forward.cpp:2586-2588; 2639-2674) uses stored
   `u_res` and double `p_probs/q_probs/residual`; dense verify path
   (forward.cpp:3103-3200) and sparse path (forward.cpp:3150-3172) use
   `sample_distribution` (double); non-sharded draft paths (spec.cpp:645-650,
   spec.cpp:927-932), DSpark/Dfly candidate path (dspine2.cpp:363-375, 410)
   and filtered/host paths (`sample_row` forward.cpp:574, `sample_logits`)
   use double arithmetic.

**RC1**: `select_sharded_owner` (collectives.cpp:956-978) computes a binary64
threshold `frac * double(local_sum[owner])` then narrows it with
round-to-nearest (`float(...)`). The kernels test strict `>` against binary32
CDF boundaries (`running_sum + tile_total > local_target`, `inc >
local_target`). Whenever binary64→binary32 RN rounds upward, the threshold is
above the exact binary64 draw threshold, so a float bucket boundary equal to
the rounded-up float is lost/mis-selected. All three sharded call sites share
this one host function; the fallback host paths use binary64 CDFs and strict
`<` and are not affected.

Cost of path: one host double multiply + one float narrowing + pass through
existing kernel parameter buffer per sampled row. No extra memory traffic on
device, no extra launch, no extra synchronization, no RNG draw count/order
change. Fix adds at most one `nextafterf` only when RN rounded up (branch on
host once per sampled row; negligible vs forward/RDMA).

## Work to remove / change

- Remove the round-to-nearest narrowing of the strict-CDF threshold in
  `select_sharded_owner`; replace with exact downward flooring to the greatest
  binary32 value `<= target`.
- Make invalid contract inputs explicit failures (status return) instead of
  silent clamp/default; update all three production call sites to propagate.
- Do **not** change kernels, RNG (`Rng`, `uniform01`, mix seeds), weights,
  logits, softmax stats, reductions, fallback selection, or CPU double paths.

## Assumptions and contract

- Contract inputs to `select_sharded_owner`: 3 shard weights `w[r]` finite and
  `>= 0` (including signed zero), 3 local sums finite float `>= 0`, finite
  `u_unit` in `[0,1]`, at least one active shard (`w[r] > 0 && local_sum[r] >
  0`) and finite positive total; selected owner has positive finite weight and
  positive finite `local_sum`. Outputs are written only on success.
- Target `y = frac * double(local_sum[owner])` lies in `[0, FLT_MAX]` for
  contract inputs. For `y == ±0`, canonical threshold is `+0.0f`.
- Native FP boundaries: kernel weights and binary32 prefix sums are untouched.
  The fix preserves the exact binary32 boundary comparisons for IEEE-754
  binary32 (including subnormals) without rescaling, renormalizing, flushing,
  or falling back. Device FTZ behavior is not observable here and is not
  emulated or compensated; hardware protocol below distinguishes it.

## Exactness argument (minimal)

Let `F(y) = max{ f in binary32 : f <= y }` for finite `y in [0, FLT_MAX]`.
For every binary32 `b`: `b > F(y)` ⇔ `b > y`.
- If `y` is binary32, `F(y)=y`.
- Otherwise `F(y) < y < next_f32(F(y))`; no binary32 lies in `(F(y), y]`.
Implementation: for nonnegative finite `y <= FLT_MAX`, `f = float(y)`
(respecting default RN; also safe for directed modes with at most one step),
if `double(f) > y`, `f = nextafterf(f, 0.0f)`; canonicalize zero to `+0.0f`.
Step down from min normal reaches largest subnormal; step down from min
subnormal reaches `+0`. No rescale.

## Minimal disproof / controls

- Baseline RC1 witness: known seeds from v01 / fresh search where dense double
  sample vs production RN threshold mismatch; RN and nocast differ, floor
  (fix) matches the exact boundary selection. Negative control: a row where
  target is exactly float-representable shows RN=floor.
- RC2 negative control: hostile FP32 reduction row (256 unit logits + tiny
  tail lost in per-thread binary32 sums) still mismatches dense double even
  with the floor fix (and `nocast`); demonstrates RC1 is fixed and RC2 remains
  unresolved. Also record residual underflow -> CPU dense fallback case.
- Monotonicity/finite rounding: subnormals, signed zero, min normal, largest
  sum `FLT_MAX`, exact float targets and midpoints, bucket boundaries
  (`b > F(y) ⇔ b > y`), invalid inputs (`NaN`, `±Inf`, negative, `>FLT_MAX`,
  invalid `u`, invalid `w`/`local_sum`, zero total) return failure without
  modifying outputs.
- Device FTZ / rescale / fallback controls: emulate kernel boundaries with a
  documented IEEE binary32 model; separately document a flush-to-zero model
  and show fix neither rescales boundaries nor changes fallback/RNG behavior.

## Conditional end-to-end opportunity and counterargument

Within the same-contract sampled path, correcting the threshold removes one
source of sampled-token divergence at host cost ~nanoseconds; it cannot
improve decode/prefill speed because it does not remove forward work, launch,
or RDMA rounds. Counterargument: if sampled parity is still dominated by RC2
(stats reduction / different prefix summation order), fixing RC1 alone cannot
claim full sampled parity. Reports will state parity is partial and expose
RC2.

## Independent validation

- Original production sampling tests (reference-v8 `test_runtime.cpp`
  `test_sampling`: build_distribution/sample_logits/sample_distribution parity
  and distribution checks) run unmodified in a host-only extracted harness.
- Direct production-bound C++ regression compiles verbatim patched
  `collectives.cpp` helper/owner function and patched host draft/bonus/residual
  call-site logic; emulates kernels line-referenced to `runtime_ops.hip`.
[Local workflow details omitted.]
  no self-approval, no merge/deploy.

## Future isolated hardware protocol (not run)

On an assigned dev/build machine only with coordinator approval, cross-compile
gfx1151 target per `kernels/runtime/CMakeLists.txt` (`-fno-fast-math
-ffp-contract=off`), run the direct C++ regression on host plus one isolated
device micro-test comparing `logits_sample_shard`/`residual` tokens against a
host IEEE binary32 CDF emulator for the same weights/targets, and separately
test whether device `expf`/compare flushes subnormal inputs/outputs (FTZ) by
inspecting generated ISA/behavior; report device FTZ, RC2 divergence, and
fallback triggers separately. No hardware run in this assignment.

## Retention and fallback experiment

- Keep exact RNG seeds/draw counts/orders; verify by instrumenting `Rng` call
  counts in draft/bonus/residual host glue before/after patch (one draw for
  draft/bonus; two draws on residual rejection path; fallbacks unchanged).
- Compare baseline RN vs floor on known witnesses, invalid cases, subnormal/
  signed-zero/largest-sum boundaries, and RC2 hostile row. Keep original tests
  and fallback code untouched; no silent fallback introduced. Clean generated
  binaries/temp scratch after capturing concise evidence.
