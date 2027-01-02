# D226 PLAN · Challenge repeated-mask W2 sharing under partial overlap

## Assignment / constraints
[Local workflow details omitted.]
- Q = `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1`. Read-only pinned inputs verified:
  `Q/d201`, `Q/d208`, `Q/d189`, `Q/e224` (manifest sha256 = `35009d2a...de50cb`, matches), `Q/e-match`, `Q/d187`, `Q/d189-hip.sha256`.
  All supplied manifests passed `sha256sum -c --quiet` at start.
- Limits: `ulimit -c 0 -f 16384`, `TMPDIR=work/d226`, RSS < 450 MiB, scratch < 64 MiB, bounded generators; every compile/compute under `flock -x limits/4 taskset -c 4`.
- C++ flags: `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`.

## Decision to settle
D201 (Pi repeated-mask result) reports exact-mask `shared_grouped` wins 0.17–0.57x baseline at M=2/4/8 on identical masks, but used one expert with rows sharing masks, M<=8, no real routing, top-10, up to 16 sequences, partial overlap, full grouping/copy/active-list/scheduling/recovery prices, or invalid-scale/stale-mask controls. Does the repeated-mask win survive when masks are unrelated, identical, or 25/50/75% partly shared at **constant live count**, for 1/2/4/8/16 sequences, top-10, seeds 37/1371/239, with D208 real routing/scheduling and complete overhead pricing?

## Methods (same record, same exact arithmetic, same output order)
Production whole-expert HMNL v1 geometry N=1536, K=7168, G=224, one 5,849,216 B record per expert (4 synthetic records; scale bytes valid 116..134; deterministic nibble payload; no real weights). Independent host implementation of D187/D208 routing, windowing, runs and split `[4]*, [2], [1]`, plus D168 geometry/record layout. Source binding is checked by reproducing D208 published seed 1371/37 run/job counts (w4) and citing pinned source lines; no upstream source is compiled or executed.

Arms:
1. `scan`: per-token/per-lane fixed 32-bit scan of all 224 groups; validates all act/mask; loads nibble bytes only for live/preserve columns (A139 `w2.hip` pattern, per-lane mask branch).
2. `skip` (individually skipping): validate token once, build active list from mask (`ctz`/popcount, ascending j), execute only live columns per token; no sharing across tokens.
3. `grouped`: per expert-run exact whole-224-word mask grouping (hash + full exact compare; no hash-only accept), one shared weight nibble byte load per (group,lane,j) applied to all rows in the exact group, distinct activations/asc/scales/sums recomputed per row (D201 `shared_grouped` semantics). Groups of size 1 execute skip path.
4. `panel`: D208 scheduler/launch contract (`S=1` row residue, `S=2/4` D189 union-gate panel), one record per expert run, one shared scale load per panel group, one union-gated nibble load per (panel,lane,j) applied to every token needing it; per-token FMA/validation unchanged. Include staging copies, union OR ops, job descriptors/launch args and schedule build.

All arms use strict separate FP32 RN FMA/add/mul in exact A139 order: j ascending, q=(j/2)%4, group tree `(p0+p1)+(p2+p3)`, `((v*asc)*ws)`, wave sums g mod 8, finish `((s0+s4)+(s2+s6))+((s1+s5)+(s3+s7))`, signed zero/subnormal behavior preserved. No fast math, no reassociation.

## Workloads / masks / routing
- Real D187 routing (`plan_and_route`, E=512, R=3, top10, window_tokens=4) for seeds 37, 1371 (D208 calibration) and 239 (held-out), S=1/2/4/8/16. Each route slot carries its sequence's mask; route windows/runs follow D208 `kWindowLocal` default. Also price D208 `kPlanMerged` for S=8/16 as an explicit sensitivity (no silent adoption).
- Constant live count **L=512** live columns per mask (7.14% of 7168), chosen because exact constant-live-count pairwise-disjoint private sets exist for S<=16 and all tested overlap fractions: required `L + (S-1)(1-f)L <= K`; tightest `f=0.25` gives `L <= 560`. Masks:
  - `unrelated`: each sequence independently samples 512 live positions without replacement (accidental overlap measured).
  - `identical`: all sequences share one 512-live mask.
  - `p25/p50/p75`: common core of 128/256/384 live columns plus pairwise-disjoint sequence-private live columns drawn from the complement of the core; every mask has exactly 512 live bits and each pair shares exactly the core (25/50/75%).
- Activation values: finite E4M3 codes (254-code table, D208 contract; signed zero allowed); asc positive powers of two; no preserve-zero injection in the main workload (controls exercise it). No real weights/payloads.
- Held-out: seed 239 routing + independent mask/activation RNG stream, not used to tune method choices.

## Falsifier / exactness gates
- Any 1-bit output mismatch or error-flag mismatch between any arm and independent scan/reference on any scenario -> reject.
- All invalid scale/stale-mask controls must fail closed and match across arms: invalid asc (0, non-power-of-two, Inf), weight scale 255 in live/dead/last-row group, stale mask bit beyond K_live tail, dead nonzero activation, nonfinite output, preserve-zero tiny activation. Negative controls must produce changed output/flags when a guard is broken, and stale cached group/plan reuse across a changed mask must be rejected/rebuilt.
- Falsifier for the repeated-mask claim: if `grouped` loses its advantage under exact equality at realistic S/top10/window splits, or gains nothing under partial overlap, or complete grouping/staging/list/scheduling/recovery cost exceeds saved logical loads, or physical sector/line accounting shows no shared-load reduction, the D201 result is not general.

## Pricing / evidence
Count and report per scenario/arm: executed logical weight/scale/act/mask/asc bytes; read columns; nibble/scale 32B sectors and 128B raw/unique line bytes (no cross-block reuse assumed; cache/hardware behavior not asserted); union OR ops; LDS bytes; group hash/probe/compare words and bytes; active-list bytes; staging copy bytes; list/launch/schedule bytes and ops; recovery invalidation/rebuild ops. Host wall time (steady_clock, complete matched work including validation, active-list/group build, staging/copies, schedule build, result gather) with warmup and interleaved repeated runs; report median/min/max and variability. Evidence level L3 host only; no GPU/HIP/device/hardware assertion. Decision returned to E with explicit gaps and named next test.
