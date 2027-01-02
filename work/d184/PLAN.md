# D184 PLAN - ME10 no-replay rule vs e224 signed-input/native-activation body

## Scope and decision

Assigned: E, D184, core 2, `flock -x .../cycle/limits/2`, one job, 650 MiB bound,
64 MiB scratch, `ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`,
`TMPDIR=work/d184`. Read-only inputs: Q/{me10,d167,d142,e224}; no network, agents,
hardware, HIP, Cargo, weights, upstream execution, or tracked edits.

Decision: is ME10's no-replay rule (skip every zero activation lane, no replay guard;
for a fully inactive group add only its zero contribution) bit-exact against e224's
actual `w2.hip` body and native activation contracts? If not, identify the minimal
counterexample and the exact safe dispatch condition.

## Original and strongest qualified references

- ME10 `me10_w2.hpp:389-500`: selective reader, `guard_zero=false`, `zero_contrib=true`,
  strict `+0` init; `REPORT.md:83-111` claims zero contribution removes the need for a
  replay guard. Arithmetic: sequential lane FMA/mul-add, `(dot*sa)*sb`, blocks ascending.
- e224 `w2.hip:35-90`: actual body. Four lane chains per row, `(p0+p1)+(p2+p3)`,
  `((v*asc)*ws)`, wave partials by `g mod 8`, finish `(v0+v2)+(v1+v3)`, and
  `preserve_zero` (`mag != 0 && mag < 25<<23`) that executes later dead lanes.
- e224 `test_d169.cpp:100-112,808-847`: host replay defines modes as bit0=keep input,
  bit1=keep output; existing witness uses non-native FP32 signed input and `asc=2^-126`.
- e224 `panels.sh:7-10`, `panels.log:6,18,30`, `dense.hip:7-13`: compiled panels show
  `amdhsa_float_denorm_mode_32 3` with no `-fno-gpu-flush-denormals-to-zero` / IEEE
  denormal flag; dense.hip says those flags are required for IEEE denorms. The semantic
  value of metadata 3 is therefore not resolved by the packet; test both all four modes.
- d142 `native_oracle.py:327-351`, `vectors.json`: rendered routed/dense BF16 activation
  outputs are nonnegative (`+0` for negative-zero input); routed and dense have distinct
  BF16 rounding points; W2 rows show native signed-zero/nonfinite cases.
- d167 `REPORT.md:5-25`, `results.txt`: `preserve_zero` is sufficient all modes and
  necessary only with flush; safe thresholds are general FP32 `2^-102`, BF16 `2^-118`,
  E4M3-scaled `2^-122`, encoded E4M3 code never triggers (`x>=2^-9`).

## Current path/cost and what this removes

No runtime change. Cost is host-only exact bit arithmetic over 24 groups x 32 lanes
plus bounded search; no hardware speed, model bytes, or launch cost claimed. If the rule
is sound, ME10 removes the e224 per-j `preserve_zero` compare/or and its dead-suffix
weight reads; if unsound, retaining e224 guard costs one compare/or plus dead reads only
in tiny-input groups. Precomputation/load-time cost: none.

## Hypothesis vs rival

H1 (ME10): from strict `+0` init under round-to-nearest, skipped +/-0 terms are no-ops;
a fully inactive group contributes only its exact zero, so no replay is needed even
under e224 signed input and native activation contracts.
R1 (e224/d167): under DAZ/FTZ, a tiny nonzero input can push a lane chain to subnormal or
`-0`; later zero lanes with signed weight products can clear that `-0`; `preserve_zero`
replays them. Under pure no-flush RNE, group/wave sums start at `+0` and cannot become
`-0`, so the difference should disappear.

## Minimal disproof and exactness

Independent bit-level oracle using exact integer significands and explicit RNE rounding
(not copied from ME10/e224 expressions), with exact FP32 add/mul/FMA, signed zero,
subnormal, NaN/Inf, four in/out flush combinations, e224 validation, full-body
arithmetic, dense full-lane reference, and matched no-replay body. Search native BF16
and E4M3*scale grids plus adversarial mixed groups; minimize counterexample; negative
controls disable guard, remove lanes/groups, set no-flush, use naive zero skip, and
inject validation faults. Distinguish arithmetic-order differences from zero-policy
differences. Evidence level L1 exact math + L2 exhaustive/bounded search + L3 host
executable; no hardware claim.

## Conditional opportunity, counterargument, next decision

Opportunity only if safe dispatch holds: removing guard saves one predicate per lane
and avoids dead suffix reads in tiny groups. Counterargument: if metadata 3 means active
flush (or dispatch takes pre-scaled BF16/MXFP8 activation), a valid native counterexample
breaks bit exactness and the guard is mandatory. Next decision for coordinator E:
pin the effective target denormal mode and activation representation; route encoded
E4M3+E8M0 (x>=2^-9) through no-replay, otherwise dispatch e224 guarded body or gate
ME10 no-replay on group-level threshold `T`/full read for unsafe groups.

## Future isolated hardware protocol (not run)

Cross-build `w2.hip` with explicit IEEE-denormal flags and inspect metadata; on a dev
target compare guarded/unguarded/full outputs bit-for-bit on synthetic native-grid
witnesses across all groups; then measure real group tiny fraction and guard read cost.

## Retention/fallback/removal

No engine code touched. Keep `oracle.py`, `study.py`, `run.sh`, `REPORT.md`, hashes;
delete only owner scratch in `work/d184`. Fallback is always e224 guarded body or full
read; no silent no-replay fallback.
