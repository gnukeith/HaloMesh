# false_win_detector.md -- the test handed to coordinator E/D

A candidate "we skip reading native W2 for provably inactive inputs" claim is a
**false win** if any of the following holds. The executable implementation is
`part_e_detector` (timing/control screen) and `part_b_arithmetic`
(arithmetic screen) in `me11_probe.cpp`; run `./run.sh`.

## Screen 1 -- arithmetic (run on any candidate, host CPU, no hardware)

Build the candidate's own generator geometry and masks, then compare against a
canonical reference with `f32_to_bits` (-0.0 and NaN payloads count as
differences). Five checks, all must pass:

1. **Order-preserving skip vs canonical dense = 0 bit differences.**
2. **Compacting / reordered skip must be NON-zero.** If a deliberately reassociating
   skip also gives 0 differences, the fixture is exactly summable and the parity gate
   is vacuous. The shipped fixture fails exactly this: it gives 0 differences for a
   compacting skip, because its activations sit on a 2^-5 grid and its weights on a
   2^-8 grid. Re-run the check on a full-mantissa activation fixture before believing
   any parity number.
3. **Tolerance mask must be NON-zero.** With every non-zero input tiny, an exact +-0
   mask reproduces the dense result and a `|x| < eps` mask breaks every output.
4. **Force and unsafe lanes must be reported.** Any weight with `|w| < 2^-100` in a
   lane (E8M0 scale byte <= 27 with a non-zero nibble) makes the lane unsafe for
   ordinary activations and disables all skipping for that neuron. A candidate that
   does not print its unsafe- and force-lane fraction per point has not measured its
   own benefit.
5. **Replay counts must be reported.** With a `+0.0f` accumulator init the `-0.0`
   replay trigger is unreachable; only NaN can fire it. A candidate that never counts
   replays has never exercised its own fallback.

## Screen 2 -- timing and control (per reported point)

For every point the candidate reports, compute:

* `charged_gated_ms = gated_ms + build_ms` if the run reports `build_ms` separately
  (charge it), or `gated_ms` alone if the run's gated total already includes the
  build. Charge every recurring cost: mask build, extra launch, metadata, reduce,
  synchronisation, cleanup, replay.
* `best_dense_ms` = the fastest dense time measured **in the same session** for the
  same geometry. Cross-run minimums are a screen only; they are not paired.
* `own_speedup = dense_ms / gated_ms` (what the candidate claims).
* `charged_vs_best = best_dense_ms / charged_gated_ms` (what survives a control).

Verdict:

| condition | verdict |
|---|---|
| arms not AB/BA interleaved in one session | NOT-COMPARABLE |
| `own_speedup > 1` and `charged_vs_best <= 1` | FALSE-WIN (control weaker than the best available) |
| `charged_vs_best <= 1` | LOSS |
| `charged_vs_best > 1` but s outside 0.40-0.60 | WIN-UNREALISTIC-S |
| `charged_vs_best > 1` at s in 0.40-0.60, paired, all Screen-1 checks pass | WIN (still not a whole-step claim) |

Reference band: the published activation is `relu(16*tanh(x/16))^2`, so the zero set is
{pre-activation <= 0} -- about half the neurons for a symmetric pre-activation. A claim
that only wins at s >= 0.85 has not been measured at the sparsity the model produces.

## Screen 3 -- shared expert specifically

The shared expert has no router, so C = T and the active list is the union over all T
tokens: `active_frac = 1 - rho*s - (1-rho)*s^T`. Require the candidate to report:

* T and rho for every point, and a point at **rho = 0** (independent tokens);
* the break-even union active fraction, measured, not assumed. On the supplied BF16 v2
  points it is 0.771 (K=2432 T=1), 0.754 (K=2432 T=4), 0.796 (K=7552 T=1), 0.761
  (K=7552 T=4). A union above that is a loss, not a win.

## Screen 4 -- before any whole-step claim

Never convert a kernel ratio into a whole-step claim without the phase fraction f:
`gain = 1/(1 - f + f/s + h)`. With W2 = 50% of the FFN weight bytes and
s = 1.031-1.309 at realistic sparsity, the whole-step gain is 1.01-1.13x for
f in 0.20-0.50. Any candidate claiming 3x must show the f and the s that produce it.

## What the screen found on the supplied corpus

154 points parsed: `WIN=1  WIN_UNREALISTIC_S=63  FALSE_WIN=24  LOSS=22  NOT_COMPARABLE=44`.
The one WIN is `relu2_w2_v3` at M=1, U=10, s=0.50 (1.031x against the best dense
control). The 44 NOT-COMPARABLE points come from the BF16 v1 bench, which has no AB/BA
alternation in its source.
