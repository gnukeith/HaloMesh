# REPORT.md -- me11 (E neuron, independent comparator, core 1)

Independent comparator for the claim "skip physically reading native W2 for provably
inactive inputs, without changing greedy or sampled behaviour". This is **not** a
formal review and **not** an approval. Dev CPU only, one core, one writer, output
only under `work/me11/`.

Inputs: neurons root `*.txt` + `params.json`, `src/**`, `runs/**`, pinned by
sha256 of `neurons/manifest.sha256` = `d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59`.
`neurons/prior/**` was **not** read (not in my input list; also keeps the
comparator blind to prior conclusions).

## 0. Verdict

| question | answer |
|---|---|
| Is the skip exactly lossless? | **Yes, but only in the order-preserving form, and the supplied evidence does not prove it.** |
| Do the apparent wins survive a compatible control and full cost charging? | **No, not at realistic sparsity.** |
| Best point in the whole supplied corpus at realistic sparsity and realistic decode geometry | **1.031x** (one point out of 154). |
| Whole-step gain at realistic sparsity | **~1.0-1.13x**, conditional on the W2 phase fraction. |

## 1. What I derived independently, and how it was validated

Route and masks re-derived from the arithmetic contract, not copied from the shipped
host builder:

* compact route table: dedupe expert ids across the `M*top_k` slots, per-entry
  token mask, per-token slot index. For the two bench geometries this yields
  `M=4 -> U=36 (32 entries with C=1, 4 with C=2)` and `M=1 -> U=10 (all C=1)`.
* masks: `masks[g]` bit `j` set iff neuron `g*32+j` must be read, i.e. the force
  bit is set, or any of the C token rows has a non-zero activation there, or the lane
  is unsafe. Unsafe lanes are OR-ed into every group, so one bad lane loses all
  skipping for that neuron.
* shared-expert route: the published model has no router for the shared expert
  (`shared_output = self.shared_experts(ffn_input)` in `official-moe.txt`), so
  **C = T for every token in the window** and the active list is the union over all T
  tokens. Analytic union fraction `1 - rho*s - (1-rho)*s^T`; validated against the
  exact bench generator to within ~1 pp at 27 (T, s, rho) points (PART D).

**Validation:** my byte model reproduces `gated_bytes` from the sanitized runs at
**14 of 14** reported MXFP4 points, to the byte (`PART_A_SUMMARY matched=14 mismatched=0`).
This is the only ground truth I was given, and it matches, so the route and mask
derivation used below is the same one the runs measured.

## 2. Load reuse

* Per rank per MoE layer the W2 bytes are routed 19,584,000 (10 experts x 1,958,400
  MXFP4) and shared 27,394,048 (BF16, K=2432 -> N=5632). The dense-layer W2 is
  85,065,728. **The BF16 shared/dense W2 is 1.4x-4.3x the routed MXFP4 W2**, so the
  mechanism's largest absolute prize is the BF16 path, not the MXFP4 path.
* For the routed path the reuse is ~1.0-1.1 tokens per expert pass (U=36 for 40 slots),
  so there is essentially no weight reuse in decode. For the shared expert reuse is T,
  but the mask is the union over T tokens, so the skip fraction falls as
  `1 - rho*s - (1-rho)*s^T` while the dense arm keeps the same reuse. Reuse
  cancels in the ratio; it does not rescue the skip.
* `kMaxWindowTokens = 4` and `kMaxCompactEntries = 40` cap a route window at 4 tokens
  (the BF16 path caps T at 4 as well). **Prefill therefore cannot amortise W2 over more
  than 4 tokens per expert pass**, and no supplied run measures prefill at all. Treat
  this mechanism as decode-only until that is measured.

## 3. Arithmetic

* The skip is bit-exact **only** because (a) the skipped term's product is exactly +-0
  in a *sequential* fma chain, (b) the chain order over the surviving groups is
  unchanged, and (c) the reduction tree shape is unchanged. Accumulators start at
  `+0.0f`, so an accumulator can never become `-0.0` and the sign-of-zero
  concern in the BF16 spec cannot arise from a `+0.0f` init.
* **The supplied fixture cannot detect a reassociation.** `EXACTNESS_FIXTURE`:
  comparing the FP32 chain against the same chain in double gives **0 differences in
  1536 outputs**, because the generator's activations sit on a 2^-5 grid and the
  weights on a 2^-8 grid, so every partial sum is exactly representable. The
  `parity_diffs=0` column in the MXFP4 runs is therefore vacuous as evidence for
  order preservation. The same fixture gives 0 differences for a deliberately
  reassociating "compacting" skip.
* On a full-mantissa fixture (same geometry, same masks) the controls separate
  cleanly (`ORDER_CONTROLS`): order-preserving skip **0** differences,
  compacting skip **1200/1536**, reversed group order **1100/1536**.
* A tolerance mask is not lossless: with every non-zero input tiny, the exact +-0 mask
  reproduces the dense result (0 differences) and a `|x| < 2^-40` mask breaks
  **1536/1536** outputs (`TOLERANCE_CONTROL`).
* Replay: the BF16 path replays a whole 8-row lane group densely over a split when a
  gated accumulator is `-0.0` or NaN. With a `+0.0f` init the `-0.0` trigger is
  **unreachable** (measured: all weights forced to `-0.0` still gives 0 replays). Only
  the NaN trigger fires (measured 128/1024 sampled partials with one NaN activation).
  So replay is not a recurring cost on well-formed data, and it is also never exercised
  by any supplied run.

## 4. Clock scope and the control

The supplied runs are **not** mutually comparable, and they contain no clock, power or
timestamp telemetry:

| geometry | run | dense_ms for identical bytes |
|---|---|---|
| N1536 K2400 M=4 U=36 (70,502,400 B) | relu2_bitmask | 2.0808 |
| same | relu2_w2_v2 | 0.8984 |
| same | relu2_w2_v3 | **0.5412** |
| same | relu2_w2_v4 | 1.3810 |
| N5632 K7552 T=1 | bf16 v1 | 3.3029 |
| same | bf16 v2 | **0.3874** |

So the same geometry's dense baseline spans **3.84x** across the MXFP4 runs and
**8.53x** across the BF16 runs. v3 and v4 dense are different implementations
(64-row tiles / 128 threads vs 128-row tiles / 256 threads), so part of the gap is code
and part may be clocks; the runs cannot separate the two. Consequence: **a ratio
computed against a run's own baseline is not a portable quantity.** v4's headline
7.80x at s=0.95 (M=4) is against its own 1.3740 ms dense; against the fastest dense
control (0.5412 ms) the same gated kernel is 2.80x at s=0.95, 1.19-1.25x at
s=0.85-0.90, and 0.37-0.58x at s<=0.70. At M=1 the same kernel is non-monotonic:
1.23x at s=0.85 but 0.97x at s=0.90.

## 5. Realistic adversarial scenarios

1. **Realistic zero fraction is s ~ 0.5, not 0.85-0.95.** The published activation is
   `relu(16*tanh(x/16))^2`, so the zero set is {pre-activation <= 0}, i.e. about half
   of the neurons for a symmetric pre-activation.
   The paired BF16 v2 sweep never measures s=0.5 (it uses 0.00/0.75/0.85/0.90) and
   never measures rho=0 for T>1 (rho in {0.5,0.7,0.85}). The unpaired BF16 v1 run
   does sweep rho=0 at T=4, and it is the run whose baseline is 8.5x slower.
2. **Shared expert, 4-token window, independent tokens (rho=0), s=0.5:** union active
   fraction 0.9375, predicted speedup **0.875 -- a loss** (`SHARED_EVAL`, calibrated on
   the measured BF16 v2 points). The break-even union active fraction is 0.771 (T=1),
   0.754 (T=4), 0.796 (K=7552 T=1), 0.761 (K=7552 T=4).
3. **Unsafe-lane collapse.** Any weight with `|w| < 2^-100` in a lane (E8M0 scale byte
   <= 27 with a non-zero nibble, 10.5% of the scale range) makes that lane unsafe for
   ordinary activations, and the builder then OR-s the lane into every group, so the
   whole neuron loses all skipping. Measured on the real generator at s=0.85:
   0 injected lanes -> 79.98% byte reduction; 32 -> 67.97%; 320 (10 of 75 groups)
   -> **5.89%**; all 2400 -> **-0.13%** (gated bytes exceed dense bytes). No supplied
   run reports the unsafe- or force-lane fraction, and the sweep's uniform scale draw
   (120..125) can never trigger it.
4. **All-active input (s=0):** every arm is a loss (bitmask 0.515x, v2 0.962x, v3
   0.911x, v4 0.950x). The mask build is pure overhead there.

## 6. Fastest compatible control, with every recurring cost charged

Detector results over all 154 parsed points (`PART E`), charging the mask-build launch
where the run reports it separately (the MXFP4 runs exclude `build_ms` from
`gated_ms`; the BF16 v2 run already includes it):

`WIN=1  WIN_UNREALISTIC_S=63  FALSE_WIN=24  LOSS=22  NOT_COMPARABLE=44`

* The single WIN is `relu2_w2_v3` at M=1, U=10, s=0.50: charged 0.1715 ms vs the
  best dense control 0.1768 ms = **1.031x**.
* 24 points are FALSE-WIN: the run's own speedup exceeds 1 but the charged gated time
  is slower than the fastest dense control measured anywhere for that geometry.
* 44 points are NOT-COMPARABLE: the BF16 v1 bench has no AB/BA alternation in its
  source, so its dense/sparse/bf12 medians are unpaired.
* Caveat: the cross-run "best dense" is itself unpaired, so the detector is a screen,
  not a proof. The definitive form is a same-session AB/BA against the fastest dense
  kernel, which is what the detector asks for.

## 7. Analytical vs paired

* **Paired (measured, same session, AB/BA):** `dense_ms`, `gated_ms`, `build_ms` and the
  proj/reduce split in the BF16 v2 run. The MXFP4 benches alternate `dense_first` by rep
  parity; the BF16 v1 bench does not.
* **Analytical:** every byte count (`dense_bytes`, `gated_bytes`,
  `*_traffic_bytes`), every `*_gbps`, my PART F cost model and PART G budget. A
  byte count is not a speed; `byte_reduction` and `speedup` must never be quoted
  together as if they were the same quantity.

## 8. Conditional whole-step opportunity

Per rank per token the W2 bytes are 2,031,472,640 (36 MoE layers x 46.98 MB + 4 dense
layers x 85.07 MB), and W2 is exactly half of the FFN weight bytes (W1 and W2 have
equal size). With the parent's formula `1/(1-f+f/s)`:

| f (W2 share of step) | s=1.031 | s=1.309 | s=2.000 |
|---|---|---|---|
| 0.20 | 1.006 | 1.050 | 1.111 |
| 0.35 | 1.011 | 1.090 | 1.212 |
| 0.50 | 1.015 | 1.134 | 1.333 |

At realistic sparsity the plausible whole-step gain is **1.0-1.13x**, not 3x. The
conditions for a 3x whole-step gain would need s >= ~9 at f=0.5, which no measured
point reaches.

## 9. Missing observations (all absent from the supplied runs)

* unsafe-lane and force-lane fractions per point;
* the real relu2 zero fraction and the real cross-token correlation rho for a real
  checkpoint (the sweep fixes rho in {0.5,0.7,0.85} for the BF16 path and effectively
  0 for the MXFP4 path);
* s = 0.5 and rho = 0 for the BF16 path;
* any clock, power, thermal or timestamp telemetry;
* any prefill measurement;
* whole-step and full-model measurement (every run is a single kernel or a
  proj+reduce pair);
* replay counts;
* per-session speed with S=1,2,4,8;
* a matched dense control in the same session as each gated arm.

## 10. Evidence level

L1 (math) for the losslessness argument and the union formula; L2 (host simulation) for
the byte model, the order/tolerance controls, the unsafe-lane sweep and the cost model;
L3 (host prototype) for the executed parity checks. **No L4+ evidence exists for any
speed claim** -- no hardware, no whole-step, no full model. Nothing here qualifies a
win.

## 11. Reproduction

```
cd work/me11 && ./run.sh
```

Builds with `g++ -O2 -std=c++20 -ffp-contract=off -fno-fast-math -mfma` and runs
under `flock -x <limits/1> taskset -c 1` with `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1` and `TMPDIR` inside the work directory. Measured 1.91 s wall and 6.75 MiB
peak RSS; output byte-identical across rebuilds; no network, no hardware, no writes outside `work/me11/`.

Negative controls, all executed: order-preserving vs compacting vs reversed skip;
exact +-0 mask vs tolerance mask; all-active input; forced unsafe lanes at 0/8/32/320/2400
lanes; replay with `-0.0` weights and with a NaN activation; rho=0 union collapse.

## 12. Handoff

* Coordinator E/D: the false-win test is `false_win_detector.md`; the executable
  implementation is `part_e_detector` and `part_b_arithmetic` in
  `me11_probe.cpp`.
* Next named consumer: whoever owns the BF16 shared-expert W2. It carries 1.4x the
  routed W2 bytes per layer and its cost model is the one that crosses break-even at
  T=4, rho=0.
* Blockers I did not resolve: the real s and rho of a real checkpoint, and the exact
  per-layer census beyond the 36 MoE / 4 dense split read from
  `params.json` and the BF16 v2 spec header.
* Nothing was committed, no input was modified, no service or hardware was touched.
