# PLAN — Neuron D8: dense/sparse W2 break-even rule

[Local workflow details omitted.]
one job. Work directory: `work/d149/` in the assigned worktree only. No network, hardware,
services, delegation, checkout edits, commits, or upstream-code execution.

[Local workflow details omitted.]

## Inputs, pin, and exclusions

- Assigned inputs: neuron `src/`, root `*.txt` + `params.json` + `brief.md`, and `runs/`.
- Pin: SHA-256 of the assigned `manifest.sha256` is
  `d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59`.
  The analyzer verifies this hash and every used file against `manifest.sha256` before parsing.
- Excluded: `prior/` (not an assigned input; names only were observed, contents never opened),
  other neurons/cycles/worktrees, real prompts, weights, logs, private data.
- No full checkpoint, no GPU in this assignment. Existing `runs/` are gfx1151 device measurements
  from supplied research kernels; host work here is synthetic CPU analysis only.

## Question and decisions

Question: can we avoid physically reading native W2 for provably inactive inputs without changing
greedy/sampled behavior? This neuron delivers the **deterministic, observable dense/sparse W2
break-even decision rule**, its mask-collection and decision cost accounting, and executable
falsification with held-out shapes and irregular mask families.

Exact distinction of the two native W2 families (from supplied root text/params/specs):

1. **Published Mistral 5 Flash implementation (vLLM fork)** has no input-zero skipping in either W2:
   - `ClampedReLU2FeedForward` (`official-mlp.txt`): `w1 -> clamped relu^2 -> w2` dense linear.
   - `MistralLatentMoE` (`official-moe.txt`): routed experts use `FusedMoEFactory` with
     `ckpt_names=("w1","w2",None)` and MXFP4×MXFP8 CuTe-DSL/Humming kernels; shared expert is
     `ClampedReLU2FeedForward`. Top-k routing skips inactive *experts*, not inactive *neurons*
     inside an active expert. `reference-readme.txt` line 212: Flash = BF16 trunk + MXFP4 routed
     experts; Nano = MXFP8 trunk + MXFP4 routed.
   - Native routed MXFP4 W2 (`params.json`, `official-mxfp4_routed_experts.txt`):
     `expert_latent_dim N=1536`, `expert_hidden_dim K=7168` total, TP3-rank aligned shard
     `K=2400/2400/2368` (`G=75/75/74`), 512 experts, top-10, block-32 E8M0 scales, payload
     `N*K/2 + N*(K/32)` bytes/expert/rank (1,958,400 / 1,958,400 / 1,932,288).
   - Native shared/dense BF16 W2 (`bf16_relu2_w2_v2_spec.hpp`, `official-moe.txt`,
     `official-model.txt`, `reference-readme.txt`): `N=5632`, `K=22528` for 4 dense layers
     (TP3 shards 7552/7552/7424) and `K=7168` for 36 shared-expert layers (TP3 shards
     2432/2432/2304), BF16 bits unchanged. The supplied spec's 4+36 layer geometry is used as
     declared; exact expansion of `hybrid_layer_pattern` needs unsupplied `layer_pattern.py`.
2. **Research kernels (not published, not integrated, not full-model measured)**:
   - MXFP4 routed: `relu2_w2` (v1 bitmask), `relu2_w2_v2`, `relu2_w2_v3`, `relu2_w2_v4`;
     lossless byte permutations of native payload; gated kernels skip inactive `(g,j)` neurons.
   - BF16 shared/dense: `bf16_relu2_w2` (v1, sequential-K) and `bf16_relu2_w2_v2`
     (Split-K=16 fixed tree). These are different arithmetic orders and are NOT pooled.
   - `w1_relu2_fused_v3` shows mask collection can move into the W1 epilogue; its cost is not free
     and is not used as a free collection assumption here.

## Current full path and cost (facts from supplied sources/runs)

- MXFP4 v2/v3/v4 bench timing: `dense_ms` and `gated_ms` are event-timed single kernel launches
  with a 64 MiB cold flush and AB/BA alternation; **`gated_ms` excludes `build_ms`**. Dense bytes
  per expert 1,958,400; gated bytes formula from masks/counts:
  `A*(N/2) + Ag*N + U*64 + A`, where `A = sum_j counts_j` is active `(g,j)` pairs and `Ag` is
  active groups. Existing sweeps: M=4/U=36 and M=1/U=10; s∈{0,.5,.7,.85,.9,.95,1};
  build_ms ≈ 0.0246–0.0455 (v1), 0.051–0.071 (v2), 0.0123–0.0176 (v3/v4).
- BF16 v2 bench timing: `dense_ms` = proj+reduce; `gated_ms` = build+proj+reduce (build already
  included), 64 MiB cold flush per launch, AB/BA; K∈{7552,2432}, T∈{1,4},
  s∈{0,.75,.85,.9}, rho∈{.5,.7,.85}; build_ms ≈ 0.0282–0.0863. Dense bytes K*N*2; gated bytes
  `active_union*N*2`.
- BF16 v1 old bench: K∈{7552,2432}, T∈{1..4} at s=.85/rho∈{0,.5,.7,.85} and T=4 at
  s∈{0,.5,.7,.9,.95,1}; `sparse`/`bf12` timings include the single-wave builder kernel but
  **exclude host count/list D2H copy+sync and validation**, and v1 uses sequential-K arithmetic,
  unlike v2 Split-K; dense baseline 1.08–3.35 ms vs v2 0.139–0.406 ms (different generation).
- Every supplied bench reports bit-exact dense/gated parity (`parity_diffs=0`/`diffs=0`,
  `err=0`, where recorded `build_err=0`); v4 additionally reruns CPU-canonical SPECIAL and FAST
  verification. Missing: published-runtime parity, cross-generation parity, full-model parity,
  decision/readback/launch/cleanup timing and failure timing.
- Published dense W2 has no mask collection; a mask-aware rule must pay collection on every
  invocation, including calls it sends to dense (wasted build/decision). Existing bench
  `speedup` columns do not charge this for the dense arm and MXFP4 omits build from `gated_ms`.

## Hypothesis (H1) and rival (R1)

- H1: a deterministic prelaunch rule over observable mask structure — kernel/family, shape
  (N,K,G,U,M,T, route token counts), exact active `(g,j)` pairs A, active groups Ag, per-neuron
  pair work / wave imbalance, active union, force/unsafe/replay-risk flags, all_scales_normal —
  plus charged mask collection and decision cost can choose dense vs sparse with bounded regret
  and no slowdown on held-out shapes and irregular masks.
- R1 (competing explanation/falsification): no universal threshold (on zero fraction, active
  fraction, or even exact sparse/dense byte ratio) survives existing cross-version data and
  compatible controls once recurring collection/decision costs are charged, because:
  1. dense vs gated achieved bandwidth and fixed overheads differ by kernel generation/shape
     (v1/v2/v3/v4; BF16 v1 vs v2), so the same bytes ratio has different break-even;
  2. same zero fraction produces different `A`/`Ag`/wave work for different M, C_z, token
     correlation rho, and spatial mask geometry;
  3. force/unsafe escalation and BF16 dense replay can turn high-zero inputs into dense work;
  4. collect-then-decide pays collection even on dense-selected calls (up to ~20% of dense time
     for BF16 K=2432 and ~6–17% for MXFP4 v2), so a conservative threshold is itself harmful vs
     always-dense.

Conditions for total end-to-end improvement (not testable here, must stay unknown): W2 exposure
fraction f in the complete critical path and candidate speed s must satisfy
`1/(1-f+f/s+h) > 1` for all added whole-step/launch/sync/host costs h; cold prefill, decode,
whole-step, full-model, per-session slowest stream and p99 must all be measured separately with
native weights and guard active; W2 micro-kernel gains are not end-to-end evidence.

## Exactness and no-fallback contract

- The rule only selects between two arms that must share the exact same arithmetic contract
  (same FP32 FMA chain over ascending g and same tree/step reduction; same native weight bits).
  - MXFP4 v1/v2 share the lane-tree contract; v3/v4 declare the same canonical tree but replace
    runtime dense replay with builder-side escalation and add checked special-scale decode; all
    four bench-parity zero against their own dense control, but no cross-version bit-parity run
    is supplied. Treat canonical contract as shared only for supplied-parity pairs; no tolerance.
  - BF16 v1 (full-K ascending chain) and BF16 v2 (Split-K=16 balanced tree) are different
    arithmetic contracts; never pool them in one rule fit or claim cross-version equivalence.
  - No re-quantization, approximation, reassociation, missing scale validation, suppressed
    exceptional input, alternate target, or privacy/guard shortcut is allowed. Layout inversion
    is exact by payload/scale formulas and supplied parity tests, but a full checkpoint and
    published-kernel cross-check are not supplied (unknown).
- Rule failure semantics: unsupported family/version/shape/missing calibrated parameters returns
  `UNSUPPORTED` (no arm); builder/error flags return `FAILED` with failure cost charged; unsafe
  force/subnormal/NaN/overflow conditions are either charged conservative dense work in predictions
  or explicitly choose dense with reason. No exception path silently switches sparse→dense.
- Special arithmetic obligations verified on host synthetic data: skip is legal only for exact
  zero (`±0`) inputs with finite/non-NaN weights and safe exponent, with v1/v2-style zero-leaf/NaN
  replay and v3/v4 unsafe escalation; BF16 `needs_dense_replay` covers accumulator -0/NaN.
  Rule decisions must never depend on numeric payload beyond the observable mask/flags.

## Minimal disproof and negative controls (pre-registered)

1. Verify pin/manifest and reproduce supplied synthetic generators (MXFP4 `make_mid`/route,
   BF16 v2 `bench_activations`); check reproduced active counts/bytes match every existing line.
2. Audit arithmetic and control compatibility; normalize costs with build included. Show that
   MXFP4 `gated_ms` excludes build and old BF16 excludes host D2H sync; do not mix v1/v2 BF16.
3. Fit policy parameters on **fit split only**:
   - Fit set: `relu2_w2_v2` (14 MXFP4 points) + `bf16_relu2_w2_v2` T=1 (18 BF16 points).
   - Held-out measured: v1, v3, v4 MXFP4 (42 points); BF16 v2 T=4 (12 points); old BF16 v1
     (40 points) = 94 held-out points.
   - Candidate policies evaluated under both free-collection (invalid upper bound, marked) and
     charged-collection (valid: collection/decision paid on every invocation):
     `always_dense` control; `always_sparse`; universal `zero_frac >= t`; active/byte ratio
     `gated_bytes/dense_bytes or union_active/K <= r`; physical cost rule with frozen fit
     constants; robust margin rule with pre-registered model-error budget δ=0.20
     (`c_safe=(1-δ)/(1+δ)`).
4. Universal threshold falsification: enumerate all candidate thresholds; report max slowdown vs
   always-dense, max regret vs oracle, fit-selected threshold on held-out (expect v1 M=1 s=0.5
   and v3 M=4 s=0.5 slowdowns, and positive collection tax on every dense-selected point).
5. Shape/route/irregular mask falsification (L2 simulation, clearly labelled; no hardware claim):
   reproduce existing point bytes, then generate bounded deterministic mask families:
   i.i.d./permutation, group-clustered, spread-one-per-group, single-neuron-class concentrated,
   block-contiguous, strided, per-expert skew, token-shared/anti-correlated (M=4 U=10 C=4 vs
   M=1), nonfinite-weight force bits, tiny/subnormal/NaN unsafe escalation, BF16 replay/force.
   Held-out shapes: MXFP4 K=2368 G=74 (rank2), M=2/3, U∈{10,15,20,30,40}; BF16 K=7424/2304,
   T=2/3, rank2; BF16 v2 T=4 correlations. Paired counterexamples hold zero_frac fixed while
   varying active groups/wave imbalance/union/unsafe, and vice versa.
6. Regret bound: prove and test the prediction-error theorem for relative error δ and margin c:
   choose sparse iff `S_hat <= c D_hat`; no-slowdown needs `c <= (1-δ)/(1+δ)`; worst-case
   oracle regret <= `((1+δ)/(c(1-δ))) - 1`; with safe c this is `((1+δ)/(1-δ))^2 - 1`.
   Test with adversarial ±δ perturbed arm times; confirm chosen arm not slower and bound tight.
   Compute worst held-out empirical regret/slowdown and synthetic worst user.
7. Negative controls expected to fail: (a) ignoring collection on dense-selected calls;
   (b) ignoring active-group/wave scatter; (c) ignoring token correlation/T; (d) ignoring
   force/unsafe/replay; (e) using observed timing as feature (API rejects); (f) extrapolating
   frozen v2 constants to v3/v4/v1; (g) naïve skip without force/replay on special values.

## Outputs and validation

`work/d149/`: `PLAN.md`, `w2_break_even.py` (stdlib-only rule + parser + simulator + evaluator),
`test_rule.py` (host synthetic tests, deterministic, with expected red/green negative controls),
`run.sh` (taskset core 7, ulimit `-c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, bounded outputs),
`results/` compact JSON/TSV evidence, `checksums.sha256`, `REPORT.md`. One core, one job, <450 MiB
RSS, <64 MiB scratch, bounded generators, no absolute personal paths/PII in deliverables.
Evidence levels: L1 math (bounds), L2 simulation (structural/irregular masks, calibrated timing
sensitivity), L3 host (rule code, tests, existing-data replay); no L4+ hardware claim.

## Future isolated hardware protocol (not run here)

On an authorized dev build host/gfx1151, pre-register the same fit/held-out shapes and irregular
mask battery, compile untouched kernels with strict IEEE flags, measure AB/BA cold-flush medians
with confidence intervals for: dense/gated with and without mask collection, decision-only
collector + host sync/launch gap, rank2 K=2368/7424/2304, M=2/3, U 10–40, BF16 T=2/3, special
force/unsafe/replay cases, failure paths, buffer reuse/cleanup and peak packing separately.
Require bit-exact dense/sparse parity and published-kernel parity before any timing; then
whole-step/full-model cold prefill/concurrent session tests separately with native weights.
Keep rule parameters frozen from fit only; no test-set tuning.

## Retention and fallback experiment

Default retained behavior is always-dense (published behavior) until a pre-registered held-out
hardware measurement proves no user slowdown and bounded regret with collection+decision+sync
charged. Experimental sparse use is opt-in and logs the decision record. If mask build,
validation, or sparse preconditions fail, emit explicit failure and fall back only through an
explicit, accounted dense policy decision (never silent). Rollback is removing the opt-in rule;
weights/layouts unchanged. Report retained harm/regret of always-dense vs oracle on every shape.
