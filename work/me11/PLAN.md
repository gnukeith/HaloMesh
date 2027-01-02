# PLAN.md — me11 (E neuron, independent comparator, core 1)

Scope: independent comparator for the "skip physically reading native W2 for provably
inactive inputs" claim. NOT a formal review, NOT an approval. Dev CPU only, one core,
one writer, output only under `work/me11/`.

Inputs (read-only, pinned by sha256 of `neurons/manifest.sha256` =
`d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59`): neurons root
`*.txt` + `params.json`, `neurons/src/**`, `neurons/runs/**`. `neurons/prior/**` is
NOT read (not in my input list; also keeps the comparator blind to prior conclusions).

## 1. Current full path / cost

Per MoE layer, per TP rank (geometry read from `relu2_w2_v{2,3,4}_spec.hpp` and
`bf16_relu2_w2_v2_spec.hpp`, cross-checked against `params.json` and the published
`official-moe.txt` / `official-mlp.txt`):

| path | W2 shape per rank | bytes per rank per layer | route |
|---|---|---|---|
| routed experts (MXFP4, latent) | K=2400 -> N=1536, G=75 | 1,958,400 per expert, x10 = 19,584,000 | top-10 of 512, compact route table, C = tokens sharing the expert |
| shared expert (BF16, dense) | K=2432 -> N=5632 | 27,393,792 | published: `shared_output = self.shared_experts(ffn_input)` — no routing, C = T for every token |
| dense (non-MoE) layer (BF16) | K=7552 -> N=5632 | 85,065,728 | dense, C = T |

So the BF16 shared/dense W2 is 1.4x-4.3x the routed MXFP4 W2 per rank per layer. The
mechanism's largest absolute prize is the BF16 path, not the MXFP4 path.

## 2. Work I will remove / question

Nothing is removed from any engine. I build an independent host experiment that
(a) re-derives the route and the masks from the arithmetic contract rather than trusting
the shipped host builder, (b) reproduces the bench generator geometry exactly so my
numbers are comparable to the sanitized runs, and (c) charges every recurring cost.

## 3. Assumptions I will test, not accept

1. The skip is exactly lossless only because the skipped term's product is exactly +-0
   in a *sequential* fma chain, and because the reduction tree shape is unchanged.
2. A "compacting" skip (changing which terms land in which tree leaf) is NOT lossless.
3. Any tolerance (|x| < eps) is NOT lossless.
4. The union mask over C tokens is what actually gets read; for the shared expert
   C = T, so the skip fraction collapses as 1 - rho*s - (1-rho)*s^T.
5. A lane whose weights contain one tiny non-zero value is disabled entirely
   (`safe_min_exp_field` / `unsafe_mask`), so a real checkpoint can lose the win.
6. Cross-run ratios are not paired; only same-session AB/BA is.

## 4. Conditional end-to-end opportunity

Parent formula for a phase fraction f at speed s with added cost h:
1/(1 - f + f/s + h). With f = routed-W2 share of a decode step and the measured
numbers, I will compute the whole-step gain at realistic sparsity, not the kernel ratio.

## 5. Counterargument / minimal disproof

Disproof of "this is a real win": at the realistic relu2 zero fraction (s ~ 0.5) and
the realistic decode geometry (M=1, U=10), charging the mask-build launch, the gated
path is not faster than the fastest dense control measured in any supplied run.
Disproof of "this is lossless": a bit difference between my order-preserving skip and
the canonical dense reference on the real generator.

## 6. Exactness

No tolerance, no reassociation, no re-quantization, no alternate target. Bit compare
with `f32_to_bits`; -0.0 and NaN payloads count as differences.

## 7. Independent validation

My independent byte model must reproduce the `gated_bytes` printed in the sanitized
runs at all 14 reported MXFP4 points, to the byte. That validates my route + mask
derivation against the only ground truth I was given. Failure = my derivation is wrong
and I report that instead of proceeding.

## 8. Negative controls

(i) compacting skip, (ii) tolerance skip, (iii) all-active input (s=0), (iv) forced
unsafe lanes, (v) rho=0 union collapse for the shared expert.

## 9. Deliverables

`PLAN.md`, `me11_probe.cpp`, `run.sh`, `REPORT.md`, `checksums.sha256`,
`false_win_detector.md` (the test handed to coordinator E/D).

## 10. Retention and fallback

No engine change, nothing to roll back. If the byte model does not reproduce, I stop
and report the exact mismatch.
