# Z01 PLAN — exact W2 tile compaction for native Mistral clamped-ReLU^2 FFNs

Lane: work/z01. CPU core 14 only. No weights, network, services, approvals, deployment.
Read-only inputs used: cycle/d73/w2_skip_model.cpp, cycle/public/*.txt, cycle/public/params.json,
sibling reference-v8/kernels. Nothing outside work/z01 is written.

## 1. Current full path and cost

Target contract (cycle/public/params.json + public/official-mlp.txt + official-moe.txt +
official-mxfp4_routed_experts.txt), Mistral 5 Flash-class config:
dim 5632, hidden_dim 22528, 92 layers, ffn_type=squared_relu, tanh clamp 16.0,
MoE 512 experts / topk 10 / 1 shared / expert_hidden_dim 7168 / expert_latent_dim 1536.

Every W2 in this model consumes a clamped-ReLU^2 activation:
- dense MLP W2 (5632 x 22528), BF16 trunk (reference-readme.txt: Flash is BF16 trunk + MXFP4 routed experts);
- shared-expert W2 (5632 x 7168), ClampedReLU2FeedForward;
- routed-expert W2 (1536 x 7168) x 10 active, MXFP4 x MXFP8.
So W2 is ~50% of per-committed-token weight bytes (Section 8 of REPORT.md). This is the whole
opportunity envelope; W1, embeddings, attention and the MoE gate are untouched.

Reference FP semantics are taken from reference-v8/kernels, which is what HaloMesh would execute:
- MXFP4 x MXFP8 block dot: hip/linear.hip dot_mxfp4_loaded (4 chains part[j], element 4i+j,
  fdot2 per pair, ((p0+p1)+(p2+p3)) * a.scale * s) and dot<false,true> (strict_fma chain into part[0]).
- Activation quantisation: hip/linear.hip quant_pair/quant_strip + hip/formats.hpp
  activation_scale / inverse_activation_scale / round_e4m3 / scale().
- W2 projections: hip/linear.hip projection<Shared,Fast>. Strict = ordered<32> over 32-block chunks
  (sequential, ascending block order). Fast = 8 lanes over b = l, l+8, ... then sum_wave<8>.
- BF16 rows: hip/dense.hip dense_rows (32 lanes, 8-value groups, per-row shift (row*8)%groups
  when k>=2048 && k%1024==0, 4 chains, dense_sum, sum_wave<32>).
- Published transport and serving scale layouts: official-mxfp4_routed_experts.txt
  (E,N,K/2) uint8 + (E,N,K/32) E8M0 linear, and the CuTe 6D MMA scale swizzle.

## 2. Work to remove

For a W2 block whose 32 quantized activation values are all exactly +-0, the block contributes
exactly +0 to the FP32 accumulator. Removing its 16-byte data load is bit-exact iff
(a) the weight scale byte is still read and still rejects 255, (b) one add(+0) is still issued at
that block's position, (c) no NaN/Inf can hide in the omitted data bytes, (d) the reduction order
is unchanged. This plan removes only the data loads, never the scale reads and never an add.

## 3. Assumptions

A1. Deployed reduction is one of the two v8 W2 projections (strict or fast); we do not choose.
A2. RDNA MODE.FP_DENORM is one of the four documented settings; all four are tested.
A3. V_DOT2_F32_F16 is modelled both as two sequential FP32 adds of exact FP16 products and as a
    single rounding; the skip argument is tested under both.
A4. hybrid_layer_pattern letter semantics cannot be verified from allowed inputs
    (decoder is vllm.models.mistral.common.layer_pattern, not supplied). Traffic is therefore
    reported as a function of (N_dense_ffn, N_moe) with the self-consistent reading
    M=40 dense FFN, E=36 MoE, 16 layers without FFN, and '*' == dsa.sharing "full" (verified).
A5. Block-level dead density d of the real model is UNKNOWN (no weights). Everything is reported
    as a required-d threshold, never as an achieved speed.

## 4. Conditional end-to-end opportunity and counterargument

Opportunity: per-token weight bytes T; W2 bytes W = 0.5 T. Omitting fraction s of W2 bytes gives
speedup T/(T - W s) <= 2x at s = 1. 3x is arithmetically unreachable from W2 omission alone.
Counterargument: ReLU^2 gives ~50% element zeros but a dead 32-block needs 32 consecutive exact
zeros, and a dead 8-group needs 8. Under independent zeros that is 2e-10 and 4e-3. The mechanism
lives or dies on block-structured dead features, which is an empirical property of the checkpoint.

## 5. Minimal disproof

If masked omission is not bit-exact in any of the four FP modes, or if any mutation control passes,
the primitive is wrong. If the exactness argument holds but d < ~0.65, the mechanism is real but
not worth a per-committed-token win at 32-byte granularity. Both are executable here.

## 6. Exactness obligations to be discharged by test

O1 masked == reference bitwise, all four FP modes, MXFP4 strict + fast, BF16 dense.
O2 scale byte still read: a 255 scale inside a dead block must still reject.
O3 one add(+0) per dead block at its own position (not once per tile).
O4 predicate is "all 32 quantized values are +-0", never "!(x>0)" and never a static weight test.
O5 signed zero: +0 accumulator init; -0 accumulator unreachable (searched).
O6 remapped (compacted) lanes are NOT exact for the fast reduction; ascending compaction IS exact
   for the strict reduction. Both directions must be demonstrated, not asserted.

## 7. Independent validation

Differential against an untouched reference implementation of each v8 reduction inside the same
binary, plus a second, structurally different oracle (naive sequential FP32 sum of decoded values)
that must agree only where the reference itself is order-free. Mutation controls must fail.

## 8. Future isolated hardware protocol

Measure d directly: instrument the quantized activation Group buffer for one layer, count blocks
with all-zero pairs, per token, per expert, over a fixed prompt set, at M=1 and at tile M.
No weights are available in this lane, so this is specified, not run.

## 9. Retention and fallback experiment

If d is below threshold, retain nothing: fall back to the unmodified projection. The primitive is
purely additive (a plan plus a masked load), so fallback is "ignore the plan", which is the
reference path. Report the measured d so the decision is data-driven.
