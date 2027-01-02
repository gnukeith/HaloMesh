# E10 REPORT - E09 ML5 loader descriptors to a native MXFP4 routed-expert path, 3 ranks

Assignment: work/e10 only, CPU core 4, one job, 900 MiB bound. No network, no
[Local workflow details omitted.]

## 1. Outcome

One routed MoE operation (routing, w1, activation, w2, weighted sum, rank
reassembly) runs end to end on miniature tensors, driven by the unmodified E09
loader's own descriptors. The rank-reassembled result matches an independently
written oracle byte for byte, and every alternative I could name that should
disagree does disagree, except the four that are provably irrelevant.

That is a wiring and semantics result. It is not a speed result: nothing ran on
a GPU, nothing was timed as a kernel, and no tok/s claim is made or supported.

## 2. Artifacts

| file | role |
|---|---|
| PLAN.md | plan written before implementation |
| e10_moe.cpp | fixture generator, E09 loader pipeline, 3 rank contexts, native path, controls, loader disproofs |
| oracle.py | independent implementation, own safetensors parser, no loader |
| run.sh | build, run, compare |
| mini_params.json, mini.safetensors, mini_gate.safetensors, inputs.bin | generated fixture |
| native_*.bin/txt, oracle_*.bin/txt | compared outputs |

Exact command: ./run.sh (builds with -O2 -ffp-contract=off -fno-fast-math,
taskset -c 4, ulimit -f 16384, ulimit -v 921600).

Measured on this run: 8.86 s wall including compilation, 213,584 kB peak RSS,
one job.

## 3. Results

Fixture: 70 published tensors, 276,688 published bytes, 128 rank spans, 3 ranks.
Expert ownership from the E09 rule: rank 0 owns 0,1,2; rank 1 owns 3,4,5;
rank 2 owns 6,7. Eight experts over three ranks is a partial boundary, and the
oracle re-derived the same ownership from the published rule without reading
the native answer.

| check | native | oracle | verdict |
|---|---|---|---|
| dequantised bf16 weights, 8 experts x 2 matrices | 131,072 B | 131,072 B | identical |
| routing ids and fp32 weights, 4 tokens | 172 B | 172 B | identical |
| reassembled output, 4 tokens x (64 fp32 + 64 bf16) | 1,536 B | 1,536 B | identical |

sha256 (native and oracle agree on all three):

    0ea57433a4bb03bab9da11d640551b6d3a0cfcd8258c2162d3d3a40ef3562467  dequant
    a7f33b17040437cd313cbd1ddc29a5975b9cb10428539fec5a4157d48490ae30  route
    956d53e04628051400482eaaae4a8fbf9a1d92f7482c15ad3323f8bbca783681  out

The native dequant bytes come from Loader::fetch on the rank spans, so a span
geometry error would show up here rather than being hidden by a direct read.

## 4. What is fixed by source and what is declared by me

Fixed by the official excerpts, and therefore worth the bit-exact comparison:

- packed byte holds element 2i in the low nibble;
- one E8M0 byte per 32 unpacked elements, scale columns = weight columns / 16;
- E2M1 code to fp32 bit construction, including -0.0 at code 8;
- E8M0 0 decodes to 2^-127, not zero;
- routing keys are logits + bias in logit space, a NaN key becomes +inf, and
  ties go to the lower expert id;
- weights are sigmoid of the raw logit, normalised over top-k, times
  routed_scale;
- the activation is relu(clamp*tanh(x/clamp))^2 with clamp 16.0, and the torch
  path rounds to bf16 before relu and square;
- experts publish w1 and w2 only, non-gated.

Declared by me, because the supplied excerpts do not pin it:

- the activation quantiser. The official MXFP8 dynamic quantiser is not in the
  supplied files, so the native path uses the v8 contract from
  kernels/tests/reference.hpp::project (E4M3 activations, E8M0 per 32);
- the per-block accumulation shape (32-element dot, then scaled by the
  activation and weight block scales);
- the cross-rank reduction. Declared as ((p0+p1)+p2) in rank order, which is
  what v8 transport/src/reduce3.hpp::scalar_reduce computes for a three-rank
  reduce, and the final store is bf16 round-to-nearest-even, which is what
  reduce3 does for a bf16 output;
- the sigmoid is evaluated in fp64 and rounded once to fp32;
- the route weight multiplies the bf16-rounded expert output in fp32.

The oracle implements the same declared contract in separate code, so the
output match proves the wiring and the contract, not that the contract equals
the shipped fused kernel.

## 5. Controls

Each alternative was executed on the same fixture. "DIFFERS" means the
alternative changes the result, so the check discriminates.

| control | result | meaning |
|---|---|---|
| C1 high nibble first | DIFFERS | nibble order is load bearing |
| C2 E8M0 0 read as zero | DIFFERS | 2^-127 is not zero |
| C3 E8M0 255 read as NaN (v8) | DIFFERS | official and v8 disagree, see D1 |
| C4 no bf16 rounding, finite | same, proved | E2M1 x E8M0 needs at most 2 significant bits, so the bf16 rounding is a no-op for every finite value |
| C4b no bf16 rounding, NaN | DIFFERS | only NaN canonicalisation is observable |
| C5 tie broken to the higher id | DIFFERS | tie rule is load bearing |
| C6 triton activation rounding | DIFFERS | the two official rounding points disagree |
| C7 route weight before w2 | DIFFERS | route placement is load bearing |
| C8 ranks reduced descending | DIFFERS | the reduce3 operand order must be pinned |
| C9 FMA in the block dot | same, proved | E4M3 x E2M1 products are exact in fp32, so FMA equals multiply then add |
| C10 fp32 sigmoid, reversed sum | DIFFERS | the router weight bits are not pinned by source |
| C11 experts in routing order | same, proved | fp32 addition commutes, so permuting a left fold cannot change bits |
| C13 flat accumulator | same, proved | contiguous expert blocks make the per-rank fold identical to a global id-ordered fold |
| C14 tree reduce p0+(p1+p2) | DIFFERS | association, not permutation, is the real ambiguity |
| C15 v8 router reused for ML5 | DIFFERS | the existing route_row is not the ML5 contract |
| C16 bias applied in score space | DIFFERS | bias space is load bearing |
| C12 tanh in fp32 | same, not exercised | see P3 |
| P1 official 128/64/4 padding | same, proved | padding to 128 rows, 64 packed columns and 4 scale blocks is bit-neutral here |
| P2 padded buffer, unpadded scale stride | DIFFERS | padding the weights without padding the scale stride corrupts the result |

Probes:

- expert 7 carries E8M0 bytes 255 and 0. Its dequantised w1 holds 56 infinities,
  8 NaNs and 504 zeros out of 4096 elements, and the oracle agrees bit for bit.
- a NaN logit on expert 3 selects expert 3 first, then 0 and 5, which is the
  official NaN-key-becomes-plus-inf rule.
- P3: over 128,001 sampled inputs in [-64, 64], libm tanhf and libm tanh rounded
  to fp32 agree everywhere, so the tanh choice is not observable with this
  libm. torch's own tanh was not available and was not tested.

Loader-level disproofs, run against the real E09 code:

- a spec with expert_latent_dim 48 is refused with ERR_SPEC, so a partial
  32-element scale block is not a supported format;
- publishing layers.0.experts.0.w3.weight is refused with ERR_EXTRA, so the
  gate/up assumption is not merely wrong numerically, it cannot bind.

## 6. Divergences the coordinator must decide

- D1, E8M0 255. Official dequant_routed_mxfp4 makes it +inf; v8
  kernels/hip/formats.hpp:75 makes it NaN. C3 shows the two differ on real
  bytes. A published block with scale 255 will produce infinities on one path
  and NaNs on the other.
- D2, routing. The existing v8 router uses sqrt(softplus(z)) + bias keys and
  raw/total weights. ML5 needs sigmoid_bias_routing. C15 shows the ids change.
- D3, gate and activation. The existing native expert path is three matrices
  and SwiGLU. ML5 publishes w1 and w2 and uses clamped squared ReLU. L2 shows
  the third matrix cannot even bind.
- D4, route weight placement. The official fused MoE applies topk weights at
  finalize, after w2. The existing v8 reference folds the route weight into the
  intermediate. C7 shows they differ.
- D5, activation rounding point. The official source contains both a torch
  path that rounds to bf16 before relu and square, and a triton kernel that
  keeps fp32 until the store. C6 shows they differ.

## 7. Observed loader behaviour worth recording

The first run failed with ERR_SHARD_EMPTY: "2 split units cannot cover 3
ranks: layers.0.attention.wq.weight". A row-split tensor with fewer units than
ranks is refused rather than silently leaving a rank empty. The published ML5
geometry clears this (n_heads 32, dsa heads 8), but a miniature or a reduced
deployment must respect it.

## 8. What this does not show

- No timing, no tok/s, no prefill, no TTFT, no concurrency. Nothing here
  qualifies at any level of the evidence ladder beyond a host prototype.
- No GPU, no RDMA, no collective. The three ranks are three contexts in one
  process that each fetch only their own spans; the reassembly is an ordered
  in-process sum, not a transport reduce.
- No real payload. The fixture is generated from the loader's own expected
  table with a miniature spec, so tensor names, dtypes, shapes, ownership and
  the scale-to-weight ratio are exercised, but the published 512-expert
  geometry is not.
- MTP is out of scope and the miniature spec sets mtp.n_layers to 0. GGUF is
  out of scope and was not touched.
- The declared contract is mine. Where the supplied source is silent I chose
  and documented rather than guessed silently, and the choices above are the
  ones a reviewer should attack first.

## 9. Falsifiable conditions for a 3x claim

Nothing in this work supports a 3x decode or prefill claim, and no such claim
is made. The conditions that would have to hold before any such claim could be
argued from this lane are:

1. the native expert path must be measured on the target architecture with the
   real published expert bytes, not the miniature;
2. the dequant-free MXFP4 x E4M3 path must be shown to reach a stated fraction
   of the measured memory-bandwidth roofline for the expert weight bytes,
   because the whole point of keeping the weights packed is to move fewer
   bytes per token;
3. the D1 to D5 decisions must be fixed, otherwise any measured output is not
   the model's output;
4. the reduction order must be pinned to the transport's actual reduce3 operand
   order, otherwise a three-rank result is not reproducible across runs.

Which assumptions would make a mechanism incremental here: if the expert GEMM
is already bandwidth bound on the packed bytes, then removing the separate
dequant pass changes nothing measurable, because there is no dequant pass in
this path at all. The remaining lever in this lane is the number of experts
touched per token, which is fixed by the published top-k of 10 and cannot be
changed without breaking the contract.

[Local workflow details omitted.]

The byte-binding half generalises: nibble order, E8M0 semantics and the
32-element block are properties of the MXFP4 container, so the same dequant
check applies to any MXFP4 checkpoint. The routing, activation and gate
findings do not generalise: they are specific to the ML5 contract and are
exactly the parts that must be re-derived per family.

## 11. Smallest next implementation

Add the D1 decision as an explicit, checked decode in the native path and
re-run this harness against the real published expert headers, so the
scale-byte histogram of the actual checkpoint decides whether D1 is reachable
in practice. That is a few lines plus one census pass over the published
header, and it converts the most dangerous open question into a measured one.

## 12. Blockers

None that stop this lane. Five decisions listed in section 6 are needed before
any kernel work or any cluster step, and none of them should be made by
default.
