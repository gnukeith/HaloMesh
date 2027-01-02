# E10 PLAN - ML5 loader descriptors -> native MXFP4 routed-expert path (3 ranks)

Scope: host-only, CPU, one job. Read-only inputs: cycle/e09 loader sources,
cycle/public official vLLM excerpts, review/reference-v8 kernels. No network,
no HIP, no Cargo, no model payload, no writes outside work/e10.

## 1. Current full path and cost (what exists today)

E09 gives a *descriptor* layer only: published safetensors header -> expected
table -> bindings -> rank-local byte spans -> fetch(). It proves byte ranges,
ownership and pairing. It computes nothing.

The only native MXFP4 expert path that exists is v8's, and it is for the
Wave-8 model, not ML5:

- `kernels/tests/reference.hpp::project` - MXFP4 x E4M3 GEMM contract:
  activation quantised to E4M3 per 32 elements with an E8M0 block scale,
  weights E2M1 low-nibble-first, weight scale E8M0 per 32 elements, per-block
  fp32 dot then `total += dot * sa * sb`.
- `kernels/tests/oracle.hpp::expert` - three matrices (gate/up/down) and
  SwiGLU, route weight folded into the intermediate.
- `kernels/hip/router.hpp::route_row` - sqrt(softplus(z)) + bias keys,
  weight = raw / total.
- `kernels/hip/formats.hpp::scale` - E8M0 255 decodes to NaN.

Official ML5 (cycle/public) says something different on three axes:

- experts publish exactly w1 + w2, non-gated (`w13_num_shards == 1`,
  `ckpt_names=("w1","w2",None)`);
- activation is `relu(clamp*tanh(x/clamp))^2`, not SwiGLU;
- routing is `sigmoid_bias_routing`: keys = logits + bias (logit space),
  NaN key -> +inf, ties resolved to the lower expert id, weights =
  sigmoid(raw logit) normalised over top-k times routed_scale.

So the missing step is not "load bytes"; it is a native expert path whose
layout, scales, accumulation and routing are each traceable to a named source,
plus the divergences written down instead of assumed away.

## 2. Work this increment does

One routed MoE operation (routing + w1 + activation + w2 + weighted sum) for
T tokens over E experts, executed as three rank contexts that each fetch only
their own E09 spans, then reassembled.

- fixture: miniature spec + real safetensors shard with real payload, built
  from the loader's own expected table (same recipe as E09's test harness);
- native path: engine MXFP4xE4M3 GEMM contract + official ML5 dequant,
  activation and routing;
- independent oracle in Python, written from the official excerpts and the
  declared contract, reading the shard with its own parser (no loader);
- controls that must fail, and loader-level disproofs.

## 3. Assumptions, each with its source

| # | Assumption | Source | If wrong |
|---|---|---|---|
| A1 | packed byte holds element 2i in the low nibble | official `_dequant_routed_mxfp4_kernel`; v8 `ref::project` | control C1 |
| A2 | one E8M0 byte per 32 unpacked elements, scale cols = weight cols / 16 | official `prepare_ml5_mxfp4_routed_experts`; E09 `bind_all` | loader refuses otherwise |
| A3 | E8M0 0 -> 2^-127, not zero | official `scale_f`; v8 `scale()` | control C2 |
| A4 | E8M0 255 -> +inf (official) but NaN (v8) | official vs `formats.hpp:75` | control C3, divergence D1 |
| A5 | no gate/up: experts are w1,w2 only | official `create_weights`; E09 expected table | loader disproof L2 |
| A6 | activation = clamped squared ReLU, clamp 16.0 | official-mlp, params.json | control C6 |
| A7 | routing keys = logits + bias, NaN -> +inf, lower id wins ties | official `_sigmoid_bias_topk_kernel` | control C5 |
| A8 | weights = normalised sigmoid(raw logit) * routed_scale | official `sigmoid_bias_routing` | control C10 |
| A9 | route weight applied to the expert output | standard fused-MoE finalize | control C7 (v8 applies it earlier) |
| A10 | rank ownership = contiguous expert blocks, E/ranks with remainder first | E09 `shard_ranks` | verified by span census |

## 4. What is NOT fixed by the supplied source (isolated, not hidden)

- the MXFP8 dynamic activation quantiser itself is not in the supplied
  excerpts; the engine's `ref::project` E4M3+E8M0 quantiser is used and
  declared as the contract;
- accumulation order inside the fused kernel, and whether the dot uses FMA
  (`dense_accumulate` does, `ref::project` does not);
- sigmoid implementation and the top-k weight summation order;
- cross-rank reduction order.

Each of these is emitted as an alternative and checked for a discriminating
counterexample rather than silently chosen.

## 5. Conditional end-to-end opportunity and counterargument

If the native path is correct, E09 spans can feed a rank-local expert buffer
with no repacking: the published expert tensor is already the kernel layout,
and the official 128-row / 64-packed-column padding is numerically neutral
when K padding is a whole number of 32-blocks (proved and executed here).
That removes a repack pass on the load path.

Counterargument: none of this is a speed result. Nothing here runs on a GPU,
and no timing is claimed. The value is a wiring proof plus three concrete
divergences the coordinator must decide on before any kernel work.

## 6. Minimal disproof

- dequantised bf16 weight bytes compared bit-for-bit against an independent
  implementation, including every E2M1 code and the unusual scales;
- routing ids and weights compared bit-for-bit, with an explicit tie token;
- the reassembled 3-rank output compared bit-for-bit against the oracle;
- negative controls that must disagree, and loader rejections for the
  unsupported-format and gate assumptions.

## 7. Independent validation

Python oracle, separate code and language, no shared helper, reads the shard
directly. Its dequant and routing are written from the official excerpts; its
GEMM follows the declared contract. A reviewer reproduces both sides from the
committed fixture.

## 8. Future isolated hardware protocol (not run here)

On a build machine, cross-compile the same expert path for gfx1151, feed the
same fixture bytes, and compare device dequant and routing ids against these
host references bit-for-bit before any timing is attempted.

## 9. Retention and fallback experiment

The fixture is regenerated deterministically; `run.sh` rebuilds, reruns and
recompares. If a future loader revision changes span geometry, the run fails
on the ownership census rather than silently computing something else.
