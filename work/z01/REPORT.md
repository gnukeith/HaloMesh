# Z01 REPORT — exact W2 tile compaction for native Mistral clamped-ReLU^2 FFNs

Lane work/z01, CPU core 14, one job, ulimit -v 460800, ulimit -f 16384. No weights, no
network, no services, no approvals, no deployment. Worktree source unchanged.

## Result

A production-shaped W2 tile-compaction primitive is **bit-exact** for the native Mistral
clamped-ReLU^2 W2 contract, under all four RDNA MODE.FP_DENORM settings and three readings of
V_DOT2_F32_F16 rounding. The exactness holds for **masked tile loads at the fixed
column-to-lane mapping**. Changing the column-to-lane mapping is **not necessary**, and for the
production decode reduction it is **not permitted**: it changes the FP32 reduction order and
diverges from the reference in 102/220 and 489/640 cases. The mechanism is nonetheless
**bandwidth-irrelevant at any plausible sparsity**: the production decode path reads W2 in
contiguous 128-byte spans, so nothing is saved unless 8 consecutive 32-blocks are dead, and a
1.25x per-committed-token win would need ~90% of them dead.

## Artifacts and reproduction

- [w2_tile_compact.cpp](/workspace/HaloMesh/work/z01/w2_tile_compact.cpp)
  sha256 6ed7ccec95eb647e58dcc8d47a47e1a3f52a02f733736cd5ce3837b659521522
- [run.log](/workspace/HaloMesh/work/z01/run.log)
  sha256 5b82b290a8bfa5e78bd30a5f4cfe86774c95fad24dff10ce75d640d8e9af4e52
- [PLAN.md](/workspace/HaloMesh/work/z01/PLAN.md)

```
g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -o w2_tile_compact w2_tile_compact.cpp
taskset -c 14 bash -c 'ulimit -v 460800; ulimit -f 16384; ./w2_tile_compact > run.log 2>&1'
```
Clean build, zero warnings. `RESULT: PASS checks=43 failures=0`. L2 simulation only; no
hardware speed is claimed anywhere.

## Exactness obligations: verdict each

| # | Obligation | Verdict | Evidence |
|---|---|---|---|
| O1 | masked skip == reference bitwise | PROVED by test | 0 mismatches over 220 cases x 4 modes x 3 dot2 models, 6427 skipped blocks per cell, MXFP4 strict + fast |
| O2 | scale byte read for every block, dead or not | PROVED by test, after a fix | `scale255_in_dead_block_still_rejected`: ref=NaN, scale_read=NaN, scale_skipped=+0 |
| O3 | one add(+0) per dead block at its own position | PROVED exact; necessity NOT demonstrated | `add_zero_per_dead_block_is_bit_exact`; `ftz_modes_never_hold_a_subnormal_accumulator` shows it is load-bearing only in mode2, and no subnormal accumulator was constructed inside the real projection |
| O4 | predicate is "all 32 quantized values are +-0" | PROVED by controls | `!(x>0)` predicate drops a real product (ref=0xc2000000 vs 0x00000000); static-zero-weight skip suppresses a NaN |
| O5 | signed zero | PROVED, and asymmetric | `mxfp4_chain_never_holds_minus_zero` (0/6000); `bf16_chain_can_hold_minus_zero` (1701/16000) |
| O6 | remapping is not exact for fast; ascending compaction is exact for strict | PROVED both directions | `strict_ascending_compaction_bit_exact` 0/640; `strict_lane_remap_is_not_exact` 489/640; `remap_controls_differ_on_reference` 102/220 and 103/220 |

### Two real defects the controls caught in my own first draft

1. **Scale validation was on the live path only.** A 255 E8M0 scale inside a dead block was
   silently accepted, turning a batch-level reject into a clean +0. Fixed by validating the
   scale byte before the skip branch in both projections. This is the "unskipped exception
   semantics" requirement and it is not optional.
2. **BF16 add(+0) is not a faithful stand-in while a chain holds -0.** A dead BF16 group
   contributes `w*0`, which is +-0 with the weight's sign, so add(+0) can turn -0 into +0.
   Reachable: BF16 x BF16 products reach 2^-266 and underflow to -0. Fixed with a guard that
   refuses to skip a group while any of that lane's four chains is -0. Witnessed adversarially:
   reference 0x80000000, guarded 0x80000000, unguarded 0x00000000, in modes 1 and 3.

MXFP4 needs no such guard: E4M3 values are multiples of 2^-9 and E2M1 values multiples of
2^-1, so every product is a multiple of 2^-10 and a nonzero chain cannot reach -0. A dead
MXFP4 block contributes exactly `((+0)+(+0)) * 2^-22 * s = +0` because the dead-block
activation scale is always exactly 2^-22 (`dead_block_activation_scale_is_2^-22`).

## Is changing the column-to-lane mapping necessary?

No, and for the deployed reduction it is forbidden.

- **Strict W2 reduction** (`projection<Shared,false>`, `ordered<32>`) is a *single ascending
  accumulator*: total = (((0+v0)+v1)+...+v223). Order is therefore invariant to which lane
  holds which block, and compaction in ascending block order is bit-exact (0/640 mismatches).
  Remapping is *permitted* here but still not *needed* for omission. Its real value is
  different: it makes traffic density-proportional at the 16-byte block quantum instead of the
  128-byte wave quantum, and it shortens a 224-long dependent FP32 add chain to L live blocks.
- **Fast W2 reduction** (`projection<Shared,true>`, the one `hm_moe_decode_dedup` and
  `hm_moe_persistent_fast` actually run) groups blocks by `b mod 8` into 8 lanes and then
  applies `sum_wave<8>`. Remapping changes the grouping and diverges (102/220). Masked loads at
  the fixed mapping are exact and are the only admissible form.
- The BF16 `dense_rows` path already contains a per-row lane rotation
  (`shift = (row*8) % groups` when `k>=2048 && k%1024==0`). That is part of the reference
  definition for both arms, so it is exact; it is not a licence to remap for omission.

So the answer to "or do masked tile loads permit exact omission at lower sparsity" is: masked
loads are exact at **every** sparsity, including zero, but their **traffic** saving is
granularity-limited. Compaction would lift the granularity limit and is only exact for the
strict reduction, which is not the production decode path.

## All traffic, and compaction cost

Both native formats have a **16-byte block quantum**: an MXFP4 32-block is 16 packed bytes plus
one E8M0 scale byte, and a BF16 8-group is 8 x 2 bytes. One traffic model covers both.

Per routed-expert W2 output row (N=1536, K=7168, 224 blocks):

| item | bytes | reducible? |
|---|---|---|
| MXFP4 data | 3584 | only at granule granularity |
| E8M0 scales | 224 | **no** — must be read for every block |
| plan build | 0 DRAM | 224 blocks x 32 B of already-resident LDS activation = 7168 B, once per (token, expert), amortized over 1536 rows |
| per-lane mask | 0 DRAM | 28 live bits per lane in the fast path = one u32 per lane, 32 B of LDS reads per row = 0.84% of the row's DRAM bytes |

So the ceiling on data saving is 3584/3808 = 94.1%, and it requires all 224 blocks dead.

The production decode path reads `(col*blocks + b)*16` with 8 lanes at `b = lane, lane+8, ...`,
so one wave-step is a **contiguous 128-byte span**. A dead block therefore saves DRAM bytes
only when all 8 blocks in its 128-byte span are dead. Measured on concrete 224-block patterns:

| pattern | dead | 16 B | 32 B | 64 B | 128 B |
|---|---|---|---|---|---|
| iid d=0.50 | 0.518 | 1728 | 2752 | 3392 | **3584** |
| iid d=0.90 | 0.906 | 336 | 640 | 1216 | **2048** |
| iid d=0.95 | 0.951 | 176 | 352 | 640 | **1280** |
| runs of 8 | 0.500 | 1792 | 1792 | 1792 | **1792** |
| alternating (non-adjacent) | 0.500 | 1792 | 3584 | 3584 | **3584** |

Clustering, not count, decides the saving. Non-adjacent zeros save nothing at 32 bytes and
above. `clustering_decides_savings_at_128B` and `nonadjacent_zeros_save_nothing_at_32B` pin this.

## The falsifiable condition for a large per-committed-token win

Shapes from `cycle/public/params.json`, BF16 trunk + MXFP4 routed experts:
dense layer 484.0 MiB (W2 242.0), MoE layer 265.6 MiB (W2 132.8). With 40 dense + 36 MoE
layers, per committed token **T = 28920 MiB and W2 = 14460 MiB = exactly 50.0%**. Every W2 in
this model consumes a clamped-ReLU^2 activation, so the opportunity envelope is all of W2.

**Hard wall: speedup = T/(T - s*W2) <= 2.000x at s = 1. 3x is arithmetically unreachable from
W2 omission alone, at any sparsity.** This is a ceiling on bytes, independent of mechanism.

Required block-dead density d (MXFP4, including the 16/17 scale factor):

| speedup | s needed | G=1 (16 B) | G=2 (32 B) | G=4 (64 B) | G=8 (128 B) |
|---|---|---|---|---|---|
| 1.05 | 0.095 | 0.101 | 0.318 | 0.564 | **0.751** |
| 1.10 | 0.182 | 0.193 | 0.440 | 0.663 | **0.814** |
| 1.25 | 0.400 | 0.425 | 0.652 | 0.807 | **0.899** |
| 1.50 | 0.667 | 0.708 | 0.842 | 0.917 | **0.958** |
| 2.00 | 1.000 | n/a | n/a | n/a | n/a |

Break-even against plan + metadata overhead (s ~= 0.002): d = 0.002 at 16 B, 0.045 at 32 B,
0.460 at 128 B. So at the production 128-byte quantum the mechanism is net-negative until
d ~= 0.46.

**Recurring density required:** at the production granule, a 1.25x per-committed-token win
needs ~90% of all 32-blocks dead, recurring per token and per expert, i.e. 8 consecutive
hidden units exactly zero for 90% of the 224 block spans. Independent ReLU^2 zeros at p=0.5
give a dead 32-block probability of 2.3e-10 and a dead 8-group probability of 3.9e-3. The
mechanism therefore requires **block-structured dead features**, which is an empirical
property of the checkpoint that I cannot measure here.

Density also collapses with tile width. A weight tile shared by M tokens can only skip a block
when every token is dead there: in the synthetic pattern, dead fraction was 0.25 at M=1 and
0.000 at M=2, 8, 16 and 64. Decode routed experts are M=1 per (token, expert) in
`hm_moe_decode_dedup`; grouped prefill tiles share weights across 16/32/64 tokens
(`expert_rows`), so the mechanism is decode-only in practice.

## Generalization to other native formats

| native weight format | data load omittable when the activation block is zero? | why |
|---|---|---|
| MXFP4 (E2M1 + E8M0) | **yes**, if the scale byte is still read | E2M1 has no NaN/Inf encoding; only the scale can be non-finite, and it is 1 byte per 17 |
| FP8 E4M3 + 32x32 UE8M0 | **no** | `dot<true>` ORs `fp8_nan_flags` over the data words and rejects; skipping the load skips the check |
| BF16 | **no**, without a load-time prevalidation pass | a NaN/Inf weight propagates to the output and is rejected at `store`; skipping suppresses it (`bf16_nonfinite_weight_in_dead_group`: ref=0xffc00000, skip=0x00000000) |
| HMZ3 (zip3) | **no** | escapes/exponents can be non-finite |
| MXFP4 with HMU2 packed scales | yes, if the packed scale code is still read | same structure as raw MXFP4 |

Both published MXFP4 scale layouts were handled: the linear transport layout `(E,N,K/32)` and
the CuTe 6D MMA serving layout `(32,4,N/128,4,K/128,E)`. The CuTe mapping was derived from
`_empty_mma_scales` + `_copy_linear_scales_to_mma` and verified to be a bijection
(0 out-of-range, 0 collisions over E=3, N=1536, 224 blocks). In that layout the four scales of
consecutive block quads are **4 contiguous bytes**, so scale traffic is 4-byte granular and can
never be reduced by skipping.

## Blocking dependencies and unverified items

1. **The v8 reference kernels cannot run this model's FFN at all.** They implement a gated
   SwiGLU MoE (`hm_expert{w1,w3,w2}`, `projected_swiglu`, topk 6 routed + 1 shared), while
   `params.json` specifies `ffn_type: squared_relu`, non-gated `ckpt_names=("w1","w2",None)`,
   topk 10. There is no clamped-ReLU^2 path anywhere in reference-v8/kernels. The primitive here
   is therefore built on the *published* Mistral contract (public/official-mlp.txt,
   official-moe.txt, official-mxfp4_routed_experts.txt) and reuses only the format-level v8
   pieces that are layout-identical (Group, E4M3/UE8M0 quantisation, `scale()`, the MXFP4 dot
   and the two projections). A real deployment needs the non-gated FFN first.
2. **`hybrid_layer_pattern` letter semantics are inferred, not verified.** The decoder
   (`vllm.models.mistral.common.layer_pattern`) is not among the allowed inputs. I used the
   only self-consistent reading: M=40 dense FFN, E=36 MoE, 16 layers without FFN, and `*`
   coincides exactly with `dsa.sharing == "full"` (verified: both at indices
   5,12,19,26,33,40,47,56,63,70,77,84). Because *every* W2 in the model is ReLU^2-fed, the
   split only changes the BF16/MXFP4 mix, not the qualitative conclusion.
3. **Block-dead density d of the real checkpoint is unknown.** No weights in this lane. Every
   number above is a required threshold, never an achieved speed.
4. **V_DOT2_F32_F16 exact rounding is not verified.** Three readings are modelled
   (accumulator-first, products-first, single rounding via exact 128-bit alignment). The skip
   invariant holds under all three because skipped products are exactly +-0. The exact3
   wide-exponent fallback was never taken (count 0).
5. **The MODE.FP_DENORM setting actually used is unknown.** All four are tested.

## Negative findings, preserved

- 3x decode from W2 omission is unreachable: the byte ceiling is 2.000x.
- Remapped lanes are not exact for the fast reduction (102/220) and not exact for the strict
  reduction either when the lanes are repacked (489/640), even though ascending single-chain
  compaction is exact for strict (0/640).
- Non-adjacent zeros save nothing at 32 bytes and above.
- The add(+0) token's *necessity* is not demonstrated: no subnormal accumulator was constructed
  inside the real W2 projection, because E8M0 scales are powers of two (two block contributions
  differ by at least the smaller one) and FP32 rounding absorbs a 2^-149 residue. It is kept
  because it costs one register add and removes the dependence on that argument.
- `reference_reductions_are_order_dependent` (264/300): the strict and fast reductions already
  disagree bit-for-bit on identical inputs, so order preservation is mandatory rather than
  optional, and any switch between them is a contract change, not a lossless optimisation.

## One smallest next implementation

Add a counter to `quant_group`/`quant_rows` in `reference-v8/kernels/hip/linear.hip` that
counts groups whose 16 pair words are all zero-or-negative-zero, per call, and expose the
histogram through the existing metrics path. That is a few lines, touches no hot-path
arithmetic, needs no weight access beyond what is already resident, and directly measures the
one unknown that decides everything: **d, at M=1, per layer and per expert**. If d < 0.46 at the
128-byte quantum, drop the mechanism entirely and keep the unmodified projection.

## Cost of failure

If d is below threshold the mechanism is net-negative: plan build plus 32 B/row of LDS mask
reads against zero DRAM saving, plus a predicated branch per block in the hot loop. Fallback is
"ignore the plan", which is the reference path, so the downside is bounded at a few percent of
LDS traffic and one branch per block.
