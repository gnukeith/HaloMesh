# D73 PLAN — exact W2 load omission for ReLU^2 Mistral (MXFP4 + BF16)

## Current full path / cost (read-only inspection)

- Mistral Large 5 MLP is non-gated clamped ReLU^2:
  `x = relu(clamp_scale * tanh(x / clamp_scale))^2`, `W1` (K -> intermediate),
  `W2` (intermediate -> output). Sources read:
  `cycle/public/official-mlp.txt` lines 15-109,
  `cycle/public/official-moe.txt` lines 195-227, 300-390,
  `cycle/public/vllm-activation.txt` lines 403-423.
- Native checkpoint metadata from `cycle/public/flash/*-header.bin` only
  (headers, no weight payload read):
  - routed experts: `w1.weight` U8 `[7168, 768]`, `w1.weight_scale` U8 `[7168, 48]`,
    `w2.weight` U8 `[1536, 3584]`, `w2.weight_scale` U8 `[1536, 224]`
    => E2M1 x E8M0 MXFP4; K=7168, N=1536, 224 blocks of 32.
  - shared expert (BF16): `w1` `[7168, 5632]`, `w2` `[5632, 7168]`
    => K=7168, N=5632.
  - dense MLP (BF16): `w1` `[22528, 5632]`, `w2` `[5632, 22528]`
    => K=22528, N=5632.
  - 36 routed-MoE trunk layers + 1 MTP layer; 4 dense MLP trunk layers;
    `params.json`: dim 5632, n_layers 92, expert_hidden_dim 7168,
    expert_latent_dim 1536, clamp scale 16.0, `ffn_type=squared_relu`.
- Reference accumulation trees read from `../reference-wave8/kernels/hip/`:
  - BF16 GEMV (`dense.hip` `dense_rows<M=1, hm_bf16>` lines 100-228,
    `plain pointer`): 1 warp per output; 32 lanes; groups of 8 K values;
    lane owns groups `g = lane, lane+32, ...`; 4 FMA chains `acc[j%4]`;
    `dense_sum=(a0+a1)+(a2+a3)`; XOR tree `sum_wave<32>` masks 16,8,4,2,1
    (`wave.hpp` lines 47-56).
  - MXFP4 GEMV (`linear.hip` `gemv`, `dot_mxfp4_loaded` lines 95-110, 210-280):
    32 lanes (blocks >= 32); lane owns blocks `b = lane, lane+32, ...` in
    160-block staging chunks; per block 16 packed bytes -> 16 FP4 pairs;
    4 `fdot2` chains `part[i%4]`; `((p0+p1)+(p2+p3))*a.scale*s`; then
    `sum_wave<32>`. Scale byte 255 rejected (`factor`, lines 48-56);
    `scale(0)=2^-127`, `scale(255)=NaN` (`formats.hpp` 70-75).
  - MXFP4 strict/fused projection (`projection<..., Fast=false>` lines
    743-776) sums block dots sequentially per 32-block chunk via
    `ordered<32>`; fast path uses `sum_wave<8>`.
- Cost of full W2 path:
  - expert W2 per token-expert: 1536*7168/2 + 1536*224 = 5,505,024 + 344,064
    = 5.85 MB weights+scales (E2M1 packed) for 11.0 M MACs.
  - shared expert W2 per token: 5632*7168*2 = 80.74 MB for 40.4 M MACs.
  - dense MLP W2 per token: 5632*22528*2 = 253.76 MB for 126.9 M MACs.
  - decode is weight-bandwidth bound; prefill reuses each weight tile across
    many tokens.
- Prior art inspected:
  - `cycle/upstream/project-maya/src/nemochonk/nc_cpu_moe.cpp` lines 1-10,
    63-77, 178-220, 313-445, 1354-1442: INT8 MXFP4 CPU lane skips
    all-zero 256-element groups in W2 (`check_nz`); 0xFF E8M0 maps to
    2^127; scale is quantized INT8 scale, zero iff amax <= 1e-30.
  - `.../gpu/nc_sm120a.cu` lines 61-63, 208-250, 340-400: Blackwell W4A8
    fused clamped-ReLU^2 up requant; sanitizes UE8M0 0xFF -> 0x00; W2 MMA
    has no activation-zero load omission.
  - `cycle/upstream/atlas/kernels/.../moe_expert_relu2_down_shared.cu`
    lines 1-90, 120-190: fused relu^2+down GEMV preserves a fixed per-row
    k32 order; no skip. Tests require bitwise equality across grid splits.
  - `cycle/upstream/DeepInfer/.../v4_modules/mlp.py`: FP4 expert GEMM via
    DeepGEMM, SwiGLU only, no relu^2 or skip.
  - `project-maya/tests/nemochonk/ref_nemochonk.py` lines 98-105, 682-688,
    822-850: float64 reference; dequant `scale << 23` maps E8M0 0.
    to +0 and 255 to +Inf (differs from OCP/hardware on exceptions).

## Work to remove

No engine edit. This is a read-only research + isolated CPU differential
model. Candidate to remove later if not justified: per-block runtime skip
check in native row-major W2 GEMV; naive row/column compaction of W2 after
ReLU^2; reliance on 256-element group skipping for ordinary ReLU^2 sparsity.

## Assumptions

- Native weights/layout stay as checkpoint: W2 row-major `[N,K]`, MXFP4
  packed 16 bytes/32 K + 1 E8M0 byte/32 K; BF16 2 B/weight.
- Reference arithmetic is IEEE binary32 RN-even accumulation with FMA leaves
  (as in reference-wave8 kernels), initialized +0; output comparison is
  bitwise, errors invalidate the batch.
- Activation bit pattern is the stored BF16 (dense Triton path rounds after
  squaring; MoE path rounds clamp to BF16 before squaring); MXFP4 W2 sees
  post-MXFP8-quantized activation values (E4M3 + UE8M0 per 32).
- Hardware denormal mode is parameterized, not assumed: RDNA3.5 MODE
  FP_DENORM has 4 modes; default/actual device mode must be probed later.
- No weights accessible; all weights/activations in tests are synthetic.
- `w2_skip_model.cpp` models `V_DOT2_F32_F16/BF16` as the ISA pseudocode
  sequence of two FP32 product-adds (exact FP16/BF16 products -> equivalent
  sequential FMAs); WMMA's internal 16x16x16 tree is not bit-exact modeled.

## Conditional end-to-end opportunity and counterargument

Opportunity (conditional): skip loading a W2 packet only when every
activation leaf in that packet is exact zero in the exact post-activation
representation, weights are prevalidated finite/legal, and the same
accumulation tree slots remain. For native row-major decode:
- BF16 packet = 8 K elements (16 B load); at i.i.d. ReLU^2 zero probability
  p=0.5, P(packet all zero)=2^-8=0.0039; a 32 B DRAM sector holds 16 K
  elements, P(sector skipped)=2^-16=1.5e-5.
- MXFP4 packet = 32 K elements (16 B load + 1 B scale); P(block all zero)=
  2^-32=2.3e-10; adjacent-pair sector P(all 64 zero)=5.4e-20.
- Prefill/GEMM shares a weight tile across M token rows and/or tokens per
  expert; intersection requires all rows zero in the tile: p^(tile*M),
  effectively zero for ordinary independent ReLU^2 sparsity.
- 256-element group skip (project-maya CPU) requires 2^-256≈8.6e-78.
Counterargument: check/branch/metadata cost is paid every group even when
skip never triggers; row-major 16 B loads do not map to independent DRAM
sectors; compaction changes tree grouping/reduction order and can change
bits under cancellation. Only structured/static block sparsity, dead
channels, or an explicit K-major layout that preserves the reference tree
(or changes layout/tree with new verification) can produce meaningful
bandwidth savings; none is established from unknown real activations.

## Minimal disproof

CPU differential model must show, bitwise and with error status:
1. exact skip conditions match the reference tree for finite weights across
   randomized/adversarial ±0, NaN, Inf, subnormal, negative-product,
   cancellation, and all four denormal modes (with exact caveat where an
   add-zero flush token is needed);
2. naive row removal / compaction fails by reassociation;
3. naive predicates (`<=0`, `!(x>0)`, epsilon), unchecked skip with NaN/Inf
   BF16 weights or E8M0 0xFF, and wrong FTZ/subnormal widening fail;
4. signed-zero accumulator init caveat (-0 init breaks bitwise zero-sign
   equivalence even when actual +0 init is safe);
5. synthetic break-even shows native row-major skip loses at p=0.5 while
   conditional K-major/static-block variants could break even only with
   measured structured sparsity.

## Exactness summary to verify in model

- BF16 W2 skip group iff all 8 post-activation BF16 bits have magnitude 0
  (`bits & 0x7fff == 0`), W2 all finite (prevalidate once), tree structure
  and accumulator init +0 unchanged, and either skip performs the zero-FMA
  effect (including denormal flush) or denormal mode/acc invariant rules out
  subnormal accumulator; otherwise use add-zero flush token.
- MXFP4 W2 skip block iff all 32 post-MXFP8 E4M3 codes are ±0 (mag bits 0),
  activation quantization valid/finite, every W2 E8M0 scale byte prevalidated
  != 0xFF (and reference scale table pinned), tree slots retained (dot=0
  still added if tree expects it), acc init +0, same denormal handling.
- Never skip on pre-activation sign, raw logits, approximate epsilon, block
  dot cancellation, or unvalidated weight exceptions, including static zero
  weight blocks when activation can be NaN/Inf (0*NaN/Inf != 0).

## Independent validation

[Local workflow details omitted.]
separate read-only role with this model, an independent synthetic case set,
and a verdict without editing inputs. REPORT.md records this gap.

## Future isolated hardware protocol

On an isolated dev/build machine only (never compile on cluster), after
approval:
1. probe gfx1151/ROCm default and explicit FP_DENORM modes, V_DOT2_F32_F16
   and V_WMMA_F32_16X16X16_BF16 subnormal/±0/NaN behavior against CPU model;
2. run differential kernel test on synthetic W2/activation fixtures with
   zero/NaN/Inf/subnormal/0xFF scales, compare bits and error status;
3. collect per-layer, per-group (8, 16, 32, 256 elements) zero histograms on
   representative real activations, including M=1 and batched expert sharing;
4. A/B measure decode tok/s, prefill tok/s, TTFT/ITL p99, slowest stream,
   extra bytes/metadata, registers/LDS/branches; keep only if bitwise parity
   and sustained lossless gain; report all four performance dimensions.

## Retention and fallback experiment

Keep skip disabled by default behind an explicit compile/launch choice until
(1) bitwise parity and exception parity pass on hardware, (2) measured
q_effective exceeds the measured break-even for the chosen layout/format,
and (3) no regression to non-skip path. Fallback is the existing full W2
tree untouched; delete dead skip code if it cannot clear both gates.
