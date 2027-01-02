# D1 plan: native W1 -> activation -> W2 -> residual reference

Assigned ID: neuron D1; sole output: `work/d142`; core 0; exclusive lock
`cycle/limits/0`; CPU only. Input pin: source-only `neurons` packet, manifest
sha256 `d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59`
(root `*.txt`, `src/`, `manifest.sha256`, `params.json`; excludes `runs/` and
`prior/`).

## Decision / deliverable

Build a reusable Python oracle and JSON test vectors that pin, separately:

1. routed MXFP4 expert MLP: MXFP4 W1 (E2M1 + UE8M0 block-32) -> BF16 output
   -> `clamped_relu2` (clamp rounded to BF16 before square) -> MXFP8 dynamic
   activation quantization candidate (Blackwell) or BF16 (Hopper gap) -> MXFP4
   W2 -> residual update;
2. shared BF16 MLP;
3. dense BF16 MLP.

Shared/dense use the `ClampedReLU2FeedForward` kernel: FP32 clamp/relu/square
with one BF16 store rounding, no intermediate clamp rounding. Routed uses the
MoE activation: BF16 rounding of clamp before square. Residual write has two
incompatible source paths: Python BF16 fallback vs fused Triton FP32 FMA path.

## Sources / strongest qualified references

- `official-mlp.txt`: dense/shared `_clamped_relu2_kernel` (lines 18-35).
- `official-moe.txt`: `clamped_relu2` (195-199), MXFP8 key/paths (165, 398).
- `vllm-activation.txt`: generic `CLAMPED_RELU2_NO_MUL` (421-424).
- `official-wide_residual.txt`: fused write FMA (164-185), fallback write
  (473-484), fused-vs-fallback selection (515-545).
- `vllm-ocp_mx_routed_dequant.txt`: E2M1/UE8M0 dequant and nibble order
  (91-139).
- `official-mxfp4_routed_experts.txt`: packed weight/scale transport, CuTe
  scale-layout-only permutation, zero padding (82-96, 165, 404).
- `params.json`: clamp scale 16.0, squared_relu FFN, 3 wide residual streams,
  max_forget 0.1.
- Research kernels in `src/` are prior research, not native authority; used
  only to name incompatible earlier conventions (FP32 mid, GGML canonical
  nibble 8 -> +0, scale 255 -> qNaN error, guarded W2 skip).

Unresolved backend gaps (must not be presented as source-defined): BF16 GEMM /
TP all-reduce accumulation order; GPU `tanh`/`sigmoid` implementation; Blackwell
FlashInfer CuTe-DSL W4A8 fused activation/MMA numerics and dynamic MXFP8
activation quant kernel; Hopper Humming kernel numerics; PyTorch BF16 pointwise
fallback opmath; SP-residual wrapper. Oracle marks accumulation and MXFP8
activation quant as explicit assumptions/candidates.

## Hypothesis vs rival

- Source-pinned: routed and dense/shared activations have different BF16
  rounding points; residual fallback and fused paths differ in coefficient and
  update-add rounding; routed dequant preserves E2M1 signed zero and maps
  scale 255 to +inf scale.
- Rival/incompatible earlier variant: one activation rounding for both paths;
  GGML nibble 0/8 canonicalized to +0; scale 255 rejected as qNaN; naive
  `x == 0` W2 skip ignoring signed-zero clearing/nonfinite weights.
- Minimal disproof: find input bit patterns where each rival produces different
  output bits; vectors + negative controls must show the difference.

## Exactness / test method

Host CPU, Python stdlib only; strict IEEE binary32 bit helpers with RNE,
exact FMA, RNE BF16 conversion. tanh via double-rounded float32, cross-checked
against glibc `tanhf`; differences flagged as backend gap. Small synthetic
shapes only; no real payloads, no hardware, no network, no upstream execution.

Tests: run oracle against vectors (source-defined bits must match; candidate
fields reported separately), negative controls that mutate rounding/dequant/
skip/residual variants and must diverge, and a tampered-vector check that must
fail.

## Non-goals / cost / evidence

No performance, speed, launch, cache, or hardware claim. Overhead of host oracle
is irrelevant; vectors are tiny. Evidence level: L1 source/math derivation +
L3 host executable simulation only. Next consumers: coordinator E and ME10.
