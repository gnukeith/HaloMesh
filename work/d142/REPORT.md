# D1 report: independent native reference for W1 -> activation -> W2 -> residual

Assigned: neuron D1, sole output `work/d142`, dev CPU only, assigned core 0,
exclusive lock `cycle/limits/0`. No hardware, network, services, Model
payloads, real prompts, or upstream code execution. No commit made.

Input pin: source-only `neurons` packet, manifest sha256
`d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59`.
Verified with `verify_source_pin.py`: 52 source-only entries match manifest;
12 `runs/` and `prior/` entries excluded and not read. Read: root `*.txt`,
`params.json`, `src/` specs/tests only as assigned; no prior reports or run
rows were used.

## Decision

Deliver a reusable host oracle (`native_oracle.py`), 65 static vectors
(`vectors.json`, canonical bit patterns), a runner with rival-mutation
negative controls and glibc cross-checks (`run_vectors.py`), a reproducible
vector builder (`build_vectors.py`), and source-pin verifier
(`verify_source_pin.py`).

The native reference pins three *separate* profiles, not one conflation:

1. **routed MXFP4 expert**: MXFP4 W1 (E2M1 + per-32 UE8M0) -> BF16 W1 output
   -> routed `clamped_relu2` (BF16 rounding of clamp **before** square) ->
   BF16 activation -> MXFP8 dynamic activation quant (Blackwell candidate,
   unresolved native kernel) or BF16 (Hopper path gap) -> MXFP4 W2 -> BF16
   output -> wide residual update.
2. **shared BF16 expert**: BF16 W1 -> dense/shared activation kernel (FP32
   clamp + relu + square, single BF16 store) -> BF16 W2 -> wide residual.
3. **dense BF16 FFN**: same dense/shared activation path as shared, separate
   geometry/profile pin.

Residual write itself has two incompatible source paths: fused Triton kernel
(FP32 coefficients and FP32 update/extra sum, one BF16 store after FMA) versus
Python fallback (coefficients cast to BF16, extra update added in BF16,
PyTorch BF16 elementwise opmath).

## Source map: which implementation defines each rounding point

Line numbers refer to the pinned source-only packet files.

| Stage | Dense / shared BF16 (`ClampedReLU2FeedForward`) | Routed MXFP4 (`MistralLatentMoE.experts`) | Status |
|---|---|---|---|
| W1 | `ColumnParallelLinear` BF16; output BF16 (`official-mlp.txt` 88-92, 106). GEMM accumulation/order not in packet. | Packed MXFP4 weights/scales (`official-mxfp4_routed_experts.txt` 82-94); Hopper dequant-to-BF16 source (`vllm-ocp_mx_routed_dequant.txt` 91-138) or Blackwell W4A8 (`activation_quant_key=kMxfp8Dynamic`, `official-mxfp4_routed_experts.txt` 165, 180). W1 output BF16. | Weight decode defined for vllm-ocp dequant; Blackwell/Hopper MMA accumulation **unresolved** |
| Clamp | `clamped = clamp_scale * tanh(x * inv_clamp_scale)` FP32 (`official-mlp.txt` 32-33); `inv_clamp_scale = 1/16`, exact 0.0625. | `clamped = clamp_scale * tanh(input.float()/clamp_scale)` then **cast to input dtype (BF16)** (`official-moe.txt` 195-199; `vllm-activation.txt` 421-423). | Source-defined; GPU tanh/sigmoid lowering **unresolved** (oracle convention: binary64 math.tanh rounded to FP32, matched glibc tanhf) |
| ReLU | `tl.maximum(0.0, clamped, tl.PropagateNan.ALL)` FP32 (`official-mlp.txt` 34). NaN propagates. | `torch.relu(clamped).square()` on BF16 (`official-moe.txt` 199; `vllm-activation.txt` 423). | Source-defined; NaN payload unresolved (oracle canonicalizes to 0x7FC0) |
| Square / activation output | `(relu * relu).to(out_ptr.dtype.element_ty)` -> **one BF16 rounding after square** (`official-mlp.txt` 35). | `square` on BF16 -> BF16 rounding after square, but only after clamp was already rounded to BF16 (`official-moe.txt` 197-199). | Source-defined and **incompatible between dense/shared and routed** |
| W2 input | BF16 activation (BF16 trunk profile). | Blackwell: dynamic MXFP8 (`kMxfp8Dynamic`) of BF16 activation (`official-mxfp4_routed_experts.txt` 165; `mxfp4_mxfp8_moe_quant_config`). Quant kernel not in packet; candidate modeled after `_rms_norm_store` (`official-wide_residual.txt` 84-101). Hopper: `activation_quant_key=None` (`official-mxfp4_routed_experts.txt` 404) / Humming path not in packet. | **Unresolved backend gap** (candidate labeled clearly) |
| W2 | `RowParallelLinear` BF16; output BF16; TP all-reduce path/order not in packet (`official-mlp.txt` 94-101, 107-108). | MXFP4 W2 (same packed E2M1/UE8M0); output BF16. Dequant rounding `.to(tl.bfloat16)` defined for vllm-ocp path (`vllm-ocp_mx_routed_dequant.txt` 135-136). | Dequant defined; MMA accumulation/scale application **unresolved** |
| Residual write | Fused Triton: `update += extra` FP32; `write = sigmoid(logit)*2.0` FP32, `retention = tl.fma(sigmoid(-logit), -max_forget, 1.0)` FP32; `x = tl.fma(update, write, x.to(fp32)*retention).to(x.dtype)` (`official-wide_residual.txt` 164-183). Python fallback: `write`/`retention` cast to `residuals.dtype`; `extra_update` added in BF16; `residuals*retention` then `torch.addcmul(..., update.to(dtype), write)` (`official-wide_residual.txt` 473-484, 524-526). Path selected by CUDA/batch-invariant/dtype condition (`official-wide_residual.txt` 515-519). | Same wide residual code receives routed/shared outputs (`official-model.txt` decoder path; `official-moe.txt` shared_experts). | Source defines two different rounding points; PyTorch BF16 pointwise opmath and Triton sigmoid lowering **unresolved** |
| Wide read mix / RMSNorm | Fused mixes with `factor.to(x.dtype).to(fp32)` BF16-rounded read factor (`official-wide_residual.txt` 196); Python `torch.matmul(factors.to(residuals.dtype), residuals)` (`official-wide_residual.txt` 441-444); `_rms_norm_store` BF16 store (`official-wide_residual.txt` 76-81). | Same. | Out of core W1->W2->residual write scope; noted as downstream gap |

`params.json`: `ffn_type="squared_relu"`, `squared_relu_tanh_clamp_scale=16.0`,
`wide_residual.num_residuals=3`, `wide_residual.retention.max_forget=0.1`,
`moe.experts_fake_quant="mxfp4"`, `converted.PackMxfp4RoutedExperts=true`.
The checkpoint supplies packed MXFP4 routed experts, so BF16 trunk layers use
`MistralBf16Mxfp4Mxfp8RoutedExpertsConfig` (unquantized linears = BF16),
routed experts use packed MXFP4. No full checkpoint supplied.

## Native reference details that are source-defined

- **Clamp/ReLU2 formulas**:
  - dense/shared: `c = f32(16 * tanh_f32(f32(y) * 0.0625))`,
    `r = max_propagate_nan(0, c)`, `out = bf16(f32(r) * f32(r))`.
  - routed: `c = f32(16 * tanh_f32(f32(y) * 0.0625))`,
    `c_bf16 = bf16(c)`, `r = relu_bf16(c_bf16)`, `out = bf16(r * r)`.
  - research FP32 variant (not native for BF16 output): keeps FP32 mid and
    returns raw FP32 square; included as an incompatible rival.
- **MXFP4 packed row**: `weights uint8 (E, N, K/2)`, `scales E8M0 uint8
  (E, N, K/32)`; low nibble first (`k=2q` low, `k=2q+1` high)
  (`vllm-ocp_mx_routed_dequant.txt` 114, 135-138). CuTe transport changes only
  scale layout and zero-pads smaller shards; FP4 codes are not reordered or
  re-encoded (`official-mxfp4_routed_experts.txt` 89-94).
- **E2M1 decode** (`vllm-ocp_mx_routed_dequant.txt` 91-99): codes 0..7 =
  +{0, .5, 1, 1.5, 2, 3, 4, 6}; sign bit is bit 3; code 8 = **-0.0**
  (0x80000000), not canonical +0.
- **UE8M0 scale** (`vllm-ocp_mx_routed_dequant.txt` 127-130): 0 -> 0x00400000
  (2^-127 subnormal), 1..254 -> `byte << 23` (2^(s-127)), **255 -> +inf**
  (`0x7F800000`); product with E2M1 value in FP32 then `.to(tl.bfloat16)`.
  Scale 253/254 can overflow finite E2M1 values to +/-Inf on the BF16 store;
  scale 255 makes nonzero nibble +/-Inf and zero nibble NaN (0*inf).
- **Residual fused vs Python** as table above; `max_forget` modeled as float32
  0.1 (`0.1f`) per tensor/scalar convention; scalar lowering noted unresolved.

## Unresolved backend gaps (explicit)

1. **BF16 GEMM / RowParallel TP all-reduce**: cuBLAS/CUTLASS accumulation
   order, split-K, and all-reduce rounding are not in the packet. Oracle uses
   explicit `seq_fma_f32` (FP32 FMA over k ascending from +0, single BF16
   output round) for dense/shared and MXFP4-dot vectors; `accum_order_*`
   vectors show order changes change BF16 output (`0x0000` vs `0x3f80`) and
   FP32 vs BF16 accumulation changes output (`0x3f81` vs `0x3f80`). These are
   contract/backend-gap probes, not claims about native GEMM.
2. **GPU `tanh` / `sigmoid` lowering**: packet shows `tldevice.tanh`,
   `torch.tanh`, `tl.sigmoid` calls, not their implementations. Oracle uses
   binary64 `math.tanh`/`exp` rounded to FP32; cross-checked on all vector
   inputs against glibc `tanhf` (0 mismatches) and `fma32` against glibc
   `fmaf` (256 sweep + vector calls, 0 mismatches). A 1-ULP GPU difference
   remains possible in principle and is not claimed resolved.
3. **Blackwell CuTe-DSL W4A8 routed kernel** (`FlashInferCuteDSLMxfp4Experts`)
   and **dynamic MXFP8 activation quant kernel**: source not in packet. Oracle
   marks `mxfp8_quant_candidate` (modeled from `_rms_norm_store` lines 84-101)
   as candidate/unresolved. Candidate effects are separated from pinned
   vectors (`routed_mxfp4_step` shows candidate W2 row1 `0x3fbf` vs BF16
   `0x3fc0`).
4. **Hopper Humming / `Mxfp4MoEMethod` with packed checkpoint**: not in
   packet; `MistralHopperOnlineMxfp4MoEMethod` shows
   `activation_quant_key=None` for online path, but packed-checkpoint Hopper
   path uses `Mxfp4MoEMethod` not supplied. Activation precision/rounding and
   MMA numerics unresolved.
5. **PyTorch BF16 elementwise opmath** in `WideResidualConnection.write`
   fallback (`residuals * retention`, `addcmul`, `update + extra_update`) is
   not defined in the packet; oracle models one BF16 rounding per PyTorch op
   with FP32 internal arithmetic. Fused vs fallback divergence holds with
   robust margins, but fallback exact bits are an oracle convention.
6. **SP residual wrapper** (`sp_residual.call_row_parallel` referenced in
   `official-mlp.txt` 12, 108) not supplied; oracle covers non-SP linear path.
7. **NaN payloads**: source leaves NaN payload selection unspecified; oracle
   canonicalizes NaN to 0x7FC0 BF16 / 0x7FC00000 F32 (sign preserved where
   applicable). Tests assert NaN propagation and canonical bits; payload
   bit-exactness is not claimed.
8. **Out of scope / unknown**: S=1,2,4,8 batch behavior, cache reuse, expert
   overlap, launch/synchronization/cleanup/failure costs, full-model parity,
   cold prefill, and per-session speed are not measured or claimed. No
   tolerance/approximation/re-quantization/alternate target is introduced by
   the reference; skipped-path feasibility is not asserted by this report.

## Adversarial vectors and negative controls

`vectors.json` has 65 vectors in 13 categories: `fma_primitive=9`,
`activation=16`, `dequant=19`, `dequant_row_order=1`, `w2_row=5`,
`residual=5`, `dense_step=1`, `shared_step=1`, `routed_step=1`,
`routed_w1_scales=1`, `routed_residual=1`, `accumulation=2`,
`mxfp8_candidate=3`. 25 rival expected values are asserted to differ from the
native/source value; `run_vectors.py` also runs a tampered-vector negative
control (changing `act_y_1_0.dense_bf16` from `0x3f7f` to routed rival
`0x3f80`) and requires failure.

Representative discriminators (bits are BF16 unless noted):

| Vector | Reference result | Incompatible rival result |
|---|---|---|
| `act_y_1_0` (y=1.0) | dense `0x3f7f`, research FP32 `0x3f7f55b6` | routed pre-round `0x3f80` |
| `act_y_2_0` (y=2.0) | dense `0x407d`, research FP32 `0x407d5b53` | routed `0x407e` |
| `act_y_0_155` (y=0x3e1f) | dense `0x3cc5` | routed `0x3cc6` |
| `act_y_neg_zero` | clamped `0x80000000` F32, output `0x0000` | never -0 output; tests signed input |
| `act_y_qnan` / `act_y_snan` | `0x7fc0` (propagate NaN) | naive `fmax` gives `0x0000` |
| `act_y_pos_inf` / `neg_inf` | `0x4380` (256) / `0x0000` | exercises tanh clamp endpoints |
| `act_y_144` / `act_y_256` / max finite | clamp saturation `0x4380` | clamp saturation probes |
| `deq_code8_sc127_native_neg_zero` | native `0x8000` (-0) | GGML canonical `0x0000` |
| `deq_code8_sc0_native_neg_zero` | native `0x8000` | GGML canonical `0x0000` |
| `deq_code1_sc0_subnormal` | `0x0020` (2^-128 BF16 subnormal) | scale-0 subnormal/FTZ risk |
| `deq_code2_sc253_pow126`, `deq_code2_sc254_pow127` | finite `0x7e80`, `0x7f00` | scale range boundary |
| `deq_code6_sc253_overflow`, `deq_code6_sc254_overflow` | `0x7f80` (+inf) | overflow corner |
| `deq_code2_sc255_native_inf_vs_qnan` | native `0x7f80` | GGML `0x7fc0` qNaN |
| `deq_code15_sc255_native_neg_inf_vs_qnan` | native `0xff80` | GGML `0x7fc0` |
| `deq_code0_sc255_zero_times_inf_nan` | `0x7fc0` NaN | 0*inf corner |
| `deq_row_low_nibble_first` | `0x3f00, 0x3f80` | swapped high-first rival |
| `w2_signed_zero_clearing_skip` | dense FMA `0x0000` (+0) | naive zero-skip `0x8000` (-0) |
| `w2_negative_zero_input_clearing` | dense `0x0000` | naive skip treats -0 inactive -> `0x8000` |
| `w2_nonfinite_weight_zero_input` | dense `0x7fc0` NaN | naive zero-skip `0x0000` |
| `w2_signed_zero_weight_native_vs_ggml` | native `0x8000` | GGML canonical `0x0000` |
| `w2_nan_input_finite_weight` | dense `0x7fc0` | positive-only skip `0x0000` |
| `residual_fused_vs_python_update_pos` | fused `0x4001` | Python fallback `0x4000` |
| `residual_fused_vs_python_update_neg` | fused `0xbdb4` | Python fallback `0xbdb0` |
| `residual_3stream_extra_update` | fused `0x4066,0x4092,0x3fd5` | Python `0x4065,0x4091,0x3fd4` |
| `routed_mxfp4_step` | BF16 W2 `0x3f80,0x3fbf` | MXFP8 candidate W2 `0x3f80,0x3fc0` |
| `routed_w1_special_scales` | native scale255 full block `+inf` -> activation `0x4380` | GGML qNaN -> `0x7fc0` |
| `accum_order_cancel_order` | sequential `0x0000` | reordered `0x3f80` (backend gap probe) |
| `accum_fp32_vs_bf16_accum` | FP32 accum `0x3f81` | BF16 accum `0x3f80` |
| `mxfp8_activation_candidate` | 448->`0x7e`, 432 tie->`0x7e`, 424->`0x7d`, 1.0625->`0x38`, 1.09375->`0x39`, 2^-10->`0x00`, scale `[127]` | candidate only |
| `mxfp8_activation_candidate_scale_roundup` | scale `[119]` round-up branch | candidate only |
| `mxfp8_activation_candidate_zero_group` | scale `[0]`, q all 0 | candidate only |

## Inputs / ranges tested

- Synthetic tiny tensors only; no model weights, real tokens, prompts, logs,
  or payloads. Dimensions: dense/shared K=4, N=3, one W2 row (plus 3 residual
  streams); routed K1=32, 32 W1 rows, K2=32, 2 W2 rows; W2 rows K=32/64/96;
  activation vectors are individual BF16 bit patterns; dequant covers all
  selected (code, scale) corners; MXFP8 candidate groups of 32.
- Bit ranges: BF16 all sign/exponent classes including subnormals (0x0001,
  0x0080, 0x8000, 0x7F7F, 0x7F80, 0xFF80, 0x7FC0, 0x7F81); FP32 FMA inputs
  include signed zeros, subnormal product underflow, infinities and NaNs;
  UE8M0 scales tested at 0, 1, 127, 253, 254, 255; write/retention logits
  tested at 0.0, 0.1, 0.2, -0.3, 0.5, 1.0, -0.5; update/extra values
  +1, +2, -1, +0.5, -0.0, +/-inf, NaN.
- Pin check command verified 52 source-only entries (root txt/params/src) and
  excluded 12 `runs/`+`prior/` entries (not read).

## Verification evidence (host CPU, core 0, exclusive lock)

Commands run from `work/d142` with `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR="$PWD"`, and
`flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/0 taskset -c 0`:

1. `python3 build_vectors.py`
   -> `wrote vectors.json vectors: 65` (all hardcoded assertions passed).
2. `python3 run_vectors.py`
   -> `vectors=65 categories=13`
   -> `rival_checks=25 tamper_caught=True`
   -> `libm_checks tanh=14 vector_fma=9 sweep_fma=256` (0 mismatches)
   -> `PASS all vectors, negative controls, tamper check`
3. `python3 verify_source_pin.py --source-dir <assigned neurons packet>`
   -> `manifest_sha256=d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59`
   -> `source_only_verified=52 excluded_runs_prior=12 failures=0`

`run_vectors.py --no-libm` is available for hosts without libm; default
cross-checks glibc `fmaf`/`tanhf`. Evidence level: L1 source/math derivation
and L3 host executable simulation only. No speed, throughput, hardware, or
approval claim.

### Failures / negative findings

- Final host runs: 0 vector failures, 0 libm cross-check failures, pin
  failures 0; tamper negative control failed as required.
- Development-time hand-expectation failures corrected before final artifacts:
  scale-0 code1 expected `0x0040` but oracle/arithmetic gives `0x0020`;
  candidate MXFP8 test indexed the wrong output slot; 3-stream residual test
  logits did not initially cross a rounding boundary. These were test-vector
  construction errors, not native source changes.
- Negative findings pinned: dense/shared and routed activations do **not**
  share one rounding point; GGML canonical nibble 8 (+0) and scale-255 qNaN
  differ from native vllm-ocp dequant; naive W2 zero-skip changes signed-zero
  and nonfinite bits; fused and Python residual writes produce different BF16
  bits. Blackwell/Hopper kernel sources and accumulation order remain
  unresolved, so no claim of complete native bit parity without hardware or
  backend source is made.

## Explicit handoff

- **Coordinator E**: review source-gap list and use `native_oracle.py` /
  `vectors.json` as the native reference for W2 skip/gating evaluation. Any
  W2 skip design must preserve dense bits for `w2_signed_zero_clearing_skip`,
  `w2_negative_zero_input_clearing`, `w2_nonfinite_weight_zero_input`,
  `w2_signed_zero_weight_native_vs_ggml`, and `w2_nan_input_finite_weight`,
  and must state which activation profile (dense/shared vs routed) it uses.
- **ME10**: portable host vectors are `vectors.json` (JSON bit patterns) with
  oracle `native_oracle.py`; regenerate with `build_vectors.py`, verify with
  `run_vectors.py`. For target kernels, pin routed MXFP4 and shared/dense BF16
  separately; do not treat `mxfp8_candidate` or GEMM accumulation-order
  vectors as hardware-defined until backend source/hardware parity is supplied.
- **Next needed experiment (not run; no hardware)**: obtain/authorize source
  for FlashInfer CuTe-DSL W4A8, Hopper Humming/Mxfp4MoEMethod, and BF16 GEMM
  accumulation/TP all-reduce; replace candidate MXFP8 activation quant and
  oracle accumulation contract with backend-defined semantics, then compare on
  a compatible control and exact native weights. No self-approval; independent
  review remains required by coordinator policy.
