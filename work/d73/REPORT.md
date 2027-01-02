# D73 REPORT — exact W2 load omission for native MXFP4 and BF16 ReLU-squared Mistral

## 0. Scope, isolation, evidence level

- Role/scope: D73 only; own work dir `work/d73/`; no engine edits, no commits,
[Local workflow details omitted.]
- Inputs read: `cycle/public/{official-mlp.txt,official-moe.txt,official-model.txt,
  official-mxfp4_routed_experts.txt,vllm-activation.txt,vllm-ocp_mx_routed_dequant.txt,
  params.json}`, `cycle/public/flash/*-header.bin` (safetensors header JSON only:
  tensor names/dtypes/shapes; payloads absent/not read), `cycle/public/gguf/*`
  not opened, `cycle/upstream/{DeepInfer,atlas,project-maya}` read-only,
  and `../reference-wave8/kernels/hip/*` / `../reference-v8` aliases.  No actual
  model activations, no real prompt data, no weights.
- Evidence level: L0-L2 (math + CPU differential model + synthetic break-even).
  No L3/L4/L5 hardware claim; no tok/s/prefill speedup claimed.
- Artifact paths:
  - `work/d73/PLAN.md` — plan/assumptions/disproof/hardware protocol/fallback
  - `work/d73/w2_skip_model.cpp` — runnable CPU differential model + falsification + break-even
  - `work/d73/REPORT.md` — this report

## 1. Actual target path and reference accumulation trees inspected

### 1.1 Native dimensions (header metadata + params)

From `cycle/public/flash/consolidated-*-header.bin` header JSON (metadata only)
and `cycle/public/params.json`:
- `params.json`: `dim=5632`, `n_layers=92`, `hidden_dim=22528`,
  `moe.num_experts=512`, `num_experts_per_tok=10`, `expert_hidden_dim=7168`,
  `expert_latent_dim=1536`, `ffn_type="squared_relu"`,
  `squared_relu_tanh_clamp_scale=16.0`, `converted.PackMxfp4RoutedExperts=true`.
- Routed experts (36 trunk MoE layers + 1 MTP layer, 512 experts each):
  `w1.weight` U8 `[7168,768]`, `w1.weight_scale` U8 `[7168,48]`;
  `w2.weight` U8 `[1536,3584]`, `w2.weight_scale` U8 `[1536,224]`.
  W2 is MXFP4 E2M1 x E8M0, K=7168 (224 blocks of 32), N=1536.
- Shared expert (BF16): `shared_experts.w1.weight` `[7168,5632]`,
  `shared_experts.w2.weight` `[5632,7168]`; dense MLP (4 layers, BF16):
  `ffn.ffn.w1.weight` `[22528,5632]`, `ffn.ffn.w2.weight` `[5632,22528]`.
- Dense/shared W2 sizes: dense 253.76 MB (126.9M MACs/token), shared 80.74 MB
  (40.4M MACs/token); routed expert W2 5.85 MB including scales
  (11.0M MACs/token-expert).

### 1.2 Non-gated clamped ReLU^2 and rounding-point difference

- `official-mlp.txt:17-56,72-109`: `ClampedReLU2FeedForward` is non-gated
  w1 -> `torch.ops.vllm.mistral_large5_clamped_relu2` -> w2.  Triton kernel:
  BF16 -> FP32, `clamped = 16 * tanh(x/16)`, `relu = maximum(0, clamped,
  PropagateNan.ALL)`, `(relu*relu).to(out dtype)`.  Clamp/relu/square in FP32,
  one BF16 cast at store.
- `official-moe.txt:195-199,219-225,352-378` and `vllm-activation.txt:415-423`:
  MoE path `clamped_relu2` rounds `clamped` to `input.dtype` (BF16) before
  `relu(...).square()`.  Official comment: "with its BF16 rounding point".
- CPU host scan of every finite nonnegative BF16 input (test
  `bf16_activation_paths_zero_partition_same`): 32,640 inputs, **448 value
  differences** between the two rounding points, **0 zero/nonzero partition
  differences**.  Both paths output `+0` for finite nonpositive inputs
  (including `-0`, negative, subnormal) and propagate NaN (test
  `bf16_activation_zero_sign`).  Device libdevice `tanh` may differ in last
  bits from host libm; exact parity must use the actual activation kernel output.
  The skip predicate is the post-activation stored bit pattern, not the logits.

### 1.3 Reference accumulation trees (read-only HaloMesh v7b/v8 snapshots)

- BF16 GEMV `../reference-wave8/kernels/hip/dense.hip:100-221`,
  `rows_with_load`/`dense_rows<M=1, raw hm_bf16>`:
  - 1 warp per output row; 32 lanes; groups of 8 K values (`groups=k/8`).
  - raw M=1 non-zipped path: `for (step=lane; step<groups; step+=32)`,
    `group = step` (with row-shift when `k>=2048 && k%1024==0`:
    `shift=((row*8u)%groups)`, `gidx(step)`; modeled via `row_index`).
  - 8 weights and activations expanded BF16->FP32; four FMA chains
    `acc[j%4] = fmaf(wf[j], af[j], acc[j%4])` (`dense.hip:137-156`).
  - `dense_sum(acc) = (a0+a1)+(a2+a3)`; `sum_wave<32>` descending XOR tree
    masks 16,8,4,2,1 (`wave.hpp:50-60`); store `float` or BF16 with
    `HM_NONFINITE` reject on nonfinite (`common.hpp:47-59`).
- MXFP4 GEMV `../reference-wave8/kernels/hip/linear.hip`:
  - `factor` rejects scale byte 255 (`linear.hip:62-68`); `formats.hpp:74-77`
    maps scale 0 -> `0x00400000` (2^-127), scale 255 -> NaN, else `s<<23`.
  - `dot_mxfp4_loaded` (`linear.hip:95-108`): 4 FP32 partial chains indexed
    by pair index `%4`; 16 FP16 pairs per 32-element block via
    `__builtin_amdgcn_fdot2`; result `((p0+p1)+(p2+p3))*a.scale*s`.
  - `gemv` (`linear.hip:210-262`): staging chunks of 160 blocks (`gemv_capacity`);
    for blocks=224, Lanes=32, lane `l` visits blocks
    `l,l+32,...,l+128` then `160+l,192+l` in ascending order; `gate += dot`;
    `sum_wave<32>` once after all chunks.
  - `projection<Shared,Fast=false>` (`linear.hip:750-785`): strict order
    `ordered<32>` per 32-block chunk (sequential lane sums) preserving FP32
    group order at BF16 boundaries; `Fast=true` uses lanes `b=lane8; b+=8`
    and `sum_wave<8>`.
- MXFP4 activation quantization reference `quant_group`/`quant_strip`:
  BF16 input -> reject any value with exponent all ones (`peak` `linear.hip:70-77`
  rejects `high>=0x7f80`), max |x| clamped to `1e-4`, FP32 UE8M0 activation
  scale (`activation_scale` `formats.hpp:174-179`), E4M3 round-trip
  (`round_e4m3` `formats.hpp:184-189`), values stored as exact FP16 pairs.
  Thus a zero block means every post-quantization E4M3 value is ±0.
- MXFP4 W2 is MXFP4 weight x MXFP8 dynamic activation in official serving:
  `official-mxfp4_routed_experts.txt:3,342-348` (`mxfp4_mxfp8_moe_quant_config`);
  packed weight/scale shapes at `official-mxfp4_routed_experts.txt:302-320`.
- No Mistral Large 5 clamped-ReLU^2 / W2 implementation exists in the supplied
  HaloMesh snapshots (searched `kernels/`, `../reference-wave8`, `../reference-v8`
  for `relu2|clamped_relu|squared_relu`: none).  Only generic BF16 and MXFP4
  linear/GEMV/GEMM paths exist; the target tree must be pinned before an engine
  change.

## 2. Public primary research (read in this session)

No internal data was included in any query; public unauthenticated GETs only;
no downloaded code executed.

### 2.1 OCP Microscaling Formats (MX) Specification v1.0

- URL: `https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/`
  (PDF converted to text; Version 1.0, Sep 2023).
- Lines/pages read: PDF p.9-10 (`local://1.log:186-191`):
  "If X = NaN, then v_i = NaN for 1 <= i <= k regardless of P_i"; overflow
  beyond VmaxFloat32 is implementation-defined.  p.12-13 (`local://1.log:282-296`):
  FP4 E2M1 has no Inf/NaN encodings, zeros `S 00 0`, max normal ±6, min
  subnorm ±0.5, roundTiesToEven mandated.  p.14 (`local://1.log:320-328`,
  Table 7): E8M0 bias 127, exponent range -127..127, no Inf, only NaN
  `11111111`, no zeros.  p.14-15 (`local://1.log:330-343`): dot product
  `C = X_A X_B sum(P_i^A * P_i^B)`; "The internal precision of the dot product
  and order of operations is implementation-defined."  p.15
  (`local://1.log:353-357`): scale is largest power-of-two <= max|V_i| divided
  by largest power-of-two of element type; roundTiesToEven.
- Mechanism/hardware relevance: proves E2M1 data is exception-free; all MXFP4
  weight exceptions come from E8M0 scale byte 0xFF (NaN) or reference table
  handling of 0x00 (2^-127 subnormal FP32).  Proves the format alone does not
  fix an accumulation tree, so "without changing the reference accumulation
  tree" must refer to a pinned kernel implementation, not the OCP format.
- Limitations: spec leaves NaN-scale element encoding and dot order open;
  does not specify signed-zero accumulation or denormal handling.
- Concrete experiment: hardware/software probe of scale 0x00 vs 0xFF and dot
  order against HaloMesh `factor`/`scale`; verify 0xFF rejection before skip.

### 2.2 AMD RDNA3.5 ISA Reference Guide

- URL: `https://gpuopen.com/download/rdna35_instruction_set_architecture.pdf`
  ("RDNA3.5 Instruction Set Architecture Reference Guide", 23-July-2024).
- Lines/pages read: MODE register FP_DENORM p.22 (`local://2.log:875`):
  2 bits `{allow_output_denorms, allow_input_denorms}`; 0 flush in+out,
  1 allow in/flush out, 2 flush in/allow out, 3 allow in+out; affects VALU,
  LDS, VMEM atomics.  Section 7.2.4 p.63/72-73 (`local://2.log:2027-2038`):
  explicit MODE control; "DOT2_F16_F16 supports denorms, and
  DOT2_BF16_BF16 disables all denorms."  V_DOT2_F32_F16 p.377
  (`local://2.log:13945-13965`): `tmp=S2.f32; tmp += product_lo; tmp += product_hi`.
  V_WMMA_F32_16X16X16_BF16 p.381 (`local://2.log:14142-14160`):
  `D = A(bf16)*B(bf16)+C(f32)`; p.75 (`local://2.log:2401-2426`): WMMA
  internally uses DOT instructions and supports round-to-nearest-even only.
- Mechanism/hardware relevance (target gfx1151 is RDNA3.5): denormal behavior
  is a software-visible 4-mode choice, not a single default; BF16 dot2
  disables all denorms; HaloMesh BF16 GEMV instead expands BF16 to FP32 and
  uses `fmaf` (single-precision denorm mode controlled by MODE bits [5:4]),
  while MXFP4 dot uses `V_DOT2_F32_F16` on E4M3/E2M1 values that are normal in
  FP16 (E4M3 min subnorm 2^-9 is normal FP16; FP16 min normal 2^-14).  FP32
  scales/accumulators can still be subnormal (E8M0 0x00 = 2^-127).
- Limitations: guide gives ISA pseudocode, not the runtime/compiler default
  MODE, libdevice tanh bits, or measured scheduling/cost; WMMA internal tree
  for 16 products is not enumerated; no gfx1151 hardware was accessed here.
- Concrete experiment: on isolated dev hardware, probe default MODE and all
  explicit `S_DENORM_MODE` values for `fmaf` BF16-expanded GEMV and
  `V_DOT2_F32_F16`/WMMA BF16 with zeros, ±0, subnormals, max finite, NaN/Inf;
  compare bitwise to `w2_skip_model` modes 0..3.

## 3. Exact skip conditions (formal result of the model)

Reference tree T is fixed: mapping of K leaves to accumulator chains, FMA
order within chains, and final reduction tree are unchanged.  Acc init is +0,
rounding RN-even, finite weights/activations unless error path.  A leaf/group
may be **omitted** (skip load and FMA/dot) iff replacing its contribution by
no operation leaves every accumulator and final output bit-identical and the
error status identical.

### 3.1 BF16 W2 (dense K=22528 / shared K=7168)

Skip a load packet (`group` of 8 consecutive K elements = 16 B load) iff:
1. all 8 post-activation BF16 bits have zero magnitude:
   `(a_bits & 0x7fff) == 0` (both ±0; valid ReLU^2 produces +0; NaN/negative
   nonzero fail the test).  No pre-activation sign test, no epsilon, no
   subnormal threshold, no dot-sum test.
2. every W2 BF16 weight in the matrix is finite (`(bits & 0x7f80)!=0x7f80`),
   verified once at load/call (or reference rejection preserved): a NaN/Inf
   weight in a skipped zero group gives `0*NaN/0*Inf = NaN` in the reference;
   checking weights at runtime defeats load saving, so prevalidate once.
   `w=±0`, subnormal, negative finite weights are allowed.
3. the reference tree is untouched: same 8-group slot, lane/chain mapping,
   row-shift, `dense_sum`, `sum_wave`; no compaction/reassociation; acc init
   +0 and RN-even.
4. signed zero: with +0 init and RN, adding any ±0 product leaves nonzero and
   +0 acc unchanged; output zero sign matches.  If acc were initialized -0,
   all-zero skip can leave `0x80000000` while reference FMA produces
   `0x00000000` (control test `bf16_signed_zero_init_minus0_control_fails`).
   Do not assume this under non-RN or -0 init.
5. denormal handling: modes 0 (flush in/out), 1 (allow in/flush out), 3
   (allow both) passed bitwise fuzz with no-op skip.  Mode 2 (flush input,
   allow output) can differ if a skipped zero FMA would have flushed a
   subnormal acc: single-chain witness `after_first=0x00400000`,
   `full=0x00000000`, `noop=0x00400000`, `addzero=0x00000000`.  Actual
   `dense_rows`/`sum_wave` final adds under DAZ masked this in all 300 fuzz
   cases (0 mismatch), but that is tree/path dependent.  Portable exact policy:
   execute one `add(+0)` flush token per acc chain on skip (or disable skip in
   mode2 / prove no subnormal acc).  Never widen skip to subnormal activations
   unless actual reference mode is DAZ: BF16 subnormal `0x0001` × max finite
   `0x7f7f` gives `0x3cff0000` in modes 3 and 1, `0x00000000` in mode 0.
6. negative products are all retained; only exact-zero activation leaves are
   omitted.  A naive `a <= 0` predicate drops negative nonzero products
   (witness ref -32 vs naive 0); `!(a > 0)` drops NaN (ref NaN vs naive 0).
   Static zero W2 blocks also need the activation NaN/Inf guard (witness
   static-zero weights + NaN activation: ref NaN vs naive static skip 0).

### 3.2 MXFP4 W2 (routed experts K=7168, 224 blocks of 32)

Activation is quantized exactly as the pinned reference (`quant_group`:
reject nonfinite BF16; peak=max(|x|,1e-4); UE8M0 activation scale; E4M3
round-trip) before W2.  Skip block b (`16 B data + 1 B scale/block`) iff:
1. all 32 post-quantization E4M3 values have zero magnitude:
   `(fbits(q_j) & 0x7fffffff)==0` (E4M3 ±0 codes).  This is larger than
   pre-quantization zero because tiny positive values can round to E4M3 zero;
   it must never include NaN codes (`0x7f`/`0xff`) or nonzero codes.
2. activation quantization was valid/finite for every block; any nonfinite
   BF16 input makes reference reject (`HM_NONFINITE`); naive NaN-as-nonpositive
   skip suppresses the rejection (witness model).
3. all W2 E8M0 scale bytes are legal under the pinned reference: HaloMesh
   rejects `0xFF` (`factor`, `linear.hip:62-68`) even when the activation block
   is zero; exact policy prevalidates and rejects before skip (witness:
   ref_ok=0, exact_ok=0, naive_unchecked_ok=1 finite 0).  E2M1 data has no
   NaN/Inf; E2M1 negative zeros (code 8) and negative weights are finite and
   allowed (signed-zero witness ref=exact=+0).
4. reference tree unchanged: strict `ordered<32>` vs `Gemv32`/`Fast8` XOR
   trees; skip sets that block's dot contribution to +0 but preserves tree
   slots.  Whole-block compaction happened to be bit-exact in `Strict32`
   (0/300 mismatches, sequential order of nonzero terms unchanged under RN),
   but failed in `Gemv32` (3/24 witnesses, e.g. `0xc5d91fa6` vs `0xc5d91fa5`)
   and `Fast8` (3/12, `0xc5e6a991` vs `0xc5e6a990`).  Partial-element
   compaction/re-chunking changes scale/block grouping and tree order; do not.
5. denormal modes: E4M3/E2M1 values stored as FP16 pairs are normal FP16;
   FP32 block products/accumulators and scale 0x00 (2^-127 subnormal FP32)
   can be subnormal.  Modes 0..3 fuzz passed bitwise with skip; add-zero token
   for gate-style trees preserves zero-FMA flush semantics in mode 2 (same
   single-chain witness applies in principle).  Device `V_DOT2_F32_F16`
   denormal behavior must still be probed; ISA notes FP16 denorm support only
   for `DOT2_F16_F16`, BF16 dot2 disables denorms, and WMMA internal order is
   unspecified in the guide.
6. exception/table ambiguity: OCP/HaloMesh scale 0x00 = 2^-127; the supplied
   project-maya Python reference `scale << 23` maps 0x00 -> +0 and 0xFF -> +Inf
   (0*Inf=NaN); project-maya CPU `e8m0_half_f32(255)` maps 0xFF -> 2^127
   finite; project-maya Blackwell kernel sanitizes 0xFF -> 0x00.  Model:
   0x00 with nonzero activation gives `0x02000000` (OCP) vs `0x00000000`
   (Python scale table); zero activation skip is safe in both finite tables.
   Pin one reference table; legal checkpoints with no 0xFF/0x00 exception
   bytes avoid the ambiguity, but exactness cannot ignore it for arbitrary bytes.

### 3.3 Prefill / tile-level sparsity

- A weight tile is shared across M token rows (and across all tokens routed to
  an expert in grouped prefill).  Load omission requires **every** row in the
  tile to be zero for all K indices in that tile (`AND` of per-row masks).
  Skipping on row 0/any row corrupts other rows: BF16 prefill model exact
  intersection matches; naive row0 mask differs.  MXFP4 shared-block model
  same (exact rows match, naive row0 differs).
- i.i.d. ReLU^2 p=0.5: BF16 tile16 M=1 q=1.53e-5, M=16 q=8.6e-78,
  M=128 ≈0; MXFP4 block32 M=1 q=2.33e-10, M=16 q=7.5e-155.  For grouped MoE
  prefill, expert W2 is shared by many tokens, so intersection collapses
  further; only structured/dead blocks across the batch can be skipped.
- WMMA 16x16x16 internal reduction is not bit-exactly modeled; RDNA guide
  says WMMA BF16 uses RN-only, internally DOT instructions, and BF16 dot2
  disables denorms.  Any tile skip must be hardware differential-tested.

### 3.4 Skip metadata and instruction cost

- Per-token mask construction can be fused into activation/quantization:
  dense BF16 K/8 = 2816 bits = 352 B; shared BF16 896 bits = 112 B; expert
  MXFP4 K/32 = 224 bits = 28 B.  Mask setup O(K/group) is ~0.002% of W2 MACs
  for all three target shapes; metadata bytes are negligible vs 5.85-253.8 MB
  W2 matrices.  Prior art `project-maya/src/nemochonk/nc_cpu_iq_moe.cpp:173,
  310-320,361` stores `nz` per 256-element Q8K block and ORs `nz` across
  tokens at lines 1030 etc.  Metadata must be built from the exact post-
  activation/post-quantization bits (not logits) and must include weight
  exception validation separately.
- Per-row check cost is paid for every output row/group even when no skip
  happens.  Synthetic issue-op counts: BF16 group8 has 1 load + 8 FMA = 9 ops;
  a bit-test+branch is ~1-2 ops => break-even q_group ≈ 11.1%-22.2%.
  MXFP4 block32 has 1 load +1 scale +16 dot2 +~4 adds/muls ≈22 ops; precomputed
  mask test ~1-2 ops => break-even q_block ≈ 4.5%-9.1%.  Without precomputed
  mask, OR-ing 32 E4M3 bytes per row/block adds ~4-5 ops, raising break-even
  to ~23%+.  Actual GPU issue/bandwidth overlap and branch divergence are not
  measured here; the synthetic table is an order-of-magnitude gate, not a
  hardware timing claim.
- Static zero weight packets could be precomputed at load with a static mask;
  break-even fraction of zero packets s > q_break (11.1% BF16 / 4.5% MXFP4
  optimistic issue model) if one check remains; if zero packets are encoded as
  a per-row/static sparse packet list, the tree slots must still be preserved
  and activation NaN/Inf must not be suppressed.  Actual static zero fraction
  is unknown (no weight access).

## 4. CPU differential model and adversarial falsification results

Build/run command (taskset core 13, one process, no network):

```sh
mkdir -p work/d73/.build
taskset -c 13 g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra \
  -o work/d73/.build/w2_skip_model work/d73/w2_skip_model.cpp -lm
taskset -c 13 work/d73/.build/w2_skip_model
```

Observed result (after last source edit): exit code **0**, **65 PASS / 0 FAIL**,
runtime ~2.3 s.  Key test outcomes:

- `bf16_activation_paths_zero_partition_same`: 32,640 positive finite BF16
  inputs, 448 value diffs, 0 zero/nonzero diffs (host libm; device probe still
  required).
- `bf16_activation_zero_sign`: `-0`, negative, subnormal finite -> `+0` in
  both official activation paths; NaN propagates.
- BF16 fuzz: 1,200 cases (300 per denormal mode; 3,878 skipped groups total),
  exact skip bitwise/status equality 0 mismatches for no-op in modes 0..3 and
  add-zero token in modes 0..3.  Target K=7168 shifted row test rows 0,1,3
  finite and exact bitwise (`0xc6c5579c`).
- BF16 adversarial controls (all passed as designed):
  - bad weight NaN/Inf in zero group: ref nonfinite (`0x7fc00000`/`0xffc00000`),
    exact prevalidate rejects, naive unchecked skip returns `0x00000000`.
  - static-zero weight + NaN activation: ref/exact nonfinite, naive static
    skip returns `0x00000000`.
  - NaN activation: ref `0x7fc00000`, exact same, naive `!(x>0)` skip 0.
  - negative activation: ref/exact -32, naive `<=0` skip 0.
  - subnormal activation × max weight: mode3/mode1 `0x3cff0000`, mode0 0
    (FTZ predicate dependence).
  - signed-zero init: actual +0 init ref=skip=0; hypothetical -0 init
    ref=0x00000000 vs skip=0x80000000.
  - naive element compaction witness `K=128 ref=0xca0fd47d,
    compact_elem=0xca0fd47e, compact_group=0xca0fd47c`
    (`bf16_naive_element_compaction_fails`, 1/11 cases; group 1/11 cases).
  - mode2 single-chain hazard: `after_first=0x00400000`,
    `full=0x00000000`, `noop=0x00400000`, `addzero=0x00000000`.
  - prefill tile intersection exact matches, naive any-row/row0 differs.
- MXFP4 fuzz: 200 cases per tree per mode = 2,400 tree-mode runs; 695 skipped
  blocks per tree; 0 mismatches for add-zero exact skip in modes 0..3; no-op
  also 0 mismatches in all observed trees/modes (tree reduction under DAZ masks
  test cases; add-zero is the robust policy for mode2).
- MXFP4 adversarial controls:
  - scale 0xFF, zero activation: HaloMesh ref_ok=0, exact_ok=0, naive
    unchecked skip ok=1 y=0; Python/Inf table ref=`0xffc00000` (NaN), naive
    skip 0.
  - scale 0x00 nonzero activation table ambiguity: OCP/HaloMesh
    `0x02000000`, Python table `0x00000000`; zero activation skip matches both
    (`0x00000000`).
  - E2M1 -0 code 0x8 with zero activation: ref=exact=0x00000000.
  - NaN activation quant rejected (quant_valid=0, ref_ok=0), naive skip ok=1.
  - naive block compaction: `Gemv32` 3/24 mismatch witness
    `ref=0xc5d91fa6 compact=0xc5d91fa5`; `Fast8` 3/12 witness
    `ref=0xc5e6a991 compact=0xc5e6a990`; `Strict32` 0/300 (expected sequential
    order caveat).
- Model implementation notes/limitations: CPU binary32 `fmaf`, explicit
  `-ffp-contract=off`; E2M1/E8M0/E4M3 quant helpers reproduce
  `reference-wave8` bit arithmetic; `fdot2` modeled as ISA pseudocode
  two sequential FP32 product-adds (products of FP16/BF16 are exact in FP32);
  WMMA internal 16x16x16 tree is not bit-exact modeled; host `tanhf` is not a
  guarantee for device `tanhf`.  ASan/UBSan linker runtimes are not installed
  in this environment (`libasan.so.8.0.0`, `libubsan.so.1.0.0` missing), so
  sanitizer runs were attempted and unavailable; standard build with
  `-Wall -Wextra` is clean and test exit is 0.

## 5. Synthetic break-even (no hardware speed claims)

Normalized synthetic model (per group/block, issue-op units; actual GPU cost
must be measured):
- BF16 group8 baseline 9 ops (1 load +8 FMA); MXFP4 block32 baseline 22 ops
  (1 load +1 scale +16 dot2 + ~4 add/mul).  Check cost 1-2 ops.
- Break-even skipped group/block fraction q_break:
  `check/(load+fma/dot)` = **0.111-0.222** for BF16 group8,
  **0.045-0.091** for MXFP4 block32.
- Native row-major, i.i.d. ReLU^2 p=0.5:
  - BF16 group8 q_group=2^-8=**3.91e-3** (below break-even); 32B sector
    (16 BF16) q=2^-16=**1.53e-5** bytes saved upper bound; ≤0.0015% traffic
    saved even with zero check cost.  At most ~0.4% lane loads skipped before
    sector coalescing.
  - MXFP4 block32 q=2^-32=**2.33e-10**; 32B sector pair (64 elements)
    q=2^-64=**5.42e-20** bytes saved upper bound; effectively zero.
  - project-maya 256-elem group skip q=2^-256=**8.64e-78**; only triggers for
    all-zero input/dead block, not ordinary ReLU^2 sparsity.  Project-maya
    scalar path checks per 32-block (`nc_cpu_moe.cpp:189`), SIMD path checks
    per 8-block 256 group (`nc_cpu_moe.cpp:342,407`); multi-token ORs scales
    across tokens (`rows_n_avx2`), further lowering probability.  No explicit
    all-zero-group fixture in `tests/nemochonk/test_cpu_moe.cpp`; random
    dense latent at T=4 cannot hit 2^-256, so that skip branch is effectively
    unexercised by its random parity test.
- Prefill shared K-tile: M rows all zero in a tile:
  BF16 tile16 M=1/16/128 = 1.53e-5 / 8.64e-78 / ≈0;
  MXFP4 block32 M=1/16 = 2.33e-10 / 7.46e-155.  For M≥16 intersection skip
  is effectively dead for independent sparsity.
- Structured/dead groups vs independent dead features:
  - If fraction d of whole load groups is statically always zero and the rest
    have p=0.5 live zeros: q_group = d + (1-d)2^-g.  d=0.10 gives 0.1035
    (just below BF16 break-even 0.111); d=0.30 gives 0.3027.  Requires actual
    block-grouped deadness measurement.
  - Independent dead features fraction f=0.1 or 0.5 gives q_group(g=8)
    ≈0.003906 or 0.0078 (dead features do not align into whole packets).
- Conditional K-major (would change native layout/tree, not current reference):
  - BF16 K-major row skip fraction=p=0.5 (50% weight bytes potentially saved),
    break-even p > 0.111-0.222; but per-output 128 accumulator chains would be
    needed to preserve current 32-lane x4-chain + XOR tree, or the tree must
    be redefined/re-verified.
  - MXFP4 nibble pairs are packed 2 K elements per byte; transposed pair
    layout can skip only when both nibbles' activations are zero: q_pair=p^2=
    0.25 at p=0.5; data byte saving 16/17*q_pair=0.235; break-even q_pair >
    0.0483 => p_act > 0.220 (for 1-op check).  Scales still load per 32-block
    unless whole block dead; no singleton-K byte omission without unpacking/
    re-layout; same tree conflict.
- Static zero weight packet fraction s (unknown; no weight access): break-even
  s > q_break (0.111 BF16 / 0.045 MXFP4 optimistic issue model); independent
  of activation sparsity, but static skip still must handle NaN/Inf
  activation and preserve error status; actual s must be scanned at load
  (not done here).

## 6. Prior-art inspection (read-only)

- `cycle/upstream/project-maya` REVISION `ccad28156d673d34e767ceaacef4e43f4d0fe7c8`:
  - `src/nemochonk/nc_cpu_moe.cpp:1-10,63-77,155,178-220,313-445,
    1354-1442`: INT8 MXFP4 CPU lane, clamped ReLU^2, checks all-zero groups
    in down (`check_nz`); scalar checks per 32-block `dx==0`; AVX2 checks
    `xd` over 8 blocks (256 elems) OR'd across tokens; scale 0xFF maps to
    2^127 via `e8m0_half_f32` (not OCP NaN); activation quantization uses
    `am > 1e-30` threshold (so near-zero groups treated as zero).
  - `src/nemochonk/gpu/nc_sm120a.cu:15-21,61-63,145-190,208-250,340-400`:
    Blackwell W4A8 fused clamped-ReLU^2 up + MXFP8 requant; W2 MMA has no
    activation-zero load skip; `clean_ue8m0_byte(0xFF)->0x00` sanitizes both
    weight and activation UE8M0 exceptions.
  - `src/nemochonk/nc_ref.cpp:39-55`: FP32 CPU reference `clamped_relu2f_`,
    8-chain dot; `tests/nemochonk/ref_nemochonk.py:43-62,98-105,682-688,
    822-850`: float64 reference, dequant `scale<<23` (0->+0, 255->Inf),
    clamped ReLU^2, W2 matmul in float64.
  - `src/nemochonk/nc_cpu_iq_moe.cpp:173,310-320,357-361,950-1035`: Q8K
    `IqQ8K.nz` precomputed metadata per 256-element block; multi-token OR of
    `nz`; direct prior art for skip metadata and tile intersection.
- `cycle/upstream/atlas` REVISION `2d67d6f829d963a5cfe90fe5be197fabc1358ba4`:
  - `kernels/strix-hip/nemotron-3.5-super-vl-120b-a12b/nvfp4/
    moe_expert_relu2_down_shared.cu:1-35,120-190`: fused relu^2+down GEMV
    for NVFP4 experts preserving per-row k32 order, no zero skip;
    `crates/spark-model/src/layers/nemotron_moe/union_verify_gpu_tests.rs:12-28,
    675,918-1040`: bitwise parity expectations across grid splits and
    relu2_down variants.  Atlas has no Mistral/native MXFP4 W2 skip.
- `cycle/upstream/DeepInfer` REVISION `cdd32f0ce5827ccdb817745d961d27c5353ec61e`:
  - `deepinfer/model_executor/models/v4_modules/mlp.py:40-70,180-230,447-558`:
    FP4 expert grouped GEMM through DeepGEMM, SwiGLU only; no ReLU^2 W2
    load omission.  Not applicable directly to ML5 ReLU^2.
- HaloMesh own worktree `worktree/kernels/hip/{formats,packed,variants}.hpp`
  matches reference-wave8 helper/header subset; no Mistral-specific kernel or
  test exists yet.

## 7. Negative findings, limitations, and next protocol

Negative findings (preserve):
1. Native row-major W2 load omission at ReLU^2 element sparsity is not a
   credible bandwidth optimization: BF16 8-element packet hit probability is
   2^-8 and sector skip probability 2^-16; MXFP4 32-block probability 2^-32
   and sector 2^-64; check overhead (11-22% BF16 / 4.5-9% MXFP4 optimistic)
   exceeds savings by orders of magnitude.  project-maya 256-group skip is
   effectively unreachable for ordinary activations.
2. Naive compaction/removal of zero rows/columns changes tree ordering and
   breaks bitwise parity in BF16 and MXFP4 fast/fused trees; strict sequential
   MXFP4 block removal happened to match in mode3 but is not a general
   license.
3. Unchecked skip suppresses NaN/Inf weight, E8M0 0xFF, NaN activation, and
   static-zero weight + NaN activation error behavior.  Prevalidation/status
   preservation is mandatory, not optional.
4. Predicates based on sign/epsilon/NaN comparison fail (`<=0`, `!(x>0)`,
   approximate threshold).  Only exact post-activation magnitude-zero bits
   (plus reference FTZ mode if explicitly probed) are valid.
5. Signed-zero and FTZ subtlety: +0 init/RN makes ±0 products safe; -0 init
   or mode2 DAZ/allow-output with subnormal acc needs add-zero flush token or
   skip disabled; mode-dependent subnormal activation widening is unsafe.
6. E8M0 exception byte semantics are inconsistent across inspected
   implementations (OCP/HaloMesh 2^-127 finite vs Python 0; 0xFF NaN vs
   Python Inf vs project-maya finite 2^127 vs sanitized 0x00); only legal
   checkpoints without exceptions avoid divergence, and exact skip must pin a
   reference table and reject 0xFF per contract.
7. Native MXFP4 packing limits singleton-K omission: nibble pair sharing and
   per-32 scale block mean even a K-major layout saves at most paired zero
   bytes (~23.5% at p=0.5) unless unpacked/re-encoded, which would alter
   native storage/format and is outside scope.

Limitations:
- No weight payloads accessed; static zero counts and actual E8M0 exception
  prevalence are unknown.  No real activations accessed; all p=0.5 / structured
  d values are synthetic models; actual group-zero histogram unknown.
- No gfx1151 hardware/ROCm probe; denormal defaults, `V_DOT2_F32_F16` denorm
  behavior, WMMA internal tree, and compiler scheduling/cost are unverified.
- CPU model abstracts `fdot2`/host `tanhf` and does not bit-exact model WMMA
  16x16x16; `dense_rows` row-shift modeled explicitly for K>=2048,K%1024=0.
[Local workflow details omitted.]
  review including an independent reviewer as required by program rules) has **not**
  been run.  This report is not self-approval.  Sanitizer link runtimes absent;
  standard `-Wall -Wextra` build and model exit 0 only.
- No target/hardware performance claim; synthetic break-even is L1/L2 math.

Future isolated hardware protocol (dev/build machine only, after approval):
1. Probe default and explicit `S_DENORM_MODE` modes 0..3 for gfx1151 BF16
   expanded `fmaf` GEMV, `V_DOT2_F32_F16`, and `V_WMMA_F32_16X16X16_BF16`
   using synthetic ±0/subnormal/max/NaN/Inf fixtures; confirm model mode
   table and whether add-zero token is required.
2. Run a kernel differential harness on synthetic W2/activation fixtures
   (zero groups, scale 0x00/0xFF, NaN activation, signed-zero weights,
   negative weights, target K=7168/22528) comparing reference vs skip bitwise
   and error statuses; include `Strict32` and fast trees.
3. On representative real model activations (with weight access separately
   authorized for the eval machine, not here), record per-layer/per-group
   all-zero histograms for 8/16/32/64/256 elements, M=1 and batched expert
   sharing, and static zero weight packet rates; compute q_effective and compare
   to measured check/memory break-even.
4. A/B benchmark decode tok/s (solo/concurrent/slowest/p99), TTFT cold/warm/
   queued, cold prefill tok/s, exact greedy/sampled parity; monitor registers,
   LDS, branch divergence, DRAM traffic, and metadata size.  Keep only if all
   four performance dimensions and parity pass on independent review.
5. Retention/fallback: default to existing full W2 path; enable skip only
   behind explicit gate if parity passes and measured q_effective exceeds
   measured break-even; delete skip code if either gate fails.

## 8. Artifacts, checksums, and rerun command

- `work/d73/PLAN.md`:
  `4b0e99d49981459a7be33778de9ddac3d66604c30ed7fd06bdd3156ff92544b9`
- `work/d73/w2_skip_model.cpp`:
  `d53bfeed09636bb306295e560409c317445a6b6c30e530bf4391e2daa2dfec8d`
- `work/d73/REPORT.md`: this file (checksum omitted to avoid self-reference).
- Reproduce (build artifacts are disposable/cleared after verification):
  see §4 command; default run executes `--falsify-only` tests and
  `--breakeven-only` table; exit 0 = all assertions passed.

## 9. Primary URLs and local revisions (verification ledger)

- OCP Microscaling Formats (MX) Specification v1.0, Sep 2023:
  https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/
  (read p.9-15; lines recorded above; accessed this session).
- AMD "RDNA3.5" Instruction Set Architecture Reference Guide, 23-July-2024:
  https://gpuopen.com/download/rdna35_instruction_set_architecture.pdf
  (read MODE/FP_DENORM p.22, §7.2.4 p.63/72-73, V_DOT2 p.377, WMMA p.75/381;
  accessed this session).
- Local supplied inputs: `cycle/public/*` as cited by line above; upstream
  snapshots revisions DeepInfer `cdd32f0ce5827ccdb817745d961d27c5353ec61e`,
  atlas `2d67d6f829d963a5cfe90fe5be197fabc1358ba4`, project-maya
  `ccad28156d673d34e767ceaacef4e43f4d0fe7c8`;
  read-only reference aliases `../reference-wave8/kernels/hip/*`.
