# E11 REPORT - the next real operator: shared contribution and residual combination

Assignment: work/e11 only, CPU core 2, one job, 800 MiB bound. Read-only inputs:
cycle/e10, cycle/e09 loader sources, cycle/public official excerpts plus the
published header captures under public/flash, review/reference-v8/kernels.
[Local workflow details omitted.]

## 1. Outcome

The operator after E10's routed expert sum now exists end to end on a
miniature published checkpoint driven by the unmodified E09 loader: wide
residual read + RMSNorm, shared expert w1, clamped squared ReLU, shared expert
w2, cross-rank reduction, routed latent norm, up-projection, cross-rank
gather, routed+shared combination, and the gated write back into three
residual streams. An independently written Python oracle reproduces every
byte, on the declared contract and on four alternate branches.

E10's routed path is untouched: its three published checksums reproduce
exactly from this harness.

The result is a wiring, semantics and cost-accounting result. Nothing ran on a
GPU, nothing was timed as a kernel, and no tok/s claim is made or supported.

## 2. Artifacts and command

| file | role |
|---|---|
| PLAN.md | plan written before implementation |
| e11_core.hpp | E10 routed path, unchanged in behaviour, plus the E11 switches |
| e11_epi.hpp | the epilogue operator and its rank-local descriptor handling |
| e11_layer.cpp | fixture, loader pipeline, operator, ledger, controls, rejects |
| oracle.py | independent implementation, own safetensors parser, no loader |
| header_probe.py | what a published header can and cannot say |
| run.sh | build, run, compare, and both reject proofs |
| native_*.bin/txt, oracle_*.bin/txt | compared outputs |
| reject/ | the two reject runs and their logs |

Exact command: ./run.sh (builds with -O2 -ffp-contract=off -fno-fast-math,
taskset -c 2, ulimit -f 16384, ulimit -v 819200). The last full run exited 0
with 'E11 RUN: ALL CHECKS PASSED'.

Measured on this run: native 0.01 s wall and 5,560 kB peak RSS excluding the
build; oracle 0.29 s and 14,812 kB; scratch 1.6 MiB; one job.

## 2b. Inputs actually read

- cycle/e10: PLAN.md, REPORT.md, e10_moe.cpp, oracle.py (all four).
- cycle/e09/kernels/runtime: src/hm_ml5/hm_ml5_loader.{h,cpp} and
  tests/probe_ml5_headers.cpp. The loader source is compiled into this
  harness; it is not copied or modified.
- cycle/public: official-mlp.txt, official-moe.txt, official-wide_residual.txt,
  official-mxfp4_routed_experts.txt, official-model.txt, vllm-moe.txt,
  vllm-activation.txt, vllm-ocp_mx_routed_dequant.txt, sglang-mistral_large_5.txt
  (header only), params.json, and the 13 header captures under public/flash.
  No payload byte was read from any public file; public/gguf was not opened.
- review/reference-v8/kernels: hip/hc.hpp, tests/bench_hc.hpp, hip/router.hpp,
  transport/src/reduce3.hpp, plus greps of hip/formats.hpp and
  include/halomesh_kernels.h.

Directory listings were used only to locate the named inputs. No sibling
agent's files, logs, archives, traces or other worktrees were opened, and no
file outside work/e11 was written. Nothing here is an approval: this is
preliminary work and the mandatory paired independent review is still
outstanding.
## 3. Active code paths, from primary source

| stage | active path on the target | source |
|---|---|---|
| shared expert activation | triton _clamped_relu2_kernel: load bf16, convert to fp32, clamp*tanh(x*inv_clamp), maximum(0, ., PropagateNan.ALL), relu*relu, one rounding at the store | official-mlp.txt |
| shared expert linears | ColumnParallelLinear w1, RowParallelLinear w2 with reduce_results | official-mlp.txt |
| routed activation | apply_moe_activation and ML5's clamped_relu2: the clamp is rounded to the input dtype before relu and square | vllm-activation.txt, official-moe.txt |
| routed experts (mxfp4) | ClampedReLU2RoutedExperts._get_quant_method -> CuTe-DSL on Blackwell, Humming on SM90; both CUDA-only | official-moe.txt, official-mxfp4_routed_experts.txt |
| wide residual | wide_reads picks the fused triton kernel only when current_platform.is_cuda(); on HIP the torch fallback WideResidualConnection.write + read_normed runs | official-wide_residual.txt |
| residual streams dtype | bf16: params.json has no residual_in_fp32, and the model reads it with getattr(config, 'residual_in_fp32', False) | official-model.txt:700, params.json |
| gates | published as BF16 by the checkpoint, held as fp32 parameters upstream | E09 expected table, official-wide_residual.txt |
| epilogue split | E09 splits up_proj over rows and down_proj over columns; upstream declares both ReplicatedLinear | E09 loader, official-moe.txt |

Two consequences follow directly. First, on gfx1151 the fused wide-residual
kernel is not the active path, so the only arithmetic that any supplied source
pins for this operator is the CUDA path that will not run here. Second, the
supplied excerpts describe CUDA-only fused routed-expert kernels, so the
AMD/HIP routed kernel is pinned by nothing in this input set.

## 4. The three resolutions

**Route weight placement: UNPROVEN, so the harness rejects by default.**
Every supplied excerpt pins the router output - top-k ids, sigmoid of the raw
logit, normalised over the top-k, times routed_scale, with
routed_scale_mode=RoutedScaleMode.ROUTER - and none of them contains a
finalize. maybe_make_prepare_finalize proves a finalize stage exists; it does
not say where the weight multiplies. E10's assumption A9 ('standard fused-MoE
finalize') has no supplied source behind it. The choice changes the result
(control N1), so it cannot be defaulted. Declared here as after-w2, matching
E10, and the alternate is executed and differs.

**Activation rounding: RESOLVED, and it is per sub-path, not global.**
The official source contains both rounding points and uses them in different
places in the same layer. The shared expert goes through the triton kernel and
rounds once at the store. The routed experts go through the torch path and
round the clamp to bf16 before relu and square. E10 treated this as one open
question (D5) and picked the torch point for the routed path; that is right
for the unquantised triton fallback and unproven for the mxfp4 fused kernel.
Both are executable here and they differ (control N2).

**E8M0 255: CONFLICT, so the default is an explicit reject.** The official
dequant builds scale << 23, which is +inf, and says so in a comment; v8
kernels/hip/formats.hpp:75 returns NaN. Reachability cannot be settled from
headers: the 13 published header captures carry 0 payload bytes, and they
declare 37,888 E8M0 scale tensors totalling 13,035,896,832 bytes (12.1 GiB)
whose values would all have to be read from the real checkpoint. So the native
path refuses a consumed 255 unless a policy is named, and both permitted
policies were run. The interesting part is where they differ: they differ in
the dequantised weight bytes (N3a) but are bit-identical in the fp32 sum and
in the stored bf16 output (N3b, N3c), because both readings end in a
canonical NaN. One 255 byte in one routed expert destroys the whole token
either way, and only the reject surfaces it.

## 5. Differential and discriminating results

Native and oracle agree byte for byte on all eight compared artifacts:

    d365ab312b7de260f1938eb7319cf3e335234133994353272aedde10f7e64e82  epi.bin
    956d53e04628051400482eaaae4a8fbf9a1d92f7482c15ad3323f8bbca783681  e10_out.bin
    2e87cd531276c7c847eca8de43f5b8ea8ae9ee18a5e43814f2c8528e1870f21a  alt_fused.bin
    d35a259ce6c54a037e7b2deacdaa196ac7cb3d0f28acbe3c60c7340f73ea4a71  alt_arbf16.bin
    32bb2799cd3203acdae7983eac8d812a3d4bb06a4a73cf66bef3a661a4bed6b6  alt_normbf16.bin
    448724e67b748d2283fb7a50a4ca306fa68d151c5242523f4c91bc50ba98eb6b  alt_routebefore.bin

and the E10 gate matches E10's published values:

    0ea57433a4bb03bab9da11d640551b6d3a0cfcd8258c2162d3d3a40ef3562467  dequant
    a7f33b17040437cd313cbd1ddc29a5975b9cb10428539fec5a4157d48490ae30  route
    956d53e04628051400482eaaae4a8fbf9a1d92f7482c15ad3323f8bbca783681  out

The oracle re-derived the same rank slices from the published rule without
reading the native answer: w1 rows [0,22) [22,43) [43,64), w2 columns the
same, up_proj rows the same.

Each alternate branch was executed on the same fixture. Both implementations
agree that all four emitted alternates differ from the declared contract.

| control | result | meaning |
|---|---|---|
| N1 route weight placement flipped | DIFFERS | placement is load bearing |
| N2 routed activation rounding flipped | DIFFERS | the two official rounding points disagree |
| N3a E8M0 255 official vs v8, dequant | DIFFERS | the conflict is real on real bytes |
| N3b/N3c E8M0 255, fp32 sum and bf16 out | same | both readings end in a canonical NaN |
| N3d E8M0 255 default policy | REJECT | names tensor, row, block and offset |
| N4 official MXFP8 activation quantiser | DIFFERS, token 5 | v8's 1e-4 peak floor and divide-by-448 are not the official quantiser |
| N5 shared w2 reduce in bf16 element-wise | DIFFERS | the all-reduce dtype is load bearing |
| N6/N7 reduce order, descending and tree | same on this fixture | not discriminating here, see N6b |
| N6b reduce order, minimal counterexample | DIFFERS | 1, 2^-24, -1: left fold 0x00000000, tree and descending 0x33800000 |
| N8 norm rounds x*r before the weight | DIFFERS | the RMSNorm op order is load bearing |
| N9 rsqrt in fp32 | same | absorbed by the bf16 store here |
| N10 read with fma | same | proved: bf16 x bf16 products are exact in fp32, so fma equals multiply then add |
| N11 read factor kept fp32 | DIFFERS | both official paths round the read factor to bf16 |
| N12 fused kernel combine + write | DIFFERS | the CUDA arithmetic is not the HIP arithmetic |
| N13 fused kernel write only | DIFFERS | same, isolated |
| N14 up_proj replicated compute | same | proved: a row split plus a gather is bit-identical to replicated compute |
| N15 shared contribution omitted | DIFFERS | the shared term is load bearing |
| N16 gates disabled | DIFFERS | the write and retention gates are load bearing |
| N17 shared w1 rows reversed | DIFFERS | the row split is wired correctly |
| N18 max_forget 0 | DIFFERS | the retention gate is live |
| N19 combine operand order | same | fp32 addition commutes |
| N20 shared activation divides by clamp | same | proved: 1/16 is exact |
| N21 gate sigmoid in fp32 | same | absorbed by the bf16 gate rounding here |
| N22 routed input kept fp32 | DIFFERS | the fused MoE output dtype matters |
| N23 gates taken from attention_connection | DIFFERS | the op kind alone does not identify the tensor |

## 6. Upstream golden semantics versus the local approximation

| stage | upstream | local approximation used here | status |
|---|---|---|---|
| shared activation | triton kernel, one rounding | same | golden |
| routed activation | torch rounding, unquantised path only | same | golden for that path only |
| routed mxfp4 activation | inside a CUDA fused kernel, not supplied | torch rounding | declared |
| activation quantiser | _rms_norm_store QUANTIZE: no peak floor, exponent of max|y| * (1/448), capped at 254, clamp to +-448 | v8 reference.hpp::project: 1e-4 peak floor, divide by 448, no cap | local, and it differs (N4) |
| E8M0 255 | +inf | v8 NaN | conflict, rejected by default |
| residual write | fused kernel: fp32 gates, fp32 update, one fma, one rounding | torch fallback: bf16 gates, op-by-op bf16 | declared, and it differs (N12, N13) |
| residual read | both paths round the factor to the stream dtype | same | golden |
| cross-rank reduce | not supplied | v8 reduce3 fp32 fold, one rounding | declared |
| RMSNorm | layernorm.py not supplied | single rounding of x*r*w | declared |
| shared expert GEMM | bf16 linear, fp32 accumulate | same | declared order |
| hyper-connection analogue | none | v8 hip/hc.hpp is a 4-stream Sinkhorn mix, not this operator | not applicable |

## 7. Findings in the supplied work

- **E10's fixture mis-fills the shared expert.** expert_of() matches the
  bare substring experts., so shared_experts.w1/w2 were filled as packed
  MXFP4 bytes even though the checkpoint publishes them as BF16. E10 never
  consumed those tensors, so it did not show. Fixed here by matching
  .experts.; the expert payload, and therefore E10's checksums, are unchanged.
- **E10's generic +-8 weights saturate this operator.** A 64-term dot of
  +-8 weights puts every shared pre-activation far outside the tanh clamp, so
  the activation collapses to 0 or 256 and the shared contribution carries no
  signal. The fixture here divides the shared expert weights by the dot
  length. This is a fixture choice, not a semantic one, and it is why E10's
  fixture cannot be reused unchanged.
- **The wide-residual glue op kinds are ambiguous.** OP_RESID_READ_LOGIT
  and friends are shared by attention_connection and ffn_connection.
  Selecting by op alone silently picks the wrong connection; N23 is the
  permanent test for it.
- **E09's Spec drops four published scalars this operator needs**:
  norm_eps, wide_residual.retention.max_forget, moe.routed_scale and
  squared_relu_tanh_clamp_scale. The harness carries them as constants from
  params.json.
- **E09's ownership diverges from upstream for the routed epilogue.**
  Upstream replicates routed_expert_up_proj and routed_expert_down_proj;
  E09 splits them. N14 proves the up_proj split is bit-neutral, so the only
  cost is one extra gather per MoE layer.

## 8. Cost: bytes, long context, cross rank

All numbers are byte counts from the published geometry (D 5632, latent 1536,
I 7168, R 3, 512 experts, top-k 10, 3 ranks). None of them is a measurement of
speed.

Per MoE layer, per rank, per decode step at batch 1:

| item | bytes per rank |
|---|---|
| shared w1 (row split, 2389-2390 rows) | 26.9 MB |
| shared w2 (column split) | 26.9 MB |
| routed up_proj (row split, 1877-1878 rows) | 5.77 MB |
| 10 routed experts, expected share | about 39 MB |

So the shared expert moves more weight bytes per rank per step than the ten
routed experts do. That is the single largest byte item in this operator and
it is invisible in E10's lane.

Cross rank, per MoE layer, under E09's ownership:

- one all-reduce of [T, D] for the shared w2 partials;
- one all-gather of [T, D] for the up_proj rows;
- E10 already needed one all-reduce of [T, latent].

At batch 1 that is 11,264 B each, so the cost is latency, not bytes: two extra
collectives per MoE layer, about 74 extra collective latencies per decode step
across 37 MoE layers. Replicating up_proj instead removes the gather, costs
3x the up_proj weight bytes (17.3 MB instead of 5.77 MB per rank), and changes
no bit (N14). That is a decision for the coordinator, not a default.

Long context: the operator is token-parallel, so its cost is linear in T. The
coupling is the wide residual itself. Streams are R*D bf16 = 33,792 B per
token, so a single 409,600-token chunk carries 12.89 GiB of stream state and
the two collectives move 9.23 GB per MoE layer. Chunked prefill at 4096 tokens
reduces that to 92 MB per layer per chunk. The read and the write each touch
the full stream width, 67,584 B per token per sub-block.

Launch and synchronisation rounds: this operator adds no extra round beyond
the two collectives above; the torch-fallback path is one kernel per stage,
while the CUDA fused path would collapse write plus next read plus norm into
one launch. That fusion is unavailable on the target.

## 9. What this does not show

- No timing, no tok/s, no prefill, no TTFT, no concurrency, no GPU, no RDMA.
  The three ranks are three contexts in one process that each fetch only their
  own spans.
- No real payload. The fixture is generated from the loader's own expected
  table, so names, dtypes, shapes, ownership and the scale-to-weight ratio are
  exercised, not the published 512-expert geometry.
- No proposal, no scorer, no drafter, no target continuation. Nothing in this
  lane selects a token, so greediest success, random outcomes, ordinary
  generation, repetitive editing and task completion are all out of scope and
  nothing here should be read as evidence about them.
- The declared contract is mine. Where the supplied source is silent I chose
  and wrote it down; the 11 declared choices in the ledger are the ones a
  reviewer should attack first.
- The miniature has D = latent = I = 64, so shape aliasing is possible. N17 and
  N23 are the mis-wiring controls that would catch it.

## 10. Falsifiable conditions for a 3x claim

Nothing here supports a 3x decode or prefill claim. The conditions that would
have to hold first:

1. the D1-D5 decisions plus the 11 declared choices must be fixed, otherwise
   any measured output is not the model's output;
2. the shared expert must be measured on the target with real published bytes,
   because at batch 1 it is the largest weight-byte item in the MoE layer;
3. the extra gather must be shown not to dominate at 3 ranks, or up_proj must
   be replicated as upstream does;
4. the reduction order must be pinned to the transport's actual reduce, which
   N6b shows is load bearing in fp32 even though this fixture does not
   exercise it.

Which assumptions make a mechanism incremental here: if the shared expert is
already bandwidth bound on its own weight bytes, no change inside this operator
moves the layer, because the operator is a dense bf16 MLP plus one gather. The
remaining lever in this lane is the number of collectives, not the arithmetic.

[Local workflow details omitted.]

The descriptor half generalises only inside this checkpoint: names, dtypes,
splits and the 32-element scale block are properties of this published
container. The activation, routing and wide-residual findings do not
generalise at all. In particular sglang-mistral_large_5.txt is not a second
implementation of this operator: it maps Mistral 5 weights onto the Nemotron
Shortcut tree with a name mapper, so its residual and MoE code belongs to a
[Local workflow details omitted.]
mistral_large5, and its down/up projections are unquantised. No other model
or checkpoint was treated as equivalent.

## 12. Smallest next implementation

Add a published-payload reader to the E09 loader path that streams only the
37,888 E8M0 scale tensors and counts byte 255, so D1 stops being a decision
and becomes a measured fact. It is one pass over 12.1 GiB of scale bytes on a
build machine, no GPU, and it converts the most dangerous open question in this
lane into a number.

## 13. Blockers

Eleven decisions are unnamed by any supplied source and the harness refuses to
run without them: routed activation rounding, route weight placement, shared
w2 reduction dtype and order, RMSNorm op order, rsqrt mode, read accumulation,
combine rounding, write arithmetic, routed input dtype, gate sigmoid, and the
E8M0 255 policy. None of them should be defaulted, and all of them change the
output. Beyond that, the AMD/HIP routed-expert kernel is pinned by nothing in
this input set, so no correctness claim about the real routed path is possible
from these excerpts.


