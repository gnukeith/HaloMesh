# C03 report — exact prefill parallelism for the GDP recurrent mixer

[Local workflow details omitted.]
Command: `taskset -c 6 python3 gdp_exact.py {exact,fp32,tails,continuation,assoc,cost,all}`
Artifacts: `gdp_exact.py`, `PLAN.md`, `results/*.json` (all relative to work/c03, 124 KiB total).
sha256: gdp_exact.py 0acfe3c52694b56ca7dae20ee84b237fac3aef3f429c915ba3fd89b1001049c3,
PLAN.md 502517b76e8fd196830ad8582a80c277c5dde3a82467f87975aaa9afc97c09fc,
results/all.json bd9c4f81ed8a40c1695b085e0400c822ea96a38563152e5f3308fe0a2c12286f.

## Verdict

1. **The parallel affine scan is invalid.** A prefix scan over per-chunk affine
   composites is not bit-identical to the strict sequential FP32 recurrence, and not
   even bit-identical to the native chunked order it was built from.
2. **Power-of-two scaling does not rescue it.** With every decay forced to an exact
   dyadic 2^-e, chunk composition still differs from the sequential chain in
   29,846 of 32,768 output elements.
3. **A structurally different exact parallelization exists and is verified.** Split each
   chunk into an S0-independent precompute (A_kk, unit-triangular solve, W, U, decay
   ratios, readout decay matrix, q.k^T products) that is embarrassingly parallel, and a
   serial state chain that runs in the native order. It is bit-identical to the native
   chunked path in every tested configuration, and it moves 40.3% of the chunk
   arithmetic off the serial chain at zero bit cost.
4. **The native chunked prefill is not segmentation-invariant.** Splitting a prefill at
   a multiple of 64 tokens and handing the state across is bit-identical to one pass;
   splitting at 100 or 130 tokens is not. A strict sequential reference is invariant at
   any split. This is a hard constraint on prefix-cache and state-snapshot granularity.
5. **Runtime: this is a latency problem, not a FLOP problem.** At 409,600 tokens the 80
   GDP blocks cost 4.13e14 FLOP, about 2% of a ~2.2e16 FLOP model. The dense scan would
   cost 7.73e14 FLOP, 1.9x the chunked total, so it is a bad trade even before the
   exactness loss. The chunked form itself costs 2.75x the arithmetic of the strict
   rank-1 sequential recurrence; that is the price of breaking the per-token chain.

## Layer 1 — mathematics (exact rational arithmetic, no rounding)

Recurrence per head, transcribed from the public reference
(`naive_recurrent_gated_delta_product`), with h in R^{d_k x d_v}, d_k=128, d_v=64,
num_householder=3:

    h <- h * exp(g_i)                                    decay first, per token
    for j in 0..2:  h <- h + beta_ij k_ij (v_ij - k_ij^T h)^T
    o_i = scale * q_i^T h                                readout after all 3 sub-steps

Each sub-step is an affine map on the state, h <- h(I - beta k k^T) + beta k v^T, and
affine maps on a vector space form a monoid under composition, which is associative.
Therefore a chunk composite exists and a prefix scan over chunks is a legitimate
algorithm **in exact arithmetic**.

That is exactly what the exact control demonstrates, and it is also what caught two
transcription bugs in my own chunked implementation before any FP32 number was taken:

| T | K | V | nh | BT | outputs exactly equal | final state exactly equal |
|---|---|---|---|----|-----------------------|---------------------------|
| 10 | 6 | 4 | 3 | 6  | true | true |
| 11 | 6 | 4 | 3 | 6  | true | true |
| 12 | 6 | 4 | 3 | 6  | true | true |

T=10 exercises a token tail (10 = 6+4), T=11 exercises a sub-step tail (33 = 5*6+3).
All arithmetic is `fractions.Fraction`; the decay is dyadic and the chunk-local
log2 cumsum is exact, so this mirrors the kernel's log2-cumsum + exp2 structure with
no rounding anywhere. Chunk composition is an exact identity, not an approximation.

**Why FP32 cannot inherit that.** Rounding is not a homomorphism: float32 addition and
matrix product are not associative, so the sequential value
`S_t = fl(fl(S_{t-1} A_t) + B_t)` is a path-dependent function that does not factor
through any associative monoid. The minimal executable form of that obstruction, on a
1x1 state, no matrices at all: of 2000 random two-chunk chains, **868 give different
bits** for `((s0*A1)+B1)*A2+B2` versus `s0*(A1*A2) + (B1*A2+B2)`. Exactness of a
reassociating scheme is therefore only possible if the arithmetic itself is exact, and
it is not.

## Layer 2 — implementation (float32 differential, one fixed inner-product order)

Design: every scheme uses the same `dot_strict` primitive (float32, strict
left-to-right accumulation, no FMA). Holding the inner-product order fixed means any bit
difference is attributable to composition and expression form, not to reduction order
inside a dot product. T=512, d_k=128, d_v=64, nh=3, BT=64, one head, seed 11.
"relrms" = max absolute difference divided by the RMS of the reference.

Against the strict sequential FP32 recurrence:

| scheme | o bit-identical | o relrms | o differing | h bit-identical | h relrms |
|---|---|---|---|---|---|
| chunk_native (real decay)      | no  | 5.35e-06 | 30750/32768 | no | 1.15e-06 |
| exact_split  (real decay)      | no  | 5.35e-06 | 30750/32768 | no | 1.15e-06 |
| chunk_scan   (real decay)      | no  | 5.35e-06 | 30741/32768 | no | 1.15e-06 |
| chunk_native (dyadic decay)    | no  | 4.43e-06 | 29846/32768 | no | 9.34e-07 |
| chunk_native (cancellation)    | no  | 1.77e-05 | 9858/32768  | yes | 0 |
| chunk_native (bf16 boundaries) | no  | 3.30e-02 | 32768/32768 | no | 1.80e-02 |

Against the native chunked order (the order the reference implementations actually run):

| scheme | o bit-identical | h bit-identical | o differing |
|---|---|---|---|
| **exact_split** | **yes** | **yes** | **0/32768** |
| chunk_scan     | no  | no  | 1679/32768 (real), 1029 (dyadic), 8132 (cancel) |

Readings:

- The dyadic row is the decisive one for the power-of-two question. Making every decay
  an exactly representable power of two removes all inexactness from the decay
  accumulation and changes nothing: the residual mismatch is essentially unchanged.
  The inexactness lives in the inner products and in the triangular solve, not in the
  decay scaling.
- The cancellation row is the adversarial control: every delta-rule residual
  `(v - k^T h)` is placed at ~3e-7 relative, so the erase term cancels to rounding
  level. The state ends up bit-identical (the updates fall below the rounding of h) but
  the readout error grows 3.3x, because the chunked readout is a different expression
  from `q^T h` and it amplifies the residual. Cancellation does not create the
  mismatch, it amplifies it.
- The bf16 row is the native reality. The public kernel rounds the state to bf16 before
  every `W h` product, rounds `v_new` to bf16 before `K^T v_new`, and stores the
  per-token state snapshots, W, U and the readout matrices in bf16. That puts the
  native path 4 orders of magnitude further from an FP32 sequential reference than the
  FP32 chunked path. Bit-exactness against an FP32 reference is unattainable for the
  native kernel no matter how it is scheduled.

Chunk tails and boundaries (T not a multiple of 64, and sub-step tails):

| T | NT_dp | nat==seq | nat relrms | split==nat o | split==nat h | scan==nat |
|---|-------|----------|------------|--------------|--------------|-----------|
| 1   | 1  | no | 7.28e-07 | yes | yes | yes |
| 3   | 1  | no | 2.00e-06 | yes | yes | yes |
| 63  | 3  | no | 7.96e-06 | yes | yes | no  |
| 64  | 3  | no | 5.13e-06 | yes | yes | no  |
| 65  | 4  | no | 5.33e-06 | yes | yes | no  |
| 100 | 5  | no | 5.39e-06 | yes | yes | no  |
| 127 | 6  | no | 5.79e-06 | yes | yes | no  |
| 128 | 6  | no | 5.62e-06 | yes | yes | no  |
| 129 | 7  | no | 4.86e-06 | yes | yes | no  |
| 256 | 12 | no | 4.64e-06 | yes | yes | no  |

`exact_split` is bit-identical to the native chunked path at every length, including
T=1 and T=3 where a single sub-step chunk is partial. The scan degenerates to the native
form when there is only one sub-step chunk (T<=3) and diverges as soon as there are two.

State continuation (split a 512-token prefill at T1, hand the state across, compare with
one pass):

| T1 | T1 % 64 | chunked o identical | chunked o relrms | chunked h identical | sequential o identical | sequential h identical |
|----|---------|---------------------|------------------|---------------------|------------------------|------------------------|
| 64  | yes | **yes** | 0        | **yes** | yes | yes |
| 128 | yes | **yes** | 0        | **yes** | yes | yes |
| 256 | yes | **yes** | 0        | **yes** | yes | yes |
| 100 | no  | no      | 1.51e-05 | no      | yes | yes |
| 130 | no  | no      | 7.07e-06 | no      | yes | yes |

Cause: the decay is a *chunk-local* cumsum in log2, and `exp2(g_last - g_t)` is
evaluated from operands whose origin is the chunk start. Restarting the chunk grid at a
different offset changes the operands, hence the last bits, even though the differences
are mathematically identical. The sequential recurrence has no such grid.

## Layer 3 — runtime (MAC and dependency-depth model, L1, not a measurement)

Per 64-token chunk per head, BT=64: 3 x 1.35M S0-independent (A_kk, triangular solve,
W, U) + 3 x 1.05M state chain + 2.88M readout = 10.09M MACs = 157,696 MACs/token/head.
Instrumented MACs at T=512 confirm it: sequential 29,360,128, chunk_native 80,740,336,
chunk_scan 319,815,664.

At T=409,600, 40 heads, 80 GDP blocks:

| quantity | value |
|---|---|
| total GDP FLOP | 4.13e14 |
| serial (state chain + readout) | 2.47e14 (59.7%) |
| S0-independent (exactly parallelizable) | 1.66e14 (40.3%) |
| dense scan, 2 compositions per chunk | 7.73e14 (1.9x total) |
| serial steps, all blocks | 2,048,000 (19,200 sub-step chunks + 6,400 readouts per block) |

Two consequences the program should act on:

- The chunked form is **2.75x more arithmetic** than the strict rank-1 sequential
  recurrence (157,696 vs 57,344 MACs/token/head). Chunking is not a FLOP saving; it buys
  a 21x shorter dependency chain (19,200 steps instead of 409,600) and tensor-core-shaped
  work. Any proposal that claims chunking reduces FLOPs is wrong.
- Per serial step the arithmetic is 40 heads x 1.05M MACs, about 13.7M MACs on one rank
  under TP=3, roughly 1 microsecond at 27 TFLOP/s. A kernel launch plus grid sync is
  3-5 microseconds. **The GDP state chain is launch-bound, not compute-bound.** The
  correct fix is to batch several sub-step chunks per launch with the state held
  on-chip, which is bit-exact because it changes no operation order, plus the
  `exact_split` precompute pipelined ahead of the chain. The scan is the wrong tool:
  it removes a 19,200-step chain by adding 3.6e14 FLOP of dense 128x128 composition, and
  it is not exact anyway.

Honest sizing: the chain is 2,048,000 serial steps. At 3 microseconds each that is
about 6 seconds of a 283-second cold prefill, so even a perfect fix is worth roughly 2%
end to end. This lane does not move the 3x prefill goal. Its value is that it closes off
a tempting lossy direction and hands the control plane a hard alignment constraint.

## Public sources read

- fla-org/flash-linear-attention, revision
  `1fe52b5d05c53601885610fab3d39157647d836d`, read as text only, never executed:
  - `fla/ops/gated_delta_product/naive.py` (full file): the strict sequential reference
    I transcribed. Confirms decay-before-update, 3 sub-steps, readout after the last
    sub-step, and `q` pre-scaled by `scale`.
  - `fla/ops/gated_delta_product/chunk.py`: `chunk_gated_delta_product_fwd`. Confirms
    BT=64 over the *sub-step* sequence of length 3T, the interleaved decay
    (g at sub-step 0, zeros at 1 and 2), chunk-local cumsum scaled by RCP_LN2, and the
    order A_kk -> solve_tril -> W,U -> state chain -> readout.
  - `fla/ops/gated_delta_product/chunk_deltaproduct_h.py`,
    `chunk_gated_delta_product_fwd_kernel_h_blockdim64` forward body: confirms
    `v_new = v - W h` is **stored before** the decay scaling, that the scaled copy is
    used only for `h = gamma*h + K^T v_new`, that `h` is cast to the input dtype
    before `W h`, and that the per-token state snapshot is taken at sub-step chunks
    with `i_t % num_householder == 0`.
  - `fla/ops/gated_delta_product/chunk_deltaproduct_o.py`, `chunk_fwd_kernel_o` (full
    body): confirms `o = (q h^T) * exp2(g) + sum_dp ((q k_dp^T) * exp2(g_i - g_j)) v_new`
    with a token-granular causal mask, accumulation in that order, and `scale` applied
    at the end rather than to `q` up front.
  - `fla/ops/gated_delta_rule/wy_fast.py`, `recompute_w_u_fwd_kernel`: confirms
    `u = A_stored (beta . v)`, `w = A_stored (beta . exp2(g) . k)`, `allow_tf32=False`.
  - The `chunk_gated_delta_product` wrapper asserts `q.dtype != float32`; the public
    chunked GDP path is bf16-only.
  Mechanism relevance: this is the reduction order any HaloMesh GDP kernel would have to
  match. Limitation: Triton `tl.dot` uses its own blocked order and the real kernel is
  bf16, so my FP32 harness is a controlled model of the composition, not a bit model of
  the shipped kernel. Concrete experiment: port the harness to one gfx1151 rank with a
  HIP kernel that reproduces `dot_strict` order, then check bit-equality against the
  harness.
- arXiv 2612.08728 (Solar Delta Attention), eq (6)-(7), read as a search extract:
  gives the chunkwise form `A_kk = StrictTril(Diag(beta)(Gamma.K)(K/Gamma)^T)`,
  `M=(I+A_kk)^-1 Diag(beta)`, `W=M(Gamma.K)`, `U=MV`,
  `S = Diag(gamma_C) S + (Gamma^{r->C}.K)^T (U - W S)`. I used it to cross-check the
  beta placement in A_kk; the exact control then confirmed it. Limitation: I read the
  extract, not the full paper.
- arXiv 2607.17419 (Kernelized Linear Attention), read as a search extract: states that
  GDN needs a C x C triangular solve per chunk, materialises per-token state in HBM and
  ties chunk size to the solve's conditioning. Relevance: this is the known cost of the
  WY form and a reason to keep BT at 64 rather than grow it.
- arXiv 2611.01940 (ReWY), read as a search extract: 7.34M FLOP per chunk/head for the
  local WY graph at chunk 64 with key/value width 128. My model gives 8.1M FLOP for the
  S0-independent part at d_k=128, d_v=64. Same order, different widths and product
  count, so treat it as a sanity band, not a validation.

Local designated inputs: `params.json` (GDP block: 40 heads, qk_head_dim 128,
v_head_dim 64, num_householder 3, conv 4, softplus decay clamped at -20, mamba2 output
gate; `hybrid_layer_pattern` has 12 `*` and `dsa.sharing` is `full` at exactly
those 12 indices, so 12 DSA blocks and 80 GDP blocks); `official-model.txt` lines
64-133, 306-436, 689-760 (GDP vs sparse-MQA selection, state dtype/shape hooks,
`get_ml5_layer_specs`); `sglang-nemotron_shortcut.txt` lines 240-400 (GDP mixer,
in_proj row blocks, `decay_upper` clamp, A_log/dt_bias kept in FP32 for the decode
kernel); `sglang-mistral_large_5.txt` (GDP tensor fusion and naming).

## Limitations

- No in-engine GDP implementation exists to inspect. Grep for
  `householder|gated_delta|gdp|delta_rule` over reference-wave8 and reference-v8
  returns nothing; those trees target a DeepSeek-style MoE with a vision tower. Every
  statement here is about the public reference algorithm and a CPU model of it.
- CPU only, single head, no FMA in the harness, no TF32, no bf16 GEMM. The absolute
  error magnitudes are for this controlled model. The *structural* results (bit-identity
  of exact_split, non-identity of the scan and of the dyadic variant, the 64-token
  segmentation constraint) are properties of the algorithm and should carry over; the
  magnitudes should not be quoted as hardware numbers.
- The 2.2e16 FLOP figure for the rest of the model is my own order-of-magnitude
  estimate from `params.json` (10 routed experts x 3 x 1536 x 7168 per token per
  block), not a measurement, and it assumes all 80 GDP blocks carry MoE. The 2% share
  is only as good as that estimate.
- I did not resolve the `M`/`E`/`-` semantics of `hybrid_layer_pattern`; it does
  not matter for this lane, because only the 12 `*` positions are DSA and all 80
  remaining blocks are GDP.
- No claim is made about token-level greedy or sampled parity. A 5e-6 relative state
  perturbation can or cannot flip a greedy token; that is F01's and B01's measurement,
  not mine.

## Dependencies to flag

- **Prefix cache / state snapshot granularity (control plane, prefix.rs and the
  scheduler).** Any GDP state snapshot reuse must be aligned to a multiple of 64 tokens,
  or the recurrent outputs change. This is a correctness constraint on block size, not a
  performance knob, and it is invisible to a KV-cache-only model of prefix caching.
- **Parity baseline (F01).** The bit-exactness question has two different answers
  depending on whether the baseline is the native chunked order or a strict sequential
  FP32 recurrence. They are different functions. The program must name one.
- **Where the prefill time actually goes (C01).** My model says the GDP blocks are about
  2% of prefill FLOPs and that the chain is launch-bound at roughly 6 seconds of 283.
  If C01's accounting disagrees, one of us is wrong and the disagreement is worth
  resolving before anyone builds a GDP kernel.

## Negative findings kept

- The parallel affine scan is not exact, against either baseline.
- Power-of-two decay scaling does not make it exact.
- Chunking does not reduce arithmetic; it increases it 2.75x.
- The dense scan is a bad runtime trade even if it were exact.
- Bit-exactness against an FP32 reference is unreachable for the native bf16 kernel.
- This lane does not move the 3x prefill goal.
