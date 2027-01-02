# C03 plan — exact prefill parallelism for the GDP (gated delta product) recurrent mixer

[Local workflow details omitted.]
cycle/public/{params.json, official-*.txt, sglang-*.txt}, public fla/vLLM/SGLang source.

## Current full path / cost (L1 model, not a measurement)

Model (params.json): 92 blocks. `hybrid_layer_pattern` has 12 `*` and `dsa.sharing`
is `full` at exactly those 12 indices, so 12 DSA sparse-MQA blocks and 80 GDP blocks.
GDP per block: 40 heads, qk_head_dim 128, v_head_dim 64, num_householder 3, conv k=4,
decay g = -exp(A_log)*softplus(a+dt_bias) clamped at -20, output gate mamba2.
State per block = 40*128*64 fp32 = 1.31 MB; 80 blocks = 105 MB.

Native prefill path (fla `gated_delta_product`, chunk BT=64 over the *sub-step*
sequence of length 3T): WY representation, then a serial state chain of
NT_dp = ceil(3T/64) steps, then one output kernel per 64-token chunk.

MAC model per 64-token chunk per head: 1.35M S0-independent (A_kk, triangular solve,
W, U) x3 dp chunks + 1.05M state x3 + 2.88M output = 10.1M MACs => 1.58e5 MACs/token/head.
At T=409,600, 40 heads, 80 blocks: 4.1e14 FLOP. The MoE at 10 experts x 3 x 1536 x 7168
is 2.2e16 FLOP for the same T. So GDP is about 2% of prefill FLOPs.

The cost that matters is therefore not FLOPs but dependency depth: 19,200 dp-chunk steps
plus 6,400 output steps per block, each ~42M MACs over 40 heads (~13 heads/node under TP=3),
i.e. ~1 us of arithmetic against a 3-5 us launch. The chain is launch-bound.

## Work to remove

The serialization of the state chain, without changing one bit.

## Assumptions

1. The parity baseline is the native chunked order, because that is what the reference
   implementations actually run. A strict sequential FP32 recurrence is a *different
   function*, not the same function computed differently.
2. The bar is bit-exactness, not "close" (brief: exact computation, greedy+sampled parity).

## Conditional end-to-end opportunity

Overlap the S0-independent WY precompute (44% of chain MACs) with the serial chain and
batch several dp chunks per launch. Both are exact. Worth about 1.6x on the GDP chain,
which is 2-7% of a 283 s cold prefill, so at most about 4% end to end. Small.

## Counterargument

If the parity baseline were the sequential FP32 recurrence, no exact parallelization
exists at all and the only bit-exact option is to keep the chain. Either way the answer
is: do not take a lossy scan.

## Minimal disproof

1. Exact-arithmetic control (Fraction): chunk composition == sequential. Proves the algebra.
2. FP32: chunk composition != sequential. Kills the scan.
3. Dyadic (power-of-two) decay with real k/v/beta: still !=. Kills power-of-two scaling.

## Exactness

Reported in three separated layers: (a) mathematics in exact rational arithmetic,
(b) implementation as an FP32 differential test, (c) runtime as a MAC/depth model.

## Independent validation

The Fraction control validates my transcription of the chunked algorithm independently
of the FP32 comparison, so a bit mismatch cannot be a transcription bug.

## Future isolated hardware protocol

One gfx1151 rank, persistent multi-chunk GDP kernel versus per-chunk launch, A/B on the
same inputs, requiring bit-identical state and output, then a cold-prefill timing delta
at 409,600 tokens with all four contract dimensions.

## Retention and fallback experiment

Keep the native per-chunk order as the fallback. The exact scheme only changes *when*
S0-independent work is computed, so rollback is a scheduling change, not a math change.
