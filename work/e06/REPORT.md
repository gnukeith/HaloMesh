# E06 report — a legal three-rank placement for Mistral 5 Flash

Lane E06 (portability). Everything below is L1 (math) and L2 (executable
model). No hardware was touched, no payload byte was read, no target, no
approval. Two cores via `taskset -c 2`.

## 0. Answer

A legal three-rank placement exists, and it is a **layer pipeline**, not a
tensor partition. It reaches **98.6 %** of the placement-independent floor on
per-step bytes per rank at 8 x 409,600 tokens, with a per-rank peak of
**108.22 GiB** against the 128 GiB budget.

The straightforward native TP=3 partition is invalid for a reason that is
structural, not arithmetic: 5632, 262144, 22528, 32, 40 and 512 are all
indivisible by 3. An *aligned ragged* TP=3 **is** arithmetically legal — the
solver constructs and verifies it — but it is 2.2x worse on step bytes and
costs 168 sequential all-reduces per token, because head-TP replicates both
the single KV head and the indexer K row on every rank.

## 1. What the checkpoint actually is

Read from `public/flash/consolidated-000{01..13}-header.bin` and
`public/params.json` only. Cross-checks in `test_e06.py` [1].

| | |
| --- | --- |
| tensors | 77,432 |
| bytes | 258,257,436,246 (240.521 GiB), equal to `index.json` `total_size` |
| `layers.N` entries | 92 — these are **sublayers**, not blocks |
| blocks | **52** |
| mixers | 40 GDP linear-attention + 12 sparse MQA (each with its own DSA indexer) |
| FFN | 36 MoE + 4 dense + 12 mixer-only |
| MTP | 1 extra block, sparse MQA + indexer + 512-expert MoE, 5.956 GiB |

The 92 sublayers fold into 52 blocks by `block_of(N) = max mixer sublayer <= N`.
36 of the 92 sublayers carry **no tensor at all**: their FFN weights are stored
under the following mixer sublayer's name. Reading `n_layers = 92` as 92 blocks
over-counts the model by 40 blocks. Verified: every FFN sublayer folds into a
distinct mixer, and every checkpoint byte lands in exactly one block.

Weight bytes by class:

| class | bytes | GiB | share |
| --- | --- | --- | --- |
| routed experts (512 x 37 MoE blocks, MXFP4 + E8M0) | 221,610,246,144 | 206.391 | 85.81 % |
| attention mixers (GDP + MQA + indexer, BF16) | 17,720,224,512 | 16.503 | 6.86 % |
| shared experts (BF16, 1 per MoE block) | 5,974,786,048 | 5.564 | 2.31 % |
| globals (embed, lm head, norms, MTP glue) | 5,939,149,830 | 5.531 | 2.30 % |
| vision tower | 3,360,722,944 | 3.130 | 1.30 % |
| dense FFN (4 blocks) | 2,030,043,136 | 1.891 | 0.79 % |
| MoE trunk (router, latent proj, norms) | 1,495,352,144 | 1.393 | 0.58 % |
| MTP glue | 126,911,488 | 0.118 | 0.05 % |

There are **no `qscale_weight` tensors**, so the Flash trunk is served BF16
(consistent with `reference-readme.txt:212`). That removes any block-scale
alignment constraint from the trunk; only the MXFP4 experts carry one.

## 2. State rows: scales are counted, not assumed

The task forbids assuming a 512 B attention row or a 128 B indexer row. Both
assumptions omit block scales. The solver parameterises the row model and
audits it (`e06_run.py` section 2):

| row model | attention KV row | indexer row | state @ 8x409600 |
| --- | --- | --- | --- |
| `fp8_f32scale128` (default) | **528 B** | **132 B** | 29.462 GiB |
| `fp8_ue8m0scale128` | 516 B | 129 B | 28.903 GiB |
| `fp8_noscale` — **invalid control** | 512 B | 128 B | 28.717 GiB |
| `bf16` | 1024 B | 132 B | 47.626 GiB |

Omitting the scales understates resident state by 0.745 GiB (2.53 %) and
understates the indexer scan — the dominant context-linear term — by 3.03 %.
The MTP block keeps a **bf16** KV row (1024 B) because
`params.mtp.dsa.fp8_kv_cache` is false while `params.dsa.fp8_kv_cache` is true.

Per-block, per-sequence GDP state is also counted: recurrent state
40 heads x 128 x 64 (fp32) and conv state 28,160 x 3 (bf16), with
`sessions x (1 + mtp_depth)` slots.

## 3. The four mechanisms, costed on one axis

All figures are **bytes per decode step per rank** at 8 sessions x 409,600
tokens with MTP depth 3. `floor` is the placement-independent lower bound
`(non-replicated step bytes) / 3`: no placement can beat it, because every
weight byte that is used and every indexer row that is scanned must be read
once by somebody.

| layout | legal | max rank GB | vs floor | peak GiB | serial msgs/token | link KiB/token |
| --- | --- | --- | --- | --- | --- | --- |
| **pipeline3[19,34] + MTP on rank 1** | yes | **23.967** | **98.6 %** | 108.22 | 4 | 132.0 |
| pipeline3[19,34] + MTP on rank 2 | yes | 27.483 | 86.0 % | 108.22 | 2 | 66.0 |
| EP=3, trunk pipelined | yes | 26.811 | 88.1 % | 105.02 | 76 | 4,506.0 |
| EP=3, trunk replicated | **no** (V7) | 48.526 | 48.7 % | **141.58** | 76 | 4,440.0 |
| TP=3 aligned ragged | yes | 52.155 | 45.3 % | 123.81 | 168 | 14,783.3 |
| CONTROL TP=3 equal, remainder dropped | **no** (V1+V4) | — | — | — | — | — |
| CONTROL TP=3 equal, remainder to last | **no** (V4) | — | — | — | — | — |
| CONTROL pipeline, 1 residual stream per rank | **no** (V5) | — | — | — | — | — |

Floor decomposition at 8 x 409,600 (GB per step, all ranks): trunk 30.300,
routed experts 33.462, indexer scan 6.488, sparse-KV gather 0.154, GDP state
0.473, total 70.878, **per rank 23.626**.

Two structural facts fall out of the model:

* Routed-expert weight reads (33.5 GB) are 5.2x the indexer scan (6.5 GB) at
  8 x 409,600. At 1 x 1,048,576 they are only 2.2x, because a single session
  touches far fewer distinct experts while the scan stays linear in context.
* Any layout that replicates the indexer K row pays for it three times. That
  is why TP=3 is at 45.3 % of the floor and not 100 %.

### Why ragged TP=3 is legal but dominated

`ragged_split` with the legal alignment gives: dim 5632 -> 1920/1920/1792;
expert rows 7168 -> 2432/2432/2304; vocab 262144 -> 87424/87424/87296; GDP
heads 40 -> 14/13/13; MQA query heads 32 -> 11/11/10. Every shard is
128-aligned on rows and on logical K, so the CuTe MXFP4 scale layout holds and
the verifier accepts it. It is still 2.2x worse, because
`num_kv_heads = 1` forces `num_kv_heads = max(1, 1 // tp)` and the indexer K
row is one 128-dim vector shared by all 8 indexer heads
(`sglang-nemotron_shortcut.txt:389-390`, `:457-485`). Head-TP therefore
replicates both.

### Why the winner is not 100 % of the floor

The three stages cannot be perfectly balanced because the block order is not
uniform: rank 0 must also hold the embedding, the vision tower and two dense
FFN blocks, rank 2 the lm head and two dense FFN blocks, and the MTP block
(3x weight, 5.956 GiB, its own 409,600-token indexer scan) has to land
somewhere. The exhaustive search over all 1,275 cut pairs x 3 MTP ranks
returns cuts `[19,34]` with MTP on rank 1. The two embedding modes are
compared separately and tie on step bytes: replicating `tok_embeddings` on
the MTP rank costs 2.75 GiB and 0 extra messages, streaming the draft
embeddings costs 0 GiB and 1 extra message.

## 4. The winning placement, in detail

`pipeline3[19,34]+mtp1/replicate`, 77,433 shards, 0 violations.

| | rank 0 | rank 1 | rank 2 |
| --- | --- | --- | --- |
| blocks | 0..19 (20) | 20..34 (15) + MTP | 35..51 (17) |
| sparse MQA blocks | 5 | 3 | 4 |
| MoE blocks | 13 | 12 | 11 |
| dense / mixer-only | 2 / 5 | 0 / 3 | 2 / 4 |
| block weights | 82.118 GiB | 73.974 GiB | 69.694 GiB |
| step bytes | 23.967 GB | 23.551 GB | 23.360 GB |
| — trunk | 10.310 | 8.088 | 11.902 |
| — routed experts | 11.273 | 12.649 | 9.539 |
| — indexer scan | 2.163 | 2.595 | 1.730 |
| — sparse KV gather | 0.043 | 0.076 | 0.035 |
| — GDP state | 0.178 | 0.142 | 0.154 |
| **static** | 98.76 GiB | 92.90 GiB | 81.07 GiB |
| **peak** | 108.22 GiB | 102.36 GiB | 90.53 GiB |
| — weights / padding | 88.029 / 0.000 | 82.798 / 0.000 | 72.444 / 0.000 |
| — KV rows | 8.057 | 7.959 | 6.445 |
| — indexer rows | 2.014 | 1.611 | 1.611 |
| — GDP state | 0.661 | 0.529 | 0.573 |
| — activation scratch | 9.461 | 9.461 | 9.461 |

Links, bytes per token: `0->1` 33,792; `1->2` 67,584; `2->1` 33,792. Total
132.0 KiB/token. Four sequential messages on the critical path.

Static vs peak: static is weights + resident state; peak adds one prefill
chunk of activation scratch. The scratch figure is dominated by the sparse-MQA
bf16 gather workspace, whose real size is **not** in the supplied excerpts —
see section 8.

## 5. Every byte has a legal owner

Required by the task and asserted in `test_e06.py`:

* **weights** — 77,433 shards; every tensor owned exactly once per owning rank;
  `tok_embeddings` is the only replicated tensor (+2.75 GiB on the MTP rank).
* **scales** — MXFP4 E8M0 scale tensors are sharded on the same axis as their
  weight, and the verifier checks rows % 128 == 0 and logical K % 128 == 0.
* **heads** — GDP 14/13/13 per Householder slot; MQA query 11/11/10; the single
  KV head is replicated (whole-rank, not split).
* **conv and recurrent state** — owned by the stage that owns the block;
  `sessions x (1 + draft)` slots.
* **attention and indexer rows** — 528 B and 132 B per token per owning block;
  12 sparse-MQA blocks plus the MTP block.
* **activation scratch** — per stage, from the stage's own block list.
* **MTP** — one owner (rank 1) for all 3 draft slots, the MTP block weights and
  the MTP state.

Finite-order compatibility: **PROVED for the winner, and enforced as a rule.**

* The 3 wide-residual streams cross a stage boundary as one 3 x 5632 bf16
  buffer (33,792 B). A rank holds all 3 streams or none.
* The 3 Householder slots of every GDP block stay whole: shards are whole
  128-wide (or 64-wide, or 1-wide) heads inside each slot, never a partial
  head. Enforced by V5 and mutation-tested.
* The 3 MTP draft slots share one owner.
* The one-stream-per-rank variant is arithmetically expressible and is
  **rejected**: the reference path fuses write + next-read + RMSNorm over all
  streams (`official-wide_residual.txt`), so a split stream set would need a
  per-block 3-way gather. It is kept as the finite-order invalid control.

## 6. Off-the-shelf support vs custom engine layout

| mechanism | status | evidence |
| --- | --- | --- |
| layer pipeline | **supported off the shelf** | `official-model.txt` implements `SupportsPP`, `PPMissingLayer`, `make_layers(start_layer, end_layer)` and a wide-residual `IntermediateTensors` factory |
| head-TP (equal shards) | supported | `sglang-nemotron_shortcut.txt:14-18`, `:346-376` |
| ragged head-TP | **custom** | both engines assume equal shards |
| whole-expert EP | **not validated** | `reference-readme.txt:344`; SGLang rejects EP>1 with an all-to-all backend (`:1444-1462`) |
| context / decode-context parallel | **rejected** | `sglang-nemotron_shortcut.txt:1444-1462` raises `NotImplementedError` for `attn_cp_size != 1` and `attn_dcp_size != 1` |
| token-sharded indexer scan | **custom** | needs a distributed top-k merge; see arXiv 2612.31652 |

So the recommended layout is the one mechanism with an existing code path, and
the two mechanisms that would beat it (token-sharded indexer, ragged TP) both
need new engine work.

## 7. The 1M context target

| context | cuts | max rank GB | vs floor | peak GiB | static GiB |
| --- | --- | --- | --- | --- | --- |
| 1 x 1,048,576 | [19,37] mtp1 | 12.537 | 98.3 % | 108.47 | 99.01 |
| 1 x 1,048,576 | [19,34] mtp1 (8x409600 winner) | 13.755 | 89.6 % | 100.80 | 91.33 |
| 8 x 1,048,576 | [19,38] mtp2 | 27.341 | 98.8 % | **123.93** | 114.47 |

1 x 1M is comfortable. **8 x 1M is legal but leaves only 4.07 GiB of headroom**
before reserves, and it is the case where the unmodelled gather workspace
(section 8) can flip the answer.

## 8. Blockers and unknowns

1. **ML5 sparse-MQA KV row width is not in the supplied excerpts.** The
   convention used (one fp32 scale per 128 fp8 values) comes from DeepSeek
   primary sources; the ML5 modules live in Mistral's fork and are not in the
   public vLLM API docs (three candidate URLs redirect to the API summary).
   Residual uncertainty: 516 B vs 528 B, i.e. 0.56 GiB of state and 0.8 % of
   step bytes at 8 x 409,600. Not a feasibility blocker; it is a blocker for a
   byte-exact claim.
2. **The sparse-MQA prefill gather workspace size is unknown.**
   `get_prefill_workspace_size(max_model_len)` is referenced but not supplied.
   Sensitivity: 0 tokens -> 100.22 GiB peak; 2,048 -> 102.22; 8,192 (default)
   -> 108.22; **32,768 -> 132.22 GiB, which breaks the 128 GiB budget.** This
   is the one unknown that can change the feasibility verdict.
3. **GDP state dtypes** (`state_dtype(model_dtype, cache_config)`) are not in
   the excerpts; fp32 recurrent + bf16 conv assumed. ~1.7 GiB at 8 x 409,600.
4. **Link bandwidth and latency are not supplied**, so no time is claimed. The
   comparison is bytes and message counts. Note that MTP on rank 1 costs 2
   extra messages versus MTP on rank 2 in exchange for 3.5 GB less step work;
   which wins depends on the link latency, which is out of scope here.
5. `residual_in_fp32` is a flag in the reference; the boundary buffer is
   modelled bf16 (33,792 B/token). If it is fp32 the boundary doubles to
   67,584 B/token — still 2 orders of magnitude below the EP and TP layouts.

## 9. What placement cannot fix

The floor is 23.626 GB per rank per step at 8 x 409,600, and the winner is
within 1.4 % of it. **Placement is therefore not the remaining decode lever.**
Anything below the floor has to change the algorithm, not the topology:
token-sharded indexer scan (cuts 6.488 GB to 2.163 GB of total work), expert
weight residency across steps (33.462 GB of the 70.878 GB total), or MTP
acceptance (the MTP block alone is 4.0 GB of the 70.9 GB total). Those are other
lanes' work; they are named here only because the floor argument bounds them.

## 10. Reproduce

```
cd work/e06
taskset -c 2 python3 e06_run.py          # full report
taskset -c 2 python3 test_e06.py         # controls; exits 0 on success
```

Inputs (read-only, no payloads):

```
3221b7d58b504dac6e2761ea38259f5373edddf5edf35be4f7c6245cc1b7fc65  public/params.json
54cc5c5388dfa8d5158bfc20f8a57fdb749169324e895fe85351d5fa1107130f  public/consolidated.safetensors.index.json
1defad36b5c6fb41d10c09c6f6879525d2511f90ba4901729d8aa52b764a502a  public/flash/consolidated-00001-header.bin
```

Artifacts (`work/e06/`, 1,745 LOC of Python):

```
a46228f8d15f3a0682477e9bc342b6f1f67f780518a14c89b7a25d792aab41f8  e06_inventory.py
563321dc4c0983feb1f73561dbac99f45295ec28a6316aa0a1f7257a1d33bb80  e06_solver.py
97f71dab99206f6b7a0ac6d11b1f548d3a09e08a2d78328e9615b2d56e9a7098  e06_layouts.py
92e12c3fd7ed4d326bcd02446adf6af6876de8bfbbc2a09a9e245da1746f6826  e06_verify.py
b437c829431a5231beb20aea211ddc0ddca5c355c45354f063de4464ea5d0a8e  e06_run.py
ab5fdd659e505a1f2aa95f19ce85959d214682b50622733cff58e1d2ba6a9466  test_e06.py
```

## 11. Public research (unauthenticated GET, primary only)

1. **vLLM API docs, `vllm.models.deepseek_v41.attention`** —
   https://docs.vllm.ai/en/v0.34.0/api/vllm/models/deepseek_v41/attention/
   (vLLM v0.34.0 docs). Mechanism: the paged indexer K row width is
   `index_head_dim + index_head_dim // 128 * 4`, with the source note
   "FP8 indexer cache uses the same layout as V3.2: head_dim bytes = 128 fp8 +
   4 fp32 scale = 132"; the MXFP4 variant is
   `index_head_dim // 2 + index_head_dim // 32` = 68. Relevance: this is the
   indexer row the task forbids assuming as 128 B. Limitation: DeepSeek, not
   ML5. Experiment: `ROW_MODELS['fp8_f32scale128'].indexer_row_bytes(128)`
   returns 132 and is asserted in `test_e06.py` [2].
2. **vLLM blog, "DeepSeek-V3.2-Exp in vLLM"** (2025-09-29) —
   https://vllm.ai/blog/2025-09-29-deepseek-v3-2 . Mechanism: the fp8 KV record
   is 512 fp8 values + 16 bytes of 4 `float32` scale factors, one per 128
   values, plus an unquantised RoPE tail; the indexer K cache is stored
   per block with values first and scales after. Relevance: fixes the scale
   granularity (128) and the scale width (fp32). Limitation: MLA, so the RoPE
   tail does not apply to ML5 (`params.nope == "nope"`). Experiment: the
   528 B attention row in section 2.
3. **vLLM API docs, `vllm.v1.attention.backends.mla.flashmla_sparse`** —
   https://docs.vllm.ai/en/v0.29.0/api/vllm/v1/attention/backends/mla/flashmla_sparse/
   (v0.29.0). Mechanism: repeats the "FP8 with scale" record layout and states
   that DCP for FlashMLA sparse requires an `fp8_ds_mla` cache. Relevance:
   corroborates the 128-element scale block from a second primary source, and
   shows that decode-context parallel exists for this *cache format* even
   though SGLang's Nemotron Shortcut rejects it.
4. **arXiv 2611.28625, "IndexerStage"** — https://arxiv.org/pdf/2611.28625 .
   Mechanism: "Each entry contains a 128-byte FP8 vector and a 4-byte scale. A
   page stores 64 vectors followed by their scales, totaling 8,448 bytes."
   Relevance: an independent measurement of the same 132 B row, and evidence
   that the indexer K state is the object worth staging. Limitation: a
   DeepSeek-V3.2 serving study, not ML5.
5. **arXiv 2612.31652, "CertK"** — https://arxiv.org/pdf/2612.31652 .
   Mechanism: DCP shards the cache by token position (`interleaved64`,
   round-robin 64-token blocks); at decode "the indexer gets only 8,192
   multiply-accumulate operations per 132 bytes read from the FP8 key cache".
   Relevance: quantifies why the indexer scan is the context-linear term and
   why token-sharding it is the next lever; also the source of the
   distributed-top-k difficulty that makes it custom work. Limitation: does
   not evaluate a 3-rank unified-memory cluster.
6. **vLLM docs, "Quantized KV Cache"** —
   https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/ .
   Mechanism: `fp8_ds_mla` is a packed uint8 block-scaled format, and
   `--kv-cache-dtype-per-layer` can set it per layer. Relevance: the format
   name the ML5 README uses by default (`reference-readme.txt:213`).
   Limitation: describes DeepSeek MLA layers, not ML5's sparse MQA.

## 12. Limitations of this study

* L1/L2 only. No L3 host prototype, no L4 component, no L5 model. Nothing here
  qualifies as a sustained lossless improvement.
* The cost model is a byte model. It cannot see kernel efficiency, RDMA
  latency, NUMA placement on unified memory, or whether three micro-batches
  really overlap in a pipeline. The "sum of stages" fallback is reported in
  PLAN.md section 5 but not costed, because it depends on the engine's
  scheduler.
* Expert reads use a closed-form expectation over uniform routing. Real
  routing is biased (`use_load_balancing_bias`), so the true distinct-expert
  count is lower and the true floor is lower; the ratio conclusions are
  unaffected because every layout uses the same expectation.
* The solver searches pipeline cuts exhaustively but only evaluates four
  non-pipeline families. A mixed layout (some blocks whole, some EP) is not
  searched; the EP-with-pipelined-trunk result bounds it, because any block
  that is EP forces all three ranks to be present at that block.
* `test_e06.py` mutates placements, not the checkpoint. It proves the checker
  discriminates; it does not prove the checkpoint is what the headers say.
