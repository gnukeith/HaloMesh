# E01 report — Mistral 5 Flash (422B-A24B): real inventory, per-step traffic, 3-rank placement

[Local workflow details omitted.]
no targets, no engine edits, no commits.

## Command and artifacts

```
taskset -c 14 python3 work/e01/ml5_account.py \
  /tmp/hm-delivery-study.CoKUaGGX/review/cycle/public --json work/e01/out.json
taskset -c 14 python3 work/e01/decode_floor.py work/e01/out.json --node-gbs 180
```

| artifact | sha256 |
| --- | --- |
| `work/e01/ml5_account.py` | `b4eb78026265870b4c922b3a3e2fcbafe79622c658a1e4b6e0c5e6386421cc34` |
| `work/e01/decode_floor.py` | `0e12bd0e7a129cd22f0dcb8821308286a3f4bab0c3ec5c3aa1d3933c06392caa` |
| `work/e01/out.json` | `940a0adb500e969d7f1be996ec1c0d627240d4ae86d74f29771b9ef177728879` |
| `work/e01/run.log` | `0a364915b892044a6027ba939f27ea6e851f45e15632be6fcadd40cd5145db21` (19/19 invariants PASS, exit 0) |
| `work/e01/floor.log` | bandwidth-conditioned table |
| `work/e01/PLAN.md` | plan written before the tool |

Inputs read: the 13 `cycle/public/flash/*-header.bin` safetensors headers,
`consolidated.safetensors.index.json`, `params.json`, the official
implementation text (`official-*.txt`, `sglang-*.txt`, `vllm-*.txt`,
`reference-readme.txt`), and `../reference-wave8` / `../reference-v8` kernels.
Not read: `cycle/public/gguf`, `ds-stock-model.safetensors.index.json`, any
patch or review file in `review/`, and the `a62`/`d57` directories. One
transparency note: a directory listing surfaced `ds-stock-config.json` and I
[Local workflow details omitted.]
excluded from every number below.

## 0. The finding that frames everything else

**The supplied engine targets a different architecture than this checkpoint.**
`reference-wave8/kernels/runtime/src/runtime_internal.hpp` hardcodes
`kHidden 5120, kVocab 129280, kLayers 40, kHeads 64, kHeadDim 512,
kExperts 384, kTopK 6, kMoeInter 2304, kEngramLayers {1,14}, kMtpExperts 128`,
and `loader.cpp::resolve_layout()` is a name-and-shape-exact switch that returns
`false` for any other tensor name. Those constants match `ds-stock-config.json`
exactly and do not match `params.json` (`dim 5632, n_layers 92, 512 experts,
top-10, expert_hidden_dim 7168, expert_latent_dim 1536`).

So: the engine as supplied cannot load this checkpoint, and **no number in this
report describes the running system**. Everything below is a placement study
for a future target. That is a dependency for A01/B01/C01/D01/F01, not
something I can resolve inside this lane.

## 1. What is actually in the checkpoint

| quantity | value |
| --- | --- |
| tensors | 77,432 |
| bytes | 258,257,436,246 (240.521 GiB) |
| index `metadata.total_size` | 258,257,436,246 — **exact match** |
| shards | 13, 18.30–19.999 GB each |
| logical weight parameters | 435,472,274,731 |
| UE8M0 scale elements (not parameters) | 13,035,896,832 |

By dtype: `U8` 221,610,246,144 (85.8 %) is packed MXFP4 expert weights plus
their UE8M0 scales; `BF16` 36,647,114,326 (14.2 %) is the entire trunk;
`F32` 75,776 is exactly the 37 `router_biases` vectors.

**There is not one `qscale_weight` tensor in the checkpoint.** The trunk is
plain BF16 with no block scales. The upstream README's auto-detected method name
(`mistral_bf16_mxfp4_mxfp8_routed_experts`) does not correspond to anything in
these 13 headers, and the vLLM code path that consumes `qscale_weight`
(`quantize_weight_to_mxfp8`) has nothing to consume here.

By role (bytes / logical params):

| role | tensors | bytes | params |
| --- | --- | --- | --- |
| routed expert weights (MXFP4, packed) | 37,888 | 208,574,349,312 | 417,148,698,624 |
| routed expert UE8M0 scales | 37,888 | 13,035,896,832 | — |
| GDP mixer | 520 | 15,075,948,800 | 7,537,974,400 |
| shared expert (BF16) | 74 | 5,974,786,048 | 2,987,393,024 |
| vision encoder | 276 | 3,394,281,472 | 1,697,140,736 |
| output head | 1 | 2,952,790,016 | 1,476,395,008 |
| token embedding | 1 | 2,952,790,016 | 1,476,395,008 |
| sparse MQA mixer | 52 | 2,474,115,072 | 1,237,057,536 |
| dense FFN | 8 | 2,030,043,136 | 1,015,021,568 |
| latent projections + latent norm | 111 | 1,280,424,960 | 640,212,480 |
| router (gate + F32 biases) | 74 | 213,460,992 | 106,711,552 |
| indexer | 91 | 170,160,640 | 85,080,320 |
| MTP top-level | 4 | 126,911,488 | 63,455,744 |
| norms + connection logits + readout | 444 | 1,477,462 | 738,731 |

An expert has **two** matrices, not three: `w1 [7168, 1536]` and
`w2 [1536, 7168]` logical, packed to `U8 [7168, 768]` and `[1536, 3584]`, with
`UE8M0` scales `[7168, 48]` and `[1536, 224]`. That matches
`ckpt_names=("w1", "w2", None)` and the clamped squared-ReLU activation
(`ffn_type: squared_relu`) — there is no gate matrix. One expert is exactly
**11,698,176 bytes** (11.16 MiB).

## 2. "422B" and "24B active" against the inventory

| definition | parameters |
| --- | --- |
| every weight tensor in the checkpoint | 435,472,274,731 |
| minus the MTP draft block (`mtp_layers.0.*`) | 423,995,343,915 |
| minus MTP block and `mtp_top` | 423,931,888,171 |
| **minus MTP and the vision encoder** | **422,234,747,435** |

So the advertised **422B is the text trunk only**: it excludes the 11.48 B MTP
draft block, 63.5 M of MTP top-level tensors and the 1.70 B Pixtral vision
encoder. The checkpoint itself is 435.47 B logical parameters in 258.26 GB.
The "422B" name is therefore not a byte budget and not the whole file.

"24B active" does not reproduce under any single obvious definition:

| definition | parameters |
| --- | --- |
| 52 executed blocks' trunk | 13,407,547,947 |
| + 10 experts × 36 MoE layers | 21,334,782,507 |
| + one embedding row + output head | 22,811,183,147 |
| + MTP block and its 10 experts | 23,234,025,771 |
| + vision encoder | 24,931,166,507 |

The defensible definitions land at 21.3 B, 22.8 B or 23.2 B. I record "24B
active" as **unverified advertising**, not as a measured quantity.

## 3. Layer exceptions — the trap in `n_layers: 92`

`params.json` says `n_layers: 92`, and `hybrid_layer_pattern` has exactly 92
characters: 40 `M`, 36 `E`, 12 `*`, 4 `-`. But those 92 entries are
**sublayers**, not layers:

- `M` = GDP (gated-delta / mamba2) mixer sublayer, `*` = DSA sparse-MQA mixer
  sublayer, `E` = latent-MoE FFN sublayer, `-` = dense FFN sublayer.
- Only **56** `layers.N` groups exist in the checkpoint, and they collapse to
  **52 executed blocks**: 12 sparse-MQA+MoE, 24 GDP+MoE, 12 GDP-only, 4
  GDP+dense.
- All **36 `E` sublayers own zero tensors.** Their MoE weights are stored under
  the *preceding* mixer's index. Proof from the data: `layers.9` carries MoE
  tensors and `layers.11` does not, because sublayer 10 is an `E` and sublayer
  12 is a `*`.
- The 4 dense FFN sublayers (1, 3, 89, 91) are stored as their own groups and
  share a block with the preceding GDP mixer, so blocks **0, 1, 50, 51** are the
  only blocks that receive two checkpoint groups.
- This is exactly the `sublayer_blocks[]` indirection in
  `map_ml5_weight_name()` (`official-model.txt:291-301`): a checkpoint
  `layers.N.*` tensor is loaded into `model.layers.{sublayer_blocks[N]}`.

Per forward pass, 92 sublayers execute (52 mixers + 40 FFNs) over 52 parameter
sets. Anyone who sizes this model as "92 layers" over-counts the trunk by
~77 %; anyone who counts 56 groups over-counts by 4 dense FFNs.

## 4. Static parameters vs resident memory vs actual traffic

These three are different numbers and must not be mixed.

**Static (on disk, exact):** 258,257,436,246 B.

**Traffic per decode step** (every executed weight is read once; only the
routed experts are batch-amortizable):

| item | bytes | note |
| --- | --- | --- |
| trunk, 52 blocks, no MTP | 26,815,121,488 (24.97 GiB) | fixed, independent of batch |
| output head, one logits pass | 2,952,790,016 (2.75 GiB) | full vocab read regardless of batch |
| embedding | 11,264 per token | one row |
| one routed expert | 11,698,176 | w1 + w2 + 2 scales |
| experts per token, no sharing | 4,211,343,360 | 10 × 36 layers × 11.70 MB |
| vision encoder | 3,394,281,472 | not in the decode path |
| MTP, per draft step, fixed | 3,484,997,126 | MTP block non-expert + `mtp_top` + head |

Distinct experts per layer under uniform independent top-10 routing (a model,
not a measurement — real routing carries a load-balancing bias):

| batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| expected distinct / 512 | 10.0 | 19.8 | 38.8 | 74.7 | 138.6 | 239.6 | 367.1 | 471.0 | 508.7 |
| cluster GB/step | 33.98 | 38.11 | 46.13 | 61.24 | 88.12 | 130.69 | 184.37 | 228.12 | 244.01 |
| GB/token | 33.98 | 19.05 | 11.53 | 7.66 | 5.51 | 4.08 | 2.88 | 1.78 | 0.95 |

Deterministic bounds on the union are `[10, min(512, 10·B)]`; the upper bound at
B=8 is 80 experts, i.e. 63.46 GB/step. Routing skew is the single largest
unknown in this table.

**KV traffic is negligible next to weight traffic.** With a full indexer scan
of 409,600 keys per layer, KV read per step is 629,145,600 B (indexer) plus
12,582,912 B per token (sparse gather of top-2048), i.e. **0.73 GB at B=8
against 61.24 GB of weights — about 1.2 %**. KV is a *memory* problem here, not
a *traffic* problem. (The indexer scan assumes every key is scored each step; a
blocked candidate scheme would lower it and is not in my inputs.)

**MTP makes the step worse, not better, in bytes.** Depth 3 with one repeated
MTP block means 3 extra passes, each re-reading 532 MB of MTP non-expert weights
plus the 2.95 GB head: **+10.45 GB per step** before any draft-token expert
reads. Speculative decoding only pays if the acceptance rate is high enough to
amortize that.

## 5. Per-session KV, recurrent state and scratch at 409,600 tokens

KV per token: 12 sparse-MQA layers × (256 K + 256 V) = 6,144 B at fp8
(`dsa.fp8_kv_cache: true`), plus 12 indexer layers × 128 B = 1,536 B
(`fp8_indexer: true`) = **7,680 B/token**.

| sessions | KV fp8 | + MTP KV | KV if bf16 | recurrent bf16 | recurrent fp32 |
| --- | --- | --- | --- | --- | --- |
| 1 | 3,145,728,000 (3.000 GiB) | 3,617,587,200 | 5,662,310,400 | 32,972,800 | 65,945,600 |
| 2 | 6,291,456,000 | 7,235,174,400 | 11,324,620,800 | 65,945,600 | 131,891,200 |
| 4 | 12,582,912,000 | 14,470,348,800 | 22,649,241,600 | 131,891,200 | 263,782,400 |
| 8 | 25,165,824,000 (23.44 GiB) | 28,940,697,600 | 45,298,483,200 | 263,782,400 | 527,564,800 |

MTP KV is BF16 because `mtp.dsa.fp8_kv_cache` is `false` while the trunk's is
`true`; that asymmetry is worth confirming before anyone sizes an MTP cache.

Recurrent state is per sequence and independent of length: 40 GDP layers ×
(40 heads × 64 × 128 + 3 × 28,160 conv) = 16,486,400 elements, i.e. 32.97 MB
(bf16) or 65.95 MB (fp32). The exact `state_shape()` / `state_dtype()` live in
`gdp.py`, which is **not** in my inputs, so this is a derived range, not a
quoted number. With speculative depth 3 the state may need a rollback copy
(vLLM passes `num_speculative_tokens` into `state_shape`), which would multiply
it by up to 4 — also unknown.

Scratch: `topk_indices_buffer` = `max_batched_tokens × 2048 × 4` =
67,108,864 B (64 MiB) at 8192 tokens; wide residual 33,792 B/token (3 streams ×
5632 × bf16); fp32 logits 1,048,576 B/token (`unemb_logits_in_fp32: true`);
router logits 2,048 B/token; GDP `in_proj` output 61,840 B/token.

## 6. Exact three-rank partition proposal (native formats preserved)

Plan A — tensor parallel across 3 ranks, uneven but 32-aligned wherever a scale
tensor exists, no re-quantization, no format change, byte ranges only.

| class | rule | ranks |
| --- | --- | --- |
| routed experts | shard the intermediate dim | 7168 → 2400 / 2400 / 2368 (scale rows 75/75/74) |
| GDP mixer | per householder slot, by head | 40 heads → 14 / 13 / 13 |
| sparse MQA | by query head | 32 heads → 11 / 11 / 10 |
| MQA `wk`, `wv` | replicated | `n_kv_heads = 1`, cannot split a single head |
| shared expert, dense FFN | column/row on the intermediate dim | 7168 → 2400/2400/2368; 22528 → 7520/7520/7488 |
| embedding, head | vocab rows | 262,144 → 87,382 / 87,381 / 87,381 |
| norms, connection logits, router, latent projections, indexer | replicated | 1,740,497,238 B per rank |

Result, exact:

| rank | static weights | of which replicated |
| --- | --- | --- |
| 0 | 87,862,045,074 (81.83 GiB) | 1,740,497,238 |
| 1 | 87,485,123,576 (81.48 GiB) | 1,740,497,238 |
| 2 | 86,391,262,072 (80.46 GiB) | 1,740,497,238 |

Static imbalance 1.0170×; per-step traffic imbalance at B=8 1.0290×
(21.87 / 21.49 / 21.25 GB). The three ranks sum to the checkpoint total plus
2 × the replicated bytes, which the tool checks as an invariant.

**Legality warning — this is the real portability blocker.** The reference
implementations do not support TP=3 here:

- `sglang-nemotron_shortcut.txt:361-374` (`shard_gdp_rows`) computes
  `shard = per_slot // size` and slices `rank * shard`. For `wq`
  (`per_slot = 5120`) at size 3 that is 1706 rows per rank, 5118 total, so it
  **silently drops 2 rows**; `NemotronShortcutGDPMixer` also sets
  `num_heads = gdp_num_heads // tp_size = 13`, i.e. 39 of 40 heads. 40 % 3 = 1.
- The sparse-MQA file is not in my inputs, but the standard vLLM QKV
  column-parallel path divides heads by `tp_size`, and 32 % 3 = 2.

So Plan A is byte-exact but needs a **new uneven-head shard path** in any port.
Without it, TP=3 corrupts the GDP and MQA mixers rather than failing loudly.
That is a fail-fast requirement, not a tuning item.

**Placement verdict.** Rank 0 resident, weights + KV only (no scratch, no OS,
no RDMA buffers, no recurrent state):

| sessions | weights + fp8 KV | + MTP KV |
| --- | --- | --- |
| 1 | 84.76 GiB | 85.20 GiB |
| 2 | 87.69 GiB | 88.57 GiB |
| 4 | 93.55 GiB | 95.30 GiB |
| 8 | 105.27 GiB | 108.78 GiB |

Add 0.49 GiB of fp32 recurrent state at 8 sessions and 64 MiB+ of scratch. A
128 GiB unified-memory node leaves roughly 19 GiB of headroom at 8 sessions; a
96 GiB node cannot host 8 sessions at all. For contrast, the supplied engine
budgets `HM_KV_PAGE_SLOTS 37701 × HM_KV_PAGE_BYTES 113920` ≈ **4 GiB of KV in
total** — this workload is ~6× outside that budget before weights are even
counted.

Option B, flagged but not costed in full: shard the MQA K/V cache along
`head_dim` (256 → 86/85/85) and all-reduce the score vector. That would cut the
23.44 GiB 8-session KV to ~7.8 GiB per rank, at the price of 12 extra RDMA
all-reduces per step. It changes the attention kernel shape, so it belongs to
A01/D01, not here.

## 7. Decode floor (L1 arithmetic, unmeasured bandwidth)

A lockstep 3-rank step ends when the slowest rank ends, so
`step = max(rank bytes) / per-node bandwidth`. At an **unmeasured placeholder**
of 180 GB/s per node:

| batch | cluster GB/step | max rank GB | ms/step | agg tok/s | each tok/s |
| --- | --- | --- | --- | --- | --- |
| 1 | 33.98 | 12.74 | 70.8 | 14.1 | 14.13 |
| 8 | 61.24 | 21.87 | 121.5 | 65.9 | 8.23 |
| 32 | 130.69 | 45.12 | 250.7 | 127.7 | 3.99 |
| 256 | 244.01 | 83.06 | 461.4 | 554.8 | 2.17 |

- 8 sessions at 40 tok/s each needs **875 GB/s per node = 4.86×** the placeholder.
- Solo 100 tok/s needs **1274 GB/s per node = 7.08×**.
- Even at B=256 the floor is 0.95 GB/token, and 29.77 GB of every step is fixed
  trunk + head that no batch can amortize.

This models no latency, no RDMA, no compute, no cache reuse and no kernel
efficiency, so it is an upper bound on speed, not a prediction. It is L1. But
the gap is large enough that the conclusion is robust to a 2× error in the
bandwidth placeholder: **on 3 unified-memory ranks, this checkpoint's decode is
weight-bandwidth-bound roughly 5–7× short of the program's 100/40 tok/s
targets, and the shortfall is dominated by the 24.97 GiB BF16 trunk, which
cannot be reduced without changing the native format.**

## 8. Invariants (19/19 pass) and negative control

Passing: byte sum equals `metadata.total_size`; every header tensor is in the
index with the same shard and vice versa; per-shard ranges contiguous,
non-overlapping and size-exact; zero `qscale` tensors; packed expert shapes are
exactly half the logical shapes; scale widths are `logical_cols/32`; trunk
experts are 36×512×2 and MTP experts 1×512×2; 37 F32 router biases; 56 trunk
groups collapse to 52 blocks with exactly 4 two-group blocks; 92 executed
sublayers; pattern counts M40/E36/*12/-4; every tensor classified; every tensor
placed; per-rank bytes sum to total + 2×replicated; one expert is exactly
11,698,176 B; the GDP head split is identical across every GDP tensor.

Negative control — six wrong inventories, each rejected by the tool:

| wrong claim | rejected by |
| --- | --- |
| 422B × 2 B = 844 GB | byte sum is 258,257,436,246 |
| all-MXFP4, 422B × 0.5 B = 211 GB | 0 qscale tensors; 1,619 BF16 tensors |
| 92 weight-bearing layers | 36 of 92 sublayers own zero tensors |
| 3 matrices per expert | 36,864 trunk expert tensors, not 55,296 |
| tied embeddings | both `tok_embeddings` and `output.weight` present, 2,952,790,016 B each |
| MXFP8 trunk with scales | 0 qscale tensors in 77,432 |

## 9. Unknowns and dependencies

1. `gdp.py` is not in my inputs: exact recurrent state shape and dtype, and
   whether speculative depth 3 adds a rollback copy.
2. `sparse_mqa.py` and `indexer.py` are not in my inputs: whether the MQA and
   indexer paths can shard legally at TP=3, and whether the indexer scans all
   keys or a blocked candidate set.
3. Real routing skew, hence the real distinct-expert count per layer per batch.
   This is the only number in section 4 that a measurement could move a lot.
4. Achievable per-node read bandwidth. 180 GB/s is a placeholder I chose to
   make the arithmetic concrete; nothing in my inputs measures it.
5. Whether the intended serving stack reads `output.weight` once per step or
   once per MTP draft token. Both are reported (2.95 GB vs 3 × 2.95 GB).
6. Whether the MTP block keeps a full-length KV cache. It has its own indexer
   and `fp8_kv_cache: false`, which suggests yes; no cache policy is in my
   inputs.
7. The engine/checkpoint mismatch in section 0. Until that is resolved, this
   lane's numbers describe a model the cluster is not running.

## 10. What I did not do

No engine edits, no builds, no tests of the reference code, no weight data
[Local workflow details omitted.]
implementations were read as text only and never executed. All arithmetic is
integer and exact; the only floating point is in the union-of-experts model and
the bandwidth conversion, both explicitly labelled.