# Independent baseline derived before opening cycle/e06

## Inputs and checksums
- `cycle/public/params.json` SHA-256 `3221b7d58b504dac6e2761ea38259f5373edddf5edf35be4f7c6245cc1b7fc65`.
- `cycle/public/consolidated.safetensors.index.json` SHA-256 `54cc5c5388dfa8d5158bfc20f8a57fdb749169324e895fe85351d5fa1107130f`.
- `brief.md` SHA-256 `190ce806f8e78e5a86106e0baa5f017d893f2aef874fb41b0f2b59e9b4b03681`.
- No weight files were read. The index supplies tensor names, shard assignments, and `metadata.total_size` only; shapes are derived from `params.json` and public architecture extracts.

## Executable inventory
`work/d91/independent_inventory.py` classifies all 77,432 indexed tensors and asserts exact equality with `metadata.total_size = 258,257,436,246` bytes (`240.52098 GiB`). Output is saved in `work/d91/independent_inventory.json`.

Verified counts:
- 56 checkpoint layer groups: 40 GDP attention groups, 12 DSA attention groups, 36 MoE groups, 4 dense-FFN groups. Of the 36 MoE groups, 12 are DSA+MoE and 24 are GDP+MoE.
- 512 routed experts per MoE group; 10 active per token plus one shared expert.
- 13 shards (`consolidated-00001-of-00013.safetensors` through `00013`).
- Vision tower: 30 layers, 3,394,281,472 bytes (`3.16098 GiB`).
- MTP payload: one repeated DSA+MoE layer plus projection and norms, 6,521,661,952 bytes (`6.07377 GiB`), including 512 packed routed experts. This is the draft payload in the checkpoint; whether all three ranks must hold it is a runtime placement decision, not a free omission.

## Exact native weight bytes by class (GiB)
| Class | Bytes | GiB |
|---|---:|---:|
| Base routed experts (36 layers) | 215,620,780,032 | 200.8125 |
| MTP routed experts (1 layer) | 5,989,466,112 | 5.5781 |
| Embeddings + untied LM head | 5,905,580,032 | 5.5000 |
| Shared experts (36 layers) | 5,813,305,344 | 5.4141 |
| GDP attention mixers (40 layers) | 15,075,948,800 | 14.0405 |
| DSA attention + indexers (12 layers) | 2,440,869,888 | 2.2732 |
| Dense FFN (4 layers) | 2,030,043,136 | 1.8906 |
| MoE latent projections/gates (36 layers) | 1,453,510,656 | 1.3537 |
| MTP non-expert payload | 532,195,840 | 0.4956 |
| Vision tower | 3,394,281,472 | 3.1610 |
| Residual logits, norms, router biases | small | <0.01 |

Per-layer facts:
- One MoE layer's routed experts: `5,989,466,112` bytes (`5.578125 GiB`): `w1` `[512,7168,768]` uint8, `w1_scale` `[512,7168,48]` uint8, `w2` `[512,1536,3584]` uint8, `w2_scale` `[512,1536,224]` uint8.
- One GDP attention group: `376,898,720` bytes average (including its 40-head projections and convolution weights).
- One DSA attention group including indexer: `203,405,824` bytes average (12 layers).
- One MoE non-expert group: `201,856,000` bytes average (gate, router bias, latent down/up/norm, shared experts).
- One dense FFN group: `507,510,784` bytes.

Checkpoint dtype finding from exact byte reconciliation:
- The 8,278-byte difference between first-order FP32 vectors and total_size is exactly `80 tensors * 40 elements * 2 bytes` for `attention.decay.A_log`/`dt_bias` plus `313 tensors * 3 elements * 2 bytes` for residual/connection logits. The stored checkpoint bytes are therefore 2-byte elements for those vectors/logits; public runtime code may promote them to FP32 after loading. Router biases remain 4-byte FP32 (`36 * 512 * 4` bytes), and all non-expert matrices/norms are 2-byte BF16. Any layout that allocates FP32 for stored BF16 vectors is overcounting weights, while any layout that writes them as 2-byte but runs FP32 must budget the promoted runtime buffers separately.

## Ideal placement and alignment facts
- Aggregate native bytes = `258,257,436,246` (`240.52098 GiB`).
- Continuous 3-way split lower bound, before any state/workspace/replication: `ceil(total/3) = 86,085,812,082` bytes (`80.17366 GiB`) per rank.
- Exact 3-way indivisibility exists at every major axis:
  - 512 experts per MoE layer: `512 = 3*171 + 2`; expert-parallel placement gives 171/171/170 experts. MTP adds another 512.
  - Vocab 262,144 rows: 32-row blocks = 8,192, `8192 = 3*2731 - 1`, so 2731/2731/2730 blocks (87,392/87,392/87,360 rows) if vocab is split at 32-row granularity; exact 3-way row split is impossible.
  - Hidden 5,632: 128-dim blocks = 44; 44 mod 3 = 2, so 15/15/14 blocks (1,920/1,920/1,792 elements).
  - Shared-expert intermediate 7,168: 128-row blocks = 56; 56 mod 3 = 2, so 19/19/18 blocks (2,432/2,432/2,304 rows).
  - Dense FFN intermediate 22,528: 128-row blocks = 176; 176 mod 3 = 2, so 59/59/58 blocks (7,552/7,552/7,424 rows).
  - DSA query heads: 32 heads -> 11/11/10 heads (2,816/2,816/2,560 query rows). GDP has 40 heads -> 14/13/13 (or 14/14/12 depending on grouping), and 3 Householder slots complicate row sharding: rows are `[z, 3*V, 3*K, Q, 3*B, a]`.
- Any scheme that replicates embeddings/head, shared experts, router/gates, attention KV head, or the full MTP payload must add those bytes to every rank. Replicating the MTP payload alone adds `6.07377 GiB` per rank; replicating both embedding and head adds `5.50 GiB` per rank.

## State and traffic assumptions from params and published model code
These are lower-bound accounting assumptions, not hardware measurements.
- DSA attention has `n_kv_heads=1`, `head_dim=256`, separate `wk` and `wv` projections, `fp8_kv_cache=true`, and 12 base DSA layers. The repeated MTP layer adds a 13th DSA+MoE layer with its own `wk/wv` and indexer. Even under exact FP8 KV, K+V is 512 bytes per token per DSA layer before block scales. For 409,600 tokens and 8 independent sessions, 13 layers:
  - `409,600 * 512 * 13 * 8 = 21,810,380,800` bytes (`20.3125 GiB`) before scales. BF16 KV would be double (`40.625 GiB`). This is a floor if all 13 layers' KV must persist for all eight independent 409,600-token histories. If MTP cache is bounded/shorter, subtract its share (`1.5625 GiB` for 8 sessions at FP8).
- Indexer keys: 8 heads * 128 dims is per query, but key vector is 128 values per token per DSA layer; `fp8_indexer=true`. At minimum 128 FP8 bytes plus 4 scale bytes per token per layer, 13 layers and 8 sessions is about `5.62 GB` (`5.23 GiB`); BF16 would be larger. The MTP indexer is a separate weight set, so sharing its cache with the target indexer is not automatic.
- GDP recurrent state: 40 GDP layers, `n_qk_heads=40`, `qk_head_dim=128`, `v_head_dim=64`, `conv_kernel_size=4`, `num_householder=3`. The convolution width per layer is `3*2560 + 4*5120 = 28,160`; `(kernel-1)` history alone is 84,480 values/layer. A GatedDelta-style recurrent matrix is at least `40*128*64 = 327,680` values/layer. Even one BF16 recurrent matrix per layer for 8 sessions is ~`209.7 MiB` aggregate; FP32 is ~`419.4 MiB`; if each of 3 Householder slots carries an independent state, multiply by 3. Per-session prefix state is therefore meaningful at 409,600 tokens, though much smaller than KV.
- Wide residual state: 3 streams * 5,632 hidden values = 16,896 values per active token; BF16 is 33,792 bytes/token. Chunked prefill workspaces scale with chunk/row count, not just batch 1.
- Active weight-read floor per decoded target token (hypothetical, ideal no cache/speculation): 10 of 512 routed experts in 36 MoE layers = `36*10*11,698,176 = 4,211,343,360` bytes; shared experts 5,813,305,344 bytes; latent/gates ~1.45 GB; attention trunk ~17.3 GB; dense FFN 2.03 GB; untied LM head 2.95 GB. Total is order 33 GB per token before attention KV/indexer reads, and without counting MTP draft passes or verification. Exact sum depends on how much of the LM head each rank reads. This is a cluster-wide active-byte floor, not a per-rank guarantee.
- Worst-case routing: with expert-parallel placement, one token can select 10 experts all owned by the same rank (all 10 active experts are in that rank's 171-expert subset). With eight sessions and speculative verification (multiple token rows per step), a rank can be forced to read its full per-token active share while peers idle, or worse, serialize through one rank's memory. Average 10/3 experts/rank does not bound the slowest stream or worst-case step. Tensor-parallel expert shards avoid that imbalance only if the reduction and shard alignment are correctly budgeted.
- Collectives per token if attention/GDP/FFN/MoE are tensor-parallel: 92 sublayer output all-reduces of 5,632 BF16 values (plus 36 latent all-reduces of 1,536 values), before pipeline bubbles. MTP draft passes and target verification add repeated layer/collective latency. No hardware time is claimed here.

## Open questions to test against E06
1. Does E06's layout place all 512 experts and both MTP expert sets without assuming 3-way divisibility that does not exist, and does it count scales and 128/32 alignment?
2. Does it charge all 13 DSA layers' KV/indexer state for eight independent 409,600-token sessions, or does it assume shared prefixes/MTP cache omission?
3. Does it count host workspaces, graph/scratch buffers, prefix/snapshot storage, and FP32 promotion of BF16-stored vectors/logits?
4. Does its traffic and lower-bound model use worst-case routed rank traffic, the full active trunk read, untied LM head, and pipeline/collective bubbles rather than average bytes or simulated counts?
5. Does it distinguish physical feasibility from current `reference-v8/kernels` support and from hypothetical bandwidth/cycle projections?
