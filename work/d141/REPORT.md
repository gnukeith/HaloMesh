# D141 REPORT — independent ML5 persistent cache geometry and corrected counts

Assignment: E independent challenger (no formal review), priority critical. Sole writable
destination `work/d141`; assigned core 2 lock; one job; no network, no model payload, no
[Local workflow details omitted.]
M = `e09/kernels/runtime/src/hm_ml5`, `compare-v1/me3`, common briefs and local skills.
Evidence level: **L1 math + L2 header/source reconciliation**. No timing, tok/s, prefill,
TTFT, parity, hardware or deployment claim.

## 0. First material disagreement to coordinator E

**me3's indexer cache shape is not unresolved: variant B (one 128-element key row per
token per active layer) matches the published model; variant A (8 heads x 128 = 1024)
is refuted.** The 8 is the indexer **query-head** count, not cached key rows.

Source evidence (all read in this session):

| fact | primary source |
|---|---|
| trunk n_heads=32, head_dim=256, n_kv_heads=1; dsa n_heads=8, head_dim=128, rope_head_dim=0, match_nope=true, fp8_indexer=true, fp8_kv_cache=true | `public/params.json:24-35` (and lines 4-7) |
| MTP n_layers=1, depth=3, dsa n_heads=8, head_dim=128, fp8_indexer=true, fp8_kv_cache=false | `public/params.json:77-97` |
| published `attention.indexer.wk.weight` = [128, 5632] (one 128-row key projection) | 13 flash headers, e.g. `layers.5.attention.indexer.wk.weight` in `public/flash/consolidated-00001-header.bin` |
| published `attention.indexer.wq_b.weight` = [1024, 5632] = 8 x 128 (query projection); `weights_proj` = [8, 5632]; `k_norm` = [128] | all 12 trunk DSA layers and `mtp_layers.0.*` in `public/flash/*` headers |
| GGUF text metadata: `block_count=52`, `attention.head_count=32`, `attention.head_count_kv` has 12 ones, `attention.key_length=256`, `attention.value_length=256`, `attention.indexer.head_count=8`, `attention.indexer.key_length=128`, `attention.indexer.top_k=2048` | `public/gguf/0` header |
| M declares `OP_MQA_WK/WV` OWN_REPLICATE (lines 402,404), `OP_IDX_WQ_B` OWN_ROW_SPLIT with shape `dsa_heads*dsa_head_dim` (409-411), `OP_IDX_WK` shape `dsa_head_dim x D` OWN_REPLICATE (412-414), `weights_proj` [dsa_heads, D] row-split (415-417), k_norm [dsa_head_dim] glue (418-419), MTP block identical (528-540) | `e09/kernels/runtime/src/hm_ml5/hm_ml5_loader.cpp` |
| indexer implementation family returns one `sdsa_index_q` and one `sdsa_index_k` per token (q_proj/k_proj both width `index_head_dim`); model doc says "single repeated MTP layer with sparse MQA attention and its own indexer" | `public/sglang-nemotron_shortcut.txt:457-483`, `public/sglang-mistral_large_5.txt:434-435` |
| Mistral weight mapper fuses `indexer.wk` (key) with `indexer.weights_proj` (8 head weights) | `public/sglang-mistral_large_5.txt:180-190`, `public/official-model.txt:1183-1189` |

Arithmetic consequence: indexer KV is `1 x 128 = 128` elements/token/layer, not
`8 x 128 = 1024`. At the corrected S=8, T=417,796 scenario this changes the per-rank
indexer term by `12 x (1024-128) + (1024-128) = 11,648` elements/token = **38,931,902,464
B/rank** between me3 variant A and variant B (me3's old T=410,154 figure was
38,219,790,336 B/rank).

What remains genuinely unresolved from the assigned snapshot: the **byte encoding** of
`fp8_ds_mla` (512/128 raw elements vs 528/132 including scale metadata, me3 REPORT §9
line 242). The only mention is `public/reference-readme.txt:213` (`fp8_ds_mla`,
`block_size=64`); no scale layout or scale tensor is published or defined in P or M.
Section 3 quantifies that unresolved delta separately.

## 1. Independent expected persistent cache geometry

Derived without executing upstream code, from `params.json`, all 13 safetensors headers,
`gguf/0` metadata, M's declared weight table, and model code text:

| property | dense KV (trunk + MTP) | indexer KV (trunk + MTP) |
|---|---|---|
| shape per token per active layer | K and V: 2 x 1 head x 256 = **512 elements** | one key row: 1 x **128 elements** |
| proof from projections | `attention.wk.weight` = [256,5632], `attention.wv.weight` = [256,5632] on all 12 DSA layers and `mtp_layers.0` | `indexer.wk.weight` = [128,5632], `indexer.k_norm` = [128]; `indexer.wq_b` = [1024,5632] = 8 query heads; `weights_proj` = [8,5632] |
| active layers (activation mask) | 12 trunk DSA sublayer positions `[5,12,19,26,33,40,47,56,63,70,77,84]` + 1 MTP layer = **13**; 40 GDP blocks have no dense/index KV (`kv_sharing=null`, `params.json:37`) | same **13** (all 12 DSA + MTP have indexer weights); `dsa.sharing` is `full` exactly at `*` positions, validated by M `hm_ml5_loader.cpp:953-970` |
| dtype | trunk fp8 (`fp8_kv_cache=true`; vLLM README default `fp8_ds_mla`); MTP dense bf16 (`mtp.dsa.fp8_kv_cache=false`) | trunk + MTP indexer fp8 (`fp8_indexer=true` both) |
| replication | one KV head on every TP rank: `num_kv_heads = max(1, config.num_key_value_heads // tp_size)` with comment "the one KV head is replicated" (`sglang-nemotron_shortcut.txt:392-396`); M declares wk/wv OWN_REPLICATE | M declares `indexer.wk` OWN_REPLICATE and k_norm/q_input_norm glue replicated; `wq_b`/`weights_proj` split query heads, not key rows. Each rank therefore builds the full key row -> replicated per rank unless an undeclared sequence sharding exists |
| activation/readout note | residual_in_fp32 absent from `params.json`; vLLM wrapper defaults False (`official-model.txt:700`), SGLang uses `config.residual_in_fp32` branch (`sglang-nemotron_shortcut.txt:1091-1092`). No cache activation function/quant granularity is declared in P/M (MistralLarge5Indexer body missing) | same |
| page geometry | attention block size = **64 tokens** (`reference-readme.txt:213`, `fp8_ds_mla`, `block_size=64`). Per-layer page bytes: raw layout dense trunk 32,768 B; scale hypothesis 33,792 B; MTP dense bf16 65,536 B | raw indexer page 8,192 B/layer; scale hypothesis 8,448 B/layer; whether indexer shares the attention page is not stated in P/M |
| hybrid page packing | `get_packed_hybrid_block_size(vllm_config, attn_page_size_1_token, mamba_page_size, alignment)` called at `official-model.txt:863-873`; implementation `packed_hybrid_block_size` imported at line 82 but **body absent** -> physical hybrid block layout and GDP-state page alignment **UNKNOWN** | same |

Cross-checks in the executable: 13 header-only shards, 77,432 tensors, 258,257,436,246
declared bytes, per-shard counts 6,090..2,862, dtypes BF16 1,619 / F32 37 / U8 75,776; 12
DSA sublayer positions equal pattern `*` and `dsa.sharing=full`; GGUF `head_count_kv`
ones at `[3,7,11,15,19,23,27,32,36,40,44,48]` (12 of 52 blocks); 40 GDP + 12 DSA = 52
GGUF blocks; 4 dense FFN blocks match pattern `-`; 0 published cache scale tensors.

## 2. Corrected counts

Speculative anchor derivation (only anchor convention present in P): Mistral MTP is
3-token (`reference-readme.txt:55`, `num_speculative_tokens: 3` at lines 182/199/215;
`params.json:79` depth=3). P's drafter docs define a speculative block as one anchor +
draft tokens (`drafters/dfly2-README.md:37` "Block size: 6 (one anchor token + 5 draft
tokens)"; `drafters/dspine2-README.md:76,96` B=8 drafts excludes anchor and uses
`--speculative-num-draft-tokens 9`; `drafters/dspine2-config.json:149-152`
`verify_num_draft_tokens: 9` with `sample_from_anchor: true`). Therefore required
speculative anchor rows per session = 1 + 3 = **4**. This matches me3's N=4
(`compare-v1/me3/REPORT.md:164`, `place.cpp:1360`); a Mistral-specific MTP row allocator
is not in P/M (missing evidence).

- `T = 409,600 input + 8,192 generation + 4 anchors = 417,796` positions/session;
- `S=8 -> 3,342,368 token-rows` (me3 old: T=410,154, rows=3,281,232).

Primary corrected per-rank cache (replicated on every rank; bytes):

| layout | trunk dense | trunk index | MTP dense | MTP index | total | GiB |
|---|---:|---:|---:|---:|---:|---:|
| **V0 `B_raw_params`** (expected shape; 1 B/fp8 elem; MTP dense bf16 per params) | 20,535,508,992 | 5,133,877,248 | 3,422,584,832 | 427,823,104 | **29,519,794,176** | 27.4925 |
| V1 `B_scale_params` (528/132 scale hypothesis; MTP dense bf16) | 21,177,243,648 | 5,294,310,912 | 3,422,584,832 | 441,192,576 | **30,335,331,968** | 28.2520 |
| V2 `B_scale_global_fp8` (528/132; MTP dense also fp8 528) | 21,177,243,648 | 5,294,310,912 | 1,764,770,304 | 441,192,576 | 28,677,517,440 | 26.7080 |
| V4 `B_raw_global_fp8` (raw; MTP dense also fp8 512) | 20,535,508,992 | 5,133,877,248 | 1,711,292,416 | 427,823,104 | 27,808,501,760 | 25.8987 |
| V3 `A_raw_params` (me3 variant A, refuted) | 20,535,508,992 | 41,071,017,984 | 3,422,584,832 | 3,422,584,832 | 68,451,696,640 | 63.7506 |

- V1 - V0 = `244 B/token/rank` = **815,537,792 B/rank** (2,446,613,376 B across 3 ranks);
  me3's old §9 delta 787,495,680 omitted the MTP indexer +4/16 B row
  (`244 x 8 x 410,154 = 800,620,608` at old T; also me3 compared only trunk).
- V0 new - me3 old V0 = `539,953,152 B/rank` due solely to generation headroom 550 -> 8192.
- Session sweep S=1,2,4,8 per rank (T=417,796):
  - V0: 3,689,974,272 / 7,379,948,544 / 14,759,897,088 / 29,519,794,176
  - V1: 3,791,916,496 / 7,583,832,992 / 15,167,665,984 / 30,335,331,968
  - V3: 8,556,462,080 / 17,112,924,160 / 34,225,848,320 / 68,451,696,640
- Rank sweep R=1,2,4,8 (S=8): per-rank V0/V1/V3 constant (replicated); cluster totals:
  - V0: 29,519,794,176 / 59,039,588,352 / 118,079,176,704 / 236,158,353,408
  - V1: 30,335,331,968 / 60,670,663,936 / 121,341,327,872 / 242,682,655,744
  - V3: 68,451,696,640 / 136,903,393,280 / 273,806,786,560 / 547,613,573,120
- Anchor sensitivity (A=0/1/3/4; S=8, V0/rank): 29,519,511,552 / 29,519,582,208 /
  29,519,723,520 / 29,519,794,176. If "anchors" meant drafts only (A=3, T=417,795),
  V0 is 70,656 B/rank lower; A=4 is the anchor+draft block count from P.

Page geometry at block=64:

| layout | pages/session | padded rows S=8 | rank block sum per 64-token slot | page-rounded S=8 rank bytes | pad delta vs logical |
|---|---:|---:|---:|---:|---:|
| V0 raw | 6,529 (ceil 417,796/64; 60 pad slots/session) | 3,342,848 (+480 rows) | 565,248 B | 29,524,033,536 | 4,239,360 B |
| V1 scale | 6,529 | 3,342,848 | 580,864 B | 30,339,688,448 | 4,356,480 B |
| V3 variant A | 6,529 | 3,342,848 | 1,310,720 B | 68,461,527,040 | 9,830,400 B |

Hybrid packed block size (attention page + GDP state page + alignment) remains UNKNOWN
because `packed_hybrid_block_size` and `MistralGDPAttention.state_shape/state_dtype` are
not in P/M; `official-model.txt:853` passes `num_speculative_tokens` into GDP state shape.

## 3. me3 reconciliation and second material discrepancy

Using me3's non-cache terms parsed from `compare-v1/me3/results.txt` (not independently
re-derived here) and corrected cache terms, the executable reproduces me3's old peaks
exactly (old variant A/B rank 0: 153,123,571,254 / 114,903,780,918) and then reports:

| rank | corrected peak V0 (B raw) | corrected peak V1 (B scale) | corrected peak V3 (A raw) | new V0 - me3 old peak B |
|---:|---:|---:|---:|---:|
| 0 | 115,443,734,070 (107.5154 GiB) | 116,259,271,862 (108.2749 GiB) | 154,375,636,534 (143.7735 GiB) | +539,953,152 |
| 1 | 115,041,961,830 (107.1412 GiB) | 115,857,499,622 (107.9007 GiB) | 153,973,864,294 (143.3993 GiB) | +539,953,152 |
| 2 | 114,515,266,406 (106.6507 GiB) | 115,330,804,198 (107.4102 GiB) | 153,447,168,870 (142.9088 GiB) | +539,953,152 |

**Report-table discrepancy (material):** me3 REPORT §7 line 170 prints
`GDP state (8 sessions) = 20,717,760 / 19,237,920 / 19,237,920`, but its `state_r[r]`
is one session's state; its peak code multiplies it by S=8 (`place.cpp:1407`) and also
adds `backups = state x B x S` (`place.cpp:1380`). Its printed variant-B table rows sum
to 114,758,756,598 / 114,367,343,238 / 113,840,647,814, which is
**145,024,320 / 134,665,440 / 134,665,440 B** below its own printed peaks (7 x
single-session state). The peaks are internally consistent with state x 8 + backups;
the table row/label is wrong. Corrected table should show state(8 sessions)=165,742,080 /
153,903,360 / 153,903,360 plus backups of the same size.

## 4. Exact missing evidence (not guesses)

1. `fp8_ds_mla` per-token byte layout and scale metadata: only README line 213 names it
   (1 occurrence in P+M; no definition, no cache scale tensors published). This is what
   separates V0 (512/128) from V1 (528/132). The 528/132 pattern is arithmetically
   consistent with one 4-byte scale per 128 elements (512/128 -> 4 scales x 4 = 16;
   128/128 -> 1 x 4 = 4) but that is **[INFERENCE]**, not proved by assigned sources.
2. `MistralLarge5Indexer` and `MistralSparseMQAAttention` source bodies (imported at
   `official-model.txt:81-83,102-104`; not included): would confirm key-row cache shape,
   indexer scale layout, and query/cache activation details.
3. `MistralGDPAttention.state_shape/state_dtype` and `packed_hybrid_block_size` body
   (imported from indexer/gdp modules; absent): needed for GDP state layout and hybrid
   page packing, including whether MTP shares the target cache group.
4. `NemotronShortcutMTPLayer` / `mtp_logits` and vLLM MTP model class (absent): exact
   speculative KV row allocation per step; our 4 rows (anchor + 3 drafts) follows P's
   drafter anchor convention and me3's N=4, not a Mistral MTP kernel listing.
5. MTP dense dtype conflict: checkpoint `params.json` says `mtp.dsa.fp8_kv_cache=false`
   (bf16, V0); vLLM README line 213 says KV cache defaults to `fp8_ds_mla` for both
   models globally (V4/V2). Per-layer engine handling source is missing.
6. Replication of caches in the deployed runtime: weight/head replication is proved
   (`sglang-nemotron_shortcut.txt:392-396`; M OWN_REPLICATE), and no sequence KV sharding
   is declared in P/M; an engine implementing sequence sharding would divide per-rank
   cache bytes by R (not declared, not assumed).

## 5. Checks, controls and artifacts

Invariants: 16/16 PASS (headers 77,432 tensors/258,257,436,246 B; 12 active DSA layers
match pattern/sharing/headers/GGUF; GGUF 52 blocks/12 KV ones; shapes; variant B 0
violations; variant A 4 violations; replication per rank constant across R=1/2/4/8;
kv_sharing null; MTP layer; anchors=4; T=417,796; pages 6,529; me3 old cache and peaks
reproduced; component sums). Main-path u64 overflow events: 0; deliberate probes caught: 2.
Negative controls: **8/8 CAUGHT** — NC1 omitted dense-KV allocation (1 violation), NC2
omitted all indexer-KV allocations (12), NC3 omitted MTP allocations (2), NC4 variant-A
shape rejected (4), NC5 omitted anchors (T equation fails), NC6 floor page rounding
(6,528 pages covers 417,792 < 417,796), NC7 omitted 244 B/token scale metadata, NC8
checked-u64 wrap refused.

Exact command from this folder: `bash run.sh`. It sets `ulimit -c 0`, `ulimit -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=<this folder>`, verifies the 34 pinned input digests
in `inputs.sha256`, then runs `flock -x <cycle>/limits/2 taskset -c 2` on
`python3 cache_model.py`. Observed: exit 0, one job, **maxrss 64,376 KiB** (64,372 KiB on
repeat), elapsed 0.47 s / 0.46 s against 650 MiB ceiling; two consecutive runs produced
byte-identical `results.txt` and `results.json`.

Artifacts (in this folder):

| file | sha256 |
|---|---|
| `PLAN.md` | `20bdadf21b7f04531cb04eff20dca8be008854619477c7f9dc3d421e59aefa7e` |
| `cache_model.py` | `289281af740e0c367a12900bf3ae82c630aa0079dff550c9d1451011ee3a3e7c` |
| `run.sh` | `b32f7686fd095d83982abce46fc5ef9aeb72211f2c70756bac5d3ec496e32f04` |
| `inputs.sha256` | `5bea195d7db57e83431bc004568348ad7e770fe17f51a07798c96b7165671c44` |
| `results.txt` | `73b63bf5d9cb00f22ae335ed118b08ba43bf765978cdc479389a6993485f0598` |
| `results.json` | `6d3daa6d2e09aec26e37b59adfdea43e9ddf1e9af8cc98a2692be55fcb2cae83` |

## 6. Verdicts for next consumer (E)

1. Use **variant B** (128-element indexer key row/token/layer) as the cache shape; remove
   variant A from placement/peak calculations. Variant A contradicts the published
   `indexer.wk` [128,5632], `k_norm` [128], GGUF indexer key_length=128, and M's OP_IDX_WK
   shape; 8 is query heads (`wq_b` 1024).
2. Use **T=417,796** per session (409,600 + 8,192 + 4) and S=8 rows=3,342,368; V0 per-rank
   cache total **29,519,794,176 B** (27.4925 GiB) under raw bytes/params MTP dtype.
3. Keep the 528/132 **scale-overhead hypothesis** open until vLLM's `fp8_ds_mla` layout
   (or an equivalent cache-format source) is supplied; if it applies add 815,537,792
   B/rank (V1 = 30,335,331,968 B/rank).
4. Correct me3's §7 GDP-state row to state x 8 = 165,742,080 (r0) / 153,903,360 (r1,r2),
   equal to backups; me3 peaks themselves reproduce with that term.
5. Obtain the missing source bodies listed in §4 before finalizing page/hybrid packing,
   MTP dtype, and indexer byte layout; no hardware or speed claim is supported by this
   L1/L2 study.
