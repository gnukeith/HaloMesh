# D78 public primary-source amendment

The blind baseline in `INDEPENDENT_BASELINE.md` was recorded before reading
`cycle/e01/ml5_account.py`. This amendment records public primary-source GETs
made under the brief's public-research allowance. It corrects gaps in that
blind baseline (principally indexer cache bytes and GDP state shape/dtype)
without changing the original baseline file.

## Source pin

- Repository: `https://github.com/mistral/Mistral5-NemoChonk-Preview`
- Commit read: `16916ca8d880553d3fa46e40715654c1b6d2f2c3`
  (GitHub commits API reported committer date `2026-12-17T15:33:13Z`).
- Read-only raw URLs used (replace `main` with the pinned SHA for citation):

  - `https://raw.githubusercontent.com/mistral/Mistral5-NemoChonk-Preview/main/vllm/models/mistral/mistral_large5/nvidia/sparse_mqa_fp8_cache.py`
  - `.../vllm/models/mistral/mistral_large5/nvidia/sparse_mqa.py`
  - `.../vllm/models/mistral/mistral_large5/nvidia/indexer.py`
  - `.../vllm/models/mistral/mistral_large5/nvidia/gdp.py`
  - `.../vllm/models/mistral/mistral_large5/nvidia/mtp.py`
  - `.../vllm/models/mistral/mistral_large5/nvidia/model.py`
  - `.../vllm/models/mistral/common/layer_pattern.py`
  - `.../vllm/model_executor/layers/mamba/mamba_utils.py`
  - `.../vllm/model_executor/layers/linear.py`
  - `.../vllm/model_executor/layers/vocab_parallel_embedding.py`
  - `.../vllm/config/cache.py`
  - `.../vllm/config/vllm.py`
  - `.../vllm/transformers_utils/configs/mistral.py`
  - `.../vllm/v1/kv_cache_interface.py`
  - `.../vllm/platforms/interface.py`
  - `.../vllm/distributed/utils.py`
  - `.../vllm/third_party/flash_linear_attention/ops/utils.py`

No code from these files was executed, downloaded into the repository, or used
to access private material, devices, or deployment.

## Exact corrections from primary source

### 1. FP8 sparse-MQA cache row is 528 bytes, not 512

`sparse_mqa_fp8_cache.py:3-18` defines:

```
Each token is stored as a 528-byte row
[K e4m3 (256) | V e4m3 (256) | 4 fp32 scales]
with one power-of-two scale per 128 values.
FP8_ROW_BYTES = 528
```

`sparse_mqa.py:13-15,215-220` confirms that `kv_cache_dtype="fp8_ds_mla"`
uses this 528-byte row and that `MistralSparseMQABackend.customize_spec`
replaces the attention page content size with `FP8_ROW_BYTES`.

Therefore text sparse-MQA KV (K+V, not indexer) is:

- FP8: `12 layers * 528 B = 6,336 B/token` (was 6,144 in the blind baseline).
- BF16: `12 layers * 2 * 256 * 2 = 12,288 B/token`.

### 2. Indexer key cache is 132 bytes/token/layer, not 128

`indexer.py:459-464`:

```
def indexer_cache_row(config):
    head_dim = config.index_head_dim
    if getattr(config, "dsa_fp8_indexer", True):
        return head_dim + head_dim // 128 * 4, torch.uint8
    return head_dim, torch.bfloat16
```

For `index_head_dim=128`: `128 + 4 = 132` uint8 bytes per token per indexer
(each token has one 4-byte scale). The text has 12 sparse attention layers
with 12 indexers; MTP has 1 layer with 1 indexer:
- text indexers: `12 * 132 = 1,584 B/token`
- MTP indexer: `132 B/token`

Correct combined text attention + indexer cache:
- FP8: `12 * (528 + 132) = 7,920 B/token` (was 6,144+1,536=7,680 in target).
- BF16 attention + FP8 indexer: `12 * (1,024 + 132) = 13,872 B/token`.
- `8 x 409,600` FP8: `25,952,256,000 B` = `24.169921875 GiB`.
- `1 x 1,048,576` FP8: `8,304,721,920 B` = `7.734375 GiB`.
- `8 x 409,600` BF16: `45,455,769,600 B` = `42.333984375 GiB`.
- `1 x 1,048,576` BF16: `14,545,846,272 B` = `13.546875 GiB`.

### 3. MTP row accounting

`params.json` sets `mtp.dsa.fp8_indexer=true`, `mtp.dsa.fp8_kv_cache=false`.
`indexer.py:467-489` (`_draft_row_bytes_per_token`) computes a draft layer's
additional row as `attn_page_size_1_token + draft_index_width * itemsize`,
i.e. it uses the target's attention page size and the draft's 132-byte indexer
row. Two possible draft configurations therefore give:

- draft attention shares target FP8 row: `528 + 132 = 660 B/token`
- draft attention uses BF16 row: `1,024 + 132 = 1,156 B/token`

The supplied excerpt does not prove which global default is chosen when
`--kv-cache-dtype` is omitted for the draft; both differ from the target
script's hard-coded `1,024 + 128 = 1,152 B/token`. MTP is a separate resident
model (`mtp.py:300-304`, `has_own_embed_tokens=False`, `has_own_lm_head=False`;
`mtp.py:437` shares target embed/head), and its active MoE expert traffic must
be counted separately from its fixed non-expert and head traffic.

### 4. GDP state shape and dtype (supplied excerpts referenced gdp.py but did not include it)

`gdp.py:867-888` (`MistralGDPAttention.state_shape`) defines:

```
key_dim   = linear_num_key_heads * linear_key_head_dim       = 40 * 128 = 5120
value_dim = linear_num_value_heads * linear_value_head_dim   = 40 * 64  = 2560
conv_dim  = key_dim + linear_num_householder * (key_dim + value_dim) = 28160
conv_len  = linear_conv_kernel_dim - 1 + num_spec            = 3 + num_spec
conv_shape      = (conv_dim // tp_size, conv_len)
recurrent_shape = (linear_num_value_heads // tp_size,
                   linear_value_head_dim, linear_key_head_dim)
```

`gdp.py:890-902` (`state_dtype`) returns `(conv_dtype, ssm_dtype)`:
- convolution state in the cache dtype (default `mamba_cache_dtype="auto"` ->
  model BF16)
- recurrent state in float32 unless `mamba_ssm_cache_dtype` overrides it
  (the method passes `"float32" if ssm_cache_dtype == "auto" else ...`).

Per-sequence, nominal default TP=1:
- no speculative tokens (`num_spec=0`):
  `40 * [(28160*3*2) + (327680*4)] = 59,187,200 B` (56.4453125 MiB)
- MTP 3 speculative tokens (`num_spec=3`, conv_len=6):
  `40 * [(28160*6*2) + (327680*4)] = 65,945,600 B` (62.890625 MiB)

Per-rank TP=4:
- `num_spec=0`: `14,796,800 B` (14.111328125 MiB)
- `num_spec=3`: `16,486,400 B` (15.72265625 MiB)

`state_shape` divides by `tp_size`; TP=3 floor-divides 40 heads to 13 and
loses one value head, another reason the target script's TP=3 plan is invalid.

### 5. Packed hybrid block size / padding

`indexer.py:492-519` computes the hybrid block size used by
`vllm/platforms/interface.py:1206-1227` and `MistralLarge5HybridState`:

```
row_bytes_per_token = 12 * attn_page + 12 * 132 + draft_row (if MTP)
states_per_row = cdiv(40, cdiv(40, 12)) = 10
block_size = 64 * cdiv(10 * mamba_page, 64 * row_bytes_per_token)
```

with `mamba_page` = per-rank per-GDP-layer state bytes and 64-token alignment.
Computed values using nominal default dtypes:
- TP=4, FP8, no spec/no draft: block 512
- TP=4, FP8, spec=3 with draft: block 512
- TP=4, BF16, no spec or spec=3: block 320
- TP=1, FP8, no spec/no draft: block 1920; spec=3 with draft: 1984
- TP=2, FP8, no spec/no draft: 960; spec=3 with draft: 1024
- TP=8, FP8, no spec/no draft: 256; spec=3 with draft: 256

At TP=4 FP8, 409,600 = 800*512 and 1,048,576 = 2048*512, so these two exact
contexts happen to have no block padding. At TP=4 BF16, 1,048,576 rounds to
3277*320 = 1,048,640 tokens (+64 tokens/sequence); 409,600 = 1280*320 remains
exact. The target script never computes this block size or any block padding.

### 6. Native TP=3 is not a valid placement

- `vocab_parallel_embedding.py:40,102-104,289-313`: vocab padding is to 64;
  `262144` is already 64-aligned, and `divide(262144, 3)` fails (`262144 % 3 = 1`).
- `distributed/utils.py:143-147` (`divide` calls `ensure_divisibility`).
- `linear.py:501-514`: `ColumnParallelLinear` divides output sizes by TP;
  GDP/attention dimensions `5120`, `2560`, `7168`, `22528` are not divisible
  by 3.
- `mtp.py:82-92,235-242`: `MistralLarge5MTPInputProjection` asserts
  `2 * hidden % tp_size == 0`; `11264 % 3 = 2`.
- `gdp.py:702-704`: local GDP heads use `num_k_heads // tp_size` (floor), so
  40 heads become 13 per rank on TP=3, losing one head.
- `official-mxfp4_routed_experts.txt:61-63,190-206` (`supports_eplb` False at 187-188) and the upstream CuTe
  path require expert scale rows aligned to 128 and blocks to 4; 7168/3 is
  not a multiple of 128. A 32-aligned split `[2400, 2400, 2368]` has row
  remainders `[96, 64, 0]` mod 128 and cannot build CuTe scales.

Citation correction for the earlier blind baseline: the Flash `422B · 24B` and
`~241 GiB` labels are at `reference-readme.txt:38-39,83`, the quantization and
KV-cache notes at lines 212-213, and the TP-only limitation at lines 342-344.

### 7. Layer pattern semantics

`vllm/models/mistral/common/layer_pattern.py:9-52` confirms:
- mixers: `M` = linear attention (GDP), `*` = full attention (sparse MQA)
- FFNs: `-` = dense, `E` = MoE, attached to the preceding mixer
- 92 sublayers collapse to 52 decoder blocks; 36 `E` sublayers own no
  checkpoint prefix; dense FFN `-` sublayers have their own checkpoint prefix.
The target script's `sublayer_blocks` implementation matches this mapping.

## Limitations and concrete future experiment

- These are public repository reads, not hardware measurements. The reference
  fork targets NVIDIA SM90/SM100 and is not a gfx1151 implementation.
- The exact global default selection for draft KV dtype when
  `--kv-cache-dtype` is omitted was not fully traced; use the two conditional
  MTP rows above until a config probe is run.
- Future isolated experiment (not run here): on a dev CUDA host with the pinned
  source, print `MistralLarge5HybridState.get_mamba_state_shape_from_config`,
  `get_mamba_state_dtype_from_config`, `packed_hybrid_block_size`, and actual
  `KVCacheSpec.page_size_bytes` for TP=2/4/8 with FP8/BF16 and MTP 0/3, then
  compare against `work/d78/independent_check.py`. For gfx1151, re-derive the
  same accounting only after a port exists; do not assume NVIDIA block sizes or
  kernels transfer unchanged.
