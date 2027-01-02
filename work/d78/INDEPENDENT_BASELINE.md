# D78 blind independent baseline (before reading ml5_account.py)

Evidence read before writing this file:
- `cycle/brief.md`
- `cycle/public/params.json` (lines 1-131; especially lines 38-99, 104-131)
- `cycle/public/flash/consolidated-000{01..13}-header.bin` (header JSON parsed only)
- `cycle/public/reference-readme.txt` lines 1-351 (especially 203-213, 331-351)
- `cycle/public/official-model.txt` lines 1-130, 270-460, 690-877, 1030-1290
- `cycle/public/official-moe.txt` lines 277-453
- `cycle/public/official-mxfp4_routed_experts.txt` lines 1-360, 360-563
- `cycle/public/official-mlp.txt` lines 1-109
- `cycle/public/official-wide_residual.txt` lines 1-300
- `cycle/public/sglang-mistral_large_5.txt` lines 1-528
- `cycle/public/sglang-nemotron_shortcut.txt` lines 1-120, 230-490, 540-820, 920-1000, 1380-1500
- `cycle/public/official-*.txt` grep hits for KV/cache/state/quantization terms

No other department output or `ml5_account.py` was read before this file.

## 1. Exact checkpoint resident bytes (binary units)

All sums are from the 13 supplied safetensors headers using
`data_offsets[1] - data_offsets[0]`; no tensor payload was accessed.

| Bucket | Tensors | Exact bytes | GiB (2^30) | Decimal GB | Logical weight params (B) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Text target (`layers.*`, embedding, norm, head, wide readout) | 75,084 | 248,341,492,822 | 231.286038 | 248.341493 | 422.234747435 |
| MTP draft (`mtp_layers.*`, `mtp_linear`, `mtp_norm*`) | 2,072 | 6,521,661,952 | 6.073771 | 6.521662 | 11.540386560 |
| Vision tower + adapter/merger (`vision_encoder.*`, `patch_merger.*`, `pre_mm_projector_norm.*`, `vision_language_adapter.*`) | 276 | 3,394,281,472 | 3.161171 | 3.394281 | 1.697140736 |
| All header tensors | 77,432 | 258,257,436,246 | 240.520980 | 258.257436 | 435.472274731 |

Logical weight params double packed U8 MXFP4 weight elements and exclude E8M0
scale bytes. Resident bytes include scales. Text-only label `422B` matches the
text logical parameter count; it excludes MTP and vision. Checkpoint total is
not 422B.

Routed expert storage details:
- 36 text MoE layers x 512 experts = 18,432 text experts.
- Each expert: w1 U8 (7168 x 768) + scale (7168 x 48), w2 U8 (1536 x 3584) +
  scale (1536 x 224) = 11,698,176 B (11.15625 MiB), logical params 22,020,096.
- Text routed experts: 202,937,204,736 B weights + 12,683,575,296 B scales =
  215,620,780,032 B (200.8125 GiB).
- One text MoE layer all 512 experts = 5,989,466,112 B (5.578125 GiB).
- Active 10/512 experts per MoE layer, all 36 layers:
  4,211,343,360 B (3.922119140625 GiB), 7,927,234,560 logical params.
- One MTP MoE layer all 512 experts is the same 5,989,466,112 B.

## 2. Text active labels vs active bytes

README label: Mistral 5 Flash `422B total · 24B active` (`reference-readme.txt`
lines 21-30, 57-60). Header reconstruction:
- All text non-routed tensors (including full `tok_embeddings.weight`
  2,952,790,016 B and full `output.weight` 2,952,790,016 B) = 16,360,337,963
  logical params.
- Plus 10/512 routed experts over 36 layers = 7,927,234,560 logical params.
- Active label count = 24,287,572,523 params (24.288B), text-only, MTP/vision
  excluded, full embedding and full LM head included by convention.

Physical per-token text weight-read bytes differ from that label:
- Non-routed text bytes 32,720,712,790 B; embedding table is 2,952,790,016 B
  but a lookup reads one row = 5,632 elements x 2 B = 11,264 B; LM head
  (`output.weight`) is 2,952,790,016 B and is read for full-vocabulary logits.
- Active routed bytes = 4,211,343,360 B (includes active weights + scales).
- Per-token weight bytes with one embedding row, full head, and active routed
  bytes = 33,979,277,398 B (31.645668 GiB). This is not the 24B label and is
  not the resident footprint.
- If using the label convention's full embedding table instead of one row:
  36,932,056,150 B (34.395658 GiB).
- Excluding full embedding and full head, still counting one embedding row:
  31,026,487,382 B (28.895649 GiB).
- Active parameter labels are not resident bytes; resident BF16 trunk bytes
  are ~1.78x the BF16 active parameter bytes because inactive routed experts
  remain resident.

## 3. Native text KV cache

Architecture facts from `params.json` and headers:
- 92-entry `hybrid_layer_pattern`: 40 `M` (GDP linear attention), 36 `E`
  (MoE FFN), 12 `*` (sparse MQA full attention), 4 `-` (dense FFN).
- 12 `*` layers have `attention.wq [8192,5632]`, `wk [256,5632]`,
  `wv [256,5632]`, `wo [5632,8192]` and an indexer. So 32 query heads,
  1 KV head, head_dim 256; K and V each 256 elements/token/layer.
- `dsa.sharing` has 12 `full` entries at pattern indices
  `[5,12,19,26,33,40,47,56,63,70,77,84]`, exactly the 12 `*` layers.
- `dsa.fp8_kv_cache = true` for text; `dsa.fp8_indexer = true`.
- README line 213: KV default is `fp8_ds_mla` (`block_size=64`) and bfloat16
  is the full-precision alternative that doubles KV memory.
- SGLang attention (`sglang-nemotron_shortcut.txt` lines 387-414) uses
  1 replicated KV head and standard K/V projection.

Per-token text KV:
- FP8 (1 B/element): 12 layers x 2 (K,V) x 1 KV head x 256 x 1 B = 6,144 B
  = 6 KiB/token.
- BF16 (2 B/element): 12,288 B = 12 KiB/token.
- MTP separately: 1 sparse MQA layer, `mtp.dsa.fp8_kv_cache = false`; if it
  has its own K/V cache, BF16 = 2 x 256 x 2 B = 1,024 B/token; FP8 would be
  512 B/token. MTP cache ownership/sharing is not proven by the excerpt.

Resident text KV for exact block-multiple lengths:
| Context | Tokens | FP8 bytes | FP8 GiB | BF16 bytes | BF16 GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 x 409,600 | 3,276,800 | 20,132,659,200 | 18.75 | 40,265,318,400 | 37.5 |
| 1 x 1,048,576 | 1,048,576 | 6,442,450,944 | 6.0 | 12,884,901,888 | 12.0 |

Both lengths are exact multiples of 64 tokens (6400 and 16384 blocks), so no
KV block padding for these exact requests. If MTP owns a separate BF16 KV, add
1,024 B/token (3.125 GiB for 8 x 409,600; 1.0 GiB for 1M) conditionally.

## 4. GDP recurrent state and evidence gaps

`official-model.txt` lines 834-861 reference `MistralGDPAttention.state_dtype`
and `state_shape`; their bodies and `nvidia/gdp.py` are not supplied. Params
only gives GDP geometry:
- 40 GDP layers, `n_qk_heads=40`, `n_v_heads=40`, `qk_head_dim=128`,
  `v_head_dim=64`, `conv_kernel_size=4`, `num_householder=3`.
- Headers show per GDP layer conv weights: k_conv1d [15360,4], q_conv1d
  [5120,4], v_conv1d [7680,4] = 28,160 conv channels.
- `MistralLarge5HybridState` returns a tuple of two state tensors from
  `get_mamba_state_shape_from_config` and a gated-delta-net copy function.

Therefore exact recurrent bytes per sequence cannot be established from the
supplied evidence. Conditional arithmetic only (not a claim):
- Matrix-like recurrent state: 40 heads x 128 x 64 = 327,680 elements per
  GDP layer; x 40 layers = 13,107,200 elements/sequence. BF16 -> 26,214,400 B
  (25 MiB); FP32 -> 52,428,800 B (50 MiB).
- Conv state if storing 28,160 channels x 4 taps per GDP layer: 112,640
  elements/layer; x 40 = 4,505,600 elements/sequence. BF16 -> 9,011,200 B
  (~8.594 MiB); FP32 -> 18,022,400 B (~17.188 MiB).
- Whether conv state uses 3 or 4 taps, whether state is BF16 or FP32, whether
  extra speculative slots multiply state, and any alignment/packing from
  `packed_hybrid_block_size` are unproven. This is an evidence gap to preserve.

## 5. Padding, sharding, overflow

Padding:
- Full Flash expert dims align to MXFP4 block 32 and 128-row/4-block CuTe
  tiling: hidden 1536 = 12x128, intermediate 7168 = 56x128, scales exact; no
  full-model padding in header totals.
- `official-mxfp4_routed_experts.txt` lines 188-197 round hidden and
  intermediate-per-partition up to 128 under sharding. TP=2/4/8 gives
  intermediate 3584/1792/896, all multiples of 128; TP=3 does not divide 7168.
- `sglang-mistral_large_5.txt` lines 180-191 pads `weights_proj` heads 8 to
  a multiple of 32 (adds 24 rows per indexer per sparse layer) only in that
  SGLang fused-indexer code path; not in native vLLM header weights.
- KV block size 64 causes no extra blocks for 409,600 or 1,048,576; other
  lengths round up to a 64-token block. Hybrid block packing alignment is not
  supplied.

Sharding:
- Native README validates TP=2/4/8 only; EP/DP unvalidated (lines 331-351).
- SGLang docstring (`sglang-nemotron_shortcut.txt` lines 13-18) says GDP and
  attention shard by head, experts by intermediate or expert under EP; SDSA
  indexer, MoE router and latent projections are replicated. Shared experts
  span TP. Exact native vLLM replication/sharding for every tensor is not
  supplied; do not assume all bytes divide by rank count.
- Three-rank target: 40 GDP heads / 3 and 32 query heads / 3 are non-integer;
  1 KV head is replicated; 512 experts / 3 leaves remainder 2 (171/171/170 if
  uneven, or padding if forced uniform). Native vLLM MXFP4 experts do not
  support EPLB (`supports_eplb False`, `official-mxfp4_routed_experts.txt`
  line 181). An even /3 shard is unjustified.

Overflow:
- 2^31 = 2,147,483,648; 2^32 = 4,294,967,296.
- Total resident 258,257,436,246 B, text 248,341,492,822 B, MTP
  6,521,661,952 B, text experts 215,620,780,032 B, 8x409,600 KV
  20,132,659,200 B FP8 / 40,265,318,400 B BF16, and 1M KV 6,442,450,944 B FP8
  / 12,884,901,888 B BF16 all exceed 2^31; most exceed 2^32. Use 64-bit.
- One runtime stacked packed expert tensor (512 x 7168 x 768 U8 =
  2,818,572,288 elements/bytes) exceeds signed 32-bit element indexing per
  MoE layer.
- Totals are < 2^53, so exact in IEEE-754 double; float32 loses exactness
  above 2^24.

## 6. Distinctions to preserve

- `422B / 24B` are text-only parameter labels (embedding and LM head included;
  MTP and vision excluded; scales excluded). They are not bytes.
- MTP is one physical draft layer (`n_layers=1`, `depth=3`) with 512 MXFP4
  experts; its weights are ~6.52 GB resident, its sparse attention is BF16 KV
  default (`fp8_kv_cache=false`), and its code shares target embedding/head
  in MTP wrappers (`sglang-mistral_large_5.txt` lines 500-509). Depth 3 does
  not triple resident weights.
- Vision is a 30-layer Pixtral tower + patch merger + adapter/merger weights
  (~3.39 GB, 1.70B params), resident separately from text active labels;
  text-only token accounting does not activate vision weights. Image tokens
  still occupy text sequence positions/KV slots when present.
- Code placement: native vLLM Flash is BF16 trunk + packed MXFP4 routed
  experts (`reference-readme.txt` line 209; `official-mxfp4_routed_experts`
  config). SGLang's ML5 mapper quantizes BF16 trunk linears to MXFP8 and pads
  fused indexer rows; those bytes belong to SGLang, not the native headers.
  MTP weights live under `mtp_*`, vision under `vision_encoder.*`, text under
  `layers.*`; all three are in the checkpoint total.
