# D78 review report: Mistral 5 Flash native byte accounting

## Preliminary verdict

**Not ready as exact or native-compatible accounting.** The target script's
checkpoint totals, header/index validation, role split, and 422B reconciliation
are sound. Its runtime cache, state, traffic, and 3-rank placement accounting
under-counts or describes configurations that the reference implementation
does not support. Core errors: FP8 sparse-MQA rows are 528 bytes (script uses
512), indexer key rows are 132 bytes (script uses 128), GDP state ignores
`num_spec` and mixed conv/recurrent dtypes, the 3-rank plan fails native vLLM
divisibility and CuTe 128-row alignment, physical hybrid block sizes are not
computed, and 1M context KV is absent. Treat all `sessions` and per-rank totals
from `ml5_account.py` as preliminary and not hardware-budget inputs.

I did not execute `cycle/e01/ml5_account.py`. The independent check in
`work/d78/independent_check.py` reads only public headers, `params.json`, and
the index, and passed 72/72 assertions.

## Exact independent baseline

Source pin for public primary source: `mistral/Mistral5-NemoChonk-Preview`
commit `16916ca8d880553d3fa46e40715654c1b6d2f2c3` (2026-12-17). Full URL list
and line references are in `PUBLIC_SOURCE_AMENDMENT.md`.

### Resident checkpoint bytes

| Bucket | Exact bytes | Binary units | Logical weight params |
| --- | ---: | ---: | ---: |
| Text target | 248,341,492,822 | 231.286038 GiB | 422,234,747,435 |
| MTP draft layer | 6,521,661,952 | 6.073771 GiB | 11,540,386,560 |
| Vision tower + adapters | 3,394,281,472 | 3.161171 GiB | 1,697,140,736 |
| All checkpoint tensors | 258,257,436,246 | 240.520980 GiB | 435,472,274,731 |

The `422B` text label matches the text logical weight count; it excludes MTP
and vision. Total checkpoint is 240.521 GiB, not 422 GB.

### Active label versus bytes

- Label-consistent text active params, including the full embedding table and
  full LM head plus 10/512 routed experts over 36 MoE layers:
  **24,287,572,523 params** (24.288B). This matches `24B active`.
- Physical per-token text weight bytes using one embedding row (11,264 B),
  full LM head (2,952,790,016 B), non-routed weights, and active expert
  weights/scales (4,211,343,360 B): **33,979,277,398 B (31.645668 GiB)**.
- Label-convention bytes with the full embedding table instead of one row:
  **36,932,056,150 B (34.395658 GiB)**.

### Native KV cache and requested contexts

Primary-source row definitions:

- FP8 sparse-MQA row: `[K e4m3 (256) | V e4m3 (256) | 4 fp32 scales]` =
  **528 B/token/layer** (`sparse_mqa_fp8_cache.py:5-18`).
- Indexer key cache row: `128 + 4` uint8 = **132 B/token/indexer**
  (`indexer.py:459-464`).
- Text has 12 sparse-MQA layers and 12 indexers (`params.json` pattern counts
  `* = 12`, sharing `full` at those 12 positions).

Correct text cache per token:
- FP8: `12 * (528 + 132)` = **7,920 B/token** (24.169922 GiB for 8x409,600).
- BF16 attention + FP8 indexer: `12 * (1,024 + 132)` = **13,872 B/token**.
- `8 x 409,600` FP8: **25,952,256,000 B (24.169922 GiB)**.
- `8 x 409,600` BF16: **45,455,769,600 B (42.333984 GiB)**.
- `1 x 1,048,576` FP8: **8,304,721,920 B (7.734375 GiB)**.
- `1 x 1,048,576` BF16: **14,545,846,272 B (13.546875 GiB)**.

MTP cache is additional and conditional:
- If draft attention uses target FP8 row: `528 + 132 = 660 B/token`; text+draft
  FP8 for `8 x 409,600` = **28,114,944,000 B (26.184082 GiB)**.
- If draft attention uses BF16 row: `1,024 + 132 = 1,156 B/token`;
  text+draft BF16 for `8 x 409,600` = **29,740,236,800 B (27.697754 GiB)**.
- Supplied `params.json` sets `mtp.dsa.fp8_kv_cache=false` and
  `mtp.dsa.fp8_indexer=true`; `indexer.py:467-489` uses the target attention
  page size plus the draft indexer row. The exact draft default when
  `--kv-cache-dtype` is omitted stays a documented evidence gap.

### GDP recurrent state

`gdp.py:867-902` resolves the blind baseline gap:
- `conv_dim = 28,160`; `conv_len = 4 - 1 + num_spec`; recurrent shape
  `(40 // tp, 64, 128)`.
- Nominal default dtypes: conv BF16, recurrent FP32.
- Per sequence, TP=1: **59,187,200 B (56.4453125 MiB)** with `num_spec=0`;
  **65,945,600 B (62.890625 MiB)** with MTP `num_spec=3`.
- Per rank, TP=4: **14,796,800 B** with `num_spec=0`;
  **16,486,400 B** with `num_spec=3`.

The script's `bytes_per_seq_bf16` (32,972,800 B) is 50% low against the
spec=3 default case and 44.3% low against no-spec default. Its
`bytes_per_seq_fp32` (65,945,600 B) accidentally equals the correct spec=3
mixed-precision total (and all-FP32 no-spec total); the label is not proof of
either actual dtype layout.

### Hybrid block padding

`indexer.py:492-519` sizes the physical block from GDP state bytes and
attention/indexer rows:
- TP=4 FP8, `num_spec=0` or `3`, no draft or draft: **512 tokens**.
- TP=4 BF16: **320 tokens**.
- TP=1 FP8: **1920 tokens** (no spec/no draft), **1984
  tokens** (spec=3 with draft); TP=2 FP8: **960/1024**; TP=8 FP8: **256**.
- At TP=4 FP8, 409,600 = 800 x 512 and 1,048,576 = 2048 x 512, so those exact
  contexts have no token padding. At TP=4 BF16, 1,048,576 rounds to
  3277 x 320 = **1,048,640 tokens**, adding 64 tokens per sequence.

## Findings against `cycle/e01/ml5_account.py`

### Blocking

1. **FP8 sparse-MQA row omits 16 scale bytes (lines 394-398).**
   `kvd = head_dim * 2 = 512`; `mqa_layers * kvd` gives 6,144 B/token, but the
   native `fp8_ds_mla` row is 528 B/layer, giving 6,336 B/token. Error: 192
   B/token (3.125%) before indexer. All FP8 KV/session totals inherit this.

2. **Indexer cache row omits 4 scale bytes (lines 398-400).**
   `mqa_layers * dsa.head_dim` gives 1,536 B/token; native
   `indexer_cache_row` is 132 B/layer, giving 1,584 B/token. Combined correct
   FP8 text cache is 7,920 B/token, not the script's 7,680 B/token. Error at
   `8 x 409,600`: script 25,165,824,000 B vs correct 25,952,256,000 B, low by
   786,432,000 B (750 MiB). `1M` is not computed anywhere in the script.

3. **MTP KV/cache and active accounting is mixed and incomplete (lines
   369, 399-406, 452-453).**
   - Script uses BF16 draft attention 1,024 B + indexer 128 B = 1,152 B/token
     and adds that to an FP8 text session (`28,940,697,600 B` for 8x409,600).
     Primary source gives 660 B/token if draft follows target FP8 (yielding
     28,114,944,000 B) or 1,156 B/token if BF16 (yielding 29,740,236,800 B).
     The script matches neither and silently blends cache precisions.
   - `mtp_bytes_per_draft_step_fixed` (line 369) includes MTP non-expert + head
     but not the MTP MoE's 10 active routed experts per draft token, nor the
     embedding row. `plus_mtp_block_and_its_10_experts` (lines 452-453)
     computes `mtp_nonexpert` from `group_params["mtp_layers.0"]`, which
     excludes `mtp_top` (`mtp_linear.weight` and three MTP norms, 63,455,744
     params / 126,911,488 bytes).
   - MTP shares target embeddings and LM head (`mtp.py:303-304,437`), so the
     script is right not to duplicate them in resident bytes; depth 3 does not
     triple resident MTP weights. The script's `topk_indices_buffer_8192tok`
     (line 430) counts one buffer; MTP allocates its own top-k int32 buffer
     (`mtp.py:244-251`), so speculative serving needs two.

4. **TP=3 plan is not a valid native placement (lines 114-192, 322,
   526-533).**
   - Native vLLM uses `divide` for vocab and parallel linear dimensions.
     After 64-byte vocab padding, `262144 % 3 = 1`, so
     `VocabParallelEmbedding` fails first; `5120`, `2560`, `7168`, `22528`
     are also not divisible by 3. `MTPInputProjection` asserts
     `2 * 5632 % tp_size == 0`, and `11264 % 3 = 2`.
   - GDP/MQA head counts `40` and `32` are not divisible by 3; `gdp.py:702-704`
     uses floor division and would lose a head.
   - Native CuTe MXFP4 scale layout requires rows multiple of 128 and blocks
     multiple of 4. For 7168 intermediate rows, the script's 32-aligned split
     `[2400, 2400, 2368]` has mod-128 remainders `[96, 64, 0]`, so it cannot
     construct the native scale tensors. Uniform 128-row padding would be 2432
     rows/rank (7296 total, +128 rows, +1.7857%); per expert per rank
     3,969,024 B, total 11,907,072 B versus 11,698,176 B, adding 208,896 B per
     expert before any other padding.
   - `Plan.local` flat-splits `vision` and `mtp_top` by element count (lines
     190-191). That cuts norms, conv kernels, attention heads, and
     `mtp_linear` input columns at arbitrary element boundaries, unlike the
     native RowParallelLinear/norm/replicated placement. `rank_static`,
     `imbalance_max_over_min`, and every `weights_rank0_plus_kv_*` value
     inherit this invalid plan.
   - Script invariant "every tensor has a 3-rank placement" only checks that
     `unplanned` is empty, not that splits respect native divisibility.

5. **Physical hybrid block padding and 1M context are missing (lines 392-428).**
   The script hardcodes `T=409600`, treats KV as raw `T * bytes/token`, and
   never calls the equivalent of `packed_hybrid_block_size`. Native block
   sizes are 512 at TP=4 FP8, 320 at TP=4 BF16, 1920/1984 at TP=1 FP8, etc.
   The exact 409,600 and 1M contexts happen to divide by 512 at TP=4 FP8, but
   that is config-specific; BF16 TP=4 1M needs 64 extra tokens/sequence and
   TP=1/2/8 configurations have larger padding. No 1,048,576-token resident KV
   total is printed.

### Should fix

6. **GDP state formula ignores `num_spec` and mixed dtype (lines 407-416,
   423-424).**
   The script uses `conv_len = kernel - 1 = 3` and homogeneous BF16/FP32
   endpoints. Native `state_shape` uses `conv_len = 3 + num_spec`; native
   `state_dtype` is normally conv BF16 + recurrent FP32. With MTP 3, conv
   state doubles to 6 slots. The script's "state_shape/state_dtype are in
   gdp.py, not in my inputs" note was honest, but the reported fields should
   remain unknown/conditional rather than appear as exact BF16/FP32 states;
   state is also TP-sharded by heads, while `sessions["recurrent_*"]` reports
   full TP=1 state without rank division.

7. **Active-label reconciliation uses one embedding row, not the label
   convention (lines 438-456).**
   `subtotal_with_head` is 22,811,183,147 params because it adds only
   `cfg["dim"] = 5632` embedding params. The advertised 24B active label is
   24,287,572,523 params, which requires the full 1,476,395,008-param embedding
   table (difference 1,476,389,376 params). The one-row variant is useful for
   physical per-token weight reads, but it is not the parameter label. Also
   `plus_mtp_block_and_its_10_experts` omits `mtp_top`, and
   `plus_vision_encoder` adds vision params that are not part of text-only
   active decoding.

8. **KV traffic and scratch arithmetic include under-counts (lines 429-435,
   458-467).**
   - `indexer_full_scan_per_step` uses 128 B/entry and adds only one full
     context scan at batch 8. For 8 independent 409,600-token sessions with
     every key scored, it should be `8 * 12 * 409600 * 132` =
     5,190,451,200 B, not 629,145,600 B (8.25x low).
   - `sparse_attention_gather_per_token` uses 512 B/row instead of the 528 B
     FP8 row: 12,976,128 B/token vs 12,582,912 B/token. Under the same
     full-scan assumption, `per_step_at_batch8` is 5,294,260,224 B corrected
     vs 729,808,896 B in the script.
   - `gdp_in_proj_bytes_per_token` uses 30,920 rows; header shapes sum to
     30,880 rows (61,760 B/token, not 61,840).
   - `union(b)` is an approximate with-replacement formula; the exact uniform
     top-k distinct-expert expectation is
     `N * (1 - C(N-k, b) / C(N, b))` for b tokens selecting k distinct
     experts. Real routing is biased, so report both bounds and labeling.

### What the target gets right

- All 77,432 header tensors reconcile exactly to the index `total_size`
  (258,257,436,246 B); per-shard offsets and sizes are valid.
- Text/MTP/vision buckets, 512 experts per MoE layer, 36 text MoE layers plus
  1 MTP MoE layer, 2 expert matrices (`w1`, `w2`), BF16 trunk (no
  `qscale_weight`), and the 422B text reconciliation are correct.
- The 12 sparse-MQA layers, 1 KV head, head_dim 256, and BF16 K/V content
  bytes are correct; the error is missing FP8 scale bytes and indexer scales.
- MTP resident weights are counted separately and target embedding/LM head are
  not duplicated.
- Replicated set (`norm`, `final_norm`, `readout`, connection logits, router,
  latent projections, indexer) is consistent with the supplied reference for
  valid TP sizes; `wk`/`wv` are replicated because `n_kv_heads=1`.

## Verification run

Command (CPU 14, one job, read-only):

```
taskset -c 14 python3 work/d78/independent_check.py --public /tmp/hm-delivery-study.CoKUaGGX/review/cycle/public
```

Result: **72/72 checks passed**, including header/index reconciliation, text /
MTP / vision byte buckets, active labels, 528/132 cache rows, 8x409,600 and 1M
KV totals, GDP state shapes/dtypes, packed block sizes, TP=3 failure bounds,
and 64-bit overflow thresholds.

I did not run `cycle/e01/ml5_account.py`.

## Artifacts and checksums

Relative artifact paths in this worktree:
- `work/d78/PLAN.md`
- `work/d78/INDEPENDENT_BASELINE.md` (blind record, preserved)
- `work/d78/PUBLIC_SOURCE_AMENDMENT.md`
- `work/d78/independent_check.py`
- `work/d78/REPORT.md`

SHA256 (before final REPORT write):
- `independent_check.py`: `b63ea74bb01d281b4d22a7cafa6dac023bf9d31ec6d06d8a0d5643bf3eeb4396`
- `INDEPENDENT_BASELINE.md`: `38237e3e6fc7831afdb4cdbba2064299a4451bcc8c6f6edc0b9068968421d284`
- `PUBLIC_SOURCE_AMENDMENT.md`: `ec8def25300f65a01e7afd4989161455a555c021a7798040910781886a334d06`
- Target `cycle/e01/ml5_account.py`: `b4eb78026265870b4c922b3a3e2fcbafe79622c658a1e4b6e0c5e6386421cc34`
- Public `params.json`: `3221b7d58b504dac6e2761ea38259f5373edddf5edf35be4f7c6245cc1b7fc65`
- Public `consolidated.safetensors.index.json`: `54cc5c5388dfa8d5158bfc20f8a57fdb749169324e895fe85351d5fa1107130f`
- Concatenated 13 header blobs (`consolidated-*-header.bin`):
  `c489430909f17406942d022fc740e51fbf419b6108ec4b1f9dd1e8f683936434`

## Limitations and open gaps

- No hardware, GPU, device, deployment, or live inference run occurred. The
  reference fork targets NVIDIA SM90/SM100; gfx1151 is not a supported native
  path, so these are byte bounds and source-derived costs, not measured speed
  or measured allocator RSS.
- The exact draft KV cache dtype default when serving target FP8 with MTP and
  no explicit `--kv-cache-dtype` remains conditional; both 660 B/token and
  1,156 B/token cases are reported.
- `packed_hybrid_block_size` computed for nominal default dtypes; cache dtype
  overrides (`mamba_cache_dtype`, `mamba_ssm_cache_dtype`) and runtime config
  can change GDP state bytes and block sizes.
- No formal approval or deployment recommendation is made; independent independent reviewer
  review remains required by the brief.
