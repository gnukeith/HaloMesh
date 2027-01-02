# D196 handoff | native MTP join, position, cache key

**Retain the L3 host fixture.** Native MTP has declarations only: M binds all 2072 MTP tensors, `official-model.txt` drops every `mtp_` name and returns the trunk's normed readout. The join is now exact and poison-sensitive; the first unresolved body after it is the MTP DSA block (own non-FP8 KV + own indexer) and the MTP MoE `routed_expert_down_proj` input source.

## Replay

From this directory: `sha256sum -c manifest.sha256 && bash run.sh | cmp - replay.log` (bash pipefail). Runner verifies 23 pinned inputs relative to `review/cycle`, builds one locked job at a time on core 4 (`limits/4`), compiles only M + `mtp.cpp`, runs the full 13-header audit and the mini 3-rank fixture. `/usr/bin/time`: **3.96 s, peak RSS 202688 KiB** including GCC 16.2.1 compile; Clang 23.1.8 `-fsanitize=undefined -fno-sanitize-recover=all` in a disposable sibling gave `cmp`-identical replay at 3.08 s / 169356 KiB. No payload, target, network, W2 math or upstream code execution.

* `replay.log` SHA256 `2388a3430f214f2e8388760102b05337672a4f6084ad90cd85809c58429b61fb`; `check.py` `052937ab`; `mtp.cpp` `070c6eed`; `run.sh` `a1fd06fe`; final list in `manifest.sha256`.
* canonical join trace: 3864 B = 6 records × (pos u32 + h/e/ne/nh/y 64 bf16), SHA256 `930d3b1e3002fed58d3201fabb3916dea87f5939a78bdea0c17c69338063cd7f`
* `check.py` is an independent Python word oracle (not C++ reuse); it matches canonical and all 15 poison files exactly, then flips one byte of `join.bin` and requires failure.

## Pinned chain (real shapes -> mini D=64)

P = `review/cycle/public`, M = `review/cycle/e09/.../hm_ml5`, Q = `compare-v1/a148`.

1. **Target source `h_j`.** P/params 81 (`target_activation_layers "-1"`) + P/official 766–767, 828–831: last layer's `next_wide_reads` is `WideRead(wide_residual_readout, self.norm)` and model returns `block_input[0][0]` = stored normed readout (474 `stored_normed` = `result[0]`). So `h_j = RMSNorm_final(sigmoid(readout_logit) · streams_j)` (me2/Q/a148 order: bf16 factor, fp32 ordered mix -> bf16, fp32 variance, fp64 rsqrt rounded once, `(x*r)*w` -> bf16). Not a raw stream, not pre-`norm` mix, not a layer-connection read logit.
2. **Next token embedding.** Shared `tok_embeddings.weight` [262144,5632] BF16, OP_EMBED row split vocab 87382/87381/87381 (M 485–488). No `mtp_*embed*` exists in Flash or M. `tied_embeddings=false` (P/params 11) so `output.weight` is a distinct table; MTP shares that `output.weight` at the head only.
3. **Normalization + join.** `mtp_norm_e.weight` [D] normalizes `e = emb(t_{j+1})`; `mtp_norm_h.weight` [D] normalizes `h_j`; concat `[ne, nh]` (2D); `mtp_linear.weight` [D,2D] BF16, row split D units 1878/1877/1877 (mini 22/21/21), `y_r = bf16(dot_ordered_fp32(W_r, z))`, no bias. `OP_MTP_EH_PROJ` + `eh` naming + `norm_strategy:"megatron"` pick `[e,h]`; the swapped half is poison-sensitive (384/384 y words). `mtp_norm.weight` is the shared-head norm **after** the MTP block, not part of the join (`norm-after-linear` poison changes 383/384 y words).
4. **Position / shift.** NoPE at trunk (`P/params 14`) and MTP (`85`, dsa `rope_head_dim 0`); position is only cache slot/logical pos. Pair `h_j` with token **j+1** at pos **p=j+1**; prompt rows are pos 1..L-1, decode depth 3 rows pos L,L+1,L+2, predicting L+1..L+3. `unshift` (token j) and `shift+` (token j+2) both change e/ne/y ~383/384 words with h unchanged.
5. **Block shape.** M 500–580: own `mtp_layers.0.` group (real gi=56, mini 6): attention_norm -> DSA 32×256 Q, 1×256 K/V, indexer 8×128/weights 8, affine q_input_norm/k_norm; **no residual glue** (0 read/write/retention ops) = plain 1-stream add; ffn_norm -> latent MoE (gate/router_biases F32/down 1536×5632/up 5632×1536/norm 1536/shared w1 w2/512 whole MXFP4 experts); **no shortcut pre-norm/read**; `mtp_norm` -> shared `output.weight`.
6. **MTP cache.** `sharing:null`, `fp8_indexer:true`, `fp8_kv_cache:false` (P/params 94–96). Own row group: `(epoch, domain=mtp, layer=m, stream/slot, pos, variant)`. Target row variant FP8 660 B (a148); MTP raw BF16 1×256 K/V + FP8 idx = 1156 B minimum (layout/alignment unknown), so target writer cannot be reused. Group `gi`/prefix checked: MTP `layer` binding is `kNone` (not 0!), glue group `kNone`, layer group `num_groups+m`.

## Measured seam table

| Check | Result |
|---|---|
| Real 13 headers vs M expected | 77432/77432 names+shapes+dtypes, 258257436246 B, 79916 spans; MTP 2072 = 4 glue + 20 layer + 2048 experts, 6521661952 B; linear rows 1878/1877/1877; experts per rank 171/171/170 (w1+w1s pairs on same owner); all 24 non-expert MTP mostly shard 13 except F32 router_bias shard 1 |
| Mini 3-rank | 189 expected entries, 5365818 B payload; linear 22/21/21; embed 43/43/42; header-only declarations audit + fixture both run M bind/complete/shard/verify |
| Join words | canonical h/e/ne/nh/y = 6 records, 384 words each block; Python oracle == C++ 1920/1920 words; non-sym h 6/6 distinct, e 6/6, 3 distinct residuals, W halves differ |
| Cache canonical | 84/84 distinct keys = 6 target layers ×2 streams ×6 pos + mtp ×2×6 pos; pos overlap 5 domain-separated |
| Cache bugs | naive regex `layers\.(\d+)` mtp→0 == target0; op-only MQA_WK mtp==target5; raw binding layer `4294967295` mtp0==mtp1; sharing `null`→default full mtp idx==target5 idx; row bug q4 `[1,2,3,4,5]` leaks future pos5; variant drop 660==660 wrong vs 1156 |
| Sharing scan | MTP residual ops 0, shortcut ops 0; target layer5 6+2; first MQA_WK = layers.5, name lookup = mtp; own norms distinct from trunk norm; embed/head only shared names |

### Poison words changed (out of 384 per block)

| Poison | h | e | ne | nh | y | catches |
|---|---:|---:|---:|---:|---:|---|
| src-stream0 | 383 | 0 | 0 | 383 | 382 | wrong readout mix |
| src-conn | 384 | 0 | 0 | 381 | 379 | layer5 conn logit instead of readout |
| src-pre | 384 | 0 | 0 | 383 | 381 | pre-final-norm mix |
| src-reverse | 383 | 0 | 0 | 382 | 382 | factor/stream slot swap |
| swap-eh | 0 | 0 | 0 | 0 | 384 | concat half order |
| swap-norms | 0 | 0 | 383 | 383 | 381 | e/h norm weights swapped |
| no-hnorm | 0 | 0 | 0 | 383 | 382 | skipped norm_h |
| no-enorm | 0 | 0 | 384 | 0 | 383 | skipped norm_e |
| global-norm-h | 0 | 0 | 0 | 384 | 380 | accidental trunk norm.weight share |
| embed-head | 0 | 382 | 383 | 0 | 383 | output.weight used as embedding |
| unshift | 0 | 383 | 384 | 0 | 382 | same-position token (1-step wrong way) |
| shift-plus | 0 | 383 | 384 | 0 | 382 | token j+2 |
| eps-1e-6 | 384 | 0 | 2 | 136 | 207 | dsa norm_eps mistakenly on join (small-magnitude streams) |
| norm-after-linear | 0 | 0 | 0 | 0 | 383 | mtp_norm applied at join |
| row-shift | 0 | 0 | 0 | 0 | 384 | rank row stitch off-by-one |

Negative control: flipping byte 100 of `join.bin` fails exact checker (`negative-control flipped join word rejected`). No hidden warmups/timing exclusions.

## Unknowns that stay unknown

* `[e,h]` concat order is naming (`eh_proj`) not byte-provable without payload/native body; swap knob is 384/384 sensitive.
* MTP join norm epsilon: top `norm_eps=1e-5` assumed; `mtp.dsa.norm_eps=1e-6` is the indexer affine norm; native RMSNorm op order/rsqrt/fusion not supplied (adopted a148 declared order).
* Depth>0 `prev_hidden`: block output pre-`mtp_norm` vs post-`mtp_norm` (head norm) not in any supplied file; one physical layer repeated depth 3 with one shared `mtp_norm`. Expose knob; default feed block output.
* Exact non-FP8 MTP KV cache record layout/alignment and whether K/V BF16 or another width; lower bound 1156 B, never 660.
* MTP MoE `routed_expert_down_proj` [1536,5632] input: no `shortcut_moe_pre_norm`/`shortcut_moe_reader` exists (M 500–502); source could be pre-attn residual or ffn_norm output — unstated; target shortcut read cannot be borrowed.
* MTP attention update/residual rounding (BF16 add vs fp32 accumulate) and shared-head norm dtype; router uses top-level MoE NORMALIZED_SIGMOID/routed_scale 3.16 by declaration only.

## Implementable handoff to E

Keep `mtp.cpp` join as step 0; extend Q/a148 `star.cpp` with a **residual-width-1** stage and swap the layer namespace:

```
h_j[0..L-1] = me2 read_norm(streams, wide_residual_readout.read_logit, norm.weight)  // pos j
join(j,tok) -> pos p=j+1, y = MtpBlockIn[p]
  e = tok_embeddings.row(tok) (row owner from vocab split)
  z = [rms(e, mtp_norm_e), rms(y? h_j, mtp_norm_h)]
  MtpBlockIn[p] = linear(mtp_linear rows 1878/1877/1877)
cache key: {"mtp", epoch, m=0, slot, pos=p, kv_kind=TAG_BF16_KV_FP8_IDX}
```
Then MTP block step (first missing body): attention_norm -> Q/K/V from `mtp_layers.0.attention.*` (same head split 11/11/10, replicated K/V), indexer q_input_norm/k_norm from `indexer.*` (bf16 affine, eps 1e-6), own DSA cache rows pos 1..L+2 (no sharing), `fp8_indexer=true` FP8/448 per-128-block codes+fp32 scale like a148, K/V cache not FP8 (bf16 row), topk 2048 over own rows only, causal self-inclusive, no RoPE; `wo` fold -> bf16 add to single residual; ffn_norm -> router gate/router_biases -> latent down_proj **input source knob** -> routed_expert_norm -> up_proj + shared clamped relu^2 -> add; `mtp_norm` -> shared `output.weight` vocab row-split (draft argmax needs distributed full-vocab max or gather). Reuse a148 cache/resume and me7 fold; replace 3-stream gates with width-1 plain write/read and row stride 1156 (not 660). Verify positions 1..6 against target 0..5 and collision/reject trials from `cache_contract`.

## Cost, disproof, next decision

Join exposed per draft token: `mtp_linear` **126877696 B** (rank rows 42307584/42285056/42285056) + 3 norms 33792 B; shared embed row 11264 B; shared head full table **2952790016 B per sequential draft token** (bigger than join; can't batch depth chain without frozen proposal). MTP block remaining weights 6394750464 B (405284352 non-expert + 5989466112 experts) vs join 126911488 B (50.4×). Target total 258257436246 B. No launch/link/time claims; TTFT/decode/prefill/lossless parity all unmeasured. Disproof: any row where rival equals canonical words, or alias accepted, or oracle mismatch. Next E decision: pin depth-chain `prev_hidden` norm order + MoE down_proj input from native source, then port this join into width-1 MTP DSA+MoE fixture. At fixed overlap a 3× step target needs exposure `f(1-1/s)-h ≥ 2/3`; speculative per-step b,c with acceptance/misses uses `c/(b*r)`. Join crypto: zero evidence of speedup yet.

Evidence level: **L3 host words + L1 declarations**; not native parity, not B8/v8 timing. No reviewer self-approval; paired review stays with coordinator. Litter: work inside `work/d196` only, source untouched.
