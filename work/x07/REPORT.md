# x07 report: exact reuse of discarded speculative rows

Question: after a K-token proposal is rejected, do the discarded suffix rows hold
token-local subcomputations or lookups that are exactly reusable when the token later
occurs at another position or under a changed history?

**Answer: yes, but only two small pieces, and a discarded row's own value is reusable in
one narrow case.** The exact cut is (1) the embedding row and its HC expansion, (2) layer
0's pre-RoPE q/kv projections, (3) the Engram branch (hash ids -> NVMe payload -> dequant
-> 2048x25600 projection -> canonical 3-rank sum). Everything else in a row, from layer
0's attention onward, is a function of the row's transitive attention cone. Measured
ceiling of the whole cut: **1.64 % of a 4-row step's weight traffic**. A discarded row's
Engram value can be reused in the next step only when both 4-token windows lie entirely
inside their draft runs (discarded row r >= a+3, next row j >= 4) and the new proposal
repeats the discarded 4-gram; every window that contains the correction token or the
anchor is unusable.

## 1. The real dependency graph (reference-v8, read-only)

Row pipeline per layer, from forward.cpp:1839-2010 (target_stage) and 991-1498
(do_attention_layer):

1. embed_rows: x_norm = embed[token], then expand_hc into 4 HC streams (forward.cpp:2062-2096).
   Layer 0's stream selector is the invariant [1,0,0,0] set once at init (engine.cpp:849-853),
   so layer 0's x_norm is a pure function of the token id.
2. Engram, layers 1 and 14: host computes 24 row ids from a 4-token window
   (forward.cpp:2924-2947, math.cpp:170-190), posts the NVMe prefetch (2948), and at the
   layer waits for it (394-397); dequant -> 2048-d shard -> FP8 25600-d GEMM -> canonical
   sum -> BF16 (forward.cpp:398-470). The gate then mixes that value with the HC state
   (runtime_ops.hip:750-777).
3. Attention sublayer: HC mix -> rmsnorm -> wq_a/wq_b/wkv -> RoPE -> FP8 window pack ->
   indexer q -> compressor -> sparse MLA -> wo_a/wo_b -> HC post.
4. FFN sublayer: gate -> top-6 of 384 experts + 1 shared -> HC post.

Rejection restores pages, compressor state and eng_hist from a pre-step snapshot
(forward.cpp:2836-2850), so the rollback itself is exact.

## 2. Executable cut (dep_cut.cpp, section A, 23 tensors)

Bitwise fingerprints, FP32 accumulation, BF16 rounding at the engine's storage points.
Variants: history changed inside the 4-token window, history changed outside it, same tail
at another position.

| tensor | class |
|---|---|
| embed, hc_expand, L0.x_norm, L0.q_pre, L0.kv_pre | PURE_TOKEN |
| L0.q_rope, L0.kv_rope, L0.kv_packed | PURE_TOKEN_POS (same position only) |
| L1/L3 eng_ids, eng_embed, eng_kv | PURE_4GRAM (position-free) |
| L0.attn_out, L0.post, eng_gate, L1..L5 x_norm/q_pre/kv_pre/attn_out, logits | HISTORY |

Negative examples that discriminate: layer 1's pre-RoPE q differs under a changed history
while layer 0's does not; the Engram gate differs although the Engram value does not; the
RoPE'd layer-0 q differs at another position although the pre-RoPE q does not.

## 3. Rejected suffix (sections B, B3) and guess-vs-tensor (section B2)

Section B, K=3 chain, rejection at row 1, next step re-proposes the same three tokens:

- Engram key collisions between discarded rows 1..3 and next-step rows 0..3: **0 of 24**
  (2 layers x 3 x 4). Value collisions: 0. Reason: at K=3 every next-step window (rows
  0..3) contains the correction token or the anchor, and every discarded window contains
  the anchor, so no pair can match.
- Discarded logit rows bit-identical to the next step's rows: **0 of 3**; argmax
  coincident: 1 of 3. The stale prediction is a guess, never a tensor.

Section B3, K=5, rejection at row 1, and the next proposal repeats the discarded suffix
shifted by one position: **exactly one pair per Engram layer is reusable**, discarded row
5 -> next row 4, with a bit-identical value. Rows 0..3 of the next step are never
reusable, because their windows contain the correction token or the anchor. So the tensor
reuse exists precisely in the scenario where the drafter re-proposes the rejected branch,
which is the same scenario a81 found poisonous at the proposal level. The reuse is worth
8 NVMe block reads for that row and no weight traffic, because one row out of six does not
remove the chunk's GEMM.

Section B2, one token changed 6 positions back, 108 later rows with the same token and
position:

| quantity | identical rows |
|---|---|
| Engram value | 108 / 108 |
| layer 0 pre-RoPE q | 108 / 108 |
| layer 1 x_norm | 90 / 108 |
| final logit row | 0 / 108 |
| argmax (guess) | 105 / 108 |

The two identities are exact, not approximate: layer-1 x_norm is identical **iff** the
change is outside that row's layer-0 attention support (18 rows have it inside), and the
logit row is identical **iff** the change is outside the row's transitive 6-layer cone
(108 rows have it inside; mean cone = the whole prefix). With the real 40 layers the
window alone gives a cone of 40 x 128 = 5120 tokens, and a rejection changes the most
recent token, so no next-step row can inherit a discarded row's trajectory.

## 4. The cache that is exact

Key: (layer, the 24 Engram row ids) = 96 B, validated in full after a 64-bit hash lookup,
so a digest collision cannot return a wrong value. Value: 25,600 BF16 = 51,200 B. The key
is *sufficient*: two different 4-grams that hash to the same 24 ids must produce the same
value, so id-keying is safe and strictly more effective than token-keying (dead/padded
windows collapse to the same ids, math.cpp:173-178). Eviction: LRU on a byte budget,
pointer-only, no I/O. Isolation: per sequence slot; the Engram table is model-global, so a
cross-session tier is semantically safe but would leak timing, so it is not proposed.

Costs, all from the same numbers the engine already has:

- Probe: the 24 ids already exist in host memory before the prefetch is posted
  (forward.cpp:2939), so the probe is a host table lookup. No device sync, no kernel.
- Gather on a hit: 51,200 B per row-layer, versus 52.4 MB of FP8 weights per rank-layer,
  8 NVMe block reads of 4 KB, and a 102,400 B reduction. About 1000x less traffic.
- Insert: one async 51,200 B copy per row-layer into a host-mapped ring, committed only
  for accepted rows at the next step setup, after the head readback that already
  synchronises. 409,600 B per 4-row step = 0.0016 % of that step.
- Miss: unchanged work plus the insert copy.
- Cold-cache failure cost: the insert copies, nothing else.

Section C: with the exact key the decode is bit-identical to no cache (tokens and logit
fingerprints); a token-only key changes the decode, so the control discriminates.

## 5. Does it materially lower total work? No.

Constants transcribed; byte widths are stated assumptions (BF16 attention and head, FP8
Engram, MXFP4 experts), not measurements.

| quantity | value |
|---|---|
| MACs per token | 13.61 G |
| Engram branch | 314.6 M = 2.31 % |
| layer 0 pre-RoPE | 51.1 M = 0.38 % |
| fixed bytes per step (attention 7.19 + head 1.32 + engram 0.31 GB) | 8.83 GB |
| M=1 step / per token | 13.08 GB / 13.08 GB |
| M=4 step | 25.42 GB = 25.42 GB/token at 1 commit, 6.36 at 4 |
| break-even commits per 4-row step | 1.94 |
| **exact-reuse ceiling (Engram + layer 0)** | **1.64 % of an M=4 step** |
| steps where all 4 rows hit (per-row 4-gram rate 0.31) | 0.92 % |

Rows per step against bytes per committed token, all rows accepted:

| rows | step bytes | GB/token | vs M=1 | commits needed for 3x |
|---|---|---|---|---|
| 1 | 13.08 GB | 13.08 | 1.00x | - |
| 2 | 17.26 GB | 8.63 | 1.52x | 4.0 of 2, impossible |
| 4 | 25.42 GB | 6.36 | 2.06x | 5.8 of 4, impossible |
| 8 | 41.00 GB | 5.13 | 2.55x | 9.4 of 8, impossible |
| 16 | 69.37 GB | 4.34 | 3.02x | 15.9 of 16 |
| 32 | 116.42 GB | 3.64 | 3.59x | 26.7 of 32 |

Section D, word-level 4-gram recurrence: source corpus (98,576 tokens) 0.3065 unbounded,
0.2348 with a 4,096-entry LRU (210 MB of values), 0.1290 with 256 entries. A repetitive
edit stream reaches 0.6089 unbounded but only 0.1749 at 4,096 entries (239,898 evictions),
so capacity, not recurrence, is the binding constraint. 2-gram recurrence is 0.66 and
3-gram 0.43, which is why an order-split cache would hit more often - but splitting the
projection into per-n-gram-order partials changes the FP32 accumulation order, so it is
not exact without a kernel change.

The traffic saving needs *all* rows of a chunk to hit, because the 52.4 MB weight read is
amortised over the chunk. Partial hits still remove NVMe reads and the layer-1 wait.

## 6. Where the rejected rows actually cost

Distinct experts per layer under uniform routing (an upper bound; skew lowers it):
M=1 6.00, M=2 11.91, M=4 23.44, M=8 45.46, M=16 85.53, M=32 152.01. A K=3 proposal
rejected at row 1 therefore adds about 12.35 GB of expert traffic to a step that commits
one token: 25.42 GB/token against 13.08 GB/token for no speculation. **The waste of a
rejected proposal is MoE fan-out, not token-local tensors, and no exact reuse can touch
it** because the routing is a function of the hidden state.

## 7. Stronger path, ranked

1. Same-contract, cheap, exact: the Engram value cache above. Value is latency (it removes
   the layer-1 prefetch wait, 16 block reads per row) and at most 1.64 % of traffic.
2. Exact CSE at step granularity, keyed by (position, anchor, committed-prefix digest):
   makes a whole speculative step free for a session whose prefix is identical. Only pays
   with shared prefixes; the stated workload has independent contexts, so it is falsifiable
   and probably dead for that workload.
3. Not CSE, but the lever this analysis exposes: rows per step and rows per batch. At
   M=32 (8 sessions x 4 rows) the model gives 116.4 GB for 32 rows, and 23.6 commits at
   2.95 per 4-row chain gives 4.93 GB/token, 2.65x better than M=1. The archived
   8-session aggregate is about 1.8x solo, so either the batch is not actually 32 rows
   per step or another cost dominates. Measure rows per step at 8 sessions.
4. Open dependency for another lane: whether the drafter recomputes committed rows. The
   engine keeps mtp_ring, dfly_window, dfly_prev_topk and dfly_prev_x_norm (spec.cpp:292,
   forward.cpp:2224-2250), which suggests partial reuse; an audit would settle it.

## 8. Falsifiable conditions for 3x

- From exact reuse of discarded rows: impossible under this contract. The reusable bytes
  are 1.64 % of a step; 3x needs 67 %.
- From the pure branch alone with a 100 % hit rate: 1.64 % traffic and the layer-1 wait.
- From rows per step: 3x needs <= 4.36 GB/token. 16 rows per step at ~100 % acceptance
  (69.4 GB, 15.9 commits) or 32 rows at 83 % (116.4 GB, 26.7 commits). 4 or 8 rows cannot
  reach it even at 100 % acceptance (2.06x and 2.55x).
- The Engram cache is worth more than 1 % of wall time only if the layer-1 prefetch wait
  exceeds 1 % of a step. Unmeasured; the smallest hardware experiment is to time
  prefetch.wait at layer 1 with a warm and a cold cache.

## 9. Limitations

- Reduced dimensions, synthetic weights and payloads; no token map. The cut is a property
  of the dataflow, so it transfers; the byte shares do not transfer to another geometry.
- The Engram GEMM's independence from M (rows in the chunk) is assumed, not verified. It
  is an admission gate for the cache, not a fact.
- Routing is modelled uniform; real routing is skewed and lowers the distinct-expert counts.
- No hardware, no network, no HIP, no Cargo, no weights. Nothing outside work/x07 was
  written. Nothing here is a speed measurement.
- Preserved failure: run1.txt shows check "layer 1 x_norm does not survive a distant
  history change" failing at 90/108. The expectation was wrong, not the model: a row's
  early tensors depend only on its immediate attention support. The check was replaced by
  the exact support/cone equivalence in run2.txt.

## 10. Reproduction

    g++ -O2 -std=c++20 -Wall -Wextra -ffp-contract=off -o dep_cut dep_cut.cpp
    ulimit -v 716800; ulimit -f 16384
    taskset -c 5 ./dep_cut <corpus paths> > run3.txt

Result: checks=44 failures=0, 5.6 s wall, 62.8 MB peak RSS, one job on core 5.
run2.txt is the same binary before section B3 was added (42 checks).

sha256: dep_cut.cpp 578e8697ac695bd111e797fe17392d8703177c36897f8e3777a2168f2d0df3b1
sha256: run3.txt 4caf7700e913ba5134c40f2b798698749107070a0bc49d1d81faa4e7aec95754
sha256: run2.txt 8d0c5fe687059304a7e7c18c4a7f7394dc903a10d52fe128b504a9a46f97f7a7
sha256: run1.txt 74117d74623022739eb851191465a0b2b86f06d52e0fc2081d709cd7e0b3338d

Artifacts, all under work/x07: PLAN.md, dep_cut.cpp, REPORT.md, run1.txt, run2.txt,
run3.txt, run1.time, run2.time. The binary is not kept; rebuild with the command above.
