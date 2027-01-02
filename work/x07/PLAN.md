# x07 plan, written before any code

Question: after a K-token proposal is rejected, do the discarded suffix rows hold
token-local subcomputations or lookups that are exactly reusable when the proposed
token later occurs at another position or under a changed history? Reuse of real
tensors, not stale choices as guesses.

## Current full path and cost (reference-v8, read-only)
One speculative step evaluates rows [anchor, d1..dK] at positions p..p+K in a single
chain per slot (forward.cpp:2765-2770, 2822-2831). Per row, per layer
(forward.cpp:1839-2010 target_stage):
Engram (layers 1 and 14) -> HC mix -> rmsnorm -> wq_a/wq_b/wkv -> RoPE -> window pack
-> indexer q -> compressor -> sparse MLA -> wo_a/wo_b -> HC post -> MoE.
Engram ids are computed on the host from a 4-token window before the pass
(forward.cpp:2924-2947, math.cpp:170-190); the NVMe prefetch is posted at step start
and waited for at layer 1 (forward.cpp:2948, 394-397). Rejection restores pages,
compressor state and eng_hist from a snapshot (forward.cpp:2836-2850).

## Work this lane tries to remove
Tensors of discarded rows that a later row could take bit-for-bit. Candidate keys are
only semantically sufficient state: token id, (token, position), or the 24 Engram row
ids. No key may contain a value the recomputation would not also see.

## Assumptions
1. Text rows only; image rows take a different path (forward.cpp:2081-2089).
2. Weights, token map and Engram payloads are unknown here, so the reference uses
   deterministic synthetic values. Purity is a property of the dataflow, not of the
   values.
3. The Engram 3-rank sum is canonical ((y0+y1)+y2, RNE to BF16), so the value does not
   depend on which reduction path ran: reduce3.hpp:27-37, engram_allgather.hpp:83-105.
4. The FP8 Engram GEMM result must not depend on M (rows in the chunk). Unverified
   here; the design treats it as an admission gate, not as a fact.

## Conditional opportunity and counterargument
Opportunity: Engram lookup -> dequant -> 2048x25600 projection is a pure function of
the 24 row ids, so it can be cached and shared. Counterargument: the 24 ids come from
a 4-token window whose first element is the row's own token, so a correction token
always changes the next step's keys; and the projection's 52.4 MB/rank/layer weight
read is amortised over all rows of the step, so one missing row keeps the whole read.

## Minimal disproof
Executable CPU reference of the row pipeline with the real Engram hash, real gate
formula and real layer predicates, reduced dimensions. Classify every row tensor under
(a) position change, (b) history change inside the 4-token window, (c) history change
outside it. Any tensor that is not bit-identical in the claimed class is a negative
example. Then show discarded-row keys and next-step keys are disjoint.

## Exactness
Bitwise fingerprint (FNV-1a over raw bytes) of every tensor, FP32 accumulation with
BF16 rounding at the storage points the engine uses. No tolerance anywhere.

## Independent validation
A mutated cache key (token only) must change the decode; the real key must not. A
mutated classification (reuse a history-conditioned tensor) must change the logits.
Both are run as negative controls in the same binary.

## Future isolated hardware protocol
On a dev machine with the real shards: (1) compute one row's eng_kv at M=1 and M=4 and
compare bytes (admission gate); (2) measure the layer-1 prefetch wait with and without
a warm cache; (3) count 4-gram recurrence on a real session. No cluster node, no
service, no deployment.

## Retention and fallback
Keep work/x07 only. If the cut is negligible, keep the disproof and the cost model and
record the stronger path as a design, not as code. Nothing outside work/x07 is touched.
