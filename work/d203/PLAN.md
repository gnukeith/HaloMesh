# D203 PLAN: C19 guard fix and permanent test delta

Assignment: C D203, core 3, write only `work/d203` in this isolated checkout.
Pinned input: `pinned/c18` manifest
`8f431a26363a50c83a430e8b3d90d5a8f65679b7b203f91932505365d3869445`
(`candidate.patch` `2810443e85eb904fa7c6e1fec110bc7c43617cf2e75371dd73ef3fca6c58b3b0`).
No pinned input edits; no HIP, device, network, cargo, deploy, or commits.

## Decision
Produce the minimal C19 production patch against the C18 candidate plus the
permanent `runtime/tests` delta, with host CPU receipts, for coordinator C's
compile/ISA and fresh review.

## Observed C18 state
`runtime/src/forward.cpp:1395` computes
`split_request.distributed = cr_u != 0u && dist_idx::eligible(...)` without
`idx_src = is_index_source(layer)`. Under world=3, `dist_index` on, prefill
4096 rows at p0=405504, raw eligibility is true on all ratio-2 layers 2..19.
The three index-source layers (2, 8, 14) are conservatively gated; the other
15 layers per rank (3-7, 9-13, 15-19) never call `index_queries` yet receive
`distributed=true`, rejecting the split. D191 measured 45 mismatches over three
ranks; world=2 has zero.

## Hypotheses and falsifier
- H1 (fix is exact): `index_queries` is reachable only under `if (idx_src)` in
  both multi-run (`forward.cpp:1147`) and single-run (`forward.cpp:1303`)
  callers, and `index_queries_dist` is reachable only from `index_queries`.
  Intersecting the split predicate with `idx_src` therefore gates exactly the
  layers that can take distributed index scoring and restores the split on
  non-index layers. No caller of `split_kv_plan`/`SplitKvRun::run` exists
  outside `do_attention_layer`, and the split path does not consume the
  `UnpackedRows` reuse tag or prior bank/map contents.
- Rival H0 (unsafe): a non-index layer still depends on the distributed gate
  for cache reuse, page/source selection, or rank synchronization. Falsifier:
  any call to `index_queries`/`index_queries_dist` on a non-index layer, any
  split-path read of prior bank/map/tag state, any reachable split->shared
  reuse transition with a different branch decision, or any wrong KV/index
  source (`source_enum`) on layers 3-19.

## Planned minimal change
1. `runtime/src/forward.cpp`: intersect the distributed predicate with
   `idx_src`; keep comments truthful and minimal.
2. `runtime/tests/extract_split_kv.py`: stop hardcoding `layer=14`; emit
   `layer` (and `stable`, defaulting to prior behavior) as parameters and
   include the production `idx_src` binding; keep all earlier extraction and
   assertions intact.
3. `runtime/tests/test_split_kv.cpp`: keep every C18 case and assertion; add
   cross-matrix guard cases over layers 0..39 (source and non-source), world
   sizes 1/2/3, graph enabled/disabled, distributed index enabled/disabled,
   cp-capture, and both stable values; reject mismatches against the truth
   `!gated` where gated = source layer && raw `dist_idx::eligible` (excluding
   graph/capture/decode/compact). Original C18 must fail with 45 mismatches
   (world=3, dist on, 15 non-source ratio-2 layers x 3 ranks), candidate 0.

## Falsifiers / acceptance
- `patch -p1` on a copy of C18 candidate has no offsets, applies cleanly, and
  reaches the same tree as the reviewed candidate copy.
- D191 source-slice check: original C18 = 45 mismatches (rc=2), candidate = 0
  (rc=0), mutant reverting the production line = 45 again (rc=2); repaired
  check binds the candidate-extracted guard (include trace/hash/preprocessed
  expression), not stale `d191/guard.inc`.
- Permanent test: red on mutant (45 mismatches / nonzero), green on candidate;
  original assertions and `test_split_kv_faults.cpp` pass unchanged.
- No source/cache mismatch found; report any uncovered risk/extra reads.

## Non-goals / limits
No HIP compile, disasm, or device run; no native weights; no speed claim.
Synthetic host checks only. Evidence classes: L3 host source-sliced test.
Next consumer: coordinator C (compile/ISA, pin, fresh independent review).
