# C05 plan, before implementation

Scope: `../reference-v8/kernels` only. Work in `work/c05`. Development CPU,
`taskset -c 7`, one job. No device, network, flags, commits or approvals.
This is the layer-20 distributed **block-ID exchange** elimination, not the
separate dense score replay proposal.

## Current path and cost

`forward.cpp:872-880` routes layers 2/8/14/20 to `index_queries_dist` when
`dist_idx::eligible` holds. Layer 20 is the only `candidates` layer, so its
frames carry 512 token IDs **plus 2048 block IDs** per row: 2561 words
(10244 B) instead of 513 words (2052 B). `dist_index.hpp:60-66` sizes the
per-rank chunk cap from that stride, so layer 20 also needs 5 sub-exchanges
where a token-only frame needs 1 at 4096 rows. Each chunk does a local
device-to-host copy of both ID arrays, one `pack_frame`, one
`allgather_index_chunk`, one `validate_chunk_frames`, and peer host-to-device
copies of both arrays.

## Work to remove

Layer 20 writes `e.cand_ids`; the only reader anywhere in the tree is
`ip.candidate_ids` in `index_queries_chunk` when `compact`, i.e. layers
24/28/32/36 (`forward.cpp:684`). Those layers are driven by
`yoco.spans(layer, base, count)` and only their non-`kv_only` parts index
(`forward.cpp:1880-1885`). `YocoPlan::begin` shrinks with the layer, so layer
24's cone `[begin(24,E), E)` contains the cones of 28/32/36. When a whole
layer-20 call lies outside every cone, its gathered block IDs have no reader.

## Assumptions to check against code before writing anything

1. No reader of `e.cand_ids` other than compact `index_queries_chunk`.
2. Layer-20 calls always span the full batch, so a whole-call test is exact.
3. The frame mode must be identical on all three ranks. The mode may depend
   only on data that already has to agree.
4. Dropping blocks from the wire also drops their validation. The local block
   list must still be validated, or a gate is lost.
5. Host staging must hold the local block slice for the larger chunk cap.

## Conditional opportunity

For a 4096-row layer-20 distributed call: packed frame bytes 41,959,424 to
8,404,992 and sub-exchanges 5 to 1, **if** assumptions 3-5 hold. No timing,
bandwidth or speedup claim: no hardware is authorized and none is measured.

## Counterargument to the whole idea

The local block list is 2048 words per row. Keeping its device-to-host copy
and validation needs `cap * 2048` host words, and `kHostScratchWords` is only
`2 * 341 * 2560`. So a token-only frame that still validates blocks cannot
reach the 1703-row cap. If that is true, the round saving is unreachable and
the honest patch is byte-only. This must be settled by measurement of the
constants, not by argument.

## Minimal disproof

Compile the real `dist_index.hpp` and the real `schedule.cpp` on the host,
drive `late_dead` against a brute-force transcription of `YocoPlan::spans`,
and drive `chunk_count`/`build_chunk_plan`/`pack_frame`/`validate_chunk_frames`
for both modes at every rank perspective. Any changed ordered token ID,
changed status word, mismatched chunk plan across modes, or dropped validator
is a disproof.

## Exactness

Token selection, score arithmetic, kernel launches and their order are
untouched: layer 20 still generates its block IDs locally with the same
`hm_select_tiled_with_maxima`. Only the wire payload, the peer write-back and
the chunk cap change.

## Independent validation

The harness must be able to fail. It will be run against a deliberately wrong
predicate and a deliberately dropped validator to prove it rejects both.

## Future isolated hardware protocol

Interleave baseline, byte-only and round-reduced variants on a real 3-rank
step, compare per-rank packed state, ordered IDs, rejection status, captures,
logits and greedy/sampled tokens. Not authorized here.

## Retention and fallback

Legacy full frames stay for every call that is not provably dead, for every
multi-run batch, and whenever the step has no `YocoPlan`. A wrong predicate
can only cost wire bytes, never correctness, because dead rows have no reader.