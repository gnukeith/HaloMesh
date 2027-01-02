# D82 independent preliminary review plan (c05 dead block exchange)

## Scope and inputs
- Read-only inputs: `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/c05/c05-dead-block-exchange.patch`,
  `c05_wire.cpp`, and host kernels at `/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels`.
- Writes only under `work/d82/` in this worktree. No candidate edits, no HIP builds, no devices/network.
- CPU 6 only via `taskset -c 6`, one job at a time.

## Current full path / cost at layer 20 (before patch)
`forward_execute -> target_layers -> target_stage -> do_attention_layer -> index_queries ->
index_queries_dist` (layer 20, TP3, dist_index enabled, n_groups>=32768, non-graph, candidates=true).
Per call it:
1. Runs local index kernel for owned rows (writes topk_pos + cand_ids on device).
2. D2H copies owned rows' 512 token IDs and 2048 block IDs into `dist_idx_buf`.
3. Packs 2561-word rows (`kLayer20StrideWords`) into `gather_buf`.
4. Allgathers all 3 ranks in chunks capped at 341 rows/rank (9 rounds for 8192 rows).
5. Every rank wire-validates every rank's token and block list.
6. H2D copies peer token IDs into `topk_pos` and peer block IDs into `cand_ids`.

Candidate blocks are consumed only by compact index layers 24,28,32,36 through
`index_queries_chunk(compact=true)` reading `e.cand_ids + (base+first)*kCandidateBlocks`.
Compact layers only run index_queries on YocoPlan non-kv_only spans.

## Work to remove
When an entire `index_queries_dist` call's row range lies outside every compact layer's
non-kv span, the block payload is unused. Patch keeps local generation and validation but
switches wire stride/chunking to token-only (`wire_blocks=false`), validates owned blocks
host-side in slices, folds failure into the status word, and skips peer H2D block copy.

## Key invariants to verify independently
1. `late_dead(row,count)` must be true only if no compact index layer reads any row in
   `[p0+row,p0+row+count)` in the same step (spans semantics, endpoints, layer monotonicity,
   kv_only prologue does not index, rows outside endpoints).
2. All 3 ranks must derive the same `wire_blocks`, chunk plan, offsets and lengths.
3. Validation parity: every owned row's block list is validated exactly as the old wire
   validator did; failures reach all ranks and remain fatal protocol errors; len bound and
   ordering/status handling unchanged.
4. Host scratch safety: token slice (first peer slot), block staging slice (second peer
   slot), peer output slots, gather buffer, and chunk/sync lifetimes do not overlap while live.
5. No other reader of `e.cand_ids` (draft/dfly, MTP, cache/prefix, debug/tests, second runs).
6. Reachability at real shapes: TP3, chunking (both chunk caps), dual/microbatch splits,
   emit vs non-emit prefill chunks, prefix/cuts, decode/spec/image/multi-slot (inactive),
   model layer sets (40 layers; index layers fixed 2,8,14,20,24,28,32,36; MTP 40-42).
7. Measurable work eliminated: wire bytes, allgather rounds, H2D bytes, syncs, host validation.

## Conditional end-to-end opportunity and counterargument
Opportunity: dead layer-20 calls shrink wire stride 5x (10244->2052 B/row), cut chunk rounds
up to ~5x, drop peer block H2D and redundant triple validation. On cold long-prefill chunks
far before compact cones this is large RDMA/host savings at zero result change.
Counterargument: if plans usually include an emitting row in every chunk, whole-call
`late_dead` rarely fires; extra per-slice syncs in dead mode could offset savings; changes
stderr status bits/local validation ordering; or an overlooked reader (draft/prefix/MTP)
makes skipping blocks a correctness bug.

## Minimal disproof
Find any exact step plan (broadcast fields) where:
- a compact layer (24/28/32/36) calls index_queries for a row inside a late_dead-true range, or
- ranks compute different wire modes/chunk plans, or
- a malformed block list in a dead call is no longer reported as protocol/fatal, or
- a non-compact reader reads those cand_ids, or
- scratch overlap/copy ordering corrupts token or block data.
Show concrete input, trace, and executable counterexample.

## Exactness / independent validation
- Diff patch against base copies; build host harness from patched copies only under work/d82.
- Independent oracle from real `YocoPlan::spans` + full execution-plan emulation
  (target_stage batching, PrefillSchedule, dual split, prompt_partition, eligibility,
  emit flags, prefix/cuts) across exhaustive/random plans and all TP3 chunk plans.
- Run mutation checks proving the harness fails on wrong predicate/validator/mode.
- Re-account wire/D2H/H2D/sync/validation work from actual code lines.
- Future hardware protocol (not run): isolated 3-rank gfx1151 L4/L5, A/B baseline/candidate
  with same plan, measure RDMA bytes/rounds at layer 20, decode/prefill parity token match,
  p99 latency, failure-injection malformed cand_ids parity.

## Retention and fallback experiment
Retain if dead calls occur in real prefill plans and parity/failure behavior holds.
Fallback: drop patch; no runtime change if reachability is negligible or any safety/parity
difference appears.

No approval authority; preliminary evidence only.
