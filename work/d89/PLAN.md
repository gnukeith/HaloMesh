# D89 independent preliminary verification plan (cycle c05r2)

## Input and scope
- Input patch: `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/c05r2/c05-r2.patch`
  (`sha256 e998b218dee8240244f70f81fb2b43c6c64877bff91730609a1c9e3b157f4f7a`).
- Base: read-only `reference-v8/kernels` copied to `work/d89/scratch/kernels`; patch
  applied only to that private copy. No edits to inputs, no commits, CPU 6, one job,
  450 MiB ceiling, `ulimit -f 32768` for tests.
- Objective reviewed: at layer 20, avoid exchanging candidate block IDs (2048 words/row)
  in the 3-rank distributed index gather when no later compact index layer in the same
  step consumes those rows, while keeping token IDs (512 words/row), status/error
  propagation, validation, and isolation unchanged. Revision also adds the missing
  default `const YocoPlan *yoco = nullptr` to the `do_attention_layer` declaration.

## Current full path and cost (before patch)
At layer 20, `index_queries_dist` splits rows across 3 ranks, computes top-k tokens and
top-2048 candidate blocks for owned rows, then for each chunk exchanges a full frame per
row: 1 status word + 512 token IDs + 2048 block IDs = 2561 words (10,244 B/row), capped
at 341 rows/rank/chunk (`kGatherBytes` = 10 MiB). Peers' tokens and blocks are copied
back to `e.topk_pos` and `e.cand_ids`; all rank frames/statuses are validated. Rows whose
layer-20 blocks have no compact-layer reader still pay block wire bytes and validation.

## Work to remove
For a single-run solo prefill with an active `YocoPlan`, if `late_dead(row,count)` says
the step-row interval has no overlap with any compact layer-24 cone
`[begin(24, endpoint), endpoint)`, `wire_blocks` is false. Frames then carry only status
+ 512 tokens (513 words/row), cap rises to 1703 rows/rank/chunk, blocks are not sent, and
owned rows' blocks are validated locally in 426-row slices staged in the second peer slot,
folding any violation into the frame status word.

## Assumptions to attack
1. Only compact index-source layers 24, 28, 32, 36 read layer-20 `e.cand_ids`, and only
   for rows inside their non-kv_only `YocoPlan::spans` (cones of endpoints).
2. Layer-24 cones contain layer 28/32/36 cones (`begin()` shrinks with layer), and the
   endpoint set (total prompt, cuts, prefix target, emit row end) covers every reader.
3. For an active solo prefill `p0 + step_row` equals the row's absolute `abs_pos`
   (contiguous plan rows) across prefix hits, parked replay, subwindows, tiles and
   ping-pong microbatches.
4. All 3 ranks derive the same `wire_blocks` decision, chunk count, offsets/lengths and
   collective order for every layer/phase (including dual-lane pipe turns and empty
   rank slices).
5. Dead rows' stale/uninitialized `e.cand_ids` are never read later in the step, by
   prefix capture/snapshot, by layers 21-23 attention, or by a later step.
6. Local block validation in dead mode is status-equivalent to wire validation on every
   rank, including differing local page/device errors and chunk tails with zero rows.
7. The new declaration matches the definition and all old 10-argument callers resolve.

## Conditional end-to-end opportunity and counterargument
Opportunity: dead layer-20 rows skip ~80% of the layer-20 gathered payload and can cut
chunk count (e.g., 341-row chunks to 1703-row chunks), plausibly helping long pruned
prefill TTFT without touching decode math.
Counterargument: on many shapes an entire tile/microbatch is either live or dead, so
gains occur only for long prefill whose row interval lies outside the widest compact
cone; local dead-path staging adds extra D2H syncs per slice; no hardware performance is
claimed here, only CPU correctness/collective-layout proof.

## Minimal disproofs to attempt
- Find any endpoint/layer/row where `late_dead` is true but production `spans(24..36)`
  hands that row to `index_queries(compact=true)` (or any other consumer).
- Find any shape (prefix hit, cuts, emit boundary, subwindow/tile, ping-pong lane B,
  graph-eligible prefill, empty chunk tail, count=0) where `p0+row != abs_pos` or
  `late_dead` differs across ranks or from the tile span.
- Check `dist_idx` chunk layout, status/padding/token/block validation equivalence for
  wire_blocks true/false, including all 3 ranks and invalid local blocks/pages.
- Check that no reader beyond the assumed cone reads `cand_ids`; check declaration/link.

## Harness and verification
CPU-only harness under `work/d89/`:
- Include production `dist_index.hpp` and compile production `schedule.cpp` for
  `YocoPlan`/`spans`/`late_dead`/`select_cuts`.
- Bind to patched production `forward.cpp` if the 450 MiB/one-job build permits; otherwise
  bind to production `dist_index.hpp` + production `YocoPlan` and extract the exact
  `wire_blocks` expression from the patched file at build time (recording the extraction
  hash). Simulate 3 ranks with a synchronized in-process `allgather_index_chunk` stub,
  fake HIP copies, deterministic ops stubs, and run production `index_queries_dist` path
  where feasible.
- Sweep: endpoint combinations, prefix/cuts/emit boundaries, ping-pong lane A/B cuts,
  serial tiles, empty/dead tails, subwindow intersections, row ownership boundaries,
  nontarget world/shape/graph/compact cases, different local errors, malformed blocks.
- Controls: verify live path still sends/validates blocks; verify a deliberately dead-
  disabled mutant changes results; verify counterexample would fail on a wrong predicate.
- Compile-check `do_attention_layer` 10-arg default declaration and 12-arg mismatch.

## Exactness and independent validation
Compare frame layouts, per-rank bytes, token/block/status roundtrips and returned status
against an independent reference implementation of the old full-frame wire logic.
Validate all production `spans`/`late_dead` outcomes by brute force over all layers,
endpoints, rows and legal plan shapes. Preserve commands, outputs, checksums, and any
falsifier.

## Future isolated hardware protocol (not executed here)
On a separate dev/GPU host with 3 ranks and local loopback RDMA: run identical solo
prefill prompts with `HALOMESH_DIST_INDEX=1`, compare old vs patched wire byte counts,
chunk counts, completion latency/TTFT, and exact greedy token parity across cold/warm
prefix, cuts, and ping-pong; inject bad page and malformed block cases to confirm status
parity. No target compute-node or device access in this CPU task.

## Retention and fallback
Retain only if no falsifier, production link/declarations match, and status/token
behavior is bit-identical. Fallback: keep always-wire blocks (old behavior) or restrict
the dead path to shapes explicitly proven; document negative findings and untested
branches in `REPORT.md`.
