# ma5 · Source-derived counterfactual for deeper-speculation deterioration at S8

Assignment A5, priority critical. Work dir `work/ma5`, core 5. Inputs: W (reference-wave8/kernels),
V (reference-v8/kernels), q01, a107, quotas. No hardware, no model execution, no services, no network.
One writer. Commit nothing. No edits to any input or to the worktree source.

## Decision this study serves

Whether "going deeper" (larger draft block) at eight concurrent sessions can *deteriorate* committed
tokens/s, and if so which of six mechanisms pays for it: expert reads, verification widening,
synchronization, proposal expense, unused rows, rollback. The decision is which measurement to run
first, not which patch to write. Nothing here is a speed claim.

## Current full path and cost (source, V = reference-v8/kernels)

1. Offer/grants: `engine.cpp:1685-1725` `batch_draft_counts` -> `spec.cpp:1096` `allocate_drafts`
   with budget `kSpecBatchRows - prefill - decodes` (576-8 = 568 at S8); per-slot limit from
   `runtime_internal.hpp:657` `draft_cap` (defaults `spec_max_active=3`, `spec_multi_k=2`,
   `runtime_internal.hpp:1520`). Verify rows per slot = `1 + granted`
   (`engine.cpp:1724`, `spec.cpp:202` `spec_verify_plan` rows = min(K+1, 513, ctx, out)).
2. Step rows R = sum over slots of (1 + granted_b). Ragged because grants differ per slot.
3. Slice: `forward.cpp:1869` `prompt_shape(e, base, n, {batch.count, base-batch.start})`; for decode
   rows `prompt_slice` is empty, so with `e.pipe` and R <= 4096 the slice is
   `{plan.rows.size(), base}` -> **the grouped decision uses the step row count, not the launched rows**.
4. MoE dispatch: `forward.cpp:1530` `if (slice.original >= e.grouped_min)` grouped, else
   `slice.tile(r0, kDedupChunkRows=64)` dedup tiles, `tile.original == 1` -> M1
   (`forward.cpp:1578-1600`). `grouped_min` default 65 (`runtime_internal.hpp:1521`), env
   `HALOMESH_MOE_GROUPED_MIN_M` range [17, kMoeGroupedMaxRows] (`engine.cpp:1171`).
5. Tile geometry: `hip/grouped.hpp` `expert_rows(m,384)` = 16 for m<=1024, 32 for m<2048, else 64;
   `tile_limit`, `tile_capacity`, `valid_span`, `schedule_bytes`.
6. Streams: dedup routes each distinct expert once and the shared bundle once per <=64-row tile
   (`linear.hip:2455-2475`, `dedup_shared_long`, `allow_split=false` in `do_ffn`); grouped tiles are
   `ceil(count_e / expert_rows(m))` and the shared stage tiles 64 rows
   (`linear.hip:1880-1912`, `if constexpr (Shared) launch<64>`); M1 streams 6 routed + 1 shared per row.

## Work to remove

Nothing is removed from any input. The study removes *attribution ambiguity*: it makes each of the six
mechanisms a separate, counted exposure with its own unknown time constant, so a net tok/s change can
be decomposed instead of guessed.

## Assumptions (all explicit, none measured)

A1 no v8 timing, no v8 exposed phase fraction, no acceptance data exist in this packet.
A2 acceptance per depth is a parameter, never a claim about the model.
A3 cache behaviour of a repeated bundle stream is unknown -> separate constants for routed and shared
   streams, never merged.
A4 byte model for rank-local shards from q01 (`q01_planner.hpp:40-52`): routed bundle 6,266,880 B,
   shared bundle 11,808,000 B.
A5 a107's draft row/phase counts are their L2 model counts, used only as labelled inputs.

## Conditional end-to-end opportunity and counterargument

Opportunity: if the R>=65 switch is the dominant cost, `HALOMESH_MOE_GROUPED_MIN_M` moves it with no
code change, and a matched A/B at fixed R isolates it exactly. Counterargument: the switch is nearly
free under dispersed routing (tiles == distinct) and only expensive under concentrated routing, so a
null result at R=65 does not clear the mechanism. Both are tested here.

## Minimal disproof

A matched pair (identical rows, routes, grants, commits) at R=65 with grouped_min 65 vs 66 that shows
no step-time difference refutes "dispatch family is the cause" for that configuration. A step at R=63
vs R=64 that shows a jump refutes this read model.

## Exactness

No floating point enters any counted quantity; all exposures are integers. Timing constants stay
symbolic and are only solved in exact rationals.

## Independent validation

The geometry probe compiles the shipped `selection.hpp`/`grouped.hpp` unmodified on the host and the
model asserts its transcription against it. q01's port is cross-checked, not trusted.

## Future isolated hardware protocol (not run here)

Gated, reviewed, observation-only: log per-step R, family, launches, granted/accepted per slot, draft
phases, committed tokens; run matched grouped_min pairs; no content, no identifiers.

## Retention and fallback

Keep the current engine. If the probe disagrees with the transcription, the model is void and the
disagreement is the result. Negative results are retained.
