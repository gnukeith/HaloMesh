# d160 plan — split-prefill launch-failure and predicate revision

## Scope and decision

Implementation lead for the next split revision, production files only in
`work/d160/candidate/`. Input revision: pinned mc6 candidate
(`manifest.sha256` `8654ac417e2734673d99449ddd86a4fb74b50e62c8f70e6202d4d01b3c983295`,
`candidate.patch` `6e2817f79c140947410aae2fc3e92980b188061210267bb2586253bc882825a1`).
Independent reports: a137 (return for revision) and d154 (pass with tests/cleanup
follow-ups). No speed claim, no deployment, no test-tree or CMake edit.

Minimal incremental patch against mc6 candidate addressing four review items:

1. **Immediate launch failures (a137 finding 1).** `attention_kv_build_split`
   and `split_kv_indices` are new void launch wrappers; `forward.cpp` calls the
   build, remap and attention in sequence without per-producer status. Return
   `hm_engine_status_t` from both wrappers, check `hipGetLastError()` immediately
   after each launch (matching `decode_kv_prep_m1` / `attention_kv_build_direct` /
   `ring_update_and_shared_indices`), reject impossible zero grids / empty
   batches with `HM_ENGINE_E_INVALID`, and propagate the status before the next
   operation.
2. **Stale indices (a137 finding 1).** A failed or skipped remap currently leaves
   previous chunk/layer indices in `e.attn_idx_batch`; an in-range stale value can
   pass `attention_index` and be consumed. Stage every chunk's remaps into a
   disjoint slice of `e.attn_idx_batch` (`<= count * (kWindow+kIndexTopK)` for
   `count <= kAttnBatchRows`), check each remap status, and launch zero attention
   consumers if the build or any remap fails. A later remap failure now leaves
   service behavior unchanged (no consumer launch) rather than only stopping
   subsequent chunks.
3. **Distributed root exclusion (a137 finding 3).** Replace `e.owner != nullptr`
   (lane B pointer, unrelated to distributed indexing) with the exact
   `dist_idx::eligible(e.dist_index, root.cfg.world_size, root.cfg.rank, count,
   (p0+count)/cr, layer > kCandidateLayer, graph || root.cp_capture(), prefill)`
   predicate used by `index_queries`. Excludes the distributed root as well as
   secondary lanes whenever distributed scoring is active; keeps split for
   non-distributed cases, including secondary lanes with distributed disabled.
4. **Unused fields / unreachable guards (d154 finding 3).** Remove diagnostic
   `SplitKvPlan.batch_rows/split_rows` (compute as locals in `split_kv_plan`),
   remove constant-false `SplitKvRequest.graph/multi` fields and their dead
   condition terms, and remove the unreachable `o >= overflow` return in
   `k_attn_kv_split_build` (grid is exactly `win_span + dense + overflow`).

## Current full path and cost (unchanged by this revision)

Base per-batch path materializes `~513*cnt + 127*chunks` rows per layer in the
shared bank (for large cnt) and per-batch builds; mc6 split path moves only the
overflow tail into `tmp_bf16` and adds one bank build launch plus `j` remap
launches (net +1 launch per participating layer). For target shape
`p0=409600, cnt=4096`: rows `2,109,376 -> 209,023` (10.09x), tail 44.14 MiB,
one extra launch. Evidence for mc6 so far is L1/L2/L3 host model only; no
measurement of gfx1151 wall cost, I-cache/register pressure or device parity.
This revision removes no device work and adds no device launch or persistent
allocation; it only makes failures observable and removes dead predicate terms.
Overhead: one status check per new split launch and one additional host loop over
at most 64 chunks (cheap; no extra sync, no extra memory).

## Assumptions / invariants

- ABI unchanged: `include/halomesh_kernels.h` untouched, `sizeof(hm_attention)`
  and C entry points unchanged; `halomesh_kernels_internal.h` unchanged.
- Exact device path unchanged: `attention<false>` and `attention_prefill<false>`
  folds preserve original single-base address arithmetic; `attention_row<true>`
  is unchanged; split=false validation in `hm_sparse_mla` is byte-for-byte the
  original conjunction. The only device-body change is deleting the unreachable
  tail guard.
- Invalid operand validation: `hm_sparse_mla` / `hm_sparse_mla_split` checks
  unchanged; new host wrappers reject zero build grid and zero/zero remap batch.
- Lifetime: `kv_hi` begins at `tmp_bf16`; `idx_hi` begins at
  `tmp_bf16 + overflow*kHeadDim` (elements), total tail bytes
  `overflow*1028 <= kTmpBf16Bytes`; nothing writes `tmp_bf16` between build and
  the last attention launch; every window/dense/tail row and map entry is
  rewritten each participation. All chunk index slices are rewritten before any
  attention launch.
- Stream ordering: build, all remaps and all attention launches are on the same
  lane stream; no new sync/fence needed. `e.attn_idx_batch` capacity is
  `kAttnBatchRows*(kWindow+kIndexTopK)` int32, which bounds staged chunks exactly.
- Predicate: `distributed` is true exactly when `index_queries` would select
  `index_queries_dist` for that run; caller uses the same `dist_idx::eligible`
  expression and root engine configuration as `index_queries`.
- Native arithmetic and weights untouched; no fallback from split to another
  path is added (rejected shapes still use the original per-batch route).

## Hypothesis vs rival

- Hypothesis H1: immediate status propagation plus pre-staged remaps eliminates
  stale-index consumption and makes failure paths testable without changing
  successful-path outputs, launches, memory or arithmetic.
- Rival R1: keep the sequential remap/attention loop and only add status checks.
  R1 prevents consumption by a failed chunk and later chunks, but still launches
  earlier-chunk attention consumers before a later remap failure is discovered;
  staging makes the "no consumer after any preparation error" property total at
  negligible host cost. R1 is the smaller diff but weaker failure property.
- Rival R2: rename `distributed` to `secondary_lane` and permit distributed-root
  splitting. Not chosen: assignment explicitly asks for distributed-root
  exclusion; exact eligibility keeps the option open only when distributed
  scoring is not actually selected for that shape/layer.

## Conditions for end-to-end improvement (not claimed here)

Lossless prefill improvement requires exposed per-layer row-materialization work
to dominate the extra launch + uniform address select, and whole-task timing to
improve after fixed overlap: need `f(1-1/s) - h >= 2/3` for 3x overall, where
`f` is measured exposed phase fraction, `s` phase speedup, `h` normalized added
cost. None is measured here. Split path must also match native greedy/sampled
outputs and errors with guard active on identical builds; no hardware run is
performed in this role.

## Minimal disproof / fixture

Separate executable CPU fixture `fault_fixture.cpp` compiled with host g++
against patched candidate headers (no HIP build, no device code). It executes the
actual production `SplitKvRun::run()` control flow (moved from `forward.cpp` so
the fixture runs the real host sequence), actual `split_kv_plan`,
`split_kv_layout`, `split_kv_index`, `LongKvBatch`, `attention_row` and
`attention_index`. Mock kernel-wrapper boundaries run field-for-field CPU
models, inject faults and record calls:

- build launch failure (`HM_ENGINE_E_HIP` / `HM_ENGINE_E_INVALID`): no remap, no
  consumer;
- first and later remap launch failure: no consumer at all; stale prefilled
  indices never read; returned status exact;
- remap/attention zero/edge guard behavior in `SplitKvRun`; attention failure
  stops subsequent consumers;
- successful multi-chunk run: every remap slice is disjoint and within capacity,
  every attention descriptor and every consumed index is fresh and resolves via
  `attention_row<true>` to the exact freshly built bank/high row; `tmp_bf16`
  tail map begins at `overflow*512` uint16, ends at `overflow*514`, guard words
  untouched; `kv_hi`/`idx_hi` alias is exact; stale buffers poisoned before each
  run are fully overwritten;
- plan gates: exact 2x boundary accepted, max overflow 65280 accepted / +1
  rejected, distributed-root eligible shape rejected only when `distributed`
  true, selected/prefill/alignment/cr/count/context guards rejected;
- negative control: patched copy with the remap status check removed must make
  the fixture fail (stale consumer launched).

## Exactness / negative results

Any difference in split=false descriptor validation, ABI layout, bank row bytes,
slot order, mask handling or native BF16/FP arithmetic is out of contract. The
fixture must fail closed if fault injection is ignored; its negative control is
required to prove the assertions are live. No invented device timing; no claim
that host checks prove HIP launch semantics. `.hip` compile/device checks remain
for integration (handoff C) under independent review.

## Evidence level and next consumer

- Level: L2 simulation / L3 host prototype only for control flow/lifetime/plan;
  L1 counts for layout and launch counts previously established by a137/d154.
- Next consumer: C integration owner applies `d160.patch` to pinned mc6
  candidate, separately owned tests add repository tests/CMake registration,
  rebuild runtime + matching kernel archive, host build + device parity/timing
  trial under mandatory paired independent review. Retain base until qualified;
  fallback is existing per-batch route (no silent fallback added).
