# D92 plan: single-fork verification plan (production-facing)

## Scope and inputs
- Own `work/d92/` only; CPU 0 (`taskset -c 0`); no HIP/Cargo/installs/network.
- Read-only inputs: `review/cycle/{a02,a72,a06}`, `review/reference-v8/kernels`.
- Reference-v8 production path inspected: `runtime/src/runtime_internal.hpp`,
  `runtime/src/forward.cpp`, `runtime/src/spec.cpp`, `runtime/src/engine.cpp`,
  `runtime/src/prefix.cpp`, `runtime/src/dspine2.cpp`, `runtime/src/math.cpp`,
  `runtime/src/runtime_ops.hip`, `include/halomesh_{engine,kernels}.h`
  (read-only; no engine edits).

## Current full path / cost (v8 linear contiguous chain)
- `spec_verify_plan` (spec.cpp:202-217) builds V = K+1 contiguous rows starting at
  `s->processed` (anchor `tok0` row 0, drafts rows 1..K). `engine.cpp:1861-1890`
  materialises `RowPlan` rows at `abs_pos = p0+k`.
- Forward pass snapshots `SpecPages(seq.pages, p0, V)`, `eng_hist[3]` and full
  `comp_state` (`forward.cpp:2837-2848`), then eagerly writes speculative window
  ring/journal (`forward.cpp:1167-1225`, `runtime_ops.hip:5270-5286`), pages
  (`ensure_pages`, `forward.cpp:581-597`), `eng_hist` (`forward.cpp:2925-2945`)
  and compressor state (`runtime_ops.hip:5216-5223`).
- On rejection (`valid_rows < V`), production restores a contiguous suffix:
  `window_restore_span(..., valid_rows, V-valid_rows, run.row0)`
  (`forward.cpp:3245-3247`, `runtime_internal.hpp:2339-2344`), replays
  compressor state for prefix rows `0..valid_rows-1` (`forward.cpp:3251-3258`),
  rolls back pages via `SpecPages::rollback(..., valid_rows)`
  (`runtime_internal.hpp:1710-1730`), and rebuilds `eng_hist` from `snap.hist`
  plus prefix tokens (`forward.cpp:3263-3277`).
- Drafter/router predecessor save takes the last verifier row
  `row = first + count - 1` (`forward.cpp:2247-2259`, `dspine2.cpp:1228-1246`);
  MTP seed takes `valid_rows` prefix rows (`forward.cpp:3288-3290`).
- TokenHistory suffix n-gram index is only appended in `TokenSink::emit`
  (`forward.cpp:2732-2760`, `spec.cpp:944-998`); it has no rollback API.

## Why contiguous masking is insufficient
Siblings at the same absolute position alias in `seq.pages`, `window_ring`, and
`comp_state` (ratio-2 compressor pairs use absolute position parity,
`runtime_ops.hip:812-846`; pairs would mix sibling rows). `SpecPages` and
`greedy_commit_count`/`spec_valid_rows` assume one contiguous chain; attention
tree masks (`halomesh_kernels.h:310-319`, `hip/pages.hpp:59-60`, limited to
<=16 rows, `forward.cpp` always passes `pa.tree=nullptr`) fix only key visibility,
not storage, compressor pairing, n-gram history, predecessor row or rollback.

## Work to remove / replace
- No generic tree simulator. Only a single fork: shared trunk tokens followed by
  two candidate continuations with fixed row layout.
- Replace contiguous rollback assumptions with explicit per-row
  commit/rollback map, branch-local KV/compressor/engram shadows, per-row
  router/drafter outputs, and accepted-leaf predecessor selection.

## Design (smallest production-facing)
1. `single_fork_plan.hpp` (extractable header; includes production
   `runtime_internal.hpp` and uses production constants/types):
   - `SingleForkPlan`: `p0`, anchor row 0, `shared_len` shared trunk tokens,
     two `ForkBranchPlan` continuations (`tokens`, `len`, `base_row`,
     `leaf_row`, `leaf_depth`, `leaf_pos`), fixed `layout[rows]` of
     production-shaped `RowPlan` + depth/parent/branch/ancestor key ranges
     (<=2 contiguous row ranges; sibling rows excluded).
   - Shape-stable leaf positions: layout geometry, row count, branch base rows,
     leaf rows/depths/positions are pure functions of `(p0, shared_len, lenA,
     lenB)`, independent of token values/target outcomes.
   - `ForkCommitMap` built from verification walk result: `keep_rows[]` in
     accepted depth order, `valid_rows` (= kept input rows = emitted tokens),
     per-row keep/rollback masks, accepted branch, predecessor row, n-gram
     tokens, emitted tokens, branch row dispositions, page/ring/compressor
     rollback/commit descriptors.
2. Explicit isolation + no sibling artifacts:
   - KV: shared overlay rows 0..shared_len; branch A/B write only their own
     row banks/page overlays; attention reads committed prefix + own ancestor
     ranges. Commit promotes accepted path rows and releases rejected overlay
     pages; rollback drops overlays (no sibling bytes in `seq.pages`/ring).
   - n-gram: verification computes branch-local `eng_hist` shadow; TokenHistory
     is never appended during verification. Commit emits tokens in order and
     rebuilds `eng_hist` from snapshot + commit-map tokens (production
     `eng_hist_rollback` takes accepted-path tokens, not row prefix).
   - compressor: branch-local shadow `comp_state` seeded from post-trunk
     snapshot; each branch steps from its own parity state (no cross-branch
     pair). Commit restores snapshot and replays only commit-map keep rows via
     saved per-row comp inputs; rejected branch inputs never applied.
   - router: per-row route outputs (`route_topk_ref` on production kExperts=384,
     topK=6, 40 layers) in plan row scratch; unique expert loads counted over
     executed rows; only accepted predecessor row's saved route/topk can enter
     drafter state.
   - drafter: per-row saved x_norm/topk/pos in plan scratch; commit installs
     only `predecessor_row = keep_rows[valid_rows-1]`; rejected leaf never
     installed; `pending_drafts/q` cleared as production.
3. Host differential harness (`fork_differential.cpp`) compiled CPU-only with
   production `math.cpp` host helpers. Models active structural state with
   production dimensions/constants (`kWindow=128`, `kLayers=40`, `kKVDim=512`,
   `kSpecMaxRows=513`, `kSpecBatchRows=576`, `kSpecSnap*`, `SpecPages`,
   `RowPlan`-compatible layout, `TokenHistory`, `eng_hist`, `MoeBucket` count);
   uses deterministic digest KV payloads instead of GPU FP8/FP32 kernel math
   (structural exactness only, no claim of numerical kernel parity or hardware
   speed). Compares fork against unmodified linear path (eager positive path and
   eager rollback) and serial target oracle.

## Assumptions / counterarguments
- Assumption: fixed deterministic host target logits depending on KV, comp
  state and engram history make any sibling artifact observable; linear path
  is an independent implementation of v8's eager contiguous logic.
- Counterargument: branch isolation costs extra shadow state and may lose the
  page reuse benefit of eager writes; single fork may not beat a linear chain
  on decode throughput unless fork hit rate amortises extra verification width,
  unique expert loads and rollback. Conditions are quantified.
- No deployment, merge, approval, or sign-off; no hardware claim.

## Minimal disproof
- Test fails if any fork scenario (A accepted, B accepted, rejection in shared
  trunk, rejection at fork, rejection inside A/B, EOS, max_tokens, page
  boundary, p0 odd/even parity) produces tokens or persistent state differing
  from the linear path/serial oracle, leaks pages, or leaves any rejected
  sibling token/route/compressor/engram/drafter artifact.
- Negative controls must fail: shared-page table + mask only, contiguous
  suffix rollback, compressor pair mixing, eager TokenHistory/eng-copy append,
  last-row predecessor save, identical-branch double commit, page release leak.
- Positive control: identical-token branches commit once canonically, match
  linear path exactly, no duplicate history/state.

## Independent validation
- Pure host artifacts under `work/d92/`; deterministic seed; checksums and
  exact commands in REPORT.md. A reviewer can build one host binary on CPU 0
  and inspect/run all controls without GPU/HIP/Cargo.

## Future isolated hardware protocol (not executed here)
- Only after separate approval and pre-deploy gate: host-checked header
  patch to `runtime_internal.hpp`/`forward.cpp` + tree-mask wiring; run
  separate A/B on dev GPU with exact greedy/sampled parity, then cluster
  no-compile protocol. Metrics: TTFT, decode tok/s solo + slowest stream,
  prefill, parity, unique expert loads, rollback bytes/rows; never infer from
  this host model.

## Retention and fallback experiment
- Retain single-fork plan header + differential harness + negative/positive
  controls. Fallback: if branch-local isolation cannot be integrated without
  hurting linear path, keep linear chain path unchanged and gate fork plan off;
  header's `validate_single_fork_plan` must fail closed on any violation.
