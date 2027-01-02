# D97 plan: corrected-token native MTP beside DSpine2 or DFly2

## Scope and inputs (read-only)
- Assignment: decide whether a corrected-token native MTP proposal can be generated beside
  DSpine2 or DFly2 on each supplied target, using metadata only.
- Targets: (T_cons) `cycle/public/params.json` + `consolidated.safetensors.index.json`;
  (T_stock) `cycle/public/ds-stock-config.json` + `ds-stock-model.safetensors.index.json`.
- Drafters: `cycle/public/drafters/{dspine2,dfly2}-config.json` and
  `{dspine2,dfly2}-model.safetensors.index.json`.
- Binder/runtime: `reference-v8/kernels/` only (`loader.cpp`, `runtime_internal.hpp`,
  `workspace.cpp`, `forward.cpp`, `spec.cpp`, `dspine2.cpp`, `engine.cpp`, `prefix.cpp`,
  `snapshot.cpp`, `runtime_ops.hip`, public headers). No other paths read.
[Local workflow details omitted.]
  no patches to inputs, no commits, no approvals.

## Current path and cost (source-grounded)
- Runtime constants are hardcoded to the stock DeepSeek-V4.1 geometry
  (kHidden=5120, kLayers=40, kVocab=129280, MTP 3x128 top-3 block-5, DSpine2/Dfly2 fused).
- `load_shards()` accepts at most one external drafter, erases `HM_HMIDX_SECTION_MTP`
  when it is present, and `build_model_table()` sizes `w.layers` to 40 with external
  drafters (`loader.cpp:2043-2060`, `1743-1747`).
- Workspace is mutually exclusive: `mtp_ring=0` and `main_hidden` has exactly one
  meaning/stride when an external drafter is loaded (`workspace.cpp:68-73`, `118-146`).
- `mtp_seed()` writes `mtp_ring` and MTP prefix snapshots; `forward_execute()` gates
  its calls and target hidden capture on `!has_ext_draft()`; `run_drafts()` dispatches
  to exactly one proposal source (`spec.cpp:250-325`, `forward.cpp:1891-1897`,
  `2992-3010`, `3290-3318`, `1474-1524`).
- Current cost of coexistence (if enabled naively): null `mtp_ring` write, `main_hidden`
  stride corruption with DSpine2, overlapping prefix/snapshot state, and one-source
  proposal ownership. Minimum required additional arena per rank is computed below.

## Work to remove / change only if justified
- Remove the flat-name collision and MTP erasure only after the checker shows the
  stock target exposes every required projection/stride for both sides.
- Do not touch consolidated target support: its metadata fails namespace, projection,
  and stride checks; adding shims would be a new model port, not a pairing fix.
- Do not mix sampled proposal distributions with one global mode selector; either
  keep one source per sequence/step or redesign per-row Q ownership explicitly.

## Assumptions
- Safetensors index files carry tensor names and shard filenames only, not shapes or
  dtypes. Shapes/stride are taken from the supplied configs and compared to runtime
  constants; actual tensor headers/shards are not read.
- "Corrected token" means the target-sampled token after a speculative rejection (or
  the bonus token when all drafts are accepted). Valid input rows are rows 0..E-1
  where E = emitted token count (capped by count); those rows, not rejected draft rows,
  alone may seed target hidden/MTP state. The corrected token is the next anchor.
- "Beside" is checked at three levels: (1) load/bind metadata compatibility, (2)
  workspace and state coexistence, (3) proposal-row ownership (one or both sources
  may own verification rows without corrupting per-depth Q or counts).
- HF index `total_size` is logical bytes, not the runtime section size after ZIP3/U2
  packing; it is not treated as the 4 GiB section cap without hmidx evidence.

## Conditional end-to-end opportunity and counterargument
- Opportunity: T_stock + native MTP + DFly2 has zero tensor-name collisions and all
  native MTP/main_proj/markov projections; after loader/workspace/prefix patches,
  corrected-token MTP seeding can run from the same valid rows as DFly2.
- Counterargument: T_stock + DSpine2 collides on 2,392 tensor names (all DSpine2
  `mtp.0..2` keys overlap stock MTP keys), and both drafters require +~384 MiB arena
  plus extra prefix/snapshot metadata. Sampled proposal mixing has incompatible Q
  representations (DSpine2 sparse vs DSpark/DFly2 dense/sharded) and slab limits (8).
- T_cons is refuted independently: 96,061 of 96,081 stock binder names are missing;
  hidden 5632 vs 5120, vocab 262144 vs 129280, 92 vs 40 layers, 1 MTP layer vs 3
  required, no DSpark projections, and no HC/DSpine2/Dfly2 target taps.

## Minimal disproof / falsifiers (all executable)
1. Namespace: generated binder name set minus inventory keys; duplicate names when
   both shards are inserted into `w.tensors` in loader order (first failure wins).
2. Projection availability: required target MTP, DSpine2, and DFly2 names absent.
3. Stride/geometry: config field vs runtime constant mismatch and runtime buffer
   stride equations (`main_hidden`, MTP `main_proj`, prefix offsets).
4. Workspace: reproduce `workspace_layout()` region sizes with the scalar plan config;
   assert `mtp_ring`/`main_hidden`/prefix capacity under current and combined modes;
   compare with PERF_LEDGER DSpark/DFly2 totals as a control.
5. Valid row ownership: finite model of post-verify `(rows, emitted)` seeding; prove
   corrected token is next anchor, accepted rows seed ring/predecessor, rejected rows
   cannot; produce an aliasing counterexample and mixed-Q failure.

## Exactness and independent validation
- No FP/model execution; no claim of throughput or acceptance. All claims are static
  metadata or deterministic integer checks with printed line citations and checksums.
- Checker is self-contained, reads only the allowed inputs, and includes positive and
  negative controls so a passing check is discriminating (e.g. T_stock+DFly2 without
  MTP passes namespace; T_stock+DSpine2+MTP fails on first duplicate name).
- Independent reviewer must rerun `work/d97/check_mtp_pairing.py` and
  `work/d97/counterexample.py` with their own blind inputs; not done by this agent.

## Future isolated hardware protocol (not executed here)
- Only after a reviewed patch: build on dev machine for gfx1151 (no compute-node
  builds), load T_stock + MTP + one drafter on 3 ranks, verify exact greedy token
  parity and sampled-vs-target exactness, prefix restore and rollback across
  rejection boundaries, then benchmark all four metrics (TTFT, decode, prefill,
  parity) with warmup and interleaved controls.

## Retention and fallback experiment
- Retain native MTP + external drafter only if metadata checks are all green and a
  patch keeps one unambiguous Q/count owner per verified row. Otherwise retain the
  current mutual exclusion (MTP-only or external-only) and fail closed; never silently
  drop MTP or fall back from one proposal source to another without recording it.
- Resource plan: taskset -c 5, ulimit -f 16384, one Python process, no large output,
  no temp files outside `work/d97/`, bounded JSON output; generated outputs stay in
  `work/d97/`.
