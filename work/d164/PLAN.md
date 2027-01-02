# d164 PLAN — layer-20 KV/global writes vs live-suffix query work

Assignment: C unconventional primary engineering, compare-v1, core 3, work/d164 only.
Inputs read-only: V=`/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels`,
pinned/c17 (base==V, candidate), compare-v1/{a113,mc1,mc2}. Nothing committed, no
[Local workflow details omitted.]

## Decision

Yes for the decoupled part, with one hard boundary. At layer 20 (`kCandidateLayer`)
the **KV source writes and global/index-key page writes for all old rows** depend only
on layer-20 input `x_norm` (layer-19 residual output): `gather_topk(wkv)` +
`pack_window` (local window KV), `project_compressor` + `hm_compress` + `comp_key` +
`rope_apply` + `ensure_pages` + `dfly_global_kv_store` + `hm_kv_pack_pages` (global
source-20 KV and index keys). They do **not** depend on layer-20 Q, index queries
(`topk_pos`/`cand_ids`), attention, WO, FFN, or the residual update.

Existing causal cones already slice layers 21..39 (`YocoPlan::spans`:
`kv_only [begin(layer,E)-127, begin(layer,E))` and full `[begin(layer,E), E)`), and
c17's `late_dead` elides layer-20 candidate-block wire traffic for rows no compact
index source reads. No existing path slices layer 20 itself: `spans(layer<=20)` returns
one full span, so every old row still runs layer-20 Q/index/attention/WO/FFN/residual
even when its layer-20 hidden output can never reach a live query at layer 21+.

Decision: slice layer 20 into (a) **source-only** spans that still do normalize,
wkv/pack_window/ring, compressor, index keys and global page writes for every old row,
and (b) **full** spans only for rows consumed by layer 21's processed spans, i.e. for
each sorted endpoint `E` the interval
`[max(0, begin(21,E)-(kWindow-1)), E)`. Keep exact original reduction shape for
source work (run on the full batch) and use the existing `ProjectionSlice` /
`prompt_shape` geometry for live spans. Keep old-layer output captures (window ring
snapshots, prefix pages, `dfly_global_kv`, draft seeds), storage (`ensure_pages`),
progress (`processed`, `pruned_target`, captures) and future continuation untouched.

## Original and strongest qualifying references

- **Original**: V (reference-v8/kernels), default runtime options (`yoco_skip=1`,
  `dist_index=0`, `pair_qkv=1`, `tier1_fusions=0`). Existing late-layer skip already
  applies to layers 21..39. Also report V with `yoco_skip=0` as the no-cone control.
- **Strongest qualifying mode**: pinned/c17 candidate (V + shared index table,
  fabric preflight, dist-index dead-block elision/direct frame), `yoco_skip=1`,
  `dist_index=1`, world size 3, solo prefill, `tier1_fusions=0`. It still executes
  layer-20 index query work, FFN and residual for all rows; its `late_dead` only
  removes layer-20 wire block payload/rounds/copies for dead chunks.
- **Candidate**: V + `layer20_decouple` patch (source-only/full layer-20 split). The
  same split composes with c17; counters report original, strongest c17 mode, and
  candidate.

## Current full path and cost (source read, not timed)

Layer loop (`target_layers` -> `PreFillSchedule` -> `target_stage` per batch/layer):
- Layers 0..20: `yoco.spans(layer)` returns full span for every row either way (V
  `schedule.cpp:80-85`). Layer 20 is `kv_src`, `idx_src`, `candidate_src`; every row
  runs wkv/pack_window, compressor/pages, Q, index_queries, attention, WO, FFN,
  `hc_post` residual (`forward.cpp:1026-1497`, `1839-2050`).
- Layers 21..39: existing cone slicing; `kv_only` rows run `do_late_kv_prologue`
  (normalize + wkv + pack_window + ring update only), full rows run attention/feed
  forward/FFN/residual; dead gaps are skipped (`forward.cpp:1919-1950`,
  `schedule.cpp:80-99`, `do_late_kv_prologue` at `forward.cpp:1034-1047`).
- For 409600-token prompt in 4096-token chunks (100 chunks), one endpoint E=409600:
  layer 20 currently processes 409600 full rows. Only [407041,409600) (2559 rows)
  can influence layer 21+ (begin(21,409600)=407168, minus 127 window). The other
  407041 layer-20 rows run Q/index/attention/WO/FFN/residual whose layer-20 hidden
  output is never read again, while their global KV/index-key pages and window ring
  state are still required for future queries/captures.

## Work to remove

Layer-20 query work (wq_a/q_norm/wq_b, index Q/weights/lengths, `index_queries`
local scoring+selection or dist-index exchange, local window+sparse attention, WO),
FFN (gate/router/MoE) and `hc_post` residual for rows outside the union
`[max(0, begin(21,E)-127), E)` of prediction/prefix/cut/emitting endpoints.

Not removed: layer-20 x_norm for all rows, wkv/pack_window + ring updates in row
order, compressor/comp_key/rope/page packing/ensure_pages/dfly store for all rows,
candidate blocks and topk needed by live rows, all layer-20 captured ring/prefix
state, all layers 0..19, all layer 21..39 spans, and all layers' storage/progress.

## Hypothesis vs rival

- **H1 (kept):** decoupling is exact and lossless because layer-20 KV source values
  are functions of layer-19 residual output, not layer-20 query/FFN/residual output;
  layer-21+ only reads layer-20 hidden state at its own processed spans
  `[max(0,begin(21,E)-127),E)`; all persistent outputs (KV pages, window ring,
  prefix captures, draft state) are preserved.
- **Rival R1:** layer-20 FFN/residual output of old rows is needed for prefix captures,
  future continuation, draft seeds, or layer-21 kv_only window rows. Counterexample
  test: capture ring at endpoints/prefix, layer-21 kv_only spans, draft seeds,
  post-prefill decode/spec continuation; and malformed hidden case (NaN/Inf in dead
  row must still fail closed at source normalize).
- **Rival R2:** removing query work changes reduction shapes / row-tile geometry of
  live rows. Mitigation: gate off small (`original<=16`) paired QKV blocks; source
  work keeps exact full-batch runs; live spans reuse `prompt_shape` + `ProjectionSlice`
  (`launch`/`tile` preserve WMMA/FP8 split-K threshold and 4096-block/grouped tile
  offsets; see `test_projection_slices` in test_runtime).
- **Rival R3:** old rows' candidate blocks or topk are still needed. They are not:
  live layer-20 rows compute their own; existing `late_dead` soundness already proves
  compact layers only read rows in their cones, which are contained in layer-20 live
  spans.

## Conditions for total improvement (no speed claim)

Per directive, one exposed phase fraction f at speed s with added cost h gives
`1/(1-f+f/s+h)` conditional on fixed overlap. Here the removed work is layer-20
query/FFN/residual rows; exposed f is unmeasured on hardware. No throughput or elapsed
time is predicted. Logical counts only (L1/L2). `h=0` expected: source pass is a
restructure of work already done for all rows, no new copy/allocation/sync; live spans
add no kernels beyond original per-row work, only span splits and ring updates moved
into ordered spans. A 3x whole-request improvement would require f,s,h such that
`f(1-1/s)-h >= 2/3`; not evaluated because f is unmeasured, and layer-20 query/FFN
alone is not assumed to be 2/3 of the step.

## Minimal disproof

Host executable from extracted actual planner (`YocoPlan` + new `layer20` method):
- For endpoint/cut/prefix/emitting endpoints, layer-20 full set equals the union of
  layer-21 `spans` processed rows (kv_only+full) per batch; source spans cover the
  complement with no gaps.
- Simulated bit-exact persistent-state trace (KV pages, ring snapshots at endpoints,
  prefix captures, draft seeds, progress) and subsequent speculative continuation
  equal original for all edge cases; deliberate planner boundary mutations
  (dropping KV/page writes, ring order, wrong left edge using begin(21) not
  begin(21)-127) must fail parity (negative controls).
- 409600 logical counters vs original and strongest c17 mode.

## Exactness

No weight/precision/quantization change, no gate bypass. Source KV/global path runs on
full batch with original runs/shapes; live spans use existing prompt/ProjectionSlice
mechanism designed to preserve reduction order; `hc_post` fused/separate kernels use
the same FMA/XOR wave order (hip/hc.hpp, hip/ops.hip). Fallback to V's original full
layer-20 path for: `!yoco.active()`, `e.pipe`/dual lane, `shape>=0`, `cp_capture`,
multiple runs, `original<=16` (paired QKV boundary), image rows, spec verify, non-text
slots. No silent fallbacks.

## Independent validation and future hardware protocol

Host harness compiled with g++ (one job, core 3 lock, ulimit -c 0 -f 16384, RSS <= 650
MiB, scratch <= 64 MiB) checks source-bound planner and state parity; negative controls
required. Future dev-machine L3 protocol (not executed): apply patch, run solver/source
tests and the existing device tests (`test_runtime`, `test_index_shared`,
`test_dist_index_caller`, `fabric_preflight`), then a dev-build matched prefill at
409600 with greedy/sampled parity and full TTFT/decode/prefill/parity four-dimensional
[Local workflow details omitted.]

## Retention and fallback

Patch kept only if planner + state parity and negative controls pass. Fallback is V's
original full-span layer-20 path at any gate/batch/pipe/paired boundary; no flag
needed for fallback since same `yoco.active()` gate. Drop patch if counterexample
found. No hardware changes, no global files, no commits.

## Evidence level

L1 arithmetic/source-bound proofs + L2 planner simulation/work counters. No L3/L4
timing, no hardware parity claim, no tok/s claim.

## Deliverables

`work/d164/`: `PLAN.md`, `patch/layer20_decouple.patch` (against V),
`patch/patched/` scratch copy, `extract.py`, `d164_harness.cpp`, `run.sh`,
`results.txt`, `REPORT.md`, `manifest.sha256`, `evidence/` logs. Consumer: C /
coordinator for next cycle review.
