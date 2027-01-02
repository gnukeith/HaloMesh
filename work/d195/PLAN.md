# d195 PLAN — layer-20 source prefix × C18 SplitKv composition

Assignment: compare-v1 wave-b D195, C core 2, work/d195 only. Inputs read-only:
Q=`compare-v1/d164` (patch), V=`reference-v8/kernels`, C18=`pinned/c18` (base+candidate).
No network/devices/HIP/Rust builds; CPU g++ one job under `flock -x limits/2 taskset -c 2`.
Committed: nothing. Consumer: coordinator C.

## Decision to produce
1. Rebase/apply `d164/layer20_decouple.patch` on C18 candidate (`runtime_internal.hpp`,
   `schedule.cpp`, `forward.cpp`) and widen C18 `split_kv_plan` from cr==2 to cr==1|2 with
   `n_run=(w_end+1)/cr` (the rest of SplitKv already takes `cr`/`source`; `gather_latent`
   and per-batch build already use `source==HM_SOURCE_20 -> ratio 1`). Delta stays small:
   only the d164 feature + 2-line ratio gate/comment.
2. Executable exact-source CPU differential: extract actual `YocoPlan::layer20/spans`,
   `split_kv_plan/layout/batch_rows/index`, `SplitKvRun::run`, `LongKvBatch`,
   `shared_kv_index`, `attention_row`, `attention_index`, `dist_idx::eligible`, and the exact
   `do_attention_layer` branch/split-request/packed-pointer expressions from base C18 and
   composed tree. Simulate row-tagged KV/window/page/query/FFN state per chunk; compare
   candidate vs C18 baseline on **resolved KV row tags per query row/column** + hidden/ring/
   pages/captures/layer-21 boundary, and split-run vs per-batch on same inputs.

## Hypothesis vs rivals
- H1: layer20 source prepass writes packed/pages/keys full-chunk; kv_only spans advance ring
  only; live span uses `packed + (base-batch.start)`; C18 split branch then sees live `p0,cnt,
  cr=1,source=20`, and SplitKv's bank/tail/remap is bit-identical to per-batch at every col
  when overflow fits (E~164k..228k live spans hit split; E=409600 tail overflows -> fallback).
- R1 (size/offset): packed offset/seam/ring misses late prefix rows -> earliest col tag diff.
- R2 (split map): dense/tail/window slot map or window_tmp w_start off by one at cr=1 ->
  earliest row/col resolved KV tag diff (never just counts).
- R3 (gating): distributed/selected/prefill/alignment/gain/overflow/multi/owner/shape/
  original<=16/late_flags=0 must leave C18 or full path exact; cr=2 golden unchanged.

## Scenarios (earliest violation on per-row/per-col trace)
aligned-late-chunk E=167936 (p0=165377 live split), chunk seam inside live (923+1636 rows),
late-prefix-only chunk+live trailing, E=409600 last chunk (overflow -> per-batch), small E=3000
tier1 direct path, nonzero p0/batch.start, concurrent 2-slot step (fallback), ratios 2 layer19
split-vs-perbatch + golden, build/remap/attend faults + invalid-scale sentinel + source error,
all inactive flags, source-text mutants (live-127, packed offset, split map, kr=2 misuse).

## Deliverables
`work/d195/`: PLAN.md, `layer20_decouple_c18.patch`, `extract.py`, `d195_harness.cpp`,
`run.sh`, `results.txt`, `REPORT.md`, `manifest.sha256`, `patch/` copies.
