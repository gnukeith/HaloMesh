# d154 blind formal C review — split prefill latent bank (mc6)

## Scope / inputs
- Pinned `cycle/pinned/mc6`: base+candidate trees, `candidate.patch` SHA
  `6e2817f79c140947410aae2fc3e92980b188061210267bb2586253bc882825a1`,
  manifest SHA `8654ac417e2734673d99449ddd86a4fb74b50e62c8f70e6202d4d01b3c983295`.
- Own work only: `work/d154/`.
- No source edits, no HIP builds, one core (2), one job, limits + flock.

## Claims to falsify
1. Existing ABI (`hm_attention`, `hm_sparse_mla`, `hm_engine_*`) unchanged;
   new split symbol only adds internal side descriptor.
2. Host plan/layout (`split_kv_layout`, `split_kv_plan`) total, memory bounded
   (bank/map <= kSoloKvWidth, tail <= kTmpBf16Bytes), gain gate exact, no
   overflow; default prefill reachable and window_tmp guaranteed built.
3. Build+index+row addressing equals per-batch LongKvBatch for every row/col:
   window, dense, overflow, duplicates, causal masks, missing page -> -1,
   malformed scale -> reject only if selected.
4. Split tail in tmp_bf16 + idx_hi non-overlapping/aligned; two-base select
   exact at split boundary; attention_heads/prefill/scalar all use helper;
   no stale reuse across chunks/layers; stream ordering valid.
5. Validation order/errors preserved on hm_sparse_mla; split rejects null/unaligned
   kv_hi, missing kv, split>n, pages/gather overlap.
6. Cost: extra per-chunk index launch + select; count launches/rows and
   continuation cutoffs; coverage ends ~450k due 64 MiB tmp tail.

## Executable CPU harness
- Include candidate `runtime_internal.hpp` + `hip/pages.hpp`; call actual
  `LongKvBatch`, `shared_kv_index`, `split_kv_plan/layout/index`, `attention_row`.
- Model kernels line-for-line (build page/status map; baseline per-batch idx;
  split idx; resolve slot->content identity) and compare column-by-column.
- Exhaustive plan/flag/limit/boundary scan + reachability + cost table.
- Negative controls: mutant gain/overflow/selected/alignment/prefill, index
  window/tbase/map/availability mutants, boundary attention_row mutant.
- Capture exact commands, logs, checksums; REPORT.md with evidence + disposition.
