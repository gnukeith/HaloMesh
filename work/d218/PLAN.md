# D218 | C | 2026-12-30 | CPU 7

1. Read C19 candidate `runtime/forward.cpp` dispatch, `runtime_internal.hpp`
   `LongKvBatch`/`split_kv_plan`, `runtime_ops.hip` `k_attn_kv_build_batch`.
   Confirm the only duplicate work in the unselected chunk loop is the 127-row
   overlap per following chunk; `selected&&reuse` already reuses map+topk.
2. Hypothesis: bank window rows by absolute `pos % 191`, picks at
   `191 + row*max_picks`; first chunk writes full `span`, later chunks write
   only their `rows` new packed rows. Packed ring/window_tmp stays source of
   truth; only index values are remapped in the same launch; no extra
   launch/barrier/storage, no cross-layer state.
3. Rival/falsifier: 190 slots must alias oldest neighbor on span/wrap; one
   extra wrap per window index and one row-slot modulo may cost more than 127
   saved unpacks; if C19 dispatch sends all useful chunks to shared/split there
   is no exposure. Test exact slice: original vs roll191 vs roll190; first
   tile (span 191), wrap, 127/128/129, partial/32-grow chunks, cr 0/1/2, pages,
   latent/scale faults, selected vs split vs nonselected dispatch, all raw
   BF16 bits/signed zero, outputs, canary no-foreign-read.
4. Count C19-dispatch exact chunks (4096/8192 pingpong+solo cold) NEW vs C19:
   unpack rows/bytes, window x-blocks, index remaps + wrap ops, pick-row
   offset ops, launches, capacity. No timing claim (L3 host correctness, L1
   count). Deliver 3-file patch to C plus `d218.cpp`, `run.sh`, manifest,
   REPORT with residual gaps and next named hardware A/B.
