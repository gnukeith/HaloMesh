# A85 independent review plan (d104)

Pinned review target: `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/a85` (manifest SHA256 f491d189... verified, candidate.patch 99b7dc6a...).
Baseline vs candidate: 3 files only (`include/halomesh_kernels.h`, `hip/index.hip`, `runtime/src/forward.cpp`).

## Questions to falsify
1. Shared locate row0 == base replicated tmp row `r` for every reachable (m,n,source,length,block/col) under real `pages.hpp::locate`, including invalid/absent pages and ragged lengths.
2. Shared dispatch never loses `Shared` (legacy Rows=4/8 and v2 Rows=16), header/API validation rejects keys/candidates/candidate_ids/null/unaligned, overlap predicate is exactly row0 (`1*stride*4`) not `m` rows.
3. Callsite guard (`!batch && !compact && slots==1 && kind==1`) implies one table row source and no table mutation until stream completion (ensure_pages before, no rollback in prefill), rows all map from same slot row0.
4. Arithmetic/FP order unchanged: diff touches only template plumbing + locate row + table byte count; kernel math lines hash-identical; CPU score model base vs shared bit-exact.
5. Memory/lifetime: page_table_dev row0 stride >= index_stride/used pages; dual lane B shares pointer read-only after event start; no overlap with maxima/logits/q/weights/lengths/pages/table.
6. Performance integrity: copy elimination real (one kernel + m*stride*4 B), shared grid identical; no new sync/fallback.

## Controls/artifacts (all under work/d104)
- `gen_extract.py`: extracts real `launch_index`/`query_tile`/wrappers + guard expr from pinned candidate, textual kernel-launch stubs only.
- `a85_test.cpp`: host executable including real `hip/pages.hpp`; dispatch/validation/overlap boundary tests, locate/table equality full small grid + boundary samples, invalid page/alias/stale-tmp/mixed-row controls, bit-exact CPU tile score model, callsite guard table.
- `source_checks.py`: hashes, diff scope, arithmetic-line unchanged, writes/lifetime/ownership assertions.
- Run on CPU 11, one job, ulimit -f 16384; concise output -> `evidence.txt`.
