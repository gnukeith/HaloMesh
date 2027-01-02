# d121 — blind review of C14 (shared one-row page descriptor, cold prefill)

## Scope / exact inputs
- `pinned/c14` manifest `d8fa4d68...64745` (254 entries: 126 base + 127 candidate + patch), patch `f374562c...e50f8`.
- Candidate diff: `CMakeLists.txt`, `include/halomesh_kernels.h`, `hip/index.hip`,
  `runtime/src/forward.cpp`, new `tests/test_index_shared.cpp`.
- No device/HIP build/network. CPU-only executable checks + old CPU targets + test syntax.

## Path and claim to verify
Single-slot kind=1 prefill, layers 2/8/14/20 (non-compact, dense):
old `table_fill_rows(src=page_table_dev[slot], rows=m, stride=stride)` + per-row `hm_index_iu8_with_maxima`;
new skips copy, passes `table=page_table_dev+slot*kPageTableStride` with `Shared=true` (kernels `locate(row=0)`),
one-row table extent in maxima overlap check, new API `hm_index_iu8_shared_with_maxima`.
Fallback retained for decode/multi/compact/candidate_ids; layer 20 has block_ids selection but p.candidate_ids=NULL.

## Tests to build (each must have a failing control)
1. Emulator of both kernel tile shapes (v2 active-row cache + inactive prefill; legacy rows) reading real
   headers `pages.hpp`/`selection.hpp`/`reference.hpp`: shared vs replicated baseline bitwise; oracle exact;
   wrong-row control must mismatch on poisoned rows≥1; Row0 absent/OOB → HM_INVALID_ARGUMENT while rows≥1
   valid would succeed; len>n reject; zero-len / inactive rows; tied keys pin; NaN key/query scale →
   HM_NONFINITE + parity; guard row/canary table reads only row0 and <stride.
2. Host `launch_index` extent/alias matrix copied from source: shared row1 alias allowed, row0/inputs/
   misaligned rejected; strict overlap boundary; table extent = stride*1 vs stride*m; valid_pages/ratio.
3. Runtime dispatch/stride arithmetic: plan shapes (prefill/decode/multi/batch/compact); layer 2/8/14/20
   cr/ratio → stride; every reachable locate logical < stride; row-slot pointer offset.
4. test_index_shared buffer arithmetic (guards, alias span, scratch) + old CMake targets compile/run
   (`test_index`, `test_index_513`, `abi.c`) + `-fsyntax-only` of test_index_shared with HIP stub.
5. Source audit: page_table_dev write sites; shared condition / dual Prefill ensure_pages ordering;
   patch replay base→candidate exact; checksums.
6. Cost model (modeled, not speed): removed fill copy bytes + launches per 4096-row cold prefill tile and 409600.

## Artifacts
`review_test.cpp`, `stub/hip/hip_runtime_api.h`, `run.sh`, `out/` logs, `REPORT.md`.
