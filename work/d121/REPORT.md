# d121 — blind review C14 (shared one-row descriptor, cold prefill)

## Exact-hash disposition (verified)
```
manifest.sha256  d8fa4d6805598c66b7222697eae6bf1a609bc55e5ae328b98a2b7ab36ad64745
candidate.patch  f374562cfecd05af8f0db30958f9284f098686d96a5ac143261d2c3d1f3e50f8
sha256sum -c manifest.sha256: 254/254 OK (126 base, 127 candidate, 1 patch)
patch -p1 base -> candidate: exact, diff empty, exactly 5 files
```
| File | Base sha256 | Candidate sha256 |
|---|---|---|
| CMakeLists.txt | ec7daab0…8b7ca5 | 68a37598…5f8629 |
| hip/index.hip | 85caadd8…9b9d60 | 7298e52a…2ba8c |
| include/halomesh_kernels.h | fb7367e3…8acd | d4bd9a05…61c9b |
| runtime/src/forward.cpp | 49c99a73…7d718 | ae827a15…a70d673 |
| tests/test_index_shared.cpp | — | be890e91…416e |

Exact logs: `out/hashes.txt`, `out/patch_replay.txt`, `out/artifact_hashes.txt`.
Artifacts: `PLAN.md`, `review_test.cpp`, `source_audit.py`, `run.sh`, `stub/hip/hip_runtime_api.h`, `out/*`.
Command: `./run.sh` (taskset core 2, ulimit -v 800 MiB, -f 16384); `review_test`: `{"correct":true,"checks":210403}`.

## What the diff does
Single-slot kind=1 non-compact prefill (`layers 2/8/14/20`; layer 20 still dense + `sel.block_ids`):
`table=` `page_table_dev[slot]` row (stride=`index_stride(n,cr)`) instead of `table_fill_rows` copy into
`seq_page_table_tmp`; kernels `locate(..., Shared ? 0 : row)`; maxima overlap checks table extent `stride*4`
not `stride*m*4`; new `hm_index_iu8_shared_with_maxima`. Decode/multi/batch/compact/layers>20 keep old entry.

## Findings — blocking
None found. Every reviewed contract holds:

- **ABI/caller**: additive C symbol in header, structs unchanged (`test_abi` rc=0); old `hm_index_iu8_with_maxima` + `table_fill_rows` retained; `run.seqslot=s->slot`; caller passes `page_table_dev + slot*kPageTableStride`; lane_b uses owner plan. Kernels are internal (`namespace {}`), runtime.map unchanged (`local:*`).
- **Bounds/alignment/alias**: shared entry rejects null/misaligned maxima, `keys`, `candidates`, `candidate_ids`; `valid_pages`/ratio bound preserved; bytes `m*ceil(n/8)*4`; reads `logical<stride`; exact grid alias matrix: row1 alias allowed/shared, reject per-row; row0/input/misaligned/1-word tail rejected; strict adjacency allowed.
- **Stride/lifetime**: `stride = ceil(n*cr/128)` equals `max reachable locate logical + 1` for both (cr2/ratio2) and (cr1/ratio1), ≤kPageTableStride; slot255 row pointer within table. Writes to `page_table_dev`: seq_lookup memset (stream, pre-step), restore_prefix memcpy (stream, pre-layer), ensure_pages `k_store_u32` (stream, before pack/index; dual upfront before start event→b waits), rollback store only `!prefill` spec verify. Layers 8/14/20 allocate no new logicals after layer2 for the same range; dual pipe skips repeat writes. No post-launch writer found.
- **Inactive/errors/parity**: 88 shared/replicated cases ×3 emu (bitwise), wrong-row control mismatches rows≥1; row0 absent/OOB → `HM_INVALID_ARGUMENT`, per-row control differs on rows≥1 while replicated matches; len>n reject; zero-len/newest pin; NaN key/query → `HM_NONFINITE` + parity; `ref::index` bitwise oracle; guard rows untouched; only row0 locate reads.
- **Tests/C12 defects**: `test_index_shared` syntax OK `-Wall -Wextra` (stub HIP); all outputs via `Buffer::read()` (no host `.p[` deref), IDs sized `m*{512,2048,width}`, maxima `(m+1)*width+2`; row1 span fits table+peak; old CPU targets compile/run (`test_index` 576 bins, `test_index_513` SUMMARY rows=770, `abi` rc=0); CMake old targets intact, index_shared linked, defaults `gfx1151`, Tier1 OFF.
- **Modeled win** (formulas from `index_chunk_rows/step/stride`, not speed): 4096-row tile removes 2,097,152 B copy + 4 `table_fill` launches; 100×4096 (409600) removes 10,590,617,600 B + 6,554 launches (sum descriptor row0 extent/launch 55.8 MB). 409600 prompt = 100 tiles; tail tiles excluded.

## Limitations (non-blocking)
1. **No device/HIP build run**: kernel device compile + `test_index_shared` execution unverified; CPU emu/syntax only. Residual risk: template compile/wave branch (low).
2. **Lifetime not asserted at runtime**: relies on stream order + layer2 page population; future write inside step/parallel stream would need re-audit. Prefix/dual paths audited by source, not device trace.
3. **Test size/duplication**: 523-line fixture duplicates `IndexSlots`; device-only ctest fails CPU-only runs (existing device tests same pattern).
4. **Gain source limited**: skips copy+launch; locate still per row/64-slice (row0 cache-resident). Short prompt gain small (4 launches/2 MiB); no TTFT/prefill measurement.

## Smallest next validation
1. Dev build: `cmake -S . -B build && cmake --build build --target test_index_shared test_v16 test_index test_index_513 test_abi`, run on device (one job/taskset) — confirm target actually compiles against real HIP and passes.
2. One 4096-row single-slot cold prefill A/B (base vs C14), bitwise logits/maxima/tokens/mask/blocks + launch count `table_fill_rows`: expect 4 fewer launches, copy bytes ≈ model, exact parity; then 5-run gate TTFT/prefill tok/s.
