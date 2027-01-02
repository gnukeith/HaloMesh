# A85 independent review (d104)

## Pinned inputs / checksums
- Directory: `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/a85`
- `manifest.sha256` SHA256 = `f491d189044bf96df4ed2fdf4c3b5190dcc5a48b68ff02987ba67d6ee841889f`
  - `sha256sum -c manifest.sha256`: rc=0, 253 OK, 0 non-OK (`manifest_check.txt`).
- `candidate.patch` SHA256 = `99b7dc6a81707d99ad0dec43b9a656bac58e267814d794a229c43b86a1b8f727`
- Changed files vs base: exactly 3 (`hip/index.hip`, `include/halomesh_kernels.h`, `runtime/src/forward.cpp`).

## Disposition
**Independent source-review disposition: PASS (no blocking correctness/FP/lifetime/alias defect found).**
Non-blocking findings F1-F4 below. Approval is limited to this source review of the exact pinned revision; device/build/perf gates remain (see end).

## What is actually saved
- Base (`forward.cpp:676-679`) enqueued `table_fill_rows(tmp, page_table_dev+slot*8192, m, stride, stride)`; `runtime_ops.hip:861-865 k_table_fill` always writes `dst[r*stride+c] = src[c]` (row 0 replicated), so all non-batch rows already had identical bytes to `page_table_dev[slot*8192 + 0..stride)`.
- Candidate (`forward.cpp:670-708`) when `!batch && !compact && slots==1 && kind==1` points `ip.pages.table` at that row 0 directly, skips the copy kernel, and calls `hm_index_iu8_shared_with_maxima`; kernel `locate` uses row `Shared ? 0 : row` (`index.hip:129,261`), with `Shared` threaded through `index_tile`→legacy/v2 (`index.hip:439-442`).
- Removed work: 1 launch + `m*stride*4` device B per chunk; grid/threads/WMMA/LDS/score order unchanged. Locate row0 also drops per-row `row*stride` index arithmetic.
- No new buffers or accounting; `maxima` bound unchanged (`forward.cpp:703-707`); overlap check narrows table bytes to row0 exactly (`index.hip:774`: `stride*(Shared?1:m)*4`).

## Executed evidence (all local CPU 11, one job, ulimit -f 16384; `evidence.txt`)
Commands: `taskset -c 11 python3 source_checks.py`; `taskset -c 11 g++ ... a85_test.cpp -o a85_test && taskset -c 11 ./a85_test`; `gcc -std=c11 ... -fsyntax-only cabicheck.c`.
- `gen_extract.py`: extracts verbatim host `launch_index/query_tile/wrappers` (`index.hip:756-819`, only `<<<>>>` stubbed) + guard expr (`forward.cpp:670-671`); includes real `hip/pages.hpp`/`selection.hpp`.
- Dispatch: every m=1..65535 → `Rows=4/5-8=8/9+=16`, `Shared=true`, dense Emit, grid `ceil(n/64) × ceil(m/Rows)`; m=1..1024 shared vs with_maxima match; `hm_index_iu8` m=1 only iu8 path. Negatives reject with 0 launches: keys/candidates/candidate_ids, null/unaligned maxima, misaligned q/weights/lengths/logits/data/table, m=0/65536, n=0/MAX+1/`>MAX/ratio`, stride/pages 0, source=4, null ctx; upper bounds `n=MAX/2(ratio2)`, `n=MAX(ratio1)` accepted.
- Alias boundary: maxima touching table row0 before/after OK, overlap row0 by 4B reject; at row1 start: shared OK, base reject (`m=4`); row4 start both OK; touch vs 4B overlap for q/weights/lengths/logits/pages.data as expected.
- Real `hm::locate`: 3,589,423 address compares (small exhaustive m/n/source/lengths + large n up to 1M, m up to 64): base tmp row r == shared row0 bit-for-bit offsets/validity; 3,382 invalid-page hits (UINT32_MAX, `page_count`, `page_count+k`, short stride) identical false; page `page_count-1` valid; stale tmp `0xdeadbeef`; mixed distinct row1..m-1 diff control=70,681 (base/source already row0; shared matches).
- CPU tile score base(tmp rows) vs shared(row0): 24,038 FP32 outputs bit-identical (memcmp on bits, -inf/NaN handling, 536 invalid rejects); source diff confirms zero arithmetic lines changed (24 index.hip diff lines only Shared/locate/overlap).
- Guard truth table root+laneB: true only batch=0, compact=0, slots=1, kind=1; stride bounds `ceil(n*cr/128) ≤ 8192`, max reachable logical `< stride` and `< 8192` for source2/8/14 cr2 and source20 cr1.
- Lifetime/source checks: `page_table_dev` write sites only engine init memset (`engine.cpp:888`), ensure_pages store (`forward.cpp:605`, before index at 1136<1154 and 1259<1310; dual_prefill ensure 2023 before event start 2027), prefix restore H2D (`prefix.cpp:786`, pre-compute), rollback store (`forward.cpp:3269`, under `valid_rows<count`; prefill 3064/3247 sets `valid_rows=count` so skipped), free-slot scrub (`prefix.cpp:358`). `workspace.cpp:122` page_table_dev is shared region across lane B (`workspace.cpp:20-22`), `seq_page_table_tmp` is private lane scratch (`workspace.cpp:99`, 35-38): lane B reads root row0 only after start event, read-only. Header immutable-table comment retained; C11 compile OK; ABI structs untouched; new decl inside `extern "C"`/visibility default.

## Findings (line-specific)
- **F1 (P2, test gate)**: new API/Shared paths have zero tracked tests (`hm_index_iu8_shared_with_maxima` hits only header:380, impl index.hip:816, call forward.cpp:708). Existing `tests/test_v16.cpp:471-476` only checks `hm_index_iu8_with_maxima`; `tests/bench_v16.hpp:475-486 index_slot_checks` uses per-row tables. Add shared-vs-base bit-exact parity across m={1,4,5,8,9,16,17,33}, sources/ratio, tile/page edges, invalid row0 page → device `HM_INVALID_ARGUMENT`, row0/row1 overlap boundaries, and wrapper rejects.
- **F2 (P3, latent template trap)**: `launch_index<true>` still drops Shared in the `rows==1` `index_iu8` branch (`index.hip:777-779`, row-indexed locate at :48) and the `maxima==nullptr` tile branch (`index.hip:793`). Unreachable from public wrapper today (`aligned(nullptr)` rejects at :817; `query_tile(m,false)≥4` at :803), so no bug now; a future internal `launch_index<true>` with null maxima would read rows 1..m-1 out of a row0-only table. Guard/assert or thread Shared there too; note `rows==4/8/16` covered by tests.
- **F3 (P3, scope/headroom)**: guard `forward.cpp:671` requires `plan.slots.size()==1`, so multi-slot steps (one prefill slot + decode slots) still replicate per-run rows, and single-slot decode (kind 0) still copies. Safe because base `k_table_fill` always uses row0; broadening is a separate perf decision, not a blocker. Candidate-layer (`layer==20`) with `candidates` flag works (candidate_ids null; compact false), verified dispatch.
- **F4 (P3, API docs)**: header comment `include/halomesh_kernels.h:378-380` could state explicitly “row 0 only; rows 1..m-1 ignored; keys/candidates/candidate_ids/non-null 4B-aligned maxima required; table immutable on stream”. Signature/behavior otherwise consistent with `hm_index_iu8_with_maxima`.

## Remaining gates (not satisfied here)
1. Tracked unit/bench coverage per F1 (and ideally a runtime single-slot prefill vs forced-base A/B bit-exact test).
2. Dev-machine HIP build (`cmake -B build -DTARGET_GPU_ARCH=...`), `ctest`, `tests/audit_isa.py` (new shared instances: 3 extra tile kernels `Rows 4/8 MinWaves10, Rows16 MinWaves1`; check VGPR/spill/wave32).
3. GPU exact parity: base `hm_index_iu8_with_maxima` on replicated tmp vs shared for m=1,4,5,8,9,16,17,33, n crossing 64/128/tile, all sources/ratio, invalid page device_error, alias boundary; timed prefill (TTFT/cold prefill/decode four-dimensional contract) to verify real copy+launch saving; no timing inferred here.

## Artifact checksums (work/d104)
- `PLAN.md` 28e1b90e1524eaf587d9b0a1614e0899408eb2630d53452357f3c7951343b69c
- `gen_extract.py` 6d197620a8f9463603a2bfda1d5489570c2cc7f653a4e3ef4094c631628787e4
- `extracted.inc` 31e2b80f717fa91eaebd29dd998c293cc493e7e8178347592ea61d44a1d891a1
- `a85_test.cpp` ba471afc86ce61fb18198cadd4ec7f7f5352d9084e0c9c07bf36879444d0be42
- `source_checks.py` 2af4d4423ea374699977d1a80d505aec6e8639781b4813f8dda4edca6c25ed8e
- `cabicheck.c` 21c42222a5d935dc06e0ef53b34a7b73729b51e327dae8307b9194bbb164f840
- `evidence.txt` e8d46d554b16ef664f6eb9276bad0033bcab2497e982966bed6d283c9dc87015
- `manifest_check.txt` be711b1f37e5da1089c6968ce816ce03f860484cbb628bc9b44926ef9b6cde25
