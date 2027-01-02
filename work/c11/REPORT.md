# REPORT - c11: lasting coverage for the A85 shared row0-only index API

## Outcome
A minimal delta on the pinned candidate only:

* `tests/test_v16.cpp` gains `shared_index::coverage()`, which exercises
  `hm_index_iu8_shared_with_maxima` against the real baseline entry
  `hm_index_iu8_with_maxima` run with row 0 replicated into every row.
* `include/halomesh_kernels.h` gains a documentation comment that states the
  row0-only contract, the single table extent that is alias checked, and the
  rejected key/candidate sources.

No production behaviour changed. No other file, device, HIP build, network
call, global setting, deployment or agent was used. One job, `taskset -c 13`,
750 MiB virtual cap, 16 MiB file cap.

## What the new coverage compares
Fixture: n=641, table_stride=12, 17 pages, keys filled from (page, slot,
channel) exactly like `tests/index_slots.hpp`, one unit query coordinate per
row so every expected score is exact in FP32. Row 0 holds the real page map;
every later row is poisoned (a different valid page, or UINT32_MAX) so a
per-row read cannot reproduce the row 0 answer.

| Item | How it is compared |
| --- | --- |
| Scores | bitwise vs the replicated-table baseline and vs `ref::index` |
| Lengths | per row, including 0, n and n+1; unreachable positions must stay -inf |
| Maxima | bitwise vs the baseline and vs `hm::block_key` of the scores |
| Tie IDs and padding | tied-key fixture; token -1 and block UINT32_MAX padding |
| Error status | return status, selector status and `*device_error` |
| Invalid pages | absent and out-of-range entries in row 0 |
| Overlap and alias wrapper | maxima inside logits, lengths, q, weights, pool, table row 0; unaligned maxima; flat keys, candidate mask and candidate IDs |
| Tile dispatch | m in {1,2,3,4,5,8,9,15,16,17,33} over sources 2 and 20; a zero-length row; a poisoned guard row past the batch must stay untouched |

The row >= 1 alias is the host-side discriminator: the shared entry accepts a
maxima buffer inside table row 1 and the per-row entry rejects it.

## Evidence that the coverage discriminates
The device test cannot run here: the kernels build for gfx1151 while this box
exposes gfx1201 and gfx1036, and I may not touch a device. So the same coverage
block, extracted verbatim from the delivered `tests/test_v16.cpp`, was run on
CPU against a backend that

* compiles the real `include/halomesh_kernels.h`, `hip/pages.hpp`,
  `hip/selection.hpp` and `tests/oracle.hpp`;
* extracts and compiles `query_tile`, `launch_index` and both entries
  verbatim from the pinned `hip/index.hip`, with `aligned`, `overlaps`,
  `valid`, `stream` and `launched` extracted verbatim from
  `hip/common.hpp`;
* compiles the real `locate(p.pages, <row>, ...)` argument of
  `index_tile_legacy`, `index_tile16_v2` and `index_iu8` as the row policy;
* refuses to run if those source shapes change.

Result (`check/results.txt`):

| Variant | Result | First assertion |
| --- | --- | --- |
| pinned | PASS | - |
| wrong_row (both tiles) | FAIL | shared scores differ from the replicated baseline |
| wrong_row_legacy | FAIL | shared scores differ from the replicated baseline |
| wrong_row_v2 | FAIL | shared scores differ from the replicated baseline |
| fallback_per_row | FAIL | shared scores differ from the replicated baseline |
| disabled_reject | FAIL | shared entry rejected a valid row0-only batch |
| disabled_noop | FAIL | shared scores differ from the replicated baseline |
| wrapper_weakened | FAIL | shared entry accepted flat keys |

## Assumptions and floating point
1. Device scores for this fixture shape equal `ref::index` bitwise. Evidence:
   `tests/bench_v16.hpp:458-497` memcmp's device scores, maxima, tokens, mask
   and block IDs against `tests/index_slots.hpp`, and
   `tests/test_index.cpp:121-149` proves `ref::index` equals that fixture.
   `tests/bench_v16.hpp:503-533` proves an all-tie row with maxima on device.
2. The selector returns `ref::best` and `ref::blocks` with -1 and
   UINT32_MAX padding, from the same two sources.
3. All comparisons in the new coverage are bitwise; no tolerance is used.

## Limitations
1. The device comparison has not been executed. It needs a HIP build for a
   device that matches TARGET_GPU_ARCH. Until then the coverage is compiled
   but unproven on silicon.
2. The CPU model emulates the selector with `ref::best`/`ref::blocks` and
   does not model the selector's own host-side validation or a compact
   dispatch; those stay covered only by the device run.
3. `test_v16` now fails fast when no usable HIP device exists. That is
   deliberate: a silent skip would recreate the coverage gap both reviewers
   reported. If the coordinator wants a CPU-only ctest, the only change is to
   make `require_device()` report instead of fail, and that must be a stated
   weakening.
4. Nothing here can move TTFT, decode tok/s, cold prefill or lossless parity;
   this is a correctness gate, and no timing was measured or claimed.

## Commands
* Apply the delta on the pinned candidate:
  `cd <candidate> && patch -p1 < work/c11/delta.patch`
* Rebuild and run the device coverage: the coordinator's HIP build, then
  `ctest --test-dir build -R v16 --output-on-failure`.
* Re-run the discrimination evidence:
  `cd work/c11/check && taskset -c 13 python3 run_check.py`

## Artifacts (relative to work/c11)
* `delta.patch` - the minimal delta on the candidate
* `candidate/tests/test_v16.cpp`, `candidate/include/halomesh_kernels.h`
* `check/run_check.py`, `check/model_backend.inc`, `check/results.txt`
* `PLAN.md`, `REPORT.md`
