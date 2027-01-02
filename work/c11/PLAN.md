# PLAN - c11: lasting coverage for the A85 shared row0-only index API

## Problem
`candidate` (pinned/a85) adds `hm_index_iu8_shared_with_maxima`: every query row
reads `pages.table[0 * table_stride + logical]`, i.e. only table row 0. Both
reviewers report no lasting coverage: nothing in the repository exercises the
entry, so a disabled entry, a fallback to the per-row kernel, or a wrong-row
read would ship silently. My lane is tests plus public header documentation only.

## Current full path and cost
`forward.cpp` calls the shared entry only when `plan.slots.size() == 1` and
`slots.front().kind == 1`, passing `page_table_dev + slot * kPageTableStride`
(ONE table row) with `m` queries. `launch_index<true>` validates, sizes the
table alias check as `table_stride * 1 * 4`, and dispatches
`index_tile<Rows, false, true, MinWaves, true>` with `Rows` from
`query_tile(m, false)` in {4, 8, 16}. `index_tile_legacy` and
`index_tile16_v2` both call `locate(p.pages, Shared ? 0u : row, ...)`.
The legacy single-row kernel `index_iu8` is NOT shared aware; the shared entry
never reaches it because `query_tile` never returns 1 and the wrapper refuses
`candidates`/`candidate_ids`.

## Work to remove
Nothing in production. I add coverage that (a) runs the real baseline entry
`hm_index_iu8_with_maxima` with row 0 replicated into all `m` rows as the
comparator, (b) compares scores, lengths, maxima, tie IDs and padding, status,
device error, invalid pages, overlap/alias and wrapper rejections, and tile
dispatches (single row, non-multiples, zero-length row, poisoned row past the
batch).

## Assumptions
1. Device scores for an IndexSlots-shaped fixture equal `ref::index` bitwise.
   Evidence: `tests/bench_v16.hpp:458-497` memcmp's device scores/peaks/tokens/
   mask/blocks against `tests/index_slots.hpp`; `tests/test_index.cpp:121-149`
   proves `ref::index` equals that fixture. I reuse the same key/query shape.
2. The selector returns `ref::best` / `ref::blocks` with -1 and UINT32_MAX
   padding (same two sources).
3. `tests/test_v16.cpp` is host-compiled and links
   `halomesh_kernels_STATIC`, so HIP host API calls are available; the
   coordinator builds HIP.

## Conditional end-to-end opportunity and counterargument
This is a correctness gate, not a speed change: no TTFT, decode, prefill or
parity number can move. The counterargument to a device test is that the
kernels are built for gfx1151 while this dev box exposes gfx1201/gfx1036, so I
cannot execute it here. That is why the discrimination evidence is a
source-bound CPU check.

## Minimal disproof
A CPU model that (1) compiles the real `halomesh_kernels.h`, `pages.hpp`,
`selection.hpp`, `oracle.hpp`, (2) extracts and compiles `launch_index`,
`query_tile` and both entries verbatim from the pinned `hip/index.hip` plus
`aligned`/`overlaps`/`valid`/`stream`/`launched` from
`hip/common.hpp`, and (3) binds the row index by compiling the real
`locate(p.pages, <expr>, ...)` argument as a function. It must pass on the
pinned source and fail on wrong-row, fallback and no-op mutations.

## Exactness
Scores, maxima, token IDs, block IDs and masks are compared bitwise. Status and
device error are compared as integers. No tolerance anywhere.

## Independent validation
The check runs the SAME coverage block that the device test runs, extracted
verbatim from the delivered `tests/test_v16.cpp`, against the CPU backend.

## Future isolated hardware protocol
Build `tests/test_v16.cpp` with the coordinator's HIP toolchain for
TARGET_GPU_ARCH and run `ctest -R v16` on a node whose device matches that
arch. The new coverage fails fast (no silent skip) when no usable device
exists.

## Retention and fallback experiment
Retain: the coverage block stays in `tests/test_v16.cpp`; the CPU check stays
in `work/c11/check` as the runnable evidence. Fallback: if the coordinator
prefers a CPU-only ctest, the only change needed is to make `require_device()`
report instead of fail - that is a deliberate, documented weakening and must not
be done silently.
