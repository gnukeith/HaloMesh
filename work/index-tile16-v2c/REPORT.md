# LD-DEC30 | index_tile16_v2c | LA-REV-MICRO19B close

Tiny guard-only patch over v2b: `run_edge_suite` now checks `if (!f.ok) return false;`
right after every `Fixture` construction (16 guards; the 10 flagged edit blocks plus
the two early fixtures, the paged sources loop, ties, and both row-tile cases).
Device kernels, helpers, patch, spec and mock HIP header are byte-identical to v2b.

## Files and SHA-256

```text
37ffdc60839d643f77e1756080436f719911bbc33ac8bcd25735798f0471c7df  index_tile16_v2_bench.hip
752f6739efc125128b35f0c748a006f782e6c9604d5be5211b2b8597ffa5915f  test_index_tile16_v2.cpp
711b41d254b4f8fd5d731251e73e14134256e03fac0d240890adacb351501cb7  index_tile16_v2_spec.hpp        (== v2b)
0f31eb85550c0c9ae8b3eeb08ddd06aa4cfcc3430639b030af3cfbf292a23c90  index_tile16_v2_vs_cand_c_v4b.patch (== v2b)
984870ec771b54b8b3c2aef8a8b58eabdd68504d605a7914eee8baeec74d07d3  mock_hip/hip/hip_runtime.h     (== v2b)
```

## Change 1: bench guards

`diff -u v2b v2c index_tile16_v2_bench.hip` is insert-only: 16 added lines, all
`        if (!f.ok) return false;`, 0 removed, zero device lines touched.

Every `Fixture f(...)` call site:

| Site (v2c line) | Guard |
|---|---|
| 1095 / 1101 / 1108 / 1131 | immediate `if (!f.ok) return false;` (1108, 1131 pre-existing) |
| 1151 q_scale_255_nan | immediate guard before q edit |
| 1158 k_scale_255_nan | immediate guard before keys edit |
| 1165 k_scale_255_beyond_len | immediate guard before lengths/keys edits |
| 1173 weight_pos_inf | immediate guard before weights edit |
| 1180 weight_neg_inf_nan | immediate guard before weights edits |
| 1188 partial_tail_409647 | immediate guard |
| 1194 ragged_null_base | immediate guard before lens |
| 1203 all_null_rows | immediate guard before lens |
| 1210 invalid_len_gt_n | immediate guard before lengths[0] |
| 1218 pages_locate_fail_pinned | immediate guard before table edit |
| 1227 pages_src loop | immediate guard |
| 1235 ties_identical_keys | immediate guard before keys memcpy loop |
| 1244 rows_m11 / 1250 rows_m17 | immediate guards |
| 1449 / 1509 / 1629 (sweep, unsliced, timing) | `fill_flat` self-guards on `!ok`; existing `if (!f.ok)` after fill |

`DeviceInputs::upload` (882), `HostBuf` fill helpers (822/836/854), `Fixture` ctor (806)
and all `HostBuf::alloc` results in `parity_shape`/`run_unsliced_case` were inspected:
no unchecked `f.*` access remains.

## Change 2: regression test

`test_edge_suite_bad_alloc_guards` (test `main`) adds:

- Global `operator new[]` single-shot `std::bad_alloc` injection keyed by
  `(exact nbytes, ordinal among that size)` so it lands on the target slot and fires
  exactly once (`bad_alloc_fired()==1` asserted).
- Deterministic D2H stub for mock HIP (logits 0.0f / -INF, maxima via `emitted_key`
  pattern, err = expected code) so `run_edge_suite` passes all 22 parity slices under
  `IDX16_BENCH_NO_MAIN` + `IDX16_HOST_MOCK_ONLY` + `IDX16_BENCH_NO_DEVICE`, reaching
  the later edit blocks.
- Baseline run (22 slices, `ok==true`, tracker 0, cleanup 0).
- Per-slot runs:

| Slot | inject size | ordinal | target case | RED v2b diagnostic |
|---|---:|---:|---|---|
| query | 34816 | 5th | q_scale_255_nan (q+6932) | `runtime error: applying non-zero offset 6932 to null pointer` |
| keys | 4556 | 3rd | k_scale_255_nan (keys+540) | `runtime error: applying non-zero offset 540 to null pointer` |
| weights | 2048 | 8th | weight_pos_inf (weights[0]) | `runtime error: reference binding to null pointer of type 'float'` |
| lengths | 64 | 13th | k_scale_255_beyond_len | `runtime error: reference binding to null pointer of type 'unsigned int'` |
| page_table | 128 | 1st | pages_locate_fail_pinned | `runtime error: applying non-zero offset 4 to null pointer` |

Each GREEN slot asserts: injected fired, `run_edge_suite==false`, `tr.cur==0` and
`tr.peak>0` after teardown, cleanup errors 0, mock HIP `alloc_calls==free_calls`.
`EDGE_ALLOC_GUARDS slots=5 injected=5 null_edits=0`.

## Verification (all runs `taskset -c 5`)

RED (v2b bench copy + v2c test, Clang ASan+UBSan, `IDX16_TEST_SLOT=<slot>` driver):
all 5 slots exit 1 with the UBSan lines above (0 diagnostics absent guard).

GREEN:

```sh
g++ -std=c++20 -O2 -Wall -Wextra -Werror test_index_tile16_v2.cpp -o gcc-test
./gcc-test
# SUMMARY checks=261 failures=0 verdict=PASS (exit 0)

clang++ -std=c++20 -O2 -Wall -Wextra -Werror \
  -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
  test_index_tile16_v2.cpp -o clang-test
./clang-test
# SUMMARY checks=261 failures=0 verdict=PASS (exit 0, 0 ASan/UBSan/LSan diagnostics)

clang++ -x c++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror \
  -DIDX16_HOST_MOCK_ONLY index_tile16_v2_bench.hip
# exit 0, 0 warnings
```

`cmp -s` confirmed `.patch`, `_spec.hpp`, `mock_hip/hip/hip_runtime.h` identical to v2b.
No tracked files changed (`git status`: only `?? work/`). Scratch removed.
