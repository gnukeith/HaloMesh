# D203 REPORT: C19 guard fix and permanent test delta

Disposition: implementation complete and host-verified for handoff to
coordinator C. No HIP compile, device run, native weights, or speed claim was
performed. Evidence is L3 host synthetic/source-sliced CPU only.

## Decision

C18 `runtime/src/forward.cpp:1395` gated the split on
`dist_idx::eligible(...)` without `idx_src = is_index_source(layer)`. Under
world=3, `dist_index` on, prefill 4096 rows at p0=405504, this rejected the
split on the 15 non-index ratio-2 layers per rank (3-7, 9-13, 15-19) even
though those layers never call `index_queries`. C19 is a one-line production
change:

```diff
-            split_request.distributed = cr_u != 0u && dist_idx::eligible(
+            split_request.distributed = idx_src && cr_u != 0u && dist_idx::eligible(
```

Patch against pinned/c18 candidate (manifest
`8f431a26363a50c83a430e8b3d90d5a8f65679b7b203f91932505365d3869445`):
`work/d203/c19.patch`, sha256
`46898683142834649f1dd1a077b65f2f94ccf51bdf8235ee09d58520330db325`,
6426 bytes, applies with `patch -p1` with no offset/fuzz to 3 files.

## Safety trace: callers, cache reuse, cache source

- `index_queries` is defined at `runtime/src/forward.cpp:859`; the only
  production call sites are `forward.cpp:1147` (multi-run, inside
  `if (idx_src)` at `:1142`) and `forward.cpp:1303` (single-run, inside
  `if (idx_src)` at `:1300`). `index_queries_dist` is reachable only from
  `forward.cpp:875` inside `index_queries`. No non-index layer can enter the
  distributed scoring path, so intersecting the split predicate with `idx_src`
  is exact: source layers 2/8/14 keep the C18 conservative gate, while
  non-index ratio-2 layers keep the split.
- `split_kv_plan` has one production caller (`forward.cpp:1399`);
  `SplitKvRun::run()` has one production caller (`forward.cpp:1430`);
  `do_attention_layer` is called only from `forward.cpp:1971`. No other
  caller or worker path invokes the split route.
- Earlier cache reuse: `stable`/`reuse` are computed at `forward.cpp:1107`
  and `:1116` through `UnpackedRows::update` (`workspace.cpp:8`). The split
  route (`forward.cpp:1383-1470`) does not read `reuse` or prior bank/map
  contents; `SplitKvRun::run()` rebuilds every slot (window, dense, overflow)
  from `window_tmp`/pages into its own lane bank/map/tmp scratch.
- Branch parity across reuse transitions: `UnpackedRows::update` only permits
  reuse when the next layer is not an index source. Within one ratio-2 block
  (layers 2..19) the shared-route predicate at `forward.cpp:1327-1328` depends
  only on `cnt`, `p0`, `cr`, and `stable`, so consecutive layers 3-7, 9-13,
  and 15-19 take the same branch: if the shared route was taken at the source
  layer, the next layer also takes the shared route; if the split route is
  now taken at layer 3/9/15, the same branch is taken for layers 4-7, 10-13,
  16-19 and rebuilds the bank/map every layer. Transitions to layers 8, 14,
  and 20 reset `tag.update` (`is_index_source(next)` is true); layer 20 has
  cr=1 and layers 0/1 have cr=0, so the split is never planned there. Graph
  mode (`forward.cpp:1273-1300`) continues before the split path; the split
  path is eager prefill only. Serial second-lane and dual-lane scratch are
  per-lane (`workspace.cpp` layout and `engine.cpp:695-705`).
- Cache source check: no wrong source found. `source_enum(layer)` maps via
  `kv_owner` (`runtime_internal.hpp:347`, `source_enum` at `forward.cpp:582`)
  to source 2 for layers 3-7, source 8 for 9-13, source 14 for 15-19, matching
  `is_kv_source` pack layers 2/8/14 and `src_kind` (`forward.cpp:1192`,
  `run.source` at `forward.cpp:1413`) passed into `SplitKvRun`. `SplitKvRun`
  reads `topk_pos` produced by the preceding source layer; for distributed
  scoring all ranks receive all rows' picks, and `split_kv_index` masks picks
  beyond each row's causal `available` before reading them.
- Read behavior: the split reads `layout.slots = win_span + n_run` rows once
  (window + dense + overflow) rather than the prior per-batch route. For the
  golden 405504+4096 shape, `slots=209023` versus batch `2109376` rows
  (D191 value, about 10.09x fewer row reads). All `n_run = (w_end+1)/2`
  compressed groups are fetched, including groups beyond early rows' causal
  limit, but those columns are masked by `split_kv_index` and pages are valid
  through the last row. No duplicate group reads and no new page source.
- Residual uncovered risk: no GPU/HIP execution; the distributed-fabric error
  path when a local split build/remap/attention fails on one rank before a
  later index-source collective is not executed here (pre-existing local
  error behavior, but split adds launch failure points on non-index layers).

## Permanent test delta

Files changed in `c19.patch` besides the production line:

- `runtime/tests/extract_split_kv.py`: generated `caller` now takes
  `int layer = 14, bool stable = false` (defaults preserve every earlier call
  and every earlier case) and emits
  `[[maybe_unused]] bool idx_src = is_index_source(layer);` so the patched
  guard compiles on both original and fixed sources. Extraction slices,
  expected calls, and assertions are otherwise unchanged.
- `runtime/tests/test_split_kv.cpp`: `Lane` gains `capturing` (default false,
  so existing `cp_capture()` behavior is unchanged); adds
  `check_caller_layers()` and calls it from `main`. Existing
  `check_plan`, `check_caller`, `check_build_guard`, index-map, and sentinel
  assertions are untouched.
- New matrix: worlds 1/2/3 with every valid rank plus world3 rank3; graph
  branch enabled (`reserved != nullptr`) and disabled; `dist_index` off/on;
  all 40 layers (source set {2,8,14,20,24,28,32,36} and non-source layers);
  `stable` false/true; cp-capture enabled; second-lane owner; expected
  `planned` count (0 for graph/cr0, 1 otherwise) and exact split-use truth.
  Main matrix counts mismatches and exits nonzero if nonzero; original C18
  shows 45 mismatches (15 non-index ratio-2 layers x 3 ranks), candidate 0.
- `runtime/tests/test_split_kv_faults.cpp` is unchanged and re-run as before.

## Inputs and checksums

- Pinned c18 manifest verified with `sha256sum -c --quiet manifest.sha256`:
  rc=0, manifest sha256
  `8f431a26363a50c83a430e8b3d90d5a8f65679b7b203f91932505365d3869445`.
- `c19.patch`: `46898683142834649f1dd1a077b65f2f94ccf51bdf8235ee09d58520330db325`.
- `check/split_check.cpp` (adapted copy of d191 split_check, hash below) adds
  only `[[maybe_unused]] const bool idx_src = is_index_source(layer);` before
  `#include "guard.inc"` so the repaired guard binds the production variable;
  original `d191/split_check.cpp` untouched at
  `bf29465cc8a5bae634f7047ebbfb65de349d47742b76c935619dc5024137a9b8`.
  Copy hash: `b9eaf2f3932696bf4e7cba47bc6216226de0a2b9f54c5183527c889c555a5341`.
- Guard extraction hashes (`receipts/guard-hashes.txt`): original, mutant,
  and d191 guard all `c60372fa...`; candidate guard
  `32b77366ee6298a2218276cb9da78af8a9f73fa9cd16cc1103a76d745a81c909`.
  Preprocessed check expression `split_request.distributed = idx_src && cr_u != 0u`
  count is orig 0, cand 1, mutant 0, proving the repaired check binds the
  changed file, not stale `d191/guard.inc`.
- Candidate tree file list (130 files) in
  `receipts/candidate-files.sha256`; changed files: `forward.cpp`
  `ae97504c...`, `extract_split_kv.py` `c1445766...`, `test_split_kv.cpp`
  `564729c1...`.
- Reproduce with `bash work/d203/run.sh` (uses lock core 3, `taskset -c 3`,
  `flock -x`, `ulimit -c 0 -f 16384`, TMPDIR under work/d203, mandated flags
  `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math
  -ffp-contract=off`). Receipts in `receipts/`.

## Expected vs observed (single final run)

| Check | Expected | Observed | Status |
|---|---|---|---|
| Pin manifest verify | rc 0 | rc 0 | PASS |
| `patch -p1` apply | rc 0, no offset/fuzz | rc 0, 3 files | PASS |
| Mutant tree diff | forward.cpp only | 1 file differs | PASS |
| Updated test compile c19/mutant/pinned | 0/0/0 | 0/0/0 | PASS |
| Updated test run c19 | rc 0, columns 20971520 | rc 0, passed | PASS |
| Updated test run mutant | rc 1, 45 mismatches | rc 1, 45 mismatches | PASS |
| Pinned original test control | rc 0, same columns | rc 0, passed | PASS |
| `test_split_kv_faults` on c19 headers | rc 0, checks 1325542 | rc 0, fails=0, PASS | PASS |
| D191 check compile orig/cand/mutant | 0/0/0 | 0/0/0 | PASS |
| D191 check orig | rc 2, world3 45 mismatches, plan/run fail=0 | rc 2, 45, fail=0 | PASS |
| D191 check cand | rc 0, 0 mismatches, TOTAL 328251164 fail=0 | rc 0, 0, fail=0 | PASS |
| D191 check mutant | rc 2, world3 45 mismatches | rc 2, 45 | PASS |
| Guard include binding expr | 0/1/0 | 0/1/0 | PASS |

Cost: run.sh wall 13495 ms including 10 compiles + preprocess + runs;
split_check about 1.42 s and 392.7 MiB max RSS per run; faults 0.08 s and
197.4 MiB; test_split_kv 0.02 s and 5.5 MiB; all under 650 MiB / 64 MiB
scratch. Uncertainty: host-only source-sliced test, no device arithmetic or
launch cost; split structural gate is not a speed claim.

## Integration, retention, and next named test

Coordinator C: apply `c19.patch` to the C18 candidate, HIP-compile/ISA-audit,
re-run `run.sh` or equivalent, then run the fresh independent review pair per
`review policy`. Retention: keep this patch and test delta; if device
review rejects the one-line change, revert only `forward.cpp` and retain the
new red/green test (it fails on C18 with 45 mismatches as required).

Named next test: on target world=3 with `dist_index` on, prefill 4096 rows at
p0=405504 and record which layers launch split (expect 15 non-index ratio-2
layers, blocked on 2/8/14), compare split-vs-C18-batch parity and TTFT/prefill
cost, and inject split build/remap failure on one rank to verify fabric error
propagation and no peer hang.
