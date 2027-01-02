# D108 PLAN: C09 review-finding fix and permanent tests

## Scope / base
- Read-only base: `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c09/candidate`
  (C09 isolated candidate; patch applied over `pinned/c09/base`).
- Sole output: `work/d108` in this T3 worktree.
- Owned source files: `runtime/src/schedule.cpp`, `runtime/src/runtime_internal.hpp`.
- Owned test coverage: `runtime/tests/test_runtime.cpp` only (plus an isolated CPU
  verification harness under `work/d108/repro`).
- Explicitly forbidden: engine.cpp/preflight, dist_index.hpp/forward.cpp changes,
  protocol/default settings, HIP build, devices, network, agents, commits.

## Current path / review findings
1. `schedule.cpp` comment above `YocoPlan::late_dead` says `begin()` shrinks as the
   layer rises. The formula `page - (kLayers - layer) * kWindow` actually makes
   `begin()` nondecreasing as the layer deepens. The containment conclusion is
   correct, the stated reason is reversed.
2. `runtime_internal.hpp` hardcodes `kCompactIndexLayer = 24` separately from
   `kIndexSources = {2,8,14,20,24,28,32,36}`. `is_index_source()` also repeats the
   same literal map. A future index-source edit could silently leave `late_dead`
   checking the wrong minimum compact layer.
3. C09 added no permanent tests for:
   - `late_dead` half-open liveness end boundaries,
   - `dist_idx::stamp_frame_status` (zero-row, row stride, canary payload,
     capacity failures, parity with `pack_frame(status=0)`),
   - sliced dead-block validation (`kBlockStageRows`, stage capacity, slice
     boundary violation detection, lengths indexing with `row_lo`),
   - adverse `YocoPlan` inputs (plan/row rejection and valid edge shapes).

## Work to remove / change
- Derive `kCompactIndexLayer` from `kIndexSources` (minimum source above
  `kCandidateLayer`), make `is_index_source()` read `kIndexSources`, and add
  compile-time guards that the candidate layer is an index source, a compact
  source exists, and cone-begin is monotone with layer (the property `late_dead`
  uses). Remove the duplicated literal layer map.
- Correct the `begin()` direction comment and explain the half-open cone and
  containment direction accurately.
- Extend `runtime/tests/test_runtime.cpp` with permanent CPU-safe tests at the
  existing `test_yoco()` and new dist-index helper test seams. Bind tests to
  actual source constants/functions, not copied literals.

## Assumptions
- `kIndexSources` is the single source of truth for index-source layers;
  compact image layers are exactly `kIndexSources` entries above
  `kCandidateLayer` (matching `compact = layer > kCandidateLayer` in forward.cpp).
- `late_dead` is only consulted for layer-20 candidate frames under an active
  solo-text `YocoPlan` where step rows are contiguous absolute positions
  `[p0, p0+rows)`.
- Half-open semantics: live cone for endpoint `E` at layer `L` is
  `[begin(L,E), E)`, so intersection with `[lo,hi)` requires
  `hi > begin(L,E) && lo < E`.

## Conditional end-to-end opportunity and counterargument
- No performance claim is made here and no GPU execution is permitted. Removing
  duplicated assumptions and pinning boundaries can prevent silent loss of
  correctness if the index map changes, but cannot be claimed as a measured win.
- Counterargument: `kCompactIndexLayer` currently equals 24, so today's runtime
  behavior is identical; the value is future-proofing plus a compile-time guard
  and test coverage. Correct comment has no runtime effect.

## Minimal disproof / reproducer
- CPU harness compiles actual `schedule.cpp` + headers and actual
  `dist_index.hpp` functions with `g++ -std=c++20` (no HIP, no device), then:
  - shows `begin(24,E) < begin(28,E) < begin(32,E) < begin(36,E)` for a concrete
    endpoint (disproves "shrinks"),
  - runs `late_dead` boundary and property checks against every compact source
    layer in `kIndexSources`,
  - runs status stamping and sliced dead-block validation cases with negative
    controls (bad ascending/range/padding/pin block lists, short buffers,
    violations in later slices),
  - on a scratch copy with a perturbed `kIndexSources`, shows the candidate's
    hardcoded 24 drifts while the fixed derived constant tracks the map.
  - The unmodified candidate source is also compiled where possible to show the
    tests fail/pass for the right reason.

## Exactness and validation
- Preserve all existing behavior/defaults/protocol; no changes to dist_index.hpp,
  forward.cpp, engine.cpp, preflight.
- Compile and run the CPU harness with `taskset -c 0`, one job, 800 MiB limit,
  bounded output. Verify unified patch applies with zero fuzz (`patch -F0`) to a
  fresh copy of the pinned candidate. Record exact commands and outputs in
  `REPORT.md`.
- Test gap: full `runtime_tests` needs the forbidden HIP build and GPU; the GPU
  copy/allgather path and actual static `index_queries_dist` loop cannot be
  executed here. Permanent tests are added to `runtime/tests/test_runtime.cpp`
  for the eventual full build.

## Future isolated hardware protocol (not performed)
- On a separate dev/build machine with permitted HIP toolchain: build
  `halomesh_runtime` and `test_runtime` with the pinned CMake flags, run
  `runtime_tests` with `HALOMESH_TEST_GPU=1` only when a qualified device is
  available, and compare exact token/checkpoint parity across YOCO chunk sizes.
  No cluster deployment in this task.

## Retention / fallback
- Keep the derived constant + guards + corrected comment + permanent tests.
- Fallback if a compile guard or test exposes a false assumption: do not weaken
  `late_dead` or skip candidate wire blocks; revert to explicitly rejected /
  conservative `wire_blocks = true` behavior rather than stale assumptions.
