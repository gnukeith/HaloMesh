# D108 REPORT: C09 review-finding fix and permanent tests

[Local workflow details omitted.]

## Core result
Updated an isolated copy of `pinned/c09/candidate` under `work/d108/candidate` and
produced one zero-fuzz unified patch (`work/d108/fix.patch`) touching only:
- `runtime/src/schedule.cpp`
- `runtime/src/runtime_internal.hpp`
- `runtime/tests/test_runtime.cpp`

No changes to `engine.cpp`, preflight, `dist_index.hpp`, `forward.cpp`, protocol,
defaults, or unrelated code.

### Fixes
1. **Reversed comment corrected** (`schedule.cpp`): `begin()` is nondecreasing as layer
   depth increases (`distance = (kLayers - layer) * kWindow` shrinks with layer), so the
   earliest compact index layer's cone `[begin(kCompactIndexLayer, E), E)` contains every
   later compact layer's cone. Comment now states that direction and references
   `kCompactIndexLayer` instead of hardcoded layer 24.
2. **Single source of truth for compact index layers** (`runtime_internal.hpp`):
   - `is_index_source()` now reads `kIndexSources` instead of repeating the literal list.
   - `kCompactIndexLayer` is derived as the minimum `kIndexSources` entry above
     `kCandidateLayer` via `first_compact_index_layer()`; hardcoded `24` removed.
   - Compile-time guards: all index sources in `[0, kLayers)`, candidate layer and
     derived compact layer are index sources, compact layer is above candidate and in
     range, and every later compact index source's cone is contained in the earliest
     compact cone for all page-aligned ends across the lookback range (the property
     `late_dead` relies on; beyond `kLayers` pages the formula is affine).
   - `yoco_cone_begin()` is the shared formula used by `YocoPlan::begin()` and the guard.
3. **Permanent source-bound tests** (`runtime/tests/test_runtime.cpp`):
   - `test_yoco_boundaries`: `is_index_source`/`kCompactIndexLayer` map consistency;
     `late_dead` boundary cases at `hi == begin`, `hi == begin + 1`, `lo == endpoint`,
     `lo == endpoint - 1`, zero count, `p0` offset (100), multiple/unsorted endpoints,
     emitting-row endpoint, ignored `cut/prefix <= start`, plus an exhaustive comparison
     of `late_dead` against the union of actual `spans()` for every compact source layer
     in `kIndexSources` over single rows and ranges.
   - `test_yoco_adverse`: rejected plans (disabled, zero/two slots, slot kind, zero
     prompt, missing late flag, spec verify, image rows, non-text row, endpoint-capacity
     exact fit vs overflow with 7 cuts and prefix), and inactive `late_dead` returns false.
   - `test_dist_index_helpers`: `stamp_frame_status` for both strides (status zeroing,
     payload preservation, tail canary, parity with `pack_frame(status=0)`, exact capacity,
     short buffer/null/huge count failure without writes, zero-row status word/tail);
     `validate_block_list` valid lengths and invalid order/duplicate/range/padding/pin
     cases; sliced dead-block staging across `kBlockStageRows` boundaries with `row_lo`
     offset and corruption in first/middle/last partial slices vs full validation; and
     half-stride stamped-frame acceptance/protocol-status propagation through
     `validate_chunk_frames`.

## Assumptions
- `kIndexSources` is the true index-source map; compact image layers are exactly its
  entries above `kCandidateLayer`, matching `compact = layer > kCandidateLayer` in
  `forward.cpp`.
- `late_dead` is consulted only for layer-20 candidate frames under an active solo-text
  `YocoPlan` over contiguous step rows `[p0, p0+rows)`.
- Cone membership is half-open: live cone is `[begin(L,E), E)`; overlap with `[lo,hi)`
  requires `hi > begin(L,E) && lo < E`.

## Exactness, bytes, launch/sync, lifetime, fallback
- **Floating point:** no changes; no numerical code modified.
- **Bytes/protocol:** no wire layout, status bit, frame stride, or default setting changed.
  `is_index_source` is semantically identical for the current map; `YocoPlan::begin`
  computes the identical value via the shared helper.
- **Launch/sync/overhead:** no GPU launch, copy, synchronization, or host hot-path work added.
  The new header guards are compile-time; `late_dead` body is unchanged. No extra
  speculation or reachability assumptions added. No performance claim is made; a GPU
  benchmark is forbidden in this role and no device/HIP build was run.
- **Lifetime:** no buffer ownership or allocation behavior changed in production source.
- **First failure:** with a perturbed `kIndexSources` mapping compact layer 24 to 26,
  baseline keeps `kCompactIndexLayer = 24` and `is_index_source(24)=1, is_index_source(26)=0`;
  fixed derives `compact=26, source26=1, source24=0`.
- **Fallback/retention:** retain derived constant, guards, corrected comment, and tests.
  If a test exposes a violated assumption, keep conservative `wire_blocks = true`
  (never weaken validation or skip candidate blocks) and send back to the C09 owner.

## Verification performed (CPU core 0, one job, 800 MiB cap)
Environment limits used in reproducer: `taskset -c 0`, `ulimit -v 819200`,
`ulimit -f 16384`.

### 1. CPU bindings / extracted actual source tests
Command:
`taskset -c 0 work/d108/repro/run.sh`

Observed:
```
CPU_BINDINGS_PASS
end=4096 L24=2048 L28=2560 L32=3072 L36=3584
end=8192 L24=6144 L28=6656 L32=7168 L36=7680
end=69650 L24=67584 L28=68096 L32=68608 L36=69120
BEGIN_INCREASES_WITH_LAYER_DEPTH
COMMENT_DIRECTION_FIXED
compact=24 first_compact_source=26 source26=0 source24=1
BASELINE_MAP_DRIFT_REPRODUCED
compact=26 first_compact_source=26 source26=1 source24=0
FIXED_DERIVES_FROM_MAP
MUTATION_CAUGHT late_boundary: ... CHECK failed: plan.late_dead(0, first)
MUTATION_CAUGHT status_stamp: ... CHECK failed: std::equal(frame.begin(), frame.begin() + total, packed.begin())
MUTATION_CAUGHT block_validation: ... CHECK failed: !validate_block_list(bad.data(), 17u)
MUTATION_CAUGHT adverse_row_kind: ... CHECK failed: !y.active()
REPRO_OK
```
The reproducer compiles actual `runtime/src/schedule.cpp`, actual headers, and the exact
new test functions extracted from `runtime/tests/test_runtime.cpp` with both `g++` and
`clang++` (`-std=c++20 -O2 -Wall -Wextra -Werror`); observed max RSS 270 MB for the g++
compile. Negative controls mutate copied source: `hi >=` at the liveness end boundary,
nonzero stamp status, disabled block ordering/range validation, and accepted non-text
row kind. The perturbed-map control copies both baseline and fixed trees to temp and
shows baseline drift vs fixed derivation (temp removed on exit).

### 2. Full permanent test-file syntax/warning check
Command:
`taskset -c 0 g++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror -D__HIP_PLATFORM_AMD__ -DHM_TEST_BUILD_DIR='"/tmp"' -DHM_TEST_TARGET_ARCH='"gfx1151"' -DHM_TEST_TOKEN_MAP_PATH='"/tmp/x"' -I candidate/runtime/src -I candidate/runtime/include -I candidate/include -I candidate/transport/include candidate/runtime/tests/test_runtime.cpp`

Observed: exit 0, `syntax_elapsed=1.40 maxrss_kb=413880`. This is a host-compiler
syntax-only check; no device code, CUDA/HIP build, or link was run.

### 3. Zero-fuzz patch application and tree equality
Commands:
```
cd work/d108
diff -u --label a/<path> --label b/<path> \
  /tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c09/candidate/<path> \
  candidate/<path> >> fix.patch   # for the 3 files
rm -rf tmp/patchverify && cp -a <pinned-candidate> tmp/patchverify
(cd tmp/patchverify && patch -p1 -F0 --dry-run < ../../fix.patch && patch -p1 -F0 < ../../fix.patch)
diff -qr tmp/patchverify candidate
```
Observed:
```
checking file runtime/src/schedule.cpp
checking file runtime/src/runtime_internal.hpp
checking file runtime/tests/test_runtime.cpp
patching file runtime/src/schedule.cpp
patching file runtime/src/runtime_internal.hpp
patching file runtime/tests/test_runtime.cpp
PATCH_ZERO_FUZZ_OK
```
`fix.patch`: 503 lines, `sha256 5b7f5b7ee056430515b966255021614d74a6205e898f739e0895bd400d570d99`.
Updated files:
- `candidate/runtime/src/schedule.cpp` `269cc58cf09c45441931b237cbabb322367d3a352255732746ffaf51fa5fe6e6`
- `candidate/runtime/src/runtime_internal.hpp` `4df5d7138e5460eec7d48b1827f21540d955af984482441d20ed44601e3cafc7`
- `candidate/runtime/tests/test_runtime.cpp` `ed7bfa1f4f235406a0e8eabef6ad28e8139e9c5ae198ef02ef4118bf93f19ae6`

## Artifact paths (relative to `work/d108/`)
- `PLAN.md`
- `REPORT.md`
- `fix.patch` (apply with `patch -p1 -F0` in a `pinned/c09/candidate` copy)
- `repro/run.sh` (self-contained CPU reproducer/controls; temp dir cleaned on exit)
- `candidate/` (isolated updated candidate tree)

## Test gaps / limits
- No HIP compile, device execution, or full `runtime_tests` link/run was allowed or
  performed. The GPU `hipMemcpy2DAsync`/allgather path and `index_queries_dist`'s static
  slice loop in `forward.cpp` were not executed; the permanent sliced-dead-block test
  binds to the actual `dist_idx` constants/functions and models the slice loop's staging,
  capacity, offset, and strip-mined validation, but cannot prove forward.cpp's copy loop
  against a future edit without an owned helper or a permitted full build. That loop was
  read and left unchanged per ownership.
- `engine.cpp`/preflight were not inspected or changed (C10 owner).
- No independent review/approval performed; coordinator's paired review remains required.
- No performance measurement; none is claimed and no protocol/default changed.

## Future isolated hardware protocol (not executed)
On a separate permitted dev/build machine with the pinned HIP toolchain: build
`halomesh_runtime` + `test_runtime` with the pinned CMake flags, run `runtime_tests`
(CPU tests first, then `HALOMESH_TEST_GPU=1` only with a qualified device), and check
exact token/checkpoint parity across the existing YOCO chunk cases and dead/live chunk
boundaries. No cluster deploy or service change.
