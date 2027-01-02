# C15 plan — mandatory accelerator configuration and full alias-case output coverage

Scope: one minimal incremental `-p1` patch on the pinned C14 candidate, touching
only `CMakeLists.txt` and `tests/test_index_shared.cpp`. The shared descriptor
implementation (`hip/index.hip`, `include/halomesh_kernels.h`,
`runtime/src/forward.cpp`) is **not** modified.

Inputs (read-only, verified):
`review/cycle/pinned/c14` — `manifest.sha256` hashes to
`d8fa4d6805598c66b7222697eae6bf1a609bc55e5ae328b98a2b7ab36ad64745` and all 254
entries verify (`sha256sum -c` → 254 OK). Only `review policy`,
`frontier.md`, `brief.md` and `pinned/c14` were read.

## Current path and cost

C14 adds a new device entry `hm_index_iu8_shared_with_maxima`: the index kernel
reads `table[0 * table_stride + logical]` for every query row, and the host
overlap rule only guards the row-0 extent
(`table_stride * (Shared ? 1u : p.m) * 4`). Production (`forward.cpp`) calls it
when a batch has one page-table slot, keeping the same maxima buffer and the
same selector, so decode/prefill cost per token is unchanged by this cycle's
test work. Nothing here changes a launch, a kernel, a byte on the wire or a
precision regime: this lane is test/build infrastructure only.

## Defects to remove

**D1 — build configuration.** `CMakeLists.txt` puts `index_shared` into the same
`foreach` as the host math tests, so `add_test(NAME index_shared ...)` is
registered unconditionally. `tests/test_index_shared.cpp` is the only test that
includes `<hip/hip_runtime_api.h>` and the only one that calls
`hipGetDeviceCount`; `require_device()` calls `fail()`, which exits 1. The
documented host math suite in `AGENTS.md`
(`cmake -B build -DTARGET_GPU_ARCH="<arch>"` → `cmake --build build -j` →
`ctest --test-dir build --output-on-failure`) therefore fails on a
cross-compiling build machine that has no GPU. Every other registered test is
host-only (`reference_math`, `swiglu`, `v3`, `v6`, `v9`, `v10`, `v14`,
`v15`, `v16`, `u2`, `pages`, `index`, `index_513`, `mismatch`, `abi`).

**D2 — alias coverage.** In `aliases()` the one *accepted* alias case
(`Alias::table_row1`, shared entry) checks only `status`, `select_status`,
`error`, `launched` and the scores against the CPU oracle. Token IDs, block
mask, block IDs and the block maxima themselves are never compared, because
`run()` deliberately replaces `out.peaks` with poison whenever the maxima
pointer is aliased. Nothing reads the table allocation back, so a write into the
immutable row 0, a write past the maxima extent, or a write into the two tail
words of the maxima allocation is invisible. Wrong token IDs, block IDs or mask
in exactly the geometry the alias case exists to cover are accepted.

## Work to do

1. Gate only the CTest registration of `index_shared` behind a new
   `HALOMESH_ACCELERATOR_TESTS` option (default OFF). `add_executable`,
   `target_compile_features`, `target_include_directories`,
   `target_compile_options` and the link line stay unconditional, so every old
   target still exists and still builds when cross-compiling. With the option ON
   the test is registered, labelled `accelerator`, and a configure-time guard
   makes it impossible to reach that configuration with the mandatory test
   unregistered. No `SKIP_RETURN_CODE`, no `WILL_FAIL`, no `DISABLED`: a missing
   device fails the run.
2. Make the include search explicit and portable for the one target that reads
   the host HIP API: derive the HIP include directory from the already-required
   `HIPCC` instead of relying on the compiler's default search path, with no
   hardcoded absolute path.
3. Extend `Outputs`/`run()` to read back the whole maxima allocation and the
   table allocation before and after, fill the table extension with a defined
   canary instead of 0, and keep every existing field and check.
4. In the accepted alias case compare **every** output against the CPU oracle:
   scores, the block maxima that landed in the alias, token IDs, block mask,
   block IDs, the error flag and both statuses; then assert no unexpected clobber
   (table row 0 unchanged, unused maxima allocation still poison, logits guard
   row still poison) and both tail canaries (the maxima guard row inside the
   table, and the allocation tail past the maxima extent).
5. Extend `rejected_by_host` with the same "nothing was written" assertion, so a
   host-rejected request is proven not to have touched any caller buffer.

## Assumptions

- The device contract in `halomesh_kernels.h` and `index.hip` is the
  specification: maxima extent is `m * ceil(n/8)` words; the table row 0 of the
  shared entry is immutable until stream completion; a host-rejected request
  never reaches the device.
- `m >= 1`, so `stride + m*width <= m*stride + (m+1)*width`: the aliased maxima
  extent always fits inside the table allocation the harness already builds.
- The reviewer wants defect coverage, not a new kernel path; no performance claim
  is made or needed.

## Conditional end-to-end opportunity and counterargument

There is no throughput opportunity in this lane and I claim none: the change is
test and build registration only. The counterargument to doing it at all is that
"just delete the device test" would also restore the host suite — rejected,
because it would delete the only coverage of the shared descriptor entry. The
counterargument to the option is that a separate flag can be forgotten; the
answer is the configure-time guard plus the fail-closed `require_device()`, and
the report states both commands.

## Minimal disproof

A host CPU double of the two index entries and the selector, plus a fake
`hip/hip_runtime_api.h`, lets the **real** C14 and patched `tests/test_index_shared.cpp`
be compiled and run with no HIP toolchain and no device. If the patched checker
is real, then for each plausible mutation of the shared entry the C14 binary must
still pass while the patched binary must fail, and with the unmutated double both
must pass. If the C14 binary fails a mutant, the claimed gap is wrong. If the
patched binary passes a mutant, the new checks are decorative. `ctest -N` on the
real `CMakeLists.txt` (configured with a stub `hipcc`) must list `index_shared`
before and must not list it after, and must list it again with the option ON.

## Exactness

No floating-point semantics change: no kernel, no compiler flag for the library,
no tolerance. The test target keeps `-Wall -Wextra -ffp-contract=off` and
`cxx_std_20`. All new comparisons are exact (`memcmp`-equivalent) against the
existing CPU oracle. Nothing is weakened, skipped or made conditional on
observed data.

## Independent validation

Two artifacts, both runnable on a CPU-only dev machine with one job on the
assigned core: (a) the host double plus mutation matrix, (b) the configure-only
`ctest -N` proof on the real `CMakeLists.txt`. Neither needs HIP, a GPU, the
network or a service.

## Future isolated hardware protocol

On a node with a device built for `TARGET_GPU_ARCH`: configure with
`-DHALOMESH_ACCELERATOR_TESTS=ON`, build, run `ctest --output-on-failure`, and
record the exit status of `index_shared` together with `{"correct": true}`. That
run is out of scope here (no devices, no compute nodes) and is the one thing this
lane cannot close.

## Retention and fallback

The patch is additive to the two files and reversible by `patch -R`. If the
option is left OFF the accelerator test is still built, still linked and still
runnable directly (`./test_index_shared`), so no coverage is destroyed — only its
CTest registration moves. If the new checks ever fail on real silicon, the
fallback is to report the failure, not to relax the comparison.
