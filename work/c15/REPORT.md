# C15 report — mandatory accelerator configuration and full alias-case coverage

Patch: `c15.patch` (`sha256 fa7acb81352356953408f153427dc49cd05bb651b5c226aa7eb7095dfde49b52`,
161 lines, 89 changed lines, 2 files). Applies with `patch -p1` on the pinned C14
candidate and touches only `CMakeLists.txt` and `tests/test_index_shared.cpp`.
`hip/index.hip`, `include/halomesh_kernels.h` and `runtime/src/forward.cpp` are
byte-identical after applying it.

Input check: `pinned/c14/manifest.sha256` hashes to
`d8fa4d6805598c66b7222697eae6bf1a609bc55e5ae328b98a2b7ab36ad64745` and
`sha256sum -c` reports 254 of 254 entries OK. Only `review policy`,
`frontier.md`, `brief.md` and `pinned/c14` were read.

## 1. What was wrong

**D1 — the documented host math suite was broken by C14.** C14 added
`index_shared` to the same `foreach` as the host math tests, so
`add_test(NAME index_shared COMMAND test_index_shared)` was registered
unconditionally. `tests/test_index_shared.cpp` is the only test that includes
`<hip/hip_runtime_api.h>` and the only one that calls `hipGetDeviceCount`;
`require_device()` calls `fail()`, which prints `{"correct": false}` and exits 1.
Every other registered test is host-only. So the command documented in
`AGENTS.md` — `ctest --test-dir build --output-on-failure` on a cross-compiling
build machine with no GPU — failed on the new test.

**D2 — the alias case checked scores only.** `aliases()` has one *accepted* alias
geometry, `Alias::table_row1` with the shared entry. It compared
`status`, `select_status`, `error`, `launched` and the scores against the CPU
oracle, and nothing else. `run()` deliberately replaced `out.peaks` with poison
whenever the maxima pointer was aliased, and no buffer other than logits,
positions, mask, blocks, maxima and the error word was ever read back. So in
exactly the geometry the alias case exists to cover, wrong token IDs, a wrong
block mask, wrong block IDs, a wrong maxima block, a write into the immutable
table row 0, a write past the maxima extent, and a write into the two tail words
of the maxima allocation were all accepted.

## 2. What the patch does

### `CMakeLists.txt`

- New `option(HALOMESH_ACCELERATOR_TESTS ... OFF)` and
  `set(accelerator_tests index_shared)`. Only the `add_test()` call is gated:
  `if(NOT test STREQUAL "mismatch" AND (NOT test IN_LIST accelerator_tests OR HALOMESH_ACCELERATOR_TESTS))`.
  `add_executable`, `target_compile_features`,
  `target_include_directories`, `target_compile_options` and
  `target_link_libraries` stay unconditional, so every old target still exists and
  still builds when cross-compiling.
- With the option ON the test is registered and labelled `accelerator`, and a
  configure-time guard `if(NOT TEST index_shared) message(FATAL_ERROR ...)`
  makes it impossible to reach that configuration with the mandatory test
  unregistered. No `SKIP_RETURN_CODE`, no `WILL_FAIL`, no `DISABLED`: a missing
  device fails the run.
- Include search is now explicit and portable. `test_index_shared` is the only
  test the host compiler builds against the host HIP API, and it previously
  relied on `<hip/hip_runtime_api.h>` being on the compiler's default search
  path. The patch derives the include directory from the already-required
  `HIPCC` (`get_filename_component` twice, no hardcoded absolute path) and adds
  it as a PRIVATE include directory. It only appends a path, so it can never
  remove an existing one.

### `tests/test_index_shared.cpp`

- `Outputs` gains `maxima_raw` (the whole `(m+1)*width+2` allocation) and
  `table_before`/`table_after` (the whole table allocation). Every existing field
  and every existing check is retained.
- `run()` fills the table extension with `kPoisonWord` instead of `0`, so every
  tail canary is a defined value rather than an arbitrary zero, and reads the
  maxima and table allocations back. `out.peaks` keeps its old meaning.
- The accepted alias case now compares **every** output: scores, the block maxima
  that landed in the alias, token IDs, block mask, block IDs, both statuses and
  the error flag. Then it asserts no unexpected clobber (table row 0 unchanged,
  the unused maxima allocation still poison, the logits guard row still poison)
  and both tail canaries (the maxima guard row inside the table, and the
  allocation tail past the maxima extent).
- `rejected_by_host` additionally asserts that a host-rejected request left every
  caller buffer exactly as uploaded.
- `equivalence()` additionally checks the two tail words past the maxima guard
  row and that an unaliased run did not write into the page table.

Alias-tail arithmetic (fixture `m=5`, `stride=12`, `width=81`): the table
allocation is `m*stride + (m+1)*width = 546` words, the alias starts at word 12,
the maxima extent is `[12, 417)`, the maxima guard row is `[417, 498)` and the
allocation tail is `[498, 546)`. Both canary regions lie inside the
`kPoisonWord`-filled extension, which is what makes the check meaningful.

## 3. The two commands

Host math suite — unchanged, still the documented one:

```
cmake -B build -DTARGET_GPU_ARCH="<arch>"
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Mandatory accelerator configuration — new, fail-closed:

```
cmake -B build-accel -DTARGET_GPU_ARCH="<arch>" -DHALOMESH_ACCELERATOR_TESTS=ON
cmake --build build-accel -j
ctest --test-dir build-accel --output-on-failure
```

Unfiltered `ctest` in the accelerator configuration runs everything including
`index_shared`; `ctest --test-dir build-accel -L accelerator` runs only the
device test. Leaving the option OFF does not delete coverage: `test_index_shared`
is still built, still linked and still directly runnable.

## 4. Proof (CPU only, no HIP, no device, no network)

### 4.1 Host doubles

`hostproof/fake_hip/hip/hip_runtime_api.h` and `hostproof/cpu_double.cpp`
implement the HIP API subset the test uses and the two index entries plus the
tiled selector. Host-side validation mirrors `launch_index()` and
`select_scores()` from `hip/index.hip`, including the `Shared` row-0 table extent.
The "device" math uses the same host reference helpers the test's own oracle
uses, and the selector ranks the **emitted** peaks when the caller supplies them,
so a maxima fault propagates into the mask, the block IDs and the token IDs. The
**real** C14 and patched test sources are compiled against it, so the proof
exercises the deliverable itself rather than a reimplementation.

Run with `hostproof/run_matrix.sh` (one job, `taskset -c 2`,
`ulimit -v 819200`, `ulimit -f 16384`). Both variants build clean under
`-Wall -Wextra`.

| Fault injected | C14 pinned candidate | C15 patched |
| --- | --- | --- |
| none (control) | ACCEPT | ACCEPT |
| `alias_peaks_row` | ACCEPT | REJECT: the block maxima written into table row 1 are wrong |
| `alias_select_first` | ACCEPT | REJECT: row0-only token IDs changed with a row >= 1 maxima alias |
| `alias_select_short` | ACCEPT | REJECT: row0-only block mask changed with a row >= 1 maxima alias |
| `alias_select_ids` | ACCEPT | REJECT: row0-only block IDs changed with a row >= 1 maxima alias |
| `alias_clobber_row0` | ACCEPT | REJECT: the shared entry wrote into the immutable table row 0 |
| `alias_guard` | ACCEPT | REJECT: a maxima row past the batch was written into the table |
| `tail` | ACCEPT | REJECT: a maxima word past the guard row was written |
| `reject_writes` | ACCEPT | REJECT: a host-rejected request wrote to a caller buffer |

Eight of eight faults are accepted by the pinned C14 test and rejected by the
patched test, and the unmutated double passes both, so the new assertions
discriminate rather than merely adding work. The control run takes about four
seconds per binary.

Fail-closed device requirement, with `HM_FAKE_DEVICES=0`: both binaries exit 1
with `shared index coverage needs a HIP device built for TARGET_GPU_ARCH` and
print `{"correct": false}`. Nothing is skipped.

### 4.2 CTest registration, on the real `CMakeLists.txt`

`hostproof/run_cmake_proof.sh` configures the real `CMakeLists.txt` with a stub
`hipcc` and lists the registered tests with `ctest -N`. Nothing is compiled.

| Tree / configuration | registered tests | `index_shared` |
| --- | --- | --- |
| C14 pinned, default | 16 | registered |
| C15 patched, default | 15 | not registered |
| C15 patched, `-DHALOMESH_ACCELERATOR_TESTS=ON` | 16 | registered, label `accelerator` |

Negative control: a minimal project carrying only the guard block fails to
configure with `accelerator configuration without the mandatory device test`
when the option is ON and the test is not registered, so the guard fires.

Target buildability: `make -n test_index_shared` in the **default** C15
configuration expands the full chain (device objects, static library, test
object), and `CMakeFiles/Makefile2` carries the same number of references to the
target in C14 and C15 (21 each), so the build wiring is unchanged. The include
flags for that target are `<src>/include` plus the directory derived from
`HIPCC`.

## 5. Limitations and what remains unverified

- Nothing was run on a device and no HIP toolchain was invoked, so the patched
  test has not been executed against real silicon. The double proves the checker
  discriminates; it does not prove the device agrees with the oracle. That is
  the one gap this lane cannot close.
- `ctest -N` proves registration, not execution. The build was never run, so the
  claim "the documented host math suite now passes end to end" rests on
  registration plus the demonstrated fail-closed behaviour of the device test,
  not on an observed green `ctest` run.
- The faults are injections. Every one except `tail` is gated on the alias
  geometry (the maxima pointer equal to `table + table_stride`) so that the rest
  of `coverage()` cannot mask it; that is deliberate and is what makes the C14
  suite accept them.
- For the alias fixture's shape (`n=641`, `width=81` ≤ `HM_TOP_BLOCKS=2048`) a
  maxima-only fault cannot change the selection, because every block is selected
  and every position is a token candidate. That is why `alias_peaks_row` is
  caught by the maxima comparison and not by the token comparison; the token,
  mask and block-ID comparisons are exercised by the three selector faults.
- Reading back the aliased input buffers `q`, `pool`, `weights` and `lengths`
  was considered and rejected: it would add about 1.9 MiB of device-to-host
  traffic per run across roughly 250 runs, and any write into those buffers
  implies a launch, which `launched`/`status` already catch. The untouched
  assertion therefore covers the buffers that are already read back.
- The include-directory addition is unconditional. If `HIPCC` sits somewhere
  whose parent has no `include/`, the compiler simply ignores the extra `-I`,
  so it cannot break a build that works today.

## 6. Retention, fallback and cost of failure

The patch is additive to two files and reverses with `patch -R`. No kernel, no
compiler flag for the library, no tolerance and no floating-point semantics
changed; the test target keeps `-Wall -Wextra -ffp-contract=off` and
`cxx_std_20`, and every new comparison is exact against the existing CPU oracle.

The cost of failure is that a pipeline which never sets
`HALOMESH_ACCELERATOR_TESTS` stops running the only coverage of the shared
descriptor entry. That is a real risk and it is why the option is documented as
mandatory rather than optional, why the guard fails configuration rather than
silently degrading, and why the target still builds and remains directly
runnable when the option is off.

## 7. Artifacts

| Path | What |
| --- | --- |
| `PLAN.md` | plan written before implementation |
| `c15.patch` | the `-p1` patch on the pinned C14 candidate |
| `hostproof/cpu_double.cpp` | CPU double of the entries, selector and fake HIP runtime |
| `hostproof/fake_hip/hip/hip_runtime_api.h` | fake HIP API subset |
| `hostproof/run_matrix.sh` | builds both variants and runs the fault matrix |
| `hostproof/run_cmake_proof.sh` | configure-only `ctest -N` proof and guard control |
| `scratch/c14`, `scratch/c15` | private copies of the pinned candidate, before and after |

## 8. Reproduction

```
cd work/c15
./hostproof/run_matrix.sh
./hostproof/run_cmake_proof.sh
```
