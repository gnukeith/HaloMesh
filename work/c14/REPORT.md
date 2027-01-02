# REPORT — c14: corrected shared page-descriptor differential tests

Lane: tests only. Production `hip/index.hip`, `include/halomesh_kernels.h` and
`runtime/src/forward.cpp` are byte-identical to the pinned candidate.

## Defects found in the pinned candidate

Read at `cycle/pinned/c12/candidate/tests/test_v16.cpp`:

1. **Line 967, element count used as bytes.**
   `ids(in.candidate_ids.size())` sizes the device allocation with an element
   count while every other buffer on that statement multiplies by `sizeof`.
   `ids.put()` then copies `size() * sizeof(unsigned)` bytes into it, a 4x
   device heap overflow whenever `candidate_ids` is populated (`wrapper()`
   mode 0, 40960 bytes into a 10240 byte allocation). No other buffer in the
   block has this mismatch: `q`, `pool`, `keys`, `candidates` and `mask`
   are `uint8_t` vectors, and `weights`, `lengths`, `table`, `logits`,
   `maxima`, `error`, `positions` and `blocks` already multiply.
2. **Line 1051, host read of a device pointer.**
   `out.peaks = std::vector<unsigned>(maxima_p, maxima_p + peak_count)` builds
   a host vector by dereferencing device memory. Every other read goes through
   `Buffer::get`, which uses `hipMemcpy`.
3. **The host-only target was regressed.** `test_v16` gained
   `<hip/hip_runtime_api.h>` and a `shared_index::coverage()` call, so a
   target that in base needs no HIP headers and no device now needs both.
4. **The new buffer swallowed `hipFree`.** `~Buffer() { static_cast<void>(hipFree(p)); }`
   drops a status that the API contract requires the caller to check.

## Change

* `tests/test_v16.cpp` returns to its base bytes
  (`85b881796bb2358dc6f91732253bc3294bec1eda2b2c4e29ff823cbad5c61902`).
* New `tests/test_index_shared.cpp` (523 lines) holds the device coverage.
  It is registered by adding `index_shared` to the existing
  `foreach(test IN ITEMS ...)` loop in `CMakeLists.txt` and linking
  `halomesh_kernels_STATIC`, so `ctest -R index_shared` runs it
  unconditionally. `require_device()` fails, never skips.
* `Buffer<T>` is typed and status-checked: element counts only, and every
  `hipMalloc`/`hipMemcpy`/`hipFree`/`hipGetLastError`/`hipGetDeviceCount`
  status is either routed through `hip_check` or compared against
  `hipSuccess`. The byte/element defect class and the host-read defect class
  both become unrepresentable rather than merely unlikely.
* Coverage preserved and extended: sources `HM_SOURCE_8` and `HM_SOURCE_14`
  added to the equivalence, tie and invalid-entry sweeps; invalid UE8M0 scales
  (key reached through logical 2, and the first query head of row 0); the L20
  block-ID-only selection variant used by `forward.cpp` when `candidates` is
  set, including the untouched mask; explicit newest-pin assertions; every
  existing alias guard plus `!launched && !error` on each host rejection.

## Offline doubles and controls

`check/` holds a HIP runtime double (`double_hip.cpp`) and a CPU model of the
four entry points (`double_kernels.cpp`). The doubles reject:

* a copy or descriptor extent that leaves its allocation,
* a host read or write of a device pointer (`PROT_NONE` mappings plus a
  `SIGSEGV` handler that names the faulting address),
* a device read before `hipDeviceSynchronize`,
* a launch that starts after a synchronize whose `device_error` was never read,
* a free of an unknown, interior or already freed pointer,

and report leaks, unread `device_error` and per-kind call counts at exit.
Host-side validation and the row policy are copied from `hip/index.hip`
(`launch_index`, `select_scores`) and `hip/common.hpp`
(`aligned`, `overlaps`, `valid`); the page geometry comes from the pinned
`hip/pages.hpp` through `hm::locate`.

`sh check/run_check.sh` builds everything on one core under `ulimit -v 819200`
and `ulimit -f 16384`, then runs 14 expectation controls and 2 audit
assertions. Result: `RESULT fail=0`.

| Control | Expected | Observed | First failure |
| :--- | :--- | :--- | :--- |
| corrected file | exit 0 | exit 0 | none; audit `leaks=0 unread=0 faults=0` |
| candidate verbatim | exit 42 | exit 42 | host read or write of device pointer |
| candidate, peaks read fixed | exit 41 | exit 41 | `hipMemcpy to device: 40960 bytes at offset 0 leave a 10240 byte allocation` |
| mutate row policy | exit 1 | exit 1 | shared scores differ from the replicated baseline |
| mutate row overrun | exit 1 | exit 1 | a score row past the batch was written |
| mutate alias extent | exit 1 | exit 1 | shared entry refused a maxima buffer outside table row 0 |
| mutate newest pin | exit 1 | exit 1 | shared maxima disagree with the CPU oracle |
| no device | exit 1 | exit 1 | shared index coverage needs a HIP device built for TARGET_GPU_ARCH |
| fault `malloc`/`free`/`memcpy`/`sync`/`count` @0 | exit 1 | exit 1 | `hip_check` reports the injected status |
| unchecked `hipFree` control | exit 0 | exit 0 | audit `leaks=1 faults=1`, so the doubles separate it from the corrected file |

The passing run makes 4500 `hipMalloc` and 4500 `hipFree` calls, 5390 copies,
300 synchronizes, 560 launches and 280 `device_error` reads: the 20 runs that
never launch are exactly the host-rejected alias, misalignment, flat-key and
candidate-filter cases.

## Exactness, bytes and rounding

No production source changed, so no numerical behaviour changed. Scores,
maxima, token IDs, block masks and block IDs are compared bitwise. The one
relaxation is the invalid-scale case, where NaN payload bits are not part of
the contract: the assertion is `HM_NONFINITE` on both runs plus NaN-to-NaN
equality. That relaxation is required, not convenient: with a NaN query scale
the device's `fmaxf(sum, 0.f)` masks the NaN while `ref::index`'s
`std::max` propagates it, so the two paths legitimately disagree on payload.

## Limitations

* **The oracle comparison is tautological under the doubles.** The model
  computes scores with `ref::index`, the same oracle the test compares
  against. What stays discriminating offline is the row policy (mutation
  control), the guard rows, the alias and alignment guards, the newest pin, the
  block-ID-only variant, and every double rule above. The kernel arithmetic
  itself is only exercised on hardware.
* **Fault injection samples occurrence 0 of each call kind**, not every call.
  It is paired with a static audit that lists status-returning HIP calls
  outside `hip_check`; that list is empty for the corrected file.
* **No device, no HIP build, no runtime API, no network.** Nothing here was
  executed on a GPU, and no timing claim is made or implied.
* **The doubles are not shipped.** `check/` is scratch; the `-p1` delta
  touches only `CMakeLists.txt`, `tests/test_v16.cpp` and the new
  `tests/test_index_shared.cpp`.

## Commands

```
sh work/c14/check/run_check.sh                 # doubles, controls, audits
cd work/c14 && diff -ruN a b > c14-shared-index-tests.patch
cp -a cycle/pinned/c12/candidate verify && cd verify
patch -p1 --fuzz=0 --dry-run < ../c14-shared-index-tests.patch   # exit 0
patch -p1 --fuzz=0 < ../c14-shared-index-tests.patch             # exit 0
diff -r ../verify ../b                                           # identical
```

Coordinator side, after cross-compiling for `TARGET_GPU_ARCH`:
`ctest -R index_shared` and `ctest -R v16`.

## Checksums

| Artifact | sha256 |
| :--- | :--- |
| `c14-shared-index-tests.patch` | `b0f2238e4dfd79029c063a67f7e133265f111db92a13ed011475d3e2731764ac` |
| `b/tests/test_index_shared.cpp` | `be890e9198327cf829302772979f0e3d94b262eecd67415a5331b6732f11416e` |
| `b/tests/test_v16.cpp` | `85b881796bb2358dc6f91732253bc3294bec1eda2b2c4e29ff823cbad5c61902` |
| `b/CMakeLists.txt` | `68a375989f8c1d29ce92c632b74940b9ebc99821df29ad6c005d3cdaf05f8629` |
| `check/double_hip.cpp` | `f34d5f14fa3eb9930f2ad9eed939d0c3c77736451228d40476c60348bcdcf5f1` |
| `check/double_kernels.cpp` | `055a7a20c67c5d9f2e8176c20d7afe5938f4971734689751c79d62671e504587` |
| `check/hip/hip_runtime_api.h` | `fba5985015d2d4e8325da75aed6ec4a67afb11798de86d2d0e28deecdba07a86` |
| `check/double_api.h` | `64541e434bf05336802469291a79799662944efe8dd838c95f021f8e4411ed48` |
| `check/run_check.sh` | `d20e3e08f3eca5911490e72de0bb169a02c66625ce9f0813c369ff6c0613c6f9` |
| `PLAN.md` | `cb8a451530f03a0274788c54c6731d7bc63acd8573cf188a4d69c6b1c93b1392` |

## Source integrity

126 candidate files were re-hashed against `cycle/pinned/c12/manifest.sha256`.
Only `CMakeLists.txt` and `tests/test_v16.cpp` differ, and
`tests/test_v16.cpp` matches the **base** manifest entry, so the host-only v16
target is exactly as runnable as in base. `diff -rq a b` reports exactly three
entries: those two files and the new `tests/test_index_shared.cpp`.

## Independent validation and retention

This lane produces no approval; the paired independent review under
`review policy` remains mandatory. Keep the delta only if
`ctest -R index_shared` is green on hardware and `test_v16` stays identical to
base. If the device build cannot host `<hip/hip_runtime_api.h>` from the host
compiler, the fallback is to drop `index_shared` from the CMake loop and keep
the pure `test_v16.cpp` revert; no production file depends on either outcome.
