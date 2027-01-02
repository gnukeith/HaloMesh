# PLAN — c14: correct the shared page-descriptor differential tests

Scope: tests only. `hip/index.hip`, `include/halomesh_kernels.h` and
`runtime/src/forward.cpp` are production and stay byte-identical.

## Current full path and cost (measured, not assumed)

The pinned candidate (`cycle/pinned/c12`) added a differential device test for
`hm_index_iu8_shared_with_maxima` **inside `tests/test_v16.cpp`**, which is the
host-only target that in base compiles with the host compiler, links
`halomesh_kernels_STATIC` and never touches a HIP device. Two consequences:

1. The host-only target now includes `<hip/hip_runtime_api.h>` and calls
   `shared_index::coverage()`, so `test_v16` needs HIP headers at build time and
   a device at run time. That is a regression of the base contract.
2. Two defects in the new device backend, both confirmed by reading
   `candidate/tests/test_v16.cpp`:
   * line 967 `ids(in.candidate_ids.size())` sizes the device allocation in
     **elements used as bytes**; `ids.put()` then copies `size()*4` bytes into it,
     a 4x device heap overflow whenever `candidate_ids` is populated
     (`wrapper()` mode 0). All other buffers on that line multiply by
     `sizeof(...)`; `ids` is the only one that does not.
   * line 1051 `out.peaks = std::vector<unsigned>(maxima_p, maxima_p + peak_count)`
     builds a host vector by **dereferencing a device pointer on the host**.
     Every other read goes through `Buffer::get`, which uses `hipMemcpy`.

## Work to remove

* Remove the whole `shared_index` block, the HIP includes and the
  `shared_index::coverage()` call from `tests/test_v16.cpp`; the file returns to
  its base bytes (proved by sha256 against `base/tests/test_v16.cpp`).
* Move the coverage into a new `tests/test_index_shared.cpp`, registered
  unconditionally in the existing `foreach(test IN ITEMS ...)` loop of
  `CMakeLists.txt` and linked against `halomesh_kernels_STATIC`. No device
  means `require_device()` fails; it never skips.
* Replace the untyped byte-count `Buffer` with a typed, status-checked
  `Buffer<T>` (element counts, every `hipMalloc`/`hipMemcpy`/`hipFree` status
  routed through `hip_check`), modelled on `hip/halomesh_kernel_bench.hip:32`.
  The byte/element defect class becomes unrepresentable; the host-read defect
  class disappears because `read()` is the only way out of device memory.
* Extend coverage: sources `HM_SOURCE_8`/`HM_SOURCE_14` (the candidate only
  swept 2 and 20), invalid UE8M0 scales (key and query scale byte 255), the L20
  block-ID-only selection variant used by `forward.cpp` when `candidates` is set,
  and explicit newest-pin assertions. Alias guards keep every existing case and
  additionally require `!launched && !error`.

## Assumptions

* The differential property under test is the row policy: the shared entry reads
  `table[0*stride+logical]` only, so it must equal the per-row entry run on a
  table whose rows are all copies of row 0. Rows >= 1 are poisoned
  (`Rest::absent`) so a per-row read cannot reproduce the row 0 answer.
* The fixture keeps `kN = 641`, `kStride = 12`, `kPages = 17`: 81 blocks, which
  is below `HM_TOP_BLOCKS`, so block ranking is not under pressure. The pin
  assertions are therefore about the emitted maxima word and selection
  membership, not about a contested 2048-block ranking.
* The oracle stays `ref::index`/`ref::best`/`ref::blocks` from `tests/oracle.hpp`;
  the fixture's single positive unit coordinate and dyadic scales keep device
  and CPU sums bitwise equal.

## Conditional end-to-end opportunity and counterargument

If the corrected test passes on hardware, the shared descriptor path removes one
`ops::table_fill_rows` device copy per query chunk (`forward.cpp:671-680`) for
single-slot dense batches. That is a copy of `m * stride` words per chunk, not a
bandwidth-tier win on its own: it is only worth having if the descriptor row is
already immutable, which is exactly what the entry now requires and what the
alias guard enforces. Counterargument: the win is bounded by the table fill, a
small fraction of a decode step, so it must never be sold as a throughput
result. This lane is correctness only; no timing claim is made or implied.

## Minimal disproof

Offline test doubles (`work/c14/check`) that stand in for the HIP runtime and
the three kernel entry points, with the row policy and host-side validation
copied from `hip/index.hip`. They reject: any `hipMemcpy` or descriptor extent
that leaves its allocation, any host dereference of a device pointer
(`PROT_NONE` mappings plus a `SIGSEGV` handler that names the fault), a device
read before `hipDeviceSynchronize`, a launch whose `device_error` is never read,
leaks and double frees. If the corrected file passes against those doubles and
the candidate's block fails against the same doubles, both defects are proven
detected and fixed without a device.

## Exactness

No production source changes, so no numerical behaviour changes. The test
compares scores, maxima, token IDs, block masks and block IDs bitwise
(`memcmp`); the only relaxation is in the invalid-scale case, where NaN payload
bits are not part of the contract and the assertion is `HM_NONFINITE` plus
NaN-to-NaN equality.

## Independent validation

This lane produces no approval. Two fresh independent reviewers under
`review policy` still review the exact pinned revision; this lane only
supplies an executable artifact and its controls.

## Future isolated hardware protocol

The coordinator cross-compiles `test_index_shared` for `TARGET_GPU_ARCH` and
runs `ctest -R index_shared` on one cluster node. The test itself is the
protocol: it fails loudly without a device, and it compares the shared entry
against the per-row entry on the same inputs.

## Retention and fallback

Keep the new target only if it is green on hardware and `test_v16` is unchanged
from base. If the device build cannot host the HIP runtime header, the fallback
is to drop `index_shared` from the CMake loop and keep the patch as a pure
revert of `test_v16.cpp`; no production file depends on either outcome.
