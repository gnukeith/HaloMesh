# index_513 production integration report

Status: host verification and mock HIP syntax checks complete. Device compilation, GPU parity/timing, ISA/VGPR audit, and review remain pending on an authorized build host. No tracked repository file or global config was modified in this worktree; all deliverables are in this untracked directory. No ssh, scp, hipcc, hw-runs access, GPU device access, or model weight access was performed.

## SHA-256 digests and trees

| Artifact or input | Lines | SHA-256 |
|---|---:|---|
| `index_513_prod_delta_vs_cand_c_v1.patch` | 681 | `3a9b42b13574fd0768235b19568fa79e3d08e19507685a2c19cc01037414bf71` |
| `test_index_513_prod_host.cpp` | 375 | `543c52ac9ec6ff654351fedbdd8f15d2d58031e0ccd935327bc1dd58e45fd006` |
| `cand_c_v1_overlay_vs_b8.patch` | 18218 | `310321bef1b7cee58005ea3235e7125022eabbaedbe4e6f94321dd746b19dd9c` |
| `index_513_gfx1151.hip` input | 799 | `fcf64b01d0fb00cbd386f31281975351fbd3927e0322365f56ac7169d46a1251` |
| `index_513_spec.hpp` input | 461 | `466826f3b13f71b40b399625924c6d6e71df752bba6d6803df152498f89e1041` |
| `test_index_513.cpp` input | 391 | `c9151d02cf9655ca5e49b616699228660a0c7d771187a0fb7c43e68e176b3f06` |

Pinned commits and trees:

- Base commit (`b8`): `db0143abed1c91c5c69f984f0cd69f7df934949d`
- `b8 + cand-c-v1` tree: `aec2cb4fb75f04858cb7a1353dcf64dff52ea59c`
- `b8 + cand-c-v1 + index_513_prod_delta` tree: `35a875f19b00d8394a5b0d8f0467a00136302cd3`
- Standalone host test is byte-identical to `kernels/tests/test_index_513.cpp` in the patch.

## Diffstat

```text
 kernels/CMakeLists.txt           |   2 +-
 kernels/hip/index.hip            | 244 ++++++++++++++++++++++++-
 kernels/hip/selection.hpp        |   5 +
 kernels/tests/test_index_513.cpp | 375 +++++++++++++++++++++++++++++++
 4 files changed, 620 insertions(+), 6 deletions(-)
```

## Production integration

- `kernels/hip/selection.hpp` adds host/device `hm::shortlist_selection(m, n)`:
  `n > 131072u || (n > 40960u && m >= 2u)`.
- `kernels/hip/index.hip` adds the wave32-only `index_513_shortlist_kernel` path:
  - `ShortlistShared` is exactly 44,120 B of static LDS (`static_assert`), below 64 KiB. One 256-thread (8 wave32) CTA per row, no cooperative launch, no global scratch, no FP64, and no kernel logging.
  - `shortlist_cutoff` returns `hm::Cutoff` by value. The terminal write to `sh.state[0..1]` after the final read is removed, eliminating the WAR hazard noted by `LN-REV-MICRO8`; per-digit broadcast writes remain barrier-protected.
  - `shortlist_scatter` accepts an optional `uint8_t *block_mask` and writes a 0/1 byte for every block in `[0, ceil(n/8))` during the same scatter, with zero extra launches.
  - The kernel accepts null or non-null `blocks` mask and `block_ids`, so block_ids-only, mask-only, and combined callers are covered. `positions` is always emitted. Production dense layers call with `sel.blocks` only (`forward.cpp:642`), the candidate layer calls with `sel.block_ids` only (`forward.cpp:641`), and benchmark/tests call with both.
  - Invalid non-pin peaks or reachable nonfinite logits fall back to a full dense scan for production-identical diagnostic output. `len > n` reports `HM_INVALID_ARGUMENT`; reachable nonfinite scores report `HM_NONFINITE`. These are the actual header constants in this tree.
- Dispatch in `select_scores` (`kernels/hip/index.hip`) is inserted after maxima overlap validation:

  `combined && maxima != nullptr && (p.block_ids != nullptr || p.blocks != nullptr) && hm::shortlist_selection(p.m, p.n)`

  Production `hm_selection` has no `block_count`, `k`, or `peaks` fields. Those task-brief fields map to fixed API constants `HM_TOP_BLOCKS = 2048`, `HM_TOP_TOKENS = 512`, and the `maxima` pointer. `select_scores(..., combined=false)` from `separate_selection` stays on the baseline path. `p.blocks` is a byte mask `[M, ceil(N/8)]` in this tree, not bit-packed. Compact mode (`candidate_ids != nullptr`) and calls without emitted maxima remain on existing paths.

## Exact dispatch table

`B` = existing baseline (`select_local` or streaming `select_pass`), `S` = `index_513_shortlist_kernel`.

| N | M=1 | M=2 | M=8 | M=9 | M=16 | M=64 |
|---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 40960 | B | B | B | B | B | B |
| 131072 | B | S | S | S | S | S |
| 409600 | S | S | S | S | S | S |
| 409603 | S | S | S | S | S | S |
| 524288 | S | S | S | S | S | S |

Totals across the 30 requested combinations: 23 shortlist, 7 baseline. Boundary checks also cover `N=1, 40961, 131073, 1048576` at `M=1, 2, 10, 64`.

Supplied real-silicon calibration from the task brief (not re-measured in this session; GPU and hipcc are prohibited):

| N | M | Speedup vs baseline | Dispatch |
|---:|---:|---:|:---:|
| 131072 | 1 | 0.973x | B |
| 131072 | 8 | 1.93x | S |
| 131072 | 9 | 2.06x | S |
| 131072 | 16 | 3.47x | S |
| 131072 | 64 | 3.65x | S |
| 131072 | 72 | 3.60x | S |
| 409600 | 1 | 1.20x | S |
| 409600 | 8 | 2.59x | S |
| 409600 | 9 | 2.63x | S |
| 409600 | 16 | 4.14x | S |
| 409600 | 64 | 6.48x | S |
| 409600 | 72 | 6.40x | S |
| 524288 | 1 | 1.08x | S |
| 524288 | 8 | 2.52x | S |
| 524288 | 9 | 2.46x | S |
| 524288 | 16 | 4.82x | S |
| 524288 | 64 | 6.59x | S |
| 524288 | 72 | 6.95x | S |

`N=131072, M=1` remains on baseline (supplied baseline timing 0.092 ms). `M=2` was not part of the supplied calibration sweep; it follows the stated guard and is covered by the host differential test.

## Host verification logs

Commands run pinned to CPU 5 with the 1 GiB virtual-memory cap. `<candidate-tree>` and `<tmp>` are placeholders for the temporary extract and temporary output directory (both removed before exit).

```text
(ulimit -v 1048576 && nice -n 19 ionice -c 3 taskset -c 5 g++ -std=c++20 -O2 -Wall -Wextra -Werror \
  -ffp-contract=off -I <candidate-tree>/kernels/tests -I <candidate-tree>/kernels/include \
  work/index-513-prod-patch/test_index_513_prod_host.cpp -o <tmp>/test_index_513_prod_host_gcc)
(ulimit -v 1048576 && nice -n 19 ionice -c 3 taskset -c 5 <tmp>/test_index_513_prod_host_gcc)
SUMMARY combos=30 shortlist_combos=23 baseline_combos=7 rows=770 mode_checks=2310 nonfinite_cases=60 invalid_cases=30

(ulimit -v 1048576 && nice -n 19 ionice -c 3 taskset -c 5 clang++ -std=c++20 -O2 -Wall -Wextra -Werror \
  -ffp-contract=off -I <candidate-tree>/kernels/tests -I <candidate-tree>/kernels/include \
  work/index-513-prod-patch/test_index_513_prod_host.cpp -o <tmp>/test_index_513_prod_host_clang)
(ulimit -v 1048576 && nice -n 19 ionice -c 3 taskset -c 5 <tmp>/test_index_513_prod_host_clang)
SUMMARY combos=30 shortlist_combos=23 baseline_combos=7 rows=770 mode_checks=2310 nonfinite_cases=60 invalid_cases=30

Existing host regression (GCC):
576 stable whole-bin cases passed
```

The host test covers all 30 `N x M` combinations with valid mixed rows, zero signs, all `-INFINITY`, ties, adversarial 512 high tokens in distinct blocks, interior quiet NaN, pin-block signaling NaN, `len > n`, partial reachable length with nonfinite values beyond reach, and `len = 0`. Each row is checked in three output modes (`both`, `block_ids` only, `blocks` only), with unrequested output buffers poisoned to prove they are not written. Token positions, block IDs, the 0/1 block mask, and error flags are compared bit-for-bit against the dense reference.

Mutation checks on the temporary candidate copy:

```text
test_index_513: dispatch boundary mismatch at N=131072 M=1
exit=1
test_index_513: N131072_M2_row0 both blocks mask differs
exit=1
```

Mock HIP syntax check on the actual production `kernels/hip/index.hip` (temporary mock HIP shim, no ROCm/GPU):

```text
(ulimit -v 1048576 && nice -n 19 ionice -c 3 taskset -c 5 clang++ -x hip --cuda-host-only \
  -nogpuinc -nogpulib -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -Wno-unknown-attributes \
  -I <tmp-mock-hip> -I <candidate-tree>/kernels/include -I <candidate-tree>/kernels/hip \
  -DHM_TARGET_WGPS=20 -fsyntax-only <candidate-tree>/kernels/hip/index.hip)
MOCK_HIP_SYNTAX_CLANG=PASS
```

The `ShortlistShared` `static_assert(sizeof(...) == 44120u)` passed under the mock compile. GCC cannot parse HIP triple-chevron syntax, so the GCC and Clang host compilers were run on the standalone host test; the real `.hip` file was checked with Clang HIP host-only syntax mode.

Patch roundtrip on a fresh `b8 + cand-c-v1` extract:

```text
PATCH_FWD_REV_ZERO_FUZZ=OK
CAND_TREE=aec2cb4fb75f04858cb7a1353dcf64dff52ea59c
NEW_TREE=35a875f19b00d8394a5b0d8f0467a00136302cd3
TREE_EQUAL=OK
```

Both `git apply --check -C3 --whitespace=error` forward and reverse passed, and applying the delta produced a tree byte-identical to the integration tree.

## Red-flag, litter, and privacy scans

- `ml_redflag_scan.py --files` on the delta and standalone test: 7 CHECK hits, 0 HIGH. Three `SUBSET` hits on `rank = width > limit ? limit : 0` lines are false positives (top-k radix limit, not data subsetting). Four `SEED` hits are false positives (fixed SplitMix constants for deterministic test inputs; no hidden seed sweep or selection).
- `perf_redflag_scan.py --files` on the delta and standalone test: 7 CHECK hits, 0 HIGH. Three `ATOMIC_OR_VOLATILE` hits are justified (shared per-wave histogram `atomicAdd` and shared `bad` flag `atomicCAS`; no global atomics or serialize-the-row fallback). Four `LOGGING_IN_PATH` hits are justified test-only failure/summary prints; the kernel contains no logging.
- `find_litter.py work/index-513-prod-patch`: 1 candidate (`REPORT.md`), justified because this report is an explicitly requested deliverable; the patch and test files have no litter candidates.
- PII/secrets scan on deliverables: 0 hits for absolute user-directory paths, em/en dashes, private IPv4 ranges, hostnames, and common secret/key prefixes.
- Static containment checks on added `index.hip` lines: 0 cooperative launches, 0 FP64 tokens, 0 logging calls, 0 allocator calls; the only `scratch` match is the comment "without scratch". `ShortlistShared` size is enforced at 44,120 B.

## Pending gates and review

1. **Device build, ISA/VGPR audit, and GPU qualification:** `hipcc` is prohibited in this task. No file named `qualify-kernels.sh` exists in this candidate tree; the repository qualification path is:
   - `cmake -S kernels -B build_v16 -DCMAKE_BUILD_TYPE=Release`
   - `cmake --build build_v16`
   - `ctest --test-dir build_v16 --output-on-failure` (includes the new host test `index_513`)
   - `python3 kernels/tests/audit_isa.py gfx1151 -v build_v16/libhalomesh_kernels.so build_v16/halomesh_kernel_bench` to confirm wavefront size 32, zero spills, zero dynamic stack, zero private segment, zero FP64, and inspect `index_513_shortlist_kernel` for `vgpr_count <= 32` and `group_segment_fixed_size == 44120`.
   - `./build_v16/halomesh_kernel_bench --v16b-check` (and the owner's full qualification sweep) on an authorized gfx1151 host.
   - VGPR count was not measurable without device compilation; the code keeps the single-CTA, 256-thread, scalar-register structure and exact LDS layout, but the `<= 32` VGPR requirement remains pending ISA audit.
2. **review:** independent reviews must review `index_513_prod_delta_vs_cand_c_v1.patch` before merge or cluster deployment. No independent review or GPU deployment was performed in this task.
3. **Real-silicon A/B gate:** Re-run the supplied calibration matrix on the integrated build and verify all four contract dimensions (TTFT, decode tok/s, cold prefill tok/s, exact greedy and sampled parity). Mask-only production layers add `ceil(N/8)` mask bytes per row; this was not separately timed on silicon.
