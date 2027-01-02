# Track 4 Stage-1 v2: `track4_obl_gpu_bench` (`LH-DEC30`)

## Summary

Updated `track4_obl_gpu_bench` to v2 strictly under untracked `work/track4-obl-gpu-bench-v2/` (copied from the read-only locked v1 directory) to fix `LN-REV-MICRO18` Blocking #1 (`v_fma_f32` contraction in softmax Pass 2), all 5 `LN-REV-MICRO18` Should-Fix items, and both `LDU-REV-MICRO18` polish notes. `obl_tp2_page_router.hpp` was untouched and stays byte-identical to v1.

[Local workflow details omitted.]

## Deliverables

| File | Purpose | Lines | Changed vs v1 | SHA-256 |
|---|---|---:|---:|---|
| `work/track4-obl-gpu-bench-v2/obl_tp2_page_router.hpp` | Byte-identical to v1 (hardening fixes #1a, #1b, #2, #4a preserved) | 1279 | 0 | `6570d56b5559a2ddc7acc6edca7f860b7669c84a8aa873f7a040e769accd0720` |
| `work/track4-obl-gpu-bench-v2/obl_tp2_verifier.hpp` | Explicit move ctor/assign on `FixedTokenBuffer` zeroing moved-from `cap_`/`len_` | 1101 | 16 | `1f852220fd5f8ba9d5d6c785f908dfc3d76c79f61e3b59c0708e5570d9e01fad` |
| `work/track4-obl-gpu-bench-v2/track4_obl_gpu_spec.hpp` | Shared `err_rank`/`merge_err_status`, `kMaxVocab` cap, `paged_pool_host_bytes`, oracle error merging | 1015 | 52 | `0ece6e3b5ae4083bb426bf1379b8c81d24b5835e02cca66d3c7d3c131040b16c` |
| `work/track4-obl-gpu-bench-v2/track4_obl_gpu_gfx1151.hip` | `#pragma clang fp contract(off)` in softmax partial, shared `merge_err_status`, `reduce3` bounds guard, accurate LDS comments | 595 | 37 | `8beee336da4e320dccc0ae4f812cbc17e786c5ae8eabe8722eae285dc48c5511` |
| `work/track4-obl-gpu-bench-v2/track4_obl_gpu_bench.hip` | `-ffp-contract=off` build flag comment, sharp-peak + OOV target parity tests, explicit shard sync, pre-alloc `MemReservation` + `HostBuf`, softmax min/max spread | 1491 | 290 | `a5c345aaa1a26f8c0dce89505e83830b1c73855e855ee486f7ccf51432caad6b` |
| `work/track4-obl-gpu-bench-v2/test_track4_obl_gpu.cpp` | Existing `7,142,279` checks plus regression tests for all v2 fixes (`7,142,351` checks total) | 1129 | 156 | `44cb4e76e0a1182106e1f18b8e9527e3bd49f7c6c4d4dba234727ac0c535eec9` |

## Fixes Applied (Red -> Green)

| Review Item | Root Cause & Fix | Red Check (v1 behavior) | Green Verification (v2) |
|---|---|---|---|
| **LN-REV-MICRO18 Blocking #1** (`v_fma_f32` contraction) | Added `#if defined(__clang__)` / `#pragma clang fp contract(off)` at the top of `sharded_softmax_partial_impl` and added `-ffp-contract=off` to the `hipcc` command comment in `track4_obl_gpu_bench.hip`. Added sharp-peak FP32/BF16 GPU parity tests (`peak = 30.0f, 12.0f, 1e7f`, background `-10.0f`, `temp = 0.6f`) across all 3 ranks and matching host oracle tests asserting `gsum >= 1.0f`, `0.0f <= p_exact <= 1.0f`, and `status == Ok`. | `peak=30.0`: `e_fma=0.999998808 < 1`, `p_fma=1.000001192 > 1`; `peak=12.0`: `e_fma=0.999999523`, `p_fma=1.000000477`; `peak=1e7`: `d_fma=+0.2693024`, `p_fma=0.763912201` (23.6% error). Clang `-ffp-contract=fast` IR without pragma emitted `fmul contract` + `fsub contract`. | Clang 23.1.8 `-O2 -ffp-contract=fast -S -emit-llvm` on `sharded_softmax_partial_impl<float>` and `<uint16_t>` emits plain `fmul float` + `fsub float` with zero `contract` flags. Host oracle tests pass `gsum >= 1.0f`, `p_exact <= 1.0f`, `status == Ok`, and `|p - 1.0f| <= 1e-5f`. |
| **LN-REV-MICRO18 Should-Fix #1** (error-rank merge mismatch) | Moved `err_rank` into `track4_obl_gpu_spec.hpp` and added shared `T4_HD merge_err_status(cur, incoming)` enforcing `Invalid(1) > Protocol(9) > NonFinite(10) > Ok(0)`. Used in `reject_err` (all 5 kernels including `g_paged_block_max_kernel`), every `sum.status` update in `sharded_softmax_reduce3_kernel`, `oracle_contig_block_max`, `oracle_paged_block_max`, `oracle_sharded_softmax_reduce3` (`sum.status` and `global_err`), and `merged_err_b` in `track4_obl_gpu_bench.hip`. Also checks `out_streams[s].status` against oracle on error paths in `check_softmax_parity_case`. | `Protocol+NonFinite` returned `global=10, sum=10` (want `9`); `Invalid+Protocol` returned `global=1, sum=9` (want `1`); `oracle_paged_block_max` `Invalid+NaN` returned `10` (want `1`). | `green_check`, `test_track4_obl_gpu.cpp`, and host-stub `sharded_softmax_reduce3_kernel` runtime tests pass all 6 mixed two-step orders (`Proto+NF`, `NF+Proto`, `Inv+Proto`, `Proto+Inv`, `Inv+NF`, `NF+Inv`) plus both `oracle_paged_block_max` orders. |
| **LN-REV-MICRO18 Should-Fix #2** (`reduce3` bounds guard + OOV target test) | Added `if (num_streams == 0u || num_streams > kMaxStreams || k_draft == 0u || k_draft > kMaxDraftPos)` guard at entry of `sharded_softmax_reduce3_kernel` (before `s >= num_streams`) failing closed with `kGStatusInvalid`. Added `softmax_target_oov` (`target_id = kVocabTotal`, `chunks[0].ids[1] = kVocabTotal`) to `run_softmax_and_soa_parity_suite`. | Guard was absent in v1 kernel; direct invocation with `k_draft > 4` could overflow `sum.accepted_ids[4]`. OOV GPU test was absent. | Host-stub runtime test (GCC `-O2` and Clang ASan+UBSan) invokes `sharded_softmax_reduce3_kernel` with `(0,1), (17,1), (1,0), (1,5)` and observes `err == 1` with zero ASan/UBSan violations. |
| **LN-REV-MICRO18 Should-Fix #3** (explicit sync before `d_shard` free) | Added `check_hip(hipStreamSynchronize(stream), ...)` in both BF16 and FP32 branches of `check_softmax_parity_case` right after the CPU oracle loop and before `d_shard` leaves scope. | `d_shard` destructor ran `hipFree` asynchronously while the kernel was in flight (relying on implicit ROCm sync while discarding return status). | Host-stub strict syntax check passes; sync error is now explicitly checked and fails the parity case. |
| **LN-REV-MICRO18 Should-Fix #4** (pre-alloc `MemTracker`) | Added `constexpr paged_pool_host_bytes(num_streams, seq_len)`, RAII `MemReservation`, and `build_tracked_paged_pool(...)` reserving bytes in `MemTracker` strictly before `build_paged_pool_from_contig` allocates `paged`. Routed `g_bal8_shuf`, `g_edge_len`, `g_nan_*`, `g_bad_*`, and softmax section 3 `full` through `HostBuf`, and mutated/restored single fields for `g_bad_*` instead of copying `paged` untracked. | `build_paged_pool_from_contig` allocated ~25.24 MiB before `mem.add(...)`; `g_bal8_shuf` (~12.5 MiB) and edge/error vectors bypassed `MemTracker`. | Exact-byte unit test confirms `paged_pool_host_bytes(16, 409647)` matches the exact sum of `PagedPoolHost` vector bytes; all parity and timing pool allocations reserve before allocating and release via RAII. |
| **LN-REV-MICRO18 Should-Fix #5** (softmax spread + actual LDS) | Added `fp32_min`, `fp32_max`, `bf16_min`, `bf16_max`, `red3_min`, `red3_max` to `RESULT softmax` matching `RESULT arm_g`. Updated LDS comments in `track4_obl_gpu_gfx1151.hip` and table below to actual compiled values from `LN-REV-MICRO18` / `LDU-REV-MICRO18`. | `RESULT softmax` printed medians only; v1 docs listed `64 B` and `0 B` LDS. | Host-stub strict syntax check passes; LDS table matches compiled v1 `.kd` metadata (to re-confirm on rebuilt v2 binary). |
| **LDU-REV-MICRO18 #1** (`FixedTokenBuffer` move) | Implemented explicit move constructor and move assignment (with self-move guard) in `obl_tp2_verifier.hpp` zeroing `other.cap_ = 0; other.len_ = 0;`. | Moved-from buffer reported `size=2, cap=2` with `storage_ == nullptr`. | Unit tests in `test_track4_obl_gpu.cpp` verify moved-from `size() == 0`, `capacity() == 0`, `empty()`, `remaining() == 0`, `begin() == end()`, empty copy-construction, and safe self-move. |
| **LDU-REV-MICRO18 #3** (`v_local <= kMaxVocab`) | Added `kMaxVocab = 1u << 26u` and `v_total > kMaxVocab` check in `validate_softmax_launch` (alongside `v_local > v_total`, ensuring `v_local <= kMaxVocab`). | `validate_softmax_launch(1, 1, 0, UINT32_MAX, UINT32_MAX, 1.0f)` returned `0` (Ok). | Unit tests confirm `kMaxVocab` returns `Ok`, while `kMaxVocab + 1` and `0xFFFFFFFFu` return `Invalid(1)`. |

## Cross-Compile Command (Build Host Only)

```bash
hipcc --offload-arch=gfx1151 -std=c++20 -O3 -Wall -Wextra -Werror -ffp-contract=off -DNDEBUG \
  track4_obl_gpu_bench.hip -lamdhip64 -o track4_obl_gpu_bench
```

Note: pass `-ffp-contract=off` explicitly on the `hipcc` command line so `sharded_softmax_reduce3_kernel` (`p.sum_exp * expf(...) + term`) also avoids contraction, alongside the source-level `#pragma clang fp contract(off)` inside `sharded_softmax_partial_impl`.

## Actual Compiled `gfx1151` LDS Figures (from v1 `audit_isa.py` / `.kd`, Re-Verify After v2 Rebuild)

| Kernel | Wave | Threads/CTA | Compiled LDS (B) | Notes |
|---|---|---:|---:|---|
| `g_contig_block_max_kernel` | wave32 | 256 | 0 | Zero spills, zero FP64 |
| `g_paged_block_max_kernel` | wave32 | 256 | 0 | Zero spills, zero FP64 |
| `sharded_softmax_fp32_kernel` | wave32 | 256 | 72 | `sh_val[8]` (32 B) + `sh_bad[8]` (32 B) + `sh_max` (4 B) + `sh_row_bad` (4 B) |
| `sharded_softmax_bf16_kernel` | wave32 | 256 | 72 | Same layout as FP32 |
| `sharded_softmax_reduce3_kernel` | wave32 | 32 | 896 | Compiler promotes per-lane 28 B `StreamAcceptSummary` across 32 lanes (zero cross-lane sharing, 0 barriers) |
| `verify_soa_proposal_f64bits_kernel` | wave32 | 32 | 0 | 100% integer, zero FP64 |
| `bench_flush_kernel` | wave32 | 256 | 1024 | Cache-flush utility kernel |

## Verification Logs (CPU 3 Only)

Toolchain: GCC `16.2.1`, Clang `23.1.8` (all pinned via `taskset -c 3`).

| Check | Result |
|---|---|
| Red repro against unpatched v1 copy (`red_check.cpp`) | `TOTAL_RED_FAILURES=9` (all target bugs reproduced) |
| Green repro against patched v2 (`green_check.cpp`) | `GREEN_CHECK_FAILURES=0` |
| `g++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off` (`ulimit -v 4194304`) | Exit 0, `7,142,351` checks PASSED |
| `clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=undefined -fno-sanitize-recover=all` (`ulimit -v 4194304`) | Exit 0, `7,142,351` checks PASSED |
| `clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all` (`detect_leaks=1:halt_on_error=1`, unbounded VA per ASan shadow requirement) | Exit 0, `7,142,351` checks PASSED, 0 leaks |
| GCC & Clang strict (`-Wpedantic -Wshadow -Wsign-conversion -Wcast-qual -Wundef -Werror -fsyntax-only`) on `test_track4_obl_gpu.cpp` | Exit 0, 0 warnings |
| GCC & Clang strict host-stub syntax check on `track4_obl_gpu_gfx1151.hip` and `track4_obl_gpu_bench.hip` (`-Wno-unused-parameter -Werror`) | Exit 0, 0 warnings |
| Host-stub runtime test on `sharded_softmax_reduce3_kernel` (GCC `-O2` and Clang ASan+UBSan) | `STUB_RUNTIME_TEST_FAILURES=0` (4 OOB guard cases + 6 mixed error-precedence cases) |
| Clang 23.1.8 `-O2 -ffp-contract=fast -S -emit-llvm` on `sharded_softmax_partial_impl<float>` & `<uint16_t>` | `fmul float` + `fsub float` with zero `contract` flags (contraction blocked even under `-ffp-contract=fast`) |
| `cmp -s` v1 vs v2 `obl_tp2_page_router.hpp` | Byte-identical |
| PII / non-ASCII / TODO / em-dash / device forbidden tokens scan (6 source files) | `HYGIENE_HITS=0` |
| `find_litter.py --all work/track4-obl-gpu-bench-v2` | Only `REPORT.md` flagged (requested deliverable); 0 source hits |

### `perf_redflag_scan.py` Accounting (`105` hits total across 6 files)
- `obl_tp2_page_router.hpp` `HIGH DEBUG_BUILD` (1): **False positive** (inherited comment `// Reference replicated-G ...`).
- `track4_obl_gpu_bench.hip` `HIGH DEBUG_BUILD` (1): **False positive** (header build-command comment containing `-DNDEBUG`).
- `track4_obl_gpu_bench.hip` `HIGH BLOCKING_COPY` (2): **Justified** (host harness setup/readback outside `hipEventRecord` timed regions).
- `track4_obl_gpu_bench.hip` `HIGH HOST_SYNC` (9): **Justified** (parity checks including the 2 new explicit shard syncs before `d_shard` destruction, flush init, and post-kernel event sync in harness; zero syncs inside timed GPU kernels).
- `track4_obl_gpu_bench.hip` `CHECK ALLOC_IN_PATH` (3), `CHECK FP64_IN_KERNEL` (32), `CHECK LOGGING_IN_PATH` (45): **False positive / Justified** (host-only `DevBuf`/`HostBuf`/`MemReservation` setup, `double` host oracle and `printf` casts, parity failure logs; zero FP64 in device kernels).
- `track4_obl_gpu_gfx1151.hip` `CHECK ATOMIC_OR_VOLATILE` (2): **Justified** (`atomicCAS` in cold error path `reject_err`).
- `track4_obl_gpu_gfx1151.hip` `CHECK BARRIER_ADDED` (1): **Justified** (non-`__HIPCC__` `__syncthreads()` fallback; HIP builds use `__work_group_barrier`).
- `test_track4_obl_gpu.cpp` `CHECK LOGGING_IN_PATH` (9): **Justified** (unit-test runner stdout/stderr).

## Not Verified (Requires Build Host / Lead Orchestrator)

- `hipcc --offload-arch=gfx1151 -std=c++20 -O3 -Wall -Wextra -Werror -ffp-contract=off -DNDEBUG` cross-compilation.
- `audit_isa.py -v gfx1151` and `llvm-objdump -d` confirming `v_mul_f32` + `v_sub_f32` replaced `v_fma_f32` at Pass 2 in both `sharded_softmax_fp32_kernel` and `sharded_softmax_bf16_kernel`, plus re-confirming `72 B` / `896 B` LDS and zero spills/scratch/FP64.
- Live `gfx1151` execution of the parity suite (including new `softmax_sharp_peaks_fp32`, `softmax_sharp_peaks_bf16`, and `softmax_target_oov` cases) and AB/BA timings with softmax min/max spread.
- Stage 4 independent re-review of the rebuilt v2 binary (prior sign-off does not carry over).
