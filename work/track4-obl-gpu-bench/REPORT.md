# Track 4 Stage-1: `track4_obl_gpu_bench` (`LH-DEC29`)

## Summary

Implemented the hardened `obl_tp2` headers (folding all four Stage-1 hardening items from `LN-REV-TRACK4-PROTO-V2`), the pure C++20 GPU/host contract and exact CPU oracle (`track4_obl_gpu_spec.hpp`), the wave32 `gfx1151` HIP kernels (`track4_obl_gpu_gfx1151.hip`), the standalone parity and interleaved AB/BA benchmark harness (`track4_obl_gpu_bench.hip`), and the host regression/adversarial test suite (`test_track4_obl_gpu.cpp`) strictly under untracked `work/track4-obl-gpu-bench/`.

Zero tracked repository files were edited. Per containment rules, no `hipcc`, `ssh`, `scp`, `cargo`, GPU, or `hw-runs/` commands were executed. All host commands were pinned to CPU 3 (`taskset -c 3`), and all `/tmp/t4-gpu-*` scratch files were deleted.

## Deliverables

| File | Purpose | Lines | SHA-256 |
|---|---|---:|---|
| `work/track4-obl-gpu-bench/obl_tp2_page_router.hpp` | Upgraded v2 router with hardening fixes #1a, #1b, #2, and #4a | 1279 | `6570d56b5559a2ddc7acc6edca7f860b7669c84a8aa873f7a040e769accd0720` |
| `work/track4-obl-gpu-bench/obl_tp2_verifier.hpp` | Upgraded v2 verifier with hardening fixes #3 and #4b | 1088 | `33ba440bc6e1559f11f2b775d5c62bdb4644c75bc5df493324d31be4f554f96d` |
| `work/track4-obl-gpu-bench/track4_obl_gpu_spec.hpp` | C++20 contract, shared POD structs, zero-FP64 IEEE-754 helpers, launch validators, `< 240 MiB` static budgets, CPU reference oracles | 994 | `715eb8091f80e15ee870408c68b4277e3756d791b734d0109ff80d90294c7ae0` |
| `work/track4-obl-gpu-bench/track4_obl_gpu_gfx1151.hip` | Wave32 `gfx1151` HIP kernels (Arm A contiguous `G`, Arm B single-owner paged `G`, FP32/BF16 sharded softmax partial, 3-rank merge + 288 B SoA verifier, direct binary64-bit edge verifier) | 593 | `0e63de6260129ecde733c2b02e5072bdeb78b40bca79008e6d99aca8c484101c` |
| `work/track4-obl-gpu-bench/track4_obl_gpu_bench.hip` | Self-contained parity-first harness and interleaved AB/BA timer with `0xA5` poisoning, CLI validation, and `< 240 MiB` `MemTracker` | 1396 | `729214dc588a959b2fdfbe134254bc080ffb01886447307607fb8a5e9cf0cd1b` |
| `work/track4-obl-gpu-bench/test_track4_obl_gpu.cpp` | Host C++20 unit, hardening regression, and oracle tests (`7,142,279` checks) | 967 | `24e84918a676c87e78b1dacd60678187ffbfae6de67972873d95126a412fa719` |

Note: `obl_tp2_parking_mac.hpp` was untouched in the read-only v2 prototype and was not copied into this GPU microbench folder, so the `~1,000` parking MAC checks remain in the v2 host suite while this suite covers the router, verifier, all four hardening items, and the GPU spec/oracles (`7,142,279` total checks vs `6,784,540` in v2).

## Hardening Checklist (`LN-REV-TRACK4-PROTO-V2`)

Every hardening item was reproduced failing (Red) on the unpatched v2 headers and verified passing (Green) on the upgraded headers:

| Item | Change | Red Check (v2) | Green Verification |
|---|---|---|---|
| **#1a** | `obl_tp2_page_router.hpp`: clamp `entries.reserve(...)` in `reference_replicated_g_shortlist` against `scores.size()` (overflow-checked) and widen `start + block_tokens` to `uint64_t` in both loops | `ulimit -v 4194304`: threw `std::bad_alloc` (`exit=2`) | Passes under `ulimit -v 4194304` returning `{0, 1, 2}` |
| **#1b** | `obl_tp2_page_router.hpp`: validate all 3 frame headers, vector sizes, flags, and sentinel slots and sum `total_valid_count` before reserving in `merge_g_index_frames` | `-O0`, `ulimit -v 4194304`, `expected_k = 1 << 30`: threw `std::bad_alloc` (`exit=2`) | Returns `GStatus::Invalid` cleanly without allocating |
| **#2** | `obl_tp2_page_router.hpp`: added O(1) session membership check (`m.logical_page >= st->pages.size() || st->pages[m.logical_page] != h`) in `acquire_reader` | Same-tenant unrelated session leased another session's handle (`status=0, tok=1, exit=2`) | Unrelated same-tenant session returns `GStatus::AuthMismatch`; forked session sharing the handle succeeds |
| **#3** | `obl_tp2_verifier.hpp`: reused offset-12 `reserved` field of `RejectionRequest` for `rejected_draft_id`, validated in wire codec and `Rank1ProposerHost::handle_rejection` (zero extra wire bytes) | Wire `ids` flip `0 -> 1` on a rejecting step returned `EngineStatus::Ok` (`exit=2`) | Rejected-step flip returns `EngineStatus::Protocol` with zero state mutation across all 3 ranks; OOV `rejected_draft_id` fails closed |
| **#4a** | `obl_tp2_page_router.hpp`: clear `out_binding = {}` at entry of `fork_session` | Failed `fork_session` left stale `out.session_id = 456` (`exit=2`) | Failed `fork_session` zeroes `out_binding` (`0, 0, 0`) |
| **#4b** | `obl_tp2_verifier.hpp`: replaced `std::vector<std::vector<uint32_t>> committed_tokens` with pre-allocated `FixedTokenBuffer` (no `std::vector` inside) and capacity check in `validate_commit` returning `EngineStatus::Capacity` | `commit_validated(...) noexcept` called `std::vector::push_back` (could allocate or `std::terminate`) | `static_assert(noexcept(...))`, `append_noexcept` strictly refuses overflow with zero throw/alloc, and `verify_round` aborts all 3 ranks atomically on `EngineStatus::Capacity` |

## Kernel Design and Memory Budget

### Kernel 1: Single-Owner Paged `G` Block-Max (`page_tokens = 256`, `block_tokens = 8`)
- `g_contig_block_max_kernel` (Arm A) processes contiguous `float scores[S][L]` at 1 CTA (256 threads, 8 waves) per 256-token page using `seg8_max` (`ds_swizzle` for mask 4, `update_dpp` for masks 1 and 2; zero LDS, zero barriers, zero `ds_bpermute`).
- `g_paged_block_max_kernel` (Arm B) reads `page_owners[s * num_pages + lp]`: invalid owners (`>= 3`) set `GStatus::Invalid = 1`; non-owned pages return immediately without reading `g_scores` or writing `out_peaks`. Owned pages validate `handle < pool_pages` and `out_slot < out_pages_cap`, mask positions `>= seq_len` without reading tail padding (so `NaN`/`+inf` past `L = 409,647` on partial page `1,600` never triggers false errors), reject in-bounds `NaN`/`+inf` with `GStatus::NonFinite = 10` (precedence `Invalid(1) > Protocol(9) > NonFinite(10) > Ok(0)`), and write compact `(peak, global_block_id)` records.
- `-inf` (`0xFF800000u`) is the masked bottom key (`0`); `+0.0f` and `-0.0f` canonicalize to `+0.0f` (`kZeroKey = 0x80000000u`).

### Kernel 2: Sharded Softmax Prob + Zero-FP64 `288 B` SoA Rejection Verifier
- `V = 131,072` sharded across 3 ranks as `43,691 / 43,691 / 43,690`.
- `sharded_softmax_fp32_kernel` and `sharded_softmax_bf16_kernel` share `sharded_softmax_partial_impl<LogitT>` (BF16 widens losslessly via `uint32_t(b) << 16`). Scaling happens in FP32 before max-subtraction (Spellbreak A30b rule). Reduction uses deterministic 5-step wave32 butterfly (`__shfl_xor` for masks `16, 8, 4, 2, 1`) followed by a fixed 8-wave LDS tree (`64 B` LDS total), matching `oracle_sharded_softmax_partial_f32`. Non-finite logits or non-finite intermediate `expf` set `GStatus::NonFinite = 10`.
- `sharded_softmax_reduce3_kernel` merges the 3 rank partials in fixed `(0, 1, 2)` order in 1 wave32 (zero LDS, zero FP64), cross-checks `draft_id == target_ids[row]`, and evaluates rejection directly on `288 B` `SoaProposal24Bits` chunks (`static_assert` identical layout to `SoaProposal24`).
- To guarantee zero FP64 instructions in device ISA while keeping exact IEEE-754 binary64 parity with `obl_tp2_verifier.hpp::accept_token`, `t4_f32_to_f64_bits`, `t4_f64_mul_rne_bits` (portable 32x32->64 limbs, zero `__int128`), and `t4_accept_token_f64bits` execute purely in integer `uint64_t` logic, including the `p >= q` short-circuit for subnormal `p == q == 2^-1074` at `u = nextafter(1.0, 0.0)`.
- `verify_soa_proposal_f64bits_kernel` directly tests raw binary64 edge cases (`2^-1074`, `q == 0`, `q < 0`, `q > 1`, `q = NaN`, `u = 1.0`, `p = +inf`) on `gfx1151`.

### Static `< 240 MiB` Memory Budget (Compile-Time `static_assert` Verified)
- **Phase 1 (`G` Arm A + all 3 ranks Arm B + host copies + `64 MiB` flush at `S = 16, L = 409,647`):** `189.74 MiB` (`50.26 MiB` below `240.00 MiB`).
- **Phase 2 (FP32 + BF16 logits for `64` rows at `V = 131,072`, GPU + host + `64 MiB` flush):** `160.01 MiB` (`79.99 MiB` below `240.00 MiB`).
- During runtime, `track4_obl_gpu_bench.hip` tracks both GPU and host allocations in `MemTracker` and runs the entire parity suite before allocating the flush buffer or starting timing. Note: passing `--flush-mb 128` at `S = 16, L = 409,647` would push Phase 1 timing over `240 MiB` and be refused by `MemTracker`; the default `--flush-mb 64` fits with over `60 MiB` headroom.

### Expected `gfx1151` Resource Targets (To Confirm via `hipcc` + `audit_isa.py`)
| Kernel | Wave | Threads/CTA | LDS | FP64 | Expected Spills | Expected `bpermute` |
|---|---|---:|---:|---:|---:|---:|
| `g_contig_block_max_kernel` | wave32 | 256 | 0 B | 0 | 0 | 0 |
| `g_paged_block_max_kernel` | wave32 | 256 | 0 B | 0 | 0 | 0 |
| `sharded_softmax_fp32_kernel` | wave32 | 256 | 64 B | 0 | 0 | 10 (5 max + 5 sum butterfly) |
| `sharded_softmax_bf16_kernel` | wave32 | 256 | 64 B | 0 | 0 | 10 (5 max + 5 sum butterfly) |
| `sharded_softmax_reduce3_kernel` | wave32 | 32 | 0 B | 0 | 0 | 0 |
| `verify_soa_proposal_f64bits_kernel` | wave32 | 32 | 0 B | 0 | 0 | 0 |
| `bench_flush_kernel` | wave32 | 256 | 1024 B | 0 | 0 | 0 |

## Verification Logs (CPU 3 Only)

Toolchain: GCC `16.2.1`, Clang `23.1.8` (all pinned via `taskset -c 3`).

| Check | Result |
|---|---|
| `g++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off` (`ulimit -v 4194304`) | Exit 0, `7,142,279` checks PASSED |
| `clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=undefined -fno-sanitize-recover=all` | Exit 0, `7,142,279` checks PASSED |
| `clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all` (`detect_leaks=1:halt_on_error=1`) | Exit 0, `7,142,279` checks PASSED, 0 leaks |
| GCC strict (`-Wpedantic -Wshadow -Wsign-conversion -Wcast-qual -Wundef -Werror -fsyntax-only`) | Exit 0, 0 warnings |
| Clang strict (`-Wpedantic -Wshadow -Wsign-conversion -Wcast-qual -Wundef -Werror -fsyntax-only`) | Exit 0, 0 warnings |
| Host stub C++20 syntax check of `track4_obl_gpu_gfx1151.hip` and `track4_obl_gpu_bench.hip` (GCC + Clang strict, `-Wno-unused-parameter -Werror`) | Exit 0, 0 warnings (caught and fixed a trailing `\` multi-line `//` comment in `track4_obl_gpu_bench.hip` that would have failed `-Werror=comment` under `hipcc`) |
| Zero-FP64 bit helper checks inside `test_track4_obl_gpu.cpp` | `65,536/65,536` BF16 values, `100,000` `f32 -> f64` conversions, `100,000` `f64_mul_rne_bits` exact bit-for-bit matches |
| Full `V = 131,072` FP32 softmax CPU oracle vs `double` `std::exp` oracle | `max |p_f32 - p_f64| = 4.046e-07` (pre-decided tolerance: `1e-5`) |
| `find_litter.py --all work/track4-obl-gpu-bench` | 0 candidates |
| PII / non-ASCII / TODO / em-dash scan across all 6 source files | 0 hits |
| Device `double` / `malloc` / `new` / `printf` / `assert` scan on `track4_obl_gpu_gfx1151.hip` | 0 hits |

### `perf_redflag_scan.py` Accounting (All Hits Reviewed)
- `obl_tp2_page_router.hpp` `HIGH DEBUG_BUILD` (1): **False positive** (inherited comment `// Reference replicated-G dense top-K ...`).
- `track4_obl_gpu_gfx1151.hip` `CHECK ATOMIC_OR_VOLATILE` (2): **Justified** (`atomicCAS` in `reject_err`, executed only on error paths).
- `track4_obl_gpu_gfx1151.hip` `CHECK BARRIER_ADDED` (1): **Justified** (`__syncthreads()` fallback for non-`__HIPCC__`; HIP builds use `__work_group_barrier(__CLK_LOCAL_MEM_FENCE)` for the 64 B LDS tree reduction).
- `track4_obl_gpu_bench.hip` `CHECK FP64_IN_KERNEL` (29), `CHECK ALLOC_IN_PATH` (3), `HIGH BLOCKING_COPY` (2), `HIGH HOST_SYNC` (7), `CHECK LOGGING_IN_PATH` (43): **False positive / Justified** (host-only benchmark setup, `double` host oracle and `printf` formatting, sync/copy outside timed `hipEventRecord` intervals; zero `double` in any device function).
- `test_track4_obl_gpu.cpp` `CHECK LOGGING_IN_PATH` (9): **Justified** (unit-test runner stdout/stderr reporting).

## Not Verified (Requires Lead Orchestrator)

- `hipcc --offload-arch=gfx1151 -std=c++20 -O3 -Wall -Wextra -Werror` cross-compilation (host stub syntax check is not a substitute for real `hipcc` compilation).
- `audit_isa.py` verification of zero spills, zero scratch, zero FP64 instructions, VGPR/SGPR/LDS counts, and exact `bpermute` counts.
- Real `gfx1151` parity suite execution, GPU `expf` vs host `std::exp` ULP measurement, and interleaved AB/BA hardware timings.
- Independent code review prior to any cluster deployment.

## Cleanup

- Deleted `/tmp/t4-gpu-test` and `/tmp/t4-gpu-red` (`CLEANUP_OK: no /tmp/t4-gpu-* remaining`).
- Verified `git status --short` shows only `?? work/`.
