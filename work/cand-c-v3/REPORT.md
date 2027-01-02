# Combined DeepSeek Flagship Candidate C v3 Report

Assembles all verified DeepSeek optimizations onto base commit `db0143abed1c91c5c69f984f0cd69f7df934949d` (`b8`) and fixed Candidate B v3 (closing all 5 `LN-REV-CANDB2` blockers), with zero conflicts left unresolved and full host verification complete on CPU 8.

No `ssh`, `scp`, `hipcc`, GPU device, model weight, cluster node, or `hw-runs/` path was touched. No tracked repository file or global config was modified. All temporary staging directories were deleted before exit.

## Deliverables and SHA-256 Digests

| Artifact | Lines | Bytes | SHA-256 |
|---|---:|---:|---|
| `cand_c_v3_delta_vs_cand_b_v3.patch` | 5,944 | 242,694 | `1861523d112bdc13e3bf69562a83f32e87c581e43586deec364c06cd3dc2c06c` |
| `cand_c_v3_overlay_vs_b8.patch` | 20,753 | 876,290 | `150897e0f8c8f53ea03a64b00eeb107d4e9462ba912ca1bdfff5eebc3c8c2e37` |

Pinned read-only inputs verified before assembly:

| Input | Ref / SHA-256 |
|---|---|
| Base commit (`b8`) | `db0143abed1c91c5c69f984f0cd69f7df934949d` |
| `cand_b_v3_overlay_vs_b8.patch` | `f123df9fb7d0553d46c9a8251b65ab6769c0fc70ed70e3c6e1a45e2077bec9ef` |
| `cand_c_v1_delta_vs_cand_b_v2.patch` | `14c05c079a0bd187fd01b9b6e2adb9a561a7ef39551f2732aa4c7d7157a4b308` |
| `cand_c_v2_delta_vs_cand_c_v1.patch` | `7e3dbbc3ecb8ecffdf64aa5a2f1e5d541b88cc5b0348f52f1bbc60128ed9aec4` |
| `index_513_prod_delta_vs_cand_c_v1.patch` | `3a9b42b13574fd0768235b19568fa79e3d08e19507685a2c19cc01037414bf71` |

Git tree IDs produced in the temporary assembly repo:

- `b8` tree: `e9d427789c4c149b3310e01754f024f99bed0211`
- `b8 + cand-b-v3` tree: `056a9332a1c43be67845bd1f0d1f94803d7fdd93`
- `b8 + cand-c-v3` tree: `09a18ab58dd097c340b909b6123a48c03a0a051c`

## Feature Composition Table

| Component | Key Files | Status in Candidate C v3 |
|---|---|---|
| `eval11` + `cand-a-v2` | `kernels/runtime/`, `kernels/transport/`, `kernels/hip/`, `control-plane/` | Preserved verbatim from `cand_b_v3_overlay_vs_b8.patch` |
| `cand-b-v3` (`LN-REV-CANDB2` fixes #1 to #5) | `runtime_internal.hpp`, `dspine2.cpp`, `spec.cpp`, `test_runtime.cpp` | Preserved intact: global 576-row budget, live caller `slot_max_allowed`, 18-row `use_cyclic_spec_verify` + `local_dec[6]`, unified `run_drafts_budgeted` shared 16-row hybrid budget and total `active_streams`, v3 regression tests |
| `LH-A06` balanced chunking + `kDecodeMetaOff = 8192` | `runtime_internal.hpp`, `forward.cpp` | Preserved intact (`index_chunk_step`, four `static_assert`s) |
| `A16` rolling session hash reuse | `control-plane/src/ffi.rs` | Applied cleanly; `parked_matches` returns `Option<SessionHasher>` |
| `A19` suffix rejection backoff (pure + hybrid) | `runtime_internal.hpp`, `spec.cpp`, `dspine2.cpp`, `test_runtime.cpp` | Merged cleanly onto `cand-b-v3` with live caller `max_tokens` enforcement preserved even when backed off |
| `LH-A15` multimodal parked-session reuse (`409,600 -> 33`) | `control-plane/src/{ffi.rs,http.rs,scheduler.rs}`, `halomesh_runtime.h`, `runtime.map`, `engine.cpp`, `vision.cpp`, `runtime_internal.hpp` | Applied cleanly; optional `hm_engine_get_parked_state` ABI and fail-closed checks preserved |
| `A23` Rust adaptive 400K prefill chunking | `control-plane/src/{ffi.rs,scheduler.rs}` | Applied cleanly, plus 2-line `progress_at` fix capturing Turn 2's `lease.admitted_at` before `parked.lease.clone()` replaces it |
| `LD-DEC9` `index_513_shortlist_kernel` | `kernels/hip/index.hip`, `kernels/hip/selection.hpp`, `kernels/tests/test_index_513.cpp`, `kernels/CMakeLists.txt` | Applied cleanly with zero conflict; dispatch `n > 131072u || (n > 40960u && m >= 2u)` |

## Diff Stats

Delta vs Candidate B v3 (`cand_c_v3_delta_vs_cand_b_v3.patch`):

```text
 control-plane/src/ffi.rs                   | 3751 +++++++++++++++++++++++++++-
 control-plane/src/http.rs                  |   61 +-
 control-plane/src/scheduler.rs             |  252 ++
 kernels/CMakeLists.txt                     |    2 +-
 kernels/hip/index.hip                      |  244 +-
 kernels/hip/selection.hpp                  |    5 +
 kernels/runtime/include/halomesh_runtime.h |   35 +
 kernels/runtime/runtime.map                |    1 +
 kernels/runtime/src/dspine2.cpp            |    6 +-
 kernels/runtime/src/engine.cpp             |   72 +
 kernels/runtime/src/runtime_internal.hpp   |   19 +-
 kernels/runtime/src/spec.cpp               |    8 +-
 kernels/runtime/src/vision.cpp             |   34 +-
 kernels/runtime/tests/test_runtime.cpp     |  245 ++
 kernels/tests/test_index_513.cpp           |  375 +++
 15 files changed, 4992 insertions(+), 118 deletions(-)
```

Full overlay vs `b8` (`cand_c_v3_overlay_vs_b8.patch`):

```text
 36 files changed, 16203 insertions(+), 1008 deletions(-)
```

## Conflict Resolution and Merge Decisions

Only two files had textual conflicts when applying `cand_c_v1_delta_vs_cand_b_v2.patch` onto `cand-b-v3`; `cand_c_v2_delta_vs_cand_c_v1.patch` and `index_513_prod_delta_vs_cand_c_v1.patch` applied cleanly with zero conflict (`-C3 --whitespace=error`).

1. **`kernels/runtime/src/dspine2.cpp` (`dspine2_hybrid_suffix_extend`, line 526):**
   - Merged `A19`'s `(e.adaptive && seq.backed_off()) ? 0u : ...` guard directly over `cand-b-v3`'s `std::min({e.suffix_limit, seq_room, caller_room, shared_room, kDspine2HybridMaxDrafts - k_ds})`.
   - Backed-off streams extend by 0 rows, so they cannot violate `Dspine2HybridBudget`, `global_room`, or `caller_room`. Non-backed-off streams keep every `cand-b-v3` room bound.

2. **`kernels/runtime/src/spec.cpp` (`plan_drafts` line 1170 and `resolve_drafts` `slot_max_allowed` line 1282):**
   - `plan_drafts` took the exact `A19` hunk clearing `pending_q_deterministic` and `suffix_hit` when `pending_draft_count == 0`.
   - `resolve_drafts` merged `A19` into `cand-b-v3`'s `slot_max_allowed` helper and tightened one edge case: returning `std::min(granted, live_cap)` instead of bare `granted` when `e.w.dspine2 && e.adaptive && s.backed_off()`. That way, if a caller lowers `slot.sp.max_tokens` below `granted` while a slot is backed off, live `max_tokens` / `ctx_rem` enforcement from `LN-REV-CANDB2` Finding #2 still holds. Non-DSpine2 paths still return `granted`.

3. **`kernels/runtime/tests/test_runtime.cpp` (`test_suffix_backoff_a19`):**
   - Preserved `cand-b-v3`'s entire `test_cand_a_v2_regressions()` and `g in {13..18}` cyclic verify coverage untouched.
   - Kept `cand-c-v1`'s `test_suffix_backoff_a19()` Items 1 to 7d and added Item 7e covering: (i) non-backed-off `Dspine2HybridBudget` capping (`global_room = 2`, `slot_max_drafts[0] = 7` -> `pending_draft_count == 6`), (ii) backed-off stream with `Dspine2HybridBudget` staying at `1`, and (iii) backed-off slot with lowered live `slot.sp.max_tokens = hs.emitted + 3u` (`live_cap = 2 < granted = 4`) rejecting `3` drafts (`HM_ENGINE_E_PROTOCOL`) and accepting `2` drafts (`HM_ENGINE_OK`).

4. **`control-plane/src/ffi.rs` (`A23` + `LH-A15` `progress_at` edge case):**
   - Captured `let progress_at_admitted = job.lease.as_ref().map(|lease| lease.admitted_at);` right before `admit_pending` replaces `job.lease` with `parked.lease.clone()`, and set `progress_at: progress_at_admitted.unwrap_or_else(Instant::now)` on `ActiveSeq`.
   - For fresh jobs and normal `409,600 -> 33` parked tool returns behavior is unchanged. For a resumed turn that ever appends `>= 409,600` fresh uncached tokens, `oldest_cold` now measures Turn 2's admission time instead of Turn 1's stale timestamp.
   - Verified inside `ffi::tests::multimodal_parked_return_preempts_409600_cold_in_mixed_batch` using a 600s backdated Turn 1 `AdmissionLease` and a live Turn 2 `AdmissionLease`.

5. **Preserved invariants checked directly on the assembled tree:**
   - `forward.cpp:608` calls `index_chunk_step(count, cap)`; `forward.cpp:2739` checks `use_cyclic_spec_verify(e, g)`; `forward.cpp:2810` calls `eng_hist_rollback`; `forward.cpp:2827` keeps `s->suffix_stats.observe` guarded.
   - `runtime_ops.hip:891-896` unconditionally mirrors `err` to `device_error_mirror`.
   - `engine.cpp:148` scrubs `s.suffix_stats` with `explicit_bzero`; `engine.cpp:2584` exports `hm_engine_get_parked_state` (also in `halomesh_runtime.h:163` and `runtime.map:10`).
   - `runtime_internal.hpp:95-98, 115, 2570-2594` keep `kDspine2HostStageBytes`, `kDecodeMetaOff = 8192u`, `use_cyclic_spec_verify` ceiling `18u`, and `RowDecision local_dec[6]{}` with all four `static_assert`s.
   - `kernels/hip/index.hip:859` dispatches `index_513_shortlist_kernel` with `combined && (p.block_ids || p.blocks) && shortlist_selection(p.m, p.n)`.
   - `kernels/hip/selection.hpp:35` defines `shortlist_selection(m, n)` as `n > 131072u || (n > 40960u && m >= 2u)`.
   - `spec.cpp:1216-1483` and `dspine2.cpp:440-1637` keep `run_drafts_budgeted`, `global_room`, `hybrid_room`, `hybrid_reserved`, `slot_max_allowed`, and total `active_streams`.

## Host Verification Results (CPU 8)

All compilation and test runs were pinned with `nice -n 19 ionice -c 3 taskset -c 8`. Non-ASan C++ binaries ran under `ulimit -v 1048576`.

### Zero-Fuzz Patch Roundtrip and Byte Identity

- `git diff --check cand-b-v3..cand-c-v3` and `git diff --check b8..cand-c-v3`: exit 0.
- `cand_c_v3_delta_vs_cand_b_v3.patch` forward and reverse `git apply --check -C3 --whitespace=error` on `b8 + cand-b-v3`: `DELTA_FWD_REV_C3=OK`.
- `cand_c_v3_overlay_vs_b8.patch` forward and reverse `git apply --check -C3 --whitespace=error` on `b8`: `OVERLAY_FWD_REV_C3=OK`.
- `diff -ruN --exclude=.git` between `(b8 + cand-b-v3 + delta)`, `(b8 + overlay)`, and the assembled stage tree: `TREE_EQ_DELTA_OVERLAY=OK`, `TREE_EQ_STAGE=OK`.

### Rust (`control-plane`)

- `cargo fmt --check`: `FMT_OK` (exit 0).
- `cargo clippy --offline --all-targets -- -D warnings`: `CLIPPY_OK` (exit 0, 0 warnings).
- `cargo test --offline --lib`: `test result: ok. 105 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 11.64s`.
  - Confirmed target tests passed: all 4 `ffi::tests::adaptive_*`, all 4 `scheduler::tests::adaptive_*`, `concurrent_suffix_widths`, `multimodal_parked_return_preempts_409600_cold_in_mixed_batch` (including the new `progress_at` assertions), `multimodal_parked_session_reuse_409600_and_invariants`, `parked_resume_fallbacks_hash_fresh_without_state_leak`, and `parked_resume_reuses_rolling_session_hash_across_boundaries`.

### C / C++ Syntax and Mock-HIP Checks

- `gcc -std=c11 -Wall -Wextra -Werror` and `g++ -std=c++20 -Wall -Wextra -Werror` on `kernels/runtime/include/halomesh_runtime.h`: `HEADER_OK`.
- GCC 16.2.1 (`-std=c++20 -O2 -DNDEBUG -D__HIP_PLATFORM_AMD__ -DHM_TIER1_EAGER_FUSIONS=1 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsyntax-only`): `dspine2.cpp`, `spec.cpp`, `engine.cpp`, `prefix.cpp`, `math.cpp`, `forward.cpp`, `vision.cpp`, and `test_runtime.cpp` all `OK` (0 warnings).
- Clang 23.1.8 (same flags): all 8 files `OK` (0 warnings).
- Clang 23.1.8 mock-HIP host-only (`-x hip --cuda-host-only -nogpuinc -nogpulib -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -Wno-unknown-attributes -DHM_TARGET_WGPS=20 -fsyntax-only`) on `kernels/hip/index.hip`: `MOCK_HIP_INDEX_CLANG=PASS`.

### Host Executable Tests

- `kernels/tests/test_index_513.cpp` (GCC 16.2.1, Clang 23.1.8, Clang 23.1.8 ASan/UBSan): all 3 passed with `SUMMARY combos=30 shortlist_combos=23 baseline_combos=7 rows=770 mode_checks=2310 nonfinite_cases=60 invalid_cases=30`.
- `kernels/tests/test_index.cpp` (GCC 16.2.1, Clang 23.1.8, Clang 23.1.8 ASan/UBSan): all 3 passed with `576 stable whole-bin cases passed`.
- Standalone `test_cand_b_v3_host.cpp` (GCC 16.2.1, Clang 23.1.8, Clang 23.1.8 ASan/UBSan): `SUMMARY checks=29760 fails=0`, `CB3_GCC_CLANG_BYTE_IDENTICAL=OK`, `CB3_ASAN_UBSAN_BYTE_IDENTICAL=OK`, `TEST_CAND_B_V3_FIXES PASS`, `SLAB_BYTES=3080192`, `ARG_HOST_BYTES=65536 META_OFF=8192 ATTN_END=65536 MAX_END=122880`.
- Real-source host harness compiled directly from assembled `runtime_internal.hpp`, `dspine2.cpp`, `spec.cpp`, `math.cpp`, and verbatim extracted `test_dspine2_early_stop_and_resolve_compact()`, `test_cand_a_v2_regressions()`, and `test_suffix_backoff_a19()` (Items 1 to 7e), with `InlinePeers` routing and aborting stubs for unused GPU/RDMA functions:
  - GCC 16.2.1 (`-O2 -Wall -Wextra -Werror`): `REAL_TEST_SUMMARY checks=2650 fails=0`.
  - Clang 23.1.8 (`-O2 -Wall -Wextra -Werror`): `REAL_TEST_SUMMARY checks=2650 fails=0`.
  - Clang 23.1.8 ASan/UBSan (`-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer`, `detect_leaks=1`, `halt_on_error=1`): `REAL_TEST_SUMMARY checks=2650 fails=0`.

### Mutation Checks

- `MUT1_GLOBAL_ROOM_IGNORED` (`dspine2.cpp`): **CAUGHT** (`s.pending_draft_count == 4u`).
- `MUT2_SLOT_MAX_IGNORED` (`dspine2.cpp`): **CAUGHT** (`s.pending_draft_count == 4u`).
- `MUT3_A19_HYBRID_DROPPED` (`dspine2.cpp`): **CAUGHT** (`hs.pending_draft_count == 1u`).
- `MUT4_A19_RESOLVE_DROPPED` (`spec.cpp`): **CAUGHT** (`resolve_drafts(he, bad_plan, *bad_extend) == HM_ENGINE_E_PROTOCOL`).
- `MUT5_BACKED_OFF_IGNORES_LIVE_CAP` (`spec.cpp`): **CAUGHT** (`resolve_drafts(he, tight_bad, *emit_3) == HM_ENGINE_E_PROTOCOL`).
- `MUT_PROGRESS_AT` (`control-plane/src/ffi.rs`): **CAUGHT** (`left: 509075s` stale Turn 1 vs `right: 509675s` Turn 2).
- `MUT_INDEX513` (`kernels/hip/selection.hpp`): **CAUGHT** (`dispatch boundary mismatch at N=131072 M=1`).
- `MUT6_GLOBAL_ROOM_FULL_576` (`spec.cpp`): **Escaped** in verbatim `test_runtime.cpp` only (disclosed: `test_cand_a_v2_regressions()` calls `resolve_drafts` with a lambda mock rather than `&run_drafts`, so `run_drafts_budgeted` was not exercised by that mutation; `cand-b-v3` tested that path in its standalone driver, and `dspine2_hybrid_suffix_extend` directly caught `MUT1_GLOBAL_ROOM_IGNORED`).

## Slowdown, ML Integrity, Litter, and Privacy Scans

- `perf_redflag_scan.py --files work/cand-c-v3/cand_c_v3_delta_vs_cand_b_v3.patch`: 18 hits (2 HIGH, 16 CHECK), all accounted for:
  - `SLEEP_OR_SPIN` (line 2872, `std::thread::sleep(Duration::from_millis(40))`): **Justified** (TTL-expiry unit test waiting past a 20 ms TTL in `ffi::tests`).
  - `CACHED_RESULT` (line 4267, `let cached_tokens = if live_prefix_cache {`): **False positive** (pre-existing context line in `http.rs`).
  - `LOCK` (lines 143, 4543): **False positive** (pre-existing context lines in `JobQueue::pop_matching` and `AdmissionLease::new`).
  - `LOCK` (lines 1708, 1749, 1753, 3267, 3298, 3378, 3397): **Justified** (unit-test fixtures and `Condvar` sync in `ffi::tests`, never production hot paths).
  - `LOCK` (line 5091, `std::lock_guard<std::mutex> lk(eng->step_mu)`): **Justified** (inside `hm_engine_get_parked_state`, called only at park/resume boundaries, never in per-token decode).
  - `ATOMIC_OR_VOLATILE` (lines 4745, 4848, 4874): **Justified** (shared-memory per-wave histogram `atomicAdd` and shared `bad` flag `atomicCAS` inside `index_513_shortlist_kernel`; zero global atomics).
  - `LOGGING_IN_PATH` (lines 5561, 5599, 5938): **False positive / Justified** (pre-existing `test_runtime.cpp::main` context line and `test_index_513.cpp` failure/summary prints; zero logging in kernels).
- `ml_redflag_scan.py --files work/cand-c-v3/cand_c_v3_delta_vs_cand_b_v3.patch`: 14 CHECK hits, 0 HIGH:
  - `SEED` (lines 1294, 1806, 1834, 1870, 2417, 3355, 3507, 3588, 3765, 3888): **Justified** (`seed: None` test request fixtures only).
  - `SEED` (lines 5605, 5606): **False positive** (fixed SplitMix constants in `test_index_513.cpp`).
  - `SUBSET` (lines 4734, 5616): **False positive** (top-k radix `rank = width > limit ? limit : 0` cap, not data subsetting).
- `find_litter.py --base cand-b-v3` (inside temp stage repo): `Total candidates: 0.`
- Privacy/secret/dash/debug scan across added lines of both patches (`home_path`, `em_dash`, `en_dash`, `priv_ipv4`, `secret_prefix`, `email`, `owner_handle`, `debug_marker`, `Co-Authored-By:`): `TOTAL_PRIVACY_HITS=0`.

## Not Verified Here / Pending Gates

1. **Cross-build and ISA audit (`gfx1151`):** `hipcc` is prohibited here. Cross-building `kernels/`, `kernels/transport/`, and `kernels/runtime/` with `--offload-arch=gfx1151`, running full `ctest` (including `test_index_513`, `test_index`, and `test_runtime`), and running `python3 kernels/tests/audit_isa.py gfx1151` (wave32, 0 spills, 0 dynamic stack, 0 private segment, 0 FP64, and `index_513_shortlist_kernel` `vgpr_count <= 32`, `group_segment_fixed_size == 44120`) remain pending on an authorized build host.
2. **`revocation_purge_contract` integration test:** not executed offline (requires `HALOMESH_TOKENIZER_PATH`).
3. **independent Stage 4 review:** independent reviews must review `cand_c_v3_delta_vs_cand_b_v3.patch` and `cand_c_v3_overlay_vs_b8.patch` (zero self-approval) before any cluster push.
4. **Live 4D silicon A/B gate:** cold/warm/queued TTFT, solo/concurrent/floor/p99 decode tok/s, cold prefill tok/s, and exact greedy plus `temp > 0` sampled parity remain unmeasured in this host-only assembly.

## Action Queue (In Exact Order)

1. **Run independent Stage 4 review** on `work/cand-c-v3/cand_c_v3_delta_vs_cand_b_v3.patch` and `work/cand-c-v3/REPORT.md`. Nothing blocks this step.
2. **Cross-build for `gfx1151` on the dev/build machine**, run full `ctest` (including `test_index_513`, `test_index`, and `test_runtime`), and run `audit_isa.py gfx1151` on the built `.so` libraries and benchmark binary. Blocked on step 1 sign-off.
3. **Run paired 4D silicon A/B parity and performance qualification** against `cand-b-v3` and `b8` covering 400K/524K `index_513` dispatch, `409,600 -> 33` multimodal parked returns in mixed batches, mixed 576-row prefill + suffix + deferred DSpine2 batches, lowered live `max_tokens` mid-flight (both backed-off and active), and `count = 13..16` sampled cyclic verify. Blocked on step 2.
