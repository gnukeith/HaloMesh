# Candidate B v3 Report: Closing All Five LN-REV-CANDB2 Findings

## Artifacts and SHA-256 Digests

| Artifact | Lines | SHA-256 |
|---|---:|---|
| `cand_b_v3_delta_vs_cand_a_v2.patch` | 1,694 | `e53cecba3eeee40e9c62e77f2b7b87986e87036ec6d9e6161acb5c1a06bd56d4` |
| `cand_b_v3_overlay_vs_b8.patch` | 15,130 | `f123df9fb7d0553d46c9a8251b65ab6769c0fc70ed70e3c6e1a45e2077bec9ef` |
| `test_cand_b_v3_host.cpp` | 1,596 | `b4330a08dbc68f6ae5745a9347d8b8bbdb4e792f09b039f93e456b0662ae87ee` |

Pinned read-only inputs:

| Input | Ref / SHA-256 |
|---|---|
| Base repository commit (`b8`) | `db0143abed1c91c5c69f984f0cd69f7df934949d` |
| `cand_a_v2_overlay_vs_b8.patch` | `3fd287f12ba95630f7809ae304c1d7761888a71e80c0b2bbe0285eef551508ac` |
| `cand_b_v2_delta_vs_cand_a_v2.patch` | `215da6ffde33d94ae3089cd7b033f1c9c0b8e464fbc98ad02707b09c17218f9a` |

## Summary

Candidate B v3 stacks cleanly on approved Candidate A v2 and resolves all five findings from the `LN-REV-CANDB2` Stage 4 review (1 Critical, 2 High, 2 Medium) with zero changes to `control-plane/`, `kernels/hip/`, `kernels/runtime/src/runtime_ops.hip`, `CMakeLists.txt`, `runtime.map`, or RDMA wire formats. The v2-to-v3 fix touches only four files (`runtime_internal.hpp`, `dspine2.cpp`, `spec.cpp`, and `tests/test_runtime.cpp`), keeping the total delta against Candidate A v2 at 7 files. `Dspine2Batch`, `DsparkBatch`, `DraftBatch`, and `DraftRunner` layouts remain unchanged so GPU kernel argument sizes and existing tests stay intact.

## Diff Stats

Delta vs Candidate A v2 (`cand_b_v3_delta_vs_cand_a_v2.patch`):

```text
 kernels/runtime/src/dspine2.cpp          | 316 +++++++++++++++----
 kernels/runtime/src/engine.cpp           |  20 +-
 kernels/runtime/src/forward.cpp          |  10 +-
 kernels/runtime/src/prefix.cpp           |   6 +-
 kernels/runtime/src/runtime_internal.hpp |  80 ++++-
 kernels/runtime/src/spec.cpp             | 262 ++++++++++++++--
 kernels/runtime/tests/test_runtime.cpp   | 517 ++++++++++++++++++++++++++++++-
 7 files changed, 1094 insertions(+), 117 deletions(-)
```

Full overlay vs `b8` (`cand_b_v3_overlay_vs_b8.patch`):

```text
 32 files changed, 11229 insertions(+), 908 deletions(-)
```

## Five Findings Fixed

1. **Finding #1 (CRITICAL, `kSpecBatchRows` 576-row overflow -> `fabric_fatal`):**
   - Added host-only `Dspine2HybridBudget` and `Dspine2DraftBudget` structs in `kernels/runtime/src/runtime_internal.hpp`.
   - `resolve_drafts` (`kernels/runtime/src/spec.cpp`) sums `slot.token_count` across every slot in `plan` (non-deferred prefill, suffix decode, cancel, and deferred DSpine2 slots), verifies `base <= kSpecBatchRows`, and initializes `budget.global_room = kSpecBatchRows - base`.
   - `dspine2_draft_batch` passes `hb.global_room = budget->global_room + (old_group_rows - cur_rows)` into `dspine2_hybrid_suffix_extend` (`kernels/runtime/src/dspine2.cpp`), which caps `shared_room = min(local_room, budget->hybrid_room, budget->global_room)`. After extending, `finish_hybrid` verifies `new_group_rows <= budget->global_room + old_group_rows` and updates `budget->global_room` so `total_plan_rows + sum(ext_i) <= kSpecBatchRows` holds across every subgroup and offer step. Shrinking `k_ds` inside DSpine2 cleanly frees those rows for hybrid extension without ever crossing 576.

2. **Finding #2 (HIGH, stale `offer.sp.max_tokens` overshoot -> `fabric_fatal`):**
   - Before overwriting `w.seq->sp = w.seq->offer.sp` in `resolve_drafts`, a single `slot_max_allowed(slot, s, granted)` helper computes each deferred slot's exact ceiling from live `slot.sp.max_tokens`, `ctx_rem`, `s.emitted`, and `max(granted + 1, kDspine2HybridMaxRows)`, storing it in `budget.slot_max_drafts[w.seq->slot]`.
   - `dspine2_hybrid_suffix_extend` enforces `caller_room = budget->slot_max_drafts[b] > k_ds ? budget->slot_max_drafts[b] - k_ds : 0u` alongside `e.suffix_limit`, `seq_room`, `shared_room`, and `kDspine2HybridMaxDrafts - k_ds`. Lowering `sp.max_tokens` via `hm_engine_set_seq_sampling` after an offer can no longer overshoot `s.pending_draft_count <= max_allowed`.
   - The post-run check in `resolve_drafts` reuses the exact same `slot_max_allowed` helper.

3. **Finding #3 (HIGH, sampled rows 13..16 dropping out of `cyclic_verify_exchange`):**
   - Raised `use_cyclic_spec_verify` ceiling from `12u` to `18u` in `kernels/runtime/src/runtime_internal.hpp`.
   - Widened `RowDecision local_dec[6]{}` inside `cyclic_verify_exchange` (`3 * 6 = 18` rows across 3 ranks; `6 * 8 = 48 B <= 96 B = HM_RDMA_INLINE_MAX_BYTES`).
   - Added compile-time `static_assert`s checking `sizeof(local_dec) <= HM_RDMA_INLINE_MAX_BYTES`, `HM_RDMA_WORLD_SIZE * 6 >= 18u`, `kDspine2HybridMaxRows <= 18u`, and `18u <= kMaxBatchLogitsRows` (20), plus an explicit `if (!g || g > 18u) return HM_ENGINE_E_PROTOCOL;` entry guard.

4. **Finding #4 (MEDIUM, duplicated 16-row hybrid budget and subgroup `active_streams`):**
   - Added `run_drafts_budgeted(Engine &, const DraftBatch &, uint64_t, Dspine2DraftBudget &)` in `kernels/runtime/src/spec.cpp`, called by `resolve_drafts` (when `&run == &run_drafts`), `propose_batch` (when `e.w.dspine2` is set), and `run_drafts` (using a local budget initialized from `batch.size` and total rows).
   - `budget.hybrid_reserved` tracks the sum of `1 + slot.count` across unrun deferred slots; each subgroup subtracts its reservation before calling `dspine2_draft_batch`, computes `hb.hybrid_room = max(0, kDspine2HybridMaxRows - (hybrid_used + cur_rows + hybrid_reserved))`, and adds its final rows to `budget.hybrid_used`. Greedy and sampled subgroups (and multiple `offer.step` batches) share one 16-row hybrid budget without starving later subgroups or doubling past 16 rows.
   - `resolve_drafts` counts total active decode slots (`!slot.kind`) across `plan.slots` into `budget.active_streams` and passes that total into `dspine2_draft_batch` for `dspine2_stream_min_cum_prob` (instead of subgroup `bs`).

5. **Finding #5 (MEDIUM, real regression tests):**
   - Extended `kernels/runtime/tests/test_runtime.cpp` to directly invoke `dspine2_hybrid_suffix_extend`, `resolve_drafts` (with `any_grown = true`, including a multi-slot shift test), `use_cyclic_spec_verify` (`g in {13..18}` true, `0` and `19` false), and `cyclic_verify_exchange` across all 3 ranks with `r0 in {0, 1}` and rejection at row 12 (`stop == (g > 13u)`).
   - Fixed the existing Case C assertion from `!use_cyclic_spec_verify(er, 13u)` to `!use_cyclic_spec_verify(er, 19u)` and widened `peer_dec` in the test helper to `[6]`.
   - Added `test_cand_b_v3_fixes()` to standalone `work/cand-b-v3/test_cand_b_v3_host.cpp` while keeping all `cand-b-v2` checks intact.

Non-blocking Nits #1 (`pending_q_sparse` pre-reserve) and #2 (explicit `has_anchor` parameter) from `LN-REV-CANDB2` were intentionally deferred to keep this fix minimal and focused on Findings 1 through 5.

## Candidate A v2 and Candidate B v2 Invariants Preserved

Verified directly on the reconstructed `b8 + cand-a-v2 + cand-b-v3` tree:

1. `eng_hist_rollback` reads `plan.rows[run.row0 + r]` into stack arrays `rb_tok`/`rb_valid` (`forward.cpp:2803-2810`), never `e.arg_host_buf`.
2. `k_signal_seq` unconditionally stores `err` into `device_error_mirror` when `device_error && device_error_mirror` (`runtime_ops.hip:890-896`).
3. `wipe_seq_state` scrubs `s.suffix_stats` with `explicit_bzero` (`engine.cpp:141`).
4. `s->suffix_stats.observe` stays guarded by `!emitted_tokens.empty()` (`forward.cpp:2827`).
5. `test_cand_a_v2_regressions()` (`test_runtime.cpp:7764-8439`) is preserved and extended.
6. `LH-A06` balanced `index_chunk_step`, `kDecodeMetaOff = 8192` with all four `static_assert`s, and the 3,080,192-byte coherent `dspine2_host_stage` slab remain intact.

## Verification Commands and Results

All local compilation and tests ran pinned to CPU 9 (`nice -n 19 ionice -c 3 taskset -c 9`), with `ulimit -v 1048576` on every non-ASan run. No `ssh`, `scp`, `hipcc`, `cargo`, or `hw-runs/` commands were run.

1. **Zero-fuzz forward + reverse patch checks and byte-identical tree check (`-C3 --whitespace=error`):**
   - `cand_b_v3_delta_vs_cand_a_v2.patch` forward + reverse on `b8 + cand_a_v2`: `DELTA_FWD_REV_C3=OK`.
   - `cand_b_v3_overlay_vs_b8.patch` forward + reverse on `db0143ab`: `OVERLAY_FWD_REV_C3=OK`.
   - `diff -rq chk_d chk_o`: `TREE_EQ_DELTA_OVERLAY=OK`.
   - `diff -rq chk_d cand-b-v3`: `TREE_EQ_WORK=OK`.

2. **Host syntax check with temporary `<hip/hip_runtime.h>` shim (`-std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -DHM_TIER1_EAGER_FUSIONS=1 -fsyntax-only`):**
   - GCC 16.2.1: `dspine2.cpp`, `spec.cpp`, `engine.cpp`, `prefix.cpp`, `math.cpp`, `forward.cpp`, and `tests/test_runtime.cpp` all `OK` (0 warnings).
   - Clang 23.1.8: `dspine2.cpp`, `spec.cpp`, `engine.cpp`, `prefix.cpp`, `math.cpp`, `forward.cpp`, and `tests/test_runtime.cpp` all `OK` (0 warnings).

3. **Real-source host execution harness (compiled directly from patched `runtime_internal.hpp`, `dspine2.cpp`, `spec.cpp`, `engine.cpp`, `math.cpp`, and `tests/test_runtime.cpp`, including end-to-end `resolve_drafts -> run_drafts_budgeted -> dspine2_draft_batch(finish_hybrid) -> dspine2_hybrid_suffix_extend` for Cases A through H plus verbatim `test_cand_a_v2_regressions()` and Case C cyclic verify `g in {1, 2, 3, 13..18, 19}`):**
   - GCC 16.2.1 (`-O2 -Wall -Wextra -Werror`): `REAL_TEST_SUMMARY checks=2500 fails=0`.
   - Clang 23.1.8 (`-O2 -Wall -Wextra -Werror`): `REAL_TEST_SUMMARY checks=2500 fails=0`.
   - Clang 23.1.8 ASan/UBSan (`-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer`, `ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`): `REAL_TEST_SUMMARY checks=2500 fails=0`.
   - Note: executing this harness caught a test-fixture bug where default `SampleParams::temperature = 1.0f` left greedy offers looking sampled inside `5e`; fixed immediately in `test_runtime.cpp` and re-verified under both compilers' `-fsyntax-only` checks.

4. **Standalone host verification suite (`work/cand-b-v3/test_cand_b_v3_host.cpp`):**
   - GCC 16.2.1 (`-O2 -Wall -Wextra -Werror`): `SUMMARY checks=29760 fails=0`.
   - Clang 23.1.8 (`-O2 -Wall -Wextra -Werror`): `GCC_CLANG_BYTE_IDENTICAL=OK`.
   - Clang 23.1.8 ASan/UBSan (`-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer`): `ASAN_UBSAN_BYTE_IDENTICAL=OK`.
   - Key outputs: `TV_CHECK dspine2_prefix total_tv=2.60e-17`, `TV_CHECK suffix_boundary_onehot total_tv=8.15e-17`, `TV_CHECK suffix_rare_onehot total_tv=1.39e-16`, `DINKELBACH s=1 th=0.300000 k=4 M_total=5`, `s=2 th=0.397672 k=3 M_total=8`, `SLAB_BYTES=3080192`, `CHUNK_SAVINGS 524K_L20_64=23->2 524K_L20_72=23->2 524K_L20_128=24->3 524K_cr2_128=69->6`, `ARG_HOST_BYTES=65536 META_OFF=8192 ATTN_END=65536 MAX_END=122880`, `TEST_CAND_B_V3_FIXES PASS`.

5. **Mutation tests against temp copies of the real-source harness (GCC 16.2.1, CPU 9, `ulimit -v 1048576`):**
   - `MUT1_GLOBAL_ROOM_IGNORED=CAUGHT` (ignoring `budget->global_room` in `dspine2_hybrid_suffix_extend`).
   - `MUT2_STALE_OFFER_MAX_TOKENS=CAUGHT` (ignoring `budget->slot_max_drafts` in `dspine2_hybrid_suffix_extend`).
   - `MUT3_CYCLIC_CAP_12=CAUGHT` (reverting `use_cyclic_spec_verify` ceiling to `12u`).
   - `MUT3B_LOCAL_DEC_4=CAUGHT_BY_COMPILE_ERROR` (reverting `local_dec[6]` to `local_dec[4]`, caught by `static_assert`).
   - `MUT4_DUP_HYBRID_ROOM=CAUGHT` (giving each subgroup its own `kDspine2HybridMaxRows` budget).
   - `MUT5_SUBGROUP_ACTIVE_STREAMS=CAUGHT` (passing subgroup `bs` instead of total `active_streams` to Dinkelbach).
   - `MUT6_META_OFF_64=CAUGHT_BY_COMPILE_ERROR` (reverting `kDecodeMetaOff` to `64u`).
   - `MUT7_GREEDY_CHUNK=CAUGHT` (reverting `index_chunk_step` to greedy `cap`).
   - `MUT8_GLOBAL_ROOM_FULL_576=CAUGHT` (failing to subtract `base` from `kSpecBatchRows` in `resolve_drafts`).
   - `MUT9_RESOLVE_USES_OFFER_MAX=CAUGHT` (disabling `budget.has_slot_limits` in `resolve_drafts`).

## Slowdown, ML Integrity, and Privacy Scans

- `perf_redflag_scan.py --files work/cand-b-v3/cand_b_v3_delta_vs_cand_a_v2.patch`: 4 hits (1 HIGH, 3 CHECK), zero new hits vs Candidate B v2:
  - `patch:570` `HOST_SYNC` (`prefix.cpp:604` `hipStreamSynchronize`): False positive (pre-existing context line in revocation purge).
  - `patch:523` `ALLOC_IN_PATH` (`engine.cpp:558` `hipFree(e.kv_pages)`): False positive (pre-existing teardown context line).
  - `patch:242` `ALLOC_IN_PATH` (`dspine2.cpp` `hipHostMalloc`): Justified (one-time load-time slab allocation in `dspine2_init_caches`, never on hot path).
  - `patch:242` `SLOW_MEMORY_TYPE` (`dspine2.cpp` `hipHostMallocCoherent`): Justified (matches `arg_host_buf` coherent staging for explicit `hipMemcpyAsync` and CPU RDMA merges; benchmark against `hipHostMallocDefault` on target GPU before deploy).
- `ml_redflag_scan.py --files work/cand-b-v3/cand_b_v3_delta_vs_cand_a_v2.patch`: 3 hits (0 HIGH, 3 CHECK):
  - `patch:61, 63` `NAN_MASK` (`!std::isfinite(e.dspine2_merged_vals_pin[i])`): Justified (fail-closed validation returning `HM_ENGINE_E_HIP` on non-finite merged scores).
  - `patch:79` `NAN_MASK` (`!std::isfinite(base_min_cum_prob)`): Justified (explicit input guard treating invalid/NaN threshold as stopping disabled `0.0`).
- Privacy scan across `cand_b_v3_delta_vs_cand_a_v2.patch`, `test_cand_b_v3_host.cpp`, and added lines of `cand_b_v3_overlay_vs_b8.patch` for home paths, em-dashes, en-dashes, private/tailscale IPs, owner handles, cluster hostnames, and debug markers: `PRIVACY_SCAN_HITS=0`.

## Not Verified Here

- Real `hipcc --offload-arch=gfx1151` cross-compile, `audit_isa.py`, full CTest `runtime_tests`, and Rust offline checks (blocked by containment rules).
- End-to-end GPU execution of `dspine2_draft_batch`, `cyclic_verify_exchange` with `gather_full_logits_batch_owned` at `g = 13..16`, `k_signal_seq` mirror stores, and forced-rejection rollback.
- Four-dimensional paired A/B benchmark gate (cold/warm/queued TTFT, solo/concurrent/floor/p99 decode tok/s, cold prefill tok/s, exact greedy + `temp > 0` parity).

## Action Queue (In Exact Order)

1. **Re-run Stage 4 independent review** on `work/cand-b-v3/cand_b_v3_delta_vs_cand_a_v2.patch` and `work/cand-b-v3/REPORT.md` to confirm Findings 1 through 5 are closed. Can start immediately; nothing blocks it.
2. **Cross-build on the dev/build machine with `hipcc --offload-arch=gfx1151`**, run the full `runtime_tests` suite (including the expanded `test_cand_a_v2_regressions()` and `g = 13..18` cyclic verify tests), and run `audit_isa.py gfx1151` on the built `.so` libraries. Blocked on step 1 sign-off.
3. **Run paired A/B target-GPU parity and 4D performance benchmark** comparing `cand-a-v2` vs `cand-b-v3` (including mixed 576-row prefill + suffix + deferred DSpine2 batches, lowered `max_tokens` mid-flight, mixed greedy + sampled batches, and `count = 13..16` sampled cyclic verify). Blocked on step 2.
