# Stage 4 Independent Pre-Deploy Re-Review (Reviewer A, an independent reviewer): Candidate B v3 (`LH-DEC13`)

## What this change does

Candidate B v3 stacks on approved Candidate A v2 (`b8` commit `db0143abed1c91c5c69f984f0cd69f7df934949d` + `cand_a_v2_overlay_vs_b8.patch`) to combine DSpine2 draft-batch hybrid suffix extension, stream-scaled Dinkelbach stopping, pinned coherent DSpine2 host staging, balanced `index_queries` chunking, and disjoint `kDecodeMetaOff = 8192` metadata staging while closing all five blockers from the `LN-REV-CANDB2` Stage 4 review. The delta against Candidate A v2 touches only seven runtime C++ files (`dspine2.cpp`, `engine.cpp`, `forward.cpp`, `prefix.cpp`, `runtime_internal.hpp`, `spec.cpp`, and `tests/test_runtime.cpp`) with zero modifications to `control-plane/`, `kernels/hip/`, `kernels/runtime/src/runtime_ops.hip`, `kernels/transport/`, `CMakeLists.txt`, or `runtime.map`.

## Verdict

- **Isolated `--v16b-check` on `framework-3`:** **APPROVE**
- **Drained 3-node A/B benchmarking:** **APPROVE** (contingent on sign-off from Reviewer B and green `--v16b-check` on `framework-3` before pushing to all 3 nodes)

All five `LN-REV-CANDB2` blockers (1 Critical, 2 High, 2 Medium) are closed cleanly with mathematical invariants verified line-by-line, clean `gfx1151` ISA and binary hygiene audits, passing GCC/Clang/ASan+UBSan host checks, and passing offline Rust checks. No new blocking defects or regressions were found.

## Changes and why

| Area / file | What changed | Why |
|---|---|---|
| `kernels/runtime/src/runtime_internal.hpp` | Added host-only `Dspine2HybridBudget` and `Dspine2DraftBudget`, `kDspine2HybridMaxRows = 16`, `kDspine2HostStageBytes = 3,080,192`, `kDecodeMetaOff = 8192` with 4 `static_assert`s, `index_chunk_step`, and raised `use_cyclic_spec_verify` / `cyclic_verify_exchange` from 12 to 18 rows (`RowDecision local_dec[6]`, 48 B <= 96 B). | Tracks shared global and hybrid row headroom across subgroups, eliminates metadata aliasing, balances index chunks, and keeps sampled rows 13..16 on cyclic RDMA verify. |
| `kernels/runtime/src/spec.cpp` | Added `ngram_draft_extended`, `slot_max_allowed` (computed before `offer.sp` overwrite), shared `Dspine2DraftBudget` in `resolve_drafts` and `run_drafts_budgeted`, active-decode counting for Dinkelbach, and `any_grown` row/draft rebuild with `WipeGuard`. | Prevents 576-row batch overflow, prevents stale `offer.sp.max_tokens` overshoot, prevents duplicated 16-row hybrid budgets across subgroups/offer steps, and safely rebuilds grown `StepPlan` rows. |
| `kernels/runtime/src/dspine2.cpp` | Added `dspine2_stream_min_cum_prob`, `dspine2_hybrid_suffix_extend` enforcing `caller_room` + `shared_room` + RDMA `HybridAgree` + `WipeGuard`, `finish_hybrid` accounting in `dspine2_draft_batch`, single 3,080,192 B pinned coherent host staging slab, and `ordered = false` Pass-1 Top-K merge. | Bounds hybrid extensions within both 16-row hybrid and 576-row global limits, keeps sampled hybrid drafts lossless via one-hot `pending_q_sparse`, and removes pageable H2D/D2H copies in DSpine2. |
| `kernels/runtime/src/forward.cpp` | Wired `index_chunk_step` into `index_queries` (with `!count` guard) and switched `forward_execute` metadata staging to shared `kDecodeMetaOff = 8192`. | Eliminates tiny trailing index-selection chunks and prevents metadata/readback overlap while keeping `eng_hist_rollback` reading `plan.rows`. |
| `kernels/runtime/src/engine.cpp`, `kernels/runtime/src/prefix.cpp` | Scrub `dspine2_host_stage` with `explicit_bzero` in `scrub_host_staging`, `workspace_free` (with nulling of all 7 pointers), and `purge_prefixes` (fenced under `dma_safe`). | Preserves strict tenant isolation and revocation scrubbing across the new pinned staging slab. |
| `kernels/runtime/tests/test_runtime.cpp` | Expanded `test_dspine2_early_stop_and_resolve_compact` (Case C for `g = 13..18`, `r0 in {0, 1}`, rejection at row 12, and `!use_cyclic_spec_verify(er, 19u)`) and `test_cand_a_v2_regressions` (items 2-5 including `5a-5e` direct tests for Findings 1-4, `kDecodeMetaOff`, and `index_chunk_step`). | Directly regresses all four bug classes plus preserved Candidate A v2 invariants. |

## 1. Provenance, Composition, and Start/End Integrity

Base commit in `/workspace/HaloMesh-dspine2`: `db0143abed1c91c5c69f984f0cd69f7df934949d` (clean working tree before and after review).

All seven pinned artifacts matched their expected SHA-256 digests and permissions at both review start and review end:

| Artifact | Perms | Size (B) | Start SHA-256 == End SHA-256 | Match |
|---|---:|---:|---|---|
| `cand_a_v2_overlay_vs_b8.patch` | `644` | 568,820 | `3fd287f12ba95630f7809ae304c1d7761888a71e80c0b2bbe0285eef551508ac` | EXACT |
| `cand_b_v3_delta_vs_cand_a_v2.patch` | `644` | 91,687 | `e53cecba3eeee40e9c62e77f2b7b87986e87036ec6d9e6161acb5c1a06bd56d4` | EXACT |
| `cand_b_v3_overlay_vs_b8.patch` | `644` | 647,200 | `f123df9fb7d0553d46c9a8251b65ab6769c0fc70ed70e3c6e1a45e2077bec9ef` | EXACT |
| `runtime/libhalomesh_runtime.so` | `555` | 14,249,608 | `72270a2ddaef49f1bd7589fa472be8d11495520b7e75b47d9fef08825a9b9da0` | EXACT |
| `kernel/libhalomesh_kernels.a` | `555` | 11,550,668 | `f0458428914c2680ebb6c11c5ed7812b0073f2311f7aec433539031596d5ecf3` | EXACT |
| `kernel/libhalomesh_kernels.so` | `555` | 11,259,800 | `88ee9c78b057a311fe0b71d659110b57bd303b50b12c7813978625858f03ad5f` | EXACT |
| `kernel/halomesh_kernel_bench` | `555` | 11,921,112 | `e7f69a31a40615c78b5cb0d2dc3f1d531cc9a7e8225e09cf8ac979312659f5d0` | EXACT |

Composition and patch checks (fresh `/tmp` extracts pinned to CPU 0, deleted before exit):

- `git apply --check -C3 --whitespace=error` forward and reverse (`-R`) passed with zero fuzz on:
  - `cand_a_v2_overlay_vs_b8.patch` on `b8`
  - `cand_b_v3_delta_vs_cand_a_v2.patch` on `b8 + cand_a_v2`
  - `cand_b_v3_overlay_vs_b8.patch` on `b8`
- `diff -ru` confirmed `b8 + cand_a_v2 + cand_b_v3_delta` is byte-for-byte identical to `b8 + cand_b_v3_overlay`.
- `$CROSS/overlay.patch` matches `cand_b_v3_overlay_vs_b8.patch` SHA-256 (`f123df9f...`).
- `sources.sha256` passed `433/433` against `$CROSS/src` AND `433/433` against the reconstructed overlay; all seven directories in `$CROSS/src` (`armor`, `audio`, `control-plane`, `kernels`, `ocr`, `ops`, `verification`) are byte-for-byte identical to the reconstructed overlay.
- Cross-build logs (`kernel-build.log`, `transport-build.log`, `runtime-build.log`): release flags `-O3 -DNDEBUG -std=c++20 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror --offload-arch=gfx1151 -ffile-prefix-map=...`, empty `inherited-flags.txt`, 0 warnings/errors, CTest 14/14 kernel, 3/3 transport, 10/10 runtime (`runtime_tests` invokes `test_dspine2_early_stop_and_resolve_compact()` and `test_cand_a_v2_regressions()` at lines 8438-8439).

## 2. ISA Audit and Binary Hygiene (`gfx1151`)

Re-ran `PATH="/usr/lib64/rocm/llvm/bin:/opt/rocm/bin:$PATH" python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py -v gfx1151` pinned to CPU 0:

| Binary | Target / Wave | Spills | Scratch | FP64 | Kernel Summary |
|---|---|---:|---:|---:|---|
| `runtime/libhalomesh_runtime.so` | `gfx1151 wave32` | 0 | 0 | 0 | `kernels=1064, images=7, wmma=2104, bpermute=5028, bfi=2375` |
| `kernel/libhalomesh_kernels.so` | `gfx1151 wave32` | 0 | 0 | 0 | `kernels=828, images=6, wmma=2020, bpermute=4530, bfi=1997` |
| `kernel/halomesh_kernel_bench` | `gfx1151 wave32` | 0 | 0 | 0 | `kernels=839, images=7, wmma=2052, bpermute=4564, bfi=1997` |

Binary, linker, and privacy hygiene checks:

- `ldd` and `readelf -d`: zero `RPATH`/`RUNPATH`, clean system shared library dependencies (`libamdhip64.so.7`, `libibverbs.so.1`, `libcrypto.so.4`, standard runtime libs), exact SONAMEs (`libhalomesh_runtime.so`, `libhalomesh_kernels.so`).
- `nm -D --defined-only runtime/libhalomesh_runtime.so`: exports strictly the 21 `hm_engine_*` C ABI symbols listed in `runtime.map`, with zero leaked internal C++ symbols.
- `strings -a` scan across all four built artifacts (`libhalomesh_runtime.so`, `libhalomesh_kernels.so`, `halomesh_kernel_bench`, `libhalomesh_kernels.a`) for `/home/`, owner handle, cluster hostnames, and private/Tailscale IP ranges: **0 matches** across all four binaries.

## 3. Line-by-Line Audit of All Five `LN-REV-CANDB2` Fixes

### Fix #1 (CRITICAL): 576-Row `kSpecBatchRows` Overflow -> CLOSED

- **Initialization (`spec.cpp:1229-1258, 1287-1290`):** `resolve_drafts` loops over every slot in `plan.slots` (prefill `kind == 1`, suffix decode `draft_source != 0`, anchor-only decode, cancel `kind == 3`, and deferred DSpine2 slots), checking `slot.token_count <= plan.rows.size() - base` before `base += slot.token_count`, then verifying `base == plan.rows.size()` and `base <= kSpecBatchRows` (576). Thus `budget.global_room = kSpecBatchRows - base` cannot underflow and establishes the loop invariant $T_0 + \text{global\_room}_0 = 576$.
- **Subgroup accounting (`dspine2.cpp:1617-1647`):** In `finish_hybrid`, `seq.pending_draft_count <= batch.slots[b].count <= kDspine2Block` (8) holds for each `b < bs <= 16`, so `cur_rows <= old_group_rows <= 144`, `freed = old_group_rows - cur_rows >= 0` (zero underflow), and `hb.global_room = budget->global_room + freed` equals the exact remaining global room after DSpine2 early stopping.
- **Extension cap (`dspine2.cpp:481-537`):** `dspine2_hybrid_suffix_extend` sets `shared_room = std::min({local_room, budget->hybrid_room, budget->global_room})`, caps each slot with `max_ext <= shared_room`, rejects `k_ext > max_ext` with `HM_ENGINE_E_PROTOCOL`, and subtracts `shared_room -= k_ext` (zero underflow). Hence $\sum_b k_{\text{ext}, b} \le \text{hb.global\_room} = \text{budget->global\_room} + \text{old\_group\_rows} - \text{cur\_rows}$.
- **Post-extension update (`dspine2.cpp:1640-1645`):** `new_group_rows = cur_rows + \sum_b k_{\text{ext}, b}` is re-checked against `budget->global_room + old_group_rows` and `budget->global_room` is updated to `(budget->global_room + old_group_rows) - new_group_rows`, preserving $T_{\text{post}} + \text{global\_room}_{\text{post}} = 576$ and $\text{global\_room}_{\text{post}} \ge 0$ across every subgroup and offer step.
- **Rebuild guard (`spec.cpp:1350-1358`):** `resolve_drafts` independently sums `slot_new_count[i]` with overflow-safe `slot_new_count[i] > kSpecBatchRows - new_total` and checks `new_total <= kSpecMaxRows` when `plan.slots.size() == 1`.

### Fix #2 (HIGH): Stale `offer.sp.max_tokens` Overshoot -> CLOSED

- **Pre-overwrite capture (`spec.cpp:1269-1297`):** `resolve_drafts` defines `slot_max_allowed(slot, s, granted)` using live `slot.sp.max_tokens`, `ctx_rem = HM_CONTEXT_MAX - slot.pos`, `out_rem = slot.sp.max_tokens - s.emitted`, and `std::max(granted + 1u, kDspine2HybridMaxRows)`. Before overwriting `w.seq->sp = w.seq->offer.sp` at line 1304, it records `budget.slot_max_drafts[pending[k].seq->slot] = slot_max_allowed(...)` (with `unsigned(s->slot) < kMaxSeqSlots` validated at line 1244) and sets `budget.has_slot_limits = true`.
- **Enforcement (`dspine2.cpp:522-527, 1626-1632`):** `finish_hybrid` copies each slot's limit into `hb.slot_max_drafts[b]` (guarding `slot_idx < kMaxSeqSlots`), and `dspine2_hybrid_suffix_extend` computes `caller_room = budget->slot_max_drafts[b] > k_ds ? budget->slot_max_drafts[b] - k_ds : 0u` (underflow-safe) and includes `caller_room` in `std::min` for `max_ext`.
- **Verification parity (`spec.cpp:1314-1324`):** After `run_drafts_budgeted`, `resolve_drafts` restores `w.seq->sp = meta(w).sp` and checks `s.pending_draft_count <= max_allowed` using the exact same `slot_max_allowed` helper. Lowering `sp.max_tokens` via `hm_engine_set_seq_sampling` after an offer can no longer overshoot `max_allowed` or trigger `HM_ENGINE_E_PROTOCOL` / `fabric_fatal`.

### Fix #3 (HIGH): Sampled Rows `13..16` Dropping Out of Cyclic Verify -> CLOSED

- **Threshold & sizing (`runtime_internal.hpp:2557, 2574-2582`):** `use_cyclic_spec_verify` ceiling raised from `12u` to `18u`. `cyclic_verify_exchange` widens `RowDecision local_dec[6]{}` (48 B) with compile-time `static_assert`s verifying `sizeof(RowDecision) == 8`, `sizeof(local_dec) <= HM_RDMA_INLINE_MAX_BYTES` (96 B), `HM_RDMA_WORLD_SIZE * 6 >= 18u`, `kDspine2HybridMaxRows (16) <= 18u`, and `18u <= kMaxBatchLogitsRows` (20), plus runtime guard `if (!g || g > 18u) return HM_ENGINE_E_PROTOCOL;`.
- **Ownership & bounds proof (`runtime_internal.hpp:2580-2610`, `forward.cpp:2725-2732`, `collectives.cpp:648-675`, `dspine2.cpp:1793-1796`):**
  - For any `r0` and `1 <= g <= 18`, `first_j = (me + 3u - (r0 % 3u)) % 3u` ensures `(r0 + j) % 3 == me` for every `j = first_j, first_j + 3, ... < g`, matching both `gather_full_logits_batch_owned(..., first_j, 3, ...)` and `dspine2_draft_batch`'s `step_owner = j % 3` (slot 0 owned by rank 0, hybrid one-hot rows bit-identical across all 3 ranks via `HybridAgree`).
  - `max_owned = (g + 2u) / 3u` satisfies `1 <= max_owned <= 6` and `j / 3u <= (g - 1u) / 3u == max_owned - 1u < 6`, with distinct `j` values for a rank mapping injectively to `0 .. max_owned - 1`. Inline payload `ex.length = max_owned * 8 <= 48 <= 96`, guaranteeing zero out-of-bounds reads or writes on `local_dec`, `ex.local`, or `ex.peer[link]`.

### Fix #4 (MEDIUM): Shared 16-Row Hybrid Budget and Total `active_streams` -> CLOSED

- **Single shared budget (`spec.cpp:1287-1313, 1425-1478`, `dspine2.cpp:1633-1646`):** `resolve_drafts` initializes `budget.hybrid_reserved` to the sum of `slot.token_count` over all deferred slots across all `offer.step`s and calls `run_drafts_budgeted` when `&run == &run_drafts`. Each subgroup in `run_drafts_budgeted` (`greedy` then `!greedy`, chunked by `kDspine2Slots`) verifies `budget.hybrid_reserved >= group_rows`, subtracts `group_rows`, and passes `&budget` into `dspine2_draft_batch`. `finish_hybrid` computes `committed = budget->hybrid_used + cur_rows + budget->hybrid_reserved` and `hb.hybrid_room = committed < kDspine2HybridMaxRows ? kDspine2HybridMaxRows - committed : 0u`, then increments `budget->hybrid_used += new_group_rows`. Because `pack_drafts` never skips deferred slots (`token_count >= 2`, `!suffix_hit`) and `greedy in {true, false}` partitions `batch`, `hybrid_reserved` drains to exactly 0 with total rows across all deferred subgroups and offer steps bounded by 16 whenever hybrid extension occurs.
- **Total active decode streams (`spec.cpp:1212, 1233, 1290, 1428`, `dspine2.cpp:1533-1536`):** `resolve_drafts` counts every decode slot (`!slot.kind`) across `plan.slots` into `budget.active_streams` (and `propose_batch` passes `active ? active : batch.size`), which `run_drafts_budgeted` passes to `dspine2_draft_batch` so `dspine2_stream_min_cum_prob` always sees total active decode streams rather than subgroup `bs`.

### Fix #5 (MEDIUM): Regression Tests and Preserved Invariants -> CLOSED

- `test_runtime.cpp` directly exercises `dspine2_hybrid_suffix_extend` (`5a-5d`), `resolve_drafts` with `any_grown = true` and multi-slot row/draft shifts (`5e`), `use_cyclic_spec_verify` (`g in {13..18}`, `0`, `19`), and `cyclic_verify_exchange` across all 3 ranks with `r0 in {0, 1}` and rejection at row 12 (`stop == (g > 13u)`).
- `test_cand_b_v3_host.cpp` adds `test_cand_b_v3_fixes()` covering Fixes 1-4 alongside all `cand-b-v2` and `cand-a-v2` checks.
- Preserved invariants checked directly in reconstructed source:
  - `kDecodeMetaOff = 8192` with all 4 `static_assert`s (`runtime_internal.hpp:115-121`, `forward.cpp:2444-2445`) and `eng_hist_rollback` reading `plan.rows` (`forward.cpp:2803-2810`).
  - Balanced `index_chunk_step` (`runtime_internal.hpp:282-286`, `forward.cpp:605-611`), proven `1 <= step <= cap` and `ceil(count / step) <= ceil(count / cap)`.
  - `k_signal_seq` unconditional mirror store (`runtime_ops.hip:890-896`).
  - `wipe_seq_state` scrubbing `suffix_stats` (`engine.cpp:141`) and `suffix_stats.observe` guarded by `!emitted_tokens.empty()` (`forward.cpp:2827`).
  - `verify_sharded_unfiltered_batch` skips `pending_q_sparse` (`forward.cpp:1936`).
  - Lossless sampled parity: one-hot `pending_q_sparse` rows give exact marginal distribution `p(t)` (`TV <= 1.39e-16`), and Pass-1 `dspine2_merge_topk(..., ordered = false)` retains exact winner set + `(val desc, id asc)` tie-breaking (`dspine2.cpp:730-750`).

## 4. Independent Local Verification (CPU 0)

1. **Standalone Host C++ Suite (`test_cand_b_v3_host.cpp`):**
   - GCC 16.2.1 (`-std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`): `SUMMARY checks=29760 fails=0`, `TEST_CAND_B_V3_FIXES PASS`.
   - Clang 23.1.8 (`-std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`): `GCC_CLANG_BYTE_IDENTICAL=OK`.
   - Clang 23.1.8 ASan+UBSan (`-std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer`, `ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`): `ASAN_UBSAN_BYTE_IDENTICAL=OK` (0 leaks, 0 UB).
2. **Offline Rust Checks (`/tmp` reconstructed overlay `control-plane/`):**
   - `cargo fmt --check`: OK.
   - `cargo clippy --offline --all-targets -- -D warnings`: OK (0 warnings).
   - `cargo test --offline --lib`: `93 passed; 0 failed; 0 ignored`.
3. **Slowdown, ML Integrity, and Privacy Scans:**
   - `perf_redflag_scan.py --files cand_b_v3_delta_vs_cand_a_v2.patch`: 4 hits (1 HIGH, 3 CHECK), all triaged:
     - `patch:570` `HOST_SYNC` (`prefix.cpp:604` `hipStreamSynchronize`): **False positive** (pre-existing context line in revocation purge).
     - `patch:523` `ALLOC_IN_PATH` (`engine.cpp:559` `hipFree(e.kv_pages)`): **False positive** (pre-existing teardown context line).
     - `patch:242` `ALLOC_IN_PATH` (`dspine2.cpp:926` `hipHostMalloc`): **Justified** (one-time load-time allocation in `dspine2_init_caches`, never on hot path).
     - `patch:242` `SLOW_MEMORY_TYPE` (`dspine2.cpp:926` `hipHostMallocCoherent`): **Justified** (host-side DMA/RDMA staging slab never polled by GPU spin loops, matching `arg_host_buf`; still worth checking against `hipHostMallocDefault` in future target-GPU tuning).
   - `ml_redflag_scan.py --files cand_b_v3_delta_vs_cand_a_v2.patch`: 3 hits (0 HIGH, 3 CHECK), all triaged:
     - `patch:61, 63` `NAN_MASK` (`!std::isfinite(e.dspine2_merged_vals_pin[i])`): **Justified** (fail-closed validation returning `HM_ENGINE_E_HIP`, never masks NaNs).
     - `patch:79` `NAN_MASK` (`!std::isfinite(base_min_cum_prob)`): **Justified** (defensive input guard disabling early-stop threshold on invalid/NaN input).
   - Privacy / PII / slop scan across `cand_b_v3_delta_vs_cand_a_v2.patch`, `test_cand_b_v3_host.cpp`, and added lines of `cand_b_v3_overlay_vs_b8.patch`: **0 hits**.

## Non-Blocking Notes (Informational Only)

1. Deferred `LN-REV-CANDB2` Nits #1 (`pending_q_sparse` pre-reserve in `SeqState`) and #2 (explicit `has_anchor` flag to `ngram_draft_extended`) remain intentionally deferred; neither affects correctness, losslessness, or memory safety.
2. In `test_runtime.cpp` `5e`, `resolve_drafts` is tested with custom mock `DraftRunner` lambdas (since `dspine2_draft_batch` launches HIP kernels), while the `run_drafts_budgeted -> finish_hybrid` plumbing is verified line-by-line in source and modeled in `test_cand_b_v3_host.cpp`. Target-GPU `--v16b-check` and 3-node A/B runs will exercise the full live HIP + RDMA path end-to-end.

## Security Coverage Summary

- **Depth:** Targeted pre-deploy review of all 7 modified runtime files, binary/linker artifacts, and Rust control-plane regression check.
- **Boundaries audited:** Plan wire parsing (`plan_parse_words`), deferred slot validation (`resolve_drafts`), RDMA inline exchanges (`HybridAgree` 32 B zero-padded, `cyclic_verify_exchange` 48 B <= 96 B), pinned coherent slab bounds and tenant revocation scrubbing (`dspine2_host_stage`, `explicit_bzero` on init/scrub/purge/free), stack `WipeGuard`s on `ext_toks` and rebuilt `new_rows`/`new_drafts`, C ABI symbol surface (`runtime.map` 21 symbols), and PII/path hygiene in both patches and compiled ELF/archive binaries.
- **Not verified locally (by containment):** Live `gfx1151` GPU kernel execution (`--v16b-check`), 3-node RoCE RDMA execution, and 4D paired A/B throughput/TTFT/parity measurements.

## Cleanup Verification

- Removed `/tmp/rev-candb3-a-A60IuD` (`0` `/tmp/rev-candb3-a-*` directories remaining).
- `/workspace/HaloMesh-dspine2` untouched (`HEAD = db0143abed1c91c5c69f984f0cd69f7df934949d`, clean `git status`).
- Review workspace contains only untracked `work/review-candb3-a/REPORT.md`.
