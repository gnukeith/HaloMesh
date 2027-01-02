# Stage 4 Pre-Deploy Review Report: Candidate B v2 (Reviewer A, an independent reviewer)

## Verdict: BLOCK

Candidate B v2 passes digest verification, patch composition, `sources.sha256` (433/433), `gfx1151` ISA audit (0 spills, 0 scratch, 0 FP64), offline Rust checks, privacy scans, and preserves all five Candidate A v2 fixes. However, the new Hybrid DSpine2 + Suffix/Edit Fusion path introduces **3 blocking defects** (1 Critical, 2 High) that can abort valid batches with `HM_ENGINE_E_PROTOCOL` (setting `e.fabric_fatal = true` and wedging the 3-rank cluster until restart) or break the sampled multi-rank sparse-Q ownership invariant on 13 to 16 row batches. Fix Findings 1 through 3, add real `resolve_drafts` + `dspine2_hybrid_suffix_extend` tests in `test_runtime.cpp`, rebuild, and re-submit for Stage 4 sign-off.

## What This Change Does

Candidate B v2 layers five runtime changes on top of approved Candidate A v2 (7 files in `kernels/runtime/`, +636 / -101 lines, zero Rust or kernel-HIP changes):

| Area / file | What changed | Why |
|---|---|---|
| `kernels/runtime/src/dspine2.cpp`, `spec.cpp`, `runtime_internal.hpp` | Adds `ngram_draft_extended`, `dspine2_hybrid_suffix_extend`, and `resolve_drafts` grow support up to `kDspine2HybridMaxRows = 16` | Extends DSpine2 draft blocks with verbatim suffix continuations from per-sequence `TokenHistory`, using one-hot `pending_q_sparse` entries in sampled mode |
| `kernels/runtime/src/dspine2.cpp` | Adds `dspine2_stream_min_cum_prob` (concave MoE Dinkelbach scaling) and switches Pass-1 `dspine2_allgather_topk` to `ordered = false` | Tightens multi-stream early stopping monotonically across 1..16 streams and avoids unnecessary Pass-1 global radix sort |
| `kernels/runtime/src/dspine2.cpp`, `engine.cpp`, `prefix.cpp`, `runtime_internal.hpp` | Replaces five pageable `std::vector` staging buffers with one 3.08 MB (`3,080,192 B`) page-aligned `hipHostMallocCoherent` slab (`dspine2_host_stage`) | Eliminates pageable H2D/D2H staging copies in DSpine2 while preserving teardown cleanup and revocation scrubbing |
| `kernels/runtime/src/forward.cpp`, `runtime_internal.hpp` | Adds `index_chunk_step(count, cap)` balanced chunking in `index_queries` (`LH-A06`) | Splits multi-chunk indexer calls evenly to avoid tiny tail chunks that drop out of streaming `select_local` |
| `kernels/runtime/src/forward.cpp`, `runtime_internal.hpp`, `tests/test_runtime.cpp` | Promotes `kDecodeMetaOff = 8192` to `runtime_internal.hpp` with 4 `static_assert`s and expands `test_cand_a_v2_regressions` | Guarantees `arg_host_buf` row metadata is disjoint from `DecodeState`, `8 * kSpecBatchRows` greedy readback, and `h_in`/`h_out` sharded verify staging |

## Blocking Findings

### 1. [CRITICAL] `dspine2_hybrid_suffix_extend` ignores the global `kSpecBatchRows` (576) batch budget, causing `resolve_drafts` to abort valid multi-slot and mixed batches with `HM_ENGINE_E_PROTOCOL` (`e.fabric_fatal = true`)
- **Locations:** `kernels/runtime/src/dspine2.cpp:475-481`, `kernels/runtime/src/dspine2.cpp:515-525`, `kernels/runtime/src/spec.cpp:1318-1324`, `kernels/runtime/src/engine.cpp:1521-1560`, `kernels/runtime/src/engine.cpp:1834-1841`
- **Verification level:** Level 4 (line-by-line trace + standalone C++ reproduction returning `HM_ENGINE_E_PROTOCOL`).
- **Plain-language impact:** During normal continuous batching (default configuration), a valid mixed prefill + decode batch or multi-user suffix + DSpine2 batch at or near 576 total rows will crash with a protocol error the first time hybrid suffix extension adds even a single token, permanently wedging all three ranks (`e.fabric_fatal = true`) until the cluster is restarted.
- **Concrete failure scenario:**
  1. Under default settings (`e.w.dspine2 != nullptr`, `e.suffix_limit = 128`, `e.adaptive = true`, `HM_MIXED_PREFILL_CHUNK_MAX = 512`, `kSpecBatchRows = 576`), submit a 3-slot batch: Slot 0 is a 512-token mixed prefill chunk (`kind = 1`, `kPrefillRing`), Slot 1 is a decode with a 60-token native `ngram_draft` hit (61 rows), and Slot 2 is a decode with a deferred DSpine2 offer of 2 drafts (3 rows). Total rows = `512 + 61 + 3 = 576 <= kSpecBatchRows`. `batch_draft_counts` (`engine.cpp:1557`) and `valid_spec_batch` (`engine.cpp:1402`) accept this batch. (The same failure occurs with zero prefill in a 3-user decode batch with `HALOMESH_SUFFIX_MAX_K=512`: `513 + 60 + 3 = 576`.)
  2. `forward_execute` (`forward.cpp:2327`) invokes `resolve_drafts(e, plan)`. Only Slot 2 is deferred, so `run_drafts` calls `dspine2_draft_batch` with `bs = 1`.
  3. `dspine2_hybrid_suffix_extend` (`dspine2.cpp:475-481`) computes `cur_rows = 3` and `shared_room = 16 - 3 = 13` solely over its local `Dspine2Batch`, unaware of the 573 non-deferred rows already in `plan`.
  4. `ngram_draft_extended` finds any match (`k_ext >= 1`), growing Slot 2 to `4..16` rows.
  5. Back in `resolve_drafts` (`spec.cpp:1319-1324`), `new_total = 512 + 61 + 4 = 577 > 576 == kSpecBatchRows`, returning `HM_ENGINE_E_PROTOCOL`.
  6. `run_step` (`engine.cpp:1840`) and `run_worker` (`engine.cpp:2240`) set `e.fabric_fatal = true` on any `forward_execute` error, marking the backend permanently broken.
- **Suggested minimal fix:** Compute the remaining global row budget in `resolve_drafts` (`global_room = kSpecBatchRows - total_plan_rows`, updated as slots shrink/grow across all `offer.step` and `greedy` subgroups) and pass it into `dspine2_hybrid_suffix_extend` (e.g., via `DraftBatch` / `Dspine2Batch` headroom field), capping `shared_room = std::min(shared_room, global_room)` before calling `ngram_draft_extended`.

### 2. [HIGH] `dspine2_hybrid_suffix_extend` reads stale `offer.sp.max_tokens` instead of current `slot.sp.max_tokens`, triggering `HM_ENGINE_E_PROTOCOL` (`e.fabric_fatal = true`) if `max_tokens` is tightened between offer and verify
- **Locations:** `kernels/runtime/src/spec.cpp:1264-1293`, `kernels/runtime/src/dspine2.cpp:505-516`, `kernels/runtime/src/engine.cpp:2508-2527`
- **Verification level:** Level 4 (line-by-line trace + standalone C++ reproduction returning `HM_ENGINE_E_PROTOCOL`).
- **Plain-language impact:** If the caller updates sampling parameters via `hm_engine_set_seq_sampling` to lower `max_tokens` after a deferred offer is created (a transition `resolve_drafts` explicitly supports at `spec.cpp:1264`), hybrid suffix extension overshoots the new limit and causes `resolve_drafts` to abort the cluster with `HM_ENGINE_E_PROTOCOL`.
- **Concrete failure scenario:**
  1. On step `t`, a sequence receives a deferred DSpine2 offer with `offer.sp.max_tokens = 0` (unlimited) and `emitted = 50`.
  2. Before step `t + 1`, `hm_engine_set_seq_sampling` lowers `sp.max_tokens = 55`. `step_plan_build` sets `slot.sp.max_tokens = 55`, `slot.token_count = 5` (4 drafts, `quotas[i].granted = 4`).
  3. `resolve_drafts` (`spec.cpp:1265`) temporarily sets `w.seq->sp = w.seq->offer.sp` (`max_tokens = 0`) for `run(e, batch, step)`.
  4. `dspine2_hybrid_suffix_extend` (`dspine2.cpp:509-513`) reads `seq.sp.max_tokens` (`0`), computes `max_ext = 11`, and extends `pending_draft_count` from `4` to `8`.
  5. `resolve_drafts` (`spec.cpp:1270`) restores `w.seq->sp = meta(w).sp` (`max_tokens = 55`), computes `out_rem = 5`, `slot_max_tokens = 5`, `max_allowed = 4`, and fails `s.pending_draft_count <= max_allowed` (`8 <= 4` is false) at `spec.cpp:1291`, returning `HM_ENGINE_E_PROTOCOL` and setting `e.fabric_fatal = true`.
- **Suggested minimal fix:** Pass each slot's target `max_ext` ceiling (or `target_max_tokens` from `meta(w).sp`) in `DraftBatch::Slot` / `Dspine2Batch::Slot`, pre-computed in `resolve_drafts` using `slot.sp.max_tokens`, `ctx_rem`, `e.suffix_limit`, `kDspine2HybridMaxRows`, and `global_room`. This cleanly solves Findings 1 and 2 together.

### 3. [HIGH] Sampled hybrid verification at `count = 13..16` silently drops out of `use_cyclic_spec_verify` (`g <= 12u`), breaking the sampled sparse-Q rank-ownership invariant and causing a 3x RDMA/CPU regression
- **Locations:** `kernels/runtime/src/runtime_internal.hpp:85`, `kernels/runtime/src/runtime_internal.hpp:2536-2543`, `kernels/runtime/src/forward.cpp:2666-2667`, `kernels/runtime/src/forward.cpp:2739-2771`, `kernels/runtime/src/dspine2.cpp:1750-1752`
- **Verification level:** Level 4 (line-by-line trace + verified `kMaxBatchLogitsRows == 20`, `use_cyclic_spec_verify(e, 13..16) == false`).
- **Plain-language impact:** Previously DSpine2 produced at most 9 rows (`1 + 8`), so sampled verification always stayed within `use_cyclic_spec_verify`'s `g <= 12` cap. Candidate B v2 raises sampled verification up to 16 rows. Whenever a sampled hybrid step reaches 13 to 16 rows, cyclic verification silently turns off: every rank verifies every row locally with no cross-rank agreement and gathers 3x as many full-vocab FP32 logit rows over RDMA.
- **Concrete failure scenario:**
  1. A sampled (`temperature > 0`) sequence drafts `k_ds = 5` via DSpine2 and `k_ext = 10` via `dspine2_hybrid_suffix_extend`, yielding `count = 16` rows.
  2. In `forward.cpp:2666`, `g = std::min({want - r0, avail, kMaxBatchLogitsRows})` evaluates to `min(16, 16, 20) = 16`.
  3. `use_cyclic_spec_verify(e, 16)` (`runtime_internal.hpp:2538`) checks `g <= 12u` and returns `false`.
  4. Execution falls into `forward.cpp:2750-2771`:
     - **Multi-rank invariant breach:** `dspine2.cpp:1750` pins draft `j` sampling to `step_owner = j % 3` specifically so the same rank verifies row `j` inside `cyclic_verify_exchange` and host `libm` ULP differences cannot diverge sparse-Q `top_p`/acceptance decisions across ranks. Falling into the un-coordinated `else` loop lets non-owner ranks verify rows `0..k_ds-1` locally without any `agree_token` or `cyclic_verify_exchange` barrier, risking silent cross-rank divergence or `!(qd > 0.0 && qd <= 1.0)` protocol aborts.
     - **3x RDMA and CPU regression:** `gather_full_logits_batch` transfers all 16 full-vocab FP32 rows (`8.27 MB` vs `2.76 MB` owned) and runs `build_distribution` on all 16 rows on all 3 ranks.
- **Suggested minimal fix:** Raise `use_cyclic_spec_verify` limit to `g <= 18u` and widen `RowDecision local_dec[6]{}` inside `cyclic_verify_exchange` (`6 * 8 = 48 B <= 96 B = HM_RDMA_INLINE_MAX_BYTES`, guarded with `static_assert(sizeof(local_dec) <= HM_RDMA_INLINE_MAX_BYTES)`). That keeps all 1..16 hybrid rows in a single cyclic exchange round.

## Should Fix (Medium)

### 4. [MEDIUM] Multi-group split in `run_drafts` duplicates `kDspine2HybridMaxRows = 16` across greedy/sampled subgroups and undercounts `active_streams` for Dinkelbach stopping
- **Locations:** `kernels/runtime/src/spec.cpp:1257-1270`, `kernels/runtime/src/spec.cpp:1388-1409`, `kernels/runtime/src/dspine2.cpp:475-481`, `kernels/runtime/src/dspine2.cpp:1524`
- **Failure scenario:** A batch with 1 greedy (`T = 0`) and 1 sampled (`T > 0`) stream splits into two `Dspine2Batch` calls of `bs = 1`. Each subgroup independently grants itself `kDspine2HybridMaxRows = 16` rows (producing up to 32 target verify rows, exiting the `M <= 16` fused dedup / `pair_qkv` path) and calls `dspine2_stream_min_cum_prob(base, 1)` instead of `active_streams = 2`.
- **Suggested fix:** Share the remaining hybrid row budget and pass total active decode stream count across all `Dspine2Batch` subgroups created within one `resolve_drafts` / `run_drafts` call.

### 5. [MEDIUM] Missing integration tests in `kernels/runtime/tests/test_runtime.cpp` for `dspine2_hybrid_suffix_extend` and `resolve_drafts` grow path
- **Location:** `kernels/runtime/tests/test_runtime.cpp:7882-7960`
- **Failure scenario:** Neither `dspine2_hybrid_suffix_extend` nor `resolve_drafts` with `any_grown = true` is exercised by `test_runtime.cpp` (and the standalone host test checks a hand-written mock resize loop), allowing Findings 1, 2, and 3 to pass `ctest`.
- **Suggested fix:** Add unit tests in `test_runtime.cpp` directly invoking `dspine2_hybrid_suffix_extend` and `resolve_drafts` for: (a) solo and multi-slot grow/shrink, (b) `512` prefill + suffix + deferred DSpine2 at `kSpecBatchRows = 576`, (c) lowered `slot.sp.max_tokens` after offer, and (d) `use_cyclic_spec_verify(e, 16) == true`.

## Nits (Low, Non-Blocking)

1. `kernels/runtime/src/dspine2.cpp:554`: `seq.pending_q_sparse.resize(k_ds + k_ext)` runs after `exchange_inline` without catching `std::bad_alloc` and value-initializes `k_ext * sizeof(SparseQRow)` (`12,296 B` each) even though one-hot entries only read `count`, `ids[0]`, and `probs[0]`. Pre-reserving `kDspine2HybridMaxDrafts` or using a lightweight one-hot fast path eliminates first-hit hot-path reallocation and ~132 KB of per-step zeroing.
2. `kernels/runtime/src/spec.cpp:1005`: `const bool has_anchor = (h.at(h.end - 1u) == anchor);` is safe on all current live engine paths (because `TokenSink::emit` always appends `anchor` to `seq.history` before `propose_batch`), but would drop a repeated token (such as `\n\n`) if a future caller passed a history that did not yet include `anchor`. Making `bool has_anchor` an explicit parameter removes that ambiguity.

## Audit Matrix by Focus Area

| Focus Area | Result | Evidence |
|---|---|---|
| 1. Hybrid DSpine2 + Suffix/Edit Fusion exactness & tenant isolation | **FAIL (Findings 1, 2, 3)** | Greedy parity, one-hot `pending_q_sparse` `TV = 0` rejection sampling (including `p(d) = 1.0` with `Rng::uniform01() < 1.0` strict), untouched draft/verify RNG counters, `WipeGuard` (`explicit_bzero`) on `ext_toks`/`new_rows`/`new_drafts`, and strict per-sequence `TokenHistory` isolation (scrubbed on `seq_reset`/`wipe_seq_state`, scope-checked on prefix restore) all verified sound. Blocked by Findings 1, 2, and 3 above. |
| 2. Dinkelbach stream scaling & 3.08 MB coherent draft slab | **PASS** | `dspine2_stream_min_cum_prob` handles `<= 0`, `NaN`, `inf`, `> 1`, `s = 1..16` monotonically (`0.30 -> 0.397672 -> 0.441738 -> 0.463908 -> 0.480802` saturated at `s >= 7`), agreed via Rank-0 RDMA barrier before random draws. `kDspine2HostStageBytes = 3,080,192 B` (`752 * 4096 B`), all 6 sub-regions non-overlapping and 4096 B aligned, zeroed on init, freed and nulled in `workspace_free`, scrubbed in `scrub_host_staging` and `purge_prefixes`, bounds-checked for `1..16` slots, and DMA-race-free across spine hops and tail steps. |
| 3. `LH-A06` balanced `index_queries` chunking | **PASS** | `index_chunk_step(count, cap)` verified algebraically and exhaustively over `[0..259] x [0..259]`. Overflow-free (`1u + (count - 1u) / cap`), handles `count == 0` (`index_queries` returns `HM_ENGINE_OK`), `cap == 0` (`HM_ENGINE_E_CAPACITY`), `count <= cap`, and exact partitions `64/63 -> [32,32]`, `72/63 -> [36,36]`, `128/63 -> [43,43,42]`, `128/127 -> [64,64]`. Never exceeds `cap`, never drops or duplicates rows. |
| 4. `kDecodeMetaOff = 8192` + `static_assert`s + Candidate A v2 intact | **PASS** | `arg_host_buf = 65,536 B`: `DecodeState` `[0, 128)`, greedy readback `[0, 4608)`, metadata `[8192, 16256)` for `<= kSpecBatchRows` (disjoint from `h_in/h_out` at `[32768, 65536)`), `[8192, 65536)` for `<= kAttnBatchRows` (exact fit, 4 B aligned). All 5 Candidate A v2 fixes confirmed 100% intact across all 13 `cand-a-v2` files. |
| 5. Composition, `sources.sha256`, ISA, Rust & privacy | **PASS** | All 6 SHA-256 digests and base pin `db0143abed1c91c5c69f984f0cd69f7df934949d` match. `b8 + cand_a_v2 + cand_b_v2_delta == b8 + cand_b_v2_overlay` byte-for-byte. `sources.sha256` matches 433/433 on both `cross/src` and reconstructed overlay. Independent `audit_isa.py gfx1151`: `libhalomesh_kernels.so` (828 kernels, 6 images, 0 spills/scratch/FP64) and `libhalomesh_runtime.so` (1064 kernels, 7 images, 0 spills/scratch/FP64). Release `-O3 -DNDEBUG`, 0 warnings, 0 `hipLaunchCooperativeKernel` in delta. Offline Rust: `fmt`, `clippy -D warnings`, `core` (4/4), `control-plane --lib` (93/93), `cache_and_budget` (12/12), `security_and_keys` (8/8), `speculation_and_scheduler` (17/17), `verified_decisions` (4/4), and 34/34 tokenizer-free `live_components` pass. Zero PII, home paths, secrets, private IPs, or personal hostnames in patches. |

## Verification & Scan Evidence

### Digest & Provenance Checks
- Base pin: `db0143abed1c91c5c69f984f0cd69f7df934949d` (clean working tree) -> MATCH
- `cand_a_v2_overlay_vs_b8.patch`: `3fd287f12ba95630f7809ae304c1d7761888a71e80c0b2bbe0285eef551508ac` -> MATCH
- `cand_b_v2_delta_vs_cand_a_v2.patch`: `215da6ffde33d94ae3089cd7b033f1c9c0b8e464fbc98ad02707b09c17218f9a` -> MATCH
- `cand_b_v2_overlay_vs_b8.patch`: `77af797a0a10d1e296024532beb7757848a056bee5fe087bc592a7f59bfc9295` -> MATCH (identical to `cand-b-v2-cross/overlay.patch`)
- `runtime/libhalomesh_runtime.so`: `a924e7ec2da7fc1e3dba1b73a5594b212b15ad8ee4eba599b77e8aed36451bd6` -> MATCH
- `kernel/libhalomesh_kernels.a`: `48b0f6c74944016ce906d4dc6119cdf94a0897aebc8f06604242d7a9cc115144` -> MATCH
- `kernel/libhalomesh_kernels.so`: `f4d02222c8d3995789fb46a0b0a6a2da8c26f66a7ca50ab8ae377b1a22d258ab` -> MATCH
- Cross-build test logs inspected: `kernel-tests.log` (14/14 passed), `runtime-tests.log` (10/10 passed), `transport-tests.log` (3/3 passed).
- Standalone host test (`test_cand_b_v2_host.cpp`) compiled with `g++ -O2 -std=c++20` on CPU 6: `28872` checks, `0` failures.

### Slowdown & ML Integrity Red-Flag Scan Dispositions
- `perf_redflag_scan.py` on `cand_b_v2_delta_vs_cand_a_v2.patch`: **0 HIGH, 10 CHECK**
  - `dspine2.cpp:42, 44, 249, 251, 1323, 1325, 1487, 1491` (`REMOVED_FAST_PATH`, 8 hits): **Justified** (replaced pageable `std::vector::data()` pointers in `hipMemcpyAsync` with pinned coherent slab pointers; keeps async DMA fast path).
  - `dspine2.cpp:917` (`ALLOC_IN_PATH`, 1 hit): **Justified** (one-time load-time allocation inside `dspine2_init_caches`, guarded by `if (!e.dspine2_host_stage)`, never on per-token hot path).
  - `dspine2.cpp:917` (`SLOW_MEMORY_TYPE`, 1 hit): **Justified** (host-side staging slab transferred via explicit `hipMemcpyAsync` and read/written by CPU during RDMA top-k merges, never polled by GPU kernels; matches `arg_host_buf`).
- `ml_redflag_scan.py` on `cand_b_v2_delta_vs_cand_a_v2.patch`: **0 HIGH, 3 CHECK**
  - `dspine2.cpp:246` (`NAN_MASK`, 1 hit): **Justified** (fail-closed validation rejecting non-finite merged top-16 scores with `HM_ENGINE_E_HIP`, unchanged from `cand-a-v2`).
  - `dspine2.cpp:441` (`NAN_MASK`, 1 hit): **Justified** (explicit input validation in `dspine2_stream_min_cum_prob` treating `<= 0` or `NaN` threshold as stopping-disabled `0.0`).
  - `tests/test_runtime.cpp` (`EVAL_CODE_TOUCHED`, 1 hit): **Justified** (only additive regression tests inside `test_cand_a_v2_regressions`; no existing assertions or tolerances weakened).

### Coverage & Limits
- **Audit depth:** Deep pre-deploy review of all 7 files in `cand_b_v2_delta_vs_cand_a_v2.patch` plus surrounding callers across `dspine2.cpp`, `spec.cpp`, `forward.cpp`, `engine.cpp`, `prefix.cpp`, `collectives.cpp`, `math.cpp`, `schedule.cpp`, `runtime_internal.hpp`, `runtime_ops.hip`, `rdma_fabric.cpp`, `reduce3.hpp`, `control-plane/src/ffi.rs`, and `control-plane/src/scheduler.rs`.
- **Skipped by containment rules (not executed):** Cluster SSH/GPU hardware runs, `hipcc` compilation, and Rust integration tests requiring `HALOMESH_TOKENIZER_PATH` pointing to published model tokenizer files (`http_gateway`, `revocation_purge_contract`, `template_and_parser`, `timeout_lease`, `wire_contract`, and 3 tokenizer-dependent tests in `live_components`; note `cand-b-v2` delta makes zero changes under `control-plane/`).

## Five-Pillar Sign-Off Summary

1. **Correctness & Stability:** **FAIL** (Findings 1, 2, 3)
2. **Security, Isolation & Privacy:** **PASS** (per-sequence `TokenHistory` isolation, `WipeGuard` + `purge_prefixes` + `workspace_free` scrubbing, zero PII/path leaks)
3. **Lossless Integrity:** **CONDITIONAL FAIL** (math for greedy and one-hot `pending_q_sparse` `TV = 0` is exact, but Finding 3 breaks sampled multi-rank ownership agreement on `count = 13..16`)
4. **Performance & Memory Safety:** **CONDITIONAL FAIL** (3.08 MB slab, `LH-A06` chunking, and `kDecodeMetaOff = 8192` are clean, but Findings 3 and 4 introduce 3x sampled-verify regression at `count = 13..16` and >16-row mixed-temperature batches)
5. **Minimalism & Rollback:** **PASS** (clean 7-file delta, zero dead knobs or debug prints, all 5 Candidate A v2 fixes intact)

## Final Decision

**BLOCK**
