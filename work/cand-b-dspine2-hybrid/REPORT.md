# Candidate B Report: DSpine2 + Suffix/Edit Hybrid Fusion & Safe `cand_b1` Cuts

Patch artifact: `cand_b_delta_vs_cand_a.patch` (SHA-256 `26c13d7422e5b6188f3ed553d01bb7c8856d40977a26ea4baaf26a3682aef332`, 805 lines)
Host test artifact: `test_cand_b_host.cpp` (SHA-256 `6d6e0f5869783113f7ba9ad4bd0fb0731817f131cf954151f86f682a944d4bec`, 1,073 lines)
Stacked base: commit `db0143abed1c91c5c69f984f0cd69f7df934949d` + `cand_a_overlay_vs_b8.patch` (SHA-256 `31add351e4e1b4632b489013f55911d4ccdfb8298b0f8e02d892b08606c4687d`)

## Summary

Candidate B adds Priority #1 (`DSpine2 + Suffix/Edit Hybrid Fusion`) and the wire-compatible subset of Priority #2 (`cand_b1` draft-tail and stopping cuts) on top of Candidate A. It touches 5 runtime files (`+434 / -90` lines, `+344` net) with zero edits to `control-plane/`, `runtime_ops.hip`, `CMakeLists.txt`, `runtime.map`, or RDMA wire formats. Native model weights and precision are untouched.

## Diffstat

```text
 kernels/runtime/src/dspine2.cpp          | 270 ++++++++++++++++++++++++-------
 kernels/runtime/src/engine.cpp           |  20 ++-
 kernels/runtime/src/prefix.cpp           |   6 +-
 kernels/runtime/src/runtime_internal.hpp |  33 +++-
 kernels/runtime/src/spec.cpp             | 195 +++++++++++++++++++---
 5 files changed, 434 insertions(+), 90 deletions(-)
```

## Exact Changed Sites (`file:line` on post-patch tree)

- `kernels/runtime/src/runtime_internal.hpp:85-98`: Added `kDspine2HybridMaxRows = 16`, `kDspine2HybridMaxDrafts = 15`, and page-aligned pinned slab constants (`kDspine2MaxP1`, `kDspine2MaxTail`, `kDspine2MaxScores`, `kDspine2HostStageBytes = 3,080,192` bytes, with `static_assert(kDspine2HostStageBytes % 4096u == 0u)`).
- `kernels/runtime/src/runtime_internal.hpp:1395-1407`: Replaced pageable vectors (`dspine2_pkt_local`, `dspine2_merged_ids`, `dspine2_merged_vals`, `dspine2_step_ids`, `dspine2_step_scores`) with pinned coherent staging pointers (`dspine2_host_stage`, `dspine2_host_stage_bytes`, `dspine2_pkt_local_pin`, `dspine2_merged_ids_pin`, `dspine2_merged_vals_pin`, `dspine2_step_ids_pin`, `dspine2_compact_ids_pin`, `dspine2_step_scores_pin`). Kept CPU-only vectors (`dspine2_pkt_all`, `dspine2_rank_ids`, `dspine2_rank_vals`).
- `kernels/runtime/src/runtime_internal.hpp:2030-2046`: Declared `dspine2_stream_min_cum_prob`, `dspine2_hybrid_suffix_extend`, and `ngram_draft_extended`.
- `kernels/runtime/src/spec.cpp:1000-1071`: Added `ngram_draft_extended`, probing the sequence's own `TokenHistory` hash table read-only (zero heap copies or allocations) over the virtual extended tail `history || d[0..k_ds-1]`, plus mid-block agreeing matches (`j = k_ds - 1` down to `0`) where `h[p..p+overlap-1] == d[j+1..k_ds-1]`. Preserves `d[0..k_ds-1]` and its `pending_q_sparse[0..k_ds-1]` untouched, enforces `n >= 4` and `eff_n >= minimum` (`4` greedy, `6` sampled), `h.end - p >= 6` anti-loop guard, wrap-around safety (`first`), and `< kVocab` bounds checks.
- `kernels/runtime/src/spec.cpp:1256-1370`: Updated `resolve_drafts` to accept both shrinking and growing (`any_resized`, `any_grown`) for `DSpine2` up to `max(granted + 1, kDspine2HybridMaxRows)` (clamped by `kSpecMaxRows`, `HM_CONTEXT_MAX`, and `slot.sp.max_tokens`), preventing out-of-bounds per-slot writes before rebuild, keeping in-place compaction when shrinking, and rebuilding into a stack `std::array<RowPlan, kSpecBatchRows>` with RAII `explicit_bzero` when growing (zero heap allocations). Non-`DSpine2` paths remain strictly `pending_draft_count == quotas[i].granted`.
- `kernels/runtime/src/dspine2.cpp:32-66`: Updated `dspine2_allgather_topk` to write directly to `e.dspine2_pkt_local_pin` and caller-supplied pinned output pointers with `n <= kDspine2MaxP1` bounds check.
- `kernels/runtime/src/dspine2.cpp:235-252`: Updated `dspine2_spine_hop` to use `dspine2_merged_ids_pin` and `dspine2_merged_vals_pin` (zero pageable H2D copies).
- `kernels/runtime/src/dspine2.cpp:440-466`: Added `dspine2_stream_min_cum_prob(base, active_streams)` derived from the repo's exact MoE constants (`kLayers=40`, `kExperts=384`, `kTopK=6`, `14505089344.0 / (40 * 18800640.0)` shared-equivalent experts from `SuffixStats::trim`) and calibrated intra-sequence persistence (`kAlphaIntra = 0.5303`, `U_seq(8) = 25.00`). Returns `0.0` when `base <= 0` or non-finite, leaves `active_streams <= 1` unchanged, and saturates monotonically over `1..16`.
- `kernels/runtime/src/dspine2.cpp:468-571`: Added `dspine2_hybrid_suffix_extend(e, batch, greedy)` with `M <= 16` shared batch row cap, `e.suffix_limit` / `HM_CONTEXT_MAX` / `max_tokens` clamping, one-hot `pending_q_sparse` (`count=1, id=ext[m], prob=1.0`) for sampled extensions, zero-padded 32-byte `HybridAgree` (`<= HM_RDMA_INLINE_MAX_BYTES = 96`) inline check (fail-fast `HM_ENGINE_E_PROTOCOL` on any rank mismatch in `ext_lens` or FNV-1a `digest`), RAII `explicit_bzero` on temporary token buffer, and commit only after agreement passes.
- `kernels/runtime/src/dspine2.cpp:915-947`: Replaced vector reserves for the 5 H2D/D2H buffers with one load-time `hipHostMalloc(..., hipHostMallocCoherent)` slab (`3,080,192` bytes, 4096-byte aligned sub-regions) inside `dspine2_init_caches` before the preflight barrier (failure returns `HM_ENGINE_E_HIP` across all 3 ranks without hanging).
- `kernels/runtime/src/dspine2.cpp:1242-1246, 1480-1768`: Added null guards for all pinned pointers; routed Pass-1 D2H, tail compact H2D (`dspine2_compact_ids_pin`), tail non-compact H2D (`dspine2_step_ids_pin`), and `F32HostReduction` fallback D2H (`dspine2_step_scores_pin`) through the pinned slab; switched Pass-1 `dspine2_allgather_topk` to `ordered = false`; switched `min_cum_prob` to `dspine2_stream_min_cum_prob(e.dspine2_min_cum_prob, bs)`; and called `dspine2_hybrid_suffix_extend` on both the early-stop exit (`:1605`) and the tail exit (`:1768`).
- `kernels/runtime/src/engine.cpp:302-303, 545-555`: Scrubbed `dspine2_host_stage` with `explicit_bzero` in `scrub_host_staging(e, dma_safe)` and scrubbed + `hipHostFree`d it (clearing all 6 sub-pointers) in `workspace_free` (called by `hm_engine_destroy`).
- `kernels/runtime/src/prefix.cpp:601, 619-620`: Updated `hm_engine_revoke_scope`'s unconditional fence condition and `dma_safe` scrub block to cover `dspine2_host_stage`.

## Lossless Proof (Greedy & Sampled `TV = 0`)

- **Greedy (`temp == 0`):** Every appended suffix token `s_m` is verified by exact target argmax comparison in the existing target verifier; any mismatch rolls back all rows past the accepted prefix plus the target's winning token.
- **Sampled (`temp > 0`):** Every `DSpine2` token `r in 0..k_ds-1` retains its original `pending_q_sparse[r]` unchanged. Every appended suffix token `r in k_ds..k_ds+k_ext-1` stores a one-hot `pending_q_sparse[r]` (`count = 1, id = s_m, prob = 1.0`). In `forward.cpp:2681-2710`, the verifier accepts `s_m` with probability `min(1, p_target(s_m) / 1.0) = p_target(s_m)` and on rejection sets `residual[s_m] = max(0, p_target(s_m) - 1.0) = 0.0`, resampling from `p_target` conditioned on `t != s_m`. Marginalizing gives `P(emit = s_m) = p_target(s_m)` and `P(emit = t != s_m) = (1 - p_target(s_m)) * p_target(t) / (1 - p_target(s_m)) = p_target(t)`, so total variation distance is identically `0`.
- **RNG and step-ID invariance:** `dspine2_hybrid_suffix_extend` consumes zero RNG draws and leaves `step`, `seq.emitted`, `seq.processed`, and `seq.sp.seed` untouched.
- **Rollback:** Verified at every split point `r` (`0`, inside `DSpine2` prefix, `k_ds` boundary, mid-suffix, full accept) across a `kWindow = 128` page boundary (`p0 = 125`, `M = 9`), restoring `window_ring`, `comp_state`, `pages`, `eng_hist[3]`, `processed`, and clearing `pending_draft_count` / `pending_q_sparse`.
- **Tenant isolation:** `ngram_draft_extended` reads strictly `seq.history` (never global tables, other sequences, or prefix stores); foreign-user history and post-`scrub()` negative controls both return `0`.
- **Multi-rank tie-break determinism (`ordered = false`):** `dspine2_merge_topk(..., false)` keeps the exact same winner set and score bits (including `-0.0f` vs `+0.0f`) as `ordered = true` across all 6 rank permutations, and produces byte-identical output across ranks given the identical rank-major `allgather_equal_bytes` packet order. Note: in `slot 0` sampled selection with `top_k`/`top_p` logit ties, `build_distribution` breaks equal-logit ties by input index, which stays identical across all 3 ranks (same `allgather` order plus Rank-0 inline agreement) and remains `TV = 0` via `pending_q_sparse`.

## Intentionally Skipped / Deferred Items

- **`dspine2_cand_dot` `Load::nt`:** Skipped until a `gfx1151` A/B micro-bench measures MALL eviction vs candidate reuse across tail steps `j = 1..7` (per `LH-DEC6` D.1 risk note).
- **Tail greedy local-argmax + 6-byte `inline_pick_batch` wire change:** Skipped to stay 100% wire-compatible with `eval11`/`cand-a` and avoid introducing an unbenchmarked GPU kernel epilogue without hardware verification.
- **Note on `HybridAgree` inline check:** When `e.suffix_limit > 0` and `e.fabric.connected`, `dspine2_hybrid_suffix_extend` performs 1 inline 32-byte RDMA exchange per draft batch to fail fast (`HM_ENGINE_E_PROTOCOL`) on any cross-rank history divergence. It runs 0 exchanges when `e.suffix_limit == 0`.
- **Four-dimensional cluster metrics (TTFT, decode tok/s, cold prefill tok/s, live parity):** Not measured here because no `hipcc` build, GPU, or cluster SSH was run in this task.

## Verification Evidence

1. **Patch cleanliness (forward & reverse, zero fuzz):**
   - `git apply --check --whitespace=error cand_b_delta_vs_cand_a.patch` on fresh `db0143ab + cand_a_overlay_vs_b8.patch`: PASS.
   - `git apply --check -R --whitespace=error cand_b_delta_vs_cand_a.patch`: PASS.
2. **Patched source compile check (host `<hip/hip_runtime.h>` shim, `-std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -DHM_TIER1_EAGER_FUSIONS=1`):**
   - `g++` (GCC 16.2.1): `dspine2.cpp`, `spec.cpp`, `engine.cpp`, `prefix.cpp`, `math.cpp` all `OK` (0 warnings).
   - `clang++` (Clang 23.1.8): `dspine2.cpp`, `spec.cpp`, `engine.cpp`, `prefix.cpp`, `math.cpp` all `OK` (0 warnings).
3. **Standalone host verification suite (`test_cand_b_host.cpp`, pinned to CPU 5, `ulimit -v 524288` for non-ASan runs):**
   - `g++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`: `SUMMARY checks=2265 fails=0`.
   - `clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`: byte-identical stdout to GCC (`GCC_CLANG_BYTE_IDENTICAL=OK`).
   - `clang++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off` with `ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`: byte-identical stdout (`ASAN_UBSAN_BYTE_IDENTICAL=OK`, no `ulimit -v` cap because ASan shadow mapping exceeds 512 MiB).
   - Key measured outputs:
     - `dspine2_prefix`: `total_tv=2.60e-17`, `chi2=8.4234` (crit `24.322`), `max_bin_err=0.00148` (`N=200,000`).
     - `suffix_boundary_onehot`: `cond_tv=8.15e-17`, `total_tv=8.15e-17`, `chi2=10.2784`, `max_bin_err=0.00114`.
     - `suffix_rare_onehot`: `cond_tv=1.39e-16`, `total_tv=1.39e-16`, `chi2=3.0754`, `max_bin_err=0.00085`.
     - `DINKELBACH`: `s=1 -> 0.300000 (k=4, M=5)`, `s=2 -> 0.397672 (k=3, M=8)`, `s=4 -> 0.463908 (k=2, M=12)`, `s=8 -> 0.480802 (k=2, M=24)`, monotonic across `s=1..16`.
     - `SLAB_BYTES=3080192` (exact 4096-byte aligned sub-regions).
   - Mutation checks (scratch copies): corrupting rejection ratio (`MUT1`), ignoring `minimum=6` (`MUT2`), and dropping monotonic saturation (`MUT3`) all failed with exit `1`. Dropping `& ~1ULL` on `thresh_cmp` (`MUT4`) stayed exit `0` because the test fixture uses disjoint vocab IDs per shard (bit 0 only breaks ties for identical IDs with opposite zero sign).
4. **Slowdown & PII scan:**
   - `perf_redflag_scan.py --files cand_b_delta_vs_cand_a.patch`: 4 hits (1 HIGH, 3 CHECK):
     - `patch:490` `HOST_SYNC` (`prefix.cpp:604`): **False positive** (pre-existing context line inside `hm_engine_revoke_scope`).
     - `patch:475` `ALLOC_IN_PATH` (`engine.cpp:558`): **False positive** (pre-existing context line for `hipFree(e.kv_pages)`).
     - `patch:233` `ALLOC_IN_PATH` (`dspine2.cpp:917`): **Justified** (one-time load-time `hipHostMalloc` inside `dspine2_init_caches`, never per-step).
     - `patch:233` `SLOW_MEMORY_TYPE` (`dspine2.cpp:917`): **Justified** (`hipHostMallocCoherent` matches existing `e.arg_host_buf` staging on unified memory; benchmark on `gfx1151` before deploy).
   - Regex scan for local paths, PII, private IPs, locks, debug prints, and `TODO`/`FIXME`/`HACK` in `cand_b_delta_vs_cand_a.patch`: 0 hits.

## Not Verified (Requires Lead Orchestrator / Cluster)

- Real `hipcc --offload-arch=gfx1151` cross-build, `test_runtime` execution, and `audit_isa.py`.
- Live 3-node `gfx1151` A/B benchmark gate across TTFT, solo/concurrent (`c1`/`c2`/`c4`) decode tok/s, cold prefill tok/s, and real model greedy/sampled parity (including verifying `HybridAgree` inline RTT cost and `hipHostMallocCoherent` vs `hipHostMallocDefault` DMA latency).
- Pre-deploy independent cross-model review (required before any cluster push).
