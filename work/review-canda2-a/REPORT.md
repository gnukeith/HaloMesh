# Stage 4 Pre-Deploy Review Report (Reviewer A, an independent reviewer): Candidate A v2

## Verdict

**APPROVE**

All prior Candidate A v1 blockers are closed with zero regressions across correctness, concurrency, memory safety, tenant isolation, and lossless greedy/sampled parity. All artifact SHA-256 digests, forward/reverse patch checks, source manifests, independent Rust checks, independent `gfx1151` ISA audits, static slowdown scans, and privacy/PII scans passed cleanly. Zero blocking defects were found; five non-blocking defense-in-depth notes are recorded below alongside mandatory Stage 5 live parity checks on target hardware.

## What This Change Does

Candidate A v2 builds on the approved `eval11` baseline (pinned on base commit `db0143abed1c91c5c69f984f0cd69f7df934949d`) across 13 files (+560 / -120 lines vs `eval11`) to improve decode and speculative verification speed losslessly while closing every blocker raised in the v1 review. Specifically, it:
- Expands non-CP HIP decode graph shapes from 5 (`{1, 6, 8, 12, 16}`) to all 16 rows (`1..16`) and extends graph capture past 512 tokens via `long_attn_graphs` (all 40 FFN stages plus the 32 non-indexer attention stages, keeping all 8 indexer/KV-source layers eager).
- Stages row metadata (`pos`, `tok`, `erow`, `kind`, `valid`) in a disjoint pinned tail of `arg_host_buf` for `rows <= 4096` to avoid pageable stack H2D transfers, while reading `plan.rows` directly during Engram history rollback so head readback can never corrupt or overrun rollback inputs.
- Mirrors `device_error` into a dedicated cache line (`gpu_sync_flag + 64`) inside `k_signal_seq` on `check_device_error` calls, avoiding `hipStreamSynchronize` + blocking `hipMemcpy` on the `gpu_spin_sync` zero-copy hot path.
- Adds fused top-3 routing + dedup schedule kernels (`hm_topk3_dedup_schedule`, `hm_topk3_dedup_schedule_u2`) for the DSpine2 drafter and compacted rank-owned candidate scoring (`dspine2_cand_score_shard_compact`) into mapped RDMA `slot.tx`.
- Widens `select_local<512, 0, false, true>` dispatch thresholds in `kernels/hip/index.hip` for mid/high row counts at 64K-128K+ context while staying strictly non-cooperative.
- Adds greedy-only adaptive suffix width trimming (`SuffixStats` in C++ runtime) and greedy-only concurrent suffix widening (`concurrent_suffix_limit` in Rust control plane) for 2-3 concurrent greedy decoders without altering sampled (`temperature > 0`) step boundaries or RNG counters.

## Changes and Why

| File | What changed | Why |
|---|---|---|
| `control-plane/src/ffi.rs` | Added `concurrent_suffix_limit(match_len, wide)` (31 vs 8 for match length 6..=9) enabled only in `run_decode_batch` when `n_decodes` is 2..=3 and all decoders have `temperature == 0.0`; added unit test `concurrent_suffix_widths` | Improves concurrent greedy suffix speculation while preserving exact step boundaries and RNG streams whenever any sampled peer is active |
| `control-plane/src/scheduler.rs` | Updated two comments on `MAX_VERIFY_TOKENS_PER_SLOT` | Clarifies DRR reservation applies to learned proposals while native suffix verification uses its own budget |
| `kernels/hip/index.hip` | Widened `select_local<512, 0, false, true>` dispatch thresholds in `select_scores` for `p.n <= 65536+512` (`5*m >= HM_TARGET_WGPS`), `p.n <= 131072+512` (`10*m >= 3*HM_TARGET_WGPS`), and `2*m >= HM_TARGET_WGPS` | Avoids multi-pass tiled selection overhead when workgroups already saturate enough WGPs, remaining non-cooperative |
| `kernels/hip/router.hpp` | Parameterized `route_row<Bucket, TopK = 6>` with `static_assert(TopK >= 1 && TopK <= 8)` | Enables exact top-3 routing fusion without duplicating router math |
| `kernels/hip/linear.hip`, `kernels/include/halomesh_kernels.h` | Parameterized `route_schedule`, `route_schedule_and_quant`, and `launch_dedup` by `TopK`; added and exported `hm_topk3_dedup_schedule` and `hm_topk3_dedup_schedule_u2` | Eliminates separate route launch for DSpine2 top-3 MoE (`rows <= 16`) |
| `kernels/runtime/src/dspine2.cpp`, `kernels/runtime/src/runtime_ops.hip` | Wired `hm_topk3_dedup_schedule(_u2)` in `dspine2_moe_top3`; added rank-owned entry compaction (`(gid - head_off) \| (c << 16) \| (b << 26)`) and `k_dspine2_cand_score_shard_compact` | Eliminates masked non-owned candidate waves and cuts candidate H2D size on DSpine2 tail scoring |
| `kernels/runtime/src/collectives.cpp`, `kernels/runtime/src/engine.cpp`, `kernels/runtime/src/runtime_ops.hip` | Added `device_error_mirror` at `gpu_sync_flag + 64`; `k_signal_seq` unconditionally mirrors `device_error` when passed non-null pointers from `check_device_error`; `clear_device_error` and `workspace_free` clear/null it | Removes blocking stream sync + D2H copy from `check_device_error` on zero-copy spin-sync runs without stale-error risk |
| `kernels/runtime/src/forward.cpp`, `kernels/runtime/src/engine.cpp`, `kernels/runtime/src/runtime_internal.hpp`, `kernels/runtime/src/runtime_ops.hip` | Expanded `kDecodeRows` to `1..16`; added `long_attn_graphs`, `ffn_warmed`, `long_attn_warmed`, `decode_row_shape`, `decode_sparse_width`, sparse `k_attn_kv_build<true>` / `k_decode_update`, and odd-row `k_compress_step` / `k_decode_groups`; staged row metadata in pinned `arg_host_buf + kDecodeMetaOff`; fixed `eng_hist_rollback` to read `plan.rows`; added `SuffixStats` + `wipe_seq_state` scrub + `!emitted_tokens.empty()` guard | Extends HIP graph coverage across all decode widths and long contexts, cuts pageable H2D overhead, and closes all v1 safety/scrubbing blockers |
| `kernels/runtime/tests/test_runtime.cpp` | Updated `test_device_graphs`, `test_decode_graphs`, and `test_dspine2_runtime_and_lossless` for `M=1..16` odd/even parity; added `test_cand_a_v2_regressions` | Covers expanded decode shapes, rollback logic, and `SuffixStats` observe/trim/scrub behavior |

## Artifact Integrity & Provenance Verification

All expected digests and manifests were verified independently on CPU 6:

| Artifact | Verification Result | SHA-256 |
|---|---|---|
| Base git pin (`b8`) | Verified clean HEAD | `db0143abed1c91c5c69f984f0cd69f7df934949d` |
| `eval11` baseline overlay patch | Exact match | `adeb85dc718f163a94e3b5cdc0b06fd4404f3d141e5a69661a8fc6912a7beef8` |
| `cand_a_v2_delta_vs_eval11.patch` | Exact match | `9e851b3f960fc7a527a882d7072877f41e7f42559a318a3f3d6cdd9e3b4eaee3` |
| `cand_a_v2_overlay_vs_b8.patch` | Exact match (also byte-identical to `cand-a-v2-cross/overlay.patch`) | `3fd287f12ba95630f7809ae304c1d7761888a71e80c0b2bbe0285eef551508ac` |
| `runtime/libhalomesh_runtime.so` | Exact match | `244722a0f4cde6dd2f8e9beedca4c0783c5dd8b43a87fb5da1721bddaa3c1d52` |
| `kernel/libhalomesh_kernels.a` | Exact match | `eeb6c92c766973d97809d3fe0589db584abf32a7bf7ea0232cb423905f6455f4` |
| `kernel/libhalomesh_kernels.so` | Exact match | `c603704e12ca0a1e465e965671c5d13b97ae1c274cc01b1f29942ebf3642a63a` |
| `kernel/halomesh_kernel_bench` | Exact match | `a0c460ba4e50f4f3bddc30e4e3fc3140a8ae6b6fe32f0308d5bc60812a5cfe1b` |

Additional tree and manifest checks:
- **Zero-fuzz patch apply (`-C3`):** `cand_a_v2_overlay_vs_b8.patch` passed forward and reverse (`-R -C3`) apply cleanly on `b8`. `eval11` + `cand_a_v2_delta_vs_eval11.patch` also passed forward and reverse (`-R -C3`) cleanly on `b8`.
- **Overlay vs chained identity:** `diff -ruN` between `b8 + eval11 + cand_a_v2_delta` and `b8 + cand_a_v2_overlay` returned 0 bytes difference.
- **Cross-build source provenance:** All 433 file hashes in `cand-a-v2-cross/sources.sha256` matched both `cand-a-v2-cross/src/` and the independently extracted `cand-a-v2` tree, and `diff -ruN` across all 7 built subdirectories (`armor`, `audio`, `control-plane`, `kernels`, `ocr`, `ops`, `verification`) was empty.
- **Anneal-proven core untouched:** Zero diffs under `control-plane/core/` or `verification/` in either `cand_a_v2_delta_vs_eval11.patch` or `cand_a_v2_overlay_vs_b8.patch`.

## Verification of Prior Candidate A v1 Blockers

### 1. P0 `arg_host_buf` Meta/Readback Alias (`rows >= 17` Engram Rollback OOB/Corruption) -> CLOSED
- **Code verified:** `kernels/runtime/src/forward.cpp:2440-2472` and `2801-2812`.
- **Rollback safety:** `eng_hist_rollback` now reads `plan.rows[run.row0 + r].token_id` and `plan.rows[run.row0 + r].kind` directly into bounded local arrays `std::array<uint32_t, kMaxRows> rb_tok` and `std::array<uint8_t, kMaxRows> rb_valid`, guarded by fail-closed `if (valid_rows > kMaxRows) return HM_ENGINE_E_PROTOCOL;` (and `valid_rows < run.count` guarantees `run.row0 + valid_rows < plan.rows.size()`).
- **Exhaustive remaining-read audit:** Full grep of `forward_execute` (`forward.cpp:2435-2924`) confirmed zero reads of outer `pos`, `tok`, `erow`, `kind`, or `valid` after line 2500. The Engram n-gram hash loop (`2485-2500`) runs synchronously on host before `target_layers`, `check_device_error`, and `HeadProjection::prepare`.
- **Disjoint staging layout:** `pinned_meta` (`e.arg_host_buf && rows <= kAttnBatchRows`) starts at `kDecodeMetaOff = (sizeof(DecodeState) + 15u) & ~size_t(15u)` = 64 bytes (`sizeof(DecodeState) == 64`). `target_layers` writes `DecodeState` only to bytes `[0..64)`. `pinned_meta` uses bytes `[64 .. 64 + 14*rows)` (max `57408 <= 65536 = kMaxRows * 2 * sizeof(uint32_t)`, checked by `static_assert`). `HeadProjection::prepare` overwrites `arg_host_buf` only after `target_layers` and `check_device_error` have synchronized the stream, so the 5 `hipMemcpyAsync` H2D transfers at lines `2468-2472` are guaranteed complete beforehand.

### 2. `k_signal_seq` Device Error Mirror & Stale-Error Hazard -> CLOSED
- **Code verified:** `kernels/runtime/src/runtime_ops.hip:890-899`, `kernels/runtime/src/collectives.cpp:120-152, 993-1029`, `kernels/runtime/src/engine.cpp:541-546, 1100-1110`.
- **Unconditional write:** `k_signal_seq` loads `device_error` with `__hip_atomic_load(device_error, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)` and unconditionally stores `err` (including `0`) to `device_error_mirror` with `__hip_atomic_store(device_error_mirror, err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)` whenever both pointers are non-null, followed by `__threadfence_system()` and `__hip_atomic_store(flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM)`.
- **Call-site gating & timeout fallback:** `sync_producer` calls `sync_producer_impl(e, count, nullptr)`, passing `(nullptr, nullptr)` for error pointers so normal collective syncs skip the mirror. Only `check_device_error` passes `&mirrored`. Host acquires `gpu_sync_flag == seq` (`__ATOMIC_ACQUIRE`) before loading `device_error_mirror` (`__ATOMIC_ACQUIRE`), establishing GPU-to-host happens-before ordering. If the 20 ms spin times out, `mirrored` stays `false`, `hipStreamSynchronize` drains the stream completely, and `check_device_error` reads `e.device_error` via `hipMemcpy`. `clear_device_error` clears both `device_error_mirror` and `device_error`.
- **Zero aliasing:** `init_gpu_sync` allocates a dedicated 4096-byte coherent page for `gpu_sync_flag` (`[0..7]`) and places `device_error_mirror` at `+64` (`[64..67]`), on a separate cache line. Grep of `gpu_sync_flag` confirms nothing else accesses `[8..4095]`; `workspace_free` zeroes all 4096 bytes, frees `gpu_sync_flag`, and nulls `device_error_mirror`.

### 3. Tenant/Session Scrubbing -> CLOSED
- **Code verified:** `kernels/runtime/src/engine.cpp:141, 284`.
- `wipe_seq_state` explicitly zeroes `s.suffix_stats` via `explicit_bzero(&s.suffix_stats, sizeof(s.suffix_stats))` alongside `s.offer`, `s.pending_drafts`, `s.history`, and all other sequence fields. No other fields were added to `SeqState`. `e.dspine2_rank_ids` (reused for compacted candidate packing) is already scrubbed via `scrub_host_vec(e.dspine2_rank_ids, true)` at `engine.cpp:284`.

### 4. Empty `emitted_tokens` UB Guard -> CLOSED
- **Code verified:** `kernels/runtime/src/forward.cpp:2824-2827`.
- `!emitted_tokens.empty()` guards `emitted_tokens.back()` before checking `sp.eos_token_id`. In addition, `spec_valid_rows` guarantees `valid_rows >= 1`, preventing unsigned underflow in `SuffixStats::observe` (`emitted - 1`).

### 5. Exact Lossless & RNG Parity -> CLOSED
- **Rust control plane (`control-plane/src/ffi.rs:2188-2195, 3356-3363, 3488`):** `wide` is `true` only in `run_decode_batch` when `(2..=3).contains(&n_decodes)` and every active decoder has `temperature == 0.0` (validated finite in `0.0..=2.0` by `wire.rs:238`). `run_mixed_batch` passes `wide = false`. Any batch containing a sampled peer (`temperature > 0.0`) keeps exact `eval11` suffix caps (`0 / 8 / 32`).
- **C++ runtime (`kernels/runtime/src/engine.cpp:1519-1523, 1699`, `runtime_internal.hpp:544-576, 671-676`):** `SeqState::verify_drafts` returns `ready` unchanged whenever `!adaptive || !suffix_hit || sp.temperature > 0.f || offer.count`. Batch `trim` requires `active in [2..3]`, `active == batch.n_slots`, and `all_of` `spec_greedy(s->sp)`. Sampled step boundaries and RNG step counters are 100% preserved.
- **Indexer selection (`kernels/hip/index.hip:627`):** `select_local<512, 0, false, true>` visits positions `0..width-1` in strictly ascending wave/item/lane order, uses bounded `wave_winners` packing (`static_assert(waves * HM_TOP_BLOCKS < 65536)` = `32768 < 65536`), and matches `select_pass` bit-for-bit up to `HM_CONTEXT_MAX` without cooperative launches.
- **DSpine2 top-3 fused route + dedup (`kernels/hip/router.hpp`, `kernels/hip/linear.hip`, `kernels/runtime/src/dspine2.cpp`):** `hm::softplus` is bit-identical to `softplus_dev`; `route_row<false, 3>` matches `k_moe_route` (`sqrtf(softplus(z)) + bias`, lowest-ID tie-break, descending sum, `mine / (total + 1e-20f) * 1.5f`, `round_bf16 = 0`) while adding fail-closed NaN/Inf rejection (`hm::reject`). `dspine2_moe_top3` passed `image_mask = nullptr` previously (never used `gate_bias_vl_all`), now fails closed if `!L.gate_bias_all`, and `e.tier1_fusions` is fail-closed when `HM_TIER1_EAGER_FUSIONS == 0` (`engine.cpp:1049`). Both `hm_topk3_dedup_schedule` and `hm_topk3_dedup_schedule_u2` are cleanly exported (`T`) in `libhalomesh_kernels.so` and verified safe for `p.m` in `1..16` across `M=4`, `M=8`, and `M=3` (`split=true`) schedules.
- **DSpine2 compacted candidate scoring (`kernels/runtime/src/dspine2.cpp:1444-1554`, `runtime_ops.hip:4518-4545, 4869-4887`):** Exact 30-bit packing (`(gid - head_off):16 | c:10 | b:4`) with explicit runtime preconditions (`bs <= 16`, `k_cand == 1024`, `pad <= kMaxF32ReduceElems == kChunkElems`, `head_rows <= 65536`, `head_off + head_rows <= kVocab`). Host zeroes coherent `slot.tx` (acquired only after `retire_next_slot`), writes `-INFINITY` for any `gid >= kVocab` when `step_has_invalid[j-1]` is set, issues a release fence, and launches `k_dspine2_cand_score_shard_compact` (no-op on `entry_count == 0`, fail-closed on OOB `col`/`c` or non-finite `dot`).
- **Expanded decode graphs (`1..16`) & long-context graphs (`long_attn_graphs`):**
  - `k_compress_step` (`ops::compression_step` launches `(rows + 1) / 2` blocks when `decode != nullptr`) and `k_decode_groups` (`<<<1, 64>>>`, `static_assert(16 * 4 <= 64)`) correctly handle all odd and even `rows` in `1..16` on both even and odd `p0`, routing any incomplete odd trailing pair to the dedicated scratch page (`e.kv_page_slot_count`).
  - `cp_graph.cpp` uses `std::size(kDecodeRows)` with bounds checks and remains unaffected by `long_graph` (`!e.cp_graph`).
  - In `long_graph` mode (`p0 + rows > 512`, `1 <= rows <= 16`), all 8 indexer layers (`{2, 8, 14, 20, 24, 28, 32, 36}`) stay eager. This set is a strict superset of `is_kv_source` (`{2, 8, 14, 20}`) and `ext_draft_pick_stage` (`{28, 32, 36}`), so `long_attn` never enters KV-source or draft-pick-save paths (and explicitly fails closed if `idx_src || kv_src`).
  - `index_queries` populates `e.topk_pos` even when `(p0 + cnt) / cr <= 512` (via `k_fill_identity_topk`), `reuse` resets immediately after every indexer layer (`!(long_attn && is_index_source(layer - 1))`), `k_attn_kv_build<true>` validates `pos` against `avail` and fails closed via `hm::reject(err, HM_INVALID_ARGUMENT)`, and `k_decode_update` preserves `e.spec_snap` window-ring journaling for transactional rollback across `rows = 2..16`.
  - Sharing `e.graphs` FFN slots between short and long graphs is safe because FFN inputs (`cur`, `mix`, `batch.normalized`, `x`, `slot.tx`) are invariant between short and long context for a given `(slot, shape, layer)`, and `ffn_warmed` / `long_attn_warmed` / `warmed` track warmup independently.
- **No regressions:** Zero native weight modifications, zero silent fallbacks, zero added hot-path syncs/locks/allocations/logs, zero deleted or weakened tests, zero cooperative kernel launches.

## Independent Build, Test, ISA, Static & Privacy Verification

### Rust Control Plane (Independently Executed on CPU 6)
- `cargo fmt --manifest-path control-plane/Cargo.toml --check`: **PASS**
- `cargo clippy --manifest-path control-plane/Cargo.toml --offline --all-targets -- -D warnings`: **PASS** (0 warnings)
- `cargo test --manifest-path control-plane/Cargo.toml --offline --lib -- --test-threads=1`: **PASS** (93 passed, 0 failed, including `ffi::tests::concurrent_suffix_widths`)
- `cargo test --manifest-path control-plane/core/Cargo.toml --offline -- --test-threads=1`: **PASS** (4 passed, 0 failed)

### Cross-Compiled `gfx1151` Build, CTest & Independent ISA Audit
- Build logs confirm clean Release cross-compilation (`--offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fPIC -fvisibility=hidden -fno-fast-math -ffp-contract=off -DHM_TIER1_EAGER_FUSIONS=1`, with `-ffile-prefix-map` / `-fmacro-prefix-map`), 0 warnings.
- Logged CTest runs: `kernel-tests.log` 14/14 passed, `runtime-tests.log` 10/10 passed, `transport-tests.log` 3/3 passed.
- Independent `kernels/tests/audit_isa.py gfx1151` executed directly on the built binaries using system `llvm-objdump`:
  - `libhalomesh_kernels.so`: **PASS** (`gfx1151 wave32, zero spills, scratch and FP64`, 828 kernels, 2020 WMMA)
  - `libhalomesh_runtime.so`: **PASS** (`gfx1151 wave32, zero spills, scratch and FP64`, 1064 kernels, 2104 WMMA)
  - `halomesh_kernel_bench`: **PASS** (`gfx1151 wave32, zero spills, scratch and FP64`, 839 kernels, 2052 WMMA)
- Modified/new kernel resource footprint verified from ISA logs:
  - `select_local<512u, 0u, false, true>`: 30 VGPR, 48 SGPR, 16456 B LDS
  - `route_schedule(_and_quant)<..., 3u, ...>`: 50 VGPR, 56-61 SGPR, 16776-16780 B LDS
  - `k_dspine2_cand_score_shard_compact<true/false>`: 51/30 VGPR, 22/14 SGPR, 0 B LDS
  - `k_signal_seq`: 3 VGPR, 12 SGPR, 0 B LDS
  - `k_attn_kv_build<true>`: 10 VGPR, 26 SGPR, 0 B LDS
  - `k_decode_update`: 12 VGPR, 28 SGPR, 0 B LDS
  - `k_decode_groups`: 5 VGPR, 16 SGPR, 0 B LDS
  - `k_compress_step`: 13 VGPR, 21 SGPR, 0 B LDS

### Static Slowdown, Litter & Privacy/PII Scans
- **`ops/check_privacy.py --files`** on all 13 changed files plus both patch files: **PASS** (0 hits).
- **Patch & binary PII/path scans:** `grep` on both patches and `strings -a` + `readelf -d` on all 4 cross-compiled binaries (`libhalomesh_runtime.so`, `libhalomesh_kernels.a`, `libhalomesh_kernels.so`, `halomesh_kernel_bench`): **PASS** (0 home paths, 0 usernames, 0 hostnames/private IPs/secrets, 0 RPATH/RUNPATH leaks).
- **`find_litter.py`** on the `eval11 -> cand-a-v2` delta: **PASS** (0 candidates).
- **`perf_redflag_scan.py`** on the `eval11 -> cand-a-v2` delta: 16 hits, all dispositioned:
  - `collectives.cpp:1008, 1024, 1026` (`HOST_SYNC` / `BLOCKING_COPY` in `check_device_error`): **False positive / Justified** (refactored fallback branches; the zero-copy `gpu_spin_sync` hot path eliminates the prior `hipStreamSynchronize` + blocking `hipMemcpy`).
  - `dspine2.cpp:1545` (`BARRIER_ADDED`: `std::atomic_thread_fence(std::memory_order_release)`): **Justified** (CPU release fence ordering host zeroing of coherent `slot.tx` before GPU kernel launch; not a GPU workgroup barrier).
  - `linear.hip:1983-1984, 2025-2026`, `dspine2.cpp:1448`, `forward.cpp:1431, 1693, 2420-2424` (`REMOVED_FAST_PATH`): **False positive** (in-place edits adding `TopK` template parameter, compacted H2D path, `long_graph` parameter, and pinned `arg_host_buf` H2D staging).

## Blocking Findings

None.

## Non-Blocking Defense-in-Depth Notes

1. **`kDecodeMetaOff` cache-line alignment (`kernels/runtime/src/forward.cpp:2442`):** `kDecodeMetaOff` uses 16-byte rounding `(sizeof(DecodeState) + 15u) & ~size_t(15u)`. With `sizeof(DecodeState) == 64`, it lands cleanly on cache line 1 (`64`), fully separated from `DecodeState` (`[0..64)`). In a future cleanup, rounding to 64 bytes (`(sizeof(DecodeState) + 63u) & ~size_t(63u)`) guarantees cache-line isolation even if `DecodeState` later grows past 64 bytes.
2. **`test_cand_a_v2_regressions` test depth (`kernels/runtime/tests/test_runtime.cpp:7744-7798`):** Sub-test 2 replicates the `forward.cpp` rollback copy loop inline (with unused `poisoned_tok`/`poisoned_valid` buffers) rather than invoking a shared helper or `forward_execute`, and sub-test 3 tests `SuffixStats` + `explicit_bzero` directly rather than `wipe_seq_state` and `SeqState::verify_drafts` with `temperature > 0.f`. Extracting a shared rollback helper and testing `wipe_seq_state` / `verify_drafts` directly is worth doing in a follow-up so the regression test cannot drift from production code.
3. **GPU-executed paths requiring Stage 5 live parity proof:** On the dev build machine without a target `gfx1151` GPU, `test_device_graphs` is skipped (`!gpu_tests()`), and GPU-only paths (`long_attn_graphs` capture/replay across 512..524K context, `hm_topk3_dedup_schedule(_u2)`, `k_dspine2_cand_score_shard_compact`, and `k_signal_seq` error mirroring) were verified by code inspection, build, and ISA audit rather than live execution. Stage 5 post-deploy verification must confirm live greedy and `temp > 0` sampled parity across short and long contexts (including `rows` 1..16, odd/even `p0`, concurrent 2-3 greedy and mixed greedy+sampled batches, and DSpine2 tail steps) plus a matched-power A/B gate across TTFT, decode, and prefill.
4. **HIP graph host handle footprint (`kernels/runtime/src/engine.cpp:1147-1148`):** Expanding `kDecodeRows` from 5 to 16 and adding `long_attn_graphs` expands the lazy per-slot graph cache (`1280 + 640` entries per RDMA slot). `workspace_free` cleans up all graphs properly; confirm per-rank RAM headroom (`>= 3 GiB` free floor) stays well within budget during Stage 5 soak.
5. **Minor stale comment (`kernels/runtime/src/runtime_internal.hpp:1224`):** Comment above `kCpOps` still says "five graph shapes" after `kDecodeRows` grew to 16 (code uses `std::size(kDecodeRows)` safely everywhere).

## Final Sign-Off

**VERDICT: APPROVE**
