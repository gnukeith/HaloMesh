# Independent Stage 2/3 Pre-Deploy Review: Candidate A (`cand_a_delta_vs_eval11.patch`)

- **Reviewer:** Reviewer A (Correctness, Concurrency, Graph Safety & Lossless Parity)
- **Date:** 2026-12-29
- **Verdict:** **`BLOCK`** (1 Critical, 2 Medium, 1 Low)

## What this change does
Candidate A (`cand_a_delta_vs_eval11.patch`) stacks on top of approved `eval11` (`db0143ab` + `eval11/overlay.patch`) to optimize 131K sparse decode and multi-stream speculative verification. It expands decode HIP graphs from 5 row shapes to all 16 shapes (`rows = 1..16`), captures non-indexer sparse attention and all 40 FFN stages past 512 tokens (`long_attn_graphs`), mirrors `device_error` into the coherent `gpu_sync_flag` page to avoid sync/D2H copies in `check_device_error`, fuses DSpine2 top-3 MoE routing with dedup scheduling, compacts DSpine2 tail candidate scoring so every wave scores an owned vocabulary column, widens `index.hip` streaming top-k selection thresholds, stages decode row metadata into `e.arg_host_buf`, and adds adaptive greedy-only suffix trimming plus 6..9-anchor concurrent width lift (`8 -> 31`).

The patch **must be blocked** before deployment because the new `e.arg_host_buf` metadata staging in `kernels/runtime/src/forward.cpp` aliases `tok` and `valid` directly over the `readback_args` and `verify_sharded_unfiltered_batch` regions, causing guaranteed out-of-bounds memory reads (`SIGSEGV`) or silent Engram history corruption on the very first speculative rejection whenever `rows >= 17` (including 2-stream `DSpine2-b8`, solo suffix verify `>= 17`, and Candidate A's own 2-3 stream concurrent `wide=true` suffix batches).

## Changes and why
| Area / file | What changed | Why |
|---|---|---|
| `kernels/runtime/src/forward.cpp` | Added `long_attn_graphs` capture/replay, `ffn_warmed` / `long_attn_warmed`, `sparse_long` gather, `SuffixStats::observe`, and `pinned_meta` staging into `e.arg_host_buf + kDecodeMetaOff` | Reduce launch overhead at 131K context and avoid pageable H2D metadata copies |
| `kernels/runtime/src/runtime_ops.hip` | Generalized `k_compress_step` / `k_decode_groups` for odd `rows`, added `device_error_mirror` write to `k_signal_seq`, added sparse `topk` mode to `k_attn_kv_build<true>` and `k_decode_update`, added `k_dspine2_cand_score_shard_compact` | Support odd decode shapes (`M=9`), sparse 131K decode graphs, coherent error mirror, and zero-masked-wave candidate scoring |
| `kernels/runtime/src/runtime_internal.hpp` | Added `SuffixStats`, `SeqState::verify_drafts`, `kDecodeRows = 1..16`, `decode_row_shape`, `decode_sparse_width`, `long_attn_graphs`, `device_error_mirror` | Declare new decode graph, mirror, and suffix-trimming structures |
| `kernels/runtime/src/engine.cpp` | Allocated `device_error_mirror` at `gpu_sync_flag + 64`, resized/cleaned `long_attn_graphs` and warm flags, wired `verify_drafts` in `batch_draft_counts` and `step_plan_build` | Lifecycle management and greedy-only suffix trimming |
| `kernels/runtime/src/collectives.cpp` | Added `sync_producer_impl(..., bool *mirrored)`, mirror-aware `clear_device_error` and `check_device_error` | Avoid `hipStreamSynchronize` + synchronous `hipMemcpy` in `check_device_error` |
| `kernels/runtime/src/dspine2.cpp` | Wired `hm_topk3_dedup_schedule[_u2]` into `dspine2_moe_top3`; added host compaction + `k_dspine2_cand_score_shard_compact` into `dspine2_draft_batch` | Fuse top-3 MoE routing/schedule and cut masked waves in tail candidate scoring |
| `kernels/hip/linear.hip`, `router.hpp`, `halomesh_kernels.h` | Templatized `route_row`, `route_schedule[_and_quant]`, `launch_dedup` on `TopK`; exported `hm_topk3_dedup_schedule[_u2]` | Enable fused top-3 routing + dedup schedule for DSpine2 |
| `kernels/hip/index.hip` | Extended non-cooperative `select_local<512, 0, false, true>` thresholds for `<= 65K+512` (`M >= 4`) and `<= 131K+512` (`M >= 6`) | Reduce tiled selection overhead at 64K-131K context |
| `control-plane/src/ffi.rs`, `scheduler.rs` | Added `concurrent_suffix_limit(match_len, wide)` lifting `6..=9` anchors from `8 -> 31` for 2-3 all-greedy decode streams; updated two comments in `scheduler.rs` | Increase concurrent greedy suffix throughput without disturbing sampled peer RNG grouping |
| `kernels/runtime/tests/test_runtime.cpp` | Updated 3 existing assertions for `kDecodeRows = 1..16` and generalized `k_decode_groups` empty-pair checks | Keep existing tests aligned with 1..16 decode shapes |

---

## Verdict: **`BLOCK`**

Do not deploy Candidate A onto cluster nodes until Critical Finding #1 is fixed and re-verified, Medium Findings #2 and #3 are resolved, and Stage 1 + Stage 2 re-review pass on the updated patch.

---

## Findings (Prioritized)

### 1. [CRITICAL] `e.arg_host_buf` Aliasing Clobbers `tok` and `valid` Before `eng_hist_rollback`, Causing Guaranteed `SIGSEGV` or Silent Engram Corruption
- **Locations:**
  - `kernels/runtime/src/forward.cpp:2442-2458` (`pinned_meta` layout inside `e.arg_host_buf`)
  - `kernels/runtime/src/forward.cpp:445` (`readback_args` D2H overwrite of `e.arg_host_buf[0 .. 2*head.size - 1]`)
  - `kernels/runtime/src/forward.cpp:1967-1968` (`verify_sharded_unfiltered_batch` overwrite at `e.arg_host_buf + kMaxRows`)
  - `kernels/runtime/src/forward.cpp:2800` (`eng_hist_rollback(..., tok + run.row0, valid + run.row0, valid_rows, e.engram_token_map)`)
  - `kernels/runtime/src/math.cpp:690` (`engram_comp_id` unchecked `engram_token_map[token]` dereference)
- **Proof level:** Level 4 (exact byte-offset trace verified by local Python calculation against pinned constants `kMaxRows = 8192`, `kAttnBatchRows = 4096`, `sizeof(DecodeState) = 64`, `kDecodeMetaOff = 64`).
- **Failure scenario:**
  1. `forward_execute` sets `pinned_meta = e.arg_host_buf && rows <= kAttnBatchRows` (true for all `rows <= 4096`) and aliases:
     - `pos` at byte `[64, 64 + 4*rows)`
     - `tok` at byte `[64 + 4*rows, 64 + 8*rows)`
     - `erow` at byte `[64 + 8*rows, 64 + 12*rows)`
     - `kind` at byte `[64 + 12*rows, 64 + 13*rows)`
     - `valid` at byte `[64 + 13*rows, 64 + 14*rows)`
  2. **Path A (any greedy or mixed-greedy speculative verify with `17 <= rows <= 4096`):** At `forward.cpp:2581`, `projection.prepare` calls `readback_args(e, head.size)` (`forward.cpp:1875` -> `forward.cpp:445`), which writes `head.size * 8` bytes into `e.arg_host_buf` starting at byte `0`. For pure decode/verify (`head.size == rows`), `8 * rows > 64 + 4 * rows` holds for every `rows >= 17`:
     - `rows = 17`: `tok = [132, 200)`, `readback = [0, 136)` -> clobbers `tok[0]` (1/17)
     - `rows = 18` (2-stream `DSpine2-b8`, `9 + 9`): `tok = [136, 208)`, `readback = [0, 144)` -> clobbers `tok[0..1]` (2/18)
     - `rows = 32` (solo suffix verify): `tok = [192, 320)`, `readback = [0, 256)` -> clobbers `tok[0..15]` (16/32)
     - `rows = 64` (2-stream Candidate A `wide=true` suffix): `tok = [320, 576)`, `readback = [0, 512)` -> clobbers `tok[0..47]` (48/64)
     - `rows = 96` (3-stream Candidate A `wide=true` suffix): `tok = [448, 832)`, `readback = [0, 768)` -> clobbers `tok[0..79]` (80/96)
     Because `16 + rows > head.size`, the overlapping words are always the **FP32 max-logit scores** (`e.arg_host_buf[head.size .. 2*head.size - 1]`). On the first speculative rejection (`valid_rows < count`), `forward.cpp:2800` passes `tok + run.row0` into `eng_hist_rollback` -> `engram_comp_id` (`math.cpp:690`), which indexes `engram_token_map[token]` without bounds checking. Typical FP32 logit bit patterns (`~0x41a00000` ≈ 1.1e9) read ~4.4 GiB past the 517 KiB `engram_token_map` allocation, causing an **immediate `SIGSEGV`**. If an overwritten word happens to be `< 129280` (for example `0.0f` = `0x00000000`), it silently corrupts `s->eng_hist`, breaking lossless parity for all subsequent tokens of that sequence.
  3. **Path B (mixed prefill + sampled sharded verify with `2337 <= rows <= 4096`):** Even when all slots are sampled (`!head.greedy`), `verify_sharded_unfiltered_batch` (`forward.cpp:1967-1968`) writes `h_in` at `e.arg_host_buf + kMaxRows` (byte `32768`) and `h_out` at byte `49152`. Whenever `64 + 14 * rows > 32768` (`rows >= 2337`), `h_in` overwrites `valid` (for example at `rows = 2409`, `valid = [31381, 33790)`, clobbering the trailing 1,022 `valid` entries including the decode-verify slot) before `eng_hist_rollback` reads `valid + run.row0`.
- **Suggested fix:** Remove all post-`target_layers` reads of `tok` and `valid` from `e.arg_host_buf`. Update `eng_hist_rollback` (or pass a helper over `plan.rows`) at `forward.cpp:2800` to read `plan.rows[run.row0 + r].token_id` and `plan.rows[run.row0 + r].kind == 0` directly from the immutable `StepPlan`. Add a unit test verifying `eng_hist_rollback` after `readback_args` and `verify_sharded_unfiltered_batch` at `rows = 17, 18, 64, 2409`.

### 2. [MEDIUM] `k_signal_seq` Conditional Mirror Write Wastes ~80 L2 Atomics/Step and Risks Sticky Errors on Overlapped `clear_device_error`
- **Locations:**
  - `kernels/runtime/src/runtime_ops.hip:890-899` (`k_signal_seq`)
  - `kernels/runtime/src/collectives.cpp:126-127, 992-1001` (`sync_producer_impl`, `clear_device_error`)
- **Proof level:** Level 3 (traced exact CPU/GPU stream ordering across `clear_device_error`, `sync_producer_impl`, `k_signal_seq`, and `check_device_error`).
- **Failure scenario:**
  1. `clear_device_error` (`collectives.cpp:993-999`) clears `e.device_error_mirror` synchronously on the host while clearing `e.device_error` asynchronously on `e.stream` (`hipMemsetAsync`). Meanwhile `k_signal_seq` only stores to `device_error_mirror` when `if (err)` is non-zero; it never writes `0`. In production `run_step`, the previous step ends with `check_device_error` (syncing `e.stream`) and `forward_execute` failures set `e.fabric_fatal = true`. However, in any test or future non-fatal recovery path where `clear_device_error` runs while an earlier `k_signal_seq` is still in flight ahead of `hipMemsetAsync(e.device_error, 0)`, that earlier `k_signal_seq` writes the stale non-zero error back into `device_error_mirror` after the CPU zeroed it, and subsequent clean `k_signal_seq` calls will never clear `device_error_mirror` back to `0`, falsely failing the next clean step with `HM_ENGINE_E_HIP`.
  2. `sync_producer_impl` passes `e.device_error` and `e.device_error_mirror` to `k_signal_seq` even when `mirrored == nullptr` (all ~80 mid-step AllReduce `sync_producer` calls per step that never inspect `device_error_mirror`), issuing ~80 redundant agent-scope L2 atomic loads per step.
- **Suggested fix:** Pass `e.device_error` and `e.device_error_mirror` into `ops::signal_seq` only when `mirrored != nullptr` (from `check_device_error`), and store `err` unconditionally in `k_signal_seq` (`__hip_atomic_store(device_error_mirror, err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)`). That removes the 80 wasted L2 loads per step and makes `device_error_mirror` strictly stream-ordered with `hipMemsetAsync(e.device_error, 0)`.

### 3. [MEDIUM] Zero Unit Test Coverage for New GPU/Runtime Paths in Candidate A
- **Locations:** `kernels/runtime/tests/test_runtime.cpp` (only 3 existing assertions updated), `kernels/tests/` (0 tests added)
- **Proof level:** Level 4 (verified by grepping `kernels/runtime/tests/` and `kernels/tests/` for `long_attn`, `device_error_mirror`, `hm_topk3_dedup`, `cand_score_shard_compact`, `SuffixStats` -> 0 matches).
- **Failure scenario:** None of the six new runtime/kernel features (`pinned_meta`, `long_attn_graphs` + sparse `decode_gather`, `device_error_mirror`, `hm_topk3_dedup_schedule[_u2]`, `k_dspine2_cand_score_shard_compact`, `SuffixStats`) have direct unit tests in `ctest`, which directly allowed Critical Finding #1 to pass Stage 1 `cand-a-cross` cleanly.
- **Suggested fix:** Add unit tests covering: (a) `pinned_meta` + `readback_args` / `verify_sharded_unfiltered_batch` + `eng_hist_rollback` at `rows = 17, 18, 64, 2409`, (b) `long_attn_graphs` parity vs eager across `short -> long -> short` transitions, `rows = 1, 9, 16`, `reuse`, and invalid `topk` `HM_INVALID_ARGUMENT` reporting, (c) `device_error_mirror` detect/clear/no-double-report, (d) `hm_topk3_dedup_schedule[_u2]` bit-parity vs `ops::moe_route` + `hm_moe_decode_dedup[_u2]` including `m = 1, 8, 9, 16`, NaN/Inf, ties, (e) `k_dspine2_cand_score_shard_compact` bit-parity vs `k_dspine2_cand_score_shard` including `entry_count = 0` and `gid >= kVocab`, and (f) `SuffixStats::observe` / `trim` / `verify_drafts`.

### 4. [LOW] Defensive Ordering Nit on `emitted_tokens.back()` and Diffstat Note
- **Location:** `kernels/runtime/src/forward.cpp:2815-2817` vs `forward.cpp:2828`
- **Detail:** Line 2816 evaluates `emitted_tokens.back()` before line 2828 guards `emitted_tokens.empty()`. Currently safe because `!prefill && greedy && count > 1` always has `remaining >= 1` and emits at least 1 token in both `greedy_commit_count` and `greedy_verify_picks`, but adding `!emitted_tokens.empty()` at line 2815 keeps the guard consistent.
- **Patch stat note:** Actual `git diff --shortstat` of `cand_a_delta_vs_eval11.patch` is `13 files changed, 492 insertions(+), 119 deletions(-)` (brief noted `+500/-119`). All three SHA-256 checksums match the brief exactly.

---

## Detailed Audit Results by Required Area

### 1. Patch Integrity, Composition & Build/ISA Artifacts: **PASS**
- Base pin `/workspace/HaloMesh-dspine2`: verified at `db0143abed1c91c5c69f984f0cd69f7df934949d`, clean working tree.
- SHA-256 verification (all match expected):
  - `eval11/overlay.patch`: `adeb85dc718f163a94e3b5cdc0b06fd4404f3d141e5a69661a8fc912a7beef8`
  - `cand_a_delta_vs_eval11.patch`: `ea67d56aba69c3e55335aee8070d646ac465358bbbab04f38b1cf89e3a6645b9`
  - `cand_a_overlay_vs_b8.patch`: `31add351e4e1b4632b489013f55911d4ccdfb8298b0f8e02d892b08606c4687d`
  - `cand-a-cross/overlay.patch`: `31add351e4e1b4632b489013f55911d4ccdfb8298b0f8e02d892b08606c4687d` (identical)
- Composition & fuzz checks (temporary `/tmp` clone, later deleted):
  - `git apply --check -C3` forward and `--reverse --check -C3` passed with zero fuzz on `eval11`, `cand_a_delta_vs_eval11.patch`, and `cand_a_overlay_vs_b8.patch`.
  - `diff -ru --exclude=.git treeA treeB`: **IDENTICAL byte-for-byte** (`eval11 + cand_a_delta == b8 + cand_a_overlay`).
  - `diff -ru --exclude=.git --exclude=build treeA cand-a-cross/src`: identical across all kernel/transport/runtime/control-plane source files (only top-level docs/tools omitted from cross-build mirror).
- Cross-build logs (`cand-a-cross/`):
  - `sha256sum -c artifacts.sha256`: all 3 artifacts OK (`libhalomesh_runtime.so`, `libhalomesh_kernels.a`, `libhalomesh_kernels.so`).
  - `kernel-tests.log`: 14/14 passed; `transport-tests.log`: 3/3 passed; `runtime-tests.log`: 10/10 passed. Zero compiler warnings in build logs.
  - `kernel-isa.log`: `libhalomesh_kernels.so` 828 wave32 kernels, 0 spills, 0 scratch, 0 FP64.
  - `runtime-isa.log`: `libhalomesh_runtime.so` 1,064 wave32 kernels, 0 spills, 0 scratch, 0 FP64.

### 2. 131K Sparse-Attention + FFN HIP Graph Safety: **PASS (Graphs) / BLOCK (Row Metadata Aliasing in `forward.cpp`)**
- **`long_attn_graphs` vs `graphs` separation & `short -> long -> short` transitions (`forward.cpp:1521-1565, 1690-1773`, `engine.cpp:497-503, 1145-1148`):**
  - Cleanly separated: non-indexer long attention uses `e.long_attn_graphs` (indexed by `slot * long_stride + shape * kLayers + layer`) with `e.long_attn_warmed[shape]`; short attention uses `e.graphs[..., ffn=0]` with `e.warmed[shape]`; FFN shares `e.graphs[..., ffn=1]` with `e.ffn_warmed[shape] || e.warmed[shape]` (safe because `do_ffn` depends only on `rows`, `layer`, `slot.tx`, and fixed arena buffers, independent of context length or `long_graph`).
  - Indexer layers (`2, 8, 14, 20, 24, 28, 32, 36`) set `stage_shape = -1` under `long_graph` and execute eagerly (`is_kv_source` `{2, 8, 14, 20}` is a strict subset of `is_index_source`, so `if (long_attn && (idx_src || kv_src)) return HM_ENGINE_E_PROTOCOL;` is never tripped and `ext_draft_pick_stage` `{28, 32, 36}` is always `-1` during `long_attn`).
  - `reuse` (`forward.cpp:1043-1044`) disables KV unpack reuse on the first non-indexer layer immediately following any index source (`!(long_attn && is_index_source(layer - 1))`), so Layers `3, 9, 15, 21, 25, 29, 33, 37` always unpack fresh `e.topk_pos` and subsequent sibling layers reuse the exact same `source`, `cr`, `desc->span`, and `e.topk_pos`.
- **`k_attn_kv_build<true>` & `k_decode_update` parity (`runtime_ops.hip:1367-1455, 5352-5366`, `attention.hip:140-290`):**
  - `d.table` points to `e.page_table_dev + size_t(seq.slot) * kPageTableStride` (full 8192-page table), and `ensure_pages` runs before `target_layers` (`forward.cpp:1702`).
  - `avail = cr ? (desc->p0 + qrow + 1u) / cr : 0u` matches eager `lengths[r]` and `k_fill_identity_topk`. `col >= avail || pos == -1` cleanly masks to zero + `-1`; `pos < -1 || uint32_t(pos) >= avail` rejects with `HM_INVALID_ARGUMENT`.
  - Buffer bounds hold with static assertions (`127 + 16 * 513 = 8335 <= kSoloKvWidth = 151808`; `16 * 640 * 4 = 40960 <= kAttnIdxBatchBytes = 10485760`).
  - Verified `hm_sparse_mla` (`attention.hip:140-290` and `1-140`): padding `pa.width` to `decode_sparse_width(cr) = 640` with trailing `-1` entries produces identical softmax peaks, denominators, and accumulators (`rescale = 1.f`, `prob = 0.f`, zero `kv`).
- **`k_compress_step` & `k_decode_groups` for odd `rows` (`runtime_ops.hip:783-808, 867-878`, `forward.cpp:955-960`):**
  - Verified all 4 parity cases (`rows` odd/even × `p0` odd/even, including `rows = 1, 3, 9, 16`). `live = (d->rows + (d->p0 & 1u)) / 2` equals `(p0 + rows) / 2 - p0 / 2` identically; dummy trailing pair on even `p0` + odd `rows` writes finite zeros in `k_compress_step`, gets `last[t] = 1, start[t] = 0`, and routes all `kDecodePages = 4` table entries to the allocated scratch page `e.kv_page_slot_count`. `k_decode_groups<<<1, 64>>>` covers up to `16 * 4 = 64` threads (`static_assert` verified).
- **Lifetime, teardown, multi-rank sync:**
  - `DecodeState` device pointers all reside in engine-lifetime workspace buffers; `e.arg_host_buf[0..63]` is disjoint from `[64, ...)` during `target_layers`.
  - `workspace_free` (called by `engine_release_fabric` <- `hm_engine_destroy`) resets/clears `e.long_attn_graphs`, zeroes `ffn_warmed` / `long_attn_warmed`, and nulls `e.device_error_mirror`.
  - All 3 ranks receive identical broadcast `StepPlan` and take identical graph/eager branches and RDMA collective counts.
- **Blocking defect in same file (`forward.cpp:2442-2458, 2800`):** Critical Finding #1 above.

### 3. Coherent Error Mirror: **PASS WITH MEDIUM FINDING (#2)**
- `e.device_error` remains in normal cached VRAM (`hipMalloc`, `engine.cpp:672`), preserving zero slowdown on hot kernels.
- `e.device_error_mirror` is placed at `gpu_sync_flag + 64` (`engine.cpp:1106-1107`) on a separate cache line in the `coherent_alloc` page (`hipHostMallocCoherent | hipHostMallocMapped`).
- Memory visibility in `k_signal_seq` (`runtime_ops.hip:890-899`) is sound: agent-scope acquire load of `device_error`, system-scope store to `device_error_mirror`, `__threadfence_system()`, then system-scope release store to `gpu_sync_flag`, paired with host acquire load on `gpu_sync_flag` (`collectives.cpp:132`) followed by host acquire load on `device_error_mirror` (`collectives.cpp:1016`). Timeout fallback cleanly calls `hipStreamSynchronize` + `hipMemcpy(D2H)`.
- See Medium Finding #2 for the conditional-store sticky-error hazard and 80 wasted mid-step L2 atomic loads.

### 4. Fused `hm_topk3_dedup_schedule[_u2]` & `k_dspine2_cand_score_shard_compact`: **PASS**
- `hm_topk3_dedup_schedule[_u2]` (`linear.hip:1979-2039, 2499-2520`, `router.hpp:8-63`, `dspine2.cpp:71-110`):
  - `hm::softplus` (`formats.hpp:240-244`) is character-for-character identical to `softplus_dev` (`runtime_ops.hip:48-52`); tie-breaking (lowest expert ID), descending `total` accumulation order, and `route_weight` (`raw / (total + 1e-20f) * 1.5f`) are bit-identical to `k_moe_route` for `topk = 3, round_bf16 = 0`.
  - NaN/Inf in logits or bias safely calls `reject(err)` and substitutes `0` (no OOB `raw[chosen]`); `p.m == 0`, `p.m > 16`, `p.topk != 3`, alignment, `HM_TIER1_EAGER_FUSIONS` (for U2), and `L.gate_bias_all == nullptr` all fail closed. Verified `m = 1`, `m = 2..8`, and `m = 9..16` dispatch paths in `launch_dedup`.
- `k_dspine2_cand_score_shard_compact` (`dspine2.cpp:1444-1555`, `runtime_ops.hip:4520-4547, 4871-4889`):
  - Calls the exact same `dspine2_cand_dot<Packed>` helper with identical `col = gid - head_off`, `lane`, and `threadIdx.x & 3u` arguments -> 100% bit-identical zip3 unpack and reduction order.
  - Packing `(local_col:16 | cand_slot:10 | batch:4)` is strictly within bounds (`head_rows <= 65536`, `k_cand == 1024`, `bs <= 16`) and guarded by `compact_cand` + kernel checks `col >= head_rows || c >= k_cand -> HM_INVALID_ARGUMENT`.
  - `score_red.begin` retires the RDMA slot before host `memset(tx, 0)` and `-INFINITY` fill for `gid >= kVocab`; `tx` is coherent host memory (`hipHostMallocCoherent | hipHostMallocMapped`) and `std::atomic_thread_fence(std::memory_order_release)` + kernel launch doorbell orders host writes before GPU execution; `e.dspine2_rank_ids` is pre-reserved to `393,216` elements (`>= 114,688` max `tail_id_count`), so zero hot-path allocations occur.

### 5. Adaptive Suffix Trimming & Width (`control-plane/src/ffi.rs`, `scheduler.rs`, `engine.cpp`, `runtime_internal.hpp`): **PASS**
- **Sampled RNG grouping invariance:**
  - `ffi.rs:3356-3360`: `wide` is `true` only when `2 <= n_decodes <= 3` and every decode peer has `temperature == 0.0`. `run_mixed_batch` (`ffi.rs:3488`) passes `wide = false`.
  - `engine.cpp:1518-1522`: `trim` is `true` only when `e.adaptive && 2 <= active <= 3 && active == batch.n_slots` and every slot satisfies `spec_greedy(s->sp)` (`!(sp.temperature > 0.f)`).
  - `runtime_internal.hpp:674`: `verify_drafts` returns `ready` untouched whenever `!adaptive || !suffix_hit || sp.temperature > 0.f || offer.count`.
  - Therefore a `temp > 0` stream never sees shifted step boundaries, `step_id`s, or RNG counters in solo, concurrent-mixed, or mixed prefill+decode batches.
- **Buffer bounds & `eval11` invariants:**
  - `wide = true` lifts 6..9-anchor drafts from `8 -> 31` (`<= MAX_SUFFIX_K = 512`); max 3-stream verify batch is `3 * 33 = 99 <= kSpecBatchRows = 576`.
  - Zero edits to auth, scope isolation, purge/revoke, shutdown, or `control-plane/core/`.
- **Local Rust checks (CPU 1 pinned):**
  - `cargo fmt --check`: PASS.
  - `cargo clippy --all-targets -- -D warnings`: PASS.
  - `cargo test --offline`: `halomesh_core` 4/4 PASS, `control-plane --lib` 93/93 PASS (including `concurrent_suffix_widths`), `cache_and_budget` 12/12 PASS, `security_and_keys` 8/8 PASS, `speculation_and_scheduler` 17/17 PASS. (Tokenizer-fixture integration suites `http_gateway`, `revocation_purge_contract`, `template_and_parser`, `wire_contract`, and 3 tests in `live_components` require `HALOMESH_TOKENIZER_PATH` which is unset in this review environment; not run.)

### 6. Hot-Path, Cooperative Deadlock, Privacy & Red-Flag Scans: **PASS (with dispositions)**
- **Cooperative kernels:** Zero `hipLaunchCooperativeKernel` calls added. `kernels/hip/index.hip` widens non-cooperative `select_local<512, 0, false, true>` (verified `wave_winners` 16-bit packing stays `< 65536` at `p.n = 131584`, `16 * 2048 = 32768`).
- **Privacy / PII scan:** Zero PII, secrets, private IPs, personal hostnames, or `/home/<user>/` paths in `cand_a_delta_vs_eval11.patch`.
- **`ml_redflag_scan.py` (CPU 1 pinned on delta vs `eval11`, 2 hits):**
  1. `HIGH HARDCODED_METRIC` (`kernels/runtime/src/runtime_internal.hpp:563`: `double reward = 1, survival = p;`): **False positive** (Dinkelbach expected-tokens-per-step accumulator inside `SuffixStats::trim` where 1 is the guaranteed anchor token, not an evaluation metric).
  2. `CHECK EVAL_CODE_TOUCHED` (`kernels/runtime/tests/test_runtime.cpp`): **Justified** (updated 3 assertions for the intentional `kDecodeRows = 1..16` expansion and odd-`M` dummy-pair behavior; did not weaken parity tolerances, though new test coverage is missing, see Finding #3).
- **`perf_redflag_scan.py` (CPU 1 pinned on delta vs `eval11`, 16 hits):**
  1. `HIGH HOST_SYNC` (`collectives.cpp:1007, 1023`) & `HIGH BLOCKING_COPY` (`collectives.cpp:1025`): **Justified** (moved existing fallback paths inside `check_device_error` off the default `gpu_spin_sync + rdma_zero_copy` fast path, which now uses `device_error_mirror` with zero `hipStreamSynchronize` or `hipMemcpy`).
  2. `CHECK BARRIER_ADDED` (`dspine2.cpp:1545`: `std::atomic_thread_fence(std::memory_order_release);`): **Justified** (CPU-only release fence ordering host `memset(tx, 0)` before kernel launch, not a GPU workgroup barrier).
  3. `CHECK REMOVED_FAST_PATH` (12 hits in `linear.hip:1983-1984, 2025-2026`, `dspine2.cpp:1448`, `forward.cpp:1431, 1693, 2420-2424`): **False positive** (refactored signatures/parameterization for the `TopK` template, `long_graph` param, `compact_cand` branch, and `pinned_meta` H2D; note `pinned_meta` itself is blocked by Critical Finding #1).
