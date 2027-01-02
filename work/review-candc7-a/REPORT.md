# Stage 4 Independent Pre-Deploy Review (Reviewer A): Track 1 `cand-c-v7` (`LH-DEC31`)

- **Task ID:** `LN-REV-CANDC7`
- **Reviewer:** Independent Stage 4 Pre-Deploy Reviewer A (Correctness, Concurrency, Memory Safety, ABI & Lossless Integrity)
- **Target:** Track 1 `cand-c-v7` (`LH-DEC31`, batched multi-run `dspine2_save_predecessor`) paired with approved `halomesh-control-plane-cand-c-v3d`
- **Verdict:** **`APPROVE`** for drained 3-node A/B benchmarking (`HALOMESH_DSPINE2_BATCH_SAVE=0` vs `1`)

## What this change does

`cand-c-v7` adds an opt-in multi-run batching path (`dspine2_save_predecessor_batch`) behind `HALOMESH_DSPINE2_BATCH_SAVE` (default `0`, off). When enabled (`1`), concurrent decode and verification runs in `forward_execute` pack their committed DSpine2 predecessor windows into chunks of up to 128 rows, collapsing per-run `aux_hidden_fusion` and 3-stage Hybrid Own-SWA BF16 GEMMs and RDMA AllReduces from `2 * S` collectives and `6 * S` weight passes down to `2` collectives and `6` weight passes per chunk (an 8x cut at `S = 8`). When disabled (`0` or unset), all three call sites execute the unchanged `cand-c-v4b` per-run loop.

## Changes and why

| Area / file | What changed (`+583/-14`) | Why |
|---|---|---|
| `kernels/runtime/src/dspine2_save_batch.hpp` (new, +246) | Strict allowlist env parser (`parse_bool_flag`), workspace-bounded chunk sizer (`max_chunk_rows`), window planner (`plan_save_windows`), chunk slicer (`next_chunk`), and SWA offset helper (`swa_slice_elem_offset`). | Keeps window planning, contiguity detection, and overflow/capacity checks pure, testable on CPU, and allocation-free. |
| `kernels/runtime/src/dspine2.cpp` (+265) | Adds `dspine2_save_predecessor_batch` with fast delegation to `dspine2_save_predecessor` when `win_count == 1`, contiguous fast path + gapped slice path, and exact per-slice ring/prefix/tail updates. | Eliminates redundant `aux_hidden_fusion` + Own-SWA weight reads and RDMA collectives across concurrent streams without altering solo behavior. |
| `kernels/runtime/src/forward.cpp` (+73/-14) | Wires `dspine2_save_predecessor_batch` at all 3 call sites (`dspine2_pre_save` at L2889, deferred `!prefill` `spec_verify` at L3211/L3242, post-emit `!dspine2_pre_save` at L3295) when `e.dspine2_batch_save` is true. | Defers `spec_verify` decode predecessor saves to end of the verify loop so multi-stream partial-accept runs batch together while keeping `BATCH_SAVE=0` identical to `cand-c-v4b`. |
| `kernels/runtime/src/engine.cpp` (+5) | Parses `HALOMESH_DSPINE2_BATCH_SAVE` fail-closed in `runtime_options` (L1092) and hashes `e.dspine2_batch_save` into `fabric_readiness_signature` (L1128). | Guarantees all 3 ranks agree on batch-save mode at fabric startup and fail closed on invalid env values or rank skew. |
| `kernels/runtime/src/runtime_internal.hpp` (+8) | Adds `Engine::dspine2_batch_save = false`, `Dspine2SaveRequest`, and `dspine2_save_predecessor_batch` declaration. | Connects options and batch save API across translation units with default-off safety. |

Notable side effects:
- Default `HALOMESH_DSPINE2_BATCH_SAVE=0` (or unset) preserves byte-equivalent control flow with `cand-c-v4b`.
- All 3 ranks must set the same `HALOMESH_DSPINE2_BATCH_SAVE` value; any mismatch fails `engine_connect_fabric` at the readiness barrier with `HM_ENGINE_E_PROTOCOL` (`engine.cpp:1319`).
- Zero C ABI changes; drop-in compatible with `halomesh-control-plane-cand-c-v3d`.

## Verdict

**`APPROVE`** for drained 3-node A/B benchmarking (`HALOMESH_DSPINE2_BATCH_SAVE=0` vs `1` paired with `halomesh-control-plane-cand-c-v3d`). Zero blocking defects were found across artifact integrity, patch algebra, ABI, ISA hygiene, workspace bounds, contiguous/gapped indexing, RDMA slot lifetimes, rank lockstep, prefix capture, `lane_b` isolation, tenant isolation, or host tests (10/10 ctest binaries + 1,791/1,791 checks under GCC `-Werror` and Clang ASan+UBSan + 2,000 independent adversarial fuzz trials). Two non-blocking hardening items are recorded under Should Fix for future cleanup before merging to `main`.

## Blocking

None.

## Should fix (non-blocking for drained 3-node A/B benchmark)

1. **`kernels/runtime/src/dspine2.cpp:1325-1337`: Make `max_chunk_rows` inputs structurally rank-invariant.**
   - *Failure scenario:* `dspine2_save_predecessor_batch` passes rank-local `aux_rank_local` (`352` on ranks 0/1, `320` on rank 2) and `max_swa_cols` (`1728` on ranks 0/1, `1664` on rank 2) into `max_chunk_rows(limits)`. Today this is completely safe because `kTmpBf16Bytes = 64 MiB` yields `bf16_rows = 876` (ranks 0/1) vs `879` (rank 2), both far above `swa_tmp_rows = kWindow = 128`, so every rank computes `max_rows = 128`. However, if `kTmpBf16Bytes` or `kWindow` were ever tuned such that `bf16_rows < swa_tmp_rows` (verified via independent test at `tmp_bf16_bytes = 9,770,000`, where ranks 0/1 return `127` and rank 2 returns `128`), rank 2 would choose fewer chunks and fewer RDMA collectives, hanging the cluster.
   - *Suggested fix:* Pass rank-invariant upper bounds `kDspine2AuxRank` (1024) and `uint32_t(kHidden)` (5120) into `SaveBatchLimits` for `max_chunk_rows` (still gives `bf16_rows = 780 >> 128`, so `max_rows` remains `128` while eliminating any future rank-divergence hazard).

2. **`kernels/runtime/src/dspine2.cpp:1250-1301` (minor perf nit): Short-circuit solo capture-free requests before zeroing stack arrays.**
   - *Failure scenario:* On solo decode (`S = 1`, `requests.size() == 1`, `captures.size == 0`) with `HALOMESH_DSPINE2_BATCH_SAVE=1`, `dspine2_save_predecessor_batch` zero-initializes ~20 KiB of stack storage (`descs`, `cap_flat`, `win_plan`) before `win_plan.win_count == 1u` delegates to `dspine2_save_predecessor`. The cost is tiny (~0.3 us in L1), so it does not block benchmarking.
   - *Suggested fix:* Check `if (requests.size() == 1u && requests[0].seq && requests[0].seq->captures.size == 0u)` up front (after validating `req.count` / bounds or delegating directly) so `S = 1` avoids zeroing the scratch arrays.

## Nits

None. The delta has zero compiler warnings under GCC 16 `-Wall -Wextra -Wpedantic -Werror` and Clang 23 `-Wall -Wextra -Wpedantic -Werror`, zero debug prints, zero dead paths, and zero `perf_redflag_scan` / `ml_redflag_scan` hits.

## Checklist Verification Evidence

### 1. Integrity, Patch Algebra, Scope & ABI

- **Pinned artifacts verified (`START == END == PINNED`):**
  - `runtime/libhalomesh_runtime.so` (mode `0555`): `81eb041062aabf4719e2463c2e596b96ba8a6546d788d228fb2ad492d6931dc7`
  - `kernel/libhalomesh_kernels.so` (mode `0555`, byte-identical to `cand-c-v4b` via `cmp -s`): `eda081b98a1a75d136a3a0656983d693fea617e08c13589f4f006d2058f81606`
  - `cand_c_v7_delta_vs_cand_c_v4b.patch`: `57f8ad178128f2c16eaab2b5fb398cfd72cc5cd3cda08c59606fab204665372a`
  - `cand_c_v7_overlay_vs_b8.patch`: `73cab0c370c2a97593b250ddb19adc90d9b210bb2efe09ffb7a82dcd3ed2500c`
  - `test_dspine2_save_batch.cpp`: `ee80f835ec39ab3d5c7cccf9a116fce5b6de55c6e02af7708c30cafc04a6f64f`
  - `sha256sum -c artifacts.sha256`: 5/5 `OK`.
  - `sha256sum -c sources.sha256` against `cand-c-v7-cross/src`: 458/458 `OK`. (The 459th file in `src/` is `kernels/build/libhalomesh_kernels.a`, verified byte-identical to `cand-c-v4b-cross/kernel/libhalomesh_kernels.a` via `cmp -s`.)
- **Patch algebra verified in isolated `/tmp` trees:**
  - `cand-c-v4b-cross/src + cand_c_v7_delta_vs_cand_c_v4b.patch` == `db0143ab + cand_c_v7_overlay_vs_b8.patch` (`diff -rq -x .git` empty).
  - Both equal `cand-c-v7-cross/src` excluding `kernels/build/libhalomesh_kernels.a` (`diff -rq -x .git -x build` empty).
- **Scope & zero drift vs `cand-c-v4b`:**
  - `control-plane/`: zero drift (`OK`).
  - `kernels/hip/`: zero drift (`OK`).
  - `kernels/include/`: zero drift (`OK`).
  - `kernels/transport/`: zero drift (`OK`).
  - Delta touches ONLY 5 files under `kernels/runtime/src/`: `dspine2.cpp`, `dspine2_save_batch.hpp`, `engine.cpp`, `forward.cpp`, `runtime_internal.hpp` (`+583/-14`).
- **C ABI (`nm -D`) vs `cand-c-v4b`:**
  - Exact match: 22/22 defined exported `hm_engine_*` dynamic symbols (`diff -u` empty) and identical undefined dynamic symbol set (`diff -u` empty). Safe to pair with `halomesh-control-plane-cand-c-v3d`.

### 2. ISA Audit & Binary Hygiene

- **ISA audit (`audit_isa.py -v gfx1151` on `/tmp` copy of `libhalomesh_runtime.so`):**
  - Exit code `0`: `gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 1065, 'images': 7, 'wmma': 2104, 'bpermute': 5028, 'bfi': 2375}`.
  - Zero `hipLaunchCooperativeKernel` calls introduced.
- **Dynamic linkage (`ldd` & `readelf -d`):**
  - Identical `NEEDED` libraries vs `cand-c-v4b` (`libamdhip64.so.7`, `libibverbs.so.1`, `libcrypto.so.4`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`, `ld-linux-x86-64.so.2`), `SONAME=libhalomesh_runtime.so`, zero `RPATH`/`RUNPATH`.
- **Privacy, secrets & red-flag scans:**
  - Regex scan on delta, `dspine2_save_batch.hpp`, and `test_dspine2_save_batch.cpp`: zero personal paths, private IPs, secrets, keys, or cooperative kernel launches (`CLEAN`).
  - `ops/check_privacy.py` on all 5 touched runtime source files + test: 0 hits (exit 0).
  - `strings` scan on `libhalomesh_runtime.so` for personal `/home/` path: 0 hits (matches `cand-c-v4b`).
  - `performance/scripts/perf_redflag_scan.py`: 0 hits.
  - `integrity/scripts/ml_redflag_scan.py`: 0 hits.

### 3. Deep Correctness, Concurrency, Memory Safety & Security Audit

- **Workspace bounds (`workspace.cpp` vs `dspine2.cpp` & `dspine2_save_batch.hpp`):**
  - `e.tmp_bf16` (`workspace.cpp:85`, `64 MiB`): slices `aux_cat (4H) + l40_normed (H) + a_lat (R) + g_lat (R) + fused_out (H) + x_in (H) + x_slice (<= max_swa_cols)` = `(7 * 5120 + 2 * R + max_swa_cols) * 2` B/row. At TP=3 (`R <= 352, max_swa_cols <= 1728`), 128 rows require `9.34 MiB` (`bf16_rows = 876` on ranks 0/1, `879` on rank 2); even unsharded (`R = 1024, max_swa_cols = 5120`), 128 rows require `10.50 MiB` (`bf16_rows = 780`), all far under `64 MiB`. Every slice pointer is >= 64-byte aligned (exceeds `hm::aligned` 16-byte requirement).
  - `e.tmp_f32` (`workspace.cpp:84`, `32 MiB`): `max(5120, 3 * 512) * 4 = 20,480` B/row -> 128 rows = `2.50 MiB` (`f32_rows = 1638`).
  - `e.attn_out_x` (`workspace.cpp:52`, `kMaxRows * 5120 * 2`): bounded by `attn_out_rows = 8192 >> 128`.
  - `e.dspine2_swa_tmp` (`workspace.cpp:144`, `3 * kWindow * kKVDim * 2`): bounded by `swa_tmp_rows = kWindow = 128`, which is the active bottleneck in `max_chunk_rows`, so `total_n <= 128` always and `e.dspine2_swa_tmp` can never overflow.
  - RDMA `OutputReduction` (`runtime_internal.hpp:143`, `kRdmaMaxPayload = 80 MiB`, `kChunkElems = 20,971,520`): Stage A (`total_n * 5120 <= 655,360` elems = `2.50 MiB`) and Stage B (`3 * total_n * 512 <= 196,608` elems = `768 KiB`) both fit cleanly inside one descriptor, with payload bytes divisible by 64 (`total_n * 20480` and `total_n * 6144`), satisfying `hm_rdma_shard_bounds` and `HM_RDMA_MODE_PREFILL_RS_BF16_AG` even-byte shard divisibility for every `total_n in [1..128]`.
  - Capacity bounds: `kMaxSaveRequests = HM_STEP_MAX_SLOTS = 256`, `kMaxSaveWindows = 320 = 256 tails + 64 max 128-row captures in 8192 rows`, `kMaxChunkSlices = 320`; overflow fails closed with `HM_ENGINE_E_CAPACITY`.
- **Contiguous vs gapped (`spec_verify` partial accept) indexing:**
  - `next_chunk` (`dspine2_save_batch.hpp:225`) clears `contiguous` on any slice where `slice_first != prev.win_first + prev.win_n`.
  - Contiguous chunks read `e.main_hidden + first_row * 4H` and `e.x_norm + first_row * H` directly; gapped chunks loop over `chunk.slices` and pack into `aux_cat + dst_off * 4H`, `l40_normed + dst_off * H`, and `fused_out + dst_off * H`.
  - Stage B SWA scatter indexes `swa_all + swa_slice_elem_offset(stage, total_n, sl.dst_off, kKVDim)` matching `[3, total_n, kKVDim]` layout, reads `e.row_pos_dev + sl.win_first`, selects `target_win_base` from `e.prefix_data(w.prefix_id)` or `e.window_ring[s.slot]`, writes `e.dfly_window[(s.slot * 3 + stage)]`, and on `sl.is_win_end` copies `fused_out[sl.dst_off + sl.win_n - 1]` to `hidden_dst` (with `sl.win_n >= 1` guaranteed).
- **`record_consumed(e)` lifetime & RDMA rank consistency:**
  - Stage A calls `record_consumed(e)` (`dspine2.cpp:1408`) after all `add_bf16` reads of `delta` complete and before Stage B `OutputReduction::begin`.
  - Stage B calls `record_consumed(e)` (`dspine2.cpp:1494`) once after all `dspine2_swa_residual_scatter` kernels finish reading `swa_all`, including on error `break` inside the slice loop, while preserving the original error status `st`.
  - All 3 ranks share identical `StepPlan`, `runs`, `yoco`, `valid_rows`, `captures`, `win_plan`, and `max_rows = 128` (and agree on `dspine2_batch_save` via `fabric_readiness_signature`). Neither `e.pipe` nor `e.cp_capture()` can be active at any call site (both end inside `target_layers`).
- **Call sites, prefix capture, `lane_b`, and ordering:**
  - Call site 1 (`forward.cpp:2889`, `dspine2_pre_save` when `plan.spec_verify == true`): saves only `kind != 0` (`prefill`) before `capture_prefix` (`L2942`). Call site 2 (`forward.cpp:3211,3242`, `plan.spec_verify == true`): queues only `!prefill` (`kind == 0`) decode runs, runs `dspine2_save_predecessor_batch` after all rollbacks (`window_restore_span`) and `HeadProjection` / `verify` reads finish, and before `finish()` -> `propose_batch` (`L3251`). No slot can be saved twice or miss `hidden_dst`/`dfly_prev_*` before `finish()`.
  - `HeadProjection::load` / `verify` never mutate `e.main_hidden`, `e.x_norm`, `e.row_pos_dev`, or `e.dfly_topk_save`; `valid_spec_batch` enforces distinct `seq_id` per slot so `window_restore_span` rollbacks are disjoint across runs.
  - Call site 3 (`forward.cpp:3295`, `!plan.spec_verify`): runs after token emission (keeping `aux_hidden_fusion` + Own-SWA off the Token-0 TTFT path) and before `cache_prefill` clears `seq.captures.size = 0` (`L3329`).
  - `lane_b` (`engine.cpp:657`, `forward.cpp:1943`): `lane_b` only executes `target_stage()` during `dual_prefill()` and never calls `forward_execute` or `dspine2_save_predecessor*`. Omitting `b.dspine2_batch_save` matches `dspine2_k` and `dspine2_min_cum_prob`.
- **Security audit coverage (quick review of touched entry points):**
  - Entry points audited: `HALOMESH_DSPINE2_BATCH_SAVE` env var (`engine.cpp:1092`), `Dspine2SaveRequest` span (`dspine2.cpp:1250`), `fabric_readiness_signature` (`engine.cpp:1128`), and 3 `forward_execute` call sites (`forward.cpp:2889, 3211, 3295`) = 6/6 reviewed.
  - Tenant isolation: all ring/prefix/hidden accesses remain strictly indexed by `s.slot` and validated `w.prefix_id < kPrefixSlots`; all scratch buffers (`tmp_bf16`, `tmp_f32`, `attn_out_x`, `dspine2_swa_tmp`) remain inside `e.ws` and are zeroed on strict scope revocation (`prefix.cpp:470-560`).
- **Lossless integrity note for A/B benchmark:**
  - `dspine2_save_predecessor_batch` writes ONLY DSpine2 drafter state (`dfly_window`, `dfly_prev_*`, drafter prefix cache), never target model weights, KV cache, logits, or sampler. Target greedy and `temp > 0` sampled verification remain 100% lossless.
  - Note for the A/B run: batching pushes `total_n` above `dense.hip:698`'s `m <= 16` row-dot to WMMA threshold (e.g., `S = 8, M = 5 -> total_n = 40`) and `swa_wkv`'s AllReduce above `bf16_mode`'s `16384`-element threshold at `total_n >= 11`. Log target parity (greedy + `temp > 0`), `E[accept]`, cold/warm/queued TTFT, solo+concurrent decode tok/s, and prefill tok/s across `BATCH_SAVE=0` vs `1`.

### 4. Independent Host Tests (CPU 1, Zero GPU Access, Zero Writes to Artifact Dir)

| Test | Compiler / Mode | Result |
|---|---|---|
| `runtime_tests` (copied to `/tmp`, `ROCR_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1`) | Release cross-built binary | PASS (`runtime_tests: all checks passed`) |
| 9 vision ctest binaries (`test_vision_dpp_v2`, `test_vision_v1b`, `test_vision_paired`, `test_vision_fused_independent`, `test_vision_lifecycle`, `test_vision_eviction`, `test_vision_dispatch`, `vision_pod13_integration`, `vision_exact`) | Release cross-built binaries (copied to `/tmp`, GPU hidden) | PASS (9/9, total 10/10 ctest binaries passed) |
| `test_dspine2_save_batch.cpp` | GCC 16.2.1 `-std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror` | PASS (0 warnings, `1791 checks, 0 failures`) |
| `test_dspine2_save_batch.cpp` | Clang 23.1.8 `-std=c++20 -O1 -g -fsanitize=address,undefined -Werror` (`detect_leaks=1:halt_on_error=1`) | PASS (0 warnings, 0 sanitizer errors, `1791 checks, 0 failures`) |
| Independent adversarial + fuzz harness (exact 320/321 boundary, `UINT32_MAX` overflow/edge, `max_rows > kMaxChunkSlices`, TP=3 rank-divergence threshold check, 2,000 random multi-run/gapped/capture/split schedules) | Clang 23.1.8 ASan+LSan+UBSan `-Werror` | PASS (`2000 fuzz trials, 122361 chunks, 2614904 rows`) |

## Teardown & Verification Proof

- `/tmp/rev-candc7-a` removed: `TMP_ABSENT_OK`.
- End pinned SHA256s and `0555` modes match start and pinned values 5/5 (`artifacts.sha256` 5/5 `OK`).
[Local workflow details omitted.]
- Report written strictly to untracked `work/review-candc7-a/REPORT.md` inside this worktree.
