[Local workflow details omitted.]

## Executive Verdict

- **(a) Isolated `halomesh_kernel_bench --v16b-check` on `framework-3`: `APPROVE`**
  - `halomesh_kernel_bench` (`306292c96258821e9dd62c3e415f586be155cdae8ce6dd0c6bb215cf1c3ec236`, mode `0555`) exercises only `kernels/hip/` (`index_513_shortlist_kernel` + `hm_index_iu8_with_maxima` + `hm_select_tiled_with_maxima` + `bench_v16.hpp`) and does not run the Rust control plane or RDMA runtime. Provenance, `gfx1151` ISA (`27` VGPRs, `51` SGPRs, `44,120` B LDS, wave32, `0` spills, `0` scratch, `0` FP64), binary hygiene, mathematical lossless equivalence, and GCC/Clang/ASan-UBSan host tests all pass cleanly.
- **(b) Drained 3-node Flagship Candidate C v3 A/B benchmarking: `BLOCK`**
  - All C++/HIP components in `libhalomesh_runtime.so` and `libhalomesh_kernels.{a,so}` (all 5 `cand-b-v3` fixes, `A19` pure+hybrid backoff with `std::min(granted, live_cap)`, `LH-A15` C++ `hm_engine_get_parked_state` + `vision.cpp` + `wipe_images_vec`, and `LD-DEC9` `index_513_shortlist_kernel`), plus Rust `A16` rolling `SessionHasher` and Rust `LH-A15` multimodal parked-session reuse, are solid and pass review.
  - **Blocker:** Rust `A23` adaptive 400K prefill chunking (`control-plane/src/ffi.rs` + `control-plane/src/scheduler.rs`) contains **3 Level-4 proven blocking defects** that deterministically abort `>= 409,600`-token mixed-batch cold requests with HTTP 500 (`BackendError::Rejected("mixed prefill cannot meet decode or progress deadline")` / `"mixed prefill exceeded decode or progress deadline"`) under `EmaState::default()`, under measured 3-node `gfx1151` latencies, across solo-to-mixed prefill or queue-wait transitions (`> 250 ms`), and on final-chunk completion (`max_tokens = 1`) by overwriting `Some(Ok(FinishReason::Length))` with `Some(Err(...))`.
  - **Good news for fast unblock:** All 4 cross-built `gfx1151` C++/HIP binaries have zero blocking defects. Fixing `A23` in Rust (`control-plane/src/{ffi.rs,scheduler.rs}`) and adding the `http.rs` disconnect discard guard does not invalidate the `gfx1151` C++/HIP cross-build.

---

## What This Change Does

Candidate C v3 stacks five optimizations onto approved Candidate B v3 (`f123df9f...`) over base commit `db0143abed1c91c5c69f984f0cd69f7df934949d` (`b8`):

| Area / files | What changed | Why | Audit status |
|---|---|---|---|
| `kernels/hip/{index.hip,selection.hpp}`, `kernels/tests/test_index_513.cpp`, `kernels/CMakeLists.txt` | Adds single-CTA 513-block `index_513_shortlist_kernel` dispatched for `n > 131072 \|\| (n > 40960 && m >= 2)` plus 375-line host model test | Cuts 400K/524K index selection time losslessly (`6.40x-6.95x` claimed on silicon) | **PASS** (2 minor hardening notes) |
| `kernels/runtime/src/{dspine2.cpp,spec.cpp,runtime_internal.hpp}`, `kernels/runtime/tests/test_runtime.cpp` | Extends `A19` rejection backoff to pure suffix (`plan_drafts` + `SeqState::draft_cap`) and hybrid suffix extension (`dspine2_hybrid_suffix_extend` + `resolve_drafts` `std::min(granted, live_cap)`) while keeping all 5 `cand-b-v3` fixes intact | Stops false-suffix draft storms at high concurrency without violating live `max_tokens` or 576-row / 16-row budgets | **PASS** |
| `kernels/runtime/{include/halomesh_runtime.h,runtime.map,src/engine.cpp,src/vision.cpp,src/runtime_internal.hpp}` | Adds rank-0 `hm_engine_get_parked_state` ABI, stores `vision_key`/`policy`/`n_llm_{h,w}` on `ImageStore` across staged/cached/fresh vision paths, scrubs new fields in `wipe_images_vec` and `~ImageStore` | Supplies verified expanded history coordinates and cryptographic image identity for multimodal parked-session reuse | **PASS** |
| `control-plane/src/{ffi.rs,http.rs,scheduler.rs}` (`A16` + `LH-A15`) | Reuses verified `SessionHasher` on parked resume (`A16`), adds multimodal `409,600 -> 33` parked-session reuse with fail-closed dual-hash/runtime checks, zeroizing `Drop`, and post-failure `DiscardSession` (`LH-A15`) | Avoids re-hashing 400K prefix tokens and avoids re-prefilling 400K multimodal history on tool returns | **PASS** (1 medium disconnect-during-armor hardening note) |
| `control-plane/src/{ffi.rs,scheduler.rs}` (`A23`) | Adds `DecodeWindow` + `MixedBudget` adaptive chunking for `>= 409,600`-token cold prefills in mixed batches, plus Turn-2 `progress_at` capture | Protects decode floor and short tool-return TTFT during 400K mixed prefills | **BLOCK** (3 Level-4 proven blocking defects) |

---

## Blocking Findings (Must Fix Before 3-Node Benchmarking)

### Blocking #1 (CRITICAL): `A23` `MixedBudget::grant` hard-aborts `>= 409,600` cold mixed prefills under `EmaState::default()`, measured 3-node `gfx1151` latencies, DSpine2 multi-token decode steps, and `step_budget = 250 ms`

- **Location:** `control-plane/src/ffi.rs:4067-4090`, `control-plane/src/ffi.rs:88-89, 2541-2548`, `control-plane/src/scheduler.rs:652-655, 738-789`
- **Failure scenario:**
  `MixedBudget::grant` hard-codes `FLOOR = 400`, `WINDOW = 10s`, `MIXED_FIXED_US = 2_000`, and `MIXED_GAP = 250 ms`, and rejects with `None` whenever:
  1. `minimum * 400 + extra * 2 > 10_000 ms`, where `minimum = decode + 2 ms + (n + 16) * row` (requires `minimum <= 25.0 ms`, and `< 24.5 ms` while `tool_reserved == true`, while assuming 1 token per decode step), OR
  2. `minimum + min(cost(512), self.step) > 250 ms`.

  When `adaptive_chunk` returns `None`, `run_mixed_batch` (`ffi.rs:4085`) does **not** fall back to `budget_chunk` or a pure decode step. Instead, it immediately aborts the user's request with HTTP 500 (`BackendError::Rejected("mixed prefill cannot meet decode or progress deadline")`).

  This kills 400K mixed-batch requests in four realistic production conditions:
  - **Cold start / default EMA (`REPRO_1A`):** `EmaState::default()` initializes `decode_step_us = 70_400` (`70.4 ms`) and `prefill_us_per_tok = 1_390` (`1.39 ms/tok`). Even at `n = 1`, `minimum = 96.03 ms` (`minimum * 400 = 38,412 ms > 10,000 ms`), so every 400K mixed request dies on step 0 until ~20+ fast decode steps AND ~20+ prefill steps decay both EMAs.
  - **Measured 3-node `gfx1151` latencies (`REPRO_1B`):** `PERF_LEDGER.md` reports `1,563-1,625 tok/s` cold 40K-45K prefill (`615-640 us/tok`, practical 3x `gfx1151` ceiling `~417 us/tok`) and `53.9 tok/s` solo cold decode (`18.6 ms/step`). At `decode = 18.6 ms`, `row = 615 us/tok`, `n = 2`, `minimum = 31.67 ms` (`* 400 = 12,668 ms > 10,000 ms`) -> immediate HTTP 500.
  - **DSpine2 speculative decode steps (`REPRO_1C`):** `ema.decode_step_us` measures wall time per step, not per token. A DSpine2 step taking `30 ms` while emitting 4 tokens (`133 tok/s/stream`, 3.3x above the 40 tok/s floor) still fails `minimum * 400 > 10,000 ms` -> immediate HTTP 500.
  - **Tool-reserve math trap at `step_budget = 250 ms` (`REPRO_1D`):** Even at fast `decode = 10 ms`, `row = 450 us/tok` (`2,222 tok/s`), `n = 2`, `cost(512) = 243.3 ms`, `minimum = 20.1 ms`, so `minimum + tool = 263.4 ms > MIXED_GAP (250 ms)` -> immediate HTTP 500.

  Existing `A23` unit tests missed all four conditions because every test manually overwrote `worker.ema` to `decode_step_us: 10_000` (or `16_000`) and `prefill_us_per_tok: 250` (`4,000 tok/s`).
- **Verification (Level 4):** Confirmed by executing `review_a23_repro_all_four_blockers` in a temporary `/tmp` copy of the Candidate C v3 control plane (`REPRO_1A_DEFAULT_EMA_KILL=CONFIRMED`, `REPRO_1B_STRIX_HALO_EMA_KILL=CONFIRMED`, `REPRO_1C_DSPINE2_30MS_STEP_KILL=CONFIRMED`, `REPRO_1D_TOOL_RESERVE_250MS_KILL=CONFIRMED`).
- **Suggested fix:** Treat `MixedBudget` as a **soft adaptive chunk sizer**, never a request kill switch. When `adaptive_chunk` returns `None`, fall back cleanly to `budget_chunk` (or yield a pure decode step when decode slack is temporarily exhausted while `age < MIXED_GAP`, then advance `cold` with `HM_MIXED_PREFILL_CHUNK_MIN` so neither decodes starve nor 400K requests abort). Also cap `tool` at `MIXED_GAP.saturating_sub(minimum)` inside `MixedBudget::grant`, and track EMA `tokens_per_decode_step` when comparing against `FLOOR / WINDOW`.

### Blocking #2 (HIGH): Stale `progress_at` across `run_prefill_batch` and `JobQueue` wait immediately kills 400K cold requests on transition to mixed batch

- **Location:** `control-plane/src/ffi.rs:3731, 4003, 4277-4455`
- **Failure scenario:**
  `ActiveSeq.progress_at` is initialized to `lease.admitted_at` (recorded at HTTP submission before `JobQueue` wait, prefix attachment, or vision staging) and is **never updated** in `run_prefill_batch`.
  1. If a 400K cold request starts solo (`has_decode == false`, non-YOCO, e.g., multimodal or alongside another prefill) and runs in `run_prefill_batch` for `> 250 ms`, `prefill_offset` advances while `progress_at` stays frozen at `admitted_at`. As soon as a second request enters decode (`has_decode` flips `false -> true`), the very first `run_mixed_batch` computes `age = now - progress_at > 250 ms`, `MIXED_GAP.saturating_sub(age) == 0`, `adaptive_chunk` returns `None`, and the 400K request is aborted.
  2. Similarly, if a 400K cold request waits `> 250 ms` in `JobQueue` (behind YOCO prefill, `pending_cancels`, or `max_batch_seqs`) before `admit_pending` pops it, it enters its first `run_mixed_batch` with `age > 250 ms` and is aborted before prefilling a single token.
- **Verification (Level 4):** Confirmed in `review_a23_repro_all_four_blockers` (`REPRO_2_SOLO_TO_MIXED_STALE_PROGRESS_AT_KILL=CONFIRMED`), using the artificially fast `10 ms` / `250 us` test EMA.
- **Suggested fix:** Update `active[chosen].progress_at = Instant::now()` at the end of `run_prefill_batch`, and refresh `progress_at` on `admit_pending` / transition into mixed mode (using `admitted_at` only as a tie-breaker for `oldest_cold`, not as a hard 250 ms kill deadline).

### Blocking #3 (HIGH): Post-step deadline kill switch aborts healthy 400K requests mid-flight on any single `> 250 ms` spike / `< 40 tok/s` dip and overwrites completed `Some(Ok(FinishReason::Length))`

- **Location:** `control-plane/src/ffi.rs:4235-4272`
- **Failure scenario:**
  1. After `call_engine_step` succeeds and `apply_track` runs, lines `4266-4272` execute:
     ```rust
     if let Some(cold) = cold
         && !on_time
         && !matches!(active[cold].terminal, Some(Err(_)))
     {
         active[cold].terminal = Some(Err(BackendError::Rejected(
             "mixed prefill exceeded decode or progress deadline".to_owned(),
         )));
     }
     ```
     If `active[cold]` just completed its final prefill chunk (`last == true`), emitted its token to the client sink (`max_tokens == 1`), and set `active[cold].terminal = Some(Ok(FinishReason::Length))`, a single `> 250 ms` step (or any decoder recording `!on_time`) overwrites `Some(Ok(...))` with `Some(Err(BackendError::Rejected(...)))`.
  2. During a multi-minute 400K mixed prefill, any single `251 ms` RDMA/OS jitter spike, any decoder dipping to `39.9 tok/s` over 10 seconds, or 2+ concurrent 400K cold requests alternating chunks across the 250 ms gap destroys the 400K request instead of reducing the next chunk size.
- **Verification (Level 4):** Confirmed in `review_a23_repro_all_four_blockers` (`REPRO_3_OVERWRITE_OK_WITH_ERR=CONFIRMED`): `active[0].prefill_done == true`, `active[0].count == 1`, and `active[0].terminal` was overwritten with `Some(Err(BackendError::Rejected("mixed prefill exceeded decode or progress deadline")))`.
- **Suggested fix:** Remove the post-step hard abort on `active[cold]`. Log/record a metric on deadline overrun and let `DecodeWindow::slack` + EMA updates shrink subsequent chunks naturally. Never overwrite an already-set `Some(Ok(_))` terminal result.

---

## Should-Fix / Defense-in-Depth Findings (Non-Blocking for `--v16b-check`)

1. **Medium (`control-plane/src/http.rs:1577-1581, 1299-1333`): Client disconnect before `armor_gate` completes leaves an unvetted Turn-1 session parked.**
   - Failure scenario: The engine worker parks a finished sequence in `worker.parked` as soon as GPU generation finishes, before HTTP `parser`/`validate_parsed_calls`/`armor_gate` runs. `cand-c-v3` rightly added `discard_session()` on parser/validation/armor error paths, improving over `cand-b-v3`. However, if a streaming client drops the SSE connection before `finalize()` finishes `armor_gate`, `SseState::drop` only sets `self.cancel = true` and never calls `self.discard_session()`. Likewise, if a non-streaming client disconnects while `armor_gate(...).await` is pending, the cancelled future drops without calling `discard_session()`. Because `SessionKey`, `scope_hash`, `owner_key_id`, `armor_enabled`, and full `state_hash` still isolate tenants, this is not a cross-tenant leak, but the same tenant could resume an unvetted Turn-1 output if it disconnects mid-Armor.
   - Suggested fix: In `SseState::drop`, call `if !self.finalized { self.discard_session(); }`. In non-streaming `chat_completions`, wrap `discard_session` in a small RAII drop guard armed after backend completion and disarmed once `armor_gate` returns `Ok(())`.

2. **Low (`kernels/hip/index.hip:764-797`): Corrupted all-zero `peaks` with `eff > 0` bypasses the dense fallback.**
   - Failure scenario: `if (eff > 0 && short_count > 0) { if (sh.short_blocks[short_count - 1] == pin) { ... } } else { row_pos = -1; local_done = true; }`. If an external caller ever passed `eff > 0` with corrupted all-zero `peaks` (`short_count == 0`), it would take the `else` branch and return all `-1` without falling back to the dense scan. Unreachable from `hm_index_iu8_with_maxima`, which always writes `UINT32_MAX` to `pin` when `eff > 0`.
   - Suggested fix: Rewrite as `if (eff == 0) { row_pos = -1; local_done = true; } else if (short_count > 0 && sh.short_blocks[short_count - 1] == pin) { ... }`.

3. **Low (`kernels/hip/index.hip:694`): `index_513_shortlist_kernel` is outside anonymous `namespace {`, exporting `_Z26index_513_shortlist_kernel...` from `libhalomesh_kernels.so`.**
   - Observation: All other kernels in `index.hip` sit inside `namespace {` (closed at line 585). `libhalomesh_runtime.so` hides the symbol via `runtime.map` (strictly 22 `hm_engine_*` exports), but `libhalomesh_kernels.so` exports `_Z26index_513_shortlist_kernelPKfjPKjS2_PiPhPjS5_j` (`D`). Not a crash or privacy issue (and keeps the clean un-namespaced kernel name in `audit_isa.py`), worth aligning if `libhalomesh_kernels.so` adds a version script.

---

## Stage 4 Audit Evidence

### 1. Provenance, Hashes, Permissions, and Patch Composition

All 7 pinned artifacts were hashed at the start and end of the audit. Every digest and permission matched identically:

| Artifact | Perms | Bytes | Start & End SHA-256 | Match |
|---|---:|---:|---|---|
| `cand_b_v3_overlay_vs_b8.patch` | `0644` | `647,200` | `f123df9fb7d0553d46c9a8251b65ab6769c0fc70ed70e3c6e1a45e2077bec9ef` | EXACT |
| `cand_c_v3_delta_vs_cand_b_v3.patch` | `0644` | `242,694` | `1861523d112bdc13e3bf69562a83f32e87c581e43586deec364c06cd3dc2c06c` | EXACT |
| `cand_c_v3_overlay_vs_b8.patch` | `0644` | `876,290` | `150897e0f8c8f53ea03a64b00eeb107d4e9462ba912ca1bdfff5eebc3c8c2e37` | EXACT |
| `runtime/libhalomesh_runtime.so` | `0555` | `14,270,256` | `6747278f55ab05b144fd6e95b3b2b8dd0e3dec9fb5ab2eee327994029d4a97b8` | EXACT |
| `kernel/libhalomesh_kernels.a` | `0555` | `11,562,720` | `9e08d9758570fb381c576821fe67d96cb9d222ff7f8640bc56e3d48f602ed924` | EXACT |
| `kernel/libhalomesh_kernels.so` | `0555` | `11,276,424` | `fc07ad6de585f6eca88ff15efbe968592b200d6a35d7c146dedbfcb11115cb07` | EXACT |
| `kernel/halomesh_kernel_bench` | `0555` | `11,933,640` | `306292c96258821e9dd62c3e415f586be155cdae8ce6dd0c6bb215cf1c3ec236` | EXACT |

- Base commit `db0143abed1c91c5c69f984f0cd69f7df934949d` verified present in `/workspace/HaloMesh-dspine2` (clean working tree at start and end).
- Forward and reverse `git apply --check -C3 --whitespace=error` passed for `cand_b_v3` on `b8`, `cand_c_v3_delta` on `b8 + cand_b_v3`, and `cand_c_v3_overlay` on `b8`.
- `diff -ruN --exclude=.git` and full mode/size tree listing confirmed `(b8 + cand_b_v3 + cand_c_v3_delta) == (b8 + cand_c_v3_overlay)` byte-for-byte with identical permissions (`git write-tree` = `09a18ab58dd097c340b909b6123a48c03a0a051c`, matching `lab/cand-c-v3/REPORT.md`).
- `cand-c-v3-cross/overlay.patch` matched `lab/cand-c-v3/cand_c_v3_overlay_vs_b8.patch` (`cmp -s`), `artifacts.sha256` passed `sha256sum -c`, and `sources.sha256` matched `434/434` entries against both `$CROSS/src` and the reconstructed overlay (with zero extra files in `$CROSS/src`).
- Cross-build logs (`kernel-build.log`, `transport-build.log`, `runtime-build.log`): `0` compiler warnings, `inherited-flags.txt` empty, CTest passed `15/15` kernel, `3/3` transport, and `10/10` runtime tests.

### 2. ISA & Binary Hygiene (`gfx1151`)

Re-ran `PATH="/usr/lib64/rocm/llvm/bin:/opt/rocm/bin:$PATH" python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py -v gfx1151` pinned to CPU 0:

| Binary | Exit | Kernels | Images | Wave / Spills / Scratch / FP64 | `index_513_shortlist_kernel` |
|---|---:|---:|---:|---|---|
| `libhalomesh_runtime.so` | `0` | `1065` | `7` | `gfx1151 wave32`, `0` spills, `0` scratch, `0` FP64 | `27` VGPRs (`<= 32`), `51` SGPRs, `44120` B LDS, `0` spills, `0` scratch, `0` FP64 |
| `libhalomesh_kernels.so` | `0` | `829` | `6` | `gfx1151 wave32`, `0` spills, `0` scratch, `0` FP64 | `27` VGPRs (`<= 32`), `51` SGPRs, `44120` B LDS, `0` spills, `0` scratch, `0` FP64 |
| `halomesh_kernel_bench` | `0` | `840` | `7` | `gfx1151 wave32`, `0` spills, `0` scratch, `0` FP64 | `27` VGPRs (`<= 32`), `51` SGPRs, `44120` B LDS, `0` spills, `0` scratch, `0` FP64 |

- `ldd` and `readelf -d`: zero `RPATH` or `RUNPATH`, standard system libraries only (`libamdhip64.so.7`, `libibverbs.so.1`, `libcrypto.so.4`, `libstdc++`, `libc`, etc.).
- `nm -D --defined-only`: `libhalomesh_runtime.so` exports exactly `22` `hm_engine_*` symbols (including `hm_engine_get_parked_state`); `halomesh_kernel_bench` exports `0` dynamic symbols; `libhalomesh_kernels.so` exports `63` symbols (6 `__hip_cuid_*`, 56 `hm_*`, and `_Z26index_513_shortlist_kernel...`).
- `strings -a` across all 4 binaries (`.so`, `.a`, bench): `0` hits for `/home/`, `/Users/`, username, emails, private IPs, Tailscale/hostnames, secret prefixes, `/tmp/`, `HaloMesh-DSpine`, or `cand-c-v3`. `.debug_str` / `.debug_line_str` contain only standard glibc CRT `atexit.c` metadata.

### 3. Deep Code Audit Summary Across All 15 Delta Files

- **`kernels/hip/index.hip` + `selection.hpp` + `test_index_513.cpp` + `CMakeLists.txt`:**
  - Verified wave32 compile-time guard (`#error "index.hip requires wave32"`), `sizeof(ShortlistShared) == 44120u` `static_assert`, by-value `Cutoff` return from `shortlist_cutoff` (no terminal `sh.state` WAR race), exact 1-to-1 ascending index mapping across all 8 waves (`i = (wave * items + j) * 32 + lane`), and no 16-bit packed overflow in `wave_winners` (`8 * 2048 = 16384 < 65536`).
  - Mathematically verified exact lossless equivalence of the 513-block shortlist: any token in the true top-512 outside the top-513 blocks would have at least 512 distinct non-pinned blocks beating its block (and thus at least 512 distinct tokens strictly beating it in canonical order), contradiction. Ascending order of `sel_id` -> `short_blocks` -> `cand_key` preserves bit-identical canonical tie-breaking.
  - Verified all 3 output modes (`both`, `block_ids`, `blocks`), exact dispatch guard `n > 131072u || (n > 40960u && m >= 2u)`, reachable vs unreachable nonfinite handling, `len > n` rejection, and zero interference with `LH-A06` `index_chunk_step` (`forward.cpp:608`).
- **`kernels/runtime/src/{dspine2.cpp,spec.cpp,runtime_internal.hpp,engine.cpp,vision.cpp}` + `halomesh_runtime.h` + `runtime.map` + `test_runtime.cpp`:**
  - Verified all 5 Candidate B v3 (`LN-REV-CANDB2`) fixes remain intact: (1) 576-row global budget (`kSpecBatchRows - base`), (2) live caller `slot_max_allowed` including tightened `std::min(granted, live_cap)` on the backed-off branch (`spec.cpp:1288`), (3) 18-row `use_cyclic_spec_verify` + `RowDecision local_dec[6]`, (4) unified `run_drafts_budgeted` shared 16-row hybrid budget across offer steps and greedy/sampled subgroups, and (5) total `active_streams` Dinkelbach scaling.
  - Verified `A19` pure + hybrid backoff is lossless and rank-deterministic (`s->observe` runs identically on all 3 ranks; `HybridAgree` checks `ext_lens` + FNV digest over inline RDMA).
  - Verified `hm_engine_get_parked_state` ABI struct sizes/layouts (`64 B` / `40 B`) match Rust `#[repr(C)]` field-for-field, `step_mu` locking, rank-0 and `fabric_fatal` fail-closed guards, `dims_ok` overflow-safe bounds check, `vision.cpp` key/dim capture across staged/cached/fresh paths, `forward.cpp:2348` clearing `s->finished = false` on resumed prefill, and `explicit_bzero` scrubbing in `wipe_images_vec` and `~ImageStore`.
- **`control-plane/src/{ffi.rs,http.rs,scheduler.rs}`:**
  - `A16` rolling `SessionHasher`: verified tenant isolation (`SessionKey` uses authenticated `auth.user_id`, never `target_user`; `parked_matches` enforces non-zero matching `scope_hash`, `owner_key_id`, `armor_enabled`, and full BLAKE3 prefix digest); verified `hasher.hash()` does not mutate `blake3::Hasher` before extending `[hasher.len()..]` and fresh fallback creates a clean `SessionHasher::new(request.scope_hash)`.
  - `LH-A15` multimodal parked reuse: verified dual BLAKE3 + SHA-256 + `meta_digest` + `vision_key` + `token_pos` + `expanded_extra` + `history_end` + live `hm_engine_get_parked_state` checks; verified Turn-2/Turn-N cursor math (`slot.pos = prefix_tokens + expanded_extra + offset`, `gen_start = input_len + expanded_extra`, `relative_index = event.index - emitted_base`), zeroizing `Drop` on `ParkedImageMeta`/`ParkedSeq`, `Arc<AdmissionLease>` refcount preservation across `.clone()`, and `JobQueue::pop_matching` blocking new admissions while `DiscardSession` is queued.
  - `A23` adaptive 400K prefill chunking: **FAILED** (see Blocking Findings #1, #2, #3 above).

### 4. Offline Verification & Red-Flag Scans (Pinned to CPU 0)

- `cargo fmt --check`: `FMT_OK` (exit 0).
- `cargo clippy --offline --all-targets -- -D warnings`: `CLIPPY_OK` (exit 0, 0 warnings).
- `cargo test --offline --lib`: `105 passed; 0 failed; 0 ignored` (exit 0).
- `kernels/tests/test_index_513.cpp` (GCC 16.2.1 `-O2`, Clang 23.1.8 `-O2`, Clang 23.1.8 ASan/UBSan): all 3 passed (`SUMMARY combos=30 shortlist_combos=23 baseline_combos=7 rows=770 mode_checks=2310 nonfinite_cases=60 invalid_cases=30`).
- `perf_redflag_scan.py --files cand_c_v3_delta_vs_cand_b_v3.patch`: 18 hits (2 HIGH, 16 CHECK), all accounted for:
  - `SLEEP_OR_SPIN` (line 2872): **Justified** (unit test waiting past 20 ms parked-session TTL).
  - `CACHED_RESULT` (line 4267) and `LOCK` (lines 143, 4543): **False positive** (pre-existing context lines).
  - `LOCK` (lines 1708, 1749, 1753, 3267, 3298, 3378, 3397): **Justified** (unit-test fixtures/sync).
  - `LOCK` (line 5091, `hm_engine_get_parked_state`): **Justified** (park/resume boundary only, off decode hot path).
  - `ATOMIC_OR_VOLATILE` (lines 4745, 4848, 4874): **Justified** (LDS-only per-wave histogram `atomicAdd` and shared `bad` `atomicCAS` in `index_513_shortlist_kernel`; zero global atomics).
  - `LOGGING_IN_PATH` (lines 5561, 5599, 5938): **False positive / Justified** (test binaries only).
- `ml_redflag_scan.py --files cand_c_v3_delta_vs_cand_b_v3.patch`: 14 CHECK hits, 0 HIGH (all **Justified** `seed: None` test fixtures or **False positive** SplitMix / top-k radix `rank` cap).
- `find_litter.py` on reconstructed `cand-b-v3 -> cand-c-v3` diff: `Total candidates: 0`.
- Privacy/PII/secret/dash scan across all added lines of both patches: `ZERO_HITS`.

### 5. Security Audit Coverage

- **Audit depth:** Pre-deploy code & security review covering all 15 files in `cand_c_v3_delta_vs_cand_b_v3.patch` and all callers/boundaries touched (`chat_completions` streaming + non-streaming, `SseState`, `JobQueue`, `EngineWorker`, `hm_engine_get_parked_state`, `vision_embed`, `index_513_shortlist_kernel`, `plan_drafts`, `resolve_drafts`, `dspine2_hybrid_suffix_extend`).
- **Trust boundaries verified:** HTTP principal (`auth.user_id`, `auth.key_id`, `armor_enabled`) -> `SessionKey` -> `ParkedSeq` -> `hm_engine_get_parked_state` (`scope_hash`, `vision_key`) -> multi-rank RDMA `HybridAgree` / `cyclic_verify_exchange`.
- **Not verified here:** Live GPU execution (`--v16b-check` and 3-node 4D silicon A/B parity/throughput), `revocation_purge_contract` integration test (requires `HALOMESH_TOKENIZER_PATH`), and Lean/Anneal proof checks (no `control-plane/core/` files were modified in the delta).

---

## Cleanup Verification

- Temporary extract and repro workspace `/tmp/review-candc3-a-Gtrs9o`: deleted and verified absent (`TMP_CLEAN=OK`, `NO_LEFTOVER_TMP`).
- `/workspace/HaloMesh-dspine2` and study directories: strictly untouched (all 7 end SHA-256 digests match start digests).
- Worktree status: only `./work/review-candc3-a/REPORT.md` written.

---

## Action Queue (In Exact Order)

1. **Run isolated `halomesh_kernel_bench --v16b-check` on `framework-3` (APPROVED now, unblocked):**
   - Nothing blocks this; `halomesh_kernel_bench` (`306292c9...`) passed all provenance, ISA, binary hygiene, and host checks.
2. **Fix the 3 `A23` blocking defects in `control-plane/src/{ffi.rs,scheduler.rs}` (plus the `http.rs` disconnect-during-armor `discard_session()` guard) in a Candidate C v4 Rust-only delta:**
   - Remove the hard `BackendError::Rejected` kill switches in `run_mixed_batch` (`ffi.rs:4085, 4266-4272`), fall back to `budget_chunk` / pure decode yield when slack is tight, refresh `progress_at` in `run_prefill_batch`, and cap `tool` at `MIXED_GAP.saturating_sub(minimum)` in `MixedBudget::grant`.
   - Add regression tests covering `EmaState::default()`, Strix Halo `18.6 ms` / `615 us` EMA, `30 ms` DSpine2 steps, solo-to-mixed transition, and `max_tokens = 1` final-chunk completion.
   - **No C++/HIP rebuild needed:** all 4 `gfx1151` binaries in `cand-c-v3-cross` stay valid and byte-identical unless optional minor `index.hip` cleanups are folded in.
3. **Re-verify Rust checks (`cargo fmt`, `cargo clippy`, `cargo test`) and re-run Stage 4 sign-off on the Candidate C v4 delta** before draining the 3-node cluster for Flagship A/B benchmarking. Blocked on step 2.
