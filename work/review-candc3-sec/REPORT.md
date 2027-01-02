# Stage 4 Independent Pre-Deploy Security & Correctness Review
## Reviewer B (independent review) - Candidate C v3 (`LH-DEC15`) on Candidate B v3 (`b8` = `db0143ab`)

**Verdict: APPROVE**

No CRITICAL/HIGH security, tenant-isolation, bounds, protocol, or parity defect found.
All pinned artifacts verified start-to-end, zero-fuzz forward/reverse apply + byte-identical
reconstruction, `gfx1151` ISA audit passes (27 VGPRs / 44,120 B LDS on `index_513_shortlist_kernel`),
offline Rust `105/105`, and GCC/Clang/ASan `test_index_513` all pass.

---

## 1. Artifact Integrity (START == END, 0555 perms)

| Artifact | SHA-256 (start == end) | Perm |
|---|---|---|
| `lab/cand-b-v3/cand_b_v3_overlay_vs_b8.patch` | `f123df9fb7d0553d46c9a8251b65ab6769c0fc70ed70e3c6e1a45e2077bec9ef` | 0644 |
| `lab/cand-c-v3/cand_c_v3_delta_vs_cand_b_v3.patch` | `1861523d112bdc13e3bf69562a83f32e87c581e43586deec364c06cd3dc2c06c` | 0644 |
| `lab/cand-c-v3/cand_c_v3_overlay_vs_b8.patch` | `150897e0f8c8f53ea03a64b00eeb107d4e9462ba912ca1bdfff5eebc3c8c2e37` | 0644 |
| `cross/runtime/libhalomesh_runtime.so` | `6747278f55ab05b144fd6e95b3b2b8dd0e3dec9fb5ab2eee327994029d4a97b8` | 0555 |
| `cross/kernel/libhalomesh_kernels.a` | `9e08d9758570fb381c576821fe67d96cb9d222ff7f8640bc56e3d48f602ed924` | 0555 |
| `cross/kernel/libhalomesh_kernels.so` | `fc07ad6de585f6eca88ff15efbe968592b200d6a35d7c146dedbfcb11115cb07` | 0555 |
| `cross/kernel/halomesh_kernel_bench` | `306292c96258821e9dd62c3e415f586be155cdae8ce6dd0c6bb215cf1c3ec236` | 0555 |

- Base commit verified `db0143abed1c91c5c69f984f0cd69f7df934949d`; `/workspace/HaloMesh-dspine2` git status completely empty before and after review.
- Reconstructed fresh trees in `/tmp`: `b8` -> `cand-b` (overlay) -> `cand-c-delta` (+delta); separate `b8` -> `cand-c-overlay` (+overlay).
  - `diff -ruN` between `cand-c-delta` and `cand-c-overlay`: **byte-identical** (`TREE_EQ_DELTA_OVERLAY=OK`).
  - Forward `git apply --check -C3 --whitespace=error` and reverse `git apply --check -R -C3 --whitespace=error`: **all OK** (zero fuzz; also on `cand-b` overlay reverse). Both overlay and delta pass whitespace-error.
- `overlay.sha256` and `artifacts.sha256` in `cross/` verify; `overlay.patch` in `cross/` SHA-256 equals pinned overlay.
- `sources.sha256`: all 434 entries cover the 7 source roots (`armor audio control-plane kernels ocr ops verification`); `sha256sum -c` in `cross/` passes, and every entry matches the reconstructed `b8+overlay` tree byte-for-byte. (`cross/src` additionally has only those 7 roots; docs/tools/root files are tracked files not in manifest, identical in overlay tree.)

## 2. ISA Audit & Binary Hygiene (`gfx1151`)

`PATH=/usr/lib64/rocm/llvm/bin:/opt/rocm/bin:$PATH python3 kernels/tests/audit_isa.py -v gfx1151 <3 binaries>` exit 0:

- `runtime/libhalomesh_runtime.so`: 1065 kernels / 7 images, wave32, 0 spills, scratch, FP64 (`wmma 2104, bpermute 5028, bfi 2375`)
- `kernel/libhalomesh_kernels.so`: 829 kernels / 6 images, wave32, 0 spills, scratch, FP64 (`wmma 2020, bpermute 4530, bfi 1997`)
- `kernel/halomesh_kernel_bench`: 840 kernels / 7 images, wave32, 0 spills, scratch, FP64 (`wmma 2052, bpermute 4564, bfi 1997`)
- `index_513_shortlist_kernel` present in all 3 (3 instances): **27 VGPR, 51 SGPR, 44,120 B LDS**, wave32, no dynamic stack, 0 VGPR/SGPR spills, private seg 0, no FP64. Matches `static_assert(sizeof(ShortlistShared)==44120)`.
- `ldd`: expected libs only (`libamdhip64.so.7`, `libibverbs.so.1`, `libcrypto.so.4`, stdc++/m/gcc_s/c; runtime has no `/home` RPATH/RUNPATH). `strings` across 3 binaries + `.a`: **0 hits** for `/home/`, `user`, `/Users/`, `/mnt/`, `/tmp/`, `/build/`, `HaloMesh-DSpine`, worktree, email. `-ffile-prefix-map` worked.
- Cross-build logs (`kernel/runtime/transport-*.log`): 0 compiler warnings/errors. Cross `ctest` logs: kernel **15/15** (incl. `index_513`: `SUMMARY combos=30 shortlist_combos=23 baseline_combos=7 rows=770 mode_checks=2310 nonfinite_cases=60 invalid_cases=30`; `index`: 576 stable whole-bin cases), runtime **10/10** (`runtime_tests: all checks passed`), transport **3/3** (46.8M checks).

## 3. Code Audit (15 delta files)

### 3.1 `kernels/hip/index.hip` + `selection.hpp` (`LD-DEC9`)
- Dispatch guard `combined && (p.block_ids || p.blocks) && shortlist_selection(m,n)` where `shortlist_selection = n > 131072 || (n > 40960 && m >= 2)`; sits **inside `if (maxima)`** block, so null `maxima` can never reach `launch_shortlist` (`hm_select_tiled` falls to split pass). Validation already checks `m/n/scratch/alignment/overlaps(maxima,...)` for mask/block_ids/positions/logits/lengths/scratch.
- OOB bounds: `ShortlistShared` = 8192 bins + 2048 sel_key + 2048 sel_id + 513 short + 4104 cand + 1024 own + 32 totals + 16 state + 4 bad = 44,120 B. `sel_count <= 2048`, `short_count <= 513`, `cand_count = full_blocks*8 + last_span <= 512*8+8 = 4104`, `picked <= 512`, `row_blocks/row_mask/row_pos` padded over full extents. Wave scan (`start = wave*items*32 + lane`, j stride 32) covers `width` disjointly for width up to `HM_CONTEXT_MAX` (items≤4096).
- Cross-wave packing: low16 `above <= 2048` (block) / `<=512` (token) / `<=513` (short); high16 sum of per-wave `min(ties, rank) <= 8*2048 = 16384 < 65536`; `kept_before`/`seen` correct and tie order preserved ascending index → block_ids ascending sorted, positions ascending matching dense reference.
- WAR/sync: bins/own/state/totals reused only across `sync_lds()` barriers; `sh.bad` initialized by t0 before first barrier, set via `atomicCAS` and read only after `sync_lds()`/barrier; emit slots unique via ballot prefix.
- Peaks/bad semantics: pin block `(eff-1)/8` authorized `UINT32_MAX`; any other `UINT32_MAX` peak in selected top-2048 sets bad; pin token scan rejects nonfinite in reachable span; `short_blocks[short_count-1]==pin` check; else dense fallback with `full_key` rejecting reachable nonfinite and `reject` first-wins `atomicCAS(err,0,code)` (so `len>n` INVALID not overwritten by NONFINITE; matches host model). `eff==0`/`short_count==0` writes `-1` positions and 0 mask, block_ids UINT32_MAX.
- Host test model checks all 3 output modes (both/block_ids/mask), zeros/±0, -inf, ties, high blocks, NaN, pin NaN, len>n, partial, len0, boundary dispatch table.

### 3.2 Runtime C++ (`dspine2.cpp`, `spec.cpp`, `runtime_internal.hpp`, `engine.cpp`, `vision.cpp`, header/map)
- Cand B v3 fixes preserved: `kSpecBatchRows=576`, `kDecodeMetaOff=8192` + 4 static_asserts, `use_cyclic_spec_verify` ceiling 18 + `RowDecision local_dec[6]`, `run_drafts_budgeted` shared hybrid 16 / global room / `active_streams`, `slot_max_allowed` live `slot.sp.max_tokens`/ctx_rem. Delta touches only the expected merged hunks; all other lines byte-identical to approved Cand B v3.
- A19 merge:
  - `draft_cap`: probe_due computed once; suffix-hit backed-off returns 1 on probe else 0; learned path keeps `active > max_active -> 0` (test 3); solo `active<=1` unchanged 16.
  - `plan_drafts`: clears `pending_q_deterministic/suffix_hit` and `continue`s (quota stays 0) when suffix `cap==0`; probe offer=1; recovery full 16.
  - `resolve_drafts`: non-dspine2 returns `granted`; dspine2 non-backed-off `live_cap`; backed-off `min(granted, live_cap)` preserves live caller max_tokens enforcement (test 7e: lowered max_tokens rejects 3, accepts 2). `hybrid_reserved/global_room/base` unchanged.
  - `dspine2_hybrid_suffix_extend`: backed-off `max_ext=0` (no extension, k_ds=1 probe preserved); non-backed-off keeps min(suffix_limit, seq_room, caller_room, shared_room, 15-k_ds).
- `hm_engine_get_parked_state`: null-check + `*out_state={}` before lock; rank0/fabric check; `seq_lookup`; `images<=32`; scope = common nonzero image scope (any 0/mismatch -> 0), else `prefix.scope`; flags HAS_IMAGES/PREFIX_END/PRUNED_TARGET/FINISHED; `last_token` bounds-checked (`end>begin`, `(end-1)%capacity < tokens.size()`) before `at()`; `image_count>cap`/null out_images -> CAPACITY after filling state; `dst={}` per image; `encoded = img.encoded && has_vision_key && dims_ok` with uint64 dims check mirroring Rust `expanded_rows_for`; vision_key copied (zeroed when absent); catch(...).
- `ImageStore`/`wipe_images_vec`/image scrub: vision_key/has_vision_key/policy/scope/dims zeroed; `scrub_vision` resets `e.vision_stage={}` unless preserving unrelated strict-purge stage. `VisionStage.has_key` persisted only for active stage; `vision_embed` normal/hit/slice-resume (`!stage && active.cursor`) all populate dims/policy/key; unscoped images (`scope_hash==0`) stay `has_vision_key=false` -> Rust fails closed (no park).
- `runtime.map` exports `hm_engine_get_parked_state`; header declares + ABI asserts 64/40; Rust `repr(C)` asserts match. `hm_engine_set_seq_images_scoped` sorts by image_index (Rust enumerates images 0..n-1 in token-placeholder order).

### 3.3 Control-plane Rust (`ffi.rs`, `http.rs`, `scheduler.rs`)
- **A16 rolling hash**: `parked_matches` builds `SessionHasher::new(scope)` over `input_tokens[..prefix_len]` (streaming BLAKE3 == `session_state_hash` proved at 1/1023/1024/1025/409472/409600 boundaries), returns `Option<SessionHasher>`; `admit_pending` reuses it and extends `input_tokens[hasher.len() as usize..]`; `note_emitted` extends emitted tokens; mismatch path drops parked + orphan cancel and starts fresh hasher (no state leak test).
- **LH-A15 multimodal parked reuse**:
  - `capture_parked_multimodal`: requires get_state symbol, scope!=0, 1..=32 images, session hasher; exact `IMAGE_TOKEN_ID` positions vs image vector; validates runtime state scope/flags/no prefix_end/no pruned_target/image_count/next_image/emitted==base+count/processed+1==history_end/last_token_id/history_end<=1M; per-image `encoded==1`, scope, image_index, nonzero 32B vision_key, dims rows<=1024, blake3 == declared digest, sha256/meta digest stored; `total_len = input_len+count` checked_add + `expanded_extra == history_end`. On capture failure: if broken complete Ok; else PendingCancel with result Ok(result) delivered after cancel (job completion taken, no double-complete, lease released on drop).
  - `parked_matches`: key already (user,model,tokenizer,session_id); plus `scope_hash!=0 && ==`, `owner_key_id` (API key id from DispatchTicket gate), `armor_enabled`, `0 < prefix_len < len`, prefix hash; images: count, no image token in suffix, exact positions in prefix, per-image byte_len/blake3/sha256/meta(media_type,detail) match; checked `sum_expanded_extra == expanded_extra`, `prefix_len+sum_extra == history_end`, `input_len+sum_extra <=1M` and `+max_tokens <=1M`; `verify_parked_multimodal_runtime` re-queries live runtime and matches scope/flags/count/next/processed/history_end/emitted/last_token_id==input[prefix_len-1] and per-image encoded/scope/index/dims/policy/vision_key. Mixed image scopes -> C++ returns scope 0 -> rejected.
  - `expanded_extra` propagation: `gen_start = input_len.checked_add(expanded_extra)` + u32; `last_pos = prefix+extra-1`; prefill slot.pos `prefix+extra+offset` checked u32; rejection paths emit PendingCancel pos=prefix+extra-1; cancel/cleanup safe. All ParkedSeq/ParkedImageMeta have Drop/scrub (volatile zeroize digests/vision_key/state_hash + images cleared); discard/purge/TTL/eviction all drop -> scrub. Tests cover cross-tenant, k1/k2 key_id, revoked key, purge, TTL, armor mismatch, rewritten prefix, moved token, changed bytes/mime/detail, 2-image, 409,600->33 (`gen_start 409600`, `image_bind_calls==1`, `cache_hit 409295`, 33 forward rows).
- **A23 adaptive 400K chunking**: `DecodeWindow` bounded 400 entries, capacity reserve, step-gap reset, overflow-safe durations, tie/future replacement deadlines, slowest-stream `min`; `MixedBudget::grant` infeasibility checks (`minimum*400 + extra*2 <= 10s`, `minimum+tool <= 250ms`), div-by-zero guarded (`row==0`), `MIXED_GAP-tool` safe after feasibility, cap clamped `<=512` and `ring - n` (ring=8192), tail<16 allowed only when cap==remaining. `adaptive_chunk` min 16 except final tail, honours `prefill_chunk` & budget.cap; `run_mixed_batch` preferred short return only when cold has started; `progress_at` Turn-2 fix captured from new `AdmissionLease.admitted_at` before `job.lease = parked.lease.clone()`; on_time checks cold age <=250ms + per-decode `window.record`; failure sets terminal Rejected cleanly (no hang; next iteration legacy path, drain_terminals completes, decode_indices cleared). `pop_matching`/`wait_until_work_or_closed` honour controls queue (wakes on push_control notify).
- **DiscardSession**: QueueControl handled in worker loop (`discard_parked_key` removes parked, pushes orphan cancel, drops/scrubs); `pop_matching` returns None while controls pending; `take_all`/close clears; `http.rs` computes `session_key` once and calls discard on non-streaming parser/finish/validate/armor errors and streaming push/tail/finish/validate/armor/abort failures. Active-seq race closed because `SseState::fail` (or discard-before-fail) sets shared `cancel` true -> worker marks seq Cancelled (`terminal Err`), `should_park` path only parks `Ok(outcome)` so cancelled seq never parks; if already parked, control removes it (and orphan cancel). `should_park` now also checks `job.authorized()`. Purge/evict/discard/TTL all drop lease once.

### 3.4 Non-blocking notes
- `adaptive_chunk` intentionally rejects a cold seq if `request.prefill_chunk < min(remaining,16)`. Production scheduler `plan_ragged_batch` grants 256 for long prompts (chunk cap 512, quantum 256), so only synthetic sub-16 chunk configs hit fail-closed Rejected; tail `<16` allowed. This is documented behavior (test asserts prefill_chunk=15 -> None).
- `capture_parked_multimodal` failure turns a request into cancel-then-complete-Ok (result still delivered); scrub/lease accounting unnecessary-fallback only if runtime state inconsistent.

## 4. Local Host Verification (CPU 3 pinned: `nice -n 19 ionice -c 3 taskset -c 3`)

- Fresh `/tmp` Rust extract (`cargo 1.100.0`/`rustc 1.100.0`):
  - `cargo fmt --check`: **OK**
  - `cargo clippy --offline --all-targets -- -D warnings`: **rc=0**, zero warnings
  - `cargo test --offline --lib`: **105 passed; 0 failed; 0 ignored** (11.40s). Target tests all pass: 4 `ffi::tests::adaptive_*`, 4 `scheduler::tests::adaptive_*`, `multimodal_parked_return_preempts_409600_cold_in_mixed_batch`, `multimodal_parked_session_reuse_409600_and_invariants`, `parked_resume_reuses_rolling_session_hash_across_boundaries`, `parked_resume_fallbacks_hash_fresh_without_state_leak`.
- Fresh `/tmp` C++ extract `test_index_513.cpp` (`-std=c++20 -O2 -Wall -Wextra -Werror`):
  - GCC 16.2.1: `SUMMARY combos=30 shortlist_combos=23 baseline_combos=7 rows=770 mode_checks=2310 nonfinite_cases=60 invalid_cases=30`
  - Clang 23.1.8: identical summary
  - Clang 23.1.8 ASan/UBSan (`detect_leaks=1, halt_on_error=1`): identical summary, no sanitizer findings.
- Privacy scans: delta + overlay added lines 0 PII/secrets/email/em-dash/real-IP hits (only `127.0.0.1:0` test binds).

## 5. Containment / Litter
- `/workspace/HaloMesh-dspine2`: `git status --short` empty, HEAD `db0143ab...`.
- `/workspace/HaloMesh-DSpine-study-20261228/...`: read-only; `overlay.patch` hash unchanged; `artifacts.sha256`/`overlay.sha256` pass.
- Worktree `/home/user/.experiment/worktrees/...`: only `?? work/` (this report).
- All reviewer scratch under `/tmp/halomesh/review-candc3` deleted before exit. No ssh/scp/hipcc/GPU binary/hw-runs used.

**Final: APPROVE.**
