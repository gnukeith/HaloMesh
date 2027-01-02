# A15 Multimodal Tool-Return Parked-Session Reuse Fix

This report documents the host-tested implementation of Steps 1 and 2 from the A15 root-cause specification, stacked on Candidate A v2 over base commit `db0143abed1c91c5c69f984f0cd69f7df934949d`. It eliminates the `409,600 -> 33` row full-replay regression on image-bearing tool-calling turns while keeping tenant isolation, image identity binding, Armor rejection handling, context bounds, and purge/revoke scrubbing fail closed.

No `ssh`, `scp`, `hipcc`, GPU device, model weight, or cluster node access occurred. A `hipcc` build, GPU end-to-end parity/TTFT measurement, and independent review remain pending.

## Artifacts and SHA-256 Checksums

| File | SHA-256 | Notes |
|---|---|---|
| Base commit | `db0143abed1c91c5c69f984f0cd69f7df934949d` | Read-only archive extraction |
| Candidate A v2 overlay (`cand_a_v2_overlay_vs_b8.patch`) | `3fd287f12ba95630f7809ae304c1d7761888a71e80c0b2bbe0285eef551508ac` | Verified input checksum |
| `a15_reuse_delta_vs_cand_a_v2.patch` | `7c28f429c45d65b681835861d32db6236c4ffcc495743cb376474d6cd2633f35` | Zero-fuzz forward and reverse verified on `b8 + cand_a_v2` |
| `a15_reuse_overlay_vs_b8.patch` | `2b484565a9a31bf3b89756b7e29e1baf495be7464a69f8a4fadcc27f87b40986` | Zero-fuzz forward and reverse verified on `db0143ab` |

## Diffstat

Delta (`a15_reuse_delta_vs_cand_a_v2.patch`):

```text
 control-plane/src/ffi.rs                   | 2017 +++++++++++++++++++++++++++-
 control-plane/src/http.rs                  |   61 +-
 control-plane/src/scheduler.rs             |    4 +
 kernels/runtime/include/halomesh_runtime.h |   35 +
 kernels/runtime/runtime.map                |    1 +
 kernels/runtime/src/engine.cpp             |   72 +
 kernels/runtime/src/runtime_internal.hpp   |   11 +
 kernels/runtime/src/vision.cpp             |   34 +-
 8 files changed, 2183 insertions(+), 52 deletions(-)
```

Combined overlay (`a15_reuse_overlay_vs_b8.patch`):

```text
 32 files changed, 12371 insertions(+), 896 deletions(-)
```

The existing ABI version (`HM_ENGINE_ABI_VERSION == 3`, `HM_RUNTIME_ABI_VERSION == 3`), existing struct layouts (`hm_step_slot_t` 48 B, `hm_step_batch_t` 13560 B, `hm_runtime_image_t` 32 B, `hm_runtime_sample_params_t` 40 B), and the cross-node fabric readiness signature are unchanged. The new runtime symbol `hm_engine_get_parked_state` is additive and optional; if absent from an older shared library, multimodal turns are not parked and cancel cleanly on completion.

## Line-by-Line Invariant Proof (Post-Patch Coordinates)

### 1. Additive C ABI and Zero Decode Hot-Path Overhead
- `kernels/runtime/include/halomesh_runtime.h:26-30,60-90,163-167`: adds `HM_PARKED_FLAG_*`, fixed-size structs `hm_runtime_parked_image_t` (64 B, static-asserted) and `hm_runtime_parked_state_t` (40 B, static-asserted), and `hm_engine_get_parked_state`. No existing ABI struct size changes.
- `kernels/runtime/runtime.map:10`: exports `hm_engine_get_parked_state`.
- `kernels/runtime/src/runtime_internal.hpp:390-412,474-480`: extends `ImageStore` with `has_vision_key`, `vision_policy`, and `vision_key` (32 B), and `VisionStage` with `has_key`. `~ImageStore()` wipes `vision_key` via `explicit_bzero` and clears all scalar image metadata (`scope_hash`, `vision_policy`, `has_vision_key`, `encoded`, `n_llm_h`, `n_llm_w`, `n_vit_h`, `n_vit_w`, `n_llm`).
- `kernels/runtime/src/vision.cpp:907-916,930-938,966-980,1017-1033`: computes `vision_key` whenever `img.scope_hash != 0` (even if vision cache is disabled) and saves `n_llm_h`, `n_llm_w`, `vision_policy`, `vision_key`, and `has_vision_key` into `ImageStore` on cache hit, un-sliced encode completion, and sliced `vision_stage` handoff. `vision_embed` runs only for `kImageToken` during prefill, never during decode.
- `kernels/runtime/src/engine.cpp:127-140`: `wipe_images_vec` wipes `vision_key` and zeroes all scalar image metadata on cancel, purge, revoke, and teardown.
- `kernels/runtime/src/engine.cpp:2574-2639`: `hm_engine_get_parked_state` runs under `step_mu` with a `try/catch` boundary (no C++ exceptions across FFI), validates `eng`, `rank == 0`, `fabric_ready && !fabric_fatal`, `seq_lookup`, `images.size() <= 32`, consistent non-zero `scope_hash` across all bound images, and bounds-safe `last_token_id` lookup into `TokenHistory` (`s->history.end > s->history.begin` and `(end - 1) % TokenHistory::capacity < tokens.size()`). It sets `encoded = 1` only when `encoded && has_vision_key` and `n_llm_h * n_llm_w + n_llm_h + 2 <= 1024` with `n_llm == n_llm_h * n_llm_w`. It performs zero GPU syncs, zero allocations, zero logs, and is never called on the per-token decode path.

### 2. Tenant, API Key, Revocation, and Scrubbing Isolation
- `control-plane/src/ffi.rs:1395-1397,2455-2485,3197-3215`: records `owner_key_id` (from `DispatchGate`) and `armor_enabled` on `ParkedSeq`, and rechecks `seq.job.authorized()` in `drain_terminals` before parking so a key revoked mid-flight is never parked.
- `control-plane/src/ffi.rs:2366-2372,2417-2492`: replaces raw string metadata storage in `ParkedImageMeta` with a fixed-size domain-separated `meta_digest` (BLAKE3 over `"hm-parked-image-meta-v1"`, `media_type`, and `Option<detail>`), and adds `scrub()`/`Drop` using `write_volatile` + `SeqCst` compiler fence on `ParkedImageMeta` and `ParkedSeq`.
- `control-plane/src/ffi.rs:2844-2874`: TTL expiry, user purge, session discard, mismatch removal, LRU eviction, and shutdown all drop the full `ParkedSeq` (triggering `Drop` zeroization of `state_hash`, every image digest, and scalar metadata) before queuing `(seq_id, last_pos)` into `orphan_cancels`.

### 3. Two-Coordinate Alignment (`(logical_id, expanded_H)`) and Exact Image Binding
- `control-plane/src/ffi.rs:98-103,366-395,490-496,557-565,5012`: adds `HM_CONTEXT_MAX` (`1_048_576`), `HM_MAX_REQUEST_IMAGES` (`32`), `HM_VISION_MAX_EXPANDED_ROWS` (`1024`), `HM_PARKED_FLAG_*`, `HmRuntimeParkedImage`/`HmRuntimeParkedState` with compile-time size assertions (64 B and 40 B), and optional symbol loading of `hm_engine_get_parked_state`.
- `control-plane/src/ffi.rs:2398-2415`: `expanded_rows_for` and `sum_expanded_extra` compute `h * w + h + 2` (extra `h * w + h + 1`) with checked arithmetic and reject non-positive dimensions or expansions above `1024`.
- `control-plane/src/ffi.rs:2879-2976`: `capture_parked_multimodal` refuses to park unless `get_parked_state` exists, `scope_hash != 0`, `HM_PARKED_FLAG_HAS_IMAGES` is set, `HM_PARKED_FLAG_PREFIX_END` and `HM_PARKED_FLAG_PRUNED_TARGET` are clear, `image_count == request.images.len() == next_image`, `emitted > 0` matches `emitted_base + count`, `processed + 1 == history_end`, `last_token_id == seq.last_token_id`, `history_end <= HM_CONTEXT_MAX`, placeholder count matches image count, every image is `encoded == 1` with matching `scope_hash`, `image_index`, non-zero `vision_key`, verified `blake3(data) == req_img.digest`, and `total_len + sum(extra) == history_end`. On failure (when not broken), `park_seq` emits a `PendingCancel` instead of parking.
- `control-plane/src/ffi.rs:2977-3115`: `verify_parked_multimodal_runtime` and `parked_matches` require simultaneously:
  - exact non-zero `scope_hash`, `owner_key_id`, and `armor_enabled`;
  - strict logical extension (`0 < prefix_len < input_tokens.len()`) and exact `session_state_hash` over `input_tokens[..prefix_len]`;
  - for multimodal entries: identical image count, text-only suffix (zero `IMAGE_TOKEN_ID` in `input_tokens[prefix_len..]`), exact ordered placeholder token positions in `input_tokens[..prefix_len]`, exact `byte_len`, `blake3(data) == img.digest == expected.blake3_digest`, `sha256(data) == expected.sha256_digest`, and `image_meta_digest(media_type, detail) == expected.meta_digest`;
  - exact coordinate consistency (`sum_extra == parked.expanded_extra`, `prefix_len + sum_extra == parked.history_end`), `expanded_input_len` and `expanded_input_len + max_tokens` within `HM_CONTEXT_MAX` and `u32`;
  - live runtime re-check via `hm_engine_get_parked_state` confirming `processed + 1 == history_end == parked.history_end`, `emitted == parked.emitted_total`, `last_token_id == input_tokens[prefix_len - 1]`, `next_image == image_count`, no prefix/YOCO flags, and exact `scope_hash`/`image_index`/`n_llm_h`/`n_llm_w`/`policy`/`vision_key` for every image.
- `control-plane/src/ffi.rs:3447-3505`: on miss, drops and scrubs `parked`, queues `(seq_id, last_pos)` for cancellation, and fails closed with `Unavailable` if `get_parked_state` flipped `self.broken`. On hit, does not re-bind images, sets `expanded_extra`, computes `gen_start = input_len + expanded_extra` (checked `u32`, canceling the resumed sequence on overflow), and sets `last_pos = prefix_tokens + expanded_extra - 1` (`H - 1`).
- `control-plane/src/ffi.rs:4024-4042,4217-4235`: both `run_mixed_batch` and `run_prefill_batch` compute `slot.pos = prefix_tokens + expanded_extra + offset` with checked arithmetic so chunk 0 submits `slot.pos == H` (triggering the existing single-row pending-token replay at `engine.cpp:1663-1675,1710-1713` and cross-rank validation at `forward.cpp:2375,2415-2418`), and subsequent chunks submit `H + offset == processed`. Generic text prefix attach, YOCO pruning, and live-prefix deferral remain disabled for image-bearing turns. `cache_hit_tokens` and input slicing stay in logical ID coordinates.

### 4. Armor Approval vs Denial / Rejection Separation
- `control-plane/src/ffi.rs:1374,1419-1422,1542-1549,1580-1586,2869-2874,4411-4413,4735-4739,5252-5255`: adds `QueueControl::DiscardSession { key }` and `Backend::discard_parked_session`. `push_control` does not increment `blocked_users` for `DiscardSession`, so unrelated requests are never blocked. `JobQueue::pop_matching` returns `None` whenever `!state.controls.is_empty()` under the queue lock, closing the race where a follow-up request could slip past a queued `DiscardSession` or `PurgeUser` and reuse a denied parked sequence.
- `control-plane/src/scheduler.rs:839-841`: forwards `discard_parked_session`.
- `control-plane/src/http.rs:1129,1299-1333,1514,1575,1612,1655-1662,1780-1790,1836-1895`: discards the parked session on post-completion rejection paths (parser push error, parser finish error, tool-call validation error, `armor_gate` failure, and cancel/overflow during `finalize`) for both non-streaming and streaming handlers.
- Rewritten assistant turns mismatch `session_state_hash`, and `armor_enabled` flips mismatch `parked.armor_enabled`, both failing closed to cold prefill with cancellation and digest scrubbing.

Note: full copy-on-write candidate vs immutable parent rollback with durable turn IDs (Step 3 of A15) is outside this Steps 1 and 2 patch. On denial, this patch discards and cancels the parked session so a denied branch cannot be replayed, forcing a safe cold prefill on the next clean turn.

## Verification Results (Host Only, Pinned to CPU 8)

All commands were executed with `nice -n 19 ionice -c 3 taskset -c 8` inside a temporary extract of `db0143ab + cand_a_v2` (removed before exit):

1. `cargo fmt --check`: passed (exit 0).
2. `cargo clippy --offline --all-targets -- -D warnings`: passed (exit 0, 0 warnings).
3. `cargo test --offline --lib`: `test result: ok. 94 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.42s`.
   New unit test `ffi::tests::multimodal_parked_session_reuse_409600_and_invariants` covers:
   - (a) `409,600`-scale single-image tool return (`P = 409,176`, `16x16` image `E = 273`, `G = 119`, `H = 409,568`, `S = 32`, `max_tokens = 128`): reuses `seq_id = 1`, zero image re-bind, `slot.pos = 409,568`, `token_count = 32`, `33` forward rows (1 pending + 32 suffix), `cache_hit_tokens = 409,295`; multi-turn Turn 2 to Turn 3 (`slot.pos = 409,605`, `11` forward rows); two-image distinct grids (`16x16` + `8x12`, `E = 273 + 105 = 378`, `H = 1,404`, `5` forward rows); concurrent mixed-batch chunked resume (two 16-token chunks at `slot.pos = 339` and `355`, `17 + 16 = 33` forward rows).
   - (b) Changed image bytes, tampered `ImageRecord.digest`, changed `media_type`, changed `detail`, new image in tool-return suffix, and moved placeholder token all miss, cancel `seq_id = 1`, and run cold as `seq_id = 2` (and tampered digest refuses to park `seq_id = 2`).
   - (c) Cross-tenant `user_id`/`scope_hash`, same-user different `key_id`, revoked API key (`BackendError::KeyRevoked`), post-purge (`try_purge_sessions` cancels and invokes `hm_engine_revoke_scope`), TTL expiry, and `scrub()` zeroization of all digest and scalar fields.
   - (d) `armor_enabled` mismatch, rewritten assistant branch, and `discard_parked_session` after simulated denial (verifying `!queue.is_blocked(7)` and cold restart on `seq_id = 2` with `seq_id = 1` canceled).
   - (e) `expanded_rows_for` boundaries, `processed + 1 != history_end`, `history_end` drift, `last_token_id` mismatch, `next_image < image_count`, `prefix_end` and `pruned_target` flags, `vision_key` drift, missing `hm_engine_get_parked_state` symbol, `scope_hash == 0`, and `HM_CONTEXT_MAX` overflow.
4. `gcc -std=c11 -Wall -Wextra -Werror -fsyntax-only` and `g++ -std=c++20 -Wall -Wextra -Werror -fsyntax-only` on `kernels/runtime/include/halomesh_runtime.h`: `HEADER_OK`.
5. `g++ -std=c++20 -D__HIP_PLATFORM_AMD__ -Wall -Wextra -fsyntax-only` on `kernels/runtime/src/vision.cpp` and `kernels/runtime/src/engine.cpp`: `CPP_SYNTAX_OK` (0 errors, 0 warnings).
6. Zero-fuzz patch verification via `patch -p1 --fuzz=0 --batch` (forward and `-R` reverse): `OVERLAY_FWD_OK`, `OVERLAY_REV_OK`, `DELTA_FWD_OK`, `DELTA_REV_OK`.
7. Not run / blocked on host: `cargo test --offline --test revocation_purge_contract` failed at test setup because `HALOMESH_TOKENIZER_PATH` was unset (published `tokenizer.json` was intentionally not accessed in this offline run).

## Security, Red-Flag, and Litter Audits

- `performance` red-flag scan (`perf_redflag_scan.py`): 6 hits (1 HIGH, 5 CHECK):
  - `SLEEP_OR_SPIN` HIGH (`ffi.rs:9475`, `std::thread::sleep(Duration::from_millis(40))`): **Justified** (TTL-expiry unit test waiting past a 20 ms `Instant::now()` TTL without adding a test clock seam to production code).
  - 4 `LOCK` CHECK hits (`ffi.rs:9870,9901,9981,10000`): **Justified** (test-only `Condvar` handshake in `MixedMock` for deterministic mixed-batch verification on a single pinned CPU).
  - 1 `LOCK` CHECK hit (`engine.cpp:2581`, `std::lock_guard<std::mutex> lk(eng->step_mu)`): **Justified** (inside `hm_engine_get_parked_state`, called only at multimodal park/resume boundaries, never in the decode hot path).
- `integrity` red-flag scan (`ml_redflag_scan.py`): 2 CHECK hits (`ffi.rs:9020,9958`, `seed: None`): **Justified** (test request fixtures only).
- `cleanup` litter scan (`find_litter.py`): 0 candidates.
- PII/em-dash scan across both patches and this report: clean (0 em-dashes, 0 `/home/<user>/` paths, 0 private IPs, 0 `framework-*` hostnames, 0 user handles).

## Remaining Gates Before Any Cluster Deployment

1. `hipcc` cross-compile build of `kernels/runtime` targeting the cluster GPU architecture and runtime C++ tests.
2. Independent review.
3. Hardware verification across all four dimensions: TTFT (cold, warm-prefix, and queued under decode load), decode tok/s (solo, concurrent aggregate, slowest-stream floor, ITL p99), cold prefill tok/s across lengths, and exact greedy plus positive-temperature lossless parity against native baseline weights.
4. Optional Step 3 follow-up (if immutable parent retention across Armor denials and durable turn/call idempotency is required) and Step 4 follow-up (if host CPU request parsing/tokenization exceeds the return latency budget).
