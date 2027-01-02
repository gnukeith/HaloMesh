# HALO-23 Track C Wave-2b Analysis — Non-blocking `publish_checkpoint`, Track C hooks, 475 ms budget, incremental tokenization

**Baseline:** commit `9a46ae25` (`chore: reference-host completion-receipt baseline over e8c43d42 snapshot`) in the shared HaloMesh git repo. This commit is HALO-13's `d6ec9e81` (installed `e8c43d42` snapshot + delivery analyzer) plus `reference-host/completion-receipt.patch` (the actual reference-host control-plane baseline: `receipt.rs`, `DispatchGate`, etc.), matching HALO-14's private baseline copy `~/.local/share/halomesh/work/HALO-14/baseline/reference-host` for `control-plane/` and `kernels/`. It is NOT pruned HEAD `b57436c5`. All line citations below are against `9a46ae25` unless marked "new".

## 1. Non-blocking `publish_checkpoint` (PATCH 1, standalone on 9a46ae25)

### 1.1 Old critical-path behavior (citations)

- Both HTTP branches build `tokens_for_task = plan.tokens.clone()` and `image_digests = plan.image_hashes.clone()` (`http.rs:1274-1275`, `1499-1500`), then in `on_complete` call synchronous `publish_checkpoint` **before** `drop(lease)` / `leader.finish` / `tx.send` / `ring.finish` (`http.rs:1284-1304` non-streaming, `http.rs:1510-1534` streaming).
- `publish_checkpoint` locks the global `PrefixCache` mutex, re-checks `keys.dispatch_gate(auth, owner)` under the lock, then loops up to 9 attempts calling `insert_checkpoint_with_images`; on `QuotaExceeded`/`Budget` it calls `evict_lru_for(owner)` (`http.rs:559-593`; eviction `prefix.rs:1096-1123`).
- `insert_checkpoint_with_images` (`prefix.rs:710-850`) preflights every 128-token page block in parent order (cloning each block into a `PageKey`, hashing 128 tokens, probing `page_index`) at `prefix.rs:749-778`, **before** computing `delta` (`prefix.rs:780-782`) and calling `reserve_bytes` (`prefix.rs:788`; quota check `prefix.rs:623-656`). At 409.6k tokens this is 3,200 page blocks even when quota will later reject.
- The completion callback runs on the engine worker thread: `Scheduler::submit_async_with_prefix_hints` wraps the HTTP `on_complete` in the backend driver (`scheduler.rs:1190-1195`), and `EngineWorker::drain_terminals` / `complete_job` invoke it on the worker thread (`ffi.rs:2862-2900`, `1460-1470`). A slow publish therefore also stalls engine-worker completion/next steps.
- `uses_live_prefix_cache` is true on the installed baseline because the runtime exports `hm_engine_attach_prefix_ex` (`ffi.rs:4293-4296`, `4606-4616`; engine `engine.cpp:2416-2452`), yet the gateway still publishes software checkpoints synchronously.

### 1.2 New design (PATCH 1)

New module `control-plane/src/checkpoint_publish.rs`:

- `PublishJob` owns `auth: AuthContext`, `owner`, `model_id`, `tok_hash`, `tokens: Vec<u32>`, `image_digests: Vec<[u8; 32]>`.
- `CheckpointPublisher::new(cache, keys, capacity=64)` spawns one named background worker (`halomesh-checkpoint-publisher`) over a bounded `std::sync::mpsc::sync_channel(64)`.
- `try_publish(job)` is O(1), locks only the tiny publisher handle mutex (never the prefix-cache mutex), and uses `SyncSender::try_send`. On `Full`/`Disconnected`/closed it increments `dropped` and returns `false`; dropping a checkpoint is cache-only and cannot affect response/arithmetic exactness.
- The worker (`publish_now`) locks the cache, **re-checks `keys.dispatch_gate(&job.auth, job.owner)` under the cache lock**, and calls `insert_checkpoint_with_images` (which re-checks `is_purge_pending(owner)` at `prefix.rs:718-720`) with the same `QuotaExceeded`/`Budget` → `evict_lru_for(owner)` 8-retry loop as the old path. Revocation/purge serializes on the same cache mutex; a completed revoke makes `dispatch_gate` false, and a pending purge makes `insert_checkpoint_with_images` return `AccessDenied`. No resurrection path.
- Counters: `queued`, `published`, `dropped`, `rejected`, `quota_rejected`, `last_publish_ns`, `max_publish_ns`. `wait_idle(timeout)` supports deterministic tests/shutdown checks. `close()`/`Drop` sets `closed`, closes the channel, clears pending, and lets the worker finish the in-flight job and exit (queued jobs discarded; bounded shutdown, no unbounded drain, no lock leak).
- `AppState` gains `publisher: Arc<CheckpointPublisher>` (created in `main.rs` and test constructors); `http.rs` `on_complete` now only calls `publisher.try_publish(PublishJob { ... })` before `drop(lease)`/`ring.finish` (new `http.rs` around the old lines 1284-1304 / 1510-1534). `checkpoint_publish_start_ns`/`end_ns` bracket this O(1) enqueue in PATCH 2; the 5 ms budget row now measures the enqueue, while 3,200-page preflight/copy/quota/eviction run off the critical path on the worker.
- Quota fast-fail in `prefix.rs::insert_checkpoint_with_images` (new block after the exact-reuse check and before the page preflight): if `kv_quota_admit(user_used, user_quota, global_kv_used, kv_limit, CHECKPOINT_BYTES)` is false, return `QuotaExceeded` immediately. Because `kv_quota_admit` is monotone in `delta` (`core/src/budget.rs:76-86`) and every exact delta is `>= CHECKPOINT_BYTES`, no admitted checkpoint can be missed; the caller's existing eviction loop still evicts and retries, and exact reuse of an existing checkpoint still succeeds before the quota check.
- Token clone removal: both branches `std::mem::take(&mut plan.tokens)` / `take(&mut plan.image_hashes)`, then one `scheduler_tokens = tokens_for_task.clone()` for the scheduler; the owned `tokens_for_task` moves into the publish job. This removes one full prompt copy per request (at 409.6k tokens, one 1.6 MB memcpy) and one `image_hashes` clone.

### 1.3 Skip-for-live-engine-cache analysis (not enabled in PATCH 1)

- In live mode the engine attach call (`ffi.rs:3238-3305`; `engine.cpp:2416-2452`) finds engine-owned prefixes by `scope_hash + tokens`, validates every token, and overrides `prefix_tokens`/`total` with the engine matched count (`ffi.rs:3303-3304`). Gateway software `PrefixAttach` only seeds initial `job.prefix_tokens`/`total` (`ffi.rs:2231-2240`) and is overridden for `input_len >= 129` and empty images (`HM_LIVE_PREFIX_MIN_TOKENS=129`, `ffi.rs:96-97`, `3238-3243`). Live `cached_tokens` and the SSE header use engine `cache_hit_tokens`, not software `matched_tokens` (`http.rs:1391-1399`, `1607`, `2036-2042`).
- Therefore skipping software publish when `live_prefix_cache && images.is_empty() && prompt_len >= 129` is functionally redundant for normal text prefix reuse, and engine prefix slots are saved/published in `kernels/runtime/src/prefix.cpp` (`prefix.cpp:59-166,616-740`; 128-slot arena `runtime_internal.hpp:441-454`). However, prompts with images or `<129` tokens do not call live attach (`ffi.rs:3238-3243`) and would lose software checkpoint hits if publication were skipped; that changes edge-case behavior and needs explicit tests/measurement. PATCH 1 keeps publication semantics identical in all modes via the async worker (zero behavior change other than latency), which is the safer lossless default.

### 1.4 Tests (PATCH 1)

`cargo test -j4 --locked --offline` in `control-plane/` with `TMPDIR=~/.local/share/halomesh/work/HALO-23/tmp`, `CARGO_TARGET_DIR=~/.local/share/halomesh/work/HALO-23/cargo-target`, `HALOMESH_TOKENIZER_PATH=/home/user/models/spellbreak__DeepSeek-V4.1-Flash-1214-uncensored/tokenizer.json`:

- `checkpoint_publish::tests::purge_fence_blocks_queued_publish_until_finished` — pass.
- `tests/checkpoint_publish_async.rs` (4 pass): non-blocking enqueue while the cache lock is held + exact checkpoint hit + exact budget charge; quota fast-fail + eviction-retry preservation; revoked key rejected under cache lock; bounded queue overflow drops without blocking + clean `close()`.
- `prefix::tests::quota_rejection_precedes_page_preflight_but_reuse_still_succeeds` — pass (no pages/checkpoints allocated on quota rejection; exact reuse succeeds with quota 0).
- Full suite: all unit (96) and integration suites pass **except** pre-existing `wire_contract::backend_rejection_contract_for_vision_requests`, which fails identically on clean baseline `9a46ae25` (verified in a separate clean worktree: SSE role chunk race vs rejecting compatibility backend; unrelated to PATCH 1).
- PATCH 1 patch: `patch-1-nonblocking-publish.patch`, sha256 `ade22449d12c84a0c72cd206b114534ccbd3983040c929db7d0a61714fd01f08`; `git apply --check` passes on clean `9a46ae25`.

## 2. Track C hook points on HALO-18 base fields

Settled schema (HALO-18 commit 2 + HALO-18 ffi proposal; Track C derivation approved by Rin):

- Base fields (HALO-18 owned, zero edits by HALO-23): `arrival_ns`, `enqueued_ns`, `first_scheduled_ns`, `first_token_ns`, `done_ns`, `eof_ns`; derived `queue_wait_ns`, `queued_ttft_ns`, `prefill_wait_ns`.
- 17 Track C hook fields in `extras`: `prefix_verify_start_ns`, `prefix_verify_end_ns`, `prefix_attach_start_ns`, `prefix_attach_end_ns`, `checkpoint_publish_start_ns`, `checkpoint_publish_end_ns`, `finalize_start_ns`, `armor_preflight_start_ns`, `armor_preflight_end_ns`, `fabric_gate_start_ns`, `fabric_gate_end_ns`, `armor_inspect_start_ns`, `armor_inspect_end_ns`, `armor_verdict_ns`, `armor_verdict` (string), `tool_events_emit_ns`, `first_visible_ns`.
- Approved derivation: `tool_return_ms = tool_events_emit_ns - arrival_ns`; `done_ms = done_ns - arrival_ns`; `post_verdict_eof_ms = eof_ns - tool_events_emit_ns`. `done_ns` is backend generation completion at the top of `on_complete` (before finalize/Armor/tool-event emission on the streaming path), so `tool_events_emit_ns <= done_ns` is NOT an invariant; `checkpoint_publish_start_ns >= first_token_ns` is.
- Baseline call sites (9a46ae25):
  - `prefix_verify_start/end`: `http.rs:1201-1241` (before/after prefix claim; note HALO-18 marks around 1298-1341 in their commit).
  - `prefix_attach_start/end`: `ffi.rs:3238-3305` around `attach_ex`/`attach_prefix` in `admit_pending` (PATCH 2 delta on HALO-18 commit 2; HALO-18's ffi-wiring proposal lists the same call sites).
  - `checkpoint_publish_start/end`: `http.rs:1284-1304` and `1510-1534` `on_complete`, bracketing the non-blocking `try_publish` in PATCH 2.
  - `finalize_start`: `http.rs:1949` (streaming `SseState::finalize`) / non-streaming parser start.
  - `armor_preflight_start/end`, `fabric_gate_start/end`, `armor_inspect_start/end`: `http.rs:674-724` `run_armor` worker (preflight before `acquire_burst_until`; inspect after).
  - `armor_verdict_ns` + `armor_verdict`: `http.rs:792-843` `armor_gate` decision mapping (only Allow permits tool events).
  - `tool_events_emit_ns`: `http.rs:2029-2032` after verdict emits buffered `pending_tool_events` (streaming) / response build (non-streaming).
  - `first_visible_ns`: `http.rs:1759-1763` `mark_first` for reasoning/content/tool deltas (not role chunk/keepalive); non-streaming at response/eof.
- Armor fail-closed invariants preserved: preflight exact <= 2,048 tokens before FabricGate (`http.rs:690-707`; `MAX_PREFLIGHT`/`armor_preflight` checks in wire/armor); `inspect_tool_calls_cancellable` fail-closed with 2,000 ms timeout + 100 ms cancel grace (`http.rs:657, 708-723`); `pending_tool_events` buffered (`http.rs:1795-1799`) and emitted only after Allow (`http.rs:2029-2032`); `Denied`→403, `OverTokenBudget`/`AmbiguousHistory`→422, `Unavailable`/`Failed`/`TimedOut`→503 (`http.rs:726-788`).

### 2.1 PATCH 2 on HALO-18 commit 2 (completed)

**Base:** HALO-18 commit 2 = `9340dc8945f2a1255db8655329bb359b76d61d1d` (`3e638750` trace_sink + `9340dc89` http.rs/main.rs hooks; no ffi/scheduler wiring in commit 2).

**PATCH 2 full** (`patch-2-full-on-halo18.patch`, base `9340dc89`, sha256 `a30187add190a1371325514f198d1aafe0565c9c2e02bce857d60629bbadc3b7`; `git apply --check` passes on clean `9340dc89`): ports all PATCH 1 functionality onto HALO-18 commit 2 plus the Track C delta:

- `ffi.rs`: adds `BatchRequest.timeline: Option<Arc<RequestTimeline>>` (exact field name agreed with HALO-18), marks `prefix_attach_start_ns` before the live `attach_ex`/`attach_prefix` call and `prefix_attach_end_ns` after status handling in `admit_pending`; all existing `BatchRequest` literals updated with `timeline: None`.
- `scheduler.rs`: `submit_async_with_prefix_hints` takes `timeline: Option<Arc<RequestTimeline>>` and stores it in `BatchRequest`; HTTP call sites pass `Some(timeline.clone())`.
- `http.rs`: both `on_complete` closures bracket the non-blocking `CheckpointPublisher::try_publish` with HALO-18's existing `checkpoint_publish_start_ns`/`checkpoint_publish_end_ns`; old synchronous `publish_checkpoint` removed; token/image clones removed via `mem::take` + one `scheduler_tokens` clone; test `AppState` literals get `publisher`.
- `checkpoint_publish.rs`, `tests/checkpoint_publish_async.rs`, `prefix.rs` (quota fast-fail + ported quota/reuse test), `main.rs`, `lib.rs`, `tests/common/mod.rs`, `tests/completion_receipt.rs`: same semantics as PATCH 1.
- New `tests/track_c_hooks.rs` (3 pass): full HTTP router + `DeliveryTraceSink` JSONL + mock backend tool reply + custom `ArmorGuard`:
  - `streaming_allow_emits_track_c_hooks_and_tool_events`: asserts all 15 HTTP-side hook names present in `stream_end.extras`, `armor_verdict=="allow"`, SSE contains tool-call chunks, and ordering (`prefix_verify_start <= prefix_verify_end <= enqueued_ns`; `first_token_ns <= checkpoint_publish_start <= checkpoint_publish_end <= finalize_start`; `done_ns <= checkpoint_publish_start`; `finalize_start <= armor_preflight_start <= armor_preflight_end <= fabric_gate_start <= fabric_gate_end <= armor_inspect_start <= armor_inspect_end <= armor_verdict_ns <= tool_events_emit_ns <= eof_ns`; `first_token_ns <= first_visible_ns <= eof_ns`).
  - `streaming_deny_withholds_tool_events_and_fails_closed`: SSE error frame `code:403`/`armor_denied`, no `tool_calls`/tool name, no `[DONE]`; `stream_end` finish_reason `"error"`, `armor_verdict=="deny"`, all armor marks present, `tool_events_emit_ns` absent.
  - `non_stream_armor_timeout_and_deny_fail_closed_without_tool_calls`: timeout → HTTP 503 `service_unavailable` "Tool Armor timed out"; deny → HTTP 403 `armor_denied` "Tool Armor denied tool call"; no tool calls in either response.
- New ffi unit test `ffi::tests::live_prefix_attach_marks_timeline_phases`: drives real `FfiBackend` worker with mock `step_batch` + mock `attach_prefix_ex`, asserts attach invoked once and `prefix_attach_start_ns <= prefix_attach_end_ns` recorded on `BatchRequest.timeline`. This covers the remaining 2 of the 17 hooks (15 HTTP + 2 ffi).
- PATCH 2 full suite (`rust-test-patch2-full.log`): 102 lib tests + integration suites pass **except** the same pre-existing `wire_contract::backend_rejection_contract_for_vision_requests` SSE role-chunk race (unchanged from clean baseline `9a46ae25`). New tests: `prefix::tests::quota_rejection_precedes_page_preflight_but_reuse_still_succeeds`, `checkpoint_publish::tests::purge_fence_blocks_queued_publish_until_finished`, 4 `checkpoint_publish_async`, 3 `track_c_hooks`, `ffi::tests::live_prefix_attach_marks_timeline_phases`.

**PATCH 2 delta-only** (`patch-2-delta-only.patch`, sha256 `fc6aa8a43427d533c95a35baf71c2a3ca127b3024372dd085acc2d2f9579cfa9`): diff from the intermediate "PATCH 1 adapted onto `9340dc89`" tree to PATCH 2 full; contains only `ffi.rs`, `scheduler.rs`, `http.rs` submit-call timeline args, and `tests/track_c_hooks.rs`. Verified by applying to the intermediate tree and `diff -r` matching PATCH 2 full exactly.

**HALO-18 overlap note:** HALO-18's `ffi-wiring-proposal.patch` is expected to add the same `BatchRequest.timeline` field (identical name/type), the same `prefix_attach_start/end` pair, and scheduler `first_scheduled_ns` wiring. Integrator should take one implementation of the `BatchRequest.timeline`/`prefix_attach` pair (mine in PATCH 2 full, or HALO-18's proposal), and reconcile the scheduler `submit_async_with_prefix_hints` signature if both patches are applied; do not double-add the field or marks. PATCH 2 full does not touch HALO-18's base timestamp fields (`arrival_ns`, `enqueued_ns`, `first_scheduled_ns`, `first_token_ns`, `done_ns`, `eof_ns`) or its worktree.

## 3. 475 ms budget validation and fail-closed Armor

`work/halo23/track_c_budget.py` + `test_track_c_budget.py` (pure stdlib, 20 tests pass):

- 15 phases sum to **475.0 ms** with **25.0 ms** headroom under 500 ms; guard-required phases: finalize_validate, armor_preflight, fabric_gate, armor_inspect, armor_verdict, tool_events_emit.
- `checkpoint_publish` row = 5 ms budget, now measuring the O(1) enqueue (old synchronous preflight/copy removed from critical path); PATCH 2's `tests/track_c_hooks.rs` asserts the emitted `checkpoint_publish_start_ns`/`end_ns` ordering around the enqueue.
- Worst-case Armor timeout **2,000 ms + 100 ms grace = 2,100 ms** is fail-closed and reported separately (`worst_case_within_500ms=False`), never counted in the typical budget.
- Validator enforces: exact 17 hook names/types; base fields; ordering invariants (`eof >= tool_events_emit >= armor_verdict >= armor_inspect_start >= armor_preflight_start >= finalize_start`, `checkpoint_publish_start >= first_token`, `first_visible` between `first_token` and `eof`); `done_ns` may precede `tool_events_emit_ns`; tool events withheld unless `armor_verdict == "allow"`; preflight <= 2,048 tokens before FabricGate; fail-closed status mapping; stage-contiguous failure marks.
- Typical allow example (unit test): tool_return 337 ms, all phases within row budgets; fail-closed cases (deny/denied/over_token_budget/ambiguous_history/unavailable/failed/timed_out) withhold tool events, report status 403/422/503, and report worst-case 2,100 ms separately.

## 4. Incremental tokenization / session-prefix reuse prototype

`work/halo23/prompt_prefix_cache.rs` + `control-plane/tests/prompt_prefix_cache_proto.rs` (standalone prototype, not wired into `build_prompt`/PATCH 1):

- Gateway currently tokenizes the full canonical prompt every request (`http.rs:1121` → `wire::build_prompt` `wire.rs:1076-1614` → `HfTokenizer::encode`/`encode_verified_boundaries` `tokenizer.rs:60-115`), and `trace_capture` re-parses the body JSON and clones messages/tools/prompt token IDs (`http.rs:1126-1151`); at 409.6k tokens this blows the 20 ms `gateway_prep` allocation.
- All prompt markers (`<｜begin▁of▁sentence｜>`, `<｜end▁of▁sentence｜>`, `<｜System｜>`, `<｜User｜>`, `<｜Assistant｜>`, `<｜latest_reminder｜>`, `<think>`, `</think>`) are added tokens in the published tokenizer; each encodes to exactly one token id (verified once per tokenizer hash).
- Prototype caches `(scope, canonical prompt, tokens, system_tools_byte_end, system_tools_token_index)` bounded to 32 entries (LRU) scoped by `(user_id, model_id, tokenizer_hash, optional session_id)`. On a follow-up whose canonical prompt starts with a cached prompt ending at a verified marker, it chooses a verification window starting at a verified marker inside the cached prefix (including preceding marker within 4 KiB), verifies `encode(window)` equals the cached token suffix, and accepts the incremental result only when `encode(window + suffix) == encode(window) + encode(suffix)`; otherwise it fails closed to a full `encode(prompt)`. System+tools page boundary is reused only when the byte offset and verified token index are unchanged; otherwise a full verified-boundary encode runs.
- Measured on the real published tokenizer (debug test build, fedora):
  - 30,298-token prompt → 30,360-token tool-return follow-up: full encode 9.0 ms → incremental 0.4 ms (earlier run 9.2 → 0.4 ms); tokenized 332 bytes of 121,689 canonical bytes; token-for-token parity and `system_tools_page` parity.
  - 410,301-token prompt → 410,364-token follow-up: full encode 123.8 ms → incremental 4.3 ms (earlier run 119.3 → 4.2 ms); tokenized 330 bytes of 1,641,702 canonical bytes; token-for-token parity and `system_tools_page` parity. Debug-build timings; release timing not measured.
- 6 prototype tests pass (parity with/without thinking, unicode/marker-like suffix, tenant/session scope isolation, changed history/system-tools fallback, image/LRU exactness, long-prefix byte reduction); 1 ignored 409.6k parity test passes with `--ignored`.
- Integration recommendation for production: wire `PromptPrefixCache` into `build_prompt`/`http.rs` behind an `AppState` cache keyed by authenticated user + model + tokenizer + optional session id; remove the `trace_capture` second JSON parse and token/message clones (or move capture off hot path); keep exact full-encode fallback on any boundary doubt. Not yet done in PATCH 1 to keep it minimal and avoid touching `build_prompt`/wire semantics.

## 5. Remaining unverified until live guarded hardware measurement

- No cluster/GPU/hardware run; no measured guarded prefix-cached tool-return <500 ms. All 475 ms numbers are budget allocations and Python model checks, not hardware measurements.
- Armor typical latency (150 ms allocation) and real d1-2B CPU inspect/fabric-gate timings are unmeasured; worst-case 2 s + 100 ms grace exceeds 500 ms and remains a policy decision, not a bypass.
- No measured 409.6k phase timings from HALO-18's RequestTimeline; hook marks have not been emitted on hardware.
- PATCH 2 is now complete on HALO-18 commit `9340dc89`: HTTP-side 15 hooks are verified end-to-end in `tests/track_c_hooks.rs` (allow/deny/timeout), and the ffi `prefix_attach_start/end` pair is verified with `FfiBackend` mock engine attach (`live_prefix_attach_marks_timeline_phases`). Not yet verified: a single real live-engine guarded tool-return trace containing all 17 hooks on hardware, and integration with HALO-18's `ffi-wiring-proposal.patch` (overlap noted above).
- Incremental tokenization is a standalone prototype with exactness tests; production integration (`build_prompt`/`AppState` cache), trace_capture clone removal, and release-build timing are not yet wired/measured.
- Engine live prefix cache publication/eviction behavior under software-skip (optional optimization) is unmeasured; PATCH 1 preserves existing semantics with async publication.
- Pre-existing `wire_contract::backend_rejection_contract_for_vision_requests` failure exists on clean baseline `9a46ae25` and is unchanged by PATCH 1 and PATCH 2.
