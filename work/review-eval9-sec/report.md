[Local workflow details omitted.]

Date: 2026-12-29 (UTC)
[Local workflow details omitted.]
Applied tree: `work/review-eval9-sec/fresh-b8` (fresh detached worktree at `db0143ab` + `overlay.patch`)
Delta reviewed line-by-line: `eval9-delta.diff` (1,784 lines, 13 files)

## Verdict

**`BLOCK`**

The runtime/C++ side is clean and the eval9 hardening composes well (`prefix_target`, Dekker stop loop, snapshot lazy-event/close-publication, prefix purge guard, SSE fail-closed). The **blocker is the Rust teardown seam**: `main.rs:509-515` assumes `AppState` + `watch_backend` are the only backend owners when `_exit` runs, but `on_complete` closures capture a full `AppState` clone (including `Arc<Scheduler>` -> `Arc<dyn Backend>`), and detached `run_armor` keeps an `Arc<Scheduler>`. A timed-out/cancelled job or timed-out Armor call can therefore pin `Arc<Backend>` past `axum::serve(...).await?`, so `_exit` skips `FfiBackend::drop`/`hm_engine_destroy`; if the callback is the last owner it also self-joins the engine worker thread. Fixes are small (see §2).

---

## 1. Hash + clean-apply evidence

| Item | Verified |
|---|---|
| Base `HaloMesh-dspine2` | `db0143abed1c91c5c69f984f0cd69f7df934949d` (clean) |
| `eval9/overlay.patch` SHA-256 | `dba4064a212ac6a3cd4ff0bc5093ed76145d30addee6ccf2a77364e5b3f38501` = expected (24 paths) |
| `eval9-delta.diff` SHA-256 | `bfcd5c8cc1111a4ad68993a8249314b699a2de482ec14347e2d5017d946b9183` = expected / `parts.sha256` |
| `eval9/inputs.sha256` + `parts.sha256` | all OK (incl. `lab/ack-225v28/revoke-purge.diff`, `scrub-287/gpu-scrub-overlay-v4.diff`, `transport-276/transport-ld276.diff`, `protect-1/ownership.diff`) |
| `git apply --check --verbose` on fresh b8 | exit 0, all 24 paths clean (zero fuzz; no rejects/offsets) |
| `git apply` result vs `expected.sha256` | **433/433 files OK** (new untracked `control-plane/tests/revocation_purge_contract.rs` matches) |
| Reverse `git apply -R --check` on result | exit 0 |
| `git diff --check` | clean |
| Stat | 23 tracked modified + 1 new, +8084/-588; no mode/rename/binary/weight/GEMM/hip path |

Outputs: `work/review-eval9-sec/evidence.txt`, `work/review-eval9-sec/fresh-b8/`.

---

## 2. Blocker — `_exit` can bypass `hm_engine_destroy` (backend Arc held past serve return)

### 2.1 Deterministic: `on_complete` captures full `AppState` (which owns `Arc<Scheduler>` -> `Arc<dyn Backend>`)
- Non-stream: `control-plane/src/http.rs:1195` (`state_for_task = state.clone()`), closure `:1207-1229`, passed at `:1249`; timeout returns at `:1252-1257` after only setting `cancel` (job remains active/queued in the engine worker).
- Stream: `control-plane/src/http.rs:1395` clone, closure `:1408-1434`, passed `:1457`; `SseState` also clones scheduler `:1474`; after SSE `fail()`/idle-timeout/client drop the job/closure can still be outstanding.
- Delivery path: `control-plane/src/scheduler.rs:1186-1195` wraps `on_complete` into `BackendCompletionFn`; `control-plane/src/ffi.rs:1318-1325` `Job.completion`, stored `:2109-2117`, executed later on engine worker `:1336-1339`.
- Why it is enough to pin the backend: `AppState.scheduler: Arc<Scheduler>` (`http.rs:150-160`), `Scheduler.backend: Arc<dyn Backend>` (`scheduler.rs:753-765`, initialized `:786`), `FfiBackend::drop` at `ffi.rs:1838-1856` is the only `hm_engine_destroy` caller (`:1849-1854`), and `LiveRuntimeBackend` is `inner: FfiBackend` then `_lib` (`:4397-4400`).
- The callback only needs `state.cache` + `state.keys` (`publish_checkpoint` `http.rs:549-583`); the scheduler/backend Arc is accidental.
- Failure mode A (deterministic shutdown skip): timed-out non-stream request (`backend_timeout`, e.g. `:1252-1257`) leaves `Job` + `state_for_task` in engine worker. Ctrl-C/fatal -> `axum::serve(...).await?` returns (`main.rs:469-508`), Router/AppState drops, `watch_backend` drops, but callback still holds `Arc<Scheduler>` -> backend refcount > 0. `main.rs:509-515` flushes and `_exit`s: `FfiBackend::drop`/`hm_engine_destroy` **never runs** (no RDMA `kCmdShutdown`/scrub/join).
- Failure mode B (wrong-thread drop): if the callback completes after main dropped its `AppState`, the last `Arc<dyn Backend>` drops inside `complete_job` on the engine worker thread -> `FfiBackend::drop` takes its own `JoinHandle` and calls `handle.join()` (`ffi.rs:1841-1848`) from that same worker thread (`std::thread::JoinHandle::join(self)` = EDEADLK panic), aborting before `destroy` (`:1852-1855`). `start_worker` catch_unwind (`ffi.rs:2038-2048`) only latches `broken`; engine destroy is still skipped.

### 2.2 Reachable race: detached `run_armor` blocking task holds `Arc<Scheduler>`
- `control-plane/src/http.rs:640-650`: `gate_scheduler = scheduler.clone()` moved into `spawn_blocking`; only used for `fabric_gate()` `:655-658` (a cheap `Arc<FabricGate>` clone would remove the Scheduler/Backend link).
- Timeout branch `:666-673`: waits 100 ms grace (`ARMOR_CANCEL_GRACE_MS` `:618`) then returns `TimedOut` and drops `JoinHandle`; the blocking task is detached and continues holding `gate_scheduler` until the C guard returns. Any slow/hung `hm_armor_guard_tool_calls_ex` (or just a >100 ms tail) keeps backend alive across serve return -> `_exit` skips destroy.
- `CancelArmorOnDrop` (`:620-633`) also holds `Arc<Scheduler>` but drops with the handler future (less risky); closure `gate_scheduler` is the real detached holder.

### 2.3 `watch_backend` drop race (small but real)
- `control-plane/src/main.rs:416` clone; moved into `with_graceful_shutdown` `:469-507`; `axum::serve` 0.8.9's `WithGracefulShutdown::run` moves `signal` into `tokio::spawn(async move { signal.await; trace!; drop(signal_rx); })` (registry `axum-0.8.9/src/serve/mod.rs:289-313`) and `run()` exits on `signal_tx.closed()`/`close_tx.closed()`. With zero connections, main can wake when `signal_rx` drops and reach `_exit` before the spawned task drops the completed `signal` future (which owns `watch_backend`). Normally harmless microsecond race; with §2.1 it compounds.
- `with_graceful_shutdown` completion ordering itself is fine: `make_service` (Router/AppState) is dropped inside `run()` before it returns `Ready`; assumption is only invalid for extra Arc owners.

### 2.4 Minimal fix (would clear blocker)
1. Replace `state_for_task: AppState` in both closures with a tiny `PublishCtx { cache: Arc<Mutex<PrefixCache>>, keys: Arc<KeyStore> }` (change `publish_checkpoint` to take `&PublishCtx`); no Scheduler/Backend Arc in `Job.completion`.
2. In `run_armor`, clone `let gate = scheduler.fabric_gate().clone();` into the blocking closure and `CancelArmorOnDrop` (or drop `gate_scheduler` after extracting gate); detached task then holds only `Arc<FabricGate>`.
3. Make watcher use `Weak<dyn Backend>` (upgrade per 500 ms tick, drop before sleep/break) or explicit health atomic, so shutdown task owns no strong backend ref.
4. Optional guard: in `FfiBackend::drop`, if `std::thread::current().id() == handle.thread().id()`, skip `join()` and `destroy` after closing queue (fail-closed leak + log) instead of self-join panic; or assert/route completion outside worker.

---

## 3. Audited seams (all pass unless noted)

### 3.1 `worker_config.hpp` (`kernels/runtime/src/worker_config.hpp:49-134`)
- Post-run: `run(eng)` `:124-128` prints/flushes on error; `hm_engine_destroy(eng)` `:129`; `std::fflush(nullptr)` `:132`; `_exit(st==OK?0:1)` `:133`. Ordering correct (destroy before global flush/bypass; destructors skipped on both success and failure).
- Early exits: missing env `:54-58` return 2 (pre-create); create fail `:71-73` return 1; load_shards fail `:84-90` destroy+return1; missing key `:98-101` destroy+return2; link parse `:107-110` destroy+return2; connect fabric `:118-122` destroy+return1. All destroy handle before return; **residual**: these six early returns use normal C++ exit (ROCm/OpenSSL static dtors) instead of `fflush(nullptr); _exit(code)` (no GPU steps have run yet, low risk; flip `return` to `_exit` if uniform guarantee wanted).
- `run_configured_rank` has no return after `_exit` (noreturn); compiles.

### 3.2 EngramPrefetch atomic stop protocol (`runtime_internal.hpp:1025-1148`, `forward.cpp:227-363`, `:2407`, `:2429`, `:2455`)
- `current` is `std::atomic<uint32_t>{0}` `:1139`; producer `next()` greedy `load(relaxed)^1` then `store(release)` `forward.cpp:331-335` **before** filling `ids` and before `post(rows)` (`request.store` default seq_cst `:340-342`). Worker waits `request.wait(0, acquire)` + `load(acquire)` `:285-286`, then `current.load(acquire)` `:289`: release/acquire + request sequencing is correct; relaxed producer load only reads its own store, no cross-thread mutable state.
- `rows == 0`: worker checks `stop_requested` **before** the `rows==0 continue` (`:287-288`), and `post(rows)` is only reachable with `rows>0` (`forward.cpp:2407` early return precedes `next()`/`post()` at `:2429/:2455`). On `continue`, next iteration blocks in `request.wait(0)` (no spin unless request nonzero, which yields nonzero rows); stop is `stop_requested=true` seq_cst then CAS `0->UINT32_MAX` seq_cst + notify (`:1055-1058`) -> no missed stop: idle waiter wakes on UINT32_MAX; busy worker checks `stop_requested` at `:287` and `:325`; CAS failure implies nonzero job.
- `update_ready`/`publish` CAS loops stop on negative poisoned `INT_MIN` (`:274-283`, `:297-313`, `:321`); `Job::wait` exits on `n<0` (`:218-225`); `request_cancel` sets `cancel=1` release + poisons ready (`:1038-1046`); gather callback/check pre/post cancel (`:299`, `:315-320`).
- `ExitGuard` `:255-272` + `stop_bounded` `:1047-1085`: state machine kMainOwns/kWorkerExited/kWorkerScrubs; timeout path scrubs inactive slot `cur^1`, sets exit-scrub flag, exchanges state; worker CAS-failure path scrubs active slot + payloads if dma_safe; prev==exited path joins then scrubs active; done path joins + scrubs both + `stop()`; no double-scrub race; `stop()` fallback join + destructor safe (`forward.cpp:345-363`). `stop_bounded` early `!joinable` also scrubs both ids.
- Minor: `scrub_job_ids(cur)` from main relies on producer serialization (true at teardown); `current` changed only in `next()` before post.

### 3.3 `prefix.rs` LD314 + E8-S1 (`control-plane/src/prefix.rs`)
- `clear_finished_purge(owner, token)` only removes if marker token matches `:1318-1322`; called from `abort_purge_user` `:1302`, `keep_purge_pending` `:1313`, and HTTP rollback `http.rs:2357/2361`. Older abort/keep cannot erase a newer open rollback marker.
- `finish_purge_user` `:1352-1380`: retains hold until `reclaim_purged_owner` succeeds (`:1363`), releases token `:1364`, then inserts marker only when `token >= *ok || !contains_key` `:1367-1369`; stale older finish cannot clobber newer marker, and `*ok = max`; newest failure pruning `:1371-1376` unchanged. Marker cleared on next `begin_purge_user_token` `:1214`.
- Tests cover overlapping older-success/newer-fail, stale abort/keep, replay/forged tokens, retry clears: `:2032-2132`; HTTP `LocalPurgeHold::finish` computes `superseded` before finish and clears marker on both branches `http.rs:2337-2363`; Drop aborts under cache lock `:2366-2379`. Good.

### 3.4 `http.rs`/`ffi.rs` LN170 + SSE fixture
- Delta test helper attribute only: `http.rs:3768-3770` `#[allow(clippy::too_many_arguments)]` on `make_sse_fixture`; no body change vs eval7 other than new fixture/tests; `SseState::new` allow unchanged `:1561`.
- No removed tests: overlay removes zero `#[test]/#[tokio::test]` attrs (only 5 internal helper fn signature lines changed); adds 70 test attrs total; 8 new SSE tests `http.rs:3886,3943,3979,4012,4091,4131,4186,4258`.
- TokenRing hardening (`ffi.rs:614-880`): no-alloc lock-free push; `done/failed/overflow` checked first `:695-701`; single text cap check `:703`; `push_*` always `wake_step` `:778-788`; finish first-wins `:853-875` (poison -> failed+done no result; Err -> failed; done last), `take_result` `:877-879`; SeqCst fence pair `wake_step/begin_wait` `:739-749` closes park/push/overflow/finish miss; `has_pending` head acquire/tail relaxed `:755-757`; `discard` O(1) `:768-776`; `push_batch` last wake `:791-801`.
- SseState: `fail` clears ring tail/queue/pending tools then single error `:1683-1691`; `fail_backend_error` exact map/secret suppression `:1693-1707` (Rejected details only stderr); `abort_if_failed` overflow -> failed/result -> cancel `:1711-1731` (no locks healthy); pre/post-drain abort `:1758-1793`; finalize abort before/after drain, before/after armor `:1795-1802,:1852,:1872`; `next_bytes` abort at loop/after drain/done, begin_wait recheck, timeout recheck `:1957-2027`. No logic drift in tests helper; healthy path 3 atomic loads.

### 3.5 Runtime composition LN171 + LD316/317/319/321
- **Scrub/staging (`engine.cpp:276-307`, `prefix.cpp:644-650`)**: added sizes match allocations exactly (`host_gate_*`/`host_job_*` `kMaxRows*kTopK*4` `engine.cpp:746-754`, `attention_batches` `2*kLayers*sizeof` `:755`, `arg_host_buf` `kMaxRows*2*u32` `:757`); all guarded `if(ptr)` and only when `dma_safe`. Revoke unsafe branch now also zeros `eng_hist` (matches `cp={}` safe path).
- **workspace_free/release (`engine.cpp:342-455`, `1286-1308`)**: always poison signals + `prefetch.request_cancel` before workers (`:343-346`); snapshot shutdown first (`:364-366`); all failure/wedged branches bound prefill worker (2 s) and prefetch `stop_bounded(...,false)` and scrub with computed `dma_safe` (`:367-455`); normal path stops prefetch before device scrub/free and removes old late `prefetch.stop()`; scrub `ws`/`kv_pages` after `scrub_vision` success + stream sync `:458-469`; release RDMA whenever workspace_free succeeds `:1301-1304` (old fatal/ws carve-out removed; only reached after quiesce/stop success).
- **Step/attach/prefix_target (`engine.cpp:2286-2296`, `runtime_internal.hpp:532-534`, `schedule.cpp:23-31`, `engine.cpp:2363`, `prefix.cpp:716-739`, `fabric_parity.cpp:305-329`)**: catch now latches `fabric_fatal` release; boundary/cuts/target use `prefix_target(count) = ((count-1)/W)*W` (count<=1 ->0), leaving 1..W tokens; `reserve_prefix` builds local tail before touching cp, scrubs old `cp.tail`, moves, copies key/end/hist, `plan.pin` last (throw-safe ordering); fabric parity expectation changed to `(length-1)/W*W` matching cold capture (multiples: 4096->3968; non-multiples unchanged: 257->256).
- **Snapshot (`snapshot.cpp`, `snapshot.hpp:39-43`)**:
  - `close_publication` sets `closed` + bumps generation under publication lock `:185-189`; `save` rejects closed at begin `:196` and before rename `:231`; temp unlink on failure `:233-235`; `SnapshotFiles::purge` still generation-bumps `:167-183`.
  - `scrub_job` zeros pages + key/meta then `job={}` `:337-342`; all retire/purge/shutdown paths use it (`:654,751,802`, `cleanup_after_writer` `:386`).
  - Lazy event: `active_needs_record` set first D2H `:442-445`; `retire` records `copied` once when active `:757-761`, lanes wait event `:762-764`; `run` consumes `retire_recorded` via `hipEventSynchronize` outside lock and latches `dma_failed` on failure `:508-520`; `DoneGuard` clears active/needs `:460-471`; no missed retire during save->post-save window.
  - Shutdown handshake `kMainOwns/kWriterExited/kWriterOwns` `:371-374,:617-682,:704-720`: close+stop before waits; timed wait; join when writer done; exchange/join or detach+writer owns cleanup; `reap_orphans` now runs at every `snapshot_shutdown` `:771-774`; `hand_off_to_writer` covers exited race `:630-641`; writer wrapper `CleanupHandoff` `:706-717`; none double-free buffer/stream/event.
  - `snapshot_retire` increments gen before event/lane wait `:745-769`; failure leaves retryable state (`active_needs_record` retry/`retire_recorded` consumed) fail-closed; `snapshot_purge_drain` gen bump still works `:777-814`.
  - Nodelete `kernels/runtime/CMakeLists.txt:92-94` protects retained/detached writer from `dlclose` after gateway releases handle.

---

## 4. Static red-flag checks (delta + full overlay)

| Check | Result |
|---|---|
| PII/local paths/private IPs/secrets in added lines | **0 findings**: `/home/`, `/Users/`, `user`, emails, private IPv4, `Bearer` only test-generated header strings; no hardcoded keys |
| Hot-path locks/allocs/syncs/logs | **Clean**: no new lock/alloc/log per token; TokenRing atomics only; SSE abort 3 atomics; `eprintln` only Rejected error path `http.rs:1695`; runtime worker CAS/notify callbacks only; snapshot event now lazy (fewer events); teardown scrub/logs teardown-only (`engine.cpp:356/369/386/398/415/434/447`, snapshot failure log `snapshot.cpp:527-528`) |
| Silent fallbacks | **None new**: overflow/cancel/idle/error -> explicit 500/401/503/504 frames; poison -> 500 no-result; snapshot close/fail -> error/HIP; stop timeouts -> retain+log; step throw -> fatal; fatal watcher exits 1; no RDMA->TCP/GPU->CPU |
| Unsafe additions | Delta: only `_exit` `main.rs:515`; overlay production: revoke FFI call `ffi.rs:1041` + typed callback `:40`, plus test mocks. All FFI raw ptr lifetimes bounded |
| Modified weights/GEMM/sampling kernels | **None**: overlay paths only control-plane + runtime glue + transport + tests; no `kernels/hip`, no weight/gguf/safetensors ops/renames |
| Tests removed/skipped | **None**: 0 removed test attrs, 0 `#[ignore]`; +70 tests overlay; delta adds 8 SSE tokio tests |
| `git apply`/tree | clean 24/24, manifest 433/433, reverse apply clean, diff check clean |

---

## 5. Residuals (non-blocking, mention in release notes)

1. `worker_config.hpp` six pre-run error returns (`:58,73,90,101,110,122`) still normal-return (static dtors) rather than `fflush(nullptr); _exit(...)`; all destroy `eng` where allocated.
2. `hm_engine_destroy` can return early retaining Engine/worker by design (`engine.cpp:2253-2261` + `workspace_free` false at `:385-392,445-455`); `hm_engine_destroy` signature cannot report retention, but `-z,nodelete` (`CMakeLists.txt:93`) makes retained C++ safe; `_exit` then terminates.
3. `main.rs:508` `?` on `axum::serve` error returns from `main` without the explicit flush/`_exit`; rare listener/IO error path falls back to normal runtime/atexit shutdown.
4. Fatal watchdog `main.rs:484-493` intentionally force-`_exit(1)` after 5 s; if principal teardown exceeds 5 s, destroy can be skipped by design.
5. `PrefixCache::clear_finished_purge` no-op keeps a newer marker; stale markers are only cleared by next `begin_purge_user_token` (`prefix.rs:1214`) or matching finalizer; `is_purge_pending` doesn't consult marker, so no cache-open leak.

---

## 6. Approve checklist after fixes

- [ ] `PublishCtx` (cache+keys only) in stream/non-stream `on_complete`; grep `state_for_task` gone from callbacks.
- [ ] `run_armor` captures `Arc<FabricGate>` only; `CancelArmorOnDrop` holds gate.
- [ ] Watcher `Weak<dyn Backend>` or explicit drop before serving shutdown return; add regression test asserting `Backend` drop runs on timeout+shutdown.
- [ ] (recommended) FfiBackend Drop self-join guard.
