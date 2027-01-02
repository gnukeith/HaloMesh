# Independent an independent reviewer Stage 4 Pre-Deploy Re-Review: `eval10`

**Verdict: `BLOCK`**

`eval10` closes the `LN-REV9` keep-alive connection race, the `LDU-REV9` callback and Armor `Arc<Scheduler>` pins, the `FfiBackend::drop` self-join hazard, `SIGTERM` handling, and uniform `worker_config.hpp` `_exit` teardown. However, two concrete, verified blockers remain: (1) unmodified `eval10` fails to compile `cargo test` and `cargo clippy --all-targets` due to a private struct import at `control-plane/src/http.rs:4325`, and (2) the `backend_weak.strong_count() == 0` wait loop at `control-plane/src/main.rs:557-562` races `Arc::drop` when an in-flight `engine_user_purge` task outlives `rt.shutdown_timeout(2s)`, letting `_exit` kill `hm_engine_destroy` mid-execution.

---

## 1. What This Change Does

`eval10` is a targeted 5-file delta (`+427/-97` lines, 798 diff lines) layered strictly on top of `eval9` (`b8` at `db0143abed1c91c5c69f984f0cd69f7df934949d` plus 24 overlay files). It moves `axum::serve` and `TraceSink::spawn` inside a manually built multi-thread Tokio runtime in `main.rs`, drains Tokio tasks with `rt.shutdown_timeout(Duration::from_secs(2))` before dropping main-owned handles, strips `AppState`/`Arc<Scheduler>` out of completion closures, `SseState`, and `run_armor`, adds `SIGTERM` handling and an 8 s fatal watchdog, adds a self-join guard to `FfiBackend::drop`, adds two shutdown regression tests in `http.rs`, and makes every post-`hm_engine_create` failure path in `worker_config.hpp` call `std::fflush(nullptr); _exit(code)`.

### Changes and Why (`eval9 -> eval10` Delta)

| Area / File | What Changed | Why |
|---|---|---|
| `control-plane/src/scheduler.rs:835-837` | Added `Scheduler::fabric_gate_arc(&self) -> Arc<FabricGate>` | Lets `SseState`, `armor_gate`, and `run_armor` hold only the fabric gate instead of pinning `Arc<Scheduler>` and `Arc<dyn Backend>` |
| `control-plane/src/ffi.rs:1847-1852` | Added `std::thread::current().id() == handle.thread().id()` guard in `FfiBackend::drop` | Prevents `EDEADLK` self-join panic and mid-frame UAF if `FfiBackend` is ever dropped on the engine worker thread |
| `control-plane/src/http.rs:549-773, 1198-1869, 4299-4537` | Replaced `state_for_task: AppState` with `PublishCtx { cache, keys }` in stream and non-stream `on_complete` closures; switched `SseState`, `armor_gate`, `run_armor`, and `CancelArmorOnDrop` from `Arc<Scheduler>` to `Arc<FabricGate>`; added two shutdown tests (`DropProbeBackend`) | Removes `Backend` reference pins from queued jobs, streams, and detached Armor blocking tasks (new test helper has a compile error at line 4325; see Blocker #1) |
| `control-plane/src/main.rs:373-582` | Replaced `#[tokio::main]` with explicit `Runtime` + `rt.block_on`; kept `backend_owner`/`armor_owner`/`audio_owner` on `main`; switched `watch_backend` to `Weak<dyn Backend>`; added `SIGTERM` (`SignalKind::terminate`); raised fatal watchdog from 5 s to 8 s; moved `TraceSink::spawn` into `rt.block_on`; added `rt.shutdown_timeout(2s)`, explicit `drop(...)`, `backend_weak.strong_count()` poll loop, and error-path `_exit(1)` | Drains `axum-0.8.9` connection tasks past `drop(close_rx)`/`drop(conn)` before running `hm_engine_destroy` on `main` (poll loop races `Arc::drop` under `engine_user_purge`; see Blocker #2) |
| `kernels/runtime/src/worker_config.hpp:89-126` | Changed four post-`hm_engine_create` failure paths (`load_shards`, missing `HALOMESH_KEY`, bad `HALOMESH_LINK0/1`, `connect_fabric`) from `return` to `std::fflush(nullptr); _exit(...)` after `hm_engine_destroy(eng)` | Keeps all post-create worker exit paths uniform and bypasses ROCm/OpenSSL static destructors |

---

## 2. Verified Inputs, Digests, and Clean Apply

All checks ran read-only against pinned inputs on CPU 6 (`taskset -c 6`), with zero tracked edits and zero GPU or cluster access:

| Check | Result |
|---|---|
| Base commit (`HaloMesh-dspine2`) | `db0143abed1c91c5c69f984f0cd69f7df934949d` (VERIFIED) |
| `eval10/overlay.patch` SHA-256 | `ea40a45bab57f30d5cdc7dbe249fa20a1c47c587d27953cddecc55905a1d3558` (EXACT MATCH; `inputs.sha256` 6/6 OK) |
| `eval10-delta.diff` SHA-256 | `56414000cd0a0cb58536259a9033ce37821d070a3be1c11ad476952422fd4a52` (EXACT MATCH; 798 lines, 5 files; `parts.sha256` 6/6 OK) |
| Zero-fuzz forward apply onto fresh `db0143ab` archive | `git apply --check -C3` and `patch --dry-run -p1 --fuzz=0`: 24/24 files clean, 0 fuzz |
| Applied tree vs `eval10/expected.sha256` | 433/433 files OK |
| Zero-fuzz reverse apply (rollback check) | `git apply -R --check -C3`: 24/24 files clean |
| Strict `eval9 + eval10-delta == eval10` check | `diff -ru`: byte-for-byte identical (0 drift outside `eval10-delta.diff`) |
| `cargo fmt --check` (`control-plane/Cargo.toml`) | PASS (exit 0) |
| `cargo check --bins --lib` and `cargo clippy --bins --lib -- -D warnings` | PASS (0 warnings) |
| `cargo test --manifest-path control-plane/core/Cargo.toml` | PASS (4/4 tests) |
| `cargo test --manifest-path control-plane/Cargo.toml --lib --no-run` | **FAIL (exit 101, `E0603` at `http.rs:4325`)** |
| `cargo clippy --manifest-path control-plane/Cargo.toml --all-targets -- -D warnings` | **FAIL (exit 101, `E0603` at `http.rs:4325`)** |

---

## 3. Blocking Findings

### BLOCKER #1 [CRITICAL]: `control-plane/src/http.rs:4325` (`eval10-delta.diff:277`): `DropProbeBackend::submit_async` uses private import `crate::ffi::AdmissionLease`, breaking `cargo test` and `cargo clippy --all-targets`

- **Verification level:** Level 4 (ran on a fresh unmodified extract of `eval10` with an empty `CARGO_TARGET_DIR`).
- **Observed error:**
  ```text
  error[E0603]: struct import `AdmissionLease` is private
      --> src/http.rs:4325:44
       |
  4325 |             _lease: Option<Arc<crate::ffi::AdmissionLease>>,
       |                                            ^^^^^^^^^^^^^^ private struct import
  note: the struct import `AdmissionLease` is defined here: src/ffi.rs:22
  note: ...and refers to the struct `AdmissionLease` defined here: src/scheduler.rs:653
  ```
- **Failure scenario:** Both Mandatory Pre-Deploy Review Gate Stage 1 commands (`cargo test --manifest-path control-plane/Cargo.toml` and `cargo clippy --manifest-path control-plane/Cargo.toml --all-targets -- -D warnings`) fail to compile `halomesh-control-plane` lib tests. Neither new shutdown regression test can build or run in `eval10`.
- **Suggested fix:** Change `crate::ffi::AdmissionLease` to `crate::scheduler::AdmissionLease` at `control-plane/src/http.rs:4325`. Verified in a throwaway probe copy: with that 1-line fix, both new shutdown tests compile and pass (`2 passed in 0.06s`), all 91 lib unit tests pass (`91 passed in 0.24s`), and `cargo clippy --all-targets -- -D warnings` passes with 0 warnings.

### BLOCKER #2 [HIGH]: `control-plane/src/main.rs:554-568` + `control-plane/src/http.rs:2447-2454`: `backend_weak.strong_count() == 0` breaks out before `FfiBackend::drop` finishes, letting `_exit` kill `hm_engine_destroy` mid-flight when `engine_user_purge` outlives `rt.shutdown_timeout(2s)`

- **Verification level:** Level 3 trace through `http.rs:2447-2454`, `ffi.rs:4076-4085`, `tokio-1.55.0/src/runtime/blocking/pool.rs:318-341`, and `main.rs:553-582`, plus Level 4 standalone Rust proof of the `Weak::strong_count()` vs `Drop::drop` race.
- **Failure scenario:**
  1. An admin sends `POST /admin/keys/{id}/revoke` or `DELETE /admin/keys/{id}` while a long prefill step (e.g., 131K/262K prompt taking 2.5 to 5 s) is running on the engine worker. `engine_user_purge` (`http.rs:2447-2454`) clones `state.scheduler` (which owns `Arc<dyn Backend>`) into `tokio::task::spawn_blocking`, where `FfiBackend::purge_sessions_ack` (`ffi.rs:4078`) blocks in `rx.recv_timeout(30s)`.
  2. The admin HTTP client disconnects (closing the socket) and `SIGINT`, `SIGTERM`, or `fatal_watch` triggers shutdown. `axum::serve` returns immediately because no HTTP connections remain.
  3. `rt.shutdown_timeout(Duration::from_secs(2))` (`main.rs:553`) times out after 2 s because `engine_user_purge` is still blocked in `rx.recv_timeout(30s)` holding `Arc<Scheduler>` -> `Arc<dyn Backend>`.
  4. `drop(backend_owner)` (`main.rs:554`) decrements strong count from `2 -> 1` (not `0`), so `main` does not run `FfiBackend::drop` and does not call `self.queue.shutdown()`. `main` enters the 2 s poll loop at `main.rs:557-562`.
  5. **Race A (mid-teardown kill):** If the prefill step finishes at `t = 2.5 s`, the detached blocking thread returns and drops the last `Arc<dyn Backend>`. In Rust's `alloc::sync::Arc::drop`, `strong_count` decrements `1 -> 0` *before* `LiveRuntimeBackend::drop` -> `FfiBackend::drop` -> `hm_engine_destroy` begins executing. Within 10 ms, `main.rs:558` sees `backend_weak.strong_count() == 0`, breaks silently (without logging the `strong_count > 0` warning), flushes stdio, and calls `unsafe { _exit(exit_code) }`, killing `hm_engine_destroy` mid-execution (`kCmdShutdown` to ranks 1 and 2, `snapshot_shutdown`, GPU scrub, `hm_rdma_engine_destroy`).
     - Standalone Rust repro matching `main.rs:554-562` output:
       `At _exit() point: strong_count=0, drop_finished=false`
       `After worker thread finished: drop_finished=true`
  6. **Race B (unwoken 30 s wait):** If the step takes > 4 s or the worker is wedged, `self.queue.shutdown()` was never called to abort queued `PurgeUser` controls, so `main` exhausts both 2 s waits, logs `strong_count=1`, and calls `_exit`, skipping `hm_engine_destroy` entirely.
- **Suggested fix:**
  1. Add a `fn begin_shutdown(&self) {}` method on `trait Backend` (implemented by `FfiBackend` and `LiveRuntimeBackend` to call `self.queue.shutdown()` and wake `EngineWorker`), and check `self.queue.is_closed()` before popping further `QueueControl::PurgeUser` entries in `EngineWorker::run` (`ffi.rs:3844`) so `take_all()` fails queued purge acks immediately. Call `backend_owner.begin_shutdown()` right after `rt.block_on` returns and before `rt.shutdown_timeout(Duration::from_secs(2))`.
  2. Replace the broken `backend_weak.strong_count() == 0` poll (`main.rs:557-568`) with a real drop-completion signal (`Arc<(Mutex<bool>, Condvar)>`) notified *after* `hm_engine_destroy` returns (for example, wrapping `backend` in a small `ShutdownTrackedBackend` whose `Drop` drops `self.inner.take()` first and only then sets the flag and notifies the condvar), waiting up to a bounded teardown budget (e.g., 8 s) whenever `drop(backend_owner)` was not the final owner.
  3. Add a unit test verifying that a slow `Backend::drop` running on a detached blocking thread finishes before `main` exits the wait.

---

## 4. Should Fix (Non-Blocking)

1. **`control-plane/src/http.rs:4441-4445` (Bare LF in keep-alive test):** The HTTP/1.1 request in `shutdown_drains_keepalive_and_drops_backend_before_exit` embeds raw `\n` line endings instead of RFC 9112 CRLF (`\r\n`), unlike `test_http` at `http.rs:2633`. It only passes today because `hyper`/`httparse` currently parses bare LF leniently. Use explicit `b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n"`.
2. **`control-plane/src/main.rs:414-454` (Post-`build_backend` startup errors bypass `_exit`):** `build_armor()?`, `build_audio()?`, `configured_env("HALOMESH_TRACE_SINK_URL")?`, and `tokio::runtime::Builder::...build()?` run after `build_backend(&tokenizer_path)?` has already loaded shards, connected RDMA, and started C++ background threads (`snapshot_start`, `prefetch`, `prefill_worker`, `hb_thread`). If any of those fail, `?` returns normally from `main` (running libc `atexit` destructors instead of `_exit(1)`). Move env parsing, runtime creation, and `build_armor`/`build_audio` before `build_backend` (which also fails fast before shard load) or route post-backend errors through the same `drop(...) + flush + _exit(1)` path.
3. **`control-plane/src/main.rs:513-534` (Watchdog headroom and `active` drop timing):**
   - Drop `active` explicitly before `tokio::time::sleep(Duration::from_millis(250)).await` so the shutdown future holds no strong `Arc<dyn Backend>` during the 503 flush sleep.
   - Worst-case sequential fatal teardown can take `0.25 s` (503 flush) + up to `2 s` (`rt.shutdown_timeout`) + up to `6-8 s` (C++ `wait_stream_quiesce` 2 s + `snapshot_shutdown` 2 s when `!wedged` + `stop_prefill_worker_bounded` 2 s + `prefetch.stop_bounded` 2 s) = `8.25-10.25 s`, slightly above the 8 s watchdog. Consider raising the fatal watchdog to 10-12 s if you want worst-case bounded C++ teardown to complete before forced `_exit(1)`.

---

## 5. Audited Seams That Passed

| Seam | Status | Evidence |
|---|---|---|
| Open HTTP/1.1 keep-alive connection (`LN-REV9`) | **PASS** | Verified against pinned `axum-0.8.9/src/serve/mod.rs:378-404` and `tokio-1.55.0/src/runtime/runtime.rs:472-476`, `worker.rs:515-670`, `blocking/pool.rs:318-341`. `main` holds `backend_owner` across `rt.block_on`; `rt.shutdown_timeout(2s)` closes the multi-thread scheduler (dropping tasks between `axum` lines 403 and 404) and joins worker threads before `drop(backend_owner)` runs `FfiBackend::drop` synchronously on `main`. |
| Timed-out non-stream and stream requests (`LDU-REV9`) | **PASS** | `PublishCtx { cache, keys }` replaces `state_for_task: AppState` in both `on_complete` closures (`http.rs:1198-1230, 1401-1434`). `SseState` (`http.rs:1541`) now holds `Arc<FabricGate>` instead of `Arc<Scheduler>`. Verified every captured variable in both closures and `scheduler.rs:1190-1197`: zero `Scheduler`/`Backend` refs remain. |
| Active Armor `spawn_blocking` task (`LDU-REV9`) | **PASS** | `CancelArmorOnDrop` (`http.rs:627`) and `run_armor`'s `spawn_blocking` closure (`http.rs:654-673`) now capture `Arc<FabricGate>` instead of `Arc<Scheduler>`. Hung Armor calls cannot pin `Backend`. |
| `FfiBackend::drop` self-join guard (`LDU-REV9`) | **PASS** | `ffi.rs:1847-1852` detects `current().id() == handle.thread().id()`, logs, and returns before `join()` and `destroy(self.ctx)` (preventing `EDEADLK` panic and mid-frame UAF; `-Wl,-z,nodelete` keeps `.so` mapped). |
| `fatal_watch` with `Weak<dyn Backend>` | **PASS** | `main.rs:418, 513-535` upgrades per 500 ms tick and exits on `None` or `!active.is_available()`. (See Should Fix #3 to drop `active` before the 250 ms sleep.) |
| `SIGINT` and `SIGTERM` (`R-5`) | **PASS** | `main.rs:483-506` selects on `ctrl_c()` and `SignalKind::terminate()`, falling back cleanly to `pending()` if `SIGTERM` registration fails. |
| Startup errors inside `rt.block_on` (`TraceSink::spawn`, `TcpListener::bind`) | **PASS** | `main.rs:458-476, 570-582` runs `TraceSink::spawn` inside Tokio runtime context (required by `tokio::spawn` at `trace_sink.rs:185`) and routes `serve_result` errors through `rt.shutdown_timeout(2s)`, `drop(backend_owner)`, stderr log, flush, and `_exit(1)`. |
| `worker_config.hpp` uniform early `_exit` | **PASS** | `worker_config.hpp:89-126` calls `hm_engine_destroy(eng); std::fflush(nullptr); _exit(code);` on all four post-`hm_engine_create` error paths. Pre-create returns (`:58, :73`) have no engine/GPU/RDMA state. Both callers (`worker.cpp:4` and `fabric_parity.cpp:352` via `test_runtime.cpp:7751` `--fabric-parity`) are standalone process entry points. |
| Existing tests intact | **PASS** | 0 removed `#[test]`/`#[tokio::test]` attributes, 0 `#[ignore]` added across `eval10-delta.diff`; both new regression tests assert real behavior and fail against `eval9` (once `http.rs:4325` compiles). |

---

## 6. Red-Flag, Performance, ML Integrity & Privacy Scans (`eval10-delta.diff`)

- **Privacy scan (`ops/check_privacy.py --files` on all 5 touched files + `eval10-delta.diff`):** 0 hits (exit 0). Separate regex scan for `/home/`, `/Users/`, emails, private IPs, secrets, `TODO`/`FIXME`, `dbg!`, `println!`, and `#[ignore]` on all 427 added lines of `eval10-delta.diff`: 0 hits.
- **ML integrity scan (`ml_redflag_scan.py` on `eval9 -> eval10` delta):** 0 hits (exit 0). Zero model weights, precision, sampling, or eval logic modified.
- **Performance slowdown scan (`perf_redflag_scan.py` on `eval9 -> eval10` delta):** 18 hits (3 `HIGH`, 15 `CHECK`), all cold-path or test-only, zero hot-path regressions:
  - `SLEEP_OR_SPIN` (3 `HIGH` at `main.rs:523, 531, 561`): **Justified** (fatal watchdog, 503 flush delay, shutdown poll; none on inference hot path; note `:561` should be replaced per Blocker #2).
  - `LOCK` (6 `CHECK` at `http.rs:563, 4329, 4365, 4369, 4477, 4524`): **False positive** (`:563` is the pre-existing `publish_checkpoint` cache lock refactored from `state.cache` to `ctx.cache`; the other 5 are inside `#[cfg(test)]`).
  - `REMOVED_FAST_PATH` (4 `CHECK` at `main.rs:373, 470, 471, 475`): **False positive** (`main()` startup/shutdown refactoring only).
  - `LOGGING_IN_PATH` (5 `CHECK` at `ffi.rs:1848`, `main.rs:515, 524, 564, 573`): **Justified** (shutdown/fatal/self-join stderr diagnostics only).
- **Hot-path overhead:** Zero locks, allocations, syncs, or logs added per token. Replacing `state.scheduler.clone()` with `state.scheduler.fabric_gate_arc()` keeps the same single `Arc::clone` cost per request/stream.
- **Not verified (out of scope for read-only CPU-only review):** C++/HIP `gfx1151` cross-build, `ctest`, `audit_isa.py`, integration tests requiring `HALOMESH_TOKENIZER_PATH` (`http_gateway.rs`), and 3-rank cluster hardware parity/benchmark gates (`TTFT`, decode `tok/s`, prefill `tok/s`, greedy/sampled parity).

---

## 7. Final Verdict

**`BLOCK`**

Fix Blocker #1 (`control-plane/src/http.rs:4325`: `crate::scheduler::AdmissionLease`) and Blocker #2 (`control-plane/src/main.rs:554-568` + `Backend::begin_shutdown()` / drop-completion signal so `engine_user_purge` cannot cause `_exit` to kill `hm_engine_destroy` mid-flight), re-run Stage 1 (`cargo test`, `cargo clippy --all-targets -- -D warnings`, `cargo fmt --check`), and re-submit for Stage 4 sign-off.
