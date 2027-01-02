# Independent an independent reviewer Stage 4 Pre-Deploy Sign-Off Review: `eval11`

**Verdict: `APPROVE`**

`eval11` cleanly fixes both `eval10` blockers (`LN-REV10` + `LDU-REV10` Blocker #1 at `http.rs:4325`, and `LN-REV10` Blocker #2 in `ffi.rs` + `main.rs`) along with the non-blocking notes from `eval10`. Digests, zero-fuzz forward and reverse patch apply, `cargo fmt --check`, `cargo clippy --offline --all-targets -- -D warnings`, `cargo test --offline --lib` (92/92 including all 3 shutdown regression tests), `control-plane/core` tests (4/4), and all red-flag/privacy/litter scans pass with zero tracked edits.

---

## 1. What This Change Does

`eval11` is a 5-file delta (`+553/-99` lines, 969 diff lines) layered directly on top of `eval9` (`db0143abed1c91c5c69f984f0cd69f7df934949d` plus 24 overlay files). It carries forward all `eval10` fixes for keep-alive drain, callback and Armor `Arc<Scheduler>` pins, `SIGTERM` handling, the `FfiBackend::drop` self-join guard, and uniform `worker_config.hpp` `_exit` teardown, and replaces the broken `strong_count() == 0` shutdown poll with a real post-`hm_engine_destroy` completion signal (`Backend::begin_shutdown` + `Backend::drop_signal` + RAII `NotifyOnDrop`). It also fixes the `AdmissionLease` import error in the test suite and cleans up startup ordering, watchdog headroom, CRLF framing, and shutdown diagnostics.

### Changes and Why (`eval9 -> eval11` Delta)

| Area / File | What Changed | Why |
|---|---|---|
| `control-plane/src/scheduler.rs:835-837` | Added `Scheduler::fabric_gate_arc(&self) -> Arc<FabricGate>` | Lets `SseState`, `armor_gate`, `run_armor`, and `CancelArmorOnDrop` hold only the fabric gate instead of pinning `Arc<Scheduler>` and `Arc<dyn Backend>` |
| `control-plane/src/ffi.rs:1262-1270, 1839, 1849-1884, 1921, 4131-4137, 4642-4648` | Added `Backend::begin_shutdown` and `Backend::drop_signal` on `trait Backend`, `FfiBackend`, and `LiveRuntimeBackend`; added `shutdown_done: Arc<(Mutex<bool>, Condvar)>` notified via a local `NotifyOnDrop` guard in `FfiBackend::drop`; kept the self-join guard and updated its log to mention skipped destroy | Wakes/closes the engine queue before Tokio runtime drain and guarantees `main` only sees teardown completion strictly after `hm_engine_destroy` returns (or on self-join early return/unwind) |
| `control-plane/src/http.rs:32, 549-773, 1198-1869, 3840, 4299-4598` | Replaced `state_for_task: AppState` with `PublishCtx { cache, keys }` in stream and non-stream `on_complete` closures; switched `SseState`, `armor_gate`, `run_armor`, and `CancelArmorOnDrop` to `Arc<FabricGate>`; fixed `DropProbeBackend::submit_async` to use `crate::scheduler::AdmissionLease`; fixed keep-alive test CRLF; added `drop_signal_waits_for_slow_destroy_after_strong_count_reaches_zero` | Strips `Backend` refs from queued callbacks, streams, and detached Armor tasks; fixes `eval10` E0603 test compile failure; proves the condvar wait stays blocked past `strong_count == 0` until a slow `Drop::drop` completes |
| `control-plane/src/main.rs:6-7, 373-607` | Replaced `#[tokio::main]` with explicit multi-thread `Runtime` + `rt.block_on`; moved `HALOMESH_TRACE_SINK_*` env reads, `build_armor`, `build_audio`, and `rt.build()` before `build_backend`; kept `backend_owner`/`armor_owner`/`audio_owner` on `main`; switched `watch_backend` to `Weak<dyn Backend>` and added `drop(active)` before the 250 ms 503 flush sleep; logged `SIGTERM` registration errors; raised fatal watchdog to 12 s; called `backend_owner.begin_shutdown()` before `rt.shutdown_timeout(2s)`; waited up to 7 s on `backend_drop_done` condvar before flush + `_exit` | Drains `axum` keep-alive and blocking tasks before teardown, keeps all post-`build_backend` errors on the `_exit(1)` path, gives fatal teardown enough budget under worst-case C++ cleanup, and stops `_exit` from racing an in-flight `hm_engine_destroy` |
| `kernels/runtime/src/worker_config.hpp:90-126` | Changed all four post-`hm_engine_create` failure paths (`load_shards`, missing `HALOMESH_KEY`, invalid `HALOMESH_LINK0/1`, `connect_fabric`) to call `std::fflush(nullptr); _exit(code);` after `hm_engine_destroy(eng)` | Keeps all post-create worker exits uniform and bypasses OpenSSL/ROCm static destructors |

---

## 2. Verified Inputs, Digests, Patch Apply, and Build/Test Results

All checks ran read-only on CPU 6 (`taskset -c 6`), with zero tracked edits and zero GPU or cluster access:

| Check | Result |
|---|---|
| Base commit (`HaloMesh-dspine2`) | `db0143abed1c91c5c69f984f0cd69f7df934949d` (VERIFIED) |
| `eval11/overlay.patch` SHA-256 | `adeb85dc718f163a94e3b5cdc0b06fd4404f3d141e5a69661a8fc6912a7beef8` (EXACT MATCH; 24 files) |
| `eval11-delta.diff` SHA-256 | `46c419d65eacba0bcd4787528c76f27bbf0679e4104903fa18fcf0d012ab69d4` (EXACT MATCH; 5 files, 969 lines) |
| `eval11/parts.sha256` (`304d303b...`) | 6/6 OK (verified from study root) |
| `eval11/inputs.sha256` (`6cbd3a78...`) | 6/6 OK |
| `eval11/kernels.sha256` (`318f29b0...`) | 6/6 OK |
| Zero-fuzz forward apply onto fresh `db0143ab` archive | `git apply --check -C3 --whitespace=error-all` and `patch --dry-run -p1 --fuzz=0`: 24/24 files OK, 0 fuzz |
| Applied tree vs `eval11/expected.sha256` (`1a07996a...`) | 433/433 files OK |
| Zero-fuzz reverse apply (rollback check) | `git apply -R --check -C3`: 24/24 files OK (overlay) and 5/5 files OK (delta) |
| Strict `eval9 + eval11-delta == eval11` check | `diff -ru`: byte-for-byte identical (0 drift outside `eval11-delta.diff`) |
| `cargo fmt --manifest-path control-plane/Cargo.toml --check` | PASS (exit 0) |
| `cargo clippy --offline --manifest-path control-plane/Cargo.toml --all-targets -- -D warnings` | PASS (exit 0, 0 warnings) |
| `cargo test --offline --manifest-path control-plane/Cargo.toml --lib` | PASS (92 passed, 0 failed, 0 ignored in 0.35 s; all 3 new shutdown tests verified passing in 0.16 s) |
| `cargo test --offline --manifest-path control-plane/core/Cargo.toml` | PASS (4 passed, 0 failed, 0 ignored in 0.00 s) |
| `cargo test --offline --manifest-path control-plane/Cargo.toml --no-run` | PASS (lib, bin, and all 11 integration test binaries compile cleanly) |

---

## 3. Prior Blockers and Non-Blocking Items Closure Audit

### Blocker #1 (`LN-REV10` + `LDU-REV10`, `http.rs:4325`): CLOSED
- `DropProbeBackend::submit_async` now uses `Option<Arc<crate::scheduler::AdmissionLease>>` (`http.rs:4343` in postimage).
- Verified directly: `cargo clippy --offline --all-targets -- -D warnings`, `cargo test --offline --lib`, and `cargo test --offline --no-run` all build and pass with zero errors or warnings.

### Blocker #2 (`LN-REV10`, `main.rs` + `ffi.rs`): CLOSED
- **Exact Rust drop order trace (`ffi.rs:1849-1884`):**
  1. `FfiBackend::drop(&mut self)` binds `let _notify = NotifyOnDrop(self.shutdown_done.as_ref());` (`ffi.rs:1860`) as a named local variable (not wildcard `_`), so it stays live for the entire body of `drop`.
  2. `self.queue.shutdown();` runs (`ffi.rs:1862`).
  3. `self.worker` is taken and joined (`ffi.rs:1863-1876`), or returns early if dropped on the worker thread itself (preventing `EDEADLK` self-join and mid-frame UAF).
  4. `unsafe { destroy(self.ctx) }` (`hm_engine_destroy`) executes to completion (`ffi.rs:1877-1883`).
  5. Only when `FfiBackend::drop` exits (normal return, self-join early return, or unwind) does `_notify` drop, locking `mu`, setting `*done = true`, and calling `cv.notify_all()` under the lock (zero lost-wakeup race with `cv.wait_timeout_while` at `main.rs:568-571`).
- **Detached `engine_user_purge` outliving `rt.shutdown_timeout(2s)`:**
  - `main.rs:560` calls `backend_owner.begin_shutdown()` before `rt.shutdown_timeout(2s)`, so new purge controls fail closed immediately and an idle worker wakes up right away.
  - If an in-flight `engine_user_purge` blocking task still outlives the 2 s runtime drain, `drop(backend_owner)` (`main.rs:562`) decrements strong count `2 -> 1`, and `main.rs:565-576` blocks on `backend_drop_done` for up to 7 s (`wait_timeout_while(..., |finished| !*finished)`).
  - When `engine_user_purge` finishes and drops the last `Arc<Scheduler>` -> `Arc<dyn Backend>` on its blocking thread, `strong_count` hits 0 before `FfiBackend::drop` runs, yet `main` stays parked on the condvar until `NotifyOnDrop` fires strictly after `hm_engine_destroy` returns.
  - In the normal case where `main` is the last owner, `drop(backend_owner)` runs `FfiBackend::drop` synchronously and sets `*done = true` before `main.rs:565` executes, so `wait_timeout_while` returns immediately with zero delay.
- **`LiveRuntimeBackend` delegation and field drop order (`ffi.rs:4425-4428, 4642-4648`):**
  - `LiveRuntimeBackend` explicitly delegates both `begin_shutdown` and `drop_signal` to `self.inner`.
  - Struct field order is `inner: FfiBackend` followed by `_lib: DlLibrary`, with no custom `Drop` impl on `LiveRuntimeBackend`. Rust drops struct fields in declaration order, so `FfiBackend::drop` (worker join + `hm_engine_destroy` + `NotifyOnDrop`) finishes strictly before `DlLibrary::drop` (`dlclose`). `libhalomesh_runtime.so` is also linked with `-Wl,-z,nodelete` (`kernels/runtime/CMakeLists.txt:93`), so `dlclose` never unmaps `.text` or runs static destructors.

### Non-Blocking Items from `eval10`: CLOSED
- Keep-alive test uses RFC 9112 CRLF (`http.rs:4463`).
- Third regression test `drop_signal_waits_for_slow_destroy_after_strong_count_reaches_zero` added (`http.rs:4562-4598`) and verified passing.
- `HALOMESH_TRACE_SINK_*`, `build_armor()?`, `build_audio()?`, and `rt.build()?` now execute before `build_backend(&tokenizer_path)?` (`main.rs:414-424`), with zero `?` operators between `build_backend` and `rt.block_on`.
- `drop(active)` releases the upgraded `Arc<dyn Backend>` before the 250 ms flush sleep (`main.rs:521`).
- Fatal watchdog raised from 8 s to 12 s (`main.rs:532`), sitting cleanly above `0.25 s + 2 s + 7 s = 9.25 s` (and bounded C++ teardown).
- `SIGTERM` registration error is logged to stderr before falling back to `pending()` (`main.rs:490-496`).
- Self-join guard log now states `"skipping self-join and destroy"` (`ffi.rs:1871`).

---

## 4. Audited Seams That Passed

| Seam | Status | Evidence |
|---|---|---|
| Open HTTP/1.1 keep-alive connection (`LN-REV9`) | PASS | `main` holds `backend_owner` across `rt.block_on`; `rt.shutdown_timeout(2s)` drains Tokio tasks before `drop(backend_owner)`. |
| Timed-out non-stream and stream requests (`LDU-REV9`) | PASS | `PublishCtx { cache, keys }` replaces `state_for_task: AppState` in both `on_complete` closures (`http.rs:1198-1230, 1401-1434`); `SseState` holds `Arc<FabricGate>`. Zero `Scheduler`/`Backend` refs remain. |
| Active Armor `spawn_blocking` task (`LDU-REV9`) | PASS | `CancelArmorOnDrop` (`http.rs:625`), `run_armor` (`http.rs:640-690`), and `armor_gate` (`http.rs:758`) hold only `Arc<FabricGate>`. |
| Startup errors inside `rt.block_on` (`TraceSink::spawn`, `TcpListener::bind`) | PASS | Routed through `serve_result` -> `begin_shutdown()` -> `rt.shutdown_timeout(2s)` -> `drop(backend_owner)` -> `drop_signal` wait -> stderr log -> flush -> `_exit(1)`. |
| `worker_config.hpp` uniform early `_exit` | PASS | All four post-`hm_engine_create` error paths (`worker_config.hpp:89-126`) call `hm_engine_destroy(eng); std::fflush(nullptr); _exit(code);`. |
| Existing tests intact | PASS | 0 `#[test]`/`#[tokio::test]` removed, 0 `#[ignore]` added, +3 shutdown regression tests added (92/92 lib tests pass). |

---

## 5. Non-Blocking Observations (Optional Follow-Up)

1. **Already-queued `QueueControl::PurgeUser` during shutdown (`ffi.rs:3870, 3991`):** `JobQueue::shutdown()` marks the queue closed and wakes the worker, so new `push_control()` calls fail immediately. If a `PurgeUser` was already pushed into `state.controls` behind a running prefill step before `begin_shutdown()`, `EngineWorker::run` pops and executes it at line 3870 before checking `if self.queue.is_closed()` at line 3991. On healthy clusters this finishes the tenant KV scrub cleanly, and on fatal clusters `was_broken` skips `purge_scope` and fails closed immediately. Only if peer ranks vanish simultaneously without `fabric_fatal` set yet could `hm_engine_revoke_scope` wait on the RDMA timeout; `main` still stays bounded by the 7 s `drop_signal` wait (and 12 s fatal watchdog). Checking `self.queue.is_closed()` before `pop_control()` in a later cleanup would let `take_all()` fail already-queued shutdown purges right away.
2. **Direct `FfiBackend::drop` signal unit test (`http.rs:4562-4598`):** The new test proves the condvar wait logic using `DropProbeBackend`, while `FfiBackend::drop`'s `NotifyOnDrop` order is verified by inspection. Adding a small unit test in `ffi.rs` with a slow fake `HmEngineDestroyFn` would pin `FfiBackend`'s own `NotifyOnDrop` behavior against future refactors.
3. **Detached Armor/Audio blocking tasks (`main.rs:563-564`):** Only `backend` has a `drop_signal()` wait; a detached Armor or Audio `spawn_blocking` call that outlives `rt.shutdown_timeout(2s)` can be terminated by `_exit` before `hm_armor_close`/`hm_audio_worker_close` runs (safe against atexit races, noted for completeness).

---

## 6. Red-Flag, Performance, ML Integrity, Litter & Privacy Scans (`eval9 -> eval11`)

- **Privacy scan (`ops/check_privacy.py --files` on all 5 touched files + `eval11-delta.diff`):** PASS (0 hits, exit 0). Separate regex scan across all 553 added lines for `/home/`, `/Users/`, emails, private IPv4/Tailscale ranges, `TODO`/`FIXME`, `dbg!`, `\bprintln!`, and `#[ignore]`: 0 hits.
- **ML integrity scan (`ml_redflag_scan.py` on `eval9 -> eval11`):** PASS (0 hits, exit 0). Zero weight, precision, sampling, or eval logic modified.
- **Litter scan (`find_litter.py` on `eval9 -> eval11`):** PASS (0 candidates, exit 0).
- **Performance slowdown scan (`perf_redflag_scan.py` on `eval9 -> eval11`):** 29 hits (5 `HIGH`, 24 `CHECK`), zero hot-path regressions:
  - `SLEEP_OR_SPIN` (5 `HIGH`): `http.rs:4310, 4576` (**False positive**, inside `#[cfg(test)]`); `main.rs:532, 540, 584` (**Justified**, 12 s fatal watchdog, 250 ms shutdown 503 flush, and fallback poll when `drop_signal()` is `None`, all strictly off the inference path).
  - `LOCK` (14 `CHECK`): `ffi.rs:1855, 1921` and `main.rs:569` (**Justified**, one-time init and process teardown condvar only); `http.rs:563` (**False positive**, existing `publish_checkpoint` cache lock refactored from `state.cache` to `ctx.cache`); `http.rs:4314, 4347, 4383, 4387, 4429, 4495, 4500, 4545, 4569, 4586` (**False positive**, all inside `#[cfg(test)]`).
  - `REMOVED_FAST_PATH` (4 `CHECK` at `main.rs:373, 470, 471, 475`): **False positive** (`main()` startup/shutdown refactoring only).
  - `LOGGING_IN_PATH` (6 `CHECK` at `ffi.rs:1870`, `main.rs:524, 533, 574, 587, 597`): **Justified** (self-join, fatal fault, and shutdown stderr diagnostics only).
- **Hot-path overhead:** Zero locks, allocations, syncs, or logs added per token.
- **Not verified (out of scope for read-only CPU-only review):** C++/HIP `gfx1151` cross-build, `ctest`, `audit_isa.py`, integration tests requiring `HALOMESH_TOKENIZER_PATH` (`revocation_purge_contract.rs`, `timeout_lease.rs`, `http_gateway.rs`, etc. compiled cleanly via `--no-run` and require the published tokenizer path at runtime), and 3-rank cluster hardware parity/benchmark gates (`TTFT`, decode `tok/s`, prefill `tok/s`, greedy and sampled parity).
- **Cleanup & freshness:** Temporary extract and Cargo target directory (`/tmp/hm-eval11-a-IBu1Ps`) removed and verified absent. Pinned `eval11` digests re-verified unchanged at end of review; zero tracked files modified in the workspace.

---

## 7. Final Verdict

**`APPROVE`**
