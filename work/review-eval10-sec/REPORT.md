[Local workflow details omitted.]

Date: 2026-12-29 (UTC)
Scope: `eval9 -> eval10` delta (5 files, 798 lines) on top of base `db0143ab`, full eval10 postimage audit, CPU pinned to core 2, zero tracked edits.
Method: SHA/apply verification in `/tmp/halomesh`, line-by-line delta + postimage trace against pinned `axum-0.8.9`, `hyper-1.13.1`, `tokio-1.55.0` sources, plus `cargo check`/`cargo test` in a temp copy.

## Verdict

**`BLOCK`**

One concrete, one-line compile blocker in the new regression test: `control-plane/src/http.rs:4325` names `crate::ffi::AdmissionLease`, but `ffi.rs:22` is a private `use crate::scheduler::{AdmissionLease, ...}`. `cargo test --lib` fails E0603 before running any test. Everything else in the eval10 seam (both LDU-REV9 and LN-REV9 fixes, shutdown ordering, self-join guard, test2 mutation fail, worker_config) verifies clean. After changing that one path to `crate::scheduler::AdmissionLease`, all 91 lib tests compile/pass and all integration test binaries compile. Fix + recompute overlay/delta/expected/parts SHA.

---

## 1. Pinned inputs + clean apply

| Check | Result |
|---|---|
| `eval10/overlay.patch` SHA-256 | `ea40a45bab57f30d5cdc7dbe249fa20a1c47c587d27953cddecc55905a1d3558` = expected |
| `eval10-delta/eval10-delta.diff` SHA-256 / size | `56414000cd0a0cb58536259a9033ce37821d070a3be1c11ad476952422fd4a52` / 798 lines, 5 files = expected + `parts.sha256` |
| `eval10/parts.sha256` SHA-256 + contents | `57020017ed618c2bcfb315ffe1c4a655f737c261ea74245cd4e866955252982d`; `sha256sum -c parts.sha256` 6/6 OK (incl. eval9/eval10 deltas) |
| `inputs.sha256` / `kernels.sha256` | all OK; `expected.sha256` digest `eaa956...` matches itself |
| Base + `overlay.patch` (`--whitespace=error-all`) | 433/433 files match `expected.sha256`; reverse apply OK |
| Base -> eval9 overlay + `eval10-delta.diff` | 433/433 match eval10 `expected.sha256`; forward + reverse `git apply --check` OK (zero fuzz); reverse restores eval9 exact |
| `git diff --check` / `cargo fmt --check` | clean (fmt on temp postimage) |

## 2. Blocker: test target does not compile

- `control-plane/src/http.rs:4325` (delta line 275): `_lease: Option<Arc<crate::ffi::AdmissionLease>>,`
- `control-plane/src/ffi.rs:22`: `use crate::scheduler::{AdmissionLease, ...}` (private import); struct is `pub struct AdmissionLease` at `control-plane/src/scheduler.rs:653`.
- Repro: `cargo test --offline --manifest-path control-plane/Cargo.toml --lib --no-run` -> `error[E0603]: struct import AdmissionLease is private` at `src/http.rs:4325:44` (only error). `cargo check --lib --bins` is clean, so the binary builds; the new test module is what breaks.
- One-line fix: `_lease: Option<Arc<crate::scheduler::AdmissionLease>>,` (or import `AdmissionLease` in tests). With that edit: `cargo test --lib` = 91 passed / 0 failed in 0.25 s; `cargo test --no-run` builds all 12 integration test binaries too.

## 3. Capture/drop closure audit (LDU-REV9 / LN-REV9)

- `PublishCtx { cache, keys }` at `http.rs:549-552`; `publish_checkpoint` takes `&PublishCtx` `:554-583`; instantiated non-stream `:1198` and stream `:1401`; closures `:1213` / `:1417`. `state_for_task` is gone from `http.rs`. Closure captures only: `publish_ctx` (`Arc<Mutex<PrefixCache>>` + `Arc<KeyStore>`), `auth_task` (`AuthContext` is 4 scalar fields, `keys.rs:65-70`), token/image Vecs, `lease` (`PrefixCache` only `http.rs:228-240`), `leader` (`CoalescerInner`), `broken: Arc<AtomicBool>`, oneshot/ring/guard. Zero `Scheduler` / `Backend` refs.
- `CancelArmorOnDrop` `:625-637` = `Arc<ArmorCancel>` + `Arc<FabricGate>`; `run_armor` `:640-692` clones only gate into `spawn_blocking`; `armor_gate` `:758-760` takes gate; `SseState` `:1527-1542` stores `fabric_gate` + `armor`, no scheduler; test fixture `:3840` uses `fabric_gate_arc()`. `FabricGate` itself (`scheduler.rs:102-106`) is just `Mutex<FabricState>` + `Condvar`, no backref. `fabric_gate_arc()` `scheduler.rs:835-837` is a plain Arc clone.
- Remaining strong refs in `http.rs`/`main.rs`: `main` owners `backend_owner:416`, `armor_owner:420`, `audio_owner:422`; watcher `watch_backend: Weak` `:418` with `upgrade()` only inside 500 ms tick `:513` (the `Some(active)` Arc lives through the fatal arm's 250 ms sleep, drops on `break` before serve returns); per-connection `AppState` via Router; audio `spawn_blocking` `http.rs:2072-2075` holds only `Arc<dyn AudioBackend>`; admin purge `spawn_blocking` `:2447-2448` holds `Arc<Scheduler>` transiently (only outliving-runtime source, see residual R1). Test-only `state.clone()` at `:3690`.

## 4. Shutdown matrix (`main.rs:373-582`)

- (a) Ctrl-C / SIGTERM + idle keepalive: sync `fn main` -> `rt.block_on` `:457`; `stop_signal` handles `ctrl_c` + `SignalKind::terminate()` `:485-507`; graceful shutdown closes connections; `serve` returns once `close_tx` receivers drop (`axum-0.8.9/serve/mod.rs:289-313,403-404`); `rt.shutdown_timeout(2s)` `:553` drains connection tasks, blocking tasks and Tokio worker threads (Tokio 1.55 spawns worker threads as blocking-pool tasks, `multi_thread/worker.rs:515`; `BlockingPool::shutdown` joins them when `shutdown_rx.wait(timeout)` succeeds). Because `backend_owner` is held until `:554`, any task drop during drain only decrements; `drop(backend_owner)` on main is last and runs `FfiBackend::drop`/`hm_engine_destroy` synchronously, `:557-568` sees `strong_count()==0`, flush `:577-578`, `_exit(0)` `:582`. SIGTERM now exits 0 cleanly (R-5 closed).
- (b) Timed-out request with queued completion: `on_complete` holds no backend; worker `Job` can outlive handler holding only `PublishCtx` etc. `FfiBackend::drop` queue.shutdown -> join worker -> destroy runs on main; test2 proves.
- (c) Fatal watchdog: watcher Weak does not pin backend; sets `fatal_exit` `:518`, 8 s detached force-exit `:522-529`, 250 ms flush sleep `:531`, graceful stop, exit code 1 `:571-582`. Clean if teardown fits 8 s (see R2).
- (d) `bind()` / `TraceSink::spawn()` failure: error is `?` inside the `block_on` async block (`:460`, `:476`) -> `serve_result=Err`; state/app plus trace task drop/cancel under `shutdown_timeout` `:553`; owners drop on main `:554-556` -> `hm_engine_destroy`; log `server error` `:573`; flush; `_exit(1)`. `TraceSink::spawn` parse failure happens before `tokio::spawn` (`trace_sink.rs:168-171`). Early env-parse errors before runtime creation (`:378-450`) still return normal `Err` (residual R4).
- (e) `FfiBackend::drop` `ffi.rs:1838-1862`: `queue.shutdown()` then take handle; `current.id == handle.thread().id()` logs and returns before `join()`/`destroy`; avoids self-join panic/abort, fails closed leaking ctx until process exit; `-z,nodelete` protects `_lib` drop. Log wording only says self-join, not that destroy is skipped (cosmetic).

## 5. New tests (`http.rs:4403`, `:4475`)

- Both are plain `#[test]` with manual 2-worker runtime; no `sleep` in test bodies (only `test_http` 5 s read timeout and 50 ms configured backend timeout). Zero removed tests in delta; +2.
- `timed_out_request...`: mutation test = re-add `state.clone()` pin into non-stream `on_complete` -> fails deterministically at `:4533` `"outstanding on_complete callback must not pin Backend"`; clean passes. Strong regression.
- `shutdown_drains_keepalive...`: mutation = delete `rt.shutdown_timeout(2s)` -> **200/200 pass** pinned CPU2. It is race-only because axum drops `conn` in the same poll right after `drop(close_rx)` (`serve/mod.rs:403-404`), so main usually wakes after Router/AppState already gone. It guards drop-to-zero ordering but would not reliably catch removing the drain. Non-blocking test weakness (R5).

## 6. `worker_config.hpp` early `_exit`

- Four changed paths `:87-91` (load_shards), `:99-103` (missing key), `:109-113` (bad links), `:122-126` (connect fabric): all `hm_engine_destroy(eng)` -> `std::fflush(nullptr)` -> `_exit(code)`. Includes `<cstdio>` + `<unistd.h>` present (`:5-8`); no locks/fds owned in this file; final run path `:129-137` unchanged ordering (flush stderr on error, destroy, flush null, `_exit`). No skipped destroy on new paths.
- Remaining old normal returns: missing index/text `:51-58` return 2 and create-fail `:63-73` return 1 (residual R3, pre-GPU/no worker).

## 7. Privacy / hot-path / integrity scan

- Delta added lines: 0 hits for `/home/`, `/Users/`, local user, emails, private IPv4, keys, TODO/FIXME/dbg/println; only test `raw_key` bearer + sink token existing paths.
- No new per-token lock/alloc/log/sync; test-only cfg additions; teardown 10 ms loop and 250 ms/8 s watchdog only shutdown; `PublishCtx` reduces clones vs AppState. No weight/GEMM/sampling changes in delta.

## 8. Non-blocking residuals

1. `main.rs:557-561` wait uses `Weak::strong_count()==0`, which flips when last `Arc::fetch_sub` hits 0 before `FfiBackend::drop` runs. Safe in normal path (owner held through drain, main last). In degraded path (spawn_blocking admin purge > 2 s timeout finishes during loop) drop runs on blocking/worker thread and main can `_exit` mid-destroy. Also `armor_owner`/`audio_owner` have no bounded wait; a detached >2 s armor/audio blocking task can skip its `close()` on `_exit`. Consider explicit drop-complete flag/waiter or a scoped guard.
2. Fatal watchdog 8 s (`main.rs:523`): 0.25 s sleep + graceful drain + 2 s runtime timeout + up to 2 s weak loop + up to 6 s C++ teardown can exceed 8 s in worst case; force-exit may cut late destroy. 8 s fixes baseline 5 vs 6 s but tight if runtime timeout + C++ both max.
3. `worker_config.hpp:58,73` two pre-engine returns still normal return (no GPU/worker spawned).
4. Pre-runtime env errors (`main.rs:378-450`) and `rt` build failure return normal `Err` (backend Sync drop happens via locals; atexit bypass not used; no detached threads yet).
5. Test1 race-only (see section 5); make deterministic with a drop barrier in connection/layer if desired.
6. `main.rs:487-497`: SIGTERM registration failure is swallowed to `pending()`, no log; SIGINT still works.
7. `ffi.rs:1848-1851`: skip log omits that `destroy` is also skipped.

---

## Verdict

**`BLOCK`** at `control-plane/src/http.rs:4325` (E0603 private `crate::ffi::AdmissionLease` in new test). Change to `crate::scheduler::AdmissionLease`, refresh `overlay.patch` / `eval10-delta.diff` / `expected.sha256` / `parts.sha256`, and eval10 clears teardown sign-off: both prior blockers are closed and the shutdown matrix behaves as designed.
