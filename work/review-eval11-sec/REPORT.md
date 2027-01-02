[Local workflow details omitted.]

Date: 2026-12-29 (UTC)
Scope: `eval9 -> eval11` delta (5 files, 969 diff lines, +553/-99) on base `db0143ab`, full postimage audit, CPU 2, zero tracked edits.
Method: digest/apply proof in `/tmp/halomesh/eval11-sec`, line-by-line trace of `JobQueue`/`EngineWorker`/`FfiBackend::drop`/`main.rs`, `cargo fmt`/`clippy --all-targets`/`test --lib` in a fresh extract, 10x repeat of the 3 new tests.

## Verdict

**`APPROVE`**

Both `eval10` blockers are closed: `crate::scheduler::AdmissionLease` fixes E0603, and `begin_shutdown()` + `NotifyOnDrop` + 7 s condvar wait remove the `strong_count == 0` mid-destroy race. All prior polish items landed. `cargo fmt --check`, `cargo clippy --offline --all-targets -- -D warnings`, and `cargo test --offline --lib` (92 passed / 0 failed) are clean on CPU 2.

## 1. Pinned inputs + clean apply

| Check | Result |
|---|---|
| Base pin (`HaloMesh-dspine2`) | `db0143abed1c91c5c69f984f0cd69f7df934949d` |
| `eval11/overlay.patch` SHA-256 | `adeb85dc718f163a94e3b5cdc0b06fd4404f3d141e5a69661a8fc6912a7beef8` = expected |
| `eval11-delta.diff` SHA-256 / size | `46c419d65eacba0bcd4787528c76f27bbf0679e4104903fa18fcf0d012ab69d4` / 969 lines, 5 files = expected + `parts.sha256` |
| `parts.sha256` SHA-256 / check | `304d303bd53d9290a954afbd94426b0cea23227a1d00aefb0141ee1244f00eec`; `sha256sum -c` 6/6 OK (digest matches entries in `inputs.sha256`/`kernels.sha256`) |
| `inputs.sha256` / `kernels.sha256` | `6cbd3a78...` / `318f29b0...`; `sha256sum -c` 6/6 OK each; `expected.sha256` digest `1a07996a...` matches both lists |
| Base + overlay (`--whitespace=error-all`) | git apply --check clean, 433/433 match `expected.sha256`; changed files vs eval9 = exactly the 5 delta files |
| Reverse overlay (`git apply -R --check -C3`) | clean |
| Base + eval9 overlay | 433/433 match eval9 `expected.sha256`; forward + reverse eval11 delta zero-fuzz clean; `eval9 + delta` byte-identical to eval11 postimage (`diff -rq`), reverse byte-identical to eval9 |
| `bash -n` on 5 eval11 scripts | clean |
| `cargo fmt --check` | exit 0 |
| `cargo clippy --offline --all-targets -- -D warnings` | exit 0, 0 warnings |
| `cargo test --offline --lib` | 92 passed, 0 failed, 0 ignored; all 3 new tests present and 10/10 repeat clean |

## 2. Blocker #1 closed (`http.rs:4325`)

- `DropProbeBackend::submit_async` now uses `Option<Arc<crate::scheduler::AdmissionLease>>`. `clippy --all-targets -D warnings` and `test --lib` both build; no E0603.

## 3. Blocker #2 closed (shutdown / purge / destroy ordering)

- `Backend::begin_shutdown` default no-op; `FfiBackend::begin_shutdown` calls `queue.shutdown()` (`closed = true`, `notify_all`); `LiveRuntimeBackend` delegates both `begin_shutdown` and `drop_signal` (inner is a plain `FfiBackend` field). `UnavailableBackend` uses defaults (`None`), poll fallback is fine since it owns no ctx.
- Wake path for a blocked `purge_sessions_ack` (`rx.recv_timeout(30s)`): worker checks queued controls at loop top, closed branch runs `take_all()` which drains controls and sends `Err(Unavailable)` on each ack, panic guard `close_and_drain()` also drains acks, and `push_control` after close fails immediately. A queued/blocked purge therefore clears as soon as the current step returns, never the full 30 s. `begin_shutdown()` runs before `rt.shutdown_timeout(2s)`, so the common case drains inside the 2 s window.
- `FfiBackend::drop`: `NotifyOnDrop(self.shutdown_done.as_ref())` is declared first, so it drops at end of the `Drop::drop` body, strictly after `handle.join()` and `unsafe { destroy(self.ctx) }`. Mutex poison recovered via `into_inner`, then `*done = true; notify_all()`. Self-join early return still drops `_notify` (signals true), so main wakes; log now says "skipping self-join and destroy". No deadlock: wait releases mutex while blocked.
- `main.rs`: owner held across block_on + drain means `FfiBackend::drop` cannot start during `rt.shutdown_timeout`; after `drop(backend_owner)` either main ran destroy synchronously (predicate already true) or a detached task holds the last Arc and runs destroy, then signals. Wait uses `wait_timeout_while(guard, 7s, |finished| !*finished)` (deadline preserved across spurious wakeups, verified with a quick probe), poisoned lock recovered, timeout warns only when `timed_out && !*guard`; `_exit` cannot pass the wait until destroy returns (or 7 s bound logs `strong_count`). Timeline bound: 250 ms flush + 2 s drain + 7 s wait = 9.25 s, or 250 ms + 2 s + 6 s synchronous destroy = 8.25 s, both under the 12 s fatal watchdog.
- Polish verified: `trace_sink_cfg`, `build_armor`, `build_audio`, `rt.build()` all before `build_backend`; `drop(active)` before 250 ms sleep; SIGTERM registration failure logged; watchdog 12 s; CRLF explicit in keepalive request; 3rd test `drop_signal_waits_for_slow_destroy_after_strong_count_reaches_zero` is deterministic (15 ms detached drop vs 80 ms Drop delay, asserts finished + dropped + strong_count 0).
- `worker_config.hpp`: all 4 post-create errors do `hm_engine_destroy` + `fflush(nullptr)` + `_exit(code)`; `<cstdio>`/`<unistd.h>` present; pre-engine returns unchanged.

## 4. Red-flag scans + non-blocking residuals

- Added lines: 0 home paths, emails, private IPs, TODO/FIXME, dbg/println, `#[ignore]`, secret literals; 0 removed tests; 3 added tests. No per-token lock/alloc/log/sync; delta only touches startup/shutdown/tests.
- N1: `NotifyOnDrop` fires at end of `FfiBackend::drop` body, before FfiBackend field drops and before `LiveRuntimeBackend._lib` `dlclose`; `hm_engine_destroy` is already done, so only cosmetic doc precision.
- N2: `armor_owner` / `audio_owner` detached `spawn_blocking` tasks still have no drop-complete wait (pre-existing, CPU/NPU close may be skipped by `_exit`).
- N3: `drop_signal() == None` keeps the 2 s `strong_count` poll; safe today because only `UnavailableBackend` returns `None`. Any future wrapper owning `destroy` must delegate both new methods.
- N4: If the engine worker is wedged in C++ and a purge task holds the last Arc, main waits 7 s then logs and exits with backend not yet destroyed (fail-closed; destroy never started, so no mid-destroy kill). Fatal path still bounded by 12 s watchdog.
- N5: test1 creates `shutdown_signaled` but doesn't assert it; test3 does assert `begin_shutdown`. Cosmetic.

## 5. Verdict

**`APPROVE`**
