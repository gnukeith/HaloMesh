# Independent an independent reviewer Mandatory Pre-Deploy Review Gate (Stage 4): `eval9`

**Verdict: `BLOCK`**

One concrete, reproducible blocker in `control-plane/src/main.rs` breaks graceful shutdown drop order (`hm_engine_destroy` is raced and skipped or killed mid-teardown by `unsafe { _exit(exit_code) }` whenever any HTTP connection or detached `spawn_blocking` task is live at shutdown). All four Stage 2A critical/high blockers (`A-1`, `A-2`, `A-3`, `A-4`), the `LN170` SSE abort/revocation/overflow/Armor hardening, `LD314`/`E8-S1` `prefix.rs` purge guards, `EngramPrefetch` atomic `current` + `rows == 0` guard, `worker_config.hpp` synchronous teardown before `_exit`, and `LD321`/`E8-S2` exact 131K/262K repeat prefix reuse pass audit.

---

## 1. What This Change Does

`eval9` layers strict administrative key revocation, tenant GPU/host/snapshot/RDMA scrubbing, SSE fail-closed error egress, bounded C++ teardown with `_exit` safety against static finalizer races, and exact window-multiple prefix reuse (`131072` -> `130944`, `262144` -> `262016`) on top of `b8` (`db0143ab`) across 24 files (`+9038/-588` lines vs `b8`; incremental `eval7 -> eval9` delta is 13 files, `+1044/-163` lines). Native published model weights, GEMM/attention/DSpine2 kernels, sampling math, and release build optimization flags are untouched.

### Changes and Why (`eval7 -> eval9` Incremental Delta + Full `eval9` Overlay)

| Area / File | What Changed | Why |
|---|---|---|
| `control-plane/src/ffi.rs`, `control-plane/src/http.rs` (`LN170`) | Added lock-free `TokenRing` terminal/failure flags, `discard()`, Dekker `SeqCst` wake fences, unconditional wake on overflow, `SseState::abort_if_failed()` before every flush/drain/post-Armor emit, and 8 Tokio tests | Stops unread buffered tokens and unsent tool calls from leaking to SSE clients after revocation, backend error, parser failure, overflow, or Armor denial (resolves Stage 2A `A-4`) |
| `control-plane/src/prefix.rs` (`LD314`, `E8-S1`) | Scoped `clear_finished_purge(owner, token)` in `abort_purge_user` and `keep_purge_pending`; guarded `finished_purge.insert` against stale older tokens | Stops stale older purge tokens from clearing or clobbering a newer open rollback marker during overlapping admin purges |
| `control-plane/src/main.rs`, `kernels/runtime/src/worker_config.hpp` | Replaced normal exit return with `_exit(exit_code)` after server/worker teardown | Prevents detached snapshot writers or retained workers from racing OpenSSL/ROCm `atexit` destructors (safe in `worker_config.hpp`, **broken drop order in `main.rs`**, see Blocker #1) |
| `kernels/runtime/src/snapshot.cpp`, `snapshot.hpp`, `prefix.cpp` (`LN171`, `LD316`, `LD317`) | Accepted `hipErrorNotReady` in `snapshot_retire` with lazy `hipEventRecord` + two-lane `hipStreamWaitEvent`; checked `discard_prefix` in `reclaim`/`acquire_page`; added `SnapshotFiles::close_publication()`, `stop_flag` chunk cancellation, 3-state atomic `cleanup_state`, `scrub_job`, and exception-safe `reserve_prefix` | Resolves Stage 2A `A-1` and `A-2` (DMA race, `acquire_page` livelock, post-destroy publication, lost-signal unscrubbed buffer leak) |
| `kernels/runtime/src/engine.cpp`, `forward.cpp`, `runtime_internal.hpp`, `CMakeLists.txt` (`LD319`) | Unconditional `poison_fatal_signals` + `prefetch.request_cancel()` (`fetch_or(INT_MIN)`), `EngramPrefetch::stop_bounded` with atomic `current` and `rows == 0` guard, `-Wl,-z,nodelete` on `libhalomesh_runtime.so`, host/GPU teardown scrubbing, `fabric_fatal` on `hm_engine_step_batch` catch | Resolves Stage 2A `A-3` (`dlclose` `SIGSEGV` and `CpProgram::progress` <-> `EngramPrefetch` circular wait) and hardens teardown scrubbing |
| `kernels/runtime/src/runtime_internal.hpp`, `engine.cpp`, `schedule.cpp`, `tests/fabric_parity.cpp` (`LD321`, `E8-S2`) | Introduced `prefix_target(count) = count > 1 ? ((count - 1) / kWindow) * kWindow : 0` across attach, `select_cuts`, and parity test | Enables exact `kWindow`-multiple prompts (`131072`, `262144`) to hit `find_prefix` (`n * kWindow < count`) on exact repeat instead of missing at 0% |

---

## 2. Verified Pinned Inputs, Digests, and Clean Apply

All checks ran read-only against pinned inputs with zero Cargo/HIP/GPU builds and zero tracked repo edits:

| Artifact | Path | Verified Digest / Commit | Status |
|---|---|---|---|
| Base commit (`b8`) | `/workspace/HaloMesh-dspine2` | `db0143abed1c91c5c69f984f0cd69f7df934949d` | VERIFIED |
| Full `eval9` overlay (24 files, 11,422 lines) | `/workspace/HaloMesh-DSpine-study-20261228/research128/release/clean2/eval9/overlay.patch` | `dba4064a212ac6a3cd4ff0bc5093ed76145d30addee6ccf2a77364e5b3f38501` | EXACT MATCH |
| Incremental `eval7 -> eval9` delta (13 files, 1,784 lines) | `/workspace/HaloMesh-DSpine-study-20261228/lab/eval9-delta/eval9-delta.diff` | `bfcd5c8cc1111a4ad68993a8249314b699a2de482ec14347e2d5017d946b9183` | EXACT MATCH |
| Zero-fuzz forward apply onto fresh `b8` archive | `git apply --check -C3` and `patch --dry-run -p1 --fuzz=0` | 24/24 files clean, 0 fuzz | PASS |
| Zero-fuzz reverse apply (rollback check) | `git apply -R --check -C3` | 24/24 files clean, 0 fuzz | PASS |

---

## 3. Blocking Findings

### BLOCKER #1 [CRITICAL]: `control-plane/src/main.rs:509-515`: `unsafe { _exit(exit_code) }` Races `axum-0.8.9` Connection Drop Order and Detached `spawn_blocking` Tasks, Skipping or Aborting `hm_engine_destroy` on Graceful Shutdown

* **Verification level:** Level 3 (traced line-by-line through `control-plane/src/main.rs` and the exact pinned crate sources from `control-plane/Cargo.lock`: `axum = 0.8.9`, `hyper-util = 0.1.22`, `hyper = 1.13.1`).
* **Exact locations:**
  * `control-plane/src/main.rs:426-469, 508-515`
  * Pinned `axum-0.8.9/src/serve/mod.rs:273-299, 375-404`
  * Pinned `hyper-util-0.1.22/src/server/conn/auto/mod.rs:629-650`
  * Pinned `hyper-1.13.1/src/server/conn/http1.rs:562-592`
  * `control-plane/src/http.rs:650, 2066, 2439`
* **Failure scenario (two independent concrete paths that falsify the `// SAFETY:` comment at `main.rs:512-514`):**
  1. **Path A (`axum-0.8.9` `handle_connection` drops `close_rx` before dropping `conn` / `AppState` / `Backend`):**
     * Every accepted HTTP connection clones `Router` -> `AppState` -> `Arc<Scheduler>` -> `Arc<dyn Backend>` (`LiveRuntimeBackend`, plus `LiveArmorGuard` and `LiveAudioBackend`) into `hyper_service` (`axum-0.8.9/src/serve/mod.rs:361-375`) and spawns a Tokio task (`line 378`) holding `let mut conn = pin!(builder.serve_connection_with_upgrades(io, hyper_service));` (`line 384`) and `close_rx`.
     * When graceful shutdown triggers (`Ctrl-C` or `fatal_watch`) with even one active or idle HTTP/1.1 keep-alive connection (or HTTP/2 connection), `conn.as_mut()` resolves (`line 389 -> break`) without dropping `hyper_service` (verified in `hyper-util-0.1.22/src/server/conn/auto/mod.rs:648` and `hyper-1.13.1/src/server/conn/http1.rs:575`: `UpgradeableConnection::poll` returns `Poll::Ready(Ok(()))` leaving `self.inner = Some(...)` intact).
     * `axum-0.8.9/src/serve/mod.rs:403` then executes **`drop(close_rx);` BEFORE closing brace line `404` drops `conn`**.
     * On the multi-threaded Tokio runtime (`control-plane/Cargo.toml:18`), dropping the last `close_rx` immediately wakes `close_tx.closed().await` (`axum-0.8.9/src/serve/mod.rs:299`) on the `main` task. `WithGracefulShutdown::run` returns and drops `make_service` (`app`), decrementing `Arc<Scheduler>` strong count from `2 -> 1` (not `0`), so `main` does **not** run `FfiBackend::drop` or `hm_engine_destroy`.
     * `main` returns from `axum::serve(...).await?`, flushes stdout/stderr (microseconds), and calls `unsafe { _exit(exit_code) };` (`main.rs:515`), killing the process while the connection task is either still between lines `403` and `404` or mid-`hm_engine_destroy` (`kCmdShutdown` to ranks 1 and 2, `snapshot_shutdown`, GPU `ws`/`kv_pages`/`vision` wipe, `hipStreamSynchronize`, `hm_rdma_engine_destroy`).
     * On a normal `Ctrl-C` with an idle keep-alive client, Rank 0 skips or aborts `kCmdShutdown` and GPU/host/RDMA scrubbing, causing Ranks 1 and 2 to fail with a 5 s RDMA timeout (exit `1`) instead of clean exit `0`. On a `fatal_watch` shutdown (which sleeps 250 ms specifically to flush HTTP 503s to live clients), live connections are present by construction.
  2. **Path B (Detached `spawn_blocking` and HTTP/2 stream tasks outlive `axum::serve`):**
     * `http.rs:2439` (`engine_user_purge` captures `Arc<Scheduler>`), `http.rs:650` (`run_armor` captures `Arc<dyn ArmorGuard>` + `Arc<Scheduler>`), `http.rs:2066` (`audio_transcriptions` captures `Arc<dyn AudioBackend>`), and HTTP/2 per-stream tasks spawned on `TokioExecutor` (`axum-0.8.9/src/serve/mod.rs:380`) can remain live after `conn` closes (for example, a client disconnects during an admin revocation).
     * Because `unsafe { _exit(exit_code) }` runs inside `#[tokio::main] async fn main()`, Tokio's `Runtime::drop` / `shutdown_timeout` never runs, so `_exit` terminates the process while those tasks still own `Arc<Scheduler>` -> `Arc<dyn Backend>` and before `hm_engine_destroy` ever starts.
  * *(Note: `watch_backend` itself IS dropped before `axum::serve` returns because `axum-0.8.9/src/serve/mod.rs:274` consumes `signal` by value in `signal.await;` prior to `drop(signal_rx);` at line `276`.)*
* **Recommended fix:**
  1. Replace `#[tokio::main] async fn main()` with a synchronous `fn main()` that builds `tokio::runtime::Builder::new_multi_thread().enable_all().build()?`.
  2. Hold a `main`-owned `Arc<dyn Backend>` (plus `Arc<dyn ArmorGuard>` and `Arc<dyn AudioBackend>` if you want their `Drop`s guaranteed too) outside `rt.block_on(...)` so `app`, `state`, and `watch_backend` all drop inside `block_on`.
  3. After `rt.block_on(...)` returns `exit_code`, call `rt.shutdown_timeout(Duration::from_secs(2))` (bounded drain of all `axum` connection tasks past line `404`, HTTP/2 stream tasks, and in-flight `spawn_blocking` tasks).
  4. Explicitly `drop(backend)` (and `armor`/`audio`) on the main thread so `LiveRuntimeBackend::drop` -> `FfiBackend::drop` -> `hm_engine_destroy` runs synchronously to completion on the main thread (bounded by C++'s own 2 s per-stage deadlines), then flush stdout/stderr, and only then execute `unsafe { _exit(exit_code) };`.
  5. Add a Tokio regression test with a `Drop`-observing `Backend` behind `axum::serve(...).with_graceful_shutdown(...)` and an open HTTP/1.1 keep-alive connection proving `Backend::drop` completes before exit.

---

## 4. Stage 2A Blockers & Delta Checklist Status

| Check Item | Status | Evidence (`file:line`) |
|---|---|---|
| Stage 2A `A-1` (overlapping async `snapshot_retire`, `acquire_page` livelock, `reserve_prefix`) | **PASS (RESOLVED)** | `snapshot.cpp:435-445, 509-525, 748-767`; `prefix.cpp:657-680, 722-737`; `forward.cpp:534, 2399`. `hipErrorNotReady` fenced via lazy `hipEventRecord` + two-lane `hipStreamWaitEvent`; `reclaim` checks `discard_prefix` and latches `fabric_fatal` / returns `UINT32_MAX`; `reserve_prefix` builds `tail` before mutating `cp`. |
| Stage 2A `A-2` (delayed snapshot writer on exit: 2B publication cancel, 2C lost-signal race, 2A teardown) | **PASS (RESOLVED; see R-2)** | `snapshot.hpp:42-43`; `snapshot.cpp:185-189, 231, 435-436, 622-677, 706-717`. `close_publication()` + `stop_flag` + `++generation` stop post-destroy chunks/renames; 3-state atomic `cleanup_state` + `CleanupHandoff` eliminates lost-signal leak. `Core` holds no `Engine*`/RDMA pointer and `~Engine()` does not free `ws`/`kv_pages`, so no UAF occurs. |
| Stage 2A `A-3` (`dlclose` `SIGSEGV` + `CpProgram::progress` <-> `EngramPrefetch` circular wait) | **PASS (RESOLVED; see R-3)** | `CMakeLists.txt:93` (`-Wl,-z,nodelete`); `engine.cpp:345-346` (unconditional `poison_fatal_signals` + `prefetch.request_cancel()`); `runtime_internal.hpp:1038-1085`; `forward.cpp:250-361` (Dekker `seq_cst` stop + 3-state `cleanup_state` + `payload = {}` after `hipHostFree`). |
| Stage 2A `A-4` (`LN170` SSE cancel/revocation/overflow/Armor + 8 Tokio tests) | **PASS (RESOLVED)** | `ffi.rs:617-875`; `http.rs:1682-2030, 3880-4288`. Lock-free `TokenRing` flags + O(1) `discard()` + `SeqCst` wake fence; `SseState::abort_if_failed()` clears `queue` + `pending_tool_events` + ring before any flush; 8 new `#[tokio::test]` tests verified present and substantive. |
| `LD314` + `E8-S1` (`prefix.rs` purge guards) | **PASS** | `prefix.rs:1302, 1313, 1366-1369`. Stale older tokens cannot erase or overwrite a newer open rollback marker in `finished_purge`. |
| `main.rs` graceful shutdown drop order before `_exit` | **FAIL (BLOCKER #1)** | `main.rs:509-515` vs `axum-0.8.9/src/serve/mod.rs:403-404` and `http.rs:650, 2066, 2439`. See Section 3. |
| `worker_config.hpp` graceful `_exit` | **PASS** | `worker_config.hpp:129-133`. Ranks 1 & 2 call `hm_engine_destroy(eng)` synchronously on the main thread before `std::fflush(nullptr); _exit(...)`. |
| `EngramPrefetch::current` atomic + `rows == 0` guard | **PASS** | `runtime_internal.hpp:1139`; `forward.cpp:285-290, 333-335`. Eliminates data race on `current` and guards spurious `request.wait(0)` wakeups. |
| `LD321` + `E8-S2` exact 131K/262K repeat prefix reuse | **PASS** | `runtime_internal.hpp:532`; `engine.cpp:2363`; `schedule.cpp:26`; `fabric_parity.cpp:321`. `prefix_target(131072) = 130944`, `prefix_target(262144) = 262016`; matches `find_prefix`'s strict `n * kWindow < count` and keeps `PrefixRequest::valid()` and `YocoPlan` exact. |
| Stage 2A `A-5` (`step_plan_build` non-transactional Rank-0 mutation) | **UNFIXED (Residual R-1)** | `engine.cpp:1617-1656, 1715-1770, 1844`. Mitigated for `LiveRuntimeBackend` gateway via `touched_engine = true` + `send_cancel_only` (`ffi.rs:3048, 3217`; `forward.cpp:2303`), still exposed for direct C-ABI callers. |

---

## 5. Security, Lossless, Performance Integrity, Dead Code & Privacy Audit

### Security & Tenant Isolation Coverage
* **Depth:** Deep static review of all 24/24 touched files (`control-plane/` routes, auth/admin revocation, SSE egress, FFI worker, prefix cache; `kernels/runtime/` and `kernels/transport/`).
* **Entry points touched:** `/v1/chat/completions` (SSE egress & cancel/overflow/Armor), `/admin/keys/{id}` (`DELETE`), `/admin/keys/{id}/revoke` (`POST`), `/v1/audio/transcriptions` (spawn_blocking shutdown interaction), plus C-ABI `hm_engine_revoke_scope`, `hm_engine_attach_prefix_ex`, `hm_engine_step_batch`, `hm_engine_destroy`.
* **Findings:** Zero tenant leakage, zero fail-open revocation paths, zero internal rejection details leaked to HTTP/SSE clients (`http.rs:1704`), zero UAF/double-free in `EngramPrefetch` or `SnapshotStore`. Only shutdown safety fails via Blocker #1 (`main.rs` `_exit` race).

[Local workflow details omitted.]
* **Native weights & hot kernels:** Zero edits to model weight loaders, precision, GEMM/attention/DSpine2/sampling/RNG kernels, or release flags (`-O3 -DNDEBUG -fno-fast-math -ffp-contract=off --offload-arch=gfx1151` intact in `kernels/runtime/CMakeLists.txt`).
* **Hot-path overhead:** Zero locks, blocking syncs, allocations, or debug logs added to per-token decode or prefill loops. `TokenRing` and `SseState::abort_if_failed` use lock-free atomics on the healthy path; lazy `hipEventRecord` in `snapshot.cpp` reduces per-chunk submission overhead on the async snapshot path.
* **Automated red-flag scans (run on full applied `eval9` postimage):**
  * `perf_redflag_scan.py`: 292 hits (25 `HIGH`, 267 `CHECK`).
    * `SLEEP_OR_SPIN` (13 `HIGH`): 11 in Rust test modules (`ffi.rs`, `http.rs`, `revocation_purge_contract.rs`: **False positive**, test-only), 2 in bounded teardown polling (`engine.cpp:321`, `snapshot.cpp:325`: **Justified**, cold shutdown only).
    * `HOST_SYNC` (12 `HIGH`): 4 in teardown (`engine.cpp:212, 428, 431, 468`), 3 in strict admin revoke (`engine.cpp:1914`, `prefix.cpp:604`, `snapshot.cpp:810`), 4 in background snapshot writer/preload (`snapshot.cpp:451, 501, 519, 564`), 1 in `collectives.cpp:274` (pre-existing `Worker::Posted` sync refactored only to check `stop_requested`). All **Justified**, zero hot-path regressions.
    * `BUILD_CONFIG_TOUCHED` (`CMakeLists.txt`): **Justified**, adds only `-Wl,-z,nodelete` for `A-3`.
  * `ml_redflag_scan.py`: all `MOCK_IN_PIPELINE` and `SEED` hits are inside `#[cfg(test)]` test modules (**False positive**); `GRAD_DISABLED` matched `writer.detach()` in `snapshot.cpp:639` (**False positive**, `std::thread::detach`); `EVAL_CODE_TOUCHED` hits are `control-plane/tests/common/mod.rs` (wires tokenizer hash), `control-plane/tests/revocation_purge_contract.rs` (new contract suite), and `kernels/runtime/tests/fabric_parity.cpp:321` (updated expected matched length for `LD321` `prefix_target`). All **Justified**, zero deleted or weakened tests (`0` deleted tests across the entire 11,422-line overlay).
* **Not verified in this Stage 4 dev-only audit (explicitly out of scope per read-only CPU-only constraints):** Rust `cargo test` / `clippy`, C++/HIP cross-build (`gfx1151`), and 3-rank hardware parity/benchmark runs (`TTFT`, decode `tok/s`, cold/warm prefill `tok/s`, greedy/sampled parity).

### Dead Code & Privacy Scan
* Zero `/home/`, `/Users/`, real names, private LAN/VPN IPs, credentials, API keys, `TODO`/`FIXME`, `dbg!`, or `println!` found across all 11,422 lines of `eval9/overlay.patch`.
* Zero dead code or leftover debug/scratch files in the patch.

---

## 6. Non-Blocking Residuals to Track Post-Staging

1. **`R-1` [MEDIUM, Unfixed Stage 2A Finding A-5] `kernels/runtime/src/engine.cpp:1617-1656, 1715-1770`:** `step_plan_build` still mutates Rank 0 (`kCmdVisionCancel`, side-map erasures, `seq_lookup(..., true)` creating `SeqState`) before validating later slots or decoding images, returning non-fatal errors without rollback. Mitigated under `LiveRuntimeBackend` (because `hm_engine_set_seq_sampling` forces `touched_engine = true`, triggering `send_cancel_only` on `abort_work`), but direct C-ABI callers remain exposed to Rank-0-only orphaned `SeqState` that bricks subsequent `hm_engine_revoke_scope`. Make `step_plan_build` transactional post-staging.
2. **`R-2` [LOW] `kernels/runtime/src/engine.cpp:365-394`:** When `if (wedged || !snap_idle)` succeeds in stopping `worker` and `prefetch` with `dma_safe == true`, returning `dma_safe` (`true`) is safe against UAF and allows `hm_rdma_engine_destroy` to run, but leaves non-snapshot host buffers (`e.vision_upload`, `e.gather_buf`, `e.lane_b->gather_buf`, `e.signals`, `e.gpu_sync_flag`) unzeroed and leaks GPU arenas until process `_exit`. Zero those non-snapshot host buffers when `dma_safe == true` and keep single-engine-per-process teardown semantics explicit.
3. **`R-3` [LOW] `control-plane/src/ffi.rs:4254`:** `DlLibrary::open` calls `dlopen(..., RTLD_NOW | RTLD_LOCAL)` without `RTLD_NODELETE`. `libhalomesh_runtime.so` is safely protected by `-Wl,-z,nodelete` in `CMakeLists.txt:93`, but passing `RTLD_NODELETE` in `DlLibrary::open` (for runtime libraries) adds defense-in-depth for test `.so`s.
4. **`R-4` [LOW] `control-plane/src/main.rs:487`:** The `fatal_watch` forced-`_exit(1)` watchdog sleeps 5 s, while worst-case sequential C++ bounded teardown waits can total 6 s (`wait_stream_quiesce` 2 s + `stop_prefill_worker_bounded` 2 s + `prefetch.stop_bounded` 2 s). Keep watchdog budget aligned when fixing Blocker #1.
5. **`R-5` [INFO] `control-plane/src/main.rs:472`:** Graceful shutdown listens only for `SIGINT` (`ctrl_c`), not `SIGTERM`. Under `systemd`, `systemctl stop`/`restart` sends `SIGTERM` by default, bypassing graceful shutdown unless `SIGTERM` is also handled.
