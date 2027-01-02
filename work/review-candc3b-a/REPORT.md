# Stage 4 Independent Pre-Deploy Re-Review (Reviewer A, an independent reviewer): Candidate C v3b (`LH-DEC18`)

## Verdict

**BLOCK** for drained 3-node Flagship Candidate C v3b A/B benchmarking.

Candidate C v3b cleanly verifies provenance (Rust-only delta, `kernels/` byte-identical to `cand-c-v3-cross`), closes the original `LN-REV-CANDC3` HTTP 500 `BackendError::Rejected` aborts (Blockers #2 and #3 are fully fixed, and Blocker #1 eliminates all four crash/abort conditions), and passes offline Rust formatting, clippy, and unit tests (`112/112` lib tests). However, line-by-line review and live Level-4 reproduction against the real Rust code uncovered **three High-severity blocking defects**:

1. **Deterministic unvetted Turn-1 session parking on non-streaming client disconnect** (plus a streaming/timeout race window before `drain_terminals`), directly breaking the `http.rs` disconnect-discard invariant.
2. **Permanent latching collapse of cold prefill to 16 tokens / 250 ms (~52-64 tok/s)** in the new pure-decode yield branch because `run_mixed_batch` stamps `DecodeWindow::begin_step` before yielding to `run_decode_batch`, which never records into `DecodeWindow`.
3. **A dead-zone mismatch between `MixedBudget::can_fit_minimum` and `MixedBudget::grant`** (`tool` is capped against `MIXED_GAP` but not `WINDOW - minimum * min_steps`), which permanently traps cold prefill in the same 250 ms pure-decode yield loop on mid-speed EMAs.

All three defects are Rust-only (~12 lines across `control-plane/src/{ffi.rs,http.rs,scheduler.rs}`), so fixing them in a `cand-c-v3c` delta keeps the already-verified `cand-c-v3-cross` C++/HIP `.so` libraries 100% untouched.

---

## What this change does

Candidate C v3b applies a Rust-only delta on top of `cand-c-v3` (`control-plane/src/{ffi.rs,http.rs,scheduler.rs}`) aimed at closing the three `LN-REV-CANDC3` scheduler abort blockers and the `http.rs` parked-session disconnect leak. It tracks multi-token decode steps in the EMA (`decode_tok_per_step_x100`), caps the tool-return reservation in `MixedBudget::grant`, replaces the hard `BackendError::Rejected` pre-step abort with a pure-decode yield or bounded fallback chunk, refreshes `progress_at` on solo prefill and first mixed entry, removes the post-step latency kill switch, and introduces `SessionDiscardGuard<'a>` plus `SseState::drop`/`fail` session discard cleanup.

## Changes and why

| File | What changed | Why |
|---|---|---|
| `control-plane/src/scheduler.rs` | Scales `DecodeWindow::slack` and `MixedBudget` by `decode_tok_per_step_x100`; adds `can_fit_minimum`; caps `tool` reservation at `MIXED_GAP.saturating_sub(minimum)`. | Prevent false infeasibility rejections on multi-token DSpine2 steps and 250 ms step budgets. |
| `control-plane/src/ffi.rs` | Tracks `decode_tok_per_step_x100` in `EmaState`; refreshes `progress_at` on first mixed entry, `run_prefill_batch`, and `run_mixed_batch`; replaces pre-step reject with pure-decode yield or minimum fallback chunk; removes post-step `on_time` kill switch; adds 6 adaptive tests. | Eliminate spurious HTTP 500 `BackendError::Rejected` aborts during cold mixed prefill and preserve `FinishReason::Length` under latency spikes. |
| `control-plane/src/http.rs` | Adds `SessionDiscardGuard<'a>` in non-streaming `chat_completions`; calls `discard_session()` in `SseState::drop` (when `!finalized`) and `SseState::fail`; switches `discard_session` to `Option::take()`; adds disconnect-discard tests. | Discard unvetted Turn-1 parked sessions when clients disconnect or fail before finalization without double-discarding. |

---

## 1. Provenance, Scope, and Patch Integrity (PASS)

All pinned artifacts were verified with no-follow `stat` and `sha256sum` at both review start and review end (after deleting all `/tmp/` scratch). Start and end digests matched identically:

| Artifact | Mode | Size (B) | Start SHA-256 == End SHA-256 | Match |
|---|---:|---:|---|---|
| Base commit (`HaloMesh-dspine2`) | commit | N/A | `db0143abed1c91c5c69f984f0cd69f7df934949d` | PASS |
| `cand_c_v3_overlay_vs_b8.patch` | `0644` | 876,290 | `150897e0f8c8f53ea03a64b00eeb107d4e9462ba912ca1bdfff5eebc3c8c2e37` | PASS |
| `cand_c_v3b_delta_vs_cand_c_v3.patch` | `0644` | 52,909 | `35230a5381d692b85eb8df4a4ed79154ae28c16a6452739bdf1b1d49274e1359` | PASS |
| `cand_c_v3b_overlay_vs_b8.patch` | `0644` | 938,439 | `a4530182850fc5931f73941b109cbdf5abba3ce12558cb1fc3e63893e987fbc6` | PASS |
| `cand-c-v3-cross/overlay.patch` | `0600` | 876,290 | `150897e0f8c8f53ea03a64b00eeb107d4e9462ba912ca1bdfff5eebc3c8c2e37` | PASS |
| `cand-c-v3-cross/runtime/libhalomesh_runtime.so` | `0555` | 14,270,256 | `6747278f55ab05b144fd6e95b3b2b8dd0e3dec9fb5ab2eee327994029d4a97b8` | PASS |
| `cand-c-v3-cross/kernel/libhalomesh_kernels.so` | `0555` | 11,276,424 | `fc07ad6de585f6eca88ff15efbe968592b200d6a35d7c146dedbfcb11115cb07` | PASS |

Verified patch properties:
- **Rust-only scope**: `cand_c_v3b_delta_vs_cand_c_v3.patch` modifies only 3 files (`control-plane/src/ffi.rs` +482/-34, `control-plane/src/http.rs` +346/-31, `control-plane/src/scheduler.rs` +77/-29). Full-tree `diff -rq` between `b8 + v3` and `b8 + v3b` shows only those 3 files differ. `kernels/`, `control-plane/core/`, and `verification/` are 100% byte-identical between `cand-c-v3` and `cand-c-v3b`.
- **Tree equivalence**: `diff -ruN` between `(b8 + cand_c_v3_overlay + cand_c_v3b_delta)` and `(b8 + cand_c_v3b_overlay)` returned empty (exit 0), confirming byte-for-byte identity.
- **Forward & reverse apply**: `git apply --check -C3 --whitespace=error` and `git apply --check -R -C3 --whitespace=error` passed cleanly for all three patches (`v3_overlay` on `b8`, `v3b_delta` on `v3`, and `v3b_overlay` on `b8`).
- **Pre-built C++/HIP verification logs (`cand-c-v3-cross`)**: Confirmed `kernel-tests.log` (`15/15` passed), `runtime-tests.log` (`10/10` passed), `transport-tests.log` (`3/3` passed), `kernel-isa.log` (`gfx1151 wave32, zero spills, scratch and FP64`, 829 kernels), and `runtime-isa.log` (`gfx1151 wave32, zero spills, scratch and FP64`, 1065 kernels).

---

## 2. Audit of the Four Targeted `LN-REV-CANDC3` Fixes

| Item | Status | Summary |
|---|---|---|
| **Blocker #1** (`decode_tok_per_step_x100`, `tool` cap, graceful degradation) | **PARTIAL / BLOCKED (Defects #2 & #3)** | Original HTTP 500 `BackendError::Rejected` aborts are gone under `EmaState::default()`, Strix Halo `18.6 ms / 615 us`, DSpine2 `30 ms` 4-tok steps, and `step_budget = 250 ms`. Zero divide-by-zero (`self.row.is_zero()` checked; `tok_x100` clamped to `[100, 40_000]`) and zero livelock. **However**, the new pure-decode yield path (`ffi.rs:4089-4117`) and `can_fit_minimum` vs. `grant` mismatch (`scheduler.rs:776-816`) introduce two High-severity latching cold-prefill collapse defects (see Blocking #2 and #3). |
| **Blocker #2** (`progress_at` refresh on solo/mixed/first-entry) | **FIXED** | `run_prefill_batch` (`ffi.rs:4473`) and `run_mixed_batch` (`ffi.rs:4276`) unconditionally refresh `progress_at`, and first mixed entry refreshes `progress_at = now` when `!active[cold].prefill_mixed` (`ffi.rs:4086-4089`). Verified solo-to-mixed, queue-wait-to-mixed, YOCO-to-mixed, and multi-cold transitions cannot stall or abort. |
| **Blocker #3** (post-step kill switch removed) | **FIXED** | `on_time` tracking and the post-step `active[cold].terminal = Some(Err(...))` block are completely removed (`ffi.rs:4276-4309`). Zero remaining `"mixed prefill"` abort strings exist in `control-plane/src/`. Latency spikes on the final chunk never overwrite `Some(Ok(FinishReason::Length))`. |
| **Should-fix** (`http.rs` `SessionDiscardGuard` & `SseState::drop`/`fail`) | **INCOMPLETE / BLOCKED (Defect #1)** | Zero double-discard bugs (`Option::take()` in both paths) and zero tenant-isolation regressions (`SessionKey` bound to authenticated `auth.user_id`, model, tokenizer hash, strict 32-hex ID, and rolling BLAKE3 hash). Closes disconnects occurring *after* `rx` resolves (e.g., during `armor_gate`). **However**, non-streaming client disconnect *during* `rx.await` deterministically parks an unvetted Turn-1 session, and a race window before `drain_terminals` does the same for streaming disconnects and timeouts (see Blocking #1). |

---

## 3. Blocking Findings (All Verified at Evidence Level 4: Ran)

### Blocking #1 (HIGH, Security / Correctness): `control-plane/src/http.rs:1259-1266` and `control-plane/src/ffi.rs:3233-3252, 4577-4581, 4663-4668`: Client disconnect before parking leaves an unvetted Turn-1 session parked in `FfiBackend`

**Plain language:** If a non-streaming client sends a Turn-1 request with `X-HaloMesh-Session-Id` and drops the HTTP connection while the engine is still queued or generating, the server does not cancel generation and throws away the discard notice before the session gets parked. The engine then finishes Turn 1 and parks its KV state without running `OutputParser`, `validate_parsed_calls`, or Tool Armor. The same unvetted park also happens in a race window on streaming disconnects or backend timeouts when the final decode step finishes right before `drain_terminals`.

**Failure scenario (Sub-path 1a, 100% deterministic):**
1. A non-streaming request (`stream: false`) with `X-HaloMesh-Session-Id` submits to `FfiBackend` (`http.rs:1239-1258`) and arms `SessionDiscardGuard::new(session_key, &state.scheduler)` (`http.rs:1259`).
2. The client disconnects while `chat_completions` is suspended at `tokio::time::timeout(..., rx).await` (`http.rs:1260`).
3. Tokio drops the future: `cancel` (`http.rs:1190`) is **never** set to `true` (only the timeout `map_err` closure sets it), while `SessionDiscardGuard::drop` (`http.rs:1546-1551`) immediately enqueues `QueueControl::DiscardSession { key }`.
4. `EngineWorker::run()` pops `QueueControl::DiscardSession { key }` at the top of the loop (`ffi.rs:4577-4581`) and calls `self.discard_parked_key(&key)`. Because `key` is not in `self.parked` yet (the job is still queued in `JobQueue` or running in `active`), `discard_parked_key` returns `false` and consumes the control message as a no-op.
5. Because `cancel` is still `false`, `EngineWorker` runs the disconnected Turn-1 request to completion and parks its KV state in `self.parked` inside `drain_terminals` -> `park_seq` (`ffi.rs:3233-3246`). Neither `OutputParser`, `validate_parsed_calls`, nor `armor_gate` ever execute on Turn 1.

**Failure scenario (Sub-path 1b, streaming disconnect & timeout race):**
1. Even when `cancel.store(true, Ordering::Release)` runs (`SseState::drop` at `http.rs:1593` or `backend_timeout` at `http.rs:1263`), if disconnect/timeout occurs after `apply_track` sets `seq.terminal = Some(Ok(outcome))` on the final step and before `drain_terminals` runs:
2. `EngineWorker::run()` pops `QueueControl::DiscardSession { key }` at `ffi.rs:4580` (no-op, not parked yet).
3. `ffi.rs:4664` checks `if seq.terminal.is_none() && seq.cancel.load(Ordering::Acquire)`, which is **false** because `seq.terminal` is already `Some(Ok(...))`.
4. `drain_terminals` (`ffi.rs:3234-3238`) computes `should_park` without checking `!seq.cancel.load(Ordering::Acquire)`, so `park_seq` still parks the unvetted session.

**Level-4 Reproduction Proof (ran in isolated `/tmp` copy against real `cand-c-v3b` code, deleted after run):**
- Sub-path 1a (`repro_b1_non_stream_disconnect_during_generation_parks_unvetted_session` against real `chat_completions` + `FfiBackend` + `StubArmor::SoftDeny`):
  ```text
  REPRO_B1: leaked_unvetted_parked_sessions_after_non_stream_disconnect=1
  ```
- Sub-path 1b (`repro_b2_drain_terminals_parks_cancelled_seq_when_terminal_already_ok` against real `EngineWorker::drain_terminals`):
  ```text
  REPRO_B2: discarded_before_park=false, parked_after_cancel=true, pending_cancels=0
  ```
- Why existing test `Subcase B1` (`http.rs:4849-4906`) missed this: `DiscardProbeBackend::submit_async` completes synchronously inside `submit_async`, so `B1` only tests disconnects *after* `rx` has resolved (during `armor_gate`) and never tests `FfiBackend`'s `DiscardSession`-before-`park_seq` ordering.

**Suggested fix (~6 lines):**
1. In `control-plane/src/http.rs`, store `cancel: Arc<AtomicBool>` and `armed: bool` in `SessionDiscardGuard<'a>` so `Drop` stores `self.cancel.store(true, Ordering::Release)` **before** calling `self.scheduler.discard_parked_session(key)` (and `disarm()` sets `self.armed = false`).
2. In `control-plane/src/ffi.rs:3234-3238` (`drain_terminals`), add `&& !seq.cancel.load(Ordering::Acquire)` to `should_park`.
   - Memory-ordering proof: `cancel.store(true, Release)` happens-before `queue.push_control(DiscardSession)` (mutex lock/unlock). If the worker pops `DiscardSession` after `park_seq` inserts into `self.parked`, `discard_parked_key` removes it. If the worker pops `DiscardSession` before `drain_terminals` (or before `admit_pending`), Release-Acquire transitivity through `QueueState`'s mutex guarantees `seq.cancel.load(Acquire)` observes `true`, so `should_park` is `false` (or `admit_pending` cancels immediately) and `park_seq` never runs.
3. Add two regression tests against real `FfiBackend`: (a) non-streaming disconnect while `step_batch` is blocked leaves `0` parked sessions, and (b) `drain_terminals` with `seq.terminal = Some(Ok(...))` and `seq.cancel == true` sends a cancel instead of parking.

---

### Blocking #2 (HIGH, Performance / Scheduler Regression): `control-plane/src/ffi.rs:4089-4117` and `control-plane/src/ffi.rs:3944-3965`: Pure-decode yield leaves `DecodeWindow` out of sync and permanently collapses cold prefill to 16 tokens / 250 ms (~52-64 tok/s)

**Plain language:** When mixed prefill decides a decode stream needs breathing room and yields to a pure decode step, it already marked that step ID in the decoder's `DecodeWindow`, yet `run_decode_batch` never records the decode tokens it emitted. After a single transient latency spike on a fast cluster (such as 3-node DSpine2), the window thinks no tokens were emitted for 250 ms, permanently falls behind wall clock, and locks cold prefill down to one 16-token chunk every 250 ms (~64 tok/s, turning a ~40 s 409,600-token prefill into ~106 minutes).

**Failure scenario:**
1. On healthy fast hardware where `budget.can_fit_minimum(n)` is `true` (e.g., `decode = 10 ms`, `row = 250 us`, `step = 250 ms`, `n = 2`), a 409,600-token cold prefill runs alongside 2 active decoders until `DecodeWindow::times` holds 400 timestamps (steady state, with `now - times[0]` near 10 s as `adaptive_chunk` uses available slack).
2. One transient latency jitter causes `window.slack(...) < minimum`, so `adaptive_chunk` returns `None`.
3. `run_mixed_batch` **already** ran `active[i].window.begin_step(self.next_step_id)` at `ffi.rs:4090` (setting `window.step = S`), then enters the yield branch (`ffi.rs:4111-4117`) and calls `self.run_decode_batch(active, pending_cancels)`.
4. `run_decode_batch` executes step `S` (advancing `self.next_step_id` to `S + 1`) and emits real decode tokens, but **never calls `active[seq_index].window.record(...)`**.
5. On the next iteration (`step_id = S + 1`), `run_mixed_batch` calls `window.begin_step(S + 1)`. Because `window.step` was stamped `S` at step 3, `self.step.checked_add(1) == Some(S + 1)` holds, violating `DecodeWindow::begin_step`'s reset-on-pure-step invariant (`scheduler.rs:1470`). `window.times` is neither cleared nor updated with step `S`'s tokens.
6. Every subsequent pure-decode yield step ages `window.times[0]` further past 10 s without evicting it, pinning `slack == Duration::ZERO` for the full 250 ms `MIXED_GAP`.
7. At `age >= 250 ms`, the fallback executes one 16-token mixed chunk and records only 1 step into `window.times`, leaving `times[0]` > 10.2 s old. The very next step immediately re-enters the 250 ms pure-decode yield loop. Recording only 1 step per 250 ms (4 steps/s) while actually decoding at ~80-100 steps/s, `DecodeWindow` **never recovers** for the rest of the cold prefill.

**Level-4 Reproduction Proof (ran in isolated `/tmp` copy against real `EngineWorker::run_mixed_batch`, deleted after run):**
- `repro_a1_pure_decode_yield_window_desync_collapse` (`decode = 10 ms`, `row = 250 us`, `step_budget = 250 ms`, `max_chunk = 512`, `step_delay = 10 ms`, 400-token window at `now - 9995 ms`):
  ```text
  REPRO_A1: 60 steps -> pure_decode=58, mixed=2, cold_chunks=[16, 16], total_cold_tokens=32
  ```
  In 60 real steps (0.62 s), 58 yielded to pure decode and cold prefill progressed by only 32 tokens (51.6 tok/s), never recovering.
- Why the 6 new unit tests in `ffi.rs` missed this: none of the 6 new tests ever execute the `self.run_decode_batch` yield branch at `ffi.rs:4111-4117` (tests 1-2 have `can_fit_minimum == false`; tests 3-6 all get `adaptive_chunk == Some(...)`).

**Suggested fix (~4 lines):**
- In `control-plane/src/ffi.rs:3947-3962` (`run_decode_batch`), when a decode slot was stamped for this step by `run_mixed_batch` (or via a `bool` helper / `record_if_active(step_id, Instant::now(), step_tokens)` method on `DecodeWindow` checking `self.step == step_id`), record `step_tokens` into `active[seq_index].window` when `active[seq_index].terminal.is_none()`. That way pure-decode yield steps genuinely replenish the 10-second ring and restore `slack` within 1-2 steps instead of poisoning it.
- Add a regression test exercising `run_mixed_batch` recovery after a `DecodeWindow` expiry spike so the pure-decode yield path is directly covered.

---

### Blocking #3 (HIGH, Performance / Scheduler Inconsistency): `control-plane/src/scheduler.rs:776-816` and `control-plane/src/ffi.rs:4111-4117`: `MixedBudget::can_fit_minimum` ignores `2 * extra` checked by `grant`, creating a permanent 64 tok/s dead-zone

**Plain language:** `can_fit_minimum` says a mixed batch is feasible whenever `minimum * min_steps <= 10 s`, while `grant` rejects it whenever `minimum * min_steps + 2 * extra > 10 s` because `tool` was capped only against `MIXED_GAP` (250 ms) and not against the remaining 10-second window headroom. Whenever the live EMA sits inside that band (for example 18 ms decode / 250 us prefill row at `step_budget = 250 ms`), `grant` fails on every step while `can_fit_minimum` returns `true`, locking cold prefill into 250 ms pure-decode yields and one 16-token chunk every 250 ms forever.

**Failure scenario:**
1. Active cold prefill (`tool_reserved == true`) + 2 decoders with EMA `decode = 18 ms`, `row = 250 us`, `step_budget = 250 ms`, `cap = 512`, `decode_tok_per_step_x100 = 100` (also reproduces at `16 ms / 350 us / 250 ms`, `18.1 ms / 250 us / 120 ms`, and 4-tok DSpine2 `91 ms / 350 us / 250 ms`).
2. `fixed = 20.50 ms`, `minimum = 24.50 ms`, `min_steps = 400`, `minimum * 400 = 9.800 s <= 10.000 s`, `minimum * 2 = 49.0 ms <= 250.0 ms` -> **`can_fit_minimum(2)` returns `true`**.
3. Inside `MixedBudget::grant` (`scheduler.rs:801-815`): `tool = min(cost(512) = 148.5 ms, 250 ms, 250 - 24.5 = 225.5 ms) = 148.5 ms`, `extra = 124.0 ms`, and `9.800 s + 2 * 124.0 ms = 10.048 s > 10.000 s` -> **`grant` unconditionally returns `None`**.
4. In `run_mixed_batch` (`ffi.rs:4111-4117`), `age < MIXED_GAP && request_ok && can_fit_minimum(2)` is `true`, so it yields to `run_decode_batch` for the entire 250 ms gap, then runs one 16-token fallback chunk for `cold` (leaving `tool_reserved == true`), resets `age` to 0, and repeats forever.

**Level-4 Reproduction Proof (ran in isolated `/tmp` copy against real `EngineWorker::run_mixed_batch`, deleted after run):**
- `repro_a2_can_fit_minimum_vs_tool_extra_deadzone` (`decode = 18 ms`, `row = 250 us`, `step_budget = 250 ms`, `step_delay = 18 ms`):
  ```text
  REPRO_A2: 35 steps -> pure_decode=33, mixed=2, cold_chunks=[16, 16], total_cold_tokens=32
  ```
  33 of 35 steps yielded to pure decode, giving cold prefill only 32 tokens in 0.63 s (50.8 tok/s).

**Suggested fix (~3 lines in `control-plane/src/scheduler.rs:797-810`):**
Compute `min_steps` before `tool`, compute `let window_tool_cap = minimum.saturating_add(WINDOW.saturating_sub(minimum.saturating_mul(min_steps)) / 2);`, and cap `tool` with `.min(window_tool_cap)`. Then whenever `can_fit_minimum` is `true`, `minimum * min_steps + 2 * extra <= WINDOW` is mathematically guaranteed, eliminating the dead-zone completely.

---

## 4. Non-Blocking Notes

1. `control-plane/src/scheduler.rs:674` (`DecodeWindow::record`): Now that the post-step `on_time` kill switch was removed from `ffi.rs`, the `bool` return value of `DecodeWindow::record` is only asserted by unit test `scheduler::tests::adaptive_detects_late_replacement_even_after_a_burst` (`scheduler.rs:1420`). Not dead code and clippy-clean; keep if the test remains valuable, or simplify when cleaning up.
2. `control-plane/src/ffi.rs:2559` (`ema_update_integer`): Integer truncation `(prev * 9 + sample) / 10` leaves a small steady-state deadband (e.g., 4.00 tok/step settles at `391` = 3.91 tok/step, giving `min_steps = 103` instead of `100`). This is strictly conservative (never overestimates) and safe.

---

## 5. Offline Rust Verification, Slowdown Scan, Litter Scan & Security Coverage

All commands were executed on CPU 0 (`nice -n 19 ionice -c 3 taskset -c 0`, `CARGO_BUILD_JOBS=1`) against a fresh `/tmp` extract of `db0143ab + cand_c_v3b_overlay_vs_b8.patch`, and `/tmp` was completely deleted and verified gone afterward.

| Check | Command / Scope | Result |
|---|---|---|
| Format | `cargo fmt --manifest-path control-plane/Cargo.toml --check` | **PASS** |
| Lint | `cargo clippy --manifest-path control-plane/Cargo.toml --offline --all-targets -- -D warnings` | **PASS** (0 warnings) |
| Unit tests (control-plane) | `cargo test --manifest-path control-plane/Cargo.toml --offline --lib -- --test-threads=1` | **PASS** (`112 passed; 0 failed`) |
| Core tests | `cargo test --manifest-path control-plane/core/Cargo.toml --offline -- --test-threads=1` | **PASS** (`4 passed; 0 failed`) |
| Cache/budget integration | `cargo test --manifest-path control-plane/Cargo.toml --offline --test cache_and_budget -- --test-threads=1` | **PASS** (`12 passed; 0 failed`) |
| Tokenizer-dependent integration tests | `--test http_gateway` (5 tests), `--test revocation_purge_contract` (11 tests) | **NOT RUN (env)**: requires `HALOMESH_TOKENIZER_PATH` (unset in offline review env) |
| Privacy guard | `python3 ops/check_privacy.py --files <3 touched files + delta patch>` + manual PII/IP/secret regex scan | **PASS** (0 hits) |
| Litter scan | `python3 .../cleanup/scripts/find_litter.py` on `v3 -> v3b` diff | **PASS** (0 candidates) |
| Slowdown red-flag scan | `python3 .../performance/scripts/perf_redflag_scan.py` on `v3 -> v3b` diff | **21 hits (1 HIGH, 20 CHECK), all False positive** (see disposition below) |

### Slowdown Scan Disposition (`perf_redflag_scan.py`, 21 hits)
- `control-plane/src/ffi.rs:6485` (`HIGH SLEEP_OR_SPIN`: `std::thread::sleep(mock.step_delay)`): **False positive** (strictly inside `#[cfg(test)] mod tests` mock `adaptive_mock_step` to simulate a 25 ms step spike).
- `control-plane/src/http.rs:4650, 4701, 4740, 4770, 4775, 4784, 4791, 4793, 4817, 4822, 4829, 4834, 4846, 4852, 4867, 4898, 4903, 4910, 4925, 4943` (`20 CHECK LOCK`): **False positive** (all 20 strictly inside `#[cfg(test)] mod tests` fixtures `DiscardProbeBackend`, `BlockingArmor`, and `sse_and_non_stream_drop_before_finalization_discard_session`).
- Zero added locks, syncs, sleeps, allocations, or logging on any production hot path.

### Security Audit Coverage (Quick Review on Touched Entry Points)
- **Routes enumerated (`control-plane/src/http.rs:318-326`)**: 8 routes total (`/health`, `/ready`, `/v1/models`, `/v1/chat/completions`, `/v1/audio/transcriptions`, `/admin/keys`, `/admin/keys/{id}`, `/admin/keys/{id}/revoke`, `/metrics`).
- **Touched route**: 1 of 1 reviewed in full (`POST /v1/chat/completions`, both `stream: false` and `stream: true`).
- **Tenant isolation**: `parse_session_request` (`http.rs:405-433`) derives `SessionKey` strictly from authenticated `auth.user_id` (never `requested_user_id`), `model_id`, `tokenizer_hash`, and strict 32-hex `x-halomesh-session-id`; `FfiBackend::parked_matches` re-verifies `scope_hash`, `owner_key_id`, `armor_enabled`, and full BLAKE3 token hash. No cross-tenant IDOR or double-discard regressions found.
- **Unvetted session / Armor bypass gap**: Confirmed High finding (Blocking #1 above).
- **Tools not run**: `cargo audit` / `gitleaks` (offline review of 3-file patch; no `Cargo.toml`/`Cargo.lock` or dependency changes).

---

## 6. Stage 3 Five-Pillar Sign-Off Status

| Pillar | Status | Notes |
|---|---|---|
| 1. Correctness & Stability | **FAIL** | Blocking #1 (`http.rs` + `ffi.rs` disconnect-before-park race), Blocking #2 (`DecodeWindow` step-id desync), Blocking #3 (`can_fit_minimum` vs. `grant` mismatch). |
| 2. Security, Isolation & Privacy | **FAIL** | Privacy clean and tenant isolation intact, but Blocking #1 allows deterministic parking of unvetted Turn-1 sessions (bypassing `OutputParser`, `validate_parsed_calls`, and Tool Armor) on non-streaming client disconnect during generation. |
| 3. Lossless Integrity | **PASS** | Zero weight/precision/sampling changes; `kernels/` 100% byte-identical to `cand-c-v3-cross`. |
| 4. Performance & Memory Safety | **FAIL** | Zero hot-path locks/syncs added, but Blocking #2 and #3 can permanently collapse mixed cold prefill to 16 tokens / 250 ms (~52-64 tok/s) on fast hardware, invalidating 3-node mixed-workload A/B benchmarks. |
| 5. Minimalism & Rollback | **PASS** | Tight 3-file Rust-only delta, clean forward/reverse apply, 0 litter hits, C++/HIP `.so` binaries unchanged. |

---

## 7. Action Queue to Unblock (`cand-c-v3c`)

1. **Apply the ~12-line Rust-only fix on top of `cand-c-v3b` (keeping `cand-c-v3-cross` `.so` libraries untouched):**
   - `control-plane/src/http.rs`: Pass `cancel: Arc<AtomicBool>` into `SessionDiscardGuard` so dropping while armed sets `cancel.store(true, Ordering::Release)` before `discard_parked_session(key)`.
   - `control-plane/src/ffi.rs`: Add `&& !seq.cancel.load(Ordering::Acquire)` to `should_park` in `drain_terminals`, and record emitted decode tokens into `active[seq_index].window` inside `run_decode_batch` when `window.step == step_id` and `terminal.is_none()`.
   - `control-plane/src/scheduler.rs`: Cap `tool` in `MixedBudget::grant` against `minimum.saturating_add(WINDOW.saturating_sub(minimum.saturating_mul(min_steps)) / 2)` after computing `min_steps`.
2. **Add 4 targeted regression tests** covering `REPRO_A1` (pure-decode yield recovery), `REPRO_A2` (`18 ms / 250 us / 250 ms` dead-zone), `REPRO_B1` (non-streaming disconnect during `FfiBackend` generation leaves 0 parked sessions), and `REPRO_B2` (`drain_terminals` respects `seq.cancel` when `terminal` is already `Some(Ok(...))`).
3. **Re-run Stage 1 checks** (`cargo fmt --check`, `cargo clippy --offline --all-targets -- -D warnings`, `cargo test --offline --lib`, plus `http_gateway` and `revocation_purge_contract` with `HALOMESH_TOKENIZER_PATH` set) and return the new `cand-c-v3c` delta for Stage 4 re-review before deploying to the 3-node cluster.
