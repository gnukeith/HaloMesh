# Stage 4 Independent Pre-Deploy Re-Review (Reviewer A, an independent reviewer): Candidate C v3c (`LH-DEC19`)

## Verdict

**APPROVE** for drained 3-node Flagship Candidate C v3c A/B benchmarking (paired with the already approved `cand-c-v4-cross` C++/HIP `.so` libraries).

All three High-severity blocking defects caught by `LN-REV-CANDC3B` in `cand-c-v3b` are cleanly and verifiably fixed in a minimal Rust-only delta (`3 files changed, 349 insertions(+), 7 deletions(-)` across `control-plane/src/{ffi.rs,http.rs,scheduler.rs}`: `+31/-7` production lines and `+318/-0` regression tests). `kernels/` and `control-plane/core/` are 100% unchanged, start and end SHA-256 digests match across all four pinned artifacts, offline Rust checks pass on CPU 0 (`fmt`, `clippy -D warnings`, `116/116` lib tests, `4/4` core tests, `12/12` `cache_and_budget` tests), and the release binary `halomesh-control-plane-cand-c-v3c` (mode `0555`) is clean of paths/PII/secrets and disassembly-verified to contain the `v3c` fixes.

---

## What this change does

Candidate C v3c applies a targeted Rust-only delta on top of `cand-c-v3b` to close the three blocking bugs found during `LN-REV-CANDC3B`: preventing unvetted Turn-1 sessions from parking when a client disconnects before parking, keeping `DecodeWindow` updated when mixed batching yields to pure decode so cold prefill never latches at 16 tokens / 250 ms, and capping `MixedBudget::grant`'s tool reservation against remaining 10-second window headroom so `can_fit_minimum` and `grant` stay aligned.

## Changes and why

| Area / file | What changed | Why |
|---|---|---|
| `control-plane/src/http.rs` (`+154/-3`) | `SessionDiscardGuard` now holds `cancel: Arc<AtomicBool>` and sets `cancel.store(true, Ordering::Release)` before `discard_parked_session(key)` on armed drop; adds `non_stream_disconnect_during_generation_discards_without_parking` against real `FfiBackend`. | Stops non-streaming client disconnects during queued/in-flight generation from letting Turn 1 finish and park unvetted. |
| `control-plane/src/ffi.rs` (`+106/-1`) | `drain_terminals` adds `&& !seq.cancel.load(Ordering::Acquire)` to `should_park`; `run_decode_batch` calls `window.record_if_active(step_id, Instant::now(), step_tokens)` when `terminal.is_none()`; adds `adaptive_pure_decode_yield_recovers_window` and `drain_terminals_does_not_park_cancelled_terminal_seq`. | Closes the post-terminal cancel-before-park race and stops pure-decode yields from desyncing `DecodeWindow` and collapsing cold prefill to ~52-64 tok/s. |
| `control-plane/src/scheduler.rs` (`+89/-3`) | Adds `DecodeWindow::record_if_active(step, at, count)`; in `MixedBudget::grant`, moves `min_steps` before `tool` and caps `tool` with `window_tool_cap = minimum + (WINDOW - minimum * min_steps) / 2`; adds `adaptive_can_fit_minimum_matches_grant_window_cap`. | Keeps pure-decode window updates scoped to active mixed yields and eliminates the `can_fit_minimum` vs. `grant` `2 * extra` dead-zone. |

Notable side effects: none outside fixing the three `v3b` regressions. No config, ABI, wire format, kernel, or dependency changes.

---

## 1. Provenance, Scope, and Patch Integrity (PASS)

All four pinned artifacts and the base repo commit were verified with `stat` and `sha256sum` at review start and again at review end (after deleting `/tmp` scratch). Start and end digests matched identically:

| Artifact | Mode | Size (B) | Start SHA-256 == End SHA-256 | Result |
|---|---:|---:|---|---|
| Base repo (`HaloMesh-dspine2`) | commit | N/A | `db0143abed1c91c5c69f984f0cd69f7df934949d` | PASS |
| `cand_c_v3b_overlay_vs_b8.patch` | `0644` | 938,439 | `a4530182850fc5931f73941b109cbdf5abba3ce12558cb1fc3e63893e987fbc6` | PASS |
| `cand_c_v3c_delta_vs_cand_c_v3b.patch` | `0644` | 18,345 | `0d024c65d7eb9919a75635bcabedb00151b4ea9a6b7a10932718371b2a0ddc93` | PASS |
| `cand_c_v3c_overlay_vs_b8.patch` | `0644` | 955,031 | `0807323b012bc85416059808fb52f243e428fa8bbaa1fc2f2e8d5e117d5969c8` | PASS |
| `halomesh-control-plane-cand-c-v3c` | `0555` | 9,846,856 | `b865cba1f771e562e358f7123c559f2fd12612987eb9466f29844540d6ad4bcf` | PASS |

Verified patch properties:
- **Rust-only scope**: `git apply --numstat` and `git status --short` confirm `cand_c_v3c_delta_vs_cand_c_v3b.patch` touches ONLY `control-plane/src/ffi.rs` (`+106/-1`), `control-plane/src/http.rs` (`+154/-3`), and `control-plane/src/scheduler.rs` (`+89/-3`). `git diff --name-only HEAD -- kernels/ control-plane/core/` returned empty (100% unchanged).
- **Tree equivalence**: `diff -ruN --exclude=.git` between `(b8 + cand_c_v3b_overlay_vs_b8 + cand_c_v3c_delta_vs_cand_c_v3b)` and `(b8 + cand_c_v3c_overlay_vs_b8)` returned empty (exit 0), confirming byte-for-byte identity.
- **Forward & reverse apply**: `git apply --check -C3 --whitespace=error` and `git apply --check -R -C3 --whitespace=error` passed cleanly on `v3b_overlay`, `v3c_delta`, and `v3c_overlay`.

---

## 2. Adversarial Audit of All 3 `LN-REV-CANDC3B` Blocking Fixes

### Blocking #1: Unvetted Turn-1 parked sessions on client disconnect (`http.rs`, `ffi.rs`): FIXED (PASS)
- **Non-streaming (`http.rs:1259-1330`, `1532-1560`)**: `submit_async_with_prefix_hints` is synchronous, followed immediately by `SessionDiscardGuard::new(session_key, &state.scheduler, cancel.clone())` with no `.await` point in between. `session_guard.disarm()` runs only after `rx.await`, `OutputParser::push`/`finish`, `validate_parsed_calls`, and `armor_gate(...).await` all succeed. Any early error or Tokio future drop invokes `SessionDiscardGuard::drop`, which executes `self.cancel.store(true, Ordering::Release)` strictly before `self.scheduler.discard_parked_session(key)` (`QueueControl::DiscardSession`).
- **Streaming (`http.rs:1513-1522`, `1599-1604`, `1716-1725`)**: `SseState` is constructed synchronously after submission and moved into the response stream. Both `SseState::drop` (when `!self.finalized`) and `SseState::fail` execute `self.cancel.store(true, Ordering::Release)` strictly before `self.discard_session()` (which uses `Option::take()` to prevent double-discard).
- **Worker memory ordering (`ffi.rs:3233-3252`, `3497-3500`, `4577-4581`, `4696-4701`)**:
  - If `DiscardSession` is popped while the job is still in `JobQueue`, Release-Acquire synchronization through `QueueState`'s mutex guarantees `admit_pending` sees `cancel.load(Acquire) == true` and completes with `BackendError::Cancelled` without entering `active`.
  - If `DiscardSession` is popped while the job is in `active` or after `apply_track` sets `seq.terminal = Some(Ok(...))` and before `drain_terminals`, `drain_terminals` now checks `&& !seq.cancel.load(Ordering::Acquire)` on `should_park`, so `park_seq` never runs and `PendingCancel` frees KV slots in the engine.
  - If `park_seq` ran before `DiscardSession` was enqueued or popped, the queued `QueueControl::DiscardSession` is popped at the top of the next worker loop iteration and `discard_parked_key` removes the entry and queues an orphan cancel.
- **Regression coverage**: Both `http::tests::non_stream_disconnect_during_generation_discards_without_parking` (real `FfiBackend` + `chat_completions`) and `ffi::tests::drain_terminals_does_not_park_cancelled_terminal_seq` passed.

### Blocking #2: Pure-decode yield `DecodeWindow` desync (`scheduler.rs`, `ffi.rs`): FIXED (PASS)
- **Invariant check (`scheduler.rs:665-691`, `ffi.rs:2660, 2730, 3866-3968, 4097-4125`)**: `next_step_id` starts at `1` and monotonically increases by `1` per engine step, while `DecodeWindow::default().step` starts at `0`. Therefore `window.step == step_id` holds inside `run_decode_batch` if and only if `run_mixed_batch` stamped that exact decoder slot via `begin_step(self.next_step_id)` immediately before yielding to `run_decode_batch`.
- **Slot-selection superset check**: `run_mixed_batch` selects up to `HM_STEP_MAX_SLOTS - 1` active decoders (`seq.prefill_done && seq.terminal.is_none()`), sorted by `(cohort, index)`. `run_decode_batch` selects up to `HM_STEP_MAX_SLOTS` active decoders with the exact same filter and sort key. Every decoder stamped by `run_mixed_batch` is guaranteed to run in `run_decode_batch`, and any extra `HM_STEP_MAX_SLOTS`-th decoder has `window.step != step_id`, so `record_if_active` cleanly skips it.
- **Normal pure-decode path**: Outside mixed yields, `window.step < step_id`, so `record_if_active` is a no-op and `begin_step` still clears stale history when mixed prefill later resumes.
- **Recovery check**: On a pure-decode yield, `record_if_active` pushes `step_tokens` timestamps into `window.times`, evicting expired timestamps and restoring slack within 1 step instead of latching cold prefill to 16 tokens / 250 ms.
- **Regression coverage**: `ffi::tests::adaptive_pure_decode_yield_recovers_window` passed (`pure_decode_steps == 1`, `total_cold_tokens > 1_000`).

### Blocking #3: `MixedBudget::can_fit_minimum` vs. `grant` dead-zone (`scheduler.rs`): FIXED (PASS)
- **Algebraic check (`scheduler.rs:776-832`)**: Moving `min_steps` before `tool` and capping `tool` with `.min(window_tool_cap)` where `window_tool_cap = minimum + (WINDOW - minimum * min_steps) / 2` guarantees `extra = tool - minimum <= (WINDOW - minimum * min_steps) / 2`, so `minimum * min_steps + 2 * extra <= WINDOW` holds whenever `can_fit_minimum(n)` is true. The early rejection guard at `scheduler.rs:820-826` can no longer fire in contradiction of `can_fit_minimum`.
- **Exhaustive sweep on `LH-DEC19`'s multi-token `steps_for(399) + 1` note**: Ran a full sweep across `row_us in {150, 250, 350, 615}` and `decode_ms in [5.0..120.0]` (`step = 250 ms`, `n = 2`):
  - `tok_x100 in {100, 150, 300, 350}` (`min_steps == steps_for(399) + 1`): **ZERO dead-zone** (0 points across all sweeps).
  - `tok_x100 in {200, 250, 391, 400}` (`steps_for(399) + 1 == min_steps + 1`): a ~1.5-2 ms sliver right against the 40 tok/s physical SLA floor where `DecodeWindow::slack` overcounts 1 step (`j399 + 1 = 101` vs. `min_steps = 100` at 4 tok/step):
    - `tok_x100 = 400` (4.00 tok/step): `decode in [84.9..95.3] ms` (`minimum in [97.97..100.00] ms`, ~40-47 tok/s).
    - `tok_x100 = 391` (4-tok EMA steady state): `decode in [82.0..92.3] ms` (`minimum in [95.07..97.07] ms`).
    - `tok_x100 = 200` (2.00 tok/step): `decode in [35.2..45.3] ms` (`minimum in [48.27..50.00] ms`).
  - **Cluster EMA impact**: Real 3-node Strix Halo baseline runs at ~18.6 ms/1-tok (`tok_x100 = 100`, zero dead-zone), and 3-node DSpine2 speculative decode runs at ~25-40 ms/4-tok (~2.5-3.5x faster than the 82-95 ms sliver, which sits directly on the 40 tok/s floor). Confirmed zero impact on any real cluster EMA.
- **Regression coverage**: `scheduler::tests::adaptive_can_fit_minimum_matches_grant_window_cap` passed across all feasible dead-zone cases (`18ms/250us/250ms`, `16ms/350us/250ms`, `18.1ms/250us/120ms`), the `91ms/350us/250ms/400` physical `slack` rejection, and both infeasible baselines.

---

## 3. Non-Blocking Notes

1. **Multi-token `steps_for(399) + 1` 1-step overcount (`scheduler.rs:738`)**: As noted by `LH-DEC19` and quantified above, `DecodeWindow::slack` evaluates `steps_for(399)` future steps plus the current step, which is 1 step tighter than `min_steps` when `tok_x100` divides `40_000` (or nearly does, e.g., `200`, `250`, `391`, `400`). It only affects a narrow band right at the 40 tok/s floor and does not impact real cluster EMAs; worth aligning in a future cleanup.
2. **Per-slot `Instant::now()` in `run_decode_batch` (`ffi.rs:3964`)**: `Instant::now()` is evaluated as an argument before `record_if_active` checks `self.step == step`. On Linux x86-64 vDSO this is ~20 ns per decode slot (~0.0002% of a 10-30 ms decode step), so negligible, though hoisting `Instant::now()` outside the loop or taking a lazy timestamp would avoid the repeated vDSO read on pure decode batches.

---

## 4. Offline Rust Verification, Scans, Security Coverage & Binary Hygiene (PASS)

All Rust commands ran pinned to CPU 0 (`nice -n 19 ionice -c 3 taskset -c 0`, `CARGO_BUILD_JOBS=1`) against a fresh `/tmp` reconstruction of `db0143ab + cand_c_v3c_overlay_vs_b8.patch`, and `/tmp` scratch was completely removed and verified gone afterward.

| Check | Command / Scope | Result |
|---|---|---|
| Format | `cargo fmt --manifest-path control-plane/Cargo.toml --check` | **PASS** |
| Lint | `cargo clippy --manifest-path control-plane/Cargo.toml --offline --all-targets -- -D warnings` | **PASS** (0 warnings) |
| Unit tests (`--lib`) | `cargo test --manifest-path control-plane/Cargo.toml --offline --lib -- --test-threads=1` | **PASS** (`116 passed; 0 failed`) |
| Core tests | `cargo test --manifest-path control-plane/core/Cargo.toml --offline -- --test-threads=1` | **PASS** (`4 passed; 0 failed`) |
| Cache/budget tests | `cargo test --manifest-path control-plane/Cargo.toml --offline --test cache_and_budget -- --test-threads=1` | **PASS** (`12 passed; 0 failed`) |
| Tokenizer integration tests | `--test http_gateway`, `--test revocation_purge_contract` | **NOT RUN (env)**: requires `HALOMESH_TOKENIZER_PATH` (unset offline) |
| Litter scan | `find_litter.py --base HEAD` on `v3b -> v3c` diff | **PASS** (`0` candidates) |
| Privacy/secret scan | Regex scan on added lines of `cand_c_v3c_delta_vs_cand_c_v3b.patch` | **PASS** (`0` hits) |
| Slowdown red-flag scan | `perf_redflag_scan.py` on `v3b -> v3c` diff | **10 hits (0 HIGH, 10 CHECK), all False positive** (strictly inside `#[cfg(test)]` `non_stream_disconnect_during_generation_discards_without_parking` at `http.rs:4971, 4989, 4997, 5003, 5028, 5029, 5035, 5052, 5075, 5093`; zero locks/syncs/allocs/logs added on production hot paths) |

### Release Binary Hygiene & Build Provenance (`halomesh-control-plane-cand-c-v3c`): PASS
- **ELF & `ldd`**: `ELF 64-bit LSB pie executable, x86-64`, BuildID `7bee66c722786d43e27430037737d0171d3c148d`, mode `0555`, size `9,846,856` bytes. Dynamic dependencies limited to standard system libraries only (`libgcc_s.so.1`, `libm.so.6`, `libc.so.6`, `ld-linux-x86-64.so.2`), zero `RPATH`/`RUNPATH`, zero `.debug_*` sections.
- **Strings hygiene**: `home_hits=0`, `tmp_hits=0`, `private_ip_hits=0`, `email_or_key_hits=0`.
- **Build-log & symbol match**: Matches `cand-c-v3c.build.log` (`Finished 'release' profile [optimized] target(s) in 23.38s`, 0 warnings). Binary differs from `halomesh-control-plane-cand-c-v3b`, with updated sizes for `run_decode_batch` (`0xcd7` -> `0xd67`) and `MixedBudget::grant` (`0xe7e` -> `0x1056`) plus new `SessionDiscardGuard` `drop_glue` (`0xb3` bytes). Disassembly of `SessionDiscardGuard` `drop_glue` directly confirms the release store `movb $0x1, 0x10(%rax)` before the indirect `discard_parked_session` call and `lock decq (%rax)` `Arc` drop.

### Security Audit Coverage (Quick Review)
- **Touched route**: 1 of 1 (`POST /v1/chat/completions`, both `stream: false` and `stream: true`) reviewed in full.
- **Unvetted session parking / Tool Armor bypass**: Blocking #1 closed on both streaming and non-streaming disconnect paths; tenant isolation (`SessionKey` bound to authenticated `auth.user_id`, model, tokenizer hash, and rolling BLAKE3 state hash) intact.
- **Tools not run**: `cargo audit` / `gitleaks` (offline 3-file Rust delta; zero `Cargo.toml`/`Cargo.lock` changes).

---

## 5. Stage 3 Five-Pillar Sign-Off

| Pillar | Status | Notes |
|---|---|---|
| 1. Correctness & Stability | **PASS** | All three `LN-REV-CANDC3B` blockers fixed with red-to-green regression coverage; `116/116` lib, `4/4` core, `12/12` `cache_and_budget` pass. |
| 2. Security, Isolation & Privacy | **PASS** | Zero unvetted Turn-1 parked sessions on client disconnect; 0 PII/secret/path hits in patch and release binary. |
| 3. Lossless Integrity | **PASS** | Zero weight, precision, sampling, or kernel changes (`kernels/` 100% unchanged). |
| 4. Performance & Memory Safety | **PASS** | `DecodeWindow` recovery and `MixedBudget` dead-zone fixed; zero hot-path locks, syncs, allocations, or logging added. |
| 5. Minimalism & Rollback | **PASS** | Minimal `+31/-7` production Rust-only delta, clean forward/reverse apply, 0 litter hits, clean binary rollback to `b8`/`v3b`. |
