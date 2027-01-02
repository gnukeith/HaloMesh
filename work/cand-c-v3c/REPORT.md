# Candidate C v3c Report (Rust-Only Fixes for `LN-REV-CANDC3B`)

## Summary

Candidate C v3c stacks a minimal Rust-only delta on top of Candidate C v3b (`a4530182850fc5931f73941b109cbdf5abba3ce12558cb1fc3e63893e987fbc6`) to close all three High blocking findings from `LN-REV-CANDC3B`.

Only `control-plane/src/{ffi.rs,http.rs,scheduler.rs}` changed (`3 files changed, 349 insertions(+), 7 deletions(-)`: production `+31/-7`, regression tests `+318/-0`). `kernels/` and `control-plane/core/` are byte-identical to `cand-c-v3` (`KERNELS_VS_V3=EXACT`, `CORE_VS_V3=EXACT`), so the existing `cand-c-v3-cross` `gfx1151` `.so` binaries remain untouched and valid.

## Artifacts and SHA-256 Hashes

| Artifact | Perms | Bytes | SHA-256 |
|---|---:|---:|---|
| Base input: `cand-c-v3` overlay (`overlay.patch`) | `0600` | `876290` | `150897e0f8c8f53ea03a64b00eeb107d4e9462ba912ca1bdfff5eebc3c8c2e37` |
| Base input: `cand_c_v3b_overlay_vs_b8.patch` | `0644` | `938439` | `a4530182850fc5931f73941b109cbdf5abba3ce12558cb1fc3e63893e987fbc6` |
| `cand_c_v3c_delta_vs_cand_c_v3b.patch` | `0644` | `18345` | `0d024c65d7eb9919a75635bcabedb00151b4ea9a6b7a10932718371b2a0ddc93` |
| `cand_c_v3c_overlay_vs_b8.patch` | `0644` | `955031` | `0807323b012bc85416059808fb52f243e428fa8bbaa1fc2f2e8d5e117d5969c8` |

Tree hashes (base commit `db0143abed1c91c5c69f984f0cd69f7df934949d`):
- `b8` base tree: `e9d427789c4c149b3310e01754f024f99bed0211`
- `cand-c-v3b` tree: `3040f0e2a39098a7638e8f8bbf102da1bc8b964f`
- `cand-c-v3c` tree (`b8 + v3b_overlay + v3c_delta` and `b8 + v3c_overlay`): `9269e56201e33f1c19559b81893be6f2883cc07e`
- `kernels/` tree (`cand-c-v3` and `cand-c-v3c`): `1dd61b97800bbeb50afd8a3c0de063986eb31a49` (`KERNELS_VS_V3=EXACT`)
- `control-plane/core/` tree (`cand-c-v3` and `cand-c-v3c`): `9bb24b4eb4709fa3680c58d24dddaa049c41d6b5` (`CORE_VS_V3=EXACT`)

Diffstat (`cand-c-v3b` to `cand-c-v3c`):

```text
 control-plane/src/ffi.rs       | 107 +++++++++++++++++++++++++++-
 control-plane/src/http.rs      | 157 ++++++++++++++++++++++++++++++++++++++++-
 control-plane/src/scheduler.rs |  92 +++++++++++++++++++++++-
 3 files changed, 349 insertions(+), 7 deletions(-)
```

## Exact Fixes (Production Diff `+31/-7`)

1. **Blocking #1: Unvetted Turn-1 parked session on disconnect (`control-plane/src/http.rs`, `control-plane/src/ffi.rs`)**
   - `SessionDiscardGuard<'a>` in `http.rs` now stores `cancel: Arc<AtomicBool>` passed from `chat_completions` (`cancel.clone()`). When dropped while armed (`self.key.take()` returns `Some(key)`), it calls `self.cancel.store(true, Ordering::Release)` before `self.scheduler.discard_parked_session(key)`.
   - Streaming disconnect path (`SseState::drop`) was verified unchanged and already sets `self.cancel.store(true, Ordering::Release)` before calling `self.discard_session()` when `!self.finalized`.
   - `EngineWorker::drain_terminals` in `ffi.rs` adds `&& !seq.cancel.load(Ordering::Acquire)` to `should_park`. By Release-Acquire transitivity across `QueueState`'s mutex, a cancel arriving before `drain_terminals` (even after `apply_track` sets `seq.terminal = Some(Ok(...))`) cancels the sequence instead of calling `park_seq`.

2. **Blocking #2: Pure-decode yield desyncs `DecodeWindow` (`control-plane/src/scheduler.rs`, `control-plane/src/ffi.rs`)**
   - Added `DecodeWindow::record_if_active(&mut self, step: u64, at: Instant, count: u64)` in `scheduler.rs`, which calls `self.record(at, count)` only when `self.step == step`. (Since `next_step_id` starts at `1` and `DecodeWindow::default().step` is `0`, `window.step == step_id` holds only when `run_mixed_batch` stamped that slot for this step.)
   - In `EngineWorker::run_decode_batch`, after `commit_slot_emitted`, call `active[seq_index].window.record_if_active(step_id, Instant::now(), step_tokens)` when `active[seq_index].terminal.is_none()`. Pure-decode yields now replenish the 10-second ring and recover slack instead of latching cold prefill down to 16-token chunks every 250 ms.

3. **Blocking #3: `can_fit_minimum` vs `grant` `2 * extra` dead-zone (`control-plane/src/scheduler.rs`)**
   - In `MixedBudget::grant`, moved `min_steps` before `tool` and added `.min(window_tool_cap)` where `window_tool_cap = minimum.saturating_add(WINDOW.saturating_sub(minimum.saturating_mul(min_steps)) / 2)`.
   - Note on the 4-tok/step boundary case from `LN-REV-CANDC3B`: at `91 ms / 350 us / 250 ms / 400`, `minimum = 99.3 ms` and `steps_for(399) = 100` (not `99`), so `100` future steps plus the current step require `101 * 99.3 ms = 10.0293 s > 10 s`. `MixedBudget::grant` returns `None` there even with `reserve = false` because `DecodeWindow::slack` physically rejects it, not because of the `2 * extra` dead-zone. The three feasible `tok_x100 = 100` dead-zone cases (`18 ms / 250 us / 250 ms`, `16 ms / 350 us / 250 ms`, `18.1 ms / 250 us / 120 ms`) all pass `can_fit_minimum(2)` and return `Some(...)`.

   Follow-up note for reviewer awareness: if a future multi-token workload ever sits near `89 ms / 350 us / 250 ms / 400` (`101 * 97.3 ms = 9.8273 s <= 10 s`), `window_tool_cap` using `min_steps = 100` reserves all remaining `270 ms` as `2 * extra`, leaving `deadline(0, 100) = 0 ms < minimum` in `slack`. That was kept out of scope here to match the exact requested `min_steps` formula.

## Red-to-Green Proof for All 4 Regression Tests

Ran on CPU 8 (`nice -n 19 ionice -c 3 taskset -c 8 env CARGO_BUILD_JOBS=1 cargo test --offline --no-fail-fast --manifest-path <stage>/control-plane/Cargo.toml --lib -- --test-threads=1 <4 tests>`):

- **Before production fixes (`0 passed; 4 failed; 0 ignored; finished in 0.00s`):**
  1. `ffi::tests::adaptive_pure_decode_yield_recovers_window` (`REPRO_A1`): FAILED: `expected a single pure-decode yield to evict the expired token; got pure=10, chunks=[]`
  2. `ffi::tests::drain_terminals_does_not_park_cancelled_terminal_seq` (`REPRO_B2`): FAILED: `cancelled seq with terminal Ok must never park`
  3. `http::tests::non_stream_disconnect_during_generation_discards_without_parking` (`REPRO_B1`): FAILED: `disconnected Turn 1 must be cancelled instead of parked` (`left: [2]`, `right: [1, 2]`)
  4. `scheduler::tests::adaptive_can_fit_minimum_matches_grant_window_cap` (`REPRO_A2`): FAILED: `dead-zone rejected feasible budget 18ms/250µs/250ms/100`

- **After production fixes (`4 passed; 0 failed; 0 ignored; finished in 0.00s`):**
  1. `ffi::tests::adaptive_pure_decode_yield_recovers_window`: `ok`
  2. `ffi::tests::drain_terminals_does_not_park_cancelled_terminal_seq`: `ok`
  3. `http::tests::non_stream_disconnect_during_generation_discards_without_parking`: `ok`
  4. `scheduler::tests::adaptive_can_fit_minimum_matches_grant_window_cap`: `ok` (asserts exact `Some(16)` for `18 ms / 250 us / 250 ms / 100`, `Some(_)` for `16 ms / 350 us / 250 ms / 100` and `18.1 ms / 250 us / 120 ms / 100`, `None` for physically infeasible `91 ms / 350 us / 250 ms / 400` with `reserve = false`, and `false`/`None` for `25 ms / 250 us / 100` and `130 ms / 250 us / 400`)

Note: during the first green run, the `18 ms / 250 us / 250 ms / 100` test expected `Some(420)`, which was corrected to `Some(16)` because `history.slack` at `i = 399` leaves `10_000 - 399 * 24.5 - 2 * 100 = 24.5 ms == minimum`, yielding `floor((24.5 - 20.5) / 0.25) = 16` rows. The `91 ms / 350 us / 250 ms / 400` case was moved to verify physical `slack` rejection (`reserve = false` returns `None`).

## Offline Verification Results (CPU 8)

All commands ran in `/tmp/cand-c-v3c-work` with `CARGO_TARGET_DIR=/tmp/cand-c-v3c-target`, `CARGO_BUILD_JOBS=1`, `nice -n 19 ionice -c 3 taskset -c 8` (no writes to read-only study directories).

| Check | Result |
|---|---|
| `cargo fmt --manifest-path control-plane/Cargo.toml --check` | **PASS** (`FMT_OK`, exit 0) |
| `cargo clippy --offline --manifest-path control-plane/Cargo.toml --all-targets -- -D warnings` | **PASS** (`CLIPPY_OK`, exit 0, 0 warnings) |
| `cargo test --offline --manifest-path control-plane/Cargo.toml --lib -- --test-threads=1` | **PASS** (`116 passed; 0 failed; 0 ignored; 0 measured; finished in 13.28s`) |
| `cargo test --offline --manifest-path control-plane/core/Cargo.toml -- --test-threads=1` | **PASS** (`4 passed; 0 failed; 0 ignored; 0 measured; finished in 0.00s`) |
| `cargo test --offline --manifest-path control-plane/Cargo.toml --test cache_and_budget -- --test-threads=1` | **PASS** (`12 passed; 0 failed; 0 ignored; 0 measured; finished in 0.07s`) |
| Forward & reverse `git apply --check -C3 --whitespace=error` on `cand_c_v3c_delta_vs_cand_c_v3b.patch` | **PASS** (`DELTA_FWD_REV_OK`) |
| Forward & reverse `git apply --check -C3 --whitespace=error` on `cand_c_v3c_overlay_vs_b8.patch` | **PASS** (`OVERLAY_FWD_REV_OK`) |
| Byte-for-byte `diff -ruN --exclude=.git` of `(b8 + v3b_overlay + v3c_delta)` vs `(b8 + v3c_overlay)` | **PASS** (`DIFF_A_B=EMPTY`) |
| Byte-for-byte `diff -ruN` of `kernels/` and `control-plane/core/` vs `cand-c-v3` | **PASS** (`KERNELS_VS_V3=EXACT`, `CORE_VS_V3=EXACT`) |

## Static, Slowdown, Litter, and Privacy Scans

- **Litter scan** (`find_litter.py --base HEAD~1`): `Total candidates: 0`.
- **Slowdown red-flag scan** (`perf_redflag_scan.py --base HEAD~1`): `10 hit(s): 0 HIGH, 10 CHECK`, all inside `#[cfg(test)]` test `http::tests::non_stream_disconnect_during_generation_discards_without_parking` (`control-plane/src/http.rs:4971, 4989, 4997, 5003, 5028, 5029, 5035, 5052, 5075, 5093`). Disposition: **Justified** (unit-test synchronization and mock state for `DisconnectMock`, `ReleaseOnDrop`, and `StubArmor`; zero locks, syncs, sleeps, allocations, or logs added to production paths).
- **Privacy / PII / path / secret scan**: regex scan over all added lines in `cand_c_v3c_delta_vs_cand_c_v3b.patch` returned `SCAN_HITS=0`. (`ops/check_privacy.py` is not present in the `db0143ab` base tree.)

## Not Run Here

- `http_gateway` and `revocation_purge_contract` integration tests (require `HALOMESH_TOKENIZER_PATH`, unset in this offline environment).
- Lean/Anneal proof verification (`control-plane/core/` unchanged).
- `kernels/` cross-build (`kernels/` unchanged; `cand-c-v3-cross` binaries remain valid).
- Cluster deployment, `ssh`/`scp`, `hipcc`, or GPU runs (strictly prohibited here; ready for independent re-review).
