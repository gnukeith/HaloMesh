# Candidate C v3b Report (Rust-Only Fixes for `LN-REV-CANDC3`)

## Summary

Candidate C v3b fixes all 3 blocking Rust `A23` defects and the 1 non-blocking `http.rs` disconnect-discard finding from [REPORT.md](/workspace/HaloMesh/work/review-candc3-a/REPORT.md) on top of Candidate C v3 (`150897e0f8c8f53ea03a64b00eeb107d4e9462ba912ca1bdfff5eebc3c8c2e37`).

Only `control-plane/src/{ffi.rs,http.rs,scheduler.rs}` changed (`3 files changed, 905 insertions(+), 94 deletions(-)`). Zero files under `kernels/` or `control-plane/core/` were touched (`KERNELS_MATCH=EXACT`, tree `1dd61b97800bbeb50afd8a3c0de063986eb31a49`), so all 4 already-approved `cand-c-v3-cross` `gfx1151` binaries remain valid and byte-identical.

## Artifacts and SHA-256 Hashes

| Artifact | Perms | Bytes | SHA-256 |
|---|---:|---:|---|
| Base input: `cand_c_v3_overlay_vs_b8.patch` | `0644` | `876290` | `150897e0f8c8f53ea03a64b00eeb107d4e9462ba912ca1bdfff5eebc3c8c2e37` |
| `cand_c_v3b_delta_vs_cand_c_v3.patch` | `0644` | `52909` | `35230a5381d692b85eb8df4a4ed79154ae28c16a6452739bdf1b1d49274e1359` |
| `cand_c_v3b_overlay_vs_b8.patch` | `0644` | `938439` | `a4530182850fc5931f73941b109cbdf5abba3ce12558cb1fc3e63893e987fbc6` |

Tree hashes (base commit `db0143abed1c91c5c69f984f0cd69f7df934949d`):
- `b8` base tree: `e9d427789c4c149b3310e01754f024f99bed0211`
- `cand-c-v3` tree: `09a18ab58dd097c340b909b6123a48c03a0a051c`
- `cand-c-v3b` tree (`b8 + cand_c_v3 + delta`): `3040f0e2a39098a7638e8f8bbf102da1bc8b964f`
- `cand-c-v3b` tree (`b8 + overlay`): `3040f0e2a39098a7638e8f8bbf102da1bc8b964f`
- `kernels/` tree (`cand-c-v3` and `cand-c-v3b`): `1dd61b97800bbeb50afd8a3c0de063986eb31a49` (`KERNELS_MATCH=EXACT`)

## Line-by-Line Closure of All 4 Findings

Line numbers below refer to the reconstructed `cand-c-v3b` tree (`3040f0e2a39098a7638e8f8bbf102da1bc8b964f`).

1. **Blocker #1 (CRITICAL, `scheduler.rs:652-825`, `ffi.rs:2521-2556, 3947-3963, 4082-4133, 4285-4304`):**
   - Added `decode_tok_per_step_x100: u64` (default `100` = `1.0 tok/step`) to `EmaState` and `MixedBudget`, updated via `EmaState::observe_decode_tokens` using the minimum non-zero `step_count` across decode slots in both `run_decode_batch` and `run_mixed_batch` so speculative multi-token decode steps (such as DSpine2 `30 ms/step` emitting 4 tok/step) are credited accurately without masking a slower peer stream.
   - Scaled `DecodeWindow::slack` pacing and remaining-step counts by `tok_per_step_x100` (clamped to `100..=FLOOR * 100`, exact `1.0` equivalence with old behavior at `100`).
   - Extracted `MixedBudget::fixed_and_min` and `MixedBudget::can_fit_minimum` (`scheduler.rs:750-785`) so feasibility math lives in one place.
   - Capped `tool` in `MixedBudget::grant` at `MIXED_GAP.saturating_sub(minimum)` (with `.max(minimum)` so infeasible `minimum` still returns `None` cleanly instead of masking overflow or dead budgets). This removes the `minimum + tool > MIXED_GAP` false rejection at `step_budget = 250 ms`.
   - Replaced the `BackendError::Rejected("mixed prefill cannot meet decode or progress deadline")` hard abort in `run_mixed_batch` (`ffi.rs:4100-4132`) with graceful degradation:
     - When `age < MIXED_GAP`, the request cap allows `HM_MIXED_PREFILL_CHUNK_MIN` (or remaining), and `budget.can_fit_minimum(self.decode_indices.len())` holds, yield one pure decode step (`run_decode_batch`) so decoders recover slack.
     - Otherwise run `target = if age >= MIXED_GAP { cold } else { chosen }` (preserving `prioritize_short` for tool returns while preventing starvation past `MIXED_GAP`), sized to `remaining.min(cap).clamp(1, HM_MIXED_PREFILL_CHUNK_MIN)` for `cold` (protecting decode latency) and `remaining.min(cap).max(1)` for short tool returns (preserving tool-return TTFT).
   - Derived `Clone, Copy` on `MixedBudget` (`scheduler.rs:741`).

2. **Blocker #2 (HIGH, `ffi.rs:4082-4090, 4276, 4473`):**
   - Preserved `progress_at = progress_at_admitted.unwrap_or_else(Instant::now)` in `admit_pending` (preserving FIFO `oldest_cold` ordering and the existing `mm.progress_at == turn2_admitted_at` test contract).
   - Refreshed `active[chosen].progress_at = Instant::now()` after `run_prefill_batch` advances a sequence (`ffi.rs:4473`) and unconditionally after `run_mixed_batch` advances a sequence (`ffi.rs:4276`, covering YOCO solo-to-mixed steps too).
   - Refreshed `active[cold].progress_at = now` and set `active[cold].prefill_mixed = true` on first entry into `run_mixed_batch` when `!active[cold].prefill_mixed` (`ffi.rs:4086-4089`), so `> 250 ms` spent in `JobQueue` or solo prefill never reads as stalled on the first mixed step.

3. **Blocker #3 (HIGH, `ffi.rs:4276-4305`):**
   - Deleted `on_time` and the post-step hard-abort block (`BackendError::Rejected("mixed prefill exceeded decode or progress deadline")`).
   - Kept `active[chosen].progress_at = Instant::now()`, `tool_reserved = false` when a non-cold sequence ran, `active[seq_index].window.record(Instant::now(), step_tokens)`, and `self.ema.observe_decode_tokens(min_step_tokens)`. A completed `Some(Ok(FinishReason::Length))` (or any `Some(Ok(_))`) terminal state is never overwritten on a latency spike.

4. **Should-Fix (`http.rs:1259, 1322, 1531-1551, 1594-1596, 1675-1679, 1733`):**
   - Added `SessionDiscardGuard<'a>` in `http.rs`, armed right after non-streaming `submit_async_with_prefix_hints` succeeds (`http.rs:1259`) and disarmed once `armor_gate(...).await` returns `Ok(())` (`http.rs:1322`). Drop automatically invokes `discard_parked_session(key)` on client disconnect during `armor_gate(...).await`, `rx` timeout/error, parser error, validation error, or Armor denial.
   - Updated `SseState::drop` (`http.rs:1594-1596`) to call `if !self.finalized { self.discard_session(); }`.
   - Changed `SseState::discard_session(&mut self)` (`http.rs:1675-1679`) to `.take()` `self.session_discard` so discard runs at most once, called it inside `SseState::fail` (`http.rs:1733`), and removed the 7 redundant manual `self.discard_session()` calls immediately preceding `self.fail(...)` / inside `if self.abort_if_failed()`.

## Proof All 7 New Regression Tests Catch the Old Bugs

Ran on CPU 9 with `nice -n 19 ionice -c 3 taskset -c 9 cargo test --offline --no-fail-fast --manifest-path <stage>/control-plane/Cargo.toml --lib -- <7 tests>`:

- **Against unmodified `cand-c-v3` (`0 passed; 7 failed; 0 ignored; finished in 0.03s`):**
  1. `ffi::tests::adaptive_default_ema_completes_cold_mixed_prefill` -> FAILED: `default EMA aborted cold prefill: Some(Err(Rejected("mixed prefill cannot meet decode or progress deadline")))`
  2. `ffi::tests::adaptive_strix_halo_ema_completes_cold_mixed_prefill` -> FAILED: `strix halo EMA aborted cold prefill: Some(Err(Rejected("mixed prefill cannot meet decode or progress deadline")))`
  3. `ffi::tests::adaptive_dspine2_multitoken_decode_completes_cold_mixed_prefill` -> FAILED: `DSpine2 30ms/4-tok aborted cold prefill: Some(Err(Rejected("mixed prefill cannot meet decode or progress deadline")))`
  4. `ffi::tests::adaptive_tool_reserve_250ms_step_budget_completes_cold_mixed_prefill` -> FAILED: `250ms step_budget aborted cold prefill: Some(Err(Rejected("mixed prefill cannot meet decode or progress deadline")))`
  5. `ffi::tests::adaptive_solo_prefill_over_250ms_transitions_to_mixed_without_abort` -> FAILED: `run_prefill_batch must refresh progress_at`
  6. `ffi::tests::adaptive_final_chunk_spike_preserves_length_finish_reason` -> FAILED: `post-step spike must preserve Ok(Length), got Some(Err(Rejected("mixed prefill exceeded decode or progress deadline")))`
  7. `http::tests::sse_and_non_stream_drop_before_finalization_discard_session` -> FAILED: `early SSE drop must discard unvetted session` (`left: []`, `right: [key_a1]`)

Note: Tests 4 and 7 were tightened slightly during green verification (`adaptive_chunk(...).is_some()` assertion in Test 4, `armor_default: true` + `"thinking_mode":"chat"` + 5s `Notify` timeouts in Subcases A2/B1/B2 of Test 7 so Subcase B actually entered `armor_gate`). Test 5 also exposed the YOCO solo-to-mixed `progress_at` refresh gap during the first green run, which was fixed at `ffi.rs:4276`.

## Final Verification Results (CPU 9)

- `nice -n 19 ionice -c 3 taskset -c 9 cargo fmt --manifest-path <stage>/control-plane/Cargo.toml --check`: `FMT_OK` (exit 0)
- `nice -n 19 ionice -c 3 taskset -c 9 cargo clippy --offline --manifest-path <stage>/control-plane/Cargo.toml --all-targets -- -D warnings`: `CLIPPY_OK` (exit 0, 0 warnings)
- `nice -n 19 ionice -c 3 taskset -c 9 cargo test --offline --manifest-path <stage>/control-plane/Cargo.toml --lib`: `test result: ok. 112 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 13.31s` (exit 0; 105 pre-existing + 7 new regression tests)
- Patch composition and apply checks:
  - Forward `git apply --check -C3 --whitespace=error` and reverse `git apply -R --check -C3 --whitespace=error` passed for both `cand_c_v3b_delta_vs_cand_c_v3.patch` (on `b8 + cand_c_v3`) and `cand_c_v3b_overlay_vs_b8.patch` (on `b8`).
  - `diff -ruN --exclude=.git` between `b8 + cand_c_v3 + delta` and `b8 + overlay`: empty (`DIFF_A_B=EMPTY`, `TREE_MATCH=EXACT`).
  - `kernels/` tree unchanged from `cand-c-v3` (`KERNELS_MATCH=EXACT`).
  - `git diff --stat HEAD~1 HEAD` touches only `control-plane/src/{ffi.rs,http.rs,scheduler.rs}`.

## Static, Perf, and Privacy Scans

- `find_litter.py` on the `cand-c-v3 -> cand-c-v3b` diff: `Total candidates: 0`.
- `perf_redflag_scan.py` on the `cand-c-v3 -> cand-c-v3b` diff: 21 hits (1 `HIGH`, 20 `CHECK`), all in `#[cfg(test)]` code, 0 in production paths:
  - `SLEEP_OR_SPIN` (`control-plane/src/ffi.rs:6485`): **Justified** (`AdaptiveMock` simulating a deterministic 25 ms single-step spike in `adaptive_final_chunk_spike_preserves_length_finish_reason`).
  - `LOCK` (`control-plane/src/http.rs:4650,4701,4740,4770,4775,4784,4791,4793,4817,4822,4829,4834,4846,4852,4867,4898,4903,4910,4925,4943`): **Justified** (unit-test fixtures `DiscardProbeBackend`, `BlockingArmor`, `StubArmor`, and `MemoryBudget`).
- Privacy, PII, secret, and em-dash scan across all added lines of `cand_c_v3b_delta_vs_cand_c_v3.patch`: `ZERO_HITS`.
- Read-only source repo `/workspace/HaloMesh-dspine2`: clean (`git status --short` empty).

## Not Run Here

- `cargo test` for `revocation_purge_contract` integration tests (requires `HALOMESH_TOKENIZER_PATH`).
- Lean/Anneal proof verification (no files under `control-plane/core/` changed).
- Cross-build of `kernels/` (unchanged; `cand-c-v3-cross` `gfx1151` binaries remain valid).
- Cluster deployment or live 3-node A/B benchmarking (strictly prohibited here; awaiting independent review of `cand-c-v3b`).
