# Independent Stage-4 Pre-Deploy Security & Correctness Re-Review — Flagship Candidate C v3b (`LH-DEC18`)

Reviewer B (independent review). Audit target: `cand-c-v3b_overlay_vs_b8.patch` (Rust-only delta on top of approved C++/HIP `cand-c-v3-cross`).
Scope: `control-plane/src/{ffi.rs,http.rs,scheduler.rs}` only.

## Verdict: **APPROVE**

Safe for drained 3-node Flagship Candidate C v3b A/B benchmarking. 0 blockers, 0 high, 1 low residual (pre-existing non-stream disconnect race, strictly improved vs v3), 3 informational notes.

---

## 1. Artifact Integrity (START == END)

| Artifact | Bytes | SHA-256 (start) | SHA-256 (end) | Match |
|---|---:|---|---|---|
| Base commit | — | `db0143abed1c91c5c69f984f0cd69f7df934949d` (tree `e9d427789c4c149b3310e01754f024f99bed0211`) | same | ✅ |
| `cand-c-v3/cand_c_v3_overlay_vs_b8.patch` | 876290 | `150897e0…c8c2e37` | `150897e0f8c8f53ea03a64b00eeb107d4e9462ba912ca1bdfff5eebc3c8c2e37` | ✅ |
| `cand-c-v3b/cand_c_v3b_delta_vs_cand_c_v3.patch` | 52909 | `35230a53…74e1359` | `35230a5381d692b85eb8df4a4ed79154ae28c16a6452739bdf1b1d49274e1359` | ✅ |
| `cand-c-v3b/cand_c_v3b_overlay_vs_b8.patch` | 938439 | `a4530182…87fbc6` | `a4530182850fc5931f73941b109cbdf5abba3ce12558cb1fc3e63893e987fbc6` | ✅ |
| `cand-c-v3-cross/runtime/libhalomesh_runtime.so` (`0555`) | — | `6747278f…4a97b8` | `6747278f55ab05b144fd6e95b3b2b8dd0e3dec9fb5ab2eee327994029d4a97b8` | ✅ |
| `cand-c-v3-cross/kernel/libhalomesh_kernels.so` (`0555`) | — | `fc07ad6d…15cb07` | `fc07ad6de585f6eca88ff15efbe968592b200d6a35d7c146dedbfcb11115cb07` | ✅ |

Read-only directories were never written. Cross tree `src/kernels` vs v3b `kernels/`: `diff -ruN` = 0 bytes.

## 2. Patch Composition & Apply (fresh `/tmp/halomesh` extract, `git apply -C3 --whitespace=error`)

- Delta touches **only** `control-plane/src/{ffi.rs,http.rs,scheduler.rs}` (`905 insertions(+), 94 deletions(-)`: ffi 482/34, http 346/31, scheduler 77/29). Zero `kernels/`, `core/`, `tests/` hunks.
- Forward apply checks: v3 overlay on b8 = OK (0 fuzz); delta on v3 = OK (0 fuzz); v3b overlay on b8 = OK (0 fuzz).
- Reverse apply checks: `-R --check -C3 --whitespace=error` all OK for v3 overlay, delta, v3b overlay.
- Re-applying delta to already-patched tree fails cleanly (expected, not idempotent).
- Tree hashes (recomputed independently):
  - `b8`: `e9d427789c4c149b3310e01754f024f99bed0211`
  - `b8 + v3`: `09a18ab58dd097c340b909b6123a48c03a0a051c`
  - `b8 + v3 + delta`: `3040f0e2a39098a7638e8f8bbf102da1bc8b964f`
  - `b8 + v3b overlay`: `3040f0e2a39098a7638e8f8bbf102da1bc8b964f`
  - `diff -ruN` between the two reconstructed trees = **0 bytes** (byte-identical).
  - `kernels/` tree v3 == v3b == `1dd61b97800bbeb50afd8a3c0de063986eb31a49` (`KERNELS_MATCH=EXACT`).
- `cand-c-v3-cross/overlay.patch` sha256 == `150897e0…` (v3 overlay), so built `.so`s correspond to unchanged kernels.

## 3. Code Audit (line numbers in reconstructed v3b tree)

### 3.1 `decode_tok_per_step_x100` math (`scheduler.rs:687-832`, `ffi.rs:2521-2556, 3947-3963, 4289-4308`)

- `EmaState::observe_decode_tokens`: `sample = tokens.clamp(1, 513) * 100` (51300 max, no overflow); `ema_update_integer` uses `u128`. Default = `100`.
- `tok_x100` clamped `100..=FLOOR*100 (40000)` in **both** `slack` and `fixed_and_min`; never zero → `div_ceil(tok_x100)` safe. `steps_for` args bounded ≤ 399 (`missing+i ≤ 400-1`), so no overflow/truncation.
- `pace = WINDOW.as_nanos() * tok_x100 / (400*100)` ns ∈ [25 ms, 250 ms] (`.min(MIXED_GAP)`); `u128` intermediate max ≈ 4e14. At `tok_x100=100` it is exactly `25 ms == WINDOW/FLOOR` (old value).
- `steps_for(missing-1)` and `steps_for(missing+i)` scale deadlines by steps-to-replace; `min_steps = ceil(400*100/tok_x100)` scales the `grant`/`can_fit_minimum` window checks.
- `run_decode_batch` and `run_mixed_batch` take `min` over non-zero `step_count` across decode slots — slowest stream governs (4-tok stream + 1-tok stream → 1.0 tok/step, no masking). `step_count == 0` ignored (that slot still errors in `apply_track`).
- **Identity proof**: scratch fuzz probe 3000 random histories (`tok_x100=100`): new `slack == old slack` bit-exact; 4000 random budgets: old `Some` ⇒ new `Some`, exact equality whenever tool-cap branch unchanged; scaled slack clamped ≤250 ms, monotone non-decreasing in `tok_x100`, clamp-equivalent outside range. Extreme scan (`row=0/1ns/MAX`, `decode=0/MAX`, `step=0/MAX`, `cap∈{0,1,15,16,512,MAX}`, `tok∈{0,1,99,100,40000,40001,MAX}`) no panic; `row==0`/`n==0`/`cap==0` return `None` before division.
- **Tool cap**: `tool = cost(512).min(step).min(MIXED_GAP - minimum).max(minimum)`; `minimum+tool > MIXED_GAP` still rejects infeasible `minimum > gap/2` (returns `None`; no masking). Removes 250 ms-budget false rejection (`minimum+tool==gap` passes; paced to 16 rows).

### 3.2 Graceful mixed-batch degradation (`ffi.rs:4082-4132`, loop `4743-4763`)

- Both old hard aborts (`Rejected("mixed prefill cannot meet…")`, `Rejected("mixed prefill exceeded…")`) are gone (grep confirms no such strings). No HTTP-500 terminal injection on latency slack.
- Grant path unchanged when feasible. Fallback:
  1. `age < MIXED_GAP && request_ok && can_fit_minimum(n)` → clear indices, run **pure decode** step (decoders advance, cold clock ages).
  2. Else `target = age >= MIXED_GAP ? cold : chosen`; cold chunk `remaining.min(cap).clamp(1,16)`; short-return (chosen≠cold) chunk `remaining.min(cap).max(1)`.
- Progress guarantee: `age` grows each yield; at `age ≥ MIXED_GAP` path 2 always sends `1..=16` tokens for cold (mixed step still includes all decode slots, so decoders progress too). `request.prefill_chunk = 0/1` still guaranteed `chunk ≥ 1`, bounded by `remaining` (`remaining≥1` invariant; `last = offset+chunk == total`), `chunk ≤ ring_cap` (ring reserves `n_decode` tokens; `mixed_tokens.len() = chunk + n_decode ≤ 8192`).
- Yield path does not touch `progress_at`/`tool_reserved`/cursor; `begin_step` was already called with the same `step_id` the pure decode batch runs, so window step continuity is accurate.
- Scratch liveness probes (6 EMA/chunk regimes incl. `decode=240ms/row=50ms`, `decode=1s/row=1s`, `req_chunk=0`, `req_chunk=1`, 4/8 tok/step): every case reaches `prefill_offset == total` with `Some(Ok(FinishReason::Length))`, no overshoot, decoders never errored, bounded steps. Short-return preemption probe: 33-token return finishes in ≤4 steps under extreme EMA, cold still finishes.

### 3.3 `progress_at` refresh + post-step kill-switch removal (`ffi.rs:4084-4090, 4276-4285, 4473`)

- `admit_pending` still sets `progress_at = admitted_at` (preserves FIFO `oldest_cold` ordering and `mm.progress_at == turn2_admitted_at` contract).
- First mixed entry (`!prefill_mixed`) refreshes `progress_at = now` and sets `prefill_mixed = true` (covers queue wait and YOCO/solo prefill > 250 ms).
- Post-step `active[chosen].progress_at = Instant::now()` on both mixed (4276) and solo prefill (4473).
- Post-step kill block deleted: only `tool_reserved = false` (when `chosen != cold`) and `window.record(...)` remain; a terminal `Some(Ok(FinishReason::Length))`/`Some(Ok(Stop))` set in `apply_track` is never overwritten. Note `window.record` is now non-short-circuiting (return value unused) — intentional, was only for `on_time`.

### 3.4 `SessionDiscardGuard` / `SseState` (`http.rs:1259, 1322, 1531-1552, 1591-1597, 1675-1679, 1731-1740, 1846-1995`)

- Non-stream: guard armed immediately after `submit_async_with_prefix_hints` (no await between submit and arm), stays live across `rx` timeout/channel/parser/validate/`armor_gate`; disarmed only after `armor_gate` returns `Ok(())`. `Drop` on cancel-in-future or error paths discards exact `SessionKey`.
- `SessionKey` built from `auth.user_id` (never `target_user`), `model_id`, tokenizer hash, session id; `discard_parked_key` does exact `parked.remove(key)` (user-scoped, no cross-tenant eviction), queues orphan cancel for engine seq. Tenant isolation holds.
- Streaming: `SseState::discard_session(&mut self)` now `.take()`s option → idempotent at-most-once. `fail()` discards then sets `finalized = true`. `Drop` sets `cancel=true` then discards iff `!finalized`. Successful `finalize()` sets `finalized = true` only after armor Allow + metrics/trace → vetted session stays parked. Early drop / drop during `armor_gate` await (task abort/disconnect) discards. `SseState::new` owns `session_discard`; response-build failure/stream drop before first poll also discards.
- 7 stale manual pre-`fail()` discard calls removed; `fail()` covers all of them.

## 4. Rust Checks (fresh `/tmp` extract of `b8 + v3b overlay`, CPU 3, `nice -n 19 ionice -c 3 taskset -c 3`)

| Check | Result |
|---|---|
| `cargo fmt --check` | exit 0 (`FMT_OK`) |
| `cargo clippy --offline --all-targets -- -D warnings` | exit 0, 0 warnings (`Finished dev profile in 26.89s`) |
| `cargo test --offline --lib` | **112 passed; 0 failed; 0 ignored; 0 measured** (`finished in 13.31s`) |

All 7 new regression tests present and passing: `adaptive_default_ema_…`, `adaptive_strix_halo_ema_…`, `adaptive_dspine2_multitoken_decode_…`, `adaptive_tool_reserve_250ms_…`, `adaptive_solo_prefill_over_250ms_…`, `adaptive_final_chunk_spike_preserves_length_finish_reason`, `http::tests::sse_and_non_stream_drop_before_finalization_discard_session`.

Extra probe suite (scratch copy only; see §3.1/3.2): `4 passed; 0 failed` (slack identity/monotone, grant identity/extremes, extreme EMA/chunk liveness, short-return preemption).

## 5. Findings (all non-blocking)

- **F1 [LOW, pre-existing, strictly improved] Non-stream mid-flight disconnect race.** `SessionDiscardGuard::drop` pushes `QueueControl::DiscardSession` but does not set `cancel` (`http.rs:1546-1552`). If the client disconnects while the job is still active, the worker pops the control at the top of the next iteration (`ffi.rs:4577-4581`) when the key is not yet in `self.parked` → `discard_parked_key` no-op; `drain_terminals`→`park_seq` then inserts the unvetted session (`ffi.rs:3180-3217`), and `on_complete` publishes the prefix checkpoint. Streaming is unaffected (`SseState::drop` sets `cancel` first → job terminates `Cancelled` → not parked). v3 had zero disconnect cleanup; v3b closes the post-completion window (armor/parse/validate, tested by B1/A2). Optional follow-up: store `Arc<AtomicBool> cancel` in guard and `cancel.store(true)` in Drop when armed, or keep a pending-discard set checked in `park_seq`. Not a benchmark blocker.
- **F2 [INFO] Conservative `steps_for` rounding.** `ceil((missing+i)*100/tok_x100)` overcharges ≤1 extra `minimum` step vs exact `floor` when `tok > 1`; at `tok=100` exact. Safe direction (slightly stricter decode protection).
- **F3 [INFO] Integer EMA fixed point.** `ema_update_integer` truncates: constant sample 400 settles at 391 (`= sample-9`, i.e. ≤0.09 tok/step / ~2.25% at 4 tok/step underestimate). Existing helper, safe direction (feeds smaller `tok_x100` → smaller pace / stricter deadline).
- **F4 [INFO] Yield path is wall-clock bounded.** Zero-cost step backends could yield pure-decode steps for up to `MIXED_GAP` (250 ms) before forced min chunk; bounded, and pure decode is useful progress. No starvation of cold (≤250 ms + step) or decoders (min chunk is still a lockstep mixed step; short returns retake priority next step).

## 6. Cleanup

All scratch (`/tmp/halomesh/review-candc3b-sec`) deleted; no ssh/scp/hipcc/GPU/hw-runs commands used; report is the only file created (`?? work/` only in worktree).
