# Independent Review — LN170 SSE A-4 Patch (`eval8` candidate)

**Verdict: `APPROVE_FOR_EVAL8_BUILD`** (no token-leak / lost-wake / stale-finish blocker found; 1 Medium revocation-propagation gap, 2 Low concurrency residuals, test-coverage notes; lead Cargo gate still required).

**Review workspace:** `/workspace/HaloMesh/ln170-review/`
**Line convention:** citations are `patched/control-plane/src/...` line numbers (eval7 + `sse_cancel_a4_eval7.patch`); base eval7 citations marked `base:`. Tests-patched line numbers refer to `tests-patched/`.

---

## 1. Pinned-input verification

| Check | Result |
| :--- | :--- |
| `sse_cancel_a4_eval7.patch` SHA-256 | `8143d8e21e6f16aa1855e089c39833d19e02ef65212b27f07d5022a7ed593bce` — **matches** |
| `sse_cancel_a4_cargo_tests.patch` SHA-256 | `36895b0b843db4148db5fa819aaab1f6f6a5a1d955f2409e55988b1d65e240fe` — **matches** |
| Eval7 patch on copy of `eval7/host-a/src` | `patch -p1 --fuzz=0` clean; changes only `control-plane/src/{ffi.rs,http.rs}` |
| Cargo-tests patch after eval7 | `patch -p1 --fuzz=0` clean; one add-only hunk `@@ -3730,4 +3730,559 @@`, **0 removed lines**, only `http.rs` |
| `rustfmt --edition 2024 --check` | rc=0 for patched `ffi.rs`/`http.rs` and tests-patched `ffi.rs`/`http.rs` |
| Standalone harness rebuilt + run (CPU11, 512 MiB `prlimit`, `-D warnings`) | `SUMMARY: passed=43 failed=0` (reproduced independently) |
| `LD314 fix.diff` apply | clean on eval7 `prefix.rs`; clean combined after LN170 + tests patch |

No tracked repo edits; outputs only under `ln170-review/` (copies: `base/`, `patched/`, `tests-patched/`).

---

## 2. Severity-ranked findings

### F1 — Medium (architectural gap, pre-existing): real `/admin/keys/{id}/revoke` does not reach `SseState.cancel` / `ArmorCancel` once generation is terminal `Ok`
- **Sites:** `control-plane/src/http.rs:1852-1878` (pre/post-armor checks), `1998-2018` (parked cancel check), `2531-2589` (`admin_revoke_key`), `620-687` (`CancelArmorOnDrop` / `run_armor`), `control-plane/src/ffi.rs:3790-3795` (purge preserves `terminal_seq < control_seq` `Ok`).
- **What happens:** `SseState.cancel` has only three writers: `http.rs:1255` (non-stream timeout), `1556` (`Drop`), `1684` (`fail`). `admin_revoke_key` only revokes in `KeyStore` + sends `PurgeUser` to the engine. If the engine already produced terminal `Ok` (`ring.finish(Ok)` latched `finished/done/failed=false`), the purge has no active job left to convert to `Err(Cancelled)` and never flips `SseState.cancel`. A stream parked in `armor_gate().await` (up to `armor_gate_timeout`, default 2 s) — or a backpressured completed ring not yet polled — then finishes finalize with `abort_if_failed()==false` and emits `pending_tool_events`, finish chunk, usage, `[DONE]` **after** the 200 revoke ack.
- **Injected-cancel residual (what LN170 actually covers):** if `SseState.cancel` is set mid-`spawn_blocking` Armor (harness `T19`, Cargo `sse_armor_*`):
  - Armor `preflight`/`FabricGate` burst acquisition/`inspect` keep running (private `ArmorCancel` at `http.rs:641` is not wired to `SseState.cancel`; only future-drop `CancelArmorOnDrop` at `620-633` or `run_armor` deadline at `671-685` cancels it).
  - On Allow return, `abort_if_failed()` (`1872`) fails 500 `model request cancelled`, clears queue/pending; **0 tool events, 0 `[DONE]`, 0 metrics/trace**. On SoftDeny/Err return, the Err arm `1867-1870` emits the Armor failure frame (403/422/503), still **0 tools**; if it ran to the full 2 s deadline the frame is 503 Armor timeout, not 500 cancel. No HTTP/queue side effect beyond the error frame; only CPU Armor/FabricGate work continues.
  - Only residual TOCTOU: another thread stores `cancel` after the load at `1872` during the sync emit loop `1875-1899` (no await); not reachable via current production writers (Drop/fail run on the owning task), only external test/harness writer.

### F2 — Low: timeout/keepalive post-check is still check-then-act (overclaims “never clobbers”)
- **Sites:** `control-plane/src/http.rs:2013-2025` (post-timeout checks then `fail(504)` / keepalive push), `1959-1964` (next loop abort-before-queue).
- **Race:** `finish(Err(KeyRevoked))` / `finish(Ok)` landing after the `is_aborted/done/has_pending` loads at `2014-2017` and before `self.fail("stream idle timeout", 504)` at `2022` turns a concurrent `401/503` (or completed `Ok`) into `504`. Keepalive pushed at `2024` can be returned one chunk ahead of a concurrent error if the error lands between `1959` abort check and `1962` queue flush; if it lands before `1959`, `fail()` clears the keepalive. **No token leak** (fail discards ring + clears queue); linearizable as timeout-winning-at-check, but report wording “never clobbers” is slightly stronger than code.

### F3 — Low: parked consumer has no wake path for external `SseState.cancel`
- **Sites:** `control-plane/src/http.rs:1998-2012` waits only on `ring.wake.notified()` / timeout; cancel writes at `1556`/`1684` do not `notify_one`.
- If a future revoke path sets `cancel` while a stream is parked idle, it is only observed at `keepalive` (default 15 s, `2011`) or `idle_timeout` (120 s) — `timeout` branch only rechecks at `2013-2015`. Current production writes are Drop (no further poll) / fail (same task, not parked), so not reachable today; matters if F1 is fixed by flipping this bit.

### F4 — Info / hardening nuances
- **Overflow precedence:** `abort_if_failed` checks `overflow` (`http.rs:1715`) before `failed` (`1719`); overflow + `finish(Err(KeyRevoked))` yields 500 overflow, not 401. No leak.
- **Poison after successful `finish(Ok)`:** `finish` only sets `failed` on the `Err(_)` lock failure or `result.is_err()` (`ffi.rs:858-873`). Poisoning the pub `result` mutex *after* an `Ok` was stored leaves `failed=false, done=true`; consumer drains success tokens then `take_result()` -> `None` (`877-879`) -> 500 at finalize. Poison-before-`finish(Ok)` (tested) does latch `failed` and suppresses. Poisoned `Err(KeyRevoked)` becomes generic 500 “no result” instead of 401 (still fail-closed).
- **Hot path:** yes, zero new locks/allocs/blocking on healthy stream: `push_raw` 3 Acquire loads (`ffi.rs:695-700`), `wake_step` SeqCst fence + Acquire load + conditional swap (`739-743`), consumer `abort_if_failed` pure loads (`http.rs:1711-1730`); `result` lock count remains 2/stream (`finish` + `take_result`). Cost is one `mfence`/wake + 3 loads; no dirty RMW when unparked.

---

## 3. Channel-by-channel leak audit (all None found for the 6 listed channels)

| Channel | Guard(s) | Verdict |
| :--- | :--- | :--- |
| `role_chunk` (`http.rs:1589-1590`) | `fail()` clears queue `1686`, pushes error last `1688-1689`; pre-queue abort `1959`, pre-return abort `1969`; `finalized` set `1690` | **No leak** (pre-poll-1 error/cancel/overflow yields only error frame) |
| `TokenRing` unread slots/text | `discard()` O(1) `ffi.rs:768-776` on every fail (`http.rs:1685`); abort before/post drain `1759,1766,1781`; done-branch abort `1981-1984`; overflow aborts even `done=false` | **No leak**; post-drain abort restores scratch `entries/slots` un-emitted; `discard` racing a late producer leaves at most a slot on a finalized SseState |
| `self.queue` | cleared in `fail()` `1686`; abort checked before queue at loop top `1959` | **No leak**; only already-returned partial frames survive, as intended |
| `pending_tool_events` | cleared `1687`; parser/validate error -> fail; Armor error -> fail `1869`; cancel pre/post Armor `1852/1872` | **No leak**; only emitted after Allow + post-check |
| `IncrementalDetokenizer::finish()` tail (`1814-1831`) | tail parser error -> fail clears; validation/Armor fail/cancel -> fail clears | **No leak** |
| `OutputParser::finish()` events (`1832-1851`) | parser/validate error -> fail clears queued tail + pending tools; Armor fail/cancel clears | **No leak** |

Ring monotonicity: `push_raw` rejects `done/failed/overflow` `695-700`; `finish` first-wins `855-857`, stores result under lock before `failed` then `done` releases (`859-874`); acquire `done` implies `failed` visible for sync errors; `take_result` consumes once; stale post-`take_result` finish inert.

## 4. Dekker / wake proof and poison/double/drain specifics

- **Dekker pair:** producer `wake_step`: `fence(SeqCst)` -> `waiting.load(Acquire)` -> `swap(false, AcqRel)` -> `notify_one` (`ffi.rs:739-743`); consumer `begin_wait`: `waiting.store(true, Release)` -> `fence(SeqCst)` -> Acquire checks `head`, `done`, `overflow`, `failed`, `cancel` (`ffi.rs:746-753`, `755-765`; `http.rs:1998-2003`). SC fence order guarantees either producer sees `waiting=true` (notifies, permit survives enable-before-wait) or consumer sees the producer’s release stores. Every producer wake path now calls `wake_step` unconditionally: `push_slot`/`with_text` `778-788`, `push_batch` `791-800`, `RingSink::emit` false+true `897-910`, `flush` `913-915`, `finish` `866/874`. Timeout-vs-notify drop race recovers via post-timeout recheck `2013-2019` and loop-top + next `begin_wait` check (`has_pending`).
- **Double finish/ABA:** `finished.swap(true, AcqRel)` first terminal wins; stale Ok/Err/post-take no-op; `done && !failed` only for Ok (or post-finish poison, F4). StreamCallbackGuard gets `Err(Unavailable)` first-wins when invoked without normal completion; panic + drop ordering still closes once.
- **Poison:** `finish` Err lock path sets `failed`, `done`, wakes, returns (`863-868`); `take_result` `.ok()?` fail-closed (`878`). Tested poison-before-finish passes; caveat F4.
- **Direct drain compatibility:** `drain`/`drain_entries` unchanged (`804-851`); `security_and_keys.rs:260-276` 1025 pushes -> overflow, drains all 1024 ordered, post-overflow push rejected by guard `698`; Cargo subcase C mirrors it.

## 5. Cargo tests audit (`sse_cancel_a4_cargo_tests.patch`)

- Add-only after base final test; no existing test/deletion/weakening; existing 3 `#[tokio::test]` + all unit/integration tests untouched.
- 8 new tests (`tests-patched/control-plane/src/http.rs` lines): `sse_error_suppresses...:3885`, `sse_partially_flushed...:3942`, `sse_mid_batch_parser...:3978`, `sse_backpressure_overflow...:4011`, `sse_stale_completions...:4090`, `sse_parked_wake...:4130`, `sse_armor_error_and_cancel...:4185`, `sse_poisoned_result...:4257`.
- **Non-vacuous:** each asserts exact frame count + code/kind + secret absence (and ring emptiness/cancel/elapsed for overflow); `collect_sse_frames` drains to `None`; fixtures run current-thread `#[tokio::test]`, producer sleep-then-emit-without-yield makes parked-wake assertions deterministic; 500 ms wake bound fails if overflow wake regresses to 2 s keepalive.
- **Gaps (non-blocking):**
  1. All 8 pass `use_engine_text=true` (last arg every call); no Cargo test for token-ID `IncrementalDetokenizer` error/overflow/armor path (`ffi.rs`/`http.rs` branch 1777-1791). Harness T02 covers it.
  2. Armor cancel stub sets `cancel` synchronously inside inspect then returns Allow; no Cargo test for delayed `spawn_blocking` (sleep) cancel -> deadline 503 vs 500 mapping, SoftDeny+cancel precedence, or real `/admin/keys/revoke` mid-Armor (F1).
  3. No test for cancel-set-while-parked (F3) or error landing after timeout recheck (F2).
  4. Poison-after-Ok and overflow+KeyRevoked precedence untested (F4).

## 6. `LD314` interaction

- `LD314 fix.diff` touches only `control-plane/src/prefix.rs:1299-1313`: `abort_purge_user`/`keep_purge_pending` now call existing token-checked `clear_finished_purge` instead of unconditional `finished_purge.remove(&owner)`.
- LN170 touches only `ffi.rs`/`http.rs` (+ tests in `http.rs`). Disjoint files/hunks/APIs; combined apply on tests-patched tree is clean; LD314 adds no signature/return changes, no fixture/test change needed. Semantically orthogonal: LD314 fixes stale purge-generation fence clearing on cache/coalescer side; LN170 fixes SSE egress suppression. No conflict.
