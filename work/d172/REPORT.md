# d172 report — decode-window debt across non-delivery steps

## Decision

**Confirmed and resolved.** In H (`review/reference-v8/control-plane`), every
standalone cancellation/expiry engine step advances `next_step_id` without
entering `run_mixed_batch`; the following mixed step calls
`DecodeWindow::begin_step(self.next_step_id)`, sees a non-consecutive step id,
and clears every active decoder's window (history, first-400 deadline origin,
and the missed-slot debt). S2's 399-token complete window is reproducible on
H's actual worker path (20 purge/twenty-one expiry violations, min 399), not a
model artifact.

The minimal delta (`minimal_window_debt.patch`, 254 lines including tests)
removes step-id clearing, records every committed decode-turn token (prefill
last-chunk token, mixed-with-cold, mixed-without-cold, pure decode), allows
lag-aware catch-up against the existing first-400 deadline while the ring is
filling, and tightens `record()`'s duplicate/right-limit check. Genuine pauses
remain distinct by construction: parking removes `ActiveSeq`/`DecodeWindow`
and resume creates a fresh window anchored at the new lease; non-delivery
steps while the sequence remains active retain debt and catch up.

Evidence level: **L1 exact integer arithmetic + L2 deterministic model /
extracted std-only Rust tests**. Not L3; no cargo/engine/hardware was run and
no throughput claim is made.

## Inputs and qualified references

Read-only inputs: H `src/scheduler.rs` (sha256 `6cd7099d...ce41`), H
`src/ffi.rs` (`f4f33493...a334`), H `src/session.rs`; Q=`compare-v1`:
`d155/{REPORT.md,model.py,search.py,result.json}` (S2 challenger),
`cold-v2/cohort.rs` (warm-age anchors and test shape),
`window-c/{check.c,minimal_repair.patch,gcc.log}` (repaired rolling-window
audit), `mb6/{mb6.h,audit.c,REPORT.md,PLAN.md}` (DFCS policy, history-clear
and non-zero-margin warnings), `compare-v1/events.md`, parent briefs.
No other work folders, logs, checkouts, network, agents or services were read
or used. Hashes are in `inputs.sha256`.

Strongest qualified references:
- H's own scheduler tests (`adaptive_deadlines_include_ties_and_future_replacements`,
  `adaptive_detects_late_replacement_even_after_a_burst`,
  `adaptive_grant_obeys_slowest_stream_and_cold_deadline`) and ffi test
  `adaptive_full_cold_trace_protects_every_expiry`. All are transcribed and
  must pass both arms; they do.
- `cold-v2` `warm_age_ns` grid `[51,51,50,16,None,None]`: matched both arms.
- `d155` S2 results: original purge path reproduces **20** violations / min
  **399** / A reject 10.49 s / D completion 16.315 s (d155 result: 20
  violations, 399, reject 10.48 s, completion 16.315 s; 10 ms difference is
  exact per-step EMA/dispatch rounding). TTL expiry reproduces **21**
  violations / min 399 matching d155.
- `window-c` repaired audit: half-open `[s,s+10s)` complete windows with
  right-limit `(t,t+10s]` candidates (1 ns after distinct token times for
  integer timestamps) and boundary/early-stop/silence checks.
- `mb6` / d155 policy warnings: history clear must be zero, zero-slack pacing
  is unsafe, post-admission rejection and reservation-anchored progress are
  stale policy.

## Source trace that resolves S2

1. **Purge path (synchronous cancel step).** `EngineWorker::run` pops
   `QueueControl::PurgeUser` (H `ffi.rs`), calls `purge_parked_user_scopes` ->
   `purge_parked_user` (`ffi.rs:2870-2886`), which pushes
   `(seq_id,last_pos)` to `orphan_cancels` and drops the parked entry. The same
   handler takes `orphan_cancels` and calls `send_cancel_only`
   (`ffi.rs:4560-4586`). `send_cancel_only` builds cancel slots and calls
   `call_engine_step(..., StepTiming::None, ...)` (`ffi.rs:3784-3808`);
   successful `call_engine_step` does `next_step_id = next_step_id.saturating_add(1)`
   (`ffi.rs:2723`). No token is emitted.
2. **Expiry path (next-loop-top cancel step).** `expire_parked`
   (`ffi.rs:2853-2868`) is called after the loop-top orphan flush
   (`ffi.rs:4656-4662`), so an expired parked entry's orphan cancel is sent at
   the *next* loop-top, after one additional mixed step. That extra step is
   why the TTL variant has 21 complete-window violations vs 20 for purge.
3. **Reset on the next mixed step.** Only `run_mixed_batch`'s cold branch
   calls `active[i].window.begin_step(self.next_step_id)` (`ffi.rs:4067-4070`).
   `DecodeWindow::begin_step` clears `times` whenever
   `self.step.checked_add(1) != Some(step)` (`scheduler.rs:665-672`). Between
   mixed steps 42 and 44 (cancel step 43), `42+1 != 44`, so all decoder
   timestamps are erased. `record` was also only called for decoders when
   `cold.is_some()` (`ffi.rs:4259-4264`); `run_decode_batch`,
   mixed-without-cold, and prefill's last-chunk token (the first committed
   decode token) never updated the window. This second gap matters once
   history is retained.
4. **Why naive retention fails.** H's `slack` paces a filling ring at
   `WINDOW/FLOOR - (now - last)` (`scheduler.rs:698-702`). With retained
   41-token history after a 25 ms cancel step, that limit is `25 ms - 25 ms = 0`,
   below `fixed + 16*row`; the cold would be rejected immediately at the first
   post-cancel mixed step. The delta therefore keeps the 25 ms pace only when
   on schedule and clamps to `minimum` (capped by the base pace) when behind;
   the existing `deadline` terms then govern real feasibility and shrink the
   catch-up steps.

## Delta

`minimal_window_debt.patch` applies with `patch -p1` from an H control-plane
root (paths `src/scheduler.rs`, `src/ffi.rs`); verified with `patch --dry-run`.

- `scheduler.rs`:
  - Remove `DecodeWindow::step` and `begin_step` (no implicit clear on a global
    step-id gap). Capacity is reserved on first `record`.
  - `record` computes `gap_ok` (`<= MIXED_GAP`, 250 ms unchanged) and
    `floor_ok`: for `len < FLOOR`, `age < WINDOW`; for full history,
    `age < WINDOW` or (`age == WINDOW` and new `count` covers the oldest
    timestamp multiplicity, fixing the duplicate/right-limit boundary hole).
  - `slack`: when `missing > 0 && !interrupt`, ideal next token is
    `first + 25 ms * len`; `allow = ideal_next.saturating_duration_since(now)`;
    `pace = min(allow, base)`; result `max(pace, min(minimum, base))`, then the
    unchanged first-400 and per-expiry deadlines. Missing `0` / `interrupt`
    behavior is unchanged.
  - Update the existing scheduler test to assert retention across a
    non-delivery step and keep all overflow-rejection checks; add a duplicate
    right-limit boundary test.
- `ffi.rs`:
  - Remove `begin_step(next_step_id)` from `run_mixed_batch`.
  - Record the last-chunk prefill token in `run_prefill_batch` and
    `run_mixed_batch` (first committed decode token of the turn).
  - Record every non-terminal decode step's committed token count in
    `run_decode_batch` and both mixed branches; keep the `on_time` rejection
    gate only for mixed-with-cold decoders. Pure prefill/decode recording is
    gated on `mixed_batch_enabled && stage_prefill_tokens.is_some()` so
    non-mixed deployments allocate nothing extra.
- Genuine pauses unchanged: `ParkedSeq` carries no window; `ActiveSeq` resume
  constructs a default `DecodeWindow` and `progress_at` from the new turn's
  lease captured before the parked-lease swap (`ffi.rs:3501-3510, 3731`).

## Hypothesis vs rival

- **Hypothesis:** S2's reset is real and fixable by retaining history through
  non-delivery steps plus recording all committed decode-turn tokens and
  allowing catch-up, while new/resumed turns keep fresh windows.
- **Rival A ("reset is harmless / H rejects before 10 s"):** refuted for
  S2: H accepts mixed steps and rejects A at 10.49 s, after `[20 ms, 10020 ms)`
  closes with 399. Original min 399 across 20 purge / 21 expiry windows.
- **Rival B ("naive retention rejects cold at the cancel step"):** confirmed
  regression risk. `naive_retention_without_catchup_would_reject_cold` shows
  old pace = 0 < minimum; new slack grants a 16-row catch-up and S2 A remains
  served (rejected later at 9.4878 s, D/E terminal statuses preserved) with
  zero 400-window violations.

## Delta test matrix (all runnable; `window_debt.rs`, 21 tests)

Run: `bash work/d172/run.sh` (locks
`/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/2`, `taskset -c 2`,
`ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR` under output
folder; no cargo, no heap allocation in harness, no network). Output:
`test-output.txt` (**21 passed, 0 failed, 0.80 s**).

Coverage mapping:

| Requirement | Tests | Result (original → new) |
|---|---|---|
| S2 purge parked (cancellation) | `s2_purge_parked_user_retains_decoder_debt` | orig 20 violations, min 399, A reject 10.490 s, D 16.315 s → new 0 violations, min 434, A reject 9.487759 s, D 15.692759 s; E parked OkLength 10 ms, D OkLength 1000 tokens, same steps 1003 / cancel steps 2 |
| S2 TTL expiry | `s2_ttl_expiry_retains_decoder_debt` | orig 21 violations, min 399, A reject 10.515 s → new 0 violations, min 434, A reject 9.487856 s; same terminals |
| Active foreign purge cancel step | `active_foreign_purge_cancel_step_retains_debt` | both floors pass (orig min 402 / new min 433, 0 violations); S Cancelled 1.045585 s both; A rejected 10.629 s → 9.517584 s; cancel steps 2 |
| Duplicates + right limit (direct + audit) | `record_duplicate_right_limit_and_audit`, `record_overflow_caps_history_at_floor`, `duplicate_multitoken_steps_keep_floor` | duplicate fixture: orig `record` true (399 right-limit) → new false; 2-token boundary passes min 400; 1001-token multi-token stream has ≥300 duplicate pairs, new 0 violations, min ≥400, gap ≤250 ms |
| Right-limit audit anchors (`window-c`) | `record_duplicate_right_limit_and_audit` | boundary 400, early_stop 399, delivered_at_right 400; exact candidate sweep over integer-ns timestamps |
| Arrivals | `arrivals_mid_mixed_get_fresh_window_and_keep_decoder_debt`, `arrival_queue_wait_keeps_admission_anchor_visible` | C admitted at 300 ms with fresh window (len 0), first token ≥300 ms, D/C 1000 tokens each, new 0 violations; queued C progress_at stays at submission 10 ms while admission waits behind D (pre-existing anchor gap) |
| Tool resume / genuine pause | `tool_resume_gets_fresh_window_and_new_lease_origin` | E parked OkLength at 10 ms, resumed R reuses seq_id, prefix 16, progress_at = 600 ms (new lease, not stale turn-1), window len 0 at admission, first token ≥600 ms, 20 tokens OkLength 1.133555 s; D 1000 tokens min 400, 0 violations |
| Pending cancel packed in-step | `pending_cancel_packed_in_step_does_not_reset_window` | C 30 tokens OkLength, D 1000, A Rejected; only one standalone cancel step (D close); new 0 violations |
| Active cancel flag | `active_cancel_flag_preserves_status_and_isolation` | D Cancelled, no token after cancel step; user-2 cold A completes OkLength with 1 token (isolation) |
| Failed consumer + ring overflow | `failed_consumer_and_ring_overflow_are_sequence_local` | sink fail after 30 tokens → D Rejected `token sink rejected output`, last token < completion; concurrent A OkLength 1 token; ring cap 1024 → D Rejected after 1024 tokens, cancel step present |
| Shutdown | `shutdown_fails_active_parked_and_queued_without_cancel_steps` | E parked OkLength; D/A Unavailable at same instant ≥500 ms; parked/orphan/pending 0; cancel_steps 0; parked-only shutdown 1 step, no cancel |
| Overflow (window/step id/budget) | `record_overflow_caps_history_at_floor`, `step_id_overflow_rejects_without_wrapping`, `anchors_from_h_scheduler_tests`, `updated_h_scheduler_test_values` | count capped 400; step id `u64::MAX-1` → one step, next rejected space exhausted; zero/MAX row/decode, cap 0 all None; anchors 20/20-1ns/60/250/0 ms pass both arms |
| Cold-v2 warm-age grid + H full cold trace | `anchors_from_h_scheduler_tests`, `h_full_cold_trace_protects_every_expiry_for_orig_and_new` | warm grid `[51,51,50,16,None,None]` both arms; all 12 full-cold-trace variants (n=2/8, warm false/true, tail 33/512/1024) pass both arms |
| Client lag gap (known limitation) | `client_receipt_lag_gap_is_outside_worker_window` | engine min 434, 0 violations, max gap 41.25 ms; client stall 5–12 s: min 120, 81 violations, max gap 7.02 s, rate_ok still true |
| Zero-margin full-ring control step (residual) | `residual_zero_margin_full_ring_control_step_gap` | original grant Some after resetting; new slack 0 / grant None; right-limit audit min 399 before next step can deliver |
| Naive retention rival | `naive_retention_without_catchup_rejects_cold` | old pace 0 < minimum; new grant Some(16) |

Preserved: `FLOOR=400`, `WINDOW=10 s`, `MIXED_GAP=250 ms`,
`WINDOW/FLOOR=25 ms`, session TTL default 300 s / tested 1 s, purge/engine
step-id exhaustion behavior, terminal kinds (`Ok(Length)` parked/unparked,
`Err(Cancelled)`, `Err(Rejected)` with original reasons, `Err(Unavailable)` on
shutdown), tenant/sequence isolation, and no new stored session state.
A's rejection time moves earlier under retained debt (same terminal kind; S2
10.49→9.49 s) because H's existing deadline/reserve policy is applied to the
retained history.

Overhead: O(1) amortized `VecDeque` append/drain per committed decode token;
one 400-entry `VecDeque<Instant>` (~6.4 KiB at 16 B/Instant) reserved on first
committed token per active decode sequence while mixed is enabled (default
`max_batch_seqs=64`: ~410 KiB worst case); zero allocation when mixed is
disabled or `stage_prefill_tokens` absent. `slack` remains O(FLOOR) per
decoder per mixed grant attempt (unchanged). No additional synchronization,
round trips, tokens, or timeouts. Not a speed claim.

## Negative results and unfixable gaps

1. **Admission / queue-wait anchor (pre-existing).** `submit_async_with_prefix_hints`
   creates the lease and stamps `admitted_at` before queue admission
   (`scheduler.rs:1391`); `ActiveSeq.progress_at` uses that lease timestamp
   (`ffi.rs:3501,3731`). `arrival_queue_wait_keeps_admission_anchor_visible`
   shows a queued request charged from submission while waiting; cold A is
   admitted then terminally rejected after work (S2: A rejects at 9.49 s new /
   10.49 s original after admission). Fix requires pre-admission admission
   control/EDF (mb6), not a window patch.
2. **Zero-margin full-ring control step (stale policy).** Once the ring is full
   at exactly 25 ms spacing and `tool_reserved=false` (reserve dropped after
   another prefill is served), any non-delivery step delay closes a complete
   right-limit window with 399 before the next mixed step can emit. New debt
   retention exposes it and refuses the cold; it cannot undo the completed
   window. Original hides it by clearing and granting another 25 ms step. A
   real guarantee needs non-zero pace margin or reserving control-step cost
   (mb6 handoff #6), outside this minimal delta.
3. **Client/stream lag (outside worker).** `DecodeWindow` timestamps the
   worker post-step (`ffi.rs:4260`), not client receipt through the
   `TokenRing`/SSE path. `client_receipt_lag_gap_is_outside_worker_window`
   demonstrates engine 0 violations vs client 81 violations under a 7 s
   consumer stall. Worker delta cannot enforce client 400/10 s.
4. **Slot/admission overflow above 255 decoders.** Mixed reserves slot 0 for
   prefill and stops collecting decoders when `len()+1 == HM_STEP_MAX_SLOTS`
   (`ffi.rs:4049-4056`), while `DEFAULT_MAX_BATCH_SEQS=64` but
   `HM_MAX_BATCH_SEQS=256`. With 256 active decoders one decoder can be omitted
   from mixed histories/recording and starve behind a long cold prefill unless
   admitted below the slot limit. Not reachable at the default 64; unchanged.
5. **Non-mixed/alternating path.** If `mixed_batch_enabled=false` or
   `stage_prefill_tokens=None`, `run_mixed_batch` never runs and
   `DecodeWindow` is unused; alternating pure-prefill/decode steps have no
   400-window guard in H. Unchanged and explicitly gated.
6. **`tool_reserved` reserve policy.** While true, two 512-row return slices
   are charged (`extra*2`), driving S2's early cold rejection (~9.49 s) even
   though a 40 tok/s path exists. Timeout/policy unchanged per requirements.

## Reproduce

```
bash work/d172/run.sh
```
Expected last line: `test result: ok. 21 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out`.
Patch application check on H copies:
```
cd <H control-plane copy> && patch -p1 --dry-run < .../work/d172/minimal_window_debt.patch
```
Coordinator's cargo pass (not run here): apply `minimal_window_debt.patch` to
H, run `cargo test` in the owned build environment; our updated/new scheduler
tests and unchanged ffi tests are the expected gate. Harness built with
`rustc --edition 2024 --test -O window_debt.rs` (rustc 1.100.0), single core 2,
allocation-free, ~0.8 s, RSS well under 650 MiB, scratch <64 MiB.

## Next named consumer

Coordinator B / build owner: apply `minimal_window_debt.patch` to H in the
owned build copy, run the control-plane tests there, then decide separately
whether to add a non-zero pace margin for zero-margin control-step gaps and
pre-admission admission control. No merge/approval/deployment claimed.

## Checksums

See `manifest.sha256` (artifacts) and `inputs.sha256` (pinned inputs; paths
relative to `/tmp/hm-delivery-study.CoKUaGGX/review`).
