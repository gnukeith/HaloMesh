# D88 independent review: cumulative DecodeWindow patch (b06)

**Verdict: PASS. No blocking correctness finding.** The cumulative patch
`cycle/b06/b06_decode_window.patch` (sha256
`9956533864d4b600d9dfd987fdce973886d44a097cfbd2b50b0daf3e943dcc67`) satisfies
the stated accounting contract on the actual patched control-plane excerpts,
fixes the D67 abandoned-preparation + standalone-cancel defect, and keeps
retries/duplicate preparation idempotent. Preliminary review only, independent
of B05 adaptive policy; no hardware use, no Cargo, no commits.

## What the patch does

| Area | Change | Purpose |
|---|---|---|
| `src/ffi.rs:3919` (`run_decode_batch`) | `begin_step(step_id)` after `peek_step_id()` succeeds | Pure decode steps now prepare their real step id so `record_if_active(step_id, ...)` at `:3979` can count |
| `src/ffi.rs:4176` (`run_mixed_batch`) | `begin_step(self.next_step_id)` moved before the `cold` branch, for every `decode_indices` member | Adaptive and non-adaptive/YOCO-filtered mixed steps both prepare decoders |
| `src/ffi.rs:4406` (`run_mixed_batch`) | Record guard changed from `cold.is_some() && terminal.is_none()` to `terminal.is_none()` | All successful nonterminal mixed/cold decode steps count |
| `src/scheduler.rs:660,665-669,688` (`DecodeWindow`) | Add `last_ok`; `begin_step` clears unless `last_ok + 1 == step`; `record` sets `last_ok = self.step` | Preparation alone cannot hide a missed completed step; retries/duplicate prep of an unrecorded id retain history |

No weight, precision, sampling, or output-path change.

## Method

`extract.py` copies the read-only stock sources to a private scratch copy,
applies the requested patch, and extracts the real patched items (not
transcriptions) into one `rustc --test` crate in `work/d88/`:
`DecodeWindow`, `MixedBudget`, `run_decode_batch`, `run_mixed_batch`,
`apply_track`, `commit_slot_emitted`, `adaptive_chunk`, `choose_prefill`,
`select_adaptive_primary`, `BatchSinkCtx`, `batch_token_callback`, `EmaState`,
`LatencyBudget`, plus the five original scheduler window tests. A mock engine
delivers real `HmTokenEvent`s through the real callback; staging failure,
backpressure sinks, zero-output, FINAL/length/overflow, protocol rejection,
standalone cancel and solo-prefill steps are driven through the real control
flow. Kernel callback handling was checked in read-only
`reference-wave8/kernels`: `forward.cpp:2669` invokes the callback only while
`status == HM_ENGINE_OK`, `forward.cpp:2684` turns a nonzero callback return
into `HM_ENGINE_E_PROTOCOL`, and `engine.cpp:1934` rejects non-rank-0 steps.
The mock mirrors that contract.

Commands (run from `work/d88/`, `taskset -c 5`, rustc 1.100.0, no Cargo):

```
taskset -c 5 python3 -B extract.py b06
taskset -c 5 python3 -B extract.py d67 stock
```

Resource evidence: full b06 build 0.40 s wall, maximum RSS 184,984 kB
(180.6 MiB, measured with `/usr/bin/time -v` on the exact `rustc --test`
command); test binary runtime 0.01 s; persistent artifacts 84 KiB. All
generated binaries/temp trees were removed after capture; logs retained under
`logs/`.

## Results

| Variant | Result | Failed tests |
|---|---|---|
| `stock` | 8 passed, 9 failed (expected) | all pure/mixed counting, gap-clear, abandoned-staging, slot-cap and terminal tests; scheduler window tests pass |
| `d67` | 15 passed, 2 failed (expected) | `d88_abandoned_staging_then_cancel_consumes_prepared_id_then_retry`, `d88_non_adaptive_mixed_abandoned_staging_then_cancel_clears` |
| `b06` | **17 passed, 0 failed** | none |

`b06` passed the five original scheduler window tests unchanged plus 12 new
independent tests:

- Pure, non-adaptive mixed, adaptive cold mixed, and YOCO-filtered mixed all
  record every successful nonterminal decoder exactly once with its accepted
  token count; the chosen prefill never gets a decode window (`d88_pure_and_mixed_count_all_nonterminal_decoders`, `d88_adaptive_mixed_and_yoco_filtered_mixed_both_record`).
- Yield path prepares the same id twice (mixed then pure) and records once;
  the expired ring entry is evicted (`d88_yield_prepares_one_id_twice_and_records_once`).
- Failed nonfatal staging + unrelated standalone cancel consuming the prepared
  id clears stale history on the next prepare: with a full 400-token history,
  b06 grants ~90 rows after the miss, while d67 retains 400 timestamps and
  grants 512 in both adaptive and non-adaptive mixed (`d88_abandoned_staging_then_cancel_consumes_prepared_id_then_retry`,
  `d88_non_adaptive_mixed_abandoned_staging_then_cancel_clears`).
- Retry of the same prepared id retains history (512-row grant); a successful
  pure step that the decoder participates in between abandoned preparation and
  next mixed also retains continuity; cancel or solo prefill without
  participation clears (`d88_failed_staging_then_intervening_pure_step_keeps_continuity`,
  `d88_missed_step_without_abandoned_prep_clears_history`).
- Slot-cap exclusion: with 1 prefill + 256 decoders, the 256th decoder misses
  each mixed step (mixed caps decoders at 255, pure at 256) and its stale
  history clears on rejoin while the other 255 retain (`d88_slot_cap_exclusion_clears_only_the_missed_decoder`).
- Terminal outcomes never record and never advance the continuity state: sink
  backpressure mid-step, max_tokens Length, FINAL Stop, decode zero-output
  (`"decode step emitted no token"`), position overflow; live peers still
  record in the same pure/mixed step (`d88_terminal_paths_never_record_and_peer_still_records`).
  A chosen prefill with zero output remains nonterminal but has no window.
- Callback protocol error (bad step id / bad index) makes the engine return
  protocol error, aborts the step, consumes no step id and records nothing
  (`d88_callback_protocol_error_aborts_step_without_recording`).
- Parked/resume: `ParkedSeq` stores no window and admission/resume constructs
  `DecodeWindow::default()`; a fresh window prepared at a large step id clears
  any stale timestamps; `u64::MAX` preparation retains on the reachable
  `MAX-1 -> MAX` transition, duplicate prep is idempotent, and worker peek
  failure at `u64::MAX` terminates without engine calls or records
  (`d88_parked_resume_starts_fresh_and_max_step_id_is_safe`).
- Footprint: `size_of::<Instant>() = 16`, pre-reserved capacity 400 (6,400 B
  payload/decoder), no reallocation after first prepare
  (`d88_window_footprint_no_realloc_after_reserve`).

Source checks (`logs/source_checks.txt`, 17/17 PASS) confirm on the patched
text: pure prepare after peek and before `batch.reset`; pure record gated by
`record_if_active(step_id, ...)`; mixed prepare before the cold branch for all
decode indices; mixed record guard `terminal.is_none()` with no `cold.is_some()`;
exactly two production `begin_step` sites and one each of `.window.record` /
`record_if_active`; `run_prefill_batch` has no window operations; fresh window
on admission; no window in `ParkedSeq`; scheduler uses `last_ok.checked_add(1)`
and sets `last_ok = self.step` in `record`.

## Findings

**Blocking: none.**

Non-blocking notes / limitations for the integrator:

1. **Mixed commit still uses ungated `record()` rather than
   `record_if_active(step_id, ...)`** (`ffi.rs:4406`). Currently sound: the
   mixed prepare uses `self.next_step_id`, `peek_step_id()` returns the same
   value, and nothing mutates it before commit; all decode slots were prepared
   in the same call. Using the step-gated helper would make that invariant
   self-checking and symmetric with pure decode. Not required for correctness
   of this patch.
2. **Idempotency comment caveat:** `begin_step` retains for an unrecorded
   duplicate id (yield, retry) but clears if the same id is prepared again
   after it was recorded (`last_ok + 1 != step`). Production cannot record at
   `u64::MAX` (`peek_step_id` refuses it) and step ids only increase after
   success, so this is unreachable; the comment "Preparing one id twice stays
   idempotent" is accurate for production preparations. No fix needed.
3. **Full clear on any missed completed step is intentionally conservative.**
   Standalone cancels, solo prefills, or mixed-slot-cap exclusion clear all 400
   timestamps; the stream then gets pace-limited grants (about 50 rows at the
   tuned 10 ms decode EMA; ~90 in the test after mock timing decayed the EMA)
   until 400 tokens refill the ring. This matches the requested contract but is
   a throughput characteristic to check on real mixed traces. With 256 active
   decoders, the sorted-last decoder misses every mixed step (255 decode slots
   + prefill); default `DEFAULT_MAX_BATCH_SEQS = 64` avoids this.
4. **Per-step accounting cost:** pure steps now call `begin_step` +
   `record_if_active` per decoder. `record` extends up to `min(step_tokens, 400)`
   `Instant`s into the pre-reserved deque with no allocation after the first
   prepare (6.4 KiB/decoder; 410 KiB at 64 decoders, 1.6 MiB at 256). At very
   high speculative acceptance counts this is a bounded per-slot copy; not
   measured on hardware (no hardware allowed in this role).
5. **Harness scope:** `seed_drafts_for`, pack/complete/fail of staged cancels,
   `abort_work` (clears active) and legacy `budget_chunk` are stubs; the
   extracted control flow, callback, sink routing, window logic, budget/grant
   and primary/prefill selection are real patched source. Full-crate Cargo
   compilation was not in this role (no Cargo); `run_prefill_batch` was
   source-verified for absence of window ops rather than executed. No full
   model, device, network, or live inference was used.

## Artifacts and checksums (sha256)

Inputs:
- `b06_decode_window.patch` `9956533864d4b600d9dfd987fdce973886d44a097cfbd2b50b0daf3e943dcc67`
- `d67_decode_window.patch` `b99c9d01f757203293c43d231199aafe08197d9db553bc6e51d719183a5bbd36`
- `reference-wave8/control-plane/src/ffi.rs` `f1dc4ff072cbd9303dfd8a8c9d7fe11e43bd46aa3d268cb1cec582355290985b`
- `reference-wave8/control-plane/src/scheduler.rs` `7f115609e94dd11e87c0b2a1aec3838d22efe4dac5cfae27856ee18e78baf0e9`
- `reference-wave8/kernels/runtime/src/forward.cpp` `7b773c1d7311b7cd4238cd2fb42ae16328249ba3139fe8f2e25509968cef5259`
- `reference-wave8/kernels/runtime/src/engine.cpp` `e96bba04f9334af3c3ad41e48b5d467d501fed7a4566d87b28a617d7ede73e2c`

Own artifacts (relative to `work/d88/`):
- `extract.py` `c8e912a63f0446f414f1b8d80c5fb4f5d6ce18bacfcf0fda354050f646a7e1b4`
- `head.rs` `2472b0b54ecdf59b0c6aeac27c15cf491bd2f605263831ed9bfdf5fd539c25a9`
- `engine_worker.rs` `5378cfaab93afbc6efe5de6cc45274a4c62805803abaeae173936556c5c82b54`
- `tests.rs` `b11465baacfd96b2237c1ff5a5e326fc38bf9729fd174f3881f3e0f820902f6b`
- `PLAN.md` `d490d6be799edcdedb9f6d6f20feb48535c5545bc4ce774d1a4923651bf96c01`
- `logs/b06.log` `5b7603f90f463512f92d2fa807e25a650b4e7cc8817bb324937f40fbe67d48b8`
- `logs/d67.log` `de65443e1b17fe26593b8f412947610a5d2476360e3a947740ade971f3f631a1`
- `logs/stock.log` `41debe3a84857a8b1f2efa576be3c44ecfac2094a0c7da5554de02f54eb56f08`
- `logs/source_checks.txt` `48f5ded913dfe2269a2f05794f50a6071d1de4bb22e32f9164dbc78d727b7e63`

## Dissent

None on this lane. Independent of B05 adaptive policy and of other cycle
departments; mandatory independent reviewer review still upstream.
