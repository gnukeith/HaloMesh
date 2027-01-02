# d172 plan — retain decode-window debt across non-delivery steps

## Decision

Does H (`review/reference-v8/control-plane`) really reset a decoder's
`DecodeWindow` on the cancellation/expiry standalone engine step reported as S2
by `compare-v1/d155`, and can a minimal isolated Rust delta retain that debt
without breaking the 400-committed-tokens-per-complete-10s and 40 tok/s
guarantees, terminal status, original timeouts, or tenant/session isolation?

Inputs only: H `src/scheduler.rs`, `src/ffi.rs`, `src/session.rs`; Q=`compare-v1`
`d155/{REPORT.md,model.py,search.py,result.json}`, `cold-v2/cohort.rs`,
`window-c/{check.c,minimal_repair.patch,gcc.log,run.sh}`, `mb6/{mb6.h,audit.c,REPORT.md,PLAN.md}`,
`events.md`, and the parent briefs. No tracked source edits, no commits, no cargo,
[Local workflow details omitted.]

## Source trace (actual worker path)

1. `EngineWorker::run` (H `ffi.rs`) at loop top pops `QueueControl::PurgeUser`,
   calls `purge_parked_user_scopes` -> `purge_parked_user`, which pushes the parked
   sequence's `(seq_id,last_pos)` onto `orphan_cancels` (H `ffi.rs:2870-2886`).
   The handler immediately takes `orphan_cancels` and calls `send_cancel_only`
   (H `ffi.rs:4560-4586`). `send_cancel_only` runs a standalone `HM_STEP_KIND_CANCEL`
   engine step via `call_engine_step(StepTiming::None)` (H `ffi.rs:3784-3808`).
   `call_engine_step` increments `next_step_id` on success (H `ffi.rs:2723`).
   The same standalone step is reached from: `expire_parked()` + loop-top orphan
   flush (H `ffi.rs:2853-2868`, `4656-4662`), `discard_parked_key` (H `ffi.rs:2888-2896`),
   `park_seq` replacement/capacity eviction (H `ffi.rs:3174-3195`), mismatched
   parked resume (H `ffi.rs:3515-3521`), and `abort_work` (H `ffi.rs:3759-3777`).
   Purge of an active foreign user also runs `execute_cancels` synchronously
   (H `ffi.rs:4570-4578`), consuming step ids before orphan cancels while other
   users' decoders remain active.
2. `run_mixed_batch` (H `ffi.rs:4038-4275`) only invokes
   `active[i].window.begin_step(self.next_step_id)` when `cold.is_some()`
   (H `ffi.rs:4067-4070`). `DecodeWindow::begin_step` clears `times` whenever
   `self.step.checked_add(1) != Some(step)` (H `scheduler.rs:665-672`).
   So any standalone cancel/control step between two mixed-with-cold steps
   advances the global step id by 2, clears every active decoder's history,
   resets the first-400 deadline origin, and drops the missed slot from debt.
3. `record` is called only for decode slots in mixed-with-cold steps (`ffi.rs:4259-4264`).
   `run_decode_batch` and mixed-without-cold steps deliver committed tokens but
   never touch `DecodeWindow`. Pure prefill's last-chunk emitted token (first
   committed token of a decode turn) is also not recorded. This matters once
   history is retained across steps.
4. `slack` (`scheduler.rs:687-726`) paces a not-yet-full ring at 25 ms minus
   `(now - last)` (`scheduler.rs:698-702`). Retaining old timestamps after a
   non-delivery gap therefore collapses `limit` to zero (below `fixed + 16*row`)
   and would reject the cold prefill at the first mixed step instead of letting
   it catch up. The existing `deadline` terms (minimum step cost per missing
   token, plus two reserved tool-return slices) already encode catch-up room; the
   unconditional pace subtraction does not.
5. Genuine pauses: parking removes `ActiveSeq` (its `DecodeWindow` drops) and
   stores only `ParkedSeq` without a window (H `ffi.rs:3134-3210`, `2286-2310`);
   resume builds a fresh `ActiveSeq` with `DecodeWindow::default()` and
   `progress_at` from the new turn's lease captured before the parked lease swap
   (H `ffi.rs:3501-3510`, `3731`). Cancelled/terminal sequences are removed from
   `active`. A new turn must not inherit pre-pause debt; active decoders must not
   lose debt when an unrelated parked session is cancelled/expired.

## Hypothesis vs rival

Hypothesis: S2's reset is real and the minimal correct fix is to keep token
history across all non-delivery steps, record every committed decode-turn token
(including pure-decode/mixed-non-cold steps and the prefill-emitted first token),
allow catch-up against the existing first-400 deadline instead of collapsing the
25 ms pace to zero, and keep fresh history only for genuinely new/paused turns.
Rival: the reset is harmless because H's slack refuses the cold before the 10 s
window closes, or because any retained-history scheme necessarily rejects the
cold at the cancel step (which would be a new regression). Both rivals are tested
with negative controls and the exact emitted-token audit (half-open + right-limit).

## Deliverables (all under work/d172)

- `window_debt.rs`: std-only, no-cargo `rustc --test` harness containing extracted
  original H `DecodeWindow`/`MixedBudget::grant` plus the proposed new logic, a
  faithful deterministic worker-loop model (step ids, admission, mixed/decode/
  prefill, pending/orphan cancels, purge, park/resume, purge/TTL expiry, sink
  rejection, ring overflow, shutdown), and the independent rolling-window audit
  (half-open `[s,s+10s)` plus right-limit `(t,t+10s]` for complete windows).
  Each scenario runs against original and new; tests assert negative controls
  fail on original and pass on new.
- `minimal_window_debt.patch`: unified diff against H `scheduler.rs` + `ffi.rs`
  (plus existing H unit-test adjustments required by the behavior change).
- `run.sh`: reproducible command using `flock -x .../limits/2 taskset -c 2`,
  `ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=$PWD`.
- `REPORT.md`, `manifest.sha256`, captured test output.

## Required test coverage

Duplicates (same-instant multiple tokens, duplicate oldest/right-limit boundary),
right limit (half-open and `(t,t+10s]` complete windows), arrivals (new decoder /
new cold mid-mixed; step-id continuity), cancellation (orphan cancel-only step,
active purge cancel step, pending cancel packed in-step, parked purge/expiry/TTL),
tool resume (fresh history/progress origin, no pre-pause debt), overflow (record
count > FLOOR, saturating durations, step-id max, ring/slot cap), failed consumer
(sink emit false / closed ring terminal for that sequence only), shutdown (queue
closed -> Unavailable, all terminals and no orphan/pending leak).
Also verify 400 in every complete rolling 10 s, 40 tok/s, terminal status,
MIXED_GAP/WINDOW/TTL/purge timeouts unchanged, and isolation between users/scopes.

## Evidence level and limits

L1 exact integer arithmetic; L2 deterministic model plus extracted-code tests.
Not L3: no cargo, real engine, hardware, or throughput claim. Gaps found
(admission before reservation/post-admission rejection, stale policy, client
receipt lag, slot overflow above max_batch_seqs) are named in REPORT.md, not
hidden or silently changed.
