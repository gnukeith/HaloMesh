# D258 PLAN — held-prefix expiry through the real Rust worker

[Local workflow details omitted.]

## Inputs checked at outset
- `Q/d251b-ready/manifest.sha256` OK (coord.log, d251_prefix_lease_lifecycle.rs, mb8-cohort-finish.patch).
- `Q/d251/manifest.sha256` OK and `Q/d251/supplement.sha256` OK (d251_prefix_lease_lifecycle.rs).
- `Q/d232c/manifest.sha256` OK; `Q/b-worker/manifest.sha256` OK; `Q/b-worker/H.sha256` OK on H = cycle/../reference-v8/control-plane; `Q/b-worker/Q.sha256` OK.
- H `src/ffi.rs`, `src/scheduler.rs`, `src/session.rs` readable (hashes match b-worker/H.sha256). `Q/supplement.sha256` does not exist at Q root; the referenced supplement hash file exists as `Q/d251/supplement.sha256` (verified). No missing referenced input.
- Lock `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/0` and core 0 usable.

## Observed failure and root-cause hypothesis
Coordinator run of D251 (`Q/d251b-ready/coord.log`) failed both tests at line 457: `parked expiry orphan cancel not observed` after 5 s. Prior L2 `Q/d251/lifecycle_witness.py` passed because its `run_once` called `expire_parked()` then `flush_orphan()`, the opposite of the real worker loop order.

Hypothesis (H `src/ffi.rs:4656-4663,4692-4705`): `EngineWorker::run` flushes `orphan_cancels` at loop top, then calls `expire_parked()`. `expire_parked()` removes TTL-expired `ParkedSeq`, pushes `(seq_id,last_pos)` to `orphan_cancels`, and drops the parked `Arc<AdmissionLease>`. If that expiry empties `parked` while `active` is empty, the same iteration reaches the idle wait with `timeout = None` (`parked.is_empty()`), and `wait_until_work_or_closed(None)` sleeps until a new queue event. The freshly queued orphan cancel is never sent without external wakeup. Expiry while `active` is non-empty or while another `parked` entry remains is eventually flushed at a later loop top; the all-parked-expired idle case strands the cancel indefinitely.

Real values to verify in code and report: TTL = `with_session_config(16, 250ms)` clamps only at 1 ms -> 250 ms (D251 comment "TTL 1 ms" is stale); default `session_ttl = 300 s`; worker idle poll cap = `min(session_ttl, 1 s)`. Ownership = parked table owns cloned `AdmissionLease` (scheduler slot + `ACTIVE_SEQ_STATE_BYTES` KV reservation) and `seq_id`/`last_pos`; prefix checkpoint lease is separate and released by completion closure. Queue wakeup = `JobQueue` Condvar notified by submit/control/close; worker idle wait blocks on None when `parked` empty. Sequence ID = original `ParkedSeq.seq_id` (resumed by attach, preserved on re-park, emitted on orphan cancel); D251 expects seq 1.

## Artifacts and falsifier
1. `state_machine.py`: deterministic integer/CPU state machine mirroring `EngineWorker::run` loop order and `expire_parked`, `admit_pending`, `execute_cancels`, `send_cancel_only`, `park_seq`, `drain_terminals` with virtual time. Baseline mode must reproduce the stranded idle-expiry cancel; repair mode must deliver exactly one correct cancel before reuse and pass all scenarios.
2. `d258-runtime-repair.patch`: minimal separately applicable patch for H `src/ffi.rs` (not H+MB8-dependent): in the active-empty branch, continue to the loop top while `orphan_cancels` is non-empty so any orphan pushed after the loop-top flush is sent before the indefinite idle wait. No deadline or flush/expiry ordering change; expire-before-flush alternative noted in REPORT.
3. `d258_prefix_expiry_lifecycle.rs` + `d258-test.patch`: additive integration test for coordinator exercising real `Scheduler`/`FfiBackend`/`EngineWorker` mock, distinguishing idle expiry vs active expiry, active cancellation, multiple owners, slot reuse, cancel-step error, and double cancel. No existing test or guard changed; no sleeping-away; tight 2 s condvar deadline vs 150-500 ms TTL.
4. `REPORT.md`, `manifest.sha256`, `observed.txt`, `run.sh`, patch dry-run evidence.

Falsifiers: baseline state machine sends idle expiry cancel without wake; baseline does not reproduce D251 failure; repair state machine still blocks/strands or sends duplicate/wrong `(seq_id,pos)`; patch fails `--dry-run` on H or H+MB8; test depends on ordering of multiple cancel slots or extra deadline; any release count != 1, any cancel before exact release, any slot reuse before cancel, or cancel-error path retries or reports success.

## Cost / next consumer
[Local workflow details omitted.]
