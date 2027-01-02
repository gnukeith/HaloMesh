# D251 REPORT — prefix lease across held/cancelled cohort (H vs MB8)

**Status: preliminary test delta + executed L2 witness; no Rust/Cargo compile or run in this lane; no production edit, commit, approval, hardware or speed claim.** Owner work/d251, lock/core 0.

## Inputs (all present, hashes bound in inputs.sha256)
- Q/b-worker manifest all nine entries OK after restored PLAN.md.
- Q/d232, d233, d172, a155, mb8, d237 manifests OK; d237/supplement.sha256 OK (tool_return_binding.rs).
- H = reference-v8/control-plane: b-worker/H.sha256 verified all sources incl. src/{ffi,scheduler,prefix}.rs. Lock limits/0 and core 0 usable. No missing referenced input.

## Actual pinned paths (source read)
- `H/src/scheduler.rs`: `AdmissionLease` (`release()` once via `running_held.swap(false)`, `kv_bytes.take()`), `ACTIVE_SEQ_STATE_BYTES = ACTIVE_WINDOW_RING_BYTES + COMPRESSOR_STATE_BYTES`, `submit_async_with_prefix_hints` creates lease and reserves `ACTIVE_SEQ_STATE_BYTES`; scheduler driver skips release only when `outcome.parked`.
- `H/src/ffi.rs`: `admit_pending` pops parked session, releases new turn lease, adopts `parked.lease`, sets `progress_at` from the new turn's `lease.admitted_at` (not stale turn1), resumes `matched_prefix = parked.total_len`; `park_session` parks with the lease; `expire_parked`/`purge_parked_user`/`discard_parked_key` push orphan cancel and drop the parked lease; `drain_terminals`/`execute_cancels` release once on cancellation completion; `run_prefill_batch` resumed slots start at `prefix_tokens` with no `FIRST_PREFILL`.
- `H/src/prefix.rs`: `kv_quota_admit` in `reserve_bytes`; `acquire_for_key`/`cache_entry_admit`/`page_access_allowed`; `release_checkpoint` refcount; `purge_user` reclaim only at refcount 0; 768-token checkpoint = `CHECKPOINT_BYTES + 6*PAGE_PAYLOAD_BYTES = 3,413,422` B.
- `H/src/http.rs` (read-only context): `PrefixLease` owns `release_checkpoint` in the backend completion closure; early return/client disconnect cannot release before completion. H file list for assignment was ffi/scheduler/prefix; http was only checked as context, not modified.

## Executed CPU differential lifecycle witness (`lifecycle_witness.py`, L2)
Command: `bash work/d251/run.sh` (locks `limits/0`, `taskset -c 0`, `ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, TMPDIR inside work/d251). Exit 0, `observed.txt`.

Scenarios/results (default `max_batch_seqs=64`, returning stream `932 input / 768 attached / 164 new`, request chunk 512):
- `H_control`: 102 batches, 100 grants, 1 decoder, 1 cancel; seq1 success, **seq2..8 deadline denied (7 failures charged, 0 success)**.
- `MB8_control`: 802 batches, 800 grants, 8 decoders, 8 cancels; all 8 cold succeed; first tokens at calls 793..800 (**delay 693..700 calls vs H**).
- `MB8_held_799` state reproduced: after call 799, **7 held cold completions (calls 793..799)** and one open slot (seq8).
- `MB8_attach_held_799`: returning 932/768 stream admitted at 799 with live prefix lease; non-cold release makes **existing seq8 deadline-denied (1 failure charged)**; returning resumes parked seq_id 77 at pos 768, no `FIRST_PREFILL`, 164 new rows, first visible text at call 800, new-turn admitted_at used for deadline, prefix refcount 1 until completion then 0, parked again, TTL expiry -> orphan cancel, all leases released once, new request reuses slot; live pages 6 then reclaimed to 0; `kv_used=0`.
- `MB8_cancel_held_799`: returning pre-cancelled at 799; existing 8 cold stay 8/8 success; returning cancelled counted as failure (1 charged, 0 success); prefix lease released once at cancel; parked turn1 lease held across cohort then expired -> orphan cancel; slot reused.
- `MB8_attach_cohort_cancel_799`: all 8 cold cancelled at 799 (8 existing failures charged); returning prefix lease stays alive across cancellation step (watch asserts refcount 1 every batch until completion), resumes no-restart at 768/164, first visible at 801, then expires/reuses slot.
- `MB8_cancel_cohort_cancel_799`: all 8 cold + returning cancelled (9 failures charged); prefix lease held across cancellation then released once; parked expires -> orphan cancel; slot reused.
- Negative controls: cross-owner acquire denied, key-revoked acquire denied, quota second checkpoint denied, live pages accounted/reclaimed, double release is single effective release, early return releases once with no leak; witness rejects stale lease timestamp, fake reuse without live pages/resume, deadline refusal counted as success, and leaked reference.

## Rust additive test delta (`d251-test.patch`)
New file `tests/d251_prefix_lease_lifecycle.rs` (502 lines), applies cleanly with `git apply --check` on a private H copy (no tracked edit made). Drives real `Scheduler` + `FfiBackend` + `EngineWorker` with a synchronous mock engine:
- `d251_attach_held_799_prefix_lease_expire_reuse` and `d251_cancel_held_799_prefix_lease_expire_reuse`.
- Queues all 8 cold jobs atomically while turn1 is blocked on its final call; blocks call 799 after 7 held finals; submits returning 932/768 stream at 799; checks existing cold outcomes (7 ok + 1 deadline attach; 8 ok cancel), resumed pos 768 / no `FIRST_PREFILL` / 164 new rows, first visible text before completion, new-turn progress timestamp, prefix refcount released once, live pages/accounting, TTL orphan cancel for seq_id 1, `running()==0`, slot reuse, purge reclaim to 0, double-release control.
[Local workflow details omitted.]
  `cargo test --offline --locked -j 1 --test d251_prefix_lease_lifecycle -- --test-threads=1 --nocapture`
- Risk note: mock uses 250 ms parked TTL and waits on condvars; coordinator should keep one-job lock/limits and report any timing flake rather than weakening assertions.

## Cost, gaps, next test
- Witness run: sub-second CPU, <10 MiB, no sleeps/network/engine. L2 model, not measured hardware; synthetic sessions never qualify.
- No production patch is claimed necessary by this lane; the witness shows MB8 attach at 799 denies existing seq8 while cancel preserves all 8. Coordinator B decides if that trade is acceptable or needs a lifecycle guard.
- Gaps: Rust delta not compiled/linted; http PrefixLease not exercised end-to-end in Rust test (only PrefixCache direct + Scheduler/FfiBackend); no real model, tokenizer, native parity, TTFT or rolling delivery.
- Named next test for coordinator B: apply `d251-test.patch` to H+MB8 private copy, run the two tests, compare printed/asserted outcomes with `observed.txt`; if attach variant fails on seq8 outcome, record it as charged failure before considering any production change.
