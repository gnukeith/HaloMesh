# D288 REPORT — Explain the short-join timing discrepancies at 799

Status: **L2 deterministic integer event model executed green** (`repro.py`, exit 0) and
**additive Rust instrumentation file generated for coordinator** (rustfmt-parsed only; not
compiled or run in this lane). No production edit, no KV change, no Cargo, no hardware,
network, target or model payload. Owner `work/d288`, lock/core 2. Original D275 inputs are
unmodified; D275 test hash is bound in `inputs.sha256`.

## Inputs verified at outset (none missing)
- `Q/d275-ready` manifest OK (`coord.log`, `calendar.log`, `d275_short_join.rs`,
  `d275-test.patch`, `mb8-cohort-finish.patch`, `check.sh`, `h.sha256`).
- `Q/d275/calendar.py` present and hash-bound; rerunning a private copy reproduced
  `Q/d275-ready/calendar.log` exactly.
- `Q/d232c` manifest OK; `Q/d251` manifest + `supplement.sha256` OK; `Q/d251b-ready` OK;
  `Q/mb8` OK; `Q/b-worker` OK.
- `H = ../../reference-v8/control-plane` relative to Q: all `d275-ready/h.sha256` entries and
  `b-worker/H.sha256` entries OK; `src/{ffi,scheduler,session,prefix}.rs` hashes in
  `inputs.sha256`.
- `limits/2` present. No other workspace accessed.

## Answer: the three discrepancies are one fixture/session-hash mismatch plus real orphan-cancel ordering
### Root cause chain (source-traced before adjustment)
1. `d275-ready/d275_short_join.rs` turn 1 sends 764 prompt tokens `7000..7763` and the mock
   emits four token ids `1000..1003` (batches 1..4). `ActiveSeq::note_emitted` extends the
   rolling session hash with every emitted token (`H/src/ffi.rs:2324-2328`); `park_seq`
   stores `state_hash` (`ffi.rs:3162-3165`) over input plus emitted tokens, so the parked
   turn-1 session at `total_len=768` hashes `[7000..7763, 1000..1003]`.
2. The D275 returning prompt's first 768 tokens are `7000..7767`; positions 764..767 are
   `7764..7767`, not `1000..1003`. `EngineWorker::parked_matches` rehashes
   `request.input_tokens[..768]` (`ffi.rs:3056-3076`) and returns `None` on the mismatch.
3. `admit_pending` (`ffi.rs:3503-3518`) therefore takes the mismatch branch: it removes the
   parked entry, pushes an orphan cancel `(parked.seq_id=1, last_pos=767)`, and assigns the
   returning stream a new `seq_id=10` (`next_seq_id` after turn-1 seq 1 and cold seq 2..9).
4. The worker loop flushes `orphan_cancels` at the top of the next iteration via
   `send_cancel_only` (`ffi.rs:4779-4784`, `3784`), which is a standalone cancel-only engine
   step and increments the step counter. The D275 calendar assumed resume by length only
   (`d275/calendar.py` `admit` condition), so it had no orphan step and kept `seq_id=1`.

### Observed vs expected (real compiled D275 log vs D275 calendar)
| D275 test | Real Rust (`d275-ready/coord.log`) | Calendar | Actual model (`repro.py`) | First different grant / event |
|---|---|---|---|---|
| capacity8 2-token, line 771 | `R.done_batch=809` | 808 | 809 | grant 807: actual `seq=10 pos=768 rows=164 flags=7` vs calendar `seq=1 flags=5`; decision `session_resume_rejected` at admit step 806 |
| default64 nonprefix, line 817 | `N.done_batch=881` | 869 | 881 | grant 805: actual `R seq=10 pos=768 rows=16 flags=2 n_decode=7` vs calendar `N seq=10 pos=0 rows=16 flags=2`; decision `session_resume_rejected` after step 803 |
| default64 8192-gen, line 976 | `first_visible(seq 1, >=804)=None` | `Some(814)` | `None` (seq 1); R is `seq=10` first visible 815 | grant 805: actual `R seq=10 pos=768 rows=16 flags=2` vs calendar `R seq=1 flags=0` at step 804; decision `session_resume_rejected` after step 803 |

### Exact timing consequences
- **capacity8 (809 vs 808):** cohort completes and cancels at step 806; R is admitted at 806,
  resume rejected, orphan cancel queued. R prefill grant is 807 (`seq=10`, `FIRST_PREFILL`).
  The orphan flush consumes step 808 between R prefill (807) and R decode (809), so the parked
  completion callback fires at 809 instead of 808.
- **nonprefix (881 vs 869):** after cold7's final grant at 803 the prefill cursor is 9.
  Calendar R resumed `seq=1` (`1 < 9`, low rotation priority) so N `seq=10` (`10 >= 9`) was
  picked first at 804. Actual R is `seq=10` and N is `seq=11`; both are `>= 9`, so tie-break by
  `seq_id` picks R first. Orphan flush adds step 804; R starts mixed prefill at 805, consumes
  11 prefill steps (805..815, total 164 rows at request chunk 16), then N starts at 816 and
  finishes at 881. Delta `881 - 869 = 12` = 1 orphan step + 11 R prefill steps.
- **8192 default (`None` vs `Some(814)`):** test queries `first_visible_batch(..., seq=1, >=804)`.
  R is `seq=10` and parked `seq=1` was orphan-cancelled at step 804, so seq 1 has no emit after
  804 (`None`). R itself first emits at 815 (calendar seq 1 at 814, shifted by the orphan step).
- **Fixed-prefix control:** replacing positions 764..767 of the returning prompt with emitted
  tokens `1000..1003` makes `parked_matches` pass; capacity8 then resumes `seq=1`, no orphan
  cancel, `done_batch=808`, first visible 807, flags without `FIRST_PREFILL`, exactly equal to
  the calendar. This isolates the fixture token mismatch as the cause of all three numbers.

### Refusal and the non-fitting join requirement
- Refusal itself is **not** changed by the mismatch: at default64 the mixed gate still refuses
  cold8 (real log `coord.log:968` deadline assertion passed; model deadline at 805, calendar
  804, shifted only by orphan flush). The refusal is deterministic independent of wall-clock
  gate timing: after turn-1 decode steps 2..4, `ema.decode_step_us >= 70400*(9/10)^3 = 51321`
  us (elapsed >= 0; gate waits only raise the sample), `row >= 10` us, `n_decode=7`, so
  `minimum = decode + 2000 + row*(7+16) >= 53551` us and `minimum*400 >= 21,420,400` us >
  `WINDOW = 10,000,000` us. `MixedBudget::grant` returns `None` at
  `H/src/scheduler.rs:771-777`; `run_mixed_batch` sets cold8 terminal deadline at patched
  `ffi.rs:4210-4221`.
- **Requirement result: no existing default boundary defers the non-fitting join; shortest
  explicit obstruction:** at arrival active length is 8 (`max_batch_seqs=64`), scheduler
  running is 9 (`max_seqs=256`), and KV is far below budget, so `admit_pending` admits R.
  MB8's `cohort_finish_reserved` explicitly returns `false` for any non-cold unfinished
  sequence (`total < COLD_PREFILL`, patched `ffi.rs:4039`); `release_finished_cohort`
  (`4050-4074`) then releases the 7 held cold rows as decoders. The only cold prefill left is
  cold8, which `run_mixed_batch` deadline-denies, losing an active session. Setting
  `max_batch_seqs=8` defers R behind the cohort (8194 steps for 8192-token generation) and
  exposes the parked session to TTL expiry orphan-cancel/resume loss; `max_seqs=9` moves the
  refusal to client-side `Capacity` at submit (`scheduler.rs:1289-1291`), which is a refusal,
  not a deferral. Deferring a non-fitting join without hidden deadline or active loss needs a
  new admission reservation/deferral resource; that is a production policy change, not an
  event-ordering fix, and this lane makes no KV change (D287 owns memory).
- **Negative one-step shift control:** submitting one worker step later (during batch 804,
  after cold8's final grant) changes the outcome: `release_finished_cohort` then sees all 8
  cold rows held, releases all 8 as decoders, no deadline occurs, all 8 finish at 807 and R at
  817. This proves the cold8 loss at 803 depends on exact event-step alignment.
- **8192-token cancellation controls:** cancelling returning at arrival at default64 gives R
  `cancel` done 803 and all 8 cold streams `length/8192` done 8996 with no deadline; queuing
  returning at capacity8 and cancelling at step 900 gives R `cancel` done 8996 and all 8 cold
  streams `length/8192` done 8996 with no deadline and no orphan cancel. Active sessions are
  preserved in both cancellation cases.

### The 3413422 `kv_used` failures are memory/test ordering, not event ordering
`3413422 = CHECKPOINT_BYTES + 6*PAGE_PAYLOAD_BYTES = 2,729,902 + 683,520`. In D275
`run_case` reads `budget.kv_used()` at `d275_short_join.rs:588` **before**
`cache.purge_user(9)` at line 596; `PrefixCache::release_checkpoint` only decrements refcount
and reclaims bytes when `pending_purge` contains the owner (`prefix.rs:959-985`). This is
independent of grant order and belongs to D287's memory ownership. Not changed here.

## Artifacts and commands
- `repro.py`: standalone integer model of the actual H+MB8 worker loop (turn-1 session hash,
  MB8 reserve/release, mixed refusal, orphan flush, cursor rotation, packing cancels, parks)
  with calendar-mode toggle and event/grant diff. Command: `bash run.sh` (locks `limits/2`,
  `taskset -c 2`, `ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=$PWD`).
  Observed cost: 0.32 s elapsed, 28,192 KiB max RSS. Exit 0, `repro.out` ends `D288 REPRO OK`.
- `d288_short_join_trace.rs`: separate additive Rust instrumentation file for coordinator
  (place at `tests/d288_short_join_trace.rs` on H+MB8; no production edit, does not modify
  D275). Logs sanitized `D288 ev`/`D288 summary` lines: every arrival relative to worker step,
  stream class + synthetic ordinal/seq, grant counts/rows, cancel slots, cancel flags, first
  emit, completions, and monotonic `t_us` timestamps. No raw user/model/key identifiers, token
  ids or text are logged. Contains 7 tests: capacity8 809 trace, nonprefix 881 trace, 8192
  `None` trace, fixed-prefix resume control, one-step shift negative control, and two 8192
  cancellation controls. Static check: `rustfmt --edition 2024` parses/formats cleanly. Not
  compiled/run here (L0).
- Coordinator command (private H+MB8 copy, offline, locked):
  `patch --batch --fuzz=0 -p1 < Q/mb8/mb8-cohort-finish.patch`
  `cp work/d288/d288_short_join_trace.rs tests/d288_short_join_trace.rs`
  `cargo test --offline --locked -j 1 --test d288_short_join_trace -- --test-threads=1 --nocapture`
- `inputs.sha256` (verify from Q), `manifest.sha256` (verify in this folder), `PLAN.md`,
  `repro.out`.

## Cost, uncertainty, gaps
- `repro.py` is L2 software evidence calibrated to the genuine D275 log (`809`, `881`, `None`)
  and D275 calendar (`808`, `869`, `Some(814)`). It models the event sequence, not native
  arithmetic, tokenizer, model, hardware, TTFT/decode speed or a qualified baseline.
- Rust instrumentation is L0 until coordinator compiles/runs it. It asserts the same numbers
  and prints the sanitized trace; coordinator should report any compile/runtime discrepancy
  rather than weaken assertions.
- Gaps: no Cargo/Rust build in this lane; no production patch; no KV/memory fix (D287 owns
  memory); D258 expiry orphan behavior not edited; no hardware or real payloads.

## Named next test for coordinator B
1. Run `d288_short_join_trace.rs` on private H+MB8; confirm the three real failures reproduce
   (`809`, `881`, seq1 `None`), the fixed-prefix control gives `808`, the one-step shift keeps
   all 8 cold streams, and both 8192 cancellation cases keep all 8 cold streams at 8996.
2. Decide fixture disposition for D275: either fix the returning prompt prefix positions
   764..767 to the four emitted tokens in a new D275 follow-up (does not modify pinned D275),
   or keep D275 as a deliberate resume-mismatch test and update its calendar expectations to
   the actual orphan-step ordering.
3. If the non-fitting join must be deferred without deadline/active loss, dispatch the named
   new admission reservation/deferral resource with the same trace plus TTL-expiry-during-wait
   and 8192-token cancellation cases; do not move the refusal or change KV accounting here.
