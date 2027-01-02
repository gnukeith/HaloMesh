# D301 REPORT — defer a non-fitting newcomer without losing an existing user

Status: **L2 deterministic integer model executed green** (`model.py`, exit 0,
0.23 s, 28,440 KiB max RSS, byte-identical on repeat) and **L0 compile-ready
additive Rust test + source delta for coordinator** (`rustfmt --edition 2024
--check` clean; patch applies at fuzz 0 to H+MB8 and to H+MB8+D258 in either
order). **No Cargo/Rust build, no production edit applied, no target/hardware/
network/model payload, no commits.** Owner `work/d301` only, lock/core 4.

## Inputs verified at outset (none missing)

All assigned manifests/supplements verify with `sha256sum -c --quiet`:
`Q/d288` (+ supplement), `Q/d288-control`, `Q/d287`, `Q/d275-ready`,
`Q/d251b-ready`, `Q/d258-ready`, `Q/b-worker`, `Q/d264`, `Q/d279`.
H source hashes match pinned:
- `src/ffi.rs` `f4f334933201e6c261fdf951282232e2d1381b189e49fce6bee4462a5baaa334`
- `src/scheduler.rs` `6cd7099d7885cbf0008ecb118cc724d6edc07966b398ea183f890783d1d0ce41`
- `src/session.rs` `4883b5e06d577f95a23fffa6d5e41c129282362efaf8ce8f03f9e43c1060ffc1`
- `src/prefix.rs` `f8a27cb09313b4d8882889fc6186a5fee2928d52804b4a85e237d2c2f2f4ac75`
Input bindings are in `inputs.sha256` (verified from Q). No other workspace was
accessed.

## Answer and minimal delta

**Root cause (already proven by D288, re-read in source):** at default64 the
returning stream `R` is admitted while eight cold streams are active (seven
held by MB8's finish reserve, cold8 still prefilling). `R.total=164 <
COLD_PREFILL` makes `cohort_finish_reserved` false, MB8 releases the seven held
cold rows as decoders, and `run_mixed_batch` deadline-denies cold8. A
queue-only deferral leaves T1 parked while waiting, so TTL can expire before
admission.

**D301 delta (`d301-runtime-defer.patch`, only `src/ffi.rs`, prerequisite MB8):**
- Add `deferred: bool` to `ActiveSeq` (default false; `adaptive_seq` test helper
  updated).
- `should_defer_newcomer(active, total)`: `total < COLD_PREFILL &&
  cohort_finish_reserved(active)`. The job is still admitted normally (parked
  match/mismatch, orphan queueing, lease adoption/release, session hasher all
  unchanged), then marked deferred so it consumes its slot and lease but no
  parked entry remains to expire.
- `cohort_finish_reserved` and `release_finished_cohort` skip deferred rows;
  `choose_prefill`, `choose_prefill_reserved`, `oldest_cold`,
  `should_defer_for_live_prefix`, `has_active_yoco_prefill`, decode/mixed
  selection, and run-loop `has_decode`/`has_prefill` ignore deferred rows.
- `release_deferred` clears the flag once no non-deferred cold prefill remains;
  cold cohort finish/release then runs pure and existing decoders + newcomer mix
  with `cold=None` (no deadline/floor refusal path).
- No change to `scheduler.rs` (hash above), `session.rs`, `prefix.rs`,
  `MIXED_GAP`, `WINDOW`, `FLOOR`, `MIXED_FIXED_US`, `COLD_PREFILL`, chunk
  limits, `DecodeWindow`, `MixedBudget`, TTL/expiry, or `AdmissionLease`.

Why this is minimal and preserves existing tests: `should_defer_newcomer` only
fires when MB8's cohort reserve is already true (`>=2` pure cold unfinished).
Existing H test `mixed_batch_interleaves_cold_prefill_with_decoders_and_parked_resume`
admits one cold + two non-cold jobs; `cohort_finish_reserved` is false with one
cold, so all three remain non-deferred and that test's behavior is unchanged.
Capacity8 stays unchanged because `admit_pending` cannot admit while
`active.len() == max_batch_seqs` (R waits in queue as before).

## Executed calendar: expected vs observed

`bash work/d301/run.sh` (lock 4, taskset core 4, ulimit/TMPDIR set) runs
`model.py`; `model.out` is the full trace, sha256 `bb73c0ac…4978`. Model loop
order matches H: controls -> orphan flush (broken check before step) ->
`expire_parked` -> broken fail-closed -> cancel flags -> `drain_terminals` ->
`admit_pending` -> `release_deferred` -> dispatch -> idle wait. Calibration
against D288's compiled control log is asserted in `model.py` and observed:

| Control (H+MB8, no D301) | Observed in model | D288 compiled/control |
|---|---|---|
| capacity8 2-token mismatch | R seq10 done 809 | 809 |
| default64 nonprefix mismatch | N seq11 done 881 | 881 |
| default64 8192 mismatch | seq1 visible after 804 `None`; R seq10 visible 815 | `None`; 815 |
| default64 2-token mismatch | cold8 `deadline`, R done 816 | cold8 deadline |

Candidate matrix (`defer_mode="active"`, exact integer batches/outcomes):

| Case | Cold cohort | Returning / newcomer | Key sequence facts |
|---|---|---|---|
| default64 mismatch (D275/D288 fixture) | all 8 `length` 2, done 807, first visible 797..804 | R `length` 2 seq10 done 817, first visible 816 | orphan seq1 cancel step 805; R first grant 806 pos768 count16 flags2; batches 817 |
| default64 fixed prefix (valid resume) | all 8 `length` 2, done 806 | R `length` 2 seq1 done 816, first visible 815 | no seq1 cancel; R first grant 805 pos768 count16 flags0; batches 816 |
| default64 R + newcomer N | all 8 `length` 2, done 807 | R seq10 done 817; N seq11 done 882, first visible 880 | N first grant 817 pos0 count16; batches 882 |
| default64 8192 tokens | all 8 `length` 8192, done 8997, first visible 797..804 | R seq10 done 817, first visible 816 | no deadline; batches 8997 |
| capacity8 2-token mismatch | all 8 `length` 2, done 806 | R seq10 done 809, first visible 807 | unchanged control |
| capacity8 8192 + TTL during wait | all 8 `length` 8192, done 8997, first visible 797..804 | R fresh seq10 `length` 2 done 8999, first visible 8998 | fixed prefix; TTL 500 us, block at 900: seq1 expires at 900, orphan cancel step 902; batches 8999 |
| default64 TTL pre-admission (fixed prefix) | all 8 `length` 2, done 807 | R fresh seq10 done 817, first visible 816 | block at 803 > TTL: expire runs before admit, orphan step 805 |
| default64 TTL post-admission (fixed prefix) | all 8 `length` 2, done 806 | R seq1 done 816, first visible 815 | active reservation consumed parked entry before block at 804; no expiry |
| cancel R while deferred (mismatch) | all 8 `length` 2, done 807 | R `cancel` done 805, no emit | orphan seq1 step 805; cold cancels 807 |
| cancel R while deferred (fixed prefix) | all 8 `length` 2, done 806 | R `cancel` done 805 | R seq1 cancel packed with cold decode step 805; cold cancels 806 |
| cancel cohort while R deferred (mismatch) | all 8 `cancel` done 806 | R `length` 2 seq10 done 807, first visible 806 | R prefill grant 806 count164 flags7; orphan step 805; cold cancels packed 806 |
| fatal failure at batch 804 (after deferral) | all 8 `rejected` done 804 | R `rejected` done 804 | broken, one failed step, batches 804, running 0 |
| nonfatal failure at 804 (model control) | all 8 `rejected` done 805 | R `rejected` done 805 | not broken, one failed step, batches 806 |
| rejected queue-only rival, TTL post-admit | all 8 `length` 2, done 807 | R fresh seq10 done 817 | T1 parked expires at 804 before admission; loses valid resume |

`model.py` asserts every row above plus no `deadline` outcome in candidate
length/cancel cases and `running=0` after failure. Observed exit 0, deterministic
byte-identical output.

## Additive Rust test (L0, compile-ready for coordinator)

`d301_short_join_defer.rs` (968 lines, rustfmt clean, no `#[allow]`):
real `Scheduler` + `FfiBackend` + `EngineWorker` with synchronous mock
`stage_prefill_tokens`/`step_batch`; no model/network/GPU. It uses
`PrefixAttach { matched_tokens: 768, page_ids: vec![] }` and no PrefixCache
checkpoint fixture, so `kv_used` isolates admission leases. Eleven tests:

1. `d301_default64_mismatched_history_preserves_cohort`
2. `d301_valid_resume_fixed_prefix_keeps_seq1`
3. `d301_nonprefix_newcomer_is_deferred_with_returning`
4. `d301_8192_tokens_default64_preserves_cohort`
5. `d301_cancel_returning_mismatched_while_deferred`
6. `d301_cancel_returning_valid_resume_while_deferred`
7. `d301_cancel_cohort_while_returning_deferred`
8. `d301_fatal_failure_after_deferral_fails_closed`
9. `d301_ttl_expires_before_admission_fixed_prefix`
10. `d301_ttl_after_admission_keeps_reservation`
11. `d301_capacity8_8192_ttl_wait_preserves_cohort`

The three TTL tests use a 500 ms session TTL and a 900 ms controlled hold
(mock blocks at batch 803/804/900; no sleeps elsewhere), leaving large margin
over the ~800 prior mock steps. Expected values are the model rows above.
On unpatched H+MB8 the default64/mismatch/8192/TTL/cancel tests are expected red
(cold8 deadline, or mismatch timing); on H+MB8+D301 all eleven are expected
green. Static status: `rustfmt --edition 2024 --check` exit 0; patch target is
only `src/ffi.rs`; patched H+MB8 ffi sha256 `0556ce89…f622`; patched
H+MB8+D258 ffi sha256 `fcbbfa04…c798` (D258 applies before or after D301).

## Negative / edge controls and preservation

- **D288 control preserved:** `defer_mode="none"` reproduces the compiled D288
  numbers (809, 881, `None`/815, cold8 deadline); pinned D288/D275 files are
  untouched.
- **D275 negative preserved:** the D275 mismatched-history fixture still
  rejects resume (`session_resume_rejected`), queues the orphan seq1 cancel at
  805, and gives R fresh seq10; only the cold8 deadline/ordering changes. The
  fixed-prefix control resumes seq1 with no orphan.
- **Queue-only rival rejected:** active reservation avoids T1 parked expiry
  during post-admission waits; queue deferral expires T1 at batch 804 in the
  same blocked step.
- **Failure/cancel ownership:** fatal failure releases all admission leases
  (`running=0, kv=0`) and marks backend unavailable; both cancellation orders
  release the cancelled lease and preserve the non-cancelled side; no duplicate
  or missing cancel slots.
- **Thresholds:** default64 needs no threshold change and no forced refusal.
  At `max_batch_seqs=8` the active set is full, so the newcomer still queues and
  the unchanged TTL can expire its parked entry during an 8192-token wait
  (existing cold cohort still all completes; newcomer still completes fresh
  seq10 with its PrefixAttach prefix). If preserving that parked resume is
  required, the smallest extra resource is **one deferred admission reservation
  slot outside `max_batch_seqs`** (or a parked-TTL hold/refresh, which changes
  lease lifetime and is forbidden by this task). No existing stream is silently
  refused; the only refusal in the pinned D275/D288 control remains H+MB8's
  cold8 deadline.
- **Unchanged deadlines/lease lifetimes/floor:** `scheduler.rs` hash unchanged;
  no constant/guard/window/timeout edit; delta touches only `src/ffi.rs`
  deferred bookkeeping. `rustfmt --check` on patched ffi shows only the two
  pre-existing MB8 formatting diffs, none from D301.

## Cost, uncertainty, gaps

- Model: 0.23 s elapsed, 28,440 KiB max RSS, deterministic; no network/threads.
- Rust test: uncompiled/unrun here by rule. Expected red/green and exact batch
  numbers are source-derived L2 predictions; coordinator must compile/run and
  report any discrepancy without weakening assertions.
- TTL Rust tests use wall-clock crossing with 500 ms TTL vs 900 ms hold; prior
  ~800 steps must stay under 500 ms (observed model/compile scale ~tens ms).
  If a very slow debug host approaches that, the failure would be earlier
  expiry; coordinator should report the observed batch rather than relax.
- No wall-clock rolling 10 s floor audit is claimed; the floor code and
  constants are byte-unchanged, and candidate cases never enter the cold mixed
  refusal path. No hardware/native/speed or qualified-session claim.

## Coordinator integration and named next test

In a private H copy (never pinned input):
```bash
patch --batch --fuzz=0 -p1 < Q/d275-ready/mb8-cohort-finish.patch
patch --batch --fuzz=0 -p1 < work/d301/d301-runtime-defer.patch
# optional D258 repair applies cleanly before or after D301
cp work/d301/d301_short_join_defer.rs tests/
cargo test --offline --locked -j1 --test d301_short_join_defer -- --test-threads=1 --nocapture
```
Named next test: run the unchanged D275/D288 controls on unpatched H+MB8 and
the D301 suite on H+MB8+D301 (+D258); compare every observed batch/outcome with
the table above. If any number differs, preserve the failed attempt and report
the exact first differing grant/outcome before deciding whether the delta or an
expectation is wrong. Decide separately whether capacity8 full-active TTL wait
needs the one-slot deferred reservation; do not extend TTL or edit D275/D288.
