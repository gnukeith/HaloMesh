# D275 REPORT — short cached join vs admitted cohort (H + MB8)

Status: L2 deterministic integer calendar executed green; additive Rust integration tests generated
for coordinator (L0 here: rustfmt-parsed and `patch --fuzz=0` apply checked on private H+MB8, not
compiled/run in this lane). No production source edit; no approval, hardware, model, network or
speed claim. Owner `work/d275`, lock/core 7.

## Inputs at outset (all present, no missing)
- `Q/d251b-ready` manifest OK; `Q/d251` manifest + `supplement.sha256` OK; `Q/d232c`, `Q/mb8`,
  `Q/b-worker` manifests OK; `H = ../reference-v8/control-plane` hashes (b-worker/H.sha256) OK;
  `limits/7` present. No other workspace accessed.

## Answer / decision
**At default capacity there is no legal capacity boundary that can hold the short cached join.**
At cohort call 799 (absolute batch 803 after the turn-1 parked session's 4 steps):
- worker `active.len() = 8` cold members (`max_batch_seqs = 64`),
- scheduler `running = 9` (8 cold + parked turn-1 lease, `max_seqs = 256`),
- KV budget used is far below the 128 MiB test budget.

MB8 therefore admits the returning 932/768 stream (`total = 164`), releases the 7 held rows
(non-cold join disables `cohort_finish_reserved`), `choose_prefill` picks the short join over the
last admitted cold member (`164 <= SHORT_PREFILL`), `MixedBudget::grant` returns `None`, and the
last cold member is terminally deadline-denied. This is **preempting an existing member**, not a
client-side refusal.

**Reaching the goal with a legal capacity boundary needs another resource.** The smallest existing
boundary that holds the join is `max_batch_seqs = 8` (zero production patch needed; MB8 already
holds it because `active.len() < max_batch_seqs` is false). That is a legal boundary and preserves
the prior cohort, original progress/deadline timestamps and target step-id RNG, but:
- it globally cuts worker concurrency 64 -> 8 (8x capacity reduction), and
- with 8192-token generation it queues the join for **8,194 engine steps** (behind the entire
  cohort decode), and if the parked session TTL expires during that wait, the existing expiration
  code emits an orphan cancel step (+1 batch), loses parked resume, and shifts the cohort's
  subsequent step-id RNG by +1 (observed first visible 8998 vs 8997; no expiration code edited).
A scheduler `max_seqs = 9` boundary instead returns `SchedulerError::Capacity` client-side for the
returning stream (moving the refusal; rejected as a fix). Avoiding both preemption and the
capacity wait/expiry cost requires a new admission reservation/deferral resource (for example an
explicit hold of short cached joins only until the held cold prefill boundary, or a reserved
admission slot), not a change inside MB8's existing capacity checks. No production patch is
claimed qualified.

## Calendar execution (L2, deterministic integer model)
Command: `bash run.sh` (locks `limits/7`, `taskset -c 7`, `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=$PWD`). Exit 0, output in `calendar.out`.
Calibration against coordinator's genuine Rust logs:
- `CAL_d232_short`: emit step 857, completion 858, batches 858, grants 857, staged 3,249,152 —
  matches `d232c/coord.log` failure `left [857] right [858]` and expected totals.
- D251b outcomes reproduced: attach at 799 denies last cold member (`deadline`, 0 tokens), returning
  resumes at pos 768 with no `FIRST_PREFILL`, 164 new rows; cancel returning keeps all 8 cold.

Scenarios (every stream including denied; `first_visible` = first visible token batch; done_batch
is completion-callback batch):
| case | capacity / config | outcomes (ids) | first_visible | queued wait | notes |
|---|---|---|---|---|---|
| S0 control MB8 | max_batch 64, 2-tok | cold 1..8 length/2 done 806; T1 length/4 done 4 | 797..804 | — | batches 806; RNG reference |
| S1 default attach | 64, 2-tok | cold 1..7 length done 805; cold 8 deadline/0 done 804; R length/2 done 815; T1 done 4 | cold 797..803; R 814; cold8 none | R 1 batch (admit 804) | cold8 preempted; survivor step-ids shifted vs S0 |
| S2 capacity boundary | **max_batch 8**, 2-tok | cold 1..8 length done 806; R length/2 done 808; T1 done 4 | cold 797..804; R 807 | R 4 batches (admit 807) | all cold step-ids identical S0; R pos 768 no FIRST_PREFILL |
| S3 default + nonprefix newcomer | 64, 2-tok | cold 1..7 length done 805; cold8 deadline done 804; N length done 869; R length done 879; T1 done 4 | cold 797..803; N 867; R 878 | N 1, R 1 | newcomer does not rescue cold8 |
| S3b capacity + newcomer | 8, 2-tok | cold 1..8 length done 806; N length done 873; R length done 808; T1 done 4 | cold 797..804; R 807; N 871 | R 4, N 5 | no deadline; all streams served |
| S4 scheduler boundary | max_seqs 9 | client refusal R Capacity at batch 803; cold 1..8 length done 806; T1 done 4 | cold 797..804 | — | client-side refusal, no worker admission/preemption |
| S5 cancel returning | 64, 2-tok | R cancel/0 done 803; cold 1..8 length done 806; T1 done 4 | cold 797..804; R none | — | no engine cancel for pre-admission cancel; leases released once |
| S6 cancel cohort + attach R | 64, 2-tok | cold 1..8 cancel/0 done 804 (cold1..7 had first visible 797..803; cold8 none); R length done 806; T1 done 4 | R 805 | — | cancelled members counted, never success |
| S7 default 8192-gen | 64, cold 8192 tok | cold 1..7 length/8192; cold8 deadline; R length done 815 | R 814 | R 1 | preemption + RNG shift |
| S8 capacity 8192-gen | 8, cold 8192 tok | cold 1..8 length/8192 done 8996; R length/2 done 8998 | R 8997 | R **8194** | all cohort complete; long wait recorded |
| S9 capacity 8192-gen + expiry | 8, TTL 100 steps | same completion count; parked expired while queued | R 8998 | — | orphan cancel +1 batch; resumed=0; pos 768 still prefix-attached; RNG shift |
| S10 poisoned/broken idle | fatal first step | T1 unavailable/0 done 1 | — | — | broken fail-closed; running=0, kv_used=0 |

Negative/edge controls in calendar (all reject the cheating path):
- `NEG_time_reset_rejected`: real wait 4 vs resetting `admitted_at` to admission gives 0.
- `NEG_moved_refusal_rejected`: max_seqs=9 yields client Capacity with no R outcome/engine work.
- `NEG_no_hold_mutant`: default capacity preempts 1 member and shifts cohort RNG.
- Ownership/release: prefix checkpoint refcount returns to 0, live pages reclaimed to 0 after
  purge, `running=0`, `kv_used=0` in every clean case; duplicate callbacks asserted.
- D258 idle expiry: expired parked lease releases at expiry, but orphan cancel is only sent when
  new work wakes the worker (integration expiry test wakes with a fresh request); expiration code
  and cancel path were not edited.

## Additive Rust tests for coordinator (`d275-test.patch`)
Adds `tests/d275_short_join.rs` (new file) on top of H + MB8; no production edit and no conflict with
existing `src/ffi.rs` test appends. It drives real `Scheduler` + `FfiBackend` + `EngineWorker` with a
synchronous mock and condvar gates at batch 4 (queue cold cohort) and batch 803 (submit returning
932/768 + optional nonprefix newcomer/cancel controls). `SchedulerConfig::prefill_chunk_cap = 16`
keeps non-full/mixed chunks deterministic independent of wall-clock EMA drift; pure full chunks
remain 4096. Tests:
1. `d275_control_and_default_capacity_preempts_last_cold`
2. `d275_legal_capacity_boundary_holds_short_join_and_preserves_cohort`
3. `d275_nonprefix_newcomer_control_and_capacity_boundary`
4. `d275_scheduler_capacity_refusal_is_client_side_not_preemption`
5. `d275_cancel_controls_release_ownership_without_displacing_cohort`
6. `d275_8192_token_generation_capacity_wait_is_recorded`
7. `d275_expiry_ownership_release_without_editing_expiration`
8. `d275_poisoned_idle_fails_closed_without_lease_leak`

Each asserts every stream's outcome/done batch, first visible batch, returning first grant batch
(queued wait) and pos/flags, cohort emitted step-id equality vs control at capacity boundary,
prefix refcount/page accounting and zero leases/KV after purge.

Apply/run for coordinator (private H+MB8 copy; offline, locked, one job):
```bash
patch --batch --fuzz=0 -p1 < Q/mb8/mb8-cohort-finish.patch
patch --batch --fuzz=0 -p1 < work/d275/d275-test.patch
cargo test --offline --locked -j 1 --test d275_short_join -- --test-threads=1 --nocapture
```
Static checks performed here: `patch --batch --fuzz=0 -p1` applies cleanly to a private H+MB8 copy
(byte-identical new file hash), `rustfmt --edition 2024` parses/formats cleanly. No new-code Rust
compile/run was performed in this lane. (A baseline d251b reproduction was run once in a private
fixture under lock7/taskset7 before the no-build restriction was applied; it matched
`d251b-ready/coord.log`, both tests failing only at the known idle parked-expiry orphan cancel.)

## Cost, uncertainty, gaps
- Calendar: sub-second CPU, < 20 MiB RSS, integer-only, no sleeps/network/engine; deterministic
  given the calibrated worker rules. The Rust tests run 8,995-step 8192-token cases in-process
  with no wall-clock sleeps except the 150 ms expiry test.
- Uncertainty: Rust tests are L0 (not compiled here); exact done/first-visible batch numbers rely
  on the calendar matching the genuine worker, calibrated against d232c (exact 857/858) and d251b
  outcomes. Coordinator must run them and report any off-by-one before integration.
- Not qualified: real engine/model arithmetic, tokenizer, sampled distribution, TTFT/decode
  throughput, hardware, deployment. Synthetic sessions are not a qualified baseline.
- D258 idle orphan-cancel starvation and expiration code were left untouched as required.

## Named next test for coordinator B
1. Run `d275-test.patch` on private H+MB8; compare all outcomes/first-visible/queued-wait/RNG step
   ids against `calendar.out`.
2. If a fix is desired beyond the capacity trade-off, prototype the named new resource: an explicit
   admission reservation that holds only short cached joins while a held cohort's final cold row is
   pending (or reserves one admission slot), with the same test suite plus a 8192-token generation
   and expiry-during-wait case proving no RNG shift and no preemption; that is a production policy
   change requiring separate review and approval.

## Checksums
See `manifest.sha256` (artifacts) and `hashes.txt` (inputs verified).
