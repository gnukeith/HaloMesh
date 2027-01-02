# D253 REPORT — 4-step MF8 v2 stream bound to v5 + independent tally + Armor allow/deny

Lane F engineering, lock/core 2. Outputs `work/d253`. No tracked edits, commits, network,
devices, Cargo/HIP or real payloads. Inputs read-only and manifest-verified OK at run
(`f15`, `mf8`, `d236`+supplement, `d237`+supplement, `d194`, `mf1`; H/V anchors).
Command: `bash work/d253/run.sh` -> **overall rc=0 in 8.4 s**, `D253 CONTROLS checks=62
failures=0`, healthy report 1351/0 checks, combined report 1021/0 checks, D237 retained
13/13 PASS.

## Decision

One portable pipeline binds the real MF8 producer fixture to D236 v5 and closes the 2+ step
gap d236 named: `host_combined.cpp` drives MF8 through 4 steps with one prefill step, one
append-throw step (AU=1), one mixed cancel+callback-throw step (unknown=1), and one clean
recovery; v5 reads the capture clean/valid; an independent tally matches host truth per
step; a synthetic caller/parser/tool tape with mf1 link fields proves first-reason <
first-visible < tool-allow/exec/result/ingest < resume < completion and deny leaks zero
execution; 62 controls cover v1 differential, interruption, duplicate, reorder, malformed,
truncated, and missing-field ineligibility.

## Real fixture steps (actual MF8 tree: f15 + mf2 + mf6c + mf8 patch; d165 extract + host driver)

`patch/combined_mode.patch` is the only host delta vs `d165/host.cpp`: two modes
(`d253_healthy`, `d253_combined`), 4 steps, and a supervisor retry clearing
`fabric_fatal` after a thrown step so later steps record in the same run (the engine
itself still latches `fabric_fatal`; only the synthetic driver restarts the run).

| step | shape | host committed | AU | calls | accepted | unknown | prefill | frames committed = completed + I + P |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | prefill 1 + decode 2 | 9 | 0 | 9 | 9 | 0 | 1 | 9 = 8+0+1 |
| 2 | decode 2, append throw (#10) | 1 | 1 | 2 | 2 | 0 | 0 | 1 = 0+1+0 (`observed.au=1`) |
| 3 | decode 2 + cancel 1, cb throw (#13) | 2 | 0 | 3 | 2 | 1 | 0 | 2 = 0+2+0 (cancelled record + 2 failed) |
| 4 | decode 2 recovery | 8 | 0 | 8 | 8 | 0 | 0 | 8 = 8+0+0 |
| **total** | | **20** | **1** | **22** | **21** | **1** | **1** | drain: committed 16+3+1=20, I.streams 2, P.streams 1 |

Every host number equals the independent frame fold (`per_step` all `match=true`) and the
event tape (`tape_rows` all ok: callbacks 9/2/3/8, target_commit 9/1/2/8, append_failure
1 on step2, cancelled 1 on step3). v5 accounting: `completed=16,
interrupted_committed=3, prefill_committed=1, AU=1, unknown_callbacks=1,
callbacks_invoked=22, cancelled_records=1`; `total_committed` stays `null` in v5 because a
cancelled record exists (unknown hidden commits by design) while the host ledger says 20.
Healthy v2 4-step positive: v5 clean/valid/`performance_eligible=true`; integration
`performance_eligible=true` with complete tape + snapshot. Combined is clean/valid and
explicitly ineligible with blocks `[unknown_accounting, unknown_record_counts,
accounted_failure×3, interrupted_streams, unknown_callbacks, accepted_uncommitted]`.

## Event order (synthetic IDs only; mf1 link fields valid, ordinals/counts contiguous, one caller monotonic domain)

Tape 62 events combined (55 allow + 7 deny), 84 healthy. First occurrences (combined):
`engine_callback step1 ord0` -> `first_reasoning s1 o1` -> `first_visible_response s1 o10`
-> `tool_request s1 o20` -> `guard_decision(allow,decision=1,final=1,armor=2,timeout=2000) s1 o21`
-> `guarded_tool_receipt s1 o22` -> `tool_execution(executions=1) s1 o23` ->
`tool_result_receipt s1 o24` -> `ingestion(excludes tool) s1 o25` ->
`resumed_engine_generation s4 o36` -> `resumed_visible_answer s4 o53` -> `completion s4 o54`.
Deny request: `tool_request` -> `guard_decision(decision=0,verdict=1,final=0,armor_denied,403,
timeout=2000)` -> `failure(armor_denied,403)` and **zero** guarded receipt/execution/result/
ingestion/resume/completion. Hidden-controls: **97 Armor assertions** exhaustive over
`armor_decision`/`armor_final_decision` (all 4×2×3×3 combos), authority order + tool-output
exclusion + ambiguous/empty/8 KiB over-budget, SoftDeny deny, worker-failure 503, no-calls
allow, opt-out allow, key mismatch deny, pending events released once/cleared on deny,
timeout 2000 unchanged; 3 H file anchors + 4 V anchors hash-bound. Retained D237 witness
compiled unchanged from input: 13/13 PASS (`denied_tool_no_execution`, live/parked,
missing/short restore, abort, evicted, reseeded, truncation, etc.).

## Controls (62/62; `out/controls/summary.json`)

- **missing field -> ineligible**: removing any allow field `first_reasoning,
  first_visible_response, guard_decision, guarded_tool_receipt, tool_execution,
  tool_result_receipt, ingestion, resumed_engine_generation, resumed_visible_answer,
  completion` or `deny:guard_decision` yields `missing_event_field:<kind>` + false; v1
  clean capture (v5 eligible true) is blocked here by `missing_frame_field:{interrupted,
  prefill, accepted_uncommitted}`; absent snapshot -> `missing_field:final_snapshot` +
  v5 `no_out_of_band_evidence`.
- **v1 differential**: on mf2 v1 frames (no snapshot), v4/v5 rc 0/0; verdict, validity,
  errors/loss/unknown/gaps, events, findings, eligibility, task_success and all common
  run/accounting values identical; v5 adds 17 additive accounting keys (schema,
  interrupted/prefill censuses, AU, unknown_callbacks, …). v4 on combined v2 first error
  `bad_schema`; v5 clean. Compact snapshot on v1: v4 `snapshot_schema` rc1 vs v5 clean
  rc0 (d236 alias delta).
- **v2 interruption**: drain `I.committed/accepted -1` -> `run_interrupted` rc1;
  observed `AU 1->0` -> `v2_census_identity`; drain `interrupted` deleted ->
  `drain_interrupted_missing`/`bad_schema`.
- **duplicate**: real MF8 `dup_slot_throw 6` -> v5 clean, 2 records, no non-null duplicate
  key, both identity-null, host 6/7/6; duplicated step frame -> `step_order` rc1.
- **reorder**: swapped step2/3 -> `step_order` rc1; tape first-visible before first-reason
  -> `event_order_invalid` + checks fail.
- **malformed**: bad schema -> `bad_schema`; v2 key on v1 -> `v2_key_on_v1`; top-level AU
  -> `v2_key_misplaced`; null AU -> `count_type`.
- **truncated**: lost final newline -> `truncated_line`; mid-line cut -> error; dropped
  drain -> loss/errors.

## Claimed distinctions the format cannot encode (explicit, blocked if relied on)

| gap | frame carries | cannot encode / required missing field |
|---|---|---|
| AU token identity | count only | no token_id/abs_pos/key; null-identity record loses key -> `accepted_uncommitted` |
| receipt vs callback | accepted=callback return 0 | no client receipt id/time/content -> `delivery.accepted` |
| first reason/visible/tool order | step `callback_ms` scalar | no token ordinal/time, parser/guard/tool/ingest/resume events -> 10 event fields above |
| cancel plan | planned_* null + cancelled_unknown | cannot distinguish no-plan vs unattributed plan -> `unverified.cancelled_unknown` |
| null identity | slot/alloc null | aggregate internal key only within null count -> `slot`,`alloc_gen` |
| task success/finish | none | no finish_reason/content/usage; `task_success` always null |
| state/RNG differential | run/rank/step | mf1 needs state_in, prior_digest, logits_present, rng |
| cross-clock | wall_ms/callback_ms | unsynced domains are causal edges only (`domain`,`time_ns`) |

Integration blocks performance when v5 blocks OR any required v2 frame field / allow+deny
tape field is missing OR order/armor fails. Healthy complete = true; every removal false.

## Files / hashes / cost / gaps

`armor.py` (97 checks + H anchors), `events.py` (tape), `integrate.py` (v5 subprocess +
tally + order + eligibility + gaps), `controls.py` (62), `src/host_combined.cpp` +
`patch/combined_mode.patch` (37 lines), `run.sh`, `inputs.sha256`, `checksums.txt`,
`out/{healthy,combined}/{capture,final,host.json,tape.jsonl,report.json}`,
`out/controls/summary.json`, `out/d237_witness.txt`. Full run 8.4 s, RSS < 100 MiB.

Uncertainty/limits: L2/L3 host slice + synthetic tape, not real model/logits/RNG/network;
supervisor retry resets `fabric_fatal` (4 steps share step_counter success cadence:
es 1,1,1,2; v5 accepts), tape well-formedness is synthetic-by-construction (not parser
fuzzing: D237 witness covers parser), one rank/slot schedule, per-record failed observed
is census-only. **Next named test for coordinator F**: run `tally` on a paired real capture
with two arms (mf1 `compare` first mismatch at cold/cached ordinal) plus real Armor job
allow/deny round-trip; swap v4->v5 and attach `events.py` link fields to H SSE/worker tap;
reject any capture missing the required fields above before scoring.
