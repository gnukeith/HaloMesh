# REPORT.md — D306: bound cancellation and cleanup after the last visible event

Assignment D306, critical D engineering, owner `work/d306` only, lock/core 9.
[Local workflow details omitted.]
network, services, sockets, signals, credentials, instrumentation installation,
ordinary traffic collection, upstream execution, or real payloads. Evidence level
ceiling **L1 source reading / L2 independent synthetic lifecycle simulation**.
Nothing here is approved, qualified, or a speed/latency/parity claim.

## 1. Result

**H1 confirmed.** The original proposed reference window (formalized as public
request bytes complete → first visible callback → allow receipt → no further
output → cancellation callback success / late rank agreement / missing worker)
has **no existing source-supported, public/client-observable way to prove all test
work released without touching unrelated clients**.

Existing source supports only:

1. **Internal per-request sequence cleanup witness** (not public): for a touched
   active sequence, `execute_cancels` / `complete_staged_cancels` sends
   `HM_STEP_KIND_CANCEL`; only step status `Ok(())` calls `PendingCancel::complete`
   (`H/src/ffi.rs:3257-3328,3348-3352,2345-2355`), which runs the completion
   callback (`1401-1405`). The scheduler driver releases the admission lease only
   when `!outcome.parked` (`H/src/scheduler.rs:1339-1343`). For an untouched
   sequence, the worker completes the job directly (`ffi.rs:3135-3137` and
   `drain_terminals`).
2. **A shared/unbounded caveat:** `[DONE]` is queued in `SseState::finalize`
   (`http.rs:1940`) only after the ring receives that completion result, so for a
   stateless non-session request it is an indirect consequence of the internal
   witness — but it is not proof of all work release:
   - a session request (`x-halomesh-session-id`) sets `park_on_finish=true`
     (`http.rs:405-435,431`); `park_seq` calls `complete_job(job, Ok(result), true)`
     **before** inserting `ParkedSeq` (`ffi.rs:3134-3208,3173`), so `[DONE]` can be
     delivered while the engine sequence and admission lease remain parked;
   - `SseState::Drop` only sets `cancel=true` (`http.rs:1578-1582`); it emits no
     acknowledgement and does not discard a parked session;
   - `/ready` exposes only `backend`, `armor`, `audio` (`http.rs:335-350`), and
     `FfiBackend::is_available` checks only `broken` and optional engine health
     (`ffi.rs:4788-4802`); a never-started `worker=None` backend can report
     available, and `purge_sessions_ack` returns `Ok(0)` for a non-started worker
     with scope 0 (`ffi.rs:4750-4753`);
   - `HmTokenEvent` has no rank field (`ffi.rs:275-284`); `HM_ENGINE_WORLD_RANK=0`
     and `HM_ENGINE_WORLD_SIZE=3` (`ffi.rs:56,111`) exist only locally;
     `step_batch` status is one `c_int`; no late-rank-agreement field/time exists
     in H/src, and `/ready` has no per-rank inventory;
   - forced release paths touch unrelated clients: `FfiBackend::Drop`/shutdown is
     global (`ffi.rs:1914-1949`), and `PurgeUser`/revocation is per-user and clears
     speculation/queues/parked sessions (`scheduler.rs:993-1013`;
     `ffi.rs:4546-4630,4733-4783`), with purge timeout marking the backend broken
     (`ffi.rs:4777-4782`). Internal `DiscardSession` is async with no completion
     acknowledgement (`ffi.rs:4867-4871`; `scheduler.rs:984-986`);
   - Armor timeout waits only `ARMOR_CANCEL_GRACE_MS=100` ms for a blocking worker
     (`http.rs:623,684`); the worker can outlive the grace wait.

**Only isolation resolves the gap:** a dedicated fresh backend/process with **no
unrelated clients** and reviewed-owner teardown (`FfiBackend` drop/process exit;
`ffi.rs:1914-1949`; `main.rs:560-606`) can release all work in that process, but
that is an isolation/teardown contract, not proof from the original window's
client/SSE evidence. The synthetic gate therefore allows only
`ALLOW_OWNER_ONLY_ISOLATED_REFERENCE_PREFLIGHT_SYNTHETIC_ONLY`, denies every
shared/unreviewed/cleanup-requiring case, and never allows an
`all_work_released` claim from existing public evidence.

## 2. Command and observed cost

```bash
cd <isolated checkout>
bash work/d306/run.sh
```

`run.sh` verifies all seven supplied packet manifests, then `inputs.sha256` from
`CYCLE`, then runs under `flock -x
/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/9 taskset -c 9`,
`ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/d306/out`.

Observed final run: exit 0, **19/19 cases, 206/206 checks, 0 failures**;
`out/time.txt`: wall **0.017039 s**, user **0.031956 s**, sys **0.003993 s**, peak
RSS **26,852 KiB**, `out/cases.json` **53,560 B**, `out/summary.txt` **1,326 B**.
Timed scope includes module import, source-anchor checks, synthetic generation,
all cases, and cases/summary writes. One core, one job, no compiler, no network,
no service, no socket, no signal.

## 3. Inputs and hashes

All named inputs were accessible at outset; **nothing missing**; no other
workspace opened. The seven supplied manifests passed `sha256sum -c --quiet`:
`Q/d267`, `Q/d280`, `Q/md8`, `Q/md9`, `Q/d253`, `Q/d239`, `Q/d261`. `inputs.sha256`
binds the 39 read-only inputs (common briefs, packet plans/reports/scripts touched,
and H/src files actually read) relative to `CYCLE`; `run.sh` verifies it before
execution.

Key read-only hashes (full list in `inputs.sha256`):

| Input | SHA-256 |
|---|---|
| `H/src/http.rs` | `b9468ac03306d43c3669cbf1acee2e4ec00942b0ff9321dcce17e9f05b6330f2` |
| `H/src/ffi.rs` | `f4f334933201e6c261fdf951282232e2d1381b189e49fce6bee4462a5baaa334` |
| `H/src/scheduler.rs` | `6cd7099d7885cbf0008ecb118cc724d6edc07966b398ea183f890783d1d0ce41` |
| `H/src/wire.rs` | `6f5e14bd85e1d1b4ade843b7b69cb062f13dca45a99cd350d54400ec758d37f9` |
| `Q/d267/sse_client_adapter.py` | `55fc62033bf0c6978d6ce9ba040894cfcb44399f36510f51e580b7d4b3b511a4` |
| `Q/d253/integrate.py` | `13626a95d29f315d7a12e9cfb94f72a94952cfe5924e22d5d3647eff492baded` |
| `Q/events.md` | `98144eaef0ad50ebc344cadb815d2447e078c10e89709aa81e5d62c6a692f03d` |

No pinned input was modified; no tracked file was edited.

## 4. Expected vs observed (19 cases, 206 checks)

| # | Case | Expected | Observed |
|---:|---|---|---|
| 1 | `source_anchors_and_inputs` | 79 line anchors + 4 structural source checks pass; 17 exact unknown fields; no missing inputs | pass, 86 checks (83 source + 3 case); source_ok=true |
| 2 | `public_request_bytes_incomplete` | no window start before `read_body`; deny | pass, 4 checks |
| 3 | `sse_complete_stateless` | D267 `COMPLETE`; client-only deny; internal sequence witness only; all 17 fields unknown | pass, 9 checks |
| 4 | `complete_session_parked` | `[DONE]` not release proof; parked retains sequence+lease | pass, 5 checks |
| 5 | `disconnect_before_final_byte` | same last byte `\n` as complete; D267 `DISCONNECTED`; partial trailing >0; client close sets cancel only | pass, 7 checks (`partial=13`) |
| 6 | `disconnect_after_final_byte` | D267 `COMPLETE`; close-after distinction, not before-final disconnect, still no public proof | pass, 6 checks |
| 7 | `disconnect_after_last_visible_before_final` | visible partial answer then disconnect; `no_further_output` present; no release proof | pass, 5 checks |
| 8 | `terminal_stream_idle_timeout` | `INTERRUPTED_ERROR_FRAME`, timeout 504, idle message preserved; no release proof | pass, 5 checks |
| 9 | `terminal_backend_timeout` | error frame distinct from idle timeout by message/source; no release proof | pass, 4 checks |
| 10 | `armor_timeout_cancel_grace` | 100 ms grace bound; blocking worker may outlive; error frame denies | pass, 4 checks |
| 11 | `reasoning_only_no_visible` | D267 `MISSING_VISIBLE`; no first visible callback; deny | pass, 4 checks |
| 12 | `tool_first_visible_callback` | tool call is first visible callback; allow receipt absent denies even when guard allowed; full allow+continuation clean | pass, 8 checks |
| 13 | `client_close_vs_null_service_evidence` | client close, null service evidence, health-only `/ready` distinct denials | pass, 7 checks |
| 14 | `missing_worker_ready_true` | `ready_backend=true` coexists with worker absent; cannot distinguish; no release proof | pass, 5 checks |
| 15 | `late_rank_agreement_and_window_boundary` | rank agreement unobservable; `[start,end)` excludes `end`; short window censored; 120 s/15 s defaults bound | pass, 11 checks |
| 16 | `task_true_missing_guard_continuation` | positive tape eligible; `task_success=true` + allow receipt + missing 4 continuation fields denies with exact reason | pass, 9 checks |
| 17 | `reference_preflight_gate` | isolated reviewed owner allowed synthetic-only; shared/unreviewed/purge/missing-worker/parked/guard-missing denied | pass, 11 checks |
| 18 | `exact_unknown_field_set` | 17 fields exact, all unknown in receipts/assessments; every claimed-known field rejected | pass, 9 checks |
| 19 | `required_lifecycle_milestones` | all 7 dispatched milestones explicitly represented | pass, 7 checks |

Exact expected/observed records are in `out/cases.json`; summary in
`out/summary.txt`; timing in `out/time.txt`.

## 5. Negative and edge controls

- **Client close vs null service evidence:** `client_close_only` has
  `client_close_no_release_witness` but not `service_evidence_null`;
  `null_service_only` has `service_evidence_null` but not the close reason;
  `health_only` uses the real D267 `evaluate_health_only` and gets
  `DENY_SERVICE_HEALTH_ONLY` plus `service_health_only_not_release_proof`.
- **Disconnected before vs after final byte:** complete stream ends `\n\n`, cut
  stream ends `\n` (same last byte value); D267 returns `COMPLETE` vs
  `DISCONNECTED` with `disconnect_incomplete_trailing_frame` and partial trailing
  bytes 13. Close after final byte is recorded as a distinction, not release proof.
- **Terminal timeout:** idle timeout (`stream idle timeout`, 504) and backend
  timeout (`model backend timed out`, 504) both produce `INTERRUPTED_ERROR_FRAME`
  but stay distinct by preserved error message and `timeout_kind`; Armor timeout
  grace gets its own `armor_worker_may_outlive_cancel_grace` denial.
- **Task true but missing guard continuation:** the real D253 `event_order`
  reports the four missing continuation fields; the independent task oracle still
  reads `task_outcome=TRUE`, `task_success_field_present=true`,
  `task_success_value=true`, then denies with
  `tool_allowed_without_continuation:missing=tool_result_receipt,ingestion,resumed_engine_generation,resumed_visible_answer`
  and separates `real_guarded_unknown=["continuation_unknown"]` from
  `visible_unknown=[]`. Positive full-continuation control is
  `ELIGIBLE_TASK_QUALIFIED_SYNTHETIC_ONLY`.
- **Allow receipt absent:** tool requested, guard allowed, but no allow receipt
  still denies (`allow_receipt_absent`) even in an otherwise isolated owner run.
- **Window boundary:** `[start,end)` includes `end-1`, excludes `end` and `end+1`;
  a short window is censored; `late_rank_agreement` at `end` is outside and
  unobservable.
- **Mutation (two-edit check):** flipping `public_observable_release_proof` to
  `True` in a temporary copy under lock 9 caused **3 failures** (`public_release_proof_false`,
  `parked_final_byte_not_release_proof`, `after_no_public_proof`), exit 1; the
  temporary copy/output were deleted. The real model was not modified.

## 6. Exact field set that must remain unknown

These 17 fields are **not** in the client SSE/headers or public health/ready/
metrics evidence; the model keeps each status `UNKNOWN` and rejects any claim that
it was observed (`unknown_field_claimed_known:<field>`):

| Field | Source anchor / why unknown |
|---|---|
| `worker_thread_present` | `ffi.rs:1898,4788-4802` private Option; `is_available` ignores it |
| `worker_thread_joined_or_destroyed` | `ffi.rs:1914-1949` only global Drop joins/destroys |
| `worker_queue_depth` | `ffi.rs:1495-1505,4740-4783` private `JobQueue` |
| `active_sequence_count` | `ffi.rs:4529-4537; scheduler.rs:948-950` worker local; `running()` not routed |
| `pending_cancel_count` | `ffi.rs:4530-4537` worker local |
| `parked_session_count` | `ffi.rs:2624,3193-3208` private `parked` map |
| `engine_sequence_released` | `ffi.rs:3257-3328,3348-3352` internal step status only |
| `per_request_cancel_step_status` | `ffi.rs:3257-3328` internal `call_engine_step` result |
| `per_request_completion_callback_invoked` | `ffi.rs:1207-1265,1401-1410` internal callback |
| `per_request_admission_lease_released` | `scheduler.rs:1338-1343,948-950` private lease/driver |
| `rank_agreement_state` | `ffi.rs:56,111,182-292` one `c_int` step status; no rank agreement field |
| `per_rank_ready_inventory` | `http.rs:335-350` `/ready` has only backend/armor/audio |
| `late_rank_agreement_time` | `ffi.rs:275-284; http.rs:335-350` no rank/timestamp in event/SSE/ready |
| `speculator_residual_state` | `speculation.rs:202-300` private stores; `purge_user` per-user |
| `prefix_cache_residual_state` | `http.rs:1526-1530; scheduler.rs:988-1018` private cache; header 0 under live cache |
| `backend_broken_or_panic_state` | `ffi.rs:1259-1265,4788-4802` private `broken`; ready boolean not per-request |
| `service_release_watermark` | `http.rs:335-350,2632-2640; metrics.rs:83-98` no such metric/route |

## 7. Concrete gate for reference-only preflight

`reference_preflight_gate(evidence)` in `lifecycle_model.py` is the executable
gate. It returns `ALLOW_OWNER_ONLY_ISOLATED_REFERENCE_PREFLIGHT_SYNTHETIC_ONLY`
only when **all** hold, otherwise `DENY_REFERENCE_PREFLIGHT` with exact reasons:

1. source pins/anchors verified (79 exact line anchors + 4 structural checks);
2. public request bytes complete (`read_body` succeeded);
3. client terminal state `COMPLETE`, final complete frame (`[DONE]\n\n`) with
   zero partial trailing bytes, and first visible callback present;
4. no terminal timeout / Armor timeout grace / client close before final byte;
5. if a tool is requested: `guard_allowed=true`, `allow_receipt_present=true`, and
   all four guard-continuation events present (`continuation_complete=true`);
6. no session request (`x-halomesh-session-id` absent) and no parked state;
7. no global cleanup (`FfiBackend` drop/shutdown) and no per-user
   `PurgeUser`/revocation — those would touch unrelated clients or fail closed;
8. **isolated dedicated owner backend/process** with no unrelated clients sharing
   user/scope (`unrelated_clients_share_user=false`);
9. `owner_reviewed=true`, `operator="reviewed_owner"`, `agent_approved=false`;
   reviewed owner remains sole operator, and this synthetic model grants no
   approval/authorization (`claims.synthetic_only=true`, `authorized=false`,
   `qualified=false`);
10. all 17 release-proof fields remain explicitly unknown and no
    `all_work_released` claim is made from existing public evidence.

The gate's allowed scope is strictly
`isolated_owner_process_teardown_only_no_shared_clients`; release is then by
tearing down that dedicated process/backend, not by asserting client-visible
release. If isolation or review is absent, the only correct outcome is **deny**.

## 8. Gaps, uncertainty, and disposition

- **L2 only:** all bytes, IDs, timestamps, tapes and states are synthetic; no live
  client, service, network, engine, model, weights, tokenizer, socket, or hardware
  was touched. Real cancellation timing and backpressure remain unmeasured.
- **Source anchors are text/hash-bound, not executed:** Rust/C++ source was read
  and anchored in `H/src`; no Cargo, HIP, engine execution, or service run. The
  internal completion/cancel chain is source-derived, not runtime-observed.
- **Unknown fields remain unknown:** this artifact intentionally does not install
  instrumentation or collect ordinary traffic; it cannot prove worker/parked/
  rank/speculation/prefix release from existing public evidence.
- **Teardown bound:** `main.rs:560-606` waits up to 7 s for backend teardown and
  then exits via `_exit`, so a clean dedicated-process teardown is isolation-
  dependent, not a measured latency bound.
- **No approval claimed:** per `review policy`, only the coordinator
[Local workflow details omitted.]
  deployment claim. No target/cluster access, no build, no commit.

## 9. Integration and named next test for coordinator D

Artifacts in `work/d306`: `PLAN.md`, `lifecycle_model.py`, `run.sh`,
`inputs.sha256`, `out/cases.json`, `out/summary.txt`, `out/time.txt`,
`REPORT.md`, `checksums.txt`. Coordinator D can import
`lifecycle_model.assess_release`, `lifecycle_model.reference_preflight_gate`,
`lifecycle_model.task_join`, or read `out/cases.json`.

Named next test for coordinator D (reviewed owner remains sole operator):

1. Run reference-only preflight only in an isolated fresh backend/process with no
   unrelated clients, using a stateless request (no session header), first visible
   callback, complete `[DONE]` final frame, and full guard continuation when a tool
   is used; never invoke shared `PurgeUser`/revocation/backend shutdown while
   unrelated clients exist.
2. Require the gate to record all 17 release-proof fields as unknown; do not
   promote client `[DONE]`, close-after-final-byte, `/ready`, or service strings to
   an `all_work_released` claim.
3. If shared-service reference preflight is required, first add separately
   reviewed read-only telemetry for per-request cancel-step/completion, active/
   parked counts, per-rank agreement/time, and a release watermark; re-run this
   model and require its still-failing shared-service controls to flip only with
   that new evidence.
[Local workflow details omitted.]
   assignment claims no review or approval.
