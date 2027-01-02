# REPORT.md — D310: bind acknowledged release to the owned reference request

Assignment D310, critical D engineering, owner `work/d310` only, lock/core 2.
[Local workflow details omitted.]
commits, network, services, sockets, traffic, signals, logging, real payloads,
or upstream execution. Evidence ceiling: **L1 source reading of assigned H/src
and unchanged D306 control; L2 synthetic in-memory state/decision model.**
Nothing here is approved, qualified, or a speed/parity/hardware claim.

## 1. Result

**H1 confirmed.** The smallest development-only in-memory completion witness
built from actual H cleanup transitions can bind the owned request's generation,
accepted/final outputs, cancel wait, backend cancel-step acknowledgement,
admission lease release, prefix lease drop, idle prefix retention, and
queue-empty vs owned work. It **cannot bind peer acknowledgement**, because the
actual H seam exposes no per-rank or peer acknowledgement field:

- one `HmStepBatch` is sent identically to all ranks (`ffi.rs:182-203`);
- `step_batch` returns a single `c_int` status (`ffi.rs:288-293,2677-2705`);
- `HmTokenEvent` has no rank field (`ffi.rs:275-284`);
- `BackendCompletion` carries only `result` and `parked`
  (`ffi.rs:1200-1203`);
- world size 3 / local rank 0 are constants (`ffi.rs:56,111`);
- `/ready` exposes only backend/armor/audio booleans (`http.rs:335-350`).

Therefore the H-derived witness **denies success and pinpoints
`peer_acknowledgement` as the first missing signal** for done and
disconnect-after-last-byte cases, even when all public state is true
(`[DONE]`, `/ready` backend/armor/audio, idle socket snapshot) and all other
actual H cleanup transitions are present. No synthetic peer acknowledgement is
emulated as H-positive evidence. Disconnect before admission additionally lacks
`admission_binding` and denies as `public_request_bytes_incomplete` /
`disconnect_before_admission_no_owned_request`.

The synthetic decision logic (explicitly `SYNTHETIC_DECISION_ONLY_NOT_H_EVIDENCE`)
passes one fully bound synthetic positive and one idle-prefix-cache-retained
edge control, and denies every adverse case with true public state: stale
same-role receipt, stale peer-role receipt, lost peer, missing peer ack, forced
client close, forced global backend close, late acknowledgement, cross-request
reuse, cancel timeout, cancel-step failure, staged-cancel failure, output count
mismatch, sink rejection, queue-empty with owned active work, parked idle prefix
retaining the admission lease, and public-state-only evidence.

The unchanged D306 control still passes **19 cases / 206 checks / 0 failures /
17 unknown fields**, with its gate verdict unchanged
(`ALLOW_OWNER_ONLY_ISOLATED_REFERENCE_PREFLIGHT_SYNTHETIC_ONLY`) and
`all_work_released_claim_allowed=false`.

## 2. Command and observed cost

```bash
cd <isolated checkout>
bash work/d310/run.sh
```

`run.sh` verifies packet manifests `d306`, `d267`, `d280`, `d286`, `md9`,
verifies `inputs.sha256` relative to the cycle directory, then runs under
`flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/2 taskset -c 2`
with `ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`,
`TMPDIR=work/d310/out`.

Observed final run: exit 0.
- D310 witness: **24 cases, 213 checks, 0 failures, 70/70 source anchors**;
  `out/time.txt`: wall **0.002646 s**, user 0.016481 s, sys 0.001961 s, peak
  RSS **20,572 KiB**; `out/cases.json` 84,757 B; `out/summary.txt` 2,245 B.
- Unchanged D306 control: **19 cases, 206 checks, 0 failures, 17 unknowns**;
  `out/d306_control/time.txt`: wall **0.017645 s**, user 0.033928 s, sys
  0.002917 s, peak RSS **27,092 KiB**; `cases.json` 53,560 B; `summary.txt`
  1,326 B (same sizes reported by D306).
- Combined locked run: `out/run_time.txt` wall **0.064874 s**.

One core, one job, no compiler, network, service, socket, signal, or upstream
execution.

## 3. Inputs and hashes

All named inputs were accessible at outset; **nothing missing**; no other
workspace opened. Manifests verified: `Q/d306`, `Q/d267`, `Q/d280`, `Q/d286`,
`Q/md9`. `inputs.sha256` binds 31 read-only inputs (common briefs, dispatch,
packet plans/reports/scripts touched, and the four assigned H/src files).

| Input | SHA-256 |
|---|---|
| `H/src/http.rs` | `b9468ac03306d43c3669cbf1acee2e4ec00942b0ff9321dcce17e9f05b6330f2` |
| `H/src/ffi.rs` | `f4f334933201e6c261fdf951282232e2d1381b189e49fce6bee4462a5baaa334` |
| `H/src/scheduler.rs` | `6cd7099d7885cbf0008ecb118cc724d6edc07966b398ea183f890783d1d0ce41` |
| `H/src/session.rs` | `4883b5e06d577f95a23fffa6d5e41c129282362efaf8ce8f03f9e43c1060ffc1` |
| `Q/d306/lifecycle_model.py` | `ee987a63ade45df84ea155a91892f3344f1cdd2e51616528c6ccd450890c487e` |
| `Q/d267/sse_client_adapter.py` | `55fc62033bf0c6978d6ce9ba040894cfcb44399f36510f51e580b7d4b3b511a4` |
| `Q/d280/d280_join.py` | `04079c9fb8601dae562c39963645de82ac2a63d32b4b80229c1b4413dd08064e` |
| `Q/d286/REPORT.md` | `4d0a43dacf2ca2522188bc0684852c306e9e41dcb25ba90b53ed39f76c8e8d32` |
| `Q/md9/md9_task_join.py` | `02839e784fa4eca11824431c1c6d35a317a98c899dc536060bda71801a256027` |

No pinned input was modified; no tracked file was edited. The witness reads
only the four assigned H/src files; no unassigned H source is used.

## 4. Exact source seam to witness

Runtime-verified line anchors in `H/src` (70 anchors, all present):

| Transition | Anchor | Witness binding |
|---|---|---|
| Public request bytes complete | `http.rs:454` | `public_request_bytes_complete`; no job before this |
| Session parking requested | `http.rs:431`, `session.rs:39,117` | `park_on_finish`; 300 s idle prefix TTL |
| Client disconnect/fail | `http.rs:1578-1582,1715-1724` | Drop/fail only sets cancel flag; fail discards ring and queues error frame; no release ack |
| Done/finalize | `http.rs:1838,1940` | `[DONE]` queued only after completion ring result and Armor gate; not a worker/lease proof by itself |
| Completion callback / prefix lease | `http.rs:1217-1228,1433-1453` | publishes checkpoint, drops `PrefixLease`, finishes ring |
| Admission lease release | `scheduler.rs:794-855,1338-1344` | released exactly once only when `!outcome.parked`; parked skips release |
| Cancel step / completion | `ffi.rs:3241-3250,3257-3328,3348-3352` | touched engine terminal creates `PendingCancel`; `HM_STEP_KIND_CANCEL` step status `Ok(())` precedes `item.complete()`; failure marks broken |
| Orphan cancel-only | `ffi.rs:3784-3817` | sends cancel step with no per-request completion callback |
| Parked idle prefix | `ffi.rs:3134-3210,2463-2477,2863-2865` | completion callback runs with `parked=true` before `ParkedSeq` insert; entry retains `AdmissionLease` until expiry/eviction/drop |
| Async discard | `ffi.rs:4867-4871` | `DiscardSession` is queued with no completion ack |
| Worker cancel observation | `ffi.rs:4681-4694` | cancel flag becomes terminal `Cancelled`; idle worker runs `execute_cancels` |
| Single step status | `ffi.rs:2677-2705` | one `c_int` result, no per-rank/peer ack |
| Missing peer/rank fields | `ffi.rs:56,111,182-203,275-284,288-293,1200-1203` | peer ack absent; world size 3/rank 0 constants only |
| `/ready` surface | `http.rs:335-350` | backend/armor/audio booleans only |

## 5. Evidence vs private metadata

The witness separates classes explicitly in `out/cases.json`:

- **PUBLIC:** `[DONE]`/terminal state, `/ready` backend/armor/audio booleans,
  health-only evidence, client idle socket snapshot, error frame.
- **PRIVATE_METADATA:** admission/touched/session flags, request generation and
  receipt generation, accepted/final output counts and final flag, cancel flag/
  wait/deadline/ack, staged and standalone cancel status, backend completion
  callback/parked/broken status, admission lease held/released, prefix lease
  dropped/checkpoint retained/idle-prefix lease retained, parked/active/queue
  counts, orphan cancel and async discard flags, forced close/global cleanup.
- **MISSING_IN_H:** `peer_acknowledgement`, `per_rank_acknowledgement`,
  `peer_ack_generation`, `peer_ack_time_ns`, `late_acknowledgement_time`.

Public state is never accepted as release proof: the decision requires private
witness binding, and every adverse case sets public done/ready/armor/audio and
idle socket snapshot true. Idle prefix **cache checkpoint retention** is recorded
as a distinction, not confused with lease retention; idle **parked prefix**
retaining the admission lease is a denial.

## 6. Expected vs observed (24 cases, 213 checks)

| # | Case | Expected | Observed |
|---:|---|---|---|
| 1 | `unchanged_d306_control` | 19 cases/206 checks/0 failures/17 unknowns; gate unchanged | exact |
| 2 | `h_done_stateless` | deny; first missing `peer_acknowledgement`; no H positive | exact |
| 3 | `h_disconnect_after_last_byte_stateless` | deny; first missing `peer_acknowledgement`; no H positive | exact |
| 4 | `h_disconnect_after_last_byte_parked` | deny; parked completion, lease retained, idle prefix lease retained, peer ack missing | exact |
| 5 | `h_disconnect_before_admission` | deny; bytes incomplete, no owned admission; missing admission binding + peer ack | exact |
| 6 | `synthetic_positive_all_bound` | allow synthetic decision only; not H evidence; idle cache retention recorded | exact |
| 7 | `synthetic_idle_prefix_cache_retained_no_lease` | allow synthetic decision only with cache-retained distinction | exact |
| 8 | `stale_receipt_same_role` | deny; stale/cross-generation completion receipt | exact |
| 9 | `stale_receipt_peer_role` | deny; peer ack generation mismatch | exact |
| 10 | `lost_peer` | deny; lost peer | exact |
| 11 | `lost_peer_missing_ack` | deny; lost peer + missing peer time | exact |
| 12 | `forced_close_client_socket` | deny; close only sets cancel, no cancel wait/completion | exact |
| 13 | `forced_close_backend_global` | deny; global cleanup touches unrelated clients | exact |
| 14 | `late_acknowledgement` | deny; late cancel/peer ack at/after deadline | exact |
| 15 | `cross_request_reuse` | deny; cross-request generation/reuse/output binding | exact |
| 16 | `cancel_wait_timed_out` | deny; abandoned/timed-out cancel wait, missing cancel ack | exact |
| 17 | `cancel_step_failure` | deny; cancel step not Ok, backend broken | exact |
| 18 | `staged_cancel_failure` | deny; staged cancel incomplete, backend broken | exact |
| 19 | `output_mismatch` | deny; accepted/final output mismatch | exact |
| 20 | `output_sink_rejected` | deny; sink rejected output | exact |
| 21 | `queue_empty_but_owned_active_work` | deny; queue empty does not prove owned work released | exact |
| 22 | `idle_prefix_parked_lease_retained` | deny; parked completion, lease and idle prefix retained | exact |
| 23 | `public_state_only_no_private_witness` | deny; public state true but private witness absent | exact |
| 24 | `disconnect_before_admission_synthetic_public_true` | deny; public done true but no admission binding | exact |

## 7. Negative and edge controls

- Every adverse case has public done/ready/armor/audio/idle-socket true; none is
  accepted. The decision also has a structural check that no H-derived case
  allows `h_evidence_release_allowed`.
- Queue-empty is explicitly separated from owned active/parked work and orphan
  cancels.
- Idle prefix cache retention after lease drop is allowed as a recorded
  distinction only when no lease is retained; parked idle prefix lease retention
  is denied.
- Disconnect before admission and disconnect after last byte are distinct;
  after-last-byte stateless still denies on missing peer ack, while parked
  after-last-byte also denies on retained lease.
- **Mutation (two-edit check):** a temporary in-memory copy that emulated the
  missing peer ack as positive produced **17 failures and exit 1**; the
  temporary copy and output were deleted. The real witness was not modified.

## 8. Gaps, uncertainty, and disposition

- **L2 only:** all values, counts, times, and receipts are synthetic. No live
  client, service, network, engine, model, weights, tokenizer, socket, or
  hardware was touched. Real cancel latency and peer behavior are unmeasured.
- **Peer acknowledgement is genuinely absent in the assigned H seam.** The
  witness does not invent a rank/peer field and does not claim H can prove
  release. The first missing signal is `peer_acknowledgement` (and
  `admission_binding` when disconnect precedes admission).
- **Generation binding is witness-local development metadata:** H's
  `BackendCompletion` carries no request generation; the in-memory witness
  attaches it at submission/completion so stale/cross-request receipts can be
  rejected. This is not existing public evidence.
- **Source anchors are text/hash-bound, not executed:** no Cargo, HIP, engine
  execution, or service run. The internal cleanup chain is source-derived, not
  runtime-observed.
- **No approval claimed:** only the coordinator requests the independent
[Local workflow details omitted.]
  merge, or deployment claim.

## 9. Integration and named next test for coordinator D

Artifacts in `work/d310`: `PLAN.md`, `d310_witness.py`, `run.sh`,
`inputs.sha256`, `out/cases.json`, `out/summary.txt`, `out/time.txt`,
`out/run_time.txt`, `out/d306_control/{cases.json,summary.txt,time.txt}`,
`REPORT.md`, `checksums.txt`.

Coordinator D can import `d310_witness.h_witness`, `d310_witness.make_witness`,
`d310_witness.decide_release`, or read `out/cases.json`. Reference eligibility
must keep the H-derived result denied with first missing signal
`peer_acknowledgement`; only the explicitly labeled synthetic decision cases
allow, and they are not H evidence.

Named next test: add a separately reviewed, read-only per-rank peer
acknowledgement field to the engine ABI/telemetry (rank, request/step
generation, peer/rank identity, acknowledgement time in one clock domain), then
re-run `work/d310/run.sh`. Require `h_done_stateless` and
`h_disconnect_after_last_byte_stateless` to flip only when that real signal is
present; do not accept a single `c_int` step status, `/ready`, `[DONE]`, or an
idle socket snapshot as peer acknowledgement.
