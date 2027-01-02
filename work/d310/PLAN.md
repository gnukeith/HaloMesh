# PLAN.md — D310: bind acknowledged release to the owned reference request

Assignment D310, critical D engineering, owner `work/d310` only, lock/core 2.
[Local workflow details omitted.]
logging, real payloads, or upstream execution. Coordinator D is integration owner
and consumer. Evidence ceiling: L1 source reading of assigned H/src files and
unchanged D306 control, plus L2 synthetic in-memory state/decision model.

## 0. At-outset input verification

Required inputs are `Q/d306`, `Q/d267`, `Q/d280`, `Q/d286`, `Q/md9`, and
`H/src/{http,ffi,scheduler,session}` where `Q = compare-v1` and
`H = review/reference-v8/control-plane`. Each packet manifest and `inputs.sha256`
are verified before execution; missing inputs stop the run without opening any
other workspace.

## 1. Decision

D306 established 206 checks and 17 unknown release fields: public `[DONE]`,
`/ready`, backend/armor booleans, an idle socket snapshot, client close, or
health alone do not prove request work released. D310 must determine whether the
smallest development-only in-memory completion witness taken from actual H
cleanup transitions can bind release to the *owned* reference request, and what
the first missing signal is when it cannot.

Required binding:
- request generation at submission and completion;
- accepted output count vs final reported output and final flag;
- cancel wait, including staged cancel completion and deadline;
- backend acknowledgement (cancel step status / completion callback);
- peer acknowledgement (world size 3; per-rank status);
- admission lease release, prefix lease drop, and idle prefix retention;
- queue-empty vs owned active/parked work and orphan cancels.

Public state is never sufficient. Evidence classes are separated:
`PUBLIC`, `PRIVATE_METADATA`, `MISSING_IN_H`, `SYNTHETIC_PRIVATE`.

## 2. Hypothesis vs rival

- **H1:** A minimal in-memory witness over actual H cleanup transitions can bind
  the owned request's generation, outputs, cancel wait, backend completion, and
  lease/queue state, but **peer acknowledgement is absent from the H seam**
  (`HmStepBatch` is sent identically to all ranks; `step_batch` returns one
  `c_int`; `HmTokenEvent` and `BackendCompletion` carry no rank/peer ack). The
  H-derived witness must therefore deny success and name
  `peer_acknowledgement` as the first missing signal, even when every other
  transition and all public state are true. No emulation of peer ack is allowed
  as positive H evidence.
- **Rival H2:** Any of `[DONE]`, `/ready` backend/armor, an idle socket snapshot,
  a same-role completion receipt, or a cancel flag alone proves release. H2 is
  refused if any adverse case or public-only case is accepted.

## 3. Falsifier (minimal disproof)

H1 is disproved if any of these holds:
- F1 an actual H source field exposes per-rank/peer acknowledgement for a
  request or cancel step (not just one `c_int` status), making peer ack available
  without synthetic metadata;
- F2 the H-derived witness allows success after done or disconnect despite that
  missing signal;
- F3 stale same-role receipt, lost peer, forced close, late acknowledgement,
  cross-request reuse, public-only state, queue-empty-with-owned-work, parked
  idle prefix lease retention, or disconnect before admission is accepted;
- F4 D306's unchanged control does not reproduce 19 cases / 206 checks / 0
  failures / 17 unknowns, or D306 is modified.

## 4. Exact source seam to witness

Anchors verified read-only in `H/src` (line-level snippets checked at runtime):

- request boundary: `http.rs:454` `read_body`; `http.rs:431` session
  `park_on_finish`; `session.rs:39` park flag; `session.rs:117` 300 s TTL.
- disconnect/done: `http.rs:1578-1582` `SseState::Drop` sets only cancel;
  `http.rs:1715-1724` `fail` discards ring and queues error; `http.rs:1838`
  `finalize` takes ring result; `http.rs:1940` queues `[DONE]`.
- completion callback / prefix lease: `http.rs:1444` drops `PrefixLease`,
  `http.rs:1453` finishes ring; `scheduler.rs:1338-1344` releases admission lease
  only when `!outcome.parked`; `scheduler.rs:837-849` releases once.
- engine cleanup: `ffi.rs:3241-3250` creates `PendingCancel` for touched engine
  sequence; `ffi.rs:3257-3328` sends `HM_STEP_KIND_CANCEL`, completes only on
  step status `Ok(())`; `ffi.rs:3348-3352` completes staged cancels after the
  batch step succeeds; `ffi.rs:3784-3817` `send_cancel_only` has no completion
  callback; `ffi.rs:2677-2705` `call_engine_step` returns one `c_int`.
- parked idle prefix: `ffi.rs:3173` completes job with `parked=true` before
  `ParkedSeq` insert (`ffi.rs:3193-3210`); `ffi.rs:2463-2477` `ParkedSeq` holds
  `AdmissionLease`; `ffi.rs:2862-2866` expiry drops entry and queues orphan
  cancel; `ffi.rs:4867-4871` discard is async with no ack.
- absence of peer/rank ack: `ffi.rs:56,111` world size 3 / rank 0;
  `ffi.rs:185-203` one shared `HmStepBatch`; `ffi.rs:275-284` `HmTokenEvent`
  has no rank; `ffi.rs:288-293` `HmStepBatchFn` returns one `c_int`;
  `ffi.rs:1200-1203` `BackendCompletion` has only result + parked.

## 5. Artifact and controls

`d310_witness.py` (pure Python stdlib + read-only import of unchanged D306
model) will:
1. verify source anchors and structural absence checks;
2. execute unchanged D306 control as a subprocess with output redirected into
   `out/d306_control/`, and import D306's decision functions read-only;
3. build H-derived witnesses for done, disconnect-before-admission, and
   disconnect-after-last-byte (stateless vs parked), showing the first missing
   signal is `peer_acknowledgement` and denying success;
4. build synthetic decision witnesses with explicit evidence classes to test the
   positive bound control and every adverse case (stale same-role receipt, lost
   peer, forced client close, global forced close, late ack, cross-request
   reuse, cancel timeout/abandon, output mismatch, sink rejection, queue-empty
   with owned work, idle parked prefix lease retention, public-only true state);
5. record idle prefix cache retention separately from lease retention;
6. emit `out/cases.json`, `out/summary.txt`, `out/time.txt` with bounded
   synthetic counts only (no request/session/user identifiers).

## 6. Cost and limits

One core, one job, lock 2:
`flock -x .../cycle/limits/2 taskset -c 2 bash work/d310/run.sh`, with
`ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/d310/out`.
Pure Python; expected wall < 2 s, peak RSS < 100 MiB, scratch < 1 MiB, bounded
output. No compiler, network, socket, service, signal, or upstream execution.

## 7. Deliverables and next consumer

`PLAN.md`, `d310_witness.py`, `run.sh`, `inputs.sha256`, `out/cases.json`,
`out/summary.txt`, `out/time.txt`, `out/d306_control/*`, `REPORT.md`,
`checksums.txt`. Coordinator D integrates the decision into reference
eligibility. Named next test: add a separately reviewed per-rank peer
acknowledgement field (rank, generation, step/request binding, timestamp) to the
engine ABI/telemetry, re-run this witness, and require the H-derived positive
control to flip only when that real signal exists; do not promote synthetic
private metadata to H evidence.
