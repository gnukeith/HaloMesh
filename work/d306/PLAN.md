# PLAN.md — D306: bound cancellation and cleanup after the last visible event

Assignment D306, critical D engineering, owner `work/d306` only, lock/core 9.
[Local workflow details omitted.]
network, services, sockets, signals, credentials, instrumentation installation,
ordinary traffic collection, upstream execution, or real payloads. Evidence level
L1 source reading + L2 independent synthetic lifecycle/state simulation only.

## 0. Input verification at outset

All named inputs were accessible; nothing was missing; no other workspace was
opened:

- `Q/d267`, `Q/d280`, `Q/md8`, `Q/md9`, `Q/d253`, `Q/d239`, `Q/d261`: each
  `manifest.sha256` verified OK with `sha256sum -c --quiet`.
- `H/src` = `review/reference-v8/control-plane/src`: readable; source read only.
- Common briefs `cycle/compare-v1/{brief.md,wave-b.md,wave-c.md,events.md}` and
  parent `cycle/{brief.md,frontier.md,review policy}` read.
- No pinned input edited; no tracked file edited.

## 1. Decision and the original proposed reference window

Formalization used here for the dispatched "original proposed reference window":
a per-request reference-test preflight window beginning when public request bytes
are complete (`read_body` returned), covering first visible callback, Tool Armor
allow receipt (when a tool is requested), and `no further output`, and ending only
when cleanup/release is established by accepted evidence: cancellation callback
success, late rank agreement, or missing-worker handling. The question is whether
existing source and existing public/client evidence can prove *all test work is
released* inside that window **without touching unrelated clients**.

Source-derived cleanup facts to test (H = reference-v8/control-plane/src):

- `http.rs:454-458`: `read_body` completes before parsing/admission; before it no
  job can exist.
- `http.rs:1541-1665`: `SseState` owns the client SSE queue/ring/parser/cancel;
  `Drop` (`1578-1582`) only sets `cancel=true` and emits nothing.
- `http.rs:1715-1724`: `fail` sets cancel, discards ring, clears queued/tool
  events, queues an error frame, and marks finalized.
- `http.rs:1830-1987`: `finalize` waits for `ring.finish` result, runs Armor gate,
  emits pending tools only after allow (`1894-1910`), then finish/usage/`[DONE]`.
- `http.rs:1998-2070`: `next_bytes` idle timeout calls `fail("stream idle timeout",
  "timeout", 504)`; keepalive frames are emitted while merely quiet; no worker
  quiescence is observed.
- `http.rs:623-690`: Armor timeout cancels + waits only `ARMOR_CANCEL_GRACE_MS=100`
  ms; the blocking worker can outlive that wait.
- `http.rs:335-350`: `/ready` exposes only `backend`/`armor`/`audio` booleans; no
  per-rank inventory, no active/worker/parked counts.
- `ffi.rs:1898,2115-2171,2175-2225`: engine worker is a private
  `Mutex<Option<JoinHandle<()>>>`; a submission lazily starts it.
- `ffi.rs:4788-4802`: `FfiBackend::is_available` checks only `broken` and optional
  engine health; a never-started (`worker=None`) backend can report available.
- `ffi.rs:4733-4786`: `purge_sessions_ack` returns `Ok(0)` for a non-started worker
  with `canonical_scope==0`; with a scope it starts the worker; timeout marks
  `broken`; `PurgeUser` (4546-4630) affects all user sessions/speculation/queues.
- `ffi.rs:3257-3360,2337-2369,1401-1410`: for a touched active sequence, normal
  terminal cleanup queues a cancel slot; `execute_cancels`/staged cancels send
  `HM_STEP_KIND_CANCEL`, and only a successful step calls `PendingCancel::complete`
  -> completion callback. This is an internal per-request chain, not public SSE.
- `ffi.rs:3134-3207`: a session request with `park_on_finish` calls
  `complete_job(job, Ok(result), true)` and retains a `ParkedSeq` (engine sequence
  + admission lease) after the completion callback that can already produce
  `[DONE]`.
- `ffi.rs:1914-1949,1259-1265,2578-2591`: backend drop joins worker/destroys engine
  (global to all clients); `GuardedCompletion::drop` only marks `broken`; worker
  panic guard closes queue and fails queued jobs.
- `ffi.rs:56,111,275`: world size/rank constants exist, but `HmTokenEvent` has no
  rank field and `step_batch` status is one `c_int`; no late-rank-agreement field
  or API exists in H/src.
- `session.rs:15,37-41; http.rs:405-435`: `x-halomesh-session-id` sets
  `park_on_finish=true`; `SseState::Drop` does not discard a parked session.

## 2. Hypothesis vs rival

- **H1:** The original proposed reference window has **no existing source-supported,
  public/client-observable way** to prove all test work released without touching
  unrelated clients. The only per-request cleanup chain is internal (completion
  callback + cancel-step status); `[DONE]` is indirect and fails for parked
  sessions; client close only sets cancel; `/ready` is not worker/parked/rank
  inventory; rank agreement and worker-release fields are absent; the existing
  forced cleanup paths are global (`FfiBackend` drop/shutdown) or per-user
  (`PurgeUser`/revocation) and can touch unrelated clients or poison the backend.
- **Rival H2:** A complete final byte (`[DONE]`), a client close, `/ready`/health
  success, cancellation callback success alone, a late rank agreement, or missing
  worker is sufficient existing-source proof of release. H2 is refused if any
  required negative/adverse case is accepted or any unknown field is populated
  without source evidence.

## 3. Falsifier (minimal disproof)

H1 is disproved if any of these holds:

- F1 any existing public/client-observable field or callback proves all test work
  released for a request without global/per-user cleanup or touching unrelated
  clients;
- F2 client close, null service evidence, `/ready`/health only, complete final
  byte, terminal timeout, late rank agreement, or missing worker is accepted as
  release proof;
- F3 disconnected-before-final-byte and disconnected-after-final-byte are not
  distinguished; terminal timeout is not distinguished from complete/disconnect;
  `task_success=true` with missing guard continuation is accepted;
- F4 the exact release-proof field set is not explicit unknown, or any one of
  those fields is asserted observed from client/public evidence;
- F5 the reference-only preflight gate admits shared/unreviewed/non-isolated
  operation, or fails closed on an isolated reviewed-owner synthetic case.

## 4. Independent synthetic lifecycle model

`lifecycle_model.py` (pure Python, stdlib + read-only import of assigned
`d267/sse_client_adapter.py`; no upstream service/socket/signal execution) builds
an integer-nanosecond state machine for one synthetic client request and tests:

1. Required lifecycle milestones: public request bytes complete, first visible
   callback, allow receipt (`guard_decision`/`guarded_tool_receipt`), no further
   output, cancellation callback success, late rank agreement, missing worker.
2. Existing client behavior via D267 on synthetic H-shape SSE bytes:
   - complete stream vs same bytes cut one byte before final `\n` (same last byte
     value; `COMPLETE` vs `DISCONNECTED`);
   - disconnect after last visible event but before final byte;
   - disconnect after final byte (client receipt `COMPLETE`, close after);
   - idle/terminal timeout error frames (`INTERRUPTED_ERROR_FRAME`);
   - reasoning-only/no-visible; health-only service evidence.
3. Lifecycle release evaluation for stateless vs session (`park_on_finish`) vs
   never-touched-engine vs cancel-step-failure vs parked-completion cases.
4. Negative controls explicitly distinguished:
   - client close vs null service evidence;
   - disconnected before vs after final byte;
   - terminal timeout vs complete/disconnect;
   - `task_success=true` with missing guard continuation (positive control with
     full continuation);
   - late rank agreement and missing worker.
5. Exact unknown field set (`RELEASE_PROOF_UNKNOWN_FIELDS`) with source anchor and
   absence test; no field may be fabricated.
6. Concrete `reference_preflight_gate(evidence)` for reference-only preflight;
   reviewed owner remains sole operator (`agent_approved` always false, owner
   review required, synthetic-only claims).

## 5. Exactness and boundary checks

- Integers only for all times/ordinals; one synthetic client monotonic domain;
  no unsynchronized clock subtraction.
- Half-open window bound `[start, end)` per `events.md`/D261 semantics; test
  event at `end-1`, `end` (open right edge), `end+1`; no silent truncation.
- No invented IDs; no raw payloads; bounded synthetic bytes only.
- Read source anchors from `H/src` and verify the pinned lines/tokens before
  evaluation; no H edits.

## 6. Cost and limits

Python only, one core, one job, lock 9:
`flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/9 taskset -c 9 bash work/d306/run.sh`
with `ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/d306/out`.
Expected wall < 2 s, peak RSS << 650 MiB, scratch << 64 MiB, bounded outputs.

## 7. Deliverables and next consumer

`PLAN.md`, `lifecycle_model.py`, `run.sh`, `inputs.sha256`,
`out/cases.json`, `out/summary.txt`, `out/time.txt`, `REPORT.md`,
`checksums.txt`. Coordinator D is integration owner/consumer. Named next test:
reviewed owner runs the gate only on an isolated fresh backend/stateless request
with no unrelated clients, or adds separately reviewed read-only release
telemetry (per-request cancel-step/completion, parked/active counts, per-rank
agreement) before any shared-service reference preflight.
