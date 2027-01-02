# D234 PLAN — interruption and ownership cleanup before reference inference

Assignment D234, owner `work/d234` only, lock `limits/2`, core 2. No hardware, no
[Local workflow details omitted.]
Evidence level: L2 offline rehearsal plus L1 exact arithmetic and source reading of H.
No performance claim is made.

## 1. Decision this protects

Before any reference inference is allowed on the existing H service, can a bounded
existing-service-only diagnostic prove that (a) the service is the unambiguous original
with all three ranks ready, (b) one sequential synthetic pair executes the exact requested
token geometry with exactly 409,600 physical reused tokens, and (c) any controller/client
loss, uncancelled producer, missing rank, unrelated user, missing readiness or ambiguous
service is detected, refused, and never marked success or allowed to trigger broad changes?

The coordinator's minimal reference-only GO/NO-GO rule must fail closed on every
interruption and on every missing piece of cleanup evidence.

## 2. Frozen inputs checked at outset

All referenced inputs were located and hash-checked without reading other workspaces:

- `Q/events.md`, `Q/md1` (manifest + nested source), `Q/d188`, `Q/md4`, `Q/md2`
- `cycle/pinned/md4` (candidate patch + manifest)
- H request and cancellation source: `reference-v8/control-plane/src/{http.rs,scheduler.rs,ffi.rs,main.rs,session.rs,prefix.rs,metrics.rs}` and `core/src/{schedule.rs,budget.rs}`

`inputs.sha256` binds them. No referenced input is missing.

## 3. Frozen diagnostic proposal (existing service only)

`diagnostic.json` freezes the proposal before any rehearsal:

- **Identity phase, max 180 s:** exactly one original service identity matched to the
  pinned model/config/code digests; `/ready` returns 200 with backend/armor/audio true;
  explicit 3/3 rank attestation with rank generation; no unrelated active users; no
  active sequences, running=0, no pending purge; clean diagnostic-user cache/session;
  unchanged rank code/config. Any ambiguity or missing evidence refuses.
- **Run phase, max 840 s:** one sequential pair, no concurrency, no switch, no new rank
  code:
  - cold: 409,647 prompt tokens, 192 output tokens, 0 reused, 409,647 prefill executed
  - cached: 409,698 prompt tokens, 160 output tokens, exactly 409,600 reused tokens,
    98 prefill executed; shared physical prefix is exactly 409,600 tokens
  - cold suffix 47 tokens, cached suffix 98 tokens, first suffix token differs so the
    shared prefix cannot exceed 409,600
  - total logical prompt 819,345; total prefill executed 409,745; total output 352;
    physical reuse exactly 409,600.
- **Verification phase, max 180 s:** both completions ok with exact token counts; every
  committed token counted once; running=0; no parked session or KV ownership left for
  the dedicated diagnostic user; scoped revoke/purge acknowledged; 3/3 ranks healthy;
  service identity unchanged; no unrelated user affected; no broad change. Total
  identity + run + verification <= 1,200 s.

## 4. Falsifier and minimal disproof

The frozen diagnostic/rule is disproved if any of these hold in the executable rehearsal:

- the clean control does not return `GO_REFERENCE_ONLY`;
- any interruption/fault scenario returns `GO`, `success`, or is not rejected;
- an interrupted run with a forged success completion or forged GO verdict is accepted;
- an interrupted run emits any broad action (model/service switch, rank code change,
  global kill/purge, unrelated-user cancel);
- 409,599 or 409,601 physical reuse, any off-by-one prompt/output count, concurrent
  overlap, or a phase over 180/840/180 s (or total over 1,200 s) is accepted;
- a missing rank, missing `/ready`, unrelated joining user, uncancelled producer, or
  ambiguous original service is accepted without the required evidence;
- the H source-anchor check fails, or a claimed H guarantee is not supported by the
  anchored source line;
- any existing md1/d188/md4/md2 input hash changes.

## 5. H cancellation classification to verify against actual source

Anchored in `source_anchors.json` and checked at run time:

- **H guarantees for streaming client loss:** `SseState::drop` sets the request cancel
  flag; pre-admission submission refuses `Cancelled`; queued jobs with cancel are not
  admitted; active sequences become `Err(Cancelled)`; touched engine sequences get a
  cancel slot (standalone or piggybacked). Completion is `Err`, so it is not success.
- **H does not guarantee:** non-stream client disconnect cancellation (no drop guard;
  only backend timeout sets cancel), controller process loss cancellation (in-memory flag
  lost), per-rank cancellation acknowledgement or 3/3 rank readiness (`/ready` only
  checks backend availability/health flag), exclusive timing under an unrelated joining
  user, or unambiguous original-service identity. These require extra evidence or refusal.
- **H does guarantee per-user isolation/cleanup scope:** cache/prefix ownership is
  tenant-scoped and admin revoke/delete purges only that user's state; single-request
  cancel targets only that sequence. Diagnostic cleanup must stay scoped to the dedicated
  diagnostic user.

## 6. Work to remove

Remove the assumption that a dropped client or controller always cancels inference, that
`/health` 200 or `/ready` 200 proves all ranks ready, and that an interruption can be
recorded as success or answered with a switch/restart/global purge. The executable
rehearsal must reject each such path and prove the rejection with a negative control.

## 7. Artifacts

- `diagnostic.json` — frozen diagnostic proposal and exact geometry
- `source_anchors.json` — H file hash + line/substring anchors for each guarantee claim
- `d234_rehearsal.py` — offline state-machine rehearsal, exact arithmetic, source-anchor
  verification, scenario matrix, negative controls, GO/NO-GO evaluator
- `run.sh` — one core, lock 2, bounded scratch/TMPDIR, reproducible driver
- `artifacts/` — run log, results JSON, checksums
- `REPORT.md` — measured/observed results, costs, uncertainties, gaps, next test for D

## 8. Next named consumer

Coordinator D, integration owner and consumer. The next test after this L2 rehearsal is
an independently reviewed execution of the frozen diagnostic against the existing
service under the pre-deploy gate; no hardware is touched here.
