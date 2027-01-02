# PLAN.md — D267: smallest honest observable reference with the existing client

Assignment D267, critical D engineering, owner `work/d267` only, lock 11, core 11.
[Local workflow details omitted.]
network, services, credentials, machine/target access, upstream execution, or live
testing script. Evidence level L1 source reading + L2 offline synthetic byte/state
simulation only. No model, hardware, parity, speed, or qualification claim.

## 0. Input verification at outset

All named inputs were checked accessible before work; nothing was missing and no
other workspace was opened:

- `Q/d234` manifest OK; `Q/md6` manifest OK; `Q/md7` manifest OK; `Q/d237` manifest
  OK and `supplement.sha256` OK for `tool_return_binding.rs`; `Q/d241` manifest OK.
- `H = review/reference-v8/control-plane`: `src/ffi.rs`, `src/http.rs` readable.
  Exact SSE chunk JSON writers imported by `http.rs` are in `src/wire.rs`; that
  companion source file was read only for those writer definitions and is bound
  in `inputs.sha256` (disclosed gap: it is outside the literal two-file H list).
- `V = review/reference-v8/kernels`: `runtime/src/` readable, including
  `engine.cpp` and `forward.cpp`.
- Common briefs `cycle/compare-v1/{brief.md,wave-c.md}` and `cycle/{brief.md,
  frontier.md,review policy}` read. No pinned input edited.

## 1. Decision and scope

Requested decision: can the existing HTTP/SSE client observation alone serve as
the smallest honest reference observable for the requested reference-eligibility
decision over five items — (1) cold uncached geometry, (2) first reasoning/visible
time, (3) resumed callback, (4) output equality, (5) rank identity — and what
extra evidence must an extra synthetic recorder supply?

Deliverable: an offline source-derived SSE event adapter for synthetic existing H
SSE response shapes. It must not invent IDs (completion ID or tool-call ID); it
must preserve IDs present in bytes and flag missing ones. It must not infer model
identity or rank identity from strings.

## 2. Current path and cost

The existing client sees only HTTP response headers plus SSE bytes shaped by
`H/src/http.rs` (`SseState::new`, `process_events`, `finalize`, `fail`,
`next_bytes`) and the chunk writers imported from `H/src/wire.rs`:

- role chunk queued at stream creation (`http.rs:1615`), `usage:null` when
  `stream_options.include_usage` is true;
- `reasoning_content` and `content` delta chunks (`http.rs:1690-1704`),
  tool-call chunks held until Armor allow (`http.rs:1725-1740`, `1894-1910`);
- one finish chunk with `finish_reason` (`http.rs:1921`), then optional trailing
  usage chunk (`http.rs:1931-1939`), then `data: [DONE]` (`http.rs:1940`);
- keepalive comment frames while idle (`http.rs:2065`); queue flush can coalesce
  multiple frames into one byte chunk (`http.rs:1995-2000`);
- error frame clears queue and emits only the error (`http.rs:1715-1723`);
- `x-halomesh-cached-tokens` is `0` whenever live prefix cache is on
  (`http.rs:1526-1530`), so the header alone is ambiguous;
- stream disconnect/truncation and interruption are observable only as missing
  terminal frames, an error frame, or a partial trailing frame.

The engine callback (`V/runtime/src/forward.cpp:2732-2750`) emits only on rank 0
(`if (!engine.cfg.rank ...)`) and `run_step` rejects any non-rank-0 caller
(`engine.cpp:2028`). `hm_token_event_t` has `seq_id`, `token_id`, `index`,
`flags`, `step_id`, `text`, `text_len`, `slot_index` — no rank. H's
`batch_token_callback` subtracts a per-sequence `emitted_base` for parked resume
(`ffi.rs:1806-1815`), and `ActiveSeq` resumes parked sequences with
`emitted_base = parked.emitted_total` (`ffi.rs:3499-3513`). None of `emitted_base`,
`seq_id`, `step_id`, callback `index`, rank, physical restore rows, executed rows,
token IDs, logits/decision vectors, or engine/server timestamps appear in SSE.

## 3. Hypothesis vs rival

H1: The existing SSE stream + response headers + client monotonic receipt times is
the smallest honest client-observable reference; it can produce a strict client
receipt (framing/terminal/visible text/count claims/client-local first receipt
times) and partial delivered-text equality, but it cannot attest rank identity,
resumed callback, physical/executed geometry, engine/server emission times, or
token-level output equality. Therefore the full requested decision must be denied
from SSE alone, even on a clean stream, with explicit absence reasons.

Rival H2: A clean SSE stream with usage counts, finish_reason, and DONE is enough
to attest the requested decision, or service health `/ready` is enough when the
stream is absent. If H2 holds, an SSE-only receipt must return eligible/GO on the
clean case or on health-only evidence.

## 4. Falsifier (minimal disproof)

The adapter and H1 are disproved if any of these hold:

- F1 a clean complete H-shape stream yields an eligible/GO decision without rank,
  resumed-callback, physical-geometry, engine-time, or token-equality evidence;
- F2 a clean stream with UTF-8 characters and SSE delimiters split across byte
  chunks, partial frames, coalesced/queued frames, keepalives, or trailing usage
  is misparsed, loses text/counts, or changes receipt;
- F3 disconnect, interruption error frame, missing visible output, length
  truncation, count error, missing ID, malformed JSON/UTF-8, or frames after DONE
  is accepted or misclassified;
- F4 service health (`/health` + `/ready` only) is accepted as evidence;
- F5 the adapter invents a completion/tool-call ID or infers rank/model identity
  from strings;
- F6 an extra synthetic recorder clean pair fails to attest all five items or a
  missing rank / interrupted callback / mismatched output / geometry error is
  accepted by it.

## 5. Exactness and negative controls

- Mock bytes are deterministic synthetic H-shape SSE frames only; all IDs are
  fixture literals clearly marked synthetic and are preserved, never generated.
- UTF-8 split controls cut inside multi-byte characters and inside `data: `,
  `\n\n`, and `[DONE]`; byte-by-byte and partial-chunk feeds must produce the same
  receipt text/counts as whole-chunk feed (except synthetic receipt timestamps).
- Count errors cover missing usage when requested, duplicate usage, usage before
  finish, cached > prompt, total mismatch, completion zero with visible output,
  and malformed usage fields.
- Negative controls include missing completion ID (must not invent), protocol
  malformed JSON, missing role/finish, frames after DONE, error frame
  interruption, truncated EOF, reasoning-only missing visible, length truncation,
  health-only denial, and output text mismatch.
- Extra synthetic recorder is compared per attestation item and must deny missing
  rank, missing/invalid resumed callback base, geometry mismatch, output mismatch,
  and interruption. It is explicitly `synthetic_only`, `authorized: false`, L2.

## 6. Conditional end-to-end opportunity and counterargument

If the adapter is correct and discriminating, coordinator D gets the exact
smallest honest client receipt and a source-bound list of what SSE can/cannot
attest, plus the minimal extra recorder fields needed for the requested decision.
Counterargument: passing synthetic fixtures only proves software parsing and rule
consistency, not real network chunking, real client behavior, or engine parity.
Mitigation: no hardware/live claim, all evidence L2, every receipt carries
`claims.synthetic_only=true`, `claims.authorized=false`, `claims.qualified=false`.

## 7. Integration and named next test

Artifacts: `sse_client_adapter.py`, `d267_selfcheck.py`, `run.sh`,
`inputs.sha256`, `PLAN.md`, `REPORT.md`, `out/receipts.json`, `out/summary.txt`.

Command: `bash work/d267/run.sh` under lock 11 / core 11 with `ulimit -c 0 -f
16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/d267/out`.

Named next test for coordinator D: take one authorized real client SSE capture
(role/reasoning/content/tool/finish/usage/DONE + headers) and one authorized extra
recorder capture with rank, callback index/emitted_base/step_id, physical/executed
rows, and token/decision identities in one monotonic domain; run the adapter and
require the receipt to keep the same partial/absent reasons until the extra
recorder fields are present, then compare token-level equality and rank identity.
Until then the existing client alone must not authorize reference eligibility.
