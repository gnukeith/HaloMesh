# D77 plan — protocol compatibility and provenance repair

## Current path / cost
- Offline caller: `work/d77/workload_eval.py` (copy of cycle/d64, sha256
  `562fa5a1188d1d0779e34e3543c5fff12994ed9875f65391dd85e2cb43fe6089`).
- F03 findings: session labels are invalid 32-hex wire ids; frame `id/object/created/model`
  are ignored; tool `id/type` are ignored; synthetic prompt positions and mock timing are
  not separated from native v3d facts.
- Cost is CPU-only test time; no model or hardware path is touched.

## Work to remove / repair
- Decouple logical case labels (kept in results/reports) from per-run 32-hex wire session ids.
- Require and cross-check v3d completion envelope on every non-error v3d frame; reject
  missing, foreign/mixed, model-mismatched, malformed, or replayed completion identities.
- Require non-empty tool call id and `type == "function"` on the v3d tool-start frame;
  allow v3d args fragments without id/type; reject duplicate/conflicting ids; stop inventing
  fallback tool_call_id values in follow-up history.
- Label synthetic tokenizer/framing positions and explicit-token_ticks-only timing in
  report metadata/limitations; do not claim native prompt counts or timestamps v3d does not emit.
- Delete no prior test; adapt raw fixtures mechanically to carry the now-required v3d envelope.

## Assumptions (verified against reference-wave8/control-plane)
- `session.rs:43-56` accepts exactly 32 hex chars; `http.rs:411-431` rejects invalid/duplicate
  headers; valid session key parks for continuation (`SessionRequest.park_on_finish=true`).
- `http.rs:446-452,1474-1478` creates one `chatcmpl-` + 24 lowercase hex id per request and
  echoes request.model in `ChunkMeta`.
- `wire.rs:2124-2237` puts id/object=`chat.completion.chunk`/created/model on role, delta,
  tool-start, tool-args, finish, and usage chunks; error frames (`wire.rs:2243`) have only
  `error`. `tool_start_chunk` has `id` and `type:"function"`; `tool_args_chunk` has neither.
- v3d emits no token_ticks or queue/engine timing fields. Its prompt framing uses
  `wire.rs:1076-1615` + HfTokenizer, unlike the harness synthetic tokenizer/framing.
- A client cannot cryptographically bind a server-generated completion id to a request;
  uniqueness is enforced within a transport/run and across return-chain turns.

## Conditional end-to-end opportunity and counterargument
- Opportunity: with valid 32-hex wire sessions, v3d accepts requests and can park/resume a
  multi-turn tool-return chain on the same session key while separate harness runs do not
  collide on parked session state.
- Counterargument: identity checks alone do not prove token timing (no wire timestamps), do
  not fix v3d's real tokenizer count, and cannot detect a replay across separate harness runs
  against a server that reuses a completion id. Those remain unqualified and documented.

## Minimal disproof
- Red fixture (`test_d77_protocol.py`) against the unmodified d64 copy must fail on:
  wire session capture, missing/mixed/foreign/replayed identity, bad tool id/type, missing
  provenance flags. After the focused patch the same fixture and all prior non-socket tests
  pass on one CPU (`taskset -c 4`).

## Exactness / validation
- Exact checks: 32-hex regex, frame envelope equality, one completion id per response,
  distinct ids across requests in a run/chain, exact tool id/type checks, no fabricated ids.
- No listener/HTTP/socket tests run here (omitted and reported for coordinator). Two prior
  loopback tests are adapted for v3d header/model expectations but not executed here.
- Independent validation: `unittest` run with audit-safe selection on core 4; red baseline
  and green after patch; report exact commands and checksums.

## Future isolated hardware protocol
- Coordinator may run the omitted loopback tests and then an isolated gateway smoke test on
  approved dev hardware using mocked backend only: verify 32-hex header accepted, real SSE
  envelope fields match, and multi-turn same-wire-session continuation; no model weights,
  no target deployment, no live inference in this task.

## Retention and fallback
- Retain `work/d77` patch, PLAN, REPORT, independent fixture, and adapted test copy.
  Fallback is the untouched read-only d64 copy; revert `work/d77` only. No global changes.
