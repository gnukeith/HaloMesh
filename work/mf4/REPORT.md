# mf4 REPORT — one offline Rust contract test for a tool turn and its resumed turn

Assignment F4, correctness lane. Development only. Nothing committed, nothing
deployed, no input edited, no engine, no device, no network, no listener, no
agents, no Cargo.

## Decision

One isolated Rust unit test, delivered as an append-only patch to
src/http.rs of reference-v8/control-plane (input H). The coordinator applies it
to a scratch copy and runs it offline. It is the smallest artifact that drives
the real supported paths for: message parsing, tool history reconstruction,
prefix accounting, reprocessed tokens and the resumed turn, while keeping
transcript readiness, real execution and denial strictly separate, and keeping
queue separate from replay.

## What the test does, phase by phase (all through existing interfaces)

1. Serde ChatRequest from JSON, then resolve_max_tokens, resolve_sampling,
   resolve_format_options, validate_tool_choice, then build_prompt
   (wire.rs:1076). Asserts the canonical transcript shape, that prompt tokens
   equal a plain encode of the canonical string, that the fixture spans at
   least two prefix pages, that the trusted authority builds and contains no
   tool text, and that prefix_boundaries are whole verified pages.
2. Guard policy is computed, never assumed: halomesh_core::armor_decision must
   return 2 for the enforced path, 1 for a per-request opt-out, 0 for a
   cross-user request; armor_final_decision must map a SoftDeny verdict to 0
   and a failed worker to 2 (tenancy.rs:69, tenancy.rs:120).
3. OutputParser over one complete DSML call (wire.rs:1694): exactly one call,
   name and arguments reconstructed, gateway-generated id, ToolCallStart and
   ToolCallsReady events, validate_parsed_calls passes (wire.rs:2089).
4. armor_gate (http.rs:758) with a denying decision-model stub: the gate must
   return Denied, the worker must be consulted exactly once, and no allow may
   ever be observed.
5. Readiness without execution: a transcript carrying the assistant tool call
   but no tool result builds, renders the DSML calls block, and contains no
   tool_result block.
6. Executed transcript: build_prompt reconstructs the tool history, the resumed
   canonical string starts with the turn 1 canonical string byte for byte, the
   tool result is rendered, and the token stream extends the turn 1 stream.
7. Queue, cold turn: submit_async_with_prefix_hints (scheduler.rs:1228) queues
   the whole prompt with no prefix, the backend reports zero replayed tokens,
   and admission planned a non-zero prefill chunk.
8. Prefix accounting: publish_checkpoint (http.rs:554) then acquire_hit
   (http.rs:508). Asserts matched_tokens equals the page-aligned floor of the
   stored length, that page_ids matches the page count, and that the unaligned
   tail is not reusable.
9. Resumed turn: parse_session_request (http.rs:405) binds the session key to
   the authenticated principal and rejects a short id; the resumed submit
   queues the whole prompt while replay is carried separately in the prefix
   attach; replayed and reprocessed token counts are both non-zero and
   reprocessed is at least the tail.
10. The resumed turn is gated again with the same denying worker: no approval
    carries over, and the worker consultation count is exactly two.
11. Malformed relation controls: a tool message without tool_call_id fails
    closed; two tool results supplied in reverse order are reordered to the
    assistant call order; a dangling tool_use_id is kept in arrival order and
    is not rejected.
12. Malformed authority: a user turn carrying a tool_result block with an empty
    tool_use_id yields AmbiguousHistory, and the gate fails closed with that
    error while a permissive worker is never consulted.
13. Stale prefix controls: a different tokenizer fingerprint, another tenant, a
    revoked key and an edited earlier turn all refuse to replay the published
    prefix.

## Findings the test pins down

- Readiness, execution and denial are three different states. The gateway never
  executes a tool: execution is observable only as a client-supplied tool
  message in a later request. A denial happens after the transcript is fully
  built and parsed, so a denied turn is still a ready transcript.
- The tool-result relation is only partly enforced. A missing tool_call_id on a
  tool message fails closed (wire.rs:1093). A dangling tool_use_id is accepted
  and ordered by the default order 0 (wire.rs:1324-1333), so the prompt can
  carry a tool result with no matching assistant call. An empty tool_use_id in
  a user-turn tool_result block fails the authority closed (wire.rs:988-995).
- Software prefix reuse is page aligned. token_len is full_blocks times
  PAGE_TOKENS (prefix.rs:835) and PrefixAttach drops tail_len (http.rs:531-534),
  so up to 127 tokens of a perfectly matching prefix are reprocessed and the
  accounting cannot express partial-page reuse.
- Queue and replay are separate quantities. The queued request carries the
  whole resumed prompt; replay is the page-aligned prefix attach; reprocessed
  tokens are queued minus replayed.
- A permissive worker cannot manufacture approval for a malformed authority:
  the gate short-circuits before run_armor (http.rs:768-788).

## Negative results and limits

- The live-engine accounting branch is not covered. MockBackend reports
  uses_live_prefix_cache false, so the test exercises the software branch
  (http.rs:1338). The live branch (http.rs:1336) is asserted only at the
  policy level.
- The engine-side parked session resume in ffi.rs is out of scope offline: it
  needs the real engine. The resumed turn here is the control-plane resumed
  turn, which is what this crate owns.
- No timing is asserted anywhere. The earlier observation that the CPU guard
  denied 3 of 3 at 12 ms is encoded only as decision semantics (three denials,
  two of which consult the worker and one of which fails closed before any
  worker). No latency is re-measured and none is claimed.
- Nothing here is a speed claim. The test is correctness only.

## Evidence level

Source read plus static verification only. The patch is unverified by a
compiler: this lane has no Cargo, so there is no type check, no borrow check
and no execution. What was actually verified, by running it:

- the patch applies cleanly to a pristine copy of the pinned http.rs;
- the patched file parses and is rustfmt-clean with the crate's rustfmt.toml
  (rustfmt used as a parser and formatter only, no build);
- 29 source anchors the test depends on still exist at the pinned lines;
- the patch touches one file, only appends, and contains no network, listener,
  device, model, published-tokenizer or guard-bypass access.

Evidence level for the behaviour claims is L1 (source-derived) until the
coordinator runs the test; a passing run makes it L3 for the control plane.

## Reproduce

bash work/mf4/verify_source_binding.sh

Runs under flock -x .../cycle/limits/10 taskset -c 10 with ulimit -c 0 and
ulimit -f 16384, PYTHONDONTWRITEBYTECODE=1 and TMPDIR set to work/mf4. It
prints 63 checks and exits 0 only if all pass. It does not compile anything.

## Artifacts (relative to work/mf4/)

PLAN.md, f4_module.rs, f4_transcript_resume.patch, source_anchors.txt,
pinned_inputs.txt, verify_source_binding.sh, verify_output.txt, REQUIREMENTS.md,
REPORT.md, manifest.sha256.

## Handoff to the coordinator

- Apply and run per REQUIREMENTS.md. Do not make a failure pass by allowing the
  guard, by passing an armor decision of 1, or by weakening an assertion.
- If a phase fails, report the phase and what the source actually does; do not
  edit the input.
- Next named consumer: the paired independent review under review policy.
  Nothing here is an approval.
