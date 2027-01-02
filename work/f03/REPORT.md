# REPORT.md — F03 blind review of the d64 offline workload benchmark

Role: independent reviewer, lane `work/f03`, assigned core CPU 10. Read-only. No target, no
agents, no approvals, no HTTP, no sockets, no execution of generated output.

## 1. Bottom line

The harness is careful and mostly fails closed on the things it *can* see. Its rolling-10 s floor
is exact — I could not break it with two independent oracles. Its own `LIMITATIONS` list is
honest about most of what it cannot do.

But four of the six qualifications I was asked to challenge do **not** hold as stated, and one of
them is fatal for the real gateway: **every session id the harness generates is rejected by v3d**,
so the harness's real-transport path cannot run against the gateway it is written for. The
offline (mock) path never notices, because the mock bypasses the HTTP client entirely.

Nothing here is a hardware or engine result. This is an L1/L2 review of a measurement harness.

## 2. Inputs, command, artifacts

| Item | Value |
|---|---|
| Implementation | `.../review/cycle/d64/workload_eval.py` sha256 `562fa5a1188d1d0779e34e3543c5fff12994ed9875f65391dd85e2cb43fe6089` (matches assignment) |
| Its tests | `.../d64/test_workload_eval.py` sha256 `590d9040d977c9de21607b76dde221eaa379511ba71edd7160434f42e2e4fd9c` |
| Gateway reference | `.../review/reference-wave8/control-plane` (v3d) |
| My probe | `work/f03/probe_f03.py` sha256 `ce6bf8a62516a32bcbe7464b94980429ed233190da339dfc33b7edc7810c3d19` |
| My results | `work/f03/probe_results.json` sha256 `a589c5e1ce0719f7745d1c1c542da35b9fbede04a2c1428d93291dbe03bd1227` |
| Plan | `work/f03/PLAN.md` |

Command (one job, assigned core, bytecode writing disabled so the read-only input is untouched):

    PYTHONDONTWRITEBYTECODE=1 taskset -c 10 python3 -u work/f03/probe_f03.py

Both d64 inputs were re-hashed after the run and are unchanged; no `__pycache__` was created in
the input directory. The probe installs a `sys.addaudithook` that raises on any `socket.*`,
`subprocess.*`, `urllib.*`, `http.client.*` event and on any file write outside `work/f03/`.
It never constructs `HttpTransport` and never calls `main()`.

## 3. Verdict per assigned qualification

| # | Qualification asked | Verdict |
|---|---|---|
| 1 | One completion per request | **Not enforced.** Response identity is never read. |
| 2 | Correct channel timing | **Not enforced.** Tick labels are never tied to the frame that carries them, and ticks may be detached from delivery entirely. |
| 3 | Contiguous stream delivery | **Not enforced for tolerant workloads.** Dropped, duplicated and stalled frames still pass. |
| 4 | Complete tasks and tools | **Mostly holds.** Name, schema and exact arguments are checked. Tool-call `id` and `type` are not. |
| 5 | Per-session windows | **Holds.** Exact floor, starvation detected, ineligible spans fail closed. |
| 6 | Genuine long-prompt alignment | **Does not hold.** The 409,600 figure is a synthetic count that the mock echoes back; it cannot pass on the real gateway. |

## 4. Findings

### F1 — Every session id the harness sends is invalid for v3d (blocking)

v3d parses the session header strictly. `session.rs:43` `parse_session_id` accepts only a
32-character hexadecimal string, and `http.rs:411-431` turns anything else into
`400 Bad Request` ("must be exactly 32 hexadecimal characters"). The header is optional; it is
only rejected when present.

The harness always sends it. `run_case` passes a non-empty `session_id` on every turn, and
`HttpTransport.post_stream` sets `x-halomesh-session-id` whenever `session_id` is truthy. The
ids it generates are things like `solo-unfamiliar_code-st0-v0` and `scale-s8-st3-math-v0`.

Probe P7: 28 of 28 generated ids (12 solo, 15 scale, 1 default) fail the v3d rule. The default id
used when no session id is supplied is `natural_prose-s0-v0`, which also fails.

The mock never catches this because `ScriptedTransport` replaces the HTTP client wholesale. So the
offline benchmark reports a green `all_pass` for a request shape the gateway would refuse.

### F2 — "One completion per request" is not verified at all

`analyze_raw` reads exactly six top-level payload keys: `choices`, `error`,
`halomesh_timings`, `timings`, `token_ticks`, `usage` (probe P4, AST scan of the function).
It never reads `id`, `object`, `created` or `model`.

v3d does emit them on every chunk (`wire.rs:2129` role chunk, `wire.rs:2204` finish chunk), and
the id is a fresh per-request value (`http.rs:1474` `id: completion_id()`). The harness ignores
all of it, and the request carries no client-generated correlation id for the server to echo.

Probe P4 consequences, all confirmed by running the harness:
- Forging `id`, `model`, `created` and `object` on every chunk of an otherwise valid stream
  changes nothing: `status = PASS`, `exact_token_timing = True`.
- Replaying one identical raw response to two separate requests passes both times.

So the harness cannot tell "one completion per request" from "the same completion replayed", and it
cannot tell a response that belongs to another request. A duplicated *second* completion inside one
stream would be caught (duplicate `finish_reason`), but a substituted one is not.

### F3 — Channel timing is asserted by the server, not verified

The only per-tick checks are in `analyze_raw`: type, channel in `{reasoning, visible, tool}`,
globally monotone, not before offer/start, and `tick_ns <= arrival of the frame that carries it`.
Nothing ties a tick to the content of the frame that carries it, and nothing requires a tick to be
delivered near the content it claims to time.

Probe P2 — swap which frame carries which tick labels (reasoning frames carry visible-labelled
ticks and vice versa, counts still matching `usage`): `status = PASS`, `exact_token_timing =
True`, identical metrics to the control. The existing regression test
(`test_channel_tick_mismatch_rejected_and_visible_control_passes`) only relabels *all* ticks, which
the channel-presence check does catch. Per-frame attribution is not checked.

Probe P2b — put every tick on the first frame, 1 µs apart, and deliver the content 50 s later:
`status = PASS`, `exact_token_timing = True`, `first_token_tick_ms = 1.0`,
`first_visible_ms = 52000.0`, `decode_tok_s = 1_000_000`. The harness qualifies a stream whose
reported decode rate and time-to-first-token are fabrications. The only thing that objects is the
rolling-10 s floor, and only when the span is at least 10 s.

The harness's own `LIMITATIONS` says token timings "require explicit token_ticks on the same
monotonic clock". That is the right caveat, but it understates the problem: even when the ticks are
present and on the right clock, the harness does not check that they describe the tokens it
received.

### F4 — Contiguous delivery is only checked where the answer is exact

Event timestamps must be monotone and inside the stream bounds, and a truncated SSE frame is an
error. But there is no per-fragment expectation, so for a tolerant workload a lost or repeated
frame is invisible.

Probe P3 on `natural_prose` (a lexical validator): 10 of 11 single-frame drops still return
`PASS`; duplicating a frame returns `PASS`; inserting a 30 s stall mid-stream returns `PASS`
with `exact_token_timing = True`.

This is not a defect in the exact-match workloads — dropping a hunk in `multi_hunk_edits` does
fail. It is a scope limit: "contiguous stream delivery" holds only where the final text is
compared byte-for-byte.

### F5 — Tool validation is strict on substance, silent on identity

`_one_exact_tool` (`workload_eval.py:2391`) requires no visible text, exactly one call, the
right name, schema-valid arguments and type-strict argument equality. `_classify` additionally
requires `finish_reason == "tool_calls"`. That part is solid.

Probe P11: a tool call with no `id`, with an empty `id`, or with no `type` field all return
`PASS` with the call counted as validated. v3d always emits both (`wire.rs:2179`
`tool_start_chunk` takes `id` and writes `"type": "function"`), so this is not a live failure
today — but it means the harness would accept a server that drops them, and in the multi-turn
workflow the harness then silently invents `call_<n>` as the `tool_call_id` it sends back.

### F6 — Per-session windows hold, and I could not break the floor

Probe P1: `worst_window` matches an independent candidate-set oracle and an independent dense
scan on 400 randomized cases (including duplicate timestamps and boundary ticks): 0 mismatches.
Probe P10: a uniform 20 ms train over 20 s reports exactly 500 tokens in the worst 10 s window and
passes; two 400-token bursts 30 s apart report 0 and fail.
Probe P8: a starved stream in a two-session suite drives `all_passed_400_in_10s` to `False` and
`min_rolling_10s_tok_s` to `None`. Ineligible spans (`< 10 s`) fail closed rather than
defaulting to a pass.

One reporting asymmetry worth knowing: the per-session floor is measured over
`[first tick, session end)`, which includes inter-turn gaps, while `_common_overlap` measures
the intersection of all sessions. The two numbers can disagree, and the suite gate requires both.

### F7 — The long-prompt alignment is circular and cannot pass on v3d

The client predicts the server's `prompt_tokens` with its own synthetic tokenizer
(`hm-synth-regex-v1`, `workload_eval.py:854`) and its own invented framing
(`hm-native-chat-framing-v1`). `_verify_long_turn` (`workload_eval.py:2971`) then requires
`usage.prompt_tokens` to equal that prediction exactly.

In mock mode this is a tautology: `mock_raws_for_case` sets the reported prompt tokens from the
client's own expectation (`workload_eval.py:2793`, `prompt_base = case["prompt_tokens"]`).
Probe P5 confirms the mock echoes `409600` and passes; changing the reported value by one makes it
fail with `PROMPT_TOKEN_MISMATCH`. So the check is live, but it only ever tests the mock against
itself.

On the real gateway it is guaranteed to fail, because v3d counts the prompt with the real
HuggingFace tokenizer (`tokenizer.rs:39` `HfTokenizer`, `http.rs:1107`
`prompt_tokens = prompt_len`).

Probe P6 quantifies the gap using v3d's own parity fixture
(`tests/fixtures/tokenizer_parity.json`, 500 real string-to-id rows): the synthetic count matches
the real count on only 85 of 500 strings; the median real/synthetic ratio is 0.75 and the range is
0.09 to 38. On the special-token row `<|begin_of_sentence|>hello<|end_of_sentence|>` the
synthetic count is 19 against a real 3. The long history is deliberately numeric-heavy
(`#{n}`, `at step 12345`, `delta=123.4`), and the fixture's numeric row
`0 1 10 123 9999 12345 123456789 3.14159 -42 1e-9` counts 25 synthetic against 29 real.

So "exactly 409,600 native positions" is a statement about `hm-synth-regex-v1`, not about the
model. The harness's `LIMITATIONS` says the tokenizer adapter must be replaced before qualifying a
real prompt count; the finding is that until then the long-prompt qualification is not merely
unproven but unprovable on the target.

### F8 — The offline report cannot show the rolling floor at all

Probe P9 runs the harness's own default mock plan end to end (no network). The report says
`all_pass = True` for S=1/2/4/8, and for every concurrency level
`eligible_streams = 0`, `min_rolling_10s_tok_s = None`, `all_passed_400_in_10s = False`.
The mock's short answers finish under 10 s, so no session is even eligible. The harness declares
this in `LIMITATIONS`; the point is that the headline "all pass" and the 400-token floor are
mutually exclusive in the offline report.

Two related exclusions in the same run: `cached_tokens` is `0` for every solo turn, so the
warm-prefix path is never exercised; and the S=8 roster deliberately excludes
`repetitive_edits_isolated`.

### F9 — Tool continuation assumes zero external tool time

`external_after_ms` is only ever read with a default of 0 (`workload_eval.py:2796`, `:3042`,
`:3078`, `:3092`); no fixture sets it. Probe P12 on `multi_turn_workflow`: all three follow-up
turns report `prior_external_configured_ms = 0`. The tool results are canned strings in the
fixture and are never executed. So the reported follow-up delay measures the model's turnaround on
an instant tool, not "actual tool continuation". In the same mock run the delays are
1266.3 / 516.3 / 345.7 ms — two of three are above 500 ms, and they are schedule constants, not
measurements.

## 5. Comparison with the actual v3d client fields

| Harness assumption | v3d reality | Effect |
|---|---|---|
| `token_ticks` array per chunk | Not present anywhere in the gateway | Exact token timing, ITL, silence, rolling-10 s and channel ticks are **unobservable on the real wire**. The harness correctly reports "unavailable" rather than imputing. |
| `halomesh_timings` / `timings` / `x-halomesh-queue-ms` / `x-halomesh-engine-ms` | None present | Queue vs engine split unobservable (declared in `LIMITATIONS`). |
| `x-halomesh-session-id` with an arbitrary string | `session.rs:43` + `http.rs:411-431` require 32 hex chars, else 400 | **Blocking** (F1). |
| Response `id`/`model`/`created`/`object` | Emitted on every chunk (`wire.rs:2129`, `:2204`) | Available but unused (F2). |
| `choices[0].index`, `finish_reason`, `[DONE]` | Emitted (`wire.rs:2136`, `:2204`; `http.rs:1959`) | Matches. |
| `reasoning_content` delta | Emitted (`wire.rs:2172`) | Matches. |
| Tool call start/args chunks with `index` | Emitted (`wire.rs:2183`, `:2194`) | Matches. |
| `usage` with `prompt_tokens_details.cached_tokens`, `completion_tokens_details.reasoning_tokens`, `total_tokens` | Emitted (`wire.rs:2232`, `:2233`) | Matches. |
| `"usage": null` on every non-usage chunk when `include_usage` is set | Emitted (`wire.rs:2145`, `:2166`, `:2210`) | Handled: the harness uses `is not None`, so no false "duplicate usage". |
| `thinking_mode` of `"chat"`/`"thinking"` | Accepted (`wire.rs:116`, validated at `:304-310`) | Matches. |
| `seed`, `temperature`, `max_tokens`, `tools`, `stream_options.include_usage` | All present on `ChatRequest` (`wire.rs:82-128`) | Matches. Unknown fields are ignored (no `deny_unknown_fields`). |
| Finish order: finish chunk, usage chunk, `[DONE]` | `http.rs:1940`, `:1950`, `:1959` | Matches the harness's ordering assumptions. |
| `finish_reason == "tool_calls"` when tool calls exist | `http.rs:836` `finish_reason_for` | Matches. |
| `x-halomesh-cached-tokens` response header | Emitted (`http.rs:1519`) | Available; the harness reads only the two queue/engine headers, so it ignores it. |

## 6. What remains unobservable

These cannot be settled by this harness or by my probes, and I am not claiming anything about them:

1. **Any real token timing.** v3d emits no per-token timestamps. Decode tok/s, ITL p50/p95/p99,
   silence, per-channel tick counts and the rolling-10 s floor cannot be measured on the real wire
   at all, by this harness or any other client, until the gateway emits client-anchored token
   events.
2. **Queue vs engine split**, for the same reason.
3. **The real token count of the long fixture.** The exact DeepSeek-V4.1 count for the generated
   409,600-position history is unknown to me; I only have the fixture-wide divergence band
   (median ratio 0.75, range 0.09-38) from v3d's own parity file.
4. **Real v3d framing token counts.** The harness's `_FRAME_IDS` scheme is invented; I did not
   reconstruct the gateway's rendered template token-for-token, so I cannot say by how much the
   framing alone shifts the position count.
5. **Whether the harness's `max_tokens` values fit the deployed `max_tokens_limit`**
   (`wire.rs:230` rejects over-limit requests). That depends on deployment configuration I was
   not given.
6. **Real concurrency behaviour.** `run_concurrent` uses a barrier, but `ScriptedTransport`
   returns pre-baked streams instantly, so the "common overlap" is a replay of a fixed schedule
   built from `MOCK_SCALE_RATES`. Nothing about real contention, starvation or scheduling is
   measured. The harness declares this.
7. **SSE byte-framing behaviour.** The mock bypasses `SseDecoder` entirely, so the decoder's
   byte-split, CRLF and comment handling is only covered by the harness's own loopback HTTP test,
   which I did not run (no HTTP permitted here).
8. **Whether `prompt_tokens` is checked for ordinary (non-long) workloads.** It is not: the
   mismatch path only runs when a long fixture is attached. So ordinary cases will run on real
   hardware, but they also prove nothing about prompt length.
9. **Cold vs warm prefix TTFT.** `cached_tokens` is always 0 in the mock; the harness has no
   warm-prefix arm, so the "cold / warm / queued" distinction in the shared goals is not measured.
10. **Genuine task success.** Tool results are fixture strings and are never executed, so no
    end-to-end task is verified — only the model's calls and final text against a contract.

## 7. Limitations of this review

- I read `workload_eval.py` end to end, re-reading in narrower ranges wherever a batched read was
  truncated by the tool output cap, and I read the relevant gateway files. I did not read every one
  of the ~90 tests in `test_workload_eval.py`; I used its test names to avoid duplicating coverage
  and read the two most relevant bodies.
- I did not read any other reviewer's opinion, per instruction.
- My probes use synthetic streams. They demonstrate that the qualification accepts wrong input;
  they do not demonstrate that any real server produces such input.
- P8's "fast" control landed at 399 tokens in its worst window because of my own fragment spacing,
  not because of the harness. The positive control for the floor is P10, which passes at 500.
- I made no change to any input. Both d64 files re-hash to their original values.

## 8. Recommendation (not an approval)

Do not treat the offline benchmark as qualifying any of: one completion per request, channel
timing, contiguous delivery, or long-prompt alignment. Fix the session-id format first (it is a
one-line change and it is blocking). After that, the highest-value fixes are: read and check the
response `id`/`model` on every chunk and require one distinct id per request; require each
frame's ticks to match that frame's channel and to bracket that frame's content; and either adopt
the gateway's real tokenizer/framing or drop the exact-position claim.
