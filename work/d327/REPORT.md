# REPORT.md · D327 Validate installed Spellbreak streaming measurement

Assignment D327, critical D engineering, owner `work/d327` only, lock 2, core 2.
[Local workflow details omitted.]
network, sockets or listeners, credentials, real prompts, model payloads, services, or
hardware were used. Evidence is L1 source reading plus L2 offline synthetic byte/state
simulation. Nothing here is a performance, parity, hardware, or qualification claim.

## 1. Result

Exit 0. 94/94 D327 checks passed (including the original `test_meter.py` suite at
its own 67 negative checks, 512 exact interval inversions, and timing controls). No
pinned input was modified.

The exact H server does **not** stream the shape the meter accepts unless the request
asks for `stream_options.include_usage: true`. With that field present, exact H short
non-thinking greedy streams with `stop`, `completion_tokens >= 2`, cold cache and
`prompt_tokens == 131072` are accepted; the meter's TTFT, decode and total bounds contain
the scripted producer intervals, and rate screening withholds every short or coarsely
quantized decode interval. Short `length` finishes (`completion_tokens != 8192`), single
token streams, no-visible EOS-first streams, cached claims, short prompts and wrong
model strings are rejected by the meter's protocol rules. Exact H readiness reports
`status: "ready"` when the backend is available even if audio or armor is unavailable,
while `client.ready()` rejects that response because it requires all three booleans.

Smallest justified additive change: in the streamed request body add
`"stream_options":{"include_usage":true}` (and keep the model string equal to the meter
constant). No H server change is needed. Conditional on a text-only solo run on a host
where `HALOMESH_AUDIO_LIB` or `HALOMESH_ARMOR_LIB` is unset, the smallest client
readiness fix is to gate this stream on `status == "ready"` and `backend is True`,
record `armor` and `audio` as observed booleans, and keep armor/audio requirements for
tool and audio calls. No timestamp, parser, or bound change is justified for supported
streams; short length and single-token streams are protocol limits, not measurement
bugs.

## 2. Command and observed cost

    bash work/d327/run.sh

`run.sh` verifies `inputs.sha256`, sets `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/d327/out`, and executes:

    flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/2 \
      taskset -c 2 python3 -B d327_witness.py

Observed final run: exit 0, **94/94 checks passed**, wall 0.22 s, user 0.21 s, sys 0.00 s,
peak RSS 34,264 KiB, 0 socket messages sent or received, output `out/cases.json` and
`out/summary.txt` (full per-case statuses). One core, one job, no compiler, no network,
no socket, no model.

## 3. Inputs, verification, hashes

All named inputs were checked accessible at outset. `sha256sum -c --quiet
manifest.sha256` passed for `Q/solo-observer`, `Q/d267`, `Q/md10`, and `Q/md6`; `H/src`
and `V/runtime/src` were readable. No missing input. Full pinned input list is in
`inputs.sha256`; key hashes:

| Input | SHA-256 |
|---|---|
| `solo-observer/meter.py` | `fdd41c3c585eb14d396620ca86238f68b01870b5d1042e2eeb34bff25c855de6` |
| `solo-observer/client.py` | `5fb22663b9c9a535dee907e3c1ada2849aaa83d23406bd0a7d6d2ec42989ed71` |
| `solo-observer/issuer.py` | `11537eb8f268769c29d73f6088327087e6ab367f580dda693b2b3c04646f08ce` |
| `solo-observer/reduce.py` | `7acd20b9f50e3468ef71d85fa5f9dc0c5262365265029f6f2922c05d5fe415f0` |
| `solo-observer/test_meter.py` | `c475b34ee3301ca313d6fa99d43fffd4acabf51c39390dc7078f25bb0a0ab277` |
| `H/src/http.rs` | `b9468ac03306d43c3669cbf1acee2e4ec00942b0ff9321dcce17e9f05b6330f2` |
| `H/src/wire.rs` | `6f5e14bd85e1d1b4ade843b7b69cb062f13dca45a99cd350d54400ec758d37f9` |
| `H/src/ffi.rs` | `f4f334933201e6c261fdf951282232e2d1381b189e49fce6bee4462a5baaa334` |
| `H/src/metrics.rs` | `fc7f5ac5177c12d7c647dcd5a8d4496d4014977d449bf5f599321abbd8dd882d` |
| `H/src/main.rs` | `7c8e6f9fcdda7b7255e023883178dca40a63ece6180968f4ac0d0924054d3c89` |
| `H/src/keys.rs` | `0b80be8498f2ece2365ec38f5085fc957e8163ce8525b8ffb55a4e57ffa6d138` |
| `V/runtime/src/forward.cpp` | `49c99a732e3fc027f06b29b3f3ef09ea1f3099652b137bc9bc00fff9d03dd718` |
| `V/runtime/src/engine.cpp` | `eb9c89ef5e40ffde99cbb50b4823812b1f2629c07af6baf882927bf2a618c5b8` |

Local import binding: `work/d327/local/solo-observer/{meter.py,client.py,test_meter.py}`
and `work/d327/lab/solo-200/{issuer.py,reduce.py}` are byte-identical copies of the
pinned inputs (checked at witness start). They satisfy the hardcoded relative paths in
`meter.py` and `test_meter.py` without editing any pinned file. `work/d327/inputs.sha256`
points only at the pinned source inputs.

## 4. Exact H server streaming output for short non-thinking greedy streams

Source anchors (H = `review/reference-v8/control-plane`, V = `review/reference-v8/kernels`):

- Request/stream wiring: `stream` selects SSE at `H/src/http.rs:1407-1525`;
  `include_usage` is read only from `request.stream_options.include_usage`
  (`H/src/http.rs:1191-1195`, `H/src/wire.rs:132-133`).
- Non-thinking selection: `resolve_format_options` returns thinking false for
  `thinking_mode:"chat"`, `thinking:false`, or `enable_thinking:false`
  (`H/src/wire.rs:258-343`). Greedy uses `resolve_sampling` (`H/src/wire.rs:236-255`).
- Prompt build and parser mode: non-thinking and prompt not opening `<think>` selects
  `OutputParser::Mode::Content` (`H/src/wire.rs:1721-1729`). In content mode the parser
  holds trailing newlines (up to two) and DSML marker prefixes until more text or
  `finish` (`H/src/wire.rs:1850-1883`). Empty emitted text is skipped in `SseState`
  (`H/src/http.rs:1680-1704`, `1765-1787`).
- Exact frame writers (`H/src/wire.rs:2129-2248`):
  - role frame first, queued in `SseState::new` (`H/src/http.rs:1615`):
    `choices:[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]`,
    plus `"usage":null` only when `include_usage` is true;
  - content/reasoning/tool delta frames: `choices:[{"index":0,"delta":{...},"finish_reason":null}]`,
    plus `"usage":null` only when `include_usage` is true;
  - finish frame: `choices:[{"index":0,"delta":{},"finish_reason":reason}]`, plus
    `"usage":null` only when `include_usage` is true;
  - usage frame only when `include_usage` is true:
    `choices:[]`, usage fields `prompt_tokens`, `completion_tokens`, `total_tokens`,
    `prompt_tokens_details.cached_tokens` (clamped to prompt), and
    `completion_tokens_details.reasoning_tokens` (`H/src/http.rs:1922-1939`);
  - `data: [DONE]\n\n` always last (`H/src/http.rs:1940`);
  - `: keepalive\n\n` while waiting (`H/src/http.rs:2065`);
  - error frame `data: {"error":{"message":...,"type":...,"code":...}}\n\n`, clearing
    the queue (`H/src/http.rs:1715-1723`, `H/src/wire.rs:2243-2248`).
- Finish reason: `tool_calls` if any parsed tool call, else `length` when backend
  finish reason is Length, else `stop` (`H/src/http.rs:836-843`). `completion_tokens`
  is `result.output_tokens.max(1)` (`H/src/http.rs:1922`). The EOS token is delivered as
  a token event with empty text and still counted by the batch callback and ring
  (`V/runtime/src/forward.cpp:2731-2754`, `H/src/ffi.rs:1793-1855`).
- Finalize queue: finish, optional usage, and `[DONE]` are pushed together and
  `flush_queue` concatenates queued frames into one byte chunk (`H/src/http.rs:1920-1940`,
  `1987-1994`). Tool start/args chunks are also queued in finalize and share that chunk.
- Without `stream_options.include_usage:true`, exact H omits `"usage"` from every frame
  and emits no usage frame; only deltas, finish, then `[DONE]` appear.

A short non-thinking greedy stream limited by `max_tokens` therefore normally ends with
`finish_reason:"length"`; an early EOS ends with `"stop"` and one fewer visible delta
than completion tokens (EOS has empty text). EOS at the first token yields no visible
delta, `completion_tokens:1` after the `.max(1)` clamp, and no decode throughput sample.

## 5. Meter behavior on exact H shapes: expected vs observed

| Group | Expected | Observed |
|---|---|---|
| H shape controls | role/delta/finish include `usage:null` only with include_usage; usage frame choices `[]`; DONE/keepalive prefixes exact; error frame fields exact | all exact |
| Original `test_meter.py` from local copies | exit clean, all checks | `meter pass 67 negative checks, 512 exact interval inversions, sparse and tool channel controls`; `timing gates pass` |
| Valid exact H stop n=401, 20 ms decode | accepted, bounds contain 2 s TTFT / 20 ms decode / 2021 ms total, rate withheld short_interval | accepted, 400 visible events, bounds `[2000000000,2000999999]`, `[20000000,20000000]`, `[2021,2021]` ms, withheld `["short_interval"]` |
| Valid short stop n=2, 20 ms decode | accepted, bounds contain true values, rate withheld | accepted, bounds contain 20 ms and 2 s, withheld `["short_interval"]` |
| Valid short stop n=2, 11 s decode | rate screenable | `screen_rate_milli_floor:90`, `rate_withheld:[]`, decode bounds `[10989010990,11111111111]` contain 11 s |
| Valid short stop n=2, 101 ns decode | rate withheld short and burst | bounds `[101,101]`, withheld `["short_interval","possible_burst"]` |
| Valid short stop n=2, 101 s decode | rate withheld coarse | decode bounds `[100000000001,111111111111]`, withheld `["coarse_quantization"]` |
| Length n=8192 (reserve) | accepted | accepted with finish `length`, bounds contain 5 s |
| Byte-by-byte fragmented stream | accepted | accepted, bounds contain 20 ms; all reads monotonic |
| Keepalive before visible | accepted, keepalive counted | accepted, `keepalives:1` |
| Reasoning-first stream (thinking shape) | reasoning and visible channels tracked separately | reasoning first 2002200000 ns, visible first 2022200000 ns |
| Tool delta stream (H finalize coalescing) | tool finish accepted, validated action and arguments present | accepted finish `tool_calls`; all tool/finish/usage/DONE timestamps equal due H coalescing; `validated_action_complete_ns == validated_action.first_ns` |
| Split final frames | accepted | accepted, done > headers |
| H include_usage false (body `{}`) | rejected | rejected `ValueError('sample outside protocol')` on first frame |
| H include_usage true request field | accepted | accepted output 2 |
| Short length finish n=2 | rejected by reserve rule | rejected `ValueError` |
| Single-token length n=1 | rejected | rejected `ValueError` |
| EOS-first / zero content clamp to 1 | rejected | rejected `ValueError` |
| Cached tokens > 0 | rejected | rejected `ValueError` |
| Short prompt 131071 via client.solo | rejected by default positions | rejected `ValueError`; parameterized `single(..., positions=131071)` accepted |
| Wrong model string | rejected | rejected `ValueError` |
| id / created / model change mid-stream | rejected | rejected `ValueError` |
| Missing/duplicate/early usage, frame after DONE, keepalive after finish, missing usage key | rejected | rejected `ValueError` or `BadDoc`/`UnicodeDecodeError` as appropriate |
| Duplicate JSON key, NaN | rejected | rejected `ValueError('sample outside protocol')`, `ValueError('nonfinite')` |
| Empty non-finish delta | rejected | rejected `ValueError` (exact H emits empty delta only on finish) |
| Empty content string delta | ignored, no channel event | ignored; visible events remained 1 |
| Cancellation error frame (alone/after role/after delta) | rejected, no partial receipt | rejected `ValueError('sample outside protocol')` |
| Truncation: EOF after finish, after usage, mid-frame, trailing byte after DONE, duplicate stream | rejected | all rejected `ValueError` |
| Invalid UTF-8 complete frame | rejected | `UnicodeDecodeError` (ValueError subclass) |
| Invalid UTF-8 trailing partial at EOF | rejected | `ValueError` |
| Valid multibyte UTF-8 split byte-by-byte | accepted | accepted |
| Tool wrong name / bad JSON args / tool finish without call / args without start | rejected | all rejected `ValueError` |
| Metrics mutations (ttft/decode range/requests/tokens/prefix lookups/cache hits/per-user/per-model) | rejected | all rejected (`BadDoc` or `ValueError`) |
| Timing inconsistency (TTFT lower > earliest visible, slower decode bound, done before lower bound, nonmonotonic time) | rejected | all rejected `ValueError` |
| Readiness all true | passes | passes |
| Readiness audio false or armor false (H status still ready) | client rejects | rejected `ValueError('sample outside protocol')` |
| Readiness backend false 503 | rejected | rejected `ValueError('unexpected status 503')` |
| Ported client modes (extra trailing, partial, error frame, double, unfinished, overlap prefix lookup, completion status 500) | rejected | all rejected `ValueError` |

The full 94-case expected/observed record is in `out/cases.json`; every status line is in
`out/summary.txt`.

## 6. Supported TTFT and rate bounds

All bounds are **producer-side**, derived from H Prometheus scalars and exact integer
interval inversion. They are not end-to-end client TTFT bounds.

- TTFT: H records `ttft_ms = max(1, floor((first_emit - started)/1e6))`
  (`H/src/http.rs:1941-1956`, ring emit at `H/src/ffi.rs:732-740,775-779`).
  The meter returns:
  - if `ttft_ms == 1`: `[0, 1_999_999]` ns (the `.max(1)` clamp loses the lower bound);
  - if `ttft_ms == x > 1`: `[x*1e6, (x+1)*1e6 - 1]` ns.
  The client only checks `producer_ttft_ns_bounds[0] <= earliest non-empty channel
  event` and `producer_ttft_ns_bounds[0] + decode_ns_bounds[0] <= min(client done,
  producer elapsed upper)`. Client receipt delay is unbounded above, so the upper end
  of end-to-end TTFT is not observable.
- Decode interval: for `n > 1` and positive interval, H records
  `decode_x1000 = floor((n-1) * 1e12 / decode_ns)` and `None` otherwise
  (`H/src/metrics.rs:30-43`). With `N = (n-1) * 1e12` and Prometheus milli value `q`
  (requires `min == avg == max == q >= 1`), the supported decode nanoseconds interval is
  `[floor(N/(q+1)) + 1, floor(N/q)]`. The 108-case grid across n in {2,4,401,1001}
  and d in {1, 101, 999999, 1000000, 5000000, 9999800000, 10000000000, 11000000000,
  13000000000} ns matched the inversion with zero failures and no admitted short or
  coarse interval.
- Total time: H records `tps_x1000 = floor(n * 1e6 / elapsed_ms)` where
  `elapsed_ms = max(1, floor(elapsed_ns/1e6))`. The meter inverts this to
  `total_producer_ms_bounds` on `elapsed_ms`, and converts to
  `total_producer_ns_bounds` using `[0, 1_999_999]` for `elapsed_ms == 1` and
  `[x*1e6, (x+1)*1e6 - 1]` for `x > 1`.
- Rate screening: `screen_rate_milli_floor = q` (milli-tokens/s floor) only when
  `decode_ns_bounds[0] >= 10_000_000_000` (10 s), `decode_ns_bounds[0] >= 1_000_000`
  (1 ms), and `(high-low)*10000 <= 500*low` (width <= 5% of low). Otherwise rate is
  null with reasons `short_interval`, `possible_burst`, and/or `coarse_quantization`.
  Exact H short non-thinking streams almost always fail the 10 s lower bound and their
  rate is withheld; for example a 2-token EOS-stop stream with 11 s decode qualifies at
  90 milli-tokens/s while 20 ms decode is withheld.
- Consistency checks enforced by `single()`: before snapshot zero requests/prefix
  lookups/per-user/per-model; exact single-request deltas; exact equal min/avg/max for
  TTFT, overall and decode ranges; `prompt_tokens == positions` (default 131072),
  `1 < completion_tokens <= 8192`, `cached_tokens == 0`; `length` finish only at
  `completion_tokens == 8192`; candidate event timestamps monotone; DONE after usage;
  `producer_ttft_ns_bounds[0] + decode_ns_bounds[0] <= min(client done_ns,
  total_producer_ns_bounds[1])`; client end no earlier than
  `total_producer_ns_bounds[0]`. Any violation fails closed.

## 7. Timestamping, edge cases, and failure classes

- Headers/body first byte: `client.decode` records `headers_ns` after `getresponse`
  returns. It does not record body first-byte arrival. The role frame and keepalive
  produce no channel event and only advance last time/size. A role frame arriving at
  6 ms with first visible text at 10 ms gives `headers_ns=5 ms`, visible first
  10 ms, DONE 12 ms, EOF 13 ms. This is correct for TTFT validity because H queues the
  role frame before backend generation; using role/first byte as TTFT evidence would be
  wrong.
- First complete reasoning/visible field: channel first timestamp is the read that
  completes that field's SSE frame. A visible frame with first byte at 7 ms, middle at
  9 ms, and final `\n\n` at 11 ms is stamped 11 ms, not 7 ms. Coalesced bursts stamp all
  frames with the same time and produce zero gaps; a 3-frame visible burst in one read
  gave `events:3`, `first_ns == last_ns`, `longest_ns:0`, and the meter still accepted
  the stream while withholding rate for the short interval.
- Empty deltas: role delta `content:""` and finish delta `{}` are valid. Non-finish
  empty delta is rejected (`delta` must have length 1); empty content string delta is
  ignored with no channel event. Exact H skips empty rendered text, so empty non-role
  deltas only arise from synthetic negative inputs.
- Final usage: usage timing is not stored in the client report; only ordering before
  DONE and count validity are checked. Report keys contain no usage timestamp. A split
  usage frame at 11 ms and DONE at 12 ms produced `done_ns=12 ms` and no usage time
  field. H coalesces finish, usage and DONE into one finalize chunk, so their read time
  can be equal.
- DONE: `done_ns` is the read completing the `[DONE]` frame; `eof_ns` is the following
  EOF read. Missing DONE fails at stream close.
- Tool delta: H emits tool start and argument chunks in finalize. Meter validates
  `read_dataset`, concatenates argument fragments and JSON-parses them at finish
  `tool_calls`. With H finalize coalescing, `validated_action.first_ns`,
  `validated_arguments.first_ns`, `validated_action_complete_ns` and `done_ns` all share
  the finalize read time (2023200000 ns in the case). With synthetic split delivery
  (tool start 7 ms, args 8 ms, finish 9 ms), `validated_action_complete_ns` is 9 ms,
  proving completion is stamped on the finish frame, not when arguments finish.
- Cancellation: exact H `fail()` emits only the error frame after clearing queued
  frames. Error frame alone or after role/delta is rejected `ValueError`; no partial
  receipt is returned. The same class is used for protocol errors and truncation, so
  failure category cannot be distinguished from the client exception.
- Invalid UTF-8: exact H emits valid UTF-8 JSON strings (serde_json writers; engine text
  is UTF-8 validated in `H/src/ffi.rs:1818-1826`). Valid multibyte UTF-8 split across
  reads is accepted. Invalid bytes in a complete frame raise `UnicodeDecodeError`
  (a `ValueError`); invalid bytes in a trailing partial at EOF raise `ValueError`.
- Truncated reads: EOF after finish without usage/DONE, after usage without DONE, mid
  frame, trailing byte after DONE, and a doubled stream all raise `ValueError` with no
  result. HTTP `IncompleteRead` over a real socket was not exercised (no sockets).

## 8. Readiness and smallest justified change

H `ready()` (`H/src/http.rs:335-349`) returns HTTP 200 with `{"status":"ready",
"backend":true,"armor":...,"audio":...}` whenever the backend is available; status is
503/`not_ready` only when backend is unavailable. `main.rs:339-370` uses
`UnavailableArmor` / `UnavailableAudio` when `HALOMESH_ARMOR_LIB` /
`HALOMESH_AUDIO_LIB` are not configured, and those report `is_available() == false`
(`ffi.rs:5529-5553`, `5866-5885`). `client.ready()` requires `status=="ready"` and all
of `backend`, `audio`, `armor` true, so a text-only target with an unattached NPU audio
worker (the normal case when `HALOMESH_AUDIO_LIB` is unset) is rejected by the client
even though H reports ready. `armor_gate` only inspects when tool calls exist
(`http.rs:768-790`); that non-tool requests are allowed with `UnavailableArmor` is
strongly suggested by the structure, but `halomesh_core::armor_final_decision` is
outside the allowed H/src files and was not read, so this is a source inference, not a
verified core execution.

Smallest justified changes:

1. **Required request-body addition**: send
   `"stream_options":{"include_usage":true}`. Exact H with `{}` emits no usage key and
   no usage frame; the meter rejects on the first role frame. Adding the field is
   sufficient, needs no server change, and keeps all meter guards intact.
2. **Conditional client readiness scoping**: if the installed target has
   `audio:false` or `armor:false` while `status=="ready"` and `backend==true`, the
   smallest justified client change for this text-only solo stream is to require
   `status=="ready"` and `backend is True`, and record observed `armor`/`audio` booleans
   in the receipt; keep armor required for tool calls and audio required for audio
   endpoints. No H `/ready` change is justified. If deployment policy requires all
   three components attached, no readiness change is needed.
3. **No change justified** for timestamping or parsing: first byte/role is not TTFT
   evidence, frame completion time is the honest client receipt time, final usage time
   is not needed because DONE is the terminal marker, and every invalid, truncated,
   canceled, or inconsistent case already fails closed. Short length streams,
   single-token streams, short prompts, cached claims and wrong model strings are
   outside the meter's declared measurement contract; changing them would alter the
   contract, not fix a bug.

## 9. Negative and edge controls, gaps, uncertainty

- L2 only: no H server, tokenizer, model, weights, real client, network, socket,
  hardware, or target was executed or contacted. H frame field/value shapes and timing
  formulas come from the source anchors above; JSON key order and exact byte escaping
  of serde_json are not asserted.
- HTTP chunking is scripted `read1` returns through the actual `client.decode`,
  `client.solo`, `client.ready`, `client.get_value`, `client.create`, `client.purge`,
  and `meter.Stream`/`single` code; real TCP fragmentation, backpressure, and socket
  disconnect exception types were not exercised.
- Metrics snapshots in the witness use the pinned `issuer.py` `Metrics` model, whose
  scalar/range/render layout was compared against `H/src/metrics.rs` by reading; it was
  not compiled or executed against H. The original `test_client.py` was not run because
  it creates a socketpair and random key bytes; its frame/protocol/readiness/metrics
  modes were ported to a socket-free in-memory transport with fixed placeholder
  strings, never real credentials or prompts.
- The scripted chunk counts represent H writer shapes, not real tokenizer segmentation:
  actual detokenizer buffering can merge or delay frames, which delays client receipt
  timestamps (making the lower-bound check easier, never falsely rejecting a valid
  producer lower bound) and does not change producer metric intervals.
- `halomesh_core::armor_final_decision` was outside allowed inputs; the no-tool armor
  allow inference is conditional as stated in section 8.
- Source manifest for the installed Spellbreak target revision
  `afcf905916fad4c5d1562438c862ba06a68af461` was not accessed (no model or service
  access permitted); model string `deepseek-v4.1-flash-1214` is the meter's pinned
  constant, not a verified live deployment identity.
- No performance claim; no gains for a model are inferred from synthetic streams. The
  cancelled separate upstream exercise was not resumed or touched.

## 10. Integration and named next test for coordinator D

Artifacts in `work/d327`: `PLAN.md`, `REPORT.md`, `d327_witness.py`, `run.sh`,
`inputs.sha256`, `local/solo-observer/{client.py,meter.py,test_meter.py}`,
`lab/solo-200/{issuer.py,reduce.py}`, `out/cases.json`, `out/summary.txt`,
`checksums.txt`, `manifest.sha256`.

Coordinator D can import or inspect `out/cases.json` for every expected/observed pair and
`out/summary.txt` for the 94 PASS lines. The witness exposes reusable helpers:
`h_frames`, `role_frame`, `delta_frame`, `finish_frame`, `usage_frame`, `error_frame`,
`timing_scenario`, `run_solo`, `run_decode`, and the fake clock/transport.

Named next test, in order, only when an authorized dev-machine capture is permitted:

1. Capture one real short non-thinking greedy SSE exchange with
   `stream_options.include_usage:true` and one with it absent, recording raw bytes and
   client receipt times; run both through copied `client.py`/`meter.py`. Require the
   included case to decode and the absent case to fail on the first role frame.
2. On the same target confirm `/ready` returned `armor`/`audio` values; if either is
   false while `status=="ready"` and `backend==true`, apply the scoped client readiness
   change and re-run the capture plus one tool-call capture to keep the armor guard
   active.
3. If short `max_tokens` length streams or single-token streams are intended for
   measurement, decide the measurement contract explicitly before changing the
   `length == 8192` or `n > 1` rules; otherwise keep the current rejections.

## 11. Artifact hashes

See `manifest.sha256` and `checksums.txt` in this directory (regenerated after this
report). Input hashes are in `inputs.sha256`.
