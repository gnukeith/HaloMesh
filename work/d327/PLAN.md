# PLAN.md · D327 Validate installed Spellbreak streaming measurement

Assignment D327, critical D engineering, owner `work/d327` only, lock 2, core 2.
[Local workflow details omitted.]

## 0. Input verification at outset

All named inputs were accessible before work and all supplied manifests pass `sha256sum -c --quiet`:

- `Q/solo-observer` manifest OK: `client.py` 5fb22663..., `issuer.py` 11537eb8..., `meter.py` fdd41c3c..., `reduce.py` 7acd20b9..., `test_client.py` dab46def..., `test_meter.py` c475b34e...
- `Q/d267` manifest OK: PLAN d9a23f6a..., REPORT 067b17aa...
- `Q/md10` manifest OK: PLAN eb8449..., REPORT db57f2ee...
- `Q/md6` manifest OK: PLAN 6d27798..., REPORT 69eac5c...
- `H/src` readable, including `http.rs`, `wire.rs`, `ffi.rs`, `metrics.rs`, `main.rs`, `keys.rs`, `lib.rs`; hashes in `inputs.sha256`.
- `V/runtime/src` readable, including `forward.cpp`, `engine.cpp`, `runtime_internal.hpp`, `tokenizer.cpp`; hashes in `inputs.sha256`.

Nothing missing; no other workspace opened. Copies of `Q/solo-observer` are placed under `work/d327/local/` with the exact hashes checked by `meter.py` and `test_meter.py` (`local/lab/solo-200/issuer.py`, `lab/solo-200/reduce.py`) so every import is bound to an explicit local scratch file and no pinned input is edited.

## 1. Decision this artifact supports

Whether the solo-observer meter (`Q/solo-observer/meter.py` + `client.py`) correctly measures exact H server streaming output on short non-thinking greedy streams (finish chunk, trailing usage, `[DONE]`), what TTFT/rate bounds are actually supported, and whether any smallest additive readiness or client change is justified.

## 2. Source-derived exact H output path

- H SSE chunks are written by `wire.rs:2129-2248`: role chunk queued at `http.rs:1615`; `reasoning_content` / `content` deltas at `http.rs:1680-1704`; tool start/args chunks at `http.rs:1673-1698` and `wire.rs:2179-2196`; finish chunk at `http.rs:1920-1921`; usage chunk at `http.rs:1931-1939`; `[DONE]` at `http.rs:1940`; keepalive at `http.rs:2065`; error frame at `http.rs:1715-1723` and `wire.rs:2243-2248`.
- `include_usage` comes only from `stream_options.include_usage` (`http.rs:1191-1195`, `wire.rs:132-133`). Without it the role/delta/finish chunks omit `"usage"` and H pushes no usage chunk, so only finish then `[DONE]` follow deltas.
- Non-thinking generation uses `OutputParser::new_for_prompt(false, false)` -> `Mode::Content` (`wire.rs:1721-1729`), so only content chunks are emitted; empty rendered text is skipped (`http.rs:1774-1780`, `1690-1704`). Parser holds trailing newlines and marker prefixes until later or `finalize` (`wire.rs:1851-1883`).
- `finish_reason_for` (`http.rs:836-843`) returns `tool_calls` if tool calls exist, `length` for `FinishReason::Length`, else `stop`. Usage `completion_tokens` is `result.output_tokens.max(1)` (`http.rs:1922`), so zero raw tokens report 1; decode throughput is `None` for `output_tokens <= 1` or zero duration (`metrics.rs:30-43`).
- Streaming metrics use ring first/last emit timestamps (`http.rs:1942-1945`, `ffi.rs:732-740,801-811`): `ttft_ms = max(1, first_emit-started in ms)`, `elapsed_ms = max(1, started.elapsed in ms)`, `tps_x1000 = output_tokens*1e6/elapsed_ms`, `decode_x1000 = (output_tokens-1)*1e12/max(0,last-first)` (with `None` on <=1 token or zero interval). The finalize queue is flushed as one byte chunk (`http.rs:1995-2000`), so finish, usage and `[DONE]` usually share one client read timestamp.
- Engine token events are emitted on rank 0 only (`forward.cpp:2732-2750`); EOS push carries empty text and still counts in the token ring/result (`forward.cpp:2733-2754`, `ffi.rs:1793-1855`).
- Readiness (`http.rs:335-349`) returns status `ready` iff backend is available; `armor` and `audio` are independent booleans. `main.rs:339-370` uses `UnavailableArmor` / `UnavailableAudio` when their env libs are unset, and those report unavailable (`ffi.rs:5529-5553`, `5866-5885`). `armor_gate` inspects only when tool calls exist (`http.rs:768-790`).

## 3. Hypothesis vs rival

H1: After binding the exact H frame shapes, include_usage true, non-thinking greedy, cold cache, prompt_tokens=131072, completion in 2..8192, and a consistent fake monotonic clock, the meter accepts the stream, its TTFT/total/decode intervals contain the scripted producer intervals, and the screen rate is emitted only when the interval is long and fine enough. Every invalid/edge stream fails closed. Exact H with include_usage absent is rejected unless the client request adds `stream_options.include_usage=true`.

Rival H2: exact H output on short non-thinking greedy streams is directly accepted without an include_usage client change, or the meter's bounds are unsound on some listed edge case, or a different/additive readiness change is necessary.

## 4. Falsifier (minimal disproof)

- F1: A valid exact H stream (include_usage true, non-thinking greedy, n in 2..8192 prompt 131072) is rejected or returns bounds that do not contain the scripted producer TTFT/decode/total intervals.
- F2: Exact H without `stream_options.include_usage` is accepted by the meter, or adding that request field is not sufficient to make the exact H stream pass.
- F3: Any invalid case is admitted: missing/duplicate/out-of-order usage, n=0/1/8193 or length n!=8192, cached>0, prompt!=131072, model/id/created change, frames after DONE, truncated EOF/partial frame, invalid UTF-8, cancellation error frame, tool finish/args mismatch, nonfinite/duplicate JSON, nonmonotonic time, or inconsistent server metric counters/values.
- F4: Interval inversion is wrong for any constructed producer value: actual interval outside reported bounds, or rate screening admits a short/coarse/bursty interval, or withholds a qualifying one.
- F5: Timestamp behavior differs from observation: first-byte versus frame-completion timing, first reasoning/visible field, empty delta, final usage, DONE, token burst, cancellation, tool delta, invalid UTF-8, or truncated read is misreported/accepted/rejected differently.
- F6: H readiness (`status=ready` with backend true while audio/armor false) and `client.ready()` behavior differ from the source-derived claim, or the smallest additive change is something larger than a request/readiness check change.
- F7: The original meter controls in `test_meter.py` fail when imported from the bound local copies, or the ported client controls fail without sockets.

## 5. Controls and edge cases

Valid: H include_usage true stream n=401; short n=2, n=3; EOS-last with fewer visible chunks than completion count; byte-by-byte and every-1-byte split including split UTF-8 and split `data: `/`\n\n`/`[DONE]`; keepalive; coalesced token burst; finalize-coalesced finish+usage+DONE; reasoning-first stream; H tool delta stream (tool_calls finish); length n=8192 stop rate screen; qualifying 1001-token 11s decode screen.

Invalid: H include_usage false stream; n=1 visible length; zero-raw-token stop (clamp to 1, no visible); length n=2 (short length); cached>0; prompt 131071/131073; wrong model/id/created; missing/duplicate/early/extra usage; DONE before usage; frame after DONE; keepalive after finish; malformed JSON/duplicate key/nonfinite; invalid UTF-8 complete frame and partial EOF; cancellation error frame; truncated EOF after deltas/after finish/after usage and mid-frame; tool bad JSON/unknown name/tool finish mismatch; metrics off-by-one for ttft/decode/overall/counters/per-user/per-model; nonmonotonic clock; done earlier than producer lower bound; end earlier than elapsed lower bound.

Timestamp probes: first byte/header time, first frame completion time, first reasoning and first visible times, empty delta handling, final usage time (not stored), DONE time, burst same-time events, cancellation classification, tool delta times, invalid UTF-8 split vs invalid, truncated read paths.

## 6. Deliverables and command

Artifacts in `work/d327`: `PLAN.md`, `REPORT.md`, `d327_witness.py`, `run.sh`, `inputs.sha256`, `local/**` (hashed copies), `out/cases.json`, `out/summary.txt`, `checksums.txt`, `manifest.sha256`.

Command: `bash work/d327/run.sh` (checks `inputs.sha256`, runs `flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/2 taskset -c 2 python3 -B d327_witness.py` with `ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/d327/out`). Exit 0 means every expectation held. No sockets, no listeners, no network, no real keys or prompts, no model.

## 7. Retention and gaps

Retain artifacts and `out/`; delete no pinned input. Integration and named next test go to Coordinator D in `REPORT.md`. Any unsupported case (for example n=1, short length finish, include_usage false) is reported as a protocol limit, not silently changed.
