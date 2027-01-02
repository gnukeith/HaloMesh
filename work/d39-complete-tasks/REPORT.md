# D39 | Departments C/F complete-task evaluation harness

Development-only stdlib Python prototype in `work/d39-complete-tasks/` (base pin
`b57436c5`, clean tracked tree at entry/exit; no shared-study/global edits).
Single harness module (`workload_eval.py`), stdlib `unittest` suite
(`test_workload_eval.py`), deterministic mock suite evidence
(`mock_report.json`), and exact long-history receipts (`long_receipts.json`).
`SHA256SUMS` covers the kit files.

Read scope: only the two `hw-runs` clients `bench_3node_4d.py` /
`bench_3node_steady.py` for client conventions (plus `wire.rs`/`http.rs` chunk
shape check); no archived client contents/keys, no live calls, SSH, cluster,
GPU, cargo/hipcc, or network. Tests ran pinned to core 15 (`taskset -c 15
nice -n 19 python3 -B`).

## Usage

```sh
cd work/d39-complete-tasks
# tests (48, pinned core 15)
taskset -c 15 nice -n 19 python3 -B -m unittest -v test_workload_eval
# deterministic in-memory SSE mock: 12 solo + S=1,2,4,8 + report JSON
taskset -c 15 nice -n 19 python3 -B -m workload_eval --mock --suite all --out-json mock_report.json
# exact independent long-history receipts (no network)
taskset -c 15 nice -n 19 python3 -B -m workload_eval --verify-long-history 409600 --long-streams 8 --out-json long_receipts.json
# live path (NOT run here; requires an approved service + key file):
python3 -B -m workload_eval --base-url http://127.0.0.1:18080 \
  --api-key-file /tmp/hm-bench-local-key.txt --model deepseek-v4.1-flash-1214 \
  --suite all --sessions 1,2,4,8 --long-target 409600 --out-json live.json
```

Programmatic seams: `build_case(wid, stream, variant, long_target)`,
`run_case(transport, case, session_id)`, `build_plan`,
`build_mock_transport`, `build_report`, `verify_long_histories`,
`rolling_10s`, `worst_window`, `analyze_raw`, `HttpTransport(base_url,
api_key)` (method `post_stream`). Output report omits raw prompts/token IDs;
only counts, timings, hashes, validated-call digests and failure reasons leave.

## API conventions encoded

From `bench_3node_4d.py` / `bench_3node_steady.py` and native `wire.rs`:

- `POST /v1/chat/completions`; JSON `{model, messages, max_tokens,
  temperature, seed, stream:true, stream_options:{include_usage:true}, tools?,
  thinking_mode?}`; headers `Content-Type`, `Authorization: Bearer <key>`,
  `Accept: text/event-stream`, `x-halomesh-session-id`.
- SSE `data: <json>\n\n`, `: keepalive` comments, `data: [DONE]`; role chunk
  `delta {role, content:""}` (ignored as first-delta), `reasoning_content`,
  `content` (also supports inline `<think>…</think>` split across chunks),
  `tool_calls` `{index,id,type,function:{name,arguments}}` start + fragmented
  argument JSON, `finish_reason`, final `usage` (`prompt_tokens`,
  `completion_tokens`, `prompt_tokens_details.cached_tokens`,
  `completion_tokens_details.reasoning_tokens`); `{"error":…}` frame fails
  closed; non-200/EOF/partial SSE frame fails closed (no TCP/CPU fallback).
- Timings are `time.monotonic_ns` at offer/start/event-completion/end; API key
  never logged/stored in results. Optional observable queue/engine only from
  explicit `halomesh_timings`/`timings` or `x-halomesh-queue-ms` /
  `x-halomesh-engine-ms` headers; absent current wire ⇒ `null` +
  `observable:false` (never derived from first-delta/chunks).
- Optional exact token ticks are top-level `token_ticks:[{tick_ns,channel:
  reasoning|visible|tool}]` on the same monotonic clock; validated monotonic,
  >= offer, <= end, total == `usage.completion_tokens`, reasoning subset ==
  `reasoning_tokens`. No ticks ⇒ ITL/silence/rolling are `null`/ineligible with
  reason, never imputed from chunks.

## 12 independent workloads (deterministic, varied by stream/variant, real validators)

| # | id | fixture variation | real expected/validator | negative controls proven |
|---:|---|---|---|---|
| 1 | `unfamiliar_code` | masked xor/mul loop constants + 3 call traces | compare exact `[outputs]` + checksum int | any wrong trace/checksum fails |
| 2 | `new_implementation` | `clamped_running_max`, 4 shown + 3 hidden calls | AST-safe pure-Python interpreter (`no exec/eval/import`), shown+hidden outputs | wrong branch/code or import fails; equivalent `max/min` passes |
| 3 | `multi_hunk_edits` | generated module + 4 exact line hunks | full-file normalized exact text; untouched lines preserved | one hunk reverted fails |
| 4 | `repository_refactor` | 3 virtual files, symbol + keyword param rename across calls/tests | per-file AST dump equality to expected (format/comment-insensitive) | missed call site/syntax error fails; reformatted AST passes |
| 5 | `math` | finite modular weighted sum + 3 Fraction ops | exact int + canonical reduced positive-denominator `p/q` | wrong/unreduced fraction fails |
| 6 | `logical_deduction` | 5-entity clue set filtered to unique permutation | exact order | wrong permutation fails |
| 7 | `natural_prose` | topic + 3 numeric facts + evidence notes | 80–190 words, all facts present, final `SUMMARY:` >=4 words, no fence/TODO; visible only | drop fact/summary/too short fails |
| 8 | `long_reasoning` | 7-job DAG weighted-completion-time min (oracle over 7! permutations) | exact optimum cost + valid precedence/permutation + claimed=computed | wrong order/claimed cost fails; ties accepted |
| 9 | `structured_tool_invocation` | generated schema enum/int/bool/array args, fragmented JSON args | exactly 1 call, schema strict (`additionalProperties:false`), args dict equal | wrong type/enum/extra field/malformed JSON/2 calls fail |
| 10 | `unfamiliar_debugging` | `normalize_*` with one flipped clamp comparison (2 kinds) | exact 1-based bug line + cause + replacement line applied to source, safe-eval hidden clamps | wrong line/cause/wrong fix fails; semantically equivalent line passes |
| 11 | `multi_turn_workflow` | 4 turns: `read_file` → `edit_file` → `terminal` → final JSON, canned tool results | each tool call exact+schema; final `{status,tests_passed,path}`; assistant/tool messages wired with matching call IDs | wrong edit/path breaks workflow; stops later turns |
| 12 | `repetitive_edits_isolated` | 16 Rust-like lines, constant pair varied; `isolated=true` | normalized full code exact + 16/16 new constant, old absent | one reverted line fails; excluded from S>1 |

Mock solo (`mock_report.json`): all 12 `PASS`; prompt positions 149–895;
exact ticks 23–840; chunks/token 2.15–4.35 vs 16.67 ms tick ITL (separate chunk
arrival). S=8 includes `multi_turn_workflow` followups `[1266.333, 516.333,
262.333] ms` (one per tool-result turn; completed tool ms: 397.7/1264.3/514.3;
final visible 260.3).

## Channels, completion, outcomes

- `reasoning_text` (explicit field or split `<think>` tags), `visible_text`
  (splitter flush; unclosed think stays reasoning), `tool_fragments` (count +
  first ms + assembled raw args), `tool_calls` parsed; `validated_calls` only
  when schema+semantic validator passes → `completed_tool_ms` at finish chunk.
- `first_delta_ms` = first nonempty emitting chunk; `first_reasoning_ms`,
  `first_visible_ms`, `first_tool_fragment_ms`, `completed_tool_ms`,
  `first_token_tick_ms`; `followup_delay_ms` = next visible or completed valid
  tool minus (previous end + configured external tool ms), plus
  `followup_first_delta_ms`; `queue_ms`/`engine_ms` only explicit.
- Statuses: `PASS` requires `[DONE]`, `finish_reason` stop/tool_calls matching
  contract, validator ok, long usage parity; `INCOMPLETE_REASONING_BUDGET`
  when `finish_reason=length` with reasoning and no visible/valid tool;
  `INCOMPLETE_LENGTH` otherwise on length; `TRUNCATED` (missing `[DONE]`/
  finish/EOF frame), `PROTOCOL_ERROR`, `SERVER_ERROR`, `HTTP_ERROR`,
  `TRANSPORT_ERROR`, `INVALID_TOOL_CALL`, `WRONG_ANSWER`, `FINISH_ERROR`,
  `EMPTY`, `PROMPT_TOKEN_MISMATCH`.

## Streaming / metrics / overlap

- `SseDecoder` handles arbitrary byte splits, CRLF, comments, multi-line data,
  leftover EOF; `ThinkSplitter` holds split tags; tool assembler joins id/name/
  args fragments and strict-parses JSON. Mock splits tags/args across 1–15 char
  chunks; loopback test writes 5-byte TCP fragments over `127.0.0.1:0`.
- Chunk gap stats always reported (`chunk_gap_ms`, count, tokens/chunk).
  Exact ticks only: `itl_ms` (p50/95/99/max), `silence_ms` (includes tail to
  stream end), `decode_tok_s=(n-1)/span`, `active_tok_s=n/span`,
  `rolling_10s` exact continuous closed-left/open-right `[t,t+10s)` over
  `[first_tick,end)`, witness offset, 400 pass. Tests prove 400 boundary +
  1 ns stall drop to 399, simultaneous ties, 40-seed brute oracle; repetitive
  solo 840 ticks over 14.0 s → worst 599/10 s (pass).
- Concurrency S=1,2,4,8: simultaneous barrier, distinct `x-halomesh-session-id`
  and fixture stream; per-session metrics; slowest by min `active_tok_s`;
  `common_overlap` = intersection `[max(first_tick), min(session_end))` with
  per-stream tokens, exact worst-10 s when overlap >=10 s, aggregate
  tokens/overlap, worst-stream witness; no exact ticks ⇒ observable:false. Mock
  scaling (rates 88/66/50/38 tok/s scale set; synthetic, not hardware):
  S=1 `[long_reasoning]` slowest 88.2, overlap 1.44 s agg 88.2, worst ITL p99
  11.36 ms; S=2 slowest tool 55.9, overlap 0.99 s agg 122.9, ITL p99 18.04;
  S=4 slowest debug 39.4, overlap 1.80 s agg 178.6, ITL p99 25.64; S=8 slowest
  repo 29.7, overlap 1.46 s agg 273.5, ITL p99 35.0, followup max 2529.6 ms
  (multi-turn at S=8); common overlap <10 s → rolling ineligible honestly.
  Tests also drive a 2-stream tick fixture with >10 s overlap and verify exact
  intersection counts/aggregate/worst-window; mock short answers cannot claim
  the 10 s floor (only repetitive/long do).

## Exact long histories + native framing

`build_long_history` fills whole blocks + subset-sum whole tail (never slices),
then independently checks `sum(frames) == whole_encode` and exact
`native_positions == target`; `run_case` re-counts actual turn-0 conversation
and requires `usage.prompt_tokens == receipt.positions` (else
`PROMPT_TOKEN_MISMATCH`); 409,600-char dummy text fails count (`409,605`) not
target. Tail fixed to resume 16,384 + speculative 256 = remaining 622,336
within 1,048,576. `verify_long_histories(8, 409600)` real run:
content 409,595 (`history 409,570 + task 25`), framing 5 (BOS/USER/MSG_END/
ASSISTANT/GEN), tools 0, blocks 11,302–11,329, pairwise content LCP 0/28,
8 unique digests, 5,252 B receipts only, no raw blocks/IDs.

| stream | positions | content/history/task | framing/tools | blocks | remaining | sha256[:16] |
|---:|---:|---|---:|---:|---:|---|
|0|409600|409595 / 409570 / 25|5 / 0|11318|622336|61c21de608184b3b|
|1|409600|409595 / 409570 / 25|5 / 0|11329|622336|da5bab535e1fcc21|
|2|409600|409595 / 409570 / 25|5 / 0|11316|622336|8e43f032b66e1cb8|
|3|409600|409595 / 409570 / 25|5 / 0|11326|622336|92895d32d362712e|
|4|409600|409595 / 409570 / 25|5 / 0|11302|622336|c4010c09bbc968ce|
|5|409600|409595 / 409570 / 25|5 / 0|11311|622336|1661bc0d8520f6e6|
|6|409600|409595 / 409570 / 25|5 / 0|11313|622336|3aad90795ec26b61|
|7|409600|409595 / 409570 / 25|5 / 0|11306|622336|0f320bc1295cf141|

Framing grows for native mandatory extras (same target 1,500 test): plain math
framing 5; thinking `logical_deduction` framing 6 (+THINK_OPEN); tool
`structured_tool_invocation` framing 78 + tool schema tokens 226 (preamble +
sorted JSON tools). S=8 long plan mixes tools/thinking/tasks, each count exact
before and after mock qualification, all `prompt_tokens_match`, report 8
receipts only (<300 KB). Tokenizer is explicit stdlib synthetic
`hm-synth-regex-v1` + `hm-native-chat-framing-v1`; swap `SyntheticTokenizer`
for a real tokenizer adapter before claiming real DeepSeek 409,600 IDs—never
infer from char length.

## Tests/evidence

`taskset -c 15 nice -n 19 python3 -B -m unittest -v test_workload_eval`:
**48 tests, OK, 5.790 s (5.86 s wall), zero skips**. Sections: SSE fragmentation/CRLF/EOF,
think splits, stream/tool/JSON/ticks/queue-engine/errors (14); rolling exact +
brute oracle (3); all 12 canonical/mutations/schema/safe-py/AST (13); outcome
statuses incl explicit `INCOMPLETE_REASONING_BUDGET`, truncation, partial tool,
empty (5); long exact 8×409600/framing/mismatch (4); plan/mock/overlap/
no-ticks/failure/external-delay/messages conventions (7); loopback HTTP
fragmented SSE + 401 + CLI report/long verify (2); S=8 long qualification +
tool finish-stop (2). Mutation checks (restored sha-verified): closed-right/+
25 ms window fails rolling tests; disabling AST diff fails repository test;
changing budget status fails `INCOMPLETE_REASONING_BUDGET` test.

Scans on kit files: integrity 44 CHECK/0 HIGH — tolerances/seeds/subset
hashes explicit in deterministic mock/tests, placeholders are control-flow/
docstring/`TODO` check, swallowed errors bounded to fail-closed validator/
transport reasons; perf scan 5 CHECK — `threading.Lock` only mock recorder,
`print` CLI only (no engine hot path); cleanup scan 1 (`test_workload_eval.py`
is the requested standalone suite) — no debug/scratch/`__pycache__`.

## Limitations

- Synthetic tokenizer/framing stand-in: exact counts are internal-consistent,
  not DeepSeek tokenizer parity until adapter supplied; usage check catches
  drift on live.
- Token ITL/silence/rolling need server `token_ticks` extension; current client
  wire emits only chunk deltas+usage, so live defaults to chunk gaps and
  explicit "unobservable" (no imputation). Queue/engine headers/fields absent
  today, supported only if server adds them.
- Tool commands/edits never executed; results are fixtures; external command
  time configured separately, followup fence excludes it; no live approval/run.
- Validators encode strict output contracts (JSON/code fences/prose lexical
  facts); Python AST interpreter supports pure subset (no classes/imports/
  async/generators); real model might format validly outside contract.
- Mock timings/chunking/rates are deterministic simulations, not performance
  claims; short mock answers <10 s make S scaling rolling ineligible.
