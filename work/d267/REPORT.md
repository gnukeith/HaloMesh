# REPORT.md — D267: smallest honest observable reference with the existing client

Assignment D267, critical D engineering, owner `work/d267` only, lock 11, core 11.
[Local workflow details omitted.]
network, services, credentials, machine/target access, upstream execution, or live
testing script. Evidence level L1 source reading + L2 offline synthetic byte/state
simulation. Nothing here is qualified, approved, or a speed/parity/hardware claim.

## 1. Result

The existing HTTP/SSE client is the smallest honest **client** observable, and it is
**not sufficient** for the requested reference-eligibility decision. On a clean
complete H-shape stream the adapter produces a strict `COMPLETE` client receipt with
server-claimed usage counts, reconstructed reasoning/content/tool text, client-local
first-receipt times, and preserved IDs, but it returns
`DENY_INSUFFICIENT_OBSERVABLE` with explicit absence reasons:

- cold uncached geometry: `PARTIAL_SERVER_CLAIM_UNCACHED` (or `_CACHED`); usage claims
  are observed, but executed rows, physical restore rows, prompt identity digest, and
  independent token-count verification are absent; `x-halomesh-cached-tokens: 0` is
  ambiguous because H writes 0 whenever live prefix cache is enabled;
- first reasoning/visible time: `PARTIAL_CLIENT_LOCAL` (client monotonic receipt only;
  server/engine emission time and prefill boundary are absent; coalesced frames share
  one receipt time);
- resumed callback: `ABSENT` (no callback ordinal, `emitted_base`, `seq_id`, `step_id`,
  rank, or engine time in SSE; `cached_tokens` is prefix metadata, not callback resume);
- output equality: `PARTIAL_TEXT_ONLY` (reconstructed delivered reasoning/content/tool
  name+arguments only; token IDs, logits, decision vectors, and parser internals are
  absent; tool-call IDs are server-generated and not stable output identity);
- rank identity: `ABSENT` (no rank field in SSE; engine callback emits only on rank 0
  and carries no rank; `model` is an echoed request string; `id` is a server-generated
  completion ID; no rank or model identity is inferred from strings).

The adapter never invents a completion ID or tool-call ID. A missing ID is a
`PROTOCOL_ERROR` with `completion_id_present=false` and `completion_id=null`.

Service health alone (`/health` ok + `/ready` backend/armor/audio true) is denied with
`DENY_SERVICE_HEALTH_ONLY`; H `/ready` has no per-rank readiness inventory
(`H/src/http.rs:330-347`), and health carries no stream, counts, timing, callback,
output, or rank evidence.

An explicitly synthetic extra recorder carrying rank-ready records, cold/cached
executed+physical geometry, resumed callback base, ordered delivery times, and
token/decision/selected-id equality attests all five items and returns
`ELIGIBLE_SYNTHETIC_ONLY` only when every check passes; missing rank, interruption,
geometry mismatch, output mismatch, missing resumed base, delivery order violation, and
missing observer close all deny. It remains `synthetic_only=true`, `authorized=false`,
`qualified=false`, L2.

## 2. Command and observed cost

```
cd <isolated checkout>
bash work/d267/run.sh
```

`run.sh` verifies `inputs.sha256`, then runs under
`flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/11 taskset -c 11`,
`ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/d267/out`.
Observed: exit 0, **94/94 checks passed**, wall 0.03 s, user 0.02 s, sys 0.00 s, peak
RSS 23,184 KiB, 212 KiB output (`out/receipts.json`, `out/summary.txt`). One core, one
job, no compiler, no network, no service, no model.

## 3. Inputs, verification, and hashes

All named inputs were accessible at outset; nothing missing; no other workspace opened.
`sha256sum -c --quiet manifest.sha256` passed for `d234`, `md6`, `md7`, `d237`, `d241`;
`d237/supplement.sha256` passed for `tool_return_binding.rs`. No pinned input was
modified.

Disclosure: exact streaming chunk JSON writers imported by `H/src/http.rs:42-44` live
in `H/src/wire.rs`; that companion source was read only for the writer definitions
(`wire.rs:2122-2248`) and is bound in `inputs.sha256`. It is outside the literal
two-file H list in the dispatch.

Input SHA-256 (full list in `inputs.sha256`):

| Input | SHA-256 |
|---|---|
| `H/src/ffi.rs` | `f4f334933201e6c261fdf951282232e2d1381b189e49fce6bee4462a5baaa334` |
| `H/src/http.rs` | `b9468ac03306d43c3669cbf1acee2e4ec00942b0ff9321dcce17e9f05b6330f2` |
| `H/src/wire.rs` | `6f5e14bd85e1d1b4ade843b7b69cb062f13dca45a99cd350d54400ec758d37f9` |
| `V/runtime/src/engine.cpp` | `eb9c89ef5e40ffde99cbb50b4823812b1f2629c07af6baf882927bf2a618c5b8` |
| `V/runtime/src/forward.cpp` | `49c99a732e3fc027f06b29b3f3ef09ea1f3099652b137bc9bc00fff9d03dd718` |
| `d234/REPORT.md` | `613fb235605ee428df84e2a1cba783c418e9d692a6b5fb6493e0adb63ae8f586` |
| `d234/diagnostic.json` | `c181d0636bd1ac979a5a7e08eb703df40fcab4b587c7056f0d515f36ed515c0e` |
| `md6/REPORT.md` | `69eac5c8ef61a0db465083ef81f3523ab83bd0154f49c5d9ee2f8a5ceb84abcc` |
| `md7/REPORT.md` | `6d748d3a840621c820f4e2ff55634d763f73830666a7f875be021ba58ada7e02` |
| `d237/REPORT.md` | `459713c1e56479e26b74981c190d760db7bca37ce06ae8aca03cbdef87f87c48` |
| `d237/tool_return_binding.rs` | `6cebae498b1fb7b0b392a91ffd135d190c895a3380ccae7f187f54a04d961caf` |
| `d241/REPORT.md` | `b311c44f1ef7eb478e4e4a88c84216b5ff7c845df43ad9bdfdba4a7d349e2fc8` |
| `events.md` | `98144eaef0ad50ebc344cadb815d2447e078c10e89709aa81e5d62c6a692f03d` |

## 4. Source-derived SSE shapes and anchors

| Observable shape | Source anchor | Adapter handling |
|---|---|---|
| role chunk queued first, `usage:null` if requested | `http.rs:1615`, `wire.rs:2129-2147` | exactly one first role frame; duplicate/late role protocol error |
| reasoning/content deltas | `http.rs:1690-1704`, `wire.rs:2171-2177` | strict UTF-8 decode per frame after byte-level SSE split; first receipt time |
| tool start/args held until Armor allow | `http.rs:1725-1740,1894-1910`, `wire.rs:2179-2196` | preserved IDs/names/args; tool finish_reason must match |
| finish chunk then optional trailing usage then DONE | `http.rs:1921-1940`, `wire.rs:2198-2237` | finish once; usage after finish; DONE last |
| error frame clears queue | `http.rs:1715-1723`, `wire.rs:2243-2248` | error frame terminal `INTERRUPTED_ERROR_FRAME`; frames after error protocol error |
| queue coalescing / keepalive | `http.rs:1995-2000,2065` | multiple frames per chunk accepted; `: keepalive` counted; coalesced time noted |
| cached header ambiguity | `http.rs:1526-1530` | header recorded, never treated as uncached proof; absence reason emitted |
| no ID invention | `http.rs:446-452`, `wire.rs:2122` | IDs only from bytes; missing/invalid ID protocol error, receipt `null` |
| health/readiness | `http.rs:330-347` | health-only denied; `/ready` has no per-rank inventory |
| engine callback has no rank; rank 0 only | `forward.cpp:2732-2750`, `engine.cpp:2028`, `ffi.rs:275-286` | rank identity absent from SSE |
| parked resume `emitted_base` internal only | `ffi.rs:1793-1815,3499-3513` | resumed callback absent from SSE; only extra recorder can attest |

`x-halomesh-cached-tokens` is 0 when `live_prefix_cache` is true, so a cold header 0
does not prove uncached execution. Usage `cached_tokens` is the better server claim but
is still only a claim, not executed-row or physical-restore evidence. H uses
`output_tokens = result.output_tokens.max(1)` (`http.rs:1922`), so a zero count is
flagged as a count error; token count itself cannot be independently verified from
delivered text.

## 5. Mapping the five items to the requested decision

Requested decision: reference eligibility requiring all five items attested and a
complete terminal receipt. With existing SSE alone, `C12`–`C16` are always false, so
even a clean stream is `DENY_INSUFFICIENT_OBSERVABLE`. The extra synthetic recorder
comparison shows the smallest extra fields that make the decision attestable (synthetic
L2 only).

| Item | Existing SSE status | What SSE can honestly attest | What SSE cannot attest / absence reasons | Extra synthetic recorder status and fields |
|---|---|---|---|---|
| cold uncached geometry | `PARTIAL_SERVER_CLAIM_UNCACHED` / `PARTIAL_SERVER_CLAIM_CACHED` / `ABSENT` | usage `prompt_tokens`, `completion_tokens`, `total_tokens`, `cached_tokens`, `reasoning_tokens`, `finish_reason`, cached header value | `executed_rows_not_exposed`, `physical_restore_rows_not_exposed`, `prompt_token_identity_digest_not_exposed`, `token_count_not_independently_verifiable_from_text`, `cached_header_zero_ambiguous_under_live_prefix_cache` | `ATTESTED_SYNTHETIC` with cold/cached prompt, cached, executed, physical-restored, output, prompt digest |
| first reasoning/visible time | `PARTIAL_CLIENT_LOCAL` / `ABSENT` | client monotonic receipt of first `reasoning_content`, first non-empty content/tool chunk, finish/usage/DONE; frame order | `server_emit_timestamps_absent`, `engine_callback_time_absent`, `prefill_boundary_time_absent`, `coalesced_frames_share_client_receipt_time`, `no_reasoning_delta_observed`, `no_visible_delta_observed` | `ATTESTED_SYNTHETIC` with `first_callback <= first_reasoning <= first_visible <= completion` in one clock domain |
| resumed callback | `ABSENT` | only `cached_tokens` claim (metadata) | `no_callback_ordinal_in_sse`, `no_emitted_base_in_sse`, `no_seq_id_in_sse`, `no_step_id_in_sse`, `no_rank_in_sse`, `no_engine_callback_time_in_sse`, `cached_tokens_is_prefix_metadata_not_callback_resume` | `ATTESTED_SYNTHETIC` with `resumed`, `seq_id`, `step_id`, `emitted_base`, `first_index`, `first_relative_index`, callback time |
| output equality | `PARTIAL_TEXT_ONLY` / `ABSENT_NO_VISIBLE_OUTPUT` | reconstructed reasoning/content/tool name+args; pair equality ignores chunking and IDs | `token_ids_absent`, `logits_decision_vectors_absent`, `parser_internal_events_absent`, `chunk_boundaries_not_token_boundaries`, `tool_call_ids_generated_by_server_not_stable_identity` | `ATTESTED_SYNTHETIC` exact equality of reasoning/content/token IDs/decision-vector digests/selected IDs |
| rank identity | `ABSENT` | nothing rank-specific | `no_rank_field_in_sse`, `model_string_is_request_echo_not_identity`, `completion_id_is_server_generated_not_identity`, `engine_callback_rank0_only_and_no_rank_in_event` | `ATTESTED_SYNTHETIC` ranks 0,1,2 ready with one generation |

## 6. Terminal conditions and receipt

Terminal states implemented in `sse_client_adapter.py`:
`COMPLETE`, `MISSING_VISIBLE`, `TRUNCATED_LENGTH`, `INTERRUPTED_ERROR_FRAME`,
`DISCONNECTED`, `COUNT_ERROR`, `PROTOCOL_ERROR`, `HEALTH_ONLY`.

Conditions in every SSE receipt (`terminal_conditions`): `C01_stream_present`,
`C02_content_type_event_stream`, `C03_sse_framing_and_utf8_valid`,
`C04_role_once_first`, `C05_no_error_frame`, `C06_finish_once_valid`,
`C07_done_once_last`, `C08_no_protocol_error`, `C09_counts_valid`,
`C10_visible_output_present`, `C11_finish_reason_not_length`,
`C12_rank_identity_attested`, `C13_resumed_callback_attested`,
`C14_physical_geometry_attested`, `C15_server_engine_time_attested`,
`C16_token_output_equality_attested`. Extra recorder also has
`C17_observer_close_present`. On SSE, `C12`–`C16` are always false.

Receipt fields include: `terminal_state`, `requested_decision`, `decision_reasons`,
`absence_reasons`, `completion_id_present`, `completion_id` (only from bytes, never
invented), `model_field` plus `model_identity_attested=false`, counts/count_errors,
protocol_errors, error_frames, headers (including cached-header ambiguity), reconstructed
visible text/tool calls, per-item attestation with observed values and absence reasons,
client receipt timestamps and clock domain, and `claims={synthetic_only, authorized,
qualified, evidence_level}`.

## 7. Expected vs observed

Observed `out/summary.txt`: **94/94 checks passed**, exit 0.

| Case | Expected | Observed |
|---|---|---|
| clean cold complete stream, trailing usage | `COMPLETE`, counts 409647/192/409839/0/17, text exact, `DENY_INSUFFICIENT_OBSERVABLE` | exact; ID preserved; model not identity; C12–C16 false |
| UTF-8 split delimiters + partial chunks | 259 cuts inside multibyte UTF-8, `data: `, `\n\n`, `[DONE]`; same text/counts/stream sha as whole | all four cut evidence true; `COMPLETE`; same sha/text/counts; 260 chunks |
| byte-by-byte feed | same text | `COMPLETE`; same visible text |
| queued/coalesced frames + keepalive | keepalive counted, coalesced noted, text preserved | `COMPLETE`, keepalive=1, coalesced=1, time reason present |
| cached geometry claim, header 0 | cached claim status, header ambiguity reason, resumed still absent, deny | exact |
| no usage requested | `COMPLETE`, counts absent, deny | exact |
| tool-call shape | `COMPLETE`, tool ID preserved, args reconstructed | exact |
| disconnect (no finish/DONE) | `DISCONNECTED` + missing done/finish reasons | exact |
| disconnect with partial trailing frame | `DISCONNECTED`, partial bytes >0, incomplete trailing reason | exact |
| interruption error frame | `INTERRUPTED_ERROR_FRAME`, error preserved, deny | exact |
| reasoning-only missing visible | `MISSING_VISIBLE`, missing visible + reasoning-only reasons | exact |
| length truncation | `TRUNCATED_LENGTH`, deny | exact |
| 8 count error cases | `COUNT_ERROR` with exact reason (missing usage, duplicate, usage before finish, cached>prompt, total mismatch, completion zero, malformed usage, unrequested usage) | all 8 exact |
| 7 protocol error cases | `PROTOCOL_ERROR` with exact reason (missing ID, malformed JSON, missing role, frame after DONE, tool finish mismatch, invalid UTF-8, wrong content-type) | all 7 exact; missing-ID receipt has `completion_id=null` |
| output pair equal text | `text_equal=true`, `token_ids_equal=null`, `PARTIAL_TEXT_ONLY`, IDs ignored | exact |
| output pair mismatch text | `text_equal=false` | exact |
| tool pair different IDs | tool equality ignores IDs, `text_equal=true` | exact |
| service health only | `HEALTH_ONLY`, `DENY_SERVICE_HEALTH_ONLY`, absence reasons | exact |
| extra recorder clean | `COMPLETE`, all five `ATTESTED_SYNTHETIC`, `ELIGIBLE_SYNTHETIC_ONLY`, claims synthetic-only | exact |
| 7 extra recorder faults | missing rank, interrupted, geometry mismatch, output mismatch, missing resumed base, delivery order, observer not closed all deny | all exact |

Mutation checks run in memory (not retained as code): removing the missing-ID guard
turned the missing-ID stream into `COMPLETE` with `completion_id_present=false`;
removing the missing-usage count guard turned it into `COMPLETE`; removing the
missing-rank guard made the extra recorder return `ELIGIBLE_SYNTHETIC_ONLY`; removing
the error-frame branch turned interruption into `DISCONNECTED`. Each guard is
load-bearing.

## 8. Negative and edge controls, gaps, uncertainty

- L2 only: mock bytes and synthetic clocks, no live HTTP chunking, client, service,
  network, engine, tokenizer, weights, or hardware. Real disconnect/timing/backpressure
  behavior is unmeasured.
- `wire.rs` companion read is disclosed in section 3; no other unpinned input was used.
- The adapter's exact H-shape strictness may reject other OpenAI-compatible SSE shapes
  (e.g., `event:` lines, CRLF, multiple data lines) because H emits only `data: ...\n\n`
  and `: keepalive\n\n`. That is intentional for source-derived H shapes, not a general
  client parser.
- `completion_tokens` and `reasoning_tokens` remain server claims; text length cannot
  verify token counts. H's `.max(1)` can mask a zero internal count; the adapter flags
  zero as a count error on the observed stream.
- `cached_tokens` is engine-reported prefix hit metadata, not physical restore rows;
  the cached header is forced to 0 under live prefix cache.
- Extra recorder fields are a proposed minimal schema only; no production recorder was
  edited. D241 already reports that the pinned capture header is not acceptance-ready
  (pure-prefill drop, sampled placeholders, non-top logits invisible, missing-rank
  invisibility, tail-only restored chain, stale prefix fields, JSON truncation). D237
  requires engine-side physical restore/executed rows not exposed by H. MD6/MD7 require
  per-rank decision records not present in the scored arms. This adapter does not
  resolve those instrumentation blockers; it states exactly what SSE can and cannot
  attest.
- No model identity, rank identity, tokenizer identity, or real workload is inferred
  from strings or synthetic IDs.

## 9. Integration and named next test for coordinator D

Artifacts in `work/d267`: `sse_client_adapter.py` (adapter + extra recorder adapter +
pair comparator + health-only denial), `d267_selfcheck.py` (94 controls),
`run.sh`, `inputs.sha256`, `out/receipts.json`, `out/summary.txt`, `PLAN.md`,
`REPORT.md`.

Coordinator D can consume `out/receipts.json` and the adapter functions directly. The
smallest honest existing-client reference is the `COMPLETE` SSE receipt plus its
absence reasons; it must not be promoted to reference eligibility without extra
evidence. Named next test: capture one authorized real client SSE exchange (headers +
byte chunk receipt times + trailing usage) and one authorized extra recorder capture
(rank-ready 0/1/2, callback `seq_id/step_id/emitted_base/index`, cold/cached executed and
physical restore rows, prompt digest, token IDs/decision vectors) in one monotonic
domain; run both adapters and require SSE to keep `DENY_INSUFFICIENT_OBSERVABLE` with
the same absence reasons, then require the extra recorder to attest all five and exact
token equality before any reference-eligibility decision.

## 10. Artifact hashes

See `checksums.txt` regenerated after this report.
