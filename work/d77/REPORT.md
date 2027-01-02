# REPORT.md — D77 F-department protocol compatibility and provenance repair

## Bottom line

Focused patch applied only to the copied caller in `work/d77`:

- Logical case labels stay unchanged in plans/results/reports.
- Every request chain gets a fresh lowercase 32-hex `x-halomesh-session-id`; all turns of one
  return chain share it, separate calls/runs get different ids.
- Every non-error v3d frame must carry one consistent
  `id`/`object`/`created`/`model` envelope; model must match the request; missing, malformed,
  mixed/foreign, mis-modeled, or replayed completion ids fail closed.
- Tool start fragments must carry a valid non-empty id and `type == "function"`; v3d args
  fragments without id/type remain valid; duplicate/conflicting ids and bad types fail closed;
  follow-up history no longer invents fallback `tool_call_id`s.
- Synthetic tokenizer/framing and explicit-token_ticks-only timing are labelled in reports,
  receipts, error text, and `LIMITATIONS`; no native prompt count or missing-timestamp claim
  was added.

No target, model, socket, HTTP listener, commit, or global-config edit was performed.

## v3d facts checked (reference alias `../reference-wave8/control-plane`)

| Fact | Source read |
|---|---|
| Session header `x-halomesh-session-id`; strict 32 hex parse; invalid/duplicate header rejected; valid key parks on finish | `src/session.rs:8,43-56`; `src/http.rs:405-432` |
| Completion id is fresh per request: `chatcmpl-` + 24 lowercase hex; meta has `id`, `created`, request `model` | `src/http.rs:446-452,1474-1478` |
| Role/delta/tool-start/tool-args/finish/usage chunks all carry `id`, `object="chat.completion.chunk"`, `created`, `model`; non-usage chunks carry `usage:null` when include_usage | `src/wire.rs:2129-2148,2150-2177,2179-2189,2191-2196,2198-2213,2215-2237` |
| Tool start carries `id` + `type:"function"` + function name; tool args chunks carry only index/arguments (no id/type) | `src/wire.rs:2179-2196`; `tests/wire_contract.rs:328-346` |
| Error frames contain only `error` (no completion envelope); `[DONE]` follows finish/usage | `src/wire.rs:2243-2248`; `src/http.rs:1948-1961` |
| v3d emits no `token_ticks`/queue/engine fields; prompt framing is real template + `HfTokenizer`, not harness synthetic framing | `src/wire.rs:1076-1615`; `src/tokenizer.rs:39-78`; `src/http.rs:1107` |

## Red / green evidence (one CPU, core 4)

- Red baseline: final `test_d77_protocol.py` against unmodified d64 `workload_eval.py` in a
  disposable scratch dir: `10` tests, `16` failures + `1` error (missing HttpTransport
  resolver). Failures were the expected behavioural ones: wire session `None`, missing/foreign/
  replayed identity passing, bad tool id/type passing, missing provenance/native labels.
- Green: `work/d77/workload_eval.py` + `work/d77/test_d77_protocol.py` + adapted copy of prior
  tests under a `sys.addaudithook` blocking `socket.*`/`subprocess.*`/`urllib.*`/`http.client.*`:
  `92` tests run (`82` prior non-socket + `10` independent), `0` failures, `0` errors, `0`
  skipped on `taskset -c 4` with `PYTHONDONTWRITEBYTECODE=1`.
- Prior test file retains all `84` tests; only raw-payload fixtures gained the v3d envelope and
  the loopback header expectation changed from `"loop"` to a 32-hex id matching
  `res["wire_session_id"]`.

Commands used (from `work/d77`):

```sh
PYTHONDONTWRITEBYTECODE=1 taskset -c 4 python3 -m unittest -v test_d77_protocol
# audit-hook filtered runner over test_workload_eval + test_d77_protocol:
PYTHONDONTWRITEBYTECODE=1 taskset -c 4 python3 - <<'PY'
# loads both modules, filters the two socket tests below, blocks socket/subprocess/urllib/http.client
PY
```

## Omitted socket/HTTP tests for coordinator

Not executed here (would open local listeners/HTTP):

1. `test_workload_eval.LoopbackHttpAndCliTests.test_fragmented_loopback_sse_tool_call_and_headers`
2. `test_workload_eval.J65RegressionTests.test_http_transport_flags_pending_sse_event`

The first has its header assertion and mock raw model updated; coordinator should run both on
an isolated dev host with the same one-job/CPU restriction.

## Artifacts and SHA-256 checksums (relative to worktree)

| Artifact | SHA-256 |
|---|---|
| `work/d77/workload_eval.py` | `06a5efe6ae76e68914a3f1bc5a63d62fcb6cb104474d00d7d911d306c12795b1` |
| `work/d77/test_workload_eval.py` | `6cf4e9f00243485edfc0d7fc350b0653c0daf55fe24fc8adf49d1e1d7ac73040` |
| `work/d77/test_d77_protocol.py` | `42bbb5bd06fcce4f275f6c129f2a2b08a139836a8f9760faf87c74d58f92856a` |
| `work/d77/workload_eval.patch` | `0be1c0cf02fe809570890b74d2af1ab32d6f00ca8a611ffad29f8c5753ddf374` |
| `work/d77/test_workload_eval.patch` | `a2342938ae159bdf18d4b96cf15d00b236d67cb216dbd2a9af810f126fa6ea13` |
| `work/d77/PLAN.md` | `4eae66f28545173558c389a69032a806b882ed63070824371284eda868a63337` |

Read-only inputs were not modified; their original hashes were `562fa5a1...` (d64
`workload_eval.py`) and `590d9040...` (d64 `test_workload_eval.py`), matching F03.

## Ambiguous protocol constraints / preserved limitations

- Completion id shape enforced as v3d's current `chatcmpl-[0-9a-f]{24}`. A gateway emitting
  another OpenAI-compatible id spelling would be rejected; this is intentional for v3d but is
  the strictest compatibility assumption.
- v3d echoes `request.model` in `ChunkMeta.model`; harness treats mismatch with the request model
  as foreign. A gateway that rewrites/aliases model names would fail closed.
- Tool ids are accepted as non-empty printable ASCII (v3d emits `call_<hex>_<n>`); exact v3d
  format is not forced because existing fixtures use readable synthetic ids. Start-frame id/type
  placement is required; v3d args chunks without id/type are accepted.
- Replay detection is per transport/run and per return-chain; a replay across separate client
  processes or a foreign but never-seen valid id cannot be distinguished without a server echo
  of a client correlation nonce. Fresh per-run wire sessions prevent parked-session collisions.
- v3d error frames lack the completion envelope and are exempt because they fail the stream as
  `SERVER_ERROR`; `[DONE]` is not a frame.
- F03 negative findings not fixed here remain: token-tick attribution/fabricated timing (F3),
  tolerant dropped/duplicated frames (F4), synthetic-vs-native tokenizer divergence (F7), mock
  rolling-floor ineligibility (F8), zero external tool time (F9). In particular, real v3d wire
  has no timestamps, and mock `prompt_tokens_match` proves only synthetic fixture consistency,
  not native DeepSeek positions.
- Session collision probability for random 32-hex ids is negligible but not mathematically zero;
  v3d session TTL/capacity behavior is not simulated offline.

## Cleanup / retention

All edits/artifacts reside only under `work/d77/`; scratch `/tmp` logs and red-baseline temp dir
were removed; no `__pycache__` or `.pyc` left; read-only inputs untouched; no global skill/config
changes.
