# delivery-analyzer (HALO-13 Track B)

Stdlib-only Python 3 per-stream delivery analyzer for concurrent HaloMesh runs.
It ingests existing traces, emits canonical per-stream delivery records and
run-level aggregates, scores the concurrency milestones, and produces
`divergence-record/1` matched-pair records from `fw1-trace.jsonl` rows.

No third-party packages. Run tests with:

```sh
python3 -m unittest -v test_delivery_analyzer
```

## Milestones

| criterion | meaning |
|---|---|
| `per_session_floor_20` | every stream decode rate >= 20 tok/s |
| `per_session_target_25` | every stream decode rate >= 25 tok/s |
| `aggregate_40` | run aggregate committed tok/s >= 40 |
| `rolling_10s_400_every_stream` | every stream's worst rolling-10s window >= 400 committed tokens |
| `overall` | `full` only when aggregate_40 and rolling_10s_400 both pass; else `target25` / `floor20` / `below` / `unverified` |

Each criterion is `passed`, `failed`, or `unverified`; a missing input metric
never becomes a pass. `full_certified` is true only for `overall == "full"`.

## Inputs and adapters

### 1. `observed-*.jsonl` (spellbreak-live-verify harness, `--observed`)

Parses `start` and `observation` events. These traces have no per-token
timestamps and `visible_events` is not a token count, so:

* `queued_ttft_ms` = `first_visible_ns / 1e6`, basis
  `client_send_to_first_visible` (arrival to first visible SSE at the client;
  includes queue wait and prefill). `enqueue_timestamp` is listed in `missing`.
* `decode_tok_s` = `(completion_tokens - 1) / ((eof_ns - first_visible_ns)/1e9)`,
  basis `client_visible_span_approx`.
* `avg_tok_s` = `completion_tokens / (eof_ns/1e9)` (same as the harness
  `client_completion_tokens_per_s`).
* `itl_ms` is null (`per_token_itl` in `missing`); `gaps` reports the harness
  visible-event gap summary (`n`, `longest_ms`, `p50_ms`).
* `rolling_10s` is `evidence: "unavailable"`, `worst: null`,
  `threshold_400_passed: null`; the rolling criterion is `unverified`.

### 2. wave3 JSON (`--wave3`)

Parses `cases[*].stream_results` and the harness `rolling_10s` proxy. The
harness expands SSE chunks proportionally to usage tokens, so:

* `evidence` is `summary-proxy` when a case has `rolling_10s`, else
  `summary-only`.
* `decode_tok_s` prefers the harness-reported value (basis
  `reported_decode_tok_s`), which uses `(completion_tokens - 1)/decode_s`.
* `rolling_10s` is passed through as `evidence: "proxy"` with
  `proxy_method: "harness_sse_chunk_expansion"`, `worst.tokens`,
  `worst.witness_offset_s`, `threshold_400_passed`; `missing` always includes
  `exact_rolling_10s_committed_window` and `token_timestamps`.
* Run aggregate prefers `max(t_end_ns) - min(t_start_ns)` over the case wall
  span (`aggregate_basis: "wall_clock_span"`); case-reported aggregates are kept
  under `reported`.

Re-score Wave 3 steady arms:

```sh
python3 delivery_analyzer.py run \
  --wave3 .../cand-c-v4b-steady-max3.json \
  --wave3 .../cand-c-v4b-steady-max8.json \
  --json-out wave3-rescore.json --md-out wave3-rescore.md
```

### 3. Canonical `delivery-trace/1` JSONL (`--canonical`)

One JSON object per line. Timestamps are integer nanoseconds on one monotonic
clock.

```json
{"schema":"delivery-trace/1","type":"run_start","run_id":"r1","arm":"max8","controls":{"suffix_store":{"state":"pinned","pinned":true}}}
{"type":"stream_start","stream_id":"s0","enqueued_ns":1000,"arrival_ns":900,"request_sent_ns":950,"prompt_tokens":83}
{"type":"token","stream_id":"s0","t_ns":1200,"committed":true,"token_id":123,"step_id":4,"rows":17,"draft_source":"DSPINE2"}
{"type":"token","stream_id":"s0","t_ns":1250,"committed":false}
{"type":"stream_end","stream_id":"s0","done_ns":2000,"eof_ns":2100,"completion_tokens":500,"finish_reason":"length"}
```

* Only `committed: true` tokens count toward committed tokens, ITL and rolling
  windows; non-committed draft events are ignored (counted in
  `extras.non_committed_token_events`).
* `queued_ttft_ms` prefers `first_token_ns - enqueued_ns`
  (`enqueue_to_first_token`), then `arrival_ns` (`arrival_to_first_token`),
  then `request_sent_ns`/client send (`client_send_to_first_visible`).
* `decode_tok_s` = `(completion_tokens - 1) / (last_token_ns - first_token_ns)`
  with basis `token_timestamps` (first token belongs to TTFT, matching the wave3
  harness convention).
* `itl_ms` = nearest-rank p50/p95/p99/max over consecutive committed token
  deltas.
* `rolling_10s` is exact: minimum committed-token count over half-open integer
  nanosecond windows `[a, a + 10s)` with `a` in `[first_token_ns,
  last_token_ns - 10s]` (same definition as
  `lab/rolling-155v4/rolling_core_v4.py`). A span shorter than 10s has
  `eligible: false` and no threshold verdict. The run's
  `worst_active_rolling_10s` is the minimum over streams of each stream's worst
  window, with the window start/end (absolute ns and seconds relative to the
  stream's first token) and the witness stream id.

## Controls: gateway suffix store

The gateway keeps a shared, scope-keyed suffix speculator store fed by emitted
tokens from every slot in the scope (`control-plane/src/ffi.rs:2647-2712`).
`0 cached` does **not** guarantee equal draft history across arms or repeats.
Every run record carries `controls.suffix_store` (`state`: `unknown` /
`unpinned` / `cleared` / `pinned`, `pinned`, `note`). Matched concurrent tests
must pin or clear the store between arms/repeats or record it as a control
variable; `--suffix-store-state` sets the recorded value.

## Matched-pair divergence records (`pair`)

```sh
python3 delivery_analyzer.py pair \
  --fw1 max3=.../cand-c-v4b-v3c-logs/fw1-trace.jsonl \
  --fw1 max8=.../cand-c-v4b-max8-logs/fw1-trace.jsonl \
  --slice max3=21:49 --slice max8=1:29 \
  --case-json max3=.../cand-c-v4b-steady-max3.json \
  --case-json max8=.../cand-c-v4b-steady-max8.json \
  --base max3 --other max8 \
  --runtime-tree-sha256 <baseline tree sha> \
  --out pairs/ --workload wave3-steady
```

* Rows are the steady requests (last 28 lines of each trace: max3 `21:49`,
  max8/stock `1:29` in 0-based half-open slice notation).
* With `--case-json`, trace rows are joined to `stream_results` by the client
  text digest `sha256(reasoning_content + "\n---\n" + content)`; rows are then
  paired by exact `prompt_token_ids` **within the same case**, which
  disambiguates prompts reused across S2/S4/S8 cases. Without case JSON the
  adapter falls back to occurrence-wise pairing by prompt ids across the slice
  and records `extras.pairing_method: "prompt_ids_occurrence"`.
* Output: `<out>/<pair_id>.json` (`divergence-record/1`, track `B`, target
  `spellbreak`, author `HALO-13`) plus `<out>/index.jsonl`.
* `comparison.first_divergent_index` is the first differing committed token
  index (0-based), or the shorter length when lengths differ (with `truncated`
  on the shortened side). Identical ids with different stop reason or committed
  count set `termination_mismatch: true`. Missing raw token ids yield
  `parity_verdict: "incomplete"` and `raw_token_ids` in `missing_evidence`.
* `comparison.divergence.class` is `undetermined` for `fw1-trace` rows because
  there is no per-step row/kernel/routing instrumentation; `routing` is only
  used with aligned row sets and recorded evidence. Track-specific fields
  (delivery summaries, row indices, case, pairing method) live in `extras`.
* Schema revisions 03:31Z–03:45Z fields that map from fw1-trace rows are
  populated: `workload.prompt_token_count`, `controls.draft_state_reset`
  (derived from the recorded suffix-store state), `controls.cache_state`
  (prefix cache cold/warm from `cached_tokens`), and per-side
  `prompt_tokens_consumed` / `truncated_input` / `answer_key_match`.
  Per-step fields (`verify_row_count`, `verify_count`, `rejected_count`,
  `journal_restore_count`, `kernel_path`, `draft_source`, `suffix_store_hits`)
  stay null with `steps: null` and are named in `comparison.missing_evidence`.
* `controls.suffix_store` and `controls.mode_selectors.suffix_store_state`
  record whether the shared suffix store was pinned.

## Limitations

* `fw1-trace.jsonl` has no step, row-shape, kernel, routing or logit records;
  the analyzer never infers them.
* wave3 `rolling_10s` values are harness proxies, not per-token measurements.
* observed traces cannot certify per-token ITL or rolling-10s windows.
* Hardware confirmation of the row-count-dependent arithmetic hypothesis
  requires a cluster run (Akame HALO-6); this tool only scores and pairs
  traces.
