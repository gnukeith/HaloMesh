# D235 REPORT — exact rolling delivery oracle and paired-scorer check

Assignment D, owner `work/d235`, lock/core 3, coordinator D integration consumer.
Evidence level **L1 math + L2 synthetic host only**. Nothing was committed, deployed,
built for a target, or run against a device, service, network, or real workload. No
[Local workflow details omitted.]

## 1. Input access and disposition

Manifests were verified read-only under the core lock.

| Input | Manifest / hash check | Disposition |
|---|---|---|
| `Q/events.md` | SHA256 `98144eaef0ad50ebc344cadb815d2447e078c10e89709aa81e5d62c6a692f03d` | Read |
| `Q/md1` | `manifest.sha256` OK; `nested.sha256` OK | Read/import only |
| `Q/d188` | `manifest.sha256` OK; delta touched none of `worst_window`, `rolling_10s`, `WINDOW_NS`, `MIN_ROLLING_TOKENS`, `client_receipt`, `first_engine_token`, `completion` | Read only; not rewritten |
| `Q/md2` | `manifest.sha256` OK | Read; no delivery scorer present |
| `Q/b-worker` | `manifest.sha256` failed only on missing `PLAN.md`; all other listed files OK | Read/import only |
| `cycle/pinned/md4` | `manifest.sha256` OK | Read/import only; not rewritten |

**Missing referenced input:** `Q/b-worker/PLAN.md` is absent from the supplied directory.
Only the absence was recorded; no other workspace or copy was accessed. `coord.log` in
the same input directory mentions a PLAN check from an earlier workspace, but it is an
archived claim and does not supply the file.

Input pins used by the integration script: `md1_controller.py`
`ee3336da…0fe8c2`, `md1_fixture.py` `01a8a7d3…0fe68`, pinned MD4 `md1_controller.py`
`80254210…0fea60e`, `md4_gate.py` `2f2fcd2b…23e6a3`, a114 `adjudicate.py`
`d9040522…3dba8`, d133 `oracle.py` `71c76063…c74a5`, b-worker `oracle.py`
`1969da8e…327227`, `debt.rs` `5f43d51d…47c3`. The script checks all of them.

## 2. Oracle contract and exactness

`work/d235/oracle.py` is independent of the pinned delivery functions. It consumes
explicit integer-nanosecond sessions:

- `active_start_ns`, `active_end_ns`, `completion_status`, `complete`;
- client arrival chunks `(time_ns, token_count)` plus separate engine/callback arrays;
- no wall clock, no randomness, no cross-domain subtraction.

Canonical policy in the oracle:

- Active interval is **`[active_start, active_end)`**. A client arrival is legal only in
  that half-open interval; `t < start` and `t > end` are invalid; `t == end` is reported
  as an explicit edge error under the open convention.
- A rolling window is exactly **`[s, s + width)`**. Token at `s` counts; token at
  `s + width` does not.
- Complete window starts are every integer `s` in
  `[active_start, active_end - width]` when `span >= width`. Both endpoints
  (`s=start` and right-limit `s=end-width`) are audited. `span = width-1` is censored
  with no complete window; `span = width+1` has starts at both ends.
- Exact minimum is enumerated at `start`, `end-width`, exit successors `t+1`, and
  entry-boundary neighbourhoods, then counted with `bisect_left`. The exhaustive
  selfcheck compares this against brute force over every integer start for `W=1..end`,
  `end=3..8`, `n=0..5`: **20,544/20,544 cases equal**.
- Qualification requires `complete` success, valid bounds, non-censored complete
  window, `worst_10s_tokens >= 400`, and exact integer rate
  `delivered * 1e9 >= 40 * (end-start)`. Cancelled, length-capped, and missing
  completion are `incomplete`/censored, never pass.
- Report fields include `floor` token count, `worst_start_ns`, `rate_ok`,
  `censored`, `initial_silence_ns`, `final_silence_ns`, `max_stall_ns`,
  `p99_inter_arrival_ns`, `p99_with_edge_silence_ns`, `p99_receipt_gap_ns`,
  `end_edge_tokens`, `errors`, `unknowns`, and `status`.
- Engine target commits and callbacks are accepted as separate inputs and are never
  used for delivery. A multi-token chunk at one timestamp expands to identical-time
  token arrivals; two chunks at the same timestamp sum.

Closed-end active convention is also computed in `oracle_closed_end`: `t == end` is
admitted in `delivered`/rate, but still never enters any `[s, s+width)` window because
the largest start is `end-width`. This isolates the only policy ambiguity in the
directive.

## 3. Deterministic corpus and observed oracle outcomes

`work/d235/artifacts/corpus.json` contains **24 cases / 25 sessions**, generated from
literal integer values with no seed and no wall clock. Every expectation is asserted
inside `oracle.corpus_summary`; all matched.

| Case | Oracle outcome | Floor | Rate | Qualified | Edge purpose |
|---|---|---:|---|---|---|
| `arrivals_0` | fail | 0 | false | false | complete window, zero arrivals |
| `arrivals_399` | fail | 399 | false | false | 399 boundary |
| `arrivals_400` | pass | 400 | true | true | 400 exact, active start |
| `arrivals_401` | pass | 401 | true | true | 401 boundary |
| `identical_timestamps` | pass | 400 | true | true | two chunks at same timestamp |
| `left_right_inside_window` | pass | 400 | true | true | tokens at `0` and `W-1` |
| `span_10s_minus_1` | censored | None | true | false | span `W-1`, no complete window |
| `window_right_open_399_401` | fail | 399 | true | false | token at `W` excluded from `[0,W)` |
| `span_10s_plus_1_right_limit` | fail | 399 | true | false | right-limit start `s=1` is worst |
| `us_window_right_open` | pass | 400 | true | true | microsecond-representable right-open check |
| `before_active_start_invalid` | invalid | 399 | false | false | arrival at `start-1` |
| `active_end_minus_1_counted` | pass | 400 | true | true | arrival at `end-1` counts |
| `active_end_exact_outside` | invalid | 400 | true | false | arrival exactly at `end` |
| `active_end_rate_padding` | invalid | 400 | false(strict) | false | 200 tokens at `end` pad closed-end rate |
| `pause_without_release` | fail | 0 | true | false | 5s uncovered pause, no release event |
| `missed_deadline_under_decode` | fail | 399 | true | false | one 10s window 399; average 66.7 |
| `initial_silence` | fail | 0 | true | false | 10s initial silence; average 40.05 passes |
| `delayed_final_chunk_before_end` | pass | 400 | true | true | final token at `end-1` raises floor to 400 |
| `delayed_final_chunk_at_end` | invalid | 399 | true | false | final token at `end` cannot raise floor |
| `cancelled_partial` | incomplete | 400 | true | false | `cancel` completion overrides numeric pass |
| `truncated_length` | incomplete | 400 | true | false | `length` cap cannot establish success |
| `truncated_missing_completion` | incomplete | 400 | true | false | missing completion is unknown, not pass |
| `disjoint_sessions` | fail / pass | 399 / 401 | false / true | false / true | same timestamps, no cross-session pooling |
| `domains_distinguished` | fail | 399 | false | false | engine/callback 400, client arrival 399 |

Full per-field audit is in `artifacts/results.json` and the readable summary
`artifacts/results.txt`.

## 4. Integration against existing paired scorers

The script imports pinned code read-only with `PYTHONDONTWRITEBYTECODE=1`, redirects
b-worker's import-only stdout, and calls:

- `Q/md1/src/md1_controller.py`: `worst_window`, `rolling_10s`, `analyse_arm`;
- pinned MD4 candidate `md1_controller.py` and `md4_gate.py`: `analyse_arm`,
  `matched_work`, `arm_rows`;
- pinned a114 `adjudicate.py`: `delivery`;
- pinned d133 `oracle.py`: `delivery`, `validate_run`, `stream_state`, `balanced`;
- `Q/b-worker/oracle.py`: `check` (in-process, stdout redirected).

No input file was executed as a script; module import and function calls did not write
to any input or to global state.

### Agreements

- On every well-formed complete strict-open case where a floor was available, md1
  `worst_window`, a114 `delivery`, and d133 `delivery` matched the oracle:
  **64 floor comparisons, 0 mismatches**.
- b-worker `oracle.check` matched all microsecond-representable cases except the
  explicit initial-silence case below: **15 comparisons, 1 mismatch**.
- On the default md1 fixture arm (600 steps, 2 streams), both oracle and md1 produce
  floor **1124** and worst-start equal for both streams; max stall is **20,199,100 ns**
  equal. The MD4 `arm_rows` projection preserves exactly:
  - client ticks length **1350** == expanded `client_receipt` ticks;
  - engine ticks length **1350** == `target_commit` timestamps;
  - callback ticks length **600** == `callback` timestamps;
  - client/engine/callback domains remain distinct; MD1 fixture floor stays 1124.
- Moving engine commits and callbacks to step starts in the md1 fixture changes no
  client floor: floors remain `[1124, 1124]`, status `ok`. Client receipt is the
  delivery domain in md1 and MD4 projection; md1 rolling run on the
  `domains_distinguished` case gives floor 399 for client ticks and 400 for engine
  ticks, so callers must not feed engine ticks.

### Findings for coordinator D (no rewrites performed)

1. **F1 critical policy gap — d133 accepts censored short spans as delivery-ok.**
   - Smallest single-session witness: `span_10s_minus_1` (`[0, W-1]`, one chunk of 400
     tokens). Oracle: `censored`, floor `None`, rate true, qualified false. md1
     `rolling_10s`: `eligible_10s=false`, `passed_400=None`; `worst_window` raises
     `ValueError: span shorter than window`. a114 delivery: floor `None`,
     censored true. d133 delivery also returns floor `None`, censored true, rate true.
   - d133 `stream_state` reports `complete: true`, and `balanced` reports
     `adequate: true`, `delivery_ok: true` for five such censored pairs, rejecting
     only for `small_effect_needs_10_pairs`.
   - With 5 pairs where base active span is 8s and candidate is 4s (both 400 tokens,
     both censored, both work target 400), d133 `balanced` returns
     `delivery_ok: true`, `adequate: true`, `qualified: true`, `verdict: "faster"`,
     `ratio: 2.0`, 95% CI `[2.0, 2.0]`. Zero complete rolling 10s windows exist in
     either arm. The paired scorer can therefore qualify a speed verdict on fully
     censored delivery.
2. **F2 critical — md1 completion status is ignored for cancellation/length.**
   - In both Q md1 and pinned MD4 md1 `analyse_arm`, replacing every `completion`
     status with `cancel` or `length` leaves `status: "ok"`, `gates_floor: true`,
     `gates_evidence_complete: true`, stream floors `[1124, 1124]`.
   - Removing completion leaves `incomplete` and `evidence_complete: false`.
   - This conflicts with directive "truncated output and reasoning-only caps cannot
     establish task success" and with cancelled-partial scope. The D188 delta does not
     touch this path (timing-token scan returned `[]`).
3. **F3 high — active-end receipt convention is inconsistent across scorers.**
   - Canonical open oracle on `active_end_exact_outside` (`400` at `0` + `1` at
     `active_end`): `invalid`, strict delivered 400, end-edge 1; on
     `active_end_rate_padding` (`400` at 7s + `200` at active 15s): invalid, strict
     rate 26.67 tok/s false, closed-end rate 40 tok/s true, floor 400.
   - d133 `validate_run` accepts a tick exactly at `active_end` (`validate_run` returned
     ok), then `stream_state` raises `Invalid: ticks` because `delivery` requires
     `t < end`. a114 `delivery` raises `Invalid: delivery order` for the same end tick.
   - md1 `rolling_10s` silently filters `t == end` from windows, while `analyse_arm`
     counts that receipt in `delivered_tokens` and rate and returns status `ok`.
     In the md1 fixture, moving one 3-token receipt to completion gives:
     `delivered_tokens 1350` vs strict-active 1347, floor 1124, status `ok`; oracle
     open marks it `invalid` with end-edge 3.
   - The directive explicitly forces `[s, s+W)` for windows (a token at `active_end`
     cannot enter any complete window under either active-end convention). It does not
     state whether `active_end` itself is in the active interval. D must pin one
     convention and make delivered/rate/validity consistent; otherwise an end-edge
     receipt can pad rate or make a trace valid under one scorer and invalid under
     another.
4. **F4 high — b-worker ignores initial silence and cannot represent 1ns edges.**
   - b-worker `oracle.check` takes only `times` and `done` in integer microseconds and
     starts its window audit at `ns[0]` (first arrival), with no active-start input.
   - On `initial_silence` (active `[0,20s]`, 801 tokens at 10s), oracle floor is **0**
     (fail; initial window `[0,10s)` empty) and initial silence = 10s. b-worker
     `oracle.check` returns `[801, 0]` because it audits only from the first arrival.
   - b-worker Sink logs callback emission times, not a separate client receipt, and its
     microsecond API cannot represent the `±1ns` corpus boundaries (`t=1` or
     `end-1ns` cases are skipped or outside its precision). It is not a substitute for
     a client-arrival active-start gate on nanosecond evidence.
5. **F5 medium — p99 definition differs by one rank.**
   - md1 fixture token p99: md1 `20,175,800 ns` vs oracle nearest-rank
     `20,176,500 ns` (difference 700ns); receipt p99 matches `20,187,100 ns`; max stall
     matches `20,199,100 ns`. md1 uses `round(0.99*(n-1))`; oracle and d133/a114 use
     `ceil(0.99*n)-1`. Report both definitions explicitly; directive names p99 but
     does not select rank/rounding.
6. **F6 high — d133/a114 active-end throw vs d133 validator is internally split;**
   see F3. a114 has no `validate_run` export; its trace parser checks clocks and then
   `check_stream` requires `not stats["censored"]` and `floor >= 400`
   (`adjudicate.py:123-125`). It rejects the short span at that higher level, unlike
   d133 `balanced`.
7. **Information — md1 `worst_window` raises on span<10s while `rolling_10s` returns an
   ineligible record; d133/a114 return censored dictionaries.** High-level tests must
   assert final refusal/censored outcome, not only exception type or floor `None`.

## 5. Endpoint convention verification against the directive

| Boundary | Directive rule | Oracle | Observed paired scorers |
|---|---|---|---|
| Window left edge | `[s, s+W)` includes `s` | `arrivals_400`: 400 at 0 -> floor 400 | md1/a114/d133 match |
| Window right edge | excludes `s+W` | `window_right_open_399_401`: 399 at 1, 2 at W -> floor 399; `us_window_right_open` -> floor 400 | md1/a114/d133/b-worker match on available us case |
| Complete start left endpoint | start is audited | `window_right_open` and `arrivals_400` | all match |
| Complete start right-limit | `s = end-W` is audited | `span_10s_plus_1_right_limit`: floor 399 at `s=1`, not 401 at `s=0` | md1/a114/d133 match; b-worker cannot represent 1ns |
| Span `W-1` | no complete window | `span_10s_minus_1`: censored | md1 rolling ineligible; a114/d133 floor None; d133 balanced still accepts (`F1`) |
| Active start `A` | arrival at `A` counts | `arrivals_400`: floor 400 | md1/a114/d133 match |
| Active start `A-1` | outside `[A,B)` | `before_active_start_invalid`: invalid | a114/d133 refuse; md1 rolling silently filters |
| Active end `B-1` | inside last window | `active_end_minus_1_counted`: floor 400 | md1/a114/d133 match |
| Active end `B` | directive only fixes window `[s,s+W)`; active-end membership is not explicit | open invalid; closed admissible in delivered/rate but never in floor; `active_end_rate_padding` differs | d133 validator accepts then delivery throws; a114 throws; md1 rolling drops from floor but `analyse_arm` counts in delivered and returns ok |
| Pause without release | silence remains active | `pause_without_release`: initial/floor 0 fail with average 40 pass | all primitives compute same floor on client ticks |
| Initial/final silence | full stall accounting | `initial_silence` floor 0; max stall includes both ends | md1 fixture max stall matches; b-worker misses initial silence (`F4`) |
| Delayed final chunk | arrival time, not finish time | `delayed_final_chunk_before_end` floor 400 pass; `..._at_end` floor 399 / invalid | md1/a114/d133 floor agreement when accepted; end-edge split in `F3` |
| Disjoint sessions | independent sessions | `sess-fail` floor 399 fail, `sess-pass` floor 401 pass at same timestamps | per-session oracle; md1/md4 use per-stream receipt arrays; no pooling in checked paths |
| Domains | client arrival only | `domains_distinguished`: client 399 fails despite engine/callback 400 | md1 on client ticks 399, engine ticks 400; MD4 projection separates domains; b-worker uses callback sink only |

**Directive disposition:** half-open windows `[s,s+W)` and both inclusive candidate
start endpoints are settled and all available implementations agree on them. The only
endpoint policy not settled by the directive text is whether an arrival exactly at
`active_end` belongs to the active interval. Existing code is split (md1 admits and
counts it in delivered/rate; d133/a114 reject it inside delivery; d133 pre-validator
admits it). Coordinator D must pin either open `[A,B)` or closed `[A,B]` and require
delivered, rate, and floor to use that same convention.

## 6. Smallest policy-sensitive difference

**Smallest single-session time-boundary witness:** `span_10s_minus_1`
(`active=[0, 9,999,999,999] ns`, one client chunk `[0,400]`, complete success).

- Oracle: `censored`, floor `None`, rate true, qualified false.
- md1 `rolling_10s`: ineligible, `passed_400=None`; `worst_window` raises.
- a114 `delivery`: floor `None`, censored true, rate true; higher-level trace gate
  requires not censored.
- d133 `delivery`: floor `None`, censored true, rate true; `stream_state.complete=true`;
  `balanced.delivery_ok=true`. Two all-censored arms can produce
  `qualified=true, verdict="faster"` (`F1`).

A second, even smaller data change (one status field) is **`completion.status:
"ok" -> "cancel"`** on a 10s/400-token session: oracle and d133 mark incomplete; md1
`analyse_arm` remains `ok` with floor 1124 (`F2`). Both minimal witnesses are included
in the direct integration check.

## 7. Reproduce / direct integration check for D

Run from the assigned worktree; the script itself takes lock 3, pins to core 3, sets
`ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, and TMPDIR inside `work/d235/tmp`:

```bash
bash work/d235/run.sh
```

Equivalent explicit invocation:

```bash
Q=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1
PINNED=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/md4
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/3 taskset -c 3 \
  python3 -B work/d235/integration_check.py --q "$Q" --pinned "$PINNED" \
  --artifacts work/d235/artifacts
```

Observed exit 0, `d235 integration OK; cases=24 sessions=25 differences=10`. Outputs:
`artifacts/corpus.json`, `artifacts/results.json`, `artifacts/results.txt`.
`manifest.sha256` binds PLAN, REPORT, scripts, run command, and outputs.

**Named next test for coordinator D (integration owner):**

1. Add `oracle.audit_session` cases `span_10s_minus_1`, `active_end_exact_outside`,
   `active_end_rate_padding`, `cancelled_partial`, `truncated_length`,
   `initial_silence`, `window_right_open_399_401`, and `us_window_right_open` to the D
   integration suite against the pinned MD4 + D188-patched controller.
2. Require `d133.balanced` to set `delivery_ok=false` (or otherwise refuse) whenever
   either arm has `delivery.censored=true`/`floor=None`; verify the both-censored 2x
   campaign cannot produce `qualified=true`.
3. Require md1/pinned MD4 `analyse_arm` to reject `completion.status` in
   `{cancel, length, failed}` (or map to incomplete) and preserve the missing-completion
   incomplete behavior; verify cancellation/length mutations no longer return `ok`.
4. Pin active-end membership; if open `[A,B)`, reject end-edge receipts in md1
   delivered/rate and d133 pre-validation; if closed `[A,B]`, explicitly keep end-edge
   receipts out of every `[s,s+W)` floor while defining their rate contribution and
   update the d133 validator/delivery mismatch. Do not merge D188/MD4 until this
   policy is frozen.
5. Keep b-worker's callback/microsecond scope separate; add an active-start parameter
   or upstream initial-silence fixture before using its oracle as a client delivery
[Local workflow details omitted.]

## 8. Cost, uncertainty, gaps

- Oracle selfcheck: 20,544 exhaustive small-grid cases; corpus: 24 cases/25 sessions;
  integration runtime observed 1.08s uncontended (7.76s including lock wait); fixtures
  are bounded (largest 801 tokens per session); peak RSS was not measured; no large
  outputs or generators.
- No hardware, model, checkpoint, cluster, network, or full trace execution. a114
  high-level trace gate was source-checked, not run with a 440-token tape; its
  `delivery` primitive was directly run. b-worker Rust `debt.rs` audit was read, not
  compiled/run (no Cargo permitted); its Python `oracle.check` was directly run.
- D188 patch was not applied or rewritten; static token check confirms its delta
  contains no timing/status code, so findings apply to the unmodified base and remain
  to be verified after D188 integration by D.
- `Q/b-worker/PLAN.md` is missing; no reconstruction attempted.
- Synthetic fixtures are not qualified performance evidence; no speed claim is made.
