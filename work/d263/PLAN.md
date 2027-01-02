# D263 PLAN — exact synthetic emit records, provenance, refusal at 64 KiB

Owner `work/d263`, core/lock 5, one job. Inputs read-only and manifest-bound:
Q/d241, Q/d242, Q/d236+supplement, Q/d253+supplement, Q/mf8,
`cycle/pinned/f20` manifest `5f8cee64b24b73c9f060687bcae5654b7c0ec7f1829aaf4935f25af0672e235a`.
No production activation, no per-token rows outside disposable fixtures; delta only
`runtime/src/decision_capture.hpp` and `runtime/src/spec_telemetry.hpp`.

## Hypothesis / rival

H1: the f20 candidate's synthetic path already has the real pre-decision record but loses it
in two framing/rendering seams: `build_step` early-returns on a pure-prefill step
(`record_count=0,status=0,!draft_work,dec_n=1`) and `render_json` omits POD `run` and
`emitted_in_run`; the 64 KiB check silently drops all decisions and falls back to v1. A small
delta (early-return predicate, two rendered fields, exact total-byte precheck, explicit
`decisions_refused` marker when over budget) fixes all three without touching ordinary output
or counters.

Rival: the prefill row is absent/garbled upstream (pick/chain/fields wrong), or the fix needs
a split/extra frame or a change outside the two headers. Disproof: source-extracted baseline
pure-prefill emits nothing while `dec_n=1`; max-width record `need <= kMaxDecisionJsonBytes`;
delta pure-prefill emits the expected pre-state row incl. `run`/`emitted_in_run`; ordinary
bytes hash-identical baseline vs delta; all prior suites unchanged.

## Reproduction and tests (all fixtures synthetic, core 5 via flock/taskset)

1. Bind f20 manifest + all Q manifests; hash pinned headers.
2. Source-extract f20 (`build_decision`, actual `note_decision` lambda, actual plain/spec emission
   loops, `TokenSink::emit`, `dec_picks` init) and opt in early (`enable_synthetic_decisions()`
   immediately after `configure`, before prompt/history appends). Compile once against baseline
   f20 headers, once against delta. Baseline must show pure_prefill frame dropped + JSON omits
   `run`/`emitted_in_run`; delta emits 1 decision with all D241 fields + provenance.
3. Multi-step cancellation: step1 pure prefill decision, step2 cancel(+planned)+prefill decision,
   step3 decode; verify dec_n resets, step_seq/run/eir join, cancel census/totals preserved.
4. Max numeric widths: all 32/64-bit max + eir=255; need <= kMaxDecisionJsonBytes; atomic cap
   need+1; need->0 untouched.
5. Exact 64 KiB boundary: construct records so line length == 65536 -> full `decisions` array,
   valid JSON, ≤65536; widen one decimal by one digit -> 65537 refused with explicit
   `decisions_refused` {count,need_bytes,limit_bytes}, base accounting/totals/health intact, v1
   fallback if no MF8 v2 key, valid ≤65536. Also 576+1 clamp refusal.
6. Explicit disabled + stop: disabled note ignored/no clamps/ordinary bytes identical;
   `stop_output()` scrubs, later hostile notes ignored, accounting retained.
7. Prior consumers: D242 host_control baseline/delta; D236 v5 on ordinary + refusal frame;
   D253 integration fixture reader (via v5/fixture); D241 verifier adapted (all fields + new
   provenance, 167/122/40 controls); upstream `test_spec_telemetry`, `_f10`, `test_step_profile`.
8. Failure accounting: write failure/overflow/clamp totals; determinism two runs.

## Deliverables

`patch/d263_decision_framing.patch` (only two headers), `delta/runtime/src/*`, source-extracted
`src/d263_harness.cpp`, `src/d263_controls.cpp`, `verify.py`, `run.sh`, out logs/hashes,
`REPORT.md` with expected vs observed, cost/RSS, gaps, named next test.
