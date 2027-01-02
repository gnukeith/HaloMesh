# D224 PLAN — independent vectors for valid and injected pairs through both scoring entries

Assignment D224 (critical D engineering), sole writable destination `work/d224`,
[Local workflow details omitted.]
Inputs verified accessible before work:
`Q/d188`, `Q/md4`, `Q/md1`, `Q/a146`, `cycle/pinned/md4` (all supplied
`manifest.sha256` files verify). No missing input.

## Decision and falsifier

Decision: does the D188 delta on the pinned md4 candidate make both scoring entries
(`md1_controller` step-commit scoring and `md4_gate` / d133 client timing scoring)
accept one valid pair and reject every injected evidence defect, including the
0.93837 vs 1.11086 paired-estimator flip?

Falsifier: any of the following falsifies the current pin:
- the independently constructed valid pair is rejected by either scoring entry, or
  the exact client timing oracle disagrees with md1/d133 expected values;
- any named injected defect still produces `outcome` in (`change`, `no_change`),
  a scored pair (`ratio`/`log_ratio` non-null), `usable_pairs > 0`, or an accepted
  md4 verdict where the contract requires refusal;
- the 0.93837 vs 1.11086 flip is reachable (accepted replay with changed paired
  verdict from mismatched prefill profile/recipe);
- any failure exit differs from the frozen expectations (e.g. exception instead of
  refusal, refusal with the wrong gate, stale result file).

## Method

1. Private copy: `work/d224/private/scratch` is a copy of `pinned/md4/candidate/scratch`;
   only `md1_controller.py` is patched with `Q/d188/md1_controller_delta.patch`
   (`80254210...` -> `7ad555b4...`). `md4_gate.py`, `md4_rehearse.py`,
   manifest, fixture, inputs and vendor modules remain byte-identical to the pin.
2. Independently construct one bounded synthetic pair (2 streams, 100 steps,
   deterministic integer times, unique tokens, all required events) with exact client
   timing oracle computed directly from event times (`arrival` to `completion` and
   client receipt ticks), and verify md1 `pair_result` and md4/d133 paired scoring
   produce finite exact expected values.
3. Run the valid pair through both entries: `md1_controller` (`analyse_arm`,
   `pair_result`, `run_comparison`) and `md4_gate` (`derive_pair`, `derive`,
   `arm_rows`, `paired_gate`, `combine`, plus fresh-sealed attempt/replay where the
   recipe API permits).
4. Inject each named defect into private in-memory/file vectors and record the exit:
   interrupted arms, cache generation changes, warm attach mislabeled cold, shared
   history, prefill divisor, missing completion, no visible event, stale restore,
   shortened rolling window, per-stream gap, one zero gap.
5. Test the `0.93837` vs `1.11086` flip using the slow fixture
   (`base_period_ns=18_000_000`, `prefill_ns=2_000_000_000`) and the one-field
   recipe/profile mismatch through `md4_gate.run_attempt`/`replay`; record whether
   it reproduces and the smallest witness.
6. Produce `REPORT.md`, executable `test_d224.py`, raw logs, vector JSON and
   `manifest.sha256`; identify the smallest unhandled input for coordinator D.

## Scope, cost, bounds

All execution one core via `flock -x cycle/limits/2 taskset -c 2`, `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR` under `work/d224/artifacts`, bounded synthetic
fixtures only (no real service, hardware, weights, target or network). Expected run
time is a few seconds to tens of seconds; peak RSS far below 450 MiB; scratch below
64 MiB. L2 fixture evidence only; no speed or qualification claim.

## Retention

Keep `PLAN.md`, `REPORT.md`, `test_d224.py`, `private/`, `artifacts/`, and checksums.
No pinned input or tracked file is modified. Any failed/unhandled case is preserved
as the smallest executable witness in `artifacts/vectors.json` and the report.
