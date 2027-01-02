# D221 plan — protect active decode and concurrent cold progress without earlier refusal

Development research only. L2 deterministic integer replay plus a source-derived Rust
test and minimal H delta handed to coordinator B; no cargo/Rust build, target, network,
service, commit or approval in this lane. One writer, lock 11, one job.

## Decision

H (`review/reference-v8/control-plane/src/{ffi,scheduler}.rs`) resets `DecodeWindow`
on a standalone cancel/expiry engine step (`begin_step` sees a non-consecutive global
step id), records only mixed-with-cold tokens, so the delivered stream can contain 399
tokens in a complete 10 s window. D172 keeps the window and records every committed
decode token, but its minimum catch-up grant (16 rows) after the 25 ms interruption
inflates `ema.prefill_us_per_tok` (the mixed sample `(chunk + n_decode) * row / chunk`
charges marginal decode rows to the row estimate), forcing progressively smaller chunks
and refusing the cold request at 5.81 s vs H's 10.46 s on the 9750 us / two-decoder
schedule.

Proposed alternative (D221-P): keep D172's truthful window accounting (retain history,
record every committed decode-turn token, honest right-limit/duplicate check, pace-aware
slack; `MixedBudget::grant` byte-identical, no constant/gate change). Add a **control**
decision at batch selection: while decoders and a cold prefill are active, if the gate's
grant for the cold sequence is absent or below the stable chunk target (`row/5 + 1`
rows, the point where the EMA sample no longer raises `prefill_us_per_tok`) and a pure
decode step still leaves room under `MIXED_GAP` progress age, run a real decode batch
instead of the mixed batch. Pure decode steps deliver real decoder tokens, do not
update the mixed prefill EMA, rebuild deadline lead, and are bounded by the existing
250 ms progress-age limit in the gate. A queued cold arrival stamps its progress anchor
at actual admission (door lease accounting unchanged) rather than at submission.

## Current full path / cost (source-traced)

- A155/b-worker 2-decoder fixture: parked 15-row helper, two 128-row tails with
  409472 warm rows, cold 409600-row miss arriving at 86200 us, 9750/10000 us decode,
  250 us per row, +2000 us mixed fixed. B-worker coord.log (pinned run) shows H purge
  9750: 399-token violating stream windows, cold refused 10.4647 s; D172 purge 9750:
  0 violating windows via catch-up but cold refused 5.8096 s after 8344 rows.
- Root cause of D172 regression: small mixed chunks (`k < row/5 + 1`) raise the row
  EMA; once row rises above 250 the next 25 ms grant falls to 50 rows, raising it
  further; the fixed 2x tool-reserve deadline then cannot be met.

## Work to remove / keep

Do not touch pinned inputs or tracked source. In the delta: remove nothing from
`MixedBudget::grant`; D172-like replacement of `DecodeWindow` step-id clear and
`run_mixed_batch` begin_step; add one control predicate and call it from the worker
loop. No artificial sleeps, no queue bypass, no admission-accounting change.

## Assumptions and counterargument

- Mixed engine cost model from Q (decode + 2000 + (cold_rows + n_decode) * row) and
  per-step 1 token on the slowest stream; divergent streams use different accepted
  token counts/anchors, but all share the engine step cost.
- Counterargument: pure decode steps spend decoder output allowance faster than mixed
  steps relative to cold rows, and hold the cold progress deadline at risk. The replay
  must show cold completes (or never refuses earlier) within 8192 output tokens at
  2/4/8 decoders and with multiple interruptions; if no control satisfies both fixed
  deadlines and the 8192 allowance, report a minimal witness plus the exact budget for
  smaller/faster step sizes.

## Falsifiers (must fail on H/D172 and pass on D221-P where expected)

1. Any complete rolling 10 s window on any decoder stream with <400 committed tokens
   (half-open and right-limit, integer nanoseconds), or any terminal silence gap
   >250 ms during active decode.
2. Cold request refused earlier than the H control (10.46 s at purge 9750), or refused
   at all while the fixed-call feasibility schedule exists; or cold first-token times
   61,200/86,200 us altered.
3. Any grant outside [16,512], any chunk cap breach, >8192 emitted tokens per decoder
   before cold completion, any leaked lease/running/KV door accounting, or any
   uncharged refusal.
4. H must reproduce the 399 floor violation; D172 must reproduce the early refusal;
   negative controls (no interruption, 10000 us decode, no reserve) must stay green.

## Deliverables (all under work/d221)

- `replay.py`: independent deterministic integer replay of H, D172 and D221-P across
  purge/expiry after 40 events, 25 ms interruption, multiple delayed steps, divergent
  decoder speeds, 2/4/8 decoders, queued cold arrivals; emits per-stream min/right-limit
  rolling windows, worst gap, all refusals, cold time and door accounting.
- `d221_policy.patch`: minimal unified diff against H `src/scheduler.rs` + `src/ffi.rs`
  (+ updated existing scheduler test) implementing D221-P.
- `generate.py` + `d221_test.rs`: source-derived Rust integration test generator for
  coordinator compilation on pinned H and patched H.
- `REPORT.md`, `manifest.sha256`, captured outputs.

## Verification performed in this lane

Python integer replay under `flock -x cycle/limits/11 taskset -c 11`, patch dry-run and
byte round-trip on a private H copy under work/d221, hash checks of inputs and patched
sources, static Rust review. No compilation, no cargo, no hardware.

## Future isolated hardware protocol (not run)

After coordinator builds and runs the Rust test on a dev copy, a matched native replay
(mock vs real engine) must record arrival, admission, first token, per-step duration,
rolling delivery, refusals and output-token counts before any speed/quality claim.
No full-model or hardware baseline exists in this study.

## Retention and fallback

Failure to keep cold within the 8192 allowance or to avoid earlier refusal without gate
changes rejects D221-P and falls back to H + D172 accounting with the minimal witness
and budget reported, not a silenced gate or shortened prompt.
