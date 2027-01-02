# d133 | paired trial oracle vs pooled / rollback rivals

**Decision for MD1/A114.** A speed verdict needs repeat-level paired log ratios
over complete matched work, matching observation and workload path. Five pairs
minimum; ten when |ratio-1|<2%. Streaming 400-token work with complete elapsed
`arrival_first -> complete_final` and only then the events.md window/rate gate.
`fixture_md1.json` separates paired vs unpaired-run vs pooled-token vs
rollback-credit on one fixed contract.

## Contract and math (L1 + L2/L3 host)

Per stream/attempt: validate ordering, ticks in `[active_begin,active_end]`,
count token ticks, rollbacks between attempts. Repeat-level pair
`d_j = mean_stream ln(speed_c/speed_b)`, `speed = matched_tokens / complete_elapsed`
(first arrival -> final stop complete), `ratio=exp(mean d)`, 95% t CI with
df=n_pairs-1. Streams inside a repeat are averaged, never counted as extra
trials. Small threshold 2% matches the perf gate; n=5 vs 10 makes a tight-but-
underpowered 0.8% win rejected (`underpowered_small_5`).

Fail-closed: incomplete/truncated work, unequal target tokens, arm path or
observation-label mismatch, or delivery floor<400 / rate<40/s rejects the
comparison. Short <10s active span is censored `floor=None` with explicit rate
test; windows inspect start, last start and every `tick+1`. Rivals: attempt-pool
`tokens/active` expanded per token (iid √N), engine `(n-1)/(last-first)` from
metrics.rs, first/last tick hiding silence, steps/step-time, and rollback credit
adding `restored` tokens at zero restore cost.

G/H grounding: G scheduler `slack/steps_for` scales cold pace by
`decode_tok_per_step_x100` and records tokens per step; H still counts tokens as
unit steps. A spec baseline b=2 vs plain c=1 with step ratio r=0.6 is
`c/(b*r)=0.833`, while step/s looks 1.667x (`spec_step_rate`). G metrics
`compute_decode_tps_x1000` is `(output-1)/(last-first)` — engine-only. Original
B8 and v8 remain distinct; no model speed claimed.

## Observed (exact lines in `observed.txt`)

| Fixture | Balanced paired | Misleading rival |
|---|---|---|
| interrupted_runs (2/5 unrecovered 250/4s) | rejected n=3 incomplete; ratio 1.0 | first_last 1.119x CI 1.130–1.152 |
| rollback_skew (250→restore→retry 400) | 0.667x + delivery floor200/5s stall -> rejected | active 1.161x; rollback 1.607x CI 1.852–1.915 |
| missing_windows (400 in 4s, 6.5s stall) | 0.943x, floor350 rate fail | first_last/engine 2.500x |
| correlated_tokens 10 pairs (base const 8s) | ratio 1.033, CI 0.926–1.153 inconclusive | token CI 1.029–1.038 +3.3%; unpaired inconclusive |
| truncated_work 300/400 status=length | rejected n=0 | engine/first_last 1.250x |
| spec_step_rate b=2 vs c=1 r=0.6 | **0.833x slower** CI 0.833–0.833 | step-rate 1.667x; token modes also 0.833 |
| different_observation active 4s vs 10s, complete 11s | **0.909x slower** CI 0.909–0.909 | engine 2.500x; mixed labels rejected |
| different_paths 3 warm + 2 cold/warm | rejected path mismatch; warm matched 1.0 | pool 1.080x CI 1.072–1.079 |
| positive_3x | **3.000x faster** (5 pairs) | same 3x |
| positive_small_10 (+0.8%, 10 pairs) | **1.0080x CI 1.0079–1.0081** | naive CI wider 1.0060–1.0100 |
| underpowered_small_5 | rejected `small_effect_needs_10_pairs` | naive claims 1.008 |
| neg_zero (10 pairs) | 1.000 CI [1,1] inconclusive | inconclusive |
| neg_slow (10s vs 11s, 500 tok) | **0.909x slower** CI tight | same |
| window enum 2975 combos | exact match; edge floor2 stall9 p99 0 | |

Delivery details: missing_windows base floor400 p99 25ms stall25ms; candidate
floor350 rate false p99 10ms stall6510ms. Rollback candidate floor200/5000ms.
Different observation candidate active span4s censored but complete elapsed11s.

## MD1/A114 discriminating fixture (`fixture_md1.json`)

Each case is 10 repeats × 2 streams (400 tok/stream) or 5 repeats retry, with
`a114_measured` = `[{repeat, arm, elapsed_ns:[s0,s1]}]` ready to swap into A114's
`measured` result. `campaigns` rerun through `oracle.compare_campaign`.

1. `md1_paired_small_win`: common pair slowdown 7.8–9.8s + exact +0.8% cand.
   Paired: faster 1.0080 CI [1.0079,1.0081] n=10. Unpaired runs: CI
   [0.9679,1.0498] inconclusive (common mode washed detection). Token pool:
   1.0080 CI [1.0060,1.0100]. Thus pairing + small-n rule is the discriminator.
2. `md1_false_pooled`: base 8s constant, cand deltas sum +0.44/sd 0.15.
   Paired: 1.033 CI [0.926,1.153] inconclusive. Unpaired: [0.968,1.103]
   inconclusive. Token pool: point 1.022, log-token CI [1.0298,1.0364] **fake
   faster_significant**. Token-iid CI is ~20× too narrow (pair×arm interaction
   treated as 8000 independent tokens).
3. `md1_rollback_skew`: paired full wall 0.667x + delivery fail; naive active
   1.161x; rollback credit 1.607x. Do not pool dropped partial + restored
   tokens as delivered work or exclude restore/rollback wall.

## Reproduction / checksums / limits

`bash run.sh` verifies `INPUTS.sha256` (events.md + G/H scheduler/metrics),
runs core 9 with `flock limits/9`, ulimit -c0 -f16384, TMPDIR=here, compares
`observed.txt`, then `sha256sum -c SHA256SUMS`. Host timing 0.59 s, RSS 22108 KiB.
All 17 campaign checks plus 2975 window enumerations and unsorted-tick negative
control pass. No model/device run; synthetic ticks only; real traces need
native 409600 histories, guard-on task success, cold/warm/queued, S1–16+,
p99/rolling windows. Evidence: L1 estimator math, L2 fixture behavior, L3 host
oracle. Next named consumer: coordinator MD1/A114 paired-stat adapter; then
controller receipts + real comparison trace parser.
