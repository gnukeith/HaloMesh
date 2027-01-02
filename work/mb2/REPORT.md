# REPORT.md — mb2 (B2 critical scheduler comparison)

Lane: work/mb2, isolated worktree, core 0, one job, no network, no HIP, no Cargo, no service.
Nothing outside work/mb2 was written; no commit was made; no input was edited.

## Decision this lane informs (coordinator answer 4)

For eight concurrent decode streams at 409,600-token histories, when one stream's draft
misses at the **first** position: is a repair step worth taking against the already-supported
no-retry baseline, and if so is it cheaper to repair **synchronized** (all eight slots in the
repair step) or **isolated** (only the failing slot)?

## Answer in counts

One injected first-position miss, 8 streams, `spec_max_active=8`, `spec_multi_k=2`,
12 base steps, greedy. Identical for all eight rotations of which slot misses (asserted).

| arm | extra cohort steps | failing stream | each of 7 peers |
|---|---|---|---|
| no-retry (baseline, already supported) | 0 | 34 tokens / 36 verify rows / 24 drafter rows | 36 tokens, 0 stalls |
| synchronized repair | +1 | +1 step, +3 verify rows, +2 drafter rows, **+3 tokens** | +1 step, +3 rows, +2 drafter rows, **+3 tokens**, 0 stalls |
| isolated repair | +1 | +1 step, +9 verify rows, +8 drafter rows, **+9 tokens** | +0 steps, +0 rows, **+0 tokens, +1 stall** |

Cohort totals: no-retry 96 slot-steps / 288 verify rows / 192 drafter rows / 286 tokens;
synchronized 104 / 312 / 208 / 310; isolated 97 / 297 / 200 / 295 with 7 peer stalls.

Per cohort step (counts only, **not** a speed claim): 23.833 tokens/step baseline,
23.846 synchronized, 22.692 isolated. Isolated is 4.8% lower per step than baseline even
though the failing stream gains nine tokens, because seven peers lose a step of progress.

## The decisive production facts behind those counts

1. **`SeqState::draft_cap` returns `kSpecMaxDrafts` when `active <= 1`** and returns
   before the EMA/backoff logic. A one-slot step therefore drafts at `dspine2_k` (8) even
   for a backed-off stream, while any eight-slot step caps every stream at
   `spec_multi_k` (2). That is why the isolated repair step is 9 verify rows wide and the
   synchronized one is 3. Source: `runtime_internal.hpp` `draft_cap`,
   `spec.cpp` `plan_drafts`, `engine.cpp` `batch_draft_counts`.
2. **With the default `spec_max_active = 3` an eight-stream batch drafts nothing at all.**
   Measured: 0 drafter rows, 1 verify row and 1 committed token per stream per step. A
   synchronized repair step under that config is just another plain decode step (+1 token for
   everyone). The isolated step is the only drafting that occurs anywhere in the cohort
   (+9 tokens for the failing stream, 8 drafter rows, 7 peers stalled).
3. **Production already contains a synchronized repair, at plan level.**
   `resolve_drafts` rebuilds the whole row array when any slot's realized width differs from
   its granted width. Exercised: one slot stopped at depth 0 with deferred offers, and the
   plan went 24 rows to 23 rows with every slot re-laid-out. There is no per-slot variant.
4. **A cancel slot does not disable speculation** for the rest of the batch
   (`batch_draft_counts` skips `kind == 3`); the cancellation scenario kept 7 slots drafting.
5. **The Pass-1 packet is sized by planned per-slot counts, not by realized stops.**
   Batch step: 8 slots, `max_count` 2, trimmed 524,288 to 131,072 bytes per rank.
   Isolated step: 1 slot, `max_count` 8, untrimmed 65,536 bytes. An early stop by one slot
   did not shrink the collective.

## Hypothesis vs rival

- H (isolated wins): the isolated step is wider for the failing stream at one slot's rows.
- R (synchronized wins or ties): the engine is lockstep, so an isolated step still costs every
  rank one step; seven peers then pay a stall instead of progressing, and the extra width is
  an artifact of `active <= 1` rather than a repair benefit.

**Result: H holds only for the failing stream, R holds for the cohort.** Isolated repair moves
+9 tokens to one stream; synchronized repair moves +24 tokens to eight streams for the same
one extra step. Isolated repair is not a like-for-like width comparison, because the width it
buys comes from the `active <= 1` bypass.

## Conditions for a total improvement (falsifiable)

Isolated repair is a total improvement only if **all** of these hold, and this lane measured
none of the time-dependent ones:
- the seven peers' one-step stall costs less than the 24 tokens a synchronized step would have
  produced for them (needs a measured step time; unknown here);
- the failing stream actually accepts in the isolated step (false in the all-miss scenario,
  where it spent 8 verify rows and 7 drafter rows for +1 token);
- the wider solo width does not destabilize the adaptive state it bypasses.
On counts alone, isolated repair never beat synchronized repair on cohort tokens in any
scenario run here.

## Negative results

- `suffix128-one-miss` produced the same counts as the learned path: this synthetic
  409,600-token history has no repeat inside the 65,536-token ring, so `ngram_draft` never
  qualified and the suffix branch was not exercised. The deferred-offer machinery ran.
- Under the default cap the cohort does no drafting at all, so any repair argument that
  assumes speculation is active in an eight-stream batch is void for that configuration.
- Isolated repair in the all-miss scenario is pure waste: +1 token for 8 verify rows and
  7 peer stalls.

## Overhead of the repair itself

One extra cohort step in both repair arms. Synchronized: 24 verify rows + 16 drafter rows.
Isolated: 9 verify rows + 8 drafter rows, plus 7 peer stalls. Plan-level repair
(`resolve_drafts`) re-lays-out every slot's rows whenever one slot's width changes.

## Evidence level

L2 deterministic simulation of shipped decisions, L3 host prototype of the decision core.
Not L4+: no device, no service, no elapsed-time claim. Draft tokens, step probabilities and
target picks are synthetic and injected; greedy only, so `greedy_commit_count` is exact
integer work. No target distribution was observed and no proposal used a future token.
No service time is modeled; counts and any time-based claim are kept separate on purpose.

## Test, disproof and negative control

- Command: `work/mb2/run.sh` (extract, build, run), `work/mb2/run.sh --negctl` for the
  control alone. Build is g++ 16.2.1, `-std=c++20 -O2 -DNDEBUG`, no fast-math, no FP
  contraction, exclusive `flock -x cycle/limits/0 taskset -c 0`.
- Disproof: if isolated repair never yields more committed tokens for the failing stream than
  no-retry, or if its peer stalls exceed the synchronized arm's peer cost, H is refuted. The
  first half holds in every scenario; the second half holds in every scenario.
- Negative control: the failing stream is hidden (dropped from every later batch and from the
  reported aggregate). The audit recomputes every per-stream total from the step log and
  checks eligibility coverage; it rejected the hidden variant in 3/3 arms
  (`eligible stream 3 absent from base step 6`). If the audit ever passes on the hidden
  variant the program prints `NEGATIVE CONTROL BROKEN` and exits non-zero.
- Assertions in the binary: the injected miss commits exactly one token; the isolated repair
  step has exactly one slot and the synchronized step exactly eight; every peer either
  progresses or stalls and never disappears; rotation invariance over all eight slots; no
  drafting at all under the default cap.
- Determinism: two consecutive runs produced byte-identical output. Peak RSS 16,992 KB
  (limit 650 MiB), wall time 0.01 s, 1 job, 1 core.

## Limitations

- The DSpine2 drafter body is a boundary stub re-hosted exactly as the quotas lane re-hosted
  it; only the extracted production lines are real. KV rollback after a rejection is not
  modelled (`processed` advances by the committed count, as in the quotas fixture).
- One rank is modelled. Cross-rank agreement is the quotas lane's subject, not this one.
- The extracted line ranges are pinned to `cycle/pinned/y10/candidate`; the same ranges do
  not extract the same functions from `pinned/y10/base` or `reference-v8` (line numbers
  differ). The solo verify branch itself exists in v8 as well
  (`reference-v8/kernels/runtime/src/engine.cpp:1867`).
- Converting any of these counts into tok/s or into the 400-tokens-per-rolling-10-seconds
  floor needs a measured step time. This lane has none and claims none.

## Next named consumer

Coordinator answer 4. Follow-up results go only to the coordinator.
