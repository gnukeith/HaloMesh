# REPORT — mb1 · Department B · concurrent cold-cohort admission

[Local workflow details omitted.]
no network, no devices, no upstream builds. Inputs read-only: G = reference-wave8/control-plane,
H = reference-v8/control-plane, V = reference-v8/kernels. Core 2 lock, one job.

## 1. Decision this answers

For eight simultaneous sessions of 409,600 independent cold input tokens plus
generation, cancellation and reentry: what are the **actual first grants**, what is the
**estimated prefill cost** the engine itself uses, and when does the batch go from
**mixed to pure decode** — separating refusals, queued work and real starvation.

## 2. Reconstructed path (read from source, not assumed)

Cold classification is a hard constant, not a heuristic:
`COLD_PREFILL = 409_600`, `SHORT_PREFILL = 1_024` (H `src/ffi.rs:2271-2272`). A sequence
with `total >= COLD_PREFILL` is "cold" and is the only thing the mixed gate protects.

Dispatch (H `src/ffi.rs:4707-4727`): mixed when a decoder and a prefill sequence coexist
and mixed batches are on; `HALOMESH_MIXED_BATCH` defaults to **true** (`src/main.rs:295`).
With no decoder the loop runs `run_prefill_batch`, and `choose_prefill`
(`src/ffi.rs:3955-3982`) sorts `prefill_offset == 0` **last**, so a started sequence is
finished before any other one starts. One session therefore prefills alone, in
`solo_prefill_chunk` = 4,096-token chunks, for 100 steps.

Estimated prefill cost — the engine's own model (H `src/scheduler.rs:759-764`):

```
fixed      = decode_ema + MIXED_FIXED_US(2000) + row * n_decoders
cost(rows) = fixed + row * rows
minimum    = cost(16)          row = ema.prefill_us_per_tok
```

Grant gate (`src/scheduler.rs:771-790`), in this order:

1. `minimum*FLOOR + extra*2 > WINDOW` (FLOOR 400, WINDOW 10 s) → refuse
2. `minimum + tool > MIXED_GAP` (250 ms) → refuse
3. `limit = min(step, MIXED_GAP - age)`, `age = now - active[cold].progress_at`
4. `rows = (limit - fixed) / row`, capped at `min(512, 8192 - n, request.prefill_chunk)`
5. `rows < min(cap, 16)` → refuse

`progress_at` is the **admission** time (`src/ffi.rs:3501,3731`). A refusal is terminal:
`active[cold].terminal = Rejected("mixed prefill cannot meet decode or progress deadline")`
(`src/ffi.rs:4085-4089`), with **no engine step and no requeue**.

G/H difference: G carries `decode_tok_per_step_x100` and scales the floor by measured
committed tokens per decode step (`min_steps = ceil(FLOOR*100/tok_x100)`); H removed it
and hardcodes one token per step. V can emit up to `kSpecMaxRows = 513` rows per slot per
step (`runtime_internal.hpp:123-124`, `spec.cpp:202-215`), so H's gate is stricter than
the stack it ships with by exactly that factor.

## 3. Hypothesis vs rival

Hypothesis: the simultaneous 8 × 409,600 cold cohort cannot enter the mixed phase at all;
seven of eight are refused at the first mixed attempt, so the mixed→pure transition is a
refusal cascade, not a completed mixed phase.
Rival: the refusals are an artefact of the shipped EMA priors (decode 70.4 ms), and a
warm engine admits the cohort.

**Both are true, and the rival is not the deepest cause.** Replay S1 refuses on the
prior (`why=1`, floor×window, `minimum = 76.65 ms`). Replay S2, with priors set to the
model's own costs (10 ms / 250 µs), still refuses — on the **age** term (`why=3`,
`cold_age = 102.4 s`). The age term is independent of every EMA.

## 4. Result (replay, `run-all.txt`)

| scenario | first grants | mixed steps | refusals | queued | starved | outcome |
|---|---|---|---|---|---|---|
| S1 fresh engine, shipped priors | 1 of 8 | 0 | 7 | 0 | 0 | 1 completes, 7 refused |
| S2 warm engine | 1 of 8 | 0 | 7 | 0 | 0 | 1 completes, 7 refused |
| S3 slow join during mixed | 2 of 8 | 378 | 7 | 0 | 0 | late joiner served then refused |
| S4 slow join during pure decode | 2 of 8 | 378 | 7 | 0 | 0 | same |
| S5 cancel mid-prefill + cold reentry | 3 of 9 | 418 | 7 | 0 | 0 | cancel honoured, reentry refused |
| S6 cancel mid-prefill + parked reentry | 3 of 9 | 41 | 6 | 0 | 0 | parked reentry completes |
| S7 impossible reserve (control) | 1 of 2 | 0 | 1 | 0 | 0 | refuses on `why=2` |
| S8 feasible reserve (control) | 2 of 2 | 17,046 | 0 | 0 | 0 | **both complete** |
| S9 G gate, 4 tokens/step | 1 of 8 | 0 | 7 | 0 | 0 | age term masks the G/H gap |
| S10 H gate, 4 tokens/step | 1 of 8 | 0 | 7 | 0 | 0 | identical here |
| S11 mutation A (no floor gate) | 1 of 8 | 0 | 7 | 0 | 0 | reason moves 1→3, outcome same |
| S12 mutation B (no floor, no slack) | 8 of 8 | 7 | 7 | 0 | 0 | grants then deadline refusals |
| S13 capacity 1, censored | 1 of 8 | 0 | 0 | **7** | 0 | genuine queueing |

Actual first grants, S1/S2: session 1 only, at step 2, i.e. the first prefill step after
admission; sessions 2-8 receive **no grant at all**. In S3/S4/S5 the late joiner receives
its first grant within ~30 ms of admission (age ≈ 0) and is then served for 378 grants
(19,218 tokens) before the decode-floor deadline term collapses the grant below 16 rows.

Estimated prefill cost, measured in the replay: in S8 one 409,600-token cold session took
**17,046 mixed grants, 24.0 rows per grant** (cap 512, floor 16), with the single decoder
held at 408 committed tokens in every complete rolling 10 s window.

Mixed → pure decode: in S1/S2 it happens after the refusal cascade, with **zero** mixed
steps. In S8 it happens when the last cold sequence finishes prefill. In S3/S4/S5 it
happens when the cold sequence is refused mid-prefill. In S6 a parked re-entry of 128
tokens completes in one mixed step and the system returns to pure decode.

## 5. Refusals vs queued work vs actual starvation

- **Refusal** = admitted, then a terminal `Rejected` from the mixed gate. S1/S2: 7 of 8.
  This is the dominant outcome for a simultaneous cold cohort.
- **Queued work** = never admitted. Only reproduced under a capacity bound (S13,
  `max_batch_seqs = 1`, censored at 150 iterations): 7 queued, 0 refused.
- **Actual starvation** = an eligible decoder with 0 committed tokens in a complete
  rolling 10 s window of active decode. **Zero in every scenario.** The scheduler converts
  what would be prefill starvation into a terminal refusal instead; the decode floor was
  never breached (minimum complete-window counts 408, 435, 940, 971, 1000, 2000, 3997).
- Admitted-but-never-granted is reported separately (`admitted_no_grant`): in S1 it is the
  same seven sessions that were then refused, so it is not queueing, it is a refusal.

## 6. Condition for the cohort to work (falsifiable, no speed claim)

The age term needs the first mixed attempt to occur within `MIXED_GAP` (250 ms) of the
oldest cold sequence's admission. The first session prefills alone for
`ceil(409600 / 4096) = 100` steps, so the cohort can only enter the mixed phase if those
100 steps finish inside 250 ms, i.e. **≤ 0.61 µs per prefill token** for one session.
The source's own EMA clamp floor is `MIN_PREFILL_US_PER_TOK = 10 µs` (4.1 s for the same
work) and its shipped prior is 1.39 ms/token. Under any cost model at or above the
engine's own floor, the simultaneous cohort is refused. This is a condition, not a
measured rate: no throughput is assumed anywhere in the replay.

Even with the age term satisfied, the seven remaining sessions need 2,867,200 tokens of
mixed prefill; at the 24 rows/grant the gate allows in S8 that is ~119,000 mixed steps with
every decoder pinned at the 400-token/10 s floor.

## 7. Negative results and controls

- Mutation A (delete the FLOOR×WINDOW gate) does **not** change any outcome; it only moves
  the refusal reason from 1 to 3. The slack deadline term is strictly stricter, so the
  floor gate is redundant given `slack()`. Reported as a negative result.
- Mutation B (delete floor gate **and** age/slack limit) grants where the real gate
  refuses, then trips the post-step `on_time` check and produces 7 deadline refusals.
  This proves the harness discriminates.
- Impossible-reserve control S7 refuses with `why=2` (`minimum + tool = 268.9 ms > 250 ms`)
  while the paired control S8, identical except `step_budget_ms` 250 → 120, grants and
  completes. The reserve branch is the discriminator, not the floor.
- G vs H at 4 committed tokens/step is masked at scenario level by the age term (S9 = S10).
  It is demonstrated at unit level in the self test: on an identical budget and a full
  recent ring, **H refuses (0 rows, why=1) while G grants 127 rows**.

## 8. Evidence level

- **L1 (math)** for the gate identities, the age condition, and the G/H factor.
- **L2 (simulation)** for every trajectory. The replay is a transcription, validated
  against 25 anchors lifted from H's own `src/scheduler.rs` unit tests (`--selftest`, 0
  failures), not the real binary.
- **Not L3.** No engine, no GPU, no host prototype. No speed is claimed anywhere.

## 9. Overhead and limits

The replay costs 3.5 MB RSS and runs all 13 scenarios in well under a second on one core.
It does not model: KV/memory budget admission, live-prefix deferral, YOCO eligibility
beyond the reconstructed predicate, suffix speculation, tool reservations beyond the
`tool_reserved` flag, or any real kernel cost. The cost model `D + 2 ms + R*(n + rows)` is
the control plane's own, not a measurement.

## 10. Next named consumer

**B1 (concurrent lead)** and the **coordinator**. Two concrete handoffs:

1. The age term is the gate that kills a simultaneous cold cohort, and it is a
   *design* property of `progress_at` = admission time, not an EMA artefact. Any fix that
   keeps `MIXED_GAP - age` as the limit needs either a per-sequence "first mixed attempt"
   deadline separate from admission, or staggered admission.
2. H's removal of the tokens-per-step term makes the mixed gate stricter than the v8
   kernel stack it ships with, by exactly the committed-tokens-per-step factor. B1 should
   decide whether that is intentional before any mixed-path tuning is measured.

## 11. Reproduce

```
bash work/mb1/run.sh
```

Builds with `gcc -O2 -std=c11 -Wall -Wextra`, runs `--selftest` (25 anchors, expect 0
failures) then all 13 scenarios, and writes `SHA256SUMS`. Core 2, one job,
`ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/mb1/tmp`.

Artifacts: `PLAN.md`, `replay.c`, `replay`, `run.sh`, `selftest.txt`, `run-all.txt`,
`SHA256SUMS`.