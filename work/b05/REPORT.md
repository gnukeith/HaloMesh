# B05 - exact rolling-ten-second replacement deadlines

Independent investigator report. Read-only inputs: `cycle/brief.md`, `cycle/a67`
(`Rolling.lean`, `check.py`), `cycle/d67` (`d67_decode_window.patch`), source alias
`../reference-wave8` (v3d control plane). Nothing else was read. No production
integration, no new flags, no network, no device, no cargo, no approval sought.

Levels reached: **L1** (arithmetic on archived L0 observations) and **L2** (deterministic
host simulation) with an **L3** host prototype decision core. Nothing here is L4 or above.
No simulated count in this report may be read as hardware speed.

## Command

```sh
cd work/b05
taskset -c 6 rustc --edition 2024 -O --test src/b05.rs -o b05_test
taskset -c 6 ./b05_test --nocapture
taskset -c 6 rustc --edition 2024 --crate-type lib --emit=metadata -o probe.rmeta src/nostd_check.rs
```

`rustc 1.100.0`, one core, one job, no cargo, no build warnings. Result:
**16 passed, 0 failed**; wall time was 1.5-2.2 s across the runs I made. The `no_std`
probe compiles `rolling.rs` inside a `#![no_std] #![forbid(unsafe_code)]` crate and
exits 0.

## What was built

| File | Lines | Role |
|---|---|---|
| `src/rolling.rs` | 363 | Pure decision core. Pointer-free scalar Rust, no `unsafe`, no references or slices in any signature, no heap, no floats, no `std`, no panics. Integer nanoseconds, checked arithmetic, typed refusals. |
| `src/v3d.rs` | 247 | Faithful port of the real v3d `DecodeWindow` / `MixedBudget` **after D67**. |
| `src/check.rs` | 108 | Ground truth: A67's `Deadlines` form, an `O(n)` window sweep, and a naive `O(n^2)` reference. |
| `src/sim.rs` | 487 | Deterministic step simulation over the real v3d step shape. |
| `src/b05.rs` | 831 | Crate root and 16 tests. |
| `src/nostd_check.rs` | 15 | Standalone `no_std` compile probe for the core. |

## Core results

**1. The port is the real interface.** All five of v3d's own committed unit tests in
`scheduler.rs` reproduce bit-for-bit on the port: `ms(20)`, `ms(60)`, `ms(250)`,
`Some(50)`, `Some(376)`, `Some(512)`, `None`, the `Duration::MAX` / `usize::MAX`
refusals, and the `capacity() == 0` reserve behaviour. D67's patch applies cleanly to
the v3d tree (`patch -p1 --dry-run` exit 0), so "after D67" is grounded, not assumed.

**2. A67's `missed` witness reproduces, and the exact core repairs it.** One decoder,
empty ring, 400 prior commits at 25 ms from zero, decision at 9.976 s:

| Policy | Rows | Finish | Min window | Criterion |
|---|---|---|---|---|
| v3d `grant` | 51 | 10.001 s | 399 | **fails** |
| exact core | 47 | 10.000 s | 400 | holds |

The 4-row difference is the whole finding: v3d lands 1 ms past the oldest unpaid
replacement deadline, the exact core lands exactly on it with zero slack.

**3. The criterion is exact, not approximate.** 194,476 small trace/threshold pairs
checked: A67's `Deadlines` form agrees with brute-force minimum-window counting in every
case, and the `O(n)` sweep agrees with the naive `O(n^2)` count on every trace. Ties are
handled exactly: four simultaneous expiries need four replacements (`stream_t_max` returns
`10 s`), three do not (it returns `10 s - 1 ns`).

**4. An aggregate rate is not the criterion.** A trace averaging 41 tok/s with a 3 s hole
fails (minimum window 320); the same count and span without the hole passes. `EveryWindow`
implies at least 40 tok/s; the converse is false.

**5. The 400-token floor and v3d's 16-row minimum chunk are not simultaneously satisfiable
at one accepted token per step.** At a 25 ms per-token step budget, an 11.06 ms decode step,
2 ms `MIXED_FIXED`, a 1 ms row and a 2 ms certified error:

| Decoders | Sustainable rows, 1 tok/step | Sustainable rows, 2 tok/step |
|---|---|---|
| 1 | 8 | 33 |
| 2 | 7 | 32 |
| 4 | 5 | 30 |
| 8 | 1 | 26 |

Every one-token figure is below `HM_MIXED_PREFILL_CHUNK_MIN = 16`, so cold prefill stalls
completely: 3,001-3,007 deferrals and no progress. Two accepted tokens per step makes a
minimum chunk affordable again. This is arithmetic on parameters, not a measurement.

**6. The archived client rates cannot hold the floor at one token per step.** Using the
brief's archived numbers as parameters only: solo prose 39.37 tok/s is 25.40 ms per token,
so `400 * p = 10.16 s > 10 s` - infeasible. Solo repetitive edit 90.43 tok/s is 11.06 ms
per token and fits with 5.6 s of margin. At 8 sessions the archived slowest rate of
8.64 tok/s is 115.7 ms per token, which needs roughly 4.65 accepted tokens per step to
reach 400 tokens per rolling ten seconds. The brief's "3x decode" target does not reach
the floor at 8 sessions; the arithmetic needs about 4.6x.

**7. Truthful overload, on both sides.** With v3d's shipped default cost model
(`DEFAULT_DECODE_STEP_MS = 70.4`, `DEFAULT_PREFILL_MS_PER_TOK = 1.39`) the service is
infeasible by 3.8x. At one session v3d granted 11,703 times, refused nothing, and the
criterion failed with a minimum window of 142 - a **silent overload**. The exact core
refused 2,858 times and the failure is visible in the same run. The prototype deliberately
does not withdraw a denied request, so a refusal is never laundered into a passing trace.

**8. D67 interactions.** A stream that misses `decode_indices` for one step comes back
with a cleared ring while its true trace still owes 400 replacements; the exact ledger keeps
them. The terminal step's tokens are visible but never recorded, and the token delivered by
prefill never enters the ring at all - which is exactly why A67's `first_mixed` builds
`ts = [0] + ring`.

## Matrix: 1/2/4/8 sessions x 409,600 input tokens

`steps` is the horizon, `grant`/`defer`/`deny`/`refused` are decision counts,
`uncert` counts decisions taken on estimates, `violated` counts streams failing the
exact criterion, `minwin` is the smallest window count over streams that reached a
visible token. `agree` is the two independent checkers agreeing - true in every run.

```
scenario              n policy   steps  grant defer   deny refused    uncert  violated  agree  minwin
baseline              1 V3d       3840    840     0      0       0         0         0   true    1592
baseline              1 Exact     3840    840     0      0       0         0         0   true    1592
baseline              2 V3d       4680   1690     0      0       0         0         0   true    1562
baseline              2 Exact     4680   1685     0      0       0         0         0   true    1562
baseline              4 V3d       6360   3368  2992      0       0         0         0   true    1562
baseline              4 Exact     6360   3375     0      0       0         0         0   true    1506
baseline              8 V3d       9720   6713  3007      0       0         0         0   true    1592
baseline              8 Exact     9720   6755     0      0       0         0         0   true    1390
tied_burst            8 V3d       9720   6713  3007      0       0         0         0   true    6368
tied_burst            8 Exact     9720   6720     0      0       0         0         0   true    5608
skipped_steps         8 V3d       9720   6714  3006      0       0         0         1   true       0
skipped_steps         8 Exact     9720   6750     0      0     200         0         1   true       0
cold_arrivals         8 V3d       9720   2756     0      0       0         0         0   true     654
cold_arrivals         8 Exact     9720   2756     0      0       0         0         0   true     420
one_token_per_step    8 V3d       9720   6713     0   3007       0         0         0   true     796
one_token_per_step    8 Exact     9720   6713  3007      0       0         0         0   true     796
unknown_bounds        2 V3d       4680   1028  1336      0       0         0         0   true     426
unknown_bounds        2 Exact     4680   1664   700      0       0      3140         1   true     398
unknown_bounds        8 V3d       9720   1028  6376      0       0         0         0   true     426
unknown_bounds        8 Exact     9720   4239  3165      0       0      5715         1   true     398
impossible_service    1 V3d      14703  11703     0      0       0         0         1   true     142
impossible_service    1 Exact    14703  11703     0      0    2858         0         1   true     142
terminal_cancel       8 V3d       9720   6715  3005      0       0         0         0   true    1592
terminal_cancel       8 Exact     7955   6755     0      0       0         0         0   true    1390
starvation            8 V3d       9720   6713  3007      0       0         0         0   true    1592
starvation            8 Exact     9720   6755     0      0     200         0         0   true       0
capped_grants         8 V3d      54200  51201  2999      0       0         0         0   true    1568
capped_grants         8 Exact    54200  51211     0      0       0         0         0   true    1514
capped_grants_mixed   8 V3d     166840 165349     0      0       0         0         0   true     654
capped_grants_mixed   8 Exact   166840 163840     0      0       0         0         0   true     578
```

Full 88-row table is reproducible from the command above; the excerpt keeps the rows that
carry a decision. With certified bounds the exact policy holds the floor in every scenario
that has no forced exclusion, and every violation it does produce comes with a counted
refusal.

## Negative finding, preserved

**With uncertified bounds the exact core does worse than v3d's heuristic.** At 2, 4 and 8
sessions under `unknown_bounds`, v3d holds a 426-token minimum window with zero violations
while the exact core drops to 398 and fails. The cause is structural, not a bug: the guard
is only applied when the bounds are certified, so on estimates the core grants the largest
chunk the deadline allows, while v3d's `slack` charges future steps at the minimum chunk
and is therefore conservative. Refusing to treat an EMA as a bound has a real cost, and the
two policies are not interchangeable. `uncertified_bounds_favour_the_conservative_heuristic`
asserts this so it cannot be quietly dropped.

## Limitations

- **Not formally verified.** `cargo anneal verify` was not run - no cargo was permitted.
  The `no_std` probe proves the core needs no `std` item, which is the first precondition
  for `control-plane/core`. Profile v1 compatibility is argued from the cargo-anneal
  skill's stated trigger list (references, raw pointers and slices push to Profile v2),
  not verified. Arrays are passed by value for exactly that reason.
- **Two port deviations**, neither reachable in v3d's committed tests: `Duration`
  saturation is reproduced exactly in nanoseconds; v3d's `record` calls
  `Instant::duration_since`, which panics on a backwards clock, and the port saturates at
  zero instead.
- **The cost model is a parameter, never a measurement.** One additive per-step error term;
  no per-row error, no jitter model, no thermal or power variation. The archived client
  numbers are used only as scenario inputs.
- **The simulation is horizon-bounded.** `prefilled` is reported per stream; a stream that
  does not finish its 409,600-token prefill inside the horizon owes nothing yet and is not
  counted as a violation. The solo prefill path is v3d's `prefill_chunk_budget` restricted
  to the no-decoder case, not a full port of `run_prefill_batch`.
- **A denial does not withdraw the request.** The harness keeps serving after `Deny` so the
  exact checker can confirm whether the refusal was necessary. A production control plane
  would refuse admission instead.
- **`p_max` is set to the criterion maximum** (25 ms per token at one token per step), not
  derived from a measured bound. A real deployment needs a certified per-token period from
  a measurement protocol that does not exist yet.
- **v3d's `DecodeWindow` cannot express the exact criterion.** It stores neither `offer`
  nor the absolute token rank, and it clears on a step-id gap. A production version would
  need both; that is an interface change, and this prototype does not make it.
- **Single clock.** Producer, arrival, visible and completion are all one `Instant::now()`
  after the step, as in v3d. Any real divergence between them is outside this model.

## Dependencies and dissent

- The exact core's *past-obligation* bound is exact: necessary and sufficient for the step
  it bounds. The *future* bound is A67's `Guard`, which is sufficient only, and only with
  a certified `p` and margin. Together they are what A67's `all_steps` proves.
- I do not claim the exact policy should replace v3d's `slack` as it stands. `slack` also
  enforces `MIXED_GAP`, a TTFT and starvation limit the rolling criterion does not care
  about, and it is more robust on estimates. The prototype keeps the gap limit as a
  separate labelled constraint and reports both policies on the same scenarios.
- The 4.6x figure at 8 sessions is arithmetic on one archived client observation. It is not
  an established cost breakdown and not a reproducible win.

## Artifact paths and checksums

All paths relative to `work/b05/`. Generated binaries and logs were deleted after the run.

```
4cb83b85de56516cbeb2a87fa87603451dba99f19ec72059005fcb7ba4bbed5a  src/rolling.rs
c5bf1a028c99bc2e24d98efa64b3cef93513df87c158f2025cabba1b6b939729  src/v3d.rs
fb98c2a932c3c8f2e44a37dad1a44e17694e7b971f279621eadfc917e3ce700d  src/check.rs
6e5b8677a75c7a6b00188909f87c80d10d5a1919b673994d850e6d73100b8929  src/sim.rs
004829100badb294c2b25dca5c91477e582dbbb7b99e551949a901d72d2da7a4  src/b05.rs
01e53fedbb4cb05863f24da505fc715b5c5683d5a9117c1cad0d10cde52fea7e  src/nostd_check.rs
75b159b8e405d0c0f0785afab1a1115eb53344d56df0ca0acd10c48b69e14ef7  PLAN.md
```

The test log is not checksummed: it embeds the wall-clock line, so its digest changes
between runs. The source checksums above are the reproducible artifacts. The log is
143 lines with `--nocapture` and was deleted after the run.
