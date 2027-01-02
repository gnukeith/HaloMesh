# B01 — concurrency lead: REPORT

Local synthetic study only. Inputs read (read-only, designated):
`review/reference-wave8/control-plane` (`ffi.rs` SHA256
`f1dc4ff072cbd9303dfd8a8c9d7fe11e43bd46aa3d268cb1cec582355290985b`, `scheduler.rs`
SHA256 `7f115609e94dd11e87c0b2a1aec3838d22efe4dac5cfae27856ee18e78baf0e9`,
`core/src/budget.rs`) and `review/cycle/d57`. No engine, service, GPU, target,
network, model, tokenizer, real prompts, commits, PRs or approvals. No other
input read. No Rust was compiled (not the assigned Rust role); the candidate
delta is shipped uncompiled and is verified only to apply cleanly.

Evidence levels used below: **L0** hypothesis, **L1** arithmetic on stated
inputs, **L2** host simulation, **L3** host prototype. Nothing here is L4 or
above. No simulated count is a hardware speed.

## 1. Verdict

1. **The eight-cold goal is not a scheduling problem.** With the reference
   source defaults, cold rows/second is bounded by
   `(1 - FLOOR*D/(WINDOW*T)) / r`. At the source default row cost
   `r = 1,390 us` and `D = 70.4 ms`, `T = 4`, that bound is **212.9 rows/s**,
   i.e. **1,923.5 s per 409,600-token context**, while a decoder lives only
   **144.2 s**. Eight concurrent streams can therefore never accumulate; the
   ratio is **13.3x**. Reaching accumulation needs `r <= 100 us` at `T = 4`
   (table J). **L1**
2. **No scheduler I built accumulates eight either.** Peak concurrent decoders
   stayed at 1–2 in every regime tested, for both arms (table B). I am not
   claiming a scheduler win on the stated goal. **L2**
3. **The reference's floor-protection path is unreachable exactly when it is
   needed.** The pure-decode yield in `run_mixed_batch` requires
   `age < MIXED_GAP` where `age` is measured from `progress_at`, which is set
   at admission. A context that queued behind another context's solo prefill has
   `age >= 10 s` at its first mixed step, so `select_adaptive_primary` marks it
   starved, `progress_at` is not refreshed, and the yield can never fire. The
   eight-cold run takes **0** yield steps and **57,337** unconditional 16-row
   mixed steps. **L2**
4. **The reference cannot see its own floor violations in that regime.** Pure
   decode after a mixed step calls `record_if_active` with a stale step id, so
   nothing is recorded. Late replacements reported: **0**. With the accounting
   fixed: **62,320**. The violation is 4x the floor (105 tokens per rolling 10 s
   against a 400-token target) and it is invisible to the engine's own telemetry.
   **L2**
5. **Tool continuation misses the 500 ms target by ~520x, and the cause is not
   the chunk size.** A 33-token tool return arriving during a solo cold prefill
   waits **261,974 ms**. Sweeping the solo chunk from 8,192 down to 256 rows
   (5,676 ms to 177 ms per step) leaves the latency at 262–265 s, because
   `choose_prefill` in pure-prefill mode prefers `prefill_offset != 0`, i.e.
   it finishes the whole in-progress context before starting anything new.
   **L2**
6. **A competing floor-first duty-cycle scheduler (FFDC) is worth 0–15% on cold
   finish, not 3x.** It dominates the reference on both cold finish and worst
   rolling window in the infeasible regime (`rho >= 0.9`: 6,647 s / 115 tokens
   against 7,141 s / 105 tokens) and is neutral elsewhere. It buys the running
   streams' floor in the adverse case at a 43% cold cost. **L2**
7. **Shipped candidate delta is small and mechanical:** three hunks that make
   the decode-window accounting complete, plus two optional hunks that un-latch
   `prefill_mixed`. It is behaviour-neutral on every cost model tested and
   restores the violation detector. I deliberately did **not** ship the FFDC
   scheduling rewrite: the evidence does not justify it.

## 2. How the port was validated (minimal disproof)

`refport.py` is an exact integer port (nanoseconds, no floating point in the
decision path) of `DecodeWindow`, `MixedBudget`, `adaptive_k_star`,
`EmaState`, `ema_update_integer`, `mixed_chunk_for_budget`,
`prefill_chunk_budget`, `adaptive_fallback_cap`, `adaptive_chunk`,
`select_adaptive_primary`, `choose_prefill`, `oldest_cold`, and the decision
prefixes of `run_mixed_batch` / `run_prefill_batch`.

`conformance.py` reproduces **16/16** numeric assertions that the reference
already makes about this code in `scheduler.rs::tests`, `ffi.rs::tests` and
`core/src/budget.rs` — including the exact `slack` values (20 ms, 60 ms,
250 ms, 0), the exact `grant` values (50, 376, 512, 16, `None`), the
starvation boundary at 9,999 ms vs 10,000 ms, and the `(0, 52-n)` / `(1, 33)`
arrival plan. If any of those fail, no result below counts.

Independent cross-check against d57: for eight simultaneous cold contexts with
the pinned source-default estimate, the port produces **57,337** 16-row mixed
steps, **8,191** pure-decode steps, **15,161** pure-prefill steps, **80,689**
total steps and peak decoders **1**. d57 §1.2 reports 57,337 / 8,191 / 15,163 /
80,691 / peak 1. Agreement to 2 steps out of 80,691.

## 3. Feasibility inequalities

Let `D` = pure decode step time, `T` = decode tokens emitted per step per
stream, `r` = marginal cost of one prefill row inside a mixed step, `F` = fixed
mixed overhead (2 ms in the reference), `n` = decoders in the step, `C` =
prefill chunk, `FLOOR` = 400 tokens, `WINDOW` = 10 s.

Mixed step time: `M(C,n) = D + F + r*(n + C)`.

**3.1 The floor is achievable only if** `FLOOR * D <= WINDOW * T`, i.e.
`D <= T * 25 ms`.

| D | T=1 | T=3 | T=4 | T=6 |
|---|---|---|---|---|
| 25.4 ms (archived solo short) | ok | ok | ok | ok |
| 70.4 ms (source default) | **no** | ok | ok | ok |
| 115.7 ms (archived 8-session slowest) | **no** | **no** | **no** | ok |

At the archived 8-session step time the floor needs `T >= 4.63`, i.e. at least
5 accepted tokens per step. K3 speculation supplies at most 4. **L1**, conditional
on the archived numbers.

**3.2 Largest-chunk dominance.** Fix a target decode rate, i.e. a target average
step time `A`. With a mixed fraction `f`, `A = D + f*(F + r*(n+C))`, so
`f = (A-D)/(F + r*(n+C))` and cold rate `= f*C/A = (A-D)*C / (A*(F + r*(n+C)))`.
That is strictly increasing in `C`. **Therefore the 16-row cold clamp is
strictly dominated at every decode rate**: the same decode rate is achievable
with a larger chunk and more cold rows. Verified numerically in
`test_sim.py::test_marginal_row_cost_dominates_the_chunk_size`. **L1**

Magnitude of that dominance at the source defaults: rows per unit of mixed
overhead is 0.624 rows/ms at `C=16` and 0.706 rows/ms at `C=126` — **13%**.
The clamp is not the bottleneck; `r` is. **L1**

**3.3 The cold-rate ceiling.** With the floor binding,
`cold_rows_per_second <= (1 - FLOOR*D/(WINDOW*T)) / r`. Asymptotically
independent of `C`. **L1**

**3.4 Accumulation.** Eight concurrent decoders require a context to finish
prefill inside one decoder lifetime `(max_tokens/T)*D`. At `D = 70.4 ms`,
`T = 4`: context 1,923.5 s vs lifetime 144.2 s, ratio **13.3x**. Table J shows
accumulation becomes possible only at `r <= 100 us` with `T >= 4`, or
`r <= 50 us` with `T >= 4` — **14x to 28x below the source default**. **L1**

**3.5 Absolute compute floor.** Eight contexts is 3,276,800 prefill rows. At the
archived v6 solo rate (692.8 us/token) that is **2,270 s** of prefill compute with
no decode running at all. The "eight sessions at 40 tok/s" state therefore cannot
be reached before ~38 minutes even with a perfect scheduler. **L1**

**3.6 The stated concurrency target against the archived numbers.** Archived
slowest 8-session prose rate is 8.64 tok/s. The 40 tok/s per-stream target is
**4.63x** that. The stated 3x decode goal gives 25.9 tok/s, which is still below
40. The archived *solo short-context* prose rate is 39.37 tok/s, so the target
asks each of eight 409,600-token streams to run at the solo short-context rate.
**L1**, conditional on archived numbers whose context lengths are unstated.

## 4. Current path and cost (as read)

Eight independent cold 409,600-token contexts, wave-8 knobs
(`adaptive_mixed_all=1`, mixed chunk 128..512, step budget 250 ms, solo 8,192):

1. `Scheduler::submit_async_with_prefix_hints` admits all eight; it reserves
   only `ACTIVE_SEQ_STATE_BYTES` per sequence in the logical budget. Admission
   is not the constraint (d57 §1.1).
2. No decoder exists, so `run_prefill_batch` takes `full_chunk` and context 1
   prefills solo in 8,192-row steps.
3. Context 1 becomes a decoder, so `run_mixed_batch` runs. Fresh default
   estimate gives `minimum = 70,400 + 2,000 + 1,390*(1+16) = 96,030 us`;
   `96,030 us * 400 = 38.412 s > 10 s`, so `grant` returns `None` **and**
   `can_fit_minimum` is false.
4. The pure-decode yield needs `age < 250 ms`; a queued context has
   `age >= 10 s` (finding 3), so the yield is dead.
5. Fallback: `chunk = remaining.min(cap).clamp(1, 16)` — 16 rows every step,
   57,337 times.
6. `prefill_mixed` is a one-way latch, so after the decoder drains the context
   still cannot return to 8,192-row solo chunks; it finishes at the 250 ms
   budget chunk (129 rows pinned, 259 rows once the row estimate is contaminated
   by solo samples).

Observed cost of that path (pinned source default, table B): **7,717 s** total,
last cold context prefilled at **7,141 s**, peak decoders **1**, worst rolling
10 s window **105 tokens** against a 400-token floor.

An asymmetry inside one code path: for a non-cold target the fallback cap is
`adaptive_fallback_cap` = **126 rows** (n=1) or **120 rows** (n=7); for the cold
target the same path clamps to **16 rows**. **L1**

## 5. Findings

**F1 — the floor-protecting yield is structurally unreachable for queued
contexts.** `progress_at` is set at admission and only refreshed on first mixed
entry when *not* starved. A context that waited `>= 10 s` is starved, so it is
never refreshed, so `age >= MIXED_GAP` forever, so the yield never fires.
Measured: 0 yield steps, 57,337 fallback steps. **L2**

**F2 — the violation detector is blind in the same regime.** `begin_step` is
called only inside the `Some(cold)` branch, and pure decode uses
`record_if_active`, so a pure decode step following a mixed step records
nothing (d57 §5). Measured late replacements: 0 without the fix, 62,320 with it
(reference arm), 7,790 with it (FFDC arm). Tables H. **L2**

**F3 — tool continuation is starved behind the whole solo cold prefill.**
`choose_prefill` with `has_decode == false` uses priority
`(prefill_offset == 0, 0, remaining)`, which prefers an already-started
sequence. A tool return arriving mid-prefill therefore waits for the entire
409,600-token context, not for one chunk. Measured 261,974 ms for a 33-token
return; 262–265 ms for solo chunks from 8,192 down to 256 rows (table I). This
is a deliberate reference invariant ("avoiding round-robin TTFT inflation"), so
changing it is a policy decision, not a bug fix. **L2**

**F4 — one row estimate serves two different quantities.** `prefill_us_per_tok`
is updated by pure prefill with `elapsed/tokens` over 8,192-row YOCO chunks and
by mixed steps with the marginal `(elapsed - 2 ms - decode)/tokens`. With the
archived v6 solo rate the pure-prefill sample is ~693 us against a 1,390 us
default. Effect measured: the decoder-free tail chunk rises from 129 to 259
rows. In that regime the contamination helps; in the mixed regime it inflates
the granted chunk and under-protects. **L2**

**F5 — a 1,024-token tool return does not preempt a started cold prefill.** The
short-return priority is `total < SHORT_PREFILL` (`1,024`), so a 1,024-token
return is "non-short" and queues behind a 409,600-token context. Measured
268,384 ms. **L2**

**F6 — the p99 inter-token gap under the 16-row fallback is 96 ms, but the
rolling window is 4x short.** The per-step gap constraint (`MIXED_GAP`) is
satisfied while the 10 s window constraint is not, because at `T = 1` the floor
is arithmetically unreachable (3.1). The reference satisfies the constraint it
can check and silently violates the one it cannot. **L2**

## 6. The competing scheduler (FFDC)

Implemented in `sim.py` as `FFDC`, run against the same fixtures, same cost
models and same arrival traces as the reference arm. It changes only *which*
step is taken and *how many prefill rows it carries*. Decode slot order is
untouched.

* **F1 explicit feasibility.** `floor_ok = FLOOR*D <= WINDOW*T`, used as a mode
  switch instead of the all-or-nothing `can_fit_minimum`.
* **F2 plan-based grant.** The reference charges every future step at
  `minimum`; FFDC charges them at `D`, the plan it intends to follow.
* **F3 yield instead of an unconditional 16-row step** when the floor is
  achievable.
* **F4 explicit heartbeat** at `ADAPTIVE_STARVATION_GAP`. When the floor is
  achievable the resulting floor charge is counted in `floor_charges` and
  reported, never hidden; when the floor is already infeasible the heartbeat is
  counted in `heartbeats` only, because there is no floor left to charge.
* **F5 infeasible regime.** A credit bank accrues `D*(1-rho)/rho` per decision
  and is debited by the real mixed overhead, so the long-run decode fraction is
  exactly `rho` at the largest chunk.
* **F6 un-latch `prefill_mixed`** once no decoder is active, with YOCO gated on
  `prefill_offset == 0`.
* **F7 refresh the gap clock on a yield.** `progress_at` is used by the
  reference both as a starvation clock and as the grant's gap budget
  (`MIXED_GAP - age`); for a queued context the two uses conflict. FFDC
  refreshes the gap clock when it actively considers the sequence and keeps
  starvation on its own clock.

### 6.1 Eight simultaneous cold contexts (table B, pinned estimates)

| regime | ref last cold (s) | FFDC last cold (s) | ref worst 10 s | FFDC worst 10 s |
|---|---:|---:|---:|---:|
| source default (T=1) | 7,140.8 | **6,647.4** | 105 | **115** |
| archived decode band | 4,560.6 | **3,864.4** | 196 | **306** |
| source warm fixture | 1,521.6 | 1,521.3 | 409 | 409 |
| source multi-token fixture | 1,234.2 | **1,222.3** | 448 | 448 |
| source default + K3 (T=4) | 3,487.8 | 3,487.8 | 420 | 420 |
| hypothetical r=150 us | 2,024.9 | **1,986.8** | 408 | 408 |
| hypothetical rd=50 us | 3,468.6 | 3,468.6 | 424 | 424 |

Range: **0% to 15%** on cold finish. Peak decoders 1–2 for both arms in every
row. Evolving estimates move both arms by under 7% and do not change any
conclusion.

### 6.2 The rho frontier (tables C and G, source default, pinned)

| rho | last cold (s) | worst 10 s tokens |
|---|---:|---:|
| 0.50 | 8,058.8 | 66 |
| 0.70 | 7,313.1 | 90 |
| 0.74 | 7,148.5 | 94 |
| 0.80 | 6,938.4 | 102 |
| 0.90 | 6,647.4 | 115 |
| 0.95 | 6,512.1 | 120 |
| 0.98 | 6,464.9 | 125 |
| reference | 7,140.8 | 105 |

At `rho >= 0.9` FFDC is better on **both** axes. Below `rho ~ 0.74` it is
worse on both, which is the expected shape of a duty-cycle trade and is why I
report a frontier rather than a single point.

### 6.3 Adverse arrivals, staggered tools, cancellation (table D)

| case | ref last cold (s) | FFDC last cold (s) | ref running-stream worst 10 s | FFDC running-stream worst 10 s |
|---|---:|---:|---:|---:|
| 8 running + 8 cold at once | **12,442.7** | 17,781.1 | 376 (**below 400**) | **528** |
| 8 cold + staggered tools | 3,496.6 | 3,496.6 | n/a | n/a |
| 8 cold + 2 cancellations | 2,572.3 | 2,572.3 | n/a | n/a |

The adverse case is the clearest statement of the trade: the reference finishes
cold 43% sooner and **violates** the running streams' floor (376 < 400); FFDC
**holds** it (528) and pays 43% on cold. Protecting running streams is the
stated requirement, so this is the correct direction, but it is a real cost and
I am not hiding it.

### 6.4 What FFDC does not do

It does not accumulate eight streams in any tested regime, and it cannot: see
§3.4. Its p99 inter-token gap is up to 248.9 ms (one maximum mixed step) against
the reference's 96 ms, which is the price of using large chunks.

## 7. Observed versus hypothetical costs

| symbol | value | label | source |
|---|---|---|---|
| `decode_step_us` | 70,400 us | SRC | `ffi.rs:88` default |
| `prefill_us_per_tok` | 1,390 us | SRC | `ffi.rs:89` default |
| `MIXED_FIXED_US` | 2,000 us | SRC | `scheduler.rs` |
| FLOOR / WINDOW / MIXED_GAP | 400 / 10 s / 250 ms | SRC | `scheduler.rs` |
| chunk min / max | 16 / 512 | SRC | `ffi.rs:78,84` |
| step budget | 120 ms source, 250 ms wave-8 | SRC | `ffi.rs:85`, brief |
| solo chunk | 4,096 source, 8,192 wave-8 | SRC | `ffi.rs:94`, brief |
| D(1/2/4/8) | 25.4 / 45.1 / 72.0 / 115.7 ms | ARCH | slowest prose 39.37 / 22.16 / 13.89 / 8.64 tok/s, context length unstated |
| solo prefill | 941.2 / 708.9 / 692.8 us/tok | ARCH | 409,647-token cold first event 385.541 / 290.384 / 283.822 s |
| KV | 890 B/token | SRC | `HM_KV_PAGE_BYTES 113920 / HM_PAGE_TOKENS 128` |
| `rd` (decode-row marginal) | = `r` in the reference model | HYP | unverified; swept to 50 us |
| `r` optimistic | 150 us | HYP | bracketing only |
| T | 1 and 4 | HYP | K3 full acceptance is an upper bound, not an observation |

The archived decode numbers are **slowest-stream**, not mean, and their context
lengths are unstated, so `D(n)` from them is an upper bound on the step time.
`rd = r` is the reference's own modelling assumption and is unverified; table B
row `rd_small` shows that halving it changes cold finish by 0.5%.

## 8. Terminal, cancel and lease behaviour

Read from `drain_terminals`, `execute_cancels`, `pack_staged_cancels`,
`AdmissionLease` and the worker loop; exercised in the simulation.

* **Terminal.** A sequence reaching `max_tokens` or the final token sets
  `terminal`; `drain_terminals` swap-removes it and either parks it (session
  path) or pushes a `PendingCancel` whose engine cancel slot rides the next
  batch, so a finished request does not cost a standalone round trip.
* **Cancel.** The worker's cancel flag sets `terminal = Err(Cancelled)`.
  `drain_terminals` refuses to park a cancelled sequence
  (`!seq.cancel.load()`), so a cancelled request cannot leave a parked session
  behind.
* **Admission is blocked while cancels are pending** (`pending_cancels.is_empty()`
  in the worker loop). The simulation models this: 2 cancellations produced
  `cancel_flushes > 0` and admission resumed only after the flush.
* **Lease.** `AdmissionLease::release` uses an `AtomicBool` swap so the
  sequence slot and the reserved KV bytes are released exactly once, and the
  driver releases it unless `outcome.parked`, in which case the parked table
  owns it. Simulated `leases_held` returns to 0 with `lease_leaks = 0` in every
  case including cancellation.
* **Not modelled:** `broken`/fatal backend paths, revocation purge, parked
  session TTL and eviction, and physical page exhaustion. Those are out of lane.

## 9. Causal decode priority and exactness

* The reference orders decode slots by `(cohort, index)`. That order is
  load-bearing for sampled streams: `run_decode_batch` only enables the `wide`
  path at `temperature == 0`, and a sampled peer must keep the same step
  boundaries and RNG counters. **Reordering decode slots inside a step would
  change the sampler RNG sequence and break sampled parity, so it is not
  available as a scheduling lever.** `test_sim.py` asserts both arms keep
  `(cohort, index)` order on every step.
* The only priority lever that preserves parity is **step-level**: choose a pure
  decode step over a mixed step when a decoder's window is at risk. FFDC's F3
  does exactly that and nothing else.
* No weight, precision, sampler, kernel, memory-layout or build change is
  proposed anywhere in this study. The candidate delta changes when decode
  windows are advanced and recorded, and when a sequence may use large solo
  chunks. That is a scheduling and accounting change only.
* Both arms complete all eight prompts with exactly `8 * 409,600` prefill rows
  and zero terminal errors (`test_sim.py::test_every_stream_completes_its_prompt_exactly`).

## 10. Candidate delta

`candidate_delta.patch`, 58 lines, 5 hunks, against
`control-plane/src/ffi.rs` only. Verified to apply cleanly to a pristine copy
(`patch -p1 --dry-run`); **not compiled, not tested, not reviewed.** It must
pass the Mandatory Pre-Deploy Review Gate before it goes anywhere near a node,
and it should not be built on a compute node.

**Delta A — complete the decode-window accounting (3 hunks, recommended).**
`begin_step` is called for decoders in `run_decode_batch`; `begin_step` is
called on mixed steps with no adaptive primary; mixed steps record decode work
regardless of `cold`. Effect: 62,320 late replacements become visible in the
fresh-estimate regime. Behaviour on the three cost models tested: **identical**
schedules, identical worst rolling windows, identical step counts (table H).
Risk: the ring becomes fuller, so `slack` is tighter and grants are more
conservative. That is the safe direction, and no tested model changed.

**Delta C — un-latch `prefill_mixed` (2 hunks, optional).** `full_chunk`
becomes `!has_decode && use_ring`, with `can_yoco` additionally gated on
`prefill_offset == 0` so the invariant the latch protected still holds. Effect
in the simulation: part of the 0–15% cold-finish gain. Risk: it changes the
chunk size a partially-prefilled sequence uses on the next decoder-free step.
Ship it only after Delta A has been observed on a dev machine.

**Deliberately not shipped.** The FFDC scheduling rewrite (F1–F5, F7). The
measured benefit is 0–15% on cold finish and it does not reach the stated goal;
shipping a scheduling rewrite that cannot deliver the goal would add risk for
no outcome. Its helpers were removed from the patch so the delta adds no dead
code. The design, the frontier and the arithmetic are in §3 and §6 for whoever
picks it up.

## 11. Starvation, worst rolling window, p99

* **Starvation.** The reference bounds cold starvation at
  `ADAPTIVE_STARVATION_GAP = 10 s` via `select_adaptive_primary`, and FFDC
  keeps its own clock so refreshing the gap budget cannot reset it. Measured
  FFDC heartbeats: 1,409 in the source-default eight-cold run, 0 in regimes
  where the plan grant always succeeds.
* **Worst rolling 10 s window.** Reference 105 tokens (source default), 196
  (archived band), 409–448 (feasible fixtures). FFDC 115 / 306 / 401–448.
  Both arms are far below 400 whenever `FLOOR*D > WINDOW*T`, which is
  arithmetic, not scheduling (§3.1).
* **p99 inter-token gap.** Reference 51–107 ms; FFDC up to 248.9 ms because it
  uses a maximum mixed step. Both stay under `MIXED_GAP = 250 ms`.
* **Tool continuation.** 262–318 s for both arms, all tool sizes tested, against
  a 500 ms target.

## 12. Limitations and what remains unknown

* **No hardware.** Every step cost is SRC, ARCH or HYP (§7). No number here is a
  measured speed. The archived client figures are unqualified and their context
  lengths are unstated.
* **The single decisive unknown is `r`**, the marginal cost of a prefill row
  inside a step that already sweeps the weights. It decides whether the
  eight-cold goal is a 40-minute or a 4-hour problem (§3.4). It is unmeasured.
  A dev-machine grid of `M(C,n)` for `C in {16,32,64,128,256,512}` x
  `n in {1,2,4,7}` at a fixed context, plus `D(n)` at 409,600 context, would
  settle it. That is a future isolated protocol, not executed here.
* **`rd = r` is unverified.** The reference assumes a decode slot inside a mixed
  step costs one prefill row. Sweeping `rd` to 50 us changed cold finish by
  0.5%; a sweep to much larger values was not run.
* **The archived `D(n)` band is slowest-stream and context-unknown.** A
  409,600-token context reads 364.5 MB of KV per stream per decode step
  (890 B/token x 409,600); eight streams is 2.916 GB per step. That term is
  D01's lane and is only a lower bound here.
* **Not modelled:** physical KV page pressure (d57 §1.3), Engram reservation,
  `broken`/fatal paths, revocation, parked-session TTL, live-prefix deferral,
  and the runtime's speculative row budgets (d57 §4).
* **Negative result preserved:** no scheduler I built accumulates eight
  concurrent 409,600-token streams, and §3.4 shows why none can at the source
  default row cost.

## 13. Reproduction and artifacts

```
cd work/b01 && ./run.sh
```

`run.sh` pins `taskset -c 2`, one job, no network, no build, and runs
`conformance.py` (16 tests), `test_sim.py` (13 tests), `run.py`
(tables A–G, 59 cases) and `extra.py` (tables H–J), then verifies that
`candidate_delta.patch` applies to the pristine reference copy and prints
checksums.

| artifact | role |
|---|---|
| `PLAN.md` | pre-work plan, assumptions, counterargument, disproof, hardware protocol |
| `refport.py` | exact integer port of the reference decision code |
| `conformance.py` | 16 assertions reproduced from the reference's own tests |
| `sim.py` | discrete-event simulation, reference arm and FFDC arm |
| `scenarios.py` | cost models (SRC/ARCH/HYP labelled) and arrival traces |
| `test_sim.py` | invariants, red-first reproductions, exactness guards |
| `run.py` | tables A–G |
| `extra.py` | tables H–J |
| `apply_delta.py` | regenerates the candidate delta from the pristine copy |
| `candidate_delta.patch` | 58-line uncompiled delta |
| `out/results.json` | all 59 cases, machine readable |
| `scratch/a/` | pristine copy of the two reference files, for patch verification |

### 13.1 Checksums (SHA256, at delivery)

`REPORT.md` is excluded: a file cannot contain its own hash.

```
7c47f3348ec3cbdb3fa51033192c9f374c034fdaf4c806374181d0c6f3b7da21  PLAN.md
ca5f652a3a1f51c2919a46e030e7d3927b74a4b787fe911a27ea0e2640c3dd5f  candidate_delta.patch
384b728bcfec02750546a3cc7032a2384fa01d76cad665b2fb56eb58ea73f628  apply_delta.py
3444ad03ab7b837adf442760f02d18d11c04753bf0b94a389dbf32fa487befe4  conformance.py
8eccd8d25114f0ce8bb98c63bfed7b66d1a631543d3d5c7e5c427b9421bf5500  test_sim.py
784ace46f25de3129f4b9c0ca79283ad3f5a0f4645a3a7e0826c948064ec1892  refport.py
4f5558ae2b61af10b486554cf4c4ec8ec7148fa7a706e6384134a1ff41328d7b  sim.py
623db4228ce8157becdeaba85ae41a903ecc7c91c08b9776e2e91f232d965ff3  scenarios.py
2bd2fe47ef1365e2c4091ff252f4bd2a830134a72a285a1f0c9b7eb2783d6b0c  run.py
d4e5f08124d2f5932be63dc5d8d1b9b7c383f008b4ff1cc0005987455f922134  extra.py
886ed3954800ba07ffdec0a5ed4c8f3fb3709770da1aa7f9f51a40b46b6156f5  run.sh
2253b4d55c865789ace83f1ca93b47fcbbf8a258fdc6be45d8c001c1ff0d17d8  out/results.json
```

## 14. Independent review asks

1. Re-derive §3.1–§3.5 from the constants in §7 without reading my code.
2. Re-run `./run.sh` and check the checksums and the 16/13 test counts.
3. Re-check that `conformance.py` really asserts the reference's own numbers and
   that I did not weaken any of them.
4. Attack F1 and F3: is there a path in the reference that refreshes
   `progress_at` for a queued cold context, or that lets a short return preempt
   during pure prefill, that I missed?
5. Attack the claim that `r` is the decisive unknown: is there a lossless lever
   that lowers `r` inside a mixed step without touching weights or precision?
   That question belongs to A01/C01/D01, and it is the one that decides whether
   this goal is reachable at all.

[Local workflow details omitted.]
