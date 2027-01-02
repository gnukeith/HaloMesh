# B07 — realized-earliness debt policy for indivisible minimum cold chunks

Scope: an executable alternative to per-step duty pacing, for the case where a minimum
16-row cold chunk is deferred forever. Own lane only. No engine edits, no cargo, no
network, no children, no commits. All edits under `work/b07/`. Run on CPU 15 with
`taskset -c 15`, one job, <= 384 MiB.

## 1. Current full path and cost

Shipped mixed step (`reference-wave8/control-plane/src/ffi.rs:4129-4232`,
`scheduler.rs:652-841`), per step:

1. `MixedBudget::grant` — **per-step duty pacing**. It requires
   `minimum * min_steps + 2 * extra <= WINDOW` and `minimum + tool <= MIXED_GAP`,
   then bounds rows by each decoder's `DecodeWindow::slack`. Memoryless: the same
   budget is re-derived every step from a fixed pace constant.
2. If `grant` is `None` and `age < MIXED_GAP` and `can_fit_minimum`, the engine
   yields one **pure decode** step (deferral).
3. Otherwise it **forces** a chunk: `remaining.min(cap).clamp(1, HM_MIXED_PREFILL_CHUNK_MIN)`
   for the cold target — up to 16 rows with **no rolling-window check at all**
   (confirmed independently by `cycle/d57/REPORT.md` §1.2).

B05's exact core (`cycle/b05/src/rolling.rs`) replaces the heuristic with an exact
past ledger (`stream_t_max`) plus a future guard charged at the *committed* pace
(`stream_guard_max` with `p = p_max`) plus a per-step pace bound
(`rows_within_pace`). It never forces an unchecked chunk — and that is its trap:
when `rows_within_pace < 16` it returns `Defer` on every step, so a cold session
that arrives while another session is decoding **never** finishes prefill.

Cost of the trap, in B05's own parameter set (decode 11.06 ms, row 1 ms, fixed 2 ms,
err 2 ms, one accepted token per step): committed pace is 25 ms per step, the non-row
part of a mixed step is 15.06 ms + n, so the sustainable grant is 8 rows at n=1 and
1 row at n=8 — always below `CHUNK_MIN = 16`. Cold completion is infinite.

## 2. Work to remove

The **memoryless per-step pace constraint**. The floor is a rolling 400-token /
10-second ledger, not a per-step rate: a stream may run slow steps as long as the
tokens it already delivered landed early enough to pay for them. B05 already computes
the exact past obligation (`stream_t_max`); what is missing is a *spendable*,
auditable, realized-only credit and a future guard that charges catch-up at the
**cheapest certified step** instead of at the committed pace.

## 3. The policy (executable, integer nanoseconds)

Per stream, per step:

* `t_max` — B05's exact past obligation, unchanged. Necessary and sufficient for
  this step given what has already landed.
* `debt_max` — latest admissible landing if **every later step is the cheapest
  certified step** (`c_cheap = decode + err`) delivering tokens at the stream's
  **realized** rate `(num, den)` = (tokens, steps) over its own last 400 steps, where
  a step in which the stream was excluded counts as zero. Charge is step-quantized:
  `ceil(owed * den / num) * c_cheap`, never `owed * p`. An unobserved rate is
  `(0, 0)`, which is refused rather than assumed.
* `bank = debt_max - (now + p_max * b)` — the realized earliness, in nanoseconds,
  measured against the committed pace line for this step's `b` tokens. It is derived
  **only** from `ring[0..len]` (the stream's own last <= 400 commits) and from
  realized per-step counts, so credit older than the window is structurally
  unspendable and no unobserved future acceptance is ever assumed.
* Spend: rows = min(rows_before(t_max), rows_before(debt_max),
  rows_before(MIXED_GAP), rows_before(step_budget), cap). Grant only if
  rows >= min_rows (indivisible). Two spend modes: `Thrifty` (grant exactly
  `min_rows`, the named design) and `Greedy` (grant the largest admissible chunk).

Gates preserved: exact past ledger; 400/10 s floor; `CHUNK_MIN = 16`,
`CHUNK_MAX = 512`; `MIXED_GAP = 250 ms`; step budget; refusal (never silent
service) when no plan of cheap steps can keep the ledger; every decision labelled
`Certified` or `Estimate`; two independent checkers plus a naive reference.

## 4. Assumptions

1. Cost inputs are **certified upper bounds** when `certified` is set; with estimates
   the debt guard is not evidence, so it is dropped and the decision is labelled
   `Estimate` (same discipline as B05).
2. A pure decode step costs at most `decode + err` and delivers at least the
   stream's realized minimum. This is a scheduler commitment about its own future
   cost, re-validated every step — not a prediction about acceptance.
3. The ledger is per stream; a stream excluded from decoding realizes 0 and therefore
   cannot spend.
4. `row * n_decode` inside v3d's `fixed` is a safety allowance
   (`scheduler.rs:769-773`), not a realized cost: B05's harness never spends it. I
   keep B05's cost assumption for comparability and test the honest variant too.

## 5. Conditional end-to-end opportunity, and the counterargument

Opportunity (simulation only, explicit costs): with one accepted token per step and
dynamic arrivals, cold completion goes from **never** to a finite, measured number,
and the shipped unchecked 16-row forced chunk is replaced by a checked grant. At
n=1, b=1 the bank accrues ~11.9 ms per cheap step and a 16-row chunk costs ~7.1 ms
against the pace line, so roughly every other step can carry a minimum chunk.

Counterargument, stated up front: the bank is only as good as the catch-up
assumption. If the realized delivery rate falls below the planned rate, credit already
spent cannot be un-spent, and the honest outcome is a refusal or a reported violation,
not a silent one. A first version planned on a per-step minimum clamped to one token,
which lies for a stream that delivers on only some steps; the rate-collapse test
caught it and the planning rate became a true window rate. Second: spending the whole bank in one 512-row chunk creates a 512 ms
silence and breaks the sub-500 ms tool-continuation target — hence the `MIXED_GAP`
gate and the `Thrifty` mode. Third: with uncertified bounds the policy degenerates to
"exact past ledger only", which B05 already showed is *worse* than v3d's conservative
heuristic. I expect and will report that.

## 6. Minimal disproof

* A certified scenario in which the debt policy violates the floor while B05 does
  not, or makes no cold progress at all -> the design is dead.
* A rate-drop scenario in which the policy keeps granting chunks after the realized
  rate falls, instead of refusing -> the "realized only" claim is false.
* A trace-equality failure between my harness and B05's harness on B05's own matrix
  -> the comparison is invalid.

## 7. Exactness

Integer nanoseconds throughout, no floats, checked arithmetic, typed refusals. The
past bound is exact (necessary and sufficient). The debt bound is **sufficient, not
necessary**: it assumes every later step is cheap. Real arithmetic, not finite
precision, is what limits it.

## 8. Independent validation

1. Two independent checkers (A67 `Deadlines` form; brute-force minimum-window sweep)
   plus a naive O(n * candidates) reference, re-implemented in this lane and
   cross-checked against `cycle/a67/check.py` semantics on random traces.
2. My harness must reproduce B05's harness **trace for trace** on B05's own scenario
   matrix before any comparison is reported.
3. Oracle: the same policy with true costs and the true rate; plus an unbounded
   reference that ignores the floor, to bound cold completion from below.

## 9. Future isolated hardware protocol (not run here)

Promote only after: (a) a certified per-step cost bound from the real engine (the EMA
is not a bound); (b) a real mixed-step trace with measured `decode`/`row` and
measured accepted tokens per step; (c) a replay harness that feeds recorded step
costs into this decision core and checks the visible trace with the same two
checkers; (d) an A/B against the shipped forced-chunk path on identical arrivals.
Level now: **L2 simulation with an L3 host decision core**. No hardware claim.

## 10. Retention and fallback

Retain the debt core as an alternative decision function next to B05's exact core;
select it only when `certified` holds and the stream has realized history. Fallback
experiment: if the debt policy refuses or violates anywhere B05 does not, fall back to
B05's pace bound and report the case.
