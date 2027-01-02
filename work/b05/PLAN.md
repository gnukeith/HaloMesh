# B05 - exact rolling-ten-second replacement deadlines

Isolated prototype. Read-only inputs: `cycle/brief.md`, `cycle/a67`, `cycle/d67`,
source alias `../reference-wave8` (v3d control plane). Nothing else read.

## Current full path / cost

The v3d adaptive mixed path prices one step like this (`scheduler.rs` `MixedBudget::grant`,
`DecodeWindow::slack`, `ffi.rs` `run_mixed_batch`):

- a per-stream `DecodeWindow` ring of the last 400 commit instants, cleared whenever
  `begin_step` sees a step-id gap;
- `slack()` folds three unrelated limits into one number: the 250 ms `MIXED_GAP`,
  a 25 ms/token cold `pace`, and a `deadline` closure that charges future steps at the
  *minimum* chunk cost;
- `grant()` turns that single `limit` into rows.

Cost of the current path: one `O(400)` scan per decode stream per step, plus a heuristic
that is not the criterion it is trying to enforce.

## Work to remove

1. **The ring is resettable, the obligation is not.** `begin_step` clears `times` on a
   step-id gap. After D67 a stream that misses `decode_indices` for one step comes back
   with an empty ring while its true trace still owes up to 400 replacements.
   `cycle/a67` already proves the consequence: `missed` (empty ring, 51 rows, finish
   10.001 s, `EveryWindow` false).
2. **The limit is not the deadline.** `slack` mixes a latency gap, a cold pace and a
   future-cost plan into one bound, so it can be looser or tighter than the exact
   replacement deadline.
3. **No certified bound.** `MixedBudget` is built from `EmaState` point estimates. An
   EMA is not an upper bound and must never be reported as one.
4. **No truthful overload.** `grant` returning `None` is not the same as "this request
   cannot be served at the floor", and neither is counted.

## Assumptions

- `offer` is the instant the **first visible output token** lands, which is what
  `cycle/a67` `first_mixed` / `delayed_first_mixed` model. Under that reading the
  criterion demands 401 tokens (ranks 0..400) inside the first 10 s, with rank 399
  strictly before `offer + 10 s`.
- Time is integer nanoseconds. A67/check.py use integer microseconds; v3d uses
  `Duration` (ns). ns is chosen so the port can reproduce v3d's own unit vectors exactly.
- A mixed step is lockstep: every decode slot lands at the same finish instant, so one
  `t_max` binds the whole step.
- The core's *past-obligation* check is exact (necessary and sufficient for this step).
  The *future* check is A67's `Guard`, which is sufficient only, and only with a
  certified per-token period `p` and margin.

## Conditional end-to-end opportunity

If the exact core replaces the heuristic limit, a step can be sized to the true deadline
instead of a plan-dependent one, and refusals become countable. On the A67 `missed`
witness that is 47 rows landing at exactly 10.000 s (admissible) instead of 51 rows
landing at 10.001 s (inadmissible).

## Counterargument

The heuristic is not arbitrary: `slack` charges future steps at the minimum chunk, which
is a legitimate plan, and it also enforces `MIXED_GAP` (a TTFT/starvation limit) that the
rolling criterion does not care about. Replacing it with a pure rolling deadline could
regress TTFT. So the prototype keeps the gap limit as a separate, labelled constraint and
measures both policies on the same scenarios rather than asserting the exact one wins.

## Minimal disproof

Port v3d's `DecodeWindow`/`MixedBudget` after D67, reproduce its five own unit tests
bit-for-bit, then show one reachable state where its grant lands after the exact deadline
while the exact core refuses or grants less. If no such state exists, the heuristic is
already exact and this prototype is redundant.

## Exactness

- Ground truth is two independent checkers on the full trace: A67's `Deadlines` form
  (`O(n)`) and a sliding-window minimum count (`O(n)`), cross-checked against a naive
  `O(n^2)` count and against an exhaustive small-trace sweep in the style of
  `cycle/a67/check.py`.
- Ideal vs finite precision: the criterion is over the reals in Lean; the prototype is
  exact over integer nanoseconds, so no rounding enters. Boundary cases (`t+10` exactly,
  ties) are the only place a real-valued and an integer model could differ, and both
  checkers agree there.

## Independent validation

Not self-approved. The port is validated against v3d's own committed unit vectors
(`scheduler.rs` tests) and against A67's `choices`/`missed` witnesses, which are
independent of this code. `cargo anneal verify` is **not** run here (no cargo allowed),
so Profile v1 compatibility is argued from the skill's stated trigger list, not verified.

## Future isolated hardware protocol

Not in scope. This prototype is L1/L2 (arithmetic plus a deterministic host simulation).
Any L4 claim needs a real cluster, an owner-approved protocol, and the pre-deploy review
gate. No simulated count here may be read as hardware speed.

## Retention and fallback experiment

The exact core is additive and standalone: no production integration, no new flags. The
fallback experiment is to run both policies over the same deterministic scenarios and
keep the exact one only where it strictly dominates (fewer violations, or a refusal that
the exact checker confirms was necessary). Negative results are kept.

## Scope guard

One core, `rustc --test`, no cargo, no network, no device, no writes outside
`work/b05`. Maximum 256 MiB scratch. Generated binaries are deleted after the run.
