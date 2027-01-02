# D80 counterstudy plan (department A, CPU 12)

## Current full path and cost
- Input: read-only `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/a04/{ccp,run,sweep,tests}.py`.
- a04 claims CPU-side causal competing proposals (CCP) beat single sources under a
  scripted surrogate, using budget=8 tree rows, no RNG in selection, greedy/sampled
  exactness tests, fidelity and budget sweeps, and a source/selector micro-overhead.
- Path costs: selector/sources are CPU microseconds; draft generation, target
  verification rows, and selector overhead all consume real step time. a04 only
  reports CPU source+selector microseconds and excludes draft generation and target
  verification; its `beta_max` uses allocated tree size (`len(tree)`) rather than
  target rows actually evaluated, and `run_task` can emit past `task.total`.
- Work to remove: no shared code is modified. This study adds an independent
  generator/oracle/harness and leaves a04 inputs intact (checksums recorded).

## Assumptions
- Synthetic tasks are models of target conditional distributions, not hardware speed.
- Held-out generator must be original: no prompts/templates/family weights from a04
  or the repo; deterministic seeds; small CPU-only runs on core 12.
- Exact semantics: greedy output must equal serial greedy prefix; sampled output must
  have target conditional distribution. If the harness caps a final step at horizon,
  truncation must only drop tokens beyond the requested horizon and preserve prefix
  distribution.
- Costs are normalized to one serial target step: verification row cost beta,
  non-target generation cost gamma per property/source, selector CPU fraction c.

## Conditional end-to-end opportunity and counterargument
- Opportunity: if multiple cheap, complementary CPU proposal sources cover copy,
  local arithmetic/template, and recurrence patterns, a causal calibrated selector
  can raise accepted tokens per target row and beat a single source after costs.
- Counterargument: a04's apparent advantage may be an artifact of (a) an oracle
  drafter that calls the target's exact conditional, (b) a bank trained from the same
  scripted generator/templates, (c) target outputs being nearly Markov in the last
  token so recycle memorizes them, (d) charging fewer rows / excluding generation
  and verification costs, (e) horizon overshoot inflating tau, (f) tie-breaking and
  coarse strength bins, and (g) shifts where assumed acceptance correlations fail.

## Minimal disproof
- Build original 5-family synthetic generator (unfamiliar coding, debugging, math,
  tool planning, repetitive copying) and a causal oracle/ceiling.
- Run a04 selector/calibrator/sources on it via read-only import, plus corrected
  accounting, horizon cap, and an independent-drafter variant.
- Test future invariance (change future task script, compare current proposals),
  per-family high/low acceptance, ties, row-budget/accounting mismatch, and shifts.
- Tune best single source and simple calibrated competitors on dev; reevaluate
  heldout same and shifted mixtures with generation+verification costs.

## Exactness and verification
- Compare every mode to serial greedy up to horizon; test sampled emission marginal
  with exact tree-path probability vs Monte Carlo draws; assert no overshoot in
  corrected harness.
- Record commands, checksums, relative artifact paths, and negative results in
  REPORT.md. No network, hardware, approvals, or writes outside work/d80.

## Future isolated hardware protocol (not run here)
- Only after dev CPU verdict: frozen code/config, core-pinned offline run on
  assigned dev CPU, then separate approval for any hardware benchmark; measure
  request-level target forward rows, draft compute, CPU selector time, p99,
  slowest stream, exact greedy/sampled parity, memory, and rollback.

## Retention and fallback experiment
- Retain only if corrected held-out and shifted costs beat best tuned single source
  and simple calibrated competitor with positive margin and no exactness failure.
- Fallback: single tuned source or serial decode (nospec) with no silent fallback;
  preserve negative findings and leave a04 inputs untouched.
