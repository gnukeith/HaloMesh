# D271 PLAN — exercise the comparison controller at real scoring limits

Assignment D271, critical D engineering, sole writable destination `work/d271`,
[Local workflow details omitted.]
approvals, commits, network, services, targets or writes to existing inputs.

## 0. Input verification at outset
All referenced manifests verified read-only before work, none missing:
`Q/md7`, `Q/d239`, `Q/md6`, `Q/d235`, `Q/d224` (+ `extra.sha256`), `Q/d238`,
`Q/d240`, `cycle/pinned/md5d`. No other workspace was opened.

## 1. Current full path and cost
MD7 joins path A (`md1_controller.run_comparison`), path B
(`md4_gate.run_attempt` + independent `md4_gate.replay`), the D239 external receipt
adapter, and an MD6 three-rank cohort. Its published run exercised only the default
2-stream x 600-step fixture (10 pairs, 1350 tokens/stream/arm, ~10.8 s active at
18 ms period) and did not measure peak RSS or cohort cost. Dense 8-stream sustained
lengths (D271 target) are constrained by `md1_fixture.MAX_STREAMS=8`,
`MAX_STEPS=4096`, `MAX_EVENTS=400000`, `LIMITS` and `md4_gate`'s
`MAX_*`/`declared_work` checks. The live cost unknown is whether both frozen paths
agree at the largest admissible fixture and what exact limit blocks 8-stream /
sustained work.

## 2. Work to remove / add
Do not modify frozen scorers. Add one bounded harness under `work/d271` that:
- runs the unchanged valid default fixture through both frozen paths and MD7 receipt
  adapter first, with an independent integer-ns floor oracle (D235);
- probes the smallest non-default 8-stream and sustained-length profiles that pass
  schema bounds (`profile_problems`) but fail `md4_gate` before scoring;
- preserves sealed, interrupted, every MD7 mutation, rank/attempt replay across
  arms, a legitimately reversed (BA) pair, and partial replay artifacts;
- meters comparisons, bytes read (pathlib artifact reads), peak RSS and exclusive
  wall time for scoring vs observation separately;
- compares a minimal exact streaming alternative only if a bounded run demonstrates
  that materialisation, not a frozen gate, is the limiting factor.

## 3. Assumptions
A1 the pinned md5d modules are the frozen scoring paths under test and are imported
read-only.
A2 "real limits" = frozen plan 10 pairs, 3-rank decision/attempt chain, 8 streams
from `md1_fixture.MAX_STREAMS`, sustained length >600 steps / primary history
409600 tokens, all with active span >=10 s (D261 owns sub-ten-second policy; D267
SSE excluded).
A3 `Path.read_bytes`/`read_text` cover frozen artifact reads; module imports are
excluded and stated.
A4 no speed/hardware/parity claim is made; all evidence is L2 synthetic CPU.

## 4. Conditional end-to-end opportunity and counterargument
Opportunity: find whether the integrated controller can actually admit full-scale
evidence, and if not, deliver the smallest reproducible gate limit and failing case
before any expensive scaling. Counterargument: rejecting a profile may be an
intentional fixed-plan policy, not a defect. We report it as a measured limit and
separate any path-status disagreement from a correctness bug; no repair is attempted.

## 5. Minimal disproof (falsifier)
F1 default valid integrated case is not eligible, or path A and path B disagree on
outcome, pair status, estimator ratio/verdict, or receipt binding.
F2 any integer time arithmetic check disagrees with D235 exact integer floor or
loses integer type at large ns values.
F3 a schema-bounded 8-stream or sustained-length profile passes `md4_gate.run_attempt`
instead of being refused; or a mutation/replay/partial replay is accepted.
F4 observer receipt validation accepts a receipt whose arm disagrees with the sealed
md4 evidence arm, or exceeds D239 record bounds.
F5 peak RSS exceeds 450 MiB or persistent scratch exceeds 256 MiB.
F6 if generator/comparator materialisation is the first limit, an exact streaming
alternative disagrees with the frozen result on the bounded fixture.

## 6. Exactness and independent validation
Integer nanoseconds and sha256 digests only for time/binding; D235 independent oracle
checks every per-stream rolling floor; both frozen scoring decisions and sealed
evidence digests are compared field-by-field; observer ledger close record is
recomputed and bounded. No original test or guard is weakened or edited.

## 7. Future isolated hardware protocol (not run here)
A real paired recorder with per-rank decision records and external append-only
terminal store is a separate authorization; this harness is bounded synthetic CPU.

## 8. Retention and fallback
Retain `PLAN.md`, `REPORT.md`, `d271_exercise.py`, `run.sh`, `out/` (cases, sealed and
interrupted attempts, mutated failures, metrics, hashes). If a required event cannot
be represented, the case stays denied, names the first missing event, and the
failing artifact is retained; no approximation or silent fallback.
