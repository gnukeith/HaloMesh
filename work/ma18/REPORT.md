# MA18 REPORT — decoder challenged at equal completed workload, fixed history, priced proposal

**Decision for A.** At equal **completed** generated workload (8 tasks x 128 tokens = 1024
committed tokens per family, exact length stop, fresh held-out seeds) the winner is **not**
one arm: it depends on family *and* on the number of concurrent users. At S=1 the winners are
suffix (edit), ordinary (code), K3 (reason), K3 (prose). At S=8 they are suffix (edit) and
**ordinary for code, reason and prose** — batching amortises the step that speculation buys,
so at 8 users speculation stops paying for reason and prose. The outcome-only decision policy
is legal and causal but **never beats the best fixed arm in any of the 8 cells** (+3.6% to
+35.8% over the best fixed arm), so it is not recommended for integration as it stands.

## What was challenged
D270 stopped every arm at **W=1024 scheduled rows**, so arms finished different numbers of
complete tasks (edit 7, code 8, reason 6) and per-commit cost hid the unfinished tail. MA18
re-runs the same real adapter and the same V slices with the workload fixed on **completed**
tokens instead, plus 1 and 8 users, matched per-position draws, a denial census and a
falsification test. No second D268 caller rewrite: D270's `d270.cpp` is compiled into this
translation unit and its `run_chain_step`/`run_stream` are the control implementation.

## Controls (all pass; numbers in `results.txt`)
* **D270 equal-row reproduction** (their `run_stream`, their eval seeds, W=1024):
  edit ord 8 tasks/1024 commits, suffix 7/920, k2 7/1003, k3 7/992, tc2 4/588, tc3 3/493;
  code ord 8/1024, suffix 7/1018, k2 4/596, k3 3/471, tc2 4/602, tc3 3/481;
  reason ord 8/1024, suffix 6/868, k2 7/931, k3 6/881, tc2 5/726, tc3 4/620.
  This reproduces D270's headline (edit 7, code 8, reason 6 complete tasks) and its two-choice
  deltas (code tc2 602 vs k2 596 = +6; tc3 481 vs k3 471 = +10; edit tc2 588 vs k2 1003).
* **Cross-check** `XCHK`: my step reproduces D270's `run_chain_step` with
  `token_diff=0 counter_diff=0` and identical rows/commits for all six arms, 4 families.
* **Tape control** `TAPE_CTRL diff=0`: my per-position tape equals D270's `serial`.
* **Unavailable tree** `UNAVAIL`: tree4/8/16 are denied on every family (12/12), counted as
  denials, never silently substituted.
* **Post-miss mutation** `FALSIFY_MUT`: mutated 3/4/15/7 predicted tokens after a miss,
  `changed_tokens=0` in all four families.
* **No-peek** `FALSIFY_NOPEEK`: salting the draw key of every position >= 64 leaves the
  policy decision digest identical in all four families, while the deliberately peeking
  counterfactual differs on 13/92/35/45 decisions — the test has power.
* **Gates** (every arm, both user counts): `completed=1 tasks=8 tokens=1024`, `denials=0`,
  `mismatch=0`, `law_fails=0`, `draw_dup=0`, `draw_leak=0`, `draw_missing=0`,
  `draw_override=0`. Every committed position consumes either its own keyed target draw or
  an accepted draft; `pos_no_draw` equals the q-arm accepted count exactly.

## Main result — equal completed workload, reference weights (row=1, step=8, node=.25, ent=.05, probe=.05, draw=.15, byte=1/65536, round=2, publication 12 B/token)
Cost units are D270's arbitrary row-units, **not time**. All arms complete 8 tasks / 1024 tokens.

| family | S=1 winner (cost) | runner-up | S=8 winner (cost) | runner-up |
|---|---|---|---|---|
| edit | suffix 7971.5 | k3 9699.0 | suffix 2921.6 | ord 2979.7 |
| code | ord 13472.3 | suffix 13528.9 | ord 2979.7 | suffix 3036.4 |
| reason | k3 11103.8 | policy 11757.4 | ord 2979.7 | suffix 3436.7 |
| prose | k3 11406.4 | k2 12301.2 | ord 2979.7 | suffix 3342.7 |

Policy vs best fixed arm (costref): edit +29.6% / +19.7%, code +3.6% / +35.8%,
reason +5.9% / +31.0%, prose +12.4% / +34.5% (S=1 / S=8). The policy's forced 6-step
round-robin exploration and EMA of realised commits/cost never recover the best fixed arm.

## Arithmetic region in which each arm beats every legal competitor (w_step, exact)
| family | S=1 | S=8 |
|---|---|---|
| edit | suffix [0, 15.258), k3 (15.258, inf) | ord [0, 6.838), suffix (6.838, 17.062), k3 (17.062, inf) |
| code | ord [0, 20.457), k2 (20.457, 33.880), k3 (33.880, inf) | ord [0, 69.522), tc2 (69.522, 230.052), tc3 (230.052, inf) |
| reason | ord [0, 1.238), suffix (1.238, 5.265), k3 (5.265, inf) | ord [0, 18.348), k3 (18.348, inf) |
| prose | ord [0, 4.249), suffix (4.249, 5.111), k3 (5.111, inf) | ord [0, 19.125), k2 (19.125, 31.639), k3 (31.639, inf) |

The two-choice arms own a region only in the code family and only at 8 users (tc2 for
w_step in (69.522, 230.052), tc3 above 230.052); in every other family and at S=1 their region
is empty. Empty region = the arm beats no combination of competitors at any non-negative step
weight.

## Predictions (frozen in PLAN.md before the run) — expected vs observed
* **P1** (winner unchanged from D270's equal-row winner): **holds at S=1** for all four
  families; **falsified at S=8** for reason and prose (k3 -> ordinary).
* **P2** (policy within 5% of the best fixed arm): **falsified** — only code at S=1 (+3.6%)
  is inside 5%; the policy never wins.
* **P3** (equal-work crossover strictly larger than D270's equal-row crossover): holds for
  edit (15.258 vs 13.080), code (22.315 vs 20.564) and reason (4.664 vs 4.194), **falsified
  for prose** (5.057 vs 6.130). D270's numbers are per-commit at equal rows and mine are at
  equal completed tokens, so this comparison is indicative, not like-for-like.
* **P4** (8 users cut rounds/steps per completed token without changing the winner): the cost
  reduction holds (costref falls ~4x), the **no-winner-change clause is falsified**.
* **P5** (a cold miss just before EOS costs one extra step plus unneeded rows for every
  proposing arm): the mechanism is **confirmed where a miss occurs** and **falsified as a
  universal** — see the microcase below.

## Cold miss just before EOS (fixed history, 2 tokens remaining, e0=126)
Every arm starts from the identical prefix produced by ordinary decode, so the comparison is
at fixed history. The case is the first fresh seed whose K3 first draft differs from the tape
token (a guaranteed miss for one-hot/suffix, only a possible miss for q arms).
* edit seed 600296: suffix cold miss — 1 commit, 1 unused row, 2 steps to finish; k2/k3/tc2/tc3
  commit 2 tokens in 1 step.
* reason seed 620037: k2, k3 and tc3 cold miss — 1 commit, 1 unused row, 2 steps; ord/suffix/tc2
  finish in 1 step.
* prose seed 630000: k2, k3, tc2, tc3 cold miss — 2 steps each.
* code seed 610000: no arm misses at this position.
A cold miss therefore costs exactly one extra step plus the unneeded proposal rows, and it is
arm- and family-dependent whether the miss happens at all.

## Unneeded proposal cost, publication, per-stream time
Unneeded rows (built, never verified/committed) are charged: code k3 S=1 wastes 1196 of 2220
rows, edit k3 only 55 of 1079; proposal nodes/entries/q-wire are charged for every built draft
including the discarded tail. Publication is counted per committed token (1024 events,
12288 B per run) and is included in the byte charge. Host wall time of the five slices
(proposal, plan, verify, commit, publication) is measured separately and never enters a
crossover: e.g. reason S=8 ord total 497091 ns with per-stream max 70652 ns / mean 67534 ns,
k3 560438 ns with max 81802 / mean 72037; edit S=1 ord 507099 ns, suffix 420601 ns,
k3 478131 ns, policy 488127 ns. These are harness-only host slices, not engine or model time.

## Gaps, uncertainty, cost
L1 math + L2 simulation + L3 host harness only. No device, HIP, RDMA, weights or model rate;
no synthetic session is qualified. Reference weights are arbitrary row-units. The S=8 model
charges one gate (W=17+16S), one learned packet and one gate/plan/verify round set per batch
step with the maximum proposal rounds of the streams — a stated modelling choice that is what
makes batching cheap. `tape_diff` counts the first law-equivalent departure from the serial
tape per stream (8 per run = 8 streams). Publication bytes (12 B/token) are modelled, not
measured. The peeking counterfactual is myopic and is a power control, not an upper bound
(it loses to the best legal arm in 6 of 8 cells). Policy is a 6-arm EMA bandit with forced
exploration; a better policy is not excluded by this result. 12 seeds/family, 8 tasks used.
Measured cost of this artifact: full `run.sh` (V slice extract + g++ build + freeze + eval)
5.81 s wall and 345 MiB peak RSS on the single locked core 5, inside the 450 MiB limit.
Two independent `bash run.sh` runs produce a byte-identical `results.txt` once the host
`TIME` lines are excluded (they are wall-clock measurements, not results).

## Integration and named next test
Coordinator A can call the policy through `d270::StepInput{arm,row_cap}` + `d270::propose()`
exactly as MA18 does; the tree arms must stay refused. **Named next test:** replace the
reference weights with D268/p8 measured per-step host times and re-evaluate the eight region
tables **per user count**, because the winner flips between S=1 and S=8 for reason and prose —
a single global arm choice is not supported by this evidence.
