# A8 · Causal branch-vs-chain optimizer

**Disposition · L1 math + L2 simulation only.** No hardware, no engine patch, no
approval, no speed claim. At an equal target shape a single fork changes a step's
commit count by at most ±1, so **3× over the strongest equal-shape chain is
impossible** for every b ≥ 1 and every r ≥ 1. The largest ratio measured here is
1.1975 paired and 1.2241 on one long trajectory. The deliverable is the exact
break-even law, a validated walk, and a per-cell allocation rule handed to X08.

## Decision

At a fixed K, spend the deepest draft row on a one-token fork branch at depth j
instead of a draft at depth K **iff**

    max_j  P_{j-1} · D_j   >   P_K        and        (b + P_{j-1} D_j − P_K) / (b·r) > 1

with `A_d` = P(row at depth d emits the drafted token | reached),
`P_i = prod_{l<=i} A_l`, `D_d` = P(row at depth d emits the drafter's
runner-up | reached), and r = 1 + h the fork's charged whole-step overhead.
Across the 45 regime × mode × K cells the rule says **fork in 20, depth in 25**.
The rule, not the table, is the deliverable: see `work/ma8/ALLOCATION-X08.md`.

## References

*Original.* The archived Wave 8 client measurements quoted in the parent brief
(22.16/13.89/8.64 tok/s slowest 2/4/8 prose sessions, 39.37 tok/s short solo).
They are observations on a **different stack** and establish no cost breakdown,
so this study uses none of them as a baseline.

*Strongest qualified reference.* V's shipped linear chain at the same K, as the
`ChainAlways` arm: `spec_verify_plan` fixes V = min(K+1, 513, ctx_rem,
out_rem) (spec.cpp:200-217) and the walk is `greedy_commit_count`
(runtime_internal.hpp:1664-1671), `verify_one_hot` (:1636-1649) or the
lossless q walk (forward.cpp:3139-3215). That is the strongest chain this
contract admits, because K is held fixed by definition; the fork's own
non-causal upper bound (clairvoyant placement) reaches 2.7375 commits/step
against the chain's 2.1950, which shows the causal constraint binds.

*Layout and rules.* d92 `single_fork_plan.hpp` supplies the row layout
(:12-19, :219-229, :300-311, :462) and forbids per-child q acceptance
(:172-179). y05 `y05_leaf_fork.hpp:609-680` supplies the fork-row
sample-and-match. The room check uses V's own `kDspine2HybridMaxRows` = 16
(runtime_internal.hpp:86, consumed at spec.cpp:1285 and dspine2.cpp:483,1904)
and `kSpecBatchRows` = 576 (runtime_internal.hpp:110). a107 reaches the same
16-row envelope independently, which is corroboration and not the source.

## Hypothesis against its rival

*Hypothesis.* At identical target shape and identical drafter rows, replacing the
depth-K draft row with a single-token branch holding the drafter's runner-up at
an earlier depth j raises commits per charged step.

*Rival.* The chain's deepest row is the cheapest place to spend a row: the fork's
gain needs the target to emit the **runner-up**, a second-order event, while the
chain's `P_K` is a first-order survival term. A second rival is that the real
lever is K, not the shape — out of scope here, since this is not a row planner.

*Result.* The rival wins wherever `D_j < prod_{l=j..K} A_l`. In the
adversarial every-guess-fails regime the rival wins outright at every K and mode
except onehot at K=4 and K=8. In the runner-up-heavy regime the hypothesis wins
by up to 1.2214 in commits and 1.1975 after the charged overhead.

## Conditions for total improvement

1. **Equal target shape.** V_fork == V_chain, so the target forward is charged
   identically; `Cost::step` uses `rows()*target_row + K*draft_row` and both
   arms share `rows()` and `K`. The fork pays an extra multiplicative h.
2. **The break-even.** `D_j > prod_{l=j..K} A_l`, exact in all three modes.
3. **Nonunit baseline.** The brief's `1/(1-f+f/s+h)` form describes a phase
   speedup; this is not one — the fork changes accepted tokens, not the time of
   any phase. The applicable form is `c/(b·r)`, with b reported per row and
   never assumed to be 1. At r = 1.02 the ceiling `(b+1)/(b·r)` is 1.9608 at
   b = 1, 1.4706 at b = 2, 1.1765 at b = 5 and 1.1029 at b = 8. Reaching 3× at
   b = 1 would need `c − b` = 2.06 commits per step, and the ±1 coupling
   allows at most 1.
4. **Swept supremum.** Over constant per-depth laws with h ≥ g, h + g ≤ 1,
   K ≤ 12 and r = 1.02, the best ratio is **1.2254** at h = 0.50, g = 0.50,
   K = 12, j = 1. Removing the h ≥ g restriction — a drafter whose runner-up is
   likelier than its top-1 — reaches only **1.9608**, still below 2.
5. **Room.** The fork needs two draft rows per slot. Against
   `kDspine2HybridMaxRows` = 16 and `kSpecBatchRows` = 576 that holds at
   S = 1, 2, 3, 4 (8, 7, 4, 3 drafts per slot) and fails at S = 8 (1 per slot)
   and S = 16 (0).
6. **Measured, not assumed.** `A_d`, `D_d` and h must be measured on the
   deployment's own context distribution. This study measures the first two on
   fresh single-token anchors and sweeps the third.

## The law, and what would have killed it

**Exact rational enumeration (L1).** `forkable lossless-q K=3 j=1`:
E[chain] = 2.952000000, E[fork] = 2.640000000, diff = −0.312000000, predicted
−0.312000000, P(+1) = 0.200000, P(−1) = 0.512000 over 126 leaves and 27 paths.
`flat greedy K=2 j=1`: E[chain] = 3.000000000, E[fork] = 2.000000000,
diff = −1.000000000, predicted −1.000000000, P(+1) = 0, P(−1) = 1. No enumerated
path differs by anything other than +1, −1 or 0, which is the ±1 coupling the
3× argument rests on.

**Closed form against the walk (L2).** 75 fixed-shape comparisons at 20 000 steps
on fresh anchors: the largest |walk − law| is **0.0252** (moderate lossless-q
K=4 chain) against a 0.05 tolerance. This is the check that catches row-accounting
bugs in the walk rather than in the algebra.

**Negative control.** Per-child q acceptance — the rule d92 forbids — moves the
sampled law from [0.500000 0.200000 0.300000] to [0.500000 0.266667 0.233333].
The shipped fork-row rule reproduces the target law exactly. Two further broken
walks (keep following branch A after the runner-up matched; adopt whichever
sibling the target prefers) also fail their checks, so the law check discriminates.

**What the harness itself got wrong.** Six defects were found and fixed, which
is the evidence that the checks discriminate. An unclosed brace in the
enumerator; a degenerate per-child example (`a2 = 1`) that made the broken rule
coincidentally correct; an enumerator that passed `fork_next` as `fork_alive`
so branch B was never walked; a chain bonus-row early break that capped the chain
at K commits instead of K+1, inflating the fork's gain by exactly `P_K`; an
estimator that used "there is a subsequent token" as the accept criterion, which
is wrong at the fork row; and a wrong mirror found while auditing the citations —
V carries **two** splitmix64 variants, and the drafter row seed was using
forward.cpp:496's `mix64` (which adds 0x9e3779b97f4a7c15 first) where
dspine2.cpp:24 uses the bare finalizer. It now mirrors the right one. A seventh,
the periodic-anchor phase lock, is reported under negative results.

## Measured counts, no timing

Every entry is commits per step. `b` is the chain, `c` the fork, and the
reported ratio is `c/(b·r)` with r = 1 + h, h = 0.02. The target and drafter row
weights cancel at equal K, so they do not enter the ratio.

**Paired fresh anchors (primary).** Both arms are driven from the same seeded,
non-periodic single-token anchor stream, so they sample one context law and
c − b is attributable to the shape. 3000 steps per arm.

| regime | mode | K | b chain | c O2 | c/(b·r) | c O1 | c/(b·r) | forks | althit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| runner-up-heavy | onehot | 8 | 1.6197 | 1.9783 | 1.1975 | 1.9783 | 1.1975 | 3000 | 990 |
| runner-up-heavy | onehot | 4 | 1.6197 | 1.9497 | 1.1801 | 1.9497 | 1.1801 | 3000 | 1031 |
| moderate | onehot | 4 | 1.6110 | 1.8263 | 1.1114 | 1.8263 | 1.1114 | 3000 | 627 |
| moderate | greedy | 4 | 2.0350 | 2.2863 | 1.1015 | 2.0350 | 0.9804 | 3000 | 754 |
| runner-up-heavy | greedy | 2 | 1.9020 | 1.8680 | 0.9632 | 1.8697 | 0.9637 | 2942 | 682 |
| familiar-prose | onehot | 2 | 1.7827 | 1.7697 | 0.9904 | 1.7693 | 0.9849 | 356 | 81 |

Maximum over all 45 paired cells: **O2 1.1975, O1 1.1975**. The full table is in
`work/ma8/evidence.txt`.

**One long trajectory (secondary).** Same 45 cells, no anchor reset, 3000 steps.
Maximum **O2 1.2241, O1 1.2080**. This table is reported with a warning: once the
two arms commit a different number of tokens on any step, every later row seed and
every later context differs, so c − b stops being attributable to the shape. It
agrees with the law-based allocation verdicts in 32 of 45 cells, against 44 of 45
for the paired table.

**Against the strongest chain in each regime and mode.** The strongest chain is
the one with the largest b over K ∈ {1, 2, 4, 8}; the fork is then read at that
same K, because K is not re-planned here. Fresh anchors, commits only, c/b
without overhead:

| regime | mode | K | b chain | c fork | c/b |
|---|---|---:|---:|---:|---:|
| familiar-prose | greedy | 8 | 6.1017 | 6.1010 | 0.9999 |
| familiar-prose | onehot | 8 | 2.0523 | 2.2937 | 1.1176 |
| familiar-prose | lossless-q | 8 | 3.6137 | 3.5260 | 0.9757 |
| moderate | greedy | 4 | 2.0350 | 2.2863 | 1.1235 |
| moderate | onehot | 8 | 1.6583 | 1.8263 | 1.1013 |
| moderate | lossless-q | 8 | 3.3430 | 3.4290 | 1.0257 |
| unfamiliar | greedy | 1 | 1.1210 | 1.1210 | 1.0000 |
| unfamiliar | onehot | 4 | 1.3530 | 1.4377 | 1.0626 |
| unfamiliar | lossless-q | 8 | 3.9263 | 3.9263 | 1.0000 |
| adversarial-all-fail | greedy | 1 | 1.0000 | 1.0000 | 1.0000 |
| adversarial-all-fail | onehot | 4 | 1.2450 | 1.2907 | 1.0367 |
| adversarial-all-fail | lossless-q | 8 | 1.9357 | 1.9357 | 1.0000 |
| runner-up-heavy | greedy | 4 | 2.0350 | 2.2863 | 1.1235 |
| runner-up-heavy | onehot | 8 | 1.6197 | 1.9783 | 1.2214 |
| runner-up-heavy | lossless-q | 8 | 3.0817 | 3.1867 | 1.0341 |

Ranking K itself needs a measured per-row cost, so the joint view reports commits
and nothing else.

**Bursty repair.** Good and bad phases at K = 6, with a switching law that
alternates every 20 steps: greedy good 5.2000 vs 5.2000 (0.9998), bad 1.0400 vs
1.0500 (0.9940); onehot good 2.2750 vs 2.3450 (1.0106), bad 1.3050 vs 1.4350
(1.0781); lossless-q good 3.5150 vs 3.5350 (1.0053), bad 3.4700 vs 3.4700
(0.9993). Under the switching law the causal estimator makes **0 fork decisions
inside 300 bad steps** and the bad phase is exactly neutral (1.0633 vs 1.0633).
The estimator's lag costs nothing here because it errs toward the chain.

**Independent sessions.** A session's emitted stream is identical whether it runs
alone or inside a batch, and the per-session estimator is never shared.

## Lossless transitions, and the ideal law against the seeded law

Greedy: the fork arm's emitted stream equals plain target greedy token for token,
checked across the regime set. Sampled: the emitted **law** equals p exactly in
exact rational arithmetic, in all three sampled shapes.

The **seeded** stream is explicitly not claimed identical, and the counterexample
is printed rather than hidden. At seed 1 the three streams diverge at index 1:

    plain : 4 3 0 1 6 0 0 7 0 3 5 6 2 4 0 6 5 6 7 4 4 3 5 4
    chain : 4 3 0 1 6 0 0 7 0 2 6 3 5 0 7 5 0 5 7 3 0 3 0 5
    fork  : 4 0 2 0 0 1 3 6 0 3 6 0 3 4 6 3 2 5 1 7 2 2 5 1

while the first-token empirical law matches the ideal law to **0.00155** over
40 000 draws. `step_id` enters the row seed (forward.cpp:3139) and the arms
consume different draws, so the streams must differ; the laws must not.

**Causal freeze.** The chosen shape is a pure function of (frozen proposal,
completed-step history): replaying the recorded history reproduces every decision,
and swapping the target model for a different one after the freeze does not move
a decision that was already made.

## Negative results

1. **3× is unreachable at equal target shape.** Proven from the ±1 coupling, not
   merely unobserved: `(b+1)/(b·r) < 2` for every b ≥ 1 and r ≥ 1, and the swept
   grid supremum is 1.2254 (1.9608 unrestricted).
2. **The fork loses in 25 of 45 cells**, including every lossless-q cell at K = 2,
   every adversarial lossless-q cell, and all three unfamiliar-greedy cells.
3. **The adversarial every-guess-fails regime never forks usefully.** The chain
   commits exactly 1.0000 per step and the fork arm commits 1.0000; the only
   movement is onehot at K = 4 and K = 8 (1.2450 vs 1.2907, c/b = 1.0367).
4. **runner-up-heavy greedy at K = 2 is exactly break-even**: `P_K` = 0.250000 and
   `P_1·D_1` = 0.250000, net 0.000000, and the paired walk measures 1.9020 vs
   1.8680 (0.9632) — the fork loses the overhead it cannot recover.
5. **A periodic context makes the causal policy anti-correlate with its own
   opportunity.** With a deterministic anchor cycle the policy chose j = 1 on
   exactly the steps where the target accepts the draft, where the runner-up
   event is impossible by construction: 0 alt hits in 3000 forks where the law
   promised 25%. Randomising the anchor (identical for both arms) removed it.
   This is a warning for any causal policy on periodic input, not only for forks.
6. **The allocation table is not deployable as it stands.** It is computed from a
   fresh-anchor law; a long trajectory disagrees with it in 13 of 45 cells, and
   even the paired walk disagrees in one.

## Overhead

The fork is charged an explicit multiplicative overhead h on the whole step
(r = 1 + h, h = 0.02 in the reported tables, swept in the 3× section). It uses no
extra target row (V is identical) and no extra drafter row (the runner-up is
already materialised in the Pass-1 candidate list, dspine2.cpp:323-357). Branch B
carries no drafted continuation, so its row is an undrafted bonus row; a longer
branch B would need a second drafter round and is not claimed. Rollback stays a
contiguous suffix from `valid_rows` as in V. **h is not measured** — this study
sweeps it, and nothing here is a speed.

## Evidence level

**L1** for the law: exact rational enumeration over 126 leaves and 27 paths, plus
a closed form checked against the enumeration. **L2** for the regime, joint,
bursty and session tables: host simulation on a synthetic law that mirrors V's
row layout, seeds, tie rule and residual-draw shape. Not L3: nothing here runs
against V's code path. Not L4 or above: no hardware, no weights, no model. No
simulated count in this report is a hardware speed.

## Next named consumer

**X08**, through the coordinator. `work/ma8/ALLOCATION-X08.md` carries the rule,
the 45-cell table, the measurement contract X08 must satisfy, and the four hard
limits that do not depend on measurement (3× unreachable, the S ≤ 4 room bound,
no per-child q acceptance, no drafted continuation on branch B). X08 must re-measure
`A_d`, `D_d` and h on the real context distribution before any use; the table is
an illustration, the rule is the deliverable.

## Reproduce

Development CPU only, one job, one core, no network, no services. From
`work/ma8`:

```sh
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/6 taskset -c 6 \
  g++ -O2 -std=c++20 -Wall -Wextra -o ma8 ma8_main.cpp
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/6 taskset -c 6 \
  ./ma8 > evidence.txt 2>&1
sha256sum -c manifest.sha256
```

Builds clean with no warnings under `-Wall -Wextra`; the run exits 0 with
**checks 71, failures 0, RESULT: PASS** in about 60 s; two consecutive runs
produced byte-identical output. `manifest.sha256` hashes every artifact in
this directory and verifies with `sha256sum -c` from here. `inputs.sha256`
records the read-only inputs actually read, with paths relative to the review
root that holds `reference-v8/` and `cycle/`.

## Limitations

* The synthetic target and drafter laws are not a model. They are built to make
  `A` and `D` controllable, not to match any real acceptance rate.
* `h` is swept, never measured. Every ratio in this report is conditional on it.
* The long-trajectory table mixes the shape effect with context drift; only the
  paired table and the closed-form check are attributable.
* In the sampled modes the two arms' RNG streams diverge permanently at the first
  differing commit, so those rows are two trajectories, not a paired experiment.
  The paired fresh-anchor table fixes the context law but not the seeds.
* No claim is made about K selection, TTFT, prefill, ITL p99, concurrency
  fairness, tool completion, or anything on hardware.
* Mandatory independent paired review has not happened. Two fresh independent
  reviewers, blind to one another, are still required before any of this is
  treated as more than preliminary work.
