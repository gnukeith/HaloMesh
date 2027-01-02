# A10 PLAN — causal proposal race on held-out human code fixtures

Lane: Department A (decode), frontier role. Worktree `experiment/causal-proposal-race-study`,
all writes under `work/a10/`. No commits, no network, no children, one job on `taskset -c 8`.

## 0. What the prior study got wrong, and what this lane must not repeat

The prior A10 proposal-speed claim was invalid because its toy drafter called
`target.dist(ctx)` — it read the target's own next-token distribution, i.e. the
unseen continuation. Any speed claim from that harness measured the leak, not the
mechanism. `a04/ccp.py:384 DraftSource.q()` is the same shape and is therefore
read-only context here, never a source in this lane.

Hard rule for this lane: **at proposal time a source may read only the committed
prefix `t[0:p]`.** Not `t[p:]`, not any target parameter, not any future q or p.
This is enforced structurally (a `Prefix` view that raises `IndexError` past `p`)
*and* tested behaviourally (two different continuations after `p` must produce
byte-identical proposals and byte-identical policy decisions).

## 1. Current full path and cost (what is actually being removed)

Full path of one speculative engine step, as costed in `a01/hm_continue.hpp`
(dimensionless, one unit = one engine step's fixed target-forward floor):

    draft trunk  c_tr0 + c_tr*K          paid for every offered row, sunk
    draft tail   c_tail*(K-1)            shared step, paid before any stop
    verify       c_step + c_v*(rows)     rows computed in one batch
    rollback     c_rb*(rows discarded)

The waste this lane attacks is **not** the target forward (that is fixed). It is
the *offered* work: with a fixed K, every step pays `c_tr*K + c_tail*(K-1) +
c_v*(K+1)` whether or not the context supports a long match. In real code the
supporting evidence varies by orders of magnitude inside one file (a repeated
struct literal vs. a novel expression). A fixed K is forced to be wrong almost
everywhere. The removable work is the offered-row surplus on steps where the
evidence is weak, and the forgone tokens on steps where it is strong.

## 2. Work to remove

1. Offered draft+verify rows on low-evidence steps (stop the block early).
2. Foregone accepted tokens on high-evidence steps (extend the block).
3. Source mismatch: propose from a source whose evidence is weak when another
   cheap source has strong evidence at the same position.

## 3. Assumptions

A1. The cost *structure* of `a01` applies (fixed step floor, cheap marginal
    verify row, sunk draft trunk, shared tail, rollback on discarded rows).
    The *numbers* are a chosen operating point; every conclusion is reported as a
    sweep over them, never as a point estimate.
A2. `c_v << c_step`. If a verify row cost a full forward, drafting never pays;
    the sweep covers the region where it does.
A3. A model-free source (suffix copy / in-request n-gram / frozen cross-request
    n-gram) is cheap relative to `c_v`. This is *not* claimed; it is a swept
    parameter `delta = c_draft_per_token / c_v`.
A4. **The fixtures are human-written source files, not model draws.** A match
    here means "a cheap causal source reproduced the human's next token". It is
    not an LLM acceptance rate and no number here transfers to one.

## 4. Conditional end-to-end opportunity

If, on held-out decontaminated fixtures, the race raises emitted-tokens-per-unit-
cost above the best fixed alternative *and* above no-draft, across a non-empty
region of `(c_v/c_step, delta)`, then the mechanism is worth a hardware
prototype. The opportunity is conditional on (A1)-(A3) and on the evidence signal
actually predicting survival — which is measured, not assumed (shuffle control).

## 5. Counterargument (the strongest one)

The race only helps if the evidence signal is *predictive* of survival beyond what
a fixed K already captures, and if stopping early actually saves work. Both can
fail: (a) if evidence is uninformative, the race degenerates to a fixed K plus
estimation noise, and loses; (b) with a batched verify you pay for all rows you
offer, so a wrong K is expensive in both directions; (c) a race only labels the
source it verifies, so a losing source is never learned about and the policy can
lock in. The shuffle control and the ablation ladder are built to expose (a)-(c).

## 6. Minimal disproof

Run the race and the best fixed alternative on held-out fixtures over a grid of
`c_v/c_step` and `delta`. If the race's rate never exceeds the best fixed rate
by more than the bootstrap interval on any grid cell, the mechanism is dead and
the negative result is the deliverable.

## 7. Exactness

Nothing here changes any output: the target is the fixture itself, every emitted
token is a target token at the emitted prefix, and a draft token is either the
target token (accepted) or discarded. The engine is exact by construction; the
tests assert emitted-token-sequence equality between every arm and a plain serial
read of the same fixture, token for token, over every request.

## 8. Independent validation

Read-only reviewers reproduce `run.sh` from a clean checkout of `work/a10` and
compare the checksums. The falsification suite includes a deliberately leaky
source that must make the causality test fail — a test that cannot fail is not a
test.

## 9. Future isolated hardware protocol (not executed here)

On a cluster node, with owner approval, measure `c_v/c_step` and `delta` for a
real model-free proposer by timing one target forward at batch 1 vs batch 9, and
one proposer pass at K=1 vs K=8. Those two ratios place the hardware on the
swept grid and decide whether the mechanism pays. No such measurement exists
today; nothing in this lane substitutes for it.

## 10. Retention and fallback experiment

Retain: `fixture.py` (decontamination protocol), `race.py` (sources, censored
calibrator, rate-maximising policy), `study.py` (arms + sweep), `tests.py`
(falsification), `run.sh`. Fallback if the race loses: the fixed-K arm and the
no-draft arm remain valid, and the sweep still yields the break-even surface for
a fixed K, which is independently useful. Negative results are kept.

## 11. Decontamination protocol (fixed before any number is looked at)

D1 path/size/extension/generated-marker exclusion (vendored and third-party
   subtrees, `archive/`, `ref/`, `test_data/`, `baselines/`, `docs/`, ...).
D2 exact content dedup corpus-wide by sha256 (422 duplicate groups exist, 211 of
   them spanning two repos; `kyojin` is a fork of `exllamav3`).
D3 leading licence/copyright comment block stripped.
D4 any normalised line appearing in >= 2 distinct repos is dropped from every file
   (removes cross-repo boilerplate *and* fork-shared code in one rule).
D5 disjoint repo split: TRAIN repos build the frozen survival prior; DEV and TEST
   files come from other repos only.
D6 verification: no kept test file may share a content hash with a kept train
   file; per-file train-line coverage is reported and bounded.
Persisted artefacts contain file identity, counts and hashes only — no source text.
