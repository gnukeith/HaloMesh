# D270 PLAN — two-choice break-even in the three-rank caller

Assignment: `dispatch/d270.md`; inputs Q/d225, d247, d231, a154, d163, ma13, ma15, p8,
V=`reference-v8/kernels/runtime/src/{spec.cpp,forward.cpp}` (+ math.cpp, engine.cpp,
runtime_internal.hpp, hip/attention.hip for the cited gates), all hash-pinned.

## Decision / falsifier
Expose the exact per-commit cost crossover for five V-compatible proposal arms —
ordinary (1 row), suffix (V `ngram_draft` chain), K2 (2-draft lossless chain), K3
(3-draft lossless chain), two-choice (U2 sparse-q chain, q=(1/2,1/2) on drafter top2,
d231/d163 law) — at equal target rows, plus refused branch structures (d163 best2
binary tree, V single-slot chain-plan refusal, m>16 gate).

Falsifier: if after charging proposal construction, unused rows, per-depth rejects
(early/late), bonus, correction/residual draw, journal+comp+page replay, 3-rank wire
(bytes/rounds), and per-step scheduling, no workload/cost-weight cell has a strict
per-commit crossover between arms (all winners invariant), the break-even hypothesis
is false. Secondary falsifier: if a frozen-acceptance prediction misses observed
held-out depth acceptance by >3 SE, the generator/Q mismatch is not stationary as
claimed; if the post-miss prediction mutation changes a single committed token, the
causal verifier contract is false.

## Arms (all call the same serial target law keyed (S+d,e+d))
* ordinary: 1 row, plain decode, 1 draw, no replay/q.
* suffix: V TokenHistory+ngram_draft on committed tokens; hit -> one-hot chain
  (k=min(n,limit), rows=k+1); miss -> ordinary row; probes charged every step.
* K2/K3: drafter Q over support-8, top-1/2/3 chain; sparse q (8 entries), draft
  sampled from Q with frozen proposal stream; V lossless-q accept/residual/bonus.
* two-choice (U2): same chain, q sparse top2 with probs (1/2,1/2), draft uniform on
  top2; acceptance a=min(p0,.5)+min(p1,.5) (strongest compatible two-choice).
* refused tree best2: d163/d231 best-first 2-ary tree, R rows, target-only draws,
  shared ancestor rows; checked against V single-slot chain plan (`row.token_id ==
  spec_drafts[i-1]`) -> REFUSE; R>16 also fails attention tree gate.

## Workloads (held-out; no real text/traces, bounded explicit ranges)
4 families x 12 held-out tasks x L=128 tokens, equal total scheduled rows W=1024/task
stream (paired seeds; serial target identical across arms). Generator = 8-support
logit law over motif/palette tokens; params per task drawn from explicit ranges:
* repetitive editing: motif 6..24, top-gap 2.6..4.5, tail gaps 0.5..1.8/1.2..4.0,
  q_temp .85..1.15, q_noise .1...5; suffix hits long; Q~P.
* unfamiliar code: motif 200..256 (no short cycle), top-gap .25..1.0, tail gaps
  .02...35/.15...9, q_temp .25...65 (overconfident), q_noise 0...4; suffix rare;
  top2 mass spread -> two-choice favorable.
* reasoning: motif 6..16, top-gap 1.2..2.2, tail .4..1.0/1.0..2.5, q_temp .8..1.15.
* prose: motif 5..12, top-gap .8..1.6, tail .25...8/.6..2.0, q_temp .7..1.15.

Freeze before eval: `--freeze` writes `frozen.txt` = calib seeds, eval seeds, per-family
params, depth-0..3 predicted acceptance for K/U2/suffix/top1/top2; sha pinned in
adapter.hpp/run.sh; eval asserts hash and uses only held-out seeds.

## Charges (all linear counts, exact)
rows, visited, unused, prop_nodes/entries/suffix_probes, accept/bonus/correction,
rej_early(d0)/rej_late(deepest draft), rng draws (accept/residual/target/proposal),
journal 40*528/row, restore min(rej,128)*40*528, comp 24576+replay, tree mask/positions,
3-rank gate 4W+8+plan words*4*2 + dspine2 packet 8*1024*8 (learned only) + sparse-q wire,
rounds gate/plan/prop/verify, steps. Reference weights row=1, prop_node=.25,
prop_entry=.05, byte=1/65536, draw=.15, round=2, step=8 (arbitrary row-units, no time
claim); crossovers solved exactly in step/prop/row weights vs strongest equal-work arm.
Reject microcases: one forced early and one forced late reject per family/arm.

## Artifacts
PM: `adapter.hpp` (portable Workload/Proposal/StepInput-d225 binding),
`extract.py` (V slices + hash/line assertions), `d270.cpp` (matrix+controls),
`analyze.py` (exact crossovers/tables), `run.sh`, `results.txt`, `REPORT.md`,
`manifest.sha256`. Core lock 2, g+++clang++ release, normalized diff, no edits outside
work/d270, no commits.
