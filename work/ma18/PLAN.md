# MA18 PLAN — decoder challenged at equal completed workload, fixed history, priced proposal

Assignment: `dispatch/ma18.md`. Inputs verified accessible at outset: Q/d270, Q/d260, Q/d225,
Q/d247, Q/d231, Q/p8, Q/a154, Q/ma17, V=reference-v8/kernels/runtime/src. Work dir
[Local workflow details omitted.]

## Decision
At **equal completed generated workload** (not D270's equal scheduled rows), does any proposal
arm or an outcome-only decision policy finish the same completed tokens for fewer charged
rows/steps, without losing completion, missing a per-position draw or hiding a denial?

## What D270 left open (the thing this study challenges)
D270 stopped every arm at **W=1024 scheduled rows**, so arms finished different numbers of
complete tasks (edit 7, code 8, reason 6). Row-equal is not work-equal: an arm that needs more
rows per token also gets fewer finished tasks, and per-commit cost hides the unfinished tail.
MA18 re-runs the same real adapter and V slices with the workload fixed on **completed**
tokens.

## Predeclared workload (frozen before evaluation, `frozen.txt`)
* Fresh held-out seeds, disjoint from D270 calib (1000+f*100+i) and D270 eval
  (500000+f*10000+37i): edit 600000+37i, code 610000+37i, reason 620000+37i,
  prose 630000+37i, i=0..11.
* Equal completed workload per family: **8 complete tasks x L=128 tokens = 1024 completed
  generated tokens**, for every arm and both user counts.
* Users: S=1 (8 tasks on one stream) and S=8 (8 users x 1 task, lockstep batch step).
* Exact length stop: row_cap <= L-emitted on every step, so no step overshoots EOS-by-length.
* Arms: ordinary, suffix (V ngram_draft + verify_one_hot), K2, K3, two-choice TC2 and TC3
  (strongest compatible two-choice chosen per family **on D270 calibration seeds only**,
  never on MA18 eval seeds), the outcome-only policy, and the no-peek control.
* Tree arms are **unavailable** (V chain-only plan + attention m<=16) and are counted as
  denials, never silently substituted.

## Policy (callable, causal, valid caller path)
Per stream, per step: arm = argmax over {ord,suffix,k2,k3,tc2,tc3} of an EMA of realised
commits/charged-cost from **previous steps only**; first 6 decisions are a deterministic
round-robin exploration; remaining==1 forces ordinary (no proposal can be valid). The choice
is routed through `d270::StepInput{arm,row_cap}` + `d270::propose()`, i.e. the D268 caller
path, and the proposal digest is frozen before any target row is scored. No second D268
caller rewrite: D270's driver is compiled into this TU and its `run_chain_step` is used as
the control implementation.

## Falsifier (all four must hold, else the claim fails)
1. **Cross-check**: my step must reproduce D270's `run_chain_step` token-for-token and
   counter-for-counter on identical fresh states; any divergence falsifies the harness.
2. **No-peek**: mutating the draw key of every position >= a cut must not change one policy
   decision, proposal digest or committed token before the cut. A deliberately peeking
   counterfactual must change decisions, otherwise the test has no power.
3. **Post-miss mutation**: mutating predicted tokens after a miss must not change any
   committed token (D270 negative control, re-run on fresh seeds).
4. **Gate**: any arm that does not complete exactly 8 tasks / 1024 tokens, leaks or
   duplicates a per-position target draw, or reports a denial it did not count, has its rate
   win rejected regardless of cost.

## Predeclared prediction (fully priced, before running)
Reference weights as D270 (row=1, step=8, prop_node=.25, prop_entry=.05, probe=.05,
draw=.15, byte=1/65536, round=2; publication counted as 12 B/token into bytes).
P1: at equal completed tokens the per-family winner is unchanged from D270's equal-row
winner: edit suffix, code ordinary, reason K3, prose K3.
P2: the outcome-only policy lands within 5% of the best fixed arm per family and never wins
by more than the exploration cost it pays.
P3: the equal-work crossover in w_step is strictly larger than D270's equal-row crossover
for every family, because completed-work normalisation removes the unfinished tail.
P4: 8 users reduce charged rounds/steps per completed token (batch amortisation) without
changing the winner.
P5: the cold-miss-just-before-EOS microcase costs one full extra step plus the unneeded
proposal rows for every proposing arm.

## Charges, timing and controls
All arithmetic counters are exact integers (rows, visited, unused, prop nodes/entries/probes,
target/accept/residual/bonus/proposal draws, journal, ring restore, comp snapshot, replay,
plan words, 3-rank gate, learned packet, sparse-q wire, publication events+bytes, rounds,
steps). Host wall time of the five slices (proposal, plan, verify, commit, publication) is
measured with steady_clock and reported **separately** from the arithmetic counts; no timing
is used in any crossover. Negative/edge controls: D270 equal-row reproduction, tape-exact
mismatch count, law parity on every q row, unavailable-tree denial census, one cold miss
just before EOS at fixed history.

## Evidence level
L1 math (exact crossovers) + L2 simulation + L3 host harness. No device, HIP, RDMA, model
weights or rate claim. No synthetic session is qualified.
