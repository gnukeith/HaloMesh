# PLAN d163 — competing target-only draw verifier for arbitrary deterministic proposal tries

## Decision under test

At a fixed target row budget `R = K+1` and one verification batch/sync, does a
**target-only draw** verifier over a multi-branch deterministic trie recover the
acceptance that exact lossless-q pays for with proposal probabilities, and where
does it lose? Output must be bit-identical to serial native sampling from the
saved `(step, emit)` state for every proposal order/shape.

## Current path (V source, all read-only)

* Row r in a spec step samples with a fresh keyed RNG: filtered
  `vrng = mix64(seed ^ step*K ^ seq<<32 ^ (emit+r) ^ D1B5...)` (forward.cpp:3139),
  unfiltered same key (forward.cpp:2493), one-hot walks native `projection.sample`
  per row (forward.cpp:3094, runtime_internal.hpp:1636). Exact q stores Q per
  draft row (N doubles filtered, or sharded stats/slab unfiltered), accept
  `u*q_d < p_d`, then residual draw (2nd RNG draw). Bonus is a P draw on row R-1.
* Native serial sampler: unfiltered 3-shard gumbel (`splitmix` hash per vocab
  token, float `gumbel_noise`, local/global tie lower token, runtime_ops.hip:1667,
  collectives.cpp:859), filtered `sample_logits` (`filtered_rng`, sorted
  key/id, double exp sum, forward.cpp:503, math.cpp:206), greedy argmax tie lower
  id. Exact unfiltered verification uses `block_sum` half-tree (hip:76) + 3-rank
  `combine_sharded_softmax_stats`/`select_sharded_owner` (collectives.cpp:928,956)
  + warp/tile `sample_shard` scan (hip:1800).
* Step RNG state: V's verifier reuse uses fixed `step` for all rows while `emit`
  advances; serial run advances both. Sequential-state authority here is
  `(step+r, emit+r)` for row r, and the next step's counter advances by commits.

## Work to remove / add

Verifier: compute R rows as today; for each node of the proposal trie take **one**
native target draw with the serial key for that depth (`step+d, emit+d`).
Walk root -> child iff draw token is in sorted child map; emit the draw either way.
Draw is P itself, so no Q accept ratio, no residual, no Q storage. Cost: trie
membership + path walk; no residual exchange; half-reduction order copied
exactly (block_sum 16/8/4/2/1, 8-warp tree, scan warp_sums k=0..7, tile sequential,
warp Hillis-Steele 1/2/4/8/16).

## Assumptions (falsified by tests)

A1 Candidate sets dedup/canonical sort => order invariant (test permutations).
A2 One draw per visited node; tape == serial native from same state (test all modes,
   full vocab, across steps, chains/trees/misses/EOS/budget).
A3 Row used = commits; canceled = R-commits; miss at internal node rejects its
   child set and discards its subtrees; leaf draw is bonus.
A4 Fixed rows R and 1 verification round; drafter produces <=R-1 tokens; exact
   chain Q filtered stores K*N doubles / unfiltered slab; tree stores token+edges.
A5 Q=P|S renorm gives q acceptance = coverage P(S); mismatched Q breaks equality.

## Hypothesis vs rival

Happy: tree with children covering top-w raises per-depth hit `a_w`; at equal R,
E_tree=1+sum_{d<=D}prod a; recovers deterministic single-chain and matches q chain
when Q=P|S; wins when Q is over/under-confident; fails flat full-vocab (needs R-1
branches).
Rival: exact q chain at equal R has same per-depth b with deeper K=R-1, so with
same Q=P|S it strictly wins commits/row; tree only wins if Q mismatch or q cost
(storage/gather/residual/sync/tape) is charged.

## Minimal disproof / gates

* One tape mismatch serial vs verifier, any mode/proposal perm.
* Reordered half reduction flips a flat/tail scan hit.
* A cell where tree commits < single chain or where formula != rational law.
* Runtime parity/latency: none measured here (L1+2+3 host only).

## Conditional total improvement

b = strongest exact chain commits/step, c = tree commits/step, r=1+h whole-step
ratio: rate = c/(b*r). 3x needs c>=3br. With R rows max c=R; tree shape skew
(top1 P=0.018, top2 coverage 0.92, binary depth 4) gives ~4.1 vs chain 1.02.
Phase form 1-f+f/s+h<=1/3 if only verifier phase changes. No additive overlap.

## Deliverables

`d163.cpp` single C++20 host prototype + `run.sh` (flock core2, taskset, ulimit,
TMPDIR) -> `results.txt`; `REPORT.md`; `manifest.sha256`; `inputs.sha256`.
Negative controls: reordered half-sum, order permutation trap, Q=P law, EOS/cancel,
budget, all-fail, bonus loss.
