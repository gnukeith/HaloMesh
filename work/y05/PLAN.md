# Y05 plan — one pre-frozen extra leaf reused as a target bonus for general sampled q

Scope: unite the D92 single-fork state plan (`d92/single_fork_plan.hpp`) with the Y02
pre-frozen one-extra-candidate leaf (`y02/y02_second_leaf.hpp`), for **general sampled q**,
where D92 is fail-closed. Read-only inputs used: `../reference-v8/kernels` and
[Local workflow details omitted.]
All artifacts live in `work/y05`.

## 1. Current full path and cost (as read, not measured)

Production sampled verify, `forward.cpp:3118-3200` (`verify_one_row`) plus the emitted
assembly in `runtime_internal.hpp:2599-2650` (`cyclic_verify_exchange`) and
`forward.cpp:3217-3240` (non-cyclic twin). Per plan row `r` of `count` rows:

1. `build_distribution(p_raw, kVocab, sp.temperature, sp.top_k, sp.top_p, p_probs)`.
2. A **fresh** `Rng vrng(mix64(sp.seed ^ (plan.step_id*C1) ^ (seq_id<<32) ^ (emitted+r) ^ K))`.
   The seed depends on the absolute row index `r`, never on the gather chunk.
3. If `r+1 < count`: one draft test, `u = vrng.uniform01(); accept iff u*qd < p_probs[d]`,
   with `qd = q[d]` required in `(0,1]`. On reject: `residual = max(p-q,0)`, `z = sum`,
   `z>0` required, then `sample_distribution(residual, vrng)` — a **second** uniform from
   the same stream.
4. Else (row `count-1`): pure target bonus, `sample_distribution(p_probs, vrng)`.
5. Emitted assembly walks `r = 0..`: stop at `remaining`; push token; if `r+1 < count` then
   accepted -> EOS check -> continue, rejected -> stop. **The last row gets no in-loop EOS
   check**; `sink.emit` handles it.

Cost of the mechanism: one extra **target** row (all `kLayers=40`, MoE `kTopK=6` of
`kExperts=384` plus shared expert, attention over the row's ancestor ranges, 5 row-scaled
`rows*kHidden` reductions at `forward.cpp:1486,1524,1939,1949,2070`, `7+1` plan words).
One extra full-vocab gather if the leaf row's logits are gathered eagerly. Zero extra
drafter rows and zero extra drafter messages (Y02 `CostDelta`).

## 2. Work to remove

D92 refuses general sampled q at a fork (its gate is token-match, exact only for greedy and
one-hot). Y02 freezes a leaf but never states a sampled-q use. The union: **the leaf is
branch B of a D92 fork, used only as a bonus row** — never as a second proposal.

Row ownership is a pure function of `(p0, K, leaf.depth)`, decided before any target output
exists:

```
row 0                      anchor                       depth 0
rows 1..j                  trunk  (j = leaf.depth-1)     depth 1..j
row  j                     FORK ROW, logits -> p_j      predicts position j
rows j+1..K                branch A = drafts[j..K-1]     lenA = K-j   (row K = bonus row)
row  K+1                   branch B = { x2 }             lenB = 1     (the leaf row)
rows = 1 + j + (K-j) + 1 = K + 2
```

`lenA = K-j >= 1` holds because Y02 caps `leaf.depth <= K`. Branch B's ancestor ranges are
trunk `[0, j]` only; branch A rows are excluded, so the leaf row's logits are exactly
`p(. | prefix, x2)` — the target conditional for the position after `x2`.

## 3. The deliberately limited leaf

At the fork row `j`, run the **original** accept/reject/residual draw exactly once. If the
corrected token equals the pre-frozen `x2`, reuse row `K+1` for one **fresh target bonus**:
`sample_distribution(p_leaf, vrng_leaf)` with `vrng_leaf` seeded independently of the
accept/reject stream. No second `q` test is ever performed, because the speculative
correction is exact only for one proposal per position; treating `x2` as a second proposal
would break exactness.

## 4. Assumptions

A1. The leaf's parent row is the row whose logits produced `p` for the leaf position, and
    the leaf row attends trunk-only. Both are checked, not assumed (tests 2 and 4).
A2. `step_id` semantics: the leaf bonus seed is plan-local (`emitted + leaf_row`). It is
    **not** bit-equal to the native next-step seed. Stated, tested, not papered over.
A3. Sparse `q` (`pending_q_sparse`) and sharded `q` both supply `qd` and `q` rows; the union
    consumes them read-only and never writes `pending_q_*`.

## 5. Conditional end-to-end opportunity and counterargument

Per round the leaf adds `+1` emitted token with probability
`reach(j) * (1 - a_j) * rho_j`, `a_j = min(1, p_j[x1]/q_j[x1])`,
`rho_j = max(p_j[x2]-q_j[x2],0) / Z_j`, `Z_j = sum_t max(p_j[t]-q_j[t],0) = 1 - sum_t min(p_j,q_j)`.

**Counterargument, and it is the main result:** `x2` is the drafter's *runner-up*, so
`q[x2]` is large, and the residual law subtracts exactly that mass. A good drafter drives
`p[x2]-q[x2] -> 0` and the hit rate to zero precisely when drafting pays. The leaf therefore
competes with one more draft depth (`reach(K+1)*a_{K+1}`), and loses under every synthetic
law tried here. Section 8 of the check prints the crossover inequality and the exact
break-even.

## 6. Minimal disproof

A single counterexample where the leaf's emitted-prefix law differs from native's, or where
the bonus token's conditional law differs from `p(. | prefix, x2)`, or where a mutated law,
journal, prefix, seed or 16/17 dispatch produces a different decision or state.

## 7. Exactness claim to be tested

E1. The leaf never perturbs the law of the tokens it does emit: the first `L` emitted tokens
    are **bit-identical** to native, because row-indexed seeds and marks are unchanged.
E2. On the hit event the appended token's law is exactly `p(. | prefix, x2)` (exact rational
    enumeration over a finite support).
E3. The bonus draw is conditionally independent of the accept/reject uniform (distinct seed).
E4. Greedy stays exact (no RNG at all).
E5. Sampled **bit-parity with native is not claimed** and is structurally unavailable except
    in a stated degenerate case; only distributional exactness is claimed.

## 8. Independent validation

Differential against an independent re-implementation of the production linear verify inside
the same harness, plus mutation counterexamples that must fail. Independent independent reviewer review
remains mandatory and is not performed here.

## 9. Future isolated hardware protocol

Not authorized here. Would need: leaf row inside the same verify batch, deferred full-vocab
gather for the leaf row only, and a measured accept/hit trace. None is available.

## 10. Retention and fallback experiment

Gate off (`leaf off`) must reproduce the native round **bit for bit** — tested. The union is
a strict superset: with no leaf frozen, the plan is exactly the production chain.

## 11. Unresolved device barriers (to be listed in REPORT.md)

B1. The leaf row must be excluded from the eager per-chunk full-vocab gather to keep Y02's
    `deferred_logit_elems = kVocab` saving; that needs a plan-level row flag the current
    `RowPlan::flags` (bit0 engram, bit1 emit logits, bit2 spec verify) has no spare bit for
    in the bits read.
B2. `count` is used by production as the draft/bonus discriminator; appending a row changes
    the meaning of row `K`. The union marks rows explicitly, but the real engine must be
    changed to honour the marks — that is an engine edit, out of scope here.
B3. `use_cyclic_spec_verify` caps `g <= 18` and `local_dec[6]` caps 6 rows per rank;
    16 -> 17 rows fits, 19 rows does not take the cyclic path.
