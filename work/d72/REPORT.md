# D72 — Adaptive speculative proposals under censored observations (L1 math + exact L2 tests)

## Verdict
Checked Lean 4/Mathlib theorem: **any predictable adaptive proposal/budget/backoff policy whose
per-row (p,q) verification uses accepted mass `min(p,q)` and rejection correction `(p−q)^+ / Z`
preserves the exact target autoregressive token law**, even when state advances only through
many-to-one censored observations `(rows, emitted)`.  Counterexamples show exact conditions:
lookahead at current `u` → all token 0; naive rejection sample `p` → 3/4 bias; retry-until-accept
→ `min(p,q)/Σmin`; accepted-only conditioning is biased.

## Sufficient condition (exact statement)
At each emitted row `r`, with already-emitted token prefix `pre` and policy state `s`:

1. **Target law is a probability vector** `p_r = P(pre)` on finite vocab: `p_r ≥ 0`, `Σ p_r = 1`;
   `p_r` is the distribution of the target row for `pre` (independent of which draft/u was drawn).
2. **Predictable proposal selection.** Proposal distribution `q_s` (and draft `D ~ q_s`, draft
   count `k`, whether to draft/probe/backoff, and the stop/round-boundary decision before the next
   row) is a function of `s`, where `s` is generated from the past emitted tokens + raw/censored
   accept observations (+ independent policy randomness). It does not read the current row fresh
   verifier uniform `u_r` or future target rows. `q_s` may be dense, one-hot suffix, MTP, sharded,
   selected by EMA/censor, etc.
3. **Exact matching kernel.** One row draws fresh `u_r`, accepts draft `d` iff `u_r < p_r(d)/q_s(d)`
   (code: `u*qd < p[d]`), emits `d`; otherwise emits residual `(p_r−q_s)^+ / Z` with
   `Z = Σ (p_r−q_s)^+ = 1 − Σ min(p_r,q_s)`. Bonus row samples `p_r`. `q_s` is the *same* law that
   generated `d`, and residual uses the *same* `p_r, q_s` (no stale/recomputed q, no old row p).
4. **Stopping is adapted, not anticipatory.** Stopping at first reject/cap/EOS, or a round boundary
   after any censored transcript, is a function of transcript-so-far; a rejected row must emit its
   residual correction (or retry with the exact residual transition), not discard and condition on
   later acceptance. Greedy/one-hot is the `q = δ_d` slice; censoring only merges states in `s`.

Under 1–4, for every history state `s` and prefix `pre`, next emitted token law is `p(pre)`:
`Σ_{a∈{acc,rej}} K(p,q_s)(t,a) = p(t)`, and for any emitted list `w`
`traceMass P policy advance s pre w = targetMass P pre w` (target autoregressive product).
Conditioning on `s`/past transcript including accept flags/censored obs preserves this; conditioning
only on an internal event *of the new row* (e.g. "accepted") is deliberately biased
`min(p,q)/Σmin` and is not `p`.

## Lean theorem map (`work/d72/AdaptiveSpec.lean`, 600 lines)
- `IsProb`, `Proposal`, `acceptJoint=min(p,q)`, `rejectJoint=(p-q)^+`, `K` 2-column table.
- `step_marginal`, `step_total`, `min_add_pos_sub`: pointwise lossless identity.
- `threshold_iff`, `q_mul_acceptProb`: code `u*qd<p` ↔ `u<p/q`, draft-level accept joint.
- `residualMass_eq_sub_acceptMass`, `residualLaw_total`, `residualLaw_eq`: residual `Z`.
- `oneHot_accept`, `oneHot_reject`, `oneHot_acceptMass`, `oneHot_residual`: fixed/one-hot
  `verify_one_hot` slice (`p(t)/(1-p(d))` on reject, `t≠d`).
- `traceMass`, `targetMass`, `adaptive_prefix_law` (**main induction**, arbitrary `policy:S→Proposal`
  and `advance:S→α→Bool→S`), `adaptive_prefix_law_censored` (`censoredAdvance` through any censor
  map), `conditional_next_token`, `adaptive_prefix_len_one`, `obsMass_marginal`,
  `obsMass_conditional_law`.
- `CState`, `backedOffC`, `observeC`, `draftCapC`: exact ℚ mirror of runtime censored state
  (`ema`, `suffix_hit`, `reject_streak`, `backoff_steps`, perfect 1-draft guard, backoff probe);
  tests `observe_init_accept_censored`, `observe_init_reject`, `draftcap_init_two`,
  `reject_then_draftcap_two`, `observe_censored_guard`, `backoff_then_probe` (3 rejects → 0 drafts,
  3 zero-draft steps → probe 1).

## Exact rational tests / outputs
`python3 work/d72/fraction_check.py` (stdlib `Fraction`, one thread, CPU 10):
```
PASS kernel p3/q3 accepted= [1/3, 1/3, 1/6] reject= [1/6, 0, 0]
PASS grid18 ['1/2', '1/3', '1/6'] accepted_cells= 15 /18
PASS retry_accept_law ['2/5', '2/5', '1/5'] != p ['1/2', '1/3', '1/6']
PASS adaptive2 all 9 pairs = p3 x p3 (spot 0,2= 1/12 )
PASS counterexamples naive= ['3/4', '1/4'] peek= ['1', '0'] fixed_control= ['1/2', '1/2']
PASS fp-separation softmax_sum-1=-1.110e-16 u=0.42857142857142855 div_lt=True mul_lt=False
```
Lean tests covering same: `p3=(1/2,1/3,1/6)`, `q3=(1/3,1/3,1/3)`, exhaustive 18-grid
`grid_law_{0,1,2}`, 2-step adaptive q switch `adaptive_two_step_exact=1/12`,
`adaptive_two_step_law_00=1/4`, censored `adaptive_two_step_censored=1/12`, one-hot `Fin 2`
tests, conditional accepted bias `accepted_p3_q3_{0,1,2}=2/5,2/5,1/5`.

## Violation counterexamples (all Lean-checked + Python-checked)
1. **Lookahead at current `u`**: p=(1/2,1/2), u∈{0,1,2,3}/4, accept iff `u<1/2`; draft d=0 if
   `u<1/2` else d=1. Every branch emits 0 → law (1,0) ≠ p. Fixed d=0 control over same grid → (1/2,1/2).
2. **Wrong/stale residual**: one-hot d=0, accept min(1/2,1)=1/2, reject mass 1/2 sampled from
   plain p instead of p minus d → token0 `1/2 + 1/2·1/2 = 3/4`, token1 1/4.
3. **Retry-until-accept / discard rejects**: accepted conditional law
   `(1/3,1/3,1/6)/(5/6) = (2/5,2/5,1/5) ≠ (1/2,1/3,1/6)`; stopping must emit residual.
4. **Accepted-only conditioning**: same (2/5,2/5,1/5); next fresh row after accept state still
   target `p` because policy `q` changes but `u` is fresh. Censoring `(2,2)` perfect guard not a
   correctness bug; exact EMA stays 5/2 instead of lowering to 19/8.

## Commands / checksums / artifacts
Run from worktree root (CPU 10, single thread, cached Mathlib only; note default `lean-mathlib`
picked global Lean 4.37.1 while cached Mathlib oleans are 4.36.0, so set `ELAN_TOOLCHAIN`):
```
ELAN_TOOLCHAIN=leanprover/lean4:v4.36.0 taskset -c 10 lean-mathlib work/d72/AdaptiveSpec.lean
taskset -c 10 python3 work/d72/fraction_check.py
```
Lean exit 0, no warnings; `grep -nE "sorry|native_decide|^axiom |admit"` → no matches.
Printed axioms for every theorem/test (`lean-check.txt`): only
`[propext, Classical.choice, Quot.sound]`; no `sorryAx`, no `Lean.ofReduceBool`, no custom axiom.

| artifact | sha256 |
|---|---|
| `work/d72/AdaptiveSpec.lean` | `8db8f31e90424af3083ad18153466abb92ba9ebb9bffa4f4aacbb9cb005547a7` |
| `work/d72/fraction_check.py` | `6b897c83f2c9c6d22968b2712b3f00422f0a9f9c0a255be97e5f1cf968637c83` |
| `work/d72/lean-check.txt` | `d7e2a91af75bacd1a15f2e46421d180a473fa63e655f5ecdec784bca31ca5de2` |
| `work/d72/fraction-check.txt` | `3c932c02f0cf74ad3876316de927b6fa66000d2b876a86d809e86821b5dbab6e` |

Other artifacts: `work/d72/PLAN.md`, `work/d72/lean-warnings.txt` (empty), this report.

## Source applicability (read local, no network)
- `reference-wave8/kernels/runtime/src/forward.cpp:3068-3205` (lossless `verify_one_row`):
  sparse q `u*qd<p` + clamp `p-q` / `z` (3080-3095), dense q same (3100-3198), bonus pure
  `sample_distribution(p_probs,vrng)` (3199); `valid_rows` `spec_valid_rows(count, emitted.size())`
  (3175); `s->observe(count,valid_rows)` (3228) feeds `(rows, emitted)` only.
- `reference-wave8/kernels/runtime/src/runtime_internal.hpp:626-680`: `backed_off`, `observe`,
  `draft_cap` censored EMA/streak/probe; `:1654-1665` greedy/spec_valid_rows; `:1626-1650`
  one-hot template (accept `p(d)`, reject p without d) is `oneHot_*` corollary.
- `reference-wave8/kernels/runtime/src/spec.cpp:188-205` mode selection (`rows-1` draft q's, bonus
  row none), `:900-942` dense draft sampled from `probs` and same `probs` appended to
  `pending_q_probs` (q law matches draft), `:1120-1215` `plan_drafts` chooses suffix/one-hot cap vs
  learned `k` from `draft_cap`/quotas. Thus `policy s` = EMA/streak/suffix/active/quota state,
  `draft_cap`/suffix choice = predictable `k`/q; `allocate_drafts` only updates quotas from state.
- `reference-v8/kernels/runtime/src/forward.cpp:3133-3200,3240,3293` same structure (lines
  3154/3180 `u*qd<p`, 3189 residual clamp, 3198 bonus); `runtime_internal.hpp:636,657`
  `observe/draft_cap`. Line numbers differ; mechanism identical.
- Worktree `control-plane/src/speculation.rs:237-281,407-467`: `SuffixSpeculator`/`EcoSpec` choose
  draft plan/k_star/subtree; any predictable selection is covered once row q/draft match; self
  `math.cpp` `sample_distribution` normalizes by `total` (`reference-wave8/.../math.cpp:674-687`).

## FP vs ideal separation (important)
Lean is exact ℚ. Runtime uses float32 logits → double `p_probs`/`q_probs`/`residual`/`z`
(`build_distribution` + `sample_distribution` normalizes by `sum`). Conditions apply to the
*realized* double `p',q'`; but:
- q stored in `pending_q_probs` is unnormalized `probs`, while draft sampling uses `probs/total`
  if `Σ≈1+eps`; residual subtracts stored q; drift O(1e-16) per coordinate.
- strict `u*qd < p` differs from exact `u < p/q` on 1-ulp boundary (demonstrated p=0.3,qd=0.7,u=
  `nextafter(p/q,0)`: div True, mul False); probability of u in that ulp ~1e-17, not zero bitwise.
- `z<=0`/nonfinite fail-closed; sparse q residual only zeroes listed support (exact if q=0 off
  support); top-k/top-p alters p which is fine if verification uses same p_probs.
- float32 `ema`/`observe` only selects policy q/k; any rounding stays lossless; censored perfect
  guard is policy-only.
So theorem = ideal lossless kernel/realized p', not bitwise FP parity.

## Limitations / future validation
- Does not model greedy `greedy_commit_count` (exact argmax equality) or EOS/max_tokens suffix
  truncation in Lean; both are deterministic target-token rules; extend by prefix restriction.
- Multi-token round stopping at first reject is covered by trace induction: every emitted row has
  marginal p regardless round boundary; `observe` census happens after round.
- Hardware protocol (not run here): mutation tests (peek/naive residual must fail first-token
  histogram), seeded adaptive on/off vs row-by-row sampled parity (4096 seeds, per-step conditional
  histogram), trace `(rows, emitted, ema, streak, backoff, draftCap)` vs `observeC`; L6/7 still needs
  fastest-stream/warm/cold + slowest-stream 409k-token measurements; this report is L1/L2 only.
