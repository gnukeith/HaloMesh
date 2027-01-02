# D72 — Adaptive speculative proposals under censored observations (Lean 4/Mathlib)

## Current path / cost
- Lossless sampled verification (`reference-wave8/.../forward.cpp:3068-3205`, `reference-v8/.../forward.cpp:3133-3200`):
  draft `d ~ q`, row target `p`, accept iff `u*qd < p[d]`, else resample `(p-q)^+ / Z`; bonus row samples `p`.
- Adaptive policy (`runtime_internal.hpp`: `observe(rows, emitted)`, `draft_cap`, `backed_off`) updates EMA / reject streak / probe clock from *censored* `(rows, emitted)` only, then selects next draft count/proposal (`spec.cpp:plan_drafts`).
- Existing verification only argues fixed one-hot `verify_one_hot` (runtime_internal.hpp:1626+): accept `p(d)`, reject `p` minus `d`. No adaptive/multi-draft/stop theorem, no explicit lookahead violation.

## Work to remove (risk)
- Hidden implicit assumption that "lossless per fixed q" composes under adaptive q/backoff/stopping/censoring. Make it an explicit state-space induction: policy state arbitrary function of prior (token, accept/censor) transcript, target `p(prefix)`, kernel table `K_pq(t,true)=min(p,q)`, `K_pq(t,false)=(p-q)^+`.
- Quantify violating conditions: lookahead proposal using current `u`; residual using stale/wrong `q`; acceptance-only conditioning bias.

## Assumptions / model
- Finite vocabulary, exact rational (`ℚ`) distributions: nonneg, sum 1.
- Predictable proposal `q(s)` / draft independent of current row fresh `u`; target `p(pre)` depends on emitted prefix only, not current draft/u; residual recomputed from same `p,q`.
- Censored obs = arbitrary many-to-one function of raw `(token, accept)` folded into policy state `s`; theorem must be invariant to it.
- Stopping/round boundaries arbitrary transcript functions; theorem on fixed emitted prefix length n.

## Conditional end-to-end opportunity & counterargument
- Opportunity: prove prefix law = target product for *any* adaptive policy that only reads past transcript; runtime's EMA/backoff/probe and one-hot/MTP/suffix switch need no extra coupling beyond fresh `u` + same `(p,q)` residual. Censored perfect-accept guard affects only performance.
- Counterargument: conditioning on an algorithm-internal event (accept flag / exact stop length) biases tokens (`min(p,q)/S`); target law is recovered only over full transcript or next-fresh-step; report distinction.

## Minimal disproof / tests
- Kernel marginal identity `min(p,q)+(p-q)^+=p` + adaptive trace induction (any state transitions / censoring).
- Exact rational `#eval`/`decide` tests: 3-token dense q, one-hot 2-token, 2-step adaptive policy switching q after accept/reject, censored `observe/draft_cap` exact values.
- Counterexamples (`decide`/`norm_num`): peek at current `u` → always token 0; stale residual q → 3/4; accepted-only law `(2/5,2/5,1/5) ≠ p`.
- `#print axioms` only `propext`, `Classical.choice`, `Quot.sound`; no sorry/native_decide/custom axioms.

## Exactness / separation from runtime
- Ideal ℚ theorem = realized discrete sampler kernel. Runtime FP caveat: float `p_probs`/`q_probs`, `u*qd < p`, clamped residual + `z` renormalize; applies to realized FP `p',q'` up to rounding of threshold boundary/sum; `z<=0`/nonfinite fail-closed; greedy / OneHot / sparse q covered as special cases (one-hot residual zeroes d).
- Source applicability: `pending_q_probs` vs actual draft law; `pending_q_sparse`; `pending_q_deterministic` suffix one-hot; `observe(count, valid_rows)` uses committed accepted count; `observe` on rows≤1 no draft; multi-seq `allocate_drafts` only changes k state.
- Independent validation: reviewer can re-run `lean-mathlib` on file, check tests/axioms; hardware protocol: run parity on 409k-token workload for adaptive on/off, compare logits-free token parity vs greedy/sampled baseline, p99/slowest stream, censored EMA state trace.

## Retention / fallback
- Keep Lean module + REPORT under `work/d72/`; no engine edits. Fallback if Mathlib elaborates slowly: pure Rat/Finset core with Mathlib.Tactic only.
