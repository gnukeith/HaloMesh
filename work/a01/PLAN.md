# A01 decode lead — PLAN

Lane: `work/a01` only. Read-only inputs: `../reference-wave8` (v3d control plane + v7b kernels).
[Local workflow details omitted.]

## 1. Current full path and cost (measured by reading source, not assumed)

One engine step for a decode slot with DSpine2, K offered drafts:

| Stage | Where | Cost shape | Paid for |
|---|---|---|---|
| control-plane K | `scheduler.rs:314` `adaptive_k_star` | `clamp(acc_permille*max_k/1000,1,max_k)` | per user |
| runtime K offer | `spec.cpp:1179` `plan_drafts` | `min(remaining, draft_cap(...), dspine2_k=8)` | per slot |
| draft trunk | `dspine2.cpp:1690-1754` | 3 stages + 2-hop spine + MoE top-3 + head top-1024, batched over **all offered rows** | K rows, sunk before any stop decision |
| pass-1 allgather | `dspine2.cpp:1790` | RDMA allgather of 1024xrows candidates | all rows |
| continuation | `dspine2.cpp:1806` sampled `pass1_prefix_lengths`; `:1863/2051` greedy `update_greedy_active` | `cum *= max_p; stop when cum < min_cum_prob (0.30)` | per slot |
| draft tail | `dspine2.cpp:1968-2078` | per depth j: `tail_step_act` + sharded `tail_down_proj` + **FP32 AllReduce** + candidate-score reduction + **agreement exchange** = **3 collectives per depth** | `bs` rows always, `j < eff_max_count` |
| target forward | `forward.cpp` | `count = pending_draft_count + 1` rows, batched | per slot |
| verify | `forward.cpp:3023` greedy `greedy_commit_count`; `:3068` sampled `u*q_d < p[d]` + residual | stops at first rejection | per slot |
| rollback | `forward.cpp:3175-3214` | window restore + 3x `compression_step` + page rollback + engram rollback for `count - valid_rows` | rejected rows |
| feedback | `runtime_internal.hpp:632` `observe` | `ema_accept += 0.25*(emitted-ema_accept)`, reject streak, probe every 4 steps | per slot |

Tokens committed per step = `A + 1` (A accepted drafts + 1 bonus).

Structural facts that set the economics:

- **The trunk is sunk before the stop decision.** Pass-1 candidate scores exist for *all* offered rows
  (`dspine2.cpp:1751-1754` runs the head over `rows`), so the stop decision has look-ahead over
  every offered depth. Only the tail, the verify rows and the rollback are avoidable.
- **The tail is shared, the verify rows are not.** The tail GEMM and all three collectives run at
  `bs` rows for `j < eff_max_count = max_b target_k[b]` regardless of `active_mask`
  (`dspine2.cpp:1974/1984/1998`). So under >=2 streams a per-slot greedy early stop saves verify
  rows and host selection only; it saves tail steps only when *every* slot has stopped.
  In greedy mode `target_k[b] = count` always (`dspine2.cpp:1805`, overwritten only in the
  `!greedy` branch), so `eff_max_count` never shrinks in greedy mode at all.
- **Solo decode has no adaptation.** `draft_cap` returns `kSpecMaxDrafts` when `active <= 1`
  (`runtime_internal.hpp:655`), then `min` with `dspine2_k = 8`. Solo K is hard-fixed at 8 and
  the only adaptive control is the constant 0.30 threshold.
- **There is no stage timing in the runtime.** `chrono` appears only in lifecycle deadlines
  (`engine.cpp`, `collectives.cpp`). So stage costs cannot be measured online without adding
  hot-path work, which is forbidden.

## 2. Work to remove

1. The constant threshold. Optimal continuation is a *rate* condition, not a probability constant:
   continue to depth j+1 iff `p_{j+1} / (c_tail + c_v + (1-p_{j+1}) c_rb) > rho`, i.e.
   `p_{j+1} > rho (c_tail + c_v + c_rb) / (1 + rho c_rb)`. `rho` is committed tokens per unit cost.
   The engine's 0.30 is one point on that surface.
2. The uncalibrated surrogate. `cum prod of max_p` is a proxy for survival, not for the conditional
   acceptance `p_{j+1} = P(accept at j+1 | reached j+1)` that the marginal rule needs, and it is
   never calibrated against observed acceptance.
3. The censoring bias in `ema_accept`. `observe` treats `emitted = K+1` as a full observation when
   the truth is `>= K+1` (right-censored). It already special-cases K=1
   (`runtime_internal.hpp:646-648`); the general case is biased low, and `draft_cap` multiplies it
   by 2 to pick a cap.
4. The greedy/sampled asymmetry: two different features and two different mechanisms for the same
   decision.
5. The K-proportional-to-acceptance rule in the control plane, which is linear in the wrong variable.

## 3. Assumptions

- A1. Committed-token exactness is preserved because the policy only chooses **how many draft rows
  are offered and used**. It never touches the accept test, the residual distribution, the bonus
  row, or the target forward.
- A2. Stage costs are **count-based with offline-calibrated unit weights**, not clocked. No hot-path
  instrumentation. Rates are tokens per cost unit, computed from counts only.
- A3. All decision arithmetic is **integer fixed point**, so all three ranks compute the same
  decision with no new collective; or the decision rides the existing per-step
  `dspine2_agree_error_and_payload` payload, which is already exchanged (`dspine2.cpp:2063`).
- A4. The pass-1 / tail confidence is *some* predictor of acceptance. Its strength is unknown and is
  a swept parameter, never an assumed value.

## 4. Conditional end-to-end opportunity, and the counterargument

Opportunity is conditional on two unknowns I cannot measure here: the true acceptance profile of the
real drafter/target pair, and the true unit-cost ratios. The prototype therefore reports the
**win region over a cost-ratio grid and a feature-predictiveness sweep**, not a tok/s prediction.

Counterargument to my own design: if pass-1 confidence is nearly uninformative, the learned policy
can only converge to the best fixed K, and the whole apparatus is wasted complexity. That is a real
possibility and the prototype must show it, not hide it. Second counterargument: under concurrency
the shared tail means per-slot stopping buys much less than solo, so a solo-only win may not
transfer to the 8-session target.

## 5. Minimal disproof

- If a *fixed* K, chosen per workload in hindsight, matches or beats the learned policy across the
  whole cost grid and feature sweep, the design is dead.
- If the learned policy is worse than the constant-threshold engine rule at the engine's own
  operating point, the design is dead.
- If greedy committed tokens differ under any policy, the design is illegal.

## 6. Exactness

Greedy: the committed token at a position is the target argmax at that position, independent of how
many rows were batched, so any K policy is bit-exact. The prototype asserts this over long streams.
Sampled: the verify RNG key is `mix64(seed ^ step_id*C ^ seq_id<<32 ^ (emitted+r) ^ C2)`
(`forward.cpp:3074`). `step_id` changes when K changes, so **adaptive K changes sampled outputs
today**. Distribution is still exactly the target's. Removing `step_id` from the key would make
sampled output invariant to K. Reported as a finding, not applied.
Residual risk I cannot close here: changing the verify row count changes the target batch shape, and
the brief already records cross-build greedy divergence at fixed positions. Parity must be re-checked
on the target for any new row count.

## 7. Independent validation

Read-only reviewers produce their own blind test and verdict. My own controls: (a) every policy runs
on identical generated streams; (b) the oracle is derived from the generator's true parameters, so
the oracle gap is a real bound and not a tuned number; (c) a censoring-unbiasedness test on the
learner with a known hazard; (d) negative results kept.

## 8. Future isolated hardware protocol (not authorized now)

Dev machine, profiling build only, no cluster node: measure unit costs `c_tr, c_tail, c_v, c_rb,
c_fix` per rank at 1/2/4/8 streams; measure real pass-1 and tail acceptance-vs-confidence
calibration on a fixed prompt set at native weights; then re-run this prototype with those numbers.
Nothing is pushed to a cluster without the full pre-deploy gate.

## 9. Retention

Keep: the count-based cost model, the censored-hazard learner, the Dinkelbach stopping DP, the
exactness test. Delete: any variant that does not beat fixed K in the win region.

## 10. Fallback experiment

If the learned policy fails, the fallback is the closed-form constant threshold
`theta = rho (c_tail + c_v + c_rb) / (1 + rho c_rb)` with `rho` measured from counts — one line,
no learning, no new state. That is strictly less machinery than the engine's current stream-scaled
Dinkelbach threshold and must be tested as its own arm.
