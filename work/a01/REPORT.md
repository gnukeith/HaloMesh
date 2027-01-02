# A01 decode lead — REPORT

Lane `work/a01`. Read-only input `../reference-wave8` (v3d control plane + v7b kernels).
[Local workflow details omitted.]

**Every acceptance number in this report is synthetic.** No real drafter/target
acceptance measurement exists in this lane. No number here is a tok/s prediction.
Rates are *committed tokens per cost unit*, where one unit is one engine step's
fixed target-forward floor. Only relative comparisons between policies on the
same generated stream are meaningful.

## 1. Result

A compact host prototype of confidence-conditioned per-position continuation,
with a count-based cost model, a censored-depth online hazard learner, and an
exact joint stopping rule. Against the best fixed K chosen in hindsight, over
5 synthetic domains x 4 stream counts:

| policy | vs best fixed K |
|---|---|
| `learned_full` (this design) | **+26.9% best, −2.2% worst, 13 of 20 cells positive** |
| `engine_rule` (reference: cum-prod of max_p vs stream-scaled 0.30, K=8) | −41.1% worst, +25.6% best |
| `k_star` (control-plane `adaptive_k_star`) | −28.6% worst, +24.3% best |

The learned stopping rule is within **−2.9% to +6.1%** of the exact stopping rule
at a matched offer cap, everywhere. That is the honest headline: the *stopping*
machinery is close to optimal; almost all remaining loss is in the offer decision.

## 2. What the reference actually does (read from source, not assumed)

| stage | location | cost shape |
|---|---|---|
| control-plane K | `scheduler.rs:314` | `clamp(acc_permille*max_k/1000, 1, max_k)` |
| runtime K offer | `spec.cpp:1179` | `min(remaining, draft_cap(...), dspine2_k=8)` |
| draft trunk | `dspine2.cpp:1690-1754` | 3 stages + 2-hop spine + MoE top-3 + head top-1024, over **all offered rows** |
| continuation | `dspine2.cpp:1806` (sampled), `:1863`/`:2051` (greedy) | `cum *= max_p; stop when cum < min_cum_prob` (0.30) |
| draft tail | `dspine2.cpp:1968-2078` | per depth j: sharded GEMM + **FP32 AllReduce** + candidate-score reduction + **agreement exchange** = 3 collectives, at `bs` rows |
| verify | `forward.cpp:3023` / `:3068` | greedy argmax compare; sampled `u*q_d < p[d]` + residual, stops at first rejection |
| rollback | `forward.cpp:3175-3214` | window restore + 3x `compression_step` + page rollback, per rejected row |
| feedback | `runtime_internal.hpp:632` | `ema_accept += 0.25*(emitted-ema_accept)` |

Four structural facts drive everything below.

1. **The trunk is sunk before the stop decision.** Pass-1 candidate scores exist
   for all offered rows (`dspine2.cpp:1751-1754`), so the stop decision has
   look-ahead. Only tail steps, verify rows and rollback are avoidable.
2. **The tail is shared; verify rows are not.** The tail GEMM and all three
   collectives run at `bs` rows for `j < eff_max_count` regardless of
   `active_mask` (`dspine2.cpp:1974/1984/1998`). So a per-slot greedy early stop
   saves verify rows and host selection, and saves a tail step only when *every*
   slot has stopped. In greedy mode `target_k[b] = count` always
   (`dspine2.cpp:1805`, overwritten only in the `!greedy` branch), so
   `eff_max_count` never shrinks in greedy mode at all.
3. **Solo decode has no adaptation.** `draft_cap` returns `kSpecMaxDrafts` when
   `active <= 1` (`runtime_internal.hpp:655`), then `min` with `dspine2_k = 8`.
   Solo K is hard-fixed at 8; the only adaptive control is the constant 0.30.
4. **There is no stage timing in the runtime.** `chrono` appears only in lifecycle
   deadlines (`engine.cpp`, `collectives.cpp`). Stage costs cannot be measured
   online without adding hot-path work. Hence the count-based cost model.

## 3. Math (ideal, exact; the prototype confirms it numerically)

Per engine step with S slots, slot b offering K_b and stopping at J_b, first
rejection at D_b, A_b = min(D_b − 1, J_b):

    E[R] = sum_b (1 + sum_{d<=J_b} S_b(d))
    E[T] = c_step + c_tr0 + sum_b K_b c_tr + c_tail (max_b J_b - 1)
           + sum_b (J_b + 1) c_v(S) + c_rb sum_b sum_{d<=J_b} (1 - S_b(d))

**The objective is additive in J, so greedy stopping is exactly optimal — no DP is
needed.** For a fixed Dinkelbach λ the increment from J to J+1 is

    S(J+1)(1 + λ c_rb) − λ (c_tail + c_v + c_rb)

so the exact rule is a threshold on *survival*, not on conditional acceptance:

    continue iff S(J+1) > λ (c_tail + c_v + c_rb) / (1 + λ c_rb) =: θ(λ)

The reference's rule has exactly this shape with **S replaced by an uncalibrated
cum-product of max_p and θ replaced by the constant 0.30**. It is therefore
optimal at one point on the (λ, c) surface and suboptimal everywhere else.

With S slots the tail is priced once, so the correct rule is joint:

    extend the shared tail iff sum_{b: g_b > 0} g_b > λ c_tail,
    g_b = S_b(j+1)(1 + λ c_rb) − λ (c_v(S) + c_rb)

Verified by brute force: `test_rule_vs_bruteforce` enumerates all 16 joint
choices for 2 slots x 4 depths at 5 λ values and the rule attains the optimum
every time.

The offer decision is an *option*, not an exercise decision: offering row K+1
costs λ c_tr and yields `E[max(0, g(S(K+1)))]`. Conflating it with the continue
rule — as `draft_cap` and `min_cum_prob` do, with unrelated heuristics — is a
structural error.

**Censoring.** If a round stops at J with first rejection at D, only depths
d ≤ min(D, J) were verified. The censored likelihood scores exactly those, so no
imputation is needed. A per-round emitted-token summary is biased low: measured
3.34 against a true 5.00, a **33% bias**, and that is the quantity
`draft_cap` multiplies by 2 to pick a cap. `runtime_internal.hpp:646-648`
already special-cases this for K=1 only.

## 4. Experiments

Command: `g++ -O2 -std=c++20 -Wall -Wextra -o a01 a01.cpp && taskset -c 3 ./a01 8000`
Full output: `out/a01-run.txt` (515 lines). All 7 self-tests pass.

### 4.1 Main: 5 synthetic domains x {1,2,4,8} streams, central cost point

`learned_full` vs best fixed K, and the reference rule vs best fixed K:

| domain | S=1 | S=2 | S=4 | S=8 |
|---|---|---|---|---|
| coding_unfamiliar — learned_full | +3.1% | +1.0% | −0.7% | −1.3% |
| coding_unfamiliar — engine_rule | −18.6% | −24.4% | −32.4% | −36.3% |
| reasoning — learned_full | +3.1% | −0.5% | −1.7% | −1.3% |
| reasoning — engine_rule | −3.9% | −12.8% | −19.4% | −20.5% |
| tools — learned_full | +21.7% | +26.3% | +26.9% | +11.7% |
| tools — engine_rule | +19.7% | +23.5% | +25.6% | +13.1% |
| repetitive — learned_full | +1.7% | +1.5% | −0.4% | −2.2% |
| repetitive — engine_rule | +1.1% | +1.6% | +0.7% | −1.7% |
| adversarial — learned_full | +4.2% | +0.7% | −1.1% | −1.1% |
| adversarial — engine_rule | −23.3% | −31.2% | −37.1% | −41.1% |

**The reference rule's loss grows monotonically with stream count** (−18.6% at
S=1 to −36.3% at S=8 on coding; −23.3% to −41.1% on adversarial), because it
over-drafts and the shared tail is paid for `max_b J_b`. It is fine on tools and
repetitive, where acceptance is uniformly high — the case its constant is tuned for.

Stop-gap at matched offer cap: **−2.9% to +6.1%** across all 20 cells.

### 4.2 Cost grid (tools domain)

| c_tail (units) | best fixed K | engine_rule | learned_full | oracle |
|---|---|---|---|---|
| 0.02 | 2.675 | 3.073 | 3.098 | 3.107 |
| 0.05 | 2.452 | 2.865 | 2.896 | 2.903 |
| 0.10 | 2.152 | 2.575 | 2.619 | 2.616 |
| 0.25 | 1.578 | 1.976 | 1.976 | 2.018 |
| 0.60 | 1.384 | 1.280 | 1.303 | 1.374 |

At c_tail = 0.60 the best policy is "do not draft past the free pass-1 draft"
and `learned_full` still loses 5.8% to it: its offer rule spends trunk rows on
depths it then declines (offered 4.83, used 1.07). That is the offer rule's known
weakness and it is not fixed.

### 4.3 Feature predictiveness (reasoning domain, link slope forced)

| link slope | bestFixedK | engine_rule | learned_full | oracle |
|---|---|---|---|---|
| −0.50 (adversarial) | 1.088 | 0.941 | 1.067 | 1.091 |
| 0.00 (uninformative) | 1.150 | 1.029 | 1.118 | 1.163 |
| 0.25 | 1.184 | 1.088 | 1.174 | 1.201 |
| 0.50 | 1.213 | 1.124 | 1.223 | 1.250 |
| 1.00 (calibrated) | 1.264 | 1.226 | 1.313 | 1.332 |

When the feature carries no information or is anti-correlated, the learned
policy converges to roughly the best fixed K and pays a 2–3.8% learning cost.
It never collapses. The oracle itself cannot beat bestFixedK at slope ≤ 0.

### 4.4 Transfer (frozen weights, no learning)

Frozen hazard weights are **worse than cold-starting** on every domain with
abrupt phase changes: `repetitive→coding_unfamiliar` frozen 1.074 vs cold-adapt
1.286 (−16.5%); `tools→coding_unfamiliar` 1.084 vs 1.286 (−15.7%). Frozen is
only competitive between similar high-acceptance domains (`repetitive→repetitive`
2.856 vs cold 2.850). **Do not ship frozen hazard weights; the online learner
must stay on.**

### 4.5 Calibration and overhead

Calibration table (`out/a01-run.txt`, SECTION calibration): on coding the model
is within 0.01–0.12 of realized survival; on tools it still **under-predicts by
0.11–0.16** (predicts 0.66 where realized is 0.90). Cause: the tools domain has
one phase with link slope 1.0 and another with 0.3, and no single additive
logistic fits both. A two-timescale mixture was added and helps only partly.

Policy CPU cost on this host: `engine_rule` 35 ns/round; `learned_full`
**4.7 µs/round at S=1 and 27.6 µs/round at S=8**. Against a ~25 ms solo decode
step that is ~0.02%, but it is 750x the reference rule and scales with stream
count. Where to cut it: the 4x4 EKF could become a diagonal approximation, and
the offer histogram scan should be hoisted to once per round instead of once per
slot.

## 5. Negative findings, including four bugs in my own code

The prototype earned its keep by failing. Each of these was found by a test or a
measurement, not by inspection:

1. **Censoring risk-set bug (mine).** The learner scored depths past the first
   rejection as "accepted". Caught by `test_censoring_unbiased`: the estimate
   read 0.331 against a true 0.200. Fixed by restricting to d ≤ min(D, J).
2. **Oracle survival bug (mine).** `surv` multiplied by `(1 − a)`, the rejection
   probability, so the oracle believed every prefix was almost certainly rejected
   and never drafted. Fixed to `a`.
3. **Prior sign error (mine).** The hazard prior had `w[2] = +0.55` on
   logit(confidence), i.e. "more confident means more likely rejected". Found by
   the calibration table: predicted survival 0.55 against a realized 0.96 on
   tools, costing 20–35% of the rate. Fixed to −0.55.
4. **λ* shared-cost bug (mine).** `lambda_star` charged `c_step`, `c_tr0` and
   `c_tail` once per slot, understating the aggregate rate at S>1. Symptom:
   fine at S=1, 10–13% loss at S=4 and S=8. Fixed.
5. **Two instabilities.** Using the *achieved* rate as the Dinkelbach λ diverges
   when the policy is not the exact maximiser (over-optimistic survival → more
   drafting → lower rate → lower threshold → more drafting). Replaced by an
   analytic λ* from the survival profile. Separately, the two-timescale mixture
   thrashed (98 switches in 3000 rounds on a domain with ~6 real phase changes);
   fixed with 2.0 log-likelihood units of hysteresis.
6. **Vacuous test (mine).** The first exactness test compared whole token vectors
   across policies that commit different token counts over a fixed round budget.
   Replaced with a context-chained target and a common-prefix comparison, which
   is a strong test: one wrong commit corrupts everything after it.

## 6. Exactness

- **Greedy: bit-exact.** The committed token at a position is the target argmax
  at that position, independent of how many rows were batched. Asserted across
  all 8 policies on 4000 rounds x 3 streams. **PASS.**
- **Sampled: distribution-exact but not bit-exact today.** The verify RNG key is
  `mix64(seed ^ step_id*C ^ seq_id<<32 ^ (emitted+r) ^ C2)` (`forward.cpp:3074`).
  `step_id` changes when K changes, so **adaptive K changes sampled outputs in
  the reference today**. Demonstrated both ways in `test_greedy_exactness`:
  identical when the key omits `step_id`, divergent when it includes it.
  Dropping `step_id` (keeping seed, seq_id, absolute position) would make any K
  policy bit-exact for sampled mode. **Reported, not applied.**
- **Residual parity risk I cannot close here.** Changing the verify row count
  changes the target batch shape, and the brief already records cross-build
  greedy divergence at fixed positions. Parity must be re-checked on the target
  for any new row count. This is not something a host prototype can settle.
- The policy adds **no new collective**: every decision is integer fixed point
  (`integration/hm_continue.hpp`), so all three ranks compute identical bits. The
  reference's existing per-tail-step agreement exchange remains the backstop.
- No hidden fallback, no skipped gate, no weight or precision change.

## 7. Integration delta

`integration/hm_continue.hpp` (150 lines) plus `integration/test_hm_continue.cpp`
(186 lines). Header-only, no dependencies, no allocation, no clock, no libm on
the decision path. It carries the two findings this lane can defend — the rate
threshold and the censored risk set — and deliberately leaves out the
feature-conditioned hazard, the two-timescale mixture and the option-value offer.

All 5 of its checks pass, including a fixed-point-vs-double comparison over 400
random models (worst relative error 4e-5) and a source scan confirming no float,
clock, allocation or libm.

**No hunk against `dspine2.cpp`, `spec.cpp` or `forward.cpp` is proposed.** Two
changes are clearly warranted in principle but I cannot verify either here, and
proposing them unverified would be worse than not proposing them:

- Making the greedy path use `target_k` so `eff_max_count` can shrink. This needs
  a greedy confidence definition (the sampled path's `build_distribution` gives
  max_p = 1 at temperature 0, so it cannot be reused) **and** a rank-agreement
  exchange that the greedy path currently does not perform — a real added cost.
- Replacing `min_cum_prob` with θ(λ). This needs offline-calibrated unit costs and
  real acceptance data, neither of which exists in this lane.

Call sites if it is ever integrated: `dspine2.cpp:1804-1820` (target_k) and
`dspine2.cpp:2049-2057` (active mask), with feedback at `forward.cpp:3228`.

## 8. Limitations, and what is unverified

- **No real acceptance data.** Every domain here is a generator with a chosen
  link slope, noise and phase structure. The win region is reported across a cost
  grid and a predictiveness sweep, not as a point estimate.
- **No cost calibration.** `c_step/c_tr0/c_tr/c_tail/c_v/c_rb/kappa` are a chosen
  operating point. The absolute values are unknown; only the ratios were swept.
- **The offer rule over-offers** at high tail cost (5.8% loss at c_tail = 0.60) and
  at 4–8 streams on low-acceptance domains (1–2% loss). Not fixed.
- **Calibration is incomplete** on domains whose confidence→acceptance map changes
  slope between phases (0.11–0.16 under-prediction on tools).
- **Fairness is out of scope.** The joint rule maximises aggregate rate. A slot
  that alone wants a deep tail can be cut by the shared-cost condition; the
  slowest-stream floor in the brief is not modelled.
- **The overhead is measured on this host only**, as policy CPU nanoseconds per
  round, not against the real engine.
- Nothing here is L4 or above. This is L2/L3: a simulation and a host prototype.

## 9. Next step, if authorised

Dev machine, profiling build, no cluster node: (a) measure `c_step, c_tr0, c_tr,
c_tail, c_v, c_rb` per rank at 1/2/4/8 streams; (b) measure real pass-1 and tail
acceptance-vs-confidence calibration on a fixed prompt set at native weights;
(c) re-run this prototype with those numbers. Nothing goes near a cluster node
without the full pre-deploy gate and an independent review.

## 10. Artifacts

| path | sha256 |
|---|---|
| `a01.cpp` (1273 lines) | `b00f1da2b9516a3ac0e6ea634440685adea039ca2a3c0f24a2ba235b74bee8c7` |
| `a01` (binary) | `74b2552f0008d267f858800f73224034a0d41d9186ec218dee46e8ba820e1c03` |
| `out/a01-run.txt` (515 lines) | `f3758cf195c0c962e6d5991cfaddcf2819e945166b0f4a2ecb21185a66dbb724` |
| `PLAN.md` | `9bca70c01630ddbe5da93fdcaa51b03a227c77655a5a845a0608617b537702da` |
| `integration/hm_continue.hpp` (150 lines) | `bdfa8d94792c2a2a16dafa4457f3f807b7ea1273a72c4b8d6ea94e224ed4c67c` |
| `integration/test_hm_continue.cpp` (186 lines) | `3032f591382b1e38590fca12ca504fcbea9ed612321cf0395ff4e8d0cbfa41ae` |

Scratch footprint 224 KiB. No in-place engine edits, no commits, no network, no
global writes. Generated outputs are confined to `out/` and the two binaries.
