# REPORT — Neuron D8: dense/sparse W2 break-even rule

[Local workflow details omitted.]

## 1. Verdict in one page

1. **Published behavior:** Mistral 5 Flash's published vLLM implementation does **not**
   skip inactive W2 inputs for either native W2 family. `ClampedReLU2FeedForward` runs
   dense `w1 -> clamped relu^2 -> w2`; `MistralLatentMoE` runs `FusedMoEFactory` routed
   experts (MXFP4×MXFP8 CuTe-DSL/Humming) and a `ClampedReLU2FeedForward` shared expert.
   Routing skips inactive experts, not inactive neurons inside an active expert.
   `reference-readme.txt:212`: Flash = BF16 trunk + MXFP4 routed experts (Nano = MXFP8
   trunk + MXFP4 routed). All supplied lossless skip kernels are **research kernels**,
   not integrated or measured end to end.
2. **Question — can we avoid physically reading native W2 for provably inactive inputs
   without changing greedy/sampled behavior?** The supplied research kernels establish
   bit-exact dense/sparse parity on the measured synthetic points (146/146 replay-
   checked records; v4 also runs CPU-canonical SPECIAL/FAST verification). That is
   L2/L3 evidence only: no full checkpoint, no published-kernel bit parity, no
   cross-version parity for BF16 v1 vs v2 (their arithmetic orders differ), and no
   whole-step/full-model/per-session measurement exists.
3. **Deterministic observable break-even rule:** implemented as a pure prelaunch rule
   (`decide`, below) over exact mask structure and flags, with collection/decision cost
   charged and no silent fallback. It is **falsified** as a deployable rule on existing
   held-out data and on irregular masks/shapes:
   - A zero-fraction threshold fitted on the pre-registered fit split (t=0.5) selects
     sparse on held-out v1 M=1/U=10 s=0.5 and is **+51.95% slower than always-dense**
     (0.92277 ms vs 0.6073 ms; 1.52× slowdown); it also picks sparse on held-out v3
     M=4/U=36 s=0.5 and is +20.2% slower (0.6519 vs 0.5423 ms). A byte-ratio threshold
     fitted on the same fit split fails on the same two held-out points (same +51.95%).
   - The frozen-fit geometry-aware cost rule (with imbalance feature and δ=0.20 robust
     margin) avoids the synthetic geometry traps it was designed for, but still picks
     sparse on those same held-out v1/v3 s=0.5 points (**+51.95% harm**), and misses
     held-out wins: BF16 K=7552 T=2 s=0.6 rho=0 chosen dense+collection 0.4631 ms vs
     oracle sparse 0.3400 ms (**+36.2% regret**, L2 extrapolation); v4 M=4 s=0.7
     nine-pair mask chosen dense+collection 1.385 ms vs oracle sparse 1.095 ms
     (**+26.5% regret**, L2 simulation).
   - Even a **hindsight per-version in-sample** calibrated geometry rule has
     **+21.13% worst harm/regret** (BF16 K=7552 T=4 s=0: chosen dense after paying
     collection 0.4915 ms vs always-dense 0.4058 ms). The floor is the recurring mask
     collection tax on calls that end up dense.
4. **Can a universal threshold survive existing data?** **No.**
   - With physically valid accounting (mask collection charged on every mask-aware
     call, because the rule needs the mask to decide): the best zero-fraction threshold
     over all 146 measured records is t≈0.5007 with **max harm +21.13%** (grid
     BF16 T=4 s=0) and **max regret +50.86%** (MXFP4 v2 M=4 s=0.5: chosen dense+
     collection 0.9670 ms vs oracle sparse 0.6410 ms). No threshold has zero harm: any
     threshold that sends at least one point dense pays collection there; thresholds
     ≤0.5 additionally send v1 M=1 s=0.5 sparse and suffer +51.95% harm.
   - If collection is assumed free (physically invalid upper bound, shown only as a
     diagnostic): oracle threshold t=0.7 achieves max harm 0 on the measured grid but
     still **max regret +39.77%** (v2 M=4 s=0.5: dense 0.8959 vs sparse 0.6410 ms),
     and it misses v4 M=1 s=0 where sparse already wins with build included (0.7190 vs
     0.7503 ms, 1.044×). No threshold simultaneously bounds harm and regret.
   - Universal thresholds are also broken at fixed zero fraction by mask geometry,
     token correlation, C_z (expert overlap), unsafe escalation, force masks, and
     held-out shapes (Section 7). A universal threshold does not survive.
5. **Regret bound:** if per-arm time predictions have relative error ≤δ, a margin rule
   choosing sparse iff `S_hat ≤ c D_hat` never chooses a slower sparse arm when
   `c ≤ (1−δ)/(1+δ)`, and its worst-case oracle regret is bounded by
   `((1+δ)/(c(1−δ))) − 1`, equal to `((1+δ)/(1−δ))^2 − 1` at the safe margin.
   Reaching ≤10% worst-case regret needs **δ ≤ 2.38%**; ≤20% needs δ ≤ 4.67%; ≤25%
   needs δ ≤ 5.88%. The frozen fit model's measured relative error is **75.0%** in-fit
   and **85.5%** held-out, giving bounds of **48.2× and 163.2×** regret respectively at
   the safe margin (the theorem's precondition fails for the pre-registered δ=0.20
   margin, which is why that rule actually suffered +51.95% harm). The executable
   adversarial-grid check passes at δ=0.05 and δ=0.20 for the safe margin and shows the
   no-margin negative control is violated.
6. **Worst user reported:** existing held-out worst user for every fit-threshold /
   frozen-model candidate is **MXFP4 v1 M=1 U=10 s=0.5** (+51.95% vs always-dense).
   Hindsight-free-collection worst user is **v2 M=4 U=36 s=0.5** (+39.77% regret).
   Charged-collection floor worst user is **BF16 v2 K=7552 T=4 s=0** (+21.13% harm
   from paying build/collection and then choosing dense). Synthetic irregular worst
   users are enumerated in Section 7. Always-dense avoids harm but has huge missed-
   speedup regret (worst: v4 M=4 s=1, 1.3753 ms vs sparse 0.03061 ms, 44.9× oracle
   time / +43.93× regret).

## 2. Inputs, pin, ranges, exclusions

- Assigned inputs only: neuron `src/`, root `*.txt` + `params.json` + `brief.md`, and
  `runs/`; supplied input directory alias `neurons/`.
- Manifest pin: SHA-256 of `manifest.sha256` =
  `d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59`.
  `verify_inputs` checked this pin and all **59** non-prior files against
  `manifest.sha256` (0 mismatches). **5** `prior/` manifest entries were skipped
  without opening prior contents.
- `prior/` was not read; no real payloads, weights, prompts, logs, or private data.
- Record inventory (146 records):
  - MXFP4 `relu2_bitmask_w2` v1: 12 records, N=1536 K=2400 G=75, M∈{4,1}, U∈{36,10},
    top_k=10, s∈{0,.5,.7,.85,.9,.95}, build separated.
  - MXFP4 `relu2_w2_v2`: 14 records, same shape plus s=1.0; N=1536 K=2400 G=75.
  - MXFP4 `relu2_w2_v3`: 14 records, same shape/set.
  - MXFP4 `relu2_w2_v4`: 14 records, same shape/set.
  - BF16 `bf16_relu2_w2_v2`: 48 records, N=5632, K∈{7552,2432}, T∈{1,4},
    s∈{0,.75,.85,.9}, rho∈{.5,.7,.85} (12 grid points per K, 24 per T).
  - BF16 `bf16_relu2_w2` (v1): 44 records, N=5632, K∈{7552,2432}, T∈{1..4},
    s=.85 rho∈{0,.5,.7,.85} plus T=4 rho=0 s∈{0,.5,.7,.9,.95,1}.
  - Auxiliary `w1_relu2_fused_v3_bench.txt`: 8 records (not W2 decision data).
- Pre-registered split: fit = `relu2_w2_v2` (14) + `bf16_relu2_w2_v2` T=1 (24) = **38**;
  held-out same-arithmetic = v1/v3/v4 MXFP4 (40) + BF16 v2 T=4 (24) = **64**; legacy
  BF16 v1 sequential-K = **44** (different arithmetic, reported separately).
- All 146 records replay exactly from own reimplementation of the supplied synthetic
  generators (not executing upstream code): 54/54 MXFP4 active/byte/zero matches;
  92/92 BF16 active/byte matches; 0 mismatch. Example checks in `results/run.log`.

## 3. Native W2 families, published vs research, compatible controls

| Family | Geometry (params/spec) | Native format | Published W2 | Research gated W2 | Arithmetic contract |
|---|---|---|---|---|---|
| Routed expert down-proj | N=1536, K=7168 total, TP3 K=2400/2400/2368 (G=75/75/74), 512 experts, top-10 | packed MXFP4 E2M1 + E8M0 block-32; 1,958,400 B/expert/rank0-1 | CuTe-DSL/Humming W4A8; dense over K, no neuron skip | v1 bitmask, v2, v3, v4 lossless payload permutation + gated skip | strict FP32 FMA over g ascending, tree 16,8,4,2,1; v1/v2 replay on zero-leaf/NaN; v3/v4 builder escalation + checked special-scale path |
| Shared / dense trunk | N=5632; K=22528 (4 dense layers, shards 7552/7552/7424); K=7168 (36 shared-expert layers, shards 2432/2432/2304) | BF16 bits | BF16 `ClampedReLU2FeedForward`/shared expert; dense, no skip | BF16 v1 (sequential-K) and BF16 v2 (Split-K=16 fixed tree) | v1: ascending full-K FMA chain; v2: 16 Split-K partials + fixed balanced tree. **Incompatible arithmetic; never pooled.** |

Compatibility audit from source and run headers (also in `analysis.json`):

- MXFP4 v2/v3/v4: `dense_ms` and `gated_ms` are medians of event-timed single launches
  with 64 MiB cold flush, AB/BA alternation, 10 reps/2 warmup; **`gated_ms` excludes
  `build_ms`** (reported separately as a mean). Normalized sparse cost here =
  `gated_ms + build_ms`. v2/v3/v4 record `build_err=0`, parity 0; v3/v4 have explicit
  verify passes (v4 SPECIAL+FAST CPU canonical checks). v1 lacks per-point `build_err`
  readback and uses a different dense baseline/layout; parity 0 only. No cross-version
  parity run exists.
- BF16 v2: `dense_ms` = proj+reduce; `gated_ms` = build+proj+reduce (build already
  included); 64 MiB flush per launch, AB/BA, 10 reps; parity checks dense-vs-gated,
  oracle, list, build_err, timed_err all 0.
- BF16 v1 old bench: `sparse`/`bf12` medians include the single-wave builder kernel
  launch but **exclude the host D2H copy/sync of count+list and parity validation**
  between timed segments; 12 reps, different generation and arithmetic; not mixed in
  fit and not used for model transfer. Its dense baseline is 1.08–3.35 ms vs BF16 v2
  0.139–0.406 ms — incompatible generation controls.
- Every bench's event timing excludes host launch gaps, host decision/readback sync,
  per-call allocation/cleanup, and failure paths. Those are missing costs (Section 8).
- Timing noise/outlier: v4 M=1 s=0.7 dense mean 1.5988 ms vs median 0.7684 ms (flag in
  `analysis.json`). Means vs medians are not mixed. No confidence intervals are
  supplied (reps=10/12 single device).

## 4. Rule specification (deterministic, observable, prelaunch-only)

Implemented in `w2_break_even.py::decide` with strict input schema validation
(`ALLOWED_FEATURE_KEYS`); any timing field (`dense_ms`, `gated_ms`, `build_ms`,
`elapsed`, ...) raises `RuleError`, as do unknown keys. Decision is a pure function of
prelaunch observables: family/kernel/arithmetic tag, shape (N,K,G,U,M,T,top_k),
`dense_bytes`, `sparse_bytes`, `zero_frac`, `active_pairs`, `active_groups`,
`active_union`, `imbalance_factor`, `force_any`, `unsafe_any`, `replay_risk`,
`all_scales_normal`, `builder_error`, `payload_invertible`.

Candidate rule `BR-D8` (`model_robust` policy):

1. If `builder_error` → return status `FAILED`, arm `None`, reason
   `builder_error_must_surface_no_fallback`; charge collection+decision in record.
2. If `payload_invertible` is false → `UNSUPPORTED`, arm `None` (no silent dense).
3. Validate features; missing calibration parameters or unknown policy → `RuleError`.
4. Predict dense kernel time `D_hat` and sparse kernel time `G_hat` from frozen
   pre-registered fit parameters (below). MXFP4 sparse model:
   `G_hat = (0.008762 + 0.00010385·U) + 0.014569 · (sparse_MB · imbalance_factor)`.
   BF16 sparse model: `G_hat = 0.010270 + 0.0044469 · (sparse_MB · imbalance_factor)`.
   Dense models: MXFP4 `0.087026 + 0.0114606·dense_MB`; BF16
   `0.021921 + 0.0043063·dense_MB`. Collection models: MXFP4
   `0.045372 + 0.00064396·U`; BF16 `0.0062073 + 9.0928e-6·K` (all ms; fit split
   only, n=14/24; fit RMSE stated in `analysis.json`).
5. If `force_any|unsafe_any|replay_risk` is set, charge a dense-replay equivalent
   (`special_extra_ms = D_hat`) on the sparse arm and surface the reason; never silently
   skip exceptional weights/inputs.
6. Safe margin `c_safe=(1−δ)/(1+δ)` with pre-registered δ=0.20 → c=0.6667. Choose
   sparse iff `G_hat + special_extra_ms ≤ c_safe·D_hat`; else choose dense explicitly.
7. Return decision record with arm, reason, predicted arm times, collection cost,
   decision cost, and `status OK`. Collection is charged on every mask-aware invocation:
   sparse action cost = `collect + sparse_kernel` (BF16 v2 measured total already
   includes build); dense action after collection = `collect + dense_kernel`. Because
   collection is needed to obtain zero_frac/mask features, the policy cannot avoid this
   tax on dense-selected calls; `always_dense` skips collection entirely and is the
   zero-harm baseline.

Policy evaluation includes a sensitivity sweep q∈{0, 0.001, 0.005, 0.015, 0.05} ms
for decision/readback cost, because the mask-aware policy pays decision cost on every
call. On existing data q=0 gives max harm/regret 0.51946 for both fit threshold and
BR-D8; q=0.001 ms gives 0.5211; q=0.005 gives 0.5277; q=0.015 gives 0.5442; q=0.05
gives 0.6018 (all dominated by the v1 s=0.5 arm error). The measured Python prototype
rule cost is **1.4–2.2 µs/call** across runs (2000 reps, L3 host; exact run value in
separate `results/decision_cost.json`; this is Python only, not an engine number).
Unmeasured host sync/launch remains missing data; see Section 8.

No numerical contract is changed by the rule: it only selects between bit-exact arms.
Exactness preconditions were independently checked on synthetic data
(`test_rule.py`): fast/slow MXFP4 decode equality for all 4096 normal-scale pairs;
special scales 0/253/254/255 path; nonfinite weight × +0.0 naive-skip counterexample
(proves force mask necessary) and -0.0 accumulator positive-weight counterexample
(proves replay necessary); BF16 expand/FMA chain with Inf/+0 forced replay; masking
tests for +0 vs -0; all pass. These are host model checks, not hardware parity.

## 5. Existing-data results (measured, charged accounting)

Policy objective on fit only: lexicographic min max harm vs always-dense, then min max
regret vs oracle, then threshold. Threshold candidates are observed fit values plus
0 and >1 (strict `>=` zero rule / `<=` byte-ratio rule; ties deterministic).

| Policy / accounting | Fit split | Held-out same-arithmetic (64) | Worst user / note |
|---|---|---|---|
| always-dense (no collect) | harm 0; max regret 9.79× (fit) | harm 0; max regret 43.93× | worst regret held-out v4 M=4 s=1: 1.3753 vs oracle sparse 0.03061 ms |
| always-sparse | max harm +40.97% (v2 M=1 s=0) | max harm +194.10% | v1 M=1 s=0: 1.7908 vs dense 0.6089 ms |
| zero threshold fit t=0.5, charged | max harm/regret +20.40% (collection on BF16 T=1 K=2432 s=0) | **max harm/regret +51.95%** | held-out v1 M=1 s=0.5 chosen sparse 0.92277 vs dense 0.6073 |
| zero threshold fit t=0.5, free (invalid) | harm 0, regret 0 | max harm/regret +51.95% | same v1 M=1 s=0.5 |
| byte-ratio fit r=0.555756, charged | max harm/regret +20.40% | **max harm/regret +51.95%** | same v1 M=1 s=0.5 (ratio also picks v3 M=4 s=0.5: +20.2%) |
| model_cost (no margin), frozen fit | max harm +40.97% (v2 M=1 s=0 chosen sparse 0.4429 vs 0.3142) | max harm +194.10% | v1 M=1 s=0 |
| model_robust δ=0.20, frozen fit | max harm/regret +20.40% | **max harm/regret +51.95%** | v1 M=1 s=0.5; also v3 M=4 s=0.5 +20.2% |
| oracle zero threshold, charged | — | all 146: min max harm **+21.13%**, max regret **+50.86%**, t=0.500728 | worst harm BF16 v2 K=7552 T=4 s=0: dense+collect 0.4915 vs 0.4058; worst regret v2 M=4 s=0.5: 0.9670 vs 0.6410 |
| oracle zero threshold, free (invalid) | — | all 146: max harm **0**, max regret **+39.77%**, t=0.7 | worst regret v2 M=4 s=0.5 dense 0.8959 vs sparse 0.6410 |
| oracle byte-ratio threshold, charged/free | — | charged: max harm +21.13%, max regret +50.86%, r=0.470207; free: max harm 0, max regret +39.77%, r=0.484375 | same worst points |
| hindsight per-version in-sample geometry model, charged | — | 102 compatible records: max harm/regret **+21.13%**, mean harm −36.88% | BF16 v2 K=7552 T=4 s=0 dense+collect 0.4915 vs 0.4058; collection tax floor |

Key facts:
- **Inclusion of build changes the picture.** MXFP4 `gated_ms` excludes build; with
  build included, v2 M=1 s=0.5 margin falls from 1.444× to 1.165×; v3 M=1 s=0.5 from
  1.121× to 1.035; v1 M=1 s=0.7 from 1.060× to 1.017; v1 M=4 s=0.7 from 1.544× to
  1.505; v2 M=4 s=0.95 from 2.050× to 1.763; v4 M=4 s=0.9 from 3.126× to 3.009. No
  existing measured sign flips from build alone, but margins shrink up to ~15× and the
  dense-selected collection tax is 21.1% on BF16 T=4 s=0 (build 0.0853 / dense 0.4058).
- Fit-selected threshold t=0.5 is not marginal: on held-out v1 M=1 s=0.5 sparse is
  physically slower by 0.3155 ms (+51.95%), because v1 gated kernel throughput is
  much lower than v2/v3/v4 while the threshold uses only zero fraction. Even the v3
  M=4 s=0.5 point (same zero fraction, same bytes/active counts as v2 M=4 s=0.5)
  flips from v2 sparse win 1.398× to v3 sparse loss 0.832× (build included) — kernel
  generation efficiency dominates.
- Non-monotonic anomalies exist in measured gated data: v1 M=4/M=1 s=0.95 slower than
  s=0.90 (gated 0.5962 vs 0.5493; 0.2688 vs 0.2295); v2 M=4/M=1 s=0.95 slower than
  s=0.90 (0.4362 vs 0.2556; 0.1559 vs 0.1051); v4 M=4 s=0.90 slower than s=0.85
  (0.4388 vs 0.4166); v4 M=1 s=0.90 slower than s=0.85 (0.1692 vs 0.1301). Replay-
  imbalanced features (imbalance ~1.002-1.020) do not explain them; they are recorded
  as unexplained rival behavior, and they contribute to the 75% fit prediction error.
- v4 has an unusually slow dense baseline (M=4 dense 1.38 ms, 51 GB/s vs v3 0.542 ms,
  130 GB/s), which makes v4 M=1 s=0 sparse win even with zero skipping inactive
  (dense 0.7503 ms vs gated+build 0.7190 ms, 1.044×). A universal monotone zero-fraction
  threshold must therefore miss a legitimate win or accept losses elsewhere.

## 6. Regret bound: L1 math + executable check

Definition: dense-only action D, sparse-strategy action S (collection+decision+sparse
kernel included), oracle = min(D,S); regret = chosen/oracle − 1; harm vs always-dense =
chosen/D − 1. Let predictions satisfy `(1−δ)D ≤ D_hat ≤ (1+δ)D` and similarly for S.
Rule chooses sparse iff `S_hat ≤ c D_hat`:
- If sparse chosen: S/D ≤ ((1+δ)/(1−δ))·(S_hat/D_hat) ≤ c(1+δ)/(1−δ). So
  `c ≤ (1−δ)/(1+δ)` guarantees the sparse arm is never slower than dense.
- If dense chosen: S_hat > c D_hat ⇒ S/D > c(1−δ)/(1+δ), so oracle regret
  `D/S−1 < (1+δ)/(c(1−δ)) − 1`. At safe margin c_safe this is
  `((1+δ)/(1−δ))^2 − 1`.
- Executable verification in `test_rule.py` / `analysis.json`: adversarial grid over
  predicted ratios 0.1..5.9 and all four ±δ true-time corners gives 0 violations at
  δ=0.05 and δ=0.20; worst grid regret ≤ formula; boundary example reaches formula
  within 1e-5. Negative control with c=1 (no margin) has violations; sparse-never-
  slower=false.
- Quantitative requirement: R=10% → δ≤2.38%; R=20% → δ≤4.67%; R=25% → δ≤5.88%;
  R=50% → δ≤10.1%; R=125% → δ=20% (pre-registered margin). Frozen model errors:
  **fit max |pred/act−1| = 75.04%**, **held-out max = 85.52%** → safe-margin regret
  bounds **48.16×** (fit) and **163.19×** (held-out), i.e., no useful finite regret
  guarantee. The pre-registered δ=0.20 rule violated its assumption (actual δ=0.855)
  and therefore actually chose slower sparse on v1 M=1 s=0.5 (+51.95% harm), showing
  the theorem is not a license to trust a model without validating δ per kernel/hardware.
- Collection tax bound: if collection is paid on every mask-aware call and the rule
  chooses dense on some inputs, worst-user harm includes
  `collect/dense` (up to 21.13% measured on BF16 T=4 s=0). Fusing mask collection into
  the preceding W1 epilogue could lower this tax, but W1 fused v3 bench itself has 5/8
  FAIL verdicts (`speed_ok=0`), build_ms 0.0333–0.0356 ms, saved_ms 0.0145–0.0673 ms,
  so it is not free or qualified; W2-level cost is unmeasured for that integration.

## 7. Irregular mask families and held-out shapes (L2 simulation, not hardware)

All rows below are **L2**: structural mask/byte/feature computation from supplied
source rules plus in-sample per-version measured calibration (version-specific, so it
is a geometry/arm test, not a held-out timing fit). No GPU run was possible. Paired
rows hold zero fraction and active counts/bytes equal where stated.

| Paired case (same shape unless noted) | Same features held fixed | Distinct observable | Dense / sparse predicted ms | Calibrated arm | Zero fit rule | BR-D8 rule | Failure shown |
|---|---|---|---|---|---|---|---|
| MXFP4 v2 M=1 U=10 s=0.75 iid vs class-concentrated | zero_frac .75, A=6000, Ag=750, sparse bytes 5,766,640 | v2 wave imbalance 1.00 vs 4.00 | D 0.311; G 0.175 vs 0.385 (+build 0.052 → .227 vs .437) | sparse vs **dense** | sparse both → **+40.2% slower** on concentrated | correct (dense concentrated) | zero/byte threshold blind to wave skew |
| MXFP4 v4 M=4 U=36 s=0.5 balanced vs nine-pair | zero_frac .5, A=43200, Ag=2700, bytes 37,370,304 | v4 snake imbalance 1.00 vs 1.76 | D 1.368; G 0.958 vs 1.584 (+build .017 → .976 vs 1.601) | sparse vs **dense** | sparse both → **+17.0% slower** on nine-pair | correct (dense nine-pair) | v4 snake balancing still leaves 9-pair imbalance |
| MXFP4 v4 M=4 U=36 s=0.7 balanced vs nine-pair | zero_frac .7, A=25920, Ag=2700, bytes 24,081,984 | imbalance 1.01 vs 1.78 | D 1.368; G 0.672 vs 1.078 (+build .017 → .689 vs 1.095) | sparse both (charged sparse wins) | sparse both | **dense on nine-pair** → regret 1.385/1.095−1=**+26.5%** | robust margin false negative |
| BF16 v2 T=4 K=7552 s=0.5 rho=0 vs rho=1 | same s but empirical zero_frac .5007 vs .4958 (finite-sample), same T/K | active union 7070 vs 3808; bytes 79.64 vs 42.89 MB | D 0.406; G 0.389 vs 0.232; build .086; totals .474 vs .317 | dense vs sparse | sparse rho0 (**+16.9% vs dense**) / dense rho1 (**misses win, +55.0% vs oracle with collection**) | correct both | zero-fraction threshold ignores token correlation/union |
| BF16 v2 T=4 K=7552 s=0.75 rho=.85 iid vs split-concentrated | active union 2414, per-token counts, zero_frac .7444, bytes 27,191,296 | Split-K imbalance 1.12 vs 3.13 | D 0.406; G 0.163 vs 0.407 (+build .086 → .249 vs .492) | sparse vs **dense** | sparse both → **+21.2% slower** concentrated | correct (dense concentrated) | Split-K concentration |
| BF16 v2 T=4 K=2432 s=0.85 rho=.85 split-concentrated | union 473, bytes 5,327,872, zero_frac .8534 | imbalance 5.14 vs ~1.18 | D 0.158; G 0.150+build .031=.181 | dense | sparse both | correct dense | same |
| MXFP4 v3 M=4 U=36 s=0.85 clean vs unsafe-escalated | zero_frac .85 unchanged | A 14188→86400, Ag 2580→2700, bytes 14.88→70.59 MB | D 0.542; G 0.219 vs 0.761 (+build .017 → .235 vs .778) | sparse vs **dense** | sparse both → **+43.3% slower** escalated | correct (dense, reason special_risk) | tiny/subnormal/NaN escalation |
| MXFP4 v3 M=4 U=36 zero_frac .99 force-all nonfinite weights | zero_frac .99 | forced A=86400, bytes=70.59 MB ≈ dense | D 0.542; G 0.761+build .017=.778 | dense | sparse → **+43.3% slower** | correct (dense) | force mask floor |
| MXFP4 v3/v4 rank2 K=2368 G=74, M=1/4 | — | held-out shape; bytes slightly below rank0 | predicted sparse wins at s≥0.5 for baseline route | sparse | sparse | sparse | no measured rank2 data |
| MXFP4 M=4 U=10 C=4 s=0.5/0.7 | zero_frac .5/.7 | active per expert 93.8%/76.0% (C=4 union), bytes 18.46/15.18 MB | D 0.311; G 0.331/0.293; build .052; totals .383/.345 | dense both (charged) at s=.5, dense charged / sparse kernel at s=.7 | sparse for both (zf≥.5) → misses charged arm | **dense both** (matches charged) | same zero fraction ≠ active union; build flips charged action at s=.7; zero threshold also over-selects sparse at .7 where sparse total .345 > dense .311 (+10.8% harm) |
| BF16 v2 T=2/T=3 s=0.6 rho=0, K=7552 (held-out shape) | T new, s=.6 | union 4835/5856, bytes 54.46/65.96 MB | D 0.388; G 0.265/0.312 + collect .075 = .340/.387 | sparse both (T2 charged win 12.4%; T3 marginal 0.2%) | sparse both | **dense both** → T2 regret .463/.340−1=**+36.2%**, T3 +19.6% | BR-D8 misses held-out T-shaped wins |
| BF16 v2 T=2/T=3 s=0.6 rho=1 K=7552 | same shape/s, shared tokens | union 3107/3055, bytes 35.00/34.41 MB | D 0.388; G 0.172+build .075=.247/.249 total | sparse | sparse | sparse | — |
| BF16 rank2 K=7424/K=2304 T=1/4 s=.75 | held-out shards | unmeasured shape | predictions sparse; K2304 build .027 vs dense .134 (+20% collection if dense) | — | — | sparse | no measured rank2 data |

BF16 replay/force risk was also tested structurally: nonfinite inputs/weights set
`force_any/replay_risk`, which BR-D8 charges as a dense-replay equivalent and routes
to explicit dense; a naive zero rule would skip regardless. Exact replay/replay-
counterexamples are in `test_rule.py` rather than a timing run.

## 8. Missing data register (isolated, with direction/bounds)

| Missing item | Why it matters | Direction / bound available here |
|---|---|---|
| Mask collection on dense-selected calls in real engine | Rule needs mask to decide → pays collection even when choosing dense | Measured standalone build: MXFP4 v1 .0246-.0455, v2 .051-.0714, v3/v4 .0123-.0176 ms; BF16 v2 .0282-.0863 ms; BF16 v1 builder included in sparse total, dense-side build unmeasured (3 incomplete charged legacy points). 21.13% worst harm floor on existing data. Decision-only cheaper collector unknown; sensitivity q=0–.05 ms reported. |
| Host launch gaps, device→host sync/readback for decision | Event timings measure kernel GPU intervals only, not launch/sync/CPU gaps | Borderline margins: v3 M=1 s=.5 charged margin 0.0060 ms (6 µs); old BF16 K=2432 T=4 s=.7 margin 0.0084 ms (8.4 µs); v1 M=1 s=.7 0.0099 ms; v2 M=1 s=.5 0.0443 ms. Any sync >6-10 µs flips these decisions from win to loss vs always-dense. Not measurable on host CPU here. |
| Mask decision CPU cost (engine) | L3 prototype Python 1.4–2.2 µs/call is not C++/Rust engine cost | Charge as parameter q; q=.015→max harm .544, q=.05→.602 on harmful point; no flip of the primary v1 failure. |
| Irregular masks GPU timings | Section 7 all L2; v2 class skew/unsafe/force/split/BF16 rho not measured | Direction shown by exact byte/feature changes and in-sample calibration; no L4 claim. Need measured parity + timing battery. |
| Special values timing / replay | Special inputs/weights only parity-tested (v4 verify) not timed | Replay can approach dense+build; rule conservatively charges dense equivalent. Force escalation A→K can erase sparsity (zero_frac .85/.99 with full bytes). |
| Shapes K=2368/G=74 (rank2), M=2/3, U≠10/36, BF16 K=7424/2304, T=2/3 | All rank2/held-out shape break-evens unmeasured | Frozen-fit extrapolation in Section 7; rank2 L2 only. Existing fit confounds M and U (M=1/U=10 vs M=4/U=36), so build-vs-M/U cannot be separated from data. |
| Full checkpoint / published kernel parity | No checkpoint supplied; no cross-version or published bit-parity log | Layout invertibility follows payload/scale byte count and supplied synthetic parity; published output equivalence and full-model greedy/sampled parity unknown. |
| Whole-step/full-model/cold-prefill/per-session speed | W2 kernel savings are not end-to-end speed | Exposure f and added overhead h unknown; formula 1/(1−f+f/s+h) not evaluated. No whole-step, no concurrent sessions, no TTFT/p99, no S=1/2/4/8. |
| Failure-path cost | Builder errors/unsupported conditions must fail explicit | No timing supplied; charged at least collection+decision+sync; rule returns FAILED/UNSUPPORTED with arm None; no silent fallback test passes. |
| Cleanup/allocation per call | Bench preallocates; real engine reuse might not hold | Peak packing table below separate; per-call alloc/zero/cleanup not measured. |
| Timing uncertainty | No CIs; only 10/12 reps, one gfx1151 | One mean-vs-median outlier (v4 M=1 s=.7: 1.5988 vs .7684 ms); anomalies at high sparsity unexplained; medians used. |

Peak packing (separate from recurring cost; from run headers/source formulas, not a
checkpoint measurement):
- MXFP4 v4 bench header: gpu_fixed=71,586,744 B, flush=67,108,864 B, host_reserve=
  8,388,608 B, total **147,084,216 B = 140.27 MiB**, limit 200 MiB. Runtime metadata for
  max U=40, G=75: masks 12,000 B + counts 2,560 B + glists 96,000 B + order 640 B ≈
  **111.2 KiB** scratch; offline v4 per-expert metadata force(4G=300)+safe(32G=2,400)+
  flag(1)=2,701 B/expert → 97.2 KB for 36-expert arena; full all-layer 36×512 experts
  would add ≈49.8 MB metadata if all resident (unmeasured, no checkpoint).
- BF16 v2 source formulas: device+host peak for K=7552, flush=64 MiB, S=16, T=4 ≈
 153,948,856 + 1,782,192 = **155.73 MB (148.5 MiB)**; for K=2432 ≈ 96,173,136 +
 1,679,152 = **97.85 MB (93.3 MiB)** (source asserts <300 MiB). Weight bytes unchanged
  (BF16 transpose copies bits; MXFP4 payload byte totals unchanged; v4 adds small
  offline metadata).
- Old BF16 v1 printed peaks: K=7552 device 221,653,448 + host 331,408 = 221,984,856 B
  (~211.7 MiB); K=2432 = 117,188,056 B (~111.8 MiB).
- Failure/cleanup buffers are preallocated in all benches; peak packing for full model
  with weights cannot be measured without checkpoint.

## 9. Negative controls and failures (all executed)

- `selftest` (core 7, ulimit -c 0 -f 16384): **9/9 PASS**, including
  determinism/feature-order independence, timing/unknown-field rejection, FAILED/
  UNSUPPORTED/explicit-error no-fallback, empty/full masks, geometry/unsafe/force/BF16
  split invariance, charged collection/decision accounting, model robust/risk, regret
  theorem + no-margin violation counterexample, MXFP4/BF16 arithmetic preconditions and
  naive-skip failures, measured decision cost, exact input replay (54+92 records).
- Expected-failure negative controls confirmed in `analyze` output:
  1. Universal zero-fraction threshold: fitted t=0.5 fails held-out v1 M=1 s=0.5
     (+51.95%) and v3 M=4 s=0.5 (+20.2%); free oracle still max regret +39.77%;
     charged oracle floor max harm +21.13%.
  2. Ignoring collection on dense-selected calls would report harm 0 for free oracle
     threshold, contradicted by charged +21.13%; dense-side collection is missing for
     3 legacy BF16 records (flagged incomplete, not scored).
  3. Ignoring geometry: v2 class skew and BF16 split concentration each produce the
     same zero_frac/active counts/bytes but a calibrated arm flip; zero rule picks
     sparse and is predicted +40.2% / +21.2% slower.
  4. Ignoring token correlation: BF16 T=4 s=.5 rho0 vs rho1 fixed zero fraction gives
     opposite arms; zero rule wrong both ways.
  5. Ignoring force/unsafe: v3 M=4 escalated/force-all zero_frac .85/.99 has full dense
     bytes and predicted +43.3% slower sparse; rule without flags crashes into it.
  6. Timing/leakage: passing timing fields is rejected; decisions identical with
     shuffled feature order; held-out data never used in fit constants or thresholds.
  7. Cross-version model extrapolation: frozen v2 model picks sparse on v1/v3 s=0.5
     held-out; fit error 75%, held-out error 85.5%; no bound survives.
  8. Arithmetic incompatibility: BF16 v1 sequential-K vs v2 Split-K differences are
     flagged and excluded from fit/model transfer; using old sparse/dense raw ratios
     would otherwise misstate costs (host copy/sync excluded; build in sparse).
- Failure paths preserved: `decide` returns FAILED with charged collection/decision for
  `builder_error`; no exception path switches sparse→dense silently.

## 10. Regret bound / worst user summary

| Regime | Worst user | Measurement | Harm vs always-dense | Regret vs oracle |
|---|---|---|---|---|
| Fit threshold t=0.5 / BR-D8 frozen | MXFP4 v1 M=1 U=10 s=0.5 | measured (held-out) | **+51.95%** (0.92277 vs 0.6073 ms) | **+51.95%** |
| Fit threshold / BR-D8 (collection-only dense) | BF16 v2 K=7552 T=4 s=0 | measured (held-out) | +21.13% (0.4915 vs 0.4058 ms) | +21.13% |
| Always-dense | MXFP4 v4 M=4 U=36 s=1 | measured (held-out) | 0% | **43.93×** (1.3753 vs 0.03061 ms) |
| Oracle threshold free (invalid collection-free) | MXFP4 v2 M=4 U=36 s=0.5 | measured (fit) | 0% | **+39.77%** (0.8959 vs 0.6410 ms) |
| Oracle threshold charged | BF16 v2 K=7552 T=4 s=0 / v2 M=4 s=0.5 | measured | **+21.13%** / +7.94% | +21.13% / **+50.86%** |
| Hindsight per-version geometry model charged (102 compatible records) | BF16 v2 K=7552 T=4 s=0 | measured | **+21.13%** | **+21.13%** |
| BR-D8 on held-out BF16 T=2 s=.6 rho=0 | K=7552 T=2 | L2 extrapolation | — | **+36.2%** (misses sparse win) |
| BR-D8 on v4 M=4 s=.7 nine-pair | K=2400 M4 | L2 simulation | — | **+26.5%** |
| Zero rule on v2 class-concentrated s=.75 | M=1 U=10 | L2 simulation | **+40.2%** | +40.2% |
| Zero rule on BF16 split-concentrated K=7552 | T=4 s=.75 | L2 simulation | **+21.2%** | +21.2% |
| Zero rule on unsafe/force v3 M=4 | s=.85 / .99 | L2 simulation | **+43.3%** | +43.3% |

## 11. Evidence levels and handoff (coordinator E/D)

- Evidence levels: **L1 math** (regret theorem, break-even boundaries); **L2
  simulation** (structural masks, held-out shapes, in-sample version calibration,
  uncertainty bands); **L3 host** (rule code, tests, input replay, sensitivity,
  collection/decision accounting). **No L4 hardware, L5 full model, L6 sustained
  lossless improvement, or L7 cross-architecture claim.** No measured GPU result was
  produced in this session; all device timings are quoted from supplied runs.
- Required handoff to coordinator, D (hardware) and E (portability):
  1. **Retain always-dense default.** Do not integrate or enable sparse W2 (either
     family) from this study. No commit/deploy/approval.
  2. **Next hardware measurement (D, gfx1151, pre-registered):** measure with strict
     parity gate and compatible controls: (a) decision-only collector and host
     readback/sync/launch gap (the ≥6-10 µs margin flips are the blocker); (b) wave/
     pair skew masks for v2/v3/v4 and Split-K concentrated BF16 masks; (c) BF16
     T=2/3/4 rho sweep at s=.4-.75; (d) unsafe/tiny/subnormal/NaN escalation and
     nonfinite force-mask cases; (e) rank2 K=2368/7424/2304 and M=2/3/U=10-40;
     (f) failure path and cleanup/buffer-reuse costs; (g) W1-fused mask collection
     incremental cost (not free; W1 bench has 5/8 FAILs). Keep fit/holdout split
     identical; freeze constants before test; no timing in decision inputs.
  3. **Next engineering (E):** implement any future rule in compiled host code with
     strict observable-schema parsing, explicit FAILED/UNSUPPORTED statuses, frozen
     per-architecture calibration, imbalance/wave-mask features only where the kernel
     mapping is declared, and no silent fallback. Treat BF16 v1/v2 arithmetic as
     separate contracts; require published-kernel bit parity and full-checkpoint layout
     inverse tests before qualification.
  4. **Qualification gate (not met):** need measured held-out no-harm and bounded
     regret with collection+decision+sync charged, plus whole-step/full-model/cold-
     prefill and per-session slowest-stream/p99 measurements with native weights and
     guard active. Until then, every rule in this report has a worse worst user than
     always-dense on existing data (except free-collection oracle threshold, which is
     physically invalid because mask collection is not free and still has 39.8%
     regret).
- Retention/fallback experiment: keep opt-in only; log decision record; on any
  builder/validation failure return explicit error, never silent sparse→dense. Rollback
  = remove opt-in rule; weights/layouts unchanged.

## 12. Reproduce, artifacts, checksums

Command (core 7, limits inside script; `$INPUT_DIR` = assigned neurons input dir):
```sh
INPUT_DIR=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/neurons \
  taskset -c 7 sh work/d149/run.sh
```
Script sets `ulimit -c 0`, `ulimit -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, runs
`verify` → `selftest` → `analyze`, writes `results/run.log`, deterministic
`results/analysis.json` (1.59 MB), and wall-clock `results/decision_cost.json`,
exits 0 (`D149_RUN_OK`).

Artifacts in `work/d149/`:
- `PLAN.md` (pre-registered plan before implementation)
- `w2_break_even.py` (stdlib-only rule, parser, exact mask generators, cost/feature
  simulator, policy evaluator, theorem verification)
- `test_rule.py` (9 host synthetic/input tests)
- `run.sh` (reproducible pinned single-core command)
- `results/analysis.json`, `results/decision_cost.json`, `results/run.log`
- `REPORT.md`, `checksums.sha256`

Input integrity: manifest pin verified `d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59`;
59 assigned non-prior files matched; 5 prior entries skipped (never opened).

Known limitations/failures left explicit: no GPU; no full checkpoint; no published
parity; no measured irregular masks; no host sync/launch/cleanup/failure timings; no
whole-model evaluation; v2/v3/v4 high-sparsity anomalies unexplained; BF16 v1/v2
arithmetic incompatible; fit split confounds M and U; decision prototype Python cost
only; empirical results are on one gfx1151 device with 10/12 reps and no confidence
intervals.
