# D162 | V sampled rejection/correction vs V target-only

Private development research. Lane F01 correctness/implementation. Work only in `work/d162`.
Nothing committed, no input edited, no hardware/HIP/network/service/agent used. Evidence
levels: **L1** ideal arithmetic, **L2** host kernel-order simulation, **L3** compiled V host
functions in a source-bound host harness. No L4/L5, no model weights, prompts or speed claim.

## Decision

Two different answers, separated:

1. **Filtered dense/sparse path: distribution matches target-only; the difference is RNG
   replay/coupling only.** Rejection mass, residual mass, correction law, bonus law and
   sparse-Q law agree with target-only within double rounding (`max_err <= 1.11e-16`,
   residual identity `5e-17`). One-hot verification reproduces target-only seeded tokens
   `60/60`. Dense filtered verification differs from target-only only by (a) a different
   seed formula and (b) token-ID-order vs top-score-order CDF, which flips `45/64` tokens
   for the same seed while leaving the law unchanged. Do not relabel this as a law defect.
2. **Unfiltered sharded path: a real finite-precision acceptance/correction defect exists,
   independent of the prior d106/v03 floor fix.** `q_d` (spec.cpp 171–175) and `p_d`
   (forward.cpp 2504–2508) exponentiate the **double product** of raw logit and FP32
   `inv_t`, while the stats and residual kernels use the **FP32 product**. This creates:
   * a hard protocol failure: `q_d > 1` is rejected as `HM_ENGINE_E_PROTOCOL` while V
     target-only emits the dominant token (`8/8` seeds);
   * a distribution/correction-mass mismatch: rejection mass from acceptance differs from
     the residual-kernel mass by `2.38e-6`, output-law TV vs the target-only FP32-scaled
     law is `2.357e-6` (`temp=0.3`, logits `39.4/39.3`).
   The smallest candidate fix is two expressions in `candidate.patch`: exponentiate the
   **FP32 product** (`float(logit * inv_t)`) before narrowing to double. It yields
   `q_d = 1.0` (status `OK`), raises no new sync/allocation/launch, and reduces the S2
   TV to `8.272e-9` (285x) and mass error to `1.78e-8` (134x). It applies cleanly to V,
   `pinned/v03/candidate` and `pinned/d106/candidate` (patch dry-run, no fuzz).

No bug was found in accepted-prefix rollback: `38` cases (all rejection positions,
accepted-EOS positions, budget cuts and full bonus for K=1..4) satisfy
`valid_rows == emitted_tokens` and the expected next anchor position `p0 + valid_rows`.

## Smallest differences and traces

Fixture logits/prefix are synthetic and held constant per row. All numbers below are in
`observed.txt`.

| Checkpoint | Observed |
|---|---|
| Draw counter | `target_filtered`: 1 uniform/position; `one_hot`: 1/row; `dense_filtered`: 1 accept, 2 reject, 1 bonus. Dense trace: draws `1,1,1` (accept,accept,bonus); dense rejection trace: `u=0.7318535`, `draws=2`, `u_res=0.5088876`, correction token `3`, `valid_rows=1`. Sharded trace: draft `1`, row-0 reject `2`, bonus `1`. |
| Seed/step coupling | Same `(seed=17, step=3, seq=7, emit=2)`: target `filtered_rng` u `0.0537721422`; verify seed `mix64(... ^ 0xD1B54A32D192ED03)` u `0.6105144551`. Not a law difference. |
| Top ordering | Same law, same seed: `sample_logits` (key-desc/id-asc order) vs `sample_distribution` (token-ID order) differs `45/64` positions. Dense trace emits `3,1,1` vs target-only filtered `1,1,1`. |
| Correction mass (filtered) | `reject_mass=0.2180217786401305`, `residual_mass=0.21802177864013045`; sparse-Q output law max error `<1e-12`. |
| Bonus (filtered) | Bonus row consumes one uniform and samples P via `sample_distribution`; same law as target-only, ID-order coupling difference only. |
| Sharded q_d/p_d failure | Compact fixture `temp=0.01, logit=0.1 @7, rest=-1`: FP32 product `10`, double product `10.000000149`, `q_d=1.000000149`, `p_d=1.000000149`, V status `PROTOCOL`, target-only Gumbel emits token 7 `8/8`. Representative fixture `temp=0.6, logit=20 @1, rest=-1000`: `q_d=p_d=1.00000047684`, same split. Fix: `q_d=p_d=1.0`, status `OK`. |
| Sharded correction mass | `reject_v=0.582571326632`, residual kernel mass `0.582568943501`, `diff=2.38e-6`; fix `diff=1.78e-8`. |
| Sharded next-token law | Target-only underlying FP32-scaled softmax `{0.5825689696, 0.4174310304}`; V output `{0.5825713266, 0.4174286734}`, TV `2.357e-6`; fix output `{0.5825689613, 0.4174310387}`, TV `8.272e-9`. |
| Prior finite-floor exclusion | With the `pinned/v03` / `pinned/d106` floor owner variant, S2 TV is `2.3695e-6` (essentially unchanged); with the fix it is `4.168e-9`. Boundary trace at `u=nextafter(0.5,0)`: V nearest `tok=2`, floor variant `tok=0`; this is the prior floor coupling, orthogonal to the new fix. |
| Accepted prefix rollback | `38/38` cases: `spec_valid_rows(count, emitted) == emitted`, kept rows are anchor + accepted drafts, next position advances by `valid_rows`; EOS/accepted/budget-cut cases match. |

## Candidate patch and negative controls

`candidate.patch` is the only source change (2 expressions):
* `runtime/src/spec.cpp:171-175`: `std::exp(double(float(out_logits[k] * inv_t[k])) - double(globals[k].max_v)) / globals[k].sum_v`
* `runtime/src/forward.cpp:2504-2508`: `std::exp(double(float(ps.draft_logit * qr.inv_t_p)) - double(ps.max_v)) / ps.sum_v`

It is orthogonal to greedy IDs, one-hot target sampling, filtered double distribution,
`select_sharded_owner` floor/validation and native precision; it changes only the exponent
basis to match the FP32-scaled stats/kernels/target-only Gumbel. No new allocation, sync,
launch, lock or logging; one float multiply and one widen per draft row.

Negative controls are built into the harness and fail at named checks (run.sh expects
nonzero exit):
* `mutate_accept` (multiply acceptance p by 1.01 in the filtered law): fails filtered
  law/mass check at `d162.cpp:429`.
* `mutate_residual` (remove clamp from residual): fails `ZR > 0` at `d162.cpp:409`.
* `mutate_fix` (revert the 2-line fix formula): fails `qd_fix > 1` at `d162.cpp:664`.
In addition, run.sh applies `candidate.patch` with `patch --dry-run --fuzz=0` to V, v03
and d106 copies and checks the applied lines; all three pass.

## Hypothesis vs rival

**H:** V's speculative sampled rejection/correction has a finite-precision acceptance vs
kernel-weights inconsistency beyond the seeded RNG coupling and beyond the d106/v03 floor
witness. **Rival:** every observed difference is only RNG coupling or the already-known
floor/float-sum collapse. Rival is refuted for the filtered path (no law difference) but
holds for the sharded path only if one ignores the `q_d>1` protocol failure and the
`2.38e-6` mass mismatch, which persist with the floor fix applied.

## Conditions and counterargument

This is correctness only. No phase fraction, elapsed time, launch/sync count, hardware
memory or throughput is measured, so no speed claim is made and no 3x condition is
asserted. Counterargument: the fix still uses `std::exp` in double on a widened FP32
exponent; residual kernels use `expf` and FP32 block sums, so tiny rounding remains (TV
`8.27e-9`). Extreme scaled-logit underflow near `-745` can still make `q_d=0` under the
existing protocol guard; that boundary predates this change and is not made worse for
normal scaled ranges. Host kernel models mirror source operation order but are not a HIP
device execution.

## Reproduction, checksums, files

```sh
cd work/d162
./run.sh > observed.txt
```

`run.sh` verifies `inputs.sha256` before/after, serializes build/run on core 1 under the
cycle lock, compiles with GCC 16.2.1 and Clang 23.1.8, requires byte-identical output,
runs all three expected negative-control failures, and cleans its temp build directory.
Observed output is `observed.txt`.

SHA-256:
```
40cf0c5f28ea4f9d9f1c6d6a3e8938371ff1cf4490f0a07a45636009946aa7a0  PLAN.md
22b21f0c28de7c169c0ae83ed03406c316b25fbcbb7513ee72f86aa8e8b2cdaf  d162.cpp
84dcedd4dd4d54f4ece483baff004801d4bfa01785f8c76ec70b87e9b2b26168  run.sh
94b6b58cd6e114ef263ad0231a43c2a1a822ec339b2a96747f827b638ae9f1d8  candidate.patch
df5b774d309c2dae7a2d5f36a9227c1d66198205bbe5bb40db12d9645216fb5c  inputs.sha256
9b876be7b02d4589a8fad83c3bd55e86cdb070a29936e411e370e0107777c153  observed.txt
```
`manifest.sha256` records the final artifact set.

Source binding (read-only V = `reference-v8/kernels`; compiled excerpts):
* `runtime_internal.hpp`: `Rng`, `gumbel_noise`, `spec_unfiltered`, `spec_inv_temp`,
  `verify_one_hot`, `spec_valid_rows`, `ShardedSoftmaxGlobal`.
* `math.cpp` 19–22, 191–204, 206–336, 428–672, 674–687: `split32_extents`, `Rng`,
  `sample_logits`, `build_distribution`, `sample_distribution` (serial `exact_exp_into`).
* `forward.cpp` 496–506: `mix64`, `filtered_rng`; 2498–2512, 3139–3201 inspected for p_d /
  dense verify logic.
* `collectives.cpp` 928–978: `combine_sharded_softmax_stats`, `select_sharded_owner`.
* `spec.cpp` 24, 188–200: `spec_greedy`, `spec_verify_mode`.
* `runtime_ops.hip` 1667–1716, 1758–1798, 1800–1872, 1874–1891, 1893–1970 modeled as
  host kernel-order simulations.
* `pinned/v03/candidate.patch`, `pinned/d106/candidate.patch` used only for floor
  comparator and patch-composition dry-run.

## Next named consumer

Coordinator F (compare-v1 decision/count interface; F1 comparison intake A117/mf1), for
authorized independent paired review. This artifact does not self-approve; no messages sent.
