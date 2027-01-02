# LD-OMP02: Machine-Checked Lean 4 Spec Proofs

**Evidence label:** L1 (compiler execution and axiom audit observed in this session).
**Date:** 2026-12-30.
**Deliverables:** `work/ld-omp02-lean4-spec-proofs/HaloMeshSpecProofs.lean` and this report.
**Source SHA-256:** `b7ee735e4efa52690928313d476216b301a633b46def417e32aec84620867bf9`.

## Verification Command and Environment

Lean 4.36.0 with the prebuilt Mathlib v4.36.0 cache was used. Running the wrapper from the worktree selected the default Lean 4.37.1 binary and rejected the v4.36.0 `.olean` headers, so the check runs from the Mathlib workspace so `lake env` selects the cached v4.36.0 toolchain:

```bash
( cd "$MATHLIB_DIR" && taskset -c 9 lake env lean \
  "$OLDPWD/work/ld-omp02-lean4-spec-proofs/HaloMeshSpecProofs.lean" )
```

Observed toolchain version:

```text
Lean (version 4.36.0, x86_64-unknown-linux-gnu, commit 611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9, Release)
```

Result: exit code `0`, zero warnings, zero errors, zero `sorry`, zero `admit`, and no `axiom` declarations in the source. The file is 678 lines. Every proof was checked after the last edit.

## Theorem Guide

### Theorem 1: Exact linear speculative rejection sampling

Definitions in the `FiniteDistributions` section:

- `IsDistribution p` means `p : V → ℝ`, pointwise nonnegative on the finite vocabulary `V`, and `∑ x, p x = 1`.
- `acceptProb p q x = min 1 (p x / q x)`. Real division is total in Lean: `q x = 0` gives `p x / 0 = 0`, so `acceptProb` is `0` when the proposer cannot emit `x`.
- `residualMass p q = ∑ x, max 0 (p x - q x)`.
- `residualDist p q` is normalized `max 0 (p x - q x) / residualMass p q` when the residual mass is non-zero, with `p` as an unused fallback when the rejection probability is zero.
- `committedDist p q x = q x * acceptProb p q x + (1 - ∑ y, q y * acceptProb p q y) * residualDist p q x`.

Machine-checked steps:

1. `mul_acceptProb_eq_min` proves the accepted mass at `x` is exactly `min (q x) (p x)`.
2. `one_sub_acceptMass_eq_residualMass` proves the rejection probability `1 - ∑ y, q y * acceptProb p q y` is exactly `residualMass p q`.
3. `single_step_residual_form` proves the residual algebra: `min (q x) (p x) + residualMass p q * residualDist p q x = p x`, including the `residualMass = 0` case where all residual weights vanish.
4. `theorem1_single_step` proves `committedDist p q x = p x` for every `x`, for any distributions `p` and `q`. The proof puts no relation between `p` and `q` beyond both being distributions, so it covers decoupled private proposers, Track 4 `G+P` proposers, and arbitrary calibration.
5. `seqProbAux` and `seqProb` define sequential joint probability under prefix-conditioned kernels. `theorem1_multi_step` proves by induction over the token list, for every prefix-conditioned target family `p` and drafter family `q` with each conditional a distribution:

```text
seqProb (fun pref => committedDist (p pref) (q pref)) xs = seqProb p xs
```

for every finite sequence `xs` and every horizon. The right side is the exact autoregressive joint target distribution `P(x_1, ..., x_t)`. Therefore the exact single-step kernel composes to the exact joint target sequence distribution at every step count.

### Theorem 2: Exact depth-1 sibling tree / sequential residual verification

`treeResidualOutput p qs` takes the current target distribution `p` and an ordered list of sibling proposal distributions `qs = [q_1, ..., q_m]`:

- Zero siblings: sample `p` directly.
- Head sibling `q`: accept `x` with mass `min (q x) (p x)`; on rejection with probability `residualMass p q`, continue on the normalized residual target `residualDist p q` with the remaining siblings.
- This is exactly the sequential residual update `p_0 = p`, `p_{j+1} = normalize(max(0, p_j - q_j))`, with final sampling from the residual after the last rejection.

`theorem2_tree_residual_exact` proves by induction on `qs` that `treeResidualOutput p qs = p` for every list of distribution proposals, including any branch count `m`, any proposal calibration, and any proposal ordering. A without-replacement sibling proposal conditional on previously selected tokens is one such distribution, so the same theorem covers that construction. When a rejection probability is zero, the fallback in `residualDist` is multiplied by zero and cannot affect the output.

### Theorem 3: Greedy argmax equivalence, tie-breaking invariant, and ReLU² zero-tile skipping

#### Greedy SPEC=0 vs SPEC=1

Model:

- `IsMaxSelector sel` means `sel p` is a target-argmax token under deterministic tie-breaking.
- `greedyStep` computes the baseline greedy token `g = sel (target s)` and advances the state.
- `greedyVerify` implements greedy verification: accept the draft iff `draft s = g`, otherwise commit `g`.
- `greedyVerify_eq_argmax` proves the committed token is `sel (target s)` whether the draft is accepted or rejected.
- `theorem3_greedy_equiv` proves the exact sufficient condition: when baseline `sel0` and speculative verifier `sel1` use the same target distributions and state transitions, and agree on every target distribution (`sel1 (target s) = sel0 (target s)`), then for every draft proposal strategy, initial state, and horizon `n`, the full committed token sequence is identical between SPEC=0 and SPEC=1. The draft strategy is arbitrary because both accept and reject branches commit the target argmax.
- `theorem3_greedy_equiv_unique` proves the tie-breaking invariant: if every visited target distribution has a strict unique maximizer, any two argmax selectors agree, so tie-breaking cannot cause divergence.
- `theorem3_tiebreak_can_differ` machine-checks the boundary: on a tied target distribution over `Bool`, two valid max selectors (`true` vs `false` tie picks) produce different tokens. Identical tie-breaking, or a unique maximizer, is therefore the exact guard for greedy equivalence.

#### ReLU² zero-tile skipping

- `relu2 x = (max x 0)^2`.
- `relu2_eq_zero_iff` proves `relu2 x = 0 ↔ x ≤ 0` over ℝ.
- `mul_eq_zero_of_h_eq_zero` proves the requested real implication `h = 0 → w * h = 0`.
- `theorem3_relu2_zero_tile_exact` proves for any finite tile `Finset ι`, real weights `w`, and pre-activations `z`, if every tile entry has `z k ≤ 0` then `∑ k ∈ tile, w k * relu2 (z k) = 0`. This is the exact real arithmetic condition for skipping a zero ReLU² tile.

#### IEEE-754 boundary guard

The source includes a small machine-checked value-class model `IEEEVal` (`finite`, `inf`, `nan`) and multiplication with the IEEE boundary rules, not a full rounding or signed-zero model:

- `ieee_zero_mul_inf_is_nan`: `0 * Inf = NaN`.
- `ieee_zero_mul_nan_is_nan`: `0 * NaN = NaN`.
- `ieee_inf_mul_zero_is_nan`: `Inf * 0 = NaN`.
- `theorem3_ieee_tile_skip_exact`: if every weight in the tile is finite and every activation is exactly zero, every product is finite zero, so skipping the tile matches the IEEE value class.
- `theorem3_ieee_guard`: without the finite-weight premise, `Inf * 0` is `NaN` and skipping it as zero would silently drop a NaN.

Required HIP kernel guard: skip a ReLU² zero tile only when every `h_k` is established exactly zero (not NaN) and every weight `w_{nk}` in the skipped tile is finite. With validated finite model weights, this is a load-time or configuration invariant; if weights can ever be non-finite, the kernel must test finiteness before skipping or compute the product normally so NaN propagates. Adding a finite zero to a finite or non-finite accumulator does not change the value class, so the weight finiteness check is the boundary condition.

### Theorem 4: Cross-stream scheduling equivalence and formal triage law

Model in `CrossStreamScheduling`:

- `PureStep S A B = S → A → S × B` is a deterministic per-request transition that reads only the local request state and input.
- `localRun` executes one request serially on its input list and records emitted outputs.
- A global schedule is a list of `(request, input)` events. `runScheduleAux` updates only the addressed request's state with the same pure step and records the emitted output per event.
- `projectInputs r σ` and `projectOutputs r ...` extract request `r`'s input and output traces.

Machine-checked results:

- `runScheduleAux_project` proves by induction over the schedule that every request's global final state and emitted output trace equal its local serial run on its projected inputs.
- `theorem4_schedule_equivalence` proves that for two non-conflicting schedules with the same input projection for request `r` (for example serial `S=1` and batched/interleaved `S=8`), the final state and output trace for `r` are identical.
- `theorem4_schedule_equivalence_all` extends this to all requests simultaneously when every request has the same projection.
- `theorem4_divergence_triage` proves the trace contrapositive: two different observed output traces for the same initial state and input list cannot both be generated by one pure per-request step function.
- `IsPureStepFamily F` means a context-indexed transition family `F : Ctx → S → A → S × B` is independent of batch/cohort context, so all contexts implement one pure step `f`.
- `theorem4_divergence_implies_context_dependence` proves: if the same request and input projection produce different greedy outputs in two contexts (for example `S=1` vs `S=8`), then `¬ IsPureStepFamily F`. Equivalently, the effective transition depends on batch or cross-stream context.

Triage law for Dept J: an observed greedy divergence between `S=1` and `S=8` on the same request inputs rules out a pure, context-independent per-request transition. For a deterministic implementation the context dependence must come from one of two channels:

1. **Non-associative finite-precision reduction order:** the same mathematical dot product or softmax logits are summed in a different order for different batch/cohort layouts, changing the floating-point result and possibly the argmax.
2. **Impure cross-step or cross-stream state coupling:** the effective step reads or writes state outside the request's own local state, such as shared KV cache, shared RNG state, global workspace buffers, or another stream's state.

Both channels are instances of context dependence forbidden by `IsPureStepFamily`; therefore either channel can explain divergence and no pure implementation can.

## Compiler Output

The following is the exact output of the final compile command above, including all `#print axioms` lines:

```text
'HaloMeshSpecProofs.theorem1_single_step' depends on axioms: [propext, Classical.choice, Quot.sound]
'HaloMeshSpecProofs.theorem1_multi_step' depends on axioms: [propext, Classical.choice, Quot.sound]
'HaloMeshSpecProofs.theorem2_tree_residual_exact' depends on axioms: [propext, Classical.choice, Quot.sound]
'HaloMeshSpecProofs.theorem3_greedy_equiv' depends on axioms: [propext, Classical.choice, Quot.sound]
'HaloMeshSpecProofs.theorem3_greedy_equiv_unique' depends on axioms: [propext, Classical.choice, Quot.sound]
'HaloMeshSpecProofs.theorem3_tiebreak_can_differ' depends on axioms: [propext, Classical.choice, Quot.sound]
'HaloMeshSpecProofs.theorem3_relu2_zero_tile_exact' depends on axioms: [propext, Classical.choice, Quot.sound]
'HaloMeshSpecProofs.theorem3_ieee_tile_skip_exact' depends on axioms: [propext, Classical.choice, Quot.sound]
'HaloMeshSpecProofs.theorem3_ieee_guard' depends on axioms: [propext, Classical.choice, Quot.sound]
'HaloMeshSpecProofs.theorem4_schedule_equivalence' depends on axioms: [propext]
'HaloMeshSpecProofs.theorem4_schedule_equivalence_all' depends on axioms: [propext]
'HaloMeshSpecProofs.theorem4_divergence_triage' does not depend on any axioms
'HaloMeshSpecProofs.theorem4_divergence_implies_context_dependence' depends on axioms: [propext, Quot.sound]
```

## Axiom Audit

Only standard Lean axioms appear across the theorem set: `propext`, `Classical.choice`, and `Quot.sound`. There is no `sorryAx`, no `admit`, and no user-defined axiom. Several theorems use only a subset of the standard axioms, and `theorem4_divergence_triage` uses none.

## Containment and Cleanup

- No tracked repository files were modified or created.
- No global configs or skills were edited.
- No `ssh`, `scp`, `hipcc`, `cargo`, GPU commands, or `hw-runs/` operations were run.
- All Lean compiler invocations were pinned with `taskset -c 9`.
- Temporary compile logs in `/tmp` were removed before completion.
- Only the two requested deliverables remain under `work/ld-omp02-lean4-spec-proofs/`.
