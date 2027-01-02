import Mathlib.Tactic

/-!
# HaloMesh Speculative Decoding Formal Proofs (LD-OMP02)

Machine-checked Lean 4 proofs for exact speculative sampling, multi-branch
residual verification, greedy/ReLU² exactness boundaries, and cross-stream
scheduling equivalence.

Theorems:
* `theorem1_single_step`, `theorem1_multi_step`: exact linear speculative
  rejection sampling (single token and K-step joint distribution).
* `theorem2_tree_residual_exact`: exact depth-1 sibling verification by
  sequential residual acceptance for any number of branches and any
  proposal calibration.
* `theorem3_greedy_equiv`, `theorem3_greedy_equiv_unique`,
  `theorem3_tiebreak_can_differ`: exact greedy argmax verification
  equivalence and the tie-breaking invariant.
* `theorem3_relu2_zero_tile_exact`, `theorem3_ieee_guard`: ReLU² zero-tile
  skipping over ℝ and the IEEE-754 non-finite product boundary.
* `theorem4_schedule_equivalence`, `theorem4_divergence_implies_context_dependence`:
  schedule independence for pure request transitions and the formal triage
  law for observed greedy divergence.
-/

open scoped BigOperators

namespace HaloMeshSpecProofs

/-! ## 0. Finite probability distributions -/

section FiniteDistributions

variable {V : Type*} [Fintype V]

/-- A finitely supported probability distribution on the finite vocabulary `V`. -/
def IsDistribution (p : V → ℝ) : Prop :=
  (∀ x, 0 ≤ p x) ∧ (∑ x, p x) = 1

/-- Positive part of a real number. -/
noncomputable def posPart (a : ℝ) : ℝ := max 0 a

/-- Total residual mass `Z(p,q) = Σ_x max(0, p(x) - q(x))`. -/
noncomputable def residualMass (p q : V → ℝ) : ℝ :=
  ∑ x, max 0 (p x - q x)

lemma residualMass_nonneg (p q : V → ℝ) : 0 ≤ residualMass p q := by
  unfold residualMass
  exact Finset.sum_nonneg (fun x _ => le_max_left 0 (p x - q x))

/-- Acceptance probability `alpha(x) = min(1, p(x) / q(x))`.
Lean's real division is total, so `q(x) = 0` yields `p(x) / 0 = 0` and
`alpha(x) = 0`, matching a proposer that never emits `x`. -/
noncomputable def acceptProb (p q : V → ℝ) (x : V) : ℝ :=
  min 1 (p x / q x)

lemma acceptProb_mem_unit {p q : V → ℝ} (hp : IsDistribution p)
    (hq : IsDistribution q) (x : V) :
    0 ≤ acceptProb p q x ∧ acceptProb p q x ≤ 1 := by
  constructor
  · unfold acceptProb
    exact le_min zero_le_one (div_nonneg (hp.1 x) (hq.1 x))
  · unfold acceptProb
    exact min_le_left 1 _

omit [Fintype V] in
/-- The acceptance mass at token `x` is `min(q(x), p(x))`. -/
lemma mul_acceptProb_eq_min {p q : V → ℝ}
    (hp : ∀ x, 0 ≤ p x) (hq : ∀ x, 0 ≤ q x) (x : V) :
    q x * acceptProb p q x = min (q x) (p x) := by
  unfold acceptProb
  by_cases hq0 : q x = 0
  · rw [hq0]
    have hp0 : min 0 (p x) = 0 := min_eq_left (hp x)
    rw [hp0]
    simp
  · have hqpos : 0 < q x :=
      lt_of_le_of_ne (hq x) (fun h => hq0 h.symm)
    by_cases hpq : p x ≤ q x
    · have hdivle : p x / q x ≤ 1 := (div_le_one hqpos).mpr hpq
      have hmin1 : min 1 (p x / q x) = p x / q x := min_eq_right hdivle
      have hmin2 : min (q x) (p x) = p x := min_eq_right hpq
      rw [hmin1, hmin2, mul_div_cancel₀ (p x) hq0]
    · have hqlt : q x < p x := lt_of_not_ge hpq
      have honele : 1 ≤ p x / q x := (one_le_div hqpos).mpr (le_of_lt hqlt)
      have hmin1 : min 1 (p x / q x) = 1 := min_eq_left honele
      have hmin2 : min (q x) (p x) = q x := min_eq_left (le_of_lt hqlt)
      rw [hmin1, hmin2, mul_one]

lemma min_add_posPart_sub (a b : ℝ) : min a b + max 0 (a - b) = a := by
  by_cases h : a ≤ b
  · rw [min_eq_left h, max_eq_left (by linarith : a - b ≤ 0)]
    ring
  · have hba : b ≤ a := le_of_not_ge h
    rw [min_eq_right hba, max_eq_right (by linarith : (0 : ℝ) ≤ a - b)]
    ring

lemma acceptMass_add_residualMass {p q : V → ℝ} (hp : IsDistribution p) :
    (∑ x, min (q x) (p x)) + residualMass p q = 1 := by
  unfold residualMass
  rw [← Finset.sum_add_distrib]
  calc
    ∑ x, (min (q x) (p x) + max 0 (p x - q x)) = ∑ x, p x := by
      apply Finset.sum_congr rfl
      intro x _
      rw [min_comm]
      exact min_add_posPart_sub (p x) (q x)
    _ = 1 := hp.2

/-- Normalized residual distribution `r(x) = max(0, p(x)-q(x)) / Z`.
When `Z = 0` the rejection branch has probability zero, so the fallback `p`
is never sampled; it is chosen only to keep this a total distribution. -/
noncomputable def residualDist (p q : V → ℝ) : V → ℝ :=
  if residualMass p q = 0 then p
  else fun x => max 0 (p x - q x) / residualMass p q

lemma residualDist_nonneg {p q : V → ℝ} (hp : IsDistribution p) (x : V) :
    0 ≤ residualDist p q x := by
  unfold residualDist
  by_cases hZ : residualMass p q = 0
  · rw [ite_eq_left hZ]
    exact hp.1 x
  · rw [ite_eq_right hZ]
    have hZpos : 0 < residualMass p q :=
      lt_of_le_of_ne (residualMass_nonneg p q) (Ne.symm hZ)
    exact div_nonneg (le_max_left 0 (p x - q x)) (le_of_lt hZpos)

lemma residualDist_isDistribution {p q : V → ℝ} (hp : IsDistribution p) :
    IsDistribution (residualDist p q) := by
  constructor
  · intro x
    exact residualDist_nonneg hp x
  · unfold residualDist
    by_cases hZ : residualMass p q = 0
    · rw [ite_eq_left hZ]
      exact hp.2
    · rw [ite_eq_right hZ]
      rw [← Finset.sum_div]
      have hsum : (∑ x, max 0 (p x - q x)) = residualMass p q := rfl
      rw [hsum, div_self hZ]

lemma acceptMass_eq {p q : V → ℝ} (hp : IsDistribution p)
    (hq : IsDistribution q) :
    (∑ y, q y * acceptProb p q y) = ∑ y, min (q y) (p y) := by
  apply Finset.sum_congr rfl
  intro y _
  exact mul_acceptProb_eq_min hp.1 hq.1 y

lemma one_sub_acceptMass_eq_residualMass {p q : V → ℝ}
    (hp : IsDistribution p) (hq : IsDistribution q) :
    1 - (∑ y, q y * acceptProb p q y) = residualMass p q := by
  rw [acceptMass_eq hp hq]
  have hsum := acceptMass_add_residualMass (p := p) (q := q) hp
  linarith

/-- Distribution of the committed token in one speculative step:
accept with `alpha`, otherwise sample the normalized residual. -/
noncomputable def committedDist (p q : V → ℝ) : V → ℝ :=
  fun x => q x * acceptProb p q x
           + (1 - (∑ y, q y * acceptProb p q y)) * residualDist p q x

/-- Algebra of one rejection-sampling step with residual fallback. -/
lemma single_step_residual_form {p q : V → ℝ} (x : V) :
    min (q x) (p x) + residualMass p q * residualDist p q x = p x := by
  unfold residualDist
  by_cases hZ : residualMass p q = 0
  · rw [ite_eq_left hZ]
    have hsum0 : (∑ y, max 0 (p y - q y)) = 0 := hZ
    have hall := (Finset.sum_eq_zero_iff_of_nonneg
      (s := (Finset.univ : Finset V))
      (f := fun y => max 0 (p y - q y))
      (fun y _ => le_max_left 0 (p y - q y))).mp hsum0
    have hx0 : max 0 (p x - q x) = 0 := hall x (Finset.mem_univ x)
    have hpq : p x ≤ q x := by
      have hle : p x - q x ≤ max 0 (p x - q x) := le_max_right 0 _
      linarith
    rw [hZ, zero_mul, add_zero, min_eq_right hpq]
  · rw [ite_eq_right hZ]
    rw [mul_div_cancel₀ (max 0 (p x - q x)) hZ]
    rw [min_comm]
    exact min_add_posPart_sub (p x) (q x)

/-- **Theorem 1 (single step):** exact speculative rejection sampling. -/
theorem theorem1_single_step {p q : V → ℝ}
    (hp : IsDistribution p) (hq : IsDistribution q) (x : V) :
    committedDist p q x = p x := by
  unfold committedDist
  rw [mul_acceptProb_eq_min hp.1 hq.1 x,
    one_sub_acceptMass_eq_residualMass hp hq]
  exact single_step_residual_form x

lemma committedDist_isDistribution {p q : V → ℝ}
    (hp : IsDistribution p) (hq : IsDistribution q) :
    IsDistribution (committedDist p q) := by
  constructor
  · intro x
    rw [theorem1_single_step hp hq x]
    exact hp.1 x
  · have hfun : committedDist p q = p :=
      funext (theorem1_single_step hp hq)
    rw [hfun]
    exact hp.2

/-! ### Multi-step exact joint distribution -/

/-- Sequential joint probability of a token list under a prefix-conditioned
kernel `κ`. Prefix accumulates in chronological order. -/
def seqProbAux (κ : List V → V → ℝ) (pref : List V) : List V → ℝ
  | [] => 1
  | x :: rest => κ pref x * seqProbAux κ (pref ++ [x]) rest

/-- Joint probability of a sequence `xs` from the empty prefix. -/
def seqProb (κ : List V → V → ℝ) (xs : List V) : ℝ :=
  seqProbAux κ [] xs

omit [Fintype V] in
lemma seqProbAux_congr {κ₁ κ₂ : List V → V → ℝ}
    (h : ∀ pref x, κ₁ pref x = κ₂ pref x) :
    ∀ (xs pref : List V),
      seqProbAux κ₁ pref xs = seqProbAux κ₂ pref xs := by
  intro xs
  induction xs with
  | nil =>
      intro pref
      rfl
  | cons x rest ih =>
      intro pref
      simp only [seqProbAux]
      rw [h pref x, ih (pref ++ [x])]

/-- **Theorem 1 (K-step induction):** for any prefix-conditioned target `p` and
drafter `q` distributions, the sequential speculative mechanism induces the
identical joint sequence distribution as exact target sampling:
`P_spec(x_1,...,x_t) = ∏_i p(x_i | x_<i) = P_target(x_1,...,x_t)` for every
sequence and every horizon `t` (the list length). -/
theorem theorem1_multi_step {p q : List V → V → ℝ}
    (hp : ∀ pref, IsDistribution (p pref))
    (hq : ∀ pref, IsDistribution (q pref)) :
    ∀ xs : List V,
      seqProb (fun pref => committedDist (p pref) (q pref)) xs = seqProb p xs := by
  intro xs
  unfold seqProb
  apply seqProbAux_congr
  intro pref x
  exact theorem1_single_step (hp pref) (hq pref) x

/-! ## Theorem 2: depth-1 sibling tree / sequential residual verification -/

/-- Output distribution for an ordered set of sibling candidate distributions
`qs = [q_1, ..., q_m]` verified sequentially with target residual updates:
if candidate `j` is accepted from `q_j` against current target `p_j`, commit
it (`min(q_j(x), p_j(x))`); otherwise continue against the normalized residual
`residualDist p_j q_j` with the remaining siblings. When no siblings remain,
sample the current residual target directly. -/
noncomputable def treeResidualOutput (p : V → ℝ) :
    List (V → ℝ) → (V → ℝ)
  | [] => p
  | q :: qs =>
      fun x => min (q x) (p x)
               + residualMass p q * treeResidualOutput (residualDist p q) qs x

/-- **Theorem 2:** sequential residual verification over `m` sibling
candidates preserves the target marginal exactly for every `m ≥ 0` and every
choice of proposal distributions `q_1, ..., q_m` (including badly calibrated
or without-replacement conditional proposals). -/
theorem theorem2_tree_residual_exact {p : V → ℝ} (hp : IsDistribution p)
    (qs : List (V → ℝ)) (hqs : ∀ q ∈ qs, IsDistribution q) :
    treeResidualOutput p qs = p := by
  induction qs generalizing p with
  | nil => rfl
  | cons q qs ih =>
      have hq : IsDistribution q := hqs q (by simp)
      have hp' : IsDistribution (residualDist p q) :=
        residualDist_isDistribution hp
      have hqs' : ∀ q' ∈ qs, IsDistribution q' := by
        intro q' hq'
        exact hqs q' (by simp [hq'])
      have ih' : treeResidualOutput (residualDist p q) qs = residualDist p q :=
        ih hp' hqs'
      funext x
      simp only [treeResidualOutput]
      rw [ih']
      exact single_step_residual_form x

end FiniteDistributions

/-! ## Theorem 3: greedy equivalence, tie-breaking, and ReLU² zero-tile -/

section GreedyAndRelu

variable {V : Type*} [Fintype V] [DecidableEq V] [Nonempty V]

/-- A deterministic argmax selector with a fixed tie-breaking rule. -/
def IsMaxSelector (sel : (V → ℝ) → V) : Prop :=
  ∀ (p : V → ℝ) (x : V), p x ≤ p (sel p)

omit [Fintype V] [Nonempty V] in
lemma maxSelector_eq_of_unique {sel : (V → ℝ) → V} (hsel : IsMaxSelector sel)
    {p : V → ℝ} {x : V} (hx : ∀ y, y ≠ x → p y < p x) : sel p = x := by
  by_contra hne
  have hlt : p (sel p) < p x := hx (sel p) hne
  have hle : p x ≤ p (sel p) := hsel p x
  linarith

variable {S : Type*}

/-- Baseline deterministic greedy step. -/
def greedyStep (sel : (V → ℝ) → V) (target : S → V → ℝ)
    (advance : S → V → S) (s : S) : S × V :=
  let g := sel (target s)
  (advance s g, g)

/-- Greedy speculative verification: accept the draft iff it equals the target
argmax, otherwise commit the target argmax. -/
def greedyVerify (sel : (V → ℝ) → V) (target : S → V → ℝ)
    (draft : S → V) (s : S) : V :=
  let g := sel (target s)
  if draft s = g then draft s else g

omit [Fintype V] [Nonempty V] in
lemma greedyVerify_eq_argmax (sel : (V → ℝ) → V) (target : S → V → ℝ)
    (draft : S → V) (s : S) :
    greedyVerify sel target draft s = sel (target s) := by
  unfold greedyVerify
  by_cases h : draft s = sel (target s)
  · rw [ite_eq_left h]
    exact h
  · rw [ite_eq_right h]

/-- SPEC=1 greedy verification step; its committed token is independent of the
draft proposal. -/
def specGreedyStep (sel : (V → ℝ) → V) (target : S → V → ℝ)
    (advance : S → V → S) (draft : S → V) (s : S) : S × V :=
  let v := greedyVerify sel target draft s
  (advance s v, v)

/-- Deterministic execution of a token-emitting step for `n` tokens. -/
def runGreedy (step : S → S × V) : ℕ → S → S × List V
  | 0, s => (s, [])
  | n + 1, s =>
      let head := step s
      let tail := runGreedy step n head.1
      (tail.1, head.2 :: tail.2)

omit [Fintype V] [Nonempty V] in
/-- **Theorem 3 (greedy equivalence):** if baseline `sel0` and speculative
verification `sel1` are both argmax selectors and agree on every target
distribution (`sel1 (target s) = sel0 (target s)`), then for every draft
strategy, every horizon, and every initial state, SPEC=1 commits exactly the
same token sequence as SPEC=0. -/
theorem theorem3_greedy_equiv
    (sel0 sel1 : (V → ℝ) → V) (target : S → V → ℝ)
    (advance : S → V → S) (draft : S → V)
    (hagree : ∀ s : S, sel1 (target s) = sel0 (target s)) :
    ∀ (n : ℕ) (s : S),
      runGreedy (specGreedyStep sel1 target advance draft) n s =
      runGreedy (greedyStep sel0 target advance) n s := by
  have hstep : specGreedyStep sel1 target advance draft =
      greedyStep sel0 target advance := by
    funext s
    simp only [specGreedyStep, greedyStep, greedyVerify_eq_argmax, hagree s]
  intro n s
  rw [hstep]

omit [Fintype V] [Nonempty V] in
/-- Tie-breaking invariant: a unique target maximizer forces any two argmax
selectors to agree, so greedy SPEC=0/SPEC=1 equivalence is automatic. -/
theorem theorem3_greedy_equiv_unique
    (sel0 sel1 : (V → ℝ) → V) (target : S → V → ℝ)
    (advance : S → V → S) (draft : S → V)
    (hsel1 : IsMaxSelector sel1)
    (huniq : ∀ s : S, ∀ y : V,
      y ≠ sel0 (target s) → target s y < target s (sel0 (target s))) :
    ∀ (n : ℕ) (s : S),
      runGreedy (specGreedyStep sel1 target advance draft) n s =
      runGreedy (greedyStep sel0 target advance) n s := by
  apply theorem3_greedy_equiv sel0 sel1 target advance draft
  intro s
  exact maxSelector_eq_of_unique hsel1 (huniq s)

/-- Tie-breaking is a real boundary: on a tied target distribution, two
argmax selectors pick different tokens. -/
noncomputable def boolSelector (pick : Bool) : (Bool → ℝ) → Bool :=
  fun p =>
    if p true > p false then true
    else if p false > p true then false
    else pick

lemma boolSelector_isMaxSelector (pick : Bool) :
    IsMaxSelector (boolSelector pick) := by
  intro p x
  unfold boolSelector
  by_cases h1 : p true > p false
  · simp only [h1, ↓reduceIte]
    cases x
    · simpa using le_of_lt h1
    · simp
  · by_cases h2 : p false > p true
    · simp only [h1, h2, ↓reduceIte]
      cases x
      · simp
      · simpa using le_of_lt h2
    · have hge1 : p true ≤ p false := le_of_not_gt h1
      have hge2 : p false ≤ p true := not_lt.mp h2
      have heq : p true = p false := le_antisymm hge1 hge2
      simp only [h1, h2, ↓reduceIte]
      cases pick <;> cases x <;> simp [heq]

theorem theorem3_tiebreak_can_differ :
    boolSelector true (fun _ => (0 : ℝ)) ≠
      boolSelector false (fun _ => (0 : ℝ)) := by
  simp [boolSelector]

/-! ### ReLU² zero-tile skipping and IEEE-754 boundary guard -/

/-- Squared ReLU activation over ℝ. -/
noncomputable def relu2 (x : ℝ) : ℝ := (max x 0) ^ 2

/-- The requested real-arithmetic zero-tile implication: `h_k = 0` makes the
weight product exactly zero for every finite real weight. -/
lemma mul_eq_zero_of_h_eq_zero {w h : ℝ} (hh : h = 0) : w * h = 0 := by
  rw [hh, mul_zero]

lemma relu2_eq_zero_iff (x : ℝ) : relu2 x = 0 ↔ x ≤ 0 := by
  unfold relu2
  constructor
  · intro h
    have hmax : max x 0 = 0 := sq_eq_zero_iff.mp h
    have hle : x ≤ max x 0 := le_max_left x 0
    linarith
  · intro hx
    have hmax : max x 0 = 0 := max_eq_right hx
    rw [hmax]
    norm_num

/-- Over ℝ, `h_k = 0` makes the matrix contribution exactly zero. -/
lemma theorem3_relu2_zero_tile_exact {ι : Type*} (tile : Finset ι)
    (w z : ι → ℝ) (hzero : ∀ k ∈ tile, z k ≤ 0) :
    ∑ k ∈ tile, w k * relu2 (z k) = 0 := by
  apply Finset.sum_eq_zero
  intro k hk
  rw [(relu2_eq_zero_iff (z k)).mpr (hzero k hk), mul_zero]

/-- Abstract IEEE-754 value classes, sufficient to model the `0 * Inf` and
`0 * NaN` boundary hazards (signs are irrelevant to NaN absorption). -/
inductive IEEEVal
  | finite (r : ℝ)
  | inf
  | nan

/-- IEEE-754 multiplication over the value classes: finite times zero is
finite zero, but zero times infinite and zero times NaN are NaN. -/
noncomputable def IEEEVal.mul : IEEEVal → IEEEVal → IEEEVal
  | finite a, finite b => finite (a * b)
  | finite a, inf => if a = 0 then nan else inf
  | inf, finite b => if b = 0 then nan else inf
  | inf, inf => inf
  | nan, _ => nan
  | _, nan => nan

lemma IEEEVal.nan_ne_finite (r : ℝ) : IEEEVal.nan ≠ IEEEVal.finite r := by
  intro h
  cases h

theorem ieee_zero_mul_inf_is_nan :
    IEEEVal.mul (IEEEVal.finite 0) IEEEVal.inf = IEEEVal.nan := by
  simp [IEEEVal.mul]

theorem ieee_zero_mul_nan_is_nan :
    IEEEVal.mul (IEEEVal.finite 0) IEEEVal.nan = IEEEVal.nan := by
  simp [IEEEVal.mul]

theorem ieee_inf_mul_zero_is_nan :
    IEEEVal.mul IEEEVal.inf (IEEEVal.finite 0) = IEEEVal.nan := by
  simp [IEEEVal.mul]

/-- With all tile weights finite, skipping a zero-activation tile is exact
even in the IEEE-754 value-class model. -/
theorem theorem3_ieee_tile_skip_exact {ι : Type*} (tile : Finset ι)
    (w h : ι → IEEEVal)
    (hw : ∀ k ∈ tile, ∃ r : ℝ, w k = IEEEVal.finite r)
    (hh : ∀ k ∈ tile, h k = IEEEVal.finite 0) :
    ∀ k ∈ tile, IEEEVal.mul (w k) (h k) = IEEEVal.finite 0 := by
  intro k hk
  rcases hw k hk with ⟨r, hr⟩
  rw [hr, hh k hk, IEEEVal.mul]
  simp

/-- Boundary guard: without finiteness of the weight, `w * 0` is NaN in
IEEE-754 and a zero-skip would silently replace NaN with zero. -/
theorem theorem3_ieee_guard :
    IEEEVal.mul IEEEVal.inf (IEEEVal.finite 0) ≠ IEEEVal.finite 0 := by
  rw [ieee_inf_mul_zero_is_nan]
  exact IEEEVal.nan_ne_finite 0

end GreedyAndRelu

/-! ## Theorem 4: cross-stream scheduling equivalence and triage law -/

section CrossStreamScheduling

variable {R S A B : Type*} [DecidableEq R]

/-- Pure deterministic per-request transition: local state and input produce
next local state and emitted token. No batch, cohort, or other-stream state. -/
abbrev PureStep (S A B : Type*) := S → A → S × B

/-- Local sequential execution of a request for a given input list. -/
def localRun (f : PureStep S A B) : S → List A → S × List B
  | s, [] => (s, [])
  | s, a :: rest =>
      let step := f s a
      let tail := localRun f step.1 rest
      (tail.1, step.2 :: tail.2)

/-- Local emitted output trace. -/
def localOutputs (f : PureStep S A B) (s0 : S) (ins : List A) : List B :=
  (localRun f s0 ins).2

/-- Projection of a global schedule onto the inputs of one request. -/
def projectInputs (r : R) : List (R × A) → List A
  | [] => []
  | (q, a) :: rest =>
      if q = r then a :: projectInputs r rest else projectInputs r rest

/-- Projection of globally emitted outputs onto one request. -/
def projectOutputs (r : R) : List (R × B) → List B
  | [] => []
  | (q, b) :: rest =>
      if q = r then b :: projectOutputs r rest else projectOutputs r rest

/-- Execute an interleaved global schedule with a map of per-request states.
Each event `(r, a)` applies the same pure local step `f` only to request `r`. -/
def runScheduleAux (f : PureStep S A B) :
    (R → S) → List (R × A) → (R → S) × List (R × B)
  | m, [] => (m, [])
  | m, (r, a) :: rest =>
      let step := f (m r) a
      let m' := Function.update m r step.1
      let tail := runScheduleAux f m' rest
      (tail.1, (r, step.2) :: tail.2)

/-- Schedule runner from an initial per-request state map. -/
def runSchedule (f : PureStep S A B) (init : R → S)
    (σ : List (R × A)) : (R → S) × List (R × B) :=
  runScheduleAux f init σ

/-- Key scheduling lemma: for each request, the global interleaved run equals
the local serial run on that request's projected input list. -/
lemma runScheduleAux_project (f : PureStep S A B) :
    ∀ (σ : List (R × A)) (m0 : R → S) (r : R),
      (runScheduleAux f m0 σ).1 r =
          (localRun f (m0 r) (projectInputs r σ)).1 ∧
        projectOutputs r (runScheduleAux f m0 σ).2 =
          (localRun f (m0 r) (projectInputs r σ)).2 := by
  intro σ
  induction σ with
  | nil =>
      intro m0 r
      simp [runScheduleAux, localRun, projectInputs, projectOutputs]
  | cons ev rest ih =>
      rcases ev with ⟨q, a⟩
      intro m0 r
      by_cases hqr : q = r
      · subst q
        obtain ⟨hstate, hout⟩ :=
          ih (Function.update m0 r (f (m0 r) a).1) r
        have hupd : Function.update m0 r (f (m0 r) a).1 r =
            (f (m0 r) a).1 := by
          simp
        rw [hupd] at hstate hout
        constructor
        · simpa [runScheduleAux, localRun, projectInputs, projectOutputs]
            using hstate
        · simpa [runScheduleAux, localRun, projectInputs, projectOutputs]
            using hout
      · have hrq : r ≠ q := fun h => hqr h.symm
        obtain ⟨hstate, hout⟩ :=
          ih (Function.update m0 q (f (m0 q) a).1) r
        have hupd : Function.update m0 q (f (m0 q) a).1 r = m0 r := by
          simp [hrq]
        rw [hupd] at hstate hout
        constructor
        · simpa [runScheduleAux, localRun, projectInputs, projectOutputs,
            hqr] using hstate
        · simpa [runScheduleAux, localRun, projectInputs, projectOutputs,
            hqr] using hout

/-- **Theorem 4 (scheduling equivalence):** if two non-conflicting schedules
induce the same input sequence for request `r` (for example `S=1` serial
execution and `S=8` batched/interleaved execution), then under any pure
deterministic per-request transition the final local state and the emitted
output trace for `r` are identical. -/
theorem theorem4_schedule_equivalence (f : PureStep S A B) (m0 : R → S)
    (σ1 σ2 : List (R × A)) (r : R)
    (hproj : projectInputs r σ1 = projectInputs r σ2) :
    (runScheduleAux f m0 σ1).1 r = (runScheduleAux f m0 σ2).1 r ∧
      projectOutputs r (runScheduleAux f m0 σ1).2 =
        projectOutputs r (runScheduleAux f m0 σ2).2 := by
  have h1 := runScheduleAux_project f σ1 m0 r
  have h2 := runScheduleAux_project f σ2 m0 r
  constructor
  · rw [h1.1, h2.1, hproj]
  · rw [h1.2, h2.2, hproj]

/-- All-request form: equal per-request projections imply equal state maps
and equal output traces for every request. -/
theorem theorem4_schedule_equivalence_all (f : PureStep S A B) (m0 : R → S)
    (σ1 σ2 : List (R × A))
    (hproj : ∀ r : R, projectInputs r σ1 = projectInputs r σ2) :
    (∀ r : R, (runScheduleAux f m0 σ1).1 r =
      (runScheduleAux f m0 σ2).1 r) ∧
      (∀ r : R, projectOutputs r (runScheduleAux f m0 σ1).2 =
        projectOutputs r (runScheduleAux f m0 σ2).2) := by
  constructor
  · intro r
    exact (theorem4_schedule_equivalence f m0 σ1 σ2 r (hproj r)).1
  · intro r
    exact (theorem4_schedule_equivalence f m0 σ1 σ2 r (hproj r)).2

/-- **Triage law (contrapositive, trace form):** two different observed
greedy traces for the same start state and input sequence cannot both be
produced by one pure per-request step function. -/
theorem theorem4_divergence_triage (s0 : S) (ins : List A) (obs1 obs2 : List B)
    (hdiv : obs1 ≠ obs2) :
    ¬ ∃ f : PureStep S A B,
      obs1 = localOutputs f s0 ins ∧ obs2 = localOutputs f s0 ins := by
  rintro ⟨f, h1, h2⟩
  exact hdiv (h1.trans h2.symm)

/-- A step family is pure when its result is independent of the batch/cohort
context `c` (no reduction-order dependence, no cross-stream state coupling). -/
def IsPureStepFamily {Ctx : Type*} (F : Ctx → PureStep S A B) : Prop :=
  ∃ f : PureStep S A B, ∀ (c : Ctx) (s : S) (a : A), F c s a = f s a

/-- **Triage law (schedule form):** if the same request and input projection
produce different greedy outputs under two schedule contexts (e.g. `S=1` vs
`S=8`), the effective transition family cannot be pure. The difference must
come from context dependence: (a) non-associative finite-precision reduction
order baked into batch-dependent kernels, or (b) impure cross-step /
cross-stream state coupling. -/
theorem theorem4_divergence_implies_context_dependence
    {Ctx : Type*} (F : Ctx → PureStep S A B) (c1 c2 : Ctx)
    (m0 : R → S) (σ1 σ2 : List (R × A)) (r : R)
    (hproj : projectInputs r σ1 = projectInputs r σ2)
    (hdiv : projectOutputs r (runScheduleAux (F c1) m0 σ1).2 ≠
      projectOutputs r (runScheduleAux (F c2) m0 σ2).2) :
    ¬ IsPureStepFamily F := by
  rintro ⟨f, hf⟩
  have hc1 : F c1 = f := by
    funext s a
    exact hf c1 s a
  have hc2 : F c2 = f := by
    funext s a
    exact hf c2 s a
  rw [hc1, hc2] at hdiv
  have heq := (theorem4_schedule_equivalence f m0 σ2 σ1 r hproj.symm).2
  exact hdiv heq.symm

end CrossStreamScheduling

end HaloMeshSpecProofs

/-! ## Axiom audit -/

#print axioms HaloMeshSpecProofs.theorem1_single_step
#print axioms HaloMeshSpecProofs.theorem1_multi_step
#print axioms HaloMeshSpecProofs.theorem2_tree_residual_exact
#print axioms HaloMeshSpecProofs.theorem3_greedy_equiv
#print axioms HaloMeshSpecProofs.theorem3_greedy_equiv_unique
#print axioms HaloMeshSpecProofs.theorem3_tiebreak_can_differ
#print axioms HaloMeshSpecProofs.theorem3_relu2_zero_tile_exact
#print axioms HaloMeshSpecProofs.theorem3_ieee_tile_skip_exact
#print axioms HaloMeshSpecProofs.theorem3_ieee_guard
#print axioms HaloMeshSpecProofs.theorem4_schedule_equivalence
#print axioms HaloMeshSpecProofs.theorem4_schedule_equivalence_all
#print axioms HaloMeshSpecProofs.theorem4_divergence_triage
#print axioms HaloMeshSpecProofs.theorem4_divergence_implies_context_dependence
