import Mathlib.Tactic

/-!
# Adaptive lossless speculation under censored observations

Finite-vocabulary, exact-rational model of sampled speculative verification:

* target row law `p` (probability vector over `α`, may depend on emitted prefix),
* proposal law `q` chosen from a policy state `s` (past transcript; may include
  censored observations such as `(rows, emitted)`),
* accepted mass `min(p t)(q t)` and first-rejection residual mass `(p t - q t)^+`.

Main theorem `adaptive_prefix_law`: for *any* predictable policy `policy : S → Proposal α`
and *any* state transition `advance : S → α → Bool → S` (including censoring that drops
tokens/merges accept patterns), the probability of emitting token list `w` equals the
target autoregressive product `∏ p(prefix) t`.  No fixed-proposal assumption.

`#print axioms` at the bottom covers every theorem/example; expected: only
`propext`, `Classical.choice`, `Quot.sound`.
-/

namespace AdaptiveSpec

open scoped BigOperators

/-- Probability vector on a finite type, exact in ℚ. -/
def IsProb {α : Type*} [Fintype α] (p : α → ℚ) : Prop :=
  (∀ a, 0 ≤ p a) ∧ (∑ a, p a = 1)

/-- A normalised proposal distribution. -/
structure Proposal (α : Type*) [Fintype α] where
  q : α → ℚ
  nonneg : ∀ a, 0 ≤ q a
  total : ∑ a, q a = 1

/-- Joint mass of `(output = t, accepted)`, marginalising draft `d ~ q`:
`q d * min(1, p d / q d) = min(p d, q d)` for `d = t`. -/
def acceptJoint {α : Type*} (p q : α → ℚ) (t : α) : ℚ := min (p t) (q t)

/-- Joint mass of `(output = t, rejected)`:
reject prob `1 - ∑ min(p,q) = ∑ (p-q)^+`, residual `(p-q)^+/Z`. -/
def rejectJoint {α : Type*} (p q : α → ℚ) (t : α) : ℚ := max (p t - q t) 0

/-- Two-column emission kernel over `(token, accepted?)`. -/
def K {α : Type*} [Fintype α] (p q : α → ℚ) (t : α) (a : Bool) : ℚ :=
  if a then acceptJoint p q t else rejectJoint p q t

theorem min_add_pos_sub (a b : ℚ) : min a b + max (a - b) 0 = a := by
  by_cases h : a ≤ b
  · rw [min_eq_left h, max_eq_right (by linarith)]
    ring
  · have h' : b ≤ a := le_of_not_ge h
    rw [min_eq_right h', max_eq_left (by linarith)]
    ring

/-- The single-row lossless identity: accepted + rejected marginals recover `p t`. -/
theorem step_marginal {α : Type*} [Fintype α] {p q : α → ℚ}
    (_hp : IsProb p) (_hq : IsProb q) (t : α) :
    K p q t true + K p q t false = p t := by
  change acceptJoint p q t + rejectJoint p q t = p t
  exact min_add_pos_sub (p t) (q t)

theorem step_marginal_prop {α : Type*} [Fintype α] {p : α → ℚ}
    (hp : IsProb p) (q : Proposal α) (t : α) :
    K p q.q t true + K p q.q t false = p t :=
  step_marginal hp ⟨q.nonneg, q.total⟩ t

/-- Summed over accept/reject, the whole kernel has mass 1. -/
theorem step_total {α : Type*} [Fintype α] {p q : α → ℚ}
    (hp : IsProb p) (hq : IsProb q) :
    ∑ t : α, (K p q t true + K p q t false) = 1 := by
  rw [Finset.sum_congr rfl (fun t _ => step_marginal hp hq t)]
  exact hp.2

/-- Code threshold `u * qd < p d` equals `u < p d / q d` (exact ℚ). -/
theorem threshold_iff {u pd qd : ℚ} (hq : 0 < qd) :
    u * qd < pd ↔ u < pd / qd := by
  rw [lt_div_iff₀ hq, mul_comm]

/-- Code accepts draft `d ~ q` with probability `min 1 (p d / q d)`.
Pointwise joint is `min(p d, q d)`. -/
def acceptProb {α : Type*} (p q : α → ℚ) (d : α) : ℚ :=
  if q d = 0 then 0 else min 1 (p d / q d)

theorem q_mul_acceptProb {α : Type*} {p q : α → ℚ} {d : α}
    (hp0 : 0 ≤ p d) (hq0 : 0 ≤ q d) :
    q d * acceptProb p q d = acceptJoint p q d := by
  unfold acceptProb acceptJoint
  by_cases hq : q d = 0
  · simp [hq, min_eq_right hp0]
  · have hqpos : 0 < q d := lt_of_le_of_ne hq0 (Ne.symm hq)
    simp only [hq, ite_false]
    by_cases hle : q d ≤ p d
    · have h1 : (1 : ℚ) ≤ p d / q d := (one_le_div hqpos).2 hle
      rw [min_eq_left h1, min_eq_right hle]
      ring
    · have hlt : p d < q d := lt_of_not_ge hle
      have h1 : p d / q d ≤ 1 := (div_le_one hqpos).2 (le_of_lt hlt)
      rw [min_eq_right h1, min_eq_left (le_of_lt hlt)]
      field_simp [hq]

/-- Total residual mass `Z = ∑ (p-q)^+`. -/
def residualMass {α : Type*} [Fintype α] (p q : α → ℚ) : ℚ :=
  ∑ t, rejectJoint p q t

/-- Normalised correction law on rejection. -/
def residualLaw {α : Type*} [Fintype α] (p q : α → ℚ) (t : α) : ℚ :=
  rejectJoint p q t / residualMass p q

theorem reject_eq_sub_accept (a b : ℚ) : max (a - b) 0 = a - min a b := by
  by_cases h : a ≤ b
  · rw [min_eq_left h, max_eq_right (by linarith)]
    ring
  · have h' : b ≤ a := le_of_not_ge h
    rw [min_eq_right h', max_eq_left (by linarith)]

/-- Closed-form rejection mass: `Z = 1 - ∑ min(p,q)` when both sum to 1. -/
theorem residualMass_eq_sub_acceptMass {α : Type*} [Fintype α] {p q : α → ℚ}
    (hp : IsProb p) :
    residualMass p q = 1 - ∑ t : α, acceptJoint p q t := by
  unfold residualMass rejectJoint acceptJoint
  rw [Finset.sum_congr rfl (fun t _ => reject_eq_sub_accept (p t) (q t))]
  rw [Finset.sum_sub_distrib, hp.2]

/-- Conditional reject law sums to 1 when rejection has positive mass. -/
theorem residualLaw_total {α : Type*} [Fintype α] {p q : α → ℚ}
    (hZ : residualMass p q ≠ 0) :
    ∑ t : α, residualLaw p q t = 1 := by
  unfold residualLaw
  rw [← Finset.sum_div]
  exact div_self hZ

/-- Rejection conditional law is the normalised positive part `(p-q)^+ / Z`. -/
theorem residualLaw_eq {α : Type*} [Fintype α] (p q : α → ℚ) (t : α) :
    residualLaw p q t = max (p t - q t) 0 / ∑ s, max (p s - q s) 0 := rfl


/-! ### Adaptive policy + censored observations -/

/-- Probability of emitting token list `w` starting from policy state `s` and already
emitted prefix `pre`.  At each emission we sum over accept/reject `a`, then advance the
policy state by `advance s t a` (which can inspect raw token/accept or any censor map). -/
def traceMass {α S : Type*} [Fintype α]
    (P : List α → α → ℚ) (policy : S → Proposal α)
    (advance : S → α → Bool → S) :
    S → List α → List α → ℚ
  | _s, _pre, [] => 1
  | s, pre, t :: rest =>
      ∑ a : Bool, K (P pre) (policy s).q t a *
        traceMass P policy advance (advance s t a) (pre ++ [t]) rest

/-- Target autoregressive mass of emitting `w` after `pre`. -/
def targetMass {α : Type*} (P : List α → α → ℚ) :
    List α → List α → ℚ
  | _, [] => 1
  | pre, t :: rest => P pre t * targetMass P (pre ++ [t]) rest

/-- Censored state update: `advance` may ignore the token and use only a many-to-one
observation of `(token, accepted?)`. -/
def censoredAdvance {α S Ω : Type*} (observe : Ω → S → S)
    (censor : α → Bool → Ω) (s : S) (t : α) (a : Bool) : S :=
  observe (censor t a) s

/-- **Main theorem.**  For arbitrary predictable adaptive proposals `policy s` and any
censoring/stopping-driven state transition `advance`, the emitted prefix has exactly the
target autoregressive law.  No fixed-`q` restriction, no dependence of `advance` on
future rows. -/
theorem adaptive_prefix_law {α S : Type*} [Fintype α]
    (P : List α → α → ℚ) (hP : ∀ pre, IsProb (P pre))
    (policy : S → Proposal α) (advance : S → α → Bool → S) :
    ∀ (w : List α) (s : S) (pre : List α),
      traceMass P policy advance s pre w = targetMass P pre w := by
  intro w
  induction w with
  | nil => intro s pre; rfl
  | cons t rest ih =>
      intro s pre
      simp only [traceMass, targetMass]
      have hfuture : ∀ a : Bool,
          traceMass P policy advance (advance s t a) (pre ++ [t]) rest =
          targetMass P (pre ++ [t]) rest := fun a => ih _ (pre ++ [t])
      calc
        (∑ a : Bool, K (P pre) (policy s).q t a *
            traceMass P policy advance (advance s t a) (pre ++ [t]) rest)
            = ∑ a : Bool, K (P pre) (policy s).q t a *
                targetMass P (pre ++ [t]) rest := by
              refine Finset.sum_congr rfl ?_
              intro a _
              rw [hfuture a]
        _ = (∑ a : Bool, K (P pre) (policy s).q t a) *
                targetMass P (pre ++ [t]) rest := by
              rw [Finset.sum_mul]
        _ = P pre t * targetMass P (pre ++ [t]) rest := by
              have hsum : (∑ a : Bool, K (P pre) (policy s).q t a) = P pre t := by
                simpa using step_marginal_prop (hP pre) (policy s) t
              rw [hsum]

/-- Corollary with censored updates only: if `advance` factors through `censor`, the law
is still exact target. -/
theorem adaptive_prefix_law_censored {α S Ω : Type*} [Fintype α]
    (P : List α → α → ℚ) (hP : ∀ pre, IsProb (P pre))
    (policy : S → Proposal α) (observe : Ω → S → S)
    (censor : α → Bool → Ω) :
    ∀ (w : List α) (s : S) (pre : List α),
      traceMass P policy (censoredAdvance observe censor) s pre w =
        targetMass P pre w :=
  adaptive_prefix_law P hP policy (censoredAdvance observe censor)

/-- Conditional law of the next emitted token given only the current state: regardless of
how `policy`/`advance` censor, summing accept/reject gives `P pre t`. -/
theorem conditional_next_token {α S : Type*} [Fintype α]
    (P : List α → α → ℚ) (hP : ∀ pre, IsProb (P pre))
    (policy : S → Proposal α) (s : S) (pre : List α) (t : α) :
    (∑ a : Bool, K (P pre) (policy s).q t a) = P pre t := by
  simpa using step_marginal_prop (hP pre) (policy s) t

/-- One-step conditional law: trace mass for the next emitted token equals `P pre`. -/
theorem adaptive_prefix_len_one {α S : Type*} [Fintype α]
    (P : List α → α → ℚ) (hP : ∀ pre, IsProb (P pre))
    (policy : S → Proposal α) (advance : S → α → Bool → S)
    (s : S) (pre : List α) (t : α) :
    traceMass P policy advance s pre [t] = P pre t := by
  simp only [traceMass, mul_one]
  exact conditional_next_token P hP policy s pre t

/-- Joint mass of `(next token t, censored observation o)` for any finite observation
alphabet `Ω` and map `obs : α × Bool → Ω`. -/
def obsMass {α Ω : Type*} [Fintype α] [DecidableEq Ω] (p q : α → ℚ)
    (obs : α → Bool → Ω) (t : α) (o : Ω) : ℚ :=
  ∑ a : Bool, if obs t a = o then K p q t a else 0

theorem obsMass_total {α Ω : Type*} [Fintype α] [Fintype Ω] [DecidableEq Ω]
    (p q : α → ℚ) (obs : α → Bool → Ω) (t : α) :
    ∑ o : Ω, obsMass p q obs t o = K p q t true + K p q t false := by
  unfold obsMass
  rw [Finset.sum_comm]
  simp

/-- Summing over any censored observation alphabet still recovers target `p t`. -/
theorem obsMass_marginal {α Ω : Type*} [Fintype α] [Fintype Ω] [DecidableEq Ω]
    (p q : α → ℚ) (hp : IsProb p) (hq : IsProb q)
    (obs : α → Bool → Ω) (t : α) :
    ∑ o : Ω, obsMass p q obs t o = p t := by
  rw [obsMass_total, step_marginal hp hq]

/-- Conditioning on a specific censored outcome `o` gives a normalised conditional law
`obsMass(·,o)/Σ obsMass(·,o)`; generally biased vs `p` (see `accepted_conditional`). -/
theorem obsMass_conditional_law {α Ω : Type*} [Fintype α] [DecidableEq Ω]
    (p q : α → ℚ) (obs : α → Bool → Ω) (o : Ω)
    (hTot : ∑ s : α, obsMass p q obs s o ≠ 0) :
    ∑ t : α, obsMass p q obs t o / (∑ s : α, obsMass p q obs s o) = 1 := by
  rw [← Finset.sum_div]
  exact div_self hTot

/-- Conditioning on the accept/reject observation alone is *not* `p`: accepted output law
is `min(p,q) / Σmin`, rejected is `(p-q)^+ / Z`. -/
theorem accepted_conditional {α : Type*} [Fintype α] {p q : α → ℚ} (t : α) :
    (acceptJoint p q t / ∑ s, acceptJoint p q s) =
      min (p t) (q t) / ∑ s, min (p s) (q s) := rfl


/-! ### One-hot (suffix / greedy draft) slice of the same kernel -/
/-- One-hot proposal `q = δ_d` (suffix n-gram / deterministic draft). -/
def oneHot {α : Type*} [Fintype α] [DecidableEq α] (d : α) : Proposal α where
  q := fun t => if t = d then 1 else 0
  nonneg := by intro t; split_ifs <;> norm_num
  total := by simp [Finset.sum_ite_eq']



theorem oneHot_accept {α : Type*} [Fintype α] [DecidableEq α]
    {p : α → ℚ} (hp : IsProb p) (d t : α) :
    acceptJoint p (oneHot d).q t = if t = d then p t else 0 := by
  unfold acceptJoint oneHot
  by_cases h : t = d
  · subst h
    have hp1 : p t ≤ 1 := by
      have hle : p t ≤ ∑ s : α, p s :=
        Finset.single_le_sum (fun s _ => hp.1 s) (Finset.mem_univ t)
      linarith [hp.2]
    simp [min_eq_left hp1]
  · have hmin : min (p t) 0 = 0 := min_eq_right (hp.1 t)
    simp [h, hmin]

theorem oneHot_reject {α : Type*} [Fintype α] [DecidableEq α]
    {p : α → ℚ} (hp : IsProb p) (d t : α) :
    rejectJoint p (oneHot d).q t = if t = d then 0 else p t := by
  unfold rejectJoint oneHot
  by_cases h : t = d
  · subst h
    have hp1 : p t ≤ 1 := by
      have hle : p t ≤ ∑ s : α, p s :=
        Finset.single_le_sum (fun s _ => hp.1 s) (Finset.mem_univ t)
      linarith [hp.2]
    simp [max_eq_right (show p t - 1 ≤ 0 by linarith)]
  · have hge : 0 ≤ p t := hp.1 t
    simp [h, max_eq_left hge]

theorem oneHot_acceptMass {α : Type*} [Fintype α] [DecidableEq α]
    {p : α → ℚ} (hp : IsProb p) (d : α) :
    ∑ t : α, acceptJoint p (oneHot d).q t = p d := by
  simp [oneHot_accept hp]

theorem oneHot_residual {α : Type*} [Fintype α] [DecidableEq α]
    {p : α → ℚ} (hp : IsProb p) (d t : α) (ht : t ≠ d) :
    residualLaw p (oneHot d).q t = p t / (1 - p d) := by
  unfold residualLaw
  rw [residualMass_eq_sub_acceptMass hp, oneHot_acceptMass hp, oneHot_reject hp d t]
  simp [ht]

/-! ### Exact rational small tests -/

def p3 : Fin 3 → ℚ
  | 0 => 1 / 2
  | 1 => 1 / 3
  | 2 => 1 / 6

def q3 : Fin 3 → ℚ := fun _ => 1 / 3

theorem p3_prob : IsProb p3 := by
  constructor
  · intro a; fin_cases a <;> norm_num [p3]
  · simp [p3, Fin.sum_univ_three]
    norm_num

def q3Prop : Proposal (Fin 3) where
  q := q3
  nonneg := by intro a; norm_num [q3]
  total := by norm_num [q3, Fin.sum_univ_three]

example : acceptJoint p3 q3 0 = 1 / 3 := by norm_num [acceptJoint, p3, q3]
example : acceptJoint p3 q3 1 = 1 / 3 := by norm_num [acceptJoint, p3, q3]
example : acceptJoint p3 q3 2 = 1 / 6 := by norm_num [acceptJoint, p3, q3]
example : rejectJoint p3 q3 0 = 1 / 6 := by norm_num [rejectJoint, p3, q3]
example : rejectJoint p3 q3 1 = 0 := by norm_num [rejectJoint, p3, q3]
example : rejectJoint p3 q3 2 = 0 := by norm_num [rejectJoint, p3, q3]
example : residualMass p3 q3 = 1 / 6 := by norm_num [residualMass, rejectJoint, p3, q3, Fin.sum_univ_three]
example : K p3 q3 0 true + K p3 q3 0 false = 1 / 2 := by norm_num [K, acceptJoint, rejectJoint, p3, q3]
example : K p3 q3 1 true + K p3 q3 1 false = 1 / 3 := by norm_num [K, acceptJoint, rejectJoint, p3, q3]
example : K p3 q3 2 true + K p3 q3 2 false = 1 / 6 := by norm_num [K, acceptJoint, rejectJoint, p3, q3]
example : residualLaw p3 q3 0 = 1 := by norm_num [residualLaw, residualMass, rejectJoint, p3, q3, Fin.sum_univ_three]
example : ∑ t : Fin 3, residualLaw p3 q3 t = 1 := by norm_num [residualLaw, residualMass, rejectJoint, p3, q3, Fin.sum_univ_three]


/-! ### Conditional-on-accept bias (exact p3/q3) -/

theorem accepted_p3_q3_0 :
    acceptJoint p3 q3 0 / (∑ t : Fin 3, acceptJoint p3 q3 t) = 2 / 5 := by
  norm_num [acceptJoint, p3, q3, Fin.sum_univ_three]

theorem accepted_p3_q3_1 :
    acceptJoint p3 q3 1 / (∑ t : Fin 3, acceptJoint p3 q3 t) = 2 / 5 := by
  norm_num [acceptJoint, p3, q3, Fin.sum_univ_three]

theorem accepted_p3_q3_2 :
    acceptJoint p3 q3 2 / (∑ t : Fin 3, acceptJoint p3 q3 t) = 1 / 5 := by
  norm_num [acceptJoint, p3, q3, Fin.sum_univ_three]

theorem accepted_bias_ne_target :
    acceptJoint p3 q3 0 / (∑ t : Fin 3, acceptJoint p3 q3 t) ≠ p3 0 := by
  norm_num [acceptJoint, p3, q3, Fin.sum_univ_three]

/-- If a policy retries drafts until acceptance instead of emitting the residual
correction token on first rejection, emitted law is `min(p,q)/Σmin` (biased). -/
def retryAcceptLaw (p q : Fin 3 → ℚ) (t : Fin 3) : ℚ :=
  acceptJoint p q t / ∑ s : Fin 3, acceptJoint p q s

theorem retry_law_0 : retryAcceptLaw p3 q3 0 = 2 / 5 := accepted_p3_q3_0
theorem retry_law_ne_target : retryAcceptLaw p3 q3 0 ≠ p3 0 := accepted_bias_ne_target

/-! ### One-hot `Fin 2` exact test -/

def p2 : Fin 2 → ℚ := fun _ => 1 / 2

theorem p2_prob : IsProb p2 := by
  constructor
  · intro a; fin_cases a <;> norm_num [p2]
  · simp [p2]

def q0_2 : Proposal (Fin 2) := oneHot 0

example : acceptJoint p2 q0_2.q 0 = 1 / 2 := by norm_num [acceptJoint, p2, q0_2, oneHot]
example : acceptJoint p2 q0_2.q 1 = 0 := by norm_num [acceptJoint, p2, q0_2, oneHot]
example : rejectJoint p2 q0_2.q 0 = 0 := by norm_num [rejectJoint, p2, q0_2, oneHot]
example : rejectJoint p2 q0_2.q 1 = 1 / 2 := by norm_num [rejectJoint, p2, q0_2, oneHot]
example : residualLaw p2 q0_2.q 1 = 1 := by norm_num [residualLaw, residualMass, rejectJoint, p2, q0_2, oneHot, Fin.sum_univ_two]
example : K p2 q0_2.q 0 true + K p2 q0_2.q 0 false = 1 / 2 := by
  norm_num [K, acceptJoint, rejectJoint, p2, q0_2, oneHot]
example : K p2 q0_2.q 1 true + K p2 q0_2.q 1 false = 1 / 2 := by
  norm_num [K, acceptJoint, rejectJoint, p2, q0_2, oneHot]

/-! ### Two-step adaptive policy: q switches on the censored accept observation -/

def pConst3 : List (Fin 3) → Fin 3 → ℚ := fun _ => p3

theorem pConst3_prob : ∀ pre, IsProb (pConst3 pre) := fun _ => p3_prob

def policyAdapt : Fin 2 → Proposal (Fin 3)
  | 0 => oneHot (0 : Fin 3)
  | 1 => q3Prop

/-- Advance uses only the accept/reject observation, not the token. -/
def advCensorBool : Fin 2 → Fin 3 → Bool → Fin 2 :=
  fun _ _ a => if a then 1 else 0

theorem adaptive_two_step_exact :
    traceMass pConst3 policyAdapt advCensorBool 0 [] [0, 2] = 1 / 12 := by
  rw [adaptive_prefix_law pConst3 pConst3_prob policyAdapt advCensorBool [0, 2] 0 []]
  norm_num [targetMass, pConst3, p3]

theorem adaptive_two_step_law_00 :
    traceMass pConst3 policyAdapt advCensorBool 0 [] [0, 0] = 1 / 4 := by
  rw [adaptive_prefix_law pConst3 pConst3_prob policyAdapt advCensorBool [0, 0] 0 []]
  norm_num [targetMass, pConst3, p3]

/-- Same policy restricted through an explicit censor map `(token, accepted) ↦ accepted`. -/
theorem adaptive_two_step_censored :
    traceMass pConst3 policyAdapt
      (censoredAdvance (fun (b : Bool) (_ : Fin 2) => if b then 1 else 0)
        (fun (_ : Fin 3) (a : Bool) => a)) 0 [] [0, 2] = 1 / 12 := by
  rw [adaptive_prefix_law_censored pConst3 pConst3_prob policyAdapt
    (fun (b : Bool) (_ : Fin 2) => if b then 1 else 0)
    (fun (_ : Fin 3) (a : Bool) => a) [0, 2] 0 []]
  norm_num [targetMass, pConst3, p3]

/-! ### Exact-rational mirror of runtime `observe` / `draft_cap` censoring -/

structure CState where
  ema : ℚ
  suffix_hit : Bool
  reject_streak : Nat
  backoff_steps : Nat

def initC : CState :=
  { ema := 3, suffix_hit := false, reject_streak := 0, backoff_steps := 0 }

def backedOffC (s : CState) : Bool :=
  if 3 ≤ s.reject_streak then true
  else if s.reject_streak = 0 then false
  else s.ema < 5 / 4

def observeC (rows emitted : Nat) (s : CState) : CState :=
  if rows ≤ 1 then
    if backedOffC s = true ∧ s.backoff_steps < 65535 then
      { s with backoff_steps := s.backoff_steps + 1 }
    else s
  else
    let acceptedAny := emitted > 1
    let s1 :=
      if acceptedAny then
        { s with reject_streak := 0, backoff_steps := 0 }
      else
        { s with
          reject_streak :=
            if s.reject_streak < 65535 then s.reject_streak + 1 else s.reject_streak,
          backoff_steps := 0 }
    if rows = 2 ∧ emitted = rows ∧ s.ema > 2 then s1
    else
      let ema1 := s1.ema + (1 / 4) * ((emitted : ℚ) - s1.ema)
      let ema2 :=
        if acceptedAny = true ∧ ema1 < 5 / 4 then (5 / 4 : ℚ) else ema1
      { s1 with ema := ema2 }

/-- Exact rational `draft_cap` for `active ∈ {2,3}`, `suffix_hit`, `multi_k = 2`. -/
def draftCapC (active : Nat) (s : CState) : Nat :=
  if active ≤ 1 then 512
  else if s.suffix_hit then
    if backedOffC s then (if s.backoff_steps % 4 = 3 then 1 else 0)
    else (if active ≤ 3 then 512 else 16)
  else if active > 3 then 0
  else
    if backedOffC s then (if s.backoff_steps % 4 = 3 then 1 else 0)
    else if s.ema < 7 / 4 then 1
    else if s.ema ≤ 23 / 10 then 2
    else 2

theorem observe_init_accept_censored :
    observeC 2 2 initC = initC := by
  norm_num [observeC, initC, backedOffC]

theorem observe_init_reject :
    (observeC 2 1 initC).ema = 5 / 2 ∧
    (observeC 2 1 initC).reject_streak = 1 ∧
    backedOffC (observeC 2 1 initC) = false := by
  norm_num [observeC, initC, backedOffC]

theorem draftcap_init_two : draftCapC 2 initC = 2 := by
  norm_num [draftCapC, initC, backedOffC]

theorem reject_then_draftcap_two :
    draftCapC 2 (observeC 2 1 initC) = 2 := by
  norm_num [draftCapC, observeC, initC, backedOffC]

/-- Perfect acceptance on a 1-draft step is censored at 2; must not lower EMA from 5/2. -/
theorem observe_censored_guard :
    (observeC 2 2 { ema := 5 / 2, suffix_hit := false, reject_streak := 1,
                    backoff_steps := 0 }).ema = 5 / 2 := by
  norm_num [observeC, backedOffC]

/-- Three consecutive rejections back off to zero drafts; 3 zero-draft steps arm a probe. -/
theorem backoff_then_probe :
    draftCapC 2 (observeC 2 1 (observeC 2 1 (observeC 2 1 initC))) = 0 ∧
    draftCapC 2 (observeC 1 1 (observeC 1 1 (observeC 1 1
      (observeC 2 1 (observeC 2 1 (observeC 2 1 initC)))))) = 1 := by
  norm_num [draftCapC, observeC, initC, backedOffC]

/-! ### Counterexamples when conditions are violated -/

/-- Violation A (stale/naive residual): accept with correct one-hot threshold `p0 = 1/2`,
but on rejection sample plain `p` instead of `(p-q)^+ / Z`. Output law = `(3/4, 1/4)`. -/
def naiveResidualLaw (p q : Fin 2 → ℚ) (t : Fin 2) : ℚ :=
  acceptJoint p q t + residualMass p q * p t

theorem naive_residual_law_0 : naiveResidualLaw p2 q0_2.q 0 = 3 / 4 := by
  norm_num [naiveResidualLaw, acceptJoint, residualMass, rejectJoint, p2, q0_2, oneHot,
    Fin.sum_univ_two]

theorem naive_residual_law_1 : naiveResidualLaw p2 q0_2.q 1 = 1 / 4 := by
  norm_num [naiveResidualLaw, acceptJoint, residualMass, rejectJoint, p2, q0_2, oneHot,
    Fin.sum_univ_two]

theorem naive_residual_not_target : naiveResidualLaw p2 q0_2.q 0 ≠ p2 0 := by
  rw [naive_residual_law_0]; norm_num [p2]

/-- Violation B (lookahead at current verification uniform `u ∈ {0,1,2,3}` / 4):
`p = (1/2,1/2)`, accept iff `u < p_d` (i.e. `u.val < 2`).  Policy picks `d = 0` when
`u.val < 2`, else `d = 1`; every branch emits token 0. -/
def peekDraft (u : Fin 4) : Fin 2 := if u.val < 2 then 0 else 1
def peekAccepted (u : Fin 4) : Bool := if u.val < 2 then true else false
def peekResidual (d : Fin 2) : Fin 2 := if d = 0 then 1 else 0
def peekToken (u : Fin 4) : Fin 2 :=
  if peekAccepted u then peekDraft u else peekResidual (peekDraft u)

theorem peek_token_zero : ∀ u : Fin 4, peekToken u = 0 := by
  intro u; fin_cases u <;> rfl

def peekLaw1 : ℚ :=
  ∑ u : Fin 4, if peekToken u = 1 then (1 / 4 : ℚ) else 0

theorem peek_law_1 : peekLaw1 = 0 := by
  norm_num [peekLaw1, peekToken, peekAccepted, peekDraft, peekResidual, Fin.sum_univ_four]

theorem peek_not_target : peekLaw1 ≠ p2 1 := by
  rw [peek_law_1]; norm_num [p2]

/-- Control: fixed draft `d = 0` with same u grid emits `(1/2,1/2)` exactly. -/
def fixedToken (u : Fin 4) : Fin 2 :=
  if u.val < 2 then 0 else 1

def fixedLaw1 : ℚ :=
  ∑ u : Fin 4, if fixedToken u = 1 then (1 / 4 : ℚ) else 0

theorem fixed_law_1 : fixedLaw1 = 1 / 2 := by
  norm_num [fixedLaw1, fixedToken, Fin.sum_univ_four]


/-- Exhaustive finite-grid test (no kernel table shortcut): draft `d ∈ Fin 3` with
`q = 1/3`, threshold `u=k/6 < p_d/q_d`, residual concentrated on token 0 on reject.
18 equally likely `(d,k)` pairs reproduce `p3` exactly. -/
def gridAccept (d : Fin 3) (k : Fin 6) : Bool :=
  if ((k.val : ℚ) / 6) < p3 d / q3 d then true else false

def gridToken (d : Fin 3) (k : Fin 6) : Fin 3 :=
  if gridAccept d k then d else 0

def gridLaw (t : Fin 3) : ℚ :=
  ∑ d : Fin 3, ∑ k : Fin 6,
    if gridToken d k = t then (1 / 18 : ℚ) else 0

theorem grid_law_0 : gridLaw 0 = 1 / 2 := by
  norm_num [gridLaw, gridToken, gridAccept, p3, q3, Fin.sum_univ_three,
    Fin.sum_univ_six]

theorem grid_law_1 : gridLaw 1 = 1 / 3 := by
  norm_num [gridLaw, gridToken, gridAccept, p3, q3, Fin.sum_univ_three,
    Fin.sum_univ_six]

theorem grid_law_2 : gridLaw 2 = 1 / 6 := by
  norm_num [gridLaw, gridToken, gridAccept, p3, q3, Fin.sum_univ_three,
    Fin.sum_univ_six]

#print axioms step_marginal
#print axioms grid_law_0
#print axioms q_mul_acceptProb
#print axioms threshold_iff
#print axioms adaptive_prefix_len_one
#print axioms obsMass_marginal
#print axioms residualMass_eq_sub_acceptMass
#print axioms oneHot_residual
#print axioms adaptive_prefix_law
#print axioms adaptive_prefix_law_censored
#print axioms conditional_next_token
#print axioms adaptive_two_step_exact
#print axioms adaptive_two_step_censored
#print axioms backoff_then_probe
#print axioms naive_residual_law_0
#print axioms peek_token_zero
#print axioms accepted_p3_q3_0

end AdaptiveSpec
