import Mathlib.Basic.Real.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Range
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

namespace Rolling
open Finset

/-- Times in seconds on a single clock. Only indices strictly below size are used. -/
structure Trace where
  offer : ℝ
  stop : ℝ
  size : ℕ
  time : ℕ → ℝ
  ordered : ∀ i j, i ≤ j → j < size → time i ≤ time j
  starts : ∀ i, i < size → offer ≤ time i
  ends : ∀ i, i < size → time i ≤ stop

variable (x : Trace)

noncomputable def before (s : ℝ) := ((range x.size).filter fun i => x.time i < s).card

def EveryWindow : Prop :=
  ∀ s : ℝ, x.offer ≤ s → s + 10 ≤ x.stop →
    400 ≤ ((range x.size).filter fun i => s ≤ x.time i ∧ x.time i < s + 10).card

/-- Each rank counts a token, even if many share an instant. -/
theorem rank (s : ℝ) (i : ℕ) :
    i < before x s ↔ i < x.size ∧ x.time i < s := by
  unfold before
  constructor
  · intro h
    by_contra bad
    have sub : (range x.size).filter (fun j => x.time j < s) ⊆ range i := by
      intro j hj
      obtain ⟨hj, hjs⟩ := mem_filter.mp hj
      have hn := mem_range.mp hj
      apply mem_range.mpr
      by_contra! hij
      exact bad ⟨lt_of_le_of_lt hij hn, lt_of_le_of_lt (x.ordered i j hij hn) hjs⟩
    exact (not_le.mpr h) (by simpa using card_le_card sub)
  · rintro ⟨hi, his⟩
    have sub : range (i+1) ⊆ (range x.size).filter (fun j => x.time j < s) := by
      intro j hj
      have hji := Nat.le_of_lt_succ (mem_range.mp hj)
      exact mem_filter.mpr ⟨mem_range.mpr (lt_of_le_of_lt hji hi),
        lt_of_le_of_lt (x.ordered j i hji hi) his⟩
    have h := card_le_card sub
    rw [card_range] at h
    exact h

theorem counting : EveryWindow x ↔
    ∀ s : ℝ, x.offer ≤ s → s + 10 ≤ x.stop → before x s + 399 < before x (s+10) := by
  unfold EveryWindow
  have split (s : ℝ) : before x s +
      ((range x.size).filter fun i => s ≤ x.time i ∧ x.time i < s + 10).card =
      before x (s+10) := by
    have h := card_filter_add_card_filter_not
      (s := (range x.size).filter fun i => x.time i < s+10) (fun i => x.time i < s)
    have reduce (i : ℕ) : (x.time i < s+10 ∧ x.time i < s) ↔ x.time i < s := by
      constructor
      · exact And.right
      · intro hi
        exact ⟨by linarith, hi⟩
    have flip (i : ℕ) : (x.time i < s+10 ∧ s ≤ x.time i) ↔ (s ≤ x.time i ∧ x.time i < s+10) := and_comm
    simpa only [before, filter_filter, reduce, not_lt, flip] using h
  constructor <;> intro h s hs he <;> specialize h s hs he <;> have := split s <;> omega

def Deadlines : Prop :=
  (x.offer + 10 ≤ x.stop → 399 < x.size ∧ x.time 399 < x.offer + 10) ∧
  (∀ i, i < x.size → x.time i + 10 < x.stop →
    i + 400 < x.size ∧ x.time (i+400) ≤ x.time i + 10)

theorem exact_criterion : EveryWindow x ↔ Deadlines x := by
  rw [counting]
  constructor
  · intro h
    constructor
    · intro full
      exact (rank x _ 399).mp (by have := h x.offer le_rfl full; omega)
    · intro i hi due
      have late (s : ℝ) (hs : x.time i < s) (he : s + 10 ≤ x.stop) :
          i + 400 < x.size ∧ x.time (i+400) < s+10 := by
        have hp := (rank x s i).mpr ⟨hi, hs⟩
        have hr := h s (le_trans (x.starts i hi) hs.le) he
        exact (rank x _ _).mp (by omega)
      refine ⟨(late (x.stop - 10) (by linarith) (by linarith)).1, ?_⟩
      by_contra! missed
      let s := min (x.stop - 10) (x.time (i+400) - 10)
      have hs : x.time i < s := lt_min (by linarith) (by linarith)
      have a : s ≤ x.stop - 10 := min_le_left _ _
      have b : s ≤ x.time (i+400) - 10 := min_le_right _ _
      have := (late s hs (by linarith)).2
      linarith
  · rintro ⟨first, next⟩ s hs he
    rw [rank]
    cases h : before x s with
    | zero =>
      obtain ⟨hn, ht⟩ := first (by linarith)
      exact ⟨hn, by change x.time 399 < _; linarith⟩
    | succ i =>
      obtain ⟨hn, ht⟩ := (rank x s i).mp (by omega)
      obtain ⟨hj, hjt⟩ := next i hn (by linarith)
      rw [show i.succ + 399 = i + 400 by omega]
      exact ⟨hj, by linarith⟩

#print axioms rank
#print axioms counting
#print axioms exact_criterion

/-- A bill asks for k total tokens by d. A positive startup margin makes it strict. -/
def Bill (margin : ℝ) (n k : ℕ) (d : ℝ) : Prop :=
  (k = 400 ∧ d = x.offer + 10 - margin) ∨
  ∃ i, i < n ∧ k = i + 401 ∧ d = x.time i + 10

/-- p is a certified recovery period per token. n counts all tokens already seen. -/
def Ledger (p margin : ℝ) (n : ℕ) (now : ℝ) : Prop :=
  ∀ k d, Bill x margin n k d →
    (k ≤ n → x.time (k-1) ≤ d) ∧ (n < k → now + ↑(k-n) * p ≤ d)

/-- b is a lower bound on new tokens. upper includes upward timing error. -/
def Guard (p margin : ℝ) (n b : ℕ) (upper : ℝ) : Prop :=
  ∀ k d, Bill x margin n k d → n < k → upper + ↑(k-(n+b)) * p ≤ d

variable {x} {p margin : ℝ} {n m b : ℕ} {now finish estimate err jitter : ℝ}

theorem initial (h : 400*p + margin ≤ 10) : Ledger x p margin 0 x.offer := by
  rintro k d (⟨rfl,rfl⟩ | ⟨i, hi, _⟩)
  · constructor
    · intro hzero
      omega
    · intro _
      simp only [Nat.sub_zero, Nat.cast_ofNat]
      linarith
  · omega

/-- The certified one-token pure step always fits existing debts. -/
theorem recovery (l : Ledger x p margin n now) : Guard x p margin n 1 (now+p) := by
  intro k d bill owed
  have h := (l k d bill).2 owed
  rw [show k-n = k-(n+1)+1 by omega, Nat.cast_add, Nat.cast_one] at h
  linarith

/-- A step may deliver no tokens, one token, or an arbitrary burst. -/
theorem advance (hp : 0 < p) (hj : jitter + 400*p ≤ 10)
    (l : Ledger x p margin n now)
    (g : Guard x p margin n b (estimate+err))
    (service : finish ≤ estimate+err) (count : n+b ≤ m)
    (batch : ∀ i, n ≤ i → i < m → x.time i ≤ finish ∧ finish ≤ x.time i + jitter) :
    Ledger x p margin m finish := by
  intro k d bill
  by_cases old : Bill x margin n k d
  · by_cases paid : k ≤ n
    · exact ⟨fun _ => (l k d old).1 paid, fun h => by omega⟩
    have h := g k d old (by omega)
    constructor
    · intro done
      have pos : 0 < k := by omega
      have ht := (batch (k-1) (by omega) (by omega)).1
      have hnonneg := mul_nonneg (Nat.cast_nonneg (α := ℝ) (k-(n+b))) hp.le
      linarith
    · intro _
      have hle : k-m ≤ k-(n+b) := by omega
      have hm := mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hle) hp.le
      linarith
  · rcases bill with first | ⟨i, hi, rfl, rfl⟩
    · exact (old (Or.inl first)).elim
    have hni : n ≤ i := by
      by_contra! h
      exact old (Or.inr ⟨i,h,rfl,rfl⟩)
    have ht := (batch i hni hi).2
    constructor
    · intro done
      have ht' := (batch (i+401-1) (by omega) (by omega)).1
      linarith
    · intro _
      have hle : i+401-m ≤ 400 := by omega
      have hm := mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hle) hp.le
      rw [Nat.cast_ofNat] at hm
      linarith

/-- Include elapsed time through stop, even if no final token was produced. -/
theorem certified (hp : 0 < p) (hm : 0 < margin)
    (l : Ledger x p margin x.size x.stop) : EveryWindow x := by
  have settle (k : ℕ) (d : ℝ) (bill : Bill x margin x.size k d) (due : d < x.stop) :
      k ≤ x.size ∧ x.time (k-1) ≤ d := by
    have paid : k ≤ x.size := by
      by_contra! miss
      have h := (l k d bill).2 miss
      have := mul_nonneg (Nat.cast_nonneg (α := ℝ) (k-x.size)) hp.le
      linarith
    exact ⟨paid, (l k d bill).1 paid⟩
  apply (exact_criterion x).mpr
  constructor
  · intro full
    obtain ⟨hn, ht⟩ := settle 400 (x.offer+10-margin) (Or.inl ⟨rfl,rfl⟩) (by linarith)
    change x.time 399 ≤ _ at ht
    exact ⟨by omega, by linarith⟩
  · intro i hi due
    obtain ⟨hn, ht⟩ := settle (i+401) (x.time i+10) (Or.inr ⟨i,hi,rfl,rfl⟩) due
    exact ⟨by omega, ht⟩

#print axioms initial
#print axioms recovery
#print axioms advance
#print axioms certified

/-- A finite prefix of the schedule, from the offer. No phase resets. -/
inductive Run (x : Trace) (p margin : ℝ) : ℕ → ℝ → Prop where
  | start : Run x p margin 0 x.offer
  | step {n m b : ℕ} {now finish estimate err jitter : ℝ}
      (prior : Run x p margin n now)
      (clock : now ≤ finish) (valid : m ≤ x.size)
      (hj : jitter + 400*p ≤ 10)
      (g : Guard x p margin n b (estimate+err))
      (service : finish ≤ estimate+err) (count : n+b ≤ m)
      (batch : ∀ i, n ≤ i → i < m → x.time i ≤ finish ∧ finish ≤ x.time i + jitter) :
      Run x p margin m finish

theorem all_steps (hp : 0 < p) (hm : 0 < margin) (budget : 400*p + margin ≤ 10)
    (run : Run x p margin x.size x.stop) : EveryWindow x := by
  have inv {k t} (r : Run x p margin k t) : Ledger x p margin k t := by
    induction r with
    | start => exact initial budget
    | step _ _ _ hj g service count batch ih => exact advance hp hj ih g service count batch
  exact certified hp hm (inv run)

/-- Conservative deadline testing with uncertain past and future timestamps.
    The estimate of each earlier anchor may be late by e. -/
theorem error_guard (anchor : ℕ → ℝ) (e : ℝ)
    (past : ∀ k d, Bill x margin n k d → anchor k ≤ d + e)
    (test : ∀ k d, Bill x margin n k d → n < k →
      estimate + err + e + ↑(k-(n+b)) * p ≤ anchor k) :
    Guard x p margin n b (estimate+err) := by
  intro k d bill owed
  linarith [past k d bill, test k d bill owed]

#print axioms all_steps
#print axioms error_guard

/- v3d, one decoder, empty ring, cold chosen, reserved tool, age zero,
   250 ms budget, request and remaining cap ≥512, integer microseconds. -/
def emptyGrant (decode row tx : ℕ) : Option ℕ :=
  let tok := min 40000 (max 100 tx)
  let fixed := decode + 2000 + row
  let minimum := fixed + row*16
  let steps := (40000+tok-1)/tok
  let windowCap := minimum + (10000000-minimum*steps)/2
  let tool := max minimum (min (min (fixed+512*row) (250000-minimum)) windowCap)
  let pace := min 250000 (10000000*tok/40000)
  let rows := min 512 ((min (250000-tool) pace - fixed)/row)
  if row = 0 ∨ minimum*steps + (tool-minimum)*2 > 10000000 ∨
      minimum+tool > 250000 ∨ rows < 16 then none else some rows

theorem choices : emptyGrant 10000 250 100 = some 51 ∧
    emptyGrant 10000 250 400 = some 351 ∧ emptyGrant 70400 1390 100 = none := by decide

/-- 400 prior commits every 25 ms starting at zero. Next step starts at 9.976 s. -/
def us (rows i : ℕ) := if i < 400 then 25000*i else 9976000 + 12250 + rows*250

noncomputable def witness : Trace where
  offer := 0
  stop := 10002/1000
  size := 401
  time i := (us 51 i : ℝ)/1000000
  ordered := by
    intro i j hij hj
    apply div_le_div_of_nonneg_right _ (by norm_num)
    apply Nat.cast_le.mpr
    unfold us
    split_ifs <;> omega
  starts := by
    intro i _
    exact div_nonneg (Nat.cast_nonneg _) (by norm_num)
  ends := by
    intro i hi
    have hu : us 51 i ≤ 10001000 := by unfold us; split <;> omega
    have hv : (us 51 i : ℝ) ≤ 10001000 := by exact_mod_cast hu
    linarith

theorem missed : emptyGrant 10000 250 100 = some 51 ∧
    ¬ EveryWindow witness ∧
    ¬ Guard witness (1/50) (1/1000) 400 1 (witness.time 400) := by
  refine ⟨choices.1, ?_, ?_⟩
  · intro h
    have due := ((exact_criterion witness).mp h).2 0 (by decide)
      (by norm_num [witness, us])
    norm_num [witness, us] at due
  · intro g
    have h := g 401 (witness.time 0+10) (Or.inr ⟨0,by decide,rfl,rfl⟩) (by decide)
    norm_num [witness, us] at h

#print axioms choices
#print axioms witness
#print axioms missed

/-- With 6 ms decode, 1 ms/row and one token/step, the minimum, pace and
    reserved tool all cost 25 ms. n previous mixed records, j zero-based.
    The initial token delivered by prefill is absent. The common delay from
    that token to the first mixed decision cancels in both elapsed times. -/
theorem mixed_deadlines (n : ℕ) (hn : n < 400) :
    emptyGrant 6000 1000 100 = some 16 ∧
    (0 < n → 10000000 - (25000*(n-1) + 25000) - 25000*(400-n-1) = 25000) ∧
    (∀ j, j < n → 10000000 - 25000*(n-j-1) - 25000*(400-n+j) = 25000) := by
  refine ⟨by decide, ?_, ?_⟩ <;> intros <;> omega

theorem delayed_first_mixed (ht : x.time 0 = 0) (hn : 400 < x.size)
    (hsteps : ∀ i, 0 < i → i ≤ 400 → x.time i = 1/1000 + (i : ℝ)/40) :
    ¬ EveryWindow x := by
  intro h
  have last := hsteps 400 (by decide) le_rfl
  norm_num at last
  have he := x.ends 400 hn
  have due := ((exact_criterion x).mp h).2 0 (by omega) (by linarith)
  have hm : x.time 400 ≤ x.time 0 + 10 := due.2
  linarith

#print axioms mixed_deadlines
#print axioms delayed_first_mixed
end Rolling
