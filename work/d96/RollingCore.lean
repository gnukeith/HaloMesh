/- D96 mechanized core for the B07 rolling-floor certificate and separating cases.

   Integer nanoseconds, exact Nat arithmetic. No floats, no Mathlib, no sorry.
   The core separates:
     * delivery: future token counts meet owed tokens at m = ceil(owed*den/num);
     * producer: each future step duration <= c_cheap, so finishAfter <= f + m*c;
     * policy: r <= rowsBefore(tMax, now, fixed, row, err) bounds a step finish;
   and records concrete arithmetic counterexamples for progress, rate, startup,
   offer-token window length, missed-step clear, and slot-cap omission. -/

namespace D96

def W : Nat := 10_000_000_000
def FLOOR : Nat := 400
def CHUNK_MIN : Nat := 16

/-- `ceil(owed * den / num)`, matching B07 `steps_for_rate` for positive `num`. -/
def stepsForRate (owed num den : Nat) : Nat :=
  (owed * den + num - 1) / num

theorem stepsForRate_mul_ge (owed num den : Nat) (hnum : 0 < num) :
    owed * den ≤ stepsForRate owed num den * num := by
  unfold stepsForRate
  have hdm := Nat.div_add_mod (owed * den + num - 1) num
  have hr := Nat.mod_lt (owed * den + num - 1) hnum
  rw [Nat.mul_comm ((owed * den + num - 1) / num) num]
  omega

theorem stepsForRate_le (owed num den m : Nat) (hnum : 0 < num)
    (h : owed * den ≤ m * num) :
    stepsForRate owed num den ≤ m := by
  unfold stepsForRate
  rw [Nat.div_le_iff_le_mul hnum]
  omega

def listSum : List Nat → Nat
  | [] => 0
  | x :: xs => x + listSum xs

/-- Finish time after a sequence of future step durations. -/
def finishAfter (t : Nat) : List Nat → Nat
  | [] => t
  | d :: ds => finishAfter (t + d) ds

theorem finishAfter_le (t c : Nat) (ds : List Nat)
    (h : ∀ d ∈ ds, d ≤ c) :
    finishAfter t ds ≤ t + c * ds.length := by
  induction ds generalizing t with
  | nil => simp [finishAfter]
  | cons d ds ih =>
      have hd : d ≤ c := h d (List.Mem.head ds)
      have hds : ∀ x ∈ ds, x ≤ c := by
        intro x hx
        exact h x (List.Mem.tail d hx)
      have hrec := ih (t + d) hds
      simp [finishAfter]
      rw [Nat.mul_add]
      omega

/-- Delivery assumption D2: over `stepsForRate owed num den` future steps,
   cumulative tokens satisfy the rational rate `sum * den >= steps * num`. -/
theorem delivery_from_rate_bound (owed num den : Nat) (delivs : List Nat)
    (hnum : 0 < num) (hden : 0 < den)
    (hlen : delivs.length = stepsForRate owed num den)
    (hrate : delivs.length * num ≤ listSum delivs * den) :
    owed ≤ listSum delivs := by
  have hceil := stepsForRate_mul_ge owed num den hnum
  have hr : stepsForRate owed num den * num ≤ listSum delivs * den := by
    rw [← hlen]
    exact hrate
  have hmul : owed * den ≤ listSum delivs * den :=
    Nat.le_trans hceil hr
  exact Nat.le_of_mul_le_mul_right hmul hden

/-- Producer assumption P: `durs` bounds each future step; `delivs` supplies the
   required owed tokens. Then the finish after `durs` is <= D. -/
theorem debt_certificate_sound
    (f c D owed num den : Nat)
    (delivs durs : List Nat)
    (hm : durs.length = stepsForRate owed num den)
    (hdeliv : owed ≤ listSum delivs)
    (hdurs : ∀ d ∈ durs, d ≤ c)
    (hbound : f + stepsForRate owed num den * c ≤ D) :
    finishAfter f durs ≤ D ∧ owed ≤ listSum delivs := by
  constructor
  · have hle := finishAfter_le f c durs hdurs
    rw [hm, Nat.mul_comm c (stepsForRate owed num den)] at hle
    omega
  · exact hdeliv

theorem debt_certificate_from_rate
    (f c D owed num den : Nat)
    (hnum : 0 < num) (hden : 0 < den)
    (delivs durs : List Nat)
    (hm : durs.length = stepsForRate owed num den)
    (hlen : delivs.length = durs.length)
    (hrate : delivs.length * num ≤ listSum delivs * den)
    (hdurs : ∀ d ∈ durs, d ≤ c)
    (hbound : f + stepsForRate owed num den * c ≤ D) :
    finishAfter f durs ≤ D ∧ owed ≤ listSum delivs := by
  have hdel : owed ≤ listSum delivs := by
    apply delivery_from_rate_bound owed num den delivs hnum hden
    · rw [hlen, hm]
    · exact hrate
  exact debt_certificate_sound f c D owed num den delivs durs hm hdel hdurs hbound

def rowsBefore (tMax now fixed row err : Nat) : Nat :=
  if row = 0 then 0
  else if tMax ≤ now + fixed + err then 0
  else (tMax - (now + fixed + err)) / row

/-- Exactness of B07 `rows_before`: a positive row grant `r` implies the upper
   finish `now + fixed + err + r*row` is at or before `tMax`. -/
theorem rowsBefore_spec (tMax now fixed row err r : Nat)
    (hrow : 0 < row) (hrpos : 0 < r)
    (hr : r ≤ rowsBefore tMax now fixed row err) :
    now + fixed + err + r * row ≤ tMax := by
  unfold rowsBefore at hr
  by_cases hrow0 : row = 0
  · simp [hrow0] at hr
    omega
  · by_cases hle : tMax ≤ now + fixed + err
    · simp [hrow0, hle] at hr
      omega
    · simp [hrow0, hle] at hr
      have hmul : r * row ≤ (tMax - (now + fixed + err)) / row * row :=
        Nat.mul_le_mul_right row hr
      have hdiv : (tMax - (now + fixed + err)) / row * row ≤
          tMax - (now + fixed + err) := Nat.div_mul_le_self _ _
      have hlt : now + fixed + err < tMax := Nat.lt_of_not_ge hle
      omega

/-- Combined policy+producer upper bound. -/
theorem producer_and_grant_fit
    (debtMax now fixed row err r actualFinish : Nat)
    (hrow : 0 < row) (hrpos : 0 < r)
    (hr : r ≤ rowsBefore debtMax now fixed row err)
    (hprod : actualFinish ≤ now + fixed + err + r * row) :
    actualFinish ≤ debtMax :=
  Nat.le_trans hprod (rowsBefore_spec debtMax now fixed row err r hrow hrpos hr)

/-- Current step delivery assumption D1 discharges ranks <= n + b. -/
theorem current_step_discharges (n b beta k f D : Nat)
    (hb : b ≤ beta) (hk : k ≤ n + b) (hf : f ≤ D) :
    k ≤ n + beta ∧ f ≤ D :=
  ⟨by omega, hf⟩

/-- Open bill arithmetic: remaining owed plus planned current delivery reaches k. -/
theorem open_bill_rank_met (n b owed k sumFuture : Nat)
    (hk : k = n + b + owed) (hdeliv : owed ≤ sumFuture) :
    k ≤ n + b + sumFuture := by
  omega

def floorOk (c num den margin : Nat) : Prop :=
  stepsForRate FLOOR num den * c + margin ≤ W

def minChunkCost (decodeEst fixedNs rowEst nDec minRows err : Nat) : Nat :=
  decodeEst + fixedNs + rowEst * nDec + err + minRows * rowEst

def lenOk (length count : Nat) : Bool :=
  length ≤ FLOOR && length == (if count < FLOOR then count else FLOOR)

def gapClears (lastOk step : Nat) : Bool := lastOk + 1 != step

/-- Progress separation at actual parameters: floor-feasible, but the steady
   B07 debt slack (W - 399*c = 28.99 ms) cannot fit a 16-row chunk whose
   overhead over the cheap step is 19 ms (total 43.99 ms); rowsBefore = 1 < 16. -/
theorem progress_slack_separation :
    floorOk 24_990_000 1 1 0 ∧
    minChunkCost 24_990_000 2_000_000 1_000_000 1 16 0 = 43_990_000 ∧
    W - 399 * 24_990_000 = 28_990_000 ∧
    W - 399 * 24_990_000 < minChunkCost 24_990_000 2_000_000 1_000_000 1 16 0 ∧
    rowsBefore W (399 * 24_990_000) 27_990_000 1_000_000 0 = 1 ∧
    rowsBefore W (399 * 24_990_000) 27_990_000 1_000_000 0 < CHUNK_MIN := by
  unfold floorOk minChunkCost rowsBefore stepsForRate W FLOOR CHUNK_MIN
  decide

/-- Bursty rate separation: c=25.1 ms is floor-feasible at past rate 2/step
   (200*c = 5.02 s <= W) and floor-infeasible at future rate 1/step
   (399*c = 10.0149 s > W). -/
theorem bursty_rate_separation :
    floorOk 25_100_000 2 1 0 ∧
    ¬ floorOk 25_100_000 1 1 0 ∧
    stepsForRate 399 2 1 = 200 ∧
    stepsForRate 399 1 1 = 399 ∧
    200 * 25_100_000 ≤ W ∧
    W < 399 * 25_100_000 := by
  unfold floorOk stepsForRate W FLOOR
  decide

/-- Startup equality / offer censoring / missed-step arithmetic:
   count=399, b=1 leaves zero startup owed so non-strict bound is W, while
   strict is W-1; real DecodeWindow without the offer token has len 399 but
   count 400 and fails len_ok; after 400 decode tokens len_ok passes again. -/
theorem startup_and_window_separation :
    stepsForRate (FLOOR - (399 + 1)) 1 1 = 0 ∧
    (0 + W - 0) = W ∧
    W - 1 < W ∧
    lenOk 399 400 = false ∧
    lenOk 400 401 = true ∧
    lenOk 399 399 = true ∧
    gapClears 400 402 = true ∧
    gapClears 400 401 = false := by
  unfold stepsForRate W FLOOR lenOk gapClears
  decide

/-- Producer overshoot separation: at c=24.5 ms the debt boundary is W-now =
   224.5 ms; 190 rows at fixed 34.5 ms and 1 ms/row land exactly on W. Future
   399 cheap steps then land exactly at due; a 1 ms producer overshoot misses. -/
theorem producer_overshoot_separation :
    floorOk 24_500_000 1 1 0 ∧
    rowsBefore W (399 * 24_500_000) 34_500_000 1_000_000 0 = 190 ∧
    (399 * 24_500_000) + 34_500_000 + 190 * 1_000_000 = W ∧
    W + 399 * 24_500_000 = (399 * 24_500_000) + W ∧
    W + 1_000_000 + 399 * 24_500_000 > (399 * 24_500_000) + W := by
  unfold floorOk rowsBefore stepsForRate W FLOOR
  decide

/-- Slot-cap active-set separation: D2 has tMax=W-1, debtMax=W-c at now=9.985s;
   included (2 decoders, fixed 9ms, row 1ms) rows <= 5 < 16; omitted guard
   sees only D1 (debtMax 17.99s) and cap 16, granting 16 rows whose mixed
   finish 10.008s exceeds D2's 9.999999999s deadline. -/
theorem slot_omission_separation :
    rowsBefore 9_999_999_999 9_985_000_000 9_000_000 1_000_000 0 = 5 ∧
    rowsBefore 9_995_000_000 9_985_000_000 9_000_000 1_000_000 0 = 1 ∧
    rowsBefore 9_999_999_999 9_985_000_000 9_000_000 1_000_000 0 < CHUNK_MIN ∧
    rowsBefore 17_990_000_000 9_985_000_000 8_000_000 1_000_000 0 ≥ CHUNK_MIN ∧
    9_985_000_000 + 5_000_000 + 2_000_000 + 16 * 1_000_000 = 10_008_000_000 ∧
    9_999_999_999 < 10_008_000_000 := by
  unfold rowsBefore CHUNK_MIN
  decide

#print axioms stepsForRate_mul_ge
#print axioms stepsForRate_le
#print axioms finishAfter_le
#print axioms delivery_from_rate_bound
#print axioms debt_certificate_sound
#print axioms debt_certificate_from_rate
#print axioms rowsBefore_spec
#print axioms producer_and_grant_fit
#print axioms current_step_discharges
#print axioms progress_slack_separation
#print axioms bursty_rate_separation
#print axioms producer_overshoot_separation
#print axioms startup_and_window_separation
#print axioms slot_omission_separation

end D96
