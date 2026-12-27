module
prelude
public import Expected
public import Anneal.MirSymExec
public import Anneal.MirWp.Scalars
public import Anneal.MirWp.MarkerCrate
public import Anneal.MirTotal.Ops
public import Anneal.PureLift.BvLin
import Init.Omega
import Init.RCases
import Init.Data.List.Lemmas
import Init.Data.Nat.Power2.Bitwise
import Init.Data.Nat.Bitwise.Lemmas

namespace Proof

open Trusted.MirAst Trusted.MirSemantics Anneal.MirSymExec Anneal.MirWp
open Anneal.MirTotal Anneal.PureLift.BvLin Anneal.MirWp.MarkerCrate

/-! ## Symbolic environment decoding helpers -/

noncomputable def envBits (env : SymEnv) (i : Nat) : BitVec 128 :=
  match env i with
  | .scalar sv => sv.bits
  | _ => BitVec.ofNat 128 0

noncomputable def envU32 (env : SymEnv) (i : Nat) : Nat :=
  (truncateBits .i32 (envBits env i)).toNat

noncomputable def envU64 (env : SymEnv) (i : Nat) : Nat :=
  (truncateBits .i64 (envBits env i)).toNat

noncomputable def envBool (env : SymEnv) (i : Nat) : Bool :=
  match env i with
  | .bool b => b
  | _ => false

theorem pow32 : Nat.pow 2 32 = 4294967296 := by decide
theorem pow64 : Nat.pow 2 64 = 18446744073709551616 := by decide

theorem truncateBits_zero (w : IntWidth) :
    truncateBits w (BitVec.ofNat 128 0) = BitVec.ofNat 128 0 := by
  apply truncateBits_of_toNat_lt
  rw [bv_toNat_ofNat]
  have h : Nat.mod 0 (Nat.pow 2 128) = 0 := Nat.zero_mod _
  rw [h]
  cases w <;> decide

theorem symVarU32_eval (env : SymEnv) (i : Nat) :
    SymScalar.eval env (.var i .i32 false) =
      ⟨.i32, false, truncateBits .i32 (envBits env i)⟩ := by
  cases hEnv : env i with
  | scalar sv =>
    dsimp only [SymScalar.eval, envBits]
    rw [hEnv]
    dsimp only
    rw [truncateBitsComp_eq]
  | _ =>
    dsimp only [SymScalar.eval, envBits]
    rw [hEnv]
    dsimp only
    rw [truncateBits_zero]

theorem symVarU64_eval (env : SymEnv) (i : Nat) :
    SymScalar.eval env (.var i .i64 false) =
      ⟨.i64, false, truncateBits .i64 (envBits env i)⟩ := by
  cases hEnv : env i with
  | scalar sv =>
    dsimp only [SymScalar.eval, envBits]
    rw [hEnv]
    dsimp only
    rw [truncateBitsComp_eq]
  | _ =>
    dsimp only [SymScalar.eval, envBits]
    rw [hEnv]
    dsimp only
    rw [truncateBits_zero]

theorem symVarBool_eval (env : SymEnv) (i : Nat) :
    SymBool.eval env (.var i) = envBool env i := by
  dsimp only [SymBool.eval, envBool]
  cases env i <;> rfl

theorem valU32_symVar (env : SymEnv) (i : Nat) :
    Spec.valU32 (.scalar (SymScalar.eval env (.var i .i32 false))) =
      some (envU32 env i) := by
  unfold Spec.valU32 envU32
  rw [symVarU32_eval]
  dsimp only
  rw [truncateBits_idem]

theorem valU64_symVar (env : SymEnv) (i : Nat) :
    Spec.valU64 (.scalar (SymScalar.eval env (.var i .i64 false))) =
      some (envU64 env i) := by
  unfold Spec.valU64 envU64
  rw [symVarU64_eval]
  dsimp only
  rw [truncateBits_idem]

theorem valBool_symVar (env : SymEnv) (i : Nat) :
    Spec.valBool (.bool (SymBool.eval env (.var i))) = some (envBool env i) := by
  unfold Spec.valBool
  rw [symVarBool_eval]

theorem envU32_lt (env : SymEnv) (i : Nat) : envU32 env i < Nat.pow 2 32 := by
  unfold envU32
  rw [toNat_truncateBits]
  exact Nat.mod_lt _ (intWidth_modulus_pos .i32)

theorem envU64_lt (env : SymEnv) (i : Nat) : envU64 env i < Nat.pow 2 64 := by
  unfold envU64
  rw [toNat_truncateBits]
  exact Nat.mod_lt _ (intWidth_modulus_pos .i64)


/-! ## Symbolic argument templates and coverage -/

noncomputable def symVarForTy (id : Nat) (ty : MirTy) : SymVal :=
  match ty with
  | .int w s => .scalar (.var id w s)
  | .bool => .bool (.var id)
  | _ => .conc .unit

noncomputable def symTemplateFrom (base : Nat) : List MirTy → List SymVal
  | [] => []
  | ty :: rest => symVarForTy base ty :: symTemplateFrom (base + 1) rest

def nthVal : List Val → Nat → Val
  | v :: _, 0 => v
  | _ :: rest, i + 1 => nthVal rest i
  | [], _ => .unit

def argsEnv (args : List Val) : SymEnv := fun i => nthVal args i

inductive SimpleTys : List MirTy → Prop where
  | nil : SimpleTys []
  | int (w : IntWidth) (sgn : Bool) (rest : List MirTy) : SimpleTys rest → SimpleTys (.int w sgn :: rest)
  | bool (rest : List MirTy) : SimpleTys rest → SimpleTys (.bool :: rest)

noncomputable def TypedEnvFrom (env : SymEnv) (base : Nat) : List MirTy → Prop
  | [] => True
  | ty :: rest =>
    match ty with
    | .int w s =>
      (∃ bits, env base = .scalar ⟨w, s, bits⟩ ∧ truncateBits w bits = bits) ∧
        TypedEnvFrom env (base + 1) rest
    | .bool =>
      (∃ b, env base = .bool b) ∧ TypedEnvFrom env (base + 1) rest
    | _ => False

theorem symVarForTy_eval_int (env : SymEnv) (base : Nat) (w : IntWidth) (s : Bool)
    {bits : BitVec 128}
    (hEnv : env base = .scalar ⟨w, s, bits⟩)
    (hTr : truncateBits w bits = bits) :
    SymVal.eval env (symVarForTy base (.int w s)) = env base := by
  rw [hEnv]
  dsimp only [symVarForTy, SymVal.eval, SymScalar.eval]
  rw [hEnv]
  dsimp only
  rw [truncateBitsComp_eq]
  rw [hTr]

theorem symVarForTy_eval_bool (env : SymEnv) (base : Nat) (b : Bool)
    (hEnv : env base = .bool b) :
    SymVal.eval env (symVarForTy base .bool) = env base := by
  rw [hEnv]
  dsimp only [symVarForTy, SymVal.eval, SymBool.eval]
  rw [hEnv]

theorem typedEnvFrom_of_checkArgsMatch (env : SymEnv) (base : Nat)
    (tys : List MirTy) (args : List Val)
    (hSimple : SimpleTys tys)
    (henv : ∀ i, env (base + i) = nthVal args i)
    (hCheck : checkArgsMatch args tys = true) :
    TypedEnvFrom env base tys := by
  induction hSimple generalizing base args with
  | nil => exact True.intro
  | int w s rest hRest ih =>
    let ⟨v, restArgs, hArgsEq, hv, hRestCheck⟩ := checkArgsMatch_cons_iff.mp hCheck
    subst hArgsEq
    let ⟨bits, hvEq, hTr⟩ := checkVal_int_iff.mp hv
    subst hvEq
    have h0 : env base = .scalar ⟨w, s, bits⟩ := by
      have h := henv 0
      rw [Nat.add_zero] at h
      simpa [nthVal] using h
    refine ⟨⟨bits, h0, hTr⟩, ?_⟩
    apply ih
    · intro i
      have h := henv (i + 1)
      have heq : base + (i + 1) = (base + 1) + i := by omega
      rw [heq] at h
      simpa [nthVal] using h
    · exact hRestCheck
  | bool rest hRest ih =>
    let ⟨v, restArgs, hArgsEq, hv, hRestCheck⟩ := checkArgsMatch_cons_iff.mp hCheck
    subst hArgsEq
    let ⟨b, hvEq⟩ := checkVal_bool_iff.mp hv
    subst hvEq
    have h0 : env base = .bool b := by
      have h := henv 0
      rw [Nat.add_zero] at h
      simpa [nthVal] using h
    refine ⟨⟨b, h0⟩, ?_⟩
    apply ih
    · intro i
      have h := henv (i + 1)
      have heq : base + (i + 1) = (base + 1) + i := by omega
      rw [heq] at h
      simpa [nthVal] using h
    · exact hRestCheck

theorem symTemplateFrom_map_eval_typed (env : SymEnv) (base : Nat)
    (tys : List MirTy) (args : List Val)
    (hSimple : SimpleTys tys)
    (hTyped : TypedEnvFrom env base tys)
    (henv : ∀ i, i < tys.length → env (base + i) = nthVal args i)
    (hlen : args.length = tys.length) :
    (symTemplateFrom base tys).map (SymVal.eval env) = args := by
  induction hSimple generalizing base args with
  | nil =>
    cases args with
    | nil => rfl
    | cons _ _ => simp at hlen
  | int w s rest hRest ih =>
    cases args with
    | nil => simp at hlen
    | cons v restArgs =>
      dsimp only [TypedEnvFrom] at hTyped
      let ⟨⟨bits, hEq, hTr⟩, hRestTyped⟩ := hTyped
      have headEval : SymVal.eval env (symVarForTy base (.int w s)) = v := by
        rw [symVarForTy_eval_int env base w s hEq hTr]
        have hv := henv 0 (by simp)
        rw [Nat.add_zero] at hv
        rw [hv]
        rfl
      rw [symTemplateFrom, List.map_cons, headEval]
      have hTail : (symTemplateFrom (base + 1) rest).map (SymVal.eval env) = restArgs := by
        apply ih
        · exact hRestTyped
        · intro i hi
          have h := henv (i + 1) (by simp only [List.length_cons]; omega)
          have heq : base + (i + 1) = (base + 1) + i := by omega
          rw [heq] at h
          exact h
        · simp at hlen; omega
      rw [hTail]
  | bool rest hRest ih =>
    cases args with
    | nil => simp at hlen
    | cons v restArgs =>
      dsimp only [TypedEnvFrom] at hTyped
      let ⟨⟨b, hEq⟩, hRestTyped⟩ := hTyped
      have headEval : SymVal.eval env (symVarForTy base .bool) = v := by
        rw [symVarForTy_eval_bool env base b hEq]
        have hv := henv 0 (by simp)
        rw [Nat.add_zero] at hv
        rw [hv]
        rfl
      rw [symTemplateFrom, List.map_cons, headEval]
      have hTail : (symTemplateFrom (base + 1) rest).map (SymVal.eval env) = restArgs := by
        apply ih
        · exact hRestTyped
        · intro i hi
          have h := henv (i + 1) (by simp only [List.length_cons]; omega)
          have heq : base + (i + 1) = (base + 1) + i := by omega
          rw [heq] at h
          exact h
        · simp at hlen; omega
      rw [hTail]

theorem symTemplate_cover_of_valid (body : Body) (tys : List MirTy)
    (hTys : (body.locals.drop 1).take body.argumentCount = tys)
    (hSimple : SimpleTys tys) (args : List Val)
    (hValid : ValidEntryArgs body args) :
    (symTemplateFrom 0 tys).map (SymVal.eval (argsEnv args)) = args := by
  have hCheck : checkArgsMatch args tys = true := by
    unfold ValidEntryArgs at hValid
    rw [hTys] at hValid
    exact hValid
  have hLen : args.length = tys.length := checkArgsMatch_length hCheck
  have hTyped : TypedEnvFrom (argsEnv args) 0 tys := by
    apply typedEnvFrom_of_checkArgsMatch (argsEnv args) 0 tys args hSimple
    · intro i
      dsimp [argsEnv]
      rw [Nat.zero_add]
    · exact hCheck
  apply symTemplateFrom_map_eval_typed (argsEnv args) 0 tys args hSimple hTyped
  · intro i _
    dsimp [argsEnv]
    rw [Nat.zero_add]
  · exact hLen


/-! ## Symbolic scalar and boolean evaluation lemmas -/

theorem symBool_bitAnd_eval (env : SymEnv) (a b : SymBool) :
    SymBool.eval env (.bin .bitAnd a b) = (a.eval env && b.eval env) := by
  dsimp only [SymBool.eval]
  rw [evalBinOpComp_eq]
  dsimp only [evalBinOp, BinOp.isShift]

theorem symBool_bitOr_eval (env : SymEnv) (a b : SymBool) :
    SymBool.eval env (.bin .bitOr a b) = (a.eval env || b.eval env) := by
  dsimp only [SymBool.eval]
  rw [evalBinOpComp_eq]
  dsimp only [evalBinOp, BinOp.isShift]

theorem symBool_not_eval (env : SymEnv) (a : SymBool) :
    SymBool.eval env (.not a) = !(a.eval env) := by
  rfl

theorem symCast_unsigned_eval (env : SymEnv) (dstW : IntWidth) (dstS : Bool)
    (srcW : IntWidth) (src : SymScalar) {b : BitVec 128}
    (h : SymScalar.eval env src = ⟨srcW, false, b⟩) :
    SymScalar.eval env (.cast dstW dstS src) =
      ⟨dstW, dstS, BitVec.ofNat 128
        (Nat.mod (Nat.mod b.toNat (intWidthModulus srcW)) (intWidthModulus dstW))⟩ := by
  dsimp only [SymScalar.eval]
  rw [h]
  rw [evalIntToIntCastComp_eq, evalIntToIntCast_unsigned]

theorem symAdd_unsigned_eval (env : SymEnv) (w : IntWidth)
    (lhs rhs : SymScalar) {b1 b2 : BitVec 128}
    (hl : SymScalar.eval env lhs = ⟨w, false, b1⟩)
    (hr : SymScalar.eval env rhs = ⟨w, false, b2⟩)
    (h1 : b1.toNat < intWidthModulus w) (h2 : b2.toNat < intWidthModulus w) :
    SymScalar.eval env (.binOp .add lhs rhs) =
      ⟨w, false, BitVec.ofNat 128
        (Nat.mod (b1.toNat + b2.toNat) (intWidthModulus w))⟩ := by
  dsimp only [SymScalar.eval]
  rw [hl, hr]
  rw [evalBinOpComp_eq, evalBinOp_add_unsigned_eq w h1 h2]

theorem symSub_unsigned_eval (env : SymEnv) (w : IntWidth)
    (lhs rhs : SymScalar) {b1 b2 : BitVec 128}
    (hl : SymScalar.eval env lhs = ⟨w, false, b1⟩)
    (hr : SymScalar.eval env rhs = ⟨w, false, b2⟩)
    (h1 : b1.toNat < intWidthModulus w) (h2 : b2.toNat < intWidthModulus w) :
    SymScalar.eval env (.binOp .sub lhs rhs) =
      ⟨w, false, BitVec.ofNat 128
        (Nat.mod (b1.toNat + (intWidthModulus w - b2.toNat))
          (intWidthModulus w))⟩ := by
  dsimp only [SymScalar.eval]
  rw [hl, hr]
  rw [evalBinOpComp_eq, evalBinOp_sub_unsigned_eq w h1 h2]

theorem symShl_unsigned_eval (env : SymEnv) (w rw_ : IntWidth)
    (lhs rhs : SymScalar) {b1 b2 : BitVec 128}
    (hl : SymScalar.eval env lhs = ⟨w, false, b1⟩)
    (hr : SymScalar.eval env rhs = ⟨rw_, true, b2⟩)
    (h1 : b1.toNat < intWidthModulus w)
    (h2 : b2.toNat < intWidthHalfModulus rw_) :
    SymScalar.eval env (.shift .shl lhs rhs) =
      ⟨w, false, BitVec.ofNat 128
        (Nat.mod (Nat.shiftLeft b1.toNat (Nat.mod b2.toNat w.bitWidth))
          (intWidthModulus w))⟩ := by
  dsimp only [SymScalar.eval]
  rw [hl, hr]
  rw [evalBinOpComp_eq, evalBinOp_shl_unsigned_signed_rhs_eq w rw_ h1 h2]

theorem symShr_unsigned_eval (env : SymEnv) (w rw_ : IntWidth)
    (lhs rhs : SymScalar) {b1 b2 : BitVec 128}
    (hl : SymScalar.eval env lhs = ⟨w, false, b1⟩)
    (hr : SymScalar.eval env rhs = ⟨rw_, true, b2⟩)
    (h1 : b1.toNat < intWidthModulus w)
    (h2 : b2.toNat < intWidthHalfModulus rw_) :
    SymScalar.eval env (.shift .shr lhs rhs) =
      ⟨w, false, BitVec.ofNat 128
        (Nat.shiftRight b1.toNat (Nat.mod b2.toNat w.bitWidth))⟩ := by
  dsimp only [SymScalar.eval]
  rw [hl, hr]
  rw [evalBinOpComp_eq, evalBinOp_shr_unsigned_signed_rhs_eq w rw_ h1 h2]


theorem int_ofNat_beq_decide (a b : Nat) :
    ((Int.ofNat a) == (Int.ofNat b)) = decide (a = b) := by
  change decide (Int.ofNat a = Int.ofNat b) = decide (a = b)
  exact decide_eq_decide.mpr ⟨Int.ofNat.inj, fun h => congrArg Int.ofNat h⟩

theorem int_ofNat_lt_decide (a b : Nat) :
    decide (Int.ofNat a < Int.ofNat b) = decide (a < b) :=
  decide_eq_decide.mpr Int.ofNat_lt

theorem int_ofNat_le_decide (a b : Nat) :
    decide (Int.ofNat a ≤ Int.ofNat b) = decide (a ≤ b) :=
  decide_eq_decide.mpr Int.ofNat_le

theorem int_ofNat_gt_decide (a b : Nat) :
    decide (Int.ofNat a > Int.ofNat b) = decide (a > b) := by
  change decide (Int.ofNat b < Int.ofNat a) = decide (b < a)
  exact decide_eq_decide.mpr Int.ofNat_lt

theorem int_ofNat_ge_decide (a b : Nat) :
    decide (Int.ofNat a ≥ Int.ofNat b) = decide (a ≥ b) := by
  change decide (Int.ofNat b ≤ Int.ofNat a) = decide (b ≤ a)
  exact decide_eq_decide.mpr Int.ofNat_le

theorem int_ofNat_bne_decide (a b : Nat) :
    ((Int.ofNat a) != (Int.ofNat b)) = !decide (a = b) := by
  simp only [bne, int_ofNat_beq_decide]

theorem symBool_cmp_unsigned_eval (env : SymEnv) (op : BinOp) (w : IntWidth)
    (lhs rhs : SymScalar) {b1 b2 : BitVec 128}
    (hl : SymScalar.eval env lhs = ⟨w, false, b1⟩)
    (hr : SymScalar.eval env rhs = ⟨w, false, b2⟩)
    (h1 : b1.toNat < intWidthModulus w) (h2 : b2.toNat < intWidthModulus w)
    (hOp : op = .eq ∨ op = .ne ∨ op = .lt ∨ op = .le ∨ op = .gt ∨ op = .ge) :
    SymBool.eval env (.cmp op lhs rhs) =
      match op with
      | .eq => decide (b1.toNat = b2.toNat)
      | .ne => !decide (b1.toNat = b2.toNat)
      | .lt => decide (b1.toNat < b2.toNat)
      | .le => decide (b1.toNat ≤ b2.toNat)
      | .gt => decide (b1.toNat > b2.toNat)
      | .ge => decide (b1.toNat ≥ b2.toNat)
      | _ => false := by
  dsimp only [SymBool.eval]
  rw [hl, hr]
  rw [evalBinOpComp_eq]
  have hCmp := evalBinOp_cmp_eq w false b1 b2
  have h1' := decodeScalar_unsigned_of_lt (w := w) (b := b1) h1
  have h2' := decodeScalar_unsigned_of_lt (w := w) (b := b2) h2
  cases hOp with
  | inl h => subst h; dsimp only; rw [hCmp.1, h1', h2', int_ofNat_beq_decide]
  | inr h =>
    cases h with
    | inl h => subst h; dsimp only; rw [hCmp.2.1, h1', h2', int_ofNat_bne_decide]
    | inr h =>
      cases h with
      | inl h => subst h; dsimp only; rw [hCmp.2.2.1, h1', h2', int_ofNat_lt_decide]
      | inr h =>
        cases h with
        | inl h => subst h; dsimp only; rw [hCmp.2.2.2.1, h1', h2', int_ofNat_le_decide]
        | inr h =>
          cases h with
          | inl h => subst h; dsimp only; rw [hCmp.2.2.2.2.1, h1', h2', int_ofNat_gt_decide]
          | inr h => subst h; dsimp only; rw [hCmp.2.2.2.2.2, h1', h2', int_ofNat_ge_decide]


/-! ## Generic verification combinators from symbolic execution -/

theorem bodyVerified_of_symRun
    {p : Program} {defId : DefId} {body : Body} {safetyPre : List Val → Prop}
    (hBody : Trusted.MirSemantics.getElem? p.bodies defId = some body)
    (hAdm : BodyStaticAdmitted p body = true)
    (hNoCall : bodyHasAnyCall body = false)
    {tys : List MirTy}
    (hTys : (body.locals.drop 1).take body.argumentCount = tys)
    (hSimple : SimpleTys tys)
    {fuel : Nat} {outVal : SymVal}
    (hRun : symRun body fuel (symEntry body (symTemplateFrom 0 tys)) = .ret outVal) :
    BodyVerified p defId body safetyPre := by
  refine bodyVerified_of_safe hBody hAdm (fun args hValid _ => ?_) hNoCall
  have hMap := symTemplate_cover_of_valid body tys hTys hSimple args hValid
  have hRuns := symRun_entry hRun (argsEnv args)
  rw [hMap] at hRuns
  exact (run_initial_success hRuns).1

theorem contract_of_symRun
    {p : Program} {defId : DefId} {body : Body} {c : FnContract}
    (hBody : Trusted.MirSemantics.getElem? p.bodies defId = some body)
    (hAdm : BodyStaticAdmitted p body = true)
    (hNoCall : bodyHasAnyCall body = false)
    {tys : List MirTy}
    (hTys : (body.locals.drop 1).take body.argumentCount = tys)
    (hSimple : SimpleTys tys)
    {fuel : Nat} {outVal : SymVal}
    (hRun : symRun body fuel (symEntry body (symTemplateFrom 0 tys)) = .ret outVal)
    (hPS : p.panicStrategy = .unwind)
    (hPost : ∀ env : SymEnv,
      c.postReturn { args := (symTemplateFrom 0 tys).map (SymVal.eval env) }
        ⟨outVal.eval env, ⟨[]⟩⟩) :
    BodyContractSatisfied p defId body c := by
  refine ⟨hBody, hAdm, ?_⟩
  intro args hValid _
  have hMap := symTemplate_cover_of_valid body tys hTys hSimple args hValid
  have hRuns : Runs body fuel args (outVal.eval (argsEnv args)) := by
    have h := symRun_entry hRun (argsEnv args)
    rw [hMap] at h
    exact h
  have hTotal : ReturnsTotal p defId args (outVal.eval (argsEnv args)) :=
    total_of_runs hBody hAdm hValid hRuns hNoCall hPS
  dsimp only [ReturnsTotal] at hTotal
  let ⟨hSat, hNDiv, hBeh⟩ := hTotal
  refine ⟨fun _ => hSat.1, fun _ => ⟨?_, fun _ => hNDiv⟩⟩
  intro out hOutBeh
  have hEq := hSat.2 out hOutBeh
  rw [hEq]
  dsimp only [contractTerminalOutSatisfied]
  have hp := hPost (argsEnv args)
  rw [hMap] at hp
  exact hp

theorem bodyVerified_of_symRunPaths
    {p : Program} {defId : DefId} {body : Body} {safetyPre : List Val → Prop}
    (hBody : Trusted.MirSemantics.getElem? p.bodies defId = some body)
    (hAdm : BodyStaticAdmitted p body = true)
    (hNoCall : bodyHasAnyCall body = false)
    {tys : List MirTy}
    (hTys : (body.locals.drop 1).take body.argumentCount = tys)
    (hSimple : SimpleTys tys)
    {fuel : Nat} {paths : List (SymBool × SymVal)}
    (hPaths : symRunPaths body fuel (.lit true)
      (symEntry body (symTemplateFrom 0 tys)) = some paths) :
    BodyVerified p defId body safetyPre := by
  refine bodyVerified_of_safe hBody hAdm (fun args hValid _ => ?_) hNoCall
  have hMap := symTemplate_cover_of_valid body tys hTys hSimple args hValid
  let ⟨res, hMem, hCond, hExec⟩ :=
    symRunPaths_sound (pc := .lit true) rfl hPaths (argsEnv args) rfl
  rw [symEntry_toState, hMap] at hExec
  exact executes_safe hExec

theorem contract_of_symRunPaths
    {p : Program} {defId : DefId} {body : Body} {c : FnContract}
    (hBody : Trusted.MirSemantics.getElem? p.bodies defId = some body)
    (hAdm : BodyStaticAdmitted p body = true)
    (hNoCall : bodyHasAnyCall body = false)
    {tys : List MirTy}
    (hTys : (body.locals.drop 1).take body.argumentCount = tys)
    (hSimple : SimpleTys tys)
    {fuel : Nat} {paths : List (SymBool × SymVal)}
    (hPaths : symRunPaths body fuel (.lit true)
      (symEntry body (symTemplateFrom 0 tys)) = some paths)
    (hPS : p.panicStrategy = .unwind)
    (hPosts : ∀ res, res ∈ paths → ∀ env : SymEnv,
      res.1.eval env = true →
      c.postReturn { args := (symTemplateFrom 0 tys).map (SymVal.eval env) }
        ⟨res.2.eval env, ⟨[]⟩⟩) :
    BodyContractSatisfied p defId body c := by
  refine ⟨hBody, hAdm, ?_⟩
  intro args hValid _
  have hMap := symTemplate_cover_of_valid body tys hTys hSimple args hValid
  let ⟨res, hMem, hCond, hExec⟩ :=
    symRunPaths_sound (pc := .lit true) rfl hPaths (argsEnv args) rfl
  rw [symEntry_toState, hMap] at hExec
  have hTotal : ReturnsTotal p defId args (res.2.eval (argsEnv args)) :=
    total_of_executes hBody hAdm hValid hExec hNoCall hPS
  dsimp only [ReturnsTotal] at hTotal
  let ⟨hSat, hNDiv, hBeh⟩ := hTotal
  refine ⟨fun _ => hSat.1, fun _ => ⟨?_, fun _ => hNDiv⟩⟩
  intro out hOutBeh
  have hEq := hSat.2 out hOutBeh
  rw [hEq]
  dsimp only [contractTerminalOutSatisfied]
  have hp := hPosts res hMem (argsEnv args) hCond
  rw [hMap] at hp
  exact hp


theorem intWidthModulus_i32 : intWidthModulus .i32 = Nat.pow 2 32 := rfl
theorem intWidthModulus_i64 : intWidthModulus .i64 = Nat.pow 2 64 := rfl
theorem intWidthModulus_i128 : intWidthModulus .i128 = Nat.pow 2 128 := rfl

theorem ofNat128_toNat_of_lt {n : Nat} (h : n < Nat.pow 2 128) :
    (BitVec.ofNat 128 n).toNat = n := by
  rw [bv_toNat_ofNat]
  exact Nat.mod_eq_of_lt h

theorem symCastU32U64_eval (env : SymEnv) (i : Nat) :
    SymScalar.eval env (.cast .i64 false (.var i .i32 false)) =
      ⟨.i64, false, BitVec.ofNat 128 (envU32 env i)⟩ := by
  rw [symCast_unsigned_eval env .i64 false .i32 _ (symVarU32_eval env i)]
  unfold envU32
  have hlt : (truncateBits .i32 (envBits env i)).toNat < Nat.pow 2 32 := by
    simpa [envU32] using envU32_lt env i
  have h1 : Nat.mod (truncateBits .i32 (envBits env i)).toNat
      (intWidthModulus .i32) = (truncateBits .i32 (envBits env i)).toNat :=
    Nat.mod_eq_of_lt (by simpa [intWidthModulus_i32] using hlt)
  have h2 : Nat.mod (truncateBits .i32 (envBits env i)).toNat
      (intWidthModulus .i64) = (truncateBits .i32 (envBits env i)).toNat := by
    rw [intWidthModulus_i64]
    apply Nat.mod_eq_of_lt
    have : (truncateBits .i32 (envBits env i)).toNat < 2^32 := by
      simpa [intWidthModulus_i32, pow32] using hlt
    rw [pow64]
    omega
  rw [h1, h2]

theorem symCastU64U32_eval (env : SymEnv) (i : Nat) :
    SymScalar.eval env (.cast .i32 false (.var i .i64 false)) =
      ⟨.i32, false, BitVec.ofNat 128
        (Nat.mod (envU64 env i) (intWidthModulus .i32))⟩ := by
  rw [symCast_unsigned_eval env .i32 false .i64 _ (symVarU64_eval env i)]
  unfold envU64
  have hlt : (truncateBits .i64 (envBits env i)).toNat < Nat.pow 2 64 := by
    simpa [envU64] using envU64_lt env i
  have h1 : Nat.mod (truncateBits .i64 (envBits env i)).toNat
      (intWidthModulus .i64) = (truncateBits .i64 (envBits env i)).toNat :=
    Nat.mod_eq_of_lt (by simpa [intWidthModulus_i64] using hlt)
  rw [h1]

theorem symCastU64U128_eval (env : SymEnv) (i : Nat) :
    SymScalar.eval env (.cast .i128 false (.var i .i64 false)) =
      ⟨.i128, false, BitVec.ofNat 128 (envU64 env i)⟩ := by
  rw [symCast_unsigned_eval env .i128 false .i64 _ (symVarU64_eval env i)]
  unfold envU64
  have hlt : (truncateBits .i64 (envBits env i)).toNat < Nat.pow 2 64 := by
    simpa [envU64] using envU64_lt env i
  have h1 : Nat.mod (truncateBits .i64 (envBits env i)).toNat
      (intWidthModulus .i64) = (truncateBits .i64 (envBits env i)).toNat :=
    Nat.mod_eq_of_lt (by simpa [intWidthModulus_i64] using hlt)
  have h2 : Nat.mod (truncateBits .i64 (envBits env i)).toNat
      (intWidthModulus .i128) = (truncateBits .i64 (envBits env i)).toNat := by
    rw [intWidthModulus_i128]
    apply Nat.mod_eq_of_lt
    have : (truncateBits .i64 (envBits env i)).toNat < 2^64 := by
      simpa [intWidthModulus_i64, pow64] using hlt
    have hpow : Nat.pow 2 128 = 2^128 := rfl
    rw [hpow]
    omega
  rw [h1, h2]


theorem pow128_pos : 0 < Nat.pow 2 128 := Nat.two_pow_pos 128
theorem lt_pow128 (n : Nat) (h : n < Nat.pow 2 64) : n < Nat.pow 2 128 := by
  rw [pow64] at h
  have hpow : Nat.pow 2 128 = 2^128 := rfl
  rw [hpow]
  omega
theorem lt_pow64_of_u32 (n : Nat) (h : n < Nat.pow 2 32) : n < Nat.pow 2 64 := by
  rw [pow32] at h; rw [pow64]; omega
theorem lt_pow128_of_u64 (n : Nat) (h : n < Nat.pow 2 64) : n < Nat.pow 2 128 := by
  rw [pow64] at h; have : Nat.pow 2 128 = 2^128 := rfl; rw [this]; omega

noncomputable def symLitI32S32 : SymScalar :=
  .lit ⟨.i32, true, BitVec.ofNat 128 32⟩
noncomputable def symLitI32U1 : SymScalar :=
  .lit ⟨.i32, false, BitVec.ofNat 128 1⟩
noncomputable def symLitI32U0 : SymScalar :=
  .lit ⟨.i32, false, BitVec.ofNat 128 0⟩
noncomputable def symLitI64U0 : SymScalar :=
  .lit ⟨.i64, false, BitVec.ofNat 128 0⟩

theorem symLitI32S32_eval (env : SymEnv) :
    SymScalar.eval env symLitI32S32 = ⟨.i32, true, BitVec.ofNat 128 32⟩ := by
  dsimp only [symLitI32S32, SymScalar.eval]
  rw [truncateBitsComp_eq]
  apply congrArg (fun bv => ScalarVal.mk .i32 true bv)
  apply truncateBits_of_toNat_lt
  have hbt : (BitVec.ofNat 128 32).toNat = 32 := by
    apply ofNat128_toNat_of_lt
    have h : Nat.pow 2 128 = 2^128 := rfl
    rw [h]; decide
  rw [hbt, intWidthModulus_i32]
  decide

theorem symLitI32U1_eval (env : SymEnv) :
    SymScalar.eval env symLitI32U1 = ⟨.i32, false, BitVec.ofNat 128 1⟩ := by
  dsimp only [symLitI32U1, SymScalar.eval]
  rw [truncateBitsComp_eq]
  apply congrArg (fun bv => ScalarVal.mk .i32 false bv)
  apply truncateBits_of_toNat_lt
  have hbt : (BitVec.ofNat 128 1).toNat = 1 := by
    apply ofNat128_toNat_of_lt
    have h : Nat.pow 2 128 = 2^128 := rfl
    rw [h]; decide
  rw [hbt, intWidthModulus_i32]
  decide

theorem symLitI32U0_eval (env : SymEnv) :
    SymScalar.eval env symLitI32U0 = ⟨.i32, false, BitVec.ofNat 128 0⟩ := by
  dsimp only [symLitI32U0, SymScalar.eval]
  rw [truncateBitsComp_eq]
  apply congrArg (fun bv => ScalarVal.mk .i32 false bv)
  rw [truncateBits_zero]

theorem symLitI64U0_eval (env : SymEnv) :
    SymScalar.eval env symLitI64U0 = ⟨.i64, false, BitVec.ofNat 128 0⟩ := by
  dsimp only [symLitI64U0, SymScalar.eval]
  rw [truncateBitsComp_eq]
  apply congrArg (fun bv => ScalarVal.mk .i64 false bv)
  rw [truncateBits_zero]

theorem ofNat_mod_toNat (n : Nat) (w : IntWidth) :
    (BitVec.ofNat 128 (Nat.mod n (intWidthModulus w))).toNat =
      Nat.mod n (intWidthModulus w) := by
  apply ofNat128_toNat_of_lt
  exact Nat.lt_of_lt_of_le (Nat.mod_lt n (intWidth_modulus_pos w))
    (intWidthModulus_le_pow_128 w)

theorem ofNat_mod_lt (n : Nat) (w : IntWidth) :
    (BitVec.ofNat 128 (Nat.mod n (intWidthModulus w))).toNat <
      intWidthModulus w := by
  rw [ofNat_mod_toNat]
  exact Nat.mod_lt n (intWidth_modulus_pos w)

theorem outU64_of_eval (env : SymEnv) (e : SymScalar) {bits : BitVec 128}
    (h : SymScalar.eval env e = ⟨.i64, false, bits⟩)
    (hlt : bits.toNat < intWidthModulus .i64) :
    Spec.outU64 ⟨Val.scalar (SymScalar.eval env e), ⟨[]⟩⟩ = some bits.toNat := by
  unfold Spec.outU64 Spec.valU64
  rw [h]
  dsimp only
  rw [truncateBits_of_toNat_lt hlt]

theorem outU64_conc_of_lt {n : Nat} (h : n < Nat.pow 2 64) :
    Spec.outU64 ⟨Val.scalar ⟨.i64, false, BitVec.ofNat 128 n⟩, ⟨[]⟩⟩ = some n := by
  unfold Spec.outU64 Spec.valU64
  dsimp only
  have h128 : (BitVec.ofNat 128 n).toNat = n := by
    apply ofNat128_toNat_of_lt
    exact lt_pow128_of_u64 n h
  have hlt : (BitVec.ofNat 128 n).toNat < intWidthModulus .i64 := by
    rw [h128, intWidthModulus_i64]
    exact h
  rw [truncateBits_of_toNat_lt hlt, h128]

theorem outU32_of_eval (env : SymEnv) (e : SymScalar) {bits : BitVec 128}
    (h : SymScalar.eval env e = ⟨.i32, false, bits⟩)
    (hlt : bits.toNat < intWidthModulus .i32) :
    Spec.outU32 ⟨Val.scalar (SymScalar.eval env e), ⟨[]⟩⟩ = some bits.toNat := by
  unfold Spec.outU32 Spec.valU32
  rw [h]
  dsimp only
  rw [truncateBits_of_toNat_lt hlt]

theorem outBool_of_eval (env : SymEnv) (b : SymBool) :
    Spec.outBool ⟨Val.bool (SymBool.eval env b), ⟨[]⟩⟩ = some (SymBool.eval env b) := by
  unfold Spec.outBool Spec.valBool
  dsimp only


/-! ## Body 0: `page_id_make` -/

def tys0 : List MirTy := [Spec.tyU32, Spec.tyU32]

theorem simpleTys0 : SimpleTys tys0 :=
  SimpleTys.int .i32 false [Spec.tyU32]
    (SimpleTys.int .i32 false [] SimpleTys.nil)

theorem body0_tys :
    (Captured.body_23.locals.drop 1).take Captured.body_23.argumentCount = tys0 := rfl

noncomputable def body0Scalar : SymScalar :=
  .binOp .add
    (.shift .shl (.cast .i64 false (.var 0 .i32 false)) symLitI32S32)
    (.cast .i64 false (.var 1 .i32 false))

noncomputable def body0Out : SymVal := .scalar body0Scalar

theorem ofNat_envU32_toNat (env : SymEnv) (i : Nat) :
    (BitVec.ofNat 128 (envU32 env i)).toNat = envU32 env i := by
  apply ofNat128_toNat_of_lt
  exact lt_pow128_of_u64 _ (lt_pow64_of_u32 _ (envU32_lt env i))

theorem ofNat_envU32_lt64 (env : SymEnv) (i : Nat) :
    (BitVec.ofNat 128 (envU32 env i)).toNat < intWidthModulus .i64 := by
  rw [ofNat_envU32_toNat, intWidthModulus_i64]
  exact lt_pow64_of_u32 _ (envU32_lt env i)

theorem lit32_toNat_lt_half :
    (BitVec.ofNat 128 32).toNat < intWidthHalfModulus .i32 := by
  have hbt : (BitVec.ofNat 128 32).toNat = 32 := by
    apply ofNat128_toNat_of_lt
    have h : Nat.pow 2 128 = 2^128 := rfl
    rw [h]; decide
  rw [hbt]
  show 32 < Nat.pow 2 31
  decide

theorem body0_run :
    symRun Captured.body_23 32 (symEntry Captured.body_23 (symTemplateFrom 0 tys0)) =
      .ret body0Out := by
  have h : symRunSteps Captured.body_23 32
      (symEntry Captured.body_23 (symTemplateFrom 0 tys0)) = .ret body0Out := rfl
  exact symRunSteps_ret_symRun h


theorem hbt32 : (BitVec.ofNat 128 32).toNat = 32 := by
  apply ofNat128_toNat_of_lt
  have h : Nat.pow 2 128 = 2^128 := rfl
  rw [h]; decide

theorem symShlU64_32_eval (env : SymEnv) (src : SymScalar) (i : Nat)
    (h : SymScalar.eval env src = ⟨.i64, false, BitVec.ofNat 128 (envU32 env i)⟩) :
    SymScalar.eval env (.shift .shl src symLitI32S32) =
      ⟨.i64, false, BitVec.ofNat 128
        (Nat.mod (Nat.shiftLeft (envU32 env i) 32) (intWidthModulus .i64))⟩ := by
  have hsl := symShl_unsigned_eval (env := env) (w := .i64) (rw_ := .i32)
    (lhs := src) (rhs := symLitI32S32)
    (b1 := BitVec.ofNat 128 (envU32 env i))
    (b2 := BitVec.ofNat 128 32)
    h (symLitI32S32_eval env)
    (ofNat_envU32_lt64 env i) lit32_toNat_lt_half
  rw [hsl]
  have hmod : Nat.mod 32 IntWidth.i64.bitWidth = 32 := by decide
  rw [ofNat_envU32_toNat, hbt32, hmod]

theorem body0_scalar_eval (env : SymEnv) :
    SymScalar.eval env body0Scalar =
      ⟨.i64, false, BitVec.ofNat 128
        (Nat.mod
          (Nat.mod (Nat.shiftLeft (envU32 env 0) 32) (intWidthModulus .i64) +
            envU32 env 1)
          (intWidthModulus .i64))⟩ := by
  dsimp only [body0Scalar]
  have hsl := symShlU64_32_eval env (.cast .i64 false (.var 0 .i32 false)) 0
    (symCastU32U64_eval env 0)
  have hadd := symAdd_unsigned_eval (env := env) (w := .i64)
    (lhs := .shift .shl (.cast .i64 false (.var 0 .i32 false)) symLitI32S32)
    (rhs := .cast .i64 false (.var 1 .i32 false))
    (b1 := BitVec.ofNat 128
      (Nat.mod (Nat.shiftLeft (envU32 env 0) 32) (intWidthModulus .i64)))
    (b2 := BitVec.ofNat 128 (envU32 env 1))
    hsl (symCastU32U64_eval env 1)
    (ofNat_mod_lt _ .i64) (ofNat_envU32_lt64 env 1)
  rw [hadd]
  rw [ofNat_mod_toNat, ofNat_envU32_toNat]

theorem shiftMul_lt (n0 : Nat) (h0 : n0 < 4294967296) :
    n0 * 4294967296 < 18446744073709551616 := by omega

theorem shiftAdd_lt (n0 n1 : Nat) (h0 : n0 < 4294967296) (h1 : n1 < 4294967296) :
    n0 * 4294967296 + n1 < 18446744073709551616 := by omega

theorem natShiftAdd_eq (n0 n1 : Nat)
    (h0 : n0 < Nat.pow 2 32) (h1 : n1 < Nat.pow 2 32) :
    Nat.mod
      (Nat.mod (Nat.shiftLeft n0 32) (intWidthModulus .i64) + n1)
      (intWidthModulus .i64) = n0 * 2^32 + n1 := by
  have hshift : Nat.shiftLeft n0 32 = n0 * 2^32 := Nat.shiftLeft_eq n0 32
  rw [hshift, intWidthModulus_i64] at *
  have h32 : (2:Nat)^32 = 4294967296 := by decide
  have h64 : (2:Nat)^64 = 18446744073709551616 := by decide
  have h0' : n0 < 4294967296 := by rw [pow32] at h0; exact h0
  have h1' : n1 < 4294967296 := by rw [pow32] at h1; exact h1
  rw [h32, pow64, h64] at *
  have hs : n0 * 4294967296 < 18446744073709551616 := shiftMul_lt n0 h0'
  rw [show Nat.mod (n0 * 4294967296) 18446744073709551616 = n0 * 4294967296 from
    Nat.mod_eq_of_lt hs]
  have hsum : n0 * 4294967296 + n1 < 18446744073709551616 := shiftAdd_lt n0 n1 h0' h1'
  rw [show Nat.mod (n0 * 4294967296 + n1) 18446744073709551616 = n0 * 4294967296 + n1 from
    Nat.mod_eq_of_lt hsum]

theorem body0_post (env : SymEnv) :
    Spec.pageIdMakePost
      { args := (symTemplateFrom 0 tys0).map (SymVal.eval env) }
      ⟨body0Out.eval env, ⟨[]⟩⟩ := by
  have hargs : (symTemplateFrom 0 tys0).map (SymVal.eval env) =
      [Val.scalar (SymScalar.eval env (.var 0 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 1 .i32 false))] := rfl
  dsimp only [Spec.pageIdMakePost, Spec.outU64, body0Out, SymVal.eval]
  rw [hargs]
  dsimp only
  have h0 := valU32_symVar env 0
  have h1 := valU32_symVar env 1
  rw [h0, h1]
  let bits := BitVec.ofNat 128
    (Nat.mod
      (Nat.mod (Nat.shiftLeft (envU32 env 0) 32) (intWidthModulus .i64) +
        envU32 env 1)
      (intWidthModulus .i64))
  have heval := body0_scalar_eval env
  have hbits_eq : SymScalar.eval env body0Scalar = ⟨.i64, false, bits⟩ := heval
  have hout := outU64_of_eval env body0Scalar hbits_eq (ofNat_mod_lt _ .i64)
  unfold Spec.outU64 at hout
  rw [hout]
  dsimp only
  have htoNat : bits.toNat = envU32 env 0 * 2^32 + envU32 env 1 := by
    dsimp only [bits]
    rw [ofNat_mod_toNat]
    exact natShiftAdd_eq (envU32 env 0) (envU32 env 1)
      (envU32_lt env 0) (envU32_lt env 1)
  rw [htoNat]
  constructor
  · rfl
  · have h0b := envU32_lt env 0
    have h1b := envU32_lt env 1
    have h0' : envU32 env 0 < 4294967296 := by rwa [pow32] at h0b
    have h1' : envU32 env 1 < 4294967296 := by rwa [pow32] at h1b
    have hlt := shiftAdd_lt (envU32 env 0) (envU32 env 1) h0' h1'
    have h32 : (2:Nat)^32 = 4294967296 := by decide
    have h64 : (2:Nat)^64 = 18446744073709551616 := by decide
    show envU32 env 0 * 2^32 + envU32 env 1 < 2^64
    rw [h32, h64]
    exact hlt

/-! ## Body 1: `page_id_owner` -/

def tys1 : List MirTy := [Spec.tyU64]

theorem simpleTys1 : SimpleTys tys1 :=
  SimpleTys.int .i64 false [] SimpleTys.nil

theorem body1_tys :
    (Captured.body_24.locals.drop 1).take Captured.body_24.argumentCount = tys1 := rfl

noncomputable def body1Scalar : SymScalar :=
  .cast .i32 false (.shift .shr (.var 0 .i64 false) symLitI32S32)

noncomputable def body1Out : SymVal := .scalar body1Scalar

theorem body1_run :
    symRun Captured.body_24 32 (symEntry Captured.body_24 (symTemplateFrom 0 tys1)) =
      .ret body1Out := by
  have h : symRunSteps Captured.body_24 32
      (symEntry Captured.body_24 (symTemplateFrom 0 tys1)) = .ret body1Out := rfl
  exact symRunSteps_ret_symRun h

theorem shiftRight_eq_div (n k : Nat) : Nat.shiftRight n k = n / 2 ^ k := by
  exact Nat.shiftRight_eq_div_pow n k

theorem shr64_32_lt (n : Nat) (hn : n < Nat.pow 2 64) :
    Nat.shiftRight n 32 < Nat.pow 2 32 := by
  rw [shiftRight_eq_div]
  have h2 : (2:Nat)^32 = 4294967296 := by decide
  rw [h2, pow32, pow64] at *
  omega

theorem shr32_toNat_of_lt64 (n : Nat) (hn : n < Nat.pow 2 64) :
    (BitVec.ofNat 128 (Nat.shiftRight n 32)).toNat = Nat.shiftRight n 32 := by
  apply ofNat128_toNat_of_lt
  exact Nat.lt_of_lt_of_le (shr64_32_lt n hn)
    (Nat.pow_le_pow_right (by decide : 0 < 2) (by decide : 32 ≤ 128))

theorem shr32_lt32 (n : Nat) (hn : n < Nat.pow 2 64) :
    Nat.shiftRight n 32 < Nat.pow 2 32 := shr64_32_lt n hn

theorem body1_scalar_eval (env : SymEnv) :
    SymScalar.eval env body1Scalar =
      ⟨.i32, false, BitVec.ofNat 128 (Nat.shiftRight (envU64 env 0) 32)⟩ := by
  dsimp only [body1Scalar]
  have hsrc := symVarU64_eval env 0
  have hshr := symShr_unsigned_eval (env := env) (w := .i64) (rw_ := .i32)
    (lhs := .var 0 .i64 false) (rhs := symLitI32S32)
    (b1 := truncateBits .i64 (envBits env 0)) (b2 := BitVec.ofNat 128 32)
    hsrc (symLitI32S32_eval env)
    (by rw [toNat_truncateBits]; exact Nat.mod_lt _ (intWidth_modulus_pos .i64))
    lit32_toNat_lt_half
  have hmod : Nat.mod 32 IntWidth.i64.bitWidth = 32 := by decide
  have hshiftEq : SymScalar.eval env
      (.shift .shr (.var 0 .i64 false) symLitI32S32) =
        ⟨.i64, false, BitVec.ofNat 128 (Nat.shiftRight (envU64 env 0) 32)⟩ := by
    rw [hshr]
    rw [hbt32, hmod]
    rfl
  rw [symCast_unsigned_eval env .i32 false .i64 _ hshiftEq]
  have hto := shr32_toNat_of_lt64 (envU64 env 0) (envU64_lt env 0)
  have hlt32 := shr32_lt32 (envU64 env 0) (envU64_lt env 0)
  have hm64 : Nat.mod (Nat.shiftRight (envU64 env 0) 32) (intWidthModulus .i64) =
      Nat.shiftRight (envU64 env 0) 32 := by
    apply Nat.mod_eq_of_lt
    rw [intWidthModulus_i64]
    exact Nat.lt_of_lt_of_le hlt32
      (Nat.pow_le_pow_right (by decide : 0 < 2) (by decide : 32 ≤ 64))
  have hm32 : Nat.mod (Nat.mod (Nat.shiftRight (envU64 env 0) 32)
      (intWidthModulus .i64)) (intWidthModulus .i32) =
      Nat.shiftRight (envU64 env 0) 32 := by
    rw [hm64]
    rw [intWidthModulus_i32]
    exact Nat.mod_eq_of_lt hlt32
  rw [hto]
  rw [hm32]
theorem body1_post (env : SymEnv) :
    Spec.pageIdOwnerPost
      { args := (symTemplateFrom 0 tys1).map (SymVal.eval env) }
      ⟨body1Out.eval env, ⟨[]⟩⟩ := by
  have hargs : (symTemplateFrom 0 tys1).map (SymVal.eval env) =
      [Val.scalar (SymScalar.eval env (.var 0 .i64 false))] := rfl
  dsimp only [Spec.pageIdOwnerPost, Spec.outU32, body1Out, SymVal.eval]
  rw [hargs]
  dsimp only
  rw [valU64_symVar env 0]
  let bits := BitVec.ofNat 128 (Nat.shiftRight (envU64 env 0) 32)
  have heval := body1_scalar_eval env
  have hbits_eq : SymScalar.eval env body1Scalar = ⟨.i32, false, bits⟩ := heval
  have hto := shr32_toNat_of_lt64 (envU64 env 0) (envU64_lt env 0)
  have hbits_lt : bits.toNat < intWidthModulus .i32 := by
    rw [hto, intWidthModulus_i32]
    exact shr32_lt32 (envU64 env 0) (envU64_lt env 0)
  have hout := outU32_of_eval env body1Scalar hbits_eq hbits_lt
  unfold Spec.outU32 at hout
  rw [hout]
  dsimp only
  have hto' : bits.toNat = Nat.shiftRight (envU64 env 0) 32 := hto
  rw [hto']
  constructor
  · exact shiftRight_eq_div (envU64 env 0) 32
  · change Nat.shiftRight (envU64 env 0) 32 < Nat.pow 2 32
    exact shr32_lt32 (envU64 env 0) (envU64_lt env 0)

/-! ## Reusable boolean/cast helpers -/

theorem symVarU32_bits_lt (env : SymEnv) (i : Nat) :
    (truncateBits .i32 (envBits env i)).toNat < intWidthModulus .i32 := by
  rw [toNat_truncateBits]; exact Nat.mod_lt _ (intWidth_modulus_pos .i32)

theorem symVarU64_bits_lt (env : SymEnv) (i : Nat) :
    (truncateBits .i64 (envBits env i)).toNat < intWidthModulus .i64 := by
  rw [toNat_truncateBits]; exact Nat.mod_lt _ (intWidth_modulus_pos .i64)

theorem symCmpEq_u32_eval (env : SymEnv) (a b : SymScalar) {ba bb : BitVec 128}
    (ha : SymScalar.eval env a = ⟨.i32, false, ba⟩)
    (hb : SymScalar.eval env b = ⟨.i32, false, bb⟩)
    (h1 : ba.toNat < intWidthModulus .i32) (h2 : bb.toNat < intWidthModulus .i32) :
    SymBool.eval env (.cmp .eq a b) = decide (ba.toNat = bb.toNat) := by
  exact symBool_cmp_unsigned_eval env .eq .i32 a b ha hb h1 h2 (Or.inl rfl)

theorem symCmpEq_u64_eval (env : SymEnv) (a b : SymScalar) {ba bb : BitVec 128}
    (ha : SymScalar.eval env a = ⟨.i64, false, ba⟩)
    (hb : SymScalar.eval env b = ⟨.i64, false, bb⟩)
    (h1 : ba.toNat < intWidthModulus .i64) (h2 : bb.toNat < intWidthModulus .i64) :
    SymBool.eval env (.cmp .eq a b) = decide (ba.toNat = bb.toNat) := by
  exact symBool_cmp_unsigned_eval env .eq .i64 a b ha hb h1 h2 (Or.inl rfl)

theorem castShrU64U32_eval (env : SymEnv) (i : Nat) :
    SymScalar.eval env
      (.cast .i32 false (.shift .shr (.var i .i64 false) symLitI32S32)) =
      ⟨.i32, false, BitVec.ofNat 128 (Nat.shiftRight (envU64 env i) 32)⟩ := by
  have hsrc := symVarU64_eval env i
  have hshr := symShr_unsigned_eval (env := env) (w := .i64) (rw_ := .i32)
    (lhs := .var i .i64 false) (rhs := symLitI32S32)
    (b1 := truncateBits .i64 (envBits env i)) (b2 := BitVec.ofNat 128 32)
    hsrc (symLitI32S32_eval env)
    (by rw [toNat_truncateBits]; exact Nat.mod_lt _ (intWidth_modulus_pos .i64))
    lit32_toNat_lt_half
  have hmod : Nat.mod 32 IntWidth.i64.bitWidth = 32 := by decide
  have hshiftEq : SymScalar.eval env
      (.shift .shr (.var i .i64 false) symLitI32S32) =
        ⟨.i64, false, BitVec.ofNat 128 (Nat.shiftRight (envU64 env i) 32)⟩ := by
    rw [hshr]
    rw [hbt32, hmod]
    rfl
  rw [symCast_unsigned_eval env .i32 false .i64 _ hshiftEq]
  have hto := shr32_toNat_of_lt64 (envU64 env i) (envU64_lt env i)
  have hlt32 := shr32_lt32 (envU64 env i) (envU64_lt env i)
  have hm64 : Nat.mod (Nat.shiftRight (envU64 env i) 32) (intWidthModulus .i64) =
      Nat.shiftRight (envU64 env i) 32 := by
    apply Nat.mod_eq_of_lt
    rw [intWidthModulus_i64]
    exact Nat.lt_of_lt_of_le hlt32
      (Nat.pow_le_pow_right (by decide : 0 < 2) (by decide : 32 ≤ 64))
  have hm32 : Nat.mod (Nat.mod (Nat.shiftRight (envU64 env i) 32)
      (intWidthModulus .i64)) (intWidthModulus .i32) =
      Nat.shiftRight (envU64 env i) 32 := by
    rw [hm64, intWidthModulus_i32]
    exact Nat.mod_eq_of_lt hlt32
  rw [hto]
  rw [hm32]

/-! ## Body 2: `page_access_allowed` -/

def tys2 : List MirTy :=
  [Spec.tyU32, Spec.tyU64, Spec.tyU32, Spec.tyU64, Spec.tyU64, Spec.tyBool, Spec.tyBool]

theorem simpleTys2 : SimpleTys tys2 :=
  SimpleTys.int .i32 false _
    (SimpleTys.int .i64 false _
      (SimpleTys.int .i32 false _
        (SimpleTys.int .i64 false _
          (SimpleTys.int .i64 false _
            (SimpleTys.bool _ (SimpleTys.bool [] SimpleTys.nil))))))

theorem body2_tys :
    (Captured.body_22.locals.drop 1).take Captured.body_22.argumentCount = tys2 := rfl

noncomputable def body2Bool : SymBool :=
  .bin .bitAnd
    (.bin .bitAnd
      (.bin .bitAnd
        (.bin .bitAnd (.var 5) (.var 6))
        (.cmp .eq (.var 2 .i32 false) (.var 0 .i32 false)))
      (.cmp .eq (.var 3 .i64 false) (.var 4 .i64 false)))
    (.cmp .eq
      (.cast .i32 false (.shift .shr (.var 1 .i64 false) symLitI32S32))
      (.var 0 .i32 false))

noncomputable def body2Out : SymVal := .bool body2Bool

theorem body2_runSteps :
    symRunSteps Captured.body_22 50 (symEntry Captured.body_22 (symTemplateFrom 0 tys2)) =
      .ret body2Out := rfl

theorem body2_run :
    symRun Captured.body_22 50 (symEntry Captured.body_22 (symTemplateFrom 0 tys2)) =
      .ret body2Out := symRunSteps_ret_symRun body2_runSteps

theorem body2_bool_eval (env : SymEnv) :
    SymBool.eval env body2Bool =
      (envBool env 5 && envBool env 6 &&
        decide (envU32 env 2 = envU32 env 0) &&
        decide (envU64 env 3 = envU64 env 4) &&
        decide (Nat.shiftRight (envU64 env 1) 32 = envU32 env 0)) := by
  dsimp only [body2Bool]
  simp only [symBool_bitAnd_eval, symVarBool_eval]
  have h1 : SymBool.eval env (.cmp .eq (.var 2 .i32 false) (.var 0 .i32 false)) =
      decide (envU32 env 2 = envU32 env 0) :=
    symCmpEq_u32_eval env _ _ (symVarU32_eval env 2) (symVarU32_eval env 0)
      (symVarU32_bits_lt env 2) (symVarU32_bits_lt env 0)
  have h2 : SymBool.eval env (.cmp .eq (.var 3 .i64 false) (.var 4 .i64 false)) =
      decide (envU64 env 3 = envU64 env 4) :=
    symCmpEq_u64_eval env _ _ (symVarU64_eval env 3) (symVarU64_eval env 4)
      (symVarU64_bits_lt env 3) (symVarU64_bits_lt env 4)
  have h3raw : SymBool.eval env
      (.cmp .eq
        (.cast .i32 false (.shift .shr (.var 1 .i64 false) symLitI32S32))
        (.var 0 .i32 false)) =
      decide ((BitVec.ofNat 128 (Nat.shiftRight (envU64 env 1) 32)).toNat =
        (truncateBits .i32 (envBits env 0)).toNat) := by
    apply symCmpEq_u32_eval env _ _
    · exact castShrU64U32_eval env 1
    · exact symVarU32_eval env 0
    · change (BitVec.ofNat 128 (Nat.shiftRight (envU64 env 1) 32)).toNat <
        intWidthModulus .i32
      rw [shr32_toNat_of_lt64 (envU64 env 1) (envU64_lt env 1)]
      rw [intWidthModulus_i32]
      exact shr32_lt32 (envU64 env 1) (envU64_lt env 1)
    · exact symVarU32_bits_lt env 0
  have h3 : SymBool.eval env
      (.cmp .eq
        (.cast .i32 false (.shift .shr (.var 1 .i64 false) symLitI32S32))
        (.var 0 .i32 false)) =
      decide (Nat.shiftRight (envU64 env 1) 32 = envU32 env 0) := by
    rw [h3raw]
    rw [shr32_toNat_of_lt64 (envU64 env 1) (envU64_lt env 1)]
    rfl
  rw [h1, h2, h3]

theorem body2_post (env : SymEnv) :
    Spec.pageAccessPost
      { args := (symTemplateFrom 0 tys2).map (SymVal.eval env) }
      ⟨body2Out.eval env, ⟨[]⟩⟩ := by
  have hargs : (symTemplateFrom 0 tys2).map (SymVal.eval env) =
      [Val.scalar (SymScalar.eval env (.var 0 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 1 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 2 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 3 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 4 .i64 false)),
       Val.bool (SymBool.eval env (.var 5)),
       Val.bool (SymBool.eval env (.var 6))] := rfl
  dsimp only [Spec.pageAccessPost, Spec.outBool, body2Out, SymVal.eval]
  rw [hargs]
  dsimp only
  rw [valU32_symVar env 0, valU64_symVar env 1, valU32_symVar env 2,
      valU64_symVar env 3, valU64_symVar env 4, valBool_symVar env 5,
      valBool_symVar env 6]
  have hout := outBool_of_eval env body2Bool
  unfold Spec.outBool at hout
  rw [hout]
  dsimp only
  rw [body2_bool_eval]
  simp only [Bool.and_eq_true, decide_eq_true_eq, shiftRight_eq_div, and_assoc]

/-! ## Body 3: `prefix_match_allowed` -/

def tys3 : List MirTy :=
  [Spec.tyU32, Spec.tyU32, Spec.tyU64, Spec.tyU64, Spec.tyBool, Spec.tyBool]

theorem simpleTys3 : SimpleTys tys3 :=
  SimpleTys.int .i32 false _
    (SimpleTys.int .i32 false _
      (SimpleTys.int .i64 false _
        (SimpleTys.int .i64 false _
          (SimpleTys.bool _ (SimpleTys.bool [] SimpleTys.nil)))))

theorem body3_tys :
    (Captured.body_25.locals.drop 1).take Captured.body_25.argumentCount = tys3 := rfl

noncomputable def body3Bool : SymBool :=
  .bin .bitAnd
    (.bin .bitAnd
      (.bin .bitAnd (.var 5) (.var 4))
      (.cmp .eq (.var 1 .i32 false) (.var 0 .i32 false)))
    (.cmp .eq (.var 2 .i64 false) (.var 3 .i64 false))

noncomputable def body3Out : SymVal := .bool body3Bool

theorem body3_runSteps :
    symRunSteps Captured.body_25 32 (symEntry Captured.body_25 (symTemplateFrom 0 tys3)) =
      .ret body3Out := rfl

theorem body3_run :
    symRun Captured.body_25 32 (symEntry Captured.body_25 (symTemplateFrom 0 tys3)) =
      .ret body3Out := symRunSteps_ret_symRun body3_runSteps

theorem body3_bool_eval (env : SymEnv) :
    SymBool.eval env body3Bool =
      (envBool env 5 && envBool env 4 &&
        decide (envU32 env 1 = envU32 env 0) &&
        decide (envU64 env 2 = envU64 env 3)) := by
  dsimp only [body3Bool]
  simp only [symBool_bitAnd_eval, symVarBool_eval]
  have h1 : SymBool.eval env (.cmp .eq (.var 1 .i32 false) (.var 0 .i32 false)) =
      decide (envU32 env 1 = envU32 env 0) :=
    symCmpEq_u32_eval env _ _ (symVarU32_eval env 1) (symVarU32_eval env 0)
      (symVarU32_bits_lt env 1) (symVarU32_bits_lt env 0)
  have h2 : SymBool.eval env (.cmp .eq (.var 2 .i64 false) (.var 3 .i64 false)) =
      decide (envU64 env 2 = envU64 env 3) :=
    symCmpEq_u64_eval env _ _ (symVarU64_eval env 2) (symVarU64_eval env 3)
      (symVarU64_bits_lt env 2) (symVarU64_bits_lt env 3)
  rw [h1, h2]

theorem body3_post (env : SymEnv) :
    Spec.prefixMatchPost
      { args := (symTemplateFrom 0 tys3).map (SymVal.eval env) }
      ⟨body3Out.eval env, ⟨[]⟩⟩ := by
  have hargs : (symTemplateFrom 0 tys3).map (SymVal.eval env) =
      [Val.scalar (SymScalar.eval env (.var 0 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 1 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 2 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 3 .i64 false)),
       Val.bool (SymBool.eval env (.var 4)),
       Val.bool (SymBool.eval env (.var 5))] := rfl
  dsimp only [Spec.prefixMatchPost, Spec.outBool, body3Out, SymVal.eval]
  rw [hargs]
  dsimp only
  rw [valU32_symVar env 0, valU32_symVar env 1, valU64_symVar env 2,
      valU64_symVar env 3, valBool_symVar env 4, valBool_symVar env 5]
  have hout := outBool_of_eval env body3Bool
  unfold Spec.outBool at hout
  rw [hout]
  dsimp only
  rw [body3_bool_eval]
  simp only [Bool.and_eq_true, decide_eq_true_eq, and_assoc]

/-! ## Body 5: `key_admit` -/

def tys5 : List MirTy := [Spec.tyBool, Spec.tyBool]

theorem simpleTys5 : SimpleTys tys5 :=
  SimpleTys.bool _ (SimpleTys.bool [] SimpleTys.nil)

theorem body5_tys :
    (Captured.body_1.locals.drop 1).take Captured.body_1.argumentCount = tys5 := rfl

noncomputable def body5Bool : SymBool :=
  .bin .bitAnd (.var 0) (.not (.var 1))

noncomputable def body5Out : SymVal := .bool body5Bool

theorem body5_runSteps :
    symRunSteps Captured.body_1 11 (symEntry Captured.body_1 (symTemplateFrom 0 tys5)) =
      .ret body5Out := rfl

theorem body5_run :
    symRun Captured.body_1 11 (symEntry Captured.body_1 (symTemplateFrom 0 tys5)) =
      .ret body5Out := symRunSteps_ret_symRun body5_runSteps

theorem body5_bool_eval (env : SymEnv) :
    SymBool.eval env body5Bool = (envBool env 0 && !(envBool env 1)) := by
  dsimp only [body5Bool]
  rw [symBool_bitAnd_eval env (.var 0) (.not (.var 1))]
  rw [symVarBool_eval env 0, symBool_not_eval, symVarBool_eval env 1]

theorem body5_post (env : SymEnv) :
    Spec.keyAdmitPost
      { args := (symTemplateFrom 0 tys5).map (SymVal.eval env) }
      ⟨body5Out.eval env, ⟨[]⟩⟩ := by
  have hargs : (symTemplateFrom 0 tys5).map (SymVal.eval env) =
      [Val.bool (SymBool.eval env (.var 0)),
       Val.bool (SymBool.eval env (.var 1))] := rfl
  dsimp only [Spec.keyAdmitPost, Spec.outBool, body5Out, SymVal.eval]
  rw [hargs]
  dsimp only
  rw [valBool_symVar env 0, valBool_symVar env 1]
  have hout := outBool_of_eval env body5Bool
  unfold Spec.outBool at hout
  rw [hout]
  dsimp only
  rw [body5_bool_eval env]
  simp only [Bool.and_eq_true, Bool.not_eq_true']

/-! ## Body 6: `dispatch_gate` -/

def tys6 : List MirTy := [Spec.tyU32, Spec.tyU32, Spec.tyBool, Spec.tyBool]

theorem simpleTys6 : SimpleTys tys6 :=
  SimpleTys.int .i32 false _
    (SimpleTys.int .i32 false _
      (SimpleTys.bool _ (SimpleTys.bool [] SimpleTys.nil)))

theorem body6_tys :
    (Captured.body_0.locals.drop 1).take Captured.body_0.argumentCount = tys6 := rfl

noncomputable def body6Bool : SymBool :=
  .bin .bitAnd
    (.bin .bitAnd (.cmp .eq (.var 0 .i32 false) (.var 1 .i32 false)) (.var 2))
    (.not (.var 3))

noncomputable def body6Out : SymVal := .bool body6Bool

theorem body6_runSteps :
    symRunSteps Captured.body_0 23 (symEntry Captured.body_0 (symTemplateFrom 0 tys6)) =
      .ret body6Out := rfl

theorem body6_run :
    symRun Captured.body_0 23 (symEntry Captured.body_0 (symTemplateFrom 0 tys6)) =
      .ret body6Out := symRunSteps_ret_symRun body6_runSteps

theorem body6_bool_eval (env : SymEnv) :
    SymBool.eval env body6Bool =
      (decide (envU32 env 0 = envU32 env 1) && envBool env 2 && !(envBool env 3)) := by
  dsimp only [body6Bool]
  simp only [symBool_bitAnd_eval, symVarBool_eval]
  have h1 : SymBool.eval env (.cmp .eq (.var 0 .i32 false) (.var 1 .i32 false)) =
      decide (envU32 env 0 = envU32 env 1) :=
    symCmpEq_u32_eval env _ _ (symVarU32_eval env 0) (symVarU32_eval env 1)
      (symVarU32_bits_lt env 0) (symVarU32_bits_lt env 1)
  rw [h1, symBool_not_eval, symVarBool_eval env 3]

theorem body6_post (env : SymEnv) :
    Spec.dispatchGatePost
      { args := (symTemplateFrom 0 tys6).map (SymVal.eval env) }
      ⟨body6Out.eval env, ⟨[]⟩⟩ := by
  have hargs : (symTemplateFrom 0 tys6).map (SymVal.eval env) =
      [Val.scalar (SymScalar.eval env (.var 0 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 1 .i32 false)),
       Val.bool (SymBool.eval env (.var 2)),
       Val.bool (SymBool.eval env (.var 3))] := rfl
  dsimp only [Spec.dispatchGatePost, Spec.outBool, body6Out, SymVal.eval]
  rw [hargs]
  dsimp only
  rw [valU32_symVar env 0, valU32_symVar env 1, valBool_symVar env 2,
      valBool_symVar env 3]
  have hout := outBool_of_eval env body6Bool
  unfold Spec.outBool at hout
  rw [hout]
  dsimp only
  rw [body6_bool_eval env]
  simp only [Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true', and_assoc]

/-! ## Finite-width helpers for branched bodies -/

theorem u32_add_lt64 (a b : Nat) (ha : a < Nat.pow 2 32) (hb : b < Nat.pow 2 32) :
    a + b < Nat.pow 2 64 := by
  rw [pow32] at ha hb
  rw [pow64]
  omega

theorem ofNat64_toNat (n : Nat) (h : n < Nat.pow 2 64) :
    (BitVec.ofNat 128 n).toNat = n :=
  ofNat128_toNat_of_lt (lt_pow128_of_u64 n h)

theorem ofNat64_lt64 (n : Nat) (h : n < Nat.pow 2 64) :
    (BitVec.ofNat 128 n).toNat < intWidthModulus .i64 := by
  rw [ofNat64_toNat n h, intWidthModulus_i64]
  exact h

theorem ofNat32_lt32 (n : Nat) (h : n < Nat.pow 2 32) :
    (BitVec.ofNat 128 n).toNat < intWidthModulus .i32 := by
  have h64 := lt_pow64_of_u32 n h
  rw [ofNat64_toNat n h64, intWidthModulus_i32]
  exact h

theorem symLitU64_eval (env : SymEnv) (n : Nat) (h : n < Nat.pow 2 64) :
    SymScalar.eval env (.lit ⟨.i64, false, BitVec.ofNat 128 n⟩) =
      ⟨.i64, false, BitVec.ofNat 128 n⟩ := by
  dsimp only [SymScalar.eval]
  rw [truncateBitsComp_eq]
  apply congrArg (fun bv => ScalarVal.mk .i64 false bv)
  apply truncateBits_of_toNat_lt
  rw [ofNat64_toNat n h, intWidthModulus_i64]
  exact h

theorem outU32_conc_of_lt {n : Nat} (h : n < Nat.pow 2 32) :
    Spec.outU32 ⟨Val.scalar ⟨.i32, false, BitVec.ofNat 128 n⟩, ⟨[]⟩⟩ = some n := by
  unfold Spec.outU32 Spec.valU32
  dsimp only
  have hto := ofNat64_toNat n (lt_pow64_of_u32 n h)
  have hlt : (BitVec.ofNat 128 n).toNat < intWidthModulus .i32 := by
    rw [hto, intWidthModulus_i32]; exact h
  rw [truncateBits_of_toNat_lt hlt, hto]

theorem symCmpGtU64_eval (env : SymEnv) (a b : SymScalar) {ba bb : BitVec 128}
    (ha : SymScalar.eval env a = ⟨.i64, false, ba⟩)
    (hb : SymScalar.eval env b = ⟨.i64, false, bb⟩)
    (h1 : ba.toNat < intWidthModulus .i64) (h2 : bb.toNat < intWidthModulus .i64) :
    SymBool.eval env (.cmp .gt a b) = decide (ba.toNat > bb.toNat) := by
  exact symBool_cmp_unsigned_eval env .gt .i64 a b ha hb h1 h2
    (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))

theorem symCmpGeU64_eval (env : SymEnv) (a b : SymScalar) {ba bb : BitVec 128}
    (ha : SymScalar.eval env a = ⟨.i64, false, ba⟩)
    (hb : SymScalar.eval env b = ⟨.i64, false, bb⟩)
    (h1 : ba.toNat < intWidthModulus .i64) (h2 : bb.toNat < intWidthModulus .i64) :
    SymBool.eval env (.cmp .ge a b) = decide (ba.toNat ≥ bb.toNat) := by
  exact symBool_cmp_unsigned_eval env .ge .i64 a b ha hb h1 h2
    (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))

theorem symCmpGtU32_eval (env : SymEnv) (a b : SymScalar) {ba bb : BitVec 128}
    (ha : SymScalar.eval env a = ⟨.i32, false, ba⟩)
    (hb : SymScalar.eval env b = ⟨.i32, false, bb⟩)
    (h1 : ba.toNat < intWidthModulus .i32) (h2 : bb.toNat < intWidthModulus .i32) :
    SymBool.eval env (.cmp .gt a b) = decide (ba.toNat > bb.toNat) := by
  exact symBool_cmp_unsigned_eval env .gt .i32 a b ha hb h1 h2
    (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))

theorem symCmpGeU32_eval (env : SymEnv) (a b : SymScalar) {ba bb : BitVec 128}
    (ha : SymScalar.eval env a = ⟨.i32, false, ba⟩)
    (hb : SymScalar.eval env b = ⟨.i32, false, bb⟩)
    (h1 : ba.toNat < intWidthModulus .i32) (h2 : bb.toNat < intWidthModulus .i32) :
    SymBool.eval env (.cmp .ge a b) = decide (ba.toNat ≥ bb.toNat) := by
  exact symBool_cmp_unsigned_eval env .ge .i32 a b ha hb h1 h2
    (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))

/-! ## Body 9: `seq_try_admit` -/

def tys9 : List MirTy := [Spec.tyU32, Spec.tyU32, Spec.tyU32]

theorem simpleTys9 : SimpleTys tys9 :=
  SimpleTys.int .i32 false _
    (SimpleTys.int .i32 false _
      (SimpleTys.int .i32 false [] SimpleTys.nil))

theorem body9_tys :
    (Captured.body_10.locals.drop 1).take Captured.body_10.argumentCount = tys9 := rfl

noncomputable def seqSumExpr : SymScalar :=
  .binOp .add
    (.cast .i64 false (.var 0 .i32 false))
    (.cast .i64 false (.var 1 .i32 false))

noncomputable def seqLitReject : SymScalar :=
  .lit ⟨.i64, false, BitVec.ofNat 128 4294967295⟩

noncomputable def seqCond : SymBool :=
  .bin .bitOr
    (.cmp .gt seqSumExpr (.cast .i64 false (.var 2 .i32 false)))
    (.cmp .ge seqSumExpr seqLitReject)

noncomputable def body9AcceptScalar : SymScalar :=
  .cast .i32 false seqSumExpr

noncomputable def body9AcceptOut : SymVal := .scalar body9AcceptScalar

noncomputable def body9RejectOut : SymVal :=
  .conc (.scalar ⟨.i32, false, BitVec.ofNat 128 4294967295⟩)

set_option maxHeartbeats 2000000 in

/-! ## Forced branched symbolic runner -/


private theorem mem_append_iff {α : Type} {x : α} :
    ∀ {xs ys : List α}, x ∈ xs ++ ys ↔ x ∈ xs ∨ x ∈ ys
  | [], _ys =>
    ⟨fun h => Or.inr h, fun h => match h with
      | Or.inl hx => nomatch hx
      | Or.inr hy => hy⟩
  | _ :: xs, ys =>
    ⟨fun h =>
      match h with
      | .head _ => Or.inl (List.Mem.head _)
      | .tail _ ht =>
        match (mem_append_iff (xs := xs) (ys := ys)).mp ht with
        | Or.inl h1 => Or.inl (List.Mem.tail _ h1)
        | Or.inr h2 => Or.inr h2,
     fun h =>
      match h with
      | Or.inl (.head _) => List.Mem.head _
      | Or.inl (.tail _ ht) =>
        List.Mem.tail _ ((mem_append_iff (xs := xs) (ys := ys)).mpr (Or.inl ht))
      | Or.inr hy =>
        List.Mem.tail _ ((mem_append_iff (xs := xs) (ys := ys)).mpr (Or.inr hy))⟩

private theorem mem_map_forceBS {bs : List (SymBool × SymState)} {q : SymBool × SymState}
    (hq : q ∈ bs) : forceBS q ∈ bs.map forceBS := by
  induction bs with
  | nil => cases hq
  | cons x xs ih =>
    cases hq with
    | head _ => exact List.Mem.head _
    | tail _ ht => exact List.Mem.tail _ (ih ht)


private theorem mem_forceBS_cases {bs : List (SymBool × SymState)} {q : SymBool × SymState}
    (hq : q ∈ bs.map forceBS) : ∃ x, x ∈ bs ∧ q = forceBS x := by
  induction bs with
  | nil => cases hq
  | cons y ys ih =>
    cases hq with
    | head _ => exact ⟨y, List.Mem.head _, rfl⟩
    | tail _ ht =>
      let ⟨x, hx, hEq⟩ := ih ht
      exact ⟨x, List.Mem.tail _ hx, hEq⟩

noncomputable def forceBS (p : SymBool × SymState) : SymBool × SymState :=
  match forceSymState p.2 some with
  | some s => (p.1, s)
  | none => p

theorem forceBS_eq (p : SymBool × SymState) : forceBS p = p := by
  cases p with
  | mk pc s =>
    dsimp only [forceBS]
    rw [forceSymState_eq]

noncomputable def symStepAllF (body : Body) (doneAcc : List (SymBool × SymVal)) :
    List (SymBool × SymState) → Option SymWorkState
  | [] => some (doneAcc, [])
  | (pc, s) :: rest =>
    match symStepBranched body pc s with
    | .stuck => none
    | .done pc' v =>
      match symStepAllF body ((pc', v) :: doneAcc) rest with
      | none => none
      | some res => some res
    | .next bs =>
      match symStepAllF body doneAcc rest with
      | none => none
      | some res => some (res.1, (bs.map forceBS) ++ res.2)

noncomputable def symRunPathsFAux (body : Body) (fuel : Nat) (st : SymWorkState) :
    Option (List (SymBool × SymVal)) :=
  @Nat.rec (fun _ => SymWorkState → Option (List (SymBool × SymVal)))
    (fun cur => if cur.2.isEmpty then some cur.1 else none)
    (fun _ ih cur =>
      if cur.2.isEmpty then some cur.1
      else
        match symStepAllF body cur.1 cur.2 with
        | none => none
        | some cur' => ih cur')
    fuel st

noncomputable def symRunPathsF (body : Body) (fuel : Nat) (pc : SymBool)
    (s : SymState) : Option (List (SymBool × SymVal)) :=
  symRunPathsFAux body fuel ([], [(pc, s)])

theorem symStepAllF_wf (body : Body) :
    ∀ (active : List (SymBool × SymState)) (doneAcc : List (SymBool × SymVal))
      (res : SymWorkState),
      (∀ p, p ∈ active → p.1.wf = true) →
      symStepAllF body doneAcc active = some res →
      ∀ p, p ∈ res.2 → p.1.wf = true
  | [], doneAcc, res, _, h => by
    cases h
    intro p hp; cases hp
  | (pc, s) :: rest, doneAcc, res, hWf, h => by
    dsimp only [symStepAllF] at h
    have hPcWf := hWf (pc, s) (List.Mem.head _)
    have hRestWf : ∀ p, p ∈ rest → p.1.wf = true :=
      fun p hp => hWf p (List.Mem.tail _ hp)
    cases hStep : symStepBranched body pc s with
    | stuck => rw [hStep] at h; cases h
    | done pc' v =>
      rw [hStep] at h
      dsimp only at h
      cases hRest : symStepAllF body ((pc', v) :: doneAcc) rest with
      | none => rw [hRest] at h; cases h
      | some res' =>
        rw [hRest] at h; cases h
        exact symStepAllF_wf body rest ((pc', v) :: doneAcc) res hRestWf hRest
    | next bs =>
      rw [hStep] at h
      cases hRest : symStepAllF body doneAcc rest with
      | none => rw [hRest] at h; cases h
      | some res' =>
        cases res' with
        | mk d' a' =>
          rw [hRest] at h; cases h
          intro q hq
          cases (mem_append_iff).mp hq with
          | inl hb =>
            let ⟨x, hxMem, hxEq⟩ := mem_forceBS_cases hb
            rw [hxEq]
            rw [forceBS_eq]
            exact symStepBranched_wf hPcWf hStep x hxMem
          | inr ha =>
            exact symStepAllF_wf body rest doneAcc (d', a') hRestWf hRest q ha

theorem symStepAllF_preserves_done (body : Body) :
    ∀ (active : List (SymBool × SymState)) (doneAcc : List (SymBool × SymVal))
      (res : SymWorkState) (x : SymBool × SymVal),
      symStepAllF body doneAcc active = some res →
      x ∈ doneAcc → x ∈ res.1
  | [], doneAcc, res, x, h, hx => by cases h; exact hx
  | (pc, s) :: rest, doneAcc, res, x, h, hx => by
    dsimp only [symStepAllF] at h
    cases hStep : symStepBranched body pc s with
    | stuck => rw [hStep] at h; cases h
    | done pc' v =>
      rw [hStep] at h
      dsimp only at h
      cases hRest : symStepAllF body ((pc', v) :: doneAcc) rest with
      | none => rw [hRest] at h; cases h
      | some res' =>
        rw [hRest] at h; cases h
        exact symStepAllF_preserves_done body rest ((pc', v) :: doneAcc) res x
          hRest (List.Mem.tail _ hx)
    | next bs =>
      rw [hStep] at h
      cases hRest : symStepAllF body doneAcc rest with
      | none => rw [hRest] at h; cases h
      | some res' =>
        cases res' with
        | mk d' a' =>
          rw [hRest] at h; cases h
          exact symStepAllF_preserves_done body rest doneAcc (d', a') x hRest hx

theorem symStepAllF_sound (body : Body) (env : SymEnv) :
    ∀ (active : List (SymBool × SymState)) (doneAcc : List (SymBool × SymVal))
      (res : SymWorkState) (p : SymBool × SymState),
      (∀ q, q ∈ active → q.1.wf = true) →
      symStepAllF body doneAcc active = some res →
      p ∈ active → p.1.eval env = true →
      (∃ out : SymVal, ∃ pc' : SymBool,
        (pc', out) ∈ res.1 ∧ pc'.eval env = true ∧
        evalStep (bodyProg body) 0 (p.2.toState env) =
          .done (.returned ⟨out.eval env, ⟨[]⟩⟩)) ∨
      (∃ q, q ∈ res.2 ∧ q.1.eval env = true ∧
        evalStep (bodyProg body) 0 (p.2.toState env) = .step (q.2.toState env))
  | [], _, _, _, _, _, hp, _ => by cases hp
  | (pc, s) :: rest, doneAcc, res, p, hWf, h, hpMem, hpEv => by
    dsimp only [symStepAllF] at h
    have hPcWf := hWf (pc, s) (List.Mem.head _)
    have hRestWf : ∀ q, q ∈ rest → q.1.wf = true :=
      fun q hq => hWf q (List.Mem.tail _ hq)
    cases hStep : symStepBranched body pc s with
    | stuck => rw [hStep] at h; cases h
    | done pc' v =>
      rw [hStep] at h
      dsimp only at h
      cases hRest : symStepAllF body ((pc', v) :: doneAcc) rest with
      | none => rw [hRest] at h; cases h
      | some res' =>
        cases res' with
        | mk d' a' =>
          rw [hRest] at h; cases h
          cases hpMem with
          | head _ =>
            have ⟨hPc'Ev, hEv⟩ :=
              (symStepBranched_sound hPcWf env hpEv).1 pc' v hStep
            exact Or.inl ⟨v, pc',
              symStepAllF_preserves_done body rest ((pc', v) :: doneAcc) (d', a')
                (pc', v) hRest (List.Mem.head _), hPc'Ev, hEv⟩
          | tail _ hpR =>
            exact symStepAllF_sound body env rest ((pc', v) :: doneAcc) (d', a') p
              hRestWf hRest hpR hpEv
    | next bs =>
      rw [hStep] at h
      dsimp only at h
      cases hRest : symStepAllF body doneAcc rest with
      | none => rw [hRest] at h; cases h
      | some res' =>
        cases res' with
        | mk d' a' =>
          rw [hRest] at h; cases h
          cases hpMem with
          | head _ =>
            let ⟨q, hqMem, hqEv, hEv⟩ :=
              (symStepBranched_sound hPcWf env hpEv).2 bs hStep
            have hqMap : forceBS q ∈ bs.map forceBS := mem_map_forceBS hqMem
            have hqEq : forceBS q = q := forceBS_eq q
            exact Or.inr ⟨forceBS q, (mem_append_iff).mpr (Or.inl hqMap),
              by rw [hqEq]; exact hqEv, by rw [hqEq]; exact hEv⟩
          | tail _ hpR =>
            cases symStepAllF_sound body env rest doneAcc (d', a') p
                hRestWf hRest hpR hpEv with
            | inl hl => exact Or.inl hl
            | inr hr =>
              let ⟨q, hqMem, hqEv, hEv⟩ := hr
              exact Or.inr ⟨q, (mem_append_iff).mpr (Or.inr hqMem), hqEv, hEv⟩

theorem symRunPathsFAux_preserves_done (body : Body) :
    ∀ (fuel : Nat) (st : SymWorkState) (out : List (SymBool × SymVal))
      (x : SymBool × SymVal),
      symRunPathsFAux body fuel st = some out →
      x ∈ st.1 → x ∈ out
  | 0, st, out, x, h, hx => by
    change (if st.2.isEmpty then some st.1 else none) = some out at h
    cases he : st.2.isEmpty with
    | false => rw [he] at h; cases h
    | true => rw [he] at h; cases h; exact hx
  | fuel + 1, st, out, x, h, hx => by
    change (if st.2.isEmpty then some st.1
      else match symStepAllF body st.1 st.2 with
        | none => none
        | some st' => symRunPathsFAux body fuel st') = some out at h
    cases he : st.2.isEmpty with
    | true => rw [he] at h; cases h; exact hx
    | false =>
      rw [he] at h
      cases hStep : symStepAllF body st.1 st.2 with
      | none => rw [hStep] at h; cases h
      | some st' =>
        rw [hStep] at h
        exact symRunPathsFAux_preserves_done body fuel st' out x h
          (symStepAllF_preserves_done body st.2 st.1 st' x hStep hx)

theorem symRunPathsFAux_sound (body : Body) (env : SymEnv) :
    ∀ (fuel : Nat) (st : SymWorkState) (out : List (SymBool × SymVal))
      (p : SymBool × SymState),
      (∀ q, q ∈ st.2 → q.1.wf = true) →
      symRunPathsFAux body fuel st = some out →
      p ∈ st.2 → p.1.eval env = true →
      ∃ res, res ∈ out ∧ res.1.eval env = true ∧
        Executes body (p.2.toState env) (res.2.eval env)
  | 0, st, out, p, _, h, hp, _ => by
    change (if st.2.isEmpty then some st.1 else none) = some out at h
    cases he : st.2.isEmpty with
    | false => rw [he] at h; cases h
    | true =>
      cases st with
      | mk d a =>
        cases a with
        | nil => cases hp
        | cons _ _ => cases he
  | fuel + 1, st, out, p, hWf, h, hpMem, hpEv => by
    change (if st.2.isEmpty then some st.1
      else match symStepAllF body st.1 st.2 with
        | none => none
        | some st' => symRunPathsFAux body fuel st') = some out at h
    cases he : st.2.isEmpty with
    | true =>
      cases st with
      | mk d a =>
        cases a with
        | nil => cases hpMem
        | cons _ _ => cases he
    | false =>
      rw [he] at h
      cases hStep : symStepAllF body st.1 st.2 with
      | none => rw [hStep] at h; cases h
      | some st' =>
        rw [hStep] at h
        cases symStepAllF_sound body env st.2 st.1 st' p hWf hStep hpMem hpEv with
        | inl hd =>
          let ⟨v, pc', hMem', hEv', hRet⟩ := hd
          exact ⟨(pc', v),
            symRunPathsFAux_preserves_done body fuel st' out (pc', v) h hMem',
            hEv', .ret hRet⟩
        | inr hn =>
          let ⟨q, hqMem, hqEv, hStepQ⟩ := hn
          have hWf' := symStepAllF_wf body st.2 st.1 st' hWf hStep
          let ⟨res, hResMem, hResEv, hExec⟩ :=
            symRunPathsFAux_sound body env fuel st' out q hWf' h hqMem hqEv
          exact ⟨res, hResMem, hResEv, .next hStepQ hExec⟩

theorem symRunPathsF_sound {body : Body} {fuel : Nat} {pc : SymBool}
    {s : SymState} {paths : List (SymBool × SymVal)}
    (hPc : pc.wf = true)
    (h : symRunPathsF body fuel pc s = some paths)
    (env : SymEnv) (hEv : pc.eval env = true) :
    ∃ res, res ∈ paths ∧ res.1.eval env = true ∧
      Executes body (s.toState env) (res.2.eval env) :=
  symRunPathsFAux_sound body env fuel ([], [(pc, s)]) paths (pc, s)
    (fun q hq => by
      cases hq with
      | head _ => exact hPc
      | tail _ hT => cases hT)
    h (List.Mem.head _) hEv

theorem bodyVerified_of_symRunPathsF
    {p : Program} {defId : DefId} {body : Body} {safetyPre : List Val → Prop}
    (hBody : Trusted.MirSemantics.getElem? p.bodies defId = some body)
    (hAdm : BodyStaticAdmitted p body = true)
    (hNoCall : bodyHasAnyCall body = false)
    {tys : List MirTy}
    (hTys : (body.locals.drop 1).take body.argumentCount = tys)
    (hSimple : SimpleTys tys)
    {fuel : Nat} {paths : List (SymBool × SymVal)}
    (hPaths : symRunPathsF body fuel (.lit true)
      (symEntry body (symTemplateFrom 0 tys)) = some paths) :
    BodyVerified p defId body safetyPre := by
  refine bodyVerified_of_safe hBody hAdm (fun args hValid _ => ?_) hNoCall
  have hMap := symTemplate_cover_of_valid body tys hTys hSimple args hValid
  let ⟨res, hMem, hCond, hExec⟩ :=
    symRunPathsF_sound (pc := .lit true) rfl hPaths (argsEnv args) rfl
  rw [symEntry_toState, hMap] at hExec
  exact executes_safe hExec

theorem contract_of_symRunPathsF
    {p : Program} {defId : DefId} {body : Body} {c : FnContract}
    (hBody : Trusted.MirSemantics.getElem? p.bodies defId = some body)
    (hAdm : BodyStaticAdmitted p body = true)
    (hNoCall : bodyHasAnyCall body = false)
    {tys : List MirTy}
    (hTys : (body.locals.drop 1).take body.argumentCount = tys)
    (hSimple : SimpleTys tys)
    {fuel : Nat} {paths : List (SymBool × SymVal)}
    (hPaths : symRunPathsF body fuel (.lit true)
      (symEntry body (symTemplateFrom 0 tys)) = some paths)
    (hPS : p.panicStrategy = .unwind)
    (hPosts : ∀ res, res ∈ paths → ∀ env : SymEnv,
      res.1.eval env = true →
      c.postReturn { args := (symTemplateFrom 0 tys).map (SymVal.eval env) }
        ⟨res.2.eval env, ⟨[]⟩⟩) :
    BodyContractSatisfied p defId body c := by
  refine ⟨hBody, hAdm, ?_⟩
  intro args hValid _
  have hMap := symTemplate_cover_of_valid body tys hTys hSimple args hValid
  let ⟨res, hMem, hCond, hExec⟩ :=
    symRunPathsF_sound (pc := .lit true) rfl hPaths (argsEnv args) rfl
  rw [symEntry_toState, hMap] at hExec
  have hTotal : ReturnsTotal p defId args (res.2.eval (argsEnv args)) :=
    total_of_executes hBody hAdm hValid hExec hNoCall hPS
  dsimp only [ReturnsTotal] at hTotal
  let ⟨hSat, hNDiv, hBeh⟩ := hTotal
  refine ⟨fun _ => hSat.1, fun _ => ⟨?_, fun _ => hNDiv⟩⟩
  intro out hOutBeh
  have hEq := hSat.2 out hOutBeh
  rw [hEq]
  dsimp only [contractTerminalOutSatisfied]
  have hp := hPosts res hMem (argsEnv args) hCond
  rw [hMap] at hp
  exact hp

theorem bool_or_false_iff {a b : Bool} : (a || b) = false ↔ a = false ∧ b = false := by
  cases a <;> cases b <;> decide

theorem bool_or_true_iff {a b : Bool} : (a || b) = true ↔ a = true ∨ b = true := by
  cases a <;> cases b <;> decide

set_option maxHeartbeats 2000000 in
theorem body9_paths :
    symRunPathsF Captured.body_10 64 (.lit true)
      (symEntry Captured.body_10 (symTemplateFrom 0 tys9)) =
      some [(.not seqCond, body9AcceptOut), (seqCond, body9RejectOut)] := rfl

theorem seqSum_lt64 (env : SymEnv) :
    envU32 env 0 + envU32 env 1 < Nat.pow 2 64 :=
  u32_add_lt64 _ _ (envU32_lt env 0) (envU32_lt env 1)

theorem seqSum_eval (env : SymEnv) :
    SymScalar.eval env seqSumExpr =
      ⟨.i64, false, BitVec.ofNat 128 (envU32 env 0 + envU32 env 1)⟩ := by
  dsimp only [seqSumExpr]
  have h0 := symCastU32U64_eval env 0
  have h1 := symCastU32U64_eval env 1
  have hadd := symAdd_unsigned_eval (env := env) (w := .i64)
    (lhs := .cast .i64 false (.var 0 .i32 false))
    (rhs := .cast .i64 false (.var 1 .i32 false))
    (b1 := BitVec.ofNat 128 (envU32 env 0))
    (b2 := BitVec.ofNat 128 (envU32 env 1))
    h0 h1 (ofNat_envU32_lt64 env 0) (ofNat_envU32_lt64 env 1)
  rw [hadd]
  rw [ofNat_envU32_toNat, ofNat_envU32_toNat]
  rw [intWidthModulus_i64]
  have hsum := seqSum_lt64 env
  rw [show Nat.mod (envU32 env 0 + envU32 env 1) (Nat.pow 2 64) =
    envU32 env 0 + envU32 env 1 from Nat.mod_eq_of_lt hsum]

theorem seqCond_eval (env : SymEnv) :
    SymBool.eval env seqCond =
      (decide (envU32 env 0 + envU32 env 1 > envU32 env 2) ||
        decide (envU32 env 0 + envU32 env 1 ≥ 4294967295)) := by
  dsimp only [seqCond]
  rw [symBool_bitOr_eval]
  have hsum := seqSum_eval env
  have hgt_raw := symCmpGtU64_eval env seqSumExpr (.cast .i64 false (.var 2 .i32 false))
    (ba := BitVec.ofNat 128 (envU32 env 0 + envU32 env 1))
    (bb := BitVec.ofNat 128 (envU32 env 2))
    hsum (symCastU32U64_eval env 2)
    (ofNat64_lt64 _ (seqSum_lt64 env)) (ofNat_envU32_lt64 env 2)
  have hgt : SymBool.eval env (.cmp .gt seqSumExpr (.cast .i64 false (.var 2 .i32 false))) =
      decide (envU32 env 0 + envU32 env 1 > envU32 env 2) := by
    rw [hgt_raw, ofNat64_toNat _ (seqSum_lt64 env), ofNat_envU32_toNat]
  have hlit := symLitU64_eval env 4294967295 (by rw [pow64]; decide)
  have hge_raw := symCmpGeU64_eval env seqSumExpr seqLitReject
    (ba := BitVec.ofNat 128 (envU32 env 0 + envU32 env 1))
    (bb := BitVec.ofNat 128 4294967295)
    hsum hlit
    (ofNat64_lt64 _ (seqSum_lt64 env))
    (ofNat64_lt64 4294967295 (by rw [pow64]; decide))
  have hge : SymBool.eval env (.cmp .ge seqSumExpr seqLitReject) =
      decide (envU32 env 0 + envU32 env 1 ≥ 4294967295) := by
    rw [hge_raw, ofNat64_toNat _ (seqSum_lt64 env),
      ofNat64_toNat 4294967295 (by rw [pow64]; decide)]
  rw [hgt, hge]

theorem seqAccept_eval (env : SymEnv)
    (hsum32 : envU32 env 0 + envU32 env 1 < Nat.pow 2 32) :
    SymScalar.eval env body9AcceptScalar =
      ⟨.i32, false, BitVec.ofNat 128 (envU32 env 0 + envU32 env 1)⟩ := by
  dsimp only [body9AcceptScalar]
  rw [symCast_unsigned_eval env .i32 false .i64 seqSumExpr (seqSum_eval env)]
  rw [ofNat64_toNat _ (seqSum_lt64 env)]
  have h64 := seqSum_lt64 env
  have hm64 : Nat.mod (envU32 env 0 + envU32 env 1) (intWidthModulus .i64) =
      envU32 env 0 + envU32 env 1 := by
    rw [intWidthModulus_i64]; exact Nat.mod_eq_of_lt h64
  have hm32 : Nat.mod (Nat.mod (envU32 env 0 + envU32 env 1) (intWidthModulus .i64))
      (intWidthModulus .i32) = envU32 env 0 + envU32 env 1 := by
    rw [hm64, intWidthModulus_i32]; exact Nat.mod_eq_of_lt hsum32
  rw [hm32]

theorem reject32_eq : Spec.REJECT_U32 = 4294967295 := by decide

theorem body9_accept_post (env : SymEnv)
    (hsum_ok : envU32 env 0 + envU32 env 1 ≤ envU32 env 2 ∧
      envU32 env 0 + envU32 env 1 < 4294967295) :
    Spec.seqTryAdmitPost
      { args := (symTemplateFrom 0 tys9).map (SymVal.eval env) }
      ⟨body9AcceptOut.eval env, ⟨[]⟩⟩ := by
  have hsum32 : envU32 env 0 + envU32 env 1 < Nat.pow 2 32 := by
    have h : (2:Nat)^32 = 4294967296 := by decide
    rw [pow32]
    omega
  have hargs : (symTemplateFrom 0 tys9).map (SymVal.eval env) =
      [Val.scalar (SymScalar.eval env (.var 0 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 1 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 2 .i32 false))] := rfl
  have heval := seqAccept_eval env hsum32
  dsimp only [Spec.seqTryAdmitPost, Spec.outU32, body9AcceptOut, SymVal.eval]
  rw [hargs]
  dsimp only
  rw [valU32_symVar env 0, valU32_symVar env 1, valU32_symVar env 2]
  have hout := outU32_of_eval env body9AcceptScalar heval (ofNat32_lt32 _ hsum32)
  unfold Spec.outU32 at hout
  rw [hout]
  dsimp only
  have hto : (BitVec.ofNat 128 (envU32 env 0 + envU32 env 1)).toNat =
      envU32 env 0 + envU32 env 1 :=
    ofNat64_toNat _ (seqSum_lt64 env)
  rw [hto, reject32_eq]
  exact ⟨fun _ => rfl, fun hnot => absurd hsum_ok hnot⟩

theorem body9_reject_post (env : SymEnv)
    (hnotok : ¬ (envU32 env 0 + envU32 env 1 ≤ envU32 env 2 ∧
      envU32 env 0 + envU32 env 1 < 4294967295)) :
    Spec.seqTryAdmitPost
      { args := (symTemplateFrom 0 tys9).map (SymVal.eval env) }
      ⟨body9RejectOut.eval env, ⟨[]⟩⟩ := by
  have hargs : (symTemplateFrom 0 tys9).map (SymVal.eval env) =
      [Val.scalar (SymScalar.eval env (.var 0 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 1 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 2 .i32 false))] := rfl
  dsimp only [Spec.seqTryAdmitPost, Spec.outU32, body9RejectOut, SymVal.eval]
  rw [hargs]
  dsimp only
  rw [valU32_symVar env 0, valU32_symVar env 1, valU32_symVar env 2]
  have hout := outU32_conc_of_lt (n := 4294967295) (by rw [pow32]; decide)
  unfold Spec.outU32 at *
  rw [hout]
  dsimp only
  rw [reject32_eq]
  constructor
  · intro hok
    exact absurd hok hnotok
  · intro hnot
    constructor <;> omega

theorem body9_posts :
    ∀ res, res ∈ [(.not seqCond, body9AcceptOut), (seqCond, body9RejectOut)] →
      ∀ env : SymEnv, res.1.eval env = true →
        Spec.seqTryAdmitContract.postReturn
          { args := (symTemplateFrom 0 tys9).map (SymVal.eval env) }
          ⟨res.2.eval env, ⟨[]⟩⟩ := by
  intro res hMem env hCond
  cases hMem with
  | head _ =>
    have hnf : SymBool.eval env seqCond = false := by
      have h := hCond
      rw [symBool_not_eval] at h
      cases hb : SymBool.eval env seqCond with
      | false => rfl
      | true => rw [hb] at h; cases h
    rw [seqCond_eval] at hnf
    rw [bool_or_false_iff] at hnf
    have hsum_le : ¬ (envU32 env 0 + envU32 env 1 > envU32 env 2) :=
      of_decide_eq_false hnf.1
    have hsum_lt : ¬ (envU32 env 0 + envU32 env 1 ≥ 4294967295) :=
      of_decide_eq_false hnf.2
    apply body9_accept_post env
    constructor
    · omega
    · omega
  | tail _ hTail =>
    cases hTail with
    | tail _ hNil => cases hNil
    | head _ =>
    rw [seqCond_eval] at hCond
    rw [bool_or_true_iff] at hCond
    have hdisj : envU32 env 0 + envU32 env 1 > envU32 env 2 ∨
        envU32 env 0 + envU32 env 1 ≥ 4294967295 := by
      cases hCond with
      | inl h => exact Or.inl (of_decide_eq_true h)
      | inr h => exact Or.inr (of_decide_eq_true h)
    apply body9_reject_post env
    intro hok
    cases hdisj with
    | inl hgt => omega
    | inr hge => omega

/-! ## Body 8: `budget_release` -/

def tys8 : List MirTy := [Spec.tyU64, Spec.tyU64, Spec.tyU64, Spec.tyU32]

theorem simpleTys8 : SimpleTys tys8 :=
  SimpleTys.int .i64 false _
    (SimpleTys.int .i64 false _
      (SimpleTys.int .i64 false _
        (SimpleTys.int .i32 false [] SimpleTys.nil)))

theorem body8_tys :
    (Captured.body_2.locals.drop 1).take Captured.body_2.argumentCount = tys8 := rfl

noncomputable def relInv : SymBool :=
  .bin .bitOr
    (.cmp .gt (.var 3 .i32 false) symLitI32U1)
    (.cmp .eq (.var 2 .i64 false) symLitI64U0)

noncomputable def relPool0 : SymBool :=
  .cmp .eq (.var 3 .i32 false) symLitI32U0

noncomputable def relDeltaGtKv : SymBool :=
  .cmp .gt (.var 2 .i64 false) (.var 0 .i64 false)

noncomputable def relDeltaGtEn : SymBool :=
  .cmp .gt (.var 2 .i64 false) (.var 1 .i64 false)

noncomputable def relSubKvScalar : SymScalar :=
  .binOp .sub (.var 0 .i64 false) (.var 2 .i64 false)

noncomputable def relSubEnScalar : SymScalar :=
  .binOp .sub (.var 1 .i64 false) (.var 2 .i64 false)

noncomputable def relSubKv : SymVal := .scalar relSubKvScalar

noncomputable def relSubEn : SymVal := .scalar relSubEnScalar

noncomputable def relRejectOut : SymVal :=
  .conc (.scalar ⟨.i64, false, BitVec.ofNat 128 18446744073709551615⟩)

noncomputable def relPath1 : SymBool :=
  .bin .bitAnd (.bin .bitAnd (.not relInv) relPool0) (.not relDeltaGtKv)

noncomputable def relPath2 : SymBool :=
  .bin .bitAnd (.bin .bitAnd (.not relInv) (.not relPool0)) (.not relDeltaGtEn)

noncomputable def relPath3 : SymBool :=
  .bin .bitAnd (.bin .bitAnd (.not relInv) relPool0) relDeltaGtKv

noncomputable def relPath4 : SymBool :=
  .bin .bitAnd (.bin .bitAnd (.not relInv) (.not relPool0)) relDeltaGtEn

set_option maxRecDepth 20000 in
theorem body8_paths :
    symRunPathsF Captured.body_2 128 (.lit true)
      (symEntry Captured.body_2 (symTemplateFrom 0 tys8)) =
      some [(relPath1, relSubKv), (relPath2, relSubEn),
            (relPath3, relRejectOut), (relPath4, relRejectOut),
            (relInv, relRejectOut)] := rfl

theorem relInv_eval (env : SymEnv) :
    SymBool.eval env relInv =
      (decide (envU32 env 3 > 1) || decide (envU64 env 2 = 0)) := by
  dsimp only [relInv]
  rw [symBool_bitOr_eval]
  have hgt := symCmpGtU32_eval env (.var 3 .i32 false) symLitI32U1
    (symVarU32_eval env 3) (symLitI32U1_eval env)
    (symVarU32_bits_lt env 3) (ofNat32_lt32 1 (by decide))
  have heq := symCmpEq_u64_eval env (.var 2 .i64 false) symLitI64U0
    (symVarU64_eval env 2) (symLitI64U0_eval env)
    (symVarU64_bits_lt env 2) (ofNat64_lt64 0 (by decide))
  rw [hgt, heq, ofNat64_toNat 1 (by decide), ofNat64_toNat 0 (by decide)]
  dsimp only [envU32, envU64]
  rfl

theorem relPool0_eval (env : SymEnv) :
    SymBool.eval env relPool0 = decide (envU32 env 3 = 0) := by
  dsimp only [relPool0]
  rw [symCmpEq_u32_eval env _ _ (symVarU32_eval env 3) (symLitI32U0_eval env)
    (symVarU32_bits_lt env 3) (ofNat32_lt32 0 (by decide))]
  rw [ofNat64_toNat 0 (by decide)]
  dsimp only [envU32]
  rfl

theorem relDeltaGtKv_eval (env : SymEnv) :
    SymBool.eval env relDeltaGtKv = decide (envU64 env 2 > envU64 env 0) := by
  dsimp only [relDeltaGtKv]
  exact symCmpGtU64_eval env _ _ (symVarU64_eval env 2) (symVarU64_eval env 0)
    (symVarU64_bits_lt env 2) (symVarU64_bits_lt env 0)

theorem relDeltaGtEn_eval (env : SymEnv) :
    SymBool.eval env relDeltaGtEn = decide (envU64 env 2 > envU64 env 1) := by
  dsimp only [relDeltaGtEn]
  exact symCmpGtU64_eval env _ _ (symVarU64_eval env 2) (symVarU64_eval env 1)
    (symVarU64_bits_lt env 2) (symVarU64_bits_lt env 1)


theorem reject64_eq : Spec.REJECT_U64 = 18446744073709551615 := by decide

theorem u64SubMod (a b : Nat) (ha : a < Nat.pow 2 64) (hb : b < Nat.pow 2 64)
    (hle : b ≤ a) :
    Nat.mod (a + (intWidthModulus .i64 - b)) (intWidthModulus .i64) = a - b := by
  rw [intWidthModulus_i64, pow64] at *
  have hEq : a + (18446744073709551616 - b) = (a - b) + 18446744073709551616 := by omega
  rw [hEq]
  have hadd : Nat.mod ((a - b) + 18446744073709551616) 18446744073709551616 =
      Nat.mod (a - b) 18446744073709551616 :=
    Nat.add_mod_right (a - b) 18446744073709551616
  rw [hadd]
  exact Nat.mod_eq_of_lt (by omega)

theorem relSub_kv_eval (env : SymEnv) :
    SymScalar.eval env relSubKvScalar =
      ⟨.i64, false, BitVec.ofNat 128
        (Nat.mod (envU64 env 0 + (intWidthModulus .i64 - envU64 env 2))
          (intWidthModulus .i64))⟩ := by
  dsimp only [relSubKvScalar]
  have hsub := symSub_unsigned_eval (env := env) (w := .i64)
    (lhs := .var 0 .i64 false) (rhs := .var 2 .i64 false)
    (b1 := truncateBits .i64 (envBits env 0))
    (b2 := truncateBits .i64 (envBits env 2))
    (symVarU64_eval env 0) (symVarU64_eval env 2)
    (symVarU64_bits_lt env 0) (symVarU64_bits_lt env 2)
  rw [hsub]
  dsimp only [envU64]

theorem relSub_en_eval (env : SymEnv) :
    SymScalar.eval env relSubEnScalar =
      ⟨.i64, false, BitVec.ofNat 128
        (Nat.mod (envU64 env 1 + (intWidthModulus .i64 - envU64 env 2))
          (intWidthModulus .i64))⟩ := by
  dsimp only [relSubEnScalar]
  have hsub := symSub_unsigned_eval (env := env) (w := .i64)
    (lhs := .var 1 .i64 false) (rhs := .var 2 .i64 false)
    (b1 := truncateBits .i64 (envBits env 1))
    (b2 := truncateBits .i64 (envBits env 2))
    (symVarU64_eval env 1) (symVarU64_eval env 2)
    (symVarU64_bits_lt env 1) (symVarU64_bits_lt env 2)
  rw [hsub]
  dsimp only [envU64]

theorem relPost_args (env : SymEnv) :
    (symTemplateFrom 0 tys8).map (SymVal.eval env) =
      [Val.scalar (SymScalar.eval env (.var 0 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 1 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 2 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 3 .i32 false))] := rfl

theorem rel_accept_kv_post (env : SymEnv)
    (hinv : ¬ (envU32 env 3 > 1 ∨ envU64 env 2 = 0))
    (hpool : envU32 env 3 = 0)
    (hgt : ¬ envU64 env 2 > envU64 env 0) :
    Spec.budgetReleasePost
      { args := (symTemplateFrom 0 tys8).map (SymVal.eval env) }
      ⟨relSubKv.eval env, ⟨[]⟩⟩ := by
  have hdelta_pos : 0 < envU64 env 2 := by omega
  have hdelta_le : envU64 env 2 ≤ envU64 env 0 := by omega
  have heval := relSub_kv_eval env
  let bits := BitVec.ofNat 128
    (Nat.mod (envU64 env 0 + (intWidthModulus .i64 - envU64 env 2))
      (intWidthModulus .i64))
  have heval' : SymScalar.eval env relSubKvScalar = ⟨.i64, false, bits⟩ := heval
  have hout := outU64_of_eval env relSubKvScalar heval' (ofNat_mod_lt _ .i64)
  have hbits : bits.toNat = envU64 env 0 - envU64 env 2 := by
    dsimp only [bits]
    rw [ofNat_mod_toNat]
    exact u64SubMod (envU64 env 0) (envU64 env 2) (envU64_lt env 0) (envU64_lt env 2) hdelta_le
  dsimp only [Spec.budgetReleasePost, Spec.outU64, relSubKv, SymVal.eval]
  rw [relPost_args env]
  dsimp only
  rw [valU64_symVar env 0, valU64_symVar env 1, valU64_symVar env 2, valU32_symVar env 3]
  unfold Spec.outU64 at hout
  rw [hout]
  dsimp only
  rw [hbits]
  have hlt0 := envU64_lt env 0
  have hlt2 := envU64_lt env 2
  rw [hpool]
  have hok : 0 ≤ 1 ∧ envU64 env 2 > 0 ∧ envU64 env 2 ≤ envU64 env 0 :=
    ⟨by decide, hdelta_pos, hdelta_le⟩
  constructor
  · intro _
    constructor
    · rfl
    · rw [reject64_eq]
      rw [pow64] at hlt0
      omega
  · constructor
    · intro hnot
      exact absurd hok hnot
    · constructor
      · intro h
        have : envU64 env 0 - envU64 env 2 + envU64 env 2 = envU64 env 0 := by omega
        exact this
      · intro h
        cases h.2


theorem rel_accept_en_post (env : SymEnv)
    (hinv : ¬ (envU32 env 3 > 1 ∨ envU64 env 2 = 0))
    (hpoolnot : envU32 env 3 ≠ 0)
    (hgt : ¬ envU64 env 2 > envU64 env 1) :
    Spec.budgetReleasePost
      { args := (symTemplateFrom 0 tys8).map (SymVal.eval env) }
      ⟨relSubEn.eval env, ⟨[]⟩⟩ := by
  have hp_le : envU32 env 3 ≤ 1 := by omega
  have hp_eq : envU32 env 3 = 1 := by omega
  have hdelta_pos : 0 < envU64 env 2 := by omega
  have hdelta_le : envU64 env 2 ≤ envU64 env 1 := by omega
  have heval := relSub_en_eval env
  let bits := BitVec.ofNat 128
    (Nat.mod (envU64 env 1 + (intWidthModulus .i64 - envU64 env 2))
      (intWidthModulus .i64))
  have heval' : SymScalar.eval env relSubEnScalar = ⟨.i64, false, bits⟩ := heval
  have hout := outU64_of_eval env relSubEnScalar heval' (ofNat_mod_lt _ .i64)
  have hbits : bits.toNat = envU64 env 1 - envU64 env 2 := by
    dsimp only [bits]
    rw [ofNat_mod_toNat]
    exact u64SubMod (envU64 env 1) (envU64 env 2) (envU64_lt env 1) (envU64_lt env 2) hdelta_le
  dsimp only [Spec.budgetReleasePost, Spec.outU64, relSubEn, SymVal.eval]
  rw [relPost_args env]
  dsimp only
  rw [valU64_symVar env 0, valU64_symVar env 1, valU64_symVar env 2, valU32_symVar env 3]
  unfold Spec.outU64 at hout
  rw [hout]
  dsimp only
  rw [hbits, hp_eq]
  have hlt1 := envU64_lt env 1
  have hok : 1 ≤ 1 ∧ envU64 env 2 > 0 ∧ envU64 env 2 ≤ envU64 env 1 :=
    ⟨by decide, hdelta_pos, hdelta_le⟩
  constructor
  · intro _
    constructor
    · rfl
    · rw [reject64_eq]
      rw [pow64] at hlt1
      omega
  · constructor
    · intro hnot
      exact absurd hok hnot
    · constructor
      · intro h
        cases h.2
      · intro h
        have : envU64 env 1 - envU64 env 2 + envU64 env 2 = envU64 env 1 := by omega
        exact this

theorem rel_reject_post (env : SymEnv)
    (hnotok : ¬ (envU32 env 3 ≤ 1 ∧ envU64 env 2 > 0 ∧
      envU64 env 2 ≤ (if envU32 env 3 = 0 then envU64 env 0 else envU64 env 1))) :
    Spec.budgetReleasePost
      { args := (symTemplateFrom 0 tys8).map (SymVal.eval env) }
      ⟨relRejectOut.eval env, ⟨[]⟩⟩ := by
  dsimp only [Spec.budgetReleasePost, Spec.outU64, relRejectOut, SymVal.eval]
  rw [relPost_args env]
  dsimp only
  rw [valU64_symVar env 0, valU64_symVar env 1, valU64_symVar env 2, valU32_symVar env 3]
  have hout := outU64_conc_of_lt (n := 18446744073709551615) (by rw [pow64]; decide)
  unfold Spec.outU64 at hout
  rw [hout]
  dsimp only
  rw [reject64_eq]
  constructor
  · intro hok
    exact absurd hok hnotok
  · constructor
    · intro _
      rfl
    · constructor
      · intro h
        exact absurd h.1 hnotok
      · intro h
        exact absurd h.1 hnotok

theorem rel_p1_facts (env : SymEnv) (hc : SymBool.eval env relPath1 = true) :
    ¬ (envU32 env 3 > 1 ∨ envU64 env 2 = 0) ∧ envU32 env 3 = 0 ∧
      ¬ (envU64 env 2 > envU64 env 0) := by
  have h := hc
  dsimp only [relPath1] at h
  simp only [symBool_bitAnd_eval, symBool_not_eval, relInv_eval, relPool0_eval,
    relDeltaGtKv_eval, Bool.and_eq_true, Bool.not_eq_true', bool_or_false_iff,
    decide_eq_true_eq, decide_eq_false_iff_not, and_assoc] at h
  constructor
  · intro hd
    cases hd with
    | inl hp => exact h.1 hp
    | inr hd0 => exact h.2.1 hd0
  constructor
  · exact h.2.2.1
  · exact h.2.2.2

theorem rel_p2_facts (env : SymEnv) (hc : SymBool.eval env relPath2 = true) :
    ¬ (envU32 env 3 > 1 ∨ envU64 env 2 = 0) ∧ envU32 env 3 ≠ 0 ∧
      ¬ (envU64 env 2 > envU64 env 1) := by
  have h := hc
  dsimp only [relPath2] at h
  simp only [symBool_bitAnd_eval, symBool_not_eval, relInv_eval, relPool0_eval,
    relDeltaGtEn_eval, Bool.and_eq_true, Bool.not_eq_true', bool_or_false_iff,
    decide_eq_false_iff_not, and_assoc] at h
  constructor
  · intro hd
    cases hd with
    | inl hp => exact h.1 hp
    | inr hd0 => exact h.2.1 hd0
  constructor
  · exact h.2.2.1
  · exact h.2.2.2

theorem rel_p3_facts (env : SymEnv) (hc : SymBool.eval env relPath3 = true) :
    ¬ (envU32 env 3 > 1 ∨ envU64 env 2 = 0) ∧ envU32 env 3 = 0 ∧
      envU64 env 2 > envU64 env 0 := by
  have h := hc
  dsimp only [relPath3] at h
  simp only [symBool_bitAnd_eval, symBool_not_eval, relInv_eval, relPool0_eval,
    relDeltaGtKv_eval, Bool.and_eq_true, Bool.not_eq_true', bool_or_false_iff,
    decide_eq_true_eq, decide_eq_false_iff_not, and_assoc] at h
  constructor
  · intro hd
    cases hd with
    | inl hp => exact h.1 hp
    | inr hd0 => exact h.2.1 hd0
  constructor
  · exact h.2.2.1
  · exact h.2.2.2

theorem rel_p4_facts (env : SymEnv) (hc : SymBool.eval env relPath4 = true) :
    ¬ (envU32 env 3 > 1 ∨ envU64 env 2 = 0) ∧ envU32 env 3 ≠ 0 ∧
      envU64 env 2 > envU64 env 1 := by
  have h := hc
  dsimp only [relPath4] at h
  simp only [symBool_bitAnd_eval, symBool_not_eval, relInv_eval, relPool0_eval,
    relDeltaGtEn_eval, Bool.and_eq_true, Bool.not_eq_true', bool_or_false_iff,
    decide_eq_true_eq, decide_eq_false_iff_not, and_assoc] at h
  constructor
  · intro hd
    cases hd with
    | inl hp => exact h.1 hp
    | inr hd0 => exact h.2.1 hd0
  constructor
  · exact h.2.2.1
  · exact h.2.2.2

theorem rel_p5_facts (env : SymEnv) (hc : SymBool.eval env relInv = true) :
    envU32 env 3 > 1 ∨ envU64 env 2 = 0 := by
  rw [relInv_eval] at hc
  rw [bool_or_true_iff] at hc
  cases hc with
  | inl h => exact Or.inl (of_decide_eq_true h)
  | inr h => exact Or.inr (of_decide_eq_true h)

theorem body8_posts :
    ∀ res, res ∈ [(relPath1, relSubKv), (relPath2, relSubEn),
            (relPath3, relRejectOut), (relPath4, relRejectOut),
            (relInv, relRejectOut)] →
      ∀ env : SymEnv, res.1.eval env = true →
        Spec.budgetReleaseContract.postReturn
          { args := (symTemplateFrom 0 tys8).map (SymVal.eval env) }
          ⟨res.2.eval env, ⟨[]⟩⟩ := by
  intro res hMem env hCond
  cases hMem with
  | head _ =>
    let ⟨hinv, hpool, hgt⟩ := rel_p1_facts env hCond
    exact rel_accept_kv_post env hinv hpool hgt
  | tail _ hTail =>
    cases hTail with
    | head _ =>
      let ⟨hinv, hpoolnot, hgt⟩ := rel_p2_facts env hCond
      exact rel_accept_en_post env hinv hpoolnot hgt
    | tail _ hTail2 =>
      cases hTail2 with
      | head _ =>
        let ⟨hinv, hpool, hgt⟩ := rel_p3_facts env hCond
        apply rel_reject_post env
        intro hok
        rw [hpool] at hok
        rw [ite_eq_left (rfl : (0:Nat) = 0)] at hok
        omega
      | tail _ hTail3 =>
        cases hTail3 with
        | head _ =>
          let ⟨hinv, hpoolnot, hgt⟩ := rel_p4_facts env hCond
          apply rel_reject_post env
          intro hok
          have hp_le : envU32 env 3 ≤ 1 := by omega
          have hp_eq : envU32 env 3 = 1 := by omega
          rw [hp_eq] at hok
          rw [ite_eq_right (by decide : ¬ ((1:Nat) = 0))] at hok
          omega
        | tail _ hTail4 =>
          cases hTail4 with
          | head _ =>
            have hdisj := rel_p5_facts env hCond
            apply rel_reject_post env
            intro hok
            cases hdisj with
            | inl hgt => omega
            | inr heq => omega
          | tail _ hNil => cases hNil

/-! ## Body 10: `choose_prefill_chunk` -/

def tys10 : List MirTy := [Spec.tyU32, Spec.tyU32, Spec.tyU32, Spec.tyU32]

theorem simpleTys10 : SimpleTys tys10 :=
  SimpleTys.int .i32 false _
    (SimpleTys.int .i32 false _
      (SimpleTys.int .i32 false _
        (SimpleTys.int .i32 false [] SimpleTys.nil)))

theorem body10_tys :
    (Captured.body_4.locals.drop 1).take Captured.body_4.argumentCount = tys10 := rfl

noncomputable def chunkRoomScalar : SymScalar :=
  .binOp .sub (.var 2 .i32 false) (.var 1 .i32 false)

noncomputable def chunkDecGtMax : SymBool :=
  .cmp .gt (.var 1 .i32 false) (.var 2 .i32 false)

noncomputable def chunkPendGtCap : SymBool :=
  .cmp .gt (.var 0 .i32 false) (.var 3 .i32 false)

noncomputable def chunkCapGtRoom : SymBool :=
  .cmp .gt (.var 3 .i32 false) chunkRoomScalar

noncomputable def chunkPendGtRoom : SymBool :=
  .cmp .gt (.var 0 .i32 false) chunkRoomScalar

noncomputable def chunkRoomOut : SymVal := .scalar chunkRoomScalar
noncomputable def chunkCapOut : SymVal := .scalar (.var 3 .i32 false)
noncomputable def chunkPendOut : SymVal := .scalar (.var 0 .i32 false)
noncomputable def chunkZeroOut : SymVal :=
  .conc (.scalar ⟨.i32, false, BitVec.ofNat 128 0⟩)

noncomputable def chunkPath1 : SymBool :=
  .bin .bitAnd (.bin .bitAnd (.not chunkDecGtMax) chunkPendGtCap) chunkCapGtRoom
noncomputable def chunkPath2 : SymBool :=
  .bin .bitAnd (.bin .bitAnd (.not chunkDecGtMax) chunkPendGtCap) (.not chunkCapGtRoom)
noncomputable def chunkPath3 : SymBool :=
  .bin .bitAnd (.bin .bitAnd (.not chunkDecGtMax) (.not chunkPendGtCap)) chunkPendGtRoom
noncomputable def chunkPath4 : SymBool :=
  .bin .bitAnd (.bin .bitAnd (.not chunkDecGtMax) (.not chunkPendGtCap)) (.not chunkPendGtRoom)

set_option maxRecDepth 20000 in
theorem body10_paths :
    symRunPathsF Captured.body_4 128 (.lit true)
      (symEntry Captured.body_4 (symTemplateFrom 0 tys10)) =
      some [(chunkPath1, chunkRoomOut), (chunkPath2, chunkCapOut),
            (chunkPath3, chunkRoomOut), (chunkPath4, chunkPendOut),
            (chunkDecGtMax, chunkZeroOut)] := rfl

theorem chunkPost_args (env : SymEnv) :
    (symTemplateFrom 0 tys10).map (SymVal.eval env) =
      [Val.scalar (SymScalar.eval env (.var 0 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 1 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 2 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 3 .i32 false))] := rfl

theorem u32SubMod (a b : Nat) (ha : a < Nat.pow 2 32) (hb : b < Nat.pow 2 32)
    (hle : b ≤ a) :
    Nat.mod (a + (intWidthModulus .i32 - b)) (intWidthModulus .i32) = a - b := by
  rw [intWidthModulus_i32, pow32] at *
  have hEq : a + (4294967296 - b) = (a - b) + 4294967296 := by omega
  rw [hEq]
  have hadd : Nat.mod ((a - b) + 4294967296) 4294967296 =
      Nat.mod (a - b) 4294967296 := Nat.add_mod_right (a - b) 4294967296
  rw [hadd]
  exact Nat.mod_eq_of_lt (by omega)

noncomputable def chunkRoomBits (env : SymEnv) : BitVec 128 :=
  BitVec.ofNat 128
    (Nat.mod (envU32 env 2 + (intWidthModulus .i32 - envU32 env 1))
      (intWidthModulus .i32))

theorem chunk_dec_gt_eval (env : SymEnv) :
    SymBool.eval env chunkDecGtMax = decide (envU32 env 1 > envU32 env 2) := by
  dsimp only [chunkDecGtMax]
  exact symCmpGtU32_eval env _ _ (symVarU32_eval env 1) (symVarU32_eval env 2)
    (symVarU32_bits_lt env 1) (symVarU32_bits_lt env 2)

theorem chunk_pend_gt_cap_eval (env : SymEnv) :
    SymBool.eval env chunkPendGtCap = decide (envU32 env 0 > envU32 env 3) := by
  dsimp only [chunkPendGtCap]
  exact symCmpGtU32_eval env _ _ (symVarU32_eval env 0) (symVarU32_eval env 3)
    (symVarU32_bits_lt env 0) (symVarU32_bits_lt env 3)

theorem chunkRoom_eval_expr (env : SymEnv) :
    SymScalar.eval env chunkRoomScalar = ⟨.i32, false, chunkRoomBits env⟩ := by
  dsimp only [chunkRoomScalar, chunkRoomBits]
  have hsub := symSub_unsigned_eval (env := env) (w := .i32)
    (lhs := .var 2 .i32 false) (rhs := .var 1 .i32 false)
    (b1 := truncateBits .i32 (envBits env 2))
    (b2 := truncateBits .i32 (envBits env 1))
    (symVarU32_eval env 2) (symVarU32_eval env 1)
    (symVarU32_bits_lt env 2) (symVarU32_bits_lt env 1)
  rw [hsub]
  dsimp only [envU32]

theorem chunkRoomBits_toNat (env : SymEnv) (hle : envU32 env 1 ≤ envU32 env 2) :
    (chunkRoomBits env).toNat = envU32 env 2 - envU32 env 1 := by
  dsimp only [chunkRoomBits]
  rw [ofNat_mod_toNat]
  exact u32SubMod (envU32 env 2) (envU32 env 1) (envU32_lt env 2) (envU32_lt env 1) hle

theorem chunkRoomBits_lt32 (env : SymEnv) :
    (chunkRoomBits env).toNat < intWidthModulus .i32 :=
  ofNat_mod_lt _ .i32

theorem chunkCap_eval (env : SymEnv) :
    SymBool.eval env chunkCapGtRoom = decide (envU32 env 3 > (chunkRoomBits env).toNat) := by
  dsimp only [chunkCapGtRoom]
  have hraw := symCmpGtU32_eval env (.var 3 .i32 false) chunkRoomScalar
    (ba := truncateBits .i32 (envBits env 3))
    (bb := chunkRoomBits env)
    (symVarU32_eval env 3) (chunkRoom_eval_expr env)
    (symVarU32_bits_lt env 3) (chunkRoomBits_lt32 env)
  rw [hraw]
  dsimp only [envU32]
  rfl

theorem chunkPendGtRoom_eval (env : SymEnv) :
    SymBool.eval env chunkPendGtRoom =
      decide (envU32 env 0 > (chunkRoomBits env).toNat) := by
  dsimp only [chunkPendGtRoom]
  have hraw := symCmpGtU32_eval env (.var 0 .i32 false) chunkRoomScalar
    (ba := truncateBits .i32 (envBits env 0))
    (bb := chunkRoomBits env)
    (symVarU32_eval env 0) (chunkRoom_eval_expr env)
    (symVarU32_bits_lt env 0) (chunkRoomBits_lt32 env)
  rw [hraw]
  dsimp only [envU32]
  rfl

theorem natMin_eq_left {a b : Nat} (h : a ≤ b) : Spec.natMin a b = a :=
  ite_eq_left h

theorem natMin_eq_right {a b : Nat} (h : ¬ a ≤ b) : Spec.natMin a b = b :=
  ite_eq_right h

theorem chunk_post_of_value (env : SymEnv) (outVal : SymVal) (r : Nat)
    (hdec_le : envU32 env 1 ≤ envU32 env 2)
    (hout : Spec.outU32 ⟨outVal.eval env, ⟨[]⟩⟩ = some r)
    (hr_db : r = Spec.natMin (envU32 env 0)
      (Spec.natMin (envU32 env 3) (envU32 env 2 - envU32 env 1)))
    (hr_pend : r ≤ envU32 env 0) (hr_cap : r ≤ envU32 env 3)
    (hr_sum : envU32 env 1 + r ≤ envU32 env 2) :
    Spec.choosePrefillChunkPost
      { args := (symTemplateFrom 0 tys10).map (SymVal.eval env) }
      ⟨outVal.eval env, ⟨[]⟩⟩ := by
  dsimp only [Spec.choosePrefillChunkPost, Spec.outU32]
  rw [chunkPost_args env]
  dsimp only
  rw [valU32_symVar env 0, valU32_symVar env 1, valU32_symVar env 2, valU32_symVar env 3]
  unfold Spec.outU32 at hout
  rw [hout]
  dsimp only
  rw [ite_eq_right (by omega : ¬ (envU32 env 1 > envU32 env 2))]
  exact ⟨hr_db, hr_pend, hr_cap, hr_sum⟩

theorem chunk_post_zero (env : SymEnv) (outVal : SymVal)
    (hdec_gt : envU32 env 1 > envU32 env 2)
    (hout : Spec.outU32 ⟨outVal.eval env, ⟨[]⟩⟩ = some 0) :
    Spec.choosePrefillChunkPost
      { args := (symTemplateFrom 0 tys10).map (SymVal.eval env) }
      ⟨outVal.eval env, ⟨[]⟩⟩ := by
  dsimp only [Spec.choosePrefillChunkPost, Spec.outU32]
  rw [chunkPost_args env]
  dsimp only
  rw [valU32_symVar env 0, valU32_symVar env 1, valU32_symVar env 2, valU32_symVar env 3]
  unfold Spec.outU32 at hout
  rw [hout]
  dsimp only
  rw [ite_eq_left (by omega : envU32 env 1 > envU32 env 2)]

theorem chunkRoom_out (env : SymEnv) (hle : envU32 env 1 ≤ envU32 env 2) :
    Spec.outU32 ⟨chunkRoomOut.eval env, ⟨[]⟩⟩ =
      some (envU32 env 2 - envU32 env 1) := by
  have heval := chunkRoom_eval_expr env
  have hlt : (chunkRoomBits env).toNat < intWidthModulus .i32 := by
    rw [chunkRoomBits_toNat env hle, intWidthModulus_i32]
    exact Nat.lt_of_le_of_lt (Nat.sub_le _ _) (envU32_lt env 2)
  have hout := outU32_of_eval env chunkRoomScalar heval hlt
  dsimp only [chunkRoomOut, SymVal.eval]
  rw [hout, chunkRoomBits_toNat env hle]

theorem chunkCap_out (env : SymEnv) :
    Spec.outU32 ⟨chunkCapOut.eval env, ⟨[]⟩⟩ = some (envU32 env 3) := by
  dsimp only [chunkCapOut, SymVal.eval, Spec.outU32]
  rw [valU32_symVar env 3]

theorem chunkPend_out (env : SymEnv) :
    Spec.outU32 ⟨chunkPendOut.eval env, ⟨[]⟩⟩ = some (envU32 env 0) := by
  dsimp only [chunkPendOut, SymVal.eval, Spec.outU32]
  rw [valU32_symVar env 0]

theorem chunkZero_out (env : SymEnv) :
    Spec.outU32 ⟨chunkZeroOut.eval env, ⟨[]⟩⟩ = some 0 := by
  dsimp only [chunkZeroOut, SymVal.eval]
  exact outU32_conc_of_lt (n := 0) (by decide)

theorem chunk_p1_facts (env : SymEnv) (hc : SymBool.eval env chunkPath1 = true) :
    ¬ (envU32 env 1 > envU32 env 2) ∧ envU32 env 0 > envU32 env 3 ∧
      envU32 env 3 > (chunkRoomBits env).toNat := by
  have h := hc
  dsimp only [chunkPath1] at h
  simp only [symBool_bitAnd_eval, symBool_not_eval, chunk_dec_gt_eval,
    chunk_pend_gt_cap_eval, chunkCap_eval, Bool.and_eq_true, Bool.not_eq_true',
    decide_eq_true_eq, decide_eq_false_iff_not, and_assoc] at h
  exact h

theorem chunk_p2_facts (env : SymEnv) (hc : SymBool.eval env chunkPath2 = true) :
    ¬ (envU32 env 1 > envU32 env 2) ∧ envU32 env 0 > envU32 env 3 ∧
      ¬ (envU32 env 3 > (chunkRoomBits env).toNat) := by
  have h := hc
  dsimp only [chunkPath2] at h
  simp only [symBool_bitAnd_eval, symBool_not_eval, chunk_dec_gt_eval,
    chunk_pend_gt_cap_eval, chunkCap_eval, Bool.and_eq_true, Bool.not_eq_true',
    decide_eq_true_eq, decide_eq_false_iff_not, and_assoc] at h
  exact h

theorem chunk_p3_facts (env : SymEnv) (hc : SymBool.eval env chunkPath3 = true) :
    ¬ (envU32 env 1 > envU32 env 2) ∧ ¬ (envU32 env 0 > envU32 env 3) ∧
      envU32 env 0 > (chunkRoomBits env).toNat := by
  have h := hc
  dsimp only [chunkPath3] at h
  simp only [symBool_bitAnd_eval, symBool_not_eval, chunk_dec_gt_eval,
    chunk_pend_gt_cap_eval, chunkPendGtRoom_eval, Bool.and_eq_true, Bool.not_eq_true',
    decide_eq_true_eq, decide_eq_false_iff_not, and_assoc] at h
  exact h

theorem chunk_p4_facts (env : SymEnv) (hc : SymBool.eval env chunkPath4 = true) :
    ¬ (envU32 env 1 > envU32 env 2) ∧ ¬ (envU32 env 0 > envU32 env 3) ∧
      ¬ (envU32 env 0 > (chunkRoomBits env).toNat) := by
  have h := hc
  dsimp only [chunkPath4] at h
  simp only [symBool_bitAnd_eval, symBool_not_eval, chunk_dec_gt_eval,
    chunk_pend_gt_cap_eval, chunkPendGtRoom_eval, Bool.and_eq_true, Bool.not_eq_true',
    decide_eq_false_iff_not, and_assoc] at h
  exact h

theorem body10_posts :
    ∀ res, res ∈ [(chunkPath1, chunkRoomOut), (chunkPath2, chunkCapOut),
            (chunkPath3, chunkRoomOut), (chunkPath4, chunkPendOut),
            (chunkDecGtMax, chunkZeroOut)] →
      ∀ env : SymEnv, res.1.eval env = true →
        Spec.choosePrefillChunkContract.postReturn
          { args := (symTemplateFrom 0 tys10).map (SymVal.eval env) }
          ⟨res.2.eval env, ⟨[]⟩⟩ := by
  intro res hMem env hCond
  cases hMem with
  | head _ =>
    let ⟨hnotdec, hpg, hcapgt⟩ := chunk_p1_facts env hCond
    have hle : envU32 env 1 ≤ envU32 env 2 := by omega
    rw [chunkRoomBits_toNat env hle] at hcapgt
    have hout := chunkRoom_out env hle
    apply chunk_post_of_value env chunkRoomOut (envU32 env 2 - envU32 env 1) hle hout
    · rw [natMin_eq_right (by omega : ¬ envU32 env 3 ≤ envU32 env 2 - envU32 env 1)]
      rw [natMin_eq_right (by omega : ¬ envU32 env 0 ≤ envU32 env 2 - envU32 env 1)]
    · omega
    · omega
    · omega
  | tail _ hTail =>
    cases hTail with
    | head _ =>
      let ⟨hnotdec, hpg, hcapnot⟩ := chunk_p2_facts env hCond
      have hle : envU32 env 1 ≤ envU32 env 2 := by omega
      rw [chunkRoomBits_toNat env hle] at hcapnot
      have hout := chunkCap_out env
      apply chunk_post_of_value env chunkCapOut (envU32 env 3) hle hout
      · rw [natMin_eq_left (by omega : envU32 env 3 ≤ envU32 env 2 - envU32 env 1)]
        rw [natMin_eq_right (by omega : ¬ envU32 env 0 ≤ envU32 env 3)]
      · omega
      · omega
      · omega
    | tail _ hTail2 =>
      cases hTail2 with
      | head _ =>
        let ⟨hnotdec, hnotpg, hpgroom⟩ := chunk_p3_facts env hCond
        have hle : envU32 env 1 ≤ envU32 env 2 := by omega
        rw [chunkRoomBits_toNat env hle] at hpgroom
        have hout := chunkRoom_out env hle
        apply chunk_post_of_value env chunkRoomOut (envU32 env 2 - envU32 env 1) hle hout
        · rw [natMin_eq_right (by omega : ¬ envU32 env 3 ≤ envU32 env 2 - envU32 env 1)]
          rw [natMin_eq_right (by omega : ¬ envU32 env 0 ≤ envU32 env 2 - envU32 env 1)]
        · omega
        · omega
        · omega
      | tail _ hTail3 =>
        cases hTail3 with
        | head _ =>
          let ⟨hnotdec, hnotpg, hnotroom⟩ := chunk_p4_facts env hCond
          have hle : envU32 env 1 ≤ envU32 env 2 := by omega
          rw [chunkRoomBits_toNat env hle] at hnotroom
          have hout := chunkPend_out env
          apply chunk_post_of_value env chunkPendOut (envU32 env 0) hle hout
          · have hmin : envU32 env 0 ≤
                Spec.natMin (envU32 env 3) (envU32 env 2 - envU32 env 1) := by
              dsimp only [Spec.natMin]
              split <;> omega
            rw [natMin_eq_left hmin]
          · omega
          · omega
          · omega
        | tail _ hTail4 =>
          cases hTail4 with
          | head _ =>
            rw [chunk_dec_gt_eval] at hCond
            have hdecgt : envU32 env 1 > envU32 env 2 := of_decide_eq_true hCond
            have hout := chunkZero_out env
            exact chunk_post_zero env chunkZeroOut hdecgt hout
          | tail _ hNil => cases hNil

/-! ## Body 4: `armor_decision` -/

def tys4 : List MirTy := [Spec.tyU32, Spec.tyU32, Spec.tyBool, Spec.tyBool]

theorem simpleTys4 : SimpleTys tys4 :=
  SimpleTys.int .i32 false _
    (SimpleTys.int .i32 false _
      (SimpleTys.bool _ (SimpleTys.bool [] SimpleTys.nil)))

theorem body4_tys :
    (Captured.body_19.locals.drop 1).take Captured.body_19.argumentCount = tys4 := rfl

noncomputable def armorNeq : SymBool :=
  .cmp .ne (.var 0 .i32 false) (.var 1 .i32 false)

noncomputable def armorOff : SymBool :=
  .bin .bitOr (.not (.var 2)) (.var 3)

noncomputable def armorP1 : SymBool :=
  .bin .bitAnd (.not armorNeq) (.not armorOff)

noncomputable def armorP2 : SymBool :=
  .bin .bitAnd (.not armorNeq) armorOff

noncomputable def armorOut0 : SymVal :=
  .conc (.scalar ⟨.i32, false, BitVec.ofNat 128 0⟩)
noncomputable def armorOut1 : SymVal :=
  .conc (.scalar ⟨.i32, false, BitVec.ofNat 128 1⟩)
noncomputable def armorOut2 : SymVal :=
  .conc (.scalar ⟨.i32, false, BitVec.ofNat 128 2⟩)

theorem body4_paths :
    symRunPathsF Captured.body_19 128 (.lit true)
      (symEntry Captured.body_19 (symTemplateFrom 0 tys4)) =
      some [(armorP1, armorOut2), (armorP2, armorOut1),
            (armorNeq, armorOut0)] := rfl

theorem symCmpNeU32_eval (env : SymEnv) (a b : SymScalar) {ba bb : BitVec 128}
    (ha : SymScalar.eval env a = ⟨.i32, false, ba⟩)
    (hb : SymScalar.eval env b = ⟨.i32, false, bb⟩)
    (h1 : ba.toNat < intWidthModulus .i32) (h2 : bb.toNat < intWidthModulus .i32) :
    SymBool.eval env (.cmp .ne a b) = !decide (ba.toNat = bb.toNat) := by
  exact symBool_cmp_unsigned_eval env .ne .i32 a b ha hb h1 h2
    (Or.inr (Or.inl rfl))

theorem armorNeq_eval (env : SymEnv) :
    SymBool.eval env armorNeq = !decide (envU32 env 0 = envU32 env 1) := by
  dsimp only [armorNeq]
  rw [symCmpNeU32_eval env _ _ (symVarU32_eval env 0) (symVarU32_eval env 1)
    (symVarU32_bits_lt env 0) (symVarU32_bits_lt env 1)]
  dsimp only [envU32]
  rfl

theorem armorOff_eval (env : SymEnv) :
    SymBool.eval env armorOff = (!(envBool env 2) || envBool env 3) := by
  dsimp only [armorOff]
  rw [symBool_bitOr_eval, symBool_not_eval, symVarBool_eval env 2, symVarBool_eval env 3]

theorem bool_not_or' (a b : Bool) : (!(a || b)) = (!a && !b) := by
  cases a <;> cases b <;> rfl

theorem armorP1_eval (env : SymEnv) :
    SymBool.eval env armorP1 =
      (decide (envU32 env 0 = envU32 env 1) && envBool env 2 && !(envBool env 3)) := by
  dsimp only [armorP1]
  rw [symBool_bitAnd_eval, symBool_not_eval, armorNeq_eval, symBool_not_eval, armorOff_eval]
  simp only [Bool.not_not, bool_not_or', Bool.and_assoc]

theorem armorP2_eval (env : SymEnv) :
    SymBool.eval env armorP2 =
      (decide (envU32 env 0 = envU32 env 1) && (!(envBool env 2) || envBool env 3)) := by
  dsimp only [armorP2]
  rw [symBool_bitAnd_eval, symBool_not_eval, armorNeq_eval, armorOff_eval]
  simp only [Bool.not_not]

theorem armor_args (env : SymEnv) :
    (symTemplateFrom 0 tys4).map (SymVal.eval env) =
      [Val.scalar (SymScalar.eval env (.var 0 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 1 .i32 false)),
       Val.bool (SymBool.eval env (.var 2)),
       Val.bool (SymBool.eval env (.var 3))] := rfl

theorem armor_p1_facts (env : SymEnv) (hc : SymBool.eval env armorP1 = true) :
    envU32 env 0 = envU32 env 1 ∧ envBool env 2 = true ∧ envBool env 3 = false := by
  rw [armorP1_eval] at hc
  simp only [Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true', and_assoc] at hc
  exact hc

theorem armor_p2_facts (env : SymEnv) (hc : SymBool.eval env armorP2 = true) :
    envU32 env 0 = envU32 env 1 ∧ (envBool env 2 = false ∨ envBool env 3 = true) := by
  rw [armorP2_eval] at hc
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hc
  let ⟨h1, h2⟩ := hc
  constructor
  · exact h1
  · cases ad : envBool env 2 with
    | false => exact Or.inl rfl
    | true =>
      cases oo : envBool env 3 with
      | true => exact Or.inr rfl
      | false => rw [ad, oo] at h2; cases h2

theorem armor_p3_facts (env : SymEnv) (hc : SymBool.eval env armorNeq = true) :
    envU32 env 0 ≠ envU32 env 1 := by
  rw [armorNeq_eval] at hc
  rw [Bool.not_eq_true'] at hc
  exact of_decide_eq_false hc

theorem armor_p1_post (env : SymEnv) (hc : SymBool.eval env armorP1 = true) :
    Spec.armorDecisionPost
      { args := (symTemplateFrom 0 tys4).map (SymVal.eval env) }
      ⟨armorOut2.eval env, ⟨[]⟩⟩ := by
  let ⟨hku, had, hoo⟩ := armor_p1_facts env hc
  have hout : Spec.outU32 ⟨armorOut2.eval env, ⟨[]⟩⟩ = some 2 := by
    dsimp only [armorOut2, SymVal.eval]
    exact outU32_conc_of_lt (n := 2) (by decide)
  dsimp only [Spec.armorDecisionPost, Spec.outU32, SymVal.eval]
  rw [armor_args env]
  dsimp only
  rw [valU32_symVar env 0, valU32_symVar env 1, valBool_symVar env 2, valBool_symVar env 3]
  unfold Spec.outU32 at hout
  rw [hout]
  dsimp only
  simp only [hku, had, hoo, ne_eq, not_true_eq_false, ite_false, and_true, true_and,
    reduceIte]
  simp

theorem armor_p2_post (env : SymEnv) (hc : SymBool.eval env armorP2 = true) :
    Spec.armorDecisionPost
      { args := (symTemplateFrom 0 tys4).map (SymVal.eval env) }
      ⟨armorOut1.eval env, ⟨[]⟩⟩ := by
  let ⟨hku, hoff⟩ := armor_p2_facts env hc
  have hout : Spec.outU32 ⟨armorOut1.eval env, ⟨[]⟩⟩ = some 1 := by
    dsimp only [armorOut1, SymVal.eval]
    exact outU32_conc_of_lt (n := 1) (by decide)
  have hnotad : ¬ (envBool env 2 = true ∧ envBool env 3 = false) := by
    intro h
    cases hoff with
    | inl h2 => rw [h.1] at h2; cases h2
    | inr h3 => rw [h.2] at h3; cases h3
  dsimp only [Spec.armorDecisionPost, Spec.outU32, SymVal.eval]
  rw [armor_args env]
  dsimp only
  rw [valU32_symVar env 0, valU32_symVar env 1, valBool_symVar env 2, valBool_symVar env 3]
  unfold Spec.outU32 at hout
  rw [hout]
  dsimp only
  simp [hku, hnotad]

theorem armor_p3_post (env : SymEnv) (hc : SymBool.eval env armorNeq = true) :
    Spec.armorDecisionPost
      { args := (symTemplateFrom 0 tys4).map (SymVal.eval env) }
      ⟨armorOut0.eval env, ⟨[]⟩⟩ := by
  have hku := armor_p3_facts env hc
  have hout : Spec.outU32 ⟨armorOut0.eval env, ⟨[]⟩⟩ = some 0 := by
    dsimp only [armorOut0, SymVal.eval]
    exact outU32_conc_of_lt (n := 0) (by decide)
  dsimp only [Spec.armorDecisionPost, Spec.outU32, SymVal.eval]
  rw [armor_args env]
  dsimp only
  rw [valU32_symVar env 0, valU32_symVar env 1, valBool_symVar env 2, valBool_symVar env 3]
  unfold Spec.outU32 at hout
  rw [hout]
  dsimp only
  simp [hku]

theorem body4_posts :
    ∀ res, res ∈ [(armorP1, armorOut2), (armorP2, armorOut1),
            (armorNeq, armorOut0)] →
      ∀ env : SymEnv, res.1.eval env = true →
        Spec.armorDecisionContract.postReturn
          { args := (symTemplateFrom 0 tys4).map (SymVal.eval env) }
          ⟨res.2.eval env, ⟨[]⟩⟩ := by
  intro res hMem env hCond
  cases hMem with
  | head _ => exact armor_p1_post env hCond
  | tail _ hTail =>
    cases hTail with
    | head _ => exact armor_p2_post env hCond
    | tail _ hTail2 =>
      cases hTail2 with
      | head _ => exact armor_p3_post env hCond
      | tail _ hNil => cases hNil

/-! ## Body 7: `budget_try_reserve` -/

def tys7 : List MirTy :=
  [Spec.tyU64, Spec.tyU64, Spec.tyU64, Spec.tyU64, Spec.tyU64, Spec.tyU64, Spec.tyU32]

theorem simpleTys7 : SimpleTys tys7 :=
  SimpleTys.int .i64 false _
    (SimpleTys.int .i64 false _
      (SimpleTys.int .i64 false _
        (SimpleTys.int .i64 false _
          (SimpleTys.int .i64 false _
            (SimpleTys.int .i64 false _
              (SimpleTys.int .i32 false [] SimpleTys.nil))))))

theorem body7_tys :
    (Captured.body_3.locals.drop 1).take Captured.body_3.argumentCount = tys7 := rfl

noncomputable def resCast (i : Nat) : SymScalar :=
  .cast .i128 false (.var i .i64 false)

noncomputable def resBase : SymScalar :=
  .binOp .add
    (.binOp .add
      (.binOp .add (resCast 0) (resCast 1))
      (resCast 2))
    (resCast 3)

noncomputable def resTotal : SymScalar :=
  .binOp .add resBase (resCast 5)

noncomputable def resEnd0 : SymScalar :=
  .binOp .add (resCast 2) (resCast 5)

noncomputable def resEnd1 : SymScalar :=
  .binOp .add (resCast 3) (resCast 5)

noncomputable def resLitReject : SymScalar :=
  .lit ⟨.i128, false, BitVec.ofNat 128 18446744073709551615⟩

noncomputable def resInvalid : SymBool :=
  .bin .bitOr
    (.cmp .gt (.var 6 .i32 false) symLitI32U1)
    (.cmp .eq (.var 5 .i64 false) symLitI64U0)

noncomputable def resBaseGt : SymBool :=
  .cmp .gt resBase (resCast 4)

noncomputable def resTotalGt : SymBool :=
  .cmp .gt resTotal (resCast 4)

noncomputable def resPool0 : SymBool :=
  .cmp .eq (.var 6 .i32 false) symLitI32U0

noncomputable def resEnd0Ge : SymBool :=
  .cmp .ge resEnd0 resLitReject

noncomputable def resEnd1Ge : SymBool :=
  .cmp .ge resEnd1 resLitReject

noncomputable def resNext0Scalar : SymScalar :=
  .cast .i64 false resEnd0

noncomputable def resNext1Scalar : SymScalar :=
  .cast .i64 false resEnd1

noncomputable def resNext0Out : SymVal := .scalar resNext0Scalar
noncomputable def resNext1Out : SymVal := .scalar resNext1Scalar

noncomputable def resRejectOut : SymVal :=
  .conc (.scalar ⟨.i64, false, BitVec.ofNat 128 18446744073709551615⟩)

noncomputable def resPath1 : SymBool :=
  .bin .bitAnd
    (.bin .bitAnd
      (.bin .bitAnd
        (.bin .bitAnd (.not resInvalid) (.not resBaseGt))
        (.not resTotalGt))
      resPool0)
    (.not resEnd0Ge)

noncomputable def resPath2 : SymBool :=
  .bin .bitAnd
    (.bin .bitAnd
      (.bin .bitAnd
        (.bin .bitAnd (.not resInvalid) (.not resBaseGt))
        (.not resTotalGt))
      (.not resPool0))
    (.not resEnd1Ge)

noncomputable def resPath3 : SymBool :=
  .bin .bitAnd
    (.bin .bitAnd
      (.bin .bitAnd
        (.bin .bitAnd (.not resInvalid) (.not resBaseGt))
        (.not resTotalGt))
      resPool0)
    resEnd0Ge

noncomputable def resPath4 : SymBool :=
  .bin .bitAnd
    (.bin .bitAnd
      (.bin .bitAnd
        (.bin .bitAnd (.not resInvalid) (.not resBaseGt))
        (.not resTotalGt))
      (.not resPool0))
    resEnd1Ge

noncomputable def resPath5 : SymBool :=
  .bin .bitAnd
    (.bin .bitAnd (.not resInvalid) (.not resBaseGt))
    resTotalGt

noncomputable def resPath6 : SymBool :=
  .bin .bitAnd (.not resInvalid) resBaseGt

set_option maxRecDepth 30000 in
set_option maxHeartbeats 4000000 in
theorem body7_paths :
    symRunPathsF Captured.body_3 256 (.lit true)
      (symEntry Captured.body_3 (symTemplateFrom 0 tys7)) =
      some [(resPath1, resNext0Out), (resPath2, resNext1Out),
            (resPath3, resRejectOut), (resPath4, resRejectOut),
            (resPath5, resRejectOut), (resPath6, resRejectOut),
            (resInvalid, resRejectOut)] := rfl

theorem res_args (env : SymEnv) :
    (symTemplateFrom 0 tys7).map (SymVal.eval env) =
      [Val.scalar (SymScalar.eval env (.var 0 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 1 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 2 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 3 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 4 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 5 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 6 .i32 false))] := rfl

theorem envU64_num_lt (env : SymEnv) (i : Nat) :
    envU64 env i < 18446744073709551616 := by
  have h := envU64_lt env i
  rwa [pow64] at h

theorem envU64_lt_pow128 (env : SymEnv) (i : Nat) : envU64 env i < Nat.pow 2 128 :=
  lt_pow128_of_u64 _ (envU64_lt env i)

theorem sum2_lt128 (a b : Nat)
    (ha : a < 18446744073709551616) (hb : b < 18446744073709551616) :
    a + b < Nat.pow 2 128 := by
  have h : Nat.pow 2 128 = 2^128 := rfl
  rw [h]; omega

theorem sum3_lt128 (a b c : Nat)
    (ha : a < 18446744073709551616) (hb : b < 18446744073709551616)
    (hc : c < 18446744073709551616) : a + b + c < Nat.pow 2 128 := by
  have h : Nat.pow 2 128 = 2^128 := rfl
  rw [h]; omega

theorem sum4_lt128 (a b c d : Nat)
    (ha : a < 18446744073709551616) (hb : b < 18446744073709551616)
    (hc : c < 18446744073709551616) (hd : d < 18446744073709551616) :
    a + b + c + d < Nat.pow 2 128 := by
  have h : Nat.pow 2 128 = 2^128 := rfl
  rw [h]; omega

theorem sum5_lt128 (a b c d e : Nat)
    (ha : a < 18446744073709551616) (hb : b < 18446744073709551616)
    (hc : c < 18446744073709551616) (hd : d < 18446744073709551616)
    (he : e < 18446744073709551616) : a + b + c + d + e < Nat.pow 2 128 := by
  have h : Nat.pow 2 128 = 2^128 := rfl
  rw [h]; omega

theorem envBase_lt128 (env : SymEnv) :
    envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 < Nat.pow 2 128 :=
  sum4_lt128 _ _ _ _ (envU64_num_lt env 0) (envU64_num_lt env 1)
    (envU64_num_lt env 2) (envU64_num_lt env 3)

theorem envTotal_lt128 (env : SymEnv) :
    envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 + envU64 env 5 <
      Nat.pow 2 128 :=
  sum5_lt128 _ _ _ _ _ (envU64_num_lt env 0) (envU64_num_lt env 1)
    (envU64_num_lt env 2) (envU64_num_lt env 3) (envU64_num_lt env 5)

theorem ofNat128_lt_i128 (n : Nat) :
    (BitVec.ofNat 128 n).toNat < intWidthModulus .i128 := by
  rw [intWidthModulus_i128]
  exact (BitVec.ofNat 128 n).isLt

theorem symAddU128_of_nat (env : SymEnv) (lhs rhs : SymScalar) {n m : Nat}
    (hl : SymScalar.eval env lhs = ⟨.i128, false, BitVec.ofNat 128 n⟩)
    (hr : SymScalar.eval env rhs = ⟨.i128, false, BitVec.ofNat 128 m⟩)
    (hn : n < Nat.pow 2 128) (hm : m < Nat.pow 2 128)
    (hsum : n + m < Nat.pow 2 128) :
    SymScalar.eval env (.binOp .add lhs rhs) =
      ⟨.i128, false, BitVec.ofNat 128 (n + m)⟩ := by
  have h1 : (BitVec.ofNat 128 n).toNat < intWidthModulus .i128 := by
    rw [ofNat128_toNat_of_lt hn, intWidthModulus_i128]
    exact hn
  have h2 : (BitVec.ofNat 128 m).toNat < intWidthModulus .i128 := by
    rw [ofNat128_toNat_of_lt hm, intWidthModulus_i128]
    exact hm
  have hadd := symAdd_unsigned_eval (env := env) (w := .i128) (lhs := lhs) (rhs := rhs)
    (b1 := BitVec.ofNat 128 n) (b2 := BitVec.ofNat 128 m) hl hr h1 h2
  rw [hadd]
  have hmod : Nat.mod
      ((BitVec.ofNat 128 n).toNat + (BitVec.ofNat 128 m).toNat)
      (intWidthModulus .i128) = n + m := by
    rw [ofNat128_toNat_of_lt hn, ofNat128_toNat_of_lt hm, intWidthModulus_i128]
    exact Nat.mod_eq_of_lt hsum
  rw [hmod]

theorem resCast_eval (env : SymEnv) (i : Nat) :
    SymScalar.eval env (resCast i) = ⟨.i128, false, BitVec.ofNat 128 (envU64 env i)⟩ := by
  dsimp only [resCast]
  exact symCastU64U128_eval env i

theorem resBase_eval (env : SymEnv) :
    SymScalar.eval env resBase =
      ⟨.i128, false, BitVec.ofNat 128
        (envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3)⟩ := by
  dsimp only [resBase]
  have h0 := envU64_num_lt env 0
  have h1 := envU64_num_lt env 1
  have h2 := envU64_num_lt env 2
  have h3 := envU64_num_lt env 3
  have h01 : envU64 env 0 + envU64 env 1 < Nat.pow 2 128 := sum2_lt128 _ _ h0 h1
  have h012 : envU64 env 0 + envU64 env 1 + envU64 env 2 < Nat.pow 2 128 :=
    sum3_lt128 _ _ _ h0 h1 h2
  have h0123 := envBase_lt128 env
  have ha := symAddU128_of_nat env (resCast 0) (resCast 1)
    (resCast_eval env 0) (resCast_eval env 1)
    (envU64_lt_pow128 env 0) (envU64_lt_pow128 env 1) h01
  have hb := symAddU128_of_nat env (.binOp .add (resCast 0) (resCast 1)) (resCast 2)
    ha (resCast_eval env 2) h01 (envU64_lt_pow128 env 2) h012
  exact symAddU128_of_nat env
    (.binOp .add (.binOp .add (resCast 0) (resCast 1)) (resCast 2)) (resCast 3)
    hb (resCast_eval env 3) h012 (envU64_lt_pow128 env 3) h0123

theorem resTotal_eval (env : SymEnv) :
    SymScalar.eval env resTotal =
      ⟨.i128, false, BitVec.ofNat 128
        (envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 + envU64 env 5)⟩ := by
  dsimp only [resTotal]
  exact symAddU128_of_nat env resBase (resCast 5)
    (resBase_eval env) (resCast_eval env 5)
    (envBase_lt128 env) (envU64_lt_pow128 env 5) (envTotal_lt128 env)

theorem resEnd0_eval (env : SymEnv) :
    SymScalar.eval env resEnd0 =
      ⟨.i128, false, BitVec.ofNat 128 (envU64 env 2 + envU64 env 5)⟩ := by
  dsimp only [resEnd0]
  have hsum := sum2_lt128 (envU64 env 2) (envU64 env 5)
    (envU64_num_lt env 2) (envU64_num_lt env 5)
  exact symAddU128_of_nat env (resCast 2) (resCast 5)
    (resCast_eval env 2) (resCast_eval env 5)
    (envU64_lt_pow128 env 2) (envU64_lt_pow128 env 5) hsum

theorem resEnd1_eval (env : SymEnv) :
    SymScalar.eval env resEnd1 =
      ⟨.i128, false, BitVec.ofNat 128 (envU64 env 3 + envU64 env 5)⟩ := by
  dsimp only [resEnd1]
  have hsum := sum2_lt128 (envU64 env 3) (envU64 env 5)
    (envU64_num_lt env 3) (envU64_num_lt env 5)
  exact symAddU128_of_nat env (resCast 3) (resCast 5)
    (resCast_eval env 3) (resCast_eval env 5)
    (envU64_lt_pow128 env 3) (envU64_lt_pow128 env 5) hsum

theorem symLitU128_eval (env : SymEnv) (n : Nat) :
    SymScalar.eval env (.lit ⟨.i128, false, BitVec.ofNat 128 n⟩) =
      ⟨.i128, false, BitVec.ofNat 128 n⟩ := by
  dsimp only [SymScalar.eval]
  rw [truncateBitsComp_eq]
  apply congrArg (fun bv => ScalarVal.mk .i128 false bv)
  apply truncateBits_of_toNat_lt
  rw [intWidthModulus_i128]
  exact (BitVec.ofNat 128 n).isLt

theorem resInvalid_eval (env : SymEnv) :
    SymBool.eval env resInvalid =
      (decide (envU32 env 6 > 1) || decide (envU64 env 5 = 0)) := by
  dsimp only [resInvalid]
  rw [symBool_bitOr_eval]
  have hgt := symCmpGtU32_eval env (.var 6 .i32 false) symLitI32U1
    (symVarU32_eval env 6) (symLitI32U1_eval env)
    (symVarU32_bits_lt env 6) (ofNat32_lt32 1 (by decide))
  have heq := symCmpEq_u64_eval env (.var 5 .i64 false) symLitI64U0
    (symVarU64_eval env 5) (symLitI64U0_eval env)
    (symVarU64_bits_lt env 5) (ofNat64_lt64 0 (by decide))
  rw [hgt, heq, ofNat64_toNat 1 (by decide), ofNat64_toNat 0 (by decide)]
  dsimp only [envU32, envU64]
  rfl

theorem resPool0_eval (env : SymEnv) :
    SymBool.eval env resPool0 = decide (envU32 env 6 = 0) := by
  dsimp only [resPool0]
  rw [symCmpEq_u32_eval env _ _ (symVarU32_eval env 6) (symLitI32U0_eval env)
    (symVarU32_bits_lt env 6) (ofNat32_lt32 0 (by decide))]
  rw [ofNat64_toNat 0 (by decide)]
  dsimp only [envU32]
  rfl

theorem symCmpGtU128_eval (env : SymEnv) (a b : SymScalar) {ba bb : BitVec 128}
    (ha : SymScalar.eval env a = ⟨.i128, false, ba⟩)
    (hb : SymScalar.eval env b = ⟨.i128, false, bb⟩)
    (h1 : ba.toNat < intWidthModulus .i128) (h2 : bb.toNat < intWidthModulus .i128) :
    SymBool.eval env (.cmp .gt a b) = decide (ba.toNat > bb.toNat) := by
  exact symBool_cmp_unsigned_eval env .gt .i128 a b ha hb h1 h2
    (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))

theorem symCmpGeU128_eval (env : SymEnv) (a b : SymScalar) {ba bb : BitVec 128}
    (ha : SymScalar.eval env a = ⟨.i128, false, ba⟩)
    (hb : SymScalar.eval env b = ⟨.i128, false, bb⟩)
    (h1 : ba.toNat < intWidthModulus .i128) (h2 : bb.toNat < intWidthModulus .i128) :
    SymBool.eval env (.cmp .ge a b) = decide (ba.toNat ≥ bb.toNat) := by
  exact symBool_cmp_unsigned_eval env .ge .i128 a b ha hb h1 h2
    (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))

theorem resBaseGt_eval (env : SymEnv) :
    SymBool.eval env resBaseGt =
      decide (envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 > envU64 env 4) := by
  dsimp only [resBaseGt]
  have hraw := symCmpGtU128_eval env resBase (resCast 4)
    (ba := BitVec.ofNat 128
      (envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3))
    (bb := BitVec.ofNat 128 (envU64 env 4))
    (resBase_eval env) (resCast_eval env 4)
    (ofNat128_lt_i128 _) (ofNat128_lt_i128 _)
  rw [hraw, ofNat128_toNat_of_lt (envBase_lt128 env),
    ofNat128_toNat_of_lt (envU64_lt_pow128 env 4)]

theorem resTotalGt_eval (env : SymEnv) :
    SymBool.eval env resTotalGt =
      decide (envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 + envU64 env 5 >
        envU64 env 4) := by
  dsimp only [resTotalGt]
  have hraw := symCmpGtU128_eval env resTotal (resCast 4)
    (ba := BitVec.ofNat 128
      (envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 + envU64 env 5))
    (bb := BitVec.ofNat 128 (envU64 env 4))
    (resTotal_eval env) (resCast_eval env 4)
    (ofNat128_lt_i128 _) (ofNat128_lt_i128 _)
  rw [hraw, ofNat128_toNat_of_lt (envTotal_lt128 env),
    ofNat128_toNat_of_lt (envU64_lt_pow128 env 4)]

theorem resEnd0Ge_eval (env : SymEnv) :
    SymBool.eval env resEnd0Ge =
      decide (envU64 env 2 + envU64 env 5 ≥ 18446744073709551615) := by
  dsimp only [resEnd0Ge]
  have hlit := symLitU128_eval env 18446744073709551615
  have hsum := sum2_lt128 (envU64 env 2) (envU64 env 5)
    (envU64_num_lt env 2) (envU64_num_lt env 5)
  have hR : 18446744073709551615 < Nat.pow 2 128 :=
    lt_pow128_of_u64 _ (by rw [pow64]; decide)
  have hraw := symCmpGeU128_eval env resEnd0 resLitReject
    (ba := BitVec.ofNat 128 (envU64 env 2 + envU64 env 5))
    (bb := BitVec.ofNat 128 18446744073709551615)
    (resEnd0_eval env) hlit (ofNat128_lt_i128 _) (ofNat128_lt_i128 _)
  rw [hraw, ofNat128_toNat_of_lt hsum, ofNat128_toNat_of_lt hR]

theorem resEnd1Ge_eval (env : SymEnv) :
    SymBool.eval env resEnd1Ge =
      decide (envU64 env 3 + envU64 env 5 ≥ 18446744073709551615) := by
  dsimp only [resEnd1Ge]
  have hlit := symLitU128_eval env 18446744073709551615
  have hsum := sum2_lt128 (envU64 env 3) (envU64 env 5)
    (envU64_num_lt env 3) (envU64_num_lt env 5)
  have hR : 18446744073709551615 < Nat.pow 2 128 :=
    lt_pow128_of_u64 _ (by rw [pow64]; decide)
  have hraw := symCmpGeU128_eval env resEnd1 resLitReject
    (ba := BitVec.ofNat 128 (envU64 env 3 + envU64 env 5))
    (bb := BitVec.ofNat 128 18446744073709551615)
    (resEnd1_eval env) hlit (ofNat128_lt_i128 _) (ofNat128_lt_i128 _)
  rw [hraw, ofNat128_toNat_of_lt hsum, ofNat128_toNat_of_lt hR]

theorem symCastU128U64_of_lt (env : SymEnv) (src : SymScalar) {n : Nat}
    (hs : SymScalar.eval env src = ⟨.i128, false, BitVec.ofNat 128 n⟩)
    (hn : n < Nat.pow 2 64) :
    SymScalar.eval env (.cast .i64 false src) =
      ⟨.i64, false, BitVec.ofNat 128 n⟩ := by
  rw [symCast_unsigned_eval env .i64 false .i128 src hs]
  have hn128 : n < Nat.pow 2 128 := by
    have h128 : Nat.pow 2 128 = 2^128 := rfl
    rw [h128]
    have h0 : n < 18446744073709551616 := by
      have := hn; rwa [pow64] at this
    omega
  have h1 : Nat.mod ((BitVec.ofNat 128 n).toNat) (intWidthModulus .i128) = n := by
    rw [ofNat128_toNat_of_lt hn128, intWidthModulus_i128]
    exact Nat.mod_eq_of_lt hn128
  have h2 : Nat.mod n (intWidthModulus .i64) = n := by
    rw [intWidthModulus_i64]
    exact Nat.mod_eq_of_lt hn
  rw [h1, h2]

theorem resNext0_eval (env : SymEnv)
    (hlt : envU64 env 2 + envU64 env 5 < Nat.pow 2 64) :
    SymScalar.eval env resNext0Scalar =
      ⟨.i64, false, BitVec.ofNat 128 (envU64 env 2 + envU64 env 5)⟩ := by
  dsimp only [resNext0Scalar]
  exact symCastU128U64_of_lt env resEnd0 (resEnd0_eval env) hlt

theorem resNext1_eval (env : SymEnv)
    (hlt : envU64 env 3 + envU64 env 5 < Nat.pow 2 64) :
    SymScalar.eval env resNext1Scalar =
      ⟨.i64, false, BitVec.ofNat 128 (envU64 env 3 + envU64 env 5)⟩ := by
  dsimp only [resNext1Scalar]
  exact symCastU128U64_of_lt env resEnd1 (resEnd1_eval env) hlt

theorem resNext0_out (env : SymEnv)
    (hlt : envU64 env 2 + envU64 env 5 < Nat.pow 2 64) :
    Spec.outU64 ⟨resNext0Out.eval env, ⟨[]⟩⟩ = some (envU64 env 2 + envU64 env 5) := by
  have heval := resNext0_eval env hlt
  have hbits : (BitVec.ofNat 128 (envU64 env 2 + envU64 env 5)).toNat <
      intWidthModulus .i64 := by
    rw [ofNat128_toNat_of_lt (lt_pow128_of_u64 _ (by rwa [pow64] at hlt)),
      intWidthModulus_i64]
    exact hlt
  have hout := outU64_of_eval env resNext0Scalar heval hbits
  dsimp only [resNext0Out, SymVal.eval] at hout ⊢
  rw [hout, ofNat128_toNat_of_lt (lt_pow128_of_u64 _ (by rwa [pow64] at hlt))]

theorem resNext1_out (env : SymEnv)
    (hlt : envU64 env 3 + envU64 env 5 < Nat.pow 2 64) :
    Spec.outU64 ⟨resNext1Out.eval env, ⟨[]⟩⟩ = some (envU64 env 3 + envU64 env 5) := by
  have heval := resNext1_eval env hlt
  have hbits : (BitVec.ofNat 128 (envU64 env 3 + envU64 env 5)).toNat <
      intWidthModulus .i64 := by
    rw [ofNat128_toNat_of_lt (lt_pow128_of_u64 _ (by rwa [pow64] at hlt)),
      intWidthModulus_i64]
    exact hlt
  have hout := outU64_of_eval env resNext1Scalar heval hbits
  dsimp only [resNext1Out, SymVal.eval] at hout ⊢
  rw [hout, ofNat128_toNat_of_lt (lt_pow128_of_u64 _ (by rwa [pow64] at hlt))]

theorem resReject_out (env : SymEnv) :
    Spec.outU64 ⟨resRejectOut.eval env, ⟨[]⟩⟩ = some 18446744073709551615 := by
  dsimp only [resRejectOut, SymVal.eval]
  exact outU64_conc_of_lt (n := 18446744073709551615) (by rw [pow64]; decide)


theorem res_accept_kv_post (env : SymEnv)
    (_hp_le : envU32 env 6 ≤ 1) (hd_pos : 0 < envU64 env 5)
    (hbase_le : envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 ≤ envU64 env 4)
    (htotal_le : envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 + envU64 env 5 ≤
      envU64 env 4)
    (hp0 : envU32 env 6 = 0)
    (hend_lt : envU64 env 2 + envU64 env 5 < 18446744073709551615) :
    Spec.budgetTryReservePost
      { args := (symTemplateFrom 0 tys7).map (SymVal.eval env) }
      ⟨resNext0Out.eval env, ⟨[]⟩⟩ := by
  have hR : 18446744073709551615 < Nat.pow 2 64 := by rw [pow64]; decide
  have hlt64 : envU64 env 2 + envU64 env 5 < Nat.pow 2 64 := by omega
  have hout := resNext0_out env hlt64
  dsimp only [Spec.budgetTryReservePost, Spec.outU64]
  rw [res_args env]; dsimp only
  rw [valU64_symVar env 0, valU64_symVar env 1, valU64_symVar env 2,
      valU64_symVar env 3, valU64_symVar env 4, valU64_symVar env 5,
      valU32_symVar env 6]
  unfold Spec.outU64 at hout
  rw [hout]
  dsimp only
  rw [hp0]
  have hused : (if (0:Nat) = 0 then envU64 env 2 else envU64 env 3) = envU64 env 2 :=
    ite_eq_left rfl
  rw [hused]
  have hend_lt' : envU64 env 2 + envU64 env 5 < Spec.REJECT_U64 := by
    rw [reject64_eq]; exact hend_lt
  have hok : 0 ≤ 1 ∧ envU64 env 5 > 0 ∧
      envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 ≤ envU64 env 4 ∧
      envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 + envU64 env 5 ≤
        envU64 env 4 ∧
      envU64 env 2 + envU64 env 5 < Spec.REJECT_U64 :=
    ⟨by decide, hd_pos, hbase_le, htotal_le, hend_lt'⟩
  constructor
  · intro _
    constructor
    · rfl
    · intro h
      rw [reject64_eq] at h
      omega
  · constructor
    · intro hnot
      exact absurd hok hnot
    · constructor
      · intro h
        have : envU64 env 0 + envU64 env 1 + (envU64 env 2 + envU64 env 5) + envU64 env 3 =
            envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 + envU64 env 5 := by omega
        omega
      · intro h
        cases h.2

theorem res_accept_en_post (env : SymEnv)
    (hp_le : envU32 env 6 ≤ 1) (hd_pos : 0 < envU64 env 5)
    (hbase_le : envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 ≤ envU64 env 4)
    (htotal_le : envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 + envU64 env 5 ≤
      envU64 env 4)
    (hpnot0 : envU32 env 6 ≠ 0)
    (hend_lt : envU64 env 3 + envU64 env 5 < 18446744073709551615) :
    Spec.budgetTryReservePost
      { args := (symTemplateFrom 0 tys7).map (SymVal.eval env) }
      ⟨resNext1Out.eval env, ⟨[]⟩⟩ := by
  have hp_eq : envU32 env 6 = 1 := by omega
  have hR : 18446744073709551615 < Nat.pow 2 64 := by rw [pow64]; decide
  have hlt64 : envU64 env 3 + envU64 env 5 < Nat.pow 2 64 := by omega
  have hout := resNext1_out env hlt64
  dsimp only [Spec.budgetTryReservePost, Spec.outU64]
  rw [res_args env]; dsimp only
  rw [valU64_symVar env 0, valU64_symVar env 1, valU64_symVar env 2,
      valU64_symVar env 3, valU64_symVar env 4, valU64_symVar env 5,
      valU32_symVar env 6]
  unfold Spec.outU64 at hout
  rw [hout]
  dsimp only
  rw [hp_eq]
  have hused : (if (1:Nat) = 0 then envU64 env 2 else envU64 env 3) = envU64 env 3 :=
    ite_eq_right (by decide : ¬ ((1:Nat) = 0))
  rw [hused]
  have hend_lt' : envU64 env 3 + envU64 env 5 < Spec.REJECT_U64 := by
    rw [reject64_eq]; exact hend_lt
  have hok : 1 ≤ 1 ∧ envU64 env 5 > 0 ∧
      envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 ≤ envU64 env 4 ∧
      envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 + envU64 env 5 ≤
        envU64 env 4 ∧
      envU64 env 3 + envU64 env 5 < Spec.REJECT_U64 :=
    ⟨by decide, hd_pos, hbase_le, htotal_le, hend_lt'⟩
  constructor
  · intro _
    constructor
    · rfl
    · intro h
      rw [reject64_eq] at h
      omega
  · constructor
    · intro hnot
      exact absurd hok hnot
    · constructor
      · intro h
        cases h.2
      · intro h
        omega

theorem res_reject_post (env : SymEnv)
    (hnotok : ¬ (envU32 env 6 ≤ 1 ∧ envU64 env 5 > 0 ∧
      envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 ≤ envU64 env 4 ∧
      envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 + envU64 env 5 ≤
        envU64 env 4 ∧
      (if envU32 env 6 = 0 then envU64 env 2 else envU64 env 3) + envU64 env 5 <
        Spec.REJECT_U64)) :
    Spec.budgetTryReservePost
      { args := (symTemplateFrom 0 tys7).map (SymVal.eval env) }
      ⟨resRejectOut.eval env, ⟨[]⟩⟩ := by
  have hout := resReject_out env
  dsimp only [Spec.budgetTryReservePost, Spec.outU64]
  rw [res_args env]; dsimp only
  rw [valU64_symVar env 0, valU64_symVar env 1, valU64_symVar env 2,
      valU64_symVar env 3, valU64_symVar env 4, valU64_symVar env 5,
      valU32_symVar env 6]
  unfold Spec.outU64 at hout
  rw [hout]
  dsimp only
  rw [reject64_eq]
  constructor
  · intro hok
    exact absurd hok hnotok
  · constructor
    · intro _; rfl
    · constructor
      · intro h; exact absurd h.1 hnotok
      · intro h; exact absurd h.1 hnotok

theorem body7_posts :
    ∀ res, res ∈ [(resPath1, resNext0Out), (resPath2, resNext1Out),
            (resPath3, resRejectOut), (resPath4, resRejectOut),
            (resPath5, resRejectOut), (resPath6, resRejectOut),
            (resInvalid, resRejectOut)] →
      ∀ env : SymEnv, res.1.eval env = true →
        Spec.budgetTryReserveContract.postReturn
          { args := (symTemplateFrom 0 tys7).map (SymVal.eval env) }
          ⟨res.2.eval env, ⟨[]⟩⟩ := by
  intro res hMem env hCond
  cases hMem with
  | head _ =>
    have h := hCond
    dsimp only [resPath1] at h
    simp only [symBool_bitAnd_eval, symBool_not_eval, resInvalid_eval,
      resBaseGt_eval, resTotalGt_eval, resPool0_eval, resEnd0Ge_eval,
      Bool.and_eq_true, Bool.not_eq_true', and_assoc] at h
    have h1 := h.1
    rw [bool_or_false_iff] at h1
    have hp_le : envU32 env 6 ≤ 1 := by
      have := of_decide_eq_false h1.1; omega
    have hd_pos : 0 < envU64 env 5 := by
      have := of_decide_eq_false h1.2; omega
    have hbase_le : envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 ≤
        envU64 env 4 := by
      have := of_decide_eq_false h.2.1; omega
    have htotal_le : envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 +
        envU64 env 5 ≤ envU64 env 4 := by
      have := of_decide_eq_false h.2.2.1; omega
    have hp0 : envU32 env 6 = 0 := of_decide_eq_true h.2.2.2.1
    have hend_lt : envU64 env 2 + envU64 env 5 < 18446744073709551615 := by
      have := of_decide_eq_false h.2.2.2.2; omega
    exact res_accept_kv_post env hp_le hd_pos hbase_le htotal_le hp0 hend_lt
  | tail _ hTail =>
    cases hTail with
    | head _ =>
      have h := hCond
      dsimp only [resPath2] at h
      simp only [symBool_bitAnd_eval, symBool_not_eval, resInvalid_eval,
        resBaseGt_eval, resTotalGt_eval, resPool0_eval, resEnd1Ge_eval,
        Bool.and_eq_true, Bool.not_eq_true', and_assoc] at h
      have h1 := h.1
      rw [bool_or_false_iff] at h1
      have hp_le : envU32 env 6 ≤ 1 := by
        have := of_decide_eq_false h1.1; omega
      have hd_pos : 0 < envU64 env 5 := by
        have := of_decide_eq_false h1.2; omega
      have hbase_le : envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 ≤
          envU64 env 4 := by
        have := of_decide_eq_false h.2.1; omega
      have htotal_le : envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 +
          envU64 env 5 ≤ envU64 env 4 := by
        have := of_decide_eq_false h.2.2.1; omega
      have hpnot0 : envU32 env 6 ≠ 0 := by
        have := of_decide_eq_false h.2.2.2.1; omega
      have hend_lt : envU64 env 3 + envU64 env 5 < 18446744073709551615 := by
        have := of_decide_eq_false h.2.2.2.2; omega
      exact res_accept_en_post env hp_le hd_pos hbase_le htotal_le hpnot0 hend_lt
    | tail _ hTail2 =>
      cases hTail2 with
      | head _ =>
        have h := hCond
        dsimp only [resPath3] at h
        simp only [symBool_bitAnd_eval, symBool_not_eval, resInvalid_eval,
          resBaseGt_eval, resTotalGt_eval, resPool0_eval, resEnd0Ge_eval,
          Bool.and_eq_true, Bool.not_eq_true', and_assoc] at h
        have hp0 : envU32 env 6 = 0 := of_decide_eq_true h.2.2.2.1
        have hend_ge : envU64 env 2 + envU64 env 5 ≥ 18446744073709551615 :=
          of_decide_eq_true h.2.2.2.2
        apply res_reject_post env
        intro hok
        rw [hp0] at hok
        have hused : (if (0:Nat) = 0 then envU64 env 2 else envU64 env 3) = envU64 env 2 :=
          ite_eq_left rfl
        rw [hused] at hok
        have hnxt : envU64 env 2 + envU64 env 5 < Spec.REJECT_U64 := hok.2.2.2.2
        have hge' : envU64 env 2 + envU64 env 5 ≥ Spec.REJECT_U64 := by
          rw [reject64_eq]; exact hend_ge
        omega
      | tail _ hTail3 =>
        cases hTail3 with
        | head _ =>
          have h := hCond
          dsimp only [resPath4] at h
          simp only [symBool_bitAnd_eval, symBool_not_eval, resInvalid_eval,
            resBaseGt_eval, resTotalGt_eval, resPool0_eval, resEnd1Ge_eval,
            Bool.and_eq_true, Bool.not_eq_true', and_assoc] at h
          have h1 := h.1
          rw [bool_or_false_iff] at h1
          have hp_le : envU32 env 6 ≤ 1 := by
            have := of_decide_eq_false h1.1; omega
          have hpnot0 : envU32 env 6 ≠ 0 := by
            have := of_decide_eq_false h.2.2.2.1; omega
          have hp1 : envU32 env 6 = 1 := by omega
          have hend_ge : envU64 env 3 + envU64 env 5 ≥ 18446744073709551615 :=
            of_decide_eq_true h.2.2.2.2
          apply res_reject_post env
          intro hok
          rw [hp1] at hok
          have hused : (if (1:Nat) = 0 then envU64 env 2 else envU64 env 3) = envU64 env 3 :=
            ite_eq_right (by decide : ¬ ((1:Nat) = 0))
          rw [hused] at hok
          have hnxt : envU64 env 3 + envU64 env 5 < Spec.REJECT_U64 := hok.2.2.2.2
          have hge' : envU64 env 3 + envU64 env 5 ≥ Spec.REJECT_U64 := by
            rw [reject64_eq]; exact hend_ge
          omega
        | tail _ hTail4 =>
          cases hTail4 with
          | head _ =>
            have h := hCond
            dsimp only [resPath5] at h
            simp only [symBool_bitAnd_eval, symBool_not_eval, resInvalid_eval,
              resBaseGt_eval, resTotalGt_eval, Bool.and_eq_true,
              Bool.not_eq_true', and_assoc] at h
            have htot_gt : envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 +
                envU64 env 5 > envU64 env 4 := of_decide_eq_true h.2.2
            apply res_reject_post env
            intro hok
            have htot_le : envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 +
                envU64 env 5 ≤ envU64 env 4 := hok.2.2.2.1
            omega
          | tail _ hTail5 =>
            cases hTail5 with
            | head _ =>
              have h := hCond
              dsimp only [resPath6] at h
              simp only [symBool_bitAnd_eval, symBool_not_eval, resInvalid_eval,
                resBaseGt_eval, Bool.and_eq_true, Bool.not_eq_true'] at h
              have hbase_gt : envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 >
                  envU64 env 4 := of_decide_eq_true h.2
              apply res_reject_post env
              intro hok
              have hbase_le : envU64 env 0 + envU64 env 1 + envU64 env 2 + envU64 env 3 ≤
                  envU64 env 4 := hok.2.2.1
              omega
            | tail _ hTail6 =>
              cases hTail6 with
              | head _ =>
                have h := hCond
                rw [resInvalid_eval] at h
                rw [bool_or_true_iff] at h
                have hdisj : envU32 env 6 > 1 ∨ envU64 env 5 = 0 := by
                  cases h with
                  | inl h => exact Or.inl (of_decide_eq_true h)
                  | inr h => exact Or.inr (of_decide_eq_true h)
                apply res_reject_post env
                intro hok
                cases hdisj with
                | inl hpgt => omega
                | inr heq => omega
              | tail _ hNil => cases hNil


/-! ## Shared finite-width helpers for new guards -/

theorem symCmpLtU32_eval (env : SymEnv) (a b : SymScalar) {ba bb : BitVec 128}
    (ha : SymScalar.eval env a = ⟨.i32, false, ba⟩)
    (hb : SymScalar.eval env b = ⟨.i32, false, bb⟩)
    (h1 : ba.toNat < intWidthModulus .i32) (h2 : bb.toNat < intWidthModulus .i32) :
    SymBool.eval env (.cmp .lt a b) = decide (ba.toNat < bb.toNat) := by
  exact symBool_cmp_unsigned_eval env .lt .i32 a b ha hb h1 h2
    (Or.inr (Or.inr (Or.inl rfl)))

theorem symCmpLeU64_eval (env : SymEnv) (a b : SymScalar) {ba bb : BitVec 128}
    (ha : SymScalar.eval env a = ⟨.i64, false, ba⟩)
    (hb : SymScalar.eval env b = ⟨.i64, false, bb⟩)
    (h1 : ba.toNat < intWidthModulus .i64) (h2 : bb.toNat < intWidthModulus .i64) :
    SymBool.eval env (.cmp .le a b) = decide (ba.toNat ≤ bb.toNat) := by
  exact symBool_cmp_unsigned_eval env .le .i64 a b ha hb h1 h2
    (Or.inr (Or.inr (Or.inr (Or.inl rfl))))

theorem symCmpLtU64_eval (env : SymEnv) (a b : SymScalar) {ba bb : BitVec 128}
    (ha : SymScalar.eval env a = ⟨.i64, false, ba⟩)
    (hb : SymScalar.eval env b = ⟨.i64, false, bb⟩)
    (h1 : ba.toNat < intWidthModulus .i64) (h2 : bb.toNat < intWidthModulus .i64) :
    SymBool.eval env (.cmp .lt a b) = decide (ba.toNat < bb.toNat) := by
  exact symBool_cmp_unsigned_eval env .lt .i64 a b ha hb h1 h2
    (Or.inr (Or.inr (Or.inl rfl)))

theorem symCmpNeU64_eval (env : SymEnv) (a b : SymScalar) {ba bb : BitVec 128}
    (ha : SymScalar.eval env a = ⟨.i64, false, ba⟩)
    (hb : SymScalar.eval env b = ⟨.i64, false, bb⟩)
    (h1 : ba.toNat < intWidthModulus .i64) (h2 : bb.toNat < intWidthModulus .i64) :
    SymBool.eval env (.cmp .ne a b) = !decide (ba.toNat = bb.toNat) := by
  exact symBool_cmp_unsigned_eval env .ne .i64 a b ha hb h1 h2
    (Or.inr (Or.inl rfl))

theorem symCmpLeU128_eval (env : SymEnv) (a b : SymScalar) {ba bb : BitVec 128}
    (ha : SymScalar.eval env a = ⟨.i128, false, ba⟩)
    (hb : SymScalar.eval env b = ⟨.i128, false, bb⟩)
    (h1 : ba.toNat < intWidthModulus .i128) (h2 : bb.toNat < intWidthModulus .i128) :
    SymBool.eval env (.cmp .le a b) = decide (ba.toNat ≤ bb.toNat) := by
  exact symBool_cmp_unsigned_eval env .le .i128 a b ha hb h1 h2
    (Or.inr (Or.inr (Or.inr (Or.inl rfl))))

noncomputable def symLitI32U8 : SymScalar :=
  .lit ⟨.i32, false, BitVec.ofNat 128 8⟩

theorem symLitI32U8_eval (env : SymEnv) :
    SymScalar.eval env symLitI32U8 = ⟨.i32, false, BitVec.ofNat 128 8⟩ := by
  dsimp only [symLitI32U8, SymScalar.eval]
  rw [truncateBitsComp_eq]
  apply congrArg (fun bv => ScalarVal.mk .i32 false bv)
  apply truncateBits_of_toNat_lt
  have hbt : (BitVec.ofNat 128 8).toNat = 8 := by
    apply ofNat128_toNat_of_lt
    have h : Nat.pow 2 128 = 2^128 := rfl
    rw [h]; decide
  rw [hbt, intWidthModulus_i32]
  decide

noncomputable def symLitU64One : SymScalar :=
  .lit ⟨.i64, false, BitVec.ofNat 128 1⟩

noncomputable def symLitU64Max : SymScalar :=
  .lit ⟨.i64, false, BitVec.ofNat 128 18446744073709551615⟩

noncomputable def symLitU64RejectMinus1 : SymScalar :=
  .lit ⟨.i64, false, BitVec.ofNat 128 18446744073709551614⟩

theorem symLitU64One_eval (env : SymEnv) :
    SymScalar.eval env symLitU64One = ⟨.i64, false, BitVec.ofNat 128 1⟩ :=
  symLitU64_eval env 1 (by rw [pow64]; decide)

theorem symLitU64Max_eval (env : SymEnv) :
    SymScalar.eval env symLitU64Max =
      ⟨.i64, false, BitVec.ofNat 128 18446744073709551615⟩ :=
  symLitU64_eval env 18446744073709551615 (by rw [pow64]; decide)

theorem symLitU64RejectMinus1_eval (env : SymEnv) :
    SymScalar.eval env symLitU64RejectMinus1 =
      ⟨.i64, false, BitVec.ofNat 128 18446744073709551614⟩ :=
  symLitU64_eval env 18446744073709551614 (by rw [pow64]; decide)

/-! ## Body 9: `kv_quota_admit` -/

def tys9q : List MirTy :=
  [Spec.tyU64, Spec.tyU64, Spec.tyU64, Spec.tyU64, Spec.tyU64]

theorem simpleTys9q : SimpleTys tys9q :=
  SimpleTys.int .i64 false _
    (SimpleTys.int .i64 false _
      (SimpleTys.int .i64 false _
        (SimpleTys.int .i64 false _
          (SimpleTys.int .i64 false [] SimpleTys.nil))))

theorem body9q_tys :
    (Captured.body_7.locals.drop 1).take Captured.body_7.argumentCount = tys9q := rfl

noncomputable def qCast (i : Nat) : SymScalar :=
  .cast .i128 false (.var i .i64 false)

noncomputable def qUserEnd : SymScalar :=
  .binOp .add (qCast 0) (qCast 4)

noncomputable def qGlobalEnd : SymScalar :=
  .binOp .add (qCast 2) (qCast 4)

noncomputable def body9Bool : SymBool :=
  .bin .bitAnd
    (.bin .bitAnd
      (.cmp .ne (.var 4 .i64 false) symLitI64U0)
      (.cmp .le qUserEnd (qCast 1)))
    (.cmp .le qGlobalEnd (qCast 3))

noncomputable def body9Out : SymVal := .bool body9Bool

theorem body9_runSteps :
    symRunSteps Captured.body_7 128 (symEntry Captured.body_7 (symTemplateFrom 0 tys9q)) =
      .ret body9Out := rfl

theorem body9_run :
    symRun Captured.body_7 128 (symEntry Captured.body_7 (symTemplateFrom 0 tys9q)) =
      .ret body9Out := symRunSteps_ret_symRun body9_runSteps

theorem qCast_eval (env : SymEnv) (i : Nat) :
    SymScalar.eval env (qCast i) = ⟨.i128, false, BitVec.ofNat 128 (envU64 env i)⟩ := by
  dsimp only [qCast]
  exact symCastU64U128_eval env i

theorem qUserEnd_eval (env : SymEnv) :
    SymScalar.eval env qUserEnd =
      ⟨.i128, false, BitVec.ofNat 128 (envU64 env 0 + envU64 env 4)⟩ := by
  dsimp only [qUserEnd]
  exact symAddU128_of_nat env (qCast 0) (qCast 4)
    (qCast_eval env 0) (qCast_eval env 4)
    (envU64_lt_pow128 env 0) (envU64_lt_pow128 env 4)
    (sum2_lt128 _ _ (envU64_num_lt env 0) (envU64_num_lt env 4))

theorem qGlobalEnd_eval (env : SymEnv) :
    SymScalar.eval env qGlobalEnd =
      ⟨.i128, false, BitVec.ofNat 128 (envU64 env 2 + envU64 env 4)⟩ := by
  dsimp only [qGlobalEnd]
  exact symAddU128_of_nat env (qCast 2) (qCast 4)
    (qCast_eval env 2) (qCast_eval env 4)
    (envU64_lt_pow128 env 2) (envU64_lt_pow128 env 4)
    (sum2_lt128 _ _ (envU64_num_lt env 2) (envU64_num_lt env 4))

theorem body9_bool_eval (env : SymEnv) :
    SymBool.eval env body9Bool =
      (!decide (envU64 env 4 = 0) &&
       decide (envU64 env 0 + envU64 env 4 ≤ envU64 env 1) &&
       decide (envU64 env 2 + envU64 env 4 ≤ envU64 env 3)) := by
  dsimp only [body9Bool]
  simp only [symBool_bitAnd_eval]
  have hne := symCmpNeU64_eval env (.var 4 .i64 false) symLitI64U0
    (symVarU64_eval env 4) (symLitI64U0_eval env)
    (symVarU64_bits_lt env 4) (ofNat64_lt64 0 (by decide))
  rw [hne, ofNat64_toNat 0 (by decide)]
  have hle1raw := symCmpLeU128_eval env qUserEnd (qCast 1)
    (ba := BitVec.ofNat 128 (envU64 env 0 + envU64 env 4))
    (bb := BitVec.ofNat 128 (envU64 env 1))
    (qUserEnd_eval env) (qCast_eval env 1)
    (ofNat128_lt_i128 _) (ofNat128_lt_i128 _)
  have hle1 : SymBool.eval env (.cmp .le qUserEnd (qCast 1)) =
      decide (envU64 env 0 + envU64 env 4 ≤ envU64 env 1) := by
    rw [hle1raw, ofNat128_toNat_of_lt
      (sum2_lt128 _ _ (envU64_num_lt env 0) (envU64_num_lt env 4)),
      ofNat128_toNat_of_lt (envU64_lt_pow128 env 1)]
  have hle2raw := symCmpLeU128_eval env qGlobalEnd (qCast 3)
    (ba := BitVec.ofNat 128 (envU64 env 2 + envU64 env 4))
    (bb := BitVec.ofNat 128 (envU64 env 3))
    (qGlobalEnd_eval env) (qCast_eval env 3)
    (ofNat128_lt_i128 _) (ofNat128_lt_i128 _)
  have hle2 : SymBool.eval env (.cmp .le qGlobalEnd (qCast 3)) =
      decide (envU64 env 2 + envU64 env 4 ≤ envU64 env 3) := by
    rw [hle2raw, ofNat128_toNat_of_lt
      (sum2_lt128 _ _ (envU64_num_lt env 2) (envU64_num_lt env 4)),
      ofNat128_toNat_of_lt (envU64_lt_pow128 env 3)]
  rw [hle1, hle2]
  dsimp only [envU64]
  rfl

theorem body9_post (env : SymEnv) :
    Spec.kvQuotaAdmitContract.postReturn
      { args := (symTemplateFrom 0 tys9q).map (SymVal.eval env) }
      ⟨body9Out.eval env, ⟨[]⟩⟩ := by
  have hargs : (symTemplateFrom 0 tys9q).map (SymVal.eval env) =
      [Val.scalar (SymScalar.eval env (.var 0 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 1 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 2 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 3 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 4 .i64 false))] := rfl
  dsimp only [Spec.kvQuotaAdmitContract, Spec.mkContract, Spec.kvQuotaAdmitPost,
    Spec.outBool, body9Out, SymVal.eval]
  rw [hargs]
  dsimp only
  rw [valU64_symVar env 0, valU64_symVar env 1, valU64_symVar env 2,
      valU64_symVar env 3, valU64_symVar env 4]
  have hout := outBool_of_eval env body9Bool
  unfold Spec.outBool at hout
  rw [hout]
  dsimp only
  rw [body9_bool_eval env]
  have heq : ((!decide (envU64 env 4 = 0) &&
      decide (envU64 env 0 + envU64 env 4 ≤ envU64 env 1) &&
      decide (envU64 env 2 + envU64 env 4 ≤ envU64 env 3)) = true) ↔
      (envU64 env 4 > 0 ∧ envU64 env 0 + envU64 env 4 ≤ envU64 env 1 ∧
        envU64 env 2 + envU64 env 4 ≤ envU64 env 3) := by
    constructor
    · intro h
      simp only [Bool.and_eq_true] at h
      have hne : envU64 env 4 ≠ 0 := by
        simpa [Bool.not_eq_true', decide_eq_false_iff_not] using h.1.1
      have hd : envU64 env 4 > 0 := Nat.pos_of_ne_zero hne
      exact ⟨hd, of_decide_eq_true h.1.2, of_decide_eq_true h.2⟩
    · intro h
      simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not]
      exact ⟨⟨Nat.ne_of_gt h.1, decide_eq_true h.2.1⟩, decide_eq_true h.2.2⟩
  exact ⟨heq, fun h => heq.mp h⟩

/-! ## Body 10: `kv_evict_allowed` -/

def tys10e : List MirTy := [Spec.tyBool, Spec.tyBool, Spec.tyBool]

theorem simpleTys10e : SimpleTys tys10e :=
  SimpleTys.bool _ (SimpleTys.bool _ (SimpleTys.bool [] SimpleTys.nil))

theorem body10e_tys :
    (Captured.body_6.locals.drop 1).take Captured.body_6.argumentCount = tys10e := rfl

noncomputable def body10eBool : SymBool :=
  .bin .bitAnd (.not (.var 2)) (.bin .bitOr (.var 0) (.var 1))

noncomputable def body10eOut : SymVal := .bool body10eBool

theorem body10e_runSteps :
    symRunSteps Captured.body_6 32 (symEntry Captured.body_6 (symTemplateFrom 0 tys10e)) =
      .ret body10eOut := rfl

theorem body10e_run :
    symRun Captured.body_6 32 (symEntry Captured.body_6 (symTemplateFrom 0 tys10e)) =
      .ret body10eOut := symRunSteps_ret_symRun body10e_runSteps

theorem body10e_bool_eval (env : SymEnv) :
    SymBool.eval env body10eBool =
      (!(envBool env 2) && (envBool env 0 || envBool env 1)) := by
  dsimp only [body10eBool]
  rw [symBool_bitAnd_eval, symBool_not_eval, symBool_bitOr_eval]
  simp only [symVarBool_eval]

theorem body10e_post (env : SymEnv) :
    Spec.kvEvictAllowedContract.postReturn
      { args := (symTemplateFrom 0 tys10e).map (SymVal.eval env) }
      ⟨body10eOut.eval env, ⟨[]⟩⟩ := by
  have hargs : (symTemplateFrom 0 tys10e).map (SymVal.eval env) =
      [Val.bool (SymBool.eval env (.var 0)),
       Val.bool (SymBool.eval env (.var 1)),
       Val.bool (SymBool.eval env (.var 2))] := rfl
  dsimp only [Spec.kvEvictAllowedContract, Spec.mkContract, Spec.kvEvictAllowedPost,
    Spec.outBool, body10eOut, SymVal.eval]
  rw [hargs]
  dsimp only
  rw [valBool_symVar env 0, valBool_symVar env 1, valBool_symVar env 2]
  have hout := outBool_of_eval env body10eBool
  unfold Spec.outBool at hout
  rw [hout]
  dsimp only
  rw [body10e_bool_eval env]
  have hiff : ((!(envBool env 2) && (envBool env 0 || envBool env 1)) = true) ↔
      (envBool env 2 = false ∧ (envBool env 0 = true ∨ envBool env 1 = true)) := by
    simp only [Bool.and_eq_true, Bool.not_eq_true', Bool.or_eq_true]
  exact ⟨hiff, fun h => (hiff.mp h).1⟩

/-! ## Body 13: `rdma_slot_allowed` -/

def tys13 : List MirTy := [Spec.tyU32, Spec.tyU32]

theorem simpleTys13 : SimpleTys tys13 :=
  SimpleTys.int .i32 false _ (SimpleTys.int .i32 false [] SimpleTys.nil)

theorem body13_tys :
    (Captured.body_14.locals.drop 1).take Captured.body_14.argumentCount = tys13 := rfl

noncomputable def body13Bool : SymBool :=
  .bin .bitAnd
    (.cmp .ne (.var 1 .i32 false) symLitI32U0)
    (.cmp .lt (.var 0 .i32 false) (.var 1 .i32 false))

noncomputable def body13Out : SymVal := .bool body13Bool

theorem body13_runSteps :
    symRunSteps Captured.body_14 32 (symEntry Captured.body_14 (symTemplateFrom 0 tys13)) =
      .ret body13Out := rfl

theorem body13_run :
    symRun Captured.body_14 32 (symEntry Captured.body_14 (symTemplateFrom 0 tys13)) =
      .ret body13Out := symRunSteps_ret_symRun body13_runSteps

theorem body13_bool_eval (env : SymEnv) :
    SymBool.eval env body13Bool =
      (!decide (envU32 env 1 = 0) && decide (envU32 env 0 < envU32 env 1)) := by
  dsimp only [body13Bool]
  rw [symBool_bitAnd_eval]
  have hne := symBool_cmp_unsigned_eval env .ne .i32 (.var 1 .i32 false) symLitI32U0
    (symVarU32_eval env 1) (symLitI32U0_eval env)
    (symVarU32_bits_lt env 1) (ofNat32_lt32 0 (by decide))
    (Or.inr (Or.inl rfl))
  rw [hne, ofNat64_toNat 0 (by decide)]
  have hlt := symCmpLtU32_eval env (.var 0 .i32 false) (.var 1 .i32 false)
    (symVarU32_eval env 0) (symVarU32_eval env 1)
    (symVarU32_bits_lt env 0) (symVarU32_bits_lt env 1)
  rw [hlt]
  dsimp only [envU32]
  rfl

theorem body13_post (env : SymEnv) :
    Spec.rdmaSlotContract.postReturn
      { args := (symTemplateFrom 0 tys13).map (SymVal.eval env) }
      ⟨body13Out.eval env, ⟨[]⟩⟩ := by
  have hargs : (symTemplateFrom 0 tys13).map (SymVal.eval env) =
      [Val.scalar (SymScalar.eval env (.var 0 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 1 .i32 false))] := rfl
  dsimp only [Spec.rdmaSlotContract, Spec.mkContract, Spec.rdmaSlotPost,
    Spec.outBool, body13Out, SymVal.eval]
  rw [hargs]
  dsimp only
  rw [valU32_symVar env 0, valU32_symVar env 1]
  have hout := outBool_of_eval env body13Bool
  unfold Spec.outBool at hout
  rw [hout]
  dsimp only
  rw [body13_bool_eval env]
  have heq : ((!decide (envU32 env 1 = 0) && decide (envU32 env 0 < envU32 env 1)) = true) ↔
      (envU32 env 1 ≠ 0 ∧ envU32 env 0 < envU32 env 1) := by
    constructor
    · intro h
      simp only [Bool.and_eq_true] at h
      have h1 : envU32 env 1 ≠ 0 := by
        simpa [Bool.not_eq_true', decide_eq_false_iff_not] using h.1
      exact ⟨h1, of_decide_eq_true h.2⟩
    · intro h
      simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not,
        decide_eq_true_eq]
      exact h
  exact ⟨heq, fun h => (heq.mp h).2⟩

/-! ## Body 14: `rdma_seq_advance` -/

def tys14 : List MirTy := [Spec.tyU64, Spec.tyU64, Spec.tyBool]

theorem simpleTys14 : SimpleTys tys14 :=
  SimpleTys.int .i64 false _
    (SimpleTys.int .i64 false _
      (SimpleTys.bool [] SimpleTys.nil))

theorem body14_tys :
    (Captured.body_13.locals.drop 1).take Captured.body_13.argumentCount = tys14 := rfl

noncomputable def seqAdvEq : SymBool :=
  .cmp .eq (.var 1 .i64 false) (.var 0 .i64 false)

noncomputable def seqAdvLt : SymBool :=
  .cmp .lt (.var 0 .i64 false) symLitU64RejectMinus1

noncomputable def seqAdvCond : SymBool :=
  .bin .bitAnd (.bin .bitAnd (.var 2) seqAdvEq) seqAdvLt

noncomputable def seqAdvNextScalar : SymScalar :=
  .binOp .add (.var 0 .i64 false) symLitU64One

noncomputable def seqAdvNextOut : SymVal := .scalar seqAdvNextScalar

noncomputable def seqAdvRejectOut : SymVal :=
  .conc (.scalar ⟨.i64, false, BitVec.ofNat 128 18446744073709551615⟩)

set_option maxRecDepth 20000 in
theorem body14_paths :
    symRunPathsF Captured.body_13 256 (.lit true)
      (symEntry Captured.body_13 (symTemplateFrom 0 tys14)) =
      some [(SymBool.simplify seqAdvCond, seqAdvNextOut),
            (.not (SymBool.simplify seqAdvCond), seqAdvRejectOut)] := rfl

theorem seqAdvCond_eval (env : SymEnv) :
    SymBool.eval env seqAdvCond =
      (envBool env 2 &&
       decide (envU64 env 1 = envU64 env 0) &&
       decide (envU64 env 0 < 18446744073709551614)) := by
  dsimp only [seqAdvCond, seqAdvEq, seqAdvLt]
  rw [symBool_bitAnd_eval, symBool_bitAnd_eval]
  have heq := symCmpEq_u64_eval env (.var 1 .i64 false) (.var 0 .i64 false)
    (symVarU64_eval env 1) (symVarU64_eval env 0)
    (symVarU64_bits_lt env 1) (symVarU64_bits_lt env 0)
  have hlt := symCmpLtU64_eval env (.var 0 .i64 false) symLitU64RejectMinus1
    (ba := truncateBits .i64 (envBits env 0))
    (bb := BitVec.ofNat 128 18446744073709551614)
    (symVarU64_eval env 0) (symLitU64RejectMinus1_eval env)
    (symVarU64_bits_lt env 0)
    (ofNat64_lt64 18446744073709551614 (by rw [pow64]; decide))
  rw [heq, hlt, symVarBool_eval env 2,
    ofNat64_toNat 18446744073709551614 (by rw [pow64]; decide)]
  dsimp only [envU64]
  rfl

theorem seqAdvNext_eval (env : SymEnv)
    (hlt : envU64 env 0 < 18446744073709551614) :
    SymScalar.eval env seqAdvNextScalar =
      ⟨.i64, false, BitVec.ofNat 128 (envU64 env 0 + 1)⟩ := by
  dsimp only [seqAdvNextScalar]
  have hadd := symAdd_unsigned_eval (env := env) (w := .i64)
    (lhs := .var 0 .i64 false) (rhs := symLitU64One)
    (b1 := truncateBits .i64 (envBits env 0))
    (b2 := BitVec.ofNat 128 1)
    (symVarU64_eval env 0) (symLitU64One_eval env)
    (symVarU64_bits_lt env 0) (ofNat64_lt64 1 (by rw [pow64]; decide))
  rw [hadd, ofNat64_toNat 1 (by rw [pow64]; decide)]
  have hmod : Nat.mod ((truncateBits .i64 (envBits env 0)).toNat + 1)
      (intWidthModulus .i64) = envU64 env 0 + 1 := by
    rw [intWidthModulus_i64, pow64]
    have h := envU64_lt env 0
    rw [pow64] at h
    have hlt64 : envU64 env 0 + 1 < Nat.pow 2 64 := by rw [pow64]; omega
    exact Nat.mod_eq_of_lt hlt64
  rw [hmod]

theorem seqAdv_accept_post (env : SymEnv)
    (hfl : envBool env 2 = true)
    (heq : envU64 env 1 = envU64 env 0)
    (hlt : envU64 env 0 < 18446744073709551614) :
    Spec.rdmaSeqAdvancePost
      { args := (symTemplateFrom 0 tys14).map (SymVal.eval env) }
      ⟨seqAdvNextOut.eval env, ⟨[]⟩⟩ := by
  have hargs : (symTemplateFrom 0 tys14).map (SymVal.eval env) =
      [Val.scalar (SymScalar.eval env (.var 0 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 1 .i64 false)),
       Val.bool (SymBool.eval env (.var 2))] := rfl
  have heval := seqAdvNext_eval env hlt
  dsimp only [Spec.rdmaSeqAdvancePost, Spec.outU64, seqAdvNextOut, SymVal.eval]
  rw [hargs]
  dsimp only
  rw [valU64_symVar env 0, valU64_symVar env 1, valBool_symVar env 2]
  have hout := outU64_of_eval env seqAdvNextScalar heval
    (ofNat64_lt64 (envU64 env 0 + 1) (by rw [pow64]; have := envU64_num_lt env 0; omega))
  unfold Spec.outU64 at hout
  rw [hout]
  dsimp only
  have hok : envBool env 2 = true ∧ envU64 env 1 = envU64 env 0 ∧
      envU64 env 0 < Spec.REJECT_U64 - 1 := by
    rw [reject64_eq]
    exact ⟨hfl, heq, hlt⟩
  have hto : (BitVec.ofNat 128 (envU64 env 0 + 1)).toNat = envU64 env 0 + 1 := by
    apply ofNat128_toNat_of_lt
    exact lt_pow128_of_u64 _ (by rw [pow64]; have := envU64_num_lt env 0; omega)
  rw [hto]
  constructor
  · intro _
    have hne : envU64 env 0 + 1 ≠ Spec.REJECT_U64 := by
      rw [reject64_eq]; omega
    exact ⟨rfl, hne, by omega⟩
  constructor
  · intro hnot
    exact absurd hok hnot
  · intro hfalse
    rw [hfalse] at hok
    cases hok.1

theorem seqAdv_reject_post (env : SymEnv)
    (hnotok : ¬ (envBool env 2 = true ∧ envU64 env 1 = envU64 env 0 ∧
      envU64 env 0 < Spec.REJECT_U64 - 1)) :
    Spec.rdmaSeqAdvancePost
      { args := (symTemplateFrom 0 tys14).map (SymVal.eval env) }
      ⟨seqAdvRejectOut.eval env, ⟨[]⟩⟩ := by
  have hargs : (symTemplateFrom 0 tys14).map (SymVal.eval env) =
      [Val.scalar (SymScalar.eval env (.var 0 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 1 .i64 false)),
       Val.bool (SymBool.eval env (.var 2))] := rfl
  dsimp only [Spec.rdmaSeqAdvancePost, Spec.outU64, seqAdvRejectOut, SymVal.eval]
  rw [hargs]
  dsimp only
  rw [valU64_symVar env 0, valU64_symVar env 1, valBool_symVar env 2]
  have hout := outU64_conc_of_lt (n := 18446744073709551615) (by rw [pow64]; decide)
  unfold Spec.outU64 at hout
  rw [hout]
  dsimp only
  rw [reject64_eq]
  have hrej : 18446744073709551615 = Spec.REJECT_U64 := by rw [reject64_eq]
  constructor
  · intro hok
    exact False.elim (hnotok (by rw [← hrej]; exact hok))
  constructor
  · intro _
    rw [hrej]
  · intro _
    rw [hrej]

theorem body14_posts :
    ∀ res, res ∈ [(seqAdvCond, seqAdvNextOut), (.not seqAdvCond, seqAdvRejectOut)] →
      ∀ env : SymEnv, res.1.eval env = true →
        Spec.rdmaSeqAdvanceContract.postReturn
          { args := (symTemplateFrom 0 tys14).map (SymVal.eval env) }
          ⟨res.2.eval env, ⟨[]⟩⟩ := by
  intro res hMem env hCond
  cases hMem with
  | head _ =>
    rw [seqAdvCond_eval] at hCond
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hCond
    exact seqAdv_accept_post env hCond.1.1 hCond.1.2 hCond.2
  | tail _ hTail =>
    cases hTail with
    | head _ =>
      have hnf : SymBool.eval env seqAdvCond = false := by
        have h := hCond
        rw [symBool_not_eval] at h
        cases hb : SymBool.eval env seqAdvCond with
        | false => rfl
        | true => rw [hb] at h; cases h
      apply seqAdv_reject_post env
      intro hok
      have htrue : SymBool.eval env seqAdvCond = true := by
        rw [seqAdvCond_eval]
        rw [reject64_eq] at hok
        simp only [Bool.and_eq_true, decide_eq_true_eq]
        exact ⟨⟨hok.1, hok.2.1⟩, hok.2.2⟩
      rw [hnf] at htrue
      cases htrue
    | tail _ hNil => cases hNil

/-! ## Body 15: `rdma_tag_allowed` -/

def tys15 : List MirTy :=
  [Spec.tyU32, Spec.tyU32, Spec.tyU64, Spec.tyU64, Spec.tyU32, Spec.tyU32, Spec.tyBool]

theorem simpleTys15 : SimpleTys tys15 :=
  SimpleTys.int .i32 false _
    (SimpleTys.int .i32 false _
      (SimpleTys.int .i64 false _
        (SimpleTys.int .i64 false _
          (SimpleTys.int .i32 false _
            (SimpleTys.int .i32 false _
              (SimpleTys.bool [] SimpleTys.nil))))))

theorem body15_tys :
    (Captured.body_15.locals.drop 1).take Captured.body_15.argumentCount = tys15 := rfl

theorem ofNat128_toNat_of_lt_pow64 {n : Nat} (hn : n < Nat.pow 2 64) :
    (BitVec.ofNat 128 n).toNat = n :=
  ofNat128_toNat_of_lt (lt_pow128_of_u64 n hn)

theorem ofNat128_lt_i64_of_lt_pow64 {n : Nat} (hn : n < Nat.pow 2 64) :
    (BitVec.ofNat 128 n).toNat < intWidthModulus .i64 := by
  rw [ofNat128_toNat_of_lt_pow64 hn, intWidthModulus_i64, pow64]
  exact hn

theorem u32_lt_pow64 (env : SymEnv) (i : Nat) : envU32 env i < Nat.pow 2 64 := by
  have h := envU32_lt env i
  rw [pow32] at h
  rw [pow64]
  omega

theorem u32_pred_lt_pow64 (env : SymEnv) (i : Nat) :
    envU32 env i - 1 < Nat.pow 2 64 := by
  have h := envU32_lt env i
  rw [pow32] at h
  rw [pow64]
  omega

theorem evalBitAndU64 (env : SymEnv) (lhs rhs : SymScalar) {b1 b2 : BitVec 128}
    (hl : SymScalar.eval env lhs = ⟨.i64, false, b1⟩)
    (hr : SymScalar.eval env rhs = ⟨.i64, false, b2⟩)
    (h1 : b1.toNat < intWidthModulus .i64) (h2 : b2.toNat < intWidthModulus .i64) :
    SymScalar.eval env (.binOp .bitAnd lhs rhs) =
      ⟨.i64, false, BitVec.ofNat 128 (Nat.land b1.toNat b2.toNat)⟩ := by
  dsimp only [SymScalar.eval]
  rw [hl, hr, evalBinOpComp_eq, evalBinOp_bitAnd_eq .i64 false b1 b2 h1 h2]
  dsimp only
  have hland_lt : Nat.land b1.toNat b2.toNat < intWidthModulus .i64 :=
    Nat.lt_of_le_of_lt (Nat.and_le_left (n := b1.toNat) (m := b2.toNat)) h1
  have hland64 : Nat.land b1.toNat b2.toNat < 18446744073709551616 := by
    have h := hland_lt
    rw [intWidthModulus_i64, pow64] at h
    exact h
  have h128 : Nat.land b1.toNat b2.toNat < Nat.pow 2 128 := by
    have hp : Nat.pow 2 128 = 2^128 := rfl
    rw [hp]
    omega
  have hto : (BitVec.ofNat 128 (Nat.land b1.toNat b2.toNat)).toNat =
      Nat.land b1.toNat b2.toNat := ofNat128_toNat_of_lt h128
  rw [truncateBits_of_toNat_lt (by rw [hto, intWidthModulus_i64, pow64]; exact hland64)]

theorem evalCmpEqU64_ofNat (env : SymEnv) (lhs rhs : SymScalar) {n m : Nat}
    (hl : SymScalar.eval env lhs = ⟨.i64, false, BitVec.ofNat 128 n⟩)
    (hr : SymScalar.eval env rhs = ⟨.i64, false, BitVec.ofNat 128 m⟩)
    (hn : n < Nat.pow 2 64) (hm : m < Nat.pow 2 64) :
    SymBool.eval env (.cmp .eq lhs rhs) = decide (n = m) := by
  have h := symCmpEq_u64_eval env lhs rhs hl hr
    (ofNat128_lt_i64_of_lt_pow64 hn) (ofNat128_lt_i64_of_lt_pow64 hm)
  rw [h, ofNat128_toNat_of_lt_pow64 hn, ofNat128_toNat_of_lt_pow64 hm]

theorem symCastU64U32_ofNat_eval (env : SymEnv) (src : SymScalar) {n : Nat}
    (hsrc : SymScalar.eval env src = ⟨.i64, false, BitVec.ofNat 128 n⟩)
    (hn : n < Nat.pow 2 32) :
    SymScalar.eval env (.cast .i32 false src) = ⟨.i32, false, BitVec.ofNat 128 n⟩ := by
  rw [symCast_unsigned_eval env .i32 false .i64 src hsrc]
  have h128 : n < Nat.pow 2 128 := by
    have h := hn
    rw [pow32] at h
    have hp : Nat.pow 2 128 = 2^128 := rfl
    rw [hp]
    omega
  rw [ofNat128_toNat_of_lt h128, intWidthModulus_i64, intWidthModulus_i32, pow32, pow64]
  have h64 : n < 18446744073709551616 := by
    have h := hn
    rw [pow32] at h
    omega
  have hn' : n < 4294967296 := by
    rwa [pow32] at hn
  have h1 : Nat.mod n 18446744073709551616 = n := Nat.mod_eq_of_lt h64
  have h2 : Nat.mod n 4294967296 = n := Nat.mod_eq_of_lt hn'
  change (⟨.i32, false, BitVec.ofNat 128
      (Nat.mod (Nat.mod n 18446744073709551616) 4294967296)⟩ : ScalarVal) =
    ⟨.i32, false, BitVec.ofNat 128 n⟩
  rw [h1, h2]

theorem evalCmpEqU32_var_ofNat (env : SymEnv) (i : Nat) (rhs : SymScalar) {n : Nat}
    (hr : SymScalar.eval env rhs = ⟨.i32, false, BitVec.ofNat 128 n⟩)
    (hn : n < Nat.pow 2 32) :
    SymBool.eval env (.cmp .eq (.var i .i32 false) rhs) =
      decide (envU32 env i = n) := by
  have h128 : n < Nat.pow 2 128 := by
    have h := hn
    rw [pow32] at h
    have hp : Nat.pow 2 128 = 2^128 := rfl
    rw [hp]
    omega
  have hnmod : (BitVec.ofNat 128 n).toNat < intWidthModulus .i32 := by
    rw [ofNat128_toNat_of_lt h128, intWidthModulus_i32]
    exact hn
  have h := symCmpEq_u32_eval env (.var i .i32 false) rhs
    (symVarU32_eval env i) hr (symVarU32_bits_lt env i) hnmod
  rw [h, ofNat128_toNat_of_lt h128]
  rfl

noncomputable def countCast : SymScalar :=
  .cast .i64 false (.var 5 .i32 false)

noncomputable def maskExpr : SymScalar :=
  .binOp .sub countCast symLitU64One

noncomputable def expectedSlot : SymScalar :=
  .cast .i32 false (.binOp .bitAnd (.var 3 .i64 false) maskExpr)

noncomputable def body15ZeroGuard : SymBool :=
  .cmp .eq (.var 5 .i32 false) symLitI32U0

noncomputable def body15FalseOut : SymVal := .conc (.bool false)

noncomputable def body15Cond : SymBool :=
  .bin .bitAnd
    (.bin .bitAnd
      (.bin .bitAnd
        (.bin .bitAnd
          (.bin .bitAnd
            (.bin .bitAnd
              (.bin .bitAnd
                (.cmp .ne (.var 0 .i32 false) symLitI32U0)
                (.cmp .eq (.var 0 .i32 false) (.var 1 .i32 false)))
              (.cmp .eq (.binOp .bitAnd countCast maskExpr) symLitI64U0))
            (.cmp .lt (.var 4 .i32 false) (.var 5 .i32 false)))
          (.cmp .eq (.var 4 .i32 false) expectedSlot))
        (.cmp .lt (.var 2 .i64 false) symLitU64RejectMinus1))
      (.var 6))
    (.cmp .eq (.var 3 .i64 false) (.var 2 .i64 false))

noncomputable def body15Out : SymVal := .bool body15Cond

theorem body15ZeroGuard_eval (env : SymEnv) :
    SymBool.eval env body15ZeroGuard = decide (envU32 env 5 = 0) := by
  dsimp only [body15ZeroGuard]
  have heq := symBool_cmp_unsigned_eval env .eq .i32 (.var 5 .i32 false) symLitI32U0
    (symVarU32_eval env 5) (symLitI32U0_eval env)
    (symVarU32_bits_lt env 5) (ofNat32_lt32 0 (by decide)) (Or.inl rfl)
  rw [heq, ofNat64_toNat 0 (by decide)]
  dsimp only [envU32]
  rfl

theorem maskExpr_eval (env : SymEnv) (hn : envU32 env 5 ≠ 0) :
    SymScalar.eval env maskExpr =
      ⟨.i64, false, BitVec.ofNat 128 (envU32 env 5 - 1)⟩ := by
  have hc := symCastU32U64_eval env 5
  have h64n : envU32 env 5 < Nat.pow 2 64 := u32_lt_pow64 env 5
  have hsub := symSub_unsigned_eval (env := env) (w := .i64) countCast symLitU64One
    (b1 := BitVec.ofNat 128 (envU32 env 5)) (b2 := BitVec.ofNat 128 1)
    hc (symLitU64One_eval env)
    (ofNat128_lt_i64_of_lt_pow64 h64n)
    (ofNat128_lt_i64_of_lt_pow64 (by rw [pow64]; decide))
  dsimp only [maskExpr]
  rw [hsub]
  rw [ofNat128_toNat_of_lt_pow64 h64n,
    ofNat128_toNat_of_lt_pow64 (n := 1) (by rw [pow64]; decide)]
  have hmod : Nat.mod (envU32 env 5 + (intWidthModulus .i64 - 1))
      (intWidthModulus .i64) = envU32 env 5 - 1 := by
    rw [intWidthModulus_i64, pow64]
    have hpos : 0 < envU32 env 5 := Nat.pos_of_ne_zero hn
    have h32 := envU32_lt env 5
    rw [pow32] at h32
    have hsum : envU32 env 5 + (18446744073709551616 - 1) =
        (envU32 env 5 - 1) + 18446744073709551616 := by omega
    rw [hsum]
    have hred : ((envU32 env 5 - 1) + 18446744073709551616) % 18446744073709551616 =
        envU32 env 5 - 1 := by
      rw [Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
    exact hred
  rw [hmod]

theorem expectedSlot_eval (env : SymEnv) (hn : envU32 env 5 ≠ 0) :
    SymScalar.eval env expectedSlot =
      ⟨.i32, false, BitVec.ofNat 128
        (Nat.land (envU64 env 3) (envU32 env 5 - 1))⟩ := by
  have hmask := maskExpr_eval env hn
  have h64m : envU32 env 5 - 1 < Nat.pow 2 64 := u32_pred_lt_pow64 env 5
  have hand := evalBitAndU64 env (.var 3 .i64 false) maskExpr
    (symVarU64_eval env 3) hmask (symVarU64_bits_lt env 3)
    (ofNat128_lt_i64_of_lt_pow64 h64m)
  have hand' : SymScalar.eval env (.binOp .bitAnd (.var 3 .i64 false) maskExpr) =
      ⟨.i64, false, BitVec.ofNat 128
        (Nat.land (envU64 env 3) (envU32 env 5 - 1))⟩ := by
    rw [hand]
    rw [ofNat128_toNat_of_lt_pow64 h64m]
    rfl
  have hland_lt32 : Nat.land (envU64 env 3) (envU32 env 5 - 1) < Nat.pow 2 32 := by
    have hle : Nat.land (envU64 env 3) (envU32 env 5 - 1) ≤ envU32 env 5 - 1 :=
      Nat.and_le_right
    have h32 := envU32_lt env 5
    rw [pow32] at h32
    rw [pow32]
    exact Nat.lt_of_le_of_lt hle (by omega)
  dsimp only [expectedSlot]
  exact symCastU64U32_ofNat_eval env _ hand' hland_lt32

theorem body15_bool_eval (env : SymEnv) (hn : envU32 env 5 ≠ 0) :
    SymBool.eval env body15Cond =
      (!decide (envU32 env 0 = 0) &&
       decide (envU32 env 0 = envU32 env 1) &&
       decide (Nat.land (envU32 env 5) (envU32 env 5 - 1) = 0) &&
       decide (envU32 env 4 < envU32 env 5) &&
       decide (envU32 env 4 = Nat.land (envU64 env 3) (envU32 env 5 - 1)) &&
       decide (envU64 env 2 < 18446744073709551614) &&
       envBool env 6 &&
       decide (envU64 env 3 = envU64 env 2)) := by
  dsimp only [body15Cond]
  simp only [symBool_bitAnd_eval]
  have hne0 := symBool_cmp_unsigned_eval env .ne .i32 (.var 0 .i32 false) symLitI32U0
    (symVarU32_eval env 0) (symLitI32U0_eval env)
    (symVarU32_bits_lt env 0) (ofNat32_lt32 0 (by decide))
    (Or.inr (Or.inl rfl))
  have heq := symCmpEq_u32_eval env (.var 0 .i32 false) (.var 1 .i32 false)
    (symVarU32_eval env 0) (symVarU32_eval env 1)
    (symVarU32_bits_lt env 0) (symVarU32_bits_lt env 1)
  have hc := symCastU32U64_eval env 5
  have hm := maskExpr_eval env hn
  have h64n := u32_lt_pow64 env 5
  have h64m := u32_pred_lt_pow64 env 5
  have hbit := evalBitAndU64 env countCast maskExpr hc hm
    (ofNat128_lt_i64_of_lt_pow64 h64n) (ofNat128_lt_i64_of_lt_pow64 h64m)
  have hbit' : SymScalar.eval env (.binOp .bitAnd countCast maskExpr) =
      ⟨.i64, false, BitVec.ofNat 128
        (Nat.land (envU32 env 5) (envU32 env 5 - 1))⟩ := by
    rw [hbit, ofNat128_toNat_of_lt_pow64 h64n, ofNat128_toNat_of_lt_pow64 h64m]
  have hlandN_lt64 : Nat.land (envU32 env 5) (envU32 env 5 - 1) < Nat.pow 2 64 := by
    have hle : Nat.land (envU32 env 5) (envU32 env 5 - 1) ≤ envU32 env 5 :=
      Nat.and_le_left
    have h32 := envU32_lt env 5
    rw [pow32] at h32
    rw [pow64]
    exact Nat.lt_of_le_of_lt hle (by omega)
  have hpow := evalCmpEqU64_ofNat env (.binOp .bitAnd countCast maskExpr) symLitI64U0
    hbit' (symLitI64U0_eval env) hlandN_lt64 (by rw [pow64]; decide)
  have hlt := symCmpLtU32_eval env (.var 4 .i32 false) (.var 5 .i32 false)
    (symVarU32_eval env 4) (symVarU32_eval env 5)
    (symVarU32_bits_lt env 4) (symVarU32_bits_lt env 5)
  have hland32 : Nat.land (envU64 env 3) (envU32 env 5 - 1) < Nat.pow 2 32 := by
    have hle : Nat.land (envU64 env 3) (envU32 env 5 - 1) ≤ envU32 env 5 - 1 :=
      Nat.and_le_right
    have h32 := envU32_lt env 5
    rw [pow32] at h32
    rw [pow32]
    exact Nat.lt_of_le_of_lt hle (by omega)
  have hslot := evalCmpEqU32_var_ofNat env 4 expectedSlot (expectedSlot_eval env hn) hland32
  have hltEx := symCmpLtU64_eval env (.var 2 .i64 false) symLitU64RejectMinus1
    (ba := truncateBits .i64 (envBits env 2))
    (bb := BitVec.ofNat 128 18446744073709551614)
    (symVarU64_eval env 2) (symLitU64RejectMinus1_eval env)
    (symVarU64_bits_lt env 2)
    (ofNat64_lt64 18446744073709551614 (by rw [pow64]; decide))
  have hws := symCmpEq_u64_eval env (.var 3 .i64 false) (.var 2 .i64 false)
    (symVarU64_eval env 3) (symVarU64_eval env 2)
    (symVarU64_bits_lt env 3) (symVarU64_bits_lt env 2)
  rw [hne0, heq, hpow, hlt, hslot, hltEx, symVarBool_eval env 6, hws]
  simp only [ofNat64_toNat 0 (by decide),
    ofNat64_toNat 18446744073709551614 (by rw [pow64]; decide)]
  dsimp only [envU32, envU64]
  rfl

noncomputable def body15Paths : List (SymBool × SymVal) :=
  [(.not body15ZeroGuard, body15Out), (body15ZeroGuard, body15FalseOut)]

set_option maxRecDepth 40000 in
theorem body15_paths :
    symRunPathsF Captured.body_15 512 (.lit true)
      (symEntry Captured.body_15 (symTemplateFrom 0 tys15)) = some body15Paths := rfl

theorem body15_main_post (env : SymEnv) (hn : envU32 env 5 ≠ 0) :
    Spec.rdmaTagContract.postReturn
      { args := (symTemplateFrom 0 tys15).map (SymVal.eval env) }
      ⟨body15Out.eval env, ⟨[]⟩⟩ := by
  have hargs : (symTemplateFrom 0 tys15).map (SymVal.eval env) =
      [Val.scalar (SymScalar.eval env (.var 0 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 1 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 2 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 3 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 4 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 5 .i32 false)),
       Val.bool (SymBool.eval env (.var 6))] := rfl
  dsimp only [Spec.rdmaTagContract, Spec.mkContract, Spec.rdmaTagPost,
    Spec.outBool, body15Out, SymVal.eval]
  rw [hargs]
  dsimp only
  rw [valU32_symVar env 0, valU32_symVar env 1, valU64_symVar env 2,
      valU64_symVar env 3, valU32_symVar env 4, valU32_symVar env 5,
      valBool_symVar env 6]
  have hout := outBool_of_eval env body15Cond
  unfold Spec.outBool at hout
  rw [hout]
  dsimp only
  rw [body15_bool_eval env hn]
  have hok_iff :
      ((!decide (envU32 env 0 = 0) &&
        decide (envU32 env 0 = envU32 env 1) &&
        decide (Nat.land (envU32 env 5) (envU32 env 5 - 1) = 0) &&
        decide (envU32 env 4 < envU32 env 5) &&
        decide (envU32 env 4 = Nat.land (envU64 env 3) (envU32 env 5 - 1)) &&
        decide (envU64 env 2 < 18446744073709551614) &&
        envBool env 6 &&
        decide (envU64 env 3 = envU64 env 2)) = true) ↔
      (envU32 env 0 ≠ 0 ∧ envU32 env 0 = envU32 env 1 ∧
        envU32 env 5 ≠ 0 ∧
        Nat.land (envU32 env 5) (envU32 env 5 - 1) = 0 ∧
        envU32 env 4 < envU32 env 5 ∧
        envU32 env 4 = Nat.land (envU64 env 3) (envU32 env 5 - 1) ∧
        envU64 env 2 < Spec.REJECT_U64 - 1 ∧
        envBool env 6 = true ∧ envU64 env 3 = envU64 env 2) := by
    have hbase :
        ((!decide (envU32 env 0 = 0) &&
          decide (envU32 env 0 = envU32 env 1) &&
          decide (Nat.land (envU32 env 5) (envU32 env 5 - 1) = 0) &&
          decide (envU32 env 4 < envU32 env 5) &&
          decide (envU32 env 4 = Nat.land (envU64 env 3) (envU32 env 5 - 1)) &&
          decide (envU64 env 2 < 18446744073709551614) &&
          envBool env 6 &&
          decide (envU64 env 3 = envU64 env 2)) = true) ↔
        (((((((envU32 env 0 ≠ 0 ∧ envU32 env 0 = envU32 env 1) ∧
          Nat.land (envU32 env 5) (envU32 env 5 - 1) = 0) ∧
          envU32 env 4 < envU32 env 5) ∧
          envU32 env 4 = Nat.land (envU64 env 3) (envU32 env 5 - 1)) ∧
          envU64 env 2 < 18446744073709551614) ∧
          envBool env 6 = true) ∧ envU64 env 3 = envU64 env 2) := by
      simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq, decide_eq_false_iff_not]
    rw [hbase]
    rw [reject64_eq]
    constructor
    · intro h
      let ⟨⟨⟨⟨⟨⟨⟨h0, h1⟩, hp⟩, hlt⟩, hland⟩, hltEx⟩, hfl⟩, hws⟩ := h
      exact ⟨h0, h1, hn, hp, hlt, hland, by omega, hfl, hws⟩
    · intro h
      let ⟨h0, h1, _, hp, hlt, hland, hltEx, hfl, hws⟩ := h
      exact ⟨⟨⟨⟨⟨⟨⟨h0, h1⟩, hp⟩, hlt⟩, hland⟩, by omega⟩, hfl⟩, hws⟩
  constructor
  · exact hok_iff
  · intro htrue
    let ⟨_, h1, _, _, hlt, hmod, _, _, hws⟩ := hok_iff.mp htrue
    exact ⟨hlt, h1, hws, hmod⟩

theorem body15_zero_post (env : SymEnv) (hzero : envU32 env 5 = 0) :
    Spec.rdmaTagContract.postReturn
      { args := (symTemplateFrom 0 tys15).map (SymVal.eval env) }
      ⟨body15FalseOut.eval env, ⟨[]⟩⟩ := by
  have hargs : (symTemplateFrom 0 tys15).map (SymVal.eval env) =
      [Val.scalar (SymScalar.eval env (.var 0 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 1 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 2 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 3 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 4 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 5 .i32 false)),
       Val.bool (SymBool.eval env (.var 6))] := rfl
  dsimp only [Spec.rdmaTagContract, Spec.mkContract, Spec.rdmaTagPost,
    Spec.outBool, body15FalseOut, SymVal.eval, SymBool.eval]
  rw [hargs]
  dsimp only
  rw [valU32_symVar env 0, valU32_symVar env 1, valU64_symVar env 2,
      valU64_symVar env 3, valU32_symVar env 4, valU32_symVar env 5,
      valBool_symVar env 6]
  constructor
  · constructor
    · intro h; cases h
    · intro hok; exact absurd hzero hok.2.2.1
  · intro h; cases h

theorem body15_posts :
    ∀ res, res ∈ body15Paths →
      ∀ env : SymEnv, res.1.eval env = true →
        Spec.rdmaTagContract.postReturn
          { args := (symTemplateFrom 0 tys15).map (SymVal.eval env) }
          ⟨res.2.eval env, ⟨[]⟩⟩ := by
  intro res hMem env hCond
  dsimp only [body15Paths] at hMem
  cases hMem with
  | head _ =>
    dsimp only at hCond
    have hnf : SymBool.eval env body15ZeroGuard = false := by
      have h := hCond
      rw [symBool_not_eval] at h
      cases hb : SymBool.eval env body15ZeroGuard with
      | false => rfl
      | true => rw [hb] at h; cases h
    have hdec : decide (envU32 env 5 = 0) = false := by
      rw [← body15ZeroGuard_eval env]
      exact hnf
    have hne : envU32 env 5 ≠ 0 := by
      intro h
      rw [h] at hdec
      cases hdec
    exact body15_main_post env hne
  | tail _ hTail =>
    cases hTail with
    | head _ =>
      dsimp only at hCond
      have hdec : decide (envU32 env 5 = 0) = true := by
        rw [← body15ZeroGuard_eval env]
        exact hCond
      have hzero : envU32 env 5 = 0 := of_decide_eq_true hdec
      exact body15_zero_post env hzero
    | tail _ hNil => cases hNil

/-! ## Body 16: `rdma_credit_allowed` -/

def tys16 : List MirTy :=
  [Spec.tyU64, Spec.tyU64, Spec.tyBool, Spec.tyU64,
   Spec.tyU32, Spec.tyU32, Spec.tyU32, Spec.tyU32]

theorem simpleTys16 : SimpleTys tys16 :=
  SimpleTys.int .i64 false _
    (SimpleTys.int .i64 false _
      (SimpleTys.bool _
        (SimpleTys.int .i64 false _
          (SimpleTys.int .i32 false _
            (SimpleTys.int .i32 false _
              (SimpleTys.int .i32 false _
                (SimpleTys.int .i32 false [] SimpleTys.nil)))))))

theorem body16_tys :
    (Captured.body_12.locals.drop 1).take Captured.body_12.argumentCount = tys16 := rfl

noncomputable def body16Guard : SymBool :=
  .cmp .ge (.var 0 .i64 false) symLitU64RejectMinus1

noncomputable def body16Next : SymScalar :=
  .binOp .add (.var 0 .i64 false) symLitU64One

noncomputable def body16FalseOut : SymVal := .conc (.bool false)

noncomputable def body16Cond : SymBool :=
  .bin .bitAnd
    (.bin .bitAnd
      (.bin .bitAnd
        (.bin .bitAnd
          (.bin .bitAnd
            (.bin .bitAnd
              (.cmp .eq (.var 4 .i32 false) symLitI32U0)
              (.cmp .eq (.var 5 .i32 false) symLitI32U8))
            (.cmp .ne (.var 7 .i32 false) symLitI32U0))
          (.cmp .lt (.var 6 .i32 false) (.var 7 .i32 false)))
        (.var 2))
      (.cmp .eq (.var 3 .i64 false) body16Next))
    (.cmp .le (.var 3 .i64 false) (.var 1 .i64 false))

noncomputable def body16Out : SymVal := .bool body16Cond

theorem body16Guard_eval (env : SymEnv) :
    SymBool.eval env body16Guard =
      decide (envU64 env 0 ≥ 18446744073709551614) := by
  dsimp only [body16Guard]
  have hge := symCmpGeU64_eval env (.var 0 .i64 false) symLitU64RejectMinus1
    (symVarU64_eval env 0) (symLitU64RejectMinus1_eval env)
    (symVarU64_bits_lt env 0)
    (ofNat64_lt64 18446744073709551614 (by rw [pow64]; decide))
  rw [hge]
  rw [ofNat64_toNat 18446744073709551614 (by rw [pow64]; decide)]
  dsimp only [envU64]
  rfl

theorem body16_bool_eval (env : SymEnv)
    (hlt : envU64 env 0 < 18446744073709551614) :
    SymBool.eval env body16Cond =
      (decide (envU32 env 4 = 0) &&
       decide (envU32 env 5 = 8) &&
       !decide (envU32 env 7 = 0) &&
       decide (envU32 env 6 < envU32 env 7) &&
       envBool env 2 &&
       decide (envU64 env 3 = envU64 env 0 + 1) &&
       decide (envU64 env 3 ≤ envU64 env 1)) := by
  dsimp only [body16Cond]
  simp only [symBool_bitAnd_eval]
  have hc0 := symCmpEq_u32_eval env (.var 4 .i32 false) symLitI32U0
    (symVarU32_eval env 4) (symLitI32U0_eval env)
    (symVarU32_bits_lt env 4) (ofNat32_lt32 0 (by decide))
  have hc1 := symCmpEq_u32_eval env (.var 5 .i32 false) symLitI32U8
    (symVarU32_eval env 5) (symLitI32U8_eval env)
    (symVarU32_bits_lt env 5) (ofNat32_lt32 8 (by decide))
  have hc2 := symCmpNeU32_eval env (.var 7 .i32 false) symLitI32U0
    (symVarU32_eval env 7) (symLitI32U0_eval env)
    (symVarU32_bits_lt env 7) (ofNat32_lt32 0 (by decide))
  have hc3 := symCmpLtU32_eval env (.var 6 .i32 false) (.var 7 .i32 false)
    (symVarU32_eval env 6) (symVarU32_eval env 7)
    (symVarU32_bits_lt env 6) (symVarU32_bits_lt env 7)
  have hsum : SymScalar.eval env body16Next =
      ⟨.i64, false, BitVec.ofNat 128
        (Nat.mod (envU64 env 0 + 1) (intWidthModulus .i64))⟩ := by
    dsimp only [body16Next]
    have hadd := symAdd_unsigned_eval (env := env) (w := .i64)
      (lhs := .var 0 .i64 false) (rhs := symLitU64One)
      (b1 := truncateBits .i64 (envBits env 0))
      (b2 := BitVec.ofNat 128 1)
      (symVarU64_eval env 0) (symLitU64One_eval env)
      (symVarU64_bits_lt env 0) (ofNat64_lt64 1 (by rw [pow64]; decide))
    rw [hadd, ofNat64_toNat 1 (by rw [pow64]; decide)]
    dsimp only [envU64]
  have hsumSimple : SymScalar.eval env body16Next =
      ⟨.i64, false, BitVec.ofNat 128 (envU64 env 0 + 1)⟩ := by
    rw [hsum]
    have hmod : Nat.mod (envU64 env 0 + 1) (intWidthModulus .i64) = envU64 env 0 + 1 := by
      rw [intWidthModulus_i64, pow64]
      exact Nat.mod_eq_of_lt (by omega)
    rw [hmod]
  have hc5 := symCmpEq_u64_eval env (.var 3 .i64 false) body16Next
    (symVarU64_eval env 3) hsumSimple
    (symVarU64_bits_lt env 3)
    (ofNat128_lt_i64_of_lt_pow64 (by rw [pow64]; omega))
  have hc5' : SymBool.eval env (.cmp .eq (.var 3 .i64 false) body16Next) =
      decide (envU64 env 3 = envU64 env 0 + 1) := by
    rw [hc5, ofNat128_toNat_of_lt_pow64 (by rw [pow64]; omega)]
    dsimp only [envU64]
    rfl
  have hc6 := symCmpLeU64_eval env (.var 3 .i64 false) (.var 1 .i64 false)
    (symVarU64_eval env 3) (symVarU64_eval env 1)
    (symVarU64_bits_lt env 3) (symVarU64_bits_lt env 1)
  rw [hc0, hc1, hc2, hc3, symVarBool_eval env 2, hc5', hc6,
    ofNat64_toNat 0 (by decide), ofNat64_toNat 8 (by decide)]
  dsimp only [envU32, envU64]
  rfl

noncomputable def body16Paths : List (SymBool × SymVal) :=
  [(.not body16Guard, body16Out), (body16Guard, body16FalseOut)]

set_option maxRecDepth 40000 in
theorem body16_paths :
    symRunPathsF Captured.body_12 512 (.lit true)
      (symEntry Captured.body_12 (symTemplateFrom 0 tys16)) = some body16Paths := rfl

theorem body16_main_post (env : SymEnv)
    (hlt : envU64 env 0 < 18446744073709551614) :
    Spec.rdmaCreditContract.postReturn
      { args := (symTemplateFrom 0 tys16).map (SymVal.eval env) }
      ⟨body16Out.eval env, ⟨[]⟩⟩ := by
  have hargs : (symTemplateFrom 0 tys16).map (SymVal.eval env) =
      [Val.scalar (SymScalar.eval env (.var 0 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 1 .i64 false)),
       Val.bool (SymBool.eval env (.var 2)),
       Val.scalar (SymScalar.eval env (.var 3 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 4 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 5 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 6 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 7 .i32 false))] := rfl
  dsimp only [Spec.rdmaCreditContract, Spec.mkContract, Spec.rdmaCreditPost,
    Spec.outBool, body16Out, SymVal.eval]
  rw [hargs]
  dsimp only
  rw [valU64_symVar env 0, valU64_symVar env 1, valBool_symVar env 2,
      valU64_symVar env 3, valU32_symVar env 4, valU32_symVar env 5,
      valU32_symVar env 6, valU32_symVar env 7]
  have hout := outBool_of_eval env body16Cond
  unfold Spec.outBool at hout
  rw [hout]
  dsimp only
  rw [body16_bool_eval env hlt]
  have hcond' :
      ((decide (envU32 env 4 = 0) &&
        decide (envU32 env 5 = 8) &&
        !decide (envU32 env 7 = 0) &&
        decide (envU32 env 6 < envU32 env 7) &&
        envBool env 2 &&
        decide (envU64 env 3 = envU64 env 0 + 1) &&
        decide (envU64 env 3 ≤ envU64 env 1)) = true) ↔
      (envU32 env 4 = 0 ∧ envU32 env 5 = 8 ∧ envU32 env 7 ≠ 0 ∧
        envU32 env 6 < envU32 env 7 ∧ envU64 env 0 < Spec.REJECT_U64 - 1 ∧
        envBool env 2 = true ∧
        envU64 env 3 = envU64 env 0 + 1 ∧
        envU64 env 3 ≤ envU64 env 1) := by
    have hlt' : envU64 env 0 < Spec.REJECT_U64 - 1 := by
      rw [reject64_eq]
      exact hlt
    simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq,
      decide_eq_false_iff_not]
    constructor
    · intro h
      let ⟨⟨⟨⟨⟨⟨a, b⟩, c⟩, d⟩, e⟩, f⟩, g⟩ := h
      exact ⟨a, b, c, d, hlt', e, f, g⟩
    · intro h
      let ⟨a, b, c, d, _, e, f, g⟩ := h
      exact ⟨⟨⟨⟨⟨⟨a, b⟩, c⟩, d⟩, e⟩, f⟩, g⟩
  constructor
  · exact hcond'
  · intro htrue
    let ⟨_, _, _, hltSlot, hltLc, hfl, hseq, hle⟩ := hcond'.mp htrue
    exact ⟨hseq, hle, hltSlot, hfl⟩

theorem body16_zero_post (env : SymEnv)
    (hge : envU64 env 0 ≥ 18446744073709551614) :
    Spec.rdmaCreditContract.postReturn
      { args := (symTemplateFrom 0 tys16).map (SymVal.eval env) }
      ⟨body16FalseOut.eval env, ⟨[]⟩⟩ := by
  have hargs : (symTemplateFrom 0 tys16).map (SymVal.eval env) =
      [Val.scalar (SymScalar.eval env (.var 0 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 1 .i64 false)),
       Val.bool (SymBool.eval env (.var 2)),
       Val.scalar (SymScalar.eval env (.var 3 .i64 false)),
       Val.scalar (SymScalar.eval env (.var 4 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 5 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 6 .i32 false)),
       Val.scalar (SymScalar.eval env (.var 7 .i32 false))] := rfl
  dsimp only [Spec.rdmaCreditContract, Spec.mkContract, Spec.rdmaCreditPost,
    Spec.outBool, body16FalseOut, SymVal.eval, SymBool.eval]
  rw [hargs]
  dsimp only
  rw [valU64_symVar env 0, valU64_symVar env 1, valBool_symVar env 2,
      valU64_symVar env 3, valU32_symVar env 4, valU32_symVar env 5,
      valU32_symVar env 6, valU32_symVar env 7]
  have hnot : ¬ (envU64 env 0 < Spec.REJECT_U64 - 1) := by
    rw [reject64_eq]
    omega
  constructor
  · constructor
    · intro h; cases h
    · intro hok; exact absurd hok.2.2.2.2.1 hnot
  · intro h; cases h

theorem body16_posts :
    ∀ res, res ∈ body16Paths →
      ∀ env : SymEnv, res.1.eval env = true →
        Spec.rdmaCreditContract.postReturn
          { args := (symTemplateFrom 0 tys16).map (SymVal.eval env) }
          ⟨res.2.eval env, ⟨[]⟩⟩ := by
  intro res hMem env hCond
  dsimp only [body16Paths] at hMem
  cases hMem with
  | head _ =>
    dsimp only at hCond
    have hnf : SymBool.eval env body16Guard = false := by
      have h := hCond
      rw [symBool_not_eval] at h
      cases hb : SymBool.eval env body16Guard with
      | false => rfl
      | true => rw [hb] at h; cases h
    have hdec : decide (envU64 env 0 ≥ 18446744073709551614) = false := by
      rw [← body16Guard_eval env]
      exact hnf
    have hlt : envU64 env 0 < 18446744073709551614 := by
      cases Decidable.em (envU64 env 0 < 18446744073709551614) with
      | inl h => exact h
      | inr h =>
        have hge' : envU64 env 0 ≥ 18446744073709551614 := Nat.le_of_not_lt h
        rw [decide_eq_true hge'] at hdec
        cases hdec
    exact body16_main_post env hlt
  | tail _ hTail =>
    cases hTail with
    | head _ =>
      dsimp only at hCond
      have hdec : decide (envU64 env 0 ≥ 18446744073709551614) = true := by
        rw [← body16Guard_eval env]
        exact hCond
      have hge : envU64 env 0 ≥ 18446744073709551614 := of_decide_eq_true hdec
      exact body16_zero_post env hge
    | tail _ hNil => cases hNil

/-! ## Per-body verification and contract satisfaction -/

theorem bodyVerified_0 : BodyVerified Captured.program 23 Captured.body_23
    (Spec.specs.safety Captured.body_23.identity) :=
  bodyVerified_of_symRun (p := Captured.program) (defId := 23) (body := Captured.body_23)
    (safetyPre := Spec.specs.safety Captured.body_23.identity)
    rfl rfl rfl body0_tys simpleTys0 body0_run

theorem bodyVerified_1 : BodyVerified Captured.program 24 Captured.body_24
    (Spec.specs.safety Captured.body_24.identity) :=
  bodyVerified_of_symRun (p := Captured.program) (defId := 24) (body := Captured.body_24)
    (safetyPre := Spec.specs.safety Captured.body_24.identity)
    rfl rfl rfl body1_tys simpleTys1 body1_run

theorem bodyVerified_2 : BodyVerified Captured.program 22 Captured.body_22
    (Spec.specs.safety Captured.body_22.identity) :=
  bodyVerified_of_symRun (p := Captured.program) (defId := 22) (body := Captured.body_22)
    (safetyPre := Spec.specs.safety Captured.body_22.identity)
    rfl rfl rfl body2_tys simpleTys2 body2_run

theorem bodyVerified_3 : BodyVerified Captured.program 25 Captured.body_25
    (Spec.specs.safety Captured.body_25.identity) :=
  bodyVerified_of_symRun (p := Captured.program) (defId := 25) (body := Captured.body_25)
    (safetyPre := Spec.specs.safety Captured.body_25.identity)
    rfl rfl rfl body3_tys simpleTys3 body3_run

theorem bodyVerified_4 : BodyVerified Captured.program 19 Captured.body_19
    (Spec.specs.safety Captured.body_19.identity) :=
  bodyVerified_of_symRunPathsF (p := Captured.program) (defId := 19) (body := Captured.body_19)
    (safetyPre := Spec.specs.safety Captured.body_19.identity)
    rfl rfl rfl body4_tys simpleTys4 body4_paths

theorem bodyVerified_5 : BodyVerified Captured.program 1 Captured.body_1
    (Spec.specs.safety Captured.body_1.identity) :=
  bodyVerified_of_symRun (p := Captured.program) (defId := 1) (body := Captured.body_1)
    (safetyPre := Spec.specs.safety Captured.body_1.identity)
    rfl rfl rfl body5_tys simpleTys5 body5_run

theorem bodyVerified_6 : BodyVerified Captured.program 0 Captured.body_0
    (Spec.specs.safety Captured.body_0.identity) :=
  bodyVerified_of_symRun (p := Captured.program) (defId := 0) (body := Captured.body_0)
    (safetyPre := Spec.specs.safety Captured.body_0.identity)
    rfl rfl rfl body6_tys simpleTys6 body6_run

theorem bodyVerified_7 : BodyVerified Captured.program 3 Captured.body_3
    (Spec.specs.safety Captured.body_3.identity) :=
  bodyVerified_of_symRunPathsF (p := Captured.program) (defId := 3) (body := Captured.body_3)
    (safetyPre := Spec.specs.safety Captured.body_3.identity)
    rfl rfl rfl body7_tys simpleTys7 body7_paths

theorem bodyVerified_8 : BodyVerified Captured.program 2 Captured.body_2
    (Spec.specs.safety Captured.body_2.identity) :=
  bodyVerified_of_symRunPathsF (p := Captured.program) (defId := 2) (body := Captured.body_2)
    (safetyPre := Spec.specs.safety Captured.body_2.identity)
    rfl rfl rfl body8_tys simpleTys8 body8_paths

theorem bodyVerified_kvQuota : BodyVerified Captured.program 7 Captured.body_7
    (Spec.specs.safety Captured.body_7.identity) :=
  bodyVerified_of_symRun (p := Captured.program) (defId := 7) (body := Captured.body_7)
    (safetyPre := Spec.specs.safety Captured.body_7.identity)
    rfl rfl rfl body9q_tys simpleTys9q body9_run

theorem bodyVerified_kvEvict : BodyVerified Captured.program 6 Captured.body_6
    (Spec.specs.safety Captured.body_6.identity) :=
  bodyVerified_of_symRun (p := Captured.program) (defId := 6) (body := Captured.body_6)
    (safetyPre := Spec.specs.safety Captured.body_6.identity)
    rfl rfl rfl body10e_tys simpleTys10e body10e_run

theorem bodyVerified_11 : BodyVerified Captured.program 10 Captured.body_10
    (Spec.specs.safety Captured.body_10.identity) :=
  bodyVerified_of_symRunPathsF (p := Captured.program) (defId := 10) (body := Captured.body_10)
    (safetyPre := Spec.specs.safety Captured.body_10.identity)
    rfl rfl rfl body9_tys simpleTys9 body9_paths

theorem bodyVerified_12 : BodyVerified Captured.program 4 Captured.body_4
    (Spec.specs.safety Captured.body_4.identity) :=
  bodyVerified_of_symRunPathsF (p := Captured.program) (defId := 4) (body := Captured.body_4)
    (safetyPre := Spec.specs.safety Captured.body_4.identity)
    rfl rfl rfl body10_tys simpleTys10 body10_paths

theorem bodyVerified_rdmaSlot : BodyVerified Captured.program 14 Captured.body_14
    (Spec.specs.safety Captured.body_14.identity) :=
  bodyVerified_of_symRun (p := Captured.program) (defId := 14) (body := Captured.body_14)
    (safetyPre := Spec.specs.safety Captured.body_14.identity)
    rfl rfl rfl body13_tys simpleTys13 body13_run

theorem bodyVerified_rdmaSeq : BodyVerified Captured.program 13 Captured.body_13
    (Spec.specs.safety Captured.body_13.identity) :=
  bodyVerified_of_symRunPathsF (p := Captured.program) (defId := 13) (body := Captured.body_13)
    (safetyPre := Spec.specs.safety Captured.body_13.identity)
    rfl rfl rfl body14_tys simpleTys14 body14_paths

theorem bodyVerified_rdmaTag : BodyVerified Captured.program 15 Captured.body_15
    (Spec.specs.safety Captured.body_15.identity) :=
  bodyVerified_of_symRunPathsF (p := Captured.program) (defId := 15) (body := Captured.body_15)
    (safetyPre := Spec.specs.safety Captured.body_15.identity)
    rfl rfl rfl body15_tys simpleTys15 body15_paths

theorem bodyVerified_rdmaCredit : BodyVerified Captured.program 12 Captured.body_12
    (Spec.specs.safety Captured.body_12.identity) :=
  bodyVerified_of_symRunPathsF (p := Captured.program) (defId := 12) (body := Captured.body_12)
    (safetyPre := Spec.specs.safety Captured.body_12.identity)
    rfl rfl rfl body16_tys simpleTys16 body16_paths

theorem contract_0 : BodyContractSatisfied Captured.program 23 Captured.body_23
    Spec.pageIdMakeContract :=
  contract_of_symRun (p := Captured.program) (defId := 23) (body := Captured.body_23)
    (c := Spec.pageIdMakeContract) rfl rfl rfl body0_tys simpleTys0 body0_run rfl body0_post

theorem contract_1 : BodyContractSatisfied Captured.program 24 Captured.body_24
    Spec.pageIdOwnerContract :=
  contract_of_symRun (p := Captured.program) (defId := 24) (body := Captured.body_24)
    (c := Spec.pageIdOwnerContract) rfl rfl rfl body1_tys simpleTys1 body1_run rfl body1_post

theorem contract_2 : BodyContractSatisfied Captured.program 22 Captured.body_22
    Spec.pageAccessContract :=
  contract_of_symRun (p := Captured.program) (defId := 22) (body := Captured.body_22)
    (c := Spec.pageAccessContract) rfl rfl rfl body2_tys simpleTys2 body2_run rfl body2_post

theorem contract_3 : BodyContractSatisfied Captured.program 25 Captured.body_25
    Spec.prefixMatchContract :=
  contract_of_symRun (p := Captured.program) (defId := 25) (body := Captured.body_25)
    (c := Spec.prefixMatchContract) rfl rfl rfl body3_tys simpleTys3 body3_run rfl body3_post

theorem contract_4 : BodyContractSatisfied Captured.program 19 Captured.body_19
    Spec.armorDecisionContract :=
  contract_of_symRunPathsF (p := Captured.program) (defId := 19) (body := Captured.body_19)
    (c := Spec.armorDecisionContract) rfl rfl rfl body4_tys simpleTys4 body4_paths rfl body4_posts

theorem contract_5 : BodyContractSatisfied Captured.program 1 Captured.body_1
    Spec.keyAdmitContract :=
  contract_of_symRun (p := Captured.program) (defId := 1) (body := Captured.body_1)
    (c := Spec.keyAdmitContract) rfl rfl rfl body5_tys simpleTys5 body5_run rfl body5_post

theorem contract_6 : BodyContractSatisfied Captured.program 0 Captured.body_0
    Spec.dispatchGateContract :=
  contract_of_symRun (p := Captured.program) (defId := 0) (body := Captured.body_0)
    (c := Spec.dispatchGateContract) rfl rfl rfl body6_tys simpleTys6 body6_run rfl body6_post

theorem contract_7 : BodyContractSatisfied Captured.program 3 Captured.body_3
    Spec.budgetTryReserveContract :=
  contract_of_symRunPathsF (p := Captured.program) (defId := 3) (body := Captured.body_3)
    (c := Spec.budgetTryReserveContract) rfl rfl rfl body7_tys simpleTys7 body7_paths rfl body7_posts

theorem contract_8 : BodyContractSatisfied Captured.program 2 Captured.body_2
    Spec.budgetReleaseContract :=
  contract_of_symRunPathsF (p := Captured.program) (defId := 2) (body := Captured.body_2)
    (c := Spec.budgetReleaseContract) rfl rfl rfl body8_tys simpleTys8 body8_paths rfl body8_posts

theorem contract_11 : BodyContractSatisfied Captured.program 10 Captured.body_10
    Spec.seqTryAdmitContract :=
  contract_of_symRunPathsF (p := Captured.program) (defId := 10) (body := Captured.body_10)
    (c := Spec.seqTryAdmitContract) rfl rfl rfl body9_tys simpleTys9 body9_paths rfl body9_posts

theorem contract_12 : BodyContractSatisfied Captured.program 4 Captured.body_4
    Spec.choosePrefillChunkContract :=
  contract_of_symRunPathsF (p := Captured.program) (defId := 4) (body := Captured.body_4)
    (c := Spec.choosePrefillChunkContract) rfl rfl rfl body10_tys simpleTys10 body10_paths rfl body10_posts

theorem contract_kvQuota : BodyContractSatisfied Captured.program 7 Captured.body_7
    Spec.kvQuotaAdmitContract :=
  contract_of_symRun (p := Captured.program) (defId := 7) (body := Captured.body_7)
    (c := Spec.kvQuotaAdmitContract) rfl rfl rfl body9q_tys simpleTys9q body9_run rfl body9_post

theorem contract_kvEvict : BodyContractSatisfied Captured.program 6 Captured.body_6
    Spec.kvEvictAllowedContract :=
  contract_of_symRun (p := Captured.program) (defId := 6) (body := Captured.body_6)
    (c := Spec.kvEvictAllowedContract) rfl rfl rfl body10e_tys simpleTys10e body10e_run rfl body10e_post

theorem contract_rdmaSlot : BodyContractSatisfied Captured.program 14 Captured.body_14
    Spec.rdmaSlotContract :=
  contract_of_symRun (p := Captured.program) (defId := 14) (body := Captured.body_14)
    (c := Spec.rdmaSlotContract) rfl rfl rfl body13_tys simpleTys13 body13_run rfl body13_post

theorem contract_rdmaSeq : BodyContractSatisfied Captured.program 13 Captured.body_13
    Spec.rdmaSeqAdvanceContract :=
  contract_of_symRunPathsF (p := Captured.program) (defId := 13) (body := Captured.body_13)
    (c := Spec.rdmaSeqAdvanceContract) rfl rfl rfl body14_tys simpleTys14 body14_paths rfl body14_posts

theorem contract_rdmaTag : BodyContractSatisfied Captured.program 15 Captured.body_15
    Spec.rdmaTagContract :=
  contract_of_symRunPathsF (p := Captured.program) (defId := 15) (body := Captured.body_15)
    (c := Spec.rdmaTagContract) rfl rfl rfl body15_tys simpleTys15 body15_paths rfl body15_posts

theorem contract_rdmaCredit : BodyContractSatisfied Captured.program 12 Captured.body_12
    Spec.rdmaCreditContract :=
  contract_of_symRunPathsF (p := Captured.program) (defId := 12) (body := Captured.body_12)
    (c := Spec.rdmaCreditContract) rfl rfl rfl body16_tys simpleTys16 body16_paths rfl body16_posts

/-! ## Inhabitation witnesses for every contract entry -/

noncomputable def witnessVal : MirTy → Val
  | .int w s => .scalar ⟨w, s, BitVec.ofNat 128 0⟩
  | .bool => .bool false
  | _ => .unit

noncomputable def witnessArgs : List MirTy → List Val
  | [] => []
  | ty :: rest => witnessVal ty :: witnessArgs rest

theorem checkVal_witness_int (w : IntWidth) (s : Bool) :
    checkVal (.scalar ⟨w, s, BitVec.ofNat 128 0⟩) (.int w s) = true := by
  have h := checkVal_scalar_truncateBits w s (BitVec.ofNat 128 0)
  rwa [truncateBits_zero] at h

theorem checkVal_witness_bool :
    checkVal (.bool false) .bool = true :=
  checkVal_bool_iff.mpr ⟨false, rfl⟩

theorem checkArgsMatch_witness (tys : List MirTy) (hSimple : SimpleTys tys) :
    checkArgsMatch (witnessArgs tys) tys = true := by
  induction hSimple with
  | nil => rfl
  | int w s rest hRest ih =>
    dsimp only [witnessArgs, witnessVal]
    change (checkVal (.scalar ⟨w, s, BitVec.ofNat 128 0⟩) (.int w s) &&
      checkArgsMatch (witnessArgs rest) rest) = true
    rw [checkVal_witness_int, ih]
    rfl
  | bool rest hRest ih =>
    dsimp only [witnessArgs, witnessVal]
    change (checkVal (.bool false) .bool &&
      checkArgsMatch (witnessArgs rest) rest) = true
    rw [checkVal_witness_bool, ih]
    rfl

theorem valid_witness (body : Body) (tys : List MirTy)
    (hTys : (body.locals.drop 1).take body.argumentCount = tys)
    (hSimple : SimpleTys tys) :
    ValidEntryArgs body (witnessArgs tys) := by
  unfold ValidEntryArgs
  rw [hTys]
  exact checkArgsMatch_witness tys hSimple

theorem pre_0 : Spec.pageIdMakeContract.behaviorPre { args := witnessArgs tys0 } := by
  dsimp only [Spec.pageIdMakeContract, Spec.mkContract, Spec.args2U32, Spec.valU32,
    witnessArgs, witnessVal, tys0, Spec.tyU32]
  exact ⟨rfl, rfl⟩

theorem pre_1 : Spec.pageIdOwnerContract.behaviorPre { args := witnessArgs tys1 } := by
  dsimp only [Spec.pageIdOwnerContract, Spec.mkContract, Spec.args1U64, Spec.valU64,
    witnessArgs, witnessVal, tys1, Spec.tyU64]
  exact rfl

theorem pre_2 : Spec.pageAccessContract.behaviorPre { args := witnessArgs tys2 } := by
  dsimp only [Spec.pageAccessContract, Spec.mkContract, Spec.argsU32U64U32U64U64BB,
    Spec.valU32, Spec.valU64, Spec.valBool, witnessArgs, witnessVal, tys2,
    Spec.tyU32, Spec.tyU64, Spec.tyBool]
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem pre_3 : Spec.prefixMatchContract.behaviorPre { args := witnessArgs tys3 } := by
  dsimp only [Spec.prefixMatchContract, Spec.mkContract, Spec.argsU32U32U64U64BB,
    Spec.valU32, Spec.valU64, Spec.valBool, witnessArgs, witnessVal, tys3,
    Spec.tyU32, Spec.tyU64, Spec.tyBool]
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem pre_4 : Spec.armorDecisionContract.behaviorPre { args := witnessArgs tys4 } := by
  dsimp only [Spec.armorDecisionContract, Spec.mkContract, Spec.argsU32U32BB,
    Spec.valU32, Spec.valBool, witnessArgs, witnessVal, tys4,
    Spec.tyU32, Spec.tyBool]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem pre_5 : Spec.keyAdmitContract.behaviorPre { args := witnessArgs tys5 } := by
  dsimp only [Spec.keyAdmitContract, Spec.mkContract, Spec.args2Bool,
    Spec.valBool, witnessArgs, witnessVal, tys5, Spec.tyBool]
  exact ⟨rfl, rfl⟩

theorem pre_6 : Spec.dispatchGateContract.behaviorPre { args := witnessArgs tys6 } := by
  dsimp only [Spec.dispatchGateContract, Spec.mkContract, Spec.argsU32U32BB,
    Spec.valU32, Spec.valBool, witnessArgs, witnessVal, tys6,
    Spec.tyU32, Spec.tyBool]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem pre_7 : Spec.budgetTryReserveContract.behaviorPre { args := witnessArgs tys7 } := by
  dsimp only [Spec.budgetTryReserveContract, Spec.mkContract,
    Spec.args7U64U64U64U64U64U64U32, Spec.valU64, Spec.valU32,
    witnessArgs, witnessVal, tys7, Spec.tyU64, Spec.tyU32]
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem pre_8 : Spec.budgetReleaseContract.behaviorPre { args := witnessArgs tys8 } := by
  dsimp only [Spec.budgetReleaseContract, Spec.mkContract,
    Spec.args3U64U64U64U32, Spec.valU64, Spec.valU32,
    witnessArgs, witnessVal, tys8, Spec.tyU64, Spec.tyU32]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem pre_9 : Spec.seqTryAdmitContract.behaviorPre { args := witnessArgs tys9 } := by
  dsimp only [Spec.seqTryAdmitContract, Spec.mkContract, Spec.args3U32,
    Spec.valU32, witnessArgs, witnessVal, tys9, Spec.tyU32]
  exact ⟨rfl, rfl, rfl⟩

theorem pre_10 : Spec.choosePrefillChunkContract.behaviorPre { args := witnessArgs tys10 } := by
  dsimp only [Spec.choosePrefillChunkContract, Spec.mkContract, Spec.args4U32,
    Spec.valU32, witnessArgs, witnessVal, tys10, Spec.tyU32]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem pre_kvQuota : Spec.kvQuotaAdmitContract.behaviorPre { args := witnessArgs tys9q } := by
  dsimp only [Spec.kvQuotaAdmitContract, Spec.mkContract, Spec.args5U64,
    Spec.valU64, witnessArgs, witnessVal, tys9q, Spec.tyU64]
  exact ⟨rfl, rfl, rfl, rfl, rfl⟩

theorem pre_kvEvict : Spec.kvEvictAllowedContract.behaviorPre { args := witnessArgs tys10e } := by
  dsimp only [Spec.kvEvictAllowedContract, Spec.mkContract, Spec.args3Bool,
    Spec.valBool, witnessArgs, witnessVal, tys10e, Spec.tyBool]
  exact ⟨rfl, rfl, rfl⟩

theorem pre_rdmaSlot : Spec.rdmaSlotContract.behaviorPre { args := witnessArgs tys13 } := by
  dsimp only [Spec.rdmaSlotContract, Spec.mkContract, Spec.args2U32,
    Spec.valU32, witnessArgs, witnessVal, tys13, Spec.tyU32]
  exact ⟨rfl, rfl⟩

theorem pre_rdmaSeq : Spec.rdmaSeqAdvanceContract.behaviorPre { args := witnessArgs tys14 } := by
  dsimp only [Spec.rdmaSeqAdvanceContract, Spec.mkContract, Spec.args2U64B,
    Spec.valU64, Spec.valBool, witnessArgs, witnessVal, tys14, Spec.tyU64, Spec.tyBool]
  exact ⟨rfl, rfl, rfl⟩

theorem pre_rdmaTag : Spec.rdmaTagContract.behaviorPre { args := witnessArgs tys15 } := by
  dsimp only [Spec.rdmaTagContract, Spec.mkContract, Spec.args7Tag,
    Spec.valU32, Spec.valU64, Spec.valBool, witnessArgs, witnessVal, tys15,
    Spec.tyU32, Spec.tyU64, Spec.tyBool]
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem pre_rdmaCredit : Spec.rdmaCreditContract.behaviorPre { args := witnessArgs tys16 } := by
  dsimp only [Spec.rdmaCreditContract, Spec.mkContract, Spec.args8Credit,
    Spec.valU32, Spec.valU64, Spec.valBool, witnessArgs, witnessVal, tys16,
    Spec.tyU32, Spec.tyU64, Spec.tyBool]
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩


theorem contract_inhabited (body : Body) (tys : List MirTy) (contract : FnContract)
    (hTys : (body.locals.drop 1).take body.argumentCount = tys)
    (hSimple : SimpleTys tys) (hSafe : body.isUnsafe = false)
    (pre : contract.behaviorPre { args := witnessArgs tys }) :
    ContractPreInhabited body contract := by
  refine ⟨witnessArgs tys, valid_witness body tys hTys hSimple, ?_⟩
  dsimp only [FnContract.effectiveBehaviorPre, FnContract.effectiveSafetyPre]
  constructor
  · intro h
    rw [hSafe] at h
    cases h
  · exact pre

theorem entry_0_sat : bodySatisfiesContractEntry Captured.program Spec.entryPageIdMake := by
  unfold bodySatisfiesContractEntry Spec.entryPageIdMake
  refine ⟨23, Captured.body_23, rfl, ?_, ?_, contract_0, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_23 tys0 Spec.pageIdMakeContract body0_tys simpleTys0 rfl pre_0

theorem entry_1_sat : bodySatisfiesContractEntry Captured.program Spec.entryPageIdOwner := by
  unfold bodySatisfiesContractEntry Spec.entryPageIdOwner
  refine ⟨24, Captured.body_24, rfl, ?_, ?_, contract_1, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_24 tys1 Spec.pageIdOwnerContract body1_tys simpleTys1 rfl pre_1

theorem entry_2_sat : bodySatisfiesContractEntry Captured.program Spec.entryPageAccess := by
  unfold bodySatisfiesContractEntry Spec.entryPageAccess
  refine ⟨22, Captured.body_22, rfl, ?_, ?_, contract_2, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_22 tys2 Spec.pageAccessContract body2_tys simpleTys2 rfl pre_2

theorem entry_3_sat : bodySatisfiesContractEntry Captured.program Spec.entryPrefixMatch := by
  unfold bodySatisfiesContractEntry Spec.entryPrefixMatch
  refine ⟨25, Captured.body_25, rfl, ?_, ?_, contract_3, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_25 tys3 Spec.prefixMatchContract body3_tys simpleTys3 rfl pre_3

theorem entry_4_sat : bodySatisfiesContractEntry Captured.program Spec.entryArmorDecision := by
  unfold bodySatisfiesContractEntry Spec.entryArmorDecision
  refine ⟨19, Captured.body_19, rfl, ?_, ?_, contract_4, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_19 tys4 Spec.armorDecisionContract body4_tys simpleTys4 rfl pre_4

theorem entry_5_sat : bodySatisfiesContractEntry Captured.program Spec.entryKeyAdmit := by
  unfold bodySatisfiesContractEntry Spec.entryKeyAdmit
  refine ⟨1, Captured.body_1, rfl, ?_, ?_, contract_5, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_1 tys5 Spec.keyAdmitContract body5_tys simpleTys5 rfl pre_5

theorem entry_6_sat : bodySatisfiesContractEntry Captured.program Spec.entryDispatchGate := by
  unfold bodySatisfiesContractEntry Spec.entryDispatchGate
  refine ⟨0, Captured.body_0, rfl, ?_, ?_, contract_6, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_0 tys6 Spec.dispatchGateContract body6_tys simpleTys6 rfl pre_6

theorem entry_7_sat : bodySatisfiesContractEntry Captured.program Spec.entryBudgetTryReserve := by
  unfold bodySatisfiesContractEntry Spec.entryBudgetTryReserve
  refine ⟨3, Captured.body_3, rfl, ?_, ?_, contract_7, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_3 tys7 Spec.budgetTryReserveContract body7_tys simpleTys7 rfl pre_7

theorem entry_8_sat : bodySatisfiesContractEntry Captured.program Spec.entryBudgetRelease := by
  unfold bodySatisfiesContractEntry Spec.entryBudgetRelease
  refine ⟨2, Captured.body_2, rfl, ?_, ?_, contract_8, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_2 tys8 Spec.budgetReleaseContract body8_tys simpleTys8 rfl pre_8

theorem entry_9_sat : bodySatisfiesContractEntry Captured.program Spec.entrySeqTryAdmit := by
  unfold bodySatisfiesContractEntry Spec.entrySeqTryAdmit
  refine ⟨10, Captured.body_10, rfl, ?_, ?_, contract_11, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_10 tys9 Spec.seqTryAdmitContract body9_tys simpleTys9 rfl pre_9

theorem entry_10_sat : bodySatisfiesContractEntry Captured.program Spec.entryChoosePrefillChunk := by
  unfold bodySatisfiesContractEntry Spec.entryChoosePrefillChunk
  refine ⟨4, Captured.body_4, rfl, ?_, ?_, contract_12, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_4 tys10 Spec.choosePrefillChunkContract body10_tys simpleTys10 rfl pre_10

theorem entry_11_sat : bodySatisfiesContractEntry Captured.program Spec.entryRdmaSlot := by
  unfold bodySatisfiesContractEntry Spec.entryRdmaSlot
  refine ⟨14, Captured.body_14, rfl, ?_, ?_, contract_rdmaSlot, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_14 tys13 Spec.rdmaSlotContract body13_tys simpleTys13 rfl pre_rdmaSlot

theorem entry_12_sat : bodySatisfiesContractEntry Captured.program Spec.entryRdmaSeqAdvance := by
  unfold bodySatisfiesContractEntry Spec.entryRdmaSeqAdvance
  refine ⟨13, Captured.body_13, rfl, ?_, ?_, contract_rdmaSeq, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_13 tys14 Spec.rdmaSeqAdvanceContract body14_tys simpleTys14 rfl pre_rdmaSeq

theorem entry_13_sat : bodySatisfiesContractEntry Captured.program Spec.entryRdmaTag := by
  unfold bodySatisfiesContractEntry Spec.entryRdmaTag
  refine ⟨15, Captured.body_15, rfl, ?_, ?_, contract_rdmaTag, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_15 tys15 Spec.rdmaTagContract body15_tys simpleTys15 rfl pre_rdmaTag

theorem entry_14_sat : bodySatisfiesContractEntry Captured.program Spec.entryRdmaCredit := by
  unfold bodySatisfiesContractEntry Spec.entryRdmaCredit
  refine ⟨12, Captured.body_12, rfl, ?_, ?_, contract_rdmaCredit, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_12 tys16 Spec.rdmaCreditContract body16_tys simpleTys16 rfl pre_rdmaCredit

theorem entry_15_sat : bodySatisfiesContractEntry Captured.program Spec.entryKvQuotaAdmit := by
  unfold bodySatisfiesContractEntry Spec.entryKvQuotaAdmit
  refine ⟨7, Captured.body_7, rfl, ?_, ?_, contract_kvQuota, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_7 tys9q Spec.kvQuotaAdmitContract body9q_tys simpleTys9q rfl pre_kvQuota

theorem entry_16_sat : bodySatisfiesContractEntry Captured.program Spec.entryKvEvictAllowed := by
  unfold bodySatisfiesContractEntry Spec.entryKvEvictAllowed
  refine ⟨6, Captured.body_6, rfl, ?_, ?_, contract_kvEvict, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_6 tys10e Spec.kvEvictAllowedContract body10e_tys simpleTys10e rfl pre_kvEvict

section
set_option maxRecDepth 35000
set_option maxHeartbeats 2000000

/-! ## Scalar decisions over typed MIR arguments -/

noncomputable def v32 (i : Nat) : SymScalar := .var i .i32 false
noncomputable def v64 (i : Nat) : SymScalar := .var i .i64 false
noncomputable def lit32 (n : Nat) : SymScalar := .lit ⟨.i32, false, BitVec.ofNat 128 n⟩
noncomputable def lit64 (n : Nat) : SymScalar := .lit ⟨.i64, false, BitVec.ofNat 128 n⟩
noncomputable def out32 (n : Nat) : SymVal := .conc (.scalar ⟨.i32, false, BitVec.ofNat 128 n⟩)

theorem lt32Vars (e : SymEnv) (i j : Nat) :
    SymBool.eval e (.cmp .lt (v32 i) (v32 j)) = decide (envU32 e i < envU32 e j) :=
  symCmpLtU32_eval e _ _ (symVarU32_eval e i) (symVarU32_eval e j)
    (symVarU32_bits_lt e i) (symVarU32_bits_lt e j)

theorem ge32Vars (e : SymEnv) (i j : Nat) :
    SymBool.eval e (.cmp .ge (v32 i) (v32 j)) = decide (envU32 e i ≥ envU32 e j) :=
  symCmpGeU32_eval e _ _ (symVarU32_eval e i) (symVarU32_eval e j)
    (symVarU32_bits_lt e i) (symVarU32_bits_lt e j)

theorem eq32Vars (e : SymEnv) (i j : Nat) :
    SymBool.eval e (.cmp .eq (v32 i) (v32 j)) = decide (envU32 e i = envU32 e j) :=
  symCmpEq_u32_eval e _ _ (symVarU32_eval e i) (symVarU32_eval e j)
    (symVarU32_bits_lt e i) (symVarU32_bits_lt e j)

theorem eq64Vars (e : SymEnv) (i j : Nat) :
    SymBool.eval e (.cmp .eq (v64 i) (v64 j)) = decide (envU64 e i = envU64 e j) :=
  symCmpEq_u64_eval e _ _ (symVarU64_eval e i) (symVarU64_eval e j)
    (symVarU64_bits_lt e i) (symVarU64_bits_lt e j)

theorem eq64Zero (e : SymEnv) (i : Nat) :
    SymBool.eval e (.cmp .eq (v64 i) (lit64 0)) = decide (envU64 e i = 0) :=
  symCmpEq_u64_eval e _ _ (symVarU64_eval e i) (symLitI64U0_eval e)
    (symVarU64_bits_lt e i) (by decide)

theorem eq32Zero (e : SymEnv) (i : Nat) :
    SymBool.eval e (.cmp .eq (v32 i) (lit32 0)) = decide (envU32 e i = 0) :=
  evalCmpEqU32_var_ofNat e i _ (symLitI32U0_eval e) (by decide)

theorem eq32One (e : SymEnv) (i : Nat) :
    SymBool.eval e (.cmp .eq (v32 i) (lit32 1)) = decide (envU32 e i = 1) :=
  evalCmpEqU32_var_ofNat e i _ (symLitI32U1_eval e) (by decide)

theorem ne32Two (e : SymEnv) (i : Nat) :
    SymBool.eval e (.cmp .ne (v32 i) (lit32 2)) = !decide (envU32 e i = 2) :=
  symCmpNeU32_eval e _ _ (symVarU32_eval e i)
    (show SymScalar.eval e (lit32 2) = ⟨.i32, false, BitVec.ofNat 128 2⟩ from rfl)
    (symVarU32_bits_lt e i) (by decide)

theorem ne32Zero (e : SymEnv) (i : Nat) :
    SymBool.eval e (.cmp .ne (v32 i) (lit32 0)) = !decide (envU32 e i = 0) :=
  symCmpNeU32_eval e _ _ (symVarU32_eval e i) (symLitI32U0_eval e)
    (symVarU32_bits_lt e i) (by decide)

theorem readVar32 (e : SymEnv) (i : Nat) :
    Spec.outU32 ⟨SymVal.eval e (.scalar (v32 i)), ⟨[]⟩⟩ = some (envU32 e i) :=
  valU32_symVar e i

theorem readBool (e : SymEnv) (b : SymBool) :
    Spec.outBool ⟨SymVal.eval e (.bool b), ⟨[]⟩⟩ = some (SymBool.eval e b) := rfl

theorem readZero (e : SymEnv) : Spec.outU32 ⟨SymVal.eval e (out32 0), ⟨[]⟩⟩ = some 0 :=
  outU32_conc_of_lt (by decide)
theorem readOne (e : SymEnv) : Spec.outU32 ⟨SymVal.eval e (out32 1), ⟨[]⟩⟩ = some 1 :=
  outU32_conc_of_lt (by decide)
theorem readTwo (e : SymEnv) : Spec.outU32 ⟨SymVal.eval e (out32 2), ⟨[]⟩⟩ = some 2 :=
  outU32_conc_of_lt (by decide)

noncomputable def Makes (tys : List MirTy) (post : Query → Out → Prop)
    (paths : List (SymBool × SymVal)) : Prop :=
  ∀ res, res ∈ paths → ∀ e : SymEnv, res.1.eval e = true →
    post { args := (symTemplateFrom 0 tys).map (SymVal.eval e) } ⟨res.2.eval e, ⟨[]⟩⟩

theorem checkPaths {idx : Nat} {body : Body} {tys : List MirTy}
    {post : Query → Out → Prop} {paths : List (SymBool × SymVal)}
    (hb : Trusted.MirSemantics.getElem? Captured.program.bodies idx = some body)
    (ha : BodyStaticAdmitted Captured.program body = true) (hc : bodyHasAnyCall body = false)
    (ht : (body.locals.drop 1).take body.argumentCount = tys) (hs : SimpleTys tys)
    (runs : symRunPathsF body 140 (.lit true) (symEntry body (symTemplateFrom 0 tys)) = some paths)
    (good : Makes tys post paths) :
    BodyVerified Captured.program idx body (Spec.specs.safety body.identity) ∧
    BodyContractSatisfied Captured.program idx body (Spec.mkContract (fun _ => True) post) :=
  ⟨bodyVerified_of_symRunPathsF hb ha hc ht hs runs,
   contract_of_symRunPathsF hb ha hc ht hs runs rfl good⟩

def journalRestoreCountTys : List MirTy := [Spec.tyU32, Spec.tyU32]
theorem journalRestoreCountSimple : SimpleTys journalRestoreCountTys :=
  .int .i32 false _ (.int .i32 false _ (.nil))

noncomputable def journalRestoreCountPaths : List (SymBool × SymVal) :=
  [(SymBool.cmp .lt (v32 0) (v32 1), .scalar (v32 0)),
   ((SymBool.cmp .lt (v32 0) (v32 1)).not, .scalar (v32 1))]

theorem journalRestoreCountReturns : Makes journalRestoreCountTys Spec.journalRestoreCountPost journalRestoreCountPaths := by
  intro res hm e
  have args : (symTemplateFrom 0 journalRestoreCountTys).map (SymVal.eval e) =
      [Val.scalar (SymScalar.eval e (.var 0 .i32 false)),
       Val.scalar (SymScalar.eval e (.var 1 .i32 false))] := rfl
  simp only [Spec.journalRestoreCountPost, args, valU32_symVar]
  simp only [journalRestoreCountPaths, List.mem_cons, List.not_mem_nil, or_false] at hm
  rcases hm with rfl | rfl
  all_goals
    simp only [symBool_not_eval, lt32Vars, readVar32, Bool.not_eq_true', decide_eq_true_eq,
      decide_eq_false_iff_not]
    omega

theorem journalRestoreCountChecked :
    BodyVerified Captured.program 16 Captured.body_16 (Spec.specs.safety Captured.body_16.identity) ∧
    BodyContractSatisfied Captured.program 16 Captured.body_16 Spec.entryJournalRestoreCount.contract := by
  exact checkPaths (tys := journalRestoreCountTys) (post := Spec.journalRestoreCountPost)
    (paths := journalRestoreCountPaths) rfl rfl rfl rfl journalRestoreCountSimple rfl journalRestoreCountReturns

def specValidRowsTys : List MirTy := [Spec.tyU32, Spec.tyU32]
theorem specValidRowsSimple : SimpleTys specValidRowsTys :=
  .int .i32 false _ (.int .i32 false _ (.nil))

noncomputable def specValidRowsPaths : List (SymBool × SymVal) :=
  [(SymBool.bin .bitAnd (SymBool.cmp .ge (v32 1) (v32 0)).not (SymBool.cmp .eq (v32 1) (lit32 0)), out32 1),
   (SymBool.bin .bitAnd (SymBool.cmp .ge (v32 1) (v32 0)).not (SymBool.cmp .eq (v32 1) (lit32 0)).not, .scalar (v32 1)),
   (SymBool.cmp .ge (v32 1) (v32 0), .scalar (v32 0))]

theorem specValidRowsReturns : Makes specValidRowsTys Spec.specValidRowsPost specValidRowsPaths := by
  intro res hm e
  have args : (symTemplateFrom 0 specValidRowsTys).map (SymVal.eval e) =
      [Val.scalar (SymScalar.eval e (.var 0 .i32 false)),
       Val.scalar (SymScalar.eval e (.var 1 .i32 false))] := rfl
  simp only [Spec.specValidRowsPost, args, valU32_symVar]
  simp only [specValidRowsPaths, List.mem_cons, List.not_mem_nil, or_false] at hm
  rcases hm with rfl | rfl | rfl
  all_goals
    simp only [symBool_bitAnd_eval, symBool_not_eval, ge32Vars, eq32Zero, readVar32, readOne,
      Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq, decide_eq_false_iff_not]
    omega

theorem specValidRowsChecked :
    BodyVerified Captured.program 18 Captured.body_18 (Spec.specs.safety Captured.body_18.identity) ∧
    BodyContractSatisfied Captured.program 18 Captured.body_18 Spec.entrySpecValidRows.contract := by
  exact checkPaths (tys := specValidRowsTys) (post := Spec.specValidRowsPost)
    (paths := specValidRowsPaths) rfl rfl rfl rfl specValidRowsSimple rfl specValidRowsReturns

def prefillReserveFloorTys : List MirTy := [Spec.tyU32, Spec.tyU32, Spec.tyU32]
theorem prefillReserveFloorSimple : SimpleTys prefillReserveFloorTys :=
  .int .i32 false _ (.int .i32 false _ (.int .i32 false _ (.nil)))

noncomputable def prefillReserveFloorPaths : List (SymBool × SymVal) :=
  [(SymBool.bin .bitAnd (SymBool.cmp .lt (v32 0) (v32 1)) (SymBool.cmp .lt (v32 0) (v32 2)), .scalar (v32 0)),
   (SymBool.bin .bitAnd (SymBool.cmp .lt (v32 0) (v32 1)) (SymBool.cmp .lt (v32 0) (v32 2)).not, .scalar (v32 2)),
   (SymBool.bin .bitAnd (SymBool.cmp .lt (v32 0) (v32 1)).not (SymBool.cmp .lt (v32 1) (v32 2)), .scalar (v32 1)),
   (SymBool.bin .bitAnd (SymBool.cmp .lt (v32 0) (v32 1)).not (SymBool.cmp .lt (v32 1) (v32 2)).not, .scalar (v32 2))]

theorem prefillReserveFloorReturns : Makes prefillReserveFloorTys Spec.prefillReserveFloorPost prefillReserveFloorPaths := by
  intro res hm e
  have args : (symTemplateFrom 0 prefillReserveFloorTys).map (SymVal.eval e) =
      [Val.scalar (SymScalar.eval e (.var 0 .i32 false)),
       Val.scalar (SymScalar.eval e (.var 1 .i32 false)),
       Val.scalar (SymScalar.eval e (.var 2 .i32 false))] := rfl
  simp only [Spec.prefillReserveFloorPost, args, valU32_symVar]
  simp only [prefillReserveFloorPaths, List.mem_cons, List.not_mem_nil, or_false] at hm
  rcases hm with rfl | rfl | rfl | rfl
  all_goals
    simp only [symBool_bitAnd_eval, symBool_not_eval, lt32Vars, readVar32, Bool.and_eq_true,
      Bool.not_eq_true', decide_eq_true_eq, decide_eq_false_iff_not]
    omega

theorem prefillReserveFloorChecked :
    BodyVerified Captured.program 9 Captured.body_9 (Spec.specs.safety Captured.body_9.identity) ∧
    BodyContractSatisfied Captured.program 9 Captured.body_9 Spec.entryPrefillReserveFloor.contract := by
  exact checkPaths (tys := prefillReserveFloorTys) (post := Spec.prefillReserveFloorPost)
    (paths := prefillReserveFloorPaths) rfl rfl rfl rfl prefillReserveFloorSimple rfl prefillReserveFloorReturns

def armorFinalDecisionTys : List MirTy := [Spec.tyU32, Spec.tyBool, Spec.tyU32, Spec.tyU32]
theorem armorFinalDecisionSimple : SimpleTys armorFinalDecisionTys :=
  .int .i32 false _ (.bool _ (.int .i32 false _ (.int .i32 false _ (.nil))))

noncomputable def armorFinalDecisionPaths : List (SymBool × SymVal) :=
  let optedOut := SymBool.cmp .eq (v32 0) (lit32 1)
  let unknown := SymBool.cmp .ne (v32 0) (lit32 2)
  let enforce := SymBool.bin .bitAnd optedOut.not unknown.not
  let check := SymBool.bin .bitAnd enforce (.var 1)
  let failed := SymBool.cmp .ne (v32 3) (lit32 0)
  let success := SymBool.bin .bitAnd check failed.not
  let allowed := SymBool.cmp .eq (v32 2) (lit32 0)
  [(.bin .bitAnd success allowed, out32 1),
   (.bin .bitAnd success allowed.not, out32 0),
   (.bin .bitAnd check failed, out32 2),
   (.bin .bitAnd enforce (SymBool.var 1).not, out32 1),
   (.bin .bitAnd optedOut.not unknown, out32 0),
   (optedOut, out32 1)]

theorem armorFinalDecisionReturns : Makes armorFinalDecisionTys Spec.armorFinalDecisionPost armorFinalDecisionPaths := by
  intro res hm e
  have args : (symTemplateFrom 0 armorFinalDecisionTys).map (SymVal.eval e) =
      [Val.scalar (SymScalar.eval e (.var 0 .i32 false)),
       Val.bool (SymBool.eval e (.var 1)),
       Val.scalar (SymScalar.eval e (.var 2 .i32 false)),
       Val.scalar (SymScalar.eval e (.var 3 .i32 false))] := rfl
  simp only [Spec.armorFinalDecisionPost, args, valU32_symVar, valBool_symVar]
  simp only [armorFinalDecisionPaths, List.mem_cons, List.not_mem_nil, or_false] at hm
  rcases hm with rfl | rfl | rfl | rfl | rfl | rfl
  all_goals
    simp only [symBool_bitAnd_eval, symBool_not_eval, eq32One, ne32Two, ne32Zero, eq32Zero,
      symVarBool_eval, readZero, readOne, readTwo, Bool.and_eq_true, Bool.not_eq_true',
      Bool.not_eq_false', decide_eq_true_eq, decide_eq_false_iff_not, and_assoc]
    cases hb : envBool e 1 <;> simp <;> omega

theorem armorFinalDecisionChecked :
    BodyVerified Captured.program 20 Captured.body_20 (Spec.specs.safety Captured.body_20.identity) ∧
    BodyContractSatisfied Captured.program 20 Captured.body_20 Spec.entryArmorFinalDecision.contract := by
  exact checkPaths (tys := armorFinalDecisionTys) (post := Spec.armorFinalDecisionPost)
    (paths := armorFinalDecisionPaths) rfl rfl rfl rfl armorFinalDecisionSimple rfl armorFinalDecisionReturns

def cacheEntryAdmitTys : List MirTy :=
  [Spec.tyU32, Spec.tyU32, Spec.tyU64, Spec.tyU64, Spec.tyBool,
   Spec.tyBool, Spec.tyBool, Spec.tyBool, Spec.tyBool, Spec.tyBool]
theorem cacheEntryAdmitSimple : SimpleTys cacheEntryAdmitTys :=
  .int .i32 false _ (.int .i32 false _ (.int .i64 false _ (.int .i64 false _
    (.bool _ (.bool _ (.bool _ (.bool _ (.bool _ (.bool _ (.nil))))))))))

noncomputable def cacheEntryAdmitPaths : List (SymBool × SymVal) :=
  let identity := SymBool.bin .bitAnd (.cmp .eq (v32 0) (v32 1)) (.cmp .eq (v64 2) (v64 3))
  let tokens := SymBool.bin .bitAnd (.bin .bitAnd identity (.var 4)) (.var 5)
  let content := SymBool.bin .bitAnd (.bin .bitAnd tokens (.var 6)) (.var 7)
  let admit := SymBool.bin .bitAnd (.bin .bitAnd content (SymBool.var 8).not) (SymBool.var 9).not
  [(.lit true, .bool admit)]

theorem cacheEntryAdmitReturns : Makes cacheEntryAdmitTys Spec.cacheEntryAdmitPost cacheEntryAdmitPaths := by
  intro res hm e
  have args : (symTemplateFrom 0 cacheEntryAdmitTys).map (SymVal.eval e) =
      [Val.scalar (SymScalar.eval e (.var 0 .i32 false)),
       Val.scalar (SymScalar.eval e (.var 1 .i32 false)),
       Val.scalar (SymScalar.eval e (.var 2 .i64 false)),
       Val.scalar (SymScalar.eval e (.var 3 .i64 false)),
       Val.bool (SymBool.eval e (.var 4)),
       Val.bool (SymBool.eval e (.var 5)),
       Val.bool (SymBool.eval e (.var 6)),
       Val.bool (SymBool.eval e (.var 7)),
       Val.bool (SymBool.eval e (.var 8)),
       Val.bool (SymBool.eval e (.var 9))] := rfl
  simp only [Spec.cacheEntryAdmitPost, args, valU32_symVar, valU64_symVar, valBool_symVar]
  simp only [cacheEntryAdmitPaths, List.mem_cons, List.not_mem_nil, or_false] at hm
  rcases hm with rfl
  all_goals
    simp only [symBool_bitAnd_eval, symBool_not_eval, eq32Vars, eq64Vars, symVarBool_eval, readBool,
      Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq, and_assoc]
    intro _
    trivial

theorem cacheEntryAdmitChecked :
    BodyVerified Captured.program 21 Captured.body_21 (Spec.specs.safety Captured.body_21.identity) ∧
    BodyContractSatisfied Captured.program 21 Captured.body_21 Spec.entryCacheEntryAdmit.contract := by
  exact checkPaths (tys := cacheEntryAdmitTys) (post := Spec.cacheEntryAdmitPost)
    (paths := cacheEntryAdmitPaths) rfl rfl rfl rfl cacheEntryAdmitSimple rfl cacheEntryAdmitReturns

def purgeFenceBlocksTys : List MirTy := [Spec.tyBool, Spec.tyBool]
theorem purgeFenceBlocksSimple : SimpleTys purgeFenceBlocksTys :=
  .bool _ (.bool _ (.nil))

noncomputable def purgeFenceBlocksPaths : List (SymBool × SymVal) :=
  [(.lit true, .bool (SymBool.bin .bitOr (SymBool.var 0) (SymBool.var 1)))]

theorem purgeFenceBlocksReturns : Makes purgeFenceBlocksTys Spec.purgeFenceBlocksPost purgeFenceBlocksPaths := by
  intro res hm e
  have args : (symTemplateFrom 0 purgeFenceBlocksTys).map (SymVal.eval e) =
      [Val.bool (SymBool.eval e (.var 0)),
       Val.bool (SymBool.eval e (.var 1))] := rfl
  simp only [Spec.purgeFenceBlocksPost, args, valBool_symVar]
  simp only [purgeFenceBlocksPaths, List.mem_cons, List.not_mem_nil, or_false] at hm
  rcases hm with rfl
  all_goals
    simp only [symBool_bitOr_eval, symVarBool_eval, readBool, Bool.or_eq_true]
    intro _
    trivial

theorem purgeFenceBlocksChecked :
    BodyVerified Captured.program 26 Captured.body_26 (Spec.specs.safety Captured.body_26.identity) ∧
    BodyContractSatisfied Captured.program 26 Captured.body_26 Spec.entryPurgeFenceBlocks.contract := by
  exact checkPaths (tys := purgeFenceBlocksTys) (post := Spec.purgeFenceBlocksPost)
    (paths := purgeFenceBlocksPaths) rfl rfl rfl rfl purgeFenceBlocksSimple rfl purgeFenceBlocksReturns

def purgeReclaimCompleteTys : List MirTy := [Spec.tyU64, Spec.tyU64, Spec.tyU64]
theorem purgeReclaimCompleteSimple : SimpleTys purgeReclaimCompleteTys :=
  .int .i64 false _ (.int .i64 false _ (.int .i64 false _ (.nil)))

noncomputable def purgeReclaimCompletePaths : List (SymBool × SymVal) :=
  let empty := fun i => SymBool.cmp .eq (v64 i) (lit64 0)
  [(.lit true, .bool (.bin .bitAnd (.bin .bitAnd (empty 0) (empty 1)) (empty 2)))]

theorem purgeReclaimCompleteReturns :
    Makes purgeReclaimCompleteTys Spec.purgeReclaimCompletePost purgeReclaimCompletePaths := by
  intro res hm e
  have args : (symTemplateFrom 0 purgeReclaimCompleteTys).map (SymVal.eval e) =
      [Val.scalar (SymScalar.eval e (.var 0 .i64 false)),
       Val.scalar (SymScalar.eval e (.var 1 .i64 false)),
       Val.scalar (SymScalar.eval e (.var 2 .i64 false))] := rfl
  simp only [Spec.purgeReclaimCompletePost, args, valU64_symVar]
  simp only [purgeReclaimCompletePaths, List.mem_cons, List.not_mem_nil, or_false] at hm
  rcases hm with rfl
  all_goals
    simp only [symBool_bitAnd_eval, eq64Zero, readBool, Bool.and_eq_true, decide_eq_true_eq,
      and_assoc]
    intro _
    trivial

theorem purgeReclaimCompleteChecked :
    BodyVerified Captured.program 27 Captured.body_27 (Spec.specs.safety Captured.body_27.identity) ∧
    BodyContractSatisfied Captured.program 27 Captured.body_27 Spec.entryPurgeReclaimComplete.contract := by
  exact checkPaths (tys := purgeReclaimCompleteTys) (post := Spec.purgeReclaimCompletePost)
    (paths := purgeReclaimCompletePaths) rfl rfl rfl rfl purgeReclaimCompleteSimple rfl purgeReclaimCompleteReturns

/-! ## Saturating token leads and lossless narrowing -/

def Reads64 (e : SymEnv) (x : SymScalar) (n : Nat) : Prop :=
  ∃ b : BitVec 128, x.eval e = ⟨.i64, false, b⟩ ∧ b.toNat = n ∧ n < Nat.pow 2 64

theorem read64 (e : SymEnv) (i : Nat) : Reads64 e (v64 i) (envU64 e i) :=
  ⟨_, symVarU64_eval e i, rfl, envU64_lt e i⟩

theorem read64Lit (e : SymEnv) (n : Nat) (h : n < Nat.pow 2 64) : Reads64 e (lit64 n) n := by
  refine ⟨BitVec.ofNat 128 n, ?_, ofNat64_toNat _ h, h⟩
  dsimp only [lit64, SymScalar.eval]
  rw [truncateBitsComp_eq, truncateBits_of_toNat_lt (ofNat64_lt64 n h)]

theorem widen (e : SymEnv) (i : Nat) : Reads64 e (.cast .i64 false (v32 i)) (envU32 e i) :=
  ⟨_, symCastU32U64_eval e i, ofNat64_toNat _ (u32_lt_pow64 e i), u32_lt_pow64 e i⟩

section
variable {e : SymEnv} {x y : SymScalar} {a b : Nat}

theorem Reads64.bound (h : Reads64 e x a) : a < Nat.pow 2 64 := by
  obtain ⟨_, _, _, h⟩ := h
  exact h

theorem Reads64.sub (ha : Reads64 e x a) (hb : Reads64 e y b) (le : b ≤ a) :
    Reads64 e (.binOp .sub x y) (a - b) := by
  obtain ⟨u, hu, rfl, au⟩ := ha
  obtain ⟨v, hv, rfl, bv⟩ := hb
  have h := symSub_unsigned_eval e .i64 x y hu hv au bv
  rw [u64SubMod _ _ au bv le] at h
  exact ⟨_, h, ofNat64_toNat _ (by omega), by omega⟩

theorem Reads64.add (ha : Reads64 e x a) (hb : Reads64 e y b) (lt : a + b < Nat.pow 2 64) :
    Reads64 e (.binOp .add x y) (a + b) := by
  obtain ⟨u, hu, rfl, au⟩ := ha
  obtain ⟨v, hv, rfl, bv⟩ := hb
  have h := symAdd_unsigned_eval e .i64 x y hu hv au bv
  rw [show Nat.mod (u.toNat + v.toNat) (intWidthModulus .i64) = _ from Nat.mod_eq_of_lt lt] at h
  exact ⟨_, h, ofNat64_toNat _ lt, lt⟩

theorem Reads64.gt (ha : Reads64 e x a) (hb : Reads64 e y b) :
    SymBool.eval e (.cmp .gt x y) = decide (a > b) := by
  obtain ⟨_, hu, rfl, au⟩ := ha
  obtain ⟨_, hv, rfl, bv⟩ := hb
  exact symCmpGtU64_eval e _ _ hu hv au bv

theorem Reads64.ge (ha : Reads64 e x a) (hb : Reads64 e y b) :
    SymBool.eval e (.cmp .ge x y) = decide (a ≥ b) := by
  obtain ⟨_, hu, rfl, au⟩ := ha
  obtain ⟨_, hv, rfl, bv⟩ := hb
  exact symCmpGeU64_eval e _ _ hu hv au bv

theorem Reads64.lt (ha : Reads64 e x a) (hb : Reads64 e y b) :
    SymBool.eval e (.cmp .lt x y) = decide (a < b) := by
  obtain ⟨_, hu, rfl, au⟩ := ha
  obtain ⟨_, hv, rfl, bv⟩ := hb
  exact symCmpLtU64_eval e _ _ hu hv au bv

theorem Reads64.narrow (ha : Reads64 e x a) (lt : a < Nat.pow 2 32) :
    Spec.outU32 ⟨SymVal.eval e (.scalar (.cast .i32 false x)), ⟨[]⟩⟩ = some a := by
  obtain ⟨u, hu, rfl, au⟩ := ha
  have h := symCast_unsigned_eval e .i32 false .i64 x hu
  rw [show Nat.mod u.toNat (intWidthModulus .i64) = _ from Nat.mod_eq_of_lt au,
      show Nat.mod u.toNat (intWidthModulus .i32) = _ from Nat.mod_eq_of_lt lt] at h
  change Spec.outU32 ⟨Val.scalar (SymScalar.eval e _), ⟨[]⟩⟩ = _
  rw [h]
  exact outU32_conc_of_lt lt

end

def fairnessLeadAllowTys : List MirTy := [Spec.tyU64, Spec.tyU64, Spec.tyU64, Spec.tyU32]
theorem fairnessLeadAllowSimple : SimpleTys fairnessLeadAllowTys :=
  .int .i64 false _ (.int .i64 false _ (.int .i64 false _ (.int .i32 false _ (.nil))))

noncomputable def ahead : SymBool := .cmp .gt (v64 0) (v64 1)
noncomputable def lead : SymScalar := .binOp .sub (v64 0) (v64 1)
noncomputable def atCap (l : SymScalar) : SymBool := .cmp .ge l (v64 2)
noncomputable def room (l : SymScalar) : SymScalar := .binOp .sub (v64 2) l
noncomputable def limited (l : SymScalar) : SymBool :=
  .cmp .lt (room l) (.cast .i64 false (v32 3))
noncomputable def allowance (l : SymScalar) : SymVal := .scalar (.cast .i32 false (room l))

noncomputable def fairnessPaths : List (SymBool × SymVal) :=
  let z := lit64 0
  let active := SymBool.bin .bitAnd ahead (atCap lead).not
  let behind := SymBool.bin .bitAnd ahead.not (atCap z).not
  [(.bin .bitAnd active (limited lead), allowance lead),
   (.bin .bitAnd active (limited lead).not, .scalar (v32 3)),
   (.bin .bitAnd behind (limited z), allowance z),
   (.bin .bitAnd behind (limited z).not, .scalar (v32 3)),
   (.bin .bitAnd ahead (atCap lead), out32 0),
   (.bin .bitAnd ahead.not (atCap z), out32 0)]

theorem fairnessReturns : Makes fairnessLeadAllowTys Spec.fairnessLeadAllowPost fairnessPaths := by
  intro res hm e
  have args : (symTemplateFrom 0 fairnessLeadAllowTys).map (SymVal.eval e) =
      [Val.scalar (SymScalar.eval e (.var 0 .i64 false)),
       Val.scalar (SymScalar.eval e (.var 1 .i64 false)),
       Val.scalar (SymScalar.eval e (.var 2 .i64 false)),
       Val.scalar (SymScalar.eval e (.var 3 .i32 false))] := rfl
  simp only [Spec.fairnessLeadAllowPost, args, valU64_symVar, valU32_symVar]
  have huser := read64 e 0
  have hmin := read64 e 1
  have hcap := read64 e 2
  have hoff := envU32_lt e 3
  simp only [fairnessPaths, List.mem_cons, List.not_mem_nil, or_false] at hm
  rcases hm with rfl | rfl | rfl | rfl | rfl | rfl
  all_goals
    intro h
    simp only [symBool_bitAnd_eval, symBool_not_eval, ahead, huser.gt hmin, Bool.and_eq_true,
      Bool.not_eq_true', decide_eq_true_eq, decide_eq_false_iff_not] at h
    first
    | have hl : Reads64 e lead (envU64 e 0 - envU64 e 1) := huser.sub hmin (by omega)
      rw [show (atCap lead).eval e = _ from hl.ge hcap] at h
    | have hl := read64Lit e 0 (by decide)
      rw [show (atCap (lit64 0)).eval e = _ from hl.ge hcap] at h
    simp only [decide_eq_true_eq, decide_eq_false_iff_not] at h
    first
    | rw [readZero]; dsimp only; omega
    | have hr := hcap.sub hl (by omega)
      unfold limited room at h
      rw [hr.lt (widen e 3)] at h
      simp only [decide_eq_true_eq, decide_eq_false_iff_not] at h
      first
      | rw [readVar32]
      | unfold allowance room
        rw [hr.narrow (by omega)]
      dsimp only
      omega

theorem fairnessLeadAllowChecked :
    BodyVerified Captured.program 5 Captured.body_5 (Spec.specs.safety Captured.body_5.identity) ∧
    BodyContractSatisfied Captured.program 5 Captured.body_5 Spec.entryFairnessLeadAllow.contract := by
  exact checkPaths (tys := fairnessLeadAllowTys) (post := Spec.fairnessLeadAllowPost)
    (paths := fairnessPaths) rfl rfl rfl rfl fairnessLeadAllowSimple rfl fairnessReturns

/-! ## Division in Profile v1
The symbolic executor stops at div-by-zero assertions. Prove both the
assertion and the unsigned division directly against the MIR step semantics,
then resume symbolic execution with the exact quotient in variable 5. -/

noncomputable def withQuotient (e : SymEnv) (q : Nat) : SymEnv :=
  fun i => if i = 5 then .scalar ⟨.i64, false, BitVec.ofNat 128 q⟩ else e i

theorem quotientValue (e : SymEnv) {q : Nat} (h : q < Nat.pow 2 64) :
    envU64 (withQuotient e q) 5 = q := by
  change (truncateBits .i64 (BitVec.ofNat 128 q)).toNat = q
  rw [truncateBits_i64_ofNat_lt h, ofNat64_toNat _ h]

theorem divUnsigned {e : SymEnv} {x y z : SymScalar} {a b : Nat}
    (ha : Reads64 e x a) (hb : Reads64 e y b) (pos : 0 < b)
    (hq : Reads64 e z (a / b)) :
    evalBinOp .div (.scalar (x.eval e)) (.scalar (y.eval e)) = .ok (.scalar (z.eval e)) := by
  obtain ⟨u, hu, rfl, au⟩ := ha
  obtain ⟨v, hv, rfl, bv⟩ := hb
  obtain ⟨w, hw, eq, cw⟩ := hq
  rw [hu, hv, hw]
  change evalArithOp .div .i64 false (decodeScalar _) (decodeScalar _) = _
  rw [decodeScalar_unsigned_of_lt au, decodeScalar_unsigned_of_lt bv]
  have nz : (Int.ofNat v.toNat == 0) = false := by
    change (Int.ofNat v.toNat == Int.ofNat 0) = false
    rw [int_ofNat_beq_decide]
    exact decide_eq_false (by omega)
  dsimp only [evalArithOp]
  rw [nz]
  have hbits : truncateBits .i64 (Trusted.MirSemantics.bvOfInt 128 (.ofNat (u.toNat / v.toNat))) = w := by
    apply bitVec_eq_of_toNat_eq
    rw [truncateBits_bvOfInt_ofNat_toNat, eq]
    exact Nat.mod_eq_of_lt cw
  simp only [BinOp.isUnchecked, BinOp.isOverflowing, Bool.and_false, Bool.false_and,
    truncateScalar_unsigned_eq]
  change Except.ok (Val.scalar ⟨.i64, false,
    truncateBits .i64 (Trusted.MirSemantics.bvOfInt 128 (.ofNat (u.toNat / v.toNat)))⟩) = _
  rw [hbits]

noncomputable def Finishes (b : Body) (s : State) (post : Val → Prop) : Prop :=
  ∃ v, Executes b s v ∧ post v

theorem advance {b : Body} {s t : SymState} {k : Nat} {e : SymEnv} {post : Val → Prop}
    (steps : symRunSteps b k s = .step t) (done : Finishes b (t.toState e) post) :
    Finishes b (s.toState e) post := by
  obtain ⟨v, hv, hp⟩ := done
  obtain ⟨n, hn⟩ := executes_iff_wpState.mp hv
  exact ⟨v, run_executes (symRunSteps_step_runsFrom steps e hn), hp⟩

theorem branch {b : Body} {s t f : SymState} {c : SymBool} {e : SymEnv} {post : Val → Prop}
    (step : symStepBranched b (.lit true) s = .next [(c.not, f), (c, t)])
    (no : c.eval e = false → Finishes b (f.toState e) post)
    (yes : c.eval e = true → Finishes b (t.toState e) post) :
    Finishes b (s.toState e) post := by
  obtain ⟨p, hp, he, hs⟩ := (symStepBranched_sound (body := b) (s := s)
    (pc := .lit true) rfl e rfl).2 _ step
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
  rcases hp with rfl | rfl
  · simp only [symBool_not_eval, Bool.not_eq_true'] at he
    obtain ⟨v, hv, h⟩ := no he
    exact ⟨v, .next hs hv, h⟩
  · obtain ⟨v, hv, h⟩ := yes he
    exact ⟨v, .next hs hv, h⟩

noncomputable def switched (b : Body) (s : SymState) (yes : Bool) : SymState :=
  match symStepBranched b (.lit true) s with
  | .next [(_, f), (_, t)] => if yes then t else f
  | _ => s

noncomputable def afterSteps (b : Body) (k : Nat) (s : SymState) : SymState :=
  match symRunSteps b k s with
  | .step t => t
  | _ => s

noncomputable def clear (s : SymState) (i : Nat) : SymState :=
  { s with slots := (compSetElem? s.slots i (.immediate none)).getD [] }

noncomputable def pass (s : SymState) (i target : Nat) : SymState :=
  { clear s i with block := target, stmt := 0 }

noncomputable def divided (s : SymState) (dest x y : Nat) : SymState :=
  let slots := (clear (clear s x) y).slots
  { s with
    stmt := s.stmt + 1
    slots := (compSetElem? slots dest (.immediate (some (.scalar (v64 5))))).getD [] }

theorem stepDone {b : Body} {s t : SymState} {e : SymEnv} {post : Val → Prop}
    (step : evalStep (bodyProg b) 0 (s.toState e) = .step (t.toState e))
    (done : Finishes b (t.toState e) post) : Finishes b (s.toState e) post := by
  obtain ⟨v, hv, hp⟩ := done
  exact ⟨v, .next step hv, hp⟩

theorem checkedDiv {b : Body} {s : SymState} {e : SymEnv} {post : Val → Prop}
    (dest x y : Nat) (a b' : SymScalar)
    (op : evalBinOp .div (.scalar (a.eval e)) (.scalar (b'.eval e)) =
      .ok (.scalar ((v64 5).eval e)))
    (step : evalStep (bodyProg b) 0 (s.toState e) =
      evalStatement b (s.toFrame e) entryMemory ⟨[]⟩
        (.assign ⟨dest, []⟩ (.binaryOp .div (.move ⟨x, []⟩) (.move ⟨y, []⟩))))
    (ty : Trusted.MirSemantics.getElem? b.locals dest = some (.int .i64 false))
    (left : evalPrimitiveOperand b.locals (s.toFrame e).locals entryMemory (.move ⟨x, []⟩) =
      .ok (.scalar (a.eval e), ((clear s x).toFrame e).locals, entryMemory))
    (right : evalPrimitiveOperand b.locals ((clear s x).toFrame e).locals entryMemory (.move ⟨y, []⟩) =
      .ok (.scalar (b'.eval e), ((clear (clear s x) y).toFrame e).locals, entryMemory))
    (store : Trusted.MirSemantics.getElem? ((clear (clear s x) y).toFrame e).locals dest =
      some (.immediate none))
    (update : Trusted.MirSemantics.setElem? ((clear (clear s x) y).toFrame e).locals dest
        (.immediate (some (.scalar ((v64 5).eval e)))) =
      some (((divided s dest x y).toFrame e).locals))
    (done : Finishes b ((divided s dest x y).toState e) post) :
    Finishes b (s.toState e) post := by
  refine stepDone ?_ done
  rw [step]
  dsimp only [evalStatement, List.isEmpty, Bool.not_true]
  rw [ite_prop_false (by decide), ty]
  dsimp only [evalRvalue]
  rw [left]
  dsimp only
  rw [right]
  dsimp only
  rw [op]
  dsimp only [writePlace]
  have chk : checkVal (.scalar ((v64 5).eval e)) (.int .i64 false) = true :=
    checkVal_of_symValCheckTy (v := .scalar (v64 5)) (dstTy := .int .i64 false) rfl e
  rw [chk, Bool.not_true, ite_prop_false (by decide), store, update]
  rfl

theorem passAssert {b : Body} {s : SymState} {e : SymEnv} {post : Val → Prop}
    (test target : Nat)
    (step : evalStep (bodyProg b) 0 (s.toState e) =
      evalTerminator b
        { statements := [], cleanup := false, terminator := .assert (.move ⟨test, []⟩) false .divByZero target .continue_ }
        (s.toFrame e) entryMemory ⟨[]⟩)
    (ok : evalPrimitiveOperand b.locals (s.toFrame e).locals entryMemory (.move ⟨test, []⟩) =
      .ok (.bool false, ((clear s test).toFrame e).locals, entryMemory))
    (done : Finishes b ((pass s test target).toState e) post) :
    Finishes b (s.toState e) post := by
  refine stepDone ?_ done
  rw [step]
  dsimp only [evalTerminator]
  rw [ok]
  rfl

theorem checkExecution {idx : Nat} {body : Body} {tys : List MirTy}
    {post : Query → Out → Prop}
    (hb : Trusted.MirSemantics.getElem? Captured.program.bodies idx = some body)
    (ha : BodyStaticAdmitted Captured.program body = true) (hc : bodyHasAnyCall body = false)
    (ht : (body.locals.drop 1).take body.argumentCount = tys) (hs : SimpleTys tys)
    (run : ∀ e : SymEnv, Finishes body ((symEntry body (symTemplateFrom 0 tys)).toState e)
      (fun v => post { args := (symTemplateFrom 0 tys).map (SymVal.eval e) } ⟨v, ⟨[]⟩⟩)) :
    BodyVerified Captured.program idx body (Spec.specs.safety body.identity) ∧
    BodyContractSatisfied Captured.program idx body (Spec.mkContract (fun _ => True) post) := by
  constructor
  · refine bodyVerified_of_safe hb ha (fun args valid _ => ?_) hc
    obtain ⟨v, h, _⟩ := run (argsEnv args)
    rw [symEntry_toState, symTemplate_cover_of_valid body tys ht hs args valid] at h
    exact executes_safe h
  · refine ⟨hb, ha, ?_⟩
    intro args valid q
    obtain ⟨v, h, hp⟩ := run (argsEnv args)
    have cover := symTemplate_cover_of_valid body tys ht hs args valid
    rw [symEntry_toState, cover] at h
    rw [cover] at hp
    obtain ⟨sat, total, _⟩ := total_of_executes hb ha valid h hc rfl
    refine ⟨fun _ => sat.1, fun _ => ⟨?_, fun _ => total⟩⟩
    intro out beh
    rw [sat.2 out beh]
    exact hp

def prefillChunkBudgetTys : List MirTy := [Spec.tyU64, Spec.tyU64, Spec.tyU32, Spec.tyU32, Spec.tyU32]
theorem prefillChunkBudgetSimple : SimpleTys prefillChunkBudgetTys :=
  .int .i64 false _ (.int .i64 false _ (.int .i32 false _ (.int .i32 false _ (.int .i32 false _ (.nil)))))

noncomputable def chunkStart := symEntry Captured.body_8 (symTemplateFrom 0 prefillChunkBudgetTys)
noncomputable def chunkSwitch := afterSteps Captured.body_8 5 chunkStart

def specPageRollbackFirstTys : List MirTy := [Spec.tyU64, Spec.tyU64, Spec.tyU64]
theorem specPageRollbackFirstSimple : SimpleTys specPageRollbackFirstTys :=
  .int .i64 false _ (.int .i64 false _ (.int .i64 false _ (.nil)))

noncomputable def rollbackStart := symEntry Captured.body_17 (symTemplateFrom 0 specPageRollbackFirstTys)
noncomputable def rollbackSwitch := afterSteps Captured.body_17 28 rollbackStart

noncomputable def chunkAssert (yes : Bool) := afterSteps Captured.body_8 10 (switched Captured.body_8 chunkSwitch yes)
noncomputable def rollbackAssert := afterSteps Captured.body_17 20 (switched Captured.body_17 rollbackSwitch false)
theorem Reads64.output {e : SymEnv} {x : SymScalar} {a : Nat} (ha : Reads64 e x a) :
    Spec.outU64 ⟨SymVal.eval e (.scalar x), ⟨[]⟩⟩ = some a := by
  obtain ⟨u, hu, rfl, au⟩ := ha
  exact outU64_of_eval e _ hu au


noncomputable def rollbackBad : SymBool :=
  .bin .bitOr (.bin .bitOr (.cmp .eq (v64 1) (lit64 0)) (.cmp .eq (v64 2) (lit64 0)))
    (.cmp .gt (v64 0) (.binOp .sub (lit64 18446744073709551615) (v64 1)))

theorem pageBoundary (pos keep window : Nat) (hk : 0 < keep) (hw : 0 < window) :
    ∀ p : Nat, (pos + keep - 1) / window + 1 ≤ p → pos + keep ≤ p * window := by
  intro p hp
  have lt : (pos + keep - 1) / window < p := hp
  have h := (Nat.div_lt_iff_lt_mul hw).mp lt
  omega

theorem specPageRollbackFirstChecked :
    BodyVerified Captured.program 17 Captured.body_17 (Spec.specs.safety Captured.body_17.identity) ∧
    BodyContractSatisfied Captured.program 17 Captured.body_17 Spec.entrySpecPageRollbackFirst.contract := by
  refine checkExecution (tys := specPageRollbackFirstTys) (post := Spec.specPageRollbackFirstPost)
    rfl rfl rfl rfl specPageRollbackFirstSimple ?_
  intro original
  let q := (envU64 original 0 + envU64 original 1 - 1) / envU64 original 2
  let e := withQuotient original q
  have args : (symTemplateFrom 0 specPageRollbackFirstTys).map (SymVal.eval original) =
      [Val.scalar (SymScalar.eval e (.var 0 .i64 false)),
       Val.scalar (SymScalar.eval e (.var 1 .i64 false)),
       Val.scalar (SymScalar.eval e (.var 2 .i64 false))] := rfl
  simp only [Spec.specPageRollbackFirstPost, args, valU64_symVar, reject64_eq]
  refine advance (e := e) (s := rollbackStart) (t := rollbackSwitch) (k := 28) rfl ?_
  refine branch (c := rollbackBad) (f := switched Captured.body_17 rollbackSwitch false)
    (t := switched Captured.body_17 rollbackSwitch true) rfl ?_ ?_
  all_goals
    intro h
    have hp := read64 e 0
    have hk := read64 e 1
    have hw := read64 e 2
    have kb := hk.bound
    rw [pow64] at kb
    have bound := (read64Lit e 18446744073709551615 (by decide)).sub hk (by omega)
    simp only [rollbackBad, symBool_bitOr_eval, eq64Zero, hp.gt bound,
      bool_or_false_iff, bool_or_true_iff, decide_eq_true_eq, decide_eq_false_iff_not] at h
  · have hsum : envU64 e 0 + envU64 e 1 < Nat.pow 2 64 := by rw [pow64]; omega
    have num := (hp.add hk hsum).sub (read64Lit e 1 (by decide)) (by omega)
    have hwin : 0 < envU64 e 2 := by omega
    have qdef : q = (envU64 e 0 + envU64 e 1 - 1) / envU64 e 2 := rfl
    have qbound : q + 1 < Nat.pow 2 64 := by
      rw [qdef]
      have hd := Nat.div_le_self (envU64 e 0 + envU64 e 1 - 1) (envU64 e 2)
      omega
    have qval : envU64 e 5 = q := quotientValue original (by omega)
    have result := read64 e 5
    rw [qval, qdef] at result
    refine advance (k := 20) (t := rollbackAssert) rfl ?_
    refine passAssert 22 3 rfl ?_ ?_
    · have zero : SymBool.eval e (.cmp .eq (v64 2) (lit64 0)) = false := by
        rw [eq64Zero, decide_eq_false (by omega)]
      change Except.ok (Val.bool (SymBool.eval e (.cmp .eq (v64 2) (lit64 0))), _, _) = _
      rw [zero]
      rfl
    · refine checkedDiv 16 17 21 _ _ (divUnsigned num hw hwin result)
        rfl rfl rfl rfl rfl rfl ?_
      let out := SymVal.scalar (.binOp .add (v64 5) (lit64 1))
      have run : symRunSteps Captured.body_17 8 (divided (pass rollbackAssert 22 3) 16 17 21) = .ret out := rfl
      refine ⟨out.eval e, symRun_executes (symRunSteps_ret_symRun run) e, ?_⟩
      have value := (result.add (read64Lit e 1 (by decide)) qbound).output
      unfold out
      dsimp only
      rw [value]
      dsimp only
      exact ⟨by omega, fun hk hw _ => ⟨rfl, pageBoundary _ _ _ hk hw⟩⟩
  · let out := SymVal.conc (.scalar ⟨.i64, false, BitVec.ofNat 128 18446744073709551615⟩)
    have run : symRunSteps Captured.body_17 8 (switched Captured.body_17 rollbackSwitch true) = .ret out := rfl
    refine ⟨out.eval e, symRun_executes (symRunSteps_ret_symRun run) e, ?_⟩
    have value : Spec.outU64 ⟨out.eval e, ⟨[]⟩⟩ = some 18446744073709551615 :=
      outU64_conc_of_lt (by decide)
    dsimp only
    rw [value]
    dsimp only
    exact ⟨fun _ => rfl, by intro _ _ _; omega⟩

/-! ## Mixed prefill clamp, after the checked unsigned division -/

noncomputable def chunkTail (clamped : Bool) := divided (pass (chunkAssert clamped) 12 4) 9 10 11

noncomputable def chunkPaths : List (SymBool × SymVal) :=
  let byRemaining := SymBool.cmp .lt (v32 4) (v32 3)
  let byCap := byRemaining.not
  let fits := fun i => SymBool.cmp .ge (v64 5) (.cast .i64 false (v32 i))
  let emptyFloor := SymBool.cmp .eq (v32 2) (lit32 0)
  let hasOne := SymBool.cmp .ge (v64 5) (lit64 1)
  let below := fun guard i => SymBool.bin .bitAnd guard (fits i).not
  let short := fun guard lo hi => SymBool.bin .bitAnd (.bin .bitAnd guard lo) hi
  let atOne := fun guard => short guard emptyFloor hasOne.not
  let atMin := fun guard => short guard emptyFloor.not (fits 2).not
  let r := below byRemaining 4
  let c := below byCap 3
  let raw := SymVal.scalar (.cast .i32 false (v64 5))
  [(.bin .bitAnd (atOne r) (SymBool.cmp .lt (lit32 1) (v32 4)), out32 1),
   (.bin .bitAnd (atOne r) (SymBool.cmp .lt (lit32 1) (v32 4)).not, .scalar (v32 4)),
   (.bin .bitAnd (atMin r) (SymBool.cmp .lt (v32 2) (v32 4)), .scalar (v32 2)),
   (.bin .bitAnd (atMin r) (SymBool.cmp .lt (v32 2) (v32 4)).not, .scalar (v32 4)),
   (.bin .bitAnd (atOne c) (SymBool.cmp .lt (lit32 1) (v32 3)), out32 1),
   (.bin .bitAnd (atOne c) (SymBool.cmp .lt (lit32 1) (v32 3)).not, .scalar (v32 3)),
   (.bin .bitAnd (atMin c) (SymBool.cmp .lt (v32 2) (v32 3)), .scalar (v32 2)),
   (.bin .bitAnd (atMin c) (SymBool.cmp .lt (v32 2) (v32 3)).not, .scalar (v32 3)),
   (short r emptyFloor hasOne, raw), (short r emptyFloor.not (fits 2), raw),
   (short c emptyFloor hasOne, raw), (short c emptyFloor.not (fits 2), raw),
   (.bin .bitAnd byRemaining (fits 4), .scalar (v32 4)),
   (.bin .bitAnd byCap (fits 3), .scalar (v32 3))]

theorem chunkRuns (clamped : Bool) :
    symRunPathsF Captured.body_8 140 (.lit true) (chunkTail clamped) = some chunkPaths := by
  cases clamped <;> rfl

theorem chunkReturns (e : SymEnv) (clamped : Bool)
    (quot : envU64 e 5 = envU64 e 0 / max 10 (envU64 e 1)) :
    Finishes Captured.body_8 ((chunkTail clamped).toState e)
      (fun v => Spec.prefillChunkBudgetPost
        { args := (symTemplateFrom 0 prefillChunkBudgetTys).map (SymVal.eval e) } ⟨v, ⟨[]⟩⟩) := by
  obtain ⟨res, hm, hc, hr⟩ := symRunPathsF_sound (pc := .lit true) rfl (chunkRuns clamped) e rfl
  refine ⟨_, hr, ?_⟩
  have args : (symTemplateFrom 0 prefillChunkBudgetTys).map (SymVal.eval e) =
      [Val.scalar (SymScalar.eval e (.var 0 .i64 false)),
       Val.scalar (SymScalar.eval e (.var 1 .i64 false)),
       Val.scalar (SymScalar.eval e (.var 2 .i32 false)),
       Val.scalar (SymScalar.eval e (.var 3 .i32 false)),
       Val.scalar (SymScalar.eval e (.var 4 .i32 false))] := rfl
  simp only [Spec.prefillChunkBudgetPost, args, valU64_symVar, valU32_symVar]
  have ones (i : Nat) : SymBool.eval e (SymBool.cmp .lt (lit32 1) (v32 i)) = decide (1 < envU32 e i) :=
    symCmpLtU32_eval e _ _ (symLitI32U1_eval e) (symVarU32_eval e i) (by decide)
      (symVarU32_bits_lt e i)
  have q := read64 e 5
  have m := envU32_lt e 3
  have n := envU32_lt e 4
  simp only [chunkPaths, List.mem_cons, List.not_mem_nil, or_false] at hm
  rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals
    simp only [symBool_bitAnd_eval, symBool_not_eval, lt32Vars, eq32Zero, ones,
      q.ge (widen e 2), q.ge (widen e 3), q.ge (widen e 4), q.ge (read64Lit e 1 (by decide)),
      Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq, decide_eq_false_iff_not] at hc
    first
    | rw [readOne]
    | rw [readVar32]
    | rw [q.narrow (by omega)]
    dsimp only
    omega

theorem prefillChunkBudgetChecked :
    BodyVerified Captured.program 8 Captured.body_8 (Spec.specs.safety Captured.body_8.identity) ∧
    BodyContractSatisfied Captured.program 8 Captured.body_8 Spec.entryPrefillChunkBudget.contract := by
  refine checkExecution (tys := prefillChunkBudgetTys) (post := Spec.prefillChunkBudgetPost)
    rfl rfl rfl rfl prefillChunkBudgetSimple ?_
  intro original
  let q := envU64 original 0 / max 10 (envU64 original 1)
  let e := withQuotient original q
  have qlt : q < Nat.pow 2 64 :=
    Nat.lt_of_le_of_lt (Nat.div_le_self _ _) (envU64_lt original 0)
  have qval : envU64 e 5 = envU64 e 0 / max 10 (envU64 e 1) := quotientValue original qlt
  have qread := read64 e 5
  rw [qval] at qread
  have cost := read64 e 1
  have ten := read64Lit e 10 (by decide)
  refine advance (e := e) (s := chunkStart) (t := chunkSwitch) (k := 5) rfl ?_
  refine branch (c := .cmp .lt (v64 1) (lit64 10)) (f := switched Captured.body_8 chunkSwitch false)
    (t := switched Captured.body_8 chunkSwitch true) rfl ?_ ?_
  · intro h
    rw [cost.lt ten, decide_eq_false_iff_not] at h
    rw [show max 10 (envU64 e 1) = envU64 e 1 by omega] at qread
    refine advance (k := 10) (t := chunkAssert false) rfl ?_
    refine passAssert 12 4 rfl ?_ ?_
    · have zero : SymBool.eval e (.cmp .eq (v64 1) (lit64 0)) = false := by
        rw [eq64Zero, decide_eq_false (by omega)]
      change Except.ok (Val.bool (SymBool.eval e (.cmp .eq (v64 1) (lit64 0))), _, _) = _
      rw [zero]
      rfl
    · exact checkedDiv 9 10 11 _ _ (divUnsigned (read64 e 0) cost (by omega) qread)
        rfl rfl rfl rfl rfl rfl (chunkReturns e false qval)
  · intro h
    rw [cost.lt ten, decide_eq_true_eq] at h
    rw [show max 10 (envU64 e 1) = 10 by omega] at qread
    refine advance (k := 10) (t := chunkAssert true) rfl ?_
    refine passAssert 12 4 rfl rfl ?_
    exact checkedDiv 9 10 11 _ _ (divUnsigned (read64 e 0) ten (by decide) qread)
      rfl rfl rfl rfl rfl rfl (chunkReturns e true qval)

/-! ## Token-floor speculative draft count (`token_floor_drafts`) -/

theorem symMul_unsigned_eval (env : SymEnv) (w : IntWidth)
    (lhs rhs : SymScalar) {b1 b2 : BitVec 128}
    (hl : SymScalar.eval env lhs = ⟨w, false, b1⟩)
    (hr : SymScalar.eval env rhs = ⟨w, false, b2⟩)
    (h1 : b1.toNat < intWidthModulus w) (h2 : b2.toNat < intWidthModulus w) :
    SymScalar.eval env (.binOp .mul lhs rhs) =
      ⟨w, false, BitVec.ofNat 128
        (Nat.mod (b1.toNat * b2.toNat) (intWidthModulus w))⟩ := by
  dsimp only [SymScalar.eval]
  rw [hl, hr]
  rw [evalBinOpComp_eq, evalBinOp_mul_unsigned_eq w h1 h2]

theorem Reads64.mul {e : SymEnv} {x y : SymScalar} {a b : Nat}
    (ha : Reads64 e x a) (hb : Reads64 e y b) (lt : a * b < Nat.pow 2 64) :
    Reads64 e (.binOp .mul x y) (a * b) := by
  obtain ⟨u, hu, rfl, au⟩ := ha
  obtain ⟨v, hv, rfl, bv⟩ := hb
  have h := symMul_unsigned_eval e .i64 x y hu hv au bv
  rw [show Nat.mod (u.toNat * v.toNat) (intWidthModulus .i64) = _ from Nat.mod_eq_of_lt lt] at h
  exact ⟨_, h, ofNat64_toNat _ lt, lt⟩

theorem Reads64.eq {e : SymEnv} {x y : SymScalar} {a b : Nat}
    (ha : Reads64 e x a) (hb : Reads64 e y b) :
    SymBool.eval e (.cmp .eq x y) = decide (a = b) := by
  obtain ⟨_, hu, rfl, au⟩ := ha
  obtain ⟨_, hv, rfl, bv⟩ := hb
  exact symCmpEq_u64_eval e _ _ hu hv au bv

theorem le32Lit1000 (e : SymEnv) (i : Nat) :
    SymBool.eval e (.cmp .le (v32 i) (lit32 1000)) = decide (envU32 e i ≤ 1000) := by
  have hlit : SymScalar.eval e (lit32 1000) = ⟨.i32, false, BitVec.ofNat 128 1000⟩ := rfl
  have h := symBool_cmp_unsigned_eval e .le .i32 (v32 i) (lit32 1000)
    (symVarU32_eval e i) hlit (symVarU32_bits_lt e i) (by decide)
    (Or.inr (Or.inr (Or.inr (Or.inl rfl))))
  have h1000 : (BitVec.ofNat 128 1000).toNat = 1000 := by decide
  rw [h1000] at h
  exact h

theorem nat_min_cases (a b : Nat) : (min a b = a ∧ a ≤ b) ∨ (min a b = b ∧ b ≤ a) := by
  change (if a ≤ b then a else b) = a ∧ a ≤ b ∨ (if a ≤ b then a else b) = b ∧ b ≤ a
  split
  · exact Or.inl ⟨rfl, ‹_›⟩
  · exact Or.inr ⟨rfl, by omega⟩

theorem nat_div_mono_left {m n d : Nat} (hd : 0 < d) (h : m ≤ n) : m / d ≤ n / d :=
  (Nat.le_div_iff_mul_le hd).mpr (Nat.le_trans (Nat.div_mul_le_self m d) h)

theorem nat_div_anti_right {m a b : Nat} (ha : 0 < a) (hle : a ≤ b) : m / b ≤ m / a := by
  have hba : (m / b) * a ≤ (m / b) * b := Nat.mul_le_mul_left (m / b) hle
  have hbm : (m / b) * b ≤ m := Nat.div_mul_le_self m b
  exact (Nat.le_div_iff_mul_le ha).mpr (Nat.le_trans hba hbm)

theorem ceilDiv_bounds (n a : Nat) (hn : 0 < n) (ha : 0 < a) :
    n ≤ ((n - 1) / a + 1) * a ∧ ((n - 1) / a) * a < n := by
  constructor
  · have hlt : (n - 1) / a < (n - 1) / a + 1 := Nat.lt_succ_self _
    have h := (Nat.div_lt_iff_lt_mul ha).mp hlt
    omega
  · have hle : ((n - 1) / a) * a ≤ n - 1 := Nat.div_mul_le_self (n - 1) a
    omega

theorem tokenFloorDraftsModel_spec_eq (target acceptance maxK r : Nat)
    (hr : r = Spec.tokenFloorDraftsModel target acceptance maxK) :
    r = Spec.tokenFloorDraftsModel target acceptance maxK ∧
    r ≤ maxK ∧
    ((target ≤ 1000 ∨ acceptance = 0) → r = 0) ∧
    (1000 < target → 0 < acceptance →
      (r < maxK →
        1 ≤ r ∧
        (target - 1000) * 1000 ≤ r * acceptance ∧
        (r - 1) * acceptance < (target - 1000) * 1000) ∧
      (0 < maxK →
        1 ≤ r ∧ (r - 1) * acceptance < (target - 1000) * 1000)) ∧
    (∀ target' : Nat, target ≤ target' →
      r ≤ Spec.tokenFloorDraftsModel target' acceptance maxK) ∧
    (∀ acceptance' : Nat, 0 < acceptance → acceptance ≤ acceptance' →
      Spec.tokenFloorDraftsModel target acceptance' maxK ≤ r) := by
  subst hr
  refine ⟨rfl, ?_, ?_, ?_, ?_, ?_⟩
  · unfold Spec.tokenFloorDraftsModel
    split
    · exact Nat.zero_le _
    · rcases nat_min_cases maxK (((target - 1000) * 1000 - 1) / acceptance + 1) with ⟨hm, _⟩ | ⟨hm, _⟩ <;> omega
  · intro h
    unfold Spec.tokenFloorDraftsModel
    split
    · rfl
    · contradiction
  · intro ht ha
    have hmod : Spec.tokenFloorDraftsModel target acceptance maxK =
        min maxK (((target - 1000) * 1000 - 1) / acceptance + 1) := by
      unfold Spec.tokenFloorDraftsModel
      split
      · omega
      · rfl
    rw [hmod]
    have hcb := ceilDiv_bounds ((target - 1000) * 1000) acceptance (by omega) ha
    rcases nat_min_cases maxK (((target - 1000) * 1000 - 1) / acceptance + 1) with ⟨hmin, hle⟩ | ⟨hmin, hle⟩
    · rw [hmin]
      refine ⟨by intro hlt; omega, ?_⟩
      intro hpos
      refine ⟨by omega, ?_⟩
      have hsub : maxK - 1 ≤ ((target - 1000) * 1000 - 1) / acceptance := by omega
      exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_right acceptance hsub) hcb.2
    · rw [hmin]
      have hpos1 : 1 ≤ ((target - 1000) * 1000 - 1) / acceptance + 1 := Nat.succ_pos _
      have hsub1 : (((target - 1000) * 1000 - 1) / acceptance + 1 - 1) * acceptance <
          (target - 1000) * 1000 := by
        rw [Nat.add_sub_cancel]
        exact hcb.2
      exact ⟨fun _ => ⟨hpos1, hcb.1, hsub1⟩, fun _ => ⟨hpos1, hsub1⟩⟩
  · intro target' hle
    unfold Spec.tokenFloorDraftsModel
    split
    · exact Nat.zero_le _
    · split
      · omega
      · have hdiv : ((target - 1000) * 1000 - 1) / acceptance ≤
            ((target' - 1000) * 1000 - 1) / acceptance :=
          nat_div_mono_left (by omega) (by omega)
        rcases nat_min_cases maxK (((target - 1000) * 1000 - 1) / acceptance + 1) with ⟨h1, h1le⟩ | ⟨h1, h1le⟩ <;>
        rcases nat_min_cases maxK (((target' - 1000) * 1000 - 1) / acceptance + 1) with ⟨h2, h2le⟩ | ⟨h2, h2le⟩ <;>
        omega
  · intro acceptance' ha hle
    unfold Spec.tokenFloorDraftsModel
    split
    · exact Nat.zero_le _
    · split
      · omega
      · have hdiv : ((target - 1000) * 1000 - 1) / acceptance' ≤
            ((target - 1000) * 1000 - 1) / acceptance :=
          nat_div_anti_right ha hle
        rcases nat_min_cases maxK (((target - 1000) * 1000 - 1) / acceptance' + 1) with ⟨h1, h1le⟩ | ⟨h1, h1le⟩ <;>
        rcases nat_min_cases maxK (((target - 1000) * 1000 - 1) / acceptance + 1) with ⟨h2, h2le⟩ | ⟨h2, h2le⟩ <;>
        omega

def tokenFloorDraftsTys : List MirTy := [Spec.tyU32, Spec.tyU32, Spec.tyU32]
theorem tokenFloorDraftsSimple : SimpleTys tokenFloorDraftsTys :=
  .int .i32 false _ (.int .i32 false _ (.int .i32 false _ (.nil)))

noncomputable def tokenFloorStart :=
  symEntry Captured.body_11 (symTemplateFrom 0 tokenFloorDraftsTys)
noncomputable def tokenFloorSwitch := afterSteps Captured.body_11 13 tokenFloorStart
noncomputable def tokenFloorAssert :=
  afterSteps Captured.body_11 29 (switched Captured.body_11 tokenFloorSwitch false)
noncomputable def tokenFloorTail := divided (pass tokenFloorAssert 21 3) 16 17 19

noncomputable def tokenFloorZero : SymBool :=
  .bin .bitOr (.cmp .le (v32 0) (lit32 1000)) (.cmp .eq (v32 1) (lit32 0))

noncomputable def tokenFloorDraftsPaths : List (SymBool × SymVal) :=
  let drafts := SymScalar.binOp .add (v64 5) (lit64 1)
  let over := SymBool.cmp .gt drafts (.cast .i64 false (v32 2))
  [(over.not, .scalar (.cast .i32 false drafts)),
   (over, .scalar (v32 2))]

theorem tokenFloorRuns :
    symRunPathsF Captured.body_11 40 (.lit true) tokenFloorTail = some tokenFloorDraftsPaths := rfl

theorem tokenFloorDraftsReturns (e : SymEnv)
    (ht : 1000 < envU32 e 0) (ha : 0 < envU32 e 1)
    (hq : envU64 e 5 = ((envU32 e 0 - 1000) * 1000 - 1) / envU32 e 1) :
    Finishes Captured.body_11 (tokenFloorTail.toState e)
      (fun v => Spec.tokenFloorDraftsPost
        { args := (symTemplateFrom 0 tokenFloorDraftsTys).map (SymVal.eval e) } ⟨v, ⟨[]⟩⟩) := by
  obtain ⟨res, hm, hc, hr⟩ := symRunPathsF_sound (pc := .lit true) rfl tokenFloorRuns e rfl
  refine ⟨_, hr, ?_⟩
  have args : (symTemplateFrom 0 tokenFloorDraftsTys).map (SymVal.eval e) =
      [Val.scalar (SymScalar.eval e (.var 0 .i32 false)),
       Val.scalar (SymScalar.eval e (.var 1 .i32 false)),
       Val.scalar (SymScalar.eval e (.var 2 .i32 false))] := rfl
  simp only [Spec.tokenFloorDraftsPost, args, valU32_symVar]
  have ht32 := envU32_lt e 0
  have hk32 := envU32_lt e 2
  have hqle : envU64 e 5 ≤ (envU32 e 0 - 1000) * 1000 - 1 := by
    rw [hq]; exact Nat.div_le_self _ _
  have hq1 : envU64 e 5 + 1 < Nat.pow 2 64 := by
    rw [pow32] at ht32; rw [pow64]; omega
  have hd := (read64 e 5).add (read64Lit e 1 (by decide)) hq1
  have hmodel : Spec.tokenFloorDraftsModel (envU32 e 0) (envU32 e 1) (envU32 e 2) =
      min (envU32 e 2) (envU64 e 5 + 1) := by
    rw [hq]
    unfold Spec.tokenFloorDraftsModel
    split
    · omega
    · rfl
  simp only [tokenFloorDraftsPaths, List.mem_cons, List.not_mem_nil, or_false] at hm
  rcases hm with rfl | rfl
  · simp only [symBool_not_eval, hd.gt (widen e 2), Bool.not_eq_true',
      decide_eq_false_iff_not] at hc
    rw [hd.narrow (by omega)]
    dsimp only
    have hEq : envU64 e 5 + 1 = Spec.tokenFloorDraftsModel (envU32 e 0) (envU32 e 1) (envU32 e 2) := by
      rw [hmodel]
      rcases nat_min_cases (envU32 e 2) (envU64 e 5 + 1) with ⟨hm, _⟩ | ⟨hm, _⟩ <;> omega
    exact tokenFloorDraftsModel_spec_eq _ _ _ _ hEq
  · rw [hd.gt (widen e 2), decide_eq_true_eq] at hc
    rw [readVar32]
    dsimp only
    have hEq : envU32 e 2 = Spec.tokenFloorDraftsModel (envU32 e 0) (envU32 e 1) (envU32 e 2) := by
      rw [hmodel]
      rcases nat_min_cases (envU32 e 2) (envU64 e 5 + 1) with ⟨hm, _⟩ | ⟨hm, _⟩ <;> omega
    exact tokenFloorDraftsModel_spec_eq _ _ _ _ hEq

theorem tokenFloorDraftsChecked :
    BodyVerified Captured.program 11 Captured.body_11 (Spec.specs.safety Captured.body_11.identity) ∧
    BodyContractSatisfied Captured.program 11 Captured.body_11 Spec.entryTokenFloorDrafts.contract := by
  refine checkExecution (tys := tokenFloorDraftsTys) (post := Spec.tokenFloorDraftsPost)
    rfl rfl rfl rfl tokenFloorDraftsSimple ?_
  intro original
  let q := ((envU32 original 0 - 1000) * 1000 - 1) / envU32 original 1
  let e := withQuotient original q
  refine advance (e := e) (s := tokenFloorStart) (t := tokenFloorSwitch) (k := 13) rfl ?_
  refine branch (c := tokenFloorZero) (f := switched Captured.body_11 tokenFloorSwitch false)
    (t := switched Captured.body_11 tokenFloorSwitch true) rfl ?_ ?_
  all_goals
    intro h
    simp only [tokenFloorZero, symBool_bitOr_eval, le32Lit1000, eq32Zero,
      bool_or_false_iff, bool_or_true_iff, decide_eq_true_eq, decide_eq_false_iff_not] at h
  · have ht32 := envU32_lt e 0
    have hsub := (widen e 0).sub (read64Lit e 1000 (by decide)) (by omega)
    have hneed := hsub.mul (read64Lit e 1000 (by decide)) (by rw [pow32] at ht32; rw [pow64]; omega)
    have hnum := hneed.sub (read64Lit e 1 (by decide)) (by omega)
    have hacc := widen e 1
    have hqdef : q = ((envU32 e 0 - 1000) * 1000 - 1) / envU32 e 1 := rfl
    have hqlt : q < Nat.pow 2 64 := by
      rw [hqdef]
      have hd := Nat.div_le_self ((envU32 e 0 - 1000) * 1000 - 1) (envU32 e 1)
      rw [pow32] at ht32; rw [pow64]; omega
    have hqval : envU64 e 5 = ((envU32 e 0 - 1000) * 1000 - 1) / envU32 e 1 := by
      rw [← hqdef]
      exact quotientValue original hqlt
    have qread := read64 e 5
    rw [hqval] at qread
    refine advance (k := 29) (t := tokenFloorAssert) rfl ?_
    refine passAssert 21 3 rfl ?_ ?_
    · have zero : SymBool.eval e (.cmp .eq (.cast .i64 false (v32 1)) (lit64 0)) = false := by
        rw [hacc.eq (read64Lit e 0 (by decide)), decide_eq_false (by omega)]
      change Except.ok (Val.bool (SymBool.eval e (.cmp .eq (.cast .i64 false (v32 1)) (lit64 0))), _, _) = _
      rw [zero]
      rfl
    · exact checkedDiv 16 17 19 _ _ (divUnsigned hnum hacc (by omega) qread)
        rfl rfl rfl rfl rfl rfl (tokenFloorDraftsReturns e (by omega) (by omega) hqval)
  · let out := out32 0
    have run : symRunSteps Captured.body_11 8 (switched Captured.body_11 tokenFloorSwitch true) = .ret out := rfl
    refine ⟨out.eval e, symRun_executes (symRunSteps_ret_symRun run) e, ?_⟩
    have args : (symTemplateFrom 0 tokenFloorDraftsTys).map (SymVal.eval original) =
        [Val.scalar (SymScalar.eval e (.var 0 .i32 false)),
         Val.scalar (SymScalar.eval e (.var 1 .i32 false)),
         Val.scalar (SymScalar.eval e (.var 2 .i32 false))] := rfl
    simp only [Spec.tokenFloorDraftsPost, args, valU32_symVar]
    rw [readZero]
    dsimp only
    have hEq : 0 = Spec.tokenFloorDraftsModel (envU32 e 0) (envU32 e 1) (envU32 e 2) := by
      unfold Spec.tokenFloorDraftsModel
      split
      · rfl
      · omega
    exact tokenFloorDraftsModel_spec_eq _ _ _ _ hEq

theorem tokenFloorDraftsEntry : bodySatisfiesContractEntry Captured.program Spec.entryTokenFloorDrafts := by
  unfold bodySatisfiesContractEntry Spec.entryTokenFloorDrafts
  refine ⟨11, Captured.body_11, rfl, ?_, ?_, tokenFloorDraftsChecked.2, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_11 tokenFloorDraftsTys Spec.entryTokenFloorDrafts.contract
      rfl tokenFloorDraftsSimple rfl True.intro

theorem purgeFenceBlocksEntry : bodySatisfiesContractEntry Captured.program Spec.entryPurgeFenceBlocks := by
  unfold bodySatisfiesContractEntry Spec.entryPurgeFenceBlocks
  refine ⟨26, Captured.body_26, rfl, ?_, ?_, purgeFenceBlocksChecked.2, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_26 purgeFenceBlocksTys Spec.entryPurgeFenceBlocks.contract
      rfl purgeFenceBlocksSimple rfl True.intro

theorem purgeReclaimCompleteEntry : bodySatisfiesContractEntry Captured.program Spec.entryPurgeReclaimComplete := by
  unfold bodySatisfiesContractEntry Spec.entryPurgeReclaimComplete
  refine ⟨27, Captured.body_27, rfl, ?_, ?_, purgeReclaimCompleteChecked.2, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_27 purgeReclaimCompleteTys Spec.entryPurgeReclaimComplete.contract
      rfl purgeReclaimCompleteSimple rfl True.intro

theorem cacheEntryAdmitEntry : bodySatisfiesContractEntry Captured.program Spec.entryCacheEntryAdmit := by
  unfold bodySatisfiesContractEntry Spec.entryCacheEntryAdmit
  refine ⟨21, Captured.body_21, rfl, ?_, ?_, cacheEntryAdmitChecked.2, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_21 cacheEntryAdmitTys Spec.entryCacheEntryAdmit.contract
      rfl cacheEntryAdmitSimple rfl True.intro

theorem armorFinalDecisionEntry : bodySatisfiesContractEntry Captured.program Spec.entryArmorFinalDecision := by
  unfold bodySatisfiesContractEntry Spec.entryArmorFinalDecision
  refine ⟨20, Captured.body_20, rfl, ?_, ?_, armorFinalDecisionChecked.2, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_20 armorFinalDecisionTys Spec.entryArmorFinalDecision.contract
      rfl armorFinalDecisionSimple rfl True.intro

theorem prefillReserveFloorEntry : bodySatisfiesContractEntry Captured.program Spec.entryPrefillReserveFloor := by
  unfold bodySatisfiesContractEntry Spec.entryPrefillReserveFloor
  refine ⟨9, Captured.body_9, rfl, ?_, ?_, prefillReserveFloorChecked.2, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_9 prefillReserveFloorTys Spec.entryPrefillReserveFloor.contract
      rfl prefillReserveFloorSimple rfl True.intro

theorem prefillChunkBudgetEntry : bodySatisfiesContractEntry Captured.program Spec.entryPrefillChunkBudget := by
  unfold bodySatisfiesContractEntry Spec.entryPrefillChunkBudget
  refine ⟨8, Captured.body_8, rfl, ?_, ?_, prefillChunkBudgetChecked.2, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_8 prefillChunkBudgetTys Spec.entryPrefillChunkBudget.contract
      rfl prefillChunkBudgetSimple rfl True.intro

theorem fairnessLeadAllowEntry : bodySatisfiesContractEntry Captured.program Spec.entryFairnessLeadAllow := by
  unfold bodySatisfiesContractEntry Spec.entryFairnessLeadAllow
  refine ⟨5, Captured.body_5, rfl, ?_, ?_, fairnessLeadAllowChecked.2, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_5 fairnessLeadAllowTys Spec.entryFairnessLeadAllow.contract
      rfl fairnessLeadAllowSimple rfl True.intro

theorem specValidRowsEntry : bodySatisfiesContractEntry Captured.program Spec.entrySpecValidRows := by
  unfold bodySatisfiesContractEntry Spec.entrySpecValidRows
  refine ⟨18, Captured.body_18, rfl, ?_, ?_, specValidRowsChecked.2, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_18 specValidRowsTys Spec.entrySpecValidRows.contract
      rfl specValidRowsSimple rfl True.intro

theorem journalRestoreCountEntry : bodySatisfiesContractEntry Captured.program Spec.entryJournalRestoreCount := by
  unfold bodySatisfiesContractEntry Spec.entryJournalRestoreCount
  refine ⟨16, Captured.body_16, rfl, ?_, ?_, journalRestoreCountChecked.2, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_16 journalRestoreCountTys Spec.entryJournalRestoreCount.contract
      rfl journalRestoreCountSimple rfl True.intro

theorem specPageRollbackFirstEntry : bodySatisfiesContractEntry Captured.program Spec.entrySpecPageRollbackFirst := by
  unfold bodySatisfiesContractEntry Spec.entrySpecPageRollbackFirst
  refine ⟨17, Captured.body_17, rfl, ?_, ?_, specPageRollbackFirstChecked.2, ?_⟩
  · decide
  · decide
  · intro _
    exact contract_inhabited Captured.body_17 specPageRollbackFirstTys Spec.entrySpecPageRollbackFirst.contract
      rfl specPageRollbackFirstSimple rfl True.intro

end

theorem entries_satisfied : ContractEntriesSatisfied Captured.program Spec.entries := by
  unfold Spec.entries
  dsimp only [ContractEntriesSatisfied]
  exact ⟨entry_0_sat, entry_1_sat, entry_2_sat, entry_3_sat, entry_4_sat,
    entry_5_sat, entry_6_sat, entry_7_sat, entry_8_sat, entry_9_sat,
    entry_10_sat, entry_11_sat, entry_12_sat, entry_13_sat, entry_14_sat,
    entry_15_sat, entry_16_sat,
    purgeFenceBlocksEntry, purgeReclaimCompleteEntry, cacheEntryAdmitEntry,
    armorFinalDecisionEntry, prefillReserveFloorEntry, prefillChunkBudgetEntry,
    fairnessLeadAllowEntry, tokenFloorDraftsEntry, specValidRowsEntry,
    journalRestoreCountEntry, specPageRollbackFirstEntry, True.intro⟩

theorem all_bodies_verified (defId : Nat) (body : Body)
    (h : Trusted.MirSemantics.getElem? Captured.program.bodies defId = some body) :
    BodyVerified Captured.program defId body (Spec.specs.safety body.identity) := by
  have all : BodiesVerified Captured.program Spec.specs 0 Captured.program.bodies :=
    ⟨bodyVerified_6, bodyVerified_5, bodyVerified_8, bodyVerified_7, bodyVerified_12,
     fairnessLeadAllowChecked.1, bodyVerified_kvEvict, bodyVerified_kvQuota,
     prefillChunkBudgetChecked.1, prefillReserveFloorChecked.1, bodyVerified_11,
     tokenFloorDraftsChecked.1, bodyVerified_rdmaCredit, bodyVerified_rdmaSeq,
     bodyVerified_rdmaSlot, bodyVerified_rdmaTag, journalRestoreCountChecked.1,
     specPageRollbackFirstChecked.1, specValidRowsChecked.1, bodyVerified_4,
     armorFinalDecisionChecked.1, cacheEntryAdmitChecked.1, bodyVerified_2,
     bodyVerified_0, bodyVerified_1, bodyVerified_3, purgeFenceBlocksChecked.1,
     purgeReclaimCompleteChecked.1, True.intro⟩
  have verified := bodiesVerified_getElem all defId body h
  rwa [Nat.zero_add] at verified

theorem specs_property : Spec.specs.property Captured.program := by
  unfold Spec.specs ContractSpecs
  have hsome : (identityRbBuildAux (fun (e : ContractEntry) => e.identity) id
      Spec.entries IdentityRbTree.empty).isSome = true := by decide
  cases hbuild : identityRbBuildAux (fun (e : ContractEntry) => e.identity) id
      Spec.entries IdentityRbTree.empty with
  | none =>
    rw [hbuild] at hsome
    cases hsome
  | some tree =>
    dsimp only
    exact ⟨rfl, entries_satisfied⟩

public theorem verify : Expected.claim := by
  unfold Expected.claim CrateTheorem
  constructor
  · rfl
  · unfold ProgramVerified
    refine ⟨rfl, rfl, rfl, rfl, by decide, ?_, ?_⟩
    · intro defId body h
      exact all_bodies_verified defId body h
    · exact specs_property

end Proof
