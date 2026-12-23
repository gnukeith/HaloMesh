module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec
open Trusted.MirAst Trusted.MirSemantics

/-! ## Decoders and mathematical vocabulary -/

/-- Unsigned 32-bit view of a MIR value. -/
noncomputable def valU32 (v : Val) : Option Nat :=
  match v with
  | .scalar s =>
    match s.width, s.signed with
    | .i32, false => some (truncateBits .i32 s.bits).toNat
    | _, _ => none
  | _ => none

/-- Unsigned 64-bit view of a MIR value. -/
noncomputable def valU64 (v : Val) : Option Nat :=
  match v with
  | .scalar s =>
    match s.width, s.signed with
    | .i64, false => some (truncateBits .i64 s.bits).toNat
    | _, _ => none
  | _ => none

/-- Boolean view of a MIR value. -/
noncomputable def valBool (v : Val) : Option Bool :=
  match v with
  | .bool b => some b
  | _ => none

noncomputable def outU32 (o : Out) : Option Nat := valU32 o.ret
noncomputable def outU64 (o : Out) : Option Nat := valU64 o.ret
noncomputable def outBool (o : Out) : Option Bool := valBool o.ret

/-- Sentinel for refused memory-budget operations. -/
def REJECT_U64 : Nat := 2^64 - 1

/-- Sentinel for refused sequence admissions. -/
def REJECT_U32 : Nat := 2^32 - 1

/-- Mathematical minimum used by the prefill-chunk contract. -/
def natMin (a b : Nat) : Nat := if a ≤ b then a else b

/-! ## Contract predicates -/

noncomputable def pageIdMakePost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [owner, slot] =>
    match valU32 owner, valU32 slot, outU64 out with
    | some o, some s, some r =>
      r = o * 2^32 + s ∧ r < 2^64
    | _, _, _ => False
  | _ => False

noncomputable def pageIdOwnerPost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [pageId] =>
    match valU64 pageId, outU32 out with
    | some p, some r => r = p / 2^32 ∧ r < 2^32
    | _, _ => False
  | _ => False

noncomputable def pageAccessPost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [requester, pageId, storedOwner, storedModel, requestModel, live, hashMatch] =>
    match valU32 requester, valU64 pageId, valU32 storedOwner,
          valU64 storedModel, valU64 requestModel, valBool live,
          valBool hashMatch, outBool out with
    | some req, some pid, some so, some sm, some rm, some lv, some hm, some r =>
      r = true ↔
        lv = true ∧ hm = true ∧ so = req ∧ sm = rm ∧ (pid / 2^32) = req
    | _, _, _, _, _, _, _, _ => False
  | _ => False

noncomputable def prefixMatchPost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [requester, storedOwner, storedModel, requestModel, tokenHashEqual, live] =>
    match valU32 requester, valU32 storedOwner, valU64 storedModel,
          valU64 requestModel, valBool tokenHashEqual, valBool live,
          outBool out with
    | some req, some so, some sm, some rm, some he, some lv, some r =>
      r = true ↔ lv = true ∧ he = true ∧ so = req ∧ sm = rm
    | _, _, _, _, _, _, _ => False
  | _ => False

noncomputable def armorDecisionPost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [keyUser, requestUser, armorDefault, optOut] =>
    match valU32 keyUser, valU32 requestUser, valBool armorDefault,
          valBool optOut, outU32 out with
    | some ku, some ru, some ad, some oo, some r =>
      r = (if ku ≠ ru then 0 else if ad = true ∧ oo = false then 2 else 1) ∧
        (ku ≠ ru → r = 0) ∧
        (ku = ru → (r = 2 ↔ ad = true ∧ oo = false))
    | _, _, _, _, _ => False
  | _ => False

noncomputable def keyAdmitPost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [active, revoked] =>
    match valBool active, valBool revoked, outBool out with
    | some a, some rv, some r => (r = true ↔ a = true ∧ rv = false)
    | _, _, _ => False
  | _ => False

noncomputable def dispatchGatePost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [tokenUser, seqOwner, active, revoked] =>
    match valU32 tokenUser, valU32 seqOwner, valBool active, valBool revoked,
          outBool out with
    | some tu, some so, some a, some rv, some r =>
      (r = true ↔ tu = so ∧ a = true ∧ rv = false)
    | _, _, _, _, _ => False
  | _ => False

noncomputable def budgetTryReservePost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [backbone, drafter, kvUsed, engramUsed, nodeBudget, delta, pool] =>
    match valU64 backbone, valU64 drafter, valU64 kvUsed, valU64 engramUsed,
          valU64 nodeBudget, valU64 delta, valU32 pool, outU64 out with
    | some bb, some dr, some kv, some en, some budget, some d, some p, some r =>
      let base := bb + dr + kv + en
      let used := if p = 0 then kv else en
      let next := used + d
      let ok := p ≤ 1 ∧ d > 0 ∧ base ≤ budget ∧ base + d ≤ budget ∧ next < REJECT_U64
      (ok → r = next ∧ r ≠ REJECT_U64) ∧
        (¬ ok → r = REJECT_U64) ∧
        (ok ∧ p = 0 → bb + dr + r + en ≤ budget) ∧
        (ok ∧ p = 1 → bb + dr + kv + r ≤ budget)
    | _, _, _, _, _, _, _, _ => False
  | _ => False

noncomputable def budgetReleasePost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [kvUsed, engramUsed, delta, pool] =>
    match valU64 kvUsed, valU64 engramUsed, valU64 delta, valU32 pool,
          outU64 out with
    | some kv, some en, some d, some p, some r =>
      let used := if p = 0 then kv else en
      let ok := p ≤ 1 ∧ d > 0 ∧ d ≤ used
      (ok → r = used - d ∧ r ≠ REJECT_U64) ∧
        (¬ ok → r = REJECT_U64) ∧
        (ok ∧ p = 0 → r + d = kv) ∧
        (ok ∧ p = 1 → r + d = en)
    | _, _, _, _, _ => False
  | _ => False

noncomputable def seqTryAdmitPost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [running, incoming, maxSeqs] =>
    match valU32 running, valU32 incoming, valU32 maxSeqs, outU32 out with
    | some run, some inc, some mx, some r =>
      let sum := run + inc
      let ok := sum ≤ mx ∧ sum < REJECT_U32
      (ok → r = sum) ∧ (¬ ok → r = REJECT_U32)
    | _, _, _, _ => False
  | _ => False

noncomputable def choosePrefillChunkPost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [pending, decodeReserved, maxBatchTokens, chunkCap] =>
    match valU32 pending, valU32 decodeReserved, valU32 maxBatchTokens,
          valU32 chunkCap, outU32 out with
    | some pend, some dec, some maxTok, some cap, some r =>
      if dec > maxTok then
        r = 0
      else
        let room := maxTok - dec
        r = natMin pend (natMin cap room) ∧
          r ≤ pend ∧ r ≤ cap ∧ dec + r ≤ maxTok
    | _, _, _, _, _ => False
  | _ => False

noncomputable def rdmaSlotPost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [slot, slotCount] =>
    match valU32 slot, valU32 slotCount, outBool out with
    | some s, some n, some r =>
      (r = true ↔ n ≠ 0 ∧ s < n) ∧ (r = true → s < n)
    | _, _, _ => False
  | _ => False

noncomputable def rdmaSeqAdvancePost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [expected, wireSeq, inFlight] =>
    match valU64 expected, valU64 wireSeq, valBool inFlight, outU64 out with
    | some e, some w, some fl, some r =>
      let ok := fl = true ∧ w = e ∧ e < REJECT_U64 - 1
      (ok → r = e + 1 ∧ r ≠ REJECT_U64 ∧ r > e) ∧
        (¬ ok → r = REJECT_U64) ∧
        (fl = false → r = REJECT_U64)
    | _, _, _, _ => False
  | _ => False

noncomputable def rdmaTagPost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [epoch, wireEpoch, expected, wireSeq, slot, slotCount, inFlight] =>
    match valU32 epoch, valU32 wireEpoch, valU64 expected, valU64 wireSeq,
          valU32 slot, valU32 slotCount, valBool inFlight, outBool out with
    | some e, some we, some ex, some ws, some s, some n, some fl, some r =>
      let ok := e ≠ 0 ∧ e = we ∧ n ≠ 0 ∧ Nat.land n (n - 1) = 0 ∧
        s < n ∧ s = Nat.land ws (n - 1) ∧ ex < REJECT_U64 - 1 ∧ fl = true ∧ ws = ex
      (r = true ↔ ok) ∧
        (r = true → s < n ∧ e = we ∧ ws = ex ∧ s = Nat.land ws (n - 1))
    | _, _, _, _, _, _, _, _ => False
  | _ => False

noncomputable def rdmaCreditPost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [lastConsumed, nextSeq, inFlight, seq, chunk, byteLen, slot, slotCount] =>
    match valU64 lastConsumed, valU64 nextSeq, valBool inFlight, valU64 seq,
          valU32 chunk, valU32 byteLen, valU32 slot, valU32 slotCount, outBool out with
    | some lc, some nx, some fl, some sq, some ch, some bl, some s, some n, some r =>
      let ok := ch = 0 ∧ bl = 8 ∧ n ≠ 0 ∧ s < n ∧ lc < REJECT_U64 - 1 ∧
        fl = true ∧ sq = lc + 1 ∧ sq ≤ nx
      (r = true ↔ ok) ∧
        (r = true → sq = lc + 1 ∧ sq ≤ nx ∧ s < n ∧ fl = true)
    | _, _, _, _, _, _, _, _, _ => False
  | _ => False

noncomputable def kvQuotaAdmitPost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [userUsed, userQuota, globalUsed, globalLimit, delta] =>
    match valU64 userUsed, valU64 userQuota, valU64 globalUsed,
          valU64 globalLimit, valU64 delta, outBool out with
    | some uu, some uq, some gu, some gl, some d, some r =>
      let ok := d > 0 ∧ uu + d ≤ uq ∧ gu + d ≤ gl
      (r = true ↔ ok) ∧
        (r = true → d > 0 ∧ uu + d ≤ uq ∧ gu + d ≤ gl)
    | _, _, _, _, _, _ => False
  | _ => False

noncomputable def kvEvictAllowedPost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [sameUser, victimOverQuota, victimPinned] =>
    match valBool sameUser, valBool victimOverQuota, valBool victimPinned,
          outBool out with
    | some same, some over, some pinned, some r =>
      (r = true ↔ pinned = false ∧ (same = true ∨ over = true)) ∧
        (r = true → pinned = false)
    | _, _, _, _ => False
  | _ => False

/-! ## Behaviour preconditions (argument well-formedness is explicit) -/

noncomputable def args2U32 (q : Query) : Prop :=
  match q.args with
  | [a, b] => (valU32 a).isSome ∧ (valU32 b).isSome
  | _ => False

noncomputable def args1U64 (q : Query) : Prop :=
  match q.args with
  | [a] => (valU64 a).isSome
  | _ => False

noncomputable def argsU32U64U32U64U64BB (q : Query) : Prop :=
  match q.args with
  | [a, b, c, d, e, f, g] =>
    (valU32 a).isSome ∧ (valU64 b).isSome ∧ (valU32 c).isSome ∧
      (valU64 d).isSome ∧ (valU64 e).isSome ∧ (valBool f).isSome ∧
      (valBool g).isSome
  | _ => False

noncomputable def argsU32U32U64U64BB (q : Query) : Prop :=
  match q.args with
  | [a, b, c, d, e, f] =>
    (valU32 a).isSome ∧ (valU32 b).isSome ∧ (valU64 c).isSome ∧
      (valU64 d).isSome ∧ (valBool e).isSome ∧ (valBool f).isSome
  | _ => False

noncomputable def argsU32U32BB (q : Query) : Prop :=
  match q.args with
  | [a, b, c, d] =>
    (valU32 a).isSome ∧ (valU32 b).isSome ∧ (valBool c).isSome ∧
      (valBool d).isSome
  | _ => False

noncomputable def args2Bool (q : Query) : Prop :=
  match q.args with
  | [a, b] => (valBool a).isSome ∧ (valBool b).isSome
  | _ => False

noncomputable def args7U64U64U64U64U64U64U32 (q : Query) : Prop :=
  match q.args with
  | [a, b, c, d, e, f, g] =>
    (valU64 a).isSome ∧ (valU64 b).isSome ∧ (valU64 c).isSome ∧
      (valU64 d).isSome ∧ (valU64 e).isSome ∧ (valU64 f).isSome ∧
      (valU32 g).isSome
  | _ => False

noncomputable def args3U64U64U64U32 (q : Query) : Prop :=
  match q.args with
  | [a, b, c, d] =>
    (valU64 a).isSome ∧ (valU64 b).isSome ∧ (valU64 c).isSome ∧
      (valU32 d).isSome
  | _ => False

noncomputable def args3U32 (q : Query) : Prop :=
  match q.args with
  | [a, b, c] => (valU32 a).isSome ∧ (valU32 b).isSome ∧ (valU32 c).isSome
  | _ => False

noncomputable def args4U32 (q : Query) : Prop :=
  match q.args with
  | [a, b, c, d] =>
    (valU32 a).isSome ∧ (valU32 b).isSome ∧ (valU32 c).isSome ∧
      (valU32 d).isSome
  | _ => False

noncomputable def args2U64B (q : Query) : Prop :=
  match q.args with
  | [a, b, c] => (valU64 a).isSome ∧ (valU64 b).isSome ∧ (valBool c).isSome
  | _ => False

noncomputable def args7Tag (q : Query) : Prop :=
  match q.args with
  | [a, b, c, d, e, f, g] =>
    (valU32 a).isSome ∧ (valU32 b).isSome ∧ (valU64 c).isSome ∧
      (valU64 d).isSome ∧ (valU32 e).isSome ∧ (valU32 f).isSome ∧
      (valBool g).isSome
  | _ => False

noncomputable def args8Credit (q : Query) : Prop :=
  match q.args with
  | [a, b, c, d, e, f, g, h] =>
    (valU64 a).isSome ∧ (valU64 b).isSome ∧ (valBool c).isSome ∧
      (valU64 d).isSome ∧ (valU32 e).isSome ∧ (valU32 f).isSome ∧
      (valU32 g).isSome ∧ (valU32 h).isSome
  | _ => False

noncomputable def args5U64 (q : Query) : Prop :=
  match q.args with
  | [a, b, c, d, e] =>
    (valU64 a).isSome ∧ (valU64 b).isSome ∧ (valU64 c).isSome ∧
      (valU64 d).isSome ∧ (valU64 e).isSome
  | _ => False

noncomputable def args3Bool (q : Query) : Prop :=
  match q.args with
  | [a, b, c] => (valBool a).isSome ∧ (valBool b).isSome ∧ (valBool c).isSome
  | _ => False

/-! ## Contracts -/

def tyU32 : MirTy := .int .i32 false
def tyU64 : MirTy := .int .i64 false
def tyBool : MirTy := .bool

def mkContract (pre : Query → Prop) (post : Query → Out → Prop) : FnContract := {
  safetyPre := fun _ => True
  behaviorPre := pre
  postReturn := post
  postUnwind := fun _ _ => False
  effects := EffectMask.totalNormal
}

def pageIdMakeContract : FnContract :=
  mkContract args2U32 pageIdMakePost

def pageIdOwnerContract : FnContract :=
  mkContract args1U64 pageIdOwnerPost

def pageAccessContract : FnContract :=
  mkContract argsU32U64U32U64U64BB pageAccessPost

def prefixMatchContract : FnContract :=
  mkContract argsU32U32U64U64BB prefixMatchPost

def armorDecisionContract : FnContract :=
  mkContract argsU32U32BB armorDecisionPost

def keyAdmitContract : FnContract :=
  mkContract args2Bool keyAdmitPost

def dispatchGateContract : FnContract :=
  mkContract argsU32U32BB dispatchGatePost

def budgetTryReserveContract : FnContract :=
  mkContract args7U64U64U64U64U64U64U32 budgetTryReservePost

def budgetReleaseContract : FnContract :=
  mkContract args3U64U64U64U32 budgetReleasePost

def seqTryAdmitContract : FnContract :=
  mkContract args3U32 seqTryAdmitPost

def choosePrefillChunkContract : FnContract :=
  mkContract args4U32 choosePrefillChunkPost

def rdmaSlotContract : FnContract :=
  mkContract args2U32 rdmaSlotPost

def rdmaSeqAdvanceContract : FnContract :=
  mkContract args2U64B rdmaSeqAdvancePost

def rdmaTagContract : FnContract :=
  mkContract args7Tag rdmaTagPost

def rdmaCreditContract : FnContract :=
  mkContract args8Credit rdmaCreditPost

def kvQuotaAdmitContract : FnContract :=
  mkContract args5U64 kvQuotaAdmitPost

def kvEvictAllowedContract : FnContract :=
  mkContract args3Bool kvEvictAllowedPost

noncomputable def entryPageIdMake : ContractEntry :=
  { identity := "rust-path-v1::tenancy::page_id_make"
    contract := pageIdMakeContract
    signature := some { isUnsafe := false, params := [tyU32, tyU32], ret := tyU64 }
    requireInhabited := true }
noncomputable def entryPageIdOwner : ContractEntry :=
  { identity := "rust-path-v1::tenancy::page_id_owner"
    contract := pageIdOwnerContract
    signature := some { isUnsafe := false, params := [tyU64], ret := tyU32 }
    requireInhabited := true }
noncomputable def entryPageAccess : ContractEntry :=
  { identity := "rust-path-v1::tenancy::page_access_allowed"
    contract := pageAccessContract
    signature := some { isUnsafe := false
                        params := [tyU32, tyU64, tyU32, tyU64, tyU64, tyBool, tyBool]
                        ret := tyBool }
    requireInhabited := true }
noncomputable def entryPrefixMatch : ContractEntry :=
  { identity := "rust-path-v1::tenancy::prefix_match_allowed"
    contract := prefixMatchContract
    signature := some { isUnsafe := false
                        params := [tyU32, tyU32, tyU64, tyU64, tyBool, tyBool]
                        ret := tyBool }
    requireInhabited := true }
noncomputable def entryArmorDecision : ContractEntry :=
  { identity := "rust-path-v1::tenancy::armor_decision"
    contract := armorDecisionContract
    signature := some { isUnsafe := false
                        params := [tyU32, tyU32, tyBool, tyBool]
                        ret := tyU32 }
    requireInhabited := true }
noncomputable def entryKeyAdmit : ContractEntry :=
  { identity := "rust-path-v1::auth::key_admit"
    contract := keyAdmitContract
    signature := some { isUnsafe := false, params := [tyBool, tyBool], ret := tyBool }
    requireInhabited := true }
noncomputable def entryDispatchGate : ContractEntry :=
  { identity := "rust-path-v1::auth::dispatch_gate"
    contract := dispatchGateContract
    signature := some { isUnsafe := false
                        params := [tyU32, tyU32, tyBool, tyBool]
                        ret := tyBool }
    requireInhabited := true }
noncomputable def entryBudgetTryReserve : ContractEntry :=
  { identity := "rust-path-v1::budget::budget_try_reserve"
    contract := budgetTryReserveContract
    signature := some { isUnsafe := false
                        params := [tyU64, tyU64, tyU64, tyU64, tyU64, tyU64, tyU32]
                        ret := tyU64 }
    requireInhabited := true }
noncomputable def entryBudgetRelease : ContractEntry :=
  { identity := "rust-path-v1::budget::budget_release"
    contract := budgetReleaseContract
    signature := some { isUnsafe := false
                        params := [tyU64, tyU64, tyU64, tyU32]
                        ret := tyU64 }
    requireInhabited := true }
noncomputable def entrySeqTryAdmit : ContractEntry :=
  { identity := "rust-path-v1::budget::seq_try_admit"
    contract := seqTryAdmitContract
    signature := some { isUnsafe := false, params := [tyU32, tyU32, tyU32], ret := tyU32 }
    requireInhabited := true }
noncomputable def entryChoosePrefillChunk : ContractEntry :=
  { identity := "rust-path-v1::budget::choose_prefill_chunk"
    contract := choosePrefillChunkContract
    signature := some { isUnsafe := false
                        params := [tyU32, tyU32, tyU32, tyU32]
                        ret := tyU32 }
    requireInhabited := true }
noncomputable def entryRdmaSlot : ContractEntry :=
  { identity := "rust-path-v1::rdma::rdma_slot_allowed"
    contract := rdmaSlotContract
    signature := some { isUnsafe := false, params := [tyU32, tyU32], ret := tyBool }
    requireInhabited := true }
noncomputable def entryRdmaSeqAdvance : ContractEntry :=
  { identity := "rust-path-v1::rdma::rdma_seq_advance"
    contract := rdmaSeqAdvanceContract
    signature := some { isUnsafe := false
                        params := [tyU64, tyU64, tyBool], ret := tyU64 }
    requireInhabited := true }
noncomputable def entryRdmaTag : ContractEntry :=
  { identity := "rust-path-v1::rdma::rdma_tag_allowed"
    contract := rdmaTagContract
    signature := some { isUnsafe := false
                        params := [tyU32, tyU32, tyU64, tyU64, tyU32, tyU32, tyBool]
                        ret := tyBool }
    requireInhabited := true }
noncomputable def entryRdmaCredit : ContractEntry :=
  { identity := "rust-path-v1::rdma::rdma_credit_allowed"
    contract := rdmaCreditContract
    signature := some { isUnsafe := false
                        params := [tyU64, tyU64, tyBool, tyU64, tyU32, tyU32, tyU32, tyU32]
                        ret := tyBool }
    requireInhabited := true }
noncomputable def entryKvQuotaAdmit : ContractEntry :=
  { identity := "rust-path-v1::budget::kv_quota_admit"
    contract := kvQuotaAdmitContract
    signature := some { isUnsafe := false
                        params := [tyU64, tyU64, tyU64, tyU64, tyU64]
                        ret := tyBool }
    requireInhabited := true }
noncomputable def entryKvEvictAllowed : ContractEntry :=
  { identity := "rust-path-v1::budget::kv_evict_allowed"
    contract := kvEvictAllowedContract
    signature := some { isUnsafe := false
                        params := [tyBool, tyBool, tyBool], ret := tyBool }
    requireInhabited := true }

noncomputable def entries : List ContractEntry := [
  entryPageIdMake,
  entryPageIdOwner,
  entryPageAccess,
  entryPrefixMatch,
  entryArmorDecision,
  entryKeyAdmit,
  entryDispatchGate,
  entryBudgetTryReserve,
  entryBudgetRelease,
  entrySeqTryAdmit,
  entryChoosePrefillChunk,
  entryRdmaSlot,
  entryRdmaSeqAdvance,
  entryRdmaTag,
  entryRdmaCredit,
  entryKvQuotaAdmit,
  entryKvEvictAllowed
]

noncomputable def specs : Specs := ContractSpecs entries

end Spec

end
