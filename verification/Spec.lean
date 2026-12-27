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

/-! ## Purge, scheduling, Armor and speculative rollback
The entry signature and ValidEntryArgs already enforce scalar widths. Every
bit pattern of those types is covered. Nat subtraction in the lead allowance
is deliberately saturating. The chunk cost and rollback divisor are positive
wherever the contracts use division. -/

noncomputable def purgeFenceBlocksPost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [a, b] =>
    match valBool a, valBool b, outBool out with
    | some pending, some revoked, some r =>
      r = true ↔ pending = true ∨ revoked = true
    | _, _, _ => False
  | _ => False

noncomputable def entryPurgeFenceBlocks : ContractEntry :=
  { identity := "rust-path-v1::tenancy::purge_fence_blocks"
    contract := mkContract (fun _ => True) purgeFenceBlocksPost
    signature := some { isUnsafe := false
                        params := [tyBool, tyBool]
                        ret := tyBool }
    requireInhabited := true }

noncomputable def purgeReclaimCompletePost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [a, b, c] =>
    match valU64 a, valU64 b, valU64 c, outBool out with
    | some checkpoints, some pages, some refs, some r =>
      r = true ↔ checkpoints = 0 ∧ pages = 0 ∧ refs = 0
    | _, _, _, _ => False
  | _ => False

noncomputable def entryPurgeReclaimComplete : ContractEntry :=
  { identity := "rust-path-v1::tenancy::purge_reclaim_complete"
    contract := mkContract (fun _ => True) purgeReclaimCompletePost
    signature := some { isUnsafe := false
                        params := [tyU64, tyU64, tyU64]
                        ret := tyBool }
    requireInhabited := true }

noncomputable def cacheEntryAdmitPost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [a, b, c, d, e, f, g, h, i, j] =>
    match valU32 a, valU32 b, valU64 c, valU64 d,
          valBool e, valBool f, valBool g, valBool h, valBool i, valBool j, outBool out with
    | some requester, some owner, some stored, some model, some live, some tokens,
      some tokenizer, some image, some pending, some revoked, some r =>
      r = true ↔ requester = owner ∧ stored = model ∧ live = true ∧ tokens = true ∧
        tokenizer = true ∧ image = true ∧ pending = false ∧ revoked = false
    | _, _, _, _, _, _, _, _, _, _, _ => False
  | _ => False

noncomputable def entryCacheEntryAdmit : ContractEntry :=
  { identity := "rust-path-v1::tenancy::cache_entry_admit"
    contract := mkContract (fun _ => True) cacheEntryAdmitPost
    signature := some { isUnsafe := false
                        params := [tyU32, tyU32, tyU64, tyU64, tyBool, tyBool, tyBool, tyBool, tyBool, tyBool]
                        ret := tyBool }
    requireInhabited := true }

noncomputable def armorFinalDecisionPost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [a, b, c, d] =>
    match valU32 a, valBool b, valU32 c, valU32 d, outU32 out with
    | some decision, some calls, some verdict, some failure, some r =>
      (r = 1 ↔ decision = 1 ∨
        decision = 2 ∧ (calls = false ∨ verdict = 0 ∧ failure = 0)) ∧
      (r = 2 ↔ decision = 2 ∧ calls = true ∧ failure ≠ 0) ∧
      (r = 0 ↔ (decision ≠ 1 ∧ decision ≠ 2) ∨
        (decision = 2 ∧ calls = true ∧ failure = 0 ∧ verdict ≠ 0))
    | _, _, _, _, _ => False
  | _ => False

noncomputable def entryArmorFinalDecision : ContractEntry :=
  { identity := "rust-path-v1::tenancy::armor_final_decision"
    contract := mkContract (fun _ => True) armorFinalDecisionPost
    signature := some { isUnsafe := false
                        params := [tyU32, tyBool, tyU32, tyU32]
                        ret := tyU32 }
    requireInhabited := true }

noncomputable def prefillReserveFloorPost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [a, b, c] =>
    match valU32 a, valU32 b, valU32 c, outU32 out with
    | some rows, some pending, some cap, some r =>
      r = min rows (min pending cap) ∧ r ≤ rows ∧ r ≤ pending ∧ r ≤ cap ∧
      (0 < rows → 0 < pending → 0 < cap → 1 ≤ r)
    | _, _, _, _ => False
  | _ => False

noncomputable def entryPrefillReserveFloor : ContractEntry :=
  { identity := "rust-path-v1::budget::prefill_reserve_floor"
    contract := mkContract (fun _ => True) prefillReserveFloorPost
    signature := some { isUnsafe := false
                        params := [tyU32, tyU32, tyU32]
                        ret := tyU32 }
    requireInhabited := true }

noncomputable def prefillChunkBudgetPost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [a, b, c, d, e] =>
    match valU64 a, valU64 b, valU32 c, valU32 d, valU32 e, outU32 out with
    | some headroom, some cost, some floor, some cap, some remaining, some r =>
      r = min remaining (min cap (max (max 1 floor) (headroom / max 10 cost))) ∧
      r ≤ remaining ∧ r ≤ cap ∧ (r = 0 ↔ remaining = 0 ∨ cap = 0) ∧
      (0 < cap → (r = 0 ↔ remaining = 0))
    | _, _, _, _, _, _ => False
  | _ => False

noncomputable def entryPrefillChunkBudget : ContractEntry :=
  { identity := "rust-path-v1::budget::prefill_chunk_budget"
    contract := mkContract (fun _ => True) prefillChunkBudgetPost
    signature := some { isUnsafe := false
                        params := [tyU64, tyU64, tyU32, tyU32, tyU32]
                        ret := tyU32 }
    requireInhabited := true }

noncomputable def fairnessLeadAllowPost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [a, b, c, d] =>
    match valU64 a, valU64 b, valU64 c, valU32 d, outU32 out with
    | some user, some least, some cap, some offer, some r =>
      r = min offer (cap - (user - least)) ∧ r ≤ offer ∧
      (user ≤ least + cap → user + r ≤ least + cap)
    | _, _, _, _, _ => False
  | _ => False

noncomputable def entryFairnessLeadAllow : ContractEntry :=
  { identity := "rust-path-v1::budget::fairness_lead_allow"
    contract := mkContract (fun _ => True) fairnessLeadAllowPost
    signature := some { isUnsafe := false
                        params := [tyU64, tyU64, tyU64, tyU32]
                        ret := tyU32 }
    requireInhabited := true }

/-- Exact mathematical model for `token_floor_drafts` in unbounded `Nat`. -/
def tokenFloorDraftsModel (target acceptance maxK : Nat) : Nat :=
  if target ≤ 1000 ∨ acceptance = 0 then
    0
  else
    min maxK (((target - 1000) * 1000 - 1) / acceptance + 1)

noncomputable def tokenFloorDraftsPost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [a, b, c] =>
    match valU32 a, valU32 b, valU32 c, outU32 out with
    | some target, some acceptance, some maxK, some r =>
      r = tokenFloorDraftsModel target acceptance maxK ∧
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
        r ≤ tokenFloorDraftsModel target' acceptance maxK) ∧
      (∀ acceptance' : Nat, 0 < acceptance → acceptance ≤ acceptance' →
        tokenFloorDraftsModel target acceptance' maxK ≤ r)
    | _, _, _, _ => False
  | _ => False

noncomputable def entryTokenFloorDrafts : ContractEntry :=
  { identity := "rust-path-v1::budget::token_floor_drafts"
    contract := mkContract (fun _ => True) tokenFloorDraftsPost
    signature := some { isUnsafe := false
                        params := [tyU32, tyU32, tyU32]
                        ret := tyU32 }
    requireInhabited := true }

noncomputable def specValidRowsPost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [a, b] =>
    match valU32 a, valU32 b, outU32 out with
    | some rows, some emitted, some r =>
      r = min rows (max 1 emitted) ∧ (rows = 0 → r = 0) ∧
      (0 < rows → 1 ≤ r ∧ r ≤ rows)
    | _, _, _ => False
  | _ => False

noncomputable def entrySpecValidRows : ContractEntry :=
  { identity := "rust-path-v1::schedule::spec_valid_rows"
    contract := mkContract (fun _ => True) specValidRowsPost
    signature := some { isUnsafe := false
                        params := [tyU32, tyU32]
                        ret := tyU32 }
    requireInhabited := true }

noncomputable def journalRestoreCountPost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [a, b] =>
    match valU32 a, valU32 b, outU32 out with
    | some rejected, some window, some r =>
      r = min rejected window ∧ r ≤ rejected ∧ r ≤ window
    | _, _, _ => False
  | _ => False

noncomputable def entryJournalRestoreCount : ContractEntry :=
  { identity := "rust-path-v1::schedule::journal_restore_count"
    contract := mkContract (fun _ => True) journalRestoreCountPost
    signature := some { isUnsafe := false
                        params := [tyU32, tyU32]
                        ret := tyU32 }
    requireInhabited := true }

noncomputable def specPageRollbackFirstPost (q : Query) (out : Out) : Prop :=
  match q.args with
  | [a, b, c] =>
    match valU64 a, valU64 b, valU64 c, outU64 out with
    | some pos, some keep, some window, some r =>
      (keep = 0 ∨ window = 0 ∨ REJECT_U64 < pos + keep → r = REJECT_U64) ∧
      (0 < keep → 0 < window → pos + keep ≤ REJECT_U64 →
        r = (pos + keep - 1) / window + 1 ∧
        ∀ p : Nat, r ≤ p → pos + keep ≤ p * window)
    | _, _, _, _ => False
  | _ => False

noncomputable def entrySpecPageRollbackFirst : ContractEntry :=
  { identity := "rust-path-v1::schedule::spec_page_rollback_first"
    contract := mkContract (fun _ => True) specPageRollbackFirstPost
    signature := some { isUnsafe := false
                        params := [tyU64, tyU64, tyU64]
                        ret := tyU64 }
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
  entryKvEvictAllowed,
  entryPurgeFenceBlocks,
  entryPurgeReclaimComplete,
  entryCacheEntryAdmit,
  entryArmorFinalDecision,
  entryPrefillReserveFloor,
  entryPrefillChunkBudget,
  entryFairnessLeadAllow,
  entryTokenFloorDrafts,
  entrySpecValidRows,
  entryJournalRestoreCount,
  entrySpecPageRollbackFirst
]

noncomputable def specs : Specs := ContractSpecs entries

end Spec

end
