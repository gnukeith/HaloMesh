//! Strict user isolation for cache pages, prefix matching, and Tool Armor.
//!
//! User IDs are allocated monotonically and never reused. A page ID packs the
//! owner user ID in its high 32 bits and a per-owner slot in its low 32 bits.
//! Cache lookups happen inside a per-user tree, and every reuse additionally
//! re-checks the scalar predicates below as defense in depth.

/// Pack a user-owned page ID from the owner user ID and a per-owner slot.
///
/// The owner occupies the high 32 bits so [`page_id_owner`] round-trips it
/// without consulting any wrapper-side metadata.
#[inline]
pub fn page_id_make(owner: u32, slot: u32) -> u64 {
    ((owner as u64) << 32) + (slot as u64)
}

/// Extract the owner user ID encoded in a page ID.
#[inline]
pub fn page_id_owner(page_id: u64) -> u32 {
    (page_id >> 32) as u32
}

/// Decide whether `requester` may read a cached KV page.
///
/// Returns `true` only when the page is live, its exact token-block hash
/// matched, it belongs to the requested model path, and both the stored owner
/// metadata and the page ID owner bits equal the requester. The bitwise
/// conjunction is deliberate: it checks every condition with no early exit.
#[inline]
pub fn page_access_allowed(
    requester: u32,
    page_id: u64,
    stored_owner: u32,
    stored_model: u64,
    request_model: u64,
    page_live: bool,
    hash_match: bool,
) -> bool {
    page_live
        & hash_match
        & (stored_owner == requester)
        & (stored_model == request_model)
        & (((page_id >> 32) as u32) == requester)
}

/// Decide whether a cached prefix entry may be matched for `requester`.
///
/// Same ownership/model/liveness contract as [`page_access_allowed`], without a
/// page ID (used while walking the per-user prefix tree).
#[inline]
pub fn prefix_match_allowed(
    requester: u32,
    stored_owner: u32,
    stored_model: u64,
    request_model: u64,
    token_hash_equal: bool,
    page_live: bool,
) -> bool {
    page_live & token_hash_equal & (stored_owner == requester) & (stored_model == request_model)
}

/// Decide whether Tool Armor runs for a request.
///
/// Returns `0` to deny a cross-user request (the key and request must agree),
/// `1` for an explicit per-request opt-out or a key whose default is off, and
/// `2` when Armor must run. A request-level `opt_out` never changes the key's
/// stored default and cannot affect another user's request.
#[inline]
pub fn armor_decision(key_user: u32, request_user: u32, armor_default: bool, opt_out: bool) -> u32 {
    if key_user != request_user {
        return 0;
    }
    if !armor_default | opt_out {
        return 1;
    }
    2
}

/// Block new leases as soon as a purge starts or the requesting key is revoked.
#[inline]
pub fn purge_fence_blocks(purge_pending: bool, key_revoked: bool) -> bool {
    purge_pending | key_revoked
}

/// A purge fence may drop only after all owned state and outstanding references drain.
#[inline]
pub fn purge_reclaim_complete(live_checkpoints: u64, live_pages: u64, pending_refs: u64) -> bool {
    (live_checkpoints == 0) & (live_pages == 0) & (pending_refs == 0)
}

/// Recheck checkpoint identity and both revocation fences before leasing it.
/// The caller compares full token sequences, tokenizer hashes and image fingerprints.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn cache_entry_admit(
    requester: u32,
    owner: u32,
    stored_model: u64,
    request_model: u64,
    live: bool,
    hash_match: bool,
    tokenizer_match: bool,
    image_match: bool,
    purge_pending: bool,
    key_revoked: bool,
) -> bool {
    (requester == owner)
        & (stored_model == request_model)
        & live
        & hash_match
        & tokenizer_match
        & image_match
        & !purge_pending
        & !key_revoked
}

/// Finish an [`armor_decision`]. Return 0 for denial, 1 for allowance, 2 for
/// worker failure. A failed check has no usable verdict, even if one was supplied.
#[inline]
pub fn armor_final_decision(
    decision: u32,
    has_tool_calls: bool,
    verdict: u32,
    failure: u32,
) -> u32 {
    if decision == 1 {
        return 1;
    }
    if decision != 2 {
        return 0;
    }
    if !has_tool_calls {
        return 1;
    }
    if failure != 0 {
        return 2;
    }
    if verdict == 0 { 1 } else { 0 }
}
