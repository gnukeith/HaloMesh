//! Total memory budget and batch admission guards.
//!
//! Every byte of the per-node model budget is accounted in exactly four terms:
//! resident backbone weights, the speculative drafter, the paged KV/prefix
//! cache (pool `0`), and the in-RAM Engram hot-row cache (pool `1`). The
//! control plane must never let the sum exceed `node_budget`, and a broken
//! existing invariant makes every reservation fail closed.

/// Sentinel returned by [`budget_try_reserve`] and [`budget_release`] on
/// refusal, and by [`budget_release`] for an invalid pool or zero delta.
pub const REJECT_U64: u64 = u64::MAX;

/// Sentinel returned by [`seq_try_admit`] when a sequence cannot be admitted.
pub const REJECT_U32: u32 = u32::MAX;

/// Try to reserve `delta` bytes in pool `0` (KV/prefix cache) or `1` (Engram
/// hot-row cache).
///
/// Returns the selected pool's new byte usage on success, or [`REJECT_U64`]
/// when the pool is invalid, `delta` is zero, the live accounting already
/// exceeds `node_budget`, or the reservation would exceed `node_budget`.
/// All sums use `u128` so no intermediate can overflow.
#[inline]
pub fn budget_try_reserve(
    backbone: u64,
    drafter: u64,
    kv_used: u64,
    engram_used: u64,
    node_budget: u64,
    delta: u64,
    pool: u32,
) -> u64 {
    if (pool > 1) | (delta == 0) {
        return REJECT_U64;
    }
    let base = backbone as u128 + drafter as u128 + kv_used as u128 + engram_used as u128;
    let budget = node_budget as u128;
    if base > budget {
        return REJECT_U64;
    }
    if base + delta as u128 > budget {
        return REJECT_U64;
    }
    let used = if pool == 0 { kv_used } else { engram_used };
    let next = used as u128 + delta as u128;
    if next >= REJECT_U64 as u128 {
        return REJECT_U64;
    }
    next as u64
}

/// Release `delta` bytes from pool `0` (KV/prefix cache) or `1` (Engram
/// hot-row cache).
///
/// Returns the selected pool's new byte usage, or [`REJECT_U64`] for an
/// invalid pool, zero delta, or a release larger than the current usage.
#[inline]
pub fn budget_release(kv_used: u64, engram_used: u64, delta: u64, pool: u32) -> u64 {
    if (pool > 1) | (delta == 0) {
        return REJECT_U64;
    }
    let used = if pool == 0 { kv_used } else { engram_used };
    if delta > used {
        return REJECT_U64;
    }
    used - delta
}

/// Decide whether `delta` KV bytes fit inside both the per-user soft quota and
/// the global KV limit.
///
/// All sums use `u128`, so a huge delta fails closed instead of wrapping. The
/// guard protects another user's cached prefix: a user whose own usage is at
/// or above its quota cannot reserve more, regardless of global headroom.
#[inline]
pub fn kv_quota_admit(
    user_used: u64,
    user_quota: u64,
    global_used: u64,
    global_limit: u64,
    delta: u64,
) -> bool {
    (delta != 0)
        & (user_used as u128 + delta as u128 <= user_quota as u128)
        & (global_used as u128 + delta as u128 <= global_limit as u128)
}

/// Decide whether an unpinned victim page may be evicted to satisfy a request.
///
/// A requester may always evict its own unpinned pages. Another user's page is
/// eligible only when that user is over its soft quota, so User A's swarm can
/// never evict User B's in-quota hot prefix.
#[inline]
pub fn kv_evict_allowed(same_user: bool, victim_over_quota: bool, victim_pinned: bool) -> bool {
    (!victim_pinned) & (same_user | victim_over_quota)
}

/// Admit `incoming` sequences only when the resulting running count stays
/// within `max_seqs` and below the [`REJECT_U32`] sentinel.
///
/// Returns the new running count or [`REJECT_U32`] on refusal.
#[inline]
pub fn seq_try_admit(running: u32, incoming: u32, max_seqs: u32) -> u32 {
    let sum = running as u64 + incoming as u64;
    if (sum > max_seqs as u64) | (sum >= REJECT_U32 as u64) {
        return REJECT_U32;
    }
    sum as u32
}

/// Choose how many pending prefill tokens fit in this step after reserving
/// decode and speculative-verification tokens.
///
/// `decode_reserved` includes both decode tokens and speculative verify slots
/// and is served first. Prefill receives at most `pending`, `chunk_cap`, and
/// the leftover room in `max_batch_tokens`. If `decode_reserved` already
/// exceeds `max_batch_tokens`, prefill receives `0` (fail closed: decode and
/// verify can never be displaced).
#[inline]
pub fn choose_prefill_chunk(
    pending: u32,
    decode_reserved: u32,
    max_batch_tokens: u32,
    chunk_cap: u32,
) -> u32 {
    if decode_reserved > max_batch_tokens {
        return 0;
    }
    let room = max_batch_tokens - decode_reserved;
    let mut c = pending;
    if c > chunk_cap {
        c = chunk_cap;
    }
    if c > room {
        c = room;
    }
    c
}

/// Reserve at most one prefill row per waiting user before assigning decode rows.
#[inline]
pub fn prefill_reserve_floor(rows_left: u32, pending_users: u32, max_floor: u32) -> u32 {
    let rows = if rows_left < pending_users {
        rows_left
    } else {
        pending_users
    };
    if rows < max_floor { rows } else { max_floor }
}

/// Budget in microseconds, with a minimum cost of 10 µs per token.
/// A nonzero cap guarantees progress even if the time estimate fits no tokens.
/// The caller chooses a one-token floor for latency-sensitive mixed batches.
#[inline]
pub fn prefill_chunk_budget(
    headroom_us: u64,
    prefill_us_per_tok: u64,
    min_chunk: u32,
    max_chunk: u32,
    remaining: u32,
) -> u32 {
    let cost = if prefill_us_per_tok < 10 {
        10
    } else {
        prefill_us_per_tok
    };
    let raw = headroom_us / cost;
    let cap = if remaining < max_chunk {
        remaining
    } else {
        max_chunk
    };
    if raw >= cap as u64 {
        return cap;
    }
    let floor = if min_chunk == 0 { 1 } else { min_chunk };
    if raw >= floor as u64 {
        return raw as u32;
    }
    if floor < cap { floor } else { cap }
}

/// Limit speculative drafts by the user's token lead over the least-served peer.
#[inline]
pub fn fairness_lead_allow(
    user_committed: u64,
    min_committed: u64,
    lead_cap: u64,
    offer: u32,
) -> u32 {
    let lead = if user_committed > min_committed {
        user_committed - min_committed
    } else {
        0
    };
    if lead >= lead_cap {
        return 0;
    }
    let room = lead_cap - lead;
    if room < offer as u64 {
        room as u32
    } else {
        offer
    }
}
