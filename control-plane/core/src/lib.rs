//! Pointer-free scalar core for the HaloMesh control plane.
//!
//! Every function here is a pure decision predicate or arithmetic guard over
//! `u32`, `u64`, `bool`, and `u128` intermediates so the Anneal verification
//! pipeline can prove all three mandatory HaloMesh invariants:
//!
//! 1. Strict user isolation: page IDs encode their owner, every cache reuse
//!    re-checks ownership + model + liveness, and Armor opt-out state is
//!    decided per request without mutating the key default.
//! 2. Revoked API keys never enter the scheduler or model hardware.
//! 3. Total memory and batch bounds: reservations fail closed if the live
//!    accounting is already broken, and decode/speculative-verify tokens are
//!    reserved before any prefill chunk is chosen.
//!
//! This crate has zero dependencies, forbids `unsafe`, and never allocates.

#![no_std]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Tenancy and per-user cache isolation guards.
pub mod tenancy;
/// API key admission and scheduler dispatch guards.
pub mod auth;
/// Memory budget and batch admission guards.
pub mod budget;
/// RDMA control-ring receive guards.
pub mod rdma;
pub mod schedule;
pub use schedule::{journal_restore_count, spec_page_rollback_first, spec_valid_rows};

pub use auth::{dispatch_gate, key_admit};
pub use budget::{
    REJECT_U32, REJECT_U64, budget_release, budget_try_reserve, choose_prefill_chunk,
    fairness_lead_allow, kv_evict_allowed, kv_quota_admit, prefill_chunk_budget,
    prefill_reserve_floor, seq_try_admit, token_floor_drafts,
};
pub use rdma::{
    RDMA_REJECT_U64, rdma_credit_allowed, rdma_seq_advance, rdma_slot_allowed, rdma_tag_allowed,
};
pub use tenancy::{
    armor_decision, armor_final_decision, cache_entry_admit, page_access_allowed, page_id_make,
    page_id_owner, prefix_match_allowed, purge_fence_blocks, purge_reclaim_complete,
};
