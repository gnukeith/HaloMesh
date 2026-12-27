//! Multi-user DRR fair scheduling, ragged adaptive K* speculative batching,
//! temporal GPU_DECODE / FABRIC_BURST isolation, and verified dispatch gates.
//!
//! Every batch submission enforces the proven scalar guards:
//! - `halomesh_core::dispatch_gate` (live key check + user ownership)
//! - `halomesh_core::seq_try_admit` (active sequence capacity bound)
//! - `halomesh_core::choose_prefill_chunk` (decode-first batch token bound)
//! - `halomesh_core::budget_try_reserve` / `budget_release` via RAII drop
//!   guards so panics or early returns never leak memory or sequence slots.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::ffi::{
    Backend, BackendCompletion, BackendCompletionFn, BackendError, BatchRequest, BatchResult,
    DispatchTicket, ImageRecord, PrefixAttach, SamplingParams, TokenSink,
};
use crate::keys::{AuthContext, KeyStore};
use crate::prefix::{
    ACTIVE_WINDOW_RING_BYTES, BudgetError, COMPRESSOR_STATE_BYTES, MemoryBudget, POOL_ENGRAM,
    POOL_KV,
};
use crate::session::SessionRequest;
use crate::speculation::{SpecConfig, SuffixSpeculator};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::template::DsmlTemplatePlan;

/// Per-active-sequence resident state (sliding-window ring + compressor state).
pub const ACTIVE_SEQ_STATE_BYTES: u64 = ACTIVE_WINDOW_RING_BYTES + COMPRESSOR_STATE_BYTES;
/// ABI `hm_step_slot_t::token_count` for verify slots is at most 8.
pub const MAX_VERIFY_TOKENS_PER_SLOT: u32 = 8;
pub const MAX_VERIFY_TOKENS_PER_BATCH: u32 = 512;
pub const MAX_SPEC_K: u32 = MAX_VERIFY_TOKENS_PER_SLOT;
pub const DEFAULT_MAX_CONTEXT_TOKENS: usize = 1_048_576;
pub const DEFAULT_MAX_SEQS: u32 = 256;
pub const DEFAULT_SUFFIX_MAX_K: u32 = 128;
pub const MAX_SUFFIX_K: u32 = 512;
/// Bounded token lead across concurrent ready decoders. One high-acceptance
/// suffix coder cannot run away and starve interactive peers.
pub const DEFAULT_FAIRNESS_LEAD_CAP: u32 = 3;
pub const MAX_FAIRNESS_LEAD_CAP: u32 = 512;
/// Per-stream draft ceiling under token-floor fairness. Solo decode keeps its
/// full suffix/template budget; contended decode spends at most this many rows
/// per stream so one stream cannot inflate every peer's step latency.
pub const DEFAULT_FAIRNESS_MAX_DRAFTS: u32 = MAX_SPEC_K;
pub const MAX_FAIRNESS_MAX_DRAFTS: u32 = MAX_SPEC_K;
/// Bounded DRR slice served to one prefill user while peers wait.
pub const MIN_DRR_PREFILL_QUANTUM: u32 = 256;
pub const DEFAULT_DRR_PREFILL_QUANTUM: u32 = 1024;
pub const MAX_DRR_PREFILL_QUANTUM: u32 = 4096;
/// Bounded background edit-view tokenization/commit workers per scheduler.
pub const DEFAULT_EDIT_VIEW_CONCURRENCY: usize = 4;

/// Worker-side fairness knobs shared by decode draft seeding and DRR prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FairnessConfig {
    pub lead_cap: u32,
    pub max_drafts: u32,
    pub drr_prefill_quantum: u32,
}

impl Default for FairnessConfig {
    fn default() -> Self {
        Self {
            lead_cap: DEFAULT_FAIRNESS_LEAD_CAP,
            max_drafts: DEFAULT_FAIRNESS_MAX_DRAFTS,
            drr_prefill_quantum: DEFAULT_DRR_PREFILL_QUANTUM,
        }
    }
}

impl FairnessConfig {
    pub fn clamped(mut self) -> Self {
        self.lead_cap = self.lead_cap.clamp(1, MAX_FAIRNESS_LEAD_CAP);
        self.max_drafts = self.max_drafts.clamp(1, MAX_FAIRNESS_MAX_DRAFTS);
        self.drr_prefill_quantum = self
            .drr_prefill_quantum
            .clamp(MIN_DRR_PREFILL_QUANTUM, MAX_DRR_PREFILL_QUANTUM);
        self
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SchedulerConfig {
    pub max_seqs: u32,
    pub max_batch_tokens: u32,
    pub prefill_chunk_cap: u32,
    pub max_context_tokens: usize,
    pub tokenizer_fingerprint: [u8; 32],
    pub suffix_max_k: u32,
    pub fairness_lead_cap: u32,
    pub fairness_max_drafts: u32,
    pub drr_prefill_quantum: u32,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_seqs: DEFAULT_MAX_SEQS,
            max_batch_tokens: 8192,
            prefill_chunk_cap: 512,
            max_context_tokens: DEFAULT_MAX_CONTEXT_TOKENS,
            tokenizer_fingerprint: [0; 32],
            suffix_max_k: DEFAULT_SUFFIX_MAX_K,
            fairness_lead_cap: DEFAULT_FAIRNESS_LEAD_CAP,
            fairness_max_drafts: DEFAULT_FAIRNESS_MAX_DRAFTS,
            drr_prefill_quantum: DEFAULT_DRR_PREFILL_QUANTUM,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum SchedulerError {
    KeyRevoked,
    Capacity,
    ContextExceeded,
    FabricBusy,
    Budget(BudgetError),
    Backend(BackendError),
    Invalid,
}

impl fmt::Display for SchedulerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::KeyRevoked => write!(f, "API key is revoked or not dispatchable"),
            Self::Capacity => write!(f, "sequence capacity exceeded"),
            Self::ContextExceeded => write!(
                f,
                "prompt plus reserved output exceeds the configured context window"
            ),
            Self::FabricBusy => write!(f, "fabric gate busy with FABRIC_BURST"),
            Self::Budget(err) => write!(f, "memory budget rejected batch: {err:?}"),
            Self::Backend(err) => write!(f, "backend error: {err:?}"),
            Self::Invalid => write!(f, "invalid scheduler request"),
        }
    }
}

impl std::error::Error for SchedulerError {}

/// Temporal isolation gate between GPU decode and CPU/NPU bursts.
pub struct FabricGate {
    state: Mutex<FabricState>,
    cv: Condvar,
}

struct FabricState {
    decode_active: u32,
    burst_active: bool,
    burst_waiting: u32,
}

pub struct DecodeGuard<'a> {
    gate: &'a FabricGate,
}

pub struct BurstGuard<'a> {
    gate: &'a FabricGate,
}

/// One engine step's short-lived GPU-decode lease. Released between steps so
/// Tool Armor bursts get a clean pause boundary instead of timing out.
pub struct StepGuard<'a> {
    gate: &'a FabricGate,
}

impl FabricGate {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(FabricState {
                decode_active: 0,
                burst_active: false,
                burst_waiting: 0,
            }),
            cv: Condvar::new(),
        }
    }

    pub fn try_enter_decode(&self) -> Option<DecodeGuard<'_>> {
        let mut state = match self.state.lock() {
            Ok(state) => state,
            Err(poisoned) => poisoned.into_inner(),
        };
        if state.burst_active || state.burst_waiting > 0 {
            return None;
        }
        state.decode_active = state.decode_active.saturating_add(1);
        Some(DecodeGuard { gate: self })
    }

    pub fn try_acquire_burst(&self) -> Option<BurstGuard<'_>> {
        let mut state = match self.state.lock() {
            Ok(state) => state,
            Err(poisoned) => poisoned.into_inner(),
        };
        if state.burst_active || state.burst_waiting > 0 || state.decode_active > 0 {
            return None;
        }
        state.burst_active = true;
        Some(BurstGuard { gate: self })
    }

    /// Acquire the fabric for a single engine step. Waiting bursts are handed
    /// the fabric at the next step boundary.
    pub fn begin_step(&self) -> StepGuard<'_> {
        let mut state = match self.state.lock() {
            Ok(state) => state,
            Err(poisoned) => poisoned.into_inner(),
        };
        loop {
            if state.burst_active {
                state = match self.cv.wait(state) {
                    Ok(guard) => guard,
                    Err(poisoned) => poisoned.into_inner(),
                };
                continue;
            }
            if state.burst_waiting > 0 {
                if state.decode_active == 0 {
                    self.cv.notify_all();
                }
                state = match self.cv.wait(state) {
                    Ok(guard) => guard,
                    Err(poisoned) => poisoned.into_inner(),
                };
                continue;
            }
            state.decode_active = state.decode_active.saturating_add(1);
            return StepGuard { gate: self };
        }
    }

    /// Wait for a quiet GPU window within `timeout`, then take a burst lease.
    /// A waiting burst blocks new decodes so continuous load cannot starve Armor.
    pub fn acquire_burst_timeout(&self, timeout: Duration) -> Option<BurstGuard<'_>> {
        self.acquire_burst_until(Instant::now() + timeout, || false)
    }

    /// Wait for a quiet GPU window until `deadline`, aborting promptly when
    /// `cancelled` becomes true so a cancelled Armor request cannot leak a
    /// pending or active burst lease.
    pub fn acquire_burst_until<F>(&self, deadline: Instant, cancelled: F) -> Option<BurstGuard<'_>>
    where
        F: Fn() -> bool,
    {
        let mut state = match self.state.lock() {
            Ok(state) => state,
            Err(poisoned) => poisoned.into_inner(),
        };
        if cancelled() {
            return None;
        }
        state.burst_waiting = state.burst_waiting.saturating_add(1);
        let mut acquired = false;
        loop {
            if cancelled() {
                break;
            }
            if !state.burst_active && state.decode_active == 0 {
                state.burst_active = true;
                acquired = true;
                break;
            }
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let slice = (deadline - now).min(Duration::from_millis(5));
            state = match self.cv.wait_timeout(state, slice) {
                Ok((guard, _)) => guard,
                Err(poisoned) => poisoned.into_inner().0,
            };
        }
        state.burst_waiting = state.burst_waiting.saturating_sub(1);
        if !acquired {
            self.cv.notify_all();
            return None;
        }
        Some(BurstGuard { gate: self })
    }

    /// Wake waiting bursts so deadline/cancellation checks run immediately.
    pub fn notify_waiters(&self) {
        let _state = match self.state.lock() {
            Ok(state) => state,
            Err(poisoned) => poisoned.into_inner(),
        };
        self.cv.notify_all();
    }

    pub fn decode_active(&self) -> u32 {
        match self.state.lock() {
            Ok(state) => state.decode_active,
            Err(poisoned) => poisoned.into_inner().decode_active,
        }
    }

    pub fn burst_active(&self) -> bool {
        match self.state.lock() {
            Ok(state) => state.burst_active,
            Err(poisoned) => poisoned.into_inner().burst_active,
        }
    }

    pub fn burst_waiting(&self) -> u32 {
        match self.state.lock() {
            Ok(state) => state.burst_waiting,
            Err(poisoned) => poisoned.into_inner().burst_waiting,
        }
    }
}

impl Default for FabricGate {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for DecodeGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut state) = self.gate.state.lock() {
            state.decode_active = state.decode_active.saturating_sub(1);
            self.gate.cv.notify_all();
        }
    }
}

impl Drop for StepGuard<'_> {
    fn drop(&mut self) {
        let mut state = match self.gate.state.lock() {
            Ok(state) => state,
            Err(poisoned) => poisoned.into_inner(),
        };
        state.decode_active = state.decode_active.saturating_sub(1);
        self.gate.cv.notify_all();
    }
}

impl Drop for BurstGuard<'_> {
    fn drop(&mut self) {
        // Recover a poisoned mutex so an unwinding Armor worker can never
        // strand the fabric in `burst_active = true`.
        let mut state = match self.gate.state.lock() {
            Ok(state) => state,
            Err(poisoned) => poisoned.into_inner(),
        };
        state.burst_active = false;
        self.gate.cv.notify_all();
    }
}

/// Per-stream EWMA acceptance tracker in permille.
///
/// Starts from a decayed Beta prior of 0.5 so a stream that is temporarily
/// scheduled with zero drafts never freezes at zero acceptance. Observations
/// treat every emitted token past the anchor as one accepted draft.
#[derive(Debug, Clone, Copy)]
pub struct AcceptanceEma {
    success: f64,
    attempts: f64,
}

impl Default for AcceptanceEma {
    fn default() -> Self {
        Self::new()
    }
}

impl AcceptanceEma {
    pub fn new() -> Self {
        Self {
            success: 1.0,
            attempts: 2.0,
        }
    }

    /// Current acceptance probability in permille, clamped to `150..=950`.
    pub fn permille(&self) -> u32 {
        let ratio = (self.success + 1.0) / (self.attempts + 2.0);
        (ratio.clamp(0.15, 0.95) * 1000.0).round() as u32
    }

    /// Fold one decode step's offered drafts and emitted tokens into the EWMA.
    pub fn observe(&mut self, offered: u32, emitted: u32) {
        let accepted = u64::from(emitted.saturating_sub(1).min(offered)) as f64;
        self.success = self.success * 0.98 + accepted;
        self.attempts = self.attempts * 0.98 + f64::from(offered);
    }
}

/// One planning entry for the token-floor draft allocator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FairnessStream {
    /// Cumulative committed tokens for this stream/user (for `fairness_lead_allow`).
    pub committed: u64,
    /// EWMA draft acceptance in permille (`1000` = every draft accepted).
    pub acceptance_permille: u32,
    /// Number of active decode sequences sharing this entry (rows = weight * drafts).
    pub weight: u32,
    /// Per-sequence draft cap available this step.
    pub max_drafts: u32,
}

/// Per-entry token-floor grant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FairnessGrant {
    /// Draft count per sequence (the requested `k_star`).
    pub drafts_per_seq: u32,
    /// Verification rows actually granted (`<= weight * max_drafts`).
    pub draft_rows: u32,
}

/// Result of one token-floor draft allocation step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FairnessAllocation {
    pub target_permille: u32,
    pub grants: Vec<FairnessGrant>,
    /// Streams whose draft offer was reduced by the token-lead cap.
    pub lead_capped: u32,
    pub min_committed: u64,
    pub max_committed: u64,
}

/// Allocate verification rows so every active stream targets the same expected
/// committed-token floor, bounded by the token lead over the slowest stream.
///
/// Uses the Anneal-verified `token_floor_drafts` primitive for per-stream draft
/// counts and `fairness_lead_allow` to keep an ahead stream from running away.
/// The returned grants never exceed `row_budget`.
pub fn allocate_token_floor_drafts(
    streams: &[FairnessStream],
    row_budget: u32,
    lead_cap: u32,
) -> FairnessAllocation {
    if streams.is_empty() {
        return FairnessAllocation {
            target_permille: 1000,
            grants: Vec::new(),
            lead_capped: 0,
            min_committed: 0,
            max_committed: 0,
        };
    }
    let min_committed = streams
        .iter()
        .map(|stream| stream.committed)
        .min()
        .unwrap_or(0);
    let max_committed = streams
        .iter()
        .map(|stream| stream.committed)
        .max()
        .unwrap_or(0);
    let mut allowed_rows = Vec::with_capacity(streams.len());
    let mut lead_capped = 0u32;
    for stream in streams {
        let offer = if stream.weight == 0 || stream.max_drafts == 0 {
            0
        } else {
            u64::from(stream.weight)
                .saturating_mul(u64::from(stream.max_drafts))
                .min(u64::from(u32::MAX)) as u32
        };
        let allowed = if offer == 0 {
            0
        } else if lead_cap == 0 {
            offer
        } else {
            halomesh_core::fairness_lead_allow(
                stream.committed,
                min_committed,
                u64::from(lead_cap),
                offer,
            )
        };
        if allowed < offer {
            lead_capped = lead_capped.saturating_add(1);
        }
        allowed_rows.push(allowed);
    }
    let participants: Vec<(u64, u32, u64)> = streams
        .iter()
        .zip(&allowed_rows)
        .filter_map(|(stream, &allowed)| {
            let weight = u64::from(stream.weight);
            let acceptance = stream.acceptance_permille.min(1000);
            if stream.max_drafts == 0 || allowed == 0 || weight == 0 || acceptance == 0 {
                return None;
            }
            Some((u64::from(acceptance), stream.max_drafts, u64::from(allowed)))
        })
        .collect();
    if participants.is_empty() || row_budget == 0 {
        return FairnessAllocation {
            target_permille: 1000,
            grants: vec![
                FairnessGrant {
                    drafts_per_seq: 0,
                    draft_rows: 0,
                };
                streams.len()
            ],
            lead_capped,
            min_committed,
            max_committed,
        };
    }
    // Reach uses each stream's desired per-sequence cap rather than its
    // lead-capped allowance: an ahead/lead-capped leader must not drag the
    // common target down and throttle laggard peers that need catch-up drafts.
    // Streams denied by the lead cap (allowed == 0) cannot use drafts and are
    // skipped; a fully capped set falls back to the 1.000 anchor floor.
    let mut upper = u64::MAX;
    for (stream, &allowed) in streams.iter().zip(&allowed_rows) {
        if stream.max_drafts == 0 || allowed == 0 || stream.weight == 0 {
            continue;
        }
        let acceptance = u64::from(stream.acceptance_permille.min(1000));
        if acceptance == 0 {
            continue;
        }
        let reach = 1000u64.saturating_add(acceptance.saturating_mul(u64::from(stream.max_drafts)));
        upper = upper.min(reach);
    }
    let upper = upper.clamp(1000, u64::from(u32::MAX)) as u32;
    let need_rows = |target: u32| -> u64 {
        streams
            .iter()
            .zip(&allowed_rows)
            .map(|(stream, &allowed)| {
                if stream.max_drafts == 0 || allowed == 0 || stream.weight == 0 {
                    return 0u64;
                }
                let acceptance = stream.acceptance_permille.min(1000);
                let drafts =
                    halomesh_core::token_floor_drafts(target, acceptance, stream.max_drafts);
                u64::from(drafts)
                    .saturating_mul(u64::from(stream.weight))
                    .min(u64::from(allowed))
            })
            .sum()
    };
    let budget = u64::from(row_budget);
    let mut lo = 1000u32;
    let mut hi = upper.max(1000);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if need_rows(mid) <= budget {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let target_permille = lo;
    let mut grants: Vec<FairnessGrant> = streams
        .iter()
        .zip(&allowed_rows)
        .map(|(stream, &allowed)| {
            if stream.max_drafts == 0 || allowed == 0 || stream.weight == 0 {
                return FairnessGrant {
                    drafts_per_seq: 0,
                    draft_rows: 0,
                };
            }
            let acceptance = stream.acceptance_permille.min(1000);
            let drafts =
                halomesh_core::token_floor_drafts(target_permille, acceptance, stream.max_drafts);
            let rows = u64::from(drafts)
                .saturating_mul(u64::from(stream.weight))
                .min(u64::from(allowed)) as u32;
            let per_seq = if rows == 0 {
                0
            } else {
                rows.div_ceil(stream.weight).min(drafts)
            };
            FairnessGrant {
                drafts_per_seq: per_seq,
                draft_rows: rows,
            }
        })
        .collect();
    if target_permille == 1000 && row_budget > 0 {
        // Tiny-budget progress guarantee: hand out at most one row per
        // sequence (bounded by weight) to eligible streams in order while the
        // common floor stays at the anchor token.
        let mut remaining = row_budget;
        for ((grant, &allowed), stream) in grants.iter_mut().zip(&allowed_rows).zip(streams.iter())
        {
            if remaining == 0 {
                break;
            }
            if stream.acceptance_permille == 0
                || stream.weight == 0
                || stream.max_drafts == 0
                || allowed == 0
            {
                continue;
            }
            let rows = remaining.min(allowed).min(stream.weight);
            if rows > 0 {
                grant.drafts_per_seq = 1;
                grant.draft_rows = rows;
                remaining -= rows;
            }
        }
    }
    FairnessAllocation {
        target_permille,
        grants,
        lead_capped,
        min_committed,
        max_committed,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingUserWork {
    pub user_id: u32,
    pub pending_prefill_tokens: u32,
    pub active_decodes: u32,
    pub acceptance_permille: u32,
    pub coalesced_tool_prefill: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanEntry {
    pub user_id: u32,
    pub decode_rows: u32,
    pub k_star: u32,
    pub prefill_tokens: u32,
    pub free_decode_ride_along: u32,
}

/// Multi-user deficit round-robin prefill planner with global decode-first
/// reservation, per-slot verify caps, deficit carry, and a rotating cursor.
pub struct DrrPlanner {
    order: VecDeque<u32>,
    /// Cumulative DRR credit carried across calls (positive = owed service).
    credit: HashMap<u32, i64>,
    /// Cumulative planned decode rows per user (service floor tracking).
    service: HashMap<u32, u64>,
    quantum: u32,
    lead_cap: u32,
    cursor: usize,
}

impl DrrPlanner {
    pub fn new(quantum: u32) -> Self {
        Self::with_lead_cap(quantum, DEFAULT_FAIRNESS_LEAD_CAP)
    }

    pub fn with_lead_cap(quantum: u32, lead_cap: u32) -> Self {
        Self {
            order: VecDeque::new(),
            credit: HashMap::new(),
            service: HashMap::new(),
            quantum: quantum.max(1),
            lead_cap,
            cursor: 0,
        }
    }

    pub fn quantum(&self) -> u32 {
        self.quantum
    }

    pub fn lead_cap(&self) -> u32 {
        self.lead_cap
    }

    fn rotated_order(&self, users: &[u32]) -> Vec<u32> {
        let n = users.len();
        if n == 0 {
            return Vec::new();
        }
        let start = self.cursor % n;
        let mut out = Vec::with_capacity(n);
        for offset in 0..n {
            out.push(users[(start + offset) % n]);
        }
        out
    }

    pub fn plan(
        &mut self,
        work: &[PendingUserWork],
        max_batch_tokens: u32,
        chunk_cap: u32,
        spec_max_k: u32,
    ) -> Vec<PlanEntry> {
        #[derive(Default)]
        struct Agg {
            pending: u32,
            decodes: u32,
            acceptance_sum: u64,
            sessions: u32,
            coalesced: bool,
        }
        let mut aggregated: HashMap<u32, Agg> = HashMap::new();
        for item in work {
            if !self.order.contains(&item.user_id) {
                self.order.push_back(item.user_id);
                self.credit.insert(item.user_id, 0);
            }
            let agg = aggregated.entry(item.user_id).or_default();
            agg.pending = agg.pending.saturating_add(item.pending_prefill_tokens);
            agg.decodes = agg.decodes.saturating_add(item.active_decodes);
            agg.acceptance_sum = agg
                .acceptance_sum
                .saturating_add(u64::from(item.acceptance_permille.min(1000)));
            agg.sessions = agg.sessions.saturating_add(1);
            agg.coalesced |= item.coalesced_tool_prefill;
        }
        let active: HashSet<u32> = aggregated.keys().copied().collect();
        self.order.retain(|user| active.contains(user));
        self.credit.retain(|user, _| active.contains(user));
        self.service.retain(|user, _| active.contains(user));
        let decode_active: HashSet<u32> = aggregated
            .iter()
            .filter(|(_, agg)| agg.decodes > 0)
            .map(|(&user, _)| user)
            .collect();
        let floor_service = self
            .service
            .iter()
            .filter(|(user, _)| decode_active.contains(user))
            .map(|(_, service)| *service)
            .min()
            .unwrap_or(0);
        for &user in self.order.iter() {
            if decode_active.contains(&user) {
                self.service.entry(user).or_insert(floor_service);
            }
        }
        let order: Vec<u32> = self.order.iter().copied().collect();
        let rotating = self.rotated_order(&order);

        let mut entries: HashMap<u32, PlanEntry> = order
            .iter()
            .map(|&user| {
                (
                    user,
                    PlanEntry {
                        user_id: user,
                        decode_rows: 0,
                        k_star: 0,
                        prefill_tokens: 0,
                        free_decode_ride_along: 0,
                    },
                )
            })
            .collect();

        // Reserve a guaranteed prefill floor before decode/verify can consume
        // the whole step. With max_batch_tokens >= 2 any pending prefill gets
        // at least one row per step (rotating across pending users).
        let pending_prefill_users =
            aggregated.values().filter(|agg| agg.pending > 0).count() as u32;
        let reserve_floor = halomesh_core::prefill_reserve_floor(
            max_batch_tokens,
            pending_prefill_users,
            max_batch_tokens / 2,
        );

        // 1. Reserve mandatory decode rows globally first, fairly if over cap.
        let mut decode_left: HashMap<u32, u32> = aggregated
            .iter()
            .map(|(&user, agg)| (user, agg.decodes))
            .collect();
        let mut rows_left = max_batch_tokens.saturating_sub(reserve_floor);
        let mut mandatory_rounds = 0u32;
        while rows_left > 0 && mandatory_rounds <= max_batch_tokens {
            let mut progressed = false;
            for &user in &rotating {
                if rows_left == 0 {
                    break;
                }
                if let Some(remaining) = decode_left.get_mut(&user)
                    && *remaining > 0
                {
                    *remaining -= 1;
                    rows_left -= 1;
                    entries.get_mut(&user).expect("entry").decode_rows += 1;
                    progressed = true;
                }
            }
            mandatory_rounds += 1;
            if !progressed {
                break;
            }
        }

        // 2. Distribute remaining rows to speculative verify with the
        //    Anneal-verified token-floor allocator: every active decoder targets
        //    the same expected committed-token floor using
        //    `token_floor_drafts`, bounded by `fairness_lead_allow` and ABI
        //    verify width (`<= 8` per sequence).
        let verify_cap = spec_max_k.min(MAX_VERIFY_TOKENS_PER_SLOT);
        let projected_after_mandatory: HashMap<u32, u64> = decode_active
            .iter()
            .map(|user| {
                let base = self.service.get(user).copied().unwrap_or(0);
                let mandatory = u64::from(entries[user].decode_rows);
                (*user, base.saturating_add(mandatory))
            })
            .collect();
        let mut streams = Vec::new();
        let mut stream_users = Vec::new();
        for &user in &rotating {
            if !decode_active.contains(&user) {
                continue;
            }
            let agg = &aggregated[&user];
            if agg.decodes == 0 {
                continue;
            }
            let acceptance = if agg.sessions == 0 {
                0
            } else {
                ((agg.acceptance_sum / u64::from(agg.sessions)) as u32).min(1000)
            };
            streams.push(FairnessStream {
                committed: projected_after_mandatory.get(&user).copied().unwrap_or(0),
                acceptance_permille: acceptance,
                weight: agg.decodes,
                max_drafts: verify_cap,
            });
            stream_users.push(user);
        }
        let verify_budget = rows_left.min(MAX_VERIFY_TOKENS_PER_BATCH);
        let allocation = allocate_token_floor_drafts(&streams, verify_budget, self.lead_cap);
        for (stream_index, grant) in allocation.grants.iter().enumerate() {
            let user = stream_users[stream_index];
            let entry = entries.get_mut(&user).expect("entry");
            entry.k_star = grant.drafts_per_seq;
            entry.decode_rows = entry.decode_rows.saturating_add(grant.draft_rows);
        }
        for &user in &order {
            if decode_active.contains(&user) {
                let granted = u64::from(entries[&user].decode_rows);
                let slot = self.service.entry(user).or_insert(0);
                *slot = slot.saturating_add(granted);
            }
        }

        // 3. DRR prefill distribution with true deficit carry and a rotating
        //    cursor. Each user gets at most `chunk_cap` tokens in one call.
        //    Decode/verify rows only spent the non-reserved portion, so the
        //    reserved prefill floor plus any unused room is available here.
        let decode_rows_total: u32 = entries.values().map(|entry| entry.decode_rows).sum();
        let mut rows_left = max_batch_tokens.saturating_sub(decode_rows_total);
        let mut pending: HashMap<u32, u32> = aggregated
            .iter()
            .map(|(&user, agg)| (user, agg.pending))
            .collect();
        let mut cap_left: HashMap<u32, u32> =
            pending.keys().map(|&user| (user, chunk_cap)).collect();
        let quantum = i64::from(self.quantum);
        let mut guard = 0usize;
        while rows_left > 0 && guard < 1_000_000 {
            guard += 1;
            let mut progressed = false;
            for &user in &rotating {
                if rows_left == 0 {
                    break;
                }
                let remaining = pending.get(&user).copied().unwrap_or(0);
                if remaining == 0 {
                    continue;
                }
                let cap = cap_left.get(&user).copied().unwrap_or(0).min(remaining);
                if cap == 0 {
                    continue;
                }
                let credit = self.credit.entry(user).or_insert(0);
                *credit = credit.saturating_add(quantum);
                let grant = (*credit).min(quantum).min(i64::from(cap));
                let grant = grant.max(0) as u32;
                let grant = grant.min(rows_left);
                if grant == 0 {
                    continue;
                }
                *credit -= i64::from(grant);
                *pending.get_mut(&user).expect("pending") -= grant;
                *cap_left.get_mut(&user).expect("cap") -= grant;
                rows_left -= grant;
                let entry = entries.get_mut(&user).expect("entry");
                entry.prefill_tokens = entry.prefill_tokens.saturating_add(grant);
                progressed = true;
            }
            if !progressed {
                break;
            }
        }
        for &user in &order {
            let entry = entries.get_mut(&user).expect("entry");
            debug_assert!(entry.prefill_tokens <= chunk_cap);
            if entry.prefill_tokens > 0 && aggregated[&user].coalesced {
                entry.free_decode_ride_along = aggregated[&user].decodes;
            }
        }

        if !order.is_empty() {
            self.cursor = (self.cursor + 1) % order.len();
        }
        order
            .into_iter()
            .map(|user| entries.remove(&user).expect("entry"))
            .collect()
    }
}

/// Shared admission reservation released when a request completes, fails, or
/// its parked session is evicted/revoked.
pub struct AdmissionLease {
    running: Arc<Mutex<u32>>,
    budget: Arc<Mutex<MemoryBudget>>,
    kv_bytes: Mutex<Option<u64>>,
    running_held: AtomicBool,
}

impl fmt::Debug for AdmissionLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AdmissionLease")
            .field("running_held", &self.running_held.load(Ordering::Acquire))
            .finish()
    }
}

impl AdmissionLease {
    pub(crate) fn new(running: Arc<Mutex<u32>>, budget: Arc<Mutex<MemoryBudget>>) -> Self {
        Self {
            running,
            budget,
            kv_bytes: Mutex::new(None),
            running_held: AtomicBool::new(true),
        }
    }

    pub(crate) fn reserve_kv(&self, delta: u64) -> Result<(), BudgetError> {
        let mut budget = self
            .budget
            .lock()
            .map_err(|_| BudgetError::BrokenInvariant)?;
        budget.try_reserve(POOL_KV, delta)?;
        *self
            .kv_bytes
            .lock()
            .map_err(|_| BudgetError::BrokenInvariant)? = Some(delta);
        Ok(())
    }

    /// Release both the sequence slot and reserved KV bytes exactly once.
    pub fn release(&self) {
        if self.running_held.swap(false, Ordering::AcqRel)
            && let Ok(mut guard) = self.running.lock()
        {
            *guard = guard.saturating_sub(1);
        }
        let bytes = self.kv_bytes.lock().ok().and_then(|mut guard| guard.take());
        if let Some(bytes) = bytes
            && let Ok(mut budget) = self.budget.lock()
        {
            let _ = budget.release(POOL_KV, bytes);
        }
    }
}

impl Drop for AdmissionLease {
    fn drop(&mut self) {
        self.release();
    }
}

/// Synchronous submission wrapper: erases the sink lifetime while the caller
/// blocks until the completion callback runs (no backend call outlives it).
pub(crate) struct BlockingSink {
    ptr: *const (dyn TokenSink + 'static),
}

// SAFETY: `TokenSink: Send + Sync`; the referenced sink stays alive because
// `Scheduler::submit_batch_with_images` blocks until completion.
unsafe impl Send for BlockingSink {}
unsafe impl Sync for BlockingSink {}

impl BlockingSink {
    pub(crate) fn new(sink: &dyn TokenSink) -> Arc<Self> {
        // SAFETY: the blocking wrapper keeps the caller's sink alive until the
        // completion closure has fired; see `BlockingSink` invariant.
        let raw = unsafe {
            std::mem::transmute::<*const (dyn TokenSink + '_), *const (dyn TokenSink + 'static)>(
                sink as *const dyn TokenSink,
            )
        };
        Arc::new(Self { ptr: raw })
    }

    pub(crate) fn inner(&self) -> &dyn TokenSink {
        // SAFETY: `BlockingSink::new` documents the blocking lifetime invariant.
        unsafe { &*self.ptr }
    }
}

impl TokenSink for BlockingSink {
    fn emit(&self, token_id: u32, text: &str, index: u32, flags: u32) -> bool {
        self.inner().emit(token_id, text, index, flags)
    }

    fn flush(&self) {
        self.inner().flush();
    }
}

pub type SchedulerCompletion =
    Box<dyn FnOnce(Result<BatchResult, SchedulerError>) + Send + 'static>;

pub struct Scheduler {
    keys: Arc<KeyStore>,
    budget: Arc<Mutex<MemoryBudget>>,
    backend: Arc<dyn Backend>,
    config: SchedulerConfig,
    running: Arc<Mutex<u32>>,
    dispatch_gate_lock: Mutex<()>,
    fabric_gate: Arc<FabricGate>,
    planner: Mutex<DrrPlanner>,
    speculator: Arc<Mutex<SuffixSpeculator>>,
    /// Monotonic generation bumped under the speculator mutex on every purge.
    /// Async edit-view commits snapshot it before tokenizing and re-check it
    /// under the same mutex before committing.
    purge_epoch: AtomicU64,
    edit_view_slots: Arc<Semaphore>,
}

impl Scheduler {
    pub fn new(
        keys: Arc<KeyStore>,
        budget: Arc<Mutex<MemoryBudget>>,
        backend: Arc<dyn Backend>,
        config: SchedulerConfig,
    ) -> Self {
        let fabric_gate = backend
            .fabric_gate()
            .unwrap_or_else(|| Arc::new(FabricGate::new()));
        let speculator = Arc::new(Mutex::new(SuffixSpeculator::new(SpecConfig {
            max_spec: config.suffix_max_k.clamp(1, MAX_SUFFIX_K) as usize,
            ..SpecConfig::default()
        })));
        backend.attach_speculator(speculator.clone());
        let fairness_lead_cap = config.fairness_lead_cap.clamp(1, MAX_FAIRNESS_LEAD_CAP);
        let drr_prefill_quantum = config
            .drr_prefill_quantum
            .clamp(MIN_DRR_PREFILL_QUANTUM, MAX_DRR_PREFILL_QUANTUM);
        Self {
            keys,
            budget,
            backend,
            config,
            running: Arc::new(Mutex::new(0)),
            dispatch_gate_lock: Mutex::new(()),
            fabric_gate,
            planner: Mutex::new(DrrPlanner::with_lead_cap(
                drr_prefill_quantum,
                fairness_lead_cap,
            )),
            speculator,
            purge_epoch: AtomicU64::new(0),
            edit_view_slots: Arc::new(Semaphore::new(DEFAULT_EDIT_VIEW_CONCURRENCY)),
        }
    }

    pub fn config(&self) -> SchedulerConfig {
        self.config
    }

    pub fn running(&self) -> u32 {
        self.running.lock().map(|guard| *guard).unwrap_or(0)
    }

    pub fn backend_available(&self) -> bool {
        self.backend.is_available()
    }

    pub fn supports_prefix_cache(&self) -> bool {
        self.backend.supports_prefix_cache()
    }

    pub fn supports_seed_drafts(&self) -> bool {
        self.backend.supports_seed_drafts()
    }

    pub fn backend_uses_live_prefix_cache(&self) -> bool {
        self.backend.uses_live_prefix_cache()
    }

    pub fn backend_emits_text(&self) -> bool {
        self.backend.emits_token_text()
    }

    pub fn fabric_gate(&self) -> &FabricGate {
        self.fabric_gate.as_ref()
    }

    pub fn speculator(&self) -> &Mutex<SuffixSpeculator> {
        self.speculator.as_ref()
    }

    /// Purge every speculation store and parked session owned by `user_id`.
    ///
    /// The purge generation is bumped while holding the speculator mutex, so an
    /// in-flight async edit-view commit either runs entirely before this purge
    /// (and is removed with it) or observes the new generation and skips.
    pub fn purge_user(&self, user_id: u32) -> usize {
        let removed = match self.speculator.lock() {
            Ok(mut speculator) => {
                self.purge_epoch.fetch_add(1, Ordering::AcqRel);
                speculator.purge_user(user_id)
            }
            Err(poisoned) => {
                let mut speculator = poisoned.into_inner();
                self.purge_epoch.fetch_add(1, Ordering::AcqRel);
                speculator.purge_user(user_id)
            }
        };
        removed.saturating_add(self.backend.purge_sessions(user_id))
    }

    /// Current purge generation for the edit-view commit fence.
    pub fn user_purge_epoch(&self, _user_id: u32) -> u64 {
        self.purge_epoch.load(Ordering::Acquire)
    }

    /// Bounded concurrency slot for background edit-view indexing. Returns
    /// `None` when every slot is busy so a request flood cannot spawn
    /// unbounded blocking tokenization tasks.
    pub fn try_edit_view_permit(&self) -> Option<OwnedSemaphorePermit> {
        self.edit_view_slots.clone().try_acquire_owned().ok()
    }

    pub fn plan_ragged_batch(&self, work: &[PendingUserWork]) -> Vec<PlanEntry> {
        let Ok(mut planner) = self.planner.lock() else {
            return Vec::new();
        };
        planner.plan(
            work,
            self.config.max_batch_tokens,
            self.config.prefill_chunk_cap,
            self.config
                .fairness_max_drafts
                .clamp(1, MAX_FAIRNESS_MAX_DRAFTS),
        )
    }

    pub fn admit_sequences(&self, incoming: u32) -> Result<u32, SchedulerError> {
        let mut guard = self.running.lock().map_err(|_| SchedulerError::Invalid)?;
        let accepted = halomesh_core::seq_try_admit(*guard, incoming, self.config.max_seqs);
        if accepted == halomesh_core::REJECT_U32 {
            return Err(SchedulerError::Capacity);
        }
        *guard = accepted;
        Ok(accepted)
    }

    pub fn complete_sequences(&self, count: u32) -> Result<u32, SchedulerError> {
        let mut guard = self.running.lock().map_err(|_| SchedulerError::Invalid)?;
        if count > *guard {
            return Err(SchedulerError::Invalid);
        }
        *guard -= count;
        Ok(*guard)
    }

    pub fn choose_prefill_chunk(&self, pending: u32, decode_reserved: u32) -> u32 {
        halomesh_core::choose_prefill_chunk(
            pending,
            decode_reserved,
            self.config.max_batch_tokens,
            self.config.prefill_chunk_cap,
        )
    }

    pub fn reserve_engram_hot_cache(&self, bytes: u64) -> Result<u64, SchedulerError> {
        let mut guard = self.budget.lock().map_err(|_| SchedulerError::Invalid)?;
        guard
            .try_reserve(POOL_ENGRAM, bytes)
            .map_err(SchedulerError::Budget)
    }

    pub fn release_engram_hot_cache(&self, bytes: u64) -> Result<u64, SchedulerError> {
        let mut guard = self.budget.lock().map_err(|_| SchedulerError::Invalid)?;
        guard
            .release(POOL_ENGRAM, bytes)
            .map_err(SchedulerError::Budget)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit_batch(
        &self,
        auth: &AuthContext,
        seq_owner: u32,
        model: &str,
        input_tokens: Vec<u32>,
        max_tokens: u32,
        armor_enabled: bool,
        prefix: Option<PrefixAttach>,
        seed: Option<u64>,
        cancel: Arc<AtomicBool>,
        sink: &dyn TokenSink,
    ) -> Result<BatchResult, SchedulerError> {
        self.submit_batch_with_images(
            auth,
            seq_owner,
            model,
            input_tokens,
            max_tokens,
            SamplingParams::default(),
            armor_enabled,
            prefix,
            seed,
            cancel,
            Vec::new(),
            sink,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit_batch_with_images(
        &self,
        auth: &AuthContext,
        seq_owner: u32,
        model: &str,
        input_tokens: Vec<u32>,
        max_tokens: u32,
        sampling: SamplingParams,
        armor_enabled: bool,
        prefix: Option<PrefixAttach>,
        seed: Option<u64>,
        cancel: Arc<AtomicBool>,
        images: Vec<ImageRecord>,
        sink: &dyn TokenSink,
    ) -> Result<BatchResult, SchedulerError> {
        let sink = BlockingSink::new(sink);
        let (tx, rx) = std::sync::mpsc::channel();
        self.submit_async_with_images(
            auth,
            seq_owner,
            model,
            input_tokens,
            max_tokens,
            sampling,
            armor_enabled,
            prefix,
            seed,
            cancel,
            images,
            None,
            None,
            sink,
            Box::new(move |result| {
                let _ = tx.send(result);
            }),
        )?;
        rx.recv()
            .unwrap_or(Err(SchedulerError::Backend(BackendError::Unavailable)))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit_batch_with_session(
        &self,
        auth: &AuthContext,
        seq_owner: u32,
        model: &str,
        input_tokens: Vec<u32>,
        max_tokens: u32,
        session: SessionRequest,
        sink: &dyn TokenSink,
    ) -> Result<BatchResult, SchedulerError> {
        let sink = BlockingSink::new(sink);
        let (tx, rx) = std::sync::mpsc::channel();
        self.submit_async_with_images(
            auth,
            seq_owner,
            model,
            input_tokens,
            max_tokens,
            SamplingParams::default(),
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            Vec::new(),
            Some(session),
            None,
            sink,
            Box::new(move |result| {
                let _ = tx.send(result);
            }),
        )?;
        rx.recv()
            .unwrap_or(Err(SchedulerError::Backend(BackendError::Unavailable)))
    }

    /// Non-blocking admission + dispatch. Leases stay owned by the completion
    /// path (or the worker's parked-session table) and release exactly once.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_async_with_images(
        &self,
        auth: &AuthContext,
        seq_owner: u32,
        model: &str,
        input_tokens: Vec<u32>,
        max_tokens: u32,
        sampling: SamplingParams,
        armor_enabled: bool,
        prefix: Option<PrefixAttach>,
        seed: Option<u64>,
        cancel: Arc<AtomicBool>,
        images: Vec<ImageRecord>,
        session: Option<SessionRequest>,
        template: Option<Arc<DsmlTemplatePlan>>,
        sink: Arc<dyn TokenSink>,
        on_complete: SchedulerCompletion,
    ) -> Result<(), SchedulerError> {
        self.submit_async_with_prefix_hints(
            auth,
            seq_owner,
            model,
            input_tokens,
            max_tokens,
            sampling,
            armor_enabled,
            prefix,
            seed,
            cancel,
            images,
            session,
            template,
            Vec::new(),
            None,
            sink,
            on_complete,
        )
    }

    /// Same as [`Self::submit_async_with_images`] with verified prefix
    /// boundaries and the static system+tools page for the extended ABI.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_async_with_prefix_hints(
        &self,
        auth: &AuthContext,
        seq_owner: u32,
        model: &str,
        input_tokens: Vec<u32>,
        max_tokens: u32,
        sampling: SamplingParams,
        armor_enabled: bool,
        prefix: Option<PrefixAttach>,
        seed: Option<u64>,
        cancel: Arc<AtomicBool>,
        images: Vec<ImageRecord>,
        session: Option<SessionRequest>,
        template: Option<Arc<DsmlTemplatePlan>>,
        prefix_boundaries: Vec<u32>,
        system_tools_page: Option<u32>,
        sink: Arc<dyn TokenSink>,
        on_complete: SchedulerCompletion,
    ) -> Result<(), SchedulerError> {
        if input_tokens.is_empty() || max_tokens == 0 {
            return Err(SchedulerError::Invalid);
        }
        let image_extra = images.len().saturating_mul(1024);
        let total_tokens = input_tokens
            .len()
            .checked_add(image_extra)
            .and_then(|v| v.checked_add(max_tokens as usize))
            .ok_or(SchedulerError::ContextExceeded)?;
        if total_tokens > self.config.max_context_tokens {
            return Err(SchedulerError::ContextExceeded);
        }
        if cancel.load(Ordering::Acquire) {
            return Err(SchedulerError::Backend(BackendError::Cancelled));
        }
        let pending_u32 = u32::try_from(input_tokens.len()).map_err(|_| SchedulerError::Invalid)?;
        if !self.keys.dispatch_gate(auth, seq_owner) {
            return Err(SchedulerError::KeyRevoked);
        }
        let epoch = self.keys.epoch();
        let planned = self.plan_ragged_batch(&[PendingUserWork {
            user_id: seq_owner,
            pending_prefill_tokens: pending_u32,
            active_decodes: 0,
            acceptance_permille: 0,
            coalesced_tool_prefill: false,
        }]);
        let planned_chunk = planned
            .iter()
            .find(|entry| entry.user_id == seq_owner)
            .map(|entry| entry.prefill_tokens)
            .unwrap_or(0);
        if planned_chunk == 0 {
            return Err(SchedulerError::Capacity);
        }
        let running_after = self.admit_sequences(1)?;
        let lease = Arc::new(AdmissionLease::new(
            self.running.clone(),
            self.budget.clone(),
        ));
        let decode_reserved = running_after.saturating_sub(1);
        let chunk = self
            .choose_prefill_chunk(pending_u32, decode_reserved)
            .min(planned_chunk);
        if chunk == 0 {
            return Err(SchedulerError::Capacity);
        }
        lease
            .reserve_kv(ACTIVE_SEQ_STATE_BYTES)
            .map_err(SchedulerError::Budget)?;
        let model_id = crate::ffi::model_scope_id(model);
        let scope_hash =
            crate::ffi::prefix_scope_hash(seq_owner, model_id, &self.config.tokenizer_fingerprint);
        let request = BatchRequest {
            user_id: seq_owner,
            scope_hash,
            model: model.to_owned(),
            model_id,
            tokenizer_hash: self.config.tokenizer_fingerprint,
            input_tokens,
            max_tokens,
            sampling,
            armor_enabled,
            prefix,
            seed,
            cancel,
            prefill_chunk: chunk,
            images,
            session,
            template,
            prefix_boundaries,
            system_tools_page,
        };
        let ticket = {
            let _gate = self
                .dispatch_gate_lock
                .lock()
                .map_err(|_| SchedulerError::Invalid)?;
            if self.keys.epoch() != epoch || !self.keys.dispatch_gate(auth, seq_owner) {
                return Err(SchedulerError::KeyRevoked);
            }
            DispatchTicket { _private: () }
        };
        let completion_lease = lease.clone();
        let driver: BackendCompletionFn = Box::new(move |outcome: BackendCompletion| {
            if !outcome.parked {
                completion_lease.release();
            }
            on_complete(outcome.result.map_err(SchedulerError::Backend));
        });
        self.backend
            .clone()
            .submit_async(ticket, Arc::new(request), sink, Some(lease), driver)
            .map_err(SchedulerError::Backend)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn burst_guard_releases_even_when_fabric_state_was_poisoned() {
        let gate = FabricGate::new();
        let burst = gate.try_acquire_burst().expect("burst");
        let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = gate.state.lock().expect("fabric lock");
            panic!("poison fabric state");
        }));
        assert!(poisoned.is_err());
        assert!(gate.state.is_poisoned());
        drop(burst);
        let state = gate.state.lock().unwrap_or_else(|err| err.into_inner());
        assert!(!state.burst_active);
    }
}
