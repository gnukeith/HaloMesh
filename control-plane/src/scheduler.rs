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
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::ffi::{
    Backend, BackendCompletion, BackendCompletionFn, BackendError, BatchRequest, BatchResult,
    DispatchTicket, ImageRecord, PrefixAttach, SamplingParams, TokenSink,
};
use crate::keys::{AuthContext, KeyStore};
use crate::prefix::{
    ACTIVE_WINDOW_RING_BYTES, BudgetError, COMPRESSOR_STATE_BYTES, MAX_IMAGE_ROWS, MemoryBudget,
    POOL_ENGRAM, POOL_KV,
};
use crate::session::SessionRequest;
use crate::speculation::{SpecConfig, SuffixSpeculator};
use crate::template::DsmlTemplatePlan;

/// Per-active-sequence resident state (sliding-window ring + compressor state).
pub const ACTIVE_SEQ_STATE_BYTES: u64 = ACTIVE_WINDOW_RING_BYTES + COMPRESSOR_STATE_BYTES;
pub const DRR_QUANTUM_TOKENS: u32 = 256;
/// ABI `hm_step_slot_t::token_count` for verify slots is at most 8.
pub const MAX_VERIFY_TOKENS_PER_SLOT: u32 = 8;
pub const MAX_VERIFY_TOKENS_PER_BATCH: u32 = 512;
pub const MAX_SPEC_K: u32 = MAX_VERIFY_TOKENS_PER_SLOT;
pub const DEFAULT_MAX_CONTEXT_TOKENS: usize = 1_048_576;
pub const DEFAULT_MAX_SEQS: u32 = 256;
pub const DEFAULT_SUFFIX_MAX_K: u32 = 128;
pub const MAX_SUFFIX_K: u32 = 512;
/// Bounded token lead across concurrent ready decoders. One K=128/512 suffix
/// coder cannot run away and starve interactive peers.
pub const DEFAULT_FAIRNESS_LEAD_CAP: u32 = 5;
pub const MAX_FAIRNESS_LEAD_CAP: u32 = 512;

#[derive(Debug, Clone, Copy)]
pub struct SchedulerConfig {
    pub max_seqs: u32,
    pub max_batch_tokens: u32,
    pub prefill_chunk_cap: u32,
    pub max_context_tokens: usize,
    pub tokenizer_fingerprint: [u8; 32],
    pub suffix_max_k: u32,
    pub fairness_lead_cap: u32,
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

/// Ragged adaptive K*: per-user/session speculation length from recent
/// acceptance. Zero acceptance disables speculation; higher acceptance grows K.
pub fn adaptive_k_star(acceptance_permille: u32, max_k: u32) -> u32 {
    if acceptance_permille == 0 || max_k == 0 {
        return 0;
    }
    let scaled = (u64::from(acceptance_permille.min(1000)) * u64::from(max_k)) / 1000;
    (scaled as u32).clamp(1, max_k)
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
        if let [item] = work {
            return self.plan_single(item, max_batch_tokens, chunk_cap, spec_max_k);
        }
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

        // 2. Distribute remaining rows to speculative verify per sequence,
        //    capped by ABI width (`<= 8` verify tokens per slot), budget, and
        //    the bounded token-lead fairness cap across ready decoders.
        let verify_cap = spec_max_k.min(MAX_VERIFY_TOKENS_PER_SLOT);
        let projected_after_mandatory: HashMap<u32, u64> = decode_active
            .iter()
            .map(|user| {
                let base = self.service.get(user).copied().unwrap_or(0);
                let mandatory = u64::from(entries[user].decode_rows);
                (*user, base.saturating_add(mandatory))
            })
            .collect();
        let floor_projected = projected_after_mandatory
            .values()
            .copied()
            .min()
            .unwrap_or(0);
        let mut verify_desired: HashMap<u32, u32> = HashMap::new();
        for &user in &order {
            let agg = &aggregated[&user];
            let acceptance = if agg.sessions == 0 {
                0
            } else {
                (agg.acceptance_sum / u64::from(agg.sessions)) as u32
            };
            let k = adaptive_k_star(acceptance, verify_cap);
            let base = entries[&user].decode_rows;
            let desired = base.saturating_mul(k);
            let capped = if decode_active.contains(&user) && self.lead_cap > 0 {
                let projected = projected_after_mandatory.get(&user).copied().unwrap_or(0);
                halomesh_core::fairness_lead_allow(
                    projected,
                    floor_projected,
                    u64::from(self.lead_cap),
                    desired,
                )
            } else {
                desired
            };
            verify_desired.insert(user, capped);
            entries.get_mut(&user).expect("entry").k_star = k;
        }
        let mut verify_allocated: HashMap<u32, u32> = HashMap::new();
        let mut verify_left: HashMap<u32, u32> = verify_desired.clone();
        let mut verify_batch_left = MAX_VERIFY_TOKENS_PER_BATCH;
        while rows_left > 0 && verify_batch_left > 0 {
            let mut progressed = false;
            for &user in &rotating {
                if rows_left == 0 || verify_batch_left == 0 {
                    break;
                }
                let remaining = verify_left.entry(user).or_insert(0);
                if *remaining == 0 {
                    continue;
                }
                *remaining -= 1;
                rows_left -= 1;
                verify_batch_left -= 1;
                *verify_allocated.entry(user).or_insert(0) += 1;
                entries.get_mut(&user).expect("entry").decode_rows += 1;
                progressed = true;
            }
            if !progressed {
                break;
            }
        }
        // Report the actual per-sequence K granted when budget was tight.
        for &user in &order {
            let granted = verify_allocated.get(&user).copied().unwrap_or(0);
            let base = entries[&user].decode_rows - granted;
            let entry = entries.get_mut(&user).expect("entry");
            entry.k_star = if base == 0 || granted == 0 {
                0
            } else {
                entry.k_star.min(granted.div_ceil(base))
            };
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

    /// Exact single-item form of [`Self::plan`]. With one user the mandatory
    /// and verify round-robin loops reduce to closed forms, so process the
    /// common one-user submission without map allocations or per-row rounds.
    fn plan_single(
        &mut self,
        item: &PendingUserWork,
        max_batch_tokens: u32,
        chunk_cap: u32,
        spec_max_k: u32,
    ) -> Vec<PlanEntry> {
        let user = item.user_id;
        if !self.order.contains(&user) {
            self.order.push_back(user);
            self.credit.insert(user, 0);
        }
        self.order.retain(|&active| active == user);
        self.credit.retain(|&active, _| active == user);
        self.service.retain(|&active, _| active == user);

        let decodes = item.active_decodes;
        let decode_active = decodes > 0;
        if decode_active {
            self.service.entry(user).or_insert(0);
        }

        let pending_prefill_users = u32::from(item.pending_prefill_tokens > 0);
        let reserve_floor = halomesh_core::prefill_reserve_floor(
            max_batch_tokens,
            pending_prefill_users,
            max_batch_tokens / 2,
        );

        let rows_after_reserve = max_batch_tokens.saturating_sub(reserve_floor);
        let mandatory = decodes.min(rows_after_reserve);
        let verify_rows_left = rows_after_reserve - mandatory;

        let verify_cap = spec_max_k.min(MAX_VERIFY_TOKENS_PER_SLOT);
        let acceptance = item.acceptance_permille.min(1000);
        let k = adaptive_k_star(acceptance, verify_cap);
        let desired = mandatory.saturating_mul(k);
        let capped = if decode_active && self.lead_cap > 0 {
            let projected = self
                .service
                .get(&user)
                .copied()
                .unwrap_or(0)
                .saturating_add(u64::from(mandatory));
            halomesh_core::fairness_lead_allow(
                projected,
                projected,
                u64::from(self.lead_cap),
                desired,
            )
        } else {
            desired
        };
        let granted = capped
            .min(verify_rows_left)
            .min(MAX_VERIFY_TOKENS_PER_BATCH);
        let decode_rows = mandatory + granted;
        let k_star = if mandatory == 0 || granted == 0 {
            0
        } else {
            k.min(granted.div_ceil(mandatory))
        };
        if decode_active {
            let slot = self.service.entry(user).or_insert(0);
            *slot = slot.saturating_add(u64::from(decode_rows));
        }

        let quantum = i64::from(self.quantum);
        let mut rows_left = max_batch_tokens.saturating_sub(decode_rows);
        let mut pending = item.pending_prefill_tokens;
        let mut cap_left = chunk_cap;
        let mut prefill_tokens = 0u32;
        let mut guard = 0usize;
        while rows_left > 0 && guard < 1_000_000 {
            guard += 1;
            let mut progressed = false;
            if pending != 0 {
                let cap = cap_left.min(pending);
                if cap != 0 {
                    let credit = self.credit.entry(user).or_insert(0);
                    *credit = credit.saturating_add(quantum);
                    let grant = (*credit).min(quantum).min(i64::from(cap));
                    let grant = grant.max(0) as u32;
                    let grant = grant.min(rows_left);
                    if grant != 0 {
                        *credit -= i64::from(grant);
                        pending -= grant;
                        cap_left -= grant;
                        rows_left -= grant;
                        prefill_tokens = prefill_tokens.saturating_add(grant);
                        progressed = true;
                    }
                }
            }
            if !progressed {
                break;
            }
        }
        debug_assert!(prefill_tokens <= chunk_cap);
        let free_decode_ride_along = if prefill_tokens > 0 && item.coalesced_tool_prefill {
            decodes
        } else {
            0
        };

        self.cursor = 0;
        vec![PlanEntry {
            user_id: user,
            decode_rows,
            k_star,
            prefill_tokens,
            free_decode_ride_along,
        }]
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
        Self {
            keys,
            budget,
            backend,
            config,
            running: Arc::new(Mutex::new(0)),
            dispatch_gate_lock: Mutex::new(()),
            fabric_gate,
            planner: Mutex::new(DrrPlanner::with_lead_cap(
                DRR_QUANTUM_TOKENS,
                fairness_lead_cap,
            )),
            speculator,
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
    pub fn purge_user(&self, user_id: u32) -> usize {
        let removed = match self.speculator.lock() {
            Ok(mut speculator) => speculator.purge_user(user_id),
            Err(poisoned) => poisoned.into_inner().purge_user(user_id),
        };
        removed.saturating_add(self.backend.purge_sessions(user_id))
    }

    pub fn plan_ragged_batch(&self, work: &[PendingUserWork]) -> Vec<PlanEntry> {
        let Ok(mut planner) = self.planner.lock() else {
            return Vec::new();
        };
        planner.plan(
            work,
            self.config.max_batch_tokens,
            self.config.prefill_chunk_cap,
            MAX_SPEC_K,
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
        let image_extra = images.len().saturating_mul(MAX_IMAGE_ROWS);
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
        let running_before = self.running();
        let planned = self.plan_ragged_batch(&[PendingUserWork {
            user_id: seq_owner,
            pending_prefill_tokens: pending_u32,
            active_decodes: running_before,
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

    struct TestRng(u64);

    impl TestRng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn pick<T: Copy>(&mut self, values: &[T]) -> T {
            values[(self.next() % values.len() as u64) as usize]
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn shadowed_work(item: &PendingUserWork) -> [PendingUserWork; 2] {
        [
            item.clone(),
            PendingUserWork {
                user_id: item.user_id,
                pending_prefill_tokens: 0,
                active_decodes: 0,
                acceptance_permille: item.acceptance_permille,
                coalesced_tool_prefill: false,
            },
        ]
    }

    fn assert_same_planner_state(left: &DrrPlanner, right: &DrrPlanner) {
        assert_eq!(left.order, right.order);
        assert_eq!(left.credit, right.credit);
        assert_eq!(left.service, right.service);
        assert_eq!(left.cursor, right.cursor);
        assert_eq!(left.quantum, right.quantum);
        assert_eq!(left.lead_cap, right.lead_cap);
    }

    #[test]
    fn drr_single_item_plan_matches_general_round_robin_oracle() {
        let users = [1u32, 2, 7, 99];
        for (quantum, lead_cap, full_range) in [
            (1u32, 0u32, false),
            (3, 1, false),
            (256, 5, true),
            (1_000, 512, true),
        ] {
            let budgets: &[u32] = if full_range {
                &[0, 1, 2, 3, 8, 16, 64, 384, 4096, 8192]
            } else {
                &[0, 1, 2, 3, 8, 16, 64]
            };
            let chunks: &[u32] = if full_range {
                &[0, 1, 3, 64, 256, 512, 2048, u32::MAX]
            } else {
                &[0, 1, 3, 7, 64, u32::MAX]
            };
            let specs = [0u32, 1, 8, 16, 512, u32::MAX];
            let pendings: &[u32] = if full_range {
                &[0, 1, 7, 256, 300, 512, 8192, 1_000_000, u32::MAX]
            } else {
                &[0, 1, 5, 17, 64, u32::MAX]
            };
            let decodes: &[u32] = if full_range {
                &[0, 1, 4, 64, 256, 1_000, u32::MAX]
            } else {
                &[0, 1, 3, 16, u32::MAX]
            };
            for seed in [
                0x1234_5678_9abc_def1u64,
                0x9e37_79b9_7f4a_7c15,
                0xdead_beef_cafe_f00d,
            ] {
                let mut fast = DrrPlanner::with_lead_cap(quantum, lead_cap);
                let mut oracle = DrrPlanner::with_lead_cap(quantum, lead_cap);
                let mut rng = TestRng(seed);
                let steps = if full_range { 300 } else { 150 };
                for step in 0..steps {
                    let max_batch_tokens = rng.pick(budgets);
                    let chunk_cap = rng.pick(chunks);
                    let spec_max_k = rng.pick(&specs);
                    if rng.below(3) != 0 {
                        let item = PendingUserWork {
                            user_id: rng.pick(&users),
                            pending_prefill_tokens: rng.pick(pendings),
                            active_decodes: rng.pick(decodes),
                            acceptance_permille: rng.pick(&[
                                0,
                                1,
                                200,
                                500,
                                999,
                                1000,
                                1001,
                                u32::MAX,
                            ]),
                            coalesced_tool_prefill: rng.below(2) == 0,
                        };
                        let shadow = shadowed_work(&item);
                        let planned = fast.plan(&[item], max_batch_tokens, chunk_cap, spec_max_k);
                        let expected =
                            oracle.plan(&shadow, max_batch_tokens, chunk_cap, spec_max_k);
                        assert_eq!(
                            planned, expected,
                            "seed {seed:#x} step {step} quantum {quantum} lead {lead_cap}"
                        );
                    } else {
                        let count = 1 + rng.below(4) as usize;
                        let work: Vec<_> = (0..count)
                            .map(|_| PendingUserWork {
                                user_id: rng.pick(&users),
                                pending_prefill_tokens: rng.pick(&[0, 1, 17, 512, 4096, u32::MAX]),
                                active_decodes: rng.pick(&[0, 1, 3, 16, u32::MAX]),
                                acceptance_permille: rng.pick(&[0, 100, 500, 1000, 1001]),
                                coalesced_tool_prefill: rng.below(2) == 0,
                            })
                            .collect();
                        let planned = fast.plan(&work, max_batch_tokens, chunk_cap, spec_max_k);
                        let expected = oracle.plan(&work, max_batch_tokens, chunk_cap, spec_max_k);
                        assert_eq!(
                            planned, expected,
                            "seed {seed:#x} step {step} quantum {quantum} lead {lead_cap}"
                        );
                    }
                    assert_same_planner_state(&fast, &oracle);
                }
            }
        }
    }

    #[test]
    fn drr_single_item_matches_oracle_with_saturating_counters() {
        let mut fast = DrrPlanner::new(256);
        let mut oracle = DrrPlanner::new(256);
        for planner in [&mut fast, &mut oracle] {
            planner.order.push_back(1);
            planner.credit.insert(1, i64::MAX - 10);
            planner.service.insert(1, u64::MAX - 10);
        }

        let huge = PendingUserWork {
            user_id: 1,
            pending_prefill_tokens: u32::MAX,
            active_decodes: u32::MAX,
            acceptance_permille: u32::MAX,
            coalesced_tool_prefill: true,
        };
        let shadow = shadowed_work(&huge);
        let planned = fast.plan(&[huge], 64, 512, 16);
        let expected = oracle.plan(&shadow, 64, 512, 16);
        assert_eq!(planned, expected);
        assert_same_planner_state(&fast, &oracle);
        assert_eq!(
            planned,
            [PlanEntry {
                user_id: 1,
                decode_rows: 63,
                k_star: 0,
                prefill_tokens: 1,
                free_decode_ride_along: u32::MAX,
            }]
        );
        assert_eq!(fast.service.get(&1), Some(&u64::MAX));
        assert_eq!(fast.credit.get(&1), Some(&(i64::MAX - 1)));

        let pending = PendingUserWork {
            user_id: 1,
            pending_prefill_tokens: 17,
            active_decodes: 0,
            acceptance_permille: 0,
            coalesced_tool_prefill: false,
        };
        let shadow = shadowed_work(&pending);
        let planned = fast.plan(&[pending], 64, 512, 16);
        let expected = oracle.plan(&shadow, 64, 512, 16);
        assert_eq!(planned, expected);
        assert_same_planner_state(&fast, &oracle);
        assert_eq!(
            planned,
            [PlanEntry {
                user_id: 1,
                decode_rows: 0,
                k_star: 0,
                prefill_tokens: 17,
                free_decode_ride_along: 0,
            }]
        );
        assert_eq!(fast.service.get(&1), Some(&u64::MAX));
        assert_eq!(fast.credit.get(&1), Some(&(i64::MAX - 17)));
    }

    #[test]
    fn drr_single_item_prunes_fair_state_and_future_multiuser_matches() {
        let mut fast = DrrPlanner::with_lead_cap(256, 5);
        let mut oracle = DrrPlanner::with_lead_cap(256, 5);
        let work = vec![
            PendingUserWork {
                user_id: 1,
                pending_prefill_tokens: 700,
                active_decodes: 2,
                acceptance_permille: 500,
                coalesced_tool_prefill: true,
            },
            PendingUserWork {
                user_id: 2,
                pending_prefill_tokens: 50,
                active_decodes: 1,
                acceptance_permille: 1000,
                coalesced_tool_prefill: false,
            },
            PendingUserWork {
                user_id: 3,
                pending_prefill_tokens: 0,
                active_decodes: 0,
                acceptance_permille: 0,
                coalesced_tool_prefill: true,
            },
        ];
        assert_eq!(
            fast.plan(&work, 384, 128, 8),
            oracle.plan(&work, 384, 128, 8)
        );
        assert_same_planner_state(&fast, &oracle);

        let item = PendingUserWork {
            user_id: 2,
            pending_prefill_tokens: 300,
            active_decodes: 5,
            acceptance_permille: 900,
            coalesced_tool_prefill: true,
        };
        let shadow = shadowed_work(&item);
        assert_eq!(
            fast.plan(&[item], 512, 128, 8),
            oracle.plan(&shadow, 512, 128, 8)
        );
        assert_same_planner_state(&fast, &oracle);
        assert_eq!(fast.order, VecDeque::from([2]));
        assert_eq!(fast.credit.len(), 1);
        assert_eq!(fast.service.len(), 1);
        assert_eq!(fast.cursor, 0);

        // Single-item state pruning leaves the planner equivalent to a fresh
        // planner once the same multi-user work returns.
        let next = vec![
            PendingUserWork {
                user_id: 4,
                pending_prefill_tokens: 400,
                active_decodes: 1,
                acceptance_permille: 1000,
                coalesced_tool_prefill: true,
            },
            PendingUserWork {
                user_id: 5,
                pending_prefill_tokens: 400,
                active_decodes: 1,
                acceptance_permille: 1000,
                coalesced_tool_prefill: true,
            },
        ];
        let mut fresh = DrrPlanner::with_lead_cap(256, 5);
        let planned = fast.plan(&next, 1024, 512, 8);
        assert_eq!(planned, fresh.plan(&next, 1024, 512, 8));
        assert_eq!(
            fast.plan(&next, 1024, 512, 8),
            fresh.plan(&next, 1024, 512, 8)
        );
        assert_same_planner_state(&fast, &fresh);
    }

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
