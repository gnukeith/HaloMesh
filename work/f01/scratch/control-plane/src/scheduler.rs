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
    ACTIVE_WINDOW_RING_BYTES, BudgetError, COMPRESSOR_STATE_BYTES, MemoryBudget, POOL_ENGRAM,
    POOL_KV,
};
use crate::session::SessionRequest;
use crate::speculation::{SpecConfig, SuffixSpeculator};
use crate::template::DsmlTemplatePlan;

/// Per-active-sequence resident state (sliding-window ring + compressor state).
pub const ACTIVE_SEQ_STATE_BYTES: u64 = ACTIVE_WINDOW_RING_BYTES + COMPRESSOR_STATE_BYTES;
pub const DRR_QUANTUM_TOKENS: u32 = 256;
/// DRR reservation for learned proposals. Native suffix verification has its own budget.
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
        //    capped by the DRR reservation, budget, and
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
}

// Provisional fixed dispatch allowance from the fast scheduling model.
pub(crate) const MIXED_FIXED_US: u64 = 2_000;
const FLOOR: usize = 400;
const WINDOW: Duration = Duration::from_secs(10);
pub(crate) const MIXED_GAP: Duration = Duration::from_millis(250);

#[derive(Default)]
pub(crate) struct DecodeWindow {
    step: u64,
    times: VecDeque<Instant>,
}

impl DecodeWindow {
    pub(crate) fn begin_step(&mut self, step: u64) {
        if self.step.checked_add(1) != Some(step) {
            self.times.clear();
        }
        if self.times.capacity() == 0 {
            self.times.reserve_exact(FLOOR);
        }
        self.step = step;
    }

    pub(crate) fn record(&mut self, at: Instant, count: u64) -> bool {
        let on_time = (self.times.len() < FLOOR || at.duration_since(self.times[0]) <= WINDOW)
            && self
                .times
                .back()
                .is_none_or(|&last| at.duration_since(last) <= MIXED_GAP);
        let count = count.min(FLOOR as u64) as usize;
        let expired = (self.times.len() + count).saturating_sub(FLOOR);
        self.times.drain(..expired);
        self.times.extend(std::iter::repeat_n(at, count));
        on_time
    }

    pub(crate) fn record_if_active(&mut self, step: u64, at: Instant, count: u64) {
        if self.step == step {
            self.record(at, count);
        }
    }

    fn slack(
        &self,
        now: Instant,
        minimum: Duration,
        reserve: Duration,
        interrupt: bool,
        tok_per_step_x100: u64,
    ) -> Duration {
        let tok_x100 = tok_per_step_x100.clamp(100, (FLOOR as u64) * 100);
        let steps_for = |tokens: usize| -> u32 {
            (tokens as u64)
                .saturating_mul(100)
                .div_ceil(tok_x100)
                .min(u64::from(u32::MAX)) as u32
        };
        let pace = Duration::from_nanos(
            (WINDOW.as_nanos() * u128::from(tok_x100) / (FLOOR as u128 * 100)) as u64,
        )
        .min(MIXED_GAP);
        // Pace cold work at 25 ms per token (scaled for multi-token steps) until
        // the ring fills. An interruption still owes every observed replacement
        // and the next cold grant.
        let missing = FLOOR - self.times.len();
        let mut limit = if missing == 0 || (interrupt && !self.times.is_empty()) {
            MIXED_GAP
        } else {
            pace
        };
        if let Some(&last) = self.times.back() {
            limit = limit.saturating_sub(now.duration_since(last));
        }
        // Bound the first 400 commits as well as every subsequent expiry.
        // Charge the full startup slice before the first observed timestamp.
        let deadline = |elapsed: Duration, j: u32| {
            let left = WINDOW.saturating_sub(elapsed);
            // One 1,024-row return can occupy two full 512-row grants.
            left.saturating_sub(minimum.saturating_mul(j))
                .saturating_sub(reserve.saturating_mul(j.min(2)))
        };
        if missing > 0
            && let Some(&first) = self.times.front()
        {
            let elapsed = now.duration_since(first).saturating_add(pace);
            limit = limit.min(deadline(elapsed, steps_for(missing - 1)));
        }
        // Replace each occurrence by its expiry, including ties. The next
        // step replaces one batch of tokens, then remaining steps must fit.
        for (i, &at) in self.times.iter().enumerate() {
            limit = limit.min(deadline(now.duration_since(at), steps_for(missing + i)));
        }
        limit
    }
}

#[derive(Clone, Copy)]
pub(crate) struct MixedBudget {
    pub decode: Duration,
    pub row: Duration,
    pub step: Duration,
    pub cap: usize,
    pub decode_tok_per_step_x100: u64,
}

impl MixedBudget {
    fn fixed_and_min(&self, n: usize) -> Option<(usize, Duration, Duration, u64)> {
        use crate::ffi::{
            HM_MIXED_PREFILL_CHUNK_MAX, HM_MIXED_PREFILL_CHUNK_MIN, HM_STEP_PREFILL_RING_TOKENS,
        };
        let cap = self
            .cap
            .min(HM_MIXED_PREFILL_CHUNK_MAX)
            .min(HM_STEP_PREFILL_RING_TOKENS.saturating_sub(n));
        if n == 0 || cap == 0 || self.row.is_zero() {
            return None;
        }
        // The decode EMA can predate the current cohort. Allow an extra
        // marginal row per decoder until measured upper bounds exist.
        let fixed = self
            .decode
            .saturating_add(Duration::from_micros(MIXED_FIXED_US))
            .saturating_add(self.row.saturating_mul(n as u32));
        let minimum =
            fixed.saturating_add(self.row.saturating_mul(HM_MIXED_PREFILL_CHUNK_MIN as u32));
        let tok_x100 = self
            .decode_tok_per_step_x100
            .clamp(100, (FLOOR as u64) * 100);
        Some((cap, fixed, minimum, tok_x100))
    }

    pub(crate) fn can_fit_minimum(&self, n: usize) -> bool {
        use crate::ffi::HM_MIXED_PREFILL_CHUNK_MIN;
        let Some((cap, _, minimum, tok_x100)) = self.fixed_and_min(n) else {
            return false;
        };
        let min_steps = (FLOOR as u64).saturating_mul(100).div_ceil(tok_x100) as u32;
        cap >= HM_MIXED_PREFILL_CHUNK_MIN
            && minimum <= self.step
            && minimum.saturating_mul(min_steps) <= WINDOW
            && minimum.saturating_mul(2) <= MIXED_GAP
    }

    pub(crate) fn grant<'a>(
        &self,
        histories: impl ExactSizeIterator<Item = &'a DecodeWindow>,
        now: Instant,
        age: Duration,
        reserve: bool,
        other: bool,
    ) -> Option<usize> {
        use crate::ffi::{HM_MIXED_PREFILL_CHUNK_MAX, HM_MIXED_PREFILL_CHUNK_MIN};
        let (cap, fixed, minimum, tok_x100) = self.fixed_and_min(histories.len())?;
        let cost = |rows: usize| fixed.saturating_add(self.row.saturating_mul(rows as u32));
        let min_steps = (FLOOR as u64).saturating_mul(100).div_ceil(tok_x100) as u32;
        // Cap the tool reservation against both MIXED_GAP and the remaining
        // 10s window headroom so `can_fit_minimum` and `grant` agree.
        let window_tool_cap =
            minimum.saturating_add(WINDOW.saturating_sub(minimum.saturating_mul(min_steps)) / 2);
        let tool = if reserve {
            cost(HM_MIXED_PREFILL_CHUNK_MAX)
                .min(self.step)
                .min(MIXED_GAP.saturating_sub(minimum))
                .min(window_tool_cap)
                .max(minimum)
        } else {
            minimum
        };
        let extra = tool.saturating_sub(minimum);
        if minimum
            .saturating_mul(min_steps)
            .saturating_add(extra.saturating_mul(2))
            > WINDOW
            || minimum.saturating_add(tool) > MIXED_GAP
        {
            return None;
        }
        let mut limit = self.step.min(MIXED_GAP.saturating_sub(age));
        if other {
            limit = limit.saturating_sub(minimum);
        } else if reserve {
            limit = limit.min(MIXED_GAP - tool);
        }
        for history in histories {
            limit = limit.min(history.slack(now, minimum, extra, other, tok_x100));
        }
        let rows = (limit.saturating_sub(fixed).as_nanos() / self.row.as_nanos()).min(cap as u128)
            as usize;
        (rows >= cap.min(HM_MIXED_PREFILL_CHUNK_MIN)).then_some(rows)
    }
}

/// Shared admission reservation released when a request completes, fails, or
/// its parked session is evicted/revoked.
pub struct AdmissionLease {
    pub(crate) admitted_at: Instant,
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
            admitted_at: Instant::now(),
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

    pub(crate) fn completion_broken(&self) -> Option<Arc<AtomicBool>> {
        self.backend.completion_broken()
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

    pub fn fabric_gate_arc(&self) -> Arc<FabricGate> {
        self.fabric_gate.clone()
    }

    pub fn discard_parked_session(&self, key: crate::session::SessionKey) {
        self.backend.discard_parked_session(key);
    }

    pub fn speculator(&self) -> &Mutex<SuffixSpeculator> {
        self.speculator.as_ref()
    }

    /// Purge every speculation store and parked session owned by `user_id`.
    pub fn purge_user(&self, user_id: u32) -> usize {
        let removed = self.purge_speculation_user(user_id);
        removed.saturating_add(self.backend.purge_sessions(user_id))
    }

    /// Checked purge: speculation cleanup always runs, then an engine purge
    /// failure propagates instead of masquerading as a zero removed count.
    pub fn try_purge_user(
        &self,
        user_id: u32,
        canonical_scope: u64,
        token: u64,
    ) -> Result<usize, BackendError> {
        let before = self.purge_speculation_user(user_id);
        let engine = self
            .backend
            .try_purge_sessions_for(user_id, canonical_scope, token);
        let after = self.purge_speculation_user(user_id);
        let engine_removed = engine?;
        Ok(before.saturating_add(after).saturating_add(engine_removed))
    }

    fn purge_speculation_user(&self, user_id: u32) -> usize {
        match self.speculator.lock() {
            Ok(mut speculator) => speculator.purge_user(user_id),
            Err(poisoned) => poisoned.into_inner().purge_user(user_id),
        }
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
            DispatchTicket {
                _private: (),
                gate: Some(crate::ffi::DispatchGate {
                    keys: self.keys.clone(),
                    auth: auth.clone(),
                }),
            }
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
    fn adaptive_deadlines_include_ties_and_future_replacements() {
        let start = Instant::now();
        let ms = Duration::from_millis;
        let mut window = DecodeWindow::default();
        window.record(start, 2);
        window.record(start + ms(9_900), 398);
        let now = start + ms(9_940);
        assert_eq!(window.slack(now, ms(16), ms(24), false, 100), ms(20));
        assert_eq!(
            window.slack(now + Duration::from_nanos(1), ms(16), ms(24), false, 100),
            ms(20) - Duration::from_nanos(1)
        );
        window.record(now, 1);
        assert_eq!(window.slack(now, ms(16), ms(24), false, 100), ms(60));
        window.record(now, u64::MAX);
        assert_eq!(window.slack(now, ms(16), ms(24), false, 100), ms(250));
        assert_eq!(
            window.slack(now + ms(251), ms(16), ms(24), false, 100),
            Duration::ZERO
        );
    }

    #[test]
    fn adaptive_detects_late_replacement_even_after_a_burst() {
        let at = Instant::now();
        for late in [false, true] {
            let mut history = DecodeWindow::default();
            history.record(at, 1);
            history.record(at + Duration::from_millis(9_990), 399);
            assert_eq!(
                history.record(
                    at + Duration::from_secs(10) + Duration::from_nanos(u64::from(late)),
                    2
                ),
                !late
            );
        }
    }

    #[test]
    fn adaptive_grant_obeys_slowest_stream_and_cold_deadline() {
        let ms = Duration::from_millis;
        let start = Instant::now();
        let now = start + ms(9_975);
        let mut slow = DecodeWindow::default();
        slow.record(start, 1);
        slow.record(now, 399);
        let mut fast = DecodeWindow::default();
        fast.record(now, 400);
        let budget = MixedBudget {
            decode: ms(10),
            row: Duration::from_micros(250),
            step: ms(250),
            cap: 512,
            decode_tok_per_step_x100: 100,
        };
        let grant = |age, other| budget.grant([&fast, &slow].into_iter(), now, age, false, other);
        assert_eq!(grant(ms(0), false), Some(50));
        assert_eq!(grant(ms(225), false), Some(50));
        assert_eq!(grant(ms(236), false), None);
        assert_eq!(grant(ms(225), true), None);
        assert_eq!(
            budget.grant([&fast; 8].into_iter(), now, ms(0), true, false),
            Some(376)
        );
        assert_eq!(
            budget.grant([&fast; 2].into_iter(), now, ms(0), false, false),
            Some(512)
        );
        assert_eq!(budget.grant([].into_iter(), now, ms(0), false, false), None);
    }

    #[test]
    fn adaptive_history_resets_after_a_pure_step_and_rejects_overflow() {
        let now = Instant::now();
        let ms = Duration::from_millis;
        let mut history = DecodeWindow::default();
        assert_eq!(history.times.capacity(), 0);
        history.begin_step(1);
        assert!(history.times.capacity() >= 400);
        history.record(now, 400);
        history.begin_step(2);
        assert_eq!(
            history.slack(now, ms(16), Duration::ZERO, false, 100),
            ms(250)
        );
        history.begin_step(4);
        assert_eq!(
            history.slack(now, ms(16), Duration::ZERO, false, 100),
            ms(25)
        );
        let budget = MixedBudget {
            decode: ms(10),
            row: Duration::from_micros(250),
            step: ms(250),
            cap: usize::MAX,
            decode_tok_per_step_x100: 100,
        };
        let grant =
            |b: MixedBudget| b.grant([&history; 2].into_iter(), now, Duration::ZERO, true, false);
        for row in [Duration::ZERO, Duration::MAX] {
            assert_eq!(grant(MixedBudget { row, ..budget }), None);
        }
        for decode in [ms(44), Duration::MAX] {
            assert_eq!(grant(MixedBudget { decode, ..budget }), None);
        }
        assert_eq!(grant(MixedBudget { cap: 0, ..budget }), None);
        assert_eq!(grant(budget), Some(50));
    }

    #[test]
    fn adaptive_can_fit_minimum_matches_grant_window_cap() {
        let now = Instant::now();
        let ms = Duration::from_millis;
        let us = Duration::from_micros;
        let mut fast = DecodeWindow::default();
        fast.record(now, 400);
        let dead_zone_cases = [
            (ms(18), us(250), ms(250), 100u64, Some(16)),
            (ms(16), us(350), ms(250), 100u64, None),
            (ms(18_100 / 1000) + us(100), us(250), ms(120), 100u64, None),
        ];
        for (decode, row, step, decode_tok_per_step_x100, expected_exact) in dead_zone_cases {
            let budget = MixedBudget {
                decode,
                row,
                step,
                cap: 512,
                decode_tok_per_step_x100,
            };
            assert!(
                budget.can_fit_minimum(2),
                "expected feasible minimum for {decode:?}/{row:?}/{step:?}/{decode_tok_per_step_x100}"
            );
            let granted =
                budget.grant([&fast, &fast].into_iter(), now, Duration::ZERO, true, false);
            assert!(
                granted.is_some(),
                "dead-zone rejected feasible budget {decode:?}/{row:?}/{step:?}/{decode_tok_per_step_x100}"
            );
            if let Some(expected) = expected_exact {
                assert_eq!(granted, Some(expected));
            }
        }
        // At 4 tok/step, steps_for(399) = 100; 91ms/350us gives minimum = 99.3ms,
        // so 100 future steps + the current step require 10.0293s > 10s even with reserve=false.
        let dspine_infeasible_slack = MixedBudget {
            decode: ms(91),
            row: us(350),
            step: ms(250),
            cap: 512,
            decode_tok_per_step_x100: 400,
        };
        assert_eq!(
            dspine_infeasible_slack.grant(
                [&fast, &fast].into_iter(),
                now,
                Duration::ZERO,
                false,
                false
            ),
            None
        );
        for infeasible in [
            MixedBudget {
                decode: ms(25),
                row: us(250),
                step: ms(250),
                cap: 512,
                decode_tok_per_step_x100: 100,
            },
            MixedBudget {
                decode: ms(130),
                row: us(250),
                step: ms(250),
                cap: 512,
                decode_tok_per_step_x100: 400,
            },
        ] {
            assert!(!infeasible.can_fit_minimum(2));
            assert_eq!(
                infeasible.grant([&fast, &fast].into_iter(), now, Duration::ZERO, true, false),
                None
            );
        }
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
