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
}

/// Shared admission reservation released when a request completes, fails, or
/// its parked session is evicted/revoked.
pub struct AdmissionLease {
    running: Arc<Mutex<u32>>,
    active_by_user: Arc<Mutex<HashMap<u32, u32>>>,
    user_id: u32,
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
    pub(crate) fn new(
        running: Arc<Mutex<u32>>,
        active_by_user: Arc<Mutex<HashMap<u32, u32>>>,
        user_id: u32,
        budget: Arc<Mutex<MemoryBudget>>,
    ) -> Self {
        if let Ok(mut per_user) = active_by_user.lock() {
            let count = per_user.entry(user_id).or_insert(0);
            *count = count.saturating_add(1);
        }
        Self {
            running,
            active_by_user,
            user_id,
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
        if self.running_held.swap(false, Ordering::AcqRel) {
            if let Ok(mut guard) = self.running.lock() {
                *guard = guard.saturating_sub(1);
            }
            if let Ok(mut per_user) = self.active_by_user.lock()
                && let Some(count) = per_user.get_mut(&self.user_id)
            {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    per_user.remove(&self.user_id);
                }
            }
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

enum BlockingSinkMsg {
    Emit {
        token_id: u32,
        text: String,
        index: u32,
        flags: u32,
        reply: std::sync::mpsc::SyncSender<bool>,
    },
    EmitNoReply {
        token_id: u32,
        text: String,
        index: u32,
        flags: u32,
    },
    Flush,
    Done,
}

/// Safe channel-backed sink bridge for blocking `submit_batch*` wrappers.
/// Once the caller exits, dropping the receiver causes any retained sink
/// reference to return `false` cleanly with zero `unsafe`.
struct BlockingSink {
    tx: std::sync::mpsc::Sender<BlockingSinkMsg>,
    caller_thread: std::thread::ThreadId,
    submitting: AtomicBool,
}

impl TokenSink for BlockingSink {
    fn emit(&self, token_id: u32, text: &str, index: u32, flags: u32) -> bool {
        if self.submitting.load(Ordering::Acquire)
            && std::thread::current().id() == self.caller_thread
        {
            return self
                .tx
                .send(BlockingSinkMsg::EmitNoReply {
                    token_id,
                    text: text.to_owned(),
                    index,
                    flags,
                })
                .is_ok();
        }
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        if self
            .tx
            .send(BlockingSinkMsg::Emit {
                token_id,
                text: text.to_owned(),
                index,
                flags,
                reply: reply_tx,
            })
            .is_err()
        {
            return false;
        }
        reply_rx.recv().unwrap_or(false)
    }

    fn flush(&self) {
        let _ = self.tx.send(BlockingSinkMsg::Flush);
    }
}

struct DoneOnDrop {
    tx: std::sync::mpsc::Sender<BlockingSinkMsg>,
}

impl Drop for DoneOnDrop {
    fn drop(&mut self) {
        let _ = self.tx.send(BlockingSinkMsg::Done);
    }
}

pub(crate) fn run_blocking_sink<R, E, F>(
    sink: &dyn TokenSink,
    fallback_err: E,
    submit: F,
) -> Result<R, E>
where
    R: Send + 'static,
    E: Send + 'static,
    F: FnOnce(Arc<dyn TokenSink>, Box<dyn FnOnce(Result<R, E>) + Send + 'static>) -> Result<(), E>,
{
    let (msg_tx, msg_rx) = std::sync::mpsc::channel();
    let (res_tx, res_rx) = std::sync::mpsc::channel();
    let bridge = Arc::new(BlockingSink {
        tx: msg_tx.clone(),
        caller_thread: std::thread::current().id(),
        submitting: AtomicBool::new(true),
    });
    let done_guard = DoneOnDrop { tx: msg_tx };
    let on_complete: Box<dyn FnOnce(Result<R, E>) + Send + 'static> = Box::new(move |result| {
        let _ = res_tx.send(result);
        drop(done_guard);
    });
    let submit_res = submit(bridge.clone(), on_complete);
    bridge.submitting.store(false, Ordering::Release);
    submit_res?;
    while let Ok(msg) = msg_rx.recv() {
        match msg {
            BlockingSinkMsg::Emit {
                token_id,
                text,
                index,
                flags,
                reply,
            } => {
                let keep = sink.emit(token_id, &text, index, flags);
                let _ = reply.send(keep);
            }
            BlockingSinkMsg::EmitNoReply {
                token_id,
                text,
                index,
                flags,
            } => {
                let _ = sink.emit(token_id, &text, index, flags);
            }
            BlockingSinkMsg::Flush => sink.flush(),
            BlockingSinkMsg::Done => break,
        }
    }
    drop(msg_rx);
    res_rx.recv().unwrap_or(Err(fallback_err))
}

pub type SchedulerCompletion =
    Box<dyn FnOnce(Result<BatchResult, SchedulerError>) + Send + 'static>;

pub struct Scheduler {
    keys: Arc<KeyStore>,
    budget: Arc<Mutex<MemoryBudget>>,
    backend: Arc<dyn Backend>,
    config: SchedulerConfig,
    running: Arc<Mutex<u32>>,
    active_by_user: Arc<Mutex<HashMap<u32, u32>>>,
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
            active_by_user: Arc::new(Mutex::new(HashMap::new())),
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
    /// Serialized with `dispatch_gate_lock` so an already-authenticated request
    /// cannot enqueue into the backend after revocation purge completes.
    pub fn purge_user(&self, user_id: u32) -> usize {
        let _gate = self
            .dispatch_gate_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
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
        run_blocking_sink(
            sink,
            SchedulerError::Backend(BackendError::Unavailable),
            |bridge, on_complete| {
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
                    bridge,
                    on_complete,
                )
            },
        )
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
        run_blocking_sink(
            sink,
            SchedulerError::Backend(BackendError::Unavailable),
            |bridge, on_complete| {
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
                    bridge,
                    on_complete,
                )
            },
        )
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
        let planned_chunk = {
            let per_user = self
                .active_by_user
                .lock()
                .map_err(|_| SchedulerError::Invalid)?;
            let mut work_items: Vec<PendingUserWork> = Vec::with_capacity(per_user.len() + 1);
            let mut owner_decodes = 0u32;
            for (&uid, &count) in per_user.iter() {
                if count == 0 {
                    continue;
                }
                if uid == seq_owner {
                    owner_decodes = count;
                } else {
                    work_items.push(PendingUserWork {
                        user_id: uid,
                        pending_prefill_tokens: 0,
                        active_decodes: count,
                        acceptance_permille: 0,
                        coalesced_tool_prefill: false,
                    });
                }
            }
            work_items.push(PendingUserWork {
                user_id: seq_owner,
                pending_prefill_tokens: pending_u32,
                active_decodes: owner_decodes,
                acceptance_permille: 0,
                coalesced_tool_prefill: false,
            });
            let planned = self.plan_ragged_batch(&work_items);
            planned
                .iter()
                .find(|entry| entry.user_id == seq_owner)
                .map(|entry| entry.prefill_tokens)
                .unwrap_or(0)
        };
        if planned_chunk == 0 {
            return Err(SchedulerError::Capacity);
        }
        let running_after = self.admit_sequences(1)?;
        let lease = Arc::new(AdmissionLease::new(
            self.running.clone(),
            self.active_by_user.clone(),
            seq_owner,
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
        let completion_lease = lease.clone();
        let driver: BackendCompletionFn = Box::new(move |outcome: BackendCompletion| {
            if !outcome.parked {
                completion_lease.release();
            }
            on_complete(outcome.result.map_err(SchedulerError::Backend));
        });
        let _gate = self
            .dispatch_gate_lock
            .lock()
            .map_err(|_| SchedulerError::Invalid)?;
        if self.keys.epoch() != epoch || !self.keys.dispatch_gate(auth, seq_owner) {
            return Err(SchedulerError::KeyRevoked);
        }
        let ticket = DispatchTicket { _private: () };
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

    #[test]
    fn blocking_submit_is_sound_even_if_backend_retains_sink() {
        struct SinkHoardingBackend {
            saved: Mutex<Option<Arc<dyn TokenSink>>>,
        }
        impl Backend for SinkHoardingBackend {
            fn submit_batch(
                &self,
                _ticket: &DispatchTicket,
                _request: &BatchRequest,
                _sink: &dyn TokenSink,
            ) -> Result<BatchResult, BackendError> {
                unreachable!()
            }
            fn submit_async(
                self: Arc<Self>,
                _ticket: DispatchTicket,
                _request: Arc<BatchRequest>,
                sink: Arc<dyn TokenSink>,
                _lease: Option<Arc<AdmissionLease>>,
                completion: BackendCompletionFn,
            ) -> Result<(), BackendError> {
                *self.saved.lock().expect("lock") = Some(sink);
                completion(crate::ffi::BackendCompletion {
                    result: Ok(BatchResult {
                        output_text: String::new(),
                        input_tokens: 1,
                        output_tokens: 0,
                        cache_hit_tokens: 0,
                        finish_reason: crate::ffi::FinishReason::Stop,
                    }),
                    parked: false,
                });
                Ok(())
            }
        }
        struct StackSink {
            tag: String,
        }
        impl TokenSink for StackSink {
            fn emit(&self, _id: u32, _text: &str, _idx: u32, _flags: u32) -> bool {
                !self.tag.is_empty()
            }
        }

        let dir = std::env::temp_dir().join(format!("hm-sched-sink-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let keys =
            Arc::new(KeyStore::open(dir.join("k.db"), dir.join("p.bin"), None).expect("keys"));
        let user = keys.add_key(Some(1), false, false).expect("user");
        let auth = keys.verify(&user.raw_key).expect("auth");
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(128 * 1024 * 1024, 1_000_000, 1_000_000).expect("budget"),
        ));
        let backend = Arc::new(SinkHoardingBackend {
            saved: Mutex::new(None),
        });
        let sched = Scheduler::new(keys, budget, backend.clone(), SchedulerConfig::default());
        {
            let local_sink = StackSink {
                tag: "live".to_owned(),
            };
            sched
                .submit_batch(
                    &auth,
                    1,
                    "m",
                    vec![1],
                    4,
                    false,
                    None,
                    None,
                    Arc::new(AtomicBool::new(false)),
                    &local_sink,
                )
                .expect("submit");
        }
        // `local_sink` is now dropped; invoking retained sink must return false safely without UB.
        let retained = backend.saved.lock().expect("lock").clone().expect("saved");
        assert!(!retained.emit(1, "after-drop", 0, 0));
        retained.flush();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_users_preserve_drr_state_in_scheduler() {
        struct HoldBackend {
            completions: Mutex<Vec<BackendCompletionFn>>,
        }
        impl Backend for HoldBackend {
            fn submit_batch(
                &self,
                _ticket: &DispatchTicket,
                _request: &BatchRequest,
                _sink: &dyn TokenSink,
            ) -> Result<BatchResult, BackendError> {
                unreachable!()
            }
            fn submit_async(
                self: Arc<Self>,
                _ticket: DispatchTicket,
                _request: Arc<BatchRequest>,
                _sink: Arc<dyn TokenSink>,
                _lease: Option<Arc<AdmissionLease>>,
                completion: BackendCompletionFn,
            ) -> Result<(), BackendError> {
                self.completions.lock().expect("lock").push(completion);
                Ok(())
            }
        }
        let dir = std::env::temp_dir().join(format!("hm-sched-drr-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let keys =
            Arc::new(KeyStore::open(dir.join("k.db"), dir.join("p.bin"), None).expect("keys"));
        let u1 = keys.add_key(Some(10), false, false).expect("u1");
        let u2 = keys.add_key(Some(20), false, false).expect("u2");
        let a1 = keys.verify(&u1.raw_key).expect("a1");
        let a2 = keys.verify(&u2.raw_key).expect("a2");
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(256 * 1024 * 1024, 1_000_000, 1_000_000).expect("budget"),
        ));
        let backend = Arc::new(HoldBackend {
            completions: Mutex::new(Vec::new()),
        });
        let sched = Scheduler::new(keys, budget, backend.clone(), SchedulerConfig::default());
        struct DummySink;
        impl TokenSink for DummySink {
            fn emit(&self, _: u32, _: &str, _: u32, _: u32) -> bool {
                true
            }
        }
        let noop: Arc<dyn TokenSink> = Arc::new(DummySink);
        sched
            .submit_async_with_images(
                &a1,
                10,
                "m",
                vec![1; 64],
                8,
                SamplingParams::default(),
                false,
                None,
                None,
                Arc::new(AtomicBool::new(false)),
                Vec::new(),
                None,
                None,
                noop.clone(),
                Box::new(|_| {}),
            )
            .expect("u1");
        sched
            .submit_async_with_images(
                &a2,
                20,
                "m",
                vec![1; 64],
                8,
                SamplingParams::default(),
                false,
                None,
                None,
                Arc::new(AtomicBool::new(false)),
                Vec::new(),
                None,
                None,
                noop,
                Box::new(|_| {}),
            )
            .expect("u2");
        // Both active users must still be tracked in DrrPlanner (User 2 must not wipe User 1).
        let planner = sched.planner.lock().expect("planner");
        assert!(
            planner.order.contains(&10) && planner.order.contains(&20),
            "DRR planner wiped active user 10 when user 20 submitted: {:?}",
            planner.order
        );
        drop(planner);
        for cb in backend.completions.lock().expect("lock").drain(..) {
            cb(crate::ffi::BackendCompletion {
                result: Err(BackendError::Cancelled),
                parked: false,
            });
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn purge_user_serializes_with_submit_async_dispatch_gate() {
        struct GateProbeBackend {
            in_purge: AtomicBool,
            overlap_detected: AtomicBool,
            purge_entered: std::sync::Barrier,
            purge_release: std::sync::Barrier,
        }
        impl Backend for GateProbeBackend {
            fn submit_batch(
                &self,
                _ticket: &DispatchTicket,
                _request: &BatchRequest,
                _sink: &dyn TokenSink,
            ) -> Result<BatchResult, BackendError> {
                unreachable!()
            }
            fn submit_async(
                self: Arc<Self>,
                _ticket: DispatchTicket,
                _request: Arc<BatchRequest>,
                _sink: Arc<dyn TokenSink>,
                _lease: Option<Arc<AdmissionLease>>,
                completion: BackendCompletionFn,
            ) -> Result<(), BackendError> {
                if self.in_purge.load(Ordering::Acquire) {
                    self.overlap_detected.store(true, Ordering::Release);
                }
                completion(BackendCompletion {
                    result: Ok(BatchResult {
                        output_text: String::new(),
                        input_tokens: 0,
                        output_tokens: 0,
                        cache_hit_tokens: 0,
                        finish_reason: crate::ffi::FinishReason::Stop,
                    }),
                    parked: false,
                });
                Ok(())
            }
            fn purge_sessions(&self, _user_id: u32) -> usize {
                self.in_purge.store(true, Ordering::Release);
                self.purge_entered.wait();
                self.purge_release.wait();
                self.in_purge.store(false, Ordering::Release);
                0
            }
        }
        struct DummySink;
        impl TokenSink for DummySink {
            fn emit(&self, _: u32, _: &str, _: u32, _: u32) -> bool {
                true
            }
        }

        let dir = std::env::temp_dir().join(format!("hm-sched-purge-race-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let keys =
            Arc::new(KeyStore::open(dir.join("k.db"), dir.join("p.bin"), None).expect("keys"));
        let user = keys.add_key(Some(30), false, false).expect("u30");
        let auth = keys.verify(&user.raw_key).expect("a30");
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(256 * 1024 * 1024, 1_000_000, 1_000_000).expect("budget"),
        ));
        let backend = Arc::new(GateProbeBackend {
            in_purge: AtomicBool::new(false),
            overlap_detected: AtomicBool::new(false),
            purge_entered: std::sync::Barrier::new(2),
            purge_release: std::sync::Barrier::new(2),
        });
        let sched = Arc::new(Scheduler::new(
            keys.clone(),
            budget,
            backend.clone(),
            SchedulerConfig::default(),
        ));
        // Start purge_user while the key is STILL VALID so the concurrent submit
        // passes the initial dispatch_gate check, reserves capacity/lease, and
        // actually contends on `dispatch_gate_lock` held by `purge_user`.
        let s_purge = sched.clone();
        let purge_thread = std::thread::spawn(move || s_purge.purge_user(30));
        backend.purge_entered.wait();
        let s_sub = sched.clone();
        let sub_thread = std::thread::spawn(move || {
            s_sub.submit_async_with_images(
                &auth,
                30,
                "m",
                vec![1, 2],
                4,
                SamplingParams::default(),
                false,
                None,
                None,
                Arc::new(AtomicBool::new(false)),
                Vec::new(),
                None,
                None,
                Arc::new(DummySink),
                Box::new(|_| {}),
            )
        });
        // Wait until `submit_async_with_images` has passed initial auth + admitted
        // its lease (running() == 1) and is blocked on `dispatch_gate_lock`.
        while sched.running() == 0 {
            std::thread::yield_now();
        }
        // Revoke the key while `purge_sessions` still holds `dispatch_gate_lock`,
        // then release purge; submit must wake, see KeyRevoked, and release lease.
        assert!(keys.revoke(user.info.id).expect("revoke"));
        backend.purge_release.wait();
        purge_thread.join().expect("purge");
        let res = sub_thread.join().expect("submit");
        assert!(
            matches!(res, Err(SchedulerError::KeyRevoked)),
            "revoked submit contending with purge_user must fail with KeyRevoked, got {res:?}"
        );
        assert_eq!(sched.running(), 0, "rejected submit must release its lease");
        assert!(
            !backend.overlap_detected.load(Ordering::Acquire),
            "submit_async must never overlap with purge_sessions"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
