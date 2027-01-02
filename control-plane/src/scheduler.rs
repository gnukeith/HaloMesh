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

use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::ffi::{
    Backend, BackendCompletion, BackendCompletionFn, BackendError, BatchRequest, BatchResult,
    DispatchTicket, ImageRecord, PrefixAttach, SamplingParams, TokenSink,
};
use crate::keys::{AuthContext, KeyStore};
use crate::prefix::{
    ACTIVE_WINDOW_RING_BYTES, BudgetError, COMPRESSOR_STATE_BYTES, DEFAULT_NATIVE_KV_POOL_BYTES,
    MAX_IMAGE_ROWS, MemoryBudget, NEMO_SEQ_STATE_BYTES, POOL_ENGRAM, POOL_KV, native_kv_pool_pages,
    nemo_request_pages,
};
use crate::session::SessionRequest;
use crate::speculation::{SpecConfig, SuffixSpeculator};
use crate::template::DsmlTemplatePlan;
use crate::tokenizer::ModelArch;

/// Per-active-sequence resident state (sliding-window ring + compressor state).
pub const ACTIVE_SEQ_STATE_BYTES: u64 = ACTIVE_WINDOW_RING_BYTES + COMPRESSOR_STATE_BYTES;
/// Native per-active-sequence state charged to the KV pool for `model_arch`.
pub const fn active_seq_state_bytes(model_arch: ModelArch) -> u64 {
    match model_arch {
        ModelArch::DeepSeekV4 => ACTIVE_SEQ_STATE_BYTES,
        ModelArch::NemoChonk => NEMO_SEQ_STATE_BYTES,
    }
}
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
    pub model_arch: ModelArch,
    pub native_kv_pool_bytes: u64,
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
            model_arch: ModelArch::DeepSeekV4,
            native_kv_pool_bytes: DEFAULT_NATIVE_KV_POOL_BYTES,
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
fn scheduler_backend_error(err: BackendError) -> SchedulerError {
    match err {
        BackendError::Capacity => SchedulerError::Capacity,
        other => SchedulerError::Backend(other),
    }
}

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
    pub(crate) waited: bool,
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
        let waited = state.burst_active || state.burst_waiting > 0;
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
            return StepGuard { gate: self, waited };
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

struct LeaseResources {
    running: Arc<Mutex<u32>>,
    budget: Arc<Mutex<MemoryBudget>>,
    kv_bytes: Option<u64>,
    running_held: bool,
    resume_probe: Option<OwnedSemaphorePermit>,
    page_permit: Option<OwnedSemaphorePermit>,
}

impl LeaseResources {
    fn release(&mut self) {
        if std::mem::replace(&mut self.running_held, false)
            && let Ok(mut guard) = self.running.lock()
        {
            *guard = guard.saturating_sub(1);
        }
        if let Some(bytes) = self.kv_bytes.take()
            && let Ok(mut budget) = self.budget.lock()
        {
            let _ = budget.release(POOL_KV, bytes);
        }
        drop(self.page_permit.take());
    }
}

impl Drop for LeaseResources {
    fn drop(&mut self) {
        self.release();
    }
}

struct LeaseTeardownStore {
    broken: Arc<AtomicBool>,
    pending: Mutex<Vec<LeaseResources>>,
}

/// Backend-owned sink that keeps native-live leases charged until engine
/// teardown completes, including worker-panic unwinding.
#[derive(Clone)]
pub(crate) struct LeaseTeardown {
    store: Arc<LeaseTeardownStore>,
}

impl LeaseTeardown {
    pub(crate) fn new(broken: Arc<AtomicBool>) -> Self {
        Self {
            store: Arc::new(LeaseTeardownStore {
                broken,
                pending: Mutex::new(Vec::new()),
            }),
        }
    }

    fn is_broken(&self) -> bool {
        self.store.broken.load(Ordering::Acquire)
    }

    fn defer(&self, resources: LeaseResources) {
        self.store
            .pending
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(resources);
    }

    pub(crate) fn release_all(&self) {
        self.store
            .pending
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
    }
}

/// Shared admission reservation released when a request completes, fails, or
/// its parked session is evicted/revoked.
pub struct AdmissionLease {
    resources: Mutex<Option<LeaseResources>>,
    page_quota: Option<Arc<Semaphore>>,
    deferred_release: AtomicBool,
    teardown: Mutex<Option<LeaseTeardown>>,
}

impl fmt::Debug for AdmissionLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let running_held = self
            .resources
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().map(|resources| resources.running_held))
            .unwrap_or(false);
        f.debug_struct("AdmissionLease")
            .field("running_held", &running_held)
            .finish()
    }
}

impl AdmissionLease {
    pub(crate) fn new(
        running: Arc<Mutex<u32>>,
        budget: Arc<Mutex<MemoryBudget>>,
        page_quota: Option<Arc<Semaphore>>,
        resume_probe: Option<OwnedSemaphorePermit>,
    ) -> Self {
        Self {
            resources: Mutex::new(Some(LeaseResources {
                running,
                budget,
                kv_bytes: None,
                running_held: resume_probe.is_none(),
                resume_probe,
                page_permit: None,
            })),
            page_quota,
            deferred_release: AtomicBool::new(false),
            teardown: Mutex::new(None),
        }
    }

    pub(crate) fn attach_teardown(&self, teardown: LeaseTeardown) {
        if let Ok(mut slot) = self.teardown.lock()
            && slot.is_none()
        {
            *slot = Some(teardown);
        }
    }

    pub(crate) fn resume_only(&self) -> bool {
        self.resources.lock().ok().is_none_or(|guard| {
            guard
                .as_ref()
                .is_none_or(|resources| resources.resume_probe.is_some())
        })
    }

    pub(crate) fn reserve_pages(&self, pages: u64, credit: Option<&AdmissionLease>) -> bool {
        let Some(quota) = self.page_quota.as_ref() else {
            return false;
        };
        let Ok(pages) = u32::try_from(pages) else {
            return false;
        };
        if pages == 0 {
            return false;
        }
        let Ok(mut guard) = self.resources.lock() else {
            return false;
        };
        let Some(resources) = guard.as_mut() else {
            return false;
        };
        if let Some(credit) = credit {
            let Ok(mut parked) = credit.resources.lock() else {
                return false;
            };
            let Some(old) = parked.as_mut() else {
                return false;
            };
            let Some(permit) = old.page_permit.as_mut() else {
                return false;
            };
            if !old.running_held
                || old.kv_bytes != Some(NEMO_SEQ_STATE_BYTES)
                || !Arc::ptr_eq(&old.running, &resources.running)
                || !Arc::ptr_eq(&old.budget, &resources.budget)
                || !Arc::ptr_eq(permit.semaphore(), quota)
            {
                return false;
            }
            // The worker verified an extension of this exact history. Grow
            // before taking ownership so a refusal leaves the old lease intact.
            if pages as usize > permit.num_permits() {
                let extra = pages - permit.num_permits() as u32;
                let Ok(extra) = quota.clone().try_acquire_many_owned(extra) else {
                    return false;
                };
                permit.merge(extra);
            }
            std::mem::swap(resources, old);
            return true;
        }
        if !resources.running_held || resources.kv_bytes != Some(NEMO_SEQ_STATE_BYTES) {
            return false;
        }
        if let Some(permit) = resources.page_permit.as_ref() {
            return permit.num_permits() >= pages as usize;
        }
        let Ok(permit) = quota.clone().try_acquire_many_owned(pages) else {
            return false;
        };
        resources.page_permit = Some(permit);
        true
    }

    pub(crate) fn shrink_pages(&self, pages: u64) {
        if self.deferred_release.load(Ordering::Acquire) {
            return;
        }
        let Ok(pages) = usize::try_from(pages) else {
            return;
        };
        if pages == 0 {
            return;
        }
        let Ok(mut guard) = self.resources.lock() else {
            return;
        };
        let Some(resources) = guard.as_mut() else {
            return;
        };
        let Some(permit) = resources.page_permit.as_mut() else {
            return;
        };
        let current = permit.num_permits();
        if pages >= current {
            return;
        }
        if let Some(excess) = permit.split(current - pages) {
            drop(excess);
        }
    }

    /// Keep this lease charged across native teardown when a cancel could not
    /// free its engine sequence. The final drop still releases it.
    pub(crate) fn retain_until_teardown(&self) {
        self.deferred_release.store(true, Ordering::Release);
    }

    pub(crate) fn reserve_kv(&self, delta: u64) -> Result<(), BudgetError> {
        let mut guard = self
            .resources
            .lock()
            .map_err(|_| BudgetError::BrokenInvariant)?;
        let resources = guard.as_mut().ok_or(BudgetError::BrokenInvariant)?;
        let mut budget = resources
            .budget
            .lock()
            .map_err(|_| BudgetError::BrokenInvariant)?;
        budget.try_reserve(POOL_KV, delta)?;
        resources.kv_bytes = Some(delta);
        Ok(())
    }

    /// Release both the sequence slot and reserved KV bytes exactly once.
    pub fn release(&self) {
        if self.deferred_release.load(Ordering::Acquire) {
            return;
        }
        self.release_now();
    }

    fn release_now(&self) {
        if let Some(mut resources) = self
            .resources
            .lock()
            .ok()
            .and_then(|mut guard| guard.take())
        {
            resources.release();
        }
    }
}

impl Drop for AdmissionLease {
    fn drop(&mut self) {
        // A failed packed cancel may still belong to the unwinding worker,
        // even though its callback has already deferred the explicit release.
        if let Some(teardown) = self.teardown.lock().ok().and_then(|mut guard| guard.take())
            && teardown.is_broken()
            && let Some(resources) = self
                .resources
                .lock()
                .ok()
                .and_then(|mut guard| guard.take())
        {
            teardown.defer(resources);
            return;
        }
        self.release_now();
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
    page_quota: Option<Arc<Semaphore>>,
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
        let page_quota = (config.model_arch == ModelArch::NemoChonk).then(|| {
            let pages = native_kv_pool_pages(config.model_arch, config.native_kv_pool_bytes)
                .ok()
                .and_then(|pages| usize::try_from(pages).ok())
                .unwrap_or(0);
            Arc::new(Semaphore::new(pages))
        });
        Self {
            keys,
            budget,
            page_quota,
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
        // The software checkpoint layout only represents DeepSeek state.
        self.config.model_arch == ModelArch::DeepSeekV4 && self.backend.supports_prefix_cache()
    }

    pub fn supports_seed_drafts(&self) -> bool {
        self.backend.supports_seed_drafts()
    }

    pub fn backend_uses_live_prefix_cache(&self) -> bool {
        self.supports_prefix_cache() && self.backend.uses_live_prefix_cache()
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
        if self.config.model_arch == ModelArch::NemoChonk
            && (!images.is_empty() || template.is_some())
        {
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
        let new_lease = |probe| {
            Arc::new(AdmissionLease::new(
                self.running.clone(),
                self.budget.clone(),
                self.page_quota.clone(),
                probe,
            ))
        };
        let admission = self.admit_sequences(1).and_then(|running_after| {
            let lease = new_lease(None);
            let reserved = running_after.saturating_sub(1);
            // A spare sequence slot does not guarantee a spare prefill row.
            if reserved >= self.config.max_batch_tokens {
                return Err(SchedulerError::Capacity);
            }
            lease
                .reserve_kv(active_seq_state_bytes(self.config.model_arch))
                .map_err(SchedulerError::Budget)?;
            Ok((lease, reserved))
        });
        let (lease, decode_reserved, resume_worker) = match admission {
            Ok((lease, reserved)) => (lease, reserved, None),
            Err(
                err @ (SchedulerError::Capacity | SchedulerError::Budget(BudgetError::Exhausted)),
            ) if self.config.model_arch == ModelArch::NemoChonk && session.is_some() => {
                // Bound queued work even when every slot is occupied. This
                // lease can only inherit an already charged parked sequence.
                let probe = self.backend.try_resume_probe().ok_or(err)?;
                (
                    new_lease(Some(probe.permit)),
                    // A successful probe reuses one parked slot. That slot
                    // cannot also decode alongside its own prefill.
                    self.running().saturating_sub(1),
                    Some(probe.worker),
                )
            }
            Err(err) => return Err(err),
        };
        // Both planners must count the same competing decodes, even when
        // the entire batch is a single resumed sequence.
        let planned = self.plan_ragged_batch(&[PendingUserWork {
            user_id: seq_owner,
            pending_prefill_tokens: pending_u32,
            active_decodes: decode_reserved,
            acceptance_permille: 0,
            coalesced_tool_prefill: false,
        }]);
        let planned_chunk = planned
            .iter()
            .find(|entry| entry.user_id == seq_owner)
            .map(|entry| entry.prefill_tokens)
            .unwrap_or(0);
        let chunk = self
            .choose_prefill_chunk(pending_u32, decode_reserved)
            .min(planned_chunk);
        if chunk == 0 {
            return Err(SchedulerError::Capacity);
        }
        // Session requests may resume a parked lease; the worker reserves
        // pages after confirming the match and crediting the parked pages.
        if self.config.model_arch == ModelArch::NemoChonk && session.is_none() {
            let pages = nemo_request_pages(input_tokens.len(), max_tokens)
                .ok_or(SchedulerError::ContextExceeded)?;
            if !lease.reserve_pages(pages, None) {
                return Err(SchedulerError::Capacity);
            }
        }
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
            on_complete(outcome.result.map_err(scheduler_backend_error));
        });
        let request = Arc::new(request);
        match resume_worker {
            Some(worker) => worker.submit_async_inner(ticket, request, sink, Some(lease), driver),
            None => self
                .backend
                .clone()
                .submit_async(ticket, request, sink, Some(lease), driver),
        }
        .map_err(scheduler_backend_error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_seq_state_bytes_preserves_spellbreak_and_tracks_nemo() {
        assert_eq!(
            active_seq_state_bytes(ModelArch::DeepSeekV4),
            ACTIVE_SEQ_STATE_BYTES
        );
        assert_eq!(
            active_seq_state_bytes(ModelArch::NemoChonk),
            NEMO_SEQ_STATE_BYTES
        );
        #[cfg(not(feature = "nemo-nano"))]
        const NEMO_SEQ_STATE_EXPECTED: u64 = 118_407_168;
        #[cfg(feature = "nemo-nano")]
        const NEMO_SEQ_STATE_EXPECTED: u64 = 56_852_480;
        assert_eq!(NEMO_SEQ_STATE_BYTES, NEMO_SEQ_STATE_EXPECTED);
        const { assert!(NEMO_SEQ_STATE_BYTES > ACTIVE_SEQ_STATE_BYTES) };
    }

    #[test]
    fn native_pool_pages_match_runtime_geometry() {
        let pool = 20u64 * 1024 * 1024 * 1024;
        let pages = native_kv_pool_pages(ModelArch::NemoChonk, pool).expect("valid pool");
        #[cfg(feature = "nemo-nano")]
        assert_eq!(pages, 16_384);
        #[cfg(not(feature = "nemo-nano"))]
        assert_eq!(pages, pool / crate::prefix::NEMO_KV_PAGE_BYTES);
        assert_eq!(
            native_kv_pool_pages(ModelArch::NemoChonk, 0),
            Err(crate::prefix::PrefixError::InvalidKvPool)
        );
        assert_eq!(
            native_kv_pool_pages(ModelArch::NemoChonk, u64::MAX),
            Err(crate::prefix::PrefixError::InvalidKvPool)
        );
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
