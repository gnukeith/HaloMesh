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

/// Step budget used to age pending prefills and to advance the virtual clock
/// when callers use `plan` instead of `plan_at`.
pub const DRR_STEP_BUDGET_NS: u64 = 250_000_000;
/// Trailing window over which committed decode tokens are summed per owner.
pub const DRR_COMMITTED_WINDOW_NS: u64 = 10_000_000_000;
/// Policy default: an active decoder that committed fewer than this many
/// tokens in the trailing window is urgent. Configurable, not an admission
/// rule.
pub const DEFAULT_COMMITTED_FLOOR_TOKENS: u64 = 400;
/// Policy default: an active decoder with no commit for this long is urgent
/// (two step budgets).
pub const DEFAULT_MAX_COMMIT_GAP_NS: u64 = 2 * DRR_STEP_BUDGET_NS;
/// A waiting prefill earns one eighth of `chunk_cap` of protected reserve per
/// step budget waited.
pub const PREFILL_AGING_GROWTH_DIVISOR: u32 = 8;

/// Multi-user deficit round-robin prefill planner with global decode-first
/// reservation, per-slot verify caps, deficit carry, and a rotating cursor.
///
/// Anti-starvation policy (defaults configurable, never admission rules):
/// - Committed-token fairness: each decode-active owner carries a trailing
///   10 s committed-token window. An owner is urgent while its window is
///   below `floor_tokens` or its gap since the last commit exceeds
///   `max_gap_ns`. While any decoder is urgent, non-urgent owners receive
///   mandatory rows only, and urgent owners are served first.
/// - Lead cap: speculative verify rows are bounded against the minimum
///   projected committed total across decode-active owners.
/// - Prefill aging: pending prefills protect a growing share of the batch
///   from decode/verify (capped at half the batch); the longest-waiting
///   owner is served first and peers cannot consume its protected rows.
pub struct DrrPlanner {
    order: VecDeque<u32>,
    /// Cumulative DRR credit carried across calls (positive = owed service).
    credit: HashMap<u32, i64>,
    /// Cumulative committed decode tokens per owner (lead-cap floor).
    committed_total: HashMap<u32, u64>,
    /// Trailing committed-token window `(at_ns, tokens)` per owner.
    commits: HashMap<u32, VecDeque<(u64, u32)>>,
    /// Most recent committed-token timestamp per owner.
    last_commit_ns: HashMap<u32, u64>,
    /// Time each owner most recently became decode-active.
    decode_since: HashMap<u32, u64>,
    /// Time each owner most recently started waiting for prefill.
    prefill_since: HashMap<u32, u64>,
    quantum: u32,
    lead_cap: u32,
    floor_tokens: u64,
    max_gap_ns: u64,
    window_ns: u64,
    step_budget_ns: u64,
    virtual_now_ns: u64,
    cursor: usize,
}

impl DrrPlanner {
    pub fn new(quantum: u32) -> Self {
        Self::with_lead_cap(quantum, DEFAULT_FAIRNESS_LEAD_CAP)
    }

    pub fn with_lead_cap(quantum: u32, lead_cap: u32) -> Self {
        Self::with_policy(
            quantum,
            lead_cap,
            DEFAULT_COMMITTED_FLOOR_TOKENS,
            DEFAULT_MAX_COMMIT_GAP_NS,
        )
    }

    pub fn with_policy(quantum: u32, lead_cap: u32, floor_tokens: u64, max_gap_ns: u64) -> Self {
        Self {
            order: VecDeque::new(),
            credit: HashMap::new(),
            committed_total: HashMap::new(),
            commits: HashMap::new(),
            last_commit_ns: HashMap::new(),
            decode_since: HashMap::new(),
            prefill_since: HashMap::new(),
            quantum: quantum.max(1),
            lead_cap,
            floor_tokens,
            max_gap_ns,
            window_ns: DRR_COMMITTED_WINDOW_NS,
            step_budget_ns: DRR_STEP_BUDGET_NS,
            virtual_now_ns: 0,
            cursor: 0,
        }
    }

    pub fn quantum(&self) -> u32 {
        self.quantum
    }

    pub fn lead_cap(&self) -> u32 {
        self.lead_cap
    }

    pub fn committed_floor_tokens(&self) -> u64 {
        self.floor_tokens
    }

    pub fn max_gap_ns(&self) -> u64 {
        self.max_gap_ns
    }

    pub fn committed_total(&self, user_id: u32) -> u64 {
        self.committed_total.get(&user_id).copied().unwrap_or(0)
    }

    /// Record `tokens` committed for `user_id` at monotonic timestamp `at_ns`.
    pub fn record_committed(&mut self, user_id: u32, tokens: u32, at_ns: u64) {
        if tokens == 0 {
            return;
        }
        let window = self.commits.entry(user_id).or_default();
        window.push_back((at_ns, tokens));
        let horizon = at_ns.saturating_sub(self.window_ns);
        while let Some(&(at, _)) = window.front() {
            if at <= horizon {
                window.pop_front();
            } else {
                break;
            }
        }
        let total = self.committed_total.entry(user_id).or_insert(0);
        *total = total.saturating_add(u64::from(tokens));
        let last = self.last_commit_ns.entry(user_id).or_insert(0);
        *last = (*last).max(at_ns);
    }

    /// Committed tokens for `user_id` inside the trailing window ending at
    /// `now_ns` (half-open: `(now_ns - window_ns, now_ns]`).
    pub fn committed_window_tokens(&mut self, user_id: u32, now_ns: u64) -> u64 {
        self.prune_window(user_id, now_ns)
    }

    fn prune_window(&mut self, user_id: u32, now_ns: u64) -> u64 {
        let horizon = now_ns.saturating_sub(self.window_ns);
        let Some(window) = self.commits.get_mut(&user_id) else {
            return 0;
        };
        while let Some(&(at_ns, _)) = window.front() {
            if at_ns <= horizon {
                window.pop_front();
            } else {
                break;
            }
        }
        window
            .iter()
            .filter(|(at_ns, _)| *at_ns <= now_ns)
            .map(|(_, tokens)| u64::from(*tokens))
            .sum()
    }

    fn urgent_for(&mut self, user_id: u32, now_ns: u64) -> bool {
        let window = self.prune_window(user_id, now_ns);
        if window < self.floor_tokens {
            return true;
        }
        let decode_since = self.decode_since.get(&user_id).copied().unwrap_or(now_ns);
        let last_commit = self.last_commit_ns.get(&user_id).copied().unwrap_or(0);
        let since = decode_since.max(last_commit);
        now_ns.saturating_sub(since) > self.max_gap_ns
    }

    /// True while `user_id` is decode-active and urgent under the committed
    /// floor or max-gap policy.
    pub fn is_urgent(&mut self, user_id: u32, now_ns: u64) -> bool {
        if !self.decode_since.contains_key(&user_id) {
            return false;
        }
        self.urgent_for(user_id, now_ns)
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

    /// Per-owner protected prefill rows. Each pending prefill keeps a base
    /// floor of one row and earns `chunk_cap / 8` extra rows per step budget
    /// waited, capped at half the batch. The aggregate floor is capped at
    /// half the batch and normalized so the base floors survive first.
    fn aging_reserves(
        &self,
        order: &[u32],
        pending: &HashMap<u32, u32>,
        chunk_cap: u32,
        max_batch_tokens: u32,
        now_ns: u64,
    ) -> (HashMap<u32, u32>, u32) {
        let mut base: HashMap<u32, u32> = HashMap::new();
        let mut aged: HashMap<u32, u32> = HashMap::new();
        let mut total_raw: u64 = 0;
        let mut total_aged: u64 = 0;
        let mut base_total: u32 = 0;
        for &user in order {
            let pending_tokens = pending.get(&user).copied().unwrap_or(0);
            let base_rows = if pending_tokens > 0 && chunk_cap > 0 {
                1u32.min(chunk_cap).min(pending_tokens)
            } else {
                0
            };
            base.insert(user, base_rows);
            base_total = base_total.saturating_add(base_rows);
            let mut aged_rows = 0u32;
            if base_rows > 0 {
                let since = self.prefill_since.get(&user).copied().unwrap_or(now_ns);
                let waited_ns = now_ns.saturating_sub(since);
                let steps = waited_ns.checked_div(self.step_budget_ns).unwrap_or(0);
                let growth = u64::from(chunk_cap / PREFILL_AGING_GROWTH_DIVISOR);
                let owner_cap = u64::from(chunk_cap.min(pending_tokens).min(max_batch_tokens / 2));
                let raw = 1u64.saturating_add(steps.saturating_mul(growth));
                aged_rows = raw.min(owner_cap).saturating_sub(u64::from(base_rows)) as u32;
            }
            aged.insert(user, aged_rows);
            total_raw = total_raw.saturating_add(u64::from(base_rows) + u64::from(aged_rows));
            total_aged = total_aged.saturating_add(u64::from(aged_rows));
        }
        let total_raw_u32 = total_raw.min(u64::from(u32::MAX)) as u32;
        let reserve_floor = halomesh_core::prefill_reserve_floor(
            max_batch_tokens,
            total_raw_u32,
            max_batch_tokens / 2,
        );
        let mut reserve: HashMap<u32, u32> = HashMap::new();
        if reserve_floor <= base_total {
            let divisor = u64::from(base_total.max(1));
            for &user in order {
                let base_rows = base[&user];
                let scaled = (u64::from(base_rows) * u64::from(reserve_floor) / divisor) as u32;
                reserve.insert(user, scaled.min(base_rows));
            }
        } else {
            let extra_budget = u64::from(reserve_floor - base_total);
            for &user in order {
                let extra = (u64::from(aged[&user]) * extra_budget)
                    .checked_div(total_aged)
                    .unwrap_or(0) as u32;
                reserve.insert(user, base[&user].saturating_add(extra.min(aged[&user])));
            }
        }
        (reserve, reserve_floor)
    }

    pub fn plan(
        &mut self,
        work: &[PendingUserWork],
        max_batch_tokens: u32,
        chunk_cap: u32,
        spec_max_k: u32,
    ) -> Vec<PlanEntry> {
        self.virtual_now_ns = self.virtual_now_ns.saturating_add(self.step_budget_ns);
        let now_ns = self.virtual_now_ns;
        self.plan_at(work, max_batch_tokens, chunk_cap, spec_max_k, now_ns)
    }

    pub fn plan_at(
        &mut self,
        work: &[PendingUserWork],
        max_batch_tokens: u32,
        chunk_cap: u32,
        spec_max_k: u32,
        now_ns: u64,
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
        self.committed_total.retain(|user, _| active.contains(user));
        self.commits.retain(|user, _| active.contains(user));
        self.last_commit_ns.retain(|user, _| active.contains(user));
        self.decode_since.retain(|user, _| active.contains(user));
        self.prefill_since.retain(|user, _| active.contains(user));
        let decode_active: HashSet<u32> = aggregated
            .iter()
            .filter(|(_, agg)| agg.decodes > 0)
            .map(|(&user, _)| user)
            .collect();
        let order: Vec<u32> = self.order.iter().copied().collect();
        for &user in &order {
            if decode_active.contains(&user) {
                self.decode_since.entry(user).or_insert(now_ns);
            } else {
                self.decode_since.remove(&user);
            }
            if aggregated[&user].pending > 0 {
                self.prefill_since.entry(user).or_insert(now_ns);
            } else {
                self.prefill_since.remove(&user);
            }
        }
        let rotating = self.rotated_order(&order);
        let mut urgent: HashSet<u32> = HashSet::new();
        for &user in &decode_active {
            if self.urgent_for(user, now_ns) {
                urgent.insert(user);
            }
        }
        let any_urgent = !urgent.is_empty();
        let mut priority: Vec<u32> = Vec::with_capacity(rotating.len());
        priority.extend(
            rotating
                .iter()
                .copied()
                .filter(|user| urgent.contains(user)),
        );
        priority.extend(
            rotating
                .iter()
                .copied()
                .filter(|user| !urgent.contains(user)),
        );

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
        let mut pending: HashMap<u32, u32> = aggregated
            .iter()
            .map(|(&user, agg)| (user, agg.pending))
            .collect();
        let (reserve, reserve_floor) =
            self.aging_reserves(&order, &pending, chunk_cap, max_batch_tokens, now_ns);

        // 1. Reserve mandatory decode rows globally first, fairly if over cap
        //    and urgent-first.
        let mut decode_left: HashMap<u32, u32> = aggregated
            .iter()
            .map(|(&user, agg)| (user, agg.decodes))
            .collect();
        let mut rows_left = max_batch_tokens.saturating_sub(reserve_floor);
        let mut mandatory_rounds = 0u32;
        while rows_left > 0 && mandatory_rounds <= max_batch_tokens {
            let mut progressed = false;
            for &user in &priority {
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
        //    capped by ABI width (`<= 8` verify tokens per slot), budget, the
        //    committed-token lead cap, and urgent-first ordering. While any
        //    decoder is urgent, non-urgent owners get mandatory rows only.
        let verify_cap = spec_max_k.min(MAX_VERIFY_TOKENS_PER_SLOT);
        let projected_after_mandatory: HashMap<u32, u64> = decode_active
            .iter()
            .map(|user| {
                let base = self.committed_total.get(user).copied().unwrap_or(0);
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
            let capped = if decode_active.contains(&user) {
                if any_urgent && !urgent.contains(&user) {
                    0
                } else if self.lead_cap > 0 {
                    let projected = projected_after_mandatory.get(&user).copied().unwrap_or(0);
                    halomesh_core::fairness_lead_allow(
                        projected,
                        floor_projected,
                        u64::from(self.lead_cap),
                        desired,
                    )
                } else {
                    desired
                }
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
            for &user in &priority {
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

        // 3. DRR prefill distribution with true deficit carry, a rotating
        //    cursor, and aged-first service. Each user gets at most
        //    `chunk_cap` tokens in one call. Grants are limited so they never
        //    consume rows protected for other pending prefills' reserve.
        let decode_rows_total: u32 = entries.values().map(|entry| entry.decode_rows).sum();
        let mut rows_left = max_batch_tokens.saturating_sub(decode_rows_total);
        let mut cap_left: HashMap<u32, u32> =
            pending.keys().map(|&user| (user, chunk_cap)).collect();
        let mut granted_prefill: HashMap<u32, u32> =
            pending.keys().map(|&user| (user, 0)).collect();
        let mut unmet_total: u64 = reserve.values().map(|&rows| u64::from(rows)).sum();
        let rotating_pos: HashMap<u32, usize> = rotating
            .iter()
            .enumerate()
            .map(|(index, &user)| (user, index))
            .collect();
        let mut prefill_order: Vec<u32> = order
            .iter()
            .copied()
            .filter(|user| pending.get(user).copied().unwrap_or(0) > 0)
            .collect();
        prefill_order.sort_by_key(|user| {
            let since = self.prefill_since.get(user).copied().unwrap_or(now_ns);
            let waited = now_ns.saturating_sub(since);
            (
                std::cmp::Reverse(waited),
                rotating_pos.get(user).copied().unwrap_or(usize::MAX),
            )
        });
        let quantum = i64::from(self.quantum);
        let mut guard = 0usize;
        while rows_left > 0 && guard < 1_000_000 {
            guard += 1;
            let mut progressed = false;
            for &user in &prefill_order {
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
                let reserved = reserve.get(&user).copied().unwrap_or(0);
                let granted_here = granted_prefill.get(&user).copied().unwrap_or(0);
                let unmet_here = reserved.saturating_sub(granted_here);
                let others_unmet = unmet_total
                    .saturating_sub(u64::from(unmet_here))
                    .min(u64::from(rows_left)) as u32;
                let limit = rows_left.saturating_sub(others_unmet);
                let grant = (*credit)
                    .min(quantum)
                    .min(i64::from(cap))
                    .min(i64::from(limit));
                let grant = grant.max(0) as u32;
                let grant = grant.min(rows_left);
                if grant == 0 {
                    continue;
                }
                *credit -= i64::from(grant);
                *pending.get_mut(&user).expect("pending") -= grant;
                *cap_left.get_mut(&user).expect("cap") -= grant;
                let granted_after = granted_here + grant;
                *granted_prefill.get_mut(&user).expect("granted") = granted_after;
                let met_before = granted_here.min(reserved);
                let met_after = granted_after.min(reserved);
                unmet_total = unmet_total.saturating_sub(u64::from(met_after - met_before));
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

/// Trailing-window committed-token fairness state shared by the admission
/// planner and the live engine worker. Policy defaults are configurable, never
/// admission rules: an active decoder is urgent while its trailing-10s
/// committed window is below `floor_tokens` or its gap since the last commit
/// exceeds `max_gap_ns`.
pub struct CommittedFairness {
    committed_total: HashMap<u32, u64>,
    commits: HashMap<u32, VecDeque<(u64, u32)>>,
    last_commit_ns: HashMap<u32, u64>,
    decode_since: HashMap<u32, u64>,
    floor_tokens: u64,
    max_gap_ns: u64,
    window_ns: u64,
}

impl CommittedFairness {
    pub fn new(floor_tokens: u64, max_gap_ns: u64) -> Self {
        Self {
            committed_total: HashMap::new(),
            commits: HashMap::new(),
            last_commit_ns: HashMap::new(),
            decode_since: HashMap::new(),
            floor_tokens,
            max_gap_ns,
            window_ns: DRR_COMMITTED_WINDOW_NS,
        }
    }

    /// Register the current active owners and which of them are decode-active.
    pub fn observe(&mut self, active_users: &[u32], decode_active_users: &[u32], now_ns: u64) {
        let active: HashSet<u32> = active_users.iter().copied().collect();
        self.committed_total.retain(|user, _| active.contains(user));
        self.commits.retain(|user, _| active.contains(user));
        self.last_commit_ns.retain(|user, _| active.contains(user));
        self.decode_since.retain(|user, _| active.contains(user));
        let decode: HashSet<u32> = decode_active_users.iter().copied().collect();
        for &user in &active {
            if decode.contains(&user) {
                self.decode_since.entry(user).or_insert(now_ns);
            } else {
                self.decode_since.remove(&user);
            }
        }
    }

    pub fn record_committed(&mut self, user_id: u32, tokens: u32, at_ns: u64) {
        if tokens == 0 {
            return;
        }
        let window = self.commits.entry(user_id).or_default();
        window.push_back((at_ns, tokens));
        let horizon = at_ns.saturating_sub(self.window_ns);
        while let Some(&(at, _)) = window.front() {
            if at <= horizon {
                window.pop_front();
            } else {
                break;
            }
        }
        let total = self.committed_total.entry(user_id).or_insert(0);
        *total = total.saturating_add(u64::from(tokens));
        let last = self.last_commit_ns.entry(user_id).or_insert(0);
        *last = (*last).max(at_ns);
    }

    fn prune_window(&mut self, user_id: u32, now_ns: u64) -> u64 {
        let horizon = now_ns.saturating_sub(self.window_ns);
        let Some(window) = self.commits.get_mut(&user_id) else {
            return 0;
        };
        while let Some(&(at_ns, _)) = window.front() {
            if at_ns <= horizon {
                window.pop_front();
            } else {
                break;
            }
        }
        window
            .iter()
            .filter(|(at_ns, _)| *at_ns <= now_ns)
            .map(|(_, tokens)| u64::from(*tokens))
            .sum()
    }

    pub fn window_tokens(&mut self, user_id: u32, now_ns: u64) -> u64 {
        self.prune_window(user_id, now_ns)
    }

    pub fn committed_total(&self, user_id: u32) -> u64 {
        self.committed_total.get(&user_id).copied().unwrap_or(0)
    }

    fn urgent_for(&mut self, user_id: u32, now_ns: u64) -> bool {
        let window = self.prune_window(user_id, now_ns);
        if window < self.floor_tokens {
            return true;
        }
        let decode_since = self.decode_since.get(&user_id).copied().unwrap_or(now_ns);
        let last_commit = self.last_commit_ns.get(&user_id).copied().unwrap_or(0);
        now_ns.saturating_sub(decode_since.max(last_commit)) > self.max_gap_ns
    }

    pub fn is_urgent(&mut self, user_id: u32, now_ns: u64) -> bool {
        if !self.decode_since.contains_key(&user_id) {
            return false;
        }
        self.urgent_for(user_id, now_ns)
    }

    pub fn urgent_owners(&mut self, decode_active_users: &[u32], now_ns: u64) -> HashSet<u32> {
        let mut urgent = HashSet::new();
        for &user in decode_active_users {
            if self.is_urgent(user, now_ns) {
                urgent.insert(user);
            }
        }
        urgent
    }

    /// Verify/draft allowance for one owner. While any decoder is urgent,
    /// non-urgent owners get mandatory-only (zero) extra rows; otherwise the
    /// lead cap bounds the offer against the least-served committed floor.
    /// `mandatory_slots` carries every owner's decode slot count so the
    /// projection accounts for all mandatory rows each owner is about to
    /// commit, not a single row.
    pub fn verify_allowance(
        &mut self,
        decode_active_users: &[u32],
        user_id: u32,
        offer: u32,
        lead_cap: u32,
        now_ns: u64,
        mandatory_slots: &HashMap<u32, u32>,
    ) -> u32 {
        if !self.decode_since.contains_key(&user_id) {
            return offer;
        }
        let urgent = self.urgent_owners(decode_active_users, now_ns);
        if !urgent.is_empty() && !urgent.contains(&user_id) {
            return 0;
        }
        if lead_cap == 0 || decode_active_users.iter().all(|&user| user == user_id) {
            return offer;
        }
        let projected = |fairness: &Self, user: u32| {
            let slots = mandatory_slots.get(&user).copied().unwrap_or(1).max(1);
            fairness
                .committed_total
                .get(&user)
                .copied()
                .unwrap_or(0)
                .saturating_add(u64::from(slots))
        };
        let floor = decode_active_users
            .iter()
            .map(|&user| projected(self, user))
            .min()
            .unwrap_or(0);
        let mine = projected(self, user_id);
        halomesh_core::fairness_lead_allow(mine, floor, u64::from(lead_cap), offer)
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
        backend.attach_fairness_lead_cap(fairness_lead_cap);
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
        timeline: Option<Arc<crate::trace_sink::RequestTimeline>>,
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
            timeline,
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
