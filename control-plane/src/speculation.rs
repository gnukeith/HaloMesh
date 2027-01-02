//! Per-user bounded L3-friendly suffix/PLD speculation and the EcoSpec-Halo
//! warm-expert tree scorer.
//!
//! Every store is strictly scoped by `(user_id, model_id, tokenizer_hash)`,
//! bounded in token and posting capacity, and only ever indexes committed
//! tokens. Anchor postings expire as the ring wraps so the map cannot grow
//! without bound; each insert touches only the fixed 8-token tail.

use std::collections::{HashMap, HashSet, VecDeque};

pub const DEFAULT_CAPACITY_TOKENS: usize = 65_536;
pub const DEFAULT_MAX_SPEC: usize = 32;
pub const DEFAULT_SCAN_CAP: usize = 128;
const MAX_SCOPES: usize = 64;
const ANCHOR_LENS: [usize; 2] = [8, 4];

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct SpecScope {
    pub user_id: u32,
    pub model_id: u64,
    pub tokenizer_hash: [u8; 32],
}

#[derive(Debug, Clone, Copy)]
pub struct SpecConfig {
    pub capacity_tokens: usize,
    pub max_spec: usize,
    pub scan_cap: usize,
}

impl Default for SpecConfig {
    fn default() -> Self {
        Self {
            capacity_tokens: DEFAULT_CAPACITY_TOKENS,
            max_spec: DEFAULT_MAX_SPEC,
            scan_cap: DEFAULT_SCAN_CAP,
        }
    }
}

#[derive(Default)]
struct ScopeStore {
    ring: VecDeque<u32>,
    next_seq: u64,
    postings: HashMap<(usize, u64), VecDeque<u64>>,
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x100_0000_01b3;

fn hash_step(mut hash: u64, token: u32) -> u64 {
    hash ^= u64::from(token).wrapping_add(0x9e37_79b9_7f4a_7c15);
    hash.wrapping_mul(FNV_PRIME)
}

fn hash_window(tokens: &[u32]) -> u64 {
    let mut hash = FNV_OFFSET;
    for token in tokens {
        hash = hash_step(hash, *token);
    }
    hash
}

impl ScopeStore {
    fn head_seq(&self) -> u64 {
        self.next_seq.saturating_sub(self.ring.len() as u64)
    }

    fn token_at(&self, seq: u64) -> Option<u32> {
        let head = self.head_seq();
        let idx = seq.checked_sub(head)? as usize;
        self.ring.get(idx).copied()
    }

    fn tail_hash(&self, len: usize) -> Option<u64> {
        if self.ring.len() < len {
            return None;
        }
        let mut hash = FNV_OFFSET;
        for token in self.ring.iter().skip(self.ring.len() - len) {
            hash = hash_step(hash, *token);
        }
        Some(hash)
    }

    fn remove_anchor(&mut self, len: usize, start_seq: u64) {
        if self.ring.len() < len {
            return;
        }
        let mut hash = FNV_OFFSET;
        for token in self.ring.iter().take(len) {
            hash = hash_step(hash, *token);
        }
        let key = (len, hash);
        let remove_key = if let Some(entry) = self.postings.get_mut(&key) {
            if let Some(pos) = entry.iter().position(|seq| *seq == start_seq) {
                entry.remove(pos);
            }
            entry.is_empty()
        } else {
            false
        };
        if remove_key {
            self.postings.remove(&key);
        }
    }

    fn insert(&mut self, token: u32, capacity: usize, scan_cap: usize) {
        if self.ring.len() >= capacity {
            let old_head = self.head_seq();
            for len in ANCHOR_LENS {
                self.remove_anchor(len, old_head);
            }
            self.ring.pop_front();
        }
        self.ring.push_back(token);
        self.next_seq = self.next_seq.saturating_add(1);
        for len in ANCHOR_LENS {
            let Some(hash) = self.tail_hash(len) else {
                continue;
            };
            let start_seq = self.next_seq - len as u64;
            let entry = self.postings.entry((len, hash)).or_default();
            if entry.len() >= scan_cap {
                entry.pop_front();
            }
            entry.push_back(start_seq);
        }
    }

    fn find_continuation(
        &self,
        context: &[u32],
        max_spec: usize,
        scan_cap: usize,
    ) -> Option<(Vec<u32>, usize, usize)> {
        let mut best: Option<(Vec<u32>, usize, usize)> = None;
        for len in ANCHOR_LENS {
            if context.len() < len {
                continue;
            }
            let suffix = &context[context.len() - len..];
            let hash = hash_window(suffix);
            let Some(postings) = self.postings.get(&(len, hash)) else {
                continue;
            };
            for &start_seq in postings.iter().rev().take(scan_cap) {
                let matches =
                    (0..len).all(|i| self.token_at(start_seq + i as u64) == Some(suffix[i]));
                if !matches {
                    continue;
                }
                let mut ext_len = len;
                let max_back = context.len().saturating_sub(len);
                for back in 1..=max_back {
                    let Some(seq) = start_seq.checked_sub(back as u64) else {
                        break;
                    };
                    if self.token_at(seq) == Some(context[context.len() - len - back]) {
                        ext_len += 1;
                    } else {
                        break;
                    }
                }
                let graded_cap = match ext_len {
                    0..=5 => max_spec.min(12),
                    6..=9 => max_spec.min(48),
                    10..=15 => max_spec.min(256),
                    _ => max_spec,
                };
                let mut continuation = Vec::new();
                for step in 0..graded_cap {
                    match self.token_at(start_seq + len as u64 + step as u64) {
                        Some(token) => continuation.push(token),
                        None => break,
                    }
                }
                if continuation.is_empty() {
                    continue;
                }
                let score = continuation.len() * ext_len;
                let better = best.as_ref().is_none_or(|(old_cont, old_len, old_score)| {
                    (ext_len, continuation.len(), score) > (*old_len, old_cont.len(), *old_score)
                });
                if better {
                    best = Some((continuation, ext_len, score));
                }
            }
        }
        best
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeculationPlan {
    pub draft_tokens: Vec<u32>,
    pub match_len: usize,
    pub score: u64,
    pub k_star: u32,
}

pub struct SuffixSpeculator {
    config: SpecConfig,
    stores: HashMap<SpecScope, ScopeStore>,
    warm_experts: HashMap<SpecScope, HashSet<u16>>,
    frozen: HashSet<SpecScope>,
}

impl SuffixSpeculator {
    pub fn new(config: SpecConfig) -> Self {
        Self {
            config,
            stores: HashMap::new(),
            warm_experts: HashMap::new(),
            frozen: HashSet::new(),
        }
    }

    pub fn config(&self) -> SpecConfig {
        self.config
    }

    /// Clear one scope's ring, sequence counter, and postings, and unfreeze it.
    pub fn reset_scope(&mut self, scope: &SpecScope) {
        self.stores.remove(scope);
        self.frozen.remove(scope);
    }

    /// Freeze one scope's committed suffix history so later commits are no-ops.
    pub fn freeze_scope(&mut self, scope: SpecScope) {
        self.frozen.insert(scope);
    }

    pub fn unfreeze_scope(&mut self, scope: &SpecScope) {
        self.frozen.remove(scope);
    }

    pub fn is_frozen(&self, scope: &SpecScope) -> bool {
        self.frozen.contains(scope)
    }

    pub fn commit_tokens(&mut self, scope: SpecScope, tokens: &[u32]) {
        if self.frozen.contains(&scope) {
            return;
        }
        let config = self.config;
        if !self.stores.contains_key(&scope)
            && self.stores.len() >= MAX_SCOPES
            && let Some(evict) = self
                .stores
                .iter()
                .min_by_key(|(_, s)| s.next_seq)
                .map(|(k, _)| *k)
        {
            self.stores.remove(&evict);
            self.warm_experts.remove(&evict);
        }
        let store = self.stores.entry(scope).or_default();
        for token in tokens {
            store.insert(
                *token,
                config.capacity_tokens.max(1),
                config.scan_cap.max(1),
            );
        }
    }

    pub fn query(&self, scope: SpecScope, context: &[u32]) -> Option<SpeculationPlan> {
        let store = self.stores.get(&scope)?;
        let (draft_tokens, match_len, score) =
            store.find_continuation(context, self.config.max_spec, self.config.scan_cap)?;
        let k_star = (draft_tokens.len().min(self.config.max_spec)) as u32;
        Some(SpeculationPlan {
            draft_tokens,
            match_len,
            score: score as u64,
            k_star,
        })
    }

    pub fn set_warm_experts(&mut self, scope: SpecScope, experts: HashSet<u16>) {
        if experts.is_empty() {
            self.warm_experts.remove(&scope);
        } else {
            self.warm_experts.insert(scope, experts);
        }
    }

    pub fn warm_experts(&self, scope: &SpecScope) -> Option<&HashSet<u16>> {
        self.warm_experts.get(scope)
    }

    /// Query a read-only speculative round. Nothing is written until `commit`.
    pub fn begin_round(
        &mut self,
        scope: SpecScope,
        context: &[u32],
        max_nodes: usize,
    ) -> SpecRound<'_> {
        let mut plan = self.query(scope, context);
        if let Some(plan) = plan.as_mut() {
            plan.k_star = plan.k_star.min(max_nodes as u32);
            plan.draft_tokens
                .truncate(max_nodes.min(plan.draft_tokens.len()));
        }
        SpecRound {
            speculator: self,
            scope,
            plan,
            finished: false,
        }
    }

    /// Drop every suffix store and warm-expert table owned by `user_id`.
    pub fn purge_user(&mut self, user_id: u32) -> usize {
        let before = self.stores.len();
        self.stores.retain(|scope, _| scope.user_id != user_id);
        self.warm_experts
            .retain(|scope, _| scope.user_id != user_id);
        self.frozen.retain(|scope| scope.user_id != user_id);
        before.saturating_sub(self.stores.len())
    }

    pub fn store_count(&self) -> usize {
        self.stores.len()
    }

    /// Total distinct `(anchor_len, hash)` posting buckets in a scope.
    pub fn posting_key_count(&self, scope: &SpecScope) -> usize {
        self.stores
            .get(scope)
            .map(|store| store.postings.len())
            .unwrap_or(0)
    }
}

/// A transactional speculation round. Rollback drops it with zero mutation;
/// commit appends only the accepted committed tokens.
pub struct SpecRound<'a> {
    speculator: &'a mut SuffixSpeculator,
    scope: SpecScope,
    plan: Option<SpeculationPlan>,
    finished: bool,
}

impl<'a> SpecRound<'a> {
    pub fn plan(&self) -> Option<&SpeculationPlan> {
        self.plan.as_ref()
    }

    pub fn draft(&self) -> &[u32] {
        self.plan
            .as_ref()
            .map(|plan| plan.draft_tokens.as_slice())
            .unwrap_or(&[])
    }

    pub fn commit(mut self, accepted_tokens: &[u32]) {
        self.speculator.commit_tokens(self.scope, accepted_tokens);
        self.finished = true;
    }

    pub fn rollback(mut self) {
        self.finished = true;
    }
}

impl Drop for SpecRound<'_> {
    fn drop(&mut self) {
        let _ = self.finished;
    }
}

/// Candidate node in a draft tree; `parent` indexes an earlier node or `None`
/// for a root child. Nodes are processed in topological order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftNode {
    pub token: u32,
    pub parent: Option<usize>,
    pub depth: u32,
    pub survival_permille: u32,
    pub experts: Vec<u16>,
}

#[derive(Debug, Clone, Copy)]
pub struct EcoSpecConfig {
    pub max_nodes: usize,
    pub max_depth: u32,
    pub min_survival_permille: u32,
    /// Throughput target lambda in milli-tokens per millisecond.
    pub lambda_milli: u64,
    /// Marginal expert cost in milli-milliseconds per distinct expert.
    pub c_expert_milli: u64,
    /// Marginal row cost in milli-milliseconds.
    pub c_row_milli: u64,
    /// Predictor accuracy percentage (0..100).
    pub predictor_acc_pct: u32,
    /// Fallback average new experts per node when predictor accuracy is low.
    pub fallback_new_experts: u64,
}

impl Default for EcoSpecConfig {
    fn default() -> Self {
        Self {
            max_nodes: 16,
            max_depth: 32,
            min_survival_permille: 250,
            lambda_milli: 20,
            c_expert_milli: 1_029,
            c_row_milli: 350,
            predictor_acc_pct: 80,
            fallback_new_experts: 3,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScoredTree {
    pub selected_indices: Vec<usize>,
    pub draft_tokens: Vec<u32>,
    pub estimated_survival: u64,
    pub warm_union: HashSet<u16>,
}

fn calibrated_new_experts(new_count: usize, total: usize, config: &EcoSpecConfig) -> u64 {
    let acc = u64::from(config.predictor_acc_pct.min(100));
    let observed = new_count as u64;
    let fallback = config.fallback_new_experts.min(total as u64);
    (observed * acc + fallback * (100 - acc)) / 100
}

/// EcoSpec-Halo greedy connected-subtree selection under a Dinkelbach
/// throughput-improvement test. Draft-time only; target verification stays
/// exact and lossless.
///
/// Invalid nodes fail closed: survival above 1000, depth outside
/// `1..=max_depth`, or a non-topological/inconsistent parent are skipped.
/// Expert lists are deduplicated before pricing.
pub fn eco_spec_select(
    nodes: &[DraftNode],
    warm_experts: &HashSet<u16>,
    config: &EcoSpecConfig,
) -> ScoredTree {
    let mut selected = vec![false; nodes.len()];
    let mut selected_indices = Vec::new();
    let mut draft_tokens = Vec::new();
    let mut estimated_survival = 0u64;
    let mut warm_union = warm_experts.clone();
    for (index, node) in nodes.iter().enumerate() {
        if selected_indices.len() >= config.max_nodes {
            break;
        }
        if node.depth == 0 || node.depth > config.max_depth {
            continue;
        }
        if node.survival_permille > 1000 || node.survival_permille < config.min_survival_permille {
            continue;
        }
        let topology_ok = match node.parent {
            Some(parent) => {
                parent < index
                    && selected.get(parent).copied().unwrap_or(false)
                    && node.depth == nodes[parent].depth.saturating_add(1)
            }
            None => node.depth == 1,
        };
        if !topology_ok {
            continue;
        }
        let distinct: HashSet<u16> = node.experts.iter().copied().collect();
        let new_count = distinct
            .iter()
            .filter(|expert| !warm_union.contains(expert))
            .count();
        let calibrated = calibrated_new_experts(new_count, distinct.len(), config);
        let cost_milli = config
            .c_expert_milli
            .saturating_mul(calibrated)
            .saturating_add(config.c_row_milli);
        let gain_scaled = u128::from(node.survival_permille) * 1000;
        let cost_scaled = u128::from(config.lambda_milli) * u128::from(cost_milli);
        if gain_scaled <= cost_scaled {
            continue;
        }
        selected[index] = true;
        selected_indices.push(index);
        draft_tokens.push(node.token);
        estimated_survival = estimated_survival.saturating_add(u64::from(node.survival_permille));
        for expert in distinct {
            warm_union.insert(expert);
        }
    }
    ScoredTree {
        selected_indices,
        draft_tokens,
        estimated_survival,
        warm_union,
    }
}
