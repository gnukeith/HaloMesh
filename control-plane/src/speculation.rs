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
const _: () = assert!(ANCHOR_LENS[0] > ANCHOR_LENS[1]);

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
    // Posting IDs omit repeated windows. Eviction still counts every token.
    skipped: u64,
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
        (self.next_seq - self.skipped).saturating_sub(self.ring.len() as u64)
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
        if let std::collections::hash_map::Entry::Occupied(mut slot) = self.postings.entry(key) {
            // The oldest live start is either first or already trimmed.
            let entry = slot.get_mut();
            if entry.front() == Some(&start_seq) {
                entry.pop_front();
            }
            if entry.is_empty() {
                slot.remove();
            }
        }
    }

    fn record(&mut self, len: usize, hash: u64, start: u64, scan_cap: usize) {
        let entry = self.postings.entry((len, hash)).or_default();
        if entry.len() >= scan_cap {
            entry.pop_front();
        }
        entry.push_back(start);
    }

    // A full reindex computes 8 hash steps per window position. Evicting
    // and inserting costs at least twice as many. Skip incremental work when
    // less than two thirds of the new window can be preserved.
    fn overlap(&self, window: &[u32]) -> usize {
        let n = self.ring.len();
        let minimum = window.len() - window.len() / 3;
        if n < minimum || minimum == 0 || n > window.len() {
            return 0;
        }
        let (left, right) = self.ring.as_slices();
        let mut comparisons = 0;
        for start in 0..=n - minimum {
            let len = n - start;
            if self.ring[start] != window[0]
                || self.ring[n - 1] != window[len - 1]
                || (len >= 8 && (1..8).any(|j| self.ring[n - 1 - j] != window[len - 1 - j]))
            {
                continue;
            }
            let b = len.min(right.len());
            let a = len - b;
            if left[left.len() - a..] == window[..a] && right[right.len() - b..] == window[a..len] {
                return len;
            }
            comparisons += 1;
            if comparisons < 3 || start == n - minimum {
                continue;
            }
            // Ambiguous delimiters. Use KMP once instead of comparing a long
            // slice at every candidate or dropping a match after a retry cap.
            let mut borders = vec![0; n];
            let extend = |borders: &[usize], mut m: usize, x: u32| {
                while m != 0 && window[m] != x {
                    m = borders[m - 1];
                }
                m + usize::from(window[m] == x)
            };
            for i in 1..n {
                borders[i] = extend(&borders, borders[i - 1], window[i]);
            }
            let m = self.ring.iter().fold(0, |m, &x| extend(&borders, m, x));
            return if m >= minimum { m } else { 0 };
        }
        0
    }

    fn append(&mut self, mut tokens: &[u32], capacity: usize, scan_cap: usize) {
        debug_assert!(capacity > 0 && scan_cap > 0);
        if self.next_seq.checked_add(tokens.len() as u64).is_none() {
            // Once the ordinal saturates, distinct tokens can get identical IDs.
            // Restore absolute positions before following the incremental path.
            if self.skipped != 0 {
                for start in self.postings.values_mut().flatten() {
                    *start += self.skipped;
                }
                self.skipped = 0;
            }
        } else if tokens.len() >= capacity || (self.ring.is_empty() && !tokens.is_empty()) {
            // After replacement a shared offset preserves all distances
            // without visiting the postings of a matching suffix.
            let start = tokens.len().saturating_sub(capacity);
            let window = &tokens[start..];
            let overlap = self.overlap(window);
            let advance = (start + overlap) as u64;
            if overlap == 0 {
                self.next_seq += tokens.len() as u64;
                self.skipped = 0;
                self.ring.clear();
                self.ring.extend(window);
                self.postings.clear();
                let head = self.head_seq();
                let [long, short] = ANCHOR_LENS;
                for (i, prefix) in window.windows(short).enumerate() {
                    let start = head + i as u64;
                    let hash = hash_window(prefix);
                    self.record(short, hash, start, scan_cap);
                    if let Some(rest) = window.get(i + short..i + long) {
                        self.record(
                            long,
                            rest.iter().copied().fold(hash, hash_step),
                            start,
                            scan_cap,
                        );
                    }
                }
                return;
            }
            self.next_seq += advance;
            self.skipped += advance;
            tokens = &window[overlap..];
        }
        for &token in tokens {
            self.insert(token, capacity, scan_cap);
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
            let start_seq = self.next_seq - self.skipped - len as u64;
            self.record(len, hash, start_seq, scan_cap);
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
}

impl SuffixSpeculator {
    pub fn new(config: SpecConfig) -> Self {
        Self {
            config,
            stores: HashMap::new(),
            warm_experts: HashMap::new(),
        }
    }

    pub fn config(&self) -> SpecConfig {
        self.config
    }

    pub fn commit_tokens(&mut self, scope: SpecScope, tokens: &[u32]) {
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
        self.stores.entry(scope).or_default().append(
            tokens,
            config.capacity_tokens.max(1),
            config.scan_cap.max(1),
        );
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

#[cfg(test)]
mod tests {
    use super::*;

    fn compare(cap: usize, scan: usize, start: u64, inputs: &[&[u32]]) {
        let fresh = || ScopeStore {
            next_seq: start,
            ..Default::default()
        };
        let (mut batch, mut serial) = (fresh(), fresh());
        for &tokens in inputs {
            batch.append(tokens, cap, scan);
            for &token in tokens {
                // Independent scalar oracle with absolute IDs and linear expiry.
                if serial.ring.len() == cap {
                    let head = serial.next_seq - cap as u64;
                    for len in [4, 8].into_iter().filter(|n| *n <= cap) {
                        let key = (len, hash_window(&serial.ring.make_contiguous()[..len]));
                        if let Some(q) = serial.postings.get_mut(&key) {
                            if let Some(i) = q.iter().position(|p| *p == head) {
                                q.remove(i);
                            }
                            if q.is_empty() {
                                serial.postings.remove(&key);
                            }
                        }
                    }
                    serial.ring.pop_front();
                }
                serial.next_seq = serial.next_seq.saturating_add(1);
                serial.ring.push_back(token);
                for len in [4, 8] {
                    if len > serial.ring.len() {
                        continue;
                    }
                    let start = serial.ring.len() - len;
                    let key = (len, hash_window(&serial.ring.make_contiguous()[start..]));
                    let q = serial.postings.entry(key).or_default();
                    q.push_back(serial.next_seq - len as u64);
                    while q.len() > scan {
                        q.pop_front();
                    }
                }
            }
            assert!(
                batch
                    .postings
                    .values()
                    .all(|q| !q.is_empty() && q.len() <= scan)
            );
            assert_eq!(batch.next_seq, serial.next_seq);
            assert_eq!(batch.ring, serial.ring);
            assert_eq!(batch.postings.len(), serial.postings.len());
            for (key, expected) in &serial.postings {
                assert!(
                    batch.postings.contains_key(key),
                    "missing expected posting list"
                );
                assert!(
                    batch.postings[key]
                        .iter()
                        .map(|p| p + batch.skipped)
                        .eq(expected.iter().copied())
                );
            }
            for end in 0..=tokens.len() {
                for max in [1, 32, 64, 257] {
                    assert_eq!(
                        batch.find_continuation(&tokens[..end], max, scan),
                        serial.find_continuation(&tokens[..end], max, scan)
                    );
                }
            }
        }
    }

    #[test]
    fn wrapped_overlap_verifies_the_whole_window() {
        let mut store = ScopeStore::default();
        let base: Vec<_> = (0..48).collect();
        store.append(&base[..32], 32, 2);
        store.append(&base[32..], 32, 2);
        assert!(!store.ring.as_slices().1.is_empty());
        let mut next = base[24..].to_vec();
        next.extend_from_slice(&base[40..]); // misleading repeated anchor
        assert_eq!(store.overlap(&next), 24);
        for i in [3, 10] {
            next[i] += 1;
            assert_eq!(store.overlap(&next), 0);
            compare(32, 2, 0, &[&base[..32], &base[32..], &next]);
            next[i] -= 1;
        }
    }

    #[test]
    fn find_large_overlap_beyond_decoys_and_on_first_fill() {
        let mut s = ScopeStore::default();
        let mut a: Vec<_> = (100..188).collect();
        a.extend([9; 8]);
        s.append(&a[..95], 96, 4);
        assert_eq!(s.overlap(&a), 95);
        s.append(&a, 96, 4);
        let mut b = a[15..].to_vec();
        b.extend([9; 15]);
        assert_eq!(s.overlap(&b), 81);
        b[..8].copy_from_slice(&a[88..]);
        b[8] = 42;
        assert_eq!(s.overlap(&b), 0);
        compare(96, 4, 0, &[&a[..95], &a, &b]);
        // Thousands of identical tail anchors would make naive rescans quadratic.
        let mut a = vec![5; 4096];
        a[4096 - 9] = 42;
        let mut s = ScopeStore::default();
        s.append(&a, 4096, 2);
        let mut b = a[700..].to_vec();
        b.extend([5; 700]);
        assert_eq!(s.overlap(&b), 3396);
        b.fill(5);
        assert_eq!(s.overlap(&b), 0);
    }

    #[test]
    fn every_rotation_matches_the_longest_exact_suffix() {
        // Check both slices, including a match wholly inside the second slice.
        for cap in 1..=32 {
            let mut s = ScopeStore {
                ring: VecDeque::with_capacity(cap),
                ..Default::default()
            };
            let mut tokens: Vec<_> = (0..cap as u32).collect();
            s.ring.extend(&tokens);
            for _ in 0..cap {
                for start in 0..=cap {
                    let mut window = tokens[start..].to_vec();
                    window.resize(cap, u32::MAX);
                    let len = cap - start;
                    let expected = if len * 3 >= cap * 2 { len } else { 0 };
                    assert_eq!(s.overlap(&window), expected);
                    if len > 2 {
                        window[1] = u32::MAX;
                        assert_eq!(s.overlap(&window), 0);
                    }
                }
                s.ring.pop_front();
                s.ring.push_back(tokens[0]);
                tokens.rotate_left(1);
            }
        }
    }

    #[test]
    fn third_decoy_is_the_last_possible_start() {
        let mut s = ScopeStore::default();
        let mut a = [7; 15];
        a[..7].copy_from_slice(&[9, 9, 9, 1, 1, 1, 88]);
        let mut b = [7; 15];
        b[..2].copy_from_slice(&[1, 77]);
        s.append(&a, 15, 2);
        assert_eq!(s.overlap(&b), 0);
    }

    #[test]
    fn minimum_overlap_for_partial_and_wrapped_rings() {
        for cap in 96_usize..=98 {
            let minimum = (2 * cap).div_ceil(3);
            for n in [90, cap] {
                for decoys in [false, true] {
                    let mut a: Vec<_> = (0..n as u32).collect();
                    if decoys {
                        // Long nested borders and identical tails force KMP.
                        a.fill(5);
                        a[n - 9] = 42;
                    }
                    let mut s = ScopeStore::default();
                    let mut first = vec![17; 32];
                    first.extend_from_slice(&a[..n - 32]);
                    if n == cap {
                        s.append(&first, cap, 2);
                        s.append(&a[n - 32..], cap, 2);
                        assert!(!s.ring.as_slices().1.is_empty());
                    } else {
                        s.append(&a, cap, 2);
                    }
                    for len in [minimum - 1, minimum, minimum + 1] {
                        let mut window = a[n - len..].to_vec();
                        window.resize(cap, 5);
                        assert_eq!(s.overlap(&window), if len < minimum { 0 } else { len });
                        if n == cap {
                            compare(cap, 2, 0, &[&first, &a[n - 32..], &window]);
                        } else {
                            compare(cap, 2, 0, &[&a, &window]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn zero_limits_keep_one_token_and_never_propose() {
        let scope = SpecScope {
            user_id: 1,
            model_id: 1,
            tokenizer_hash: [0; 32],
        };
        let mut s = SuffixSpeculator::new(SpecConfig {
            capacity_tokens: 0,
            scan_cap: 0,
            max_spec: 8,
        });
        s.commit_tokens(scope, &[1, 1, 1, 1, 2]);
        assert_eq!(s.stores[&scope].ring, [2]);
        assert!(s.query(scope, &[1; 4]).is_none());

        let mut s = SuffixSpeculator::new(SpecConfig {
            capacity_tokens: 8,
            ..s.config()
        });
        s.commit_tokens(scope, &[1, 1, 1, 1, 2]);
        assert!(s.posting_key_count(&scope) > 0);
        assert!(s.query(scope, &[1; 4]).is_none());
        assert_eq!(
            s.stores[&scope].find_continuation(&[1; 4], 8, 1).unwrap().0,
            [2]
        );
    }

    #[test]
    fn absolute_positions_at_last_ordinal_and_after_saturation() {
        let a: Vec<_> = (0..32).collect();
        let b: Vec<_> = (2..36).collect();
        compare(32, 2, u64::MAX - 66, &[&a, &b, &[], &[36], &[37; 42]]);
        compare(8, 1, u64::MAX - 16, &[&[7; 8], &[7; 8], &[5; 8], &[6; 8]]);
    }

    #[test]
    fn equal_hash_buckets_still_compare_tokens_before_proposing() {
        let a = [33554432, 649429995, 77, 88];
        let b = [67108864, 2159379435, 77, 88];
        assert_eq!(hash_window(&a), hash_window(&b));
        let mut s = ScopeStore::default();
        let base = [a.as_slice(), &[42], &b, &[15, 16, 17]].concat();
        s.append(&base, 12, 2);
        s.append(&base, 12, 2);
        assert_eq!(s.find_continuation(&a, 1, 2).map(|p| p.0), Some(vec![42]));
        assert_eq!(s.find_continuation(&b, 1, 2).map(|p| p.0), Some(vec![15]));
        s.append(&[21], 12, 2);
        assert!(s.find_continuation(&a, 1, 2).is_none());
        compare(12, 1, 0, &[&base, &base, &[21], &base]);
    }

    #[test]
    fn full_repeat_still_advances_scope_age() {
        let mut s = SuffixSpeculator::new(SpecConfig {
            capacity_tokens: 8,
            max_spec: 32,
            scan_cap: 1,
        });
        let scope = |model_id| SpecScope {
            user_id: 1,
            model_id,
            tokenizer_hash: [0; 32],
        };
        for i in 0..MAX_SCOPES {
            s.commit_tokens(scope(i as u64), &vec![7; 8 + i]);
        }
        s.commit_tokens(scope(0), &[7; 8]);
        s.commit_tokens(scope(MAX_SCOPES as u64), &[7; 8]);
        assert_eq!(s.store_count(), MAX_SCOPES);
        assert!(s.query(scope(0), &[7; 4]).is_none()); // last posting has no continuation
        assert!(s.posting_key_count(&scope(0)) > 0);
        assert_eq!(s.posting_key_count(&scope(1)), 0);
    }

    #[test]
    fn repeated_and_replaced_windows_preserve_capped_postings_through_saturation() {
        let cycle: Vec<_> = (0..37).map(|i| i % 5).collect();
        for scan in [1, 2, 128] {
            for start in [0, u64::MAX - 77] {
                compare(
                    37,
                    scan,
                    start,
                    &[&cycle, &cycle, &[2, 3], &[4, 0, 1, 2], &cycle, &[7; 42]],
                );
            }
            for cap in 1..=9 {
                compare(cap, scan, 0, &[&cycle, &[1, 2, 3], &cycle, &cycle]);
            }
        }
    }
}
