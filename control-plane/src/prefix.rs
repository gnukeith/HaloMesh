//! Per-user Radix Prefix Tree with exact token-boundary checkpoints, per-user
//! soft KV quotas, warm tool-lease pinning, LRU eviction, and same-user
//! single-flight prefix coalescing.
//!
//! Every access and eviction decision goes through `halomesh_core` scalar
//! guards (`page_access_allowed`, `cache_entry_admit`, `kv_quota_admit`,
//! `kv_evict_allowed`, and the verified budget guards).

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use halomesh_core::{REJECT_U64, budget_release, budget_try_reserve};
use tokio::sync::Notify;

pub const PAGE_TOKENS: usize = 128;
pub const PAGE_PAYLOAD_BYTES: u64 = 113_920;
/// Sliding-window ring payload: `528 B/token/layer * 40 layers * 128 slots`.
pub const RING_STATE_BYTES: u64 = 528 * 40 * 128;
/// Explicit alignment/compressor scratch reserved alongside the ring payload.
pub const RING_ALIGNMENT_BYTES: u64 = 1_966;
/// ≈ 2.58 MiB per active request window ring (payload + explicit padding).
pub const ACTIVE_WINDOW_RING_BYTES: u64 = RING_STATE_BYTES + RING_ALIGNMENT_BYTES;
/// 24 KiB compressor state (3 pooling layers x 2 x 2 x head_dim x 4 bytes = 24,576).
pub const COMPRESSOR_STATE_BYTES: u64 = 24_576;
/// Exact recurrent-state checkpoint at any token boundary (~2.60 MiB).
pub const CHECKPOINT_BYTES: u64 = ACTIVE_WINDOW_RING_BYTES + COMPRESSOR_STATE_BYTES;
pub const WARM_TOOL_PIN_LIMIT: usize = 32;
pub const POOL_KV: u32 = 0;
pub const POOL_ENGRAM: u32 = 1;
pub const IMAGE_TOKEN_ID: u32 = 129_264;
/// Runtime vision grid, including row separators and both boundary markers.
pub(crate) const MAX_IMAGE_ROWS: usize = 1024;
/// Global cap on tracked prompt scopes and per-scope 128-token page digests.
/// Digests are in-memory only, never logged, and never persisted to disk.
pub const DIVERGENCE_SCOPE_CAP: usize = 64;
pub const DIVERGENCE_PAGE_CAP: usize = 256;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BudgetError {
    InvalidRequest,
    Exhausted,
    Underflow,
    BrokenInvariant,
}

impl std::fmt::Display for BudgetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidRequest => write!(f, "invalid budget request"),
            Self::Exhausted => write!(f, "memory budget exhausted"),
            Self::Underflow => write!(f, "memory budget underflow"),
            Self::BrokenInvariant => write!(f, "broken memory budget invariant"),
        }
    }
}

impl std::error::Error for BudgetError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryBudget {
    node_budget: u64,
    backbone: u64,
    drafter: u64,
    kv_used: u64,
    engram_used: u64,
}

impl MemoryBudget {
    pub fn new(node_budget: u64, backbone: u64, drafter: u64) -> Result<Self, BudgetError> {
        if backbone as u128 + drafter as u128 > node_budget as u128 {
            return Err(BudgetError::BrokenInvariant);
        }
        Ok(Self {
            node_budget,
            backbone,
            drafter,
            kv_used: 0,
            engram_used: 0,
        })
    }

    pub fn try_reserve(&mut self, pool: u32, delta: u64) -> Result<u64, BudgetError> {
        if delta == 0 || pool > 1 {
            return Err(BudgetError::InvalidRequest);
        }
        if self.total_used() > u128::from(self.node_budget) {
            return Err(BudgetError::BrokenInvariant);
        }
        let next = budget_try_reserve(
            self.backbone,
            self.drafter,
            self.kv_used,
            self.engram_used,
            self.node_budget,
            delta,
            pool,
        );
        if next == REJECT_U64 {
            return Err(BudgetError::Exhausted);
        }
        match pool {
            0 => self.kv_used = next,
            1 => self.engram_used = next,
            _ => return Err(BudgetError::InvalidRequest),
        }
        Ok(next)
    }

    pub fn release(&mut self, pool: u32, delta: u64) -> Result<u64, BudgetError> {
        if delta == 0 || pool > 1 {
            return Err(BudgetError::InvalidRequest);
        }
        let next = budget_release(self.kv_used, self.engram_used, delta, pool);
        if next == REJECT_U64 {
            return Err(BudgetError::Underflow);
        }
        match pool {
            0 => self.kv_used = next,
            1 => self.engram_used = next,
            _ => return Err(BudgetError::InvalidRequest),
        }
        Ok(next)
    }

    pub fn node_budget(&self) -> u64 {
        self.node_budget
    }

    pub fn backbone(&self) -> u64 {
        self.backbone
    }

    pub fn drafter(&self) -> u64 {
        self.drafter
    }

    pub fn kv_used(&self) -> u64 {
        self.kv_used
    }

    pub fn engram_used(&self) -> u64 {
        self.engram_used
    }

    pub fn total_used(&self) -> u128 {
        self.backbone as u128
            + self.drafter as u128
            + self.kv_used as u128
            + self.engram_used as u128
    }

    /// KV headroom available after resident weights and live Engram cache usage.
    pub fn kv_limit(&self) -> u64 {
        self.node_budget
            .saturating_sub(self.backbone)
            .saturating_sub(self.drafter)
            .saturating_sub(self.engram_used)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrefixError {
    Budget(BudgetError),
    QuotaExceeded,
    InvalidPage,
    IncompletePage,
    PageNotFound,
    PendingNotFound,
    AccessDenied,
    ModelMismatch,
    SlotExhausted,
}

impl From<BudgetError> for PrefixError {
    fn from(value: BudgetError) -> Self {
        Self::Budget(value)
    }
}

impl fmt::Display for PrefixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Budget(err) => write!(f, "budget error: {err:?}"),
            Self::QuotaExceeded => write!(f, "per-user KV quota exceeded"),
            Self::InvalidPage => write!(f, "invalid page"),
            Self::IncompletePage => write!(f, "page is not complete"),
            Self::PageNotFound => write!(f, "page not found"),
            Self::PendingNotFound => write!(f, "pending speculative page not found"),
            Self::AccessDenied => write!(f, "page access denied"),
            Self::ModelMismatch => write!(f, "page model mismatch"),
            Self::SlotExhausted => write!(f, "page slot space exhausted"),
        }
    }
}

impl std::error::Error for PrefixError {}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct CacheScope {
    pub owner: u32,
    pub model: u64,
    pub tokenizer: [u8; 32],
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct TreeKey {
    scope: CacheScope,
    image_fingerprint: [u8; 32],
}

fn image_fingerprint(image_digests: &[[u8; 32]]) -> [u8; 32] {
    if image_digests.is_empty() {
        return [0u8; 32];
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(&(image_digests.len() as u64).to_le_bytes());
    for digest in image_digests {
        hasher.update(digest);
    }
    *hasher.finalize().as_bytes()
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct PageKey {
    owner: u32,
    model: u64,
    tokenizer: [u8; 32],
    parent_page_id: u64,
    block_index: u32,
    tokens: Vec<u32>,
    image_digest: [u8; 32],
}

#[derive(Clone)]
struct Page {
    id: u64,
    owner: u32,
    model: u64,
    block_index: u32,
    tokens: Vec<u32>,
    key: PageKey,
    refcount: u32,
    live: bool,
}

#[derive(Clone)]
struct Checkpoint {
    id: u64,
    owner: u32,
    model: u64,
    tokenizer: [u8; 32],
    token_len: usize,
    tail_len: usize,
    tokens: Vec<u32>,
    pages: Vec<u64>,
    image_fingerprint: [u8; 32],
    refcount: u32,
    last_used: u64,
}

#[derive(Default)]
struct RadixNode {
    edge: Vec<u32>,
    children: HashMap<u32, RadixNode>,
    checkpoint: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixDivergenceStats {
    pub first_diff_page: i32,
    pub diverged_before_system_tools: bool,
    pub hit_ratio_milli: u32,
}

struct DivergenceScopeEntry {
    pages: Vec<[u8; 32]>,
    last_used: u64,
}

#[derive(Default)]
pub struct PrefixDivergenceTracker {
    scopes: HashMap<(u32, u64, [u8; 32]), DivergenceScopeEntry>,
    clock: u64,
}

fn divergence_page_digests(tokens: &[u32]) -> Vec<[u8; 32]> {
    let full_pages = (tokens.len() / PAGE_TOKENS).min(DIVERGENCE_PAGE_CAP);
    let mut out = Vec::with_capacity(full_pages);
    let mut buf = [0u8; PAGE_TOKENS * 4];
    for page_index in 0..full_pages {
        let page = &tokens[page_index * PAGE_TOKENS..(page_index + 1) * PAGE_TOKENS];
        for (token, dst) in page.iter().zip(buf.as_chunks_mut::<4>().0) {
            *dst = token.to_le_bytes();
        }
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"halomesh-prefix-page-v1");
        hasher.update(&buf);
        out.push(*hasher.finalize().as_bytes());
    }
    out
}

impl PrefixDivergenceTracker {
    pub fn purge_owner(&mut self, owner: u32) {
        self.scopes
            .retain(|(scope_owner, _, _), _| *scope_owner != owner);
    }

    pub fn scope_count(&self) -> usize {
        self.scopes.len()
    }

    pub fn observe(
        &mut self,
        owner: u32,
        model: u64,
        tokenizer: [u8; 32],
        tokens: &[u32],
        system_tools_page: Option<u32>,
    ) -> PrefixDivergenceStats {
        let key = (owner, model, tokenizer);
        let current = divergence_page_digests(tokens);
        self.clock = self.clock.saturating_add(1);
        let tick = self.clock;
        if !self.scopes.contains_key(&key)
            && self.scopes.len() >= DIVERGENCE_SCOPE_CAP
            && let Some(oldest) = self
                .scopes
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(scope, _)| *scope)
        {
            self.scopes.remove(&oldest);
        }
        let Some(entry) = self.scopes.get_mut(&key) else {
            self.scopes.insert(
                key,
                DivergenceScopeEntry {
                    pages: current,
                    last_used: tick,
                },
            );
            return PrefixDivergenceStats {
                first_diff_page: -1,
                diverged_before_system_tools: false,
                hit_ratio_milli: 0,
            };
        };
        let previous = &entry.pages;
        let common = previous.len().min(current.len());
        let mut first_diff = None;
        for index in 0..common {
            if previous[index] != current[index] {
                first_diff = Some(index);
                break;
            }
        }
        if first_diff.is_none() && previous.len() != current.len() {
            first_diff = Some(common);
        }
        let first_diff_page = first_diff.map(|index| index as i32).unwrap_or(-1);
        let matched_pages = first_diff.unwrap_or(current.len());
        let hit_ratio_milli = if current.is_empty() {
            if previous.is_empty() { 1000 } else { 0 }
        } else {
            ((matched_pages.min(current.len()) as u64 * 1000) / current.len() as u64) as u32
        };
        let diverged_before_system_tools = first_diff_page >= 0
            && system_tools_page.is_some_and(|page_tokens| {
                (first_diff_page as usize) < (page_tokens as usize) / PAGE_TOKENS
            });
        entry.pages = current;
        entry.last_used = tick;
        PrefixDivergenceStats {
            first_diff_page,
            diverged_before_system_tools,
            hit_ratio_milli,
        }
    }
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn insert_path<'a>(node: &'a mut RadixNode, tokens: &[u32]) -> &'a mut RadixNode {
    if tokens.is_empty() {
        return node;
    }
    let first = tokens[0];
    if node.children.contains_key(&first) {
        let k = {
            let child = &node.children[&first];
            common_prefix_len(&child.edge, tokens)
        };
        let edge_len = node.children[&first].edge.len();
        if k == edge_len {
            let child = node.children.get_mut(&first).expect("checked child");
            return insert_path(child, &tokens[k..]);
        }
        let old = node.children.remove(&first).expect("checked child");
        let old_prefix = old.edge[..k].to_vec();
        let old_suffix = old.edge[k..].to_vec();
        let old_first = old_suffix[0];
        let mut old_child = old;
        old_child.edge = old_suffix;
        let mut mid = RadixNode {
            edge: old_prefix,
            children: HashMap::new(),
            checkpoint: None,
        };
        mid.children.insert(old_first, old_child);
        if k == tokens.len() {
            node.children.insert(first, mid);
            return node.children.get_mut(&first).expect("inserted mid");
        }
        let new_first = tokens[k];
        mid.children.insert(
            new_first,
            RadixNode {
                edge: tokens[k..].to_vec(),
                children: HashMap::new(),
                checkpoint: None,
            },
        );
        node.children.insert(first, mid);
        return node
            .children
            .get_mut(&first)
            .expect("inserted mid")
            .children
            .get_mut(&new_first)
            .expect("inserted leaf");
    }
    node.children.insert(
        first,
        RadixNode {
            edge: tokens.to_vec(),
            children: HashMap::new(),
            checkpoint: None,
        },
    );
    node.children.get_mut(&first).expect("inserted leaf")
}

fn find_longest_checkpoint(root: &RadixNode, tokens: &[u32]) -> Option<(u64, usize)> {
    let mut node = root;
    let mut pos = 0usize;
    let mut best = node.checkpoint.map(|id| (id, 0usize));
    while pos < tokens.len() {
        let Some(child) = node.children.get(&tokens[pos]) else {
            break;
        };
        let edge = &child.edge;
        let avail = tokens.len() - pos;
        let k = common_prefix_len(edge, &tokens[pos..pos + avail.min(edge.len())]);
        if k != edge.len() {
            break;
        }
        pos += k;
        node = child;
        if let Some(id) = node.checkpoint {
            best = Some((id, pos));
        }
    }
    best
}

fn remove_checkpoint_tokens(root: &mut RadixNode, tokens: &[u32]) -> Option<u64> {
    fn go(node: &mut RadixNode, tokens: &[u32], pos: usize) -> (Option<u64>, bool) {
        if pos == tokens.len() {
            let removed = node.checkpoint.take();
            return (
                removed,
                node.checkpoint.is_none() && node.children.is_empty(),
            );
        }
        let first = tokens[pos];
        let Some(child) = node.children.get_mut(&first) else {
            return (None, false);
        };
        let edge_len = child.edge.len();
        if tokens.len() - pos < edge_len || tokens[pos..pos + edge_len] != child.edge[..] {
            return (None, false);
        }
        let (removed, prune) = go(child, tokens, pos + edge_len);
        if prune {
            node.children.remove(&first);
        }
        let parent_prune = node.checkpoint.is_none() && node.children.is_empty();
        (removed, parent_prune)
    }
    go(root, tokens, 0).0
}

fn page_image_digest(
    block: &[u32],
    image_digests: &mut std::slice::Iter<'_, [u8; 32]>,
) -> [u8; 32] {
    let occurrences = block
        .iter()
        .filter(|&&token| token == IMAGE_TOKEN_ID)
        .count();
    if occurrences == 0 {
        return [0; 32];
    }
    let mut hasher = blake3::Hasher::new();
    for _ in 0..occurrences {
        hasher.update(match image_digests.next() {
            Some(digest) => digest,
            None => b"missing-image",
        });
    }
    *hasher.finalize().as_bytes()
}

pub struct PrefixCache {
    budget: Arc<Mutex<MemoryBudget>>,
    user_quota: u64,
    pages: HashMap<u64, Page>,
    page_index: HashMap<PageKey, u64>,
    checkpoints: HashMap<u64, Checkpoint>,
    trees: HashMap<TreeKey, RadixNode>,
    user_kv_used: HashMap<u32, u64>,
    warm_pins: HashMap<u32, VecDeque<u64>>,
    pending_purge: HashSet<u32>,
    divergence: PrefixDivergenceTracker,
    next_page_slot: u32,
    next_checkpoint_id: u64,
    clock: u64,
}

impl PrefixCache {
    pub fn new(budget: Arc<Mutex<MemoryBudget>>) -> Self {
        let quota = budget
            .lock()
            .map(|guard| (guard.kv_limit() / 4).max(1))
            .unwrap_or(1);
        Self::with_user_quota(budget, quota)
    }

    pub fn with_user_quota(budget: Arc<Mutex<MemoryBudget>>, user_quota: u64) -> Self {
        Self {
            budget,
            user_quota,
            pages: HashMap::new(),
            page_index: HashMap::new(),
            checkpoints: HashMap::new(),
            trees: HashMap::new(),
            user_kv_used: HashMap::new(),
            warm_pins: HashMap::new(),
            pending_purge: HashSet::new(),
            divergence: PrefixDivergenceTracker::default(),
            next_page_slot: 1,
            next_checkpoint_id: 1,
            clock: 0,
        }
    }

    pub fn budget(&self) -> &Arc<Mutex<MemoryBudget>> {
        &self.budget
    }

    pub fn user_quota(&self) -> u64 {
        self.user_quota
    }

    pub fn set_user_quota(&mut self, quota: u64) {
        self.user_quota = quota;
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }

    fn user_used(&self, owner: u32) -> u64 {
        self.user_kv_used.get(&owner).copied().unwrap_or(0)
    }

    /// Single-transaction reservation of `delta` bytes for `owner`.
    fn reserve_bytes(&mut self, owner: u32, delta: u64) -> Result<(), PrefixError> {
        if delta == 0 {
            return Ok(());
        }
        let global_kv_used;
        let kv_limit;
        {
            let guard = self
                .budget
                .lock()
                .map_err(|_| PrefixError::Budget(BudgetError::BrokenInvariant))?;
            global_kv_used = guard.kv_used();
            kv_limit = guard.kv_limit();
        }
        let user_used = self.user_used(owner);
        if !halomesh_core::kv_quota_admit(
            user_used,
            self.user_quota,
            global_kv_used,
            kv_limit,
            delta,
        ) {
            return Err(PrefixError::QuotaExceeded);
        }
        {
            let mut guard = self
                .budget
                .lock()
                .map_err(|_| PrefixError::Budget(BudgetError::BrokenInvariant))?;
            guard.try_reserve(POOL_KV, delta)?;
        }
        *self.user_kv_used.entry(owner).or_insert(0) += delta;
        Ok(())
    }

    fn release_bytes(&mut self, owner: u32, delta: u64) -> Result<(), PrefixError> {
        if delta == 0 {
            return Ok(());
        }
        {
            let mut guard = self
                .budget
                .lock()
                .map_err(|_| PrefixError::Budget(BudgetError::BrokenInvariant))?;
            guard.release(POOL_KV, delta)?;
        }
        if let Some(used) = self.user_kv_used.get_mut(&owner) {
            *used = used.saturating_sub(delta);
            if *used == 0 {
                self.user_kv_used.remove(&owner);
            }
        }
        Ok(())
    }

    fn allocate_page_id(&mut self, owner: u32) -> Result<u64, PrefixError> {
        let slot = self.next_page_slot;
        if slot == u32::MAX {
            return Err(PrefixError::SlotExhausted);
        }
        self.next_page_slot += 1;
        Ok(halomesh_core::page_id_make(owner, slot))
    }

    fn allocate_checkpoint_id(&mut self) -> Result<u64, PrefixError> {
        let id = self.next_checkpoint_id;
        if id == u64::MAX {
            return Err(PrefixError::SlotExhausted);
        }
        self.next_checkpoint_id += 1;
        Ok(id)
    }

    /// Insert (or reuse) an exact token-boundary checkpoint for `scope`.
    pub fn insert_checkpoint(
        &mut self,
        owner: u32,
        model: u64,
        tokenizer: [u8; 32],
        tokens: Vec<u32>,
    ) -> Result<u64, PrefixError> {
        self.insert_checkpoint_from_slice(owner, model, tokenizer, &tokens, &[])
    }

    /// Insert a checkpoint whose image positions are bound to content digests.
    ///
    /// `image_digests` is ordered to match occurrences of [`IMAGE_TOKEN_ID`] in `tokens`.
    pub fn insert_checkpoint_with_images(
        &mut self,
        owner: u32,
        model: u64,
        tokenizer: [u8; 32],
        tokens: Vec<u32>,
        image_digests: &[[u8; 32]],
    ) -> Result<u64, PrefixError> {
        self.insert_checkpoint_from_slice(owner, model, tokenizer, &tokens, image_digests)
    }

    pub(crate) fn insert_checkpoint_from_slice(
        &mut self,
        owner: u32,
        model: u64,
        tokenizer: [u8; 32],
        tokens: &[u32],
        image_digests: &[[u8; 32]],
    ) -> Result<u64, PrefixError> {
        if self.is_purge_pending(owner) {
            return Err(PrefixError::AccessDenied);
        }
        if tokens.is_empty() {
            return Err(PrefixError::InvalidPage);
        }
        let scope = CacheScope {
            owner,
            model,
            tokenizer,
        };
        let tree_key = TreeKey {
            scope,
            image_fingerprint: image_fingerprint(image_digests),
        };
        if let Some((existing, matched)) = self
            .trees
            .get(&tree_key)
            .and_then(|root| find_longest_checkpoint(root, tokens))
            && matched == tokens.len()
        {
            let now = self.tick();
            if let Some(cp) = self.checkpoints.get_mut(&existing) {
                cp.last_used = now;
            }
            return Ok(existing);
        }
        let (blocks, tail) = tokens.as_chunks::<PAGE_TOKENS>();
        let mut remaining = blocks.iter().enumerate();
        let mut images = image_digests.iter();
        let mut next_key = |parent_page_id| {
            remaining.next().map(|(block_index, block)| PageKey {
                owner,
                model,
                tokenizer,
                parent_page_id,
                block_index: block_index as u32,
                tokens: block.to_vec(),
                image_digest: page_image_digest(block, &mut images),
            })
        };

        // A missing page gets a fresh ID, so none of its descendants can match.
        // Keep the first miss and resume the same image cursor only after admission.
        let mut page_ids = Vec::new();
        let mut pending = next_key(0);
        while let Some(key) = &pending {
            let Some(&page_id) = self.page_index.get(key) else {
                break;
            };
            if !self.pages.get(&page_id).is_some_and(|page| page.live) {
                break;
            }
            page_ids.push(page_id);
            pending = next_key(page_id);
        }
        let new_page_count = blocks.len() - page_ids.len();
        let delta = CHECKPOINT_BYTES
            .saturating_add((new_page_count as u64).saturating_mul(PAGE_PAYLOAD_BYTES));
        let slots_needed = u32::try_from(new_page_count).map_err(|_| PrefixError::SlotExhausted)?;
        if self.next_page_slot.checked_add(slots_needed).is_none()
            || self.next_checkpoint_id == u64::MAX
        {
            return Err(PrefixError::SlotExhausted);
        }
        self.reserve_bytes(owner, delta)?;
        let checkpoint_id = match self.allocate_checkpoint_id() {
            Ok(id) => id,
            Err(err) => {
                let _ = self.release_bytes(owner, delta);
                return Err(err);
            }
        };

        page_ids.reserve_exact(new_page_count);
        for page_id in &page_ids {
            if let Some(page) = self.pages.get_mut(page_id) {
                page.refcount = page.refcount.saturating_add(1);
            }
        }
        while let Some(key) = pending {
            let page_id = self.allocate_page_id(owner).expect("preflighted slot");
            let page = Page {
                id: page_id,
                owner,
                model,
                block_index: key.block_index,
                tokens: key.tokens.clone(),
                key: key.clone(),
                refcount: 1,
                live: true,
            };
            self.page_index.insert(key, page_id);
            self.pages.insert(page_id, page);
            page_ids.push(page_id);
            pending = next_key(page_id);
        }
        let now = self.tick();
        self.checkpoints.insert(
            checkpoint_id,
            Checkpoint {
                id: checkpoint_id,
                owner,
                model,
                tokenizer,
                token_len: blocks.len() * PAGE_TOKENS,
                tail_len: tail.len(),
                tokens: tokens.to_vec(),
                pages: page_ids,
                image_fingerprint: tree_key.image_fingerprint,
                refcount: 0,
                last_used: now,
            },
        );
        let root = self.trees.entry(tree_key).or_default();
        let node = insert_path(root, tokens);
        node.checkpoint = Some(checkpoint_id);
        Ok(checkpoint_id)
    }

    /// Look up the longest checkpoint prefix owned by `requester` and pin it.
    pub fn acquire_prefix(
        &mut self,
        requester: u32,
        model: u64,
        tokenizer: [u8; 32],
        tokens: &[u32],
    ) -> Result<Option<PrefixHit>, PrefixError> {
        self.acquire_prefix_with_images(requester, model, tokenizer, tokens, &[])
    }

    /// Look up a checkpoint bound to the same ordered image content digests.
    pub fn acquire_prefix_with_images(
        &mut self,
        requester: u32,
        model: u64,
        tokenizer: [u8; 32],
        tokens: &[u32],
        image_digests: &[[u8; 32]],
    ) -> Result<Option<PrefixHit>, PrefixError> {
        self.acquire_for_key(requester, model, tokenizer, tokens, image_digests, false)
    }

    pub(crate) fn acquire_for_key(
        &mut self,
        requester: u32,
        model: u64,
        tokenizer: [u8; 32],
        tokens: &[u32],
        image_digests: &[[u8; 32]],
        key_revoked: bool,
    ) -> Result<Option<PrefixHit>, PrefixError> {
        let pending = self.is_purge_pending(requester);
        if halomesh_core::purge_fence_blocks(pending, key_revoked) {
            return if key_revoked {
                Err(PrefixError::AccessDenied)
            } else {
                Ok(None)
            };
        }
        let scope = CacheScope {
            owner: requester,
            model,
            tokenizer,
        };
        let tree_key = TreeKey {
            scope,
            image_fingerprint: image_fingerprint(image_digests),
        };
        let Some((checkpoint_id, matched)) = self
            .trees
            .get(&tree_key)
            .and_then(|root| find_longest_checkpoint(root, tokens))
        else {
            return Ok(None);
        };
        let Some(cp) = self.checkpoints.get(&checkpoint_id) else {
            return Ok(None);
        };
        let prefix_ok = halomesh_core::cache_entry_admit(
            requester,
            cp.owner,
            cp.model,
            model,
            cp.id == checkpoint_id && cp.token_len + cp.tail_len == matched,
            tokens.get(..matched) == Some(cp.tokens.as_slice()),
            cp.tokenizer == tokenizer,
            cp.image_fingerprint == tree_key.image_fingerprint,
            pending,
            key_revoked,
        );
        if !prefix_ok {
            return Err(PrefixError::AccessDenied);
        }
        for page_id in &cp.pages {
            let Some(page) = self.pages.get(page_id) else {
                return Err(PrefixError::AccessDenied);
            };
            let start = page.block_index as usize * PAGE_TOKENS;
            let hash_match = start + PAGE_TOKENS <= matched
                && tokens[start..start + PAGE_TOKENS] == page.tokens[..]
                && page.key.owner == requester
                && page.key.model == model
                && page.key.tokenizer == tokenizer;
            if !halomesh_core::page_access_allowed(
                requester, page.id, page.owner, page.model, model, page.live, hash_match,
            ) {
                return Err(PrefixError::AccessDenied);
            }
        }
        let page_ids = cp.pages.clone();
        let token_len = cp.token_len;
        let tail_len = cp.tail_len;
        let now = self.tick();
        let cp = self
            .checkpoints
            .get_mut(&checkpoint_id)
            .expect("checked cp");
        cp.refcount = cp.refcount.saturating_add(1);
        cp.last_used = now;
        Ok(Some(PrefixHit {
            checkpoint_id,
            matched_tokens: token_len,
            cache_hit_tokens: token_len,
            tail_len,
            page_ids,
        }))
    }

    pub fn release_checkpoint(
        &mut self,
        requester: u32,
        checkpoint_id: u64,
    ) -> Result<bool, PrefixError> {
        let Some(cp) = self.checkpoints.get(&checkpoint_id) else {
            return Err(PrefixError::PageNotFound);
        };
        if cp.owner != requester {
            return Err(PrefixError::AccessDenied);
        }
        let owner = cp.owner;
        let now = self.tick();
        let cp = self
            .checkpoints
            .get_mut(&checkpoint_id)
            .expect("checked cp");
        if cp.refcount == 0 {
            return Ok(false);
        }
        cp.refcount -= 1;
        cp.last_used = now;
        if cp.refcount == 0 && self.pending_purge.contains(&owner) {
            self.reclaim_purged_owner(owner)?;
        }
        Ok(true)
    }

    /// Pin a user's hot checkpoint across short tool round-trips (max 32 per user).
    pub fn pin_warm(&mut self, requester: u32, checkpoint_id: u64) -> Result<u64, PrefixError> {
        if self.is_purge_pending(requester) {
            return Err(PrefixError::AccessDenied);
        }
        let Some(cp) = self.checkpoints.get(&checkpoint_id) else {
            return Err(PrefixError::PageNotFound);
        };
        if cp.owner != requester {
            return Err(PrefixError::AccessDenied);
        }
        let (already_pinned, popped) = {
            let pins = self.warm_pins.entry(requester).or_default();
            if let Some(pos) = pins.iter().position(|id| *id == checkpoint_id) {
                pins.remove(pos);
                (true, None)
            } else if pins.len() >= WARM_TOOL_PIN_LIMIT {
                (false, pins.pop_front())
            } else {
                (false, None)
            }
        };
        if let Some(old) = popped
            && let Some(old_cp) = self.checkpoints.get_mut(&old)
        {
            old_cp.refcount = old_cp.refcount.saturating_sub(1);
        }
        let now = self.tick();
        if let Some(cp) = self.checkpoints.get_mut(&checkpoint_id) {
            if !already_pinned {
                cp.refcount = cp.refcount.saturating_add(1);
            }
            cp.last_used = now;
        }
        self.warm_pins
            .entry(requester)
            .or_default()
            .push_back(checkpoint_id);
        Ok(checkpoint_id)
    }

    pub fn release_warm(
        &mut self,
        requester: u32,
        checkpoint_id: u64,
    ) -> Result<bool, PrefixError> {
        let Some(pins) = self.warm_pins.get_mut(&requester) else {
            return Ok(false);
        };
        let Some(pos) = pins.iter().position(|id| *id == checkpoint_id) else {
            return Ok(false);
        };
        pins.remove(pos);
        let owner = requester;
        if let Some(cp) = self.checkpoints.get_mut(&checkpoint_id) {
            cp.refcount = cp.refcount.saturating_sub(1);
            let now_zero = cp.refcount == 0;
            if now_zero && self.pending_purge.contains(&owner) {
                self.reclaim_purged_owner(owner)?;
            }
            return Ok(true);
        }
        Ok(false)
    }

    fn evict_checkpoint(&mut self, checkpoint_id: u64) -> Result<bool, PrefixError> {
        let Some(cp) = self.checkpoints.get(&checkpoint_id).cloned() else {
            return Ok(false);
        };
        if cp.refcount > 0 {
            return Ok(false);
        }
        let tree_key = TreeKey {
            scope: CacheScope {
                owner: cp.owner,
                model: cp.model,
                tokenizer: cp.tokenizer,
            },
            image_fingerprint: cp.image_fingerprint,
        };
        if let Some(root) = self.trees.get_mut(&tree_key) {
            let _ = remove_checkpoint_tokens(root, &cp.tokens);
            if root.checkpoint.is_none() && root.children.is_empty() {
                self.trees.remove(&tree_key);
            }
        }
        self.checkpoints.remove(&checkpoint_id);
        self.release_bytes(cp.owner, CHECKPOINT_BYTES)?;
        for page_id in cp.pages {
            let remove = if let Some(page) = self.pages.get_mut(&page_id) {
                page.refcount = page.refcount.saturating_sub(1);
                page.refcount == 0
            } else {
                false
            };
            if remove {
                if let Some(page) = self.pages.remove(&page_id) {
                    self.page_index.remove(&page.key);
                }
                self.release_bytes(cp.owner, PAGE_PAYLOAD_BYTES)?;
            }
        }
        Ok(true)
    }

    /// Evict the requester's own oldest unpinned checkpoint first; only evict
    /// another user's checkpoint when that user is over its soft quota.
    pub fn evict_lru_for(&mut self, requester: u32) -> Result<Option<u64>, PrefixError> {
        let own = self
            .checkpoints
            .values()
            .filter(|cp| cp.refcount == 0 && cp.owner == requester)
            .min_by_key(|cp| (cp.last_used, cp.id))
            .map(|cp| cp.id);
        let candidate = own.or_else(|| {
            self.checkpoints
                .values()
                .filter(|cp| cp.refcount == 0)
                .filter(|cp| {
                    let same_user = cp.owner == requester;
                    let victim_over_quota = self.user_used(cp.owner) > self.user_quota;
                    let victim_pinned = self
                        .warm_pins
                        .get(&cp.owner)
                        .is_some_and(|pins| pins.contains(&cp.id));
                    halomesh_core::kv_evict_allowed(same_user, victim_over_quota, victim_pinned)
                })
                .min_by_key(|cp| (cp.last_used, cp.id))
                .map(|cp| cp.id)
        });
        let Some(id) = candidate else {
            return Ok(None);
        };
        self.evict_checkpoint(id)?;
        Ok(Some(id))
    }

    /// Global LRU eviction reserved for internal maintenance only.
    #[allow(dead_code)]
    fn evict_lru(&mut self) -> Result<Option<u64>, PrefixError> {
        let candidate = self
            .checkpoints
            .values()
            .filter(|cp| cp.refcount == 0)
            .min_by_key(|cp| (cp.last_used, cp.id))
            .map(|cp| cp.id);
        let Some(id) = candidate else {
            return Ok(None);
        };
        self.evict_checkpoint(id)?;
        Ok(Some(id))
    }

    fn reclaim_purged_owner(&mut self, owner: u32) -> Result<usize, PrefixError> {
        let mut removable = Vec::new();
        let mut pinned_refs = None;
        let mut pinned_bytes = 0;
        let mut pinned_page = None;
        for cp in self.checkpoints.values().filter(|cp| cp.owner == owner) {
            if cp.refcount == 0 {
                removable.push(cp.id);
            } else {
                pinned_refs.get_or_insert(cp.refcount);
                pinned_bytes += CHECKPOINT_BYTES;
                pinned_page = pinned_page.or_else(|| cp.pages.first().copied());
            }
        }
        let mut removed = 0;
        for id in removable {
            removed += usize::from(self.evict_checkpoint(id)?);
        }
        self.trees.retain(|key, root| {
            key.scope.owner != owner || root.checkpoint.is_some() || !root.children.is_empty()
        });
        // A tail-only checkpoint has a charge but no pages. A failed release can
        // leave extra charges or orphaned pages, so check the map when in doubt.
        let pages = pinned_page
            .and_then(|id| self.pages.get(&id))
            .is_some_and(|page| page.owner == owner)
            || (self.user_used(owner) != pinned_bytes
                && self.pages.values().any(|page| page.owner == owner));
        if halomesh_core::purge_reclaim_complete(
            u64::from(pinned_refs.is_some()),
            u64::from(pages),
            u64::from(pinned_refs.unwrap_or(0)),
        ) {
            self.pending_purge.remove(&owner);
        }
        Ok(removed)
    }

    /// Remove all unreferenced checkpoints, pages, and warm pins for `owner`.
    /// Checkpoints with live readers are reclaimed when their last lease drops.
    pub fn purge_user(&mut self, owner: u32) -> Result<usize, PrefixError> {
        self.divergence.purge_owner(owner);
        if let Some(pins) = self.warm_pins.remove(&owner) {
            for checkpoint_id in pins {
                if let Some(cp) = self.checkpoints.get_mut(&checkpoint_id) {
                    cp.refcount = cp.refcount.saturating_sub(1);
                }
            }
        }
        self.pending_purge.insert(owner);
        self.reclaim_purged_owner(owner)
    }

    pub fn contains_complete(
        &self,
        owner: u32,
        model: u64,
        tokenizer: [u8; 32],
        tokens: &[u32],
    ) -> bool {
        if self.is_purge_pending(owner) {
            return false;
        }
        let tree_key = TreeKey {
            scope: CacheScope {
                owner,
                model,
                tokenizer,
            },
            image_fingerprint: [0u8; 32],
        };
        self.trees
            .get(&tree_key)
            .and_then(|root| find_longest_checkpoint(root, tokens))
            .is_some_and(|(_, matched)| matched == tokens.len())
    }

    pub fn checkpoint_count(&self) -> usize {
        self.checkpoints.len()
    }

    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    pub fn page_owner(&self, page_id: u64) -> Option<u32> {
        self.pages.get(&page_id).map(|page| page.owner)
    }

    pub fn page_refcount(&self, page_id: u64) -> Option<u32> {
        self.pages.get(&page_id).map(|page| page.refcount)
    }

    pub fn checkpoint_refcount(&self, checkpoint_id: u64) -> Option<u32> {
        self.checkpoints.get(&checkpoint_id).map(|cp| cp.refcount)
    }

    pub fn checkpoint_len(&self, checkpoint_id: u64) -> Option<usize> {
        self.checkpoints.get(&checkpoint_id).map(|cp| cp.token_len)
    }

    pub fn all_live_page_ids(&self) -> HashSet<u64> {
        self.pages.keys().copied().collect()
    }

    pub fn user_used_bytes(&self, owner: u32) -> u64 {
        self.user_used(owner)
    }

    pub fn is_purge_pending(&self, owner: u32) -> bool {
        self.pending_purge.contains(&owner)
    }

    pub fn observe_prefix_divergence(
        &mut self,
        owner: u32,
        model: u64,
        tokenizer: [u8; 32],
        tokens: &[u32],
        system_tools_page: Option<u32>,
    ) -> PrefixDivergenceStats {
        self.divergence
            .observe(owner, model, tokenizer, tokens, system_tools_page)
    }

    pub fn divergence_scope_count(&self) -> usize {
        self.divergence.scope_count()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixHit {
    pub checkpoint_id: u64,
    pub matched_tokens: usize,
    pub cache_hit_tokens: usize,
    pub tail_len: usize,
    pub page_ids: Vec<u64>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct CoalesceKey {
    pub owner: u32,
    pub model: u64,
    pub tokenizer: [u8; 32],
    pub prefix_hash: [u8; 32],
}

struct InflightState {
    ready: bool,
    failed: bool,
    cancelled: bool,
}

struct Inflight {
    state: Mutex<InflightState>,
    notify: Notify,
}

struct CoalescerState {
    map: HashMap<CoalesceKey, Arc<Inflight>>,
    pending_purge: HashSet<u32>,
}

struct CoalescerInner {
    state: Mutex<CoalescerState>,
}

pub struct PrefixCoalescer {
    inner: Arc<CoalescerInner>,
}

pub struct LeaderGuard {
    inner: Arc<CoalescerInner>,
    key: Option<CoalesceKey>,
    inflight: Arc<Inflight>,
}

impl LeaderGuard {
    pub fn finish(mut self, success: bool) {
        if let Some(key) = self.key.take() {
            if let Ok(mut state) = self.inner.state.lock() {
                let is_current = state
                    .map
                    .get(&key)
                    .is_some_and(|current| Arc::ptr_eq(current, &self.inflight));
                if is_current {
                    state.map.remove(&key);
                }
            }
            self.signal(success);
        }
    }

    fn signal(&self, success: bool) {
        if let Ok(mut state) = self.inflight.state.lock() {
            if state.cancelled {
                // Cancellation is terminal: a late leader result must never
                // resurrect or overwrite a purged generation.
                self.inflight.notify.notify_waiters();
                return;
            }
            state.ready = success;
            state.failed = !success;
        }
        self.inflight.notify.notify_waiters();
    }
}

impl Drop for LeaderGuard {
    fn drop(&mut self) {
        if let Some(key) = self.key.take() {
            if let Ok(mut state) = self.inner.state.lock() {
                let is_current = state
                    .map
                    .get(&key)
                    .is_some_and(|current| Arc::ptr_eq(current, &self.inflight));
                if is_current {
                    state.map.remove(&key);
                }
            }
            self.signal(false);
        }
    }
}

pub struct Waiter {
    inflight: Arc<Inflight>,
}

impl Waiter {
    /// Wait asynchronously for the same-user leader to publish the shared prefix.
    /// Returns `true` only for a successful, non-cancelled publication.
    pub async fn wait(self, timeout: Duration) -> bool {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            {
                let state = match self.inflight.state.lock() {
                    Ok(state) => state,
                    Err(_) => return false,
                };
                if state.cancelled || state.failed {
                    return false;
                }
                if state.ready {
                    return true;
                }
            }
            let notified = self.inflight.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let state = match self.inflight.state.lock() {
                    Ok(state) => state,
                    Err(_) => return false,
                };
                if state.cancelled || state.failed {
                    return false;
                }
                if state.ready {
                    return true;
                }
            }
            if tokio::time::timeout_at(deadline, notified).await.is_err() {
                return false;
            }
        }
    }
}

pub enum Claim {
    Leader(LeaderGuard),
    Waiter(Waiter),
    Denied,
}

impl PrefixCoalescer {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(CoalescerInner {
                state: Mutex::new(CoalescerState {
                    map: HashMap::new(),
                    pending_purge: HashSet::new(),
                }),
            }),
        }
    }

    /// Mirror the prefix cache's pending-purge fence on the coalescer so no
    /// new single-flight leader or waiter can be created while purge is open.
    pub fn set_pending_purge(&self, owner: u32, pending: bool) {
        if let Ok(mut state) = self.inner.state.lock() {
            if pending {
                state.pending_purge.insert(owner);
            } else {
                state.pending_purge.remove(&owner);
            }
        }
    }

    pub fn claim(&self, key: CoalesceKey) -> Claim {
        let mut state = self.inner.state.lock().expect("coalescer lock");
        if halomesh_core::purge_fence_blocks(state.pending_purge.contains(&key.owner), false) {
            return Claim::Denied;
        }
        if let Some(inflight) = state.map.get(&key).cloned() {
            return Claim::Waiter(Waiter { inflight });
        }
        let inflight = Arc::new(Inflight {
            state: Mutex::new(InflightState {
                ready: false,
                failed: false,
                cancelled: false,
            }),
            notify: Notify::new(),
        });
        state.map.insert(key, inflight.clone());
        Claim::Leader(LeaderGuard {
            inner: self.inner.clone(),
            key: Some(key),
            inflight,
        })
    }

    pub fn purge_user(&self, owner: u32) {
        if let Ok(mut state) = self.inner.state.lock() {
            let keys: Vec<CoalesceKey> = state
                .map
                .keys()
                .filter(|key| key.owner == owner)
                .copied()
                .collect();
            for key in keys {
                if let Some(inflight) = state.map.remove(&key) {
                    if let Ok(mut inflight_state) = inflight.state.lock() {
                        inflight_state.cancelled = true;
                        inflight_state.failed = true;
                        inflight_state.ready = false;
                    }
                    inflight.notify.notify_waiters();
                }
            }
        }
    }
}

impl Default for PrefixCoalescer {
    fn default() -> Self {
        Self::new()
    }
}

/// Stable same-user single-flight token prefix digest.
///
/// Packs 1024 little-endian `u32` tokens into one 4 KiB stack buffer per
/// BLAKE3 update so a 1M-token digest is ~2.8x faster than per-token updates.
pub fn prefix_digest(tokens: &[u32], tokenizer: [u8; 32], model: u64, owner: u32) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&owner.to_le_bytes());
    hasher.update(&model.to_le_bytes());
    hasher.update(&tokenizer);
    let mut buf = [0u8; 4096];
    for chunk in tokens.chunks(1024) {
        for (token, dst) in chunk.iter().zip(buf.as_chunks_mut::<4>().0) {
            *dst = token.to_le_bytes();
        }
        hasher.update(&buf[..4 * chunk.len()]);
    }
    *hasher.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_exhaustion_and_underflow_fail_closed() {
        let mut b = MemoryBudget::new(1_000_000, 500_000, 100_000).expect("budget");
        assert_eq!(b.try_reserve(POOL_KV, 400_000), Ok(400_000));
        assert_eq!(b.try_reserve(POOL_KV, 1), Err(BudgetError::Exhausted));
        assert_eq!(b.try_reserve(2, 1), Err(BudgetError::InvalidRequest));
        assert_eq!(b.release(POOL_KV, 900_000), Err(BudgetError::Underflow));
        assert_eq!(b.try_reserve(POOL_KV, 0), Err(BudgetError::InvalidRequest));
        assert!(b.total_used() <= b.node_budget() as u128);
    }

    #[test]
    fn kv_limit_and_ring_accounting_match_theory() {
        assert_eq!(RING_STATE_BYTES, 2_703_360);
        assert_eq!(RING_ALIGNMENT_BYTES, 1_966);
        assert_eq!(ACTIVE_WINDOW_RING_BYTES, 2_705_326);
        let mut b = MemoryBudget::new(10_000_000, 1_000_000, 500_000).expect("budget");
        assert_eq!(b.kv_limit(), 8_500_000);
        b.try_reserve(POOL_ENGRAM, 2_000_000).expect("engram");
        assert_eq!(b.kv_limit(), 6_500_000);
    }

    #[test]
    fn checkpoint_quota_counts_only_new_pages_after_image_divergence() {
        use halomesh_core::page_id_make;

        let exact = 2 * CHECKPOINT_BYTES + 5 * PAGE_PAYLOAD_BYTES;
        let budget = Arc::new(Mutex::new(MemoryBudget::new(exact, 0, 0).unwrap()));
        let mut cache = PrefixCache::with_user_quota(budget.clone(), exact - 1);
        let mut tokens = vec![7; 3 * PAGE_TOKENS + 1];
        tokens[0] = IMAGE_TOKEN_ID;
        tokens[PAGE_TOKENS] = IMAGE_TOKEN_ID;
        let insert = |cache: &mut PrefixCache, images: &[[u8; 32]]| {
            cache.insert_checkpoint_with_images(1, 2, [3; 32], tokens.clone(), images)
        };
        let missing_second = [[4; 32]];
        assert_eq!(insert(&mut cache, &[[4; 32], [5; 32]]), Ok(1));
        assert_eq!(
            insert(&mut cache, &missing_second),
            Err(PrefixError::QuotaExceeded)
        );
        let shared = page_id_make(1, 1);
        assert_eq!(cache.page_refcount(shared), Some(1));
        assert_eq!(
            cache.user_used_bytes(1),
            CHECKPOINT_BYTES + 3 * PAGE_PAYLOAD_BYTES
        );

        cache.set_user_quota(exact);
        assert_eq!(insert(&mut cache, &missing_second), Ok(2));
        let hit = cache
            .acquire_prefix_with_images(1, 2, [3; 32], &tokens, &missing_second)
            .unwrap()
            .unwrap();
        assert_eq!(hit.checkpoint_id, 2);
        assert_eq!(
            hit.page_ids,
            [shared, page_id_make(1, 4), page_id_make(1, 5)]
        );
        assert_eq!(cache.page_refcount(shared), Some(2));
        assert_eq!(cache.user_used_bytes(1), exact);
        assert_eq!(budget.lock().unwrap().kv_used(), exact);
        assert!(cache.release_checkpoint(1, 2).unwrap());
    }

    #[test]
    fn checkpoint_hit_and_slot_errors_precede_budget_checks() {
        let budget = Arc::new(Mutex::new(MemoryBudget::new(10_000_000, 0, 0).unwrap()));
        let mut cache = PrefixCache::with_user_quota(budget.clone(), 10_000_000);
        let insert =
            |cache: &mut PrefixCache, len| cache.insert_checkpoint(1, 2, [3; 32], vec![7; len]);
        cache.next_page_slot = u32::MAX - 1;
        assert_eq!(insert(&mut cache, PAGE_TOKENS), Ok(1));
        assert_eq!(insert(&mut cache, PAGE_TOKENS + 1), Ok(2));
        cache.set_user_quota(0);
        std::panic::catch_unwind(|| {
            let _guard = budget.lock().unwrap();
            panic!("poison budget");
        })
        .unwrap_err();
        assert_eq!(insert(&mut cache, 0), Err(PrefixError::InvalidPage));
        assert_eq!(insert(&mut cache, PAGE_TOKENS), Ok(1));
        assert_eq!(
            insert(&mut cache, 2 * PAGE_TOKENS),
            Err(PrefixError::SlotExhausted)
        );
        assert_eq!(
            insert(&mut cache, 1),
            Err(PrefixError::Budget(BudgetError::BrokenInvariant))
        );
        cache.next_checkpoint_id = u64::MAX;
        assert_eq!(insert(&mut cache, 1), Err(PrefixError::SlotExhausted));
        assert_eq!(insert(&mut cache, PAGE_TOKENS), Ok(1));
    }

    #[test]
    fn partial_reuse_quota_failure_preserves_state_and_retry_reuses_pages() {
        use halomesh_core::page_id_make;

        let shared_pages = 3;
        let total_pages = 5;
        let shared_len = shared_pages * PAGE_TOKENS;
        let total_len = total_pages * PAGE_TOKENS + 17;
        let tokens: Vec<u32> = (0..total_len as u32).map(|i| i + 1).collect();
        let base_cost = CHECKPOINT_BYTES + shared_pages as u64 * PAGE_PAYLOAD_BYTES;
        let full_cost = CHECKPOINT_BYTES + total_pages as u64 * PAGE_PAYLOAD_BYTES;
        let budget = Arc::new(Mutex::new(MemoryBudget::new(4 * full_cost, 0, 0).unwrap()));
        let mut cache = PrefixCache::with_user_quota(budget.clone(), base_cost);

        assert_eq!(
            cache.insert_checkpoint(1, 2, [3; 32], tokens[..shared_len].to_vec()),
            Ok(1)
        );
        let live_before = cache.all_live_page_ids();
        let next_page_slot_before = cache.next_page_slot;
        let next_checkpoint_before = cache.next_checkpoint_id;
        assert_eq!(live_before.len(), shared_pages);

        // One extra new page fits the quota; the full insert needs two.
        cache.set_user_quota(base_cost + PAGE_PAYLOAD_BYTES);
        assert_eq!(
            cache.insert_checkpoint(1, 2, [3; 32], tokens.clone()),
            Err(PrefixError::QuotaExceeded)
        );
        assert_eq!(cache.checkpoint_count(), 1);
        assert_eq!(cache.page_count(), shared_pages);
        assert_eq!(cache.user_used_bytes(1), base_cost);
        assert_eq!(budget.lock().unwrap().kv_used(), base_cost);
        assert_eq!(cache.all_live_page_ids(), live_before);
        assert_eq!(cache.next_page_slot, next_page_slot_before);
        assert_eq!(cache.next_checkpoint_id, next_checkpoint_before);
        for slot in 1..=shared_pages {
            assert_eq!(cache.page_refcount(page_id_make(1, slot as u32)), Some(1));
        }
        assert!(!cache.contains_complete(1, 2, [3; 32], &tokens));
        let partial = cache
            .acquire_prefix(1, 2, [3; 32], &tokens)
            .unwrap()
            .unwrap();
        assert_eq!(partial.checkpoint_id, 1);
        assert_eq!(partial.matched_tokens, shared_len);
        assert_eq!(
            partial.page_ids,
            (1..=shared_pages as u32)
                .map(|slot| page_id_make(1, slot))
                .collect::<Vec<_>>()
        );
        assert!(cache.release_checkpoint(1, 1).unwrap());

        cache.set_user_quota(2 * CHECKPOINT_BYTES + total_pages as u64 * PAGE_PAYLOAD_BYTES);
        assert_eq!(
            cache.insert_checkpoint(1, 2, [3; 32], tokens.clone()),
            Ok(2)
        );
        let hit = cache
            .acquire_prefix(1, 2, [3; 32], &tokens)
            .unwrap()
            .unwrap();
        assert_eq!(hit.checkpoint_id, 2);
        assert_eq!(hit.matched_tokens, total_pages * PAGE_TOKENS);
        assert_eq!(hit.tail_len, 17);
        assert_eq!(
            hit.page_ids,
            (1..=total_pages as u32)
                .map(|slot| page_id_make(1, slot))
                .collect::<Vec<_>>()
        );
        for slot in 1..=shared_pages as u32 {
            assert_eq!(cache.page_refcount(page_id_make(1, slot)), Some(2));
        }
        for slot in shared_pages as u32 + 1..=total_pages as u32 {
            assert_eq!(cache.page_refcount(page_id_make(1, slot)), Some(1));
        }
        let expected = 2 * CHECKPOINT_BYTES + total_pages as u64 * PAGE_PAYLOAD_BYTES;
        assert_eq!(cache.user_used_bytes(1), expected);
        assert_eq!(budget.lock().unwrap().kv_used(), expected);
        assert!(cache.release_checkpoint(1, 2).unwrap());
    }

    #[test]
    fn large_checkpoint_quota_pressure_rejects_cleanly_and_exact_hit_bypasses_quota() {
        use halomesh_core::page_id_make;

        const LARGE_TOKENS: usize = 1_040_048;
        const SMALL_TOKENS: usize = 512;
        const VICTIMS: u64 = 8;
        let large_pages = LARGE_TOKENS / PAGE_TOKENS;
        let small_charge =
            CHECKPOINT_BYTES + (SMALL_TOKENS / PAGE_TOKENS) as u64 * PAGE_PAYLOAD_BYTES;
        let large_charge = CHECKPOINT_BYTES + large_pages as u64 * PAGE_PAYLOAD_BYTES;
        assert!(large_charge > 256 * 1024 * 1024);
        let tokens: Vec<u32> = (0..LARGE_TOKENS as u32).map(|i| i + 1).collect();
        let budget = Arc::new(Mutex::new(MemoryBudget::new(4 << 30, 0, 0).unwrap()));
        let mut cache = PrefixCache::with_user_quota(budget.clone(), 256 * 1024 * 1024);
        for victim in 1..=VICTIMS {
            let small: Vec<u32> = (0..SMALL_TOKENS as u32)
                .map(|i| i + 1000 * victim as u32)
                .collect();
            assert_eq!(cache.insert_checkpoint(1, 2, [3; 32], small), Ok(victim));
        }
        let live_before = cache.all_live_page_ids();
        let slot_before = cache.next_page_slot;
        let checkpoint_before = cache.next_checkpoint_id;
        assert_eq!(
            cache.page_count() as u64,
            VICTIMS * (SMALL_TOKENS / PAGE_TOKENS) as u64
        );

        assert_eq!(
            cache.insert_checkpoint_from_slice(1, 2, [3; 32], &tokens, &[]),
            Err(PrefixError::QuotaExceeded)
        );
        assert_eq!(cache.checkpoint_count() as u64, VICTIMS);
        assert_eq!(cache.page_count() as u64, VICTIMS * 4);
        assert_eq!(cache.user_used_bytes(1), VICTIMS * small_charge);
        assert_eq!(budget.lock().unwrap().kv_used(), VICTIMS * small_charge);
        assert_eq!(cache.all_live_page_ids(), live_before);
        assert_eq!(cache.next_page_slot, slot_before);
        assert_eq!(cache.next_checkpoint_id, checkpoint_before);
        assert!(
            cache
                .acquire_prefix(1, 2, [3; 32], &tokens)
                .unwrap()
                .is_none()
        );

        cache.set_user_quota(VICTIMS * small_charge + large_charge);
        assert_eq!(
            cache.insert_checkpoint_from_slice(1, 2, [3; 32], &tokens, &[]),
            Ok(VICTIMS + 1)
        );
        let checkpoint_id = VICTIMS + 1;
        assert_eq!(
            cache.checkpoint_len(checkpoint_id),
            Some(large_pages * PAGE_TOKENS)
        );
        let expected = VICTIMS * small_charge + large_charge;
        assert_eq!(cache.user_used_bytes(1), expected);
        assert_eq!(budget.lock().unwrap().kv_used(), expected);
        assert_eq!(cache.page_count(), VICTIMS as usize * 4 + large_pages);
        let hit = cache
            .acquire_prefix(1, 2, [3; 32], &tokens)
            .unwrap()
            .unwrap();
        assert_eq!(hit.checkpoint_id, checkpoint_id);
        assert_eq!(hit.matched_tokens, large_pages * PAGE_TOKENS);
        assert_eq!(hit.tail_len, LARGE_TOKENS - large_pages * PAGE_TOKENS);
        assert_eq!(hit.page_ids.len(), large_pages);
        let first_slot = VICTIMS as u32 * 4 + 1;
        let last_slot = first_slot + large_pages as u32 - 1;
        assert_eq!(hit.page_ids[0], page_id_make(1, first_slot));
        assert_eq!(*hit.page_ids.last().unwrap(), page_id_make(1, last_slot));
        assert!(cache.release_checkpoint(1, checkpoint_id).unwrap());

        cache.set_user_quota(0);
        assert_eq!(
            cache.insert_checkpoint_from_slice(1, 2, [3; 32], &tokens, &[]),
            Ok(checkpoint_id)
        );
        assert_eq!(cache.checkpoint_count() as u64, VICTIMS + 1);
        assert_eq!(cache.page_count(), VICTIMS as usize * 4 + large_pages);
        assert_eq!(cache.user_used_bytes(1), expected);
        assert_eq!(budget.lock().unwrap().kv_used(), expected);

        cache.purge_user(1).unwrap();
        assert_eq!(cache.checkpoint_count(), 0);
        assert_eq!(cache.page_count(), 0);
        assert_eq!(cache.user_used_bytes(1), 0);
        assert_eq!(budget.lock().unwrap().kv_used(), 0);
    }
}
