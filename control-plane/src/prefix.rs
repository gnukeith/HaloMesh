//! Per-user Radix Prefix Tree with exact token-boundary checkpoints, per-user
//! soft KV quotas, warm tool-lease pinning, LRU eviction, and same-user
//! single-flight prefix coalescing.
//!
//! Every access and eviction decision goes through `halomesh_core` scalar
//! guards (`page_access_allowed`, `cache_entry_admit`, `kv_quota_admit`,
//! `kv_evict_allowed`, and the verified budget guards).

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use halomesh_core::{REJECT_U64, budget_release, budget_try_reserve};
use tokio::sync::Notify;

use crate::tokenizer::ModelArch;

// Local hold ordinals are scoped to a cache. Queue tickets span all caches and
// legacy callers. Their disjoint domains prevent accidental interchange.
const QUEUE_BASE: u64 = 1 << 63;
static NEXT_PURGE_TOKEN: AtomicU64 = AtomicU64::new(QUEUE_BASE);

/// Process-wide monotonic purge attempt token; never reset, never zero.
pub(crate) fn next_purge_token() -> u64 {
    // Zero is reserved for a legacy queue request. At exhaustion, poison the
    // enclosing state instead of reusing a generation for a different attempt.
    NEXT_PURGE_TOKEN
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
        .expect("purge generation exhausted")
}

pub const PAGE_TOKENS: usize = 128;
pub const PAGE_PAYLOAD_BYTES: u64 = 113_920;
/// Sliding-window ring payload from THEORY.md: `528 B/token/layer * 40 layers * 128 slots`.
pub const RING_STATE_BYTES: u64 = 528 * 40 * 128;
/// Explicit alignment/compressor scratch reserved alongside the ring payload.
pub const RING_ALIGNMENT_BYTES: u64 = 1_966;
/// ≈ 2.58 MiB per active request window ring (payload + explicit padding).
pub const ACTIVE_WINDOW_RING_BYTES: u64 = RING_STATE_BYTES + RING_ALIGNMENT_BYTES;
/// 24 KiB compressor state (3 pooling layers x 2 x 2 x head_dim x 4 bytes = 24,576).
pub const COMPRESSOR_STATE_BYTES: u64 = 24_576;
/// Exact recurrent-state checkpoint at any token boundary (~2.60 MiB).
pub const CHECKPOINT_BYTES: u64 = ACTIVE_WINDOW_RING_BYTES + COMPRESSOR_STATE_BYTES;
/// Native KV pool default used when a caller does not supply an explicit pool.
pub const DEFAULT_NATIVE_KV_POOL_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Conservative device allocation alignment for per-sequence native state.
pub const NATIVE_ALLOC_ALIGN_BYTES: u64 = 4_096;
/// NemoChonk native page geometry: 12 attention layers for Flash (default) or
/// 8 for Nano (`nemo-nano`), 128 tokens/page, F16 K+V (256 dims) and F16
/// indexer K (128 dims).
pub const NEMO_PAGE_TOKENS: u64 = 128;
#[cfg(not(feature = "nemo-nano"))]
pub const NEMO_ATTN_LAYERS: u64 = 12;
#[cfg(feature = "nemo-nano")]
pub const NEMO_ATTN_LAYERS: u64 = 8;
pub const NEMO_HEAD_DIM: u64 = 256;
pub const NEMO_IDX_DIM: u64 = 128;
pub const NEMO_KV_PAGE_BYTES: u64 = NEMO_ATTN_LAYERS * NEMO_PAGE_TOKENS * NEMO_HEAD_DIM * 2 * 2
    + NEMO_ATTN_LAYERS * NEMO_PAGE_TOKENS * NEMO_IDX_DIM * 2;
/// NemoChonk recurrent state dimensions from nemo_gguf.hpp: 40 recurrent
/// layers and 40 GDP heads for Flash, 32 and 24 for Nano.
#[cfg(not(feature = "nemo-nano"))]
pub const NEMO_REC_LAYERS: u64 = 40;
#[cfg(feature = "nemo-nano")]
pub const NEMO_REC_LAYERS: u64 = 32;
#[cfg(not(feature = "nemo-nano"))]
pub const NEMO_GDP_H: u64 = 40;
#[cfg(feature = "nemo-nano")]
pub const NEMO_GDP_H: u64 = 24;
pub const NEMO_GDP_D: u64 = 128;
pub const NEMO_GDP_V: u64 = 64;
pub const NEMO_GDP_R: u64 = 3;
pub const NEMO_CONV_CH: u64 =
    NEMO_GDP_H * NEMO_GDP_D + NEMO_GDP_R * (NEMO_GDP_H * NEMO_GDP_D + NEMO_GDP_H * NEMO_GDP_V);
pub const NEMO_CONV_BYTES: u64 = NEMO_REC_LAYERS * 3 * NEMO_CONV_CH * 4;
pub const NEMO_STATE_BYTES: u64 = NEMO_REC_LAYERS * NEMO_GDP_H * NEMO_GDP_D * NEMO_GDP_D * 4;
const fn align_up_native(bytes: u64) -> u64 {
    bytes.div_ceil(NATIVE_ALLOC_ALIGN_BYTES) * NATIVE_ALLOC_ALIGN_BYTES
}
/// Native conv + recurrent state per active NemoChonk sequence, including
/// conservative allocation alignment (118,374,400 bytes Flash; 56,819,712 Nano).
pub const NEMO_ACTIVE_STATE_BYTES: u64 =
    align_up_native(NEMO_CONV_BYTES) + align_up_native(NEMO_STATE_BYTES);
/// Per-sequence host page-table mirror (`kPageTableStride = 8192` u32 entries).
pub const NEMO_PAGE_TABLE_HOST_BYTES: u64 = 8_192 * 4;
/// Native C++ `kNemoSequenceStateBytes`: conv + recurrent state plus the
/// per-sequence page-table host mirror (118,407,168 Flash; 56,852,480 Nano).
pub const NEMO_SEQ_STATE_BYTES: u64 = NEMO_ACTIVE_STATE_BYTES + NEMO_PAGE_TABLE_HOST_BYTES;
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
    ImagesUnsupported,
    InvalidKvPool,
    KvPoolExceeded,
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
            Self::ImagesUnsupported => {
                write!(
                    f,
                    "image content is unsupported for this model architecture"
                )
            }
            Self::InvalidKvPool => write!(
                f,
                "native KV pool cannot hold a whole page or exceeds the ABI slot limit"
            ),
            Self::KvPoolExceeded => write!(f, "native KV pool page budget exceeded"),
        }
    }
}

impl std::error::Error for PrefixError {}

/// Worst-case Nemo KV pages for one request. Native stores prompt rows plus
/// one row per generated token except the final emitted token.
pub(crate) fn nemo_request_pages(input_tokens: usize, max_tokens: u32) -> Option<u64> {
    let trailing = usize::try_from(max_tokens.saturating_sub(1)).ok()?;
    let rows = u64::try_from(input_tokens.checked_add(trailing)?).ok()?;
    (rows > 0).then(|| rows.div_ceil(NEMO_PAGE_TOKENS))
}

/// Native KV pool page count matching the runtime's workspace checks.
pub(crate) fn native_kv_pool_pages(
    model_arch: ModelArch,
    kv_pool_bytes: u64,
) -> Result<u64, PrefixError> {
    let max_slots = u64::from(crate::ffi::HM_KV_PAGE_SLOTS);
    match model_arch {
        ModelArch::DeepSeekV4 => {
            let pages = (kv_pool_bytes / PAGE_PAYLOAD_BYTES).min(max_slots);
            if pages == 0 {
                Err(PrefixError::InvalidKvPool)
            } else {
                Ok(pages)
            }
        }
        ModelArch::NemoChonk => {
            let pages = kv_pool_bytes / NEMO_KV_PAGE_BYTES;
            if pages == 0 || pages > max_slots {
                Err(PrefixError::InvalidKvPool)
            } else {
                Ok(pages)
            }
        }
    }
}

fn checkpoint_delta_bytes(
    checkpoint_bytes: u64,
    page_bytes: u64,
    new_pages: u64,
) -> Result<u64, PrefixError> {
    let page_total = new_pages
        .checked_mul(page_bytes)
        .ok_or(PrefixError::Budget(BudgetError::InvalidRequest))?;
    checkpoint_bytes
        .checked_add(page_total)
        .ok_or(PrefixError::Budget(BudgetError::InvalidRequest))
}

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

fn page_image_digests(
    tokens: &[u32],
    image_digests: &[[u8; 32]],
    model_arch: ModelArch,
) -> Vec<[u8; 32]> {
    let full_blocks = tokens.len() / PAGE_TOKENS;
    if model_arch == ModelArch::NemoChonk {
        // NemoChonk target6 GGUF is text-only and 129264 is an ordinary BPE token.
        return vec![[0u8; 32]; full_blocks];
    }
    // Legacy DeepSeek vision keeps binding token 129264 even when a digest is
    // missing, so missing images can never alias a real image digest.
    let mut out = Vec::with_capacity(full_blocks);
    let mut occurrence = 0usize;
    for block_index in 0..full_blocks {
        let block = &tokens[block_index * PAGE_TOKENS..(block_index + 1) * PAGE_TOKENS];
        let mut hasher = blake3::Hasher::new();
        let mut any = false;
        for token in block {
            if *token == IMAGE_TOKEN_ID {
                any = true;
                match image_digests.get(occurrence) {
                    Some(digest) => {
                        hasher.update(digest);
                    }
                    None => {
                        hasher.update(b"missing-image");
                    }
                }
                occurrence += 1;
            }
        }
        out.push(if any {
            *hasher.finalize().as_bytes()
        } else {
            [0u8; 32]
        });
    }
    out
}

pub struct PrefixCache {
    budget: Arc<Mutex<MemoryBudget>>,
    user_quota: u64,
    model_arch: ModelArch,
    native_kv_pool_pages: u64,
    pages: HashMap<u64, Page>,
    page_index: HashMap<PageKey, u64>,
    checkpoints: HashMap<u64, Checkpoint>,
    trees: HashMap<TreeKey, RadixNode>,
    user_kv_used: HashMap<u32, u64>,
    warm_pins: HashMap<u32, VecDeque<u64>>,
    pending_purge: HashSet<u32>,
    purge_holds: HashMap<u32, usize>,
    purge_tokens: HashMap<u32, HashMap<u64, u64>>,
    finished_purge: HashMap<u32, u64>,
    next_gen: HashMap<u32, u64>,
    ok_gen: HashMap<u32, u64>,
    failed_gen: HashMap<u32, u64>,
    last_hold: u64,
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
        Self::with_user_quota_for_arch(budget, user_quota, ModelArch::DeepSeekV4)
    }

    pub fn with_user_quota_for_arch(
        budget: Arc<Mutex<MemoryBudget>>,
        user_quota: u64,
        model_arch: ModelArch,
    ) -> Self {
        Self::with_user_quota_for_arch_and_pool(
            budget,
            user_quota,
            model_arch,
            DEFAULT_NATIVE_KV_POOL_BYTES,
        )
        .expect("default native KV pool fits supported architectures")
    }

    pub fn with_user_quota_for_arch_and_pool(
        budget: Arc<Mutex<MemoryBudget>>,
        user_quota: u64,
        model_arch: ModelArch,
        native_kv_pool_bytes: u64,
    ) -> Result<Self, PrefixError> {
        let native_kv_pool_pages = native_kv_pool_pages(model_arch, native_kv_pool_bytes)?;
        Ok(Self {
            budget,
            user_quota,
            model_arch,
            native_kv_pool_pages,
            pages: HashMap::new(),
            page_index: HashMap::new(),
            checkpoints: HashMap::new(),
            trees: HashMap::new(),
            user_kv_used: HashMap::new(),
            warm_pins: HashMap::new(),
            pending_purge: HashSet::new(),
            purge_holds: HashMap::new(),
            purge_tokens: HashMap::new(),
            finished_purge: HashMap::new(),
            next_gen: HashMap::new(),
            ok_gen: HashMap::new(),
            failed_gen: HashMap::new(),
            last_hold: 0,
            divergence: PrefixDivergenceTracker::default(),
            next_page_slot: 1,
            next_checkpoint_id: 1,
            clock: 0,
        })
    }

    fn page_bytes(&self) -> u64 {
        match self.model_arch {
            ModelArch::DeepSeekV4 => PAGE_PAYLOAD_BYTES,
            ModelArch::NemoChonk => NEMO_KV_PAGE_BYTES,
        }
    }

    fn checkpoint_bytes(&self) -> u64 {
        match self.model_arch {
            ModelArch::DeepSeekV4 => CHECKPOINT_BYTES,
            ModelArch::NemoChonk => NEMO_ACTIVE_STATE_BYTES,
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
        self.insert_checkpoint_with_images(owner, model, tokenizer, tokens, &[])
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
        if self.is_purge_pending(owner) {
            return Err(PrefixError::AccessDenied);
        }
        if self.model_arch == ModelArch::NemoChonk && !image_digests.is_empty() {
            return Err(PrefixError::ImagesUnsupported);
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
            .and_then(|root| find_longest_checkpoint(root, &tokens))
            && matched == tokens.len()
        {
            let now = self.tick();
            if let Some(cp) = self.checkpoints.get_mut(&existing) {
                cp.last_used = now;
            }
            return Ok(existing);
        }
        let full_blocks = tokens.len() / PAGE_TOKENS;
        let tail_len = tokens.len() % PAGE_TOKENS;
        let block_image_digests = page_image_digests(&tokens, image_digests, self.model_arch);

        // Preflight every page identity in parent order. Once a page misses,
        // its fresh parent id makes every later page miss as well.
        let mut plan: Vec<(PageKey, Option<u64>)> = Vec::with_capacity(full_blocks);
        let mut parent_page_id = 0u64;
        let mut reuse_count = 0usize;
        for block_index in 0..full_blocks {
            let block = tokens[block_index * PAGE_TOKENS..(block_index + 1) * PAGE_TOKENS].to_vec();
            let key = PageKey {
                owner,
                model,
                tokenizer,
                parent_page_id,
                block_index: block_index as u32,
                tokens: block,
                image_digest: block_image_digests[block_index],
            };
            if plan.len() == reuse_count
                && let Some(existing) = self.page_index.get(&key).copied()
                && self.pages.get(&existing).is_some_and(|page| page.live)
            {
                plan.push((key, Some(existing)));
                reuse_count += 1;
                parent_page_id = existing;
            } else {
                plan.push((key, None));
                // A fresh page ID is unknown; mark subsequent parents as fresh
                // with a unique sentinel resolved after allocation.
                parent_page_id = 0;
            }
        }
        let new_page_count = full_blocks - reuse_count;
        let new_pages = u64::try_from(new_page_count)
            .map_err(|_| PrefixError::Budget(BudgetError::InvalidRequest))?;
        let existing_pages = u64::try_from(self.pages.len())
            .map_err(|_| PrefixError::Budget(BudgetError::InvalidRequest))?;
        let total_pages = existing_pages
            .checked_add(new_pages)
            .ok_or(PrefixError::Budget(BudgetError::InvalidRequest))?;
        if total_pages > self.native_kv_pool_pages {
            return Err(PrefixError::KvPoolExceeded);
        }
        let delta = checkpoint_delta_bytes(self.checkpoint_bytes(), self.page_bytes(), new_pages)?;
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

        // Materialize pages. Reused pages pin; new pages get fresh IDs whose
        // parent pointer is the immediately preceding page.
        let mut page_ids = Vec::with_capacity(full_blocks);
        let mut parent_page_id = 0u64;
        for (index, (mut key, existing)) in plan.into_iter().enumerate() {
            if let Some(page_id) = existing {
                if let Some(page) = self.pages.get_mut(&page_id) {
                    page.refcount = page.refcount.saturating_add(1);
                }
                page_ids.push(page_id);
                parent_page_id = page_id;
            } else {
                // The preflight key stored parent_page_id=0 for fresh pages;
                // bind the true parent chain before indexing.
                key.parent_page_id = parent_page_id;
                let page_id = self.allocate_page_id(owner).expect("preflighted slot");
                let page = Page {
                    id: page_id,
                    owner,
                    model,
                    block_index: index as u32,
                    tokens: key.tokens.clone(),
                    key: key.clone(),
                    refcount: 1,
                    live: true,
                };
                self.page_index.insert(key, page_id);
                self.pages.insert(page_id, page);
                page_ids.push(page_id);
                parent_page_id = page_id;
            }
        }
        let now = self.tick();
        self.checkpoints.insert(
            checkpoint_id,
            Checkpoint {
                id: checkpoint_id,
                owner,
                model,
                tokenizer,
                token_len: full_blocks * PAGE_TOKENS,
                tail_len,
                tokens: tokens.clone(),
                pages: page_ids,
                image_fingerprint: tree_key.image_fingerprint,
                refcount: 0,
                last_used: now,
            },
        );
        let root = self.trees.entry(tree_key).or_default();
        let node = insert_path(root, &tokens);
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
        if self.model_arch == ModelArch::NemoChonk && !image_digests.is_empty() {
            return Err(PrefixError::ImagesUnsupported);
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
        let checkpoint_bytes = self.checkpoint_bytes();
        let page_bytes = self.page_bytes();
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
        self.release_bytes(cp.owner, checkpoint_bytes)?;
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
                self.release_bytes(cp.owner, page_bytes)?;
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
        let removable: Vec<u64> = self
            .checkpoints
            .values()
            .filter(|cp| cp.owner == owner && cp.refcount == 0)
            .map(|cp| cp.id)
            .collect();
        let mut removed = 0;
        for id in removable {
            removed += usize::from(self.evict_checkpoint(id)?);
        }
        let scopes: Vec<TreeKey> = self
            .trees
            .keys()
            .filter(|key| key.scope.owner == owner)
            .copied()
            .collect();
        for scope in scopes {
            if let Some(root) = self.trees.get(&scope)
                && root.checkpoint.is_none()
                && root.children.is_empty()
            {
                self.trees.remove(&scope);
            }
        }
        // Only zero/nonzero matters. Each surviving checkpoint has at least
        // one reader, and every referenced page stays live until eviction.
        let pinned = self.checkpoints.values().find(|cp| cp.owner == owner);
        let pages = self.pages.values().any(|page| page.owner == owner);
        let holds = self.purge_holds.get(&owner).copied().unwrap_or(0);
        if holds == 0
            && !self.failed_gen.contains_key(&owner)
            && halomesh_core::purge_reclaim_complete(
                u64::from(pinned.is_some()),
                u64::from(pages),
                pinned.map_or(0, |cp| u64::from(cp.refcount)),
            )
        {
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

    /// Purge local state and take a counted in-flight hold across the engine ack.
    /// Returns the generation token even when reclaim fails so Drop can abort it.
    pub(crate) fn begin_purge_user_token(
        &mut self,
        owner: u32,
    ) -> (u64, Result<usize, PrefixError>) {
        self.divergence.purge_owner(owner);
        // A previously consumed hold must never identify a new one, even after
        // pruning the per-owner maps. All callers, including tests, use this path.
        let Some(token) = self.last_hold.checked_add(1).filter(|&n| n < QUEUE_BASE) else {
            self.pending_purge.insert(owner);
            self.failed_gen.insert(owner, u64::MAX);
            return (0, Err(PrefixError::SlotExhausted));
        };
        self.last_hold = token;
        self.next_gen.insert(owner, token);
        self.finished_purge.remove(&owner);
        self.purge_tokens
            .entry(owner)
            .or_default()
            .insert(token, next_purge_token());
        *self.purge_holds.entry(owner).or_insert(0) += 1;
        let result = self.purge_user(owner);
        self.pending_purge.insert(owner);
        (token, result)
    }

    #[cfg(test)]
    pub(crate) fn begin_purge_user(&mut self, owner: u32) -> Result<u64, PrefixError> {
        let (token, result) = self.begin_purge_user_token(owner);
        match result {
            Ok(_) => Ok(token),
            Err(err) => {
                self.abort_purge_user(owner, token);
                Err(err)
            }
        }
    }

    pub(crate) fn queue_ticket(&self, owner: u32, token: u64) -> Option<u64> {
        self.purge_tokens.get(&owner)?.get(&token).copied()
    }

    fn has_live_purge_token(&self, owner: u32, token: u64) -> bool {
        self.purge_tokens
            .get(&owner)
            .is_some_and(|tokens| tokens.contains_key(&token))
    }

    fn release_purge_token(&mut self, owner: u32, token: u64) -> bool {
        let Some(tokens) = self.purge_tokens.get_mut(&owner) else {
            return false;
        };
        if tokens.remove(&token).is_none() {
            return false;
        }
        if tokens.is_empty() {
            self.purge_tokens.remove(&owner);
        }
        if let Some(count) = self.purge_holds.get_mut(&owner) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                self.purge_holds.remove(&owner);
            }
        }
        true
    }

    fn fail_purge_generation(&mut self, owner: u32, token: u64) {
        // A failure older than an observed success is stale: token priority
        // wins over completion order (coalescer failure at the same token is
        // still live and must re-arm).
        if token < self.ok_gen.get(&owner).copied().unwrap_or(0) {
            return;
        }
        let failed = self.failed_gen.entry(owner).or_insert(0);
        *failed = (*failed).max(token);
        self.pending_purge.insert(owner);
    }

    fn prune_purge_generations(&mut self, owner: u32) {
        if self.purge_holds.contains_key(&owner) || self.failed_gen.contains_key(&owner) {
            return;
        }
        self.next_gen.remove(&owner);
        self.ok_gen.remove(&owner);
        let pinned = self.checkpoints.values().find(|cp| cp.owner == owner);
        let pages = self.pages.values().any(|page| page.owner == owner);
        if halomesh_core::purge_reclaim_complete(
            u64::from(pinned.is_some()),
            u64::from(pages),
            pinned.map_or(0, |cp| u64::from(cp.refcount)),
        ) {
            self.pending_purge.remove(&owner);
        }
    }

    /// Release one in-flight hold after a failed/cancelled admin attempt while
    /// keeping a sticky generation fence for a later successful retry.
    pub(crate) fn abort_purge_user(&mut self, owner: u32, token: u64) {
        if !self.has_live_purge_token(owner, token) {
            return;
        }
        self.release_purge_token(owner, token);
        self.clear_finished_purge(owner, token);
        self.fail_purge_generation(owner, token);
        self.prune_purge_generations(owner);
    }

    /// Re-arm the held fence without changing hold counts (coalescer failure).
    pub(crate) fn keep_purge_pending(&mut self, owner: u32, token: u64) {
        let rollback_token = self.finished_purge.get(&owner).copied() == Some(token);
        if !self.has_live_purge_token(owner, token) && !rollback_token {
            return;
        }
        self.clear_finished_purge(owner, token);
        self.fail_purge_generation(owner, token);
        self.prune_purge_generations(owner);
    }

    pub(crate) fn clear_finished_purge(&mut self, owner: u32, token: u64) {
        if self.finished_purge.get(&owner).copied() == Some(token) {
            self.finished_purge.remove(&owner);
        }
    }

    #[cfg(test)]
    pub(crate) fn purge_hold_count(&self, owner: u32) -> usize {
        self.purge_holds.get(&owner).copied().unwrap_or(0)
    }

    #[cfg(test)]
    pub(crate) fn purge_failed_gen(&self, owner: u32) -> Option<u64> {
        self.failed_gen.get(&owner).copied()
    }

    #[cfg(test)]
    pub(crate) fn purge_gen_entries(&self, owner: u32) -> usize {
        usize::from(self.next_gen.contains_key(&owner))
            + usize::from(self.ok_gen.contains_key(&owner))
            + usize::from(self.failed_gen.contains_key(&owner))
    }

    pub(crate) fn has_purge_failure(&self, owner: u32) -> bool {
        self.failed_gen.contains_key(&owner)
    }

    /// True when a newer successful generation already superseded `token`.
    pub(crate) fn purge_generation_superseded(&self, owner: u32, token: u64) -> bool {
        token < self.ok_gen.get(&owner).copied().unwrap_or(0)
    }

    /// Release one hold; the newest observed generation decides the fence,
    /// but any still-active hold or pinned lease keeps it closed.
    pub(crate) fn finish_purge_user(
        &mut self,
        owner: u32,
        token: u64,
    ) -> Result<bool, PrefixError> {
        if !self.has_live_purge_token(owner, token) {
            return Ok(self.is_purge_pending(owner));
        }
        self.divergence.purge_owner(owner);
        // Consume the hold only after reclaim succeeds so a failed finish
        // neither double-releases nor strands overlapping holds.
        self.reclaim_purged_owner(owner)?;
        self.release_purge_token(owner, token);
        let ok = self.ok_gen.entry(owner).or_insert(0);
        // A stale older finish must not clobber a newer open rollback marker.
        if token >= *ok || !self.finished_purge.contains_key(&owner) {
            self.finished_purge.insert(owner, token);
        }
        *ok = (*ok).max(token);
        if self
            .failed_gen
            .get(&owner)
            .is_some_and(|failed| token >= *failed)
        {
            self.failed_gen.remove(&owner);
        }
        self.prune_purge_generations(owner);
        Ok(self.is_purge_pending(owner))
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
            || self.purge_holds.get(&owner).copied().unwrap_or(0) > 0
    }

    pub fn observe_prefix_divergence(
        &mut self,
        owner: u32,
        model: u64,
        tokenizer: [u8; 32],
        tokens: &[u32],
        system_tools_page: Option<u32>,
    ) -> PrefixDivergenceStats {
        if self.is_purge_pending(owner) {
            return PrefixDivergenceStats {
                first_diff_page: -1,
                diverged_before_system_tools: false,
                hit_ratio_milli: 0,
            };
        }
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
    /// Returns false on poisoned state so callers fail closed (503).
    pub fn set_pending_purge(&self, owner: u32, pending: bool) -> bool {
        let Ok(mut state) = self.inner.state.lock() else {
            return false;
        };
        if pending {
            state.pending_purge.insert(owner);
        } else {
            state.pending_purge.remove(&owner);
        }
        true
    }

    pub fn claim(&self, key: CoalesceKey) -> Claim {
        let Ok(mut state) = self.inner.state.lock() else {
            return Claim::Denied;
        };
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

    fn purge_locked(state: &mut CoalescerState, owner: u32) -> bool {
        let keys: Vec<CoalesceKey> = state
            .map
            .keys()
            .filter(|key| key.owner == owner)
            .copied()
            .collect();
        let mut ok = true;
        for key in keys {
            if let Some(inflight) = state.map.remove(&key) {
                if let Ok(mut inflight_state) = inflight.state.lock() {
                    inflight_state.cancelled = true;
                    inflight_state.failed = true;
                    inflight_state.ready = false;
                } else {
                    ok = false;
                }
                inflight.notify.notify_waiters();
            }
        }
        ok
    }

    pub fn purge_user(&self, owner: u32) {
        if let Ok(mut state) = self.inner.state.lock() {
            let _ = Self::purge_locked(&mut state, owner);
        }
    }

    /// Atomically purge in-flight coalescing entries and set the owner fence.
    /// Returns false on lock poison so HTTP rejects 200.
    pub(crate) fn purge_and_fence(&self, owner: u32, pending: bool) -> bool {
        let Ok(mut state) = self.inner.state.lock() else {
            return false;
        };
        let ok = Self::purge_locked(&mut state, owner);
        if pending || !ok {
            state.pending_purge.insert(owner);
        } else {
            state.pending_purge.remove(&owner);
        }
        ok
    }

    #[cfg(test)]
    pub(crate) fn poison_inflight_for_test(&self, key: CoalesceKey) -> bool {
        let inflight = self
            .inner
            .state
            .lock()
            .ok()
            .and_then(|state| state.map.get(&key).cloned());
        let Some(inflight) = inflight else {
            return false;
        };
        let outcome = std::thread::spawn(move || {
            let _guard = inflight.state.lock().expect("inflight state");
            panic!("poison inflight state");
        })
        .join();
        debug_assert!(outcome.is_err());
        true
    }

    /// Test-only hook: panic while holding the coalescer state lock.
    #[cfg(test)]
    pub(crate) fn poison_state_for_test(&self) {
        let inner = self.inner.clone();
        let outcome = std::thread::spawn(move || {
            let _guard = inner.state.lock().expect("coalescer state");
            panic!("poison coalescer state");
        })
        .join();
        debug_assert!(outcome.is_err());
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
    fn purge_and_fence_is_atomic_and_reports_poison() {
        let coalescer = PrefixCoalescer::new();
        let key = CoalesceKey {
            owner: 7,
            model: 1,
            tokenizer: [2; 32],
            prefix_hash: [3; 32],
        };
        let _leader = match coalescer.claim(key) {
            Claim::Leader(guard) => guard,
            _ => panic!("leader"),
        };
        assert!(coalescer.purge_and_fence(7, true));
        assert!(matches!(coalescer.claim(key), Claim::Denied));
        assert!(coalescer.purge_and_fence(7, false));
        assert!(matches!(coalescer.claim(key), Claim::Leader(_)));

        let inner = coalescer.inner.clone();
        let poisoned = std::thread::spawn(move || {
            let _guard = inner.state.lock().expect("coalescer state");
            panic!("poison coalescer");
        })
        .join();
        assert!(poisoned.is_err());
        assert!(!coalescer.purge_and_fence(7, true));
        assert!(!coalescer.set_pending_purge(7, true));
        assert!(matches!(coalescer.claim(key), Claim::Denied));
    }

    #[test]
    fn purge_holds_keep_fence_across_lease_drop_and_retry() {
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000).expect("budget"),
        ));
        let mut cache = PrefixCache::new(budget);
        let tok = [9u8; 32];
        cache
            .insert_checkpoint(7, 1, tok, vec![1, 2, 3])
            .expect("checkpoint");
        let hit = cache
            .acquire_prefix(7, 1, tok, &[1, 2, 3])
            .expect("lookup")
            .expect("hit");
        let t1 = cache.begin_purge_user(7).expect("begin");
        assert!(cache.is_purge_pending(7));
        cache
            .release_checkpoint(7, hit.checkpoint_id)
            .expect("release");
        assert!(
            cache.is_purge_pending(7),
            "lease drop must not clear in-flight purge fence"
        );
        cache.observe_prefix_divergence(7, 1, tok, &[1, 2, 3], None);
        assert_eq!(cache.divergence_scope_count(), 0, "divergence fenced");
        assert!(!cache.finish_purge_user(7, t1).expect("finish"));
        assert!(!cache.is_purge_pending(7));

        // Failed attempt aborts its hold but keeps fence; a single retry releases it.
        let t2 = cache.begin_purge_user(7).expect("begin");
        cache.abort_purge_user(7, t2);
        assert!(cache.is_purge_pending(7));
        let t3 = cache.begin_purge_user(7).expect("retry begin");
        assert!(!cache.finish_purge_user(7, t3).expect("retry finish"));
        assert!(!cache.is_purge_pending(7));

        // Overlapping holds: first finish keeps cache+coalescer fence, last clears.
        let coalescer = PrefixCoalescer::new();
        let key = CoalesceKey {
            owner: 7,
            model: 1,
            tokenizer: [2; 32],
            prefix_hash: [3; 32],
        };
        let o1 = cache.begin_purge_user(7).expect("overlap begin 1");
        let o2 = cache.begin_purge_user(7).expect("overlap begin 2");
        assert!(coalescer.purge_and_fence(7, true));
        assert!(cache.finish_purge_user(7, o1).expect("first finish"));
        assert!(cache.is_purge_pending(7));
        assert!(coalescer.purge_and_fence(7, true));
        assert!(matches!(coalescer.claim(key), Claim::Denied));
        assert!(!cache.finish_purge_user(7, o2).expect("last finish"));
        assert!(!cache.is_purge_pending(7));
        assert!(coalescer.purge_and_fence(7, false));
        assert!(matches!(coalescer.claim(key), Claim::Leader(_)));
    }
    #[test]
    fn failed_finish_does_not_consume_hold_and_abort_retry_clears() {
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000).expect("budget"),
        ));
        let mut cache = PrefixCache::new(budget);
        let tok = [9u8; 32];
        cache
            .insert_checkpoint(7, 1, tok, vec![1, 2, 3])
            .expect("checkpoint");
        let t1 = cache.begin_purge_user(7).expect("begin");
        // Inject a refcount-zero checkpoint while the hold is active, then
        // poison budget so finish reclaim fails after decrementing nothing.
        cache.checkpoints.insert(
            999,
            Checkpoint {
                id: 999,
                owner: 7,
                model: 1,
                tokenizer: tok,
                token_len: 3,
                tail_len: 3,
                tokens: vec![1, 2, 3],
                pages: Vec::new(),
                image_fingerprint: [0; 32],
                refcount: 0,
                last_used: 1,
            },
        );
        let budget_handle = cache.budget().clone();
        let poisoned = std::thread::spawn(move || {
            let _guard = budget_handle.lock().expect("budget");
            panic!("poison budget");
        })
        .join();
        assert!(poisoned.is_err());
        assert!(cache.finish_purge_user(7, t1).is_err());
        assert_eq!(cache.purge_holds.get(&7).copied(), Some(1));
        assert!(cache.is_purge_pending(7));
        cache.abort_purge_user(7, t1);
        assert!(!cache.purge_holds.contains_key(&7));
        assert!(cache.is_purge_pending(7));
        assert_eq!(cache.failed_gen.get(&7).copied(), Some(t1));
        let t2 = cache.begin_purge_user(7).expect("retry begin");
        assert!(!cache.finish_purge_user(7, t2).expect("retry finish"));
        assert!(!cache.is_purge_pending(7));
        assert!(!cache.failed_gen.contains_key(&7));
    }

    #[test]
    fn late_lease_and_warm_release_do_not_clear_failed_generation() {
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000).expect("budget"),
        ));
        let mut cache = PrefixCache::new(budget);
        let tok = [9u8; 32];
        cache
            .insert_checkpoint(7, 1, tok, vec![1, 2, 3])
            .expect("checkpoint");
        let hit = cache
            .acquire_prefix(7, 1, tok, &[1, 2, 3])
            .expect("lookup")
            .expect("hit");
        let t1 = cache.begin_purge_user(7).expect("begin");
        cache.abort_purge_user(7, t1);
        assert!(cache.is_purge_pending(7));
        cache
            .release_checkpoint(7, hit.checkpoint_id)
            .expect("release");
        assert!(
            cache.is_purge_pending(7),
            "late lease drop must not clear failed generation fence"
        );
        assert_eq!(cache.failed_gen.get(&7).copied(), Some(t1));
        let retry = cache.begin_purge_user(7).expect("retry begin");
        assert!(!cache.finish_purge_user(7, retry).expect("retry finish"));
        assert!(!cache.is_purge_pending(7));

        cache
            .insert_checkpoint(7, 1, tok, vec![4, 5, 6])
            .expect("checkpoint 2");
        let hit = cache
            .acquire_prefix(7, 1, tok, &[4, 5, 6])
            .expect("lookup 2")
            .expect("hit 2");
        cache.pin_warm(7, hit.checkpoint_id).expect("warm pin");
        let t3 = cache.begin_purge_user(7).expect("begin warm");
        cache.abort_purge_user(7, t3);
        cache
            .release_checkpoint(7, hit.checkpoint_id)
            .expect("release lease");
        cache
            .release_warm(7, hit.checkpoint_id)
            .expect("release warm");
        assert!(
            cache.is_purge_pending(7),
            "late warm release must not clear failed generation fence"
        );
        let retry2 = cache.begin_purge_user(7).expect("retry2 begin");
        assert!(!cache.finish_purge_user(7, retry2).expect("retry2 finish"));
        assert!(!cache.is_purge_pending(7));
    }

    #[test]
    fn overlapping_older_success_keeps_newer_failed_generation() {
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000).expect("budget"),
        ));
        let mut cache = PrefixCache::new(budget);
        let t1 = cache.begin_purge_user(7).expect("begin 1");
        let t2 = cache.begin_purge_user(7).expect("begin 2");
        assert!(t2 > t1);
        cache.abort_purge_user(7, t2);
        assert_eq!(cache.failed_gen.get(&7).copied(), Some(t2));
        assert!(
            cache.finish_purge_user(7, t1).expect("older finish"),
            "older successful finish cannot clear newer failure fence"
        );
        assert_eq!(cache.purge_hold_count(7), 0);
        assert_eq!(cache.failed_gen.get(&7).copied(), Some(t2));
        assert!(cache.is_purge_pending(7));
        let t3 = cache.begin_purge_user(7).expect("retry begin");
        assert!(t3 > t2);
        assert!(!cache.finish_purge_user(7, t3).expect("retry finish"));
        assert!(!cache.failed_gen.contains_key(&7));
        assert!(!cache.is_purge_pending(7));
    }

    #[test]
    fn inner_inflight_poison_keeps_coalescer_fence_on_finish() {
        let coalescer = PrefixCoalescer::new();
        let key = CoalesceKey {
            owner: 7,
            model: 1,
            tokenizer: [2; 32],
            prefix_hash: [3; 32],
        };
        let leader = match coalescer.claim(key) {
            Claim::Leader(guard) => guard,
            _ => panic!("leader"),
        };
        assert!(coalescer.poison_inflight_for_test(key));
        assert!(
            !coalescer.purge_and_fence(7, false),
            "inflight poison reports failure"
        );
        assert!(
            matches!(coalescer.claim(key), Claim::Denied),
            "poisoned inflight must keep coalescer pending fence armed"
        );
        drop(leader);
    }
    #[test]
    fn stale_older_failure_after_newer_success_opens_and_prunes() {
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000).expect("budget"),
        ));
        let mut cache = PrefixCache::new(budget);
        let t1 = cache.begin_purge_user(7).expect("begin 1");
        let t2 = cache.begin_purge_user(7).expect("begin 2");
        assert!(t2 > t1);
        assert!(cache.finish_purge_user(7, t2).expect("newer finish"));
        assert!(cache.is_purge_pending(7), "older hold still fences");
        cache.abort_purge_user(7, t1);
        assert!(
            !cache.is_purge_pending(7),
            "stale old abort cannot rearm newer success"
        );
        assert_eq!(cache.purge_failed_gen(7), None);
        assert_eq!(cache.purge_gen_entries(7), 0, "dead generations pruned");

        // Newer failure beats older success; a newer retry clears and prunes.
        let t3 = cache.begin_purge_user(7).expect("begin 3");
        let t4 = cache.begin_purge_user(7).expect("begin 4");
        cache.abort_purge_user(7, t4);
        assert!(cache.finish_purge_user(7, t3).expect("older success"));
        assert!(cache.is_purge_pending(7));
        assert_eq!(cache.purge_failed_gen(7), Some(t4));
        let t5 = cache.begin_purge_user(7).expect("retry");
        assert!(t5 > t4);
        assert!(!cache.finish_purge_user(7, t5).expect("retry finish"));
        assert!(!cache.is_purge_pending(7));
        assert_eq!(cache.purge_gen_entries(7), 0);

        // Same-token coalescer rollback still arms failure; next retry clears.
        let t6 = cache.begin_purge_user(7).expect("begin 6");
        assert!(!cache.finish_purge_user(7, t6).expect("finish 6"));
        cache.keep_purge_pending(7, t6);
        assert!(cache.is_purge_pending(7));
        assert_eq!(cache.purge_failed_gen(7), Some(t6));
        let t7 = cache.begin_purge_user(7).expect("retry 7");
        assert_eq!(t7, t6 + 1);
        assert!(!cache.finish_purge_user(7, t7).expect("finish 7"));
        assert!(!cache.is_purge_pending(7));
        assert_eq!(cache.purge_gen_entries(7), 0);

        // Stale keep after newer success is ignored; completing old hold opens.
        let t8 = cache.begin_purge_user(7).expect("begin 8");
        let t9 = cache.begin_purge_user(7).expect("begin 9");
        assert!(cache.finish_purge_user(7, t9).expect("finish 9"));
        cache.keep_purge_pending(7, t8);
        assert!(cache.is_purge_pending(7), "old hold still active");
        assert_eq!(cache.purge_failed_gen(7), None);
        cache.abort_purge_user(7, t8);
        assert!(!cache.is_purge_pending(7));
        assert_eq!(cache.purge_gen_entries(7), 0);
    }

    #[test]
    fn purge_tokens_stay_unique_after_prune() {
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000).expect("budget"),
        ));
        let mut cache = PrefixCache::new(budget);
        let (t1, r1) = cache.begin_purge_user_token(11);
        assert!(r1.is_ok());
        assert!(t1 > 0);
        assert!(!cache.finish_purge_user(11, t1).expect("finish"));
        assert_eq!(cache.purge_gen_entries(11), 0);
        let (t2, r2) = cache.begin_purge_user_token(11);
        assert!(r2.is_ok());
        assert!(t2 > t1, "a generation token must never be reused");
        assert!(!cache.finish_purge_user(11, t2).expect("finish"));
        assert_eq!(cache.purge_gen_entries(11), 0);
        assert_eq!(cache.purge_hold_count(11), 0);
    }

    #[test]
    fn consumed_token_replay_cannot_alias_live_hold() {
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000).expect("budget"),
        ));
        let mut cache = PrefixCache::new(budget);
        let t1 = cache.begin_purge_user(7).expect("begin 1");
        let t2 = cache.begin_purge_user(7).expect("begin 2");
        assert_eq!(cache.purge_hold_count(7), 2);
        assert!(cache.finish_purge_user(7, t1).expect("finish 1"));
        assert_eq!(cache.purge_hold_count(7), 1);
        // Replayed consumed token and forged tokens cannot release the live hold.
        assert!(cache.finish_purge_user(7, t1).expect("replay finish"));
        cache.abort_purge_user(7, t1);
        cache.abort_purge_user(7, u64::MAX);
        cache.keep_purge_pending(7, u64::MAX);
        assert_eq!(cache.purge_hold_count(7), 1);
        assert!(cache.is_purge_pending(7));
        assert!(!cache.finish_purge_user(7, t2).expect("finish 2"));
        assert!(!cache.is_purge_pending(7));
        assert_eq!(cache.purge_hold_count(7), 0);
        // A stale keep/abort after the newer success is inert.
        cache.keep_purge_pending(7, t1);
        cache.abort_purge_user(7, t1);
        assert!(!cache.is_purge_pending(7));
        assert_eq!(cache.purge_failed_gen(7), None);
    }

    #[test]
    fn begin_purge_user_err_releases_hold_and_forged_finish_is_inert() {
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000).expect("budget"),
        ));
        let mut cache = PrefixCache::new(budget.clone());
        let tok = [9u8; 32];
        cache
            .insert_checkpoint(7, 1, tok, vec![1, 2, 3])
            .expect("checkpoint");
        let poisoned = std::thread::spawn(move || {
            let _guard = budget.lock().expect("budget");
            panic!("poison budget");
        })
        .join();
        assert!(poisoned.is_err());
        assert!(cache.begin_purge_user(7).is_err());
        assert_eq!(cache.purge_hold_count(7), 0, "Err must release its hold");
        assert!(cache.is_purge_pending(7));
        assert_eq!(cache.purge_failed_gen(7), Some(1));
        assert!(cache.finish_purge_user(7, u64::MAX).expect("forged finish"));
        assert_eq!(cache.purge_failed_gen(7), Some(1));
        assert!(cache.is_purge_pending(7));
        assert_eq!(cache.purge_hold_count(7), 0);
    }

    #[test]
    fn legacy_image_token_requires_digest_while_nemo_129264_is_ordinary() {
        let legacy_missing =
            page_image_digests(&[IMAGE_TOKEN_ID; PAGE_TOKENS], &[], ModelArch::DeepSeekV4);
        assert_eq!(legacy_missing.len(), 1);
        assert_ne!(
            legacy_missing,
            vec![[0u8; 32]],
            "legacy token 129264 without a digest must bind a missing-image page"
        );
        assert_ne!(
            page_image_digests(
                &[IMAGE_TOKEN_ID; PAGE_TOKENS],
                &[[1u8; 32]],
                ModelArch::DeepSeekV4
            ),
            legacy_missing
        );
        assert_eq!(
            page_image_digests(&[IMAGE_TOKEN_ID; PAGE_TOKENS], &[], ModelArch::NemoChonk),
            vec![[0u8; 32]]
        );
    }

    #[test]
    fn nemo_prefix_cache_accepts_129264_and_rejects_image_digests() {
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(256 * 1024 * 1024, 2_000_000, 1_000_000).expect("budget"),
        ));
        let quota = NEMO_ACTIVE_STATE_BYTES + 2 * NEMO_KV_PAGE_BYTES;
        let mut cache = PrefixCache::with_user_quota_for_arch(budget, quota, ModelArch::NemoChonk);
        let tokens = vec![IMAGE_TOKEN_ID; 256];
        let cp = cache
            .insert_checkpoint(7, 2, [5; 32], tokens.clone())
            .expect("nemo checkpoint");
        let hit = cache
            .acquire_prefix(7, 2, [5; 32], &tokens)
            .expect("nemo lookup")
            .expect("nemo hit");
        assert_eq!(hit.checkpoint_id, cp);
        assert_eq!(
            cache.acquire_prefix_with_images(7, 2, [5; 32], &tokens, &[[1; 32]]),
            Err(PrefixError::ImagesUnsupported)
        );
        assert_eq!(
            cache.insert_checkpoint_with_images(7, 2, [5; 32], tokens, &[[1; 32]]),
            Err(PrefixError::ImagesUnsupported)
        );
    }

    #[test]
    fn nemo_constants_match_native_runtime_and_reject_impossible_pools() {
        assert_eq!(NEMO_PAGE_TOKENS, 128);
        assert_eq!(NEMO_HEAD_DIM, 256);
        assert_eq!(NEMO_IDX_DIM, 128);
        assert_eq!(NEMO_GDP_D, 128);
        assert_eq!(NEMO_GDP_V, 64);
        assert_eq!(NEMO_GDP_R, 3);
        assert_eq!(NEMO_PAGE_TABLE_HOST_BYTES, 32_768);
        #[cfg(not(feature = "nemo-nano"))]
        {
            assert_eq!(NEMO_ATTN_LAYERS, 12);
            assert_eq!(NEMO_REC_LAYERS, 40);
            assert_eq!(NEMO_ATTN_LAYERS + NEMO_REC_LAYERS, 52);
            assert_eq!(NEMO_GDP_H, 40);
            assert_eq!(NEMO_KV_PAGE_BYTES, 1_966_080);
            assert_eq!(NEMO_CONV_BYTES, 13_516_800);
            assert_eq!(NEMO_STATE_BYTES, 104_857_600);
            assert_eq!(NEMO_ACTIVE_STATE_BYTES, 118_374_400);
            assert_eq!(NEMO_SEQ_STATE_BYTES, 118_407_168);
        }
        #[cfg(feature = "nemo-nano")]
        {
            assert_eq!(NEMO_ATTN_LAYERS, 8);
            assert_eq!(NEMO_REC_LAYERS, 32);
            assert_eq!(NEMO_ATTN_LAYERS + NEMO_REC_LAYERS, 40);
            assert_eq!(NEMO_GDP_H, 24);
            assert_eq!(NEMO_KV_PAGE_BYTES, 1_310_720);
            assert_eq!(NEMO_CONV_BYTES, 6_488_064);
            assert_eq!(NEMO_STATE_BYTES, 50_331_648);
            assert_eq!(NEMO_ACTIVE_STATE_BYTES, 56_819_712);
            assert_eq!(NEMO_SEQ_STATE_BYTES, 56_852_480);
        }
        #[cfg(not(feature = "nemo-nano"))]
        const NEMO_TWO_PAGE_CHECKPOINT_BYTES: u64 = 122_306_560;
        #[cfg(feature = "nemo-nano")]
        const NEMO_TWO_PAGE_CHECKPOINT_BYTES: u64 = 59_441_152;
        assert_eq!(NEMO_KV_PAGE_BYTES % NATIVE_ALLOC_ALIGN_BYTES, 0);
        assert_eq!(NEMO_CONV_BYTES % NATIVE_ALLOC_ALIGN_BYTES, 0);
        assert_eq!(NEMO_STATE_BYTES % NATIVE_ALLOC_ALIGN_BYTES, 0);
        assert_eq!(PAGE_PAYLOAD_BYTES, 113_920);
        assert_eq!(CHECKPOINT_BYTES, 2_729_902);

        let max_slots = u64::from(crate::ffi::HM_KV_PAGE_SLOTS);
        assert_eq!(
            native_kv_pool_pages(ModelArch::NemoChonk, NEMO_KV_PAGE_BYTES - 1),
            Err(PrefixError::InvalidKvPool)
        );
        assert_eq!(
            native_kv_pool_pages(ModelArch::NemoChonk, NEMO_KV_PAGE_BYTES * (max_slots + 1)),
            Err(PrefixError::InvalidKvPool)
        );
        assert_eq!(
            native_kv_pool_pages(ModelArch::NemoChonk, u64::MAX),
            Err(PrefixError::InvalidKvPool)
        );
        assert_eq!(
            native_kv_pool_pages(ModelArch::DeepSeekV4, PAGE_PAYLOAD_BYTES - 1),
            Err(PrefixError::InvalidKvPool)
        );
        assert_eq!(
            native_kv_pool_pages(ModelArch::DeepSeekV4, u64::MAX),
            Ok(max_slots)
        );
        assert_eq!(
            checkpoint_delta_bytes(NEMO_ACTIVE_STATE_BYTES, NEMO_KV_PAGE_BYTES, u64::MAX),
            Err(PrefixError::Budget(BudgetError::InvalidRequest))
        );
        assert_eq!(
            checkpoint_delta_bytes(u64::MAX, NEMO_KV_PAGE_BYTES, 1),
            Err(PrefixError::Budget(BudgetError::InvalidRequest))
        );
        assert_eq!(
            checkpoint_delta_bytes(NEMO_ACTIVE_STATE_BYTES, NEMO_KV_PAGE_BYTES, 2),
            Ok(NEMO_TWO_PAGE_CHECKPOINT_BYTES)
        );
    }

    #[test]
    fn nemo_and_deepseek_accounting_are_isolated_and_pool_bounded() {
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(512 * 1024 * 1024, 2_000_000, 1_000_000).expect("budget"),
        ));
        let mut nemo = PrefixCache::with_user_quota_for_arch_and_pool(
            budget.clone(),
            512 * 1024 * 1024,
            ModelArch::NemoChonk,
            NEMO_KV_PAGE_BYTES * 2,
        )
        .expect("nemo cache");
        let tokens = vec![IMAGE_TOKEN_ID; 256];
        let nemo_cp = nemo
            .insert_checkpoint(7, 2, [5; 32], tokens.clone())
            .expect("nemo checkpoint");
        let nemo_expected = NEMO_ACTIVE_STATE_BYTES + 2 * NEMO_KV_PAGE_BYTES;
        assert_eq!(nemo.user_used_bytes(7), nemo_expected);
        assert_eq!(
            nemo.insert_checkpoint(7, 2, [5; 32], vec![IMAGE_TOKEN_ID + 1; 128]),
            Err(PrefixError::KvPoolExceeded)
        );
        assert_eq!(nemo.page_count(), 2);
        assert_eq!(nemo.user_used_bytes(7), nemo_expected);

        let mut deepseek = PrefixCache::with_user_quota_for_arch_and_pool(
            budget.clone(),
            64 * 1024 * 1024,
            ModelArch::DeepSeekV4,
            DEFAULT_NATIVE_KV_POOL_BYTES,
        )
        .expect("deepseek cache");
        let deepseek_cp = deepseek
            .insert_checkpoint(9, 2, [5; 32], tokens)
            .expect("deepseek checkpoint");
        let deepseek_expected = CHECKPOINT_BYTES + 2 * PAGE_PAYLOAD_BYTES;
        assert_eq!(deepseek.user_used_bytes(9), deepseek_expected);
        assert_ne!(deepseek_expected, nemo_expected);
        assert_eq!(
            budget.lock().expect("budget").kv_used(),
            nemo_expected + deepseek_expected
        );
        assert_eq!(
            deepseek.evict_lru_for(9).expect("evict deepseek"),
            Some(deepseek_cp)
        );
        assert_eq!(deepseek.user_used_bytes(9), 0);
        assert_eq!(nemo.user_used_bytes(7), nemo_expected);
        assert_eq!(nemo.evict_lru_for(7).expect("evict nemo"), Some(nemo_cp));
        assert_eq!(budget.lock().expect("budget").kv_used(), 0);

        let tight_budget = Arc::new(Mutex::new(
            MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000).expect("budget"),
        ));
        let mut tight = PrefixCache::with_user_quota_for_arch(
            tight_budget.clone(),
            32 * 1024 * 1024,
            ModelArch::NemoChonk,
        );
        assert!(matches!(
            tight.insert_checkpoint(7, 2, [5; 32], vec![1; 256]),
            Err(PrefixError::QuotaExceeded | PrefixError::Budget(_))
        ));
        assert_eq!(tight.checkpoint_count(), 0);
        assert_eq!(tight.page_count(), 0);
        assert_eq!(tight_budget.lock().expect("budget").kv_used(), 0);
    }

    #[test]
    fn purges_keep_local_liveness_and_global_queue_order_across_caches() {
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000).unwrap(),
        ));
        let mut a = PrefixCache::new(budget.clone());
        let mut b = PrefixCache::new(budget);
        let (x, r) = a.begin_purge_user_token(7);
        assert!(r.is_ok());
        let t = a.queue_ticket(7, x).expect("ticket");
        let legacy = next_purge_token();
        let (y, r) = b.begin_purge_user_token(7);
        assert!(r.is_ok());
        let v = b.queue_ticket(7, y).expect("ticket");
        assert_eq!((x, y), (1, 1));
        assert!(QUEUE_BASE <= t && t < legacy && legacy < v);
        assert!(a.finish_purge_user(7, t).unwrap());
        assert_eq!(a.queue_ticket(7, x), Some(t));
        assert!(!a.finish_purge_user(7, x).unwrap());
        assert_eq!(a.queue_ticket(7, x), None);
        assert_eq!(b.queue_ticket(7, y), Some(v));
        a.last_hold = QUEUE_BASE - 1;
        let (id, r) = a.begin_purge_user_token(7);
        assert_eq!(id, 0);
        assert!(matches!(r, Err(PrefixError::SlotExhausted)));
        assert!(a.is_purge_pending(7));
        assert!(a.has_purge_failure(7));
    }
}
