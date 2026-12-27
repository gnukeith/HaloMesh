//! Per-user bounded L3-friendly suffix/PLD speculation with format-aware
//! document views (whole-file, JSON-escaped, and unified-diff segments).
//!
//! Every store is strictly scoped by `(user_id, model_id, tokenizer_hash)`,
//! bounded in token and posting capacity, and only ever indexes committed
//! tokens or caller-supplied document views. Anchor postings expire as each
//! ring wraps so the map cannot grow without bound; each insert touches only
//! the fixed 8-token tail.
//!
//! Format views live in separate bounded rings from the raw committed stream,
//! so continuations never cross source boundaries. Whole files and
//! JSON-escaped tool arguments keep the full configured K budget; unified
//! diff views use a short cap so diff workloads do not spend verification rows
//! on long proposals that rarely verify.

use std::collections::{HashMap, VecDeque};

pub const DEFAULT_CAPACITY_TOKENS: usize = 65_536;
pub const DEFAULT_MAX_SPEC: usize = 32;
pub const DEFAULT_SCAN_CAP: usize = 128;
/// Unified diffs recover very few extra tokens past this width while still
/// paying for every verification row, so diff views stay on a short budget.
pub const DEFAULT_DIFF_MAX_SPEC: usize = 32;
/// Per-format document view ring bound; the raw stream keeps `capacity_tokens`.
pub const DEFAULT_VIEW_CAPACITY_TOKENS: usize = 8_192;
const MAX_SCOPES: usize = 64;
const ANCHOR_LENS: [usize; 2] = [8, 4];
const FORMATS: [SpecFormat; 6] = [
    SpecFormat::Raw,
    SpecFormat::WholeFile,
    SpecFormat::JsonEscaped,
    SpecFormat::DiffContext,
    SpecFormat::DiffDeletion,
    SpecFormat::UnifiedDiff,
];

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct SpecScope {
    pub user_id: u32,
    pub model_id: u64,
    pub tokenizer_hash: [u8; 32],
}

/// Token-stream representation indexed by the speculator. Each non-raw
/// format has its own bounded ring so document boundaries are exact.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SpecFormat {
    /// Continuous committed token stream (prompt plus emitted tokens).
    Raw,
    /// Bounded raw source document recovered from file/tool-result text.
    WholeFile,
    /// JSON-escaped view of file/tool-result text.
    JsonEscaped,
    /// Unified-diff context lines (leading space) of an old source document.
    DiffContext,
    /// Unified-diff deletion lines (leading `-`) of an old source document.
    DiffDeletion,
    /// A source document that is itself a unified diff.
    UnifiedDiff,
}

impl SpecFormat {
    pub fn max_spec(self, configured_max: usize) -> usize {
        match self {
            Self::Raw | Self::WholeFile | Self::JsonEscaped => configured_max,
            Self::DiffContext | Self::DiffDeletion | Self::UnifiedDiff => {
                configured_max.min(DEFAULT_DIFF_MAX_SPEC)
            }
        }
    }

    pub fn is_document_view(self) -> bool {
        !matches!(self, Self::Raw)
    }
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

#[derive(Clone, Copy)]
struct StoredToken {
    token: u32,
    doc: u64,
}

#[derive(Default)]
struct FormatStore {
    ring: VecDeque<StoredToken>,
    next_seq: u64,
    next_doc: u64,
    open_doc: Option<u64>,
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

impl FormatStore {
    fn head_seq(&self) -> u64 {
        self.next_seq.saturating_sub(self.ring.len() as u64)
    }

    fn token_entry(&self, seq: u64) -> Option<StoredToken> {
        let head = self.head_seq();
        let idx = seq.checked_sub(head)? as usize;
        self.ring.get(idx).copied()
    }

    fn tail_hash(&self, len: usize) -> Option<u64> {
        if self.ring.len() < len {
            return None;
        }
        let start = self.ring.len() - len;
        let doc = self.ring.get(start)?.doc;
        let mut hash = FNV_OFFSET;
        for entry in self.ring.iter().skip(start) {
            if entry.doc != doc {
                return None;
            }
            hash = hash_step(hash, entry.token);
        }
        Some(hash)
    }

    fn remove_anchor(&mut self, len: usize, start_seq: u64) {
        if self.ring.len() < len {
            return;
        }
        let Some(first) = self.ring.front() else {
            return;
        };
        let doc = first.doc;
        let mut hash = FNV_OFFSET;
        for entry in self.ring.iter().take(len) {
            if entry.doc != doc {
                return;
            }
            hash = hash_step(hash, entry.token);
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
        let doc = match self.open_doc {
            Some(doc) => doc,
            None => {
                self.next_doc = self.next_doc.saturating_add(1);
                self.open_doc = Some(self.next_doc);
                self.next_doc
            }
        };
        self.ring.push_back(StoredToken { token, doc });
        self.next_seq = self.next_seq.saturating_add(1);
        for len in ANCHOR_LENS {
            let Some(hash) = self.tail_hash(len) else {
                continue;
            };
            let start_seq = self.next_seq.saturating_sub(len as u64);
            let entry = self.postings.entry((len, hash)).or_default();
            if entry.len() >= scan_cap {
                entry.pop_front();
            }
            entry.push_back(start_seq);
        }
    }

    fn begin_document(&mut self) {
        self.open_doc = None;
    }

    fn find_continuation(
        &self,
        context: &[u32],
        max_spec: usize,
        format_cap: usize,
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
                let Some(anchor) = self.token_entry(start_seq) else {
                    continue;
                };
                let anchor_doc = anchor.doc;
                let matches = (0..len).all(|i| {
                    self.token_entry(start_seq + i as u64)
                        .is_some_and(|entry| entry.doc == anchor_doc && entry.token == suffix[i])
                });
                if !matches {
                    continue;
                }
                let mut ext_len = len;
                let max_back = context.len().saturating_sub(len);
                for back in 1..=max_back {
                    let Some(seq) = start_seq.checked_sub(back as u64) else {
                        break;
                    };
                    let Some(entry) = self.token_entry(seq) else {
                        break;
                    };
                    if entry.doc == anchor_doc && entry.token == context[context.len() - len - back]
                    {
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
                let cap = graded_cap.min(format_cap);
                let mut continuation = Vec::new();
                for step in 0..cap {
                    let Some(seq) = start_seq
                        .checked_add(len as u64)
                        .and_then(|start| start.checked_add(step as u64))
                    else {
                        break;
                    };
                    match self.token_entry(seq) {
                        Some(entry) if entry.doc == anchor_doc => continuation.push(entry.token),
                        _ => break,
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

#[derive(Default)]
struct ScopeStore {
    raw: FormatStore,
    whole_file: FormatStore,
    json_escaped: FormatStore,
    diff_context: FormatStore,
    diff_deletion: FormatStore,
    unified_diff: FormatStore,
}

impl ScopeStore {
    fn store(&self, format: SpecFormat) -> &FormatStore {
        match format {
            SpecFormat::Raw => &self.raw,
            SpecFormat::WholeFile => &self.whole_file,
            SpecFormat::JsonEscaped => &self.json_escaped,
            SpecFormat::DiffContext => &self.diff_context,
            SpecFormat::DiffDeletion => &self.diff_deletion,
            SpecFormat::UnifiedDiff => &self.unified_diff,
        }
    }

    fn store_mut(&mut self, format: SpecFormat) -> &mut FormatStore {
        match format {
            SpecFormat::Raw => &mut self.raw,
            SpecFormat::WholeFile => &mut self.whole_file,
            SpecFormat::JsonEscaped => &mut self.json_escaped,
            SpecFormat::DiffContext => &mut self.diff_context,
            SpecFormat::DiffDeletion => &mut self.diff_deletion,
            SpecFormat::UnifiedDiff => &mut self.unified_diff,
        }
    }

    fn last_seq(&self) -> u64 {
        FORMATS
            .iter()
            .map(|format| self.store(*format).next_seq)
            .max()
            .unwrap_or(0)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeculationPlan {
    pub draft_tokens: Vec<u32>,
    pub match_len: usize,
    pub score: u64,
    pub k_star: u32,
    pub format: SpecFormat,
}

pub struct SuffixSpeculator {
    config: SpecConfig,
    stores: HashMap<SpecScope, ScopeStore>,
}

impl SuffixSpeculator {
    pub fn new(config: SpecConfig) -> Self {
        Self {
            config,
            stores: HashMap::new(),
        }
    }

    pub fn config(&self) -> SpecConfig {
        self.config
    }

    fn scope_mut(&mut self, scope: SpecScope) -> &mut ScopeStore {
        if !self.stores.contains_key(&scope)
            && self.stores.len() >= MAX_SCOPES
            && let Some(evict) = self
                .stores
                .iter()
                .min_by_key(|(_, store)| store.last_seq())
                .map(|(key, _)| *key)
        {
            self.stores.remove(&evict);
        }
        self.stores.entry(scope).or_default()
    }

    pub fn commit_tokens(&mut self, scope: SpecScope, tokens: &[u32]) {
        let capacity = self.config.capacity_tokens.max(1);
        let scan_cap = self.config.scan_cap.max(1);
        let store = self.scope_mut(scope);
        for token in tokens {
            store.raw.insert(*token, capacity, scan_cap);
        }
    }

    /// Index one bounded document view for format-aware retrieval. Each call
    /// starts a new document so continuations never cross source boundaries.
    /// Raw streams are owned by `commit_tokens`; ignore them here so callers
    /// cannot reset raw continuity through the document-view entry point.
    pub fn commit_document(&mut self, scope: SpecScope, format: SpecFormat, tokens: &[u32]) {
        if !format.is_document_view() || tokens.is_empty() {
            return;
        }
        let capacity = self
            .config
            .capacity_tokens
            .clamp(1, DEFAULT_VIEW_CAPACITY_TOKENS);
        let scan_cap = self.config.scan_cap.max(1);
        let store = self.scope_mut(scope).store_mut(format);
        store.begin_document();
        // Only the trailing capacity survives in the ring; slicing first
        // avoids tens of thousands of insert+evict cycles under the mutex.
        let start = tokens.len().saturating_sub(capacity);
        for token in &tokens[start..] {
            store.insert(*token, capacity, scan_cap);
        }
    }

    pub fn query(&self, scope: SpecScope, context: &[u32]) -> Option<SpeculationPlan> {
        let scope_store = self.stores.get(&scope)?;
        let max_spec = self.config.max_spec;
        let scan_cap = self.config.scan_cap.max(1);
        let mut best: Option<(Vec<u32>, usize, usize, SpecFormat)> = None;
        for format in FORMATS {
            let store = scope_store.store(format);
            if store.postings.is_empty() {
                continue;
            }
            let Some((draft, match_len, score)) =
                store.find_continuation(context, max_spec, format.max_spec(max_spec), scan_cap)
            else {
                continue;
            };
            let better = best.as_ref().is_none_or(|best| {
                format.is_better(
                    (match_len, draft.len(), score),
                    (best.1, best.0.len(), best.2),
                    best.3,
                )
            });
            if better {
                best = Some((draft, match_len, score, format));
            }
        }
        let (draft_tokens, match_len, score, format) = best?;
        let k_star = (draft_tokens.len().min(max_spec)) as u32;
        Some(SpeculationPlan {
            draft_tokens,
            match_len,
            score: score as u64,
            k_star,
            format,
        })
    }

    /// Drop every suffix store and document view owned by `user_id`.
    pub fn purge_user(&mut self, user_id: u32) -> usize {
        let before = self.stores.len();
        self.stores.retain(|scope, _| scope.user_id != user_id);
        before.saturating_sub(self.stores.len())
    }

    pub fn store_count(&self) -> usize {
        self.stores.len()
    }

    /// Total distinct raw `(anchor_len, hash)` posting buckets in a scope.
    /// Document views are tracked separately so the worker's raw-stream
    /// bootstrap check stays accurate.
    pub fn posting_key_count(&self, scope: &SpecScope) -> usize {
        self.stores
            .get(scope)
            .map(|store| store.raw.postings.len())
            .unwrap_or(0)
    }
}

impl SpecFormat {
    /// Unified-diff views must win a match-length tie against the raw stream
    /// so a diff that appeared verbatim still obeys `DEFAULT_DIFF_MAX_SPEC`.
    fn is_better(
        self,
        candidate: (usize, usize, usize),
        incumbent: (usize, usize, usize),
        incumbent_format: Self,
    ) -> bool {
        let (match_len, draft_len, score) = candidate;
        let (old_len, old_draft_len, old_score) = incumbent;
        if match_len != old_len {
            return match_len > old_len;
        }
        if self == Self::UnifiedDiff && incumbent_format == Self::Raw {
            return true;
        }
        if incumbent_format == Self::UnifiedDiff && self == Self::Raw {
            return false;
        }
        (draft_len, score, self.is_document_view())
            > (
                old_draft_len,
                old_score,
                incumbent_format.is_document_view(),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scope(user_id: u32) -> SpecScope {
        SpecScope {
            user_id,
            model_id: 1,
            tokenizer_hash: [7; 32],
        }
    }

    #[test]
    fn commit_document_ignores_raw_format() {
        let mut spec = SuffixSpeculator::new(SpecConfig {
            capacity_tokens: 64,
            max_spec: 8,
            scan_cap: 4,
        });
        let tokens: Vec<u32> = (1..=100).collect();
        spec.commit_document(scope(1), SpecFormat::Raw, &tokens);
        assert_eq!(spec.store_count(), 0);
        assert!(spec.query(scope(1), &tokens[..16]).is_none());

        spec.commit_tokens(scope(1), &tokens[..32]);
        spec.commit_document(scope(1), SpecFormat::Raw, &tokens[50..100]);
        let plan = spec.query(scope(1), &tokens[..16]).expect("raw intact");
        assert_eq!(plan.format, SpecFormat::Raw);
        assert_eq!(plan.draft_tokens, tokens[16..24]);
    }

    #[test]
    fn commit_document_slices_oversized_input_to_trailing_capacity() {
        let mut spec = SuffixSpeculator::new(SpecConfig {
            capacity_tokens: 64,
            max_spec: 32,
            scan_cap: 8,
        });
        let tokens: Vec<u32> = (1..=10_000).collect();
        spec.commit_document(scope(1), SpecFormat::WholeFile, &tokens);
        let store = spec
            .stores
            .get(&scope(1))
            .expect("scope")
            .store(SpecFormat::WholeFile);
        assert_eq!(store.ring.len(), 64);
        assert_eq!(
            store.next_seq, 64,
            "only the trailing capacity may be inserted"
        );
        assert_eq!(store.ring.front().expect("head").token, tokens[9936]);
        assert_eq!(store.ring.back().expect("tail").token, tokens[9999]);
        assert!(
            spec.query(scope(1), &tokens[..32]).is_none(),
            "evicted early tokens must not remain searchable"
        );
        let plan = spec
            .query(scope(1), &tokens[9936..9968])
            .expect("tail retained");
        assert_eq!(plan.match_len, 32);
        assert_eq!(plan.draft_tokens, tokens[9968..10_000]);
    }
}
