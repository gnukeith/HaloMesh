//! Per-owner AST/LSP symbol trie for deterministic coding completions.
//!
//! The trie only stores identifiers or completion labels explicitly supplied
//! for an owner's opened files. It never invents file content, never shares a
//! scope across owners, and never mutates on read. Every scope is bounded in
//! scope count, symbol count, and token length, and can be purged atomically by
//! owner or by authenticated `scope_hash`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

use crate::factor_spec::valid_draft_token;

pub const DEFAULT_MAX_SCOPES: usize = 256;
pub const DEFAULT_MAX_SYMBOLS_PER_SCOPE: usize = 4096;
pub const DEFAULT_MAX_SYMBOL_TOKENS: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct OwnerScope {
    pub user_id: u32,
    pub scope_hash: u64,
}

impl OwnerScope {
    /// Owner scopes require an authenticated nonzero hash. Scope zero never
    /// shares state across sequences.
    pub fn new(user_id: u32, scope_hash: u64) -> Option<Self> {
        (scope_hash != 0).then_some(Self {
            user_id,
            scope_hash,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SymbolSource {
    AstIdentifier,
    LspCompletion,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymbolEntry {
    pub file_id: u64,
    pub tokens: Vec<u32>,
    pub source: SymbolSource,
    pub priority: u16,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymbolCompletion {
    pub tokens: Vec<u32>,
    pub file_id: u64,
    pub matched_tokens: usize,
    pub source: SymbolSource,
    pub priority: u16,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymbolTrieConfig {
    pub max_scopes: usize,
    pub max_symbols_per_scope: usize,
    pub max_symbol_tokens: usize,
}

impl Default for SymbolTrieConfig {
    fn default() -> Self {
        Self {
            max_scopes: DEFAULT_MAX_SCOPES,
            max_symbols_per_scope: DEFAULT_MAX_SYMBOLS_PER_SCOPE,
            max_symbol_tokens: DEFAULT_MAX_SYMBOL_TOKENS,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SymbolTrieError {
    ZeroScopeHash,
    InvalidTokens,
    InvalidShape,
    TooManyScopes,
    TooManySymbols,
}

impl fmt::Display for SymbolTrieError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroScopeHash => write!(f, "owner scope hash must be nonzero"),
            Self::InvalidTokens => write!(f, "symbol contains an out-of-vocab or image token"),
            Self::InvalidShape => write!(f, "symbol token sequence is empty or too long"),
            Self::TooManyScopes => write!(f, "symbol trie scope capacity exceeded"),
            Self::TooManySymbols => write!(f, "symbol trie symbol capacity exceeded"),
        }
    }
}

impl std::error::Error for SymbolTrieError {}

#[derive(Clone, Debug, Default)]
struct TrieNode {
    children: BTreeMap<u32, usize>,
    terminal: Vec<usize>,
}

#[derive(Clone, Debug, Default)]
struct SymbolScopeStore {
    entries: Vec<SymbolEntry>,
    nodes: Vec<TrieNode>,
}

impl SymbolScopeStore {
    fn rebuild(entries: Vec<SymbolEntry>) -> Self {
        let mut nodes = vec![TrieNode::default()];
        for (entry_index, entry) in entries.iter().enumerate() {
            let mut node = 0usize;
            for &token in &entry.tokens {
                let next = match nodes[node].children.get(&token).copied() {
                    Some(next) => next,
                    None => {
                        let next = nodes.len();
                        nodes.push(TrieNode::default());
                        nodes[node].children.insert(token, next);
                        next
                    }
                };
                node = next;
            }
            nodes[node].terminal.push(entry_index);
        }
        Self { entries, nodes }
    }

    fn complete(
        &self,
        tail: &[u32],
        max_symbol_tokens: usize,
        limit: usize,
    ) -> Option<SymbolCompletion> {
        if tail.is_empty() || limit == 0 || self.entries.is_empty() {
            return None;
        }
        let start = tail
            .iter()
            .rposition(|token| !valid_draft_token(*token))
            .map_or(0, |index| index + 1);
        let search = &tail[start..];
        if search.is_empty() {
            return None;
        }
        let max_len = search.len().min(max_symbol_tokens.max(1));
        for len in (1..=max_len).rev() {
            let suffix = &search[search.len() - len..];
            let mut node = 0usize;
            let mut matched = true;
            for &token in suffix {
                match self.nodes[node].children.get(&token).copied() {
                    Some(next) => node = next,
                    None => {
                        matched = false;
                        break;
                    }
                }
            }
            if !matched {
                continue;
            }
            let mut best: Option<(usize, &SymbolEntry)> = None;
            let mut stack = vec![node];
            while let Some(current) = stack.pop() {
                for entry_index in &self.nodes[current].terminal {
                    let entry = &self.entries[*entry_index];
                    if entry.tokens.len() <= len {
                        continue;
                    }
                    let better = match best {
                        None => true,
                        Some((_, old)) => {
                            entry.priority > old.priority
                                || (entry.priority == old.priority
                                    && (entry.tokens.len() < old.tokens.len()
                                        || (entry.tokens.len() == old.tokens.len()
                                            && (entry.tokens[len..] < old.tokens[len..]
                                                || (entry.tokens[len..] == old.tokens[len..]
                                                    && entry.file_id < old.file_id)))))
                        }
                    };
                    if better {
                        best = Some((*entry_index, entry));
                    }
                }
                for child in self.nodes[current].children.values() {
                    stack.push(*child);
                }
            }
            let Some((_, entry)) = best else {
                continue;
            };
            let continuation = &entry.tokens[len..];
            let take = continuation.len().min(limit);
            if take == 0 {
                continue;
            }
            return Some(SymbolCompletion {
                tokens: continuation[..take].to_vec(),
                file_id: entry.file_id,
                matched_tokens: len,
                source: entry.source,
                priority: entry.priority,
            });
        }
        None
    }
}

#[derive(Clone, Debug)]
pub struct SymbolTrie {
    config: SymbolTrieConfig,
    scopes: HashMap<OwnerScope, SymbolScopeStore>,
}

impl SymbolTrie {
    pub fn new(config: SymbolTrieConfig) -> Self {
        Self {
            config: SymbolTrieConfig {
                max_scopes: config.max_scopes.max(1),
                max_symbols_per_scope: config.max_symbols_per_scope.max(1),
                max_symbol_tokens: config.max_symbol_tokens.max(1),
            },
            scopes: HashMap::new(),
        }
    }

    fn validate_entries(
        &self,
        entries: &[SymbolEntry],
    ) -> Result<Vec<SymbolEntry>, SymbolTrieError> {
        let mut out = Vec::with_capacity(entries.len());
        let mut seen: HashSet<Vec<u32>> = HashSet::new();
        for entry in entries {
            if entry.tokens.is_empty() || entry.tokens.len() > self.config.max_symbol_tokens {
                return Err(SymbolTrieError::InvalidShape);
            }
            if !entry.tokens.iter().all(|token| valid_draft_token(*token)) {
                return Err(SymbolTrieError::InvalidTokens);
            }
            if !seen.insert(entry.tokens.clone()) {
                continue;
            }
            out.push(entry.clone());
        }
        Ok(out)
    }

    /// Atomically replace all symbols known for one file inside one owner
    /// scope. Any capacity or shape failure leaves the previous trie intact.
    pub fn set_file_symbols(
        &mut self,
        scope: OwnerScope,
        file_id: u64,
        entries: &[SymbolEntry],
    ) -> Result<usize, SymbolTrieError> {
        if scope.scope_hash == 0 {
            return Err(SymbolTrieError::ZeroScopeHash);
        }
        let new_entries = self.validate_entries(entries)?;
        if !self.scopes.contains_key(&scope) && self.scopes.len() >= self.config.max_scopes {
            return Err(SymbolTrieError::TooManyScopes);
        }
        let mut combined = self
            .scopes
            .get(&scope)
            .map(|store| {
                store
                    .entries
                    .iter()
                    .filter(|entry| entry.file_id != file_id)
                    .cloned()
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        if combined.len().saturating_add(new_entries.len()) > self.config.max_symbols_per_scope {
            return Err(SymbolTrieError::TooManySymbols);
        }
        let added = new_entries.len();
        combined.extend(new_entries);
        self.scopes
            .insert(scope, SymbolScopeStore::rebuild(combined));
        Ok(added)
    }

    /// Deterministic exact-prefix completion. Read-only: repeated calls and
    /// rollback never change the trie.
    pub fn complete(
        &self,
        scope: OwnerScope,
        tail: &[u32],
        limit: usize,
    ) -> Option<SymbolCompletion> {
        if scope.scope_hash == 0 || limit == 0 {
            return None;
        }
        let store = self.scopes.get(&scope)?;
        store.complete(tail, self.config.max_symbol_tokens, limit)
    }

    pub fn purge_scope(&mut self, scope: OwnerScope) -> bool {
        self.scopes.remove(&scope).is_some()
    }

    pub fn purge_scope_hash(&mut self, scope_hash: u64) -> usize {
        if scope_hash == 0 {
            return 0;
        }
        let before = self.scopes.len();
        self.scopes
            .retain(|scope, _| scope.scope_hash != scope_hash);
        before.saturating_sub(self.scopes.len())
    }

    pub fn purge_user(&mut self, user_id: u32) -> usize {
        let before = self.scopes.len();
        self.scopes.retain(|scope, _| scope.user_id != user_id);
        before.saturating_sub(self.scopes.len())
    }
}
