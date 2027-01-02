//! Four-tier coding proposal cascade.
//!
//! Tier 0: public DSML FactorSpec spans.
//! Tier 1: per-owner AST/LSP symbol trie (scoped + purged).
//! Tier 2: exact owner-scoped suffix15.
//! Tier 3: HaloFlash-2 deterministic path, verified in OneHot mode.
//!
//! Every tier only proposes tokens. A `CascadeOutcome` always carries a
//! non-bypassable target-verification requirement in OneHot mode; a short
//! deterministic prefix may be combined with the neural proposal, but no
//! proposal can skip verification or inject an image/out-of-vocab token.

use std::collections::HashMap;
use std::fmt;

use crate::factor_spec::{
    FactorSpecRule, IMAGE_TOKEN_ID, MAX_PROPOSAL_DRAFTS, PublicDsmlFactorCatalog, valid_draft_token,
};
use crate::suffix15::OwnerSuffixStore;
use crate::symbol_trie::{OwnerScope, SymbolEntry, SymbolTrie, SymbolTrieConfig, SymbolTrieError};

pub const HALOFLASH_MAX_SLOTS: u32 = 15;
pub const DEFAULT_SKIP_NEURAL_TOKENS: usize = 4;
pub const DEFAULT_SUFFIX_LIMIT: u32 = 128;
pub const DEFAULT_SUFFIX_MIN_MATCH: u32 = 4;
pub const DEFAULT_SUFFIX_MIN_DISTANCE: u32 = 6;
pub const DEFAULT_MAX_SCOPE_OWNERS: usize = 64;

#[derive(Clone, Debug)]
pub struct ProposalCascadeConfig {
    pub suffix_limit: u32,
    pub suffix_min_match: u32,
    pub suffix_min_distance: u32,
    pub skip_neural_tokens: usize,
    pub max_draft_tokens: usize,
    pub max_scope_owners: usize,
    pub symbol_trie: SymbolTrieConfig,
}

impl Default for ProposalCascadeConfig {
    fn default() -> Self {
        Self {
            suffix_limit: DEFAULT_SUFFIX_LIMIT,
            suffix_min_match: DEFAULT_SUFFIX_MIN_MATCH,
            suffix_min_distance: DEFAULT_SUFFIX_MIN_DISTANCE,
            skip_neural_tokens: DEFAULT_SKIP_NEURAL_TOKENS,
            max_draft_tokens: MAX_PROPOSAL_DRAFTS,
            max_scope_owners: DEFAULT_MAX_SCOPE_OWNERS,
            symbol_trie: SymbolTrieConfig::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProposalTier {
    FactorSpec = 0,
    SymbolTrie = 1,
    Suffix15 = 2,
    HaloFlash2OneHot = 3,
}

/// All accepted proposal shapes use a deterministic one-hot path. A sampled
/// path needs per-row parent-conditioned proposal laws and is intentionally not
/// representable here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyMode {
    OneHot,
}

/// Private fields make `required == false` unrepresentable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetVerification {
    required: bool,
    mode: VerifyMode,
}

impl TargetVerification {
    fn one_hot() -> Self {
        Self {
            required: true,
            mode: VerifyMode::OneHot,
        }
    }

    pub fn required(self) -> bool {
        self.required
    }

    pub fn mode(self) -> VerifyMode {
        self.mode
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HaloFlashProposal {
    tokens: Vec<u32>,
    confidence_permille: Vec<u16>,
}

impl HaloFlashProposal {
    pub fn new(tokens: Vec<u32>, confidence_permille: Vec<u16>) -> Result<Self, CascadeError> {
        if tokens.len() > HALOFLASH_MAX_SLOTS as usize {
            return Err(CascadeError::InvalidHaloDraft(
                "draft count exceeds the 15-slot HaloFlash-2 block",
            ));
        }
        if !tokens.iter().all(|token| valid_draft_token(*token)) {
            return Err(CascadeError::InvalidHaloDraft(
                "draft contains an out-of-vocab or image token",
            ));
        }
        if !confidence_permille.is_empty() && confidence_permille.len() != tokens.len() {
            return Err(CascadeError::InvalidHaloDraft(
                "confidence trajectory must be empty or match the draft count",
            ));
        }
        if confidence_permille.iter().any(|value| *value > 1000) {
            return Err(CascadeError::InvalidHaloDraft(
                "confidence permille exceeds 1000",
            ));
        }
        Ok(Self {
            tokens,
            confidence_permille,
        })
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn confidence_permille(&self) -> &[u16] {
        &self.confidence_permille
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CascadeOutcome {
    drafts: Vec<u32>,
    fixed_prefix_len: usize,
    tier: Option<ProposalTier>,
    sources: Vec<ProposalTier>,
    skip_neural_drafter: bool,
    verification: TargetVerification,
}

impl CascadeOutcome {
    fn empty() -> Self {
        Self {
            drafts: Vec::new(),
            fixed_prefix_len: 0,
            tier: None,
            sources: Vec::new(),
            skip_neural_drafter: false,
            verification: TargetVerification::one_hot(),
        }
    }

    pub fn drafts(&self) -> &[u32] {
        &self.drafts
    }

    pub fn fixed_prefix_len(&self) -> usize {
        self.fixed_prefix_len
    }

    pub fn tier(&self) -> Option<ProposalTier> {
        self.tier
    }

    pub fn sources(&self) -> &[ProposalTier] {
        &self.sources
    }

    pub fn skip_neural_drafter(&self) -> bool {
        self.skip_neural_drafter
    }

    pub fn verification(&self) -> TargetVerification {
        self.verification
    }

    pub fn requires_target_verification(&self) -> bool {
        self.verification.required()
    }

    pub fn verify_mode(&self) -> VerifyMode {
        self.verification.mode()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CascadeError {
    InvalidScope,
    ScopeConflict { scope_hash: u64 },
    TooManyScopes,
    SymbolTrie(SymbolTrieError),
    InvalidHaloDraft(&'static str),
    InvalidDraft,
}

impl fmt::Display for CascadeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidScope => write!(f, "proposal scope is missing or unregistered"),
            Self::ScopeConflict { scope_hash } => {
                write!(
                    f,
                    "scope hash {scope_hash:#x} is already bound to another owner"
                )
            }
            Self::TooManyScopes => write!(f, "proposal cascade owner-scope capacity exceeded"),
            Self::SymbolTrie(err) => write!(f, "symbol trie rejected update: {err}"),
            Self::InvalidHaloDraft(reason) => write!(f, "invalid HaloFlash-2 draft: {reason}"),
            Self::InvalidDraft => write!(f, "proposal contains an invalid token or length"),
        }
    }
}

impl std::error::Error for CascadeError {}

impl From<SymbolTrieError> for CascadeError {
    fn from(value: SymbolTrieError) -> Self {
        Self::SymbolTrie(value)
    }
}

pub struct ProposalCascade {
    config: ProposalCascadeConfig,
    public_dsml: PublicDsmlFactorCatalog,
    trie: SymbolTrie,
    suffix: OwnerSuffixStore,
    scope_owners: HashMap<u64, u32>,
}

impl ProposalCascade {
    pub fn new(config: ProposalCascadeConfig) -> Self {
        let suffix_limit = config.suffix_limit.clamp(1, MAX_PROPOSAL_DRAFTS as u32);
        let mut config = config;
        config.suffix_limit = suffix_limit;
        config.max_draft_tokens = config.max_draft_tokens.clamp(1, MAX_PROPOSAL_DRAFTS);
        config.max_scope_owners = config.max_scope_owners.max(1);
        Self {
            trie: SymbolTrie::new(config.symbol_trie.clone()),
            config,
            public_dsml: PublicDsmlFactorCatalog::new(),
            suffix: OwnerSuffixStore::new(),
            scope_owners: HashMap::new(),
        }
    }

    pub fn install_public_dsml(&mut self, catalog: PublicDsmlFactorCatalog) {
        self.public_dsml = catalog;
    }

    /// Add one caller-validated public DSML rule to this cascade catalog.
    pub fn add_public_dsml_rule(&mut self, rule: FactorSpecRule) -> Result<(), CascadeError> {
        self.public_dsml
            .push_rule(rule)
            .map_err(|_| CascadeError::InvalidDraft)
    }

    pub fn register_scope(&mut self, scope: OwnerScope) -> Result<(), CascadeError> {
        if scope.scope_hash == 0 {
            return Err(CascadeError::InvalidScope);
        }
        match self.scope_owners.get(&scope.scope_hash).copied() {
            Some(owner) if owner != scope.user_id => Err(CascadeError::ScopeConflict {
                scope_hash: scope.scope_hash,
            }),
            Some(_) => Ok(()),
            None => {
                if self.scope_owners.len() >= self.config.max_scope_owners {
                    return Err(CascadeError::TooManyScopes);
                }
                self.scope_owners.insert(scope.scope_hash, scope.user_id);
                Ok(())
            }
        }
    }

    fn bound_owner(&self, scope: OwnerScope) -> Result<u32, CascadeError> {
        if scope.scope_hash == 0 {
            return Err(CascadeError::InvalidScope);
        }
        match self.scope_owners.get(&scope.scope_hash).copied() {
            Some(owner) if owner == scope.user_id => Ok(owner),
            Some(_) => Err(CascadeError::ScopeConflict {
                scope_hash: scope.scope_hash,
            }),
            None => Err(CascadeError::InvalidScope),
        }
    }

    /// Replace one file's AST/LSP symbols for an owner scope atomically.
    pub fn set_file_symbols(
        &mut self,
        scope: OwnerScope,
        file_id: u64,
        entries: &[SymbolEntry],
    ) -> Result<usize, CascadeError> {
        let was_unbound = !self.scope_owners.contains_key(&scope.scope_hash);
        self.register_scope(scope)?;
        match self.trie.set_file_symbols(scope, file_id, entries) {
            Ok(added) => Ok(added),
            Err(err) => {
                if was_unbound {
                    self.scope_owners.remove(&scope.scope_hash);
                }
                Err(CascadeError::from(err))
            }
        }
    }

    /// Append only target-committed tokens to the exact suffix store. Image
    /// tokens reset the owner ring so anchors never span an image boundary.
    pub fn commit_tokens(&mut self, scope: OwnerScope, tokens: &[u32]) -> Result<(), CascadeError> {
        self.register_scope(scope)?;
        for &token in tokens {
            if token == IMAGE_TOKEN_ID {
                self.suffix.purge(scope.scope_hash);
            } else if valid_draft_token(token) {
                self.suffix.append(scope.scope_hash, token);
            }
        }
        Ok(())
    }

    pub fn purge_scope(&mut self, scope: OwnerScope) -> bool {
        if scope.scope_hash == 0 {
            return false;
        }
        let bound = self.scope_owners.get(&scope.scope_hash).copied();
        if bound != Some(scope.user_id) {
            return false;
        }
        self.scope_owners.remove(&scope.scope_hash);
        let suffix_removed = self.suffix.purge(scope.scope_hash);
        let trie_removed = self.trie.purge_scope(scope);
        suffix_removed || trie_removed
    }

    pub fn purge_scope_hash(&mut self, scope_hash: u64) -> usize {
        if scope_hash == 0 {
            return 0;
        }
        let removed = usize::from(self.scope_owners.remove(&scope_hash).is_some());
        let suffix_removed = usize::from(self.suffix.purge(scope_hash));
        let trie_removed = self.trie.purge_scope_hash(scope_hash);
        removed.max(suffix_removed).max(trie_removed)
    }

    pub fn purge_user(&mut self, user_id: u32) -> usize {
        let hashes: Vec<u64> = self
            .scope_owners
            .iter()
            .filter(|(_, owner)| **owner == user_id)
            .map(|(hash, _)| *hash)
            .collect();
        let mut removed = 0usize;
        for hash in hashes {
            removed += self.purge_scope_hash(hash);
        }
        removed + self.trie.purge_user(user_id)
    }

    fn finish_outcome(
        &self,
        tier: ProposalTier,
        mut fixed_prefix: Vec<u32>,
        halo_flash: Option<&HaloFlashProposal>,
        quota: usize,
    ) -> Result<CascadeOutcome, CascadeError> {
        let prefix_len = fixed_prefix.len();
        if prefix_len > quota {
            fixed_prefix.truncate(quota);
        }
        let mut drafts = fixed_prefix;
        let mut sources = vec![tier];
        let skip_neural_drafter = prefix_len >= self.config.skip_neural_tokens
            || prefix_len >= quota
            || prefix_len >= self.config.max_draft_tokens;
        if !skip_neural_drafter && let Some(halo) = halo_flash {
            let room = quota.saturating_sub(drafts.len());
            let take = halo.tokens().len().min(room);
            if take > 0 {
                drafts.extend_from_slice(&halo.tokens()[..take]);
                sources.push(ProposalTier::HaloFlash2OneHot);
            }
        }
        if drafts.len() > quota
            || drafts.len() > self.config.max_draft_tokens
            || !drafts.iter().all(|token| valid_draft_token(*token))
        {
            return Err(CascadeError::InvalidDraft);
        }
        Ok(CascadeOutcome {
            fixed_prefix_len: prefix_len.min(quota),
            drafts,
            tier: Some(tier),
            sources,
            skip_neural_drafter,
            verification: TargetVerification::one_hot(),
        })
    }

    /// Propose drafts for one committed tail. Read-only: callers commit only
    /// target-accepted tokens through [`Self::commit_tokens`] afterwards.
    pub fn propose(
        &self,
        scope: OwnerScope,
        tail: &[u32],
        quota: u32,
        halo_flash: Option<&HaloFlashProposal>,
    ) -> Result<CascadeOutcome, CascadeError> {
        self.bound_owner(scope)?;
        let quota = quota
            .min(MAX_PROPOSAL_DRAFTS as u32)
            .min(self.config.max_draft_tokens as u32) as usize;
        if quota == 0 {
            return Ok(CascadeOutcome::empty());
        }
        let boundary = tail
            .iter()
            .rposition(|token| !valid_draft_token(*token))
            .map_or(0, |index| index + 1);
        let tail = &tail[boundary..];

        if let Some(span) = self.public_dsml.match_tail(tail, quota as u32) {
            return self.finish_outcome(ProposalTier::FactorSpec, span.tokens, halo_flash, quota);
        }
        if let Some(completion) = self.trie.complete(scope, tail, quota) {
            return self.finish_outcome(
                ProposalTier::SymbolTrie,
                completion.tokens,
                halo_flash,
                quota,
            );
        }
        let suffix_limit = (quota as u32).min(self.config.suffix_limit);
        let suffix_min_match = self.config.suffix_min_match.clamp(4, 12);
        if suffix_limit > 0
            && tail.len() >= suffix_min_match as usize
            && let Some(query) = self.suffix.query(
                scope.scope_hash,
                tail,
                suffix_min_match,
                suffix_limit,
                self.config.suffix_min_distance,
            )
            && !query.drafts.is_empty()
        {
            let tokens = query.drafts[..query.drafts.len().min(quota)].to_vec();
            return self.finish_outcome(ProposalTier::Suffix15, tokens, halo_flash, quota);
        }
        if let Some(halo) = halo_flash {
            let take = halo.tokens().len().min(quota);
            if take > 0 {
                let drafts = halo.tokens()[..take].to_vec();
                if !drafts.iter().all(|token| valid_draft_token(*token)) {
                    return Err(CascadeError::InvalidDraft);
                }
                return Ok(CascadeOutcome {
                    fixed_prefix_len: 0,
                    drafts,
                    tier: Some(ProposalTier::HaloFlash2OneHot),
                    sources: vec![ProposalTier::HaloFlash2OneHot],
                    skip_neural_drafter: false,
                    verification: TargetVerification::one_hot(),
                });
            }
        }
        Ok(CascadeOutcome::empty())
    }
}

/// Convenience helper for tests/callers that want a fresh catalog from the
/// public DSML transitions and an encoder (for example the live tokenizer).
pub fn public_dsml_catalog<E>(encode: E) -> PublicDsmlFactorCatalog
where
    E: FnMut(&str) -> Option<Vec<u32>>,
{
    let mut catalog = PublicDsmlFactorCatalog::new();
    catalog.build_from_encoder(encode);
    catalog
}
