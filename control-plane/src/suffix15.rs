//! Exact owner-scoped Super-Suffix store (suffix15).
//!
//! Bounded 32,768-token ring per authenticated nonzero `scope_hash`, with
//! 16/8/4-token anchor posting tiers, 32-candidate probe cap, and the exact
//! score ordering from the native `OwnerSuffixStore`. Only committed tokens are
//! appended. Queries are read-only so a rejected speculative round has zero
//! state mutation; purge zeroes and removes the owner's ring.

pub use crate::factor_spec::{
    IMAGE_TOKEN_ID as PROPOSAL_IMAGE_TOKEN, MODEL_VOCAB as PROPOSAL_VOCAB, valid_draft_token,
};

pub const PROPOSAL_MAX_DRAFTS: u32 = 512;
pub const OWNER_SUFFIX_CAP: u32 = 32_768;
pub const OWNER_SUFFIX_BUCKETS: u32 = 65_536;
pub const OWNER_SUFFIX_MAX_SCOPES: usize = 64;
pub const OWNER_SUFFIX_MAX_LCP: u32 = 64;
pub const OWNER_SUFFIX_PROBE_CAP: u32 = 32;
const OWNER_SUFFIX_CAP_MASK: u32 = OWNER_SUFFIX_CAP - 1;
const OWNER_SUFFIX_BUCKET_MASK: u32 = OWNER_SUFFIX_BUCKETS - 1;
const MAX_WRAP_GUARD: u32 = 0xFFFF_0000;

#[inline]
fn hash_mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn anchor_bucket_slice(data: &[u32], scope: u64) -> u32 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ scope;
    for &token in data {
        h ^= u64::from(token).wrapping_add(0x9e37_79b9_7f4a_7c15);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    let len = data.len() as u64;
    (hash_mix64(h ^ (len << 56)) & u64::from(OWNER_SUFFIX_BUCKET_MASK)) as u32
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Suffix15Query {
    pub drafts: Vec<u32>,
    pub lcp: u32,
    pub score: u64,
}

#[derive(Clone, Copy, Default)]
struct Candidate {
    pos: u32,
    lcp: u32,
    avail: u32,
    next_tok: u32,
}

struct ScopeRing {
    scope: u64,
    last_used: u64,
    end: u32,
    tokens: Vec<u32>,
    prev16: Vec<u32>,
    prev8: Vec<u32>,
    prev4: Vec<u32>,
    latest16: Vec<u32>,
    latest8: Vec<u32>,
    latest4: Vec<u32>,
}

impl ScopeRing {
    fn new(scope: u64, clock: u64) -> Self {
        Self {
            scope,
            last_used: clock,
            end: 0,
            tokens: vec![0; OWNER_SUFFIX_CAP as usize],
            prev16: vec![0; OWNER_SUFFIX_CAP as usize],
            prev8: vec![0; OWNER_SUFFIX_CAP as usize],
            prev4: vec![0; OWNER_SUFFIX_CAP as usize],
            latest16: vec![0; OWNER_SUFFIX_BUCKETS as usize],
            latest8: vec![0; OWNER_SUFFIX_BUCKETS as usize],
            latest4: vec![0; OWNER_SUFFIX_BUCKETS as usize],
        }
    }

    fn zero_and_clear(&mut self) {
        self.tokens.fill(0);
        self.prev16.fill(0);
        self.prev8.fill(0);
        self.prev4.fill(0);
        self.latest16.fill(0);
        self.latest8.fill(0);
        self.latest4.fill(0);
        self.scope = 0;
        self.last_used = 0;
        self.end = 0;
    }

    #[inline]
    fn head(&self) -> u32 {
        self.end.saturating_sub(OWNER_SUFFIX_CAP)
    }

    #[inline]
    fn at(&self, pos: u32) -> u32 {
        self.tokens[(pos & OWNER_SUFFIX_CAP_MASK) as usize]
    }

    fn anchor_bucket_ring(&self, end_pos: u32, len: u32) -> u32 {
        let mut h = 0xcbf2_9ce4_8422_2325u64 ^ self.scope;
        let start = end_pos - len;
        for index in 0..len {
            let token = self.at(start + index);
            h ^= u64::from(token).wrapping_add(0x9e37_79b9_7f4a_7c15);
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        (hash_mix64(h ^ (u64::from(len) << 56)) & u64::from(OWNER_SUFFIX_BUCKET_MASK)) as u32
    }

    fn append(&mut self, token: u32) {
        if !valid_draft_token(token) {
            return;
        }
        if self.end >= MAX_WRAP_GUARD {
            self.end = 0;
            self.tokens.fill(0);
            self.prev16.fill(0);
            self.prev8.fill(0);
            self.prev4.fill(0);
            self.latest16.fill(0);
            self.latest8.fill(0);
            self.latest4.fill(0);
        }
        let slot = (self.end & OWNER_SUFFIX_CAP_MASK) as usize;
        self.tokens[slot] = token;
        self.end += 1;
        let live = self.end - self.head();
        for len in [4u32, 8, 16] {
            if live < len {
                continue;
            }
            let bucket = self.anchor_bucket_ring(self.end, len) as usize;
            match len {
                4 => {
                    self.prev4[slot] = self.latest4[bucket];
                    self.latest4[bucket] = self.end;
                }
                8 => {
                    self.prev8[slot] = self.latest8[bucket];
                    self.latest8[bucket] = self.end;
                }
                _ => {
                    self.prev16[slot] = self.latest16[bucket];
                    self.latest16[bucket] = self.end;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn add_candidate(
        &self,
        first: u32,
        end: u32,
        ctx: &[u32],
        ctx_len: u32,
        min_match: u32,
        min_distance: u32,
        k_lim: u32,
        cands: &mut [Candidate; 32],
        n_cands: &mut usize,
        p: u32,
    ) {
        if p < first + min_match || p >= end {
            return;
        }
        if end - p < min_distance {
            return;
        }
        if cands[..*n_cands].iter().any(|candidate| candidate.pos == p) {
            return;
        }
        let max_back = ctx_len.min(p - first);
        let mut lcp = 0u32;
        while lcp < max_back && self.at(p - 1 - lcp) == ctx[(ctx_len - 1 - lcp) as usize] {
            lcp += 1;
        }
        if lcp < min_match {
            return;
        }
        let avail = k_lim.min(end - p);
        if avail == 0 {
            return;
        }
        let next_tok = self.at(p);
        if !valid_draft_token(next_tok) {
            return;
        }
        if *n_cands < 32 {
            cands[*n_cands] = Candidate {
                pos: p,
                lcp,
                avail,
                next_tok,
            };
            *n_cands += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn probe_tier(
        &self,
        first: u32,
        end: u32,
        ctx: &[u32],
        ctx_len: u32,
        len: u32,
        min_match: u32,
        min_distance: u32,
        k_lim: u32,
        latest: &[u32],
        prev: &[u32],
        cands: &mut [Candidate; 32],
        n_cands: &mut usize,
    ) {
        if ctx_len < len || *n_cands >= 32 {
            return;
        }
        let bucket = anchor_bucket_slice(&ctx[(ctx_len - len) as usize..], self.scope) as usize;
        let mut p = latest[bucket];
        for _ in 0..OWNER_SUFFIX_PROBE_CAP {
            if p < first + len {
                break;
            }
            self.add_candidate(
                first,
                end,
                ctx,
                ctx_len,
                min_match,
                min_distance,
                k_lim,
                cands,
                n_cands,
                p,
            );
            let next = prev[((p - 1) & OWNER_SUFFIX_CAP_MASK) as usize];
            if next >= p {
                break;
            }
            p = next;
        }
    }

    fn query(
        &self,
        tail: &[u32],
        min_match: u32,
        max_k: u32,
        min_distance: u32,
    ) -> Option<Suffix15Query> {
        if tail.is_empty() || max_k == 0 || min_match < 4 || tail.len() < min_match as usize {
            return None;
        }
        let first = self.head();
        if self.end <= first + min_match {
            return None;
        }
        let ctx_len = (tail.len() as u32).min(OWNER_SUFFIX_MAX_LCP);
        let ctx = &tail[tail.len() - ctx_len as usize..];
        let k_lim = max_k.min(PROPOSAL_MAX_DRAFTS);

        let mut cands = [Candidate::default(); 32];
        let mut n_cands = 0usize;
        self.probe_tier(
            first,
            self.end,
            ctx,
            ctx_len,
            16,
            min_match,
            min_distance,
            k_lim,
            &self.latest16,
            &self.prev16,
            &mut cands,
            &mut n_cands,
        );
        if min_match <= 15 {
            self.probe_tier(
                first,
                self.end,
                ctx,
                ctx_len,
                8,
                min_match,
                min_distance,
                k_lim,
                &self.latest8,
                &self.prev8,
                &mut cands,
                &mut n_cands,
            );
        }
        if min_match <= 7 {
            self.probe_tier(
                first,
                self.end,
                ctx,
                ctx_len,
                4,
                min_match,
                min_distance,
                k_lim,
                &self.latest4,
                &self.prev4,
                &mut cands,
                &mut n_cands,
            );
        }
        if n_cands == 0 {
            return None;
        }
        let mut best_idx = 0usize;
        let mut best_score = 0u64;
        for (index, candidate) in cands[..n_cands].iter().enumerate() {
            let mut freq = 0u64;
            for other in &cands[..n_cands] {
                if other.next_tok == candidate.next_tok {
                    freq += 1;
                }
            }
            let lcp_tier = candidate.lcp.min(16) as u64;
            let score = (lcp_tier << 40)
                | (u64::from(candidate.avail) << 28)
                | (u64::from(candidate.lcp) << 20)
                | (freq.min(16) << 14);
            if index == 0
                || score > best_score
                || (score == best_score && candidate.pos > cands[best_idx].pos)
            {
                best_score = score;
                best_idx = index;
            }
        }
        let win = cands[best_idx];
        let mut drafts = Vec::with_capacity(win.avail as usize);
        for offset in 0..win.avail {
            let token = self.at(win.pos + offset);
            if !valid_draft_token(token) {
                break;
            }
            drafts.push(token);
        }
        if drafts.is_empty() {
            return None;
        }
        Some(Suffix15Query {
            drafts,
            lcp: win.lcp,
            score: best_score,
        })
    }
}

/// Exact per-owner bounded Super-Suffix store keyed by nonzero owner scope hash.
pub struct OwnerSuffixStore {
    scopes: Vec<ScopeRing>,
    clock: u64,
    max_scopes: usize,
}

impl Default for OwnerSuffixStore {
    fn default() -> Self {
        Self::new()
    }
}

impl OwnerSuffixStore {
    pub fn new() -> Self {
        Self::with_max_scopes(OWNER_SUFFIX_MAX_SCOPES)
    }

    pub fn with_max_scopes(max_scopes: usize) -> Self {
        Self {
            scopes: Vec::new(),
            clock: 0,
            max_scopes: max_scopes.max(1),
        }
    }

    pub fn append(&mut self, scope: u64, token: u32) {
        if scope == 0 || !valid_draft_token(token) {
            return;
        }
        self.clock = self.clock.saturating_add(1);
        for index in 0..self.scopes.len() {
            if self.scopes[index].scope == scope {
                self.scopes[index].last_used = self.clock;
                self.scopes[index].append(token);
                return;
            }
        }
        if self.scopes.len() >= self.max_scopes {
            let mut victim = 0usize;
            for index in 1..self.scopes.len() {
                if self.scopes[index].last_used < self.scopes[victim].last_used {
                    victim = index;
                }
            }
            self.scopes[victim].zero_and_clear();
            self.scopes[victim] = ScopeRing::new(scope, self.clock);
            self.scopes[victim].append(token);
            return;
        }
        let mut ring = ScopeRing::new(scope, self.clock);
        ring.append(token);
        self.scopes.push(ring);
    }

    pub fn append_span(&mut self, scope: u64, tokens: &[u32]) {
        if scope == 0 || tokens.is_empty() {
            return;
        }
        for &token in tokens {
            self.append(scope, token);
        }
    }

    /// Read-only exact query. A rejected round never mutates recency or data.
    pub fn query(
        &self,
        scope: u64,
        tail: &[u32],
        min_match: u32,
        max_k: u32,
        min_distance: u32,
    ) -> Option<Suffix15Query> {
        if scope == 0 {
            return None;
        }
        self.scopes
            .iter()
            .find(|ring| ring.scope == scope)
            .and_then(|ring| ring.query(tail, min_match, max_k, min_distance))
    }

    pub fn purge(&mut self, scope: u64) -> bool {
        if scope == 0 {
            return false;
        }
        let Some(index) = self.scopes.iter().position(|ring| ring.scope == scope) else {
            return false;
        };
        let mut ring = self.scopes.remove(index);
        ring.zero_and_clear();
        true
    }

    pub fn clear_all(&mut self) {
        for ring in &mut self.scopes {
            ring.zero_and_clear();
        }
        self.scopes.clear();
        self.clock = 0;
    }

    pub fn scope_count(&self) -> usize {
        self.scopes.len()
    }

    pub fn has_scope(&self, scope: u64) -> bool {
        scope != 0 && self.scopes.iter().any(|ring| ring.scope == scope)
    }
}
