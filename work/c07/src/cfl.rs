// C07 - Committed Frontier Ledger (CFL). Standalone prototype, rustc only, no cargo.
//
// Scope: a control-plane state machine that decides, on tool return, the deepest
// page-aligned COMMITTED frontier a continuation may attach at, and refuses
// everything it cannot prove. It defers to the existing session-parking path
// whenever that path already matches, so it adds no duplicate support.
//
// It changes no weights, precision, sampling or Tool Armor behaviour, and it
// never rewrites the continuation tokens.

#![allow(dead_code)]

use std::collections::{HashMap, HashSet};

// ---------------------------------------------------------------- constants
// Mirrors reference-wave8: kWindow == HM_PAGE_TOKENS == 128 (runtime_internal.hpp:56),
// kPrefixSlots == 128 (runtime_internal.hpp:483), kPrefixTargets == 8 (runtime_internal.hpp:484),
// HM_CONTEXT_MAX (control-plane/src/ffi.rs:100).
pub const PAGE: u32 = 128;
pub const PREFIX_SLOTS: usize = 128;
pub const PREFIX_TARGETS: u32 = 8;
pub const CONTEXT_MAX: u32 = 1_048_576;
pub const IMAGE_TOKEN: u32 = 129_264;
// prefix_bytes(dfly=true) = kSpecSnapWinBytes + kSpecSnapCompBytes + kPrefixDflyBytes
// = 40*128*528 + 3*4*512*4 + (5120*2 + 3*512*4 + 3*128*512*2) = 3_137_536.
pub const PREFIX_SLOT_BYTES: u64 = 3_137_536;
pub const KV_PAGE_BYTES: u64 = 113_920;
pub const HOST_TAIL_TOKENS: u32 = 32_768;
// Ledger cost per committed page: one token-chain digest + one render-chain digest.
pub const LEDGER_PAGE_BYTES: u64 = 64;

// ---------------------------------------------------------------- SHA-256
const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    len: usize,
    total: u64,
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            len: 0,
            total: 0,
        }
    }
    pub fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.len > 0 {
            let take = (64 - self.len).min(data.len());
            self.buf[self.len..self.len + take].copy_from_slice(&data[..take]);
            self.len += take;
            data = &data[take..];
            if self.len < 64 {
                return;
            }
            let block = self.buf;
            self.compress(&block);
            self.len = 0;
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        self.buf[..data.len()].copy_from_slice(data);
        self.len = data.len();
    }
    pub fn finish(mut self) -> [u8; 32] {
        let bits = self.total.wrapping_mul(8);
        self.update(&[0x80]);
        while self.len != 56 {
            self.update(&[0x00]);
        }
        self.update(&bits.to_be_bytes());
        let mut out = [0u8; 32];
        for (i, word) in self.h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h) = (
            self.h[0], self.h[1], self.h[2], self.h[3], self.h[4], self.h[5], self.h[6], self.h[7],
        );
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
        self.h[5] = self.h[5].wrapping_add(f);
        self.h[6] = self.h[6].wrapping_add(g);
        self.h[7] = self.h[7].wrapping_add(h);
    }
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finish()
}

// Mirrors kernels/runtime/src/prefix.cpp:693-698 chain_page:
// SHA256(previous_digest || 128 little-endian token ids).
pub fn chain_page(prev: &[u8; 32], page: &[u32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(prev);
    for token in page {
        h.update(&token.to_le_bytes());
    }
    h.finish()
}

// Same chaining shape, over the rendered bytes of one page.
pub fn chain_bytes(prev: &[u8; 32], bytes: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(prev);
    h.update(bytes);
    h.finish()
}

// ---------------------------------------------------------------- tokenizer
// Deliberately non-canonical: two native id sequences can render to the same
// bytes, and encode(render(ids)) need not equal ids.
pub const TOK_TURN: u32 = 256;
pub const TOK_TOOL: u32 = 257;
pub const TOK_DBLSPACE: u32 = 258;

pub fn piece(token: u32) -> Vec<u8> {
    match token {
        TOK_TURN => b"<|turn|>".to_vec(),
        TOK_TOOL => b"<|tool|>".to_vec(),
        TOK_DBLSPACE => b"  ".to_vec(),
        t if t < 256 => vec![t as u8],
        _ => b"?".to_vec(),
    }
}

// Engine-side detokenizer (what the runtime emits).
pub fn render_engine(tokens: &[u32]) -> Vec<u8> {
    tokens.iter().flat_map(|&t| piece(t)).collect()
}

// API-side renderer. Under skew it drops the special markers, modelling an API
// path that strips them, or an engine in text_mode that omits text.
pub fn render_client(tokens: &[u32], skew: bool) -> Vec<u8> {
    tokens
        .iter()
        .filter(|&&t| !(skew && (t == TOK_TURN || t == TOK_TOOL)))
        .flat_map(|&t| piece(t))
        .collect()
}

// Greedy encoder: merges the two markers and double spaces.
pub fn encode(bytes: &[u8]) -> Vec<u32> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"<|turn|>") {
            out.push(TOK_TURN);
            i += 8;
        } else if bytes[i..].starts_with(b"<|tool|>") {
            out.push(TOK_TOOL);
            i += 8;
        } else if bytes[i..].starts_with(b"  ") {
            out.push(TOK_DBLSPACE);
            i += 2;
        } else {
            out.push(bytes[i] as u32);
            i += 1;
        }
    }
    out
}

// ---------------------------------------------------------------- engine model
#[derive(Clone, Debug)]
pub struct Seq {
    pub scope: u64,
    pub processed: u32,
    pub history_end: u32,
    pub emitted: u32,
    pub published: u32,
    pub tokens: Vec<u32>,
    pub chain: [u8; 32],
    pub prefix_end: u32,
    pub cuts: Vec<u32>,
    pub captures: u32,
    pub cancelled: bool,
}

#[derive(Clone, Debug)]
pub struct Cp {
    pub scope: u64,
    pub digest: [u8; 32],
    pub pages: u32,
    pub token_end: u32,
}

pub struct Model {
    pub seqs: HashMap<u32, Seq>,
    pub cps: Vec<Cp>,
    pub next_seq: u32,
    // false = reference-wave8 today (capture only inside prefill);
    // true  = the minimal engine contract this ledger needs.
    pub decode_capture: bool,
    pub refused_captures: u32,
}

impl Model {
    pub fn new(decode_capture: bool) -> Self {
        Self {
            seqs: HashMap::new(),
            cps: Vec::new(),
            next_seq: 1,
            decode_capture,
            refused_captures: 0,
        }
    }

    // Mirrors prefix.cpp:700-716 find_prefix. Always leaves a tail token.
    pub fn find_prefix(&self, scope: u64, tokens: &[u32]) -> u32 {
        let longest = self
            .cps
            .iter()
            .filter(|c| c.scope == scope)
            .map(|c| c.pages)
            .max()
            .unwrap_or(0);
        let mut key = [0u8; 32];
        let mut best = 0u32;
        let mut n = 1u32;
        while n <= longest && (n as usize) * (PAGE as usize) < tokens.len() {
            let start = (n as usize - 1) * PAGE as usize;
            key = chain_page(&key, &tokens[start..start + PAGE as usize]);
            if self
                .cps
                .iter()
                .any(|c| c.scope == scope && c.pages == n && c.digest == key)
            {
                best = n * PAGE;
            }
            n += 1;
        }
        best
    }

    pub fn open(&mut self, scope: u64) -> u32 {
        let id = self.next_seq;
        self.next_seq += 1;
        self.seqs.insert(
            id,
            Seq {
                scope,
                processed: 0,
                history_end: 0,
                emitted: 0,
                published: 0,
                tokens: Vec::new(),
                chain: [0u8; 32],
                prefix_end: 0,
                cuts: Vec::new(),
                captures: 0,
                cancelled: false,
            },
        );
        id
    }

    // Open a fresh sequence attached at the deepest matching checkpoint.
    pub fn open_attached(&mut self, scope: u64, tokens: &[u32]) -> (u32, u32) {
        let matched = self.find_prefix(scope, tokens);
        let id = self.open(scope);
        let s = self.seqs.get_mut(&id).expect("seq");
        s.tokens = tokens[..matched as usize].to_vec();
        s.processed = matched;
        s.history_end = matched;
        s.published = matched;
        s.emitted = matched;
        let mut chain = [0u8; 32];
        let mut n = 1usize;
        while n * (PAGE as usize) <= matched as usize {
            chain = chain_page(
                &chain,
                &s.tokens[(n - 1) * PAGE as usize..n * PAGE as usize],
            );
            n += 1;
        }
        s.chain = chain;
        (id, matched)
    }

    fn try_capture(&mut self, seq_id: u32, end: u32) {
        let (scope, chain, captures, cancelled) = match self.seqs.get(&seq_id) {
            Some(s) => (s.scope, s.chain, s.captures, s.cancelled),
            None => return,
        };
        if cancelled || captures >= PREFIX_TARGETS || self.cps.len() >= PREFIX_SLOTS {
            self.refused_captures += 1;
            return;
        }
        if self
            .cps
            .iter()
            .any(|c| c.scope == scope && c.pages == end / PAGE && c.digest == chain)
        {
            return;
        }
        self.cps.push(Cp { scope, digest: chain, pages: end / PAGE, token_end: end });
        if let Some(s) = self.seqs.get_mut(&seq_id) {
            s.captures += 1;
        }
    }

    // Prefill: captures at page-aligned targets only, like forward.cpp:2798-2819.
    // reference-wave8 chains the page digest only up to prefix_end. The proposed
    // contract chains every page so a decode-time capture can continue the chain.
    pub fn prefill(&mut self, seq_id: u32, tokens: &[u32]) {
        let chain_all = self.decode_capture;
        let mut wanted: Vec<u32> = Vec::new();
        {
            let s = self.seqs.get_mut(&seq_id).expect("seq");
            for &token in tokens {
                s.tokens.push(token);
                s.history_end += 1;
                s.processed += 1;
                s.published += 1;
                s.emitted += 1;
                let end = s.history_end;
                if end % PAGE != 0 || !(chain_all || end <= s.prefix_end) {
                    continue;
                }
                let start = (end - PAGE) as usize;
                let page: Vec<u32> = s.tokens[start..end as usize].to_vec();
                s.chain = chain_page(&s.chain, &page);
                if end == s.prefix_end || s.cuts.contains(&end) {
                    wanted.push(end);
                }
            }
        }
        for end in wanted {
            self.try_capture(seq_id, end);
        }
    }

    // One decode step: the pending token enters KV, then a new token is emitted.
    // publish == false models a non-published token.
    pub fn decode(&mut self, seq_id: u32, token: u32, publish: bool) {
        let mut capture_at: Option<u32> = None;
        {
            let decode_capture = self.decode_capture;
            let s = self.seqs.get_mut(&seq_id).expect("seq");
            if s.history_end > s.processed {
                s.processed += 1;
            }
            // Capture only at a COMMITTED boundary: every row in KV and published.
            if decode_capture
                && s.processed > 0
                && s.processed % PAGE == 0
                && s.processed == s.history_end
                && s.processed <= s.published
            {
                capture_at = Some(s.processed);
            }
            s.tokens.push(token);
            s.history_end += 1;
            s.emitted += 1;
            if publish {
                s.published += 1;
            }
            if s.history_end % PAGE == 0 && decode_capture {
                let start = (s.history_end - PAGE) as usize;
                let page: Vec<u32> = s.tokens[start..s.history_end as usize].to_vec();
                s.chain = chain_page(&s.chain, &page);
            }
        }
        if let Some(end) = capture_at {
            self.try_capture(seq_id, end);
        }
    }

    pub fn cancel(&mut self, seq_id: u32) {
        if let Some(s) = self.seqs.get_mut(&seq_id) {
            s.cancelled = true;
        }
    }

    // Mirrors hm_runtime_parked_state_t.
    pub fn parked_state(&self, seq_id: u32) -> (u32, u32, u32) {
        let s = &self.seqs[&seq_id];
        (s.processed, s.history_end, s.emitted)
    }
}

// ---------------------------------------------------------------- policy
#[derive(Clone, Copy, Debug)]
pub struct Policy {
    pub require_token_exact: bool,
    pub require_render_equal: bool,
    pub require_generation: bool,
    pub require_owner: bool,
    pub require_armor: bool,
    pub require_committed: bool,
    pub cap_by_published: bool,
    pub cap_by_processed: bool,
    pub leave_tail_token: bool,
    pub expire_held: bool,
    pub revive_dead: bool,
    pub revoke_reversible: bool,
    pub allow_images: bool,
}

impl Policy {
    pub fn strict() -> Self {
        Self {
            require_token_exact: true,
            require_render_equal: true,
            require_generation: true,
            require_owner: true,
            require_armor: true,
            require_committed: true,
            cap_by_published: true,
            cap_by_processed: true,
            leave_tail_token: true,
            expire_held: false,
            revive_dead: false,
            revoke_reversible: false,
            allow_images: false,
        }
    }
}

pub fn mutations() -> Vec<(&'static str, Policy)> {
    let base = Policy::strict();
    let mut out = Vec::new();
    let mut add = |name: &'static str, f: fn(&mut Policy)| {
        let mut p = base;
        f(&mut p);
        out.push((name, p));
    };
    add("token_exact_off", |p| p.require_token_exact = false);
    add("render_equal_off", |p| p.require_render_equal = false);
    add("generation_off", |p| p.require_generation = false);
    add("owner_off", |p| p.require_owner = false);
    add("armor_off", |p| p.require_armor = false);
    add("committed_off", |p| p.require_committed = false);
    add("cap_published_off", |p| p.cap_by_published = false);
    add("cap_processed_off", |p| p.cap_by_processed = false);
    add("tail_token_off", |p| p.leave_tail_token = false);
    add("expire_held_on", |p| p.expire_held = true);
    add("revive_dead_on", |p| p.revive_dead = true);
    add("revoke_reversible_on", |p| p.revoke_reversible = true);
    add("allow_images_on", |p| p.allow_images = true);
    out
}

// ---------------------------------------------------------------- ledger
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct OwnerKey {
    pub user_id: u32,
    pub key_id: u64,
    pub scope: u64,
    pub tokenizer: u32,
    pub conv: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Death {
    Cancelled,
    Purged,
    Expired,
    Revoked,
    Superseded,
    ArmorDenied,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum State {
    Building,
    Committed,
    Held,
    Dead(Death),
}

#[derive(Clone, Debug)]
pub struct Record {
    pub owner: OwnerKey,
    pub state: State,
    pub gen: u64,
    pub buf: Vec<u32>,
    pub tok_chain: Vec<[u8; 32]>,
    pub ren_chain: Vec<[u8; 32]>,
    pub frontier: u32,
    pub processed: u32,
    pub published: u32,
    pub emitted: u32,
    pub images: u32,
    pub armor: bool,
    pub last_used: u64,
    pub hold: Option<u64>,
    pub revoked: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Req {
    pub owner: OwnerKey,
    pub scope: u64,
    pub tokenizer: u32,
    pub armor: bool,
    pub images: u32,
    pub skew: bool,
    pub gen: u64,
    pub parked_hit: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttachPlan {
    pub attach_at: u32,
    pub tail_tokens: u32,
    pub gen: u64,
}

fn bump(map: &mut HashMap<&'static str, u32>, why: &'static str) {
    *map.entry(why).or_insert(0) += 1;
}

pub struct Ledger {
    pub policy: Policy,
    pub records: HashMap<OwnerKey, Record>,
    pub revoked_keys: HashSet<u64>,
    next_hold: u64,
    pub ttl: u64,
    pub refusals: HashMap<&'static str, u32>,
}

impl Ledger {
    pub fn new(policy: Policy, ttl: u64) -> Self {
        Self {
            policy,
            records: HashMap::new(),
            revoked_keys: HashSet::new(),
            next_hold: 1,
            ttl,
            refusals: HashMap::new(),
        }
    }

    pub fn begin(&mut self, owner: OwnerKey, armor: bool, images: u32, now: u64) -> bool {
        let policy = self.policy;
        // A revoked key must never obtain a frontier again, with or without a
        // surviving record.
        if !policy.revoke_reversible && self.revoked_keys.contains(&owner.key_id) {
            bump(&mut self.refusals, "begin_on_revoked");
            return false;
        }
        let gen = match self.records.get(&owner) {
            Some(r) => {
                if r.state == State::Held {
                    // A frontier under hold must not be replaced by a new turn.
                    bump(&mut self.refusals, "begin_on_held");
                    return false;
                }
                r.gen + 1
            }
            None => 1,
        };
        self.records.insert(
            owner,
            Record {
                owner,
                state: State::Building,
                gen,
                buf: Vec::new(),
                tok_chain: Vec::new(),
                ren_chain: Vec::new(),
                frontier: 0,
                processed: 0,
                published: 0,
                emitted: 0,
                images,
                armor,
                last_used: now,
                hold: None,
                revoked: false,
            },
        );
        true
    }

    // Native token ids, in order. Chains a page whenever one completes.
    pub fn note(&mut self, owner: OwnerKey, tokens: &[u32]) {
        let Some(r) = self.records.get_mut(&owner) else { return };
        if r.state != State::Building {
            return;
        }
        r.buf.extend_from_slice(tokens);
        while r.buf.len() >= PAGE as usize {
            let page: Vec<u32> = r.buf.drain(..PAGE as usize).collect();
            let prev_tok = r.tok_chain.last().copied().unwrap_or([0u8; 32]);
            let prev_ren = r.ren_chain.last().copied().unwrap_or([0u8; 32]);
            r.tok_chain.push(chain_page(&prev_tok, &page));
            r.ren_chain.push(chain_bytes(&prev_ren, &render_engine(&page)));
        }
    }

    // Turn ends. The committed frontier is page-aligned and capped by both the
    // KV row count and the published token count.
    pub fn seal(&mut self, owner: OwnerKey, processed: u32, published: u32, emitted: u32, now: u64) -> u32 {
        let policy = self.policy;
        let Some(r) = self.records.get_mut(&owner) else { return 0 };
        if r.state != State::Building {
            return r.frontier;
        }
        r.processed = processed;
        r.published = published;
        r.emitted = emitted;
        let mut cap = r.tok_chain.len() as u32 * PAGE;
        if policy.cap_by_processed {
            cap = cap.min(processed / PAGE * PAGE);
        }
        if policy.cap_by_published {
            cap = cap.min(published / PAGE * PAGE);
        }
        cap = cap.min(CONTEXT_MAX / PAGE * PAGE);
        let keep = (cap / PAGE) as usize;
        r.tok_chain.truncate(keep);
        r.ren_chain.truncate(keep);
        r.frontier = cap;
        r.state = State::Committed;
        r.last_used = now;
        r.gen += 1;
        cap
    }

    pub fn hold(&mut self, req: &Req, cont: &[u32], now: u64) -> Option<AttachPlan> {
        let policy = self.policy;
        if req.parked_hit {
            // Existing session parking already matches: do not duplicate it.
            return None;
        }
        let owner = req.owner;
        let refusals = &mut self.refusals;
        let Some(r) = self.records.get(&owner) else {
            bump(refusals, "no_record");
            return None;
        };
        if matches!(r.state, State::Dead(_)) && !policy.revive_dead {
            bump(refusals, "dead");
            return None;
        }
        if r.revoked && !policy.revoke_reversible {
            bump(refusals, "revoked");
            return None;
        }
        if policy.require_owner
            && (req.scope != r.owner.scope || req.tokenizer != r.owner.tokenizer)
        {
            bump(refusals, "owner_mismatch");
            return None;
        }
        if policy.require_generation && req.gen != r.gen {
            bump(refusals, "stale_generation");
            return None;
        }
        if policy.require_committed && r.state != State::Committed {
            bump(refusals, "not_committed");
            return None;
        }
        if policy.require_armor && r.armor != req.armor {
            bump(refusals, "armor_mismatch");
            return None;
        }
        if !policy.allow_images
            && (r.images > 0 || req.images > 0 || cont.contains(&IMAGE_TOKEN))
        {
            bump(refusals, "images");
            return None;
        }
        let f = r.frontier;
        if f == 0 {
            bump(refusals, "empty_frontier");
            return None;
        }
        if policy.leave_tail_token && f as usize >= cont.len() {
            bump(refusals, "no_tail_token");
            return None;
        }
        let pages = (f / PAGE) as usize;
        if r.tok_chain.len() < pages || r.ren_chain.len() < pages {
            bump(refusals, "chain_short");
            return None;
        }
        let mut tok = [0u8; 32];
        let mut ren = [0u8; 32];
        for n in 0..pages {
            let page = &cont[n * PAGE as usize..(n + 1) * PAGE as usize];
            tok = chain_page(&tok, page);
            ren = chain_bytes(&ren, &render_client(page, req.skew));
        }
        if policy.require_token_exact && tok != r.tok_chain[pages - 1] {
            bump(refusals, "token_mismatch");
            return None;
        }
        if policy.require_render_equal && ren != r.ren_chain[pages - 1] {
            bump(refusals, "render_mismatch");
            return None;
        }
        let hold = self.next_hold;
        self.next_hold += 1;
        let r = self.records.get_mut(&owner).expect("record");
        r.state = State::Held;
        r.hold = Some(hold);
        r.last_used = now;
        Some(AttachPlan { attach_at: f, tail_tokens: cont.len() as u32 - f, gen: r.gen })
    }

    pub fn release(&mut self, owner: OwnerKey, hold: u64, now: u64) -> bool {
        let Some(r) = self.records.get_mut(&owner) else { return false };
        if r.hold != Some(hold) || r.state != State::Held {
            return false;
        }
        r.hold = None;
        r.state = State::Committed;
        r.last_used = now;
        true
    }

    fn kill(&mut self, owner: OwnerKey, death: Death, now: u64) {
        if let Some(r) = self.records.get_mut(&owner) {
            if let State::Dead(_) = r.state {
                return;
            }
            r.state = State::Dead(death);
            r.hold = None;
            r.gen += 1;
            r.last_used = now;
            if !self.policy.revive_dead {
                // Scrub every trace of the dead frontier.
                r.tok_chain.clear();
                r.ren_chain.clear();
                r.buf.clear();
                r.frontier = 0;
            }
        }
    }

    pub fn cancel(&mut self, owner: OwnerKey, now: u64) {
        self.kill(owner, Death::Cancelled, now);
    }

    pub fn armor_denied(&mut self, owner: OwnerKey, now: u64) {
        self.kill(owner, Death::ArmorDenied, now);
    }

    pub fn purge(&mut self, user_id: u32, now: u64) -> usize {
        let keys: Vec<OwnerKey> =
            self.records.keys().filter(|k| k.user_id == user_id).copied().collect();
        let mut n = 0;
        for k in keys {
            if !matches!(self.records.get(&k).map(|r| r.state), Some(State::Dead(_))) {
                n += 1;
            }
            self.kill(k, Death::Purged, now);
        }
        n
    }

    pub fn revoke(&mut self, key_id: u64, now: u64) -> usize {
        self.revoked_keys.insert(key_id);
        let keys: Vec<OwnerKey> =
            self.records.keys().filter(|k| k.key_id == key_id).copied().collect();
        let n = keys.len();
        for k in keys {
            if let Some(r) = self.records.get_mut(&k) {
                r.revoked = true;
            }
            self.kill(k, Death::Revoked, now);
        }
        n
    }

    pub fn expire(&mut self, now: u64) -> usize {
        let ttl = self.ttl;
        let policy = self.policy;
        let keys: Vec<OwnerKey> = self
            .records
            .iter()
            .filter(|(_, r)| {
                !matches!(r.state, State::Dead(_))
                    && now.saturating_sub(r.last_used) >= ttl
                    && (policy.expire_held || r.state != State::Held)
            })
            .map(|(k, _)| *k)
            .collect();
        let n = keys.len();
        for k in keys {
            self.kill(k, Death::Expired, now);
        }
        n
    }

    pub fn supersede(&mut self, owner: OwnerKey, now: u64) -> bool {
        if matches!(self.records.get(&owner).map(|r| r.state), Some(State::Dead(_)))
            && !self.policy.revive_dead
        {
            return false;
        }
        self.kill(owner, Death::Superseded, now);
        true
    }

    pub fn retained_bytes(&self) -> u64 {
        self.records
            .values()
            .filter(|r| !matches!(r.state, State::Dead(_)))
            .map(|r| r.tok_chain.len() as u64 * LEDGER_PAGE_BYTES)
            .sum()
    }

    pub fn engine_slot_bytes(&self) -> u64 {
        self.records
            .values()
            .filter(|r| !matches!(r.state, State::Dead(_)) && r.frontier > 0)
            .count() as u64
            * PREFIX_SLOT_BYTES
    }

    pub fn host_checkpoint_bytes(&self) -> u64 {
        self.records
            .values()
            .filter(|r| !matches!(r.state, State::Dead(_)) && r.frontier > 0)
            .map(|r| {
                let tail = r.frontier.min(HOST_TAIL_TOKENS) as u64 * 4;
                let pages = r.frontier as u64 / PAGE as u64 * 4;
                tail + pages
            })
            .sum()
    }
}

// ---------------------------------------------------------------- existing parking
// The path C07 must not duplicate: a live parked sequence whose exact
// whole-prefix comparison matches. Modelled only as a predicate.
pub struct Parked {
    pub owner: OwnerKey,
    pub total_len: u32,
    pub tokens: Vec<u32>,
    pub armor: bool,
}

impl Parked {
    pub fn matches(&self, owner: OwnerKey, cont: &[u32], armor: bool) -> bool {
        self.owner == owner
            && self.armor == armor
            && (self.total_len as usize) < cont.len()
            && cont[..self.total_len as usize] == self.tokens[..]
    }
}

// ---------------------------------------------------------------- oracle
#[derive(Default)]
pub struct Oracle {
    pub violations: Vec<String>,
}

impl Oracle {
    pub fn check(&mut self, ok: bool, what: &str) {
        if !ok {
            self.violations.push(what.to_owned());
        }
    }

    pub fn audit(&mut self, ledger: &Ledger) {
        for (key, r) in &ledger.records {
            if ledger.revoked_keys.contains(&key.key_id) {
                self.check(matches!(r.state, State::Dead(_)), "live_record_for_revoked_key");
                continue;
            }
            if let State::Dead(_) = r.state {
                self.check(
                    r.tok_chain.is_empty()
                        && r.ren_chain.is_empty()
                        && r.buf.is_empty()
                        && r.frontier == 0,
                    "residue_after_death",
                );
                continue;
            }
            self.check(r.frontier % PAGE == 0, "frontier_not_page_aligned");
            self.check(r.frontier <= r.processed / PAGE * PAGE, "frontier_above_processed");
            self.check(r.frontier <= r.published / PAGE * PAGE, "frontier_above_published");
            self.check(r.tok_chain.len() as u32 * PAGE == r.frontier, "token_chain_length");
            self.check(r.ren_chain.len() as u32 * PAGE == r.frontier, "render_chain_length");
            self.check(!(r.hold.is_some() && r.state != State::Held), "hold_without_held_state");
            if ledger.revoked_keys.contains(&key.key_id) {
                self.check(r.revoked, "live_record_for_revoked_key");
            }
        }
    }
}

// ---------------------------------------------------------------- PRNG
pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    pub fn below(&mut self, n: u64) -> u64 {
        if n == 0 {
            0
        } else {
            self.next() % n
        }
    }
}
