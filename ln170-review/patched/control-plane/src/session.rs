//! Tenant-scoped session identifiers and rolling BLAKE3 state hashes.
//!
//! Session keys are deliberately derived from the authenticated principal and
//! model/tokenizer identity, never from a request-supplied `requested_user_id`.

use std::time::Duration;

pub const SESSION_HEADER: &str = "x-halomesh-session-id";
pub const SESSION_ID_BYTES: usize = 16;
const SESSION_DOMAIN: &[u8] = b"hm-session-v1";

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct SessionKey {
    pub user_id: u32,
    pub model_id: u64,
    pub tokenizer: [u8; 32],
    pub session_id: [u8; SESSION_ID_BYTES],
}

impl SessionKey {
    pub fn new(
        user_id: u32,
        model_id: u64,
        tokenizer: [u8; 32],
        session_id: [u8; SESSION_ID_BYTES],
    ) -> Self {
        Self {
            user_id,
            model_id,
            tokenizer,
            session_id,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SessionRequest {
    pub key: SessionKey,
    pub park_on_finish: bool,
}

/// Parse a strict 32-character hexadecimal session identifier.
pub fn parse_session_id(raw: &str) -> Option<[u8; SESSION_ID_BYTES]> {
    if raw.len() != SESSION_ID_BYTES * 2 {
        return None;
    }
    let bytes = raw.as_bytes();
    let mut out = [0u8; SESSION_ID_BYTES];
    for (index, chunk) in bytes.as_chunks::<2>().0.iter().enumerate() {
        let hi = hex_nibble(chunk[0])?;
        let lo = hex_nibble(chunk[1])?;
        out[index] = (hi << 4) | lo;
    }
    Some(out)
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Rolling BLAKE3 chain over committed tokens for one tenant/model scope.
pub struct SessionHasher {
    hasher: blake3::Hasher,
    len: u64,
}

impl SessionHasher {
    pub fn new(scope_hash: u64) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(SESSION_DOMAIN);
        hasher.update(&scope_hash.to_le_bytes());
        Self { hasher, len: 0 }
    }

    pub fn extend(&mut self, tokens: &[u32]) {
        let mut buf = [0u8; 4096];
        for chunk in tokens.chunks(1024) {
            for (token, dst) in chunk.iter().zip(buf.as_chunks_mut::<4>().0) {
                *dst = token.to_le_bytes();
            }
            self.hasher.update(&buf[..4 * chunk.len()]);
        }
        self.len = self.len.saturating_add(tokens.len() as u64);
    }

    pub fn extend_one(&mut self, token: u32) {
        self.hasher.update(&token.to_le_bytes());
        self.len = self.len.saturating_add(1);
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn hash(&self) -> [u8; 32] {
        *self.hasher.finalize().as_bytes()
    }
}

/// Hash a committed token prefix under the same chain used by live sessions.
pub fn session_state_hash(scope_hash: u64, tokens: &[u32]) -> [u8; 32] {
    let mut hasher = SessionHasher::new(scope_hash);
    hasher.extend(tokens);
    hasher.hash()
}

/// Default parked-session TTL and capacity bounds.
pub const DEFAULT_SESSION_TTL_SECS: u64 = 300;
pub const DEFAULT_MAX_PARKED_SESSIONS: usize = 128;
pub const MAX_PARKED_SESSION_CEILING: usize = 256;
pub const MAX_SESSION_TTL_SECS: u64 = 86_400;

pub fn session_ttl(secs: u64) -> Duration {
    Duration::from_secs(secs.clamp(1, MAX_SESSION_TTL_SECS))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_id_parser_is_strict_hex() {
        assert_eq!(
            parse_session_id(&"0a".repeat(16)).map(|id| id[0]),
            Some(0x0a)
        );
        assert!(parse_session_id(&"0a".repeat(16).to_uppercase()).is_some());
        assert!(parse_session_id(&"0a".repeat(15)).is_none());
        assert!(parse_session_id(&"0a".repeat(17)).is_none());
        assert!(parse_session_id(&format!("{}zz", "0a".repeat(15))).is_none());
    }

    #[test]
    fn session_hash_chain_is_prefix_sensitive() {
        let a = session_state_hash(7, &[1, 2, 3, 4]);
        let b = session_state_hash(7, &[1, 2, 3, 5]);
        let c = session_state_hash(8, &[1, 2, 3, 4]);
        assert_ne!(a, b);
        assert_ne!(a, c);
        let mut rolling = SessionHasher::new(7);
        rolling.extend(&[1, 2, 3]);
        rolling.extend_one(4);
        assert_eq!(rolling.hash(), a);
        assert_eq!(rolling.len(), 4);
    }
}
