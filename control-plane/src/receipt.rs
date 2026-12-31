//! Private, test-build-only per-request completion receipts.
//!
//! Receipts are generated in-process and written as JSON lines to a local
//! diagnostics file. They contain only a synthetic alignment seed, counts,
//! fixed status labels, and keyed digest chains; never prompt/response text,
//! token IDs, credentials, user IDs, or raw request IDs.

use std::env;
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::Serialize;

const RECEIPT_VERSION: u8 = 1;
const DOMAIN: &[u8] = b"halomesh-completion-receipt-v1\0";
const KEY_ID_INPUT: &[u8] = b"halomesh-completion-receipt-v1\0key-id";
const MAX_RECEIPT_TOKENS: usize = 131_072;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReceiptStatus {
    Completed,
    Failed,
    Overflow,
    Dropped,
}

impl ReceiptStatus {
    fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Overflow => "overflow",
            Self::Dropped => "dropped",
        }
    }
}

#[derive(Serialize)]
struct ReceiptLine<'a> {
    version: u8,
    seed: u64,
    status: &'a str,
    detail: Option<&'a str>,
    finish_reason: Option<&'a str>,
    key_id: &'a str,
    prompt_count: usize,
    emitted_count: usize,
    prompt_digest: String,
    token_chains: Vec<String>,
    reported_output_tokens: Option<u64>,
}

pub struct ReceiptSink {
    key: [u8; 32],
    key_id: String,
    file: Mutex<File>,
    write_failures: AtomicU64,
}

impl fmt::Debug for ReceiptSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReceiptSink")
            .field("key", &"<redacted>")
            .field("key_id", &self.key_id)
            .field(
                "write_failures",
                &self.write_failures.load(Ordering::Relaxed),
            )
            .finish()
    }
}

impl ReceiptSink {
    pub fn open(path: impl AsRef<Path>, key: [u8; 32]) -> Result<Self, String> {
        if key == [0u8; 32] {
            return Err("completion receipt key must not be all zero".to_owned());
        }
        let file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(path)
            .map_err(|err| format!("failed to open completion receipt diagnostics: {err}"))?;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))
            .map_err(|err| format!("failed to restrict completion receipt diagnostics: {err}"))?;
        let key_id = {
            let mut hasher = blake3::Hasher::new_keyed(&key);
            hasher.update(KEY_ID_INPUT);
            hex(hasher.finalize().as_bytes())
        };
        Ok(Self {
            key,
            key_id,
            file: Mutex::new(file),
            write_failures: AtomicU64::new(0),
        })
    }

    /// Reads the two private diagnostic environment variables only when this
    /// feature is compiled in. Setting neither leaves receipts disabled.
    pub fn from_env() -> Result<Option<Arc<Self>>, String> {
        let path = env::var("HALOMESH_RECEIPT_PATH");
        let key = env::var("HALOMESH_RECEIPT_KEY");
        match (path, key) {
            (Err(env::VarError::NotPresent), Err(env::VarError::NotPresent)) => Ok(None),
            (Err(env::VarError::NotUnicode(_)), _) | (_, Err(env::VarError::NotUnicode(_))) => {
                Err("completion receipt settings must be valid UTF-8".to_owned())
            }
            (Ok(path), Ok(key)) if !path.trim().is_empty() && !key.trim().is_empty() => {
                let key = parse_key(&key)?;
                Self::open(path, key).map(Arc::new).map(Some)
            }
            _ => Err(
                "HALOMESH_RECEIPT_PATH and HALOMESH_RECEIPT_KEY must be set together and nonempty"
                    .to_owned(),
            ),
        }
    }

    pub fn write_failures(&self) -> u64 {
        self.write_failures.load(Ordering::Relaxed)
    }

    pub(crate) fn start(self: &Arc<Self>, seed: u64, prompt_token_ids: &[u32]) -> RequestReceipt {
        let digest = prompt_digest(&self.key, seed, prompt_token_ids);
        RequestReceipt {
            sink: Arc::clone(self),
            seed,
            prompt_digest: *digest.as_bytes(),
            prompt_count: prompt_token_ids.len(),
            chain: Vec::new(),
            previous: *digest.as_bytes(),
            chain_overflowed: false,
            finished: false,
        }
    }

    fn write_line(&self, line: &ReceiptLine<'_>) {
        let Ok(mut bytes) = serde_json::to_vec(line) else {
            self.write_failures.fetch_add(1, Ordering::Relaxed);
            return;
        };
        bytes.push(b'\n');
        let Ok(mut file) = self.file.lock() else {
            self.write_failures.fetch_add(1, Ordering::Relaxed);
            return;
        };
        if file.write_all(&bytes).and_then(|()| file.flush()).is_err() {
            self.write_failures.fetch_add(1, Ordering::Relaxed);
        }
    }
}

pub(crate) struct RequestReceipt {
    sink: Arc<ReceiptSink>,
    seed: u64,
    prompt_digest: [u8; 32],
    prompt_count: usize,
    chain: Vec<[u8; 32]>,
    previous: [u8; 32],
    chain_overflowed: bool,
    finished: bool,
}

impl RequestReceipt {
    pub(crate) fn push_token(&mut self, token_id: u32) {
        if self.finished || self.chain_overflowed {
            return;
        }
        if self.chain.len() >= MAX_RECEIPT_TOKENS {
            self.chain_overflowed = true;
            return;
        }
        let next = token_chain(
            &self.sink.key,
            &self.previous,
            self.chain.len() as u64,
            token_id,
        );
        self.previous = next;
        self.chain.push(next);
    }

    pub(crate) fn finish(
        mut self,
        status: ReceiptStatus,
        detail: Option<&'static str>,
        finish_reason: Option<&'static str>,
        reported_output_tokens: Option<u64>,
    ) {
        if self.finished {
            return;
        }
        let (status, detail) = if self.chain_overflowed && status == ReceiptStatus::Completed {
            (ReceiptStatus::Overflow, Some("receipt_chain_limit"))
        } else {
            (status, detail)
        };
        self.emit(status, detail, finish_reason, reported_output_tokens);
        self.finished = true;
    }

    fn emit(
        &self,
        status: ReceiptStatus,
        detail: Option<&str>,
        finish_reason: Option<&str>,
        reported_output_tokens: Option<u64>,
    ) {
        let line = ReceiptLine {
            version: RECEIPT_VERSION,
            seed: self.seed,
            status: status.as_str(),
            detail,
            finish_reason,
            key_id: &self.sink.key_id,
            prompt_count: self.prompt_count,
            emitted_count: self.chain.len(),
            prompt_digest: hex(&self.prompt_digest),
            token_chains: self.chain.iter().map(|digest| hex(digest)).collect(),
            reported_output_tokens,
        };
        self.sink.write_line(&line);
    }
}

impl Drop for RequestReceipt {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        let (status, detail) = if self.chain_overflowed {
            (ReceiptStatus::Overflow, Some("receipt_chain_limit"))
        } else {
            (ReceiptStatus::Dropped, Some("request_dropped"))
        };
        self.emit(status, detail, None, None);
        self.finished = true;
    }
}

fn parse_key(raw: &str) -> Result<[u8; 32], String> {
    let raw = raw.trim();
    if raw.len() != 64 {
        return Err("HALOMESH_RECEIPT_KEY must be 64 hex characters".to_owned());
    }
    let bytes = raw.as_bytes();
    let mut key = [0u8; 32];
    for (index, pair) in bytes.as_chunks::<2>().0.iter().enumerate() {
        let high = hex_nibble(pair[0])
            .ok_or_else(|| "HALOMESH_RECEIPT_KEY must contain only hex digits".to_owned())?;
        let low = hex_nibble(pair[1])
            .ok_or_else(|| "HALOMESH_RECEIPT_KEY must contain only hex digits".to_owned())?;
        key[index] = (high << 4) | low;
    }
    if key == [0u8; 32] {
        return Err("HALOMESH_RECEIPT_KEY must not be all zero".to_owned());
    }
    Ok(key)
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn prompt_digest(key: &[u8; 32], seed: u64, prompt_token_ids: &[u32]) -> blake3::Hash {
    let mut hasher = blake3::Hasher::new_keyed(key);
    hasher.update(DOMAIN);
    hasher.update(b"prompt\0");
    hasher.update(&seed.to_le_bytes());
    hasher.update(&(prompt_token_ids.len() as u64).to_le_bytes());
    for token_id in prompt_token_ids {
        hasher.update(&token_id.to_le_bytes());
    }
    hasher.finalize()
}

fn token_chain(key: &[u8; 32], previous: &[u8; 32], index: u64, token_id: u32) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new_keyed(key);
    hasher.update(DOMAIN);
    hasher.update(b"token\0");
    hasher.update(previous);
    hasher.update(&index.to_le_bytes());
    hasher.update(&token_id.to_le_bytes());
    *hasher.finalize().as_bytes()
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(DIGITS[usize::from(byte >> 4)] as char);
        out.push(DIGITS[usize::from(byte & 0x0f)] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::AtomicU64;

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_receipt(label: &str) -> PathBuf {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "halomesh-receipt-{label}-{}-{}.jsonl",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        path
    }

    fn lines(path: &Path) -> Vec<serde_json::Value> {
        fs::read_to_string(path)
            .expect("read receipt")
            .lines()
            .map(|line| serde_json::from_str(line).expect("receipt json"))
            .collect()
    }

    #[test]
    fn prompt_and_token_chains_commit_order_and_first_difference() {
        let path_a = temp_receipt("chain-a");
        let path_b = temp_receipt("chain-b");
        let key = [0x11u8; 32];

        let sink_a = Arc::new(ReceiptSink::open(&path_a, key).expect("sink a"));
        let mut first = sink_a.start(9001, &[314_159, 271_828]);
        for token in [161_803, 141_421, 173_205] {
            first.push_token(token);
        }
        first.finish(ReceiptStatus::Completed, None, Some("stop"), Some(3));

        sink_a.start(9001, &[271_828, 314_159]).finish(
            ReceiptStatus::Completed,
            None,
            Some("stop"),
            Some(0),
        );

        let sink_b = Arc::new(ReceiptSink::open(&path_b, key).expect("sink b"));
        let mut second = sink_b.start(9001, &[314_159, 271_828]);
        for token in [161_803, 999_999, 173_205] {
            second.push_token(token);
        }
        second.finish(ReceiptStatus::Completed, None, Some("stop"), Some(3));

        let a = lines(&path_a);
        let b = lines(&path_b);
        let first = &a[0];
        let reordered = &a[1];
        let second = &b[0];
        assert_eq!(first["prompt_count"], 2);
        assert_eq!(first["emitted_count"], 3);
        assert_eq!(first["token_chains"].as_array().expect("chains").len(), 3);
        assert_ne!(first["prompt_digest"], reordered["prompt_digest"]);
        assert_eq!(first["prompt_digest"], second["prompt_digest"]);
        assert_eq!(first["key_id"], second["key_id"]);
        let chain_a = first["token_chains"].as_array().expect("a chains");
        let chain_b = second["token_chains"].as_array().expect("b chains");
        assert_eq!(chain_a[0], chain_b[0]);
        assert_ne!(chain_a[1], chain_b[1]);
        assert_ne!(chain_a[2], chain_b[2]);

        let mut reordered_tokens = sink_a.start(9001, &[314_159, 271_828]);
        for token in [271_828, 314_159] {
            reordered_tokens.push_token(token);
        }
        reordered_tokens.finish(ReceiptStatus::Completed, None, Some("stop"), Some(2));
        let reordered_again = lines(&path_a);
        assert_eq!(first["prompt_digest"], reordered_again[2]["prompt_digest"]);
        assert_ne!(chain_a[0], reordered_again[2]["token_chains"][0]);

        let other_key_path = temp_receipt("other-key");
        let other_sink = Arc::new(ReceiptSink::open(&other_key_path, [0x22u8; 32]).expect("sink"));
        let mut other = other_sink.start(9001, &[314_159, 271_828]);
        other.push_token(161_803);
        other.finish(ReceiptStatus::Completed, None, Some("stop"), Some(1));
        let other_line = &lines(&other_key_path)[0];
        assert_ne!(first["key_id"], other_line["key_id"]);
        assert_ne!(first["prompt_digest"], other_line["prompt_digest"]);

        let _ = fs::remove_file(path_a);
        let _ = fs::remove_file(path_b);
        let _ = fs::remove_file(other_key_path);
    }

    #[test]
    fn statuses_drop_and_schema_are_distinct_and_private() {
        let path = temp_receipt("status");
        let sink = Arc::new(ReceiptSink::open(&path, [0x33u8; 32]).expect("sink"));
        sink.start(1, &[424_242])
            .finish(ReceiptStatus::Completed, None, Some("stop"), Some(1));
        sink.start(2, &[424_242])
            .finish(ReceiptStatus::Failed, Some("request_error"), None, None);
        sink.start(3, &[424_242])
            .finish(ReceiptStatus::Overflow, Some("token_ring"), None, None);
        drop(sink.start(4, &[424_242]));

        let entries = lines(&path);
        assert_eq!(entries.len(), 4);
        assert_eq!(entries[0]["status"], "completed");
        assert_eq!(entries[1]["status"], "failed");
        assert_eq!(entries[2]["status"], "overflow");
        assert_eq!(entries[3]["status"], "dropped");
        let expected: std::collections::BTreeSet<&str> = [
            "version",
            "seed",
            "status",
            "detail",
            "finish_reason",
            "key_id",
            "prompt_count",
            "emitted_count",
            "prompt_digest",
            "token_chains",
            "reported_output_tokens",
        ]
        .into_iter()
        .collect();
        for entry in &entries {
            let keys: std::collections::BTreeSet<&str> = entry
                .as_object()
                .expect("object")
                .keys()
                .map(String::as_str)
                .collect();
            assert_eq!(keys, expected);
        }
        assert_eq!(sink.write_failures(), 0);
        let _ = fs::remove_file(path);
    }

    #[test]
    fn new_sink_refuses_existing_paths_and_preserves_permissions() {
        use std::os::unix::fs::symlink;
        let original = temp_receipt("original");
        let alias = temp_receipt("alias");
        let existing = fs::File::create_new(&original).expect("create fixture");
        existing
            .set_permissions(fs::Permissions::from_mode(0o640))
            .unwrap();
        symlink(&original, &alias).unwrap();
        let reused = ReceiptSink::open(&original, [0x11; 32]).is_ok();
        let followed = ReceiptSink::open(&alias, [0x11; 32]).is_ok();
        let mode = existing.metadata().unwrap().permissions().mode() & 0o777;
        fs::remove_file(alias).unwrap();
        fs::remove_file(original).unwrap();
        assert!(!reused && !followed);
        assert_eq!(mode, 0o640);
    }

    #[test]
    fn invalid_environment_does_not_disable_receipts() {
        use std::os::unix::ffi::OsStrExt;
        const CHILD: &str = "RECEIPT_ENV_CHILD";
        if env::var_os(CHILD).is_some() {
            assert!(ReceiptSink::from_env().is_err());
            return;
        }
        for (path, key) in [(true, false), (false, true), (true, true)] {
            let mut cmd = std::process::Command::new(env::current_exe().unwrap());
            cmd.args([
                "--exact",
                "receipt::tests::invalid_environment_does_not_disable_receipts",
            ])
            .env(CHILD, "1")
            .env_remove("HALOMESH_RECEIPT_PATH")
            .env_remove("HALOMESH_RECEIPT_KEY");
            let invalid = std::ffi::OsStr::from_bytes(&[0xff]);
            if path {
                cmd.env("HALOMESH_RECEIPT_PATH", invalid);
            }
            if key {
                cmd.env("HALOMESH_RECEIPT_KEY", invalid);
            }
            let child = cmd.output().unwrap();
            assert!(child.status.success());
            assert!(
                String::from_utf8(child.stdout)
                    .unwrap()
                    .contains("1 passed")
            );
        }
    }

    #[test]
    fn key_parsing_fails_closed_without_echoing_input() {
        assert!(parse_key("not-a-key-visible-secret").is_err());
        assert!(parse_key(&"0".repeat(64)).is_err());
        let parsed = parse_key(&"11".repeat(32)).expect("valid key");
        assert_eq!(parsed, [0x11u8; 32]);
        let err = parse_key("secret-key-material").expect_err("reject");
        assert!(!err.contains("secret-key-material"));
    }
}
