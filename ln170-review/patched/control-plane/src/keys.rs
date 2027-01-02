//! API key store: high-entropy `hm1_` keys, BLAKE3 keyed hashes, strict
//! `0600` files, atomic persistence, constant-time verification over
//! pre-decoded hashes, lock-free RCU reads (`ArcSwap`), and instant revocation.
//! Raw keys and `Authorization` headers are never logged.

use std::collections::HashMap;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use arc_swap::ArcSwap;
use serde::{Deserialize, Serialize};
use subtle::ConstantTimeEq;

const KEY_PREFIX: &str = "hm1_";
const KEY_BYTES: usize = 32;
const HASH_BYTES: usize = 32;

#[derive(Debug)]
pub enum KeyError {
    Io(std::io::Error),
    PermissionsTooLoose { path: PathBuf, mode: u32 },
    InvalidPepper,
    CorruptStore(String),
    RandomUnavailable,
    UnknownKey,
    InvalidUserId(String),
    IdSpaceExhausted,
}

impl fmt::Display for KeyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "key store I/O error: {err}"),
            Self::PermissionsTooLoose { path, mode } => write!(
                f,
                "refusing to use {} with mode {:o}; group/other access must be zero",
                path.display(),
                mode
            ),
            Self::InvalidPepper => write!(f, "pepper must contain exactly 32 bytes"),
            Self::CorruptStore(msg) => write!(f, "corrupt key store: {msg}"),
            Self::RandomUnavailable => write!(f, "operating system randomness unavailable"),
            Self::UnknownKey => write!(f, "unknown API key id"),
            Self::InvalidUserId(msg) => write!(f, "invalid user_id: {msg}"),
            Self::IdSpaceExhausted => write!(f, "monotonic key or user ID space exhausted"),
        }
    }
}

impl std::error::Error for KeyError {}

impl From<std::io::Error> for KeyError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

#[derive(Debug, Clone)]
pub struct AuthContext {
    pub key_id: u64,
    pub user_id: u32,
    pub armor_default: bool,
    pub admin: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct KeyInfo {
    pub id: u64,
    pub user_id: u32,
    pub armor_default: bool,
    pub active: bool,
    pub revoked: bool,
    pub admin: bool,
    pub created_unix_secs: u64,
}

pub struct CreatedKey {
    pub info: KeyInfo,
    pub raw_key: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct KeyRecord {
    id: u64,
    user_id: u32,
    hash_hex: String,
    armor_default: bool,
    active: bool,
    revoked: bool,
    admin: bool,
    created_unix_secs: u64,
}

impl KeyRecord {
    fn info(&self) -> KeyInfo {
        KeyInfo {
            id: self.id,
            user_id: self.user_id,
            armor_default: self.armor_default,
            active: self.active,
            revoked: self.revoked,
            admin: self.admin,
            created_unix_secs: self.created_unix_secs,
        }
    }
}

struct TableEntry {
    hash: [u8; HASH_BYTES],
    record: KeyRecord,
}

struct KeyTable {
    entries: Vec<TableEntry>,
    by_hash: HashMap<[u8; HASH_BYTES], usize>,
    by_id: HashMap<u64, usize>,
}

impl KeyTable {
    fn build(db: &KeyDb) -> Result<Self, KeyError> {
        let mut entries = Vec::with_capacity(db.records.len());
        let mut by_hash = HashMap::with_capacity(db.records.len());
        let mut by_id = HashMap::with_capacity(db.records.len());
        for record in &db.records {
            let hash = hex_decode_hash(&record.hash_hex)
                .ok_or_else(|| KeyError::CorruptStore("invalid hash encoding".to_owned()))?;
            if by_hash.contains_key(&hash) {
                return Err(KeyError::CorruptStore("duplicate key hash".to_owned()));
            }
            if by_id.contains_key(&record.id) {
                return Err(KeyError::CorruptStore("duplicate key id".to_owned()));
            }
            let idx = entries.len();
            entries.push(TableEntry {
                hash,
                record: record.clone(),
            });
            by_hash.insert(hash, idx);
            by_id.insert(record.id, idx);
        }
        Ok(Self {
            entries,
            by_hash,
            by_id,
        })
    }
}

fn default_next_user_id() -> u32 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct KeyDb {
    version: u32,
    next_id: u64,
    #[serde(default = "default_next_user_id")]
    next_user_id: u32,
    records: Vec<KeyRecord>,
}

impl Default for KeyDb {
    fn default() -> Self {
        Self {
            version: 1,
            next_id: 1,
            next_user_id: 1,
            records: Vec::new(),
        }
    }
}

struct KeyStoreData {
    pepper: [u8; HASH_BYTES],
    path: KeyPath,
    table: ArcSwap<KeyTable>,
    db: Mutex<KeyDb>,
    /// Monotonic epoch bumped on every credential mutation/revocation.
    epoch: AtomicU64,
}

struct KeyPath {
    db: PathBuf,
    pepper: PathBuf,
}

pub struct KeyStore {
    data: KeyStoreData,
}

impl KeyStore {
    pub fn open(
        keys_path: impl AsRef<Path>,
        pepper_path: impl AsRef<Path>,
        admin_key: Option<&str>,
    ) -> Result<Self, KeyError> {
        let keys_path = keys_path.as_ref().to_path_buf();
        let pepper_path = pepper_path.as_ref().to_path_buf();
        ensure_private_parent(&keys_path)?;
        ensure_private_parent(&pepper_path)?;
        let pepper = load_or_create_pepper(&pepper_path)?;
        let db = load_db(&keys_path)?;
        let table = Arc::new(KeyTable::build(&db)?);
        let store = Self {
            data: KeyStoreData {
                pepper,
                path: KeyPath {
                    db: keys_path,
                    pepper: pepper_path,
                },
                table: ArcSwap::from(table),
                db: Mutex::new(db),
                epoch: AtomicU64::new(0),
            },
        };
        if let Some(raw) = admin_key {
            let raw = raw.trim();
            if raw.len() < 32 || !raw.starts_with(KEY_PREFIX) {
                return Err(KeyError::CorruptStore(
                    "HALOMESH_ADMIN_KEY must start with hm1_ and be at least 32 characters"
                        .to_owned(),
                ));
            }
            let hash = store.hash_key(raw);
            if store
                .data
                .table
                .load()
                .by_hash
                .get(&hash)
                .is_some_and(|idx| store.data.table.load().entries[*idx].record.admin)
            {
                return Ok(store);
            }
            let mut guard = store
                .data
                .db
                .lock()
                .map_err(|_| KeyError::CorruptStore("key store lock poisoned".to_owned()))?;
            let mut candidate = guard.clone();
            let id = next_key_id(&mut candidate)?;
            let user_id = allocate_monotonic_user_id(&mut candidate, None)?;
            candidate.records.push(KeyRecord {
                id,
                user_id,
                hash_hex: hex_encode(&hash),
                armor_default: true,
                active: true,
                revoked: false,
                admin: true,
                created_unix_secs: now_unix_secs(),
            });
            let table = Arc::new(KeyTable::build(&candidate)?);
            store.persist_locked(&candidate)?;
            *guard = candidate;
            store.data.table.store(table);
            store.data.epoch.fetch_add(1, Ordering::AcqRel);
        }
        Ok(store)
    }

    fn hash_key(&self, raw: &str) -> [u8; HASH_BYTES] {
        *blake3::keyed_hash(&self.data.pepper, raw.as_bytes()).as_bytes()
    }

    /// Monotonic credential epoch, bumped on revoke/delete/create.
    pub fn epoch(&self) -> u64 {
        self.data.epoch.load(Ordering::Acquire)
    }

    fn persist_locked(&self, db: &KeyDb) -> Result<(), KeyError> {
        persist_db(&self.data.path.db, db)
    }

    pub fn add_key(
        &self,
        requested_user_id: Option<u32>,
        armor_default: bool,
        admin: bool,
    ) -> Result<CreatedKey, KeyError> {
        let raw_key = generate_key()?;
        let hash = self.hash_key(&raw_key);
        let mut guard = self
            .data
            .db
            .lock()
            .map_err(|_| KeyError::CorruptStore("key store lock poisoned".to_owned()))?;
        let mut candidate = guard.clone();
        let id = next_key_id(&mut candidate)?;
        let user_id = allocate_monotonic_user_id(&mut candidate, requested_user_id)?;
        let record = KeyRecord {
            id,
            user_id,
            hash_hex: hex_encode(&hash),
            armor_default,
            active: true,
            revoked: false,
            admin,
            created_unix_secs: now_unix_secs(),
        };
        let info = record.info();
        candidate.records.push(record);
        let table = Arc::new(KeyTable::build(&candidate)?);
        self.persist_locked(&candidate)?;
        *guard = candidate;
        self.data.table.store(table);
        self.data.epoch.fetch_add(1, Ordering::AcqRel);
        Ok(CreatedKey { info, raw_key })
    }

    /// Lock-free O(1) lookup against pre-decoded hashes.
    pub fn verify(&self, raw_key: &str) -> Option<AuthContext> {
        if !raw_key.starts_with(KEY_PREFIX) {
            return None;
        }
        let computed = self.hash_key(raw_key);
        let table = self.data.table.load();
        let idx = *table.by_hash.get(&computed)?;
        let entry = &table.entries[idx];
        if !bool::from(entry.hash.ct_eq(&computed)) {
            return None;
        }
        if !halomesh_core::key_admit(entry.record.active, entry.record.revoked) {
            return None;
        }
        Some(AuthContext {
            key_id: entry.record.id,
            user_id: entry.record.user_id,
            armor_default: entry.record.armor_default,
            admin: entry.record.admin,
        })
    }

    pub fn dispatch_gate(&self, auth: &AuthContext, seq_owner: u32) -> bool {
        let table = self.data.table.load();
        let Some(idx) = table.by_id.get(&auth.key_id).copied() else {
            return false;
        };
        let record = &table.entries[idx].record;
        record.user_id == auth.user_id
            && halomesh_core::dispatch_gate(auth.user_id, seq_owner, record.active, record.revoked)
    }

    /// Read-only key owner lookup used to serialize admin work before
    /// tombstoning a key.
    pub fn owner_of(&self, id: u64) -> Option<u32> {
        let table = self.data.table.load();
        table
            .by_id
            .get(&id)
            .map(|&idx| table.entries[idx].record.user_id)
    }

    pub fn revoke(&self, id: u64) -> Result<bool, KeyError> {
        Ok(self.revoke_with_user_status(id)?.is_some())
    }

    /// Revoke a key and return `(user_id, has_remaining_active_key)` for purge paths.
    pub fn revoke_with_user_status(&self, id: u64) -> Result<Option<(u32, bool)>, KeyError> {
        let mut guard = self
            .data
            .db
            .lock()
            .map_err(|_| KeyError::CorruptStore("key store lock poisoned".to_owned()))?;
        let mut candidate = guard.clone();
        let Some(record) = candidate.records.iter_mut().find(|r| r.id == id) else {
            return Ok(None);
        };
        record.active = false;
        record.revoked = true;
        let user_id = record.user_id;
        let has_remaining = candidate
            .records
            .iter()
            .any(|record| record.user_id == user_id && record.active && !record.revoked);
        let table = Arc::new(KeyTable::build(&candidate)?);
        self.persist_locked(&candidate)?;
        *guard = candidate;
        self.data.table.store(table);
        self.data.epoch.fetch_add(1, Ordering::AcqRel);
        Ok(Some((user_id, has_remaining)))
    }

    pub fn delete(&self, id: u64) -> Result<bool, KeyError> {
        Ok(self.delete_with_user_status(id)?.is_some())
    }

    pub fn delete_with_user_status(&self, id: u64) -> Result<Option<(u32, bool)>, KeyError> {
        let mut guard = self
            .data
            .db
            .lock()
            .map_err(|_| KeyError::CorruptStore("key store lock poisoned".to_owned()))?;
        let mut candidate = guard.clone();
        let Some(pos) = candidate.records.iter().position(|record| record.id == id) else {
            return Ok(None);
        };
        let removed_user = candidate.records.remove(pos).user_id;
        let has_remaining = candidate
            .records
            .iter()
            .any(|record| record.user_id == removed_user && record.active && !record.revoked);
        let table = Arc::new(KeyTable::build(&candidate)?);
        self.persist_locked(&candidate)?;
        *guard = candidate;
        self.data.table.store(table);
        self.data.epoch.fetch_add(1, Ordering::AcqRel);
        Ok(Some((removed_user, has_remaining)))
    }

    pub fn list(&self) -> Result<Vec<KeyInfo>, KeyError> {
        let table = self.data.table.load();
        let mut infos: Vec<KeyInfo> = table
            .entries
            .iter()
            .map(|entry| entry.record.info())
            .collect();
        infos.sort_by_key(|info| info.id);
        Ok(infos)
    }

    pub fn keys_path(&self) -> &Path {
        &self.data.path.db
    }

    pub fn pepper_path(&self) -> &Path {
        &self.data.path.pepper
    }
}

fn ensure_private_parent(path: &Path) -> Result<(), KeyError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        if !parent.exists() {
            fs::create_dir_all(parent)?;
            fs::set_permissions(parent, fs::Permissions::from_mode(0o700))?;
        }
        let metadata = fs::symlink_metadata(parent)?;
        if !metadata.file_type().is_dir() {
            return Err(KeyError::CorruptStore(format!(
                "{} is not a directory (symlinks are rejected)",
                parent.display()
            )));
        }
        let mode = metadata.permissions().mode() & 0o777;
        if mode & 0o022 != 0 {
            return Err(KeyError::PermissionsTooLoose {
                path: parent.to_path_buf(),
                mode,
            });
        }
    }
    Ok(())
}

fn load_or_create_pepper(path: &Path) -> Result<[u8; HASH_BYTES], KeyError> {
    if path.exists() {
        check_private_file(path)?;
        let mut bytes = Vec::new();
        OpenOptions::new()
            .read(true)
            .open(path)?
            .read_to_end(&mut bytes)?;
        if bytes.len() != HASH_BYTES {
            return Err(KeyError::InvalidPepper);
        }
        let mut pepper = [0u8; HASH_BYTES];
        pepper.copy_from_slice(&bytes);
        return Ok(pepper);
    }
    let mut pepper = [0u8; HASH_BYTES];
    fill_random(&mut pepper)?;
    write_private_new(path, &pepper)?;
    Ok(pepper)
}

fn load_db(path: &Path) -> Result<KeyDb, KeyError> {
    if !path.exists() {
        return Ok(KeyDb::default());
    }
    check_private_file(path)?;
    let bytes = fs::read(path)?;
    let mut db: KeyDb = serde_json::from_slice(&bytes)
        .map_err(|err| KeyError::CorruptStore(format!("invalid keys.db JSON: {err}")))?;
    if db.version != 1 {
        return Err(KeyError::CorruptStore(format!(
            "unsupported keys.db version {}",
            db.version
        )));
    }
    let mut seen_ids = std::collections::HashSet::with_capacity(db.records.len());
    let mut max_uid: u32 = 0;
    for record in &db.records {
        if record.hash_hex.len() != HASH_BYTES * 2 || hex_decode_hash(&record.hash_hex).is_none() {
            return Err(KeyError::CorruptStore("invalid hash encoding".to_owned()));
        }
        if !seen_ids.insert(record.id) {
            return Err(KeyError::CorruptStore(format!(
                "duplicate key id {}",
                record.id
            )));
        }
        if record.user_id == 0 || record.user_id == u32::MAX {
            return Err(KeyError::CorruptStore(format!(
                "invalid stored user_id {}",
                record.user_id
            )));
        }
        max_uid = max_uid.max(record.user_id);
        if db.next_id <= record.id {
            db.next_id = record.id.checked_add(1).ok_or(KeyError::IdSpaceExhausted)?;
        }
    }
    let min_next_uid = max_uid.checked_add(1).ok_or(KeyError::IdSpaceExhausted)?;
    if db.next_user_id < min_next_uid {
        db.next_user_id = min_next_uid;
    }
    Ok(db)
}

fn persist_db(path: &Path, db: &KeyDb) -> Result<(), KeyError> {
    let mut sorted = db.clone();
    sorted.records.sort_by_key(|record| record.id);
    let encoded = serde_json::to_vec_pretty(&sorted)
        .map_err(|err| KeyError::CorruptStore(err.to_string()))?;
    let temp = path.with_extension(format!("tmp.{}", std::process::id()));
    let _ = fs::remove_file(&temp);
    write_private_new(&temp, &encoded)?;
    fs::rename(&temp, path)?;
    check_private_file(path)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        OpenOptions::new().read(true).open(parent)?.sync_all()?;
    }
    Ok(())
}

fn write_private_new(path: &Path, bytes: &[u8]) -> Result<(), KeyError> {
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(path)
        .map_err(KeyError::Io)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    Ok(())
}

pub fn check_private_file(path: &Path) -> Result<(), KeyError> {
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.file_type().is_file() {
        return Err(KeyError::CorruptStore(format!(
            "{} is not a regular file (symlinks are rejected)",
            path.display()
        )));
    }
    let mode = metadata.permissions().mode() & 0o777;
    if mode & 0o077 != 0 {
        return Err(KeyError::PermissionsTooLoose {
            path: path.to_path_buf(),
            mode,
        });
    }
    Ok(())
}

fn fill_random(dst: &mut [u8]) -> Result<(), KeyError> {
    let mut file = OpenOptions::new()
        .read(true)
        .open("/dev/urandom")
        .map_err(|_| KeyError::RandomUnavailable)?;
    file.read_exact(dst)
        .map_err(|_| KeyError::RandomUnavailable)
}

fn generate_key() -> Result<String, KeyError> {
    let mut bytes = [0u8; KEY_BYTES];
    fill_random(&mut bytes)?;
    Ok(format!("{KEY_PREFIX}{}", hex_encode(&bytes)))
}

fn next_key_id(db: &mut KeyDb) -> Result<u64, KeyError> {
    let id = db.next_id;
    db.next_id = id.checked_add(1).ok_or(KeyError::IdSpaceExhausted)?;
    Ok(id)
}

fn allocate_monotonic_user_id(db: &mut KeyDb, requested: Option<u32>) -> Result<u32, KeyError> {
    match requested {
        None => {
            let uid = db.next_user_id.max(1);
            if uid == u32::MAX {
                return Err(KeyError::IdSpaceExhausted);
            }
            db.next_user_id = uid.checked_add(1).ok_or(KeyError::IdSpaceExhausted)?;
            Ok(uid)
        }
        Some(0) => Err(KeyError::InvalidUserId("user_id 0 is reserved".to_owned())),
        Some(u32::MAX) => Err(KeyError::InvalidUserId(
            "user_id u32::MAX is reserved".to_owned(),
        )),
        Some(uid) => {
            if uid < db.next_user_id {
                let live_owner = db
                    .records
                    .iter()
                    .any(|record| record.user_id == uid && record.active && !record.revoked);
                if !live_owner {
                    return Err(KeyError::InvalidUserId(format!(
                        "user_id {uid} was previously allocated and cannot be reused"
                    )));
                }
                return Ok(uid);
            }
            db.next_user_id = uid.checked_add(1).ok_or(KeyError::IdSpaceExhausted)?;
            Ok(uid)
        }
    }
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

fn hex_val(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn hex_decode_hash(value: &str) -> Option<[u8; HASH_BYTES]> {
    let bytes = value.as_bytes();
    if bytes.len() != HASH_BYTES * 2 {
        return None;
    }
    let mut out = [0u8; HASH_BYTES];
    for (i, chunk) in bytes.as_chunks::<2>().0.iter().enumerate() {
        let hi = hex_val(chunk[0])?;
        let lo = hex_val(chunk[1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn temp_path(name: &str) -> PathBuf {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "halomesh-keys-{name}-{}-{}",
            std::process::id(),
            now_unix_secs()
        ));
        path
    }

    #[test]
    fn rejects_loose_permissions_and_verifies_constant_time() {
        let dir = temp_path("perm");
        fs::create_dir_all(&dir).expect("temp dir");
        let db = dir.join("keys.db");
        let pepper = dir.join("pepper.bin");
        let store = KeyStore::open(&db, &pepper, None).expect("open");
        let created = store.add_key(Some(7), true, false).expect("add");
        let auth = store.verify(&created.raw_key).expect("verify");
        assert_eq!(auth.user_id, 7);
        assert!(store.verify("hm1_0000").is_none());
        assert_eq!(
            fs::metadata(&pepper).expect("meta").permissions().mode() & 0o777,
            0o600
        );

        fs::set_permissions(&db, fs::Permissions::from_mode(0o644)).expect("chmod");
        let reopened = KeyStore::open(&db, &pepper, None);
        assert!(matches!(
            reopened,
            Err(KeyError::PermissionsTooLoose { .. })
        ));
        let _ = fs::remove_dir_all(&dir);
    }
}
