mod common;

use std::ffi::{c_int, c_void};
use std::fs;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::{dechunk, make_state, temp_dir};
use halomesh_control_plane::ffi::{
    Backend, BackendError, BatchRequest, BatchResult, DispatchTicket, FfiBackend,
    HM_STEP_KIND_CANCEL, HM_TOKEN_FLAG_FINAL, HmStepBatch, HmTokenCb, HmTokenEvent, MockBackend,
    TokenSink, UnavailableArmor, UnavailableAudio, model_scope_id, prefix_scope_hash,
};
use halomesh_control_plane::http::{AppConfig, AppState, build_router};
use halomesh_control_plane::keys::KeyStore;
use halomesh_control_plane::prefix::{Claim, CoalesceKey};
use halomesh_control_plane::speculation::SpecScope;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

#[derive(Clone, Copy, PartialEq, Eq)]
enum PurgeMode {
    Ack,
    Error,
    ErrorOnce,
    Panic,
}

struct PurgeProbe {
    inner: MockBackend,
    mode: PurgeMode,
    calls: Mutex<Vec<(u32, u64)>>,
}

impl PurgeProbe {
    fn new(mode: PurgeMode) -> Self {
        Self {
            inner: MockBackend::new(),
            mode,
            calls: Mutex::new(Vec::new()),
        }
    }

    fn calls(&self) -> Vec<(u32, u64)> {
        self.calls.lock().expect("calls").clone()
    }
}

impl Backend for PurgeProbe {
    fn submit_batch(
        &self,
        ticket: &DispatchTicket,
        request: &BatchRequest,
        sink: &dyn TokenSink,
    ) -> Result<BatchResult, BackendError> {
        self.inner.submit_batch(ticket, request, sink)
    }

    fn try_purge_sessions(
        &self,
        user_id: u32,
        canonical_scope: u64,
    ) -> Result<usize, BackendError> {
        let call_index = {
            let mut calls = self.calls.lock().expect("calls");
            calls.push((user_id, canonical_scope));
            calls.len() - 1
        };
        let mode = if self.mode == PurgeMode::ErrorOnce && call_index > 0 {
            PurgeMode::Ack
        } else {
            self.mode
        };
        match mode {
            PurgeMode::Ack => Ok(0),
            PurgeMode::Error | PurgeMode::ErrorOnce => Err(BackendError::Unavailable),
            PurgeMode::Panic => panic!("synthetic purge backend panic"),
        }
    }
}

async fn request(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &str,
) -> (u16, String, String) {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let mut message = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
        body.len()
    );
    for (name, value) in headers {
        message.push_str(name);
        message.push_str(": ");
        message.push_str(value);
        message.push_str("\r\n");
    }
    message.push_str("\r\n");
    message.push_str(body);
    stream.write_all(message.as_bytes()).await.expect("write");
    let mut bytes = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(5), stream.read_to_end(&mut bytes)).await;
    let text = String::from_utf8_lossy(&bytes).into_owned();
    let mut parts = text.splitn(2, "\r\n\r\n");
    let head = parts.next().unwrap_or_default().to_owned();
    let raw_body = parts.next().unwrap_or_default().as_bytes();
    let response_body = if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        String::from_utf8_lossy(&dechunk(raw_body)).into_owned()
    } else {
        String::from_utf8_lossy(raw_body).into_owned()
    };
    let status = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .unwrap_or(0);
    (status, head, response_body)
}

async fn spawn(state: AppState) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
    use axum::serve::ListenerExt;
    let app = build_router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let listener = listener.tap_io(|stream| {
        let _ = stream.set_nodelay(true);
    });
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (addr, server)
}

fn expected_canonical_scope(state: &AppState, user: u32) -> u64 {
    prefix_scope_hash(
        user,
        model_scope_id(&state.config.served_model),
        &state.scheduler.config().tokenizer_fingerprint,
    )
}

struct FfiPurgeEngine {
    purge_status: AtomicI32,
    purged: Mutex<Vec<u64>>,
}

unsafe extern "C" fn ffi_mock_step(
    _ctx: *mut c_void,
    batch: *const HmStepBatch,
    cb: HmTokenCb,
    user_data: *mut c_void,
) -> c_int {
    let batch = unsafe { &*batch };
    for (idx, slot) in batch.slots[..batch.n_slots as usize].iter().enumerate() {
        if slot.kind == HM_STEP_KIND_CANCEL {
            continue;
        }
        let ev = HmTokenEvent {
            seq_id: slot.seq_id,
            token_id: 1,
            index: 0,
            flags: HM_TOKEN_FLAG_FINAL,
            step_id: batch.step_id,
            text: std::ptr::null(),
            text_len: 0,
            slot_index: idx as u32,
        };
        let _ = unsafe { cb(user_data, &ev) };
    }
    0
}

unsafe extern "C" fn ffi_mock_purge_scope(ctx: *mut c_void, scope_hash: u64) -> c_int {
    let engine = unsafe { &*(ctx as *const FfiPurgeEngine) };
    engine.purged.lock().expect("purged").push(scope_hash);
    engine.purge_status.load(Ordering::Acquire)
}

fn open_admin_keys(dir: &std::path::Path) -> (Arc<KeyStore>, String) {
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let admin = keys.add_key(Some(1), false, true).expect("admin key");
    (keys, format!("Bearer {}", admin.raw_key))
}

async fn run_revoke_case(mode: PurgeMode) -> u16 {
    let dir = temp_dir("revoke-purge-result");
    let (keys, admin_bearer) = open_admin_keys(&dir);
    let user = 91u32;
    let key = keys.add_key(Some(user), false, false).expect("key");
    let bearer = format!("Bearer {}", key.raw_key);
    let probe = Arc::new(PurgeProbe::new(mode));
    let state = make_state(
        keys,
        probe.clone(),
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig {
            served_model: "deepseek-v4.1".to_owned(),
            ..AppConfig::default()
        },
    );
    let model = model_scope_id("deepseek-v4.1");
    let tokenizer = [7u8; 32];
    let scope = SpecScope {
        user_id: user,
        model_id: model,
        tokenizer_hash: tokenizer,
    };
    let context = [1u32, 2, 3, 4, 5, 6];
    {
        let mut speculator = state.scheduler.speculator().lock().expect("speculator");
        let mut tokens = context.to_vec();
        tokens.push(42);
        speculator.commit_tokens(scope, &tokens);
    }
    assert!(
        state
            .scheduler
            .speculator()
            .lock()
            .expect("speculator")
            .query(scope, &context)
            .is_some()
    );
    {
        let mut cache = state.cache.lock().expect("cache");
        cache
            .insert_checkpoint(user, model, tokenizer, vec![1, 2, 3])
            .expect("checkpoint");
        cache.observe_prefix_divergence(user, model, tokenizer, &[1, 2, 3, 4], None);
    }
    assert!(state.cache.lock().expect("cache").checkpoint_count() > 0);
    assert!(state.cache.lock().expect("cache").divergence_scope_count() > 0);
    let coalesce_key = CoalesceKey {
        owner: user,
        model,
        tokenizer,
        prefix_hash: [1u8; 32],
    };
    let old_leader = match state.coalescer.claim(coalesce_key) {
        Claim::Leader(guard) => guard,
        _ => panic!("leader before revoke"),
    };
    let tok_hash = common::tokenizer().hash();
    assert_eq!(state.scheduler.config().tokenizer_fingerprint, tok_hash);
    let expected_scope = expected_canonical_scope(&state, user);
    assert_eq!(
        expected_scope,
        prefix_scope_hash(user, model_scope_id("deepseek-v4.1"), &tok_hash),
        "test must match request model/tokenizer boundary"
    );

    let (addr, server) = spawn(state.clone()).await;
    let (status, _, _) = request(
        addr,
        "POST",
        &format!("/admin/keys/{}/revoke", key.info.id),
        &[("Authorization", admin_bearer.as_str())],
        "",
    )
    .await;

    assert_eq!(
        probe.calls(),
        vec![(user, expected_scope)],
        "engine purge must run once for the request's canonical scope"
    );
    assert!(
        state
            .scheduler
            .speculator()
            .lock()
            .expect("speculator")
            .query(scope, &context)
            .is_none(),
        "speculation cleanup must fire regardless of purge outcome"
    );
    {
        let cache = state.cache.lock().expect("cache");
        assert_eq!(cache.checkpoint_count(), 0, "cache purge must fire");
        assert_eq!(
            cache.divergence_scope_count(),
            0,
            "divergence purge must fire"
        );
        assert_eq!(
            cache.is_purge_pending(user),
            mode != PurgeMode::Ack,
            "failed/cancelled purge must keep cache fence"
        );
    }
    if mode == PurgeMode::Ack {
        assert!(
            matches!(state.coalescer.claim(coalesce_key), Claim::Leader(_)),
            "successful purge coalescer fence released"
        );
    } else {
        assert!(
            matches!(state.coalescer.claim(coalesce_key), Claim::Denied),
            "failed purge coalescer fence stays closed"
        );
    }
    drop(old_leader);

    let (auth_status, _, _) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        r#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"hello halo"}],"max_tokens":8}"#,
    )
    .await;
    assert_eq!(
        auth_status, 401,
        "revocation must stay effective regardless of purge outcome"
    );

    server.abort();
    let _ = fs::remove_dir_all(&dir);
    status
}

#[tokio::test]
async fn revoke_ack_returns_200_after_cleanup() {
    assert_eq!(run_revoke_case(PurgeMode::Ack).await, 200);
}

#[tokio::test]
async fn revoke_engine_error_is_not_acknowledged_and_cleanup_still_fires() {
    let status = run_revoke_case(PurgeMode::Error).await;
    assert_ne!(status, 200);
    assert_eq!(status, 503);
}

#[tokio::test]
async fn revoke_join_error_is_not_acknowledged_and_cleanup_still_fires() {
    let status = run_revoke_case(PurgeMode::Panic).await;
    assert_ne!(status, 200);
    assert_eq!(status, 503);
}

#[tokio::test]
async fn revoke_poisoned_cache_is_not_acknowledged_and_fences_coalescer() {
    let dir = temp_dir("revoke-poison-cache");
    let (keys, admin_bearer) = open_admin_keys(&dir);
    let user = 92u32;
    let key = keys.add_key(Some(user), false, false).expect("key");
    let bearer = format!("Bearer {}", key.raw_key);
    let probe = Arc::new(PurgeProbe::new(PurgeMode::Ack));
    let state = make_state(
        keys,
        probe.clone(),
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig {
            served_model: "deepseek-v4.1".to_owned(),
            ..AppConfig::default()
        },
    );
    let coalesce_key = CoalesceKey {
        owner: user,
        model: model_scope_id("deepseek-v4.1"),
        tokenizer: [7u8; 32],
        prefix_hash: [1u8; 32],
    };
    let old_leader = match state.coalescer.claim(coalesce_key) {
        Claim::Leader(guard) => guard,
        _ => panic!("leader before revoke"),
    };
    let expected_scope = expected_canonical_scope(&state, user);
    let cache = state.cache.clone();
    let poisoned = std::thread::spawn(move || {
        let _guard = cache.lock().expect("cache");
        panic!("poison cache lock");
    })
    .join();
    assert!(poisoned.is_err());
    assert!(state.cache.lock().is_err());

    let (addr, server) = spawn(state.clone()).await;
    let (status, _, _) = request(
        addr,
        "POST",
        &format!("/admin/keys/{}/revoke", key.info.id),
        &[("Authorization", admin_bearer.as_str())],
        "",
    )
    .await;
    assert_ne!(status, 200);
    assert_eq!(status, 503);
    assert_eq!(probe.calls(), vec![(user, expected_scope)]);
    assert!(
        matches!(state.coalescer.claim(coalesce_key), Claim::Denied),
        "poisoned cache purge must leave the coalescer purge fence active"
    );
    drop(old_leader);

    let (auth_status, _, _) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        r#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"hello halo"}],"max_tokens":8}"#,
    )
    .await;
    assert_eq!(auth_status, 401);

    server.abort();
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn delete_error_is_retryable_and_removes_key_after_success() {
    let dir = temp_dir("delete-retry");
    let (keys, admin_bearer) = open_admin_keys(&dir);
    let user = 93u32;
    let key = keys.add_key(Some(user), false, false).expect("key");
    let probe = Arc::new(PurgeProbe::new(PurgeMode::ErrorOnce));
    let state = make_state(
        keys,
        probe.clone(),
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig {
            served_model: "deepseek-v4.1".to_owned(),
            ..AppConfig::default()
        },
    );
    let expected = expected_canonical_scope(&state, user);
    let (addr, server) = spawn(state.clone()).await;

    let (status, _, _) = request(
        addr,
        "DELETE",
        &format!("/admin/keys/{}", key.info.id),
        &[("Authorization", admin_bearer.as_str())],
        "",
    )
    .await;
    assert_eq!(status, 503);
    assert_eq!(probe.calls(), vec![(user, expected)]);
    let infos = state.keys.list().expect("list");
    let info = infos
        .iter()
        .find(|info| info.id == key.info.id)
        .expect("failed delete keeps tombstone");
    assert!(!info.active && info.revoked);
    let bearer = format!("Bearer {}", key.raw_key);
    let (auth_status, _, _) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        r#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"hello halo"}],"max_tokens":4}"#,
    )
    .await;
    assert_eq!(auth_status, 401);

    let (status, _, _) = request(
        addr,
        "DELETE",
        &format!("/admin/keys/{}", key.info.id),
        &[("Authorization", admin_bearer.as_str())],
        "",
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(probe.calls(), vec![(user, expected), (user, expected)]);
    assert!(
        state
            .keys
            .list()
            .expect("list")
            .iter()
            .all(|info| info.id != key.info.id),
        "successful retry removes key record"
    );
    let (status, _, _) = request(
        addr,
        "DELETE",
        &format!("/admin/keys/{}", key.info.id),
        &[("Authorization", admin_bearer.as_str())],
        "",
    )
    .await;
    assert_eq!(status, 404);

    server.abort();
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn delete_with_sibling_key_still_purges_and_keeps_sibling() {
    let dir = temp_dir("delete-sibling");
    let (keys, admin_bearer) = open_admin_keys(&dir);
    let user = 94u32;
    let key_a = keys.add_key(Some(user), false, false).expect("key a");
    let key_b = keys.add_key(Some(user), false, false).expect("key b");
    let probe = Arc::new(PurgeProbe::new(PurgeMode::Ack));
    let state = make_state(
        keys,
        probe.clone(),
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig {
            served_model: "deepseek-v4.1".to_owned(),
            ..AppConfig::default()
        },
    );
    let expected = expected_canonical_scope(&state, user);
    state
        .cache
        .lock()
        .expect("cache")
        .insert_checkpoint(
            user,
            model_scope_id("deepseek-v4.1"),
            common::tokenizer().hash(),
            vec![1, 2, 3],
        )
        .expect("checkpoint");
    let (addr, server) = spawn(state.clone()).await;
    let (status, _, _) = request(
        addr,
        "DELETE",
        &format!("/admin/keys/{}", key_a.info.id),
        &[("Authorization", admin_bearer.as_str())],
        "",
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(probe.calls(), vec![(user, expected)]);
    assert_eq!(state.cache.lock().expect("cache").checkpoint_count(), 0);
    let bearer_b = format!("Bearer {}", key_b.raw_key);
    let (status, _, _) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer_b.as_str())],
        r#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"hello halo"}],"max_tokens":4}"#,
    )
    .await;
    assert_eq!(status, 200, "sibling key remains usable");
    let (status, _, _) = request(
        addr,
        "DELETE",
        &format!("/admin/keys/{}", key_a.info.id),
        &[("Authorization", admin_bearer.as_str())],
        "",
    )
    .await;
    assert_eq!(status, 404);

    server.abort();
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn cold_startup_revoke_starts_worker_and_propagates_purge_failure() {
    let dir = temp_dir("cold-startup");
    let engine = Box::new(FfiPurgeEngine {
        purge_status: AtomicI32::new(4),
        purged: Mutex::new(Vec::new()),
    });
    let ctx = (&*engine as *const FfiPurgeEngine as *mut FfiPurgeEngine).cast::<c_void>();
    let backend =
        unsafe { FfiBackend::new(ctx, ffi_mock_step) }.with_purge_scope(ffi_mock_purge_scope);
    let (keys, admin_bearer) = open_admin_keys(&dir);
    let user = 95u32;
    let key = keys.add_key(Some(user), false, false).expect("key");
    let state = make_state(
        keys,
        Arc::new(backend),
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig {
            served_model: "deepseek-v4.1".to_owned(),
            ..AppConfig::default()
        },
    );
    let expected = expected_canonical_scope(&state, user);
    let scheduler = state.scheduler.clone();
    let (addr, server) = spawn(state).await;
    let (status, _, _) = request(
        addr,
        "POST",
        &format!("/admin/keys/{}/revoke", key.info.id),
        &[("Authorization", admin_bearer.as_str())],
        "",
    )
    .await;
    assert_eq!(status, 503);
    assert!(!scheduler.backend_available());
    let bearer = format!("Bearer {}", key.raw_key);
    let (auth_status, _, _) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        r#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"hello halo"}],"max_tokens":4}"#,
    )
    .await;
    assert_eq!(auth_status, 401);
    server.abort();
    let _ = server.await;
    assert_eq!(*engine.purged.lock().expect("purged"), vec![expected]);
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn alias_model_requests_bind_to_canonical_scope_on_revoke() {
    let dir = temp_dir("alias-canonical");
    let engine = Box::new(FfiPurgeEngine {
        purge_status: AtomicI32::new(0),
        purged: Mutex::new(Vec::new()),
    });
    let ctx = (&*engine as *const FfiPurgeEngine as *mut FfiPurgeEngine).cast::<c_void>();
    let backend =
        unsafe { FfiBackend::new(ctx, ffi_mock_step) }.with_purge_scope(ffi_mock_purge_scope);
    let (keys, admin_bearer) = open_admin_keys(&dir);
    let user = 96u32;
    let key = keys.add_key(Some(user), false, false).expect("key");
    let state = make_state(
        keys,
        Arc::new(backend),
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig {
            served_model: "canonical-model".to_owned(),
            ..AppConfig::default()
        },
    );
    let expected = expected_canonical_scope(&state, user);
    let (addr, server) = spawn(state).await;
    let bearer = format!("Bearer {}", key.raw_key);
    let (status, _, _) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        r#"{"model":"alias-model","messages":[{"role":"user","content":"hello halo"}],"max_tokens":1}"#,
    )
    .await;
    assert_eq!(status, 200);
    let (status, _, _) = request(
        addr,
        "POST",
        &format!("/admin/keys/{}/revoke", key.info.id),
        &[("Authorization", admin_bearer.as_str())],
        "",
    )
    .await;
    assert_eq!(status, 200);
    server.abort();
    let _ = server.await;
    assert_eq!(
        *engine.purged.lock().expect("purged"),
        vec![expected],
        "alias request must track/purge exactly the canonical scope"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn revoke_failed_fence_stays_closed_until_successful_retry() {
    let dir = temp_dir("revoke-retry-fence");
    let (keys, admin_bearer) = open_admin_keys(&dir);
    let user = 97u32;
    let key = keys.add_key(Some(user), false, false).expect("key");
    let probe = Arc::new(PurgeProbe::new(PurgeMode::ErrorOnce));
    let state = make_state(
        keys,
        probe.clone(),
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig {
            served_model: "deepseek-v4.1".to_owned(),
            ..AppConfig::default()
        },
    );
    let expected = expected_canonical_scope(&state, user);
    {
        let mut cache = state.cache.lock().expect("cache");
        cache
            .insert_checkpoint(
                user,
                model_scope_id("deepseek-v4.1"),
                common::tokenizer().hash(),
                vec![1, 2, 3],
            )
            .expect("checkpoint");
        cache.observe_prefix_divergence(
            user,
            model_scope_id("deepseek-v4.1"),
            common::tokenizer().hash(),
            &[1, 2, 3, 4],
            None,
        );
    }
    let coalesce_key = CoalesceKey {
        owner: user,
        model: model_scope_id("deepseek-v4.1"),
        tokenizer: common::tokenizer().hash(),
        prefix_hash: [1u8; 32],
    };
    let old_leader = match state.coalescer.claim(coalesce_key) {
        Claim::Leader(guard) => guard,
        _ => panic!("leader before revoke"),
    };
    let (addr, server) = spawn(state.clone()).await;
    let path = format!("/admin/keys/{}/revoke", key.info.id);

    let (status, _, _) = request(
        addr,
        "POST",
        &path,
        &[("Authorization", admin_bearer.as_str())],
        "",
    )
    .await;
    assert_eq!(status, 503);
    assert_eq!(probe.calls(), vec![(user, expected)]);
    {
        let cache = state.cache.lock().expect("cache");
        assert!(cache.is_purge_pending(user), "fence survives failure");
        assert_eq!(cache.checkpoint_count(), 0);
        assert_eq!(cache.divergence_scope_count(), 0);
    }
    assert!(matches!(state.coalescer.claim(coalesce_key), Claim::Denied));

    let (status, _, _) = request(
        addr,
        "POST",
        &path,
        &[("Authorization", admin_bearer.as_str())],
        "",
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(probe.calls(), vec![(user, expected), (user, expected)]);
    assert!(!state.cache.lock().expect("cache").is_purge_pending(user));
    assert!(
        matches!(state.coalescer.claim(coalesce_key), Claim::Leader(_)),
        "post-recovery access allowed"
    );
    drop(old_leader);

    server.abort();
    let _ = fs::remove_dir_all(&dir);
}

struct PanicFlushSink;
impl TokenSink for PanicFlushSink {
    fn emit(&self, _id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
        true
    }

    fn flush(&self) {
        panic!("synthetic worker sink panic");
    }
}

#[tokio::test]
async fn worker_thread_panic_makes_http_revoke_503() {
    let dir = temp_dir("worker-panic");
    let engine = Box::new(FfiPurgeEngine {
        purge_status: AtomicI32::new(0),
        purged: Mutex::new(Vec::new()),
    });
    let ctx = (&*engine as *const FfiPurgeEngine as *mut FfiPurgeEngine).cast::<c_void>();
    let backend =
        unsafe { FfiBackend::new(ctx, ffi_mock_step) }.with_revoke_scope(ffi_mock_purge_scope);
    let (keys, admin_bearer) = open_admin_keys(&dir);
    let user = 98u32;
    let key = keys.add_key(Some(user), false, false).expect("key");
    let auth = keys.verify(&key.raw_key).expect("auth");
    let state = make_state(
        keys,
        Arc::new(backend),
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig {
            served_model: "deepseek-v4.1".to_owned(),
            ..AppConfig::default()
        },
    );
    let panic_result = state.scheduler.submit_batch(
        &auth,
        user,
        "deepseek-v4.1",
        vec![1, 2, 3],
        4,
        false,
        None,
        None,
        Arc::new(AtomicBool::new(false)),
        &PanicFlushSink,
    );
    assert!(panic_result.is_err(), "worker panic fails request");
    assert!(
        !state.scheduler.backend_available(),
        "worker panic breaks backend"
    );
    let (addr, server) = spawn(state).await;
    let (status, _, _) = request(
        addr,
        "POST",
        &format!("/admin/keys/{}/revoke", key.info.id),
        &[("Authorization", admin_bearer.as_str())],
        "",
    )
    .await;
    assert_eq!(status, 503, "HTTP revoke maps worker panic to 503");
    server.abort();
    let _ = server.await;
    assert!(engine.purged.lock().expect("purged").is_empty());
    let _ = fs::remove_dir_all(&dir);
}

struct SerialPurgeProbe {
    entered: (Mutex<bool>, std::sync::Condvar),
    release: (Mutex<bool>, std::sync::Condvar),
    calls: Mutex<Vec<(u32, u64)>>,
}

impl SerialPurgeProbe {
    fn calls(&self) -> Vec<(u32, u64)> {
        self.calls.lock().expect("calls").clone()
    }
}

impl Backend for SerialPurgeProbe {
    fn submit_batch(
        &self,
        _ticket: &DispatchTicket,
        _request: &BatchRequest,
        _sink: &dyn TokenSink,
    ) -> Result<BatchResult, BackendError> {
        Err(BackendError::Unavailable)
    }

    fn try_purge_sessions(
        &self,
        user_id: u32,
        canonical_scope: u64,
    ) -> Result<usize, BackendError> {
        let index = {
            let mut calls = self.calls.lock().expect("calls");
            calls.push((user_id, canonical_scope));
            calls.len() - 1
        };
        if index == 0 {
            {
                let (flag, cv) = &self.entered;
                *flag.lock().expect("entered") = true;
                cv.notify_all();
            }
            let (flag, cv) = &self.release;
            let mut released = flag.lock().expect("release");
            while !*released {
                released = cv.wait(released).expect("release wait");
            }
        }
        Ok(0)
    }
}

#[tokio::test]
async fn concurrent_admin_revokes_serialize_and_never_split_fences() {
    let dir = temp_dir("serialized-revoke");
    let (keys, admin_bearer) = open_admin_keys(&dir);
    let user = 111u32;
    let key = keys.add_key(Some(user), false, false).expect("key");
    let probe = Arc::new(SerialPurgeProbe {
        entered: (Mutex::new(false), std::sync::Condvar::new()),
        release: (Mutex::new(false), std::sync::Condvar::new()),
        calls: Mutex::new(Vec::new()),
    });
    let state = make_state(
        keys,
        probe.clone(),
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig {
            served_model: "deepseek-v4.1".to_owned(),
            ..AppConfig::default()
        },
    );
    let expected = expected_canonical_scope(&state, user);
    let (addr, server) = spawn(state.clone()).await;
    let path = format!("/admin/keys/{}/revoke", key.info.id);
    let first_admin = admin_bearer.clone();
    let first_path = path.clone();
    let first = tokio::spawn(async move {
        request(
            addr,
            "POST",
            &first_path,
            &[("Authorization", first_admin.as_str())],
            "",
        )
        .await
        .0
    });
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        if *probe.entered.0.lock().expect("entered") {
            break;
        }
        assert!(std::time::Instant::now() < deadline, "first purge starts");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    let second_admin = admin_bearer.clone();
    let second_path = path.clone();
    let second = tokio::spawn(async move {
        request(
            addr,
            "POST",
            &second_path,
            &[("Authorization", second_admin.as_str())],
            "",
        )
        .await
        .0
    });
    tokio::time::sleep(Duration::from_millis(25)).await;
    assert_eq!(
        probe.calls(),
        vec![(user, expected)],
        "second admin request must wait for first detached purge"
    );
    {
        let (flag, cv) = &probe.release;
        *flag.lock().expect("release") = true;
        cv.notify_all();
    }
    let first_status = first.await.expect("first join");
    let second_status = second.await.expect("second join");
    assert_eq!(first_status, 200);
    assert_eq!(second_status, 200);
    assert_eq!(probe.calls(), vec![(user, expected), (user, expected)]);
    assert!(!state.cache.lock().expect("cache").is_purge_pending(user));
    server.abort();
    let _ = server.await;
    let _ = fs::remove_dir_all(&dir);
}
