mod common;

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::{dechunk, temp_dir, tokenizer};
use halomesh_control_plane::ffi::{
    Backend, FfiBackend, HmRuntimeImage, HmStepBatch, HmTokenCb, HmTokenEvent, ImageRecord,
    LatencyBudget, LiveFabricConfig, LiveRuntimeBackend, LiveRuntimeConfig, SamplingParams,
    StringSink, UnavailableArmor, UnavailableAudio, model_scope_id, prefix_scope_hash,
};
use halomesh_control_plane::http::{AppConfig, AppState, build_router};
use halomesh_control_plane::keys::{AuthContext, KeyStore};
use halomesh_control_plane::metrics::Metrics;
use halomesh_control_plane::prefix::{PrefixCache, PrefixCoalescer};
use halomesh_control_plane::scheduler::{Scheduler, SchedulerConfig};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

#[derive(Default)]
struct HttpProbe {
    scoped: Mutex<Vec<(u32, u64)>>,
    purged: Mutex<Vec<u64>>,
    indices: Mutex<HashMap<u32, u32>>,
    purge_status: AtomicI32,
    steps: AtomicU64,
}

impl HttpProbe {
    fn new() -> Box<Self> {
        Box::new(Self::default())
    }
}

unsafe extern "C" fn probe_step(
    ctx: *mut c_void,
    batch: *const HmStepBatch,
    cb: HmTokenCb,
    user_data: *mut c_void,
) -> i32 {
    let probe = unsafe { &*(ctx as *const HttpProbe) };
    let batch = unsafe { &*batch };
    probe.steps.fetch_add(1, Ordering::Relaxed);
    for idx in 0..batch.n_slots as usize {
        let slot = batch.slots[idx];
        if slot.kind == halomesh_control_plane::ffi::HM_STEP_KIND_CANCEL {
            continue;
        }
        let index = {
            let mut indices = probe.indices.lock().expect("indices");
            let entry = indices.entry(slot.seq_id).or_insert(0);
            let value = *entry;
            *entry += 1;
            value
        };
        let text = b"ok";
        let event = HmTokenEvent {
            seq_id: slot.seq_id,
            token_id: 7,
            index,
            flags: halomesh_control_plane::ffi::HM_TOKEN_FLAG_FINAL,
            step_id: batch.step_id,
            text: text.as_ptr().cast(),
            text_len: text.len() as u32,
            slot_index: idx as u32,
        };
        if unsafe { cb(user_data, &event) } != 0 {
            return 9;
        }
    }
    0
}

unsafe extern "C" fn probe_set_images_scoped(
    ctx: *mut c_void,
    seq_id: u32,
    scope_hash: u64,
    _images: *const HmRuntimeImage,
    _n_images: u32,
) -> i32 {
    let probe = unsafe { &*(ctx as *const HttpProbe) };
    probe
        .scoped
        .lock()
        .expect("scoped")
        .push((seq_id, scope_hash));
    0
}

unsafe extern "C" fn probe_purge_scope(ctx: *mut c_void, scope_hash: u64) -> i32 {
    let probe = unsafe { &*(ctx as *const HttpProbe) };
    probe.purged.lock().expect("purged").push(scope_hash);
    probe.purge_status.load(Ordering::Acquire)
}

fn make_backend(probe: &HttpProbe) -> (Arc<FfiBackend>, Arc<dyn Backend>) {
    let ctx = (probe as *const HttpProbe as *mut HttpProbe).cast::<c_void>();
    // SAFETY: the caller keeps `probe` alive until every backend clone is
    // dropped; callbacks only touch `HttpProbe` and never unwind.
    let concrete = Arc::new(
        unsafe { FfiBackend::new(ctx, probe_step) }
            .with_set_seq_images_scoped(probe_set_images_scoped)
            .with_purge_scope(probe_purge_scope),
    );
    let dynamic: Arc<dyn Backend> = concrete.clone();
    (concrete, dynamic)
}

fn make_state(keys: Arc<KeyStore>, backend: Arc<dyn Backend>, served_model: &str) -> AppState {
    let tok = tokenizer();
    let budget = common::large_budget();
    let cache = Arc::new(Mutex::new(PrefixCache::new(budget.clone())));
    let scheduler_config = SchedulerConfig {
        tokenizer_fingerprint: tok.hash(),
        ..SchedulerConfig::default()
    };
    let scheduler = Arc::new(Scheduler::new(
        keys.clone(),
        budget,
        backend,
        scheduler_config,
    ));
    AppState {
        keys,
        cache,
        coalescer: Arc::new(PrefixCoalescer::new()),
        scheduler,
        armor: Arc::new(UnavailableArmor),
        audio: Arc::new(UnavailableAudio),
        metrics: Arc::new(Metrics::new()),
        tokenizer: tok,
        config: AppConfig {
            served_model: served_model.to_owned(),
            ..AppConfig::default()
        },
    }
}

fn image() -> ImageRecord {
    ImageRecord {
        digest: [9u8; 32],
        media_type: "image/png".to_owned(),
        data: vec![1, 2, 3, 4],
        detail: None,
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

fn auth_for(keys: &Arc<KeyStore>, raw: &str) -> AuthContext {
    keys.verify(raw).expect("verify user key")
}

#[test]
fn every_admitted_model_scope_is_purged_without_silent_cap_drop() {
    let dir = temp_dir("vision-scope-cap");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let created = keys.add_key(Some(77), false, false).expect("user key");
    let auth = auth_for(&keys, &created.raw_key);
    let probe = HttpProbe::new();
    let (_concrete, backend) = make_backend(&probe);
    let state = make_state(keys, backend.clone(), "canonical-loaded-model");

    for index in 0..65 {
        let sink = StringSink::default();
        let model = if index == 0 {
            "halomesh-model".to_owned()
        } else {
            format!("model-alias-{index}")
        };
        let result = state.scheduler.submit_batch_with_images(
            &auth,
            77,
            &model,
            vec![10, 20, 30, 40],
            8,
            SamplingParams::default(),
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            vec![image()],
            &sink,
        );
        let _ = result;
    }
    let _ = state.scheduler.purge_user(77);

    let scoped = probe.scoped.lock().expect("scoped").clone();
    let purged = probe.purged.lock().expect("purged").clone();
    assert!(!scoped.is_empty(), "vision requests must reach the engine");
    for (_, scope) in &scoped {
        assert_ne!(*scope, 0, "admitted scope must never be the 0 sentinel");
        assert!(
            purged.contains(scope),
            "every admitted scope must be purged on revoke; missing {scope:#x} from {purged:?}"
        );
    }

    drop(state);
    drop(backend);
    drop(_concrete);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn revocation_during_a_step_stops_token_delivery() {
    use halomesh_control_plane::ffi::{
        BackendError, BatchRequest, BatchResult, DispatchTicket, TokenSink,
    };
    struct RevokeAtStep(Arc<KeyStore>, u64);
    impl Backend for RevokeAtStep {
        fn submit_batch(
            &self,
            _: &DispatchTicket,
            _: &BatchRequest,
            sink: &dyn TokenSink,
        ) -> Result<BatchResult, BackendError> {
            assert!(sink.emit(2, "before", 0, 0));
            assert!(self.0.revoke(self.1).expect("revoke"));
            let _ = sink.emit(3, "after", 1, 0);
            Err(BackendError::Cancelled)
        }
    }
    let dir = temp_dir("gate-at-step");
    let keys = Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).unwrap());
    let created = keys.add_key(Some(77), false, false).unwrap();
    let auth = auth_for(&keys, &created.raw_key);
    let backend = Arc::new(RevokeAtStep(keys.clone(), created.info.id));
    let state = make_state(keys, backend, "loaded");
    let sink = StringSink::default();
    let result = state.scheduler.submit_batch(
        &auth,
        77,
        "loaded",
        vec![10, 20],
        8,
        false,
        None,
        None,
        Arc::new(AtomicBool::new(false)),
        &sink,
    );
    assert!(result.is_err());
    assert_eq!(*sink.token_ids.lock().unwrap(), vec![2]);
    drop(state);
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn configured_model_allowlist_rejects_unknown_alias() {
    check_model_allowlist("canonical-loaded-model").await;
    check_model_allowlist(&AppConfig::default().served_model).await;
}

async fn check_model_allowlist(model: &str) {
    let dir = temp_dir("vision-model-allowlist");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let created = keys.add_key(Some(77), false, false).expect("user key");
    let bearer = format!("Bearer {}", created.raw_key);
    let probe = HttpProbe::new();
    let (_concrete, backend) = make_backend(&probe);
    let state = make_state(keys, backend.clone(), model);
    let (addr, server) = spawn(state).await;

    let canonical = r#"{"model":"canonical-loaded-model","messages":[{"role":"user","content":"hello halo"}],"max_tokens":8}"#;
    let (status, _, _) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        &canonical.replace("canonical-loaded-model", model),
    )
    .await;
    assert_eq!(status, 200, "configured served model must be accepted");

    let alias = r#"{"model":"alias-escape-model","messages":[{"role":"user","content":"hello halo"}],"max_tokens":8}"#;
    let (status, _, body) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        alias,
    )
    .await;
    assert_eq!(
        status, 400,
        "unconfigured model alias must be rejected, got {status}: {body}"
    );

    server.abort();
    drop(_concrete);
    drop(backend);
    let _ = std::fs::remove_dir_all(&dir);
}

async fn run_failed_revoke(status: i32) {
    let dir = temp_dir("vision-purge-status");
    let admin_key = "hm1_admin_key_for_tests_0123456789abcdef";
    let keys = Arc::new(
        KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), Some(admin_key)).expect("keys"),
    );
    let created = keys.add_key(Some(77), false, false).expect("user key");
    let user_bearer = format!("Bearer {}", created.raw_key);
    let admin_bearer = format!("Bearer {admin_key}");
    let probe = HttpProbe::new();
    let (concrete, backend) = make_backend(&probe);
    let state = make_state(keys.clone(), backend.clone(), "canonical-loaded-model");
    let tok_hash = state.tokenizer.hash();
    let expected_scope = prefix_scope_hash(77, model_scope_id("canonical-loaded-model"), &tok_hash);
    let cache = state.cache.clone();
    let (addr, server) = spawn(state.clone()).await;

    let canonical = r#"{"model":"canonical-loaded-model","messages":[{"role":"user","content":"hello halo"}],"max_tokens":8}"#;
    let (code, _, body) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", user_bearer.as_str())],
        canonical,
    )
    .await;
    assert_eq!(code, 200, "canonical request failed: {body}");

    probe.purge_status.store(status, Ordering::Release);
    let (code, _, body) = request(
        addr,
        "POST",
        &format!("/admin/keys/{}/revoke", created.info.id),
        &[("Authorization", admin_bearer.as_str())],
        "",
    )
    .await;
    assert_eq!(
        code, 500,
        "purge status {status} must surface HTTP 500, got {code}: {body}"
    );
    assert!(
        !concrete.is_available(),
        "purge status {status} must latch the backend broken"
    );
    assert!(
        cache.lock().expect("cache").is_purge_pending(77),
        "failed purge must keep the pending-purge fence armed"
    );
    let first_calls = probe.purged.lock().expect("purged").clone();
    assert!(
        first_calls.contains(&expected_scope),
        "canonical scope must have been submitted for purge: {first_calls:?}"
    );

    probe.purge_status.store(0, Ordering::Release);
    let scheduler = state.scheduler.clone();
    tokio::task::spawn_blocking(move || scheduler.purge_user(77))
        .await
        .expect("join purge retry");
    let all_calls = probe.purged.lock().expect("purged").clone();
    assert!(
        all_calls
            .iter()
            .filter(|&&scope| scope == expected_scope)
            .count()
            >= 2,
        "failed purge must retain user_scopes until a successful retry: {all_calls:?}"
    );

    server.abort();
    drop(state);
    drop(backend);
    drop(concrete);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn failed_revoke_propagates_positive_engine_statuses() {
    for status in [5, 9] {
        run_failed_revoke(status).await;
    }
}

#[tokio::test]
async fn admin_delete_key_propagates_purge_failure() {
    let dir = temp_dir("vision-delete-status");
    let admin_key = "hm1_admin_key_for_tests_0123456789abcdef";
    let keys = Arc::new(
        KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), Some(admin_key)).expect("keys"),
    );
    let created = keys.add_key(Some(77), false, false).expect("user key");
    let user_bearer = format!("Bearer {}", created.raw_key);
    let admin_bearer = format!("Bearer {admin_key}");
    let probe = HttpProbe::new();
    let (concrete, backend) = make_backend(&probe);
    let state = make_state(keys, backend.clone(), "canonical-loaded-model");
    let (addr, server) = spawn(state).await;

    let canonical = r#"{"model":"canonical-loaded-model","messages":[{"role":"user","content":"hello halo"}],"max_tokens":8}"#;
    let (code, _, body) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", user_bearer.as_str())],
        canonical,
    )
    .await;
    assert_eq!(code, 200, "canonical request failed: {body}");

    probe.purge_status.store(5, Ordering::Release);
    let (code, _, body) = request(
        addr,
        "DELETE",
        &format!("/admin/keys/{}", created.info.id),
        &[("Authorization", admin_bearer.as_str())],
        "",
    )
    .await;
    assert_eq!(
        code, 500,
        "delete must propagate purge failure as HTTP 500, got {code}: {body}"
    );

    server.abort();
    drop(backend);
    drop(concrete);
    let _ = std::fs::remove_dir_all(&dir);
}

fn build_stub_lib(
    dir: &std::path::Path,
    name: &str,
    with_scoped: bool,
    with_purge: bool,
) -> PathBuf {
    let source = dir.join(format!("{name}.c"));
    let library = dir.join(format!("lib{name}.so"));
    let c_source = r#"
#include <stdint.h>
__attribute__((visibility("default"))) int hm_engine_create(const void *cfg, void **out) {
    (void)cfg;
    *out = (void *)(uintptr_t)0x1234;
    return 0;
}
__attribute__((visibility("default"))) void hm_engine_destroy(void *engine) { (void)engine; }
__attribute__((visibility("default"))) int hm_engine_load_shards(void *engine, const void *req, void *out) {
    (void)engine; (void)req; (void)out;
    return 0;
}
__attribute__((visibility("default"))) int hm_engine_step_batch(void *engine, const void *batch, void *cb, void *user) {
    (void)engine; (void)batch; (void)cb; (void)user;
    return 0;
}
__attribute__((visibility("default"))) int hm_engine_connect_fabric(void *engine, const void *cfg) {
    (void)engine; (void)cfg;
    return 0;
}
#ifdef WITH_SCOPED
__attribute__((visibility("default"))) int hm_engine_set_seq_images_scoped(
    void *engine, unsigned seq_id, unsigned long long scope, const void *images, unsigned n) {
    (void)engine; (void)seq_id; (void)scope; (void)images; (void)n;
    return 0;
}
#endif
#ifdef WITH_PURGE
__attribute__((visibility("default"))) int hm_engine_purge_scope(
    void *engine, unsigned long long scope) {
    (void)engine; (void)scope;
    return 0;
}
#endif
"#;
    std::fs::write(&source, c_source).expect("write stub source");
    let mut command = None;
    for candidate in ["cc", "gcc", "clang"] {
        if std::process::Command::new(candidate)
            .arg("--version")
            .output()
            .is_ok()
        {
            command = Some(candidate);
            break;
        }
    }
    let compiler = command.expect("a C compiler is required for the symbol-skew fixture");
    let mut cmd = std::process::Command::new(compiler);
    cmd.arg("-shared")
        .arg("-fPIC")
        .arg("-O2")
        .arg("-o")
        .arg(&library)
        .arg(&source);
    if with_scoped {
        cmd.arg("-DWITH_SCOPED");
    }
    if with_purge {
        cmd.arg("-DWITH_PURGE");
    }
    let output = cmd.output().expect("run C compiler");
    assert!(
        output.status.success(),
        "C stub compile failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    library
}

fn runtime_config(lib: PathBuf, dir: &std::path::Path) -> LiveRuntimeConfig {
    let index = dir.join("index.bin");
    let tokenizer_path = dir.join("tokenizer.json");
    let text = dir.join("text.bin");
    std::fs::write(&index, b"index").expect("index");
    std::fs::write(&tokenizer_path, b"{}").expect("tokenizer");
    std::fs::write(&text, b"text").expect("text");
    LiveRuntimeConfig {
        lib_path: lib.to_string_lossy().into_owned(),
        index_path: index.to_string_lossy().into_owned(),
        tokenizer_path: tokenizer_path.to_string_lossy().into_owned(),
        text_shard: text.to_string_lossy().into_owned(),
        mtp_shard: None,
        vision_shard: None,
        kv_pool_bytes: 0,
        hot_cache_bytes: 0,
        load_queue_depth: 1,
        verify_shards: false,
        spec_enabled: false,
        mixed_batch: false,
        max_batch_seqs: 1,
        latency_budget: LatencyBudget::default(),
        solo_prefill_chunk: 4096,
        session_max_parked: 1,
        session_ttl: Duration::from_secs(1),
        fabric: LiveFabricConfig {
            node_id: 0,
            qps_per_peer: 1,
            timeout_ms: 1000,
            key_path: dir.join("key.pem").to_string_lossy().into_owned(),
            links: Vec::new(),
            engram_layer1_path: None,
            engram_layer14_path: None,
            engram_token_map_path: None,
            engram_hot_bytes: 0,
        },
    }
}

#[test]
fn scoped_symbol_and_purge_symbol_must_appear_together() {
    let dir = temp_dir("vision-symbol-skew");
    let scoped_only = build_stub_lib(&dir, "scoped_only", true, false);
    let purge_only = build_stub_lib(&dir, "purge_only", false, true);
    let both = build_stub_lib(&dir, "both_symbols", true, true);

    let err = LiveRuntimeBackend::open(&runtime_config(scoped_only, &dir))
        .err()
        .expect("scoped symbol without purge must fail startup");
    assert!(!err.is_empty(), "skew error must explain the mismatch");

    let err = LiveRuntimeBackend::open(&runtime_config(purge_only, &dir))
        .err()
        .expect("purge symbol without scoped symbol must fail startup");
    assert!(!err.is_empty(), "skew error must explain the mismatch");

    let backend = LiveRuntimeBackend::open(&runtime_config(both, &dir))
        .expect("matching optional symbols must open");
    assert!(backend.is_available());

    drop(backend);
    let _ = std::fs::remove_dir_all(&dir);
}
