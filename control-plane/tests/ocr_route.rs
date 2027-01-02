use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use base64::Engine as _;
use halomesh_control_plane::ffi::{MockBackend, UnavailableArmor, UnavailableAudio};
use halomesh_control_plane::http::{AppConfig, AppState, build_router};
use halomesh_control_plane::keys::KeyStore;
use halomesh_control_plane::metrics::Metrics;
use halomesh_control_plane::ocr::{
    OcrCall, OcrCapabilities, OcrCropRequest, OcrEngine, OcrEngineCrop, OcrEngineError,
    OcrEnginePage, OcrEngineRegion, OcrExecution, OcrImage, OcrImageFormat, OcrLimits,
    OcrParseRequest, OcrPrecision, OcrPurgeAck, OcrService, OcrTask, OcrUsage,
};
use halomesh_control_plane::prefix::{MemoryBudget, PrefixCache, PrefixCoalescer};
use halomesh_control_plane::scheduler::{Scheduler, SchedulerConfig};
use halomesh_control_plane::tokenizer::HfTokenizer;
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const ADMIN_KEY: &str = "hm1_admin_key_for_ocr_tests_0123456789abcdef";
const MODEL: &str = "test-ocr";
const MINIMAL_TOKENIZER: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}"#;

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let mut dir = std::env::temp_dir();
    dir.push(format!(
        "halomesh-ocr-{label}-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).expect("temp dir");
    dir
}

fn key_store(dir: &std::path::Path) -> Arc<KeyStore> {
    Arc::new(
        KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), Some(ADMIN_KEY))
            .expect("key store"),
    )
}

fn png_header(width: u32, height: u32) -> Vec<u8> {
    let mut bytes = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    bytes.extend_from_slice(&[0, 0, 0, 13]);
    bytes.extend_from_slice(b"IHDR");
    bytes.extend_from_slice(&width.to_be_bytes());
    bytes.extend_from_slice(&height.to_be_bytes());
    bytes.extend_from_slice(&[8, 2, 0, 0, 0]);
    bytes.extend_from_slice(&[0, 0, 0, 0]);
    bytes
}

fn sha16(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest[..8]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn valid_caps() -> OcrCapabilities {
    OcrCapabilities {
        available: true,
        model: MODEL.to_owned(),
        execution: OcrExecution::Cpu,
        layout_precision: OcrPrecision::F32,
        recognition_precision: OcrPrecision::Bf16,
        native_weights: true,
        purge_supported: true,
        layout_attached: true,
        tasks: OcrTask::ALL.to_vec(),
    }
}

#[derive(Debug, Clone)]
struct CallLog {
    owner: u32,
    route: &'static str,
    task: OcrTask,
    format: OcrImageFormat,
    width: u32,
    height: u32,
    image_len: usize,
    image_sha: String,
    request_id: u64,
    scope_hash: u64,
}

#[derive(Debug, Clone)]
struct PurgeLog {
    owner: u32,
    scopes: Vec<u64>,
    active_for_owner_at_ack: usize,
    active_total_at_ack: usize,
}

#[derive(Default)]
struct GateState {
    hold: bool,
    started: Vec<CallLog>,
    active: usize,
    max_active: usize,
    owner_active: HashMap<u32, usize>,
    owner_max_active: HashMap<u32, usize>,
    purges: Vec<PurgeLog>,
    parse_error: Option<OcrEngineError>,
    fail_purge: bool,
    bad_ack: bool,
}

struct Gate {
    state: Mutex<GateState>,
    cv: Condvar,
}

impl Gate {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(GateState::default()),
            cv: Condvar::new(),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, GateState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn set_hold(&self, hold: bool) {
        let mut state = self.lock();
        state.hold = hold;
        self.cv.notify_all();
    }

    fn release_all(&self) {
        self.set_hold(false);
    }

    fn started_count(&self) -> usize {
        self.lock().started.len()
    }

    fn started_owners(&self) -> Vec<u32> {
        self.lock().started.iter().map(|call| call.owner).collect()
    }

    fn calls(&self) -> Vec<CallLog> {
        self.lock().started.clone()
    }

    fn max_active(&self) -> usize {
        self.lock().max_active
    }

    fn owner_max_active(&self, owner: u32) -> usize {
        self.lock()
            .owner_max_active
            .get(&owner)
            .copied()
            .unwrap_or(0)
    }

    fn purge_logs(&self) -> Vec<PurgeLog> {
        self.lock().purges.clone()
    }

    fn set_parse_error(&self, error: Option<OcrEngineError>) {
        self.lock().parse_error = error;
    }

    fn set_fail_purge(&self, fail: bool) {
        self.lock().fail_purge = fail;
    }
}

struct CallGuard {
    gate: Arc<Gate>,
    owner: u32,
}

impl Drop for CallGuard {
    fn drop(&mut self) {
        let mut state = self.gate.lock();
        state.active = state.active.saturating_sub(1);
        if let Some(active) = state.owner_active.get_mut(&self.owner) {
            *active = active.saturating_sub(1);
        }
        self.gate.cv.notify_all();
    }
}

fn enter_call(
    gate: &Arc<Gate>,
    call: &OcrCall<'_>,
    route: &'static str,
    task: OcrTask,
    image: &OcrImage<'_>,
) -> CallGuard {
    let log = CallLog {
        owner: call.owner,
        route,
        task,
        format: image.format,
        width: image.width,
        height: image.height,
        image_len: image.bytes.len(),
        image_sha: sha16(image.bytes),
        request_id: call.request_id,
        scope_hash: call.scope_hash,
    };
    let mut state = gate.lock();
    state.started.push(log);
    state.active += 1;
    state.max_active = state.max_active.max(state.active);
    let owner_active = {
        let active = state.owner_active.entry(call.owner).or_insert(0);
        *active += 1;
        *active
    };
    let owner_max = state.owner_max_active.entry(call.owner).or_insert(0);
    *owner_max = (*owner_max).max(owner_active);
    gate.cv.notify_all();
    CallGuard {
        gate: gate.clone(),
        owner: call.owner,
    }
}

fn wait_gate(gate: &Gate, call: &OcrCall<'_>) -> Result<(), OcrEngineError> {
    let mut state = gate.lock();
    while state.hold {
        if call.cancel.load(Ordering::Acquire) || Instant::now() >= call.deadline {
            return Err(OcrEngineError::Cancelled);
        }
        let (guard, _) = gate
            .cv
            .wait_timeout(state, Duration::from_millis(5))
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state = guard;
    }
    drop(state);
    if call.cancel.load(Ordering::Acquire) || Instant::now() >= call.deadline {
        return Err(OcrEngineError::Cancelled);
    }
    Ok(())
}

struct SyntheticEngine {
    caps: OcrCapabilities,
    gate: Arc<Gate>,
}

impl SyntheticEngine {
    fn new() -> Arc<Self> {
        Self::with_caps(valid_caps())
    }

    fn with_caps(caps: OcrCapabilities) -> Arc<Self> {
        Arc::new(Self {
            caps,
            gate: Gate::new(),
        })
    }
}

impl OcrEngine for SyntheticEngine {
    fn capabilities(&self) -> OcrCapabilities {
        self.caps.clone()
    }

    fn parse_page(
        &self,
        call: &OcrCall<'_>,
        request: &OcrParseRequest<'_>,
    ) -> Result<OcrEnginePage, OcrEngineError> {
        let _guard = enter_call(&self.gate, call, "parse", request.task, &request.image);
        wait_gate(&self.gate, call)?;
        let error = self.gate.lock().parse_error.clone();
        if let Some(error) = error {
            return Err(error);
        }
        let sha = sha16(request.image.bytes);
        let owner = call.owner;
        let header = format!(
            "header owner={owner} task={} sha={sha}",
            request.task.as_str()
        );
        let body = format!(
            "body owner={owner} task={} sha={sha} w={} h={}",
            request.task.as_str(),
            request.image.width,
            request.image.height
        );
        Ok(OcrEnginePage {
            regions: vec![
                OcrEngineRegion {
                    reading_order: 1,
                    class_id: 4,
                    suggested_task: request.task,
                    score: 0.75,
                    bbox_xyxy: [1.0, 2.0, 30.0, 40.0],
                    quad_xy: [1.0, 2.0, 30.0, 2.0, 30.0, 40.0, 1.0, 40.0],
                    is_rectified: false,
                    text: body.clone(),
                    token_ids: vec![11, 12],
                },
                OcrEngineRegion {
                    reading_order: 0,
                    class_id: 0,
                    suggested_task: request.task,
                    score: 0.95,
                    bbox_xyxy: [0.0, 0.0, 29.0, 10.0],
                    quad_xy: [0.0, 0.0, 29.0, 0.0, 29.0, 10.0, 0.0, 10.0],
                    is_rectified: true,
                    text: header.clone(),
                    token_ids: vec![13, 14],
                },
            ],
            markdown: format!("{header}\n\n{body}"),
            usage: OcrUsage {
                input_tokens: 5,
                visual_tokens: 2,
                output_tokens: 4,
            },
        })
    }

    fn recognize_crop(
        &self,
        call: &OcrCall<'_>,
        request: &OcrCropRequest<'_>,
    ) -> Result<OcrEngineCrop, OcrEngineError> {
        let _guard = enter_call(&self.gate, call, "crop", request.task, &request.image);
        wait_gate(&self.gate, call)?;
        let error = self.gate.lock().parse_error.clone();
        if let Some(error) = error {
            return Err(error);
        }
        let sha = sha16(request.image.bytes);
        Ok(OcrEngineCrop {
            text: format!(
                "crop owner={} task={} sha={sha} w={} h={}",
                call.owner,
                request.task.as_str(),
                request.image.width,
                request.image.height
            ),
            token_ids: vec![21, 22],
            usage: OcrUsage {
                input_tokens: 3,
                visual_tokens: 1,
                output_tokens: 2,
            },
        })
    }

    fn purge_owner(&self, owner: u32, scopes: &[u64]) -> Result<OcrPurgeAck, OcrEngineError> {
        let mut state = self.gate.lock();
        // Match the paired C ABI: purge cancels/drains all owner calls before
        // acknowledging. Rust has already set the call cancellation flags.
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let active = state.owner_active.get(&owner).copied().unwrap_or(0);
            if active == 0 {
                break;
            }
            let (guard, timeout) = self
                .gate
                .cv
                .wait_timeout(state, Duration::from_millis(5))
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state = guard;
            if timeout.timed_out() && Instant::now() >= deadline {
                break;
            }
        }
        let active_for_owner_at_ack = state.owner_active.get(&owner).copied().unwrap_or(0);
        let active_total_at_ack = state.active;
        state.purges.push(PurgeLog {
            owner,
            scopes: scopes.to_vec(),
            active_for_owner_at_ack,
            active_total_at_ack,
        });
        let fail_purge = state.fail_purge;
        let bad_ack = state.bad_ack;
        drop(state);
        if fail_purge {
            return Err(OcrEngineError::Failed);
        }
        Ok(OcrPurgeAck {
            owner: if bad_ack {
                owner.wrapping_add(1)
            } else {
                owner
            },
            scopes: scopes.to_vec(),
            scrubbed: true,
        })
    }
}

struct TestApp {
    addr: std::net::SocketAddr,
    server: tokio::task::JoinHandle<()>,
    dir: PathBuf,
}

impl TestApp {
    async fn start(
        keys: Arc<KeyStore>,
        service: Option<Arc<OcrService>>,
        configure: impl FnOnce(&mut AppConfig),
    ) -> Self {
        let dir = temp_dir("app");
        let tokenizer_path = dir.join("tokenizer.json");
        fs::write(&tokenizer_path, MINIMAL_TOKENIZER).expect("write tokenizer");
        let tokenizer = Arc::new(HfTokenizer::from_file(&tokenizer_path).expect("load tokenizer"));
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(512 * 1024 * 1024, 2_000_000, 1_000_000).expect("budget"),
        ));
        let scheduler = Arc::new(Scheduler::new(
            keys.clone(),
            budget.clone(),
            Arc::new(MockBackend::new()),
            SchedulerConfig::default(),
        ));
        let mut config = AppConfig {
            ocr: service,
            ..Default::default()
        };
        configure(&mut config);
        let state = AppState {
            keys: keys.clone(),
            cache: Arc::new(Mutex::new(PrefixCache::new(budget))),
            coalescer: Arc::new(PrefixCoalescer::new()),
            scheduler,
            armor: Arc::new(UnavailableArmor),
            audio: Arc::new(UnavailableAudio),
            metrics: Arc::new(Metrics::new()),
            tokenizer,
            config,
        };
        let app = build_router(state);
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Self { addr, server, dir }
    }

    async fn close(self) {
        self.server.abort();
        let _ = fs::remove_dir_all(&self.dir);
    }
}

async fn http_request(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    bearer: Option<&str>,
    content_type: &str,
    body: &[u8],
) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let mut head = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n",
        body.len()
    );
    if let Some(key) = bearer {
        head.push_str("Authorization: Bearer ");
        head.push_str(key);
        head.push_str("\r\n");
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes()).await.expect("write head");
    stream.write_all(body).await.expect("write body");
    let mut bytes = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(10), stream.read_to_end(&mut bytes)).await;
    let text = String::from_utf8_lossy(&bytes).into_owned();
    let mut parts = text.splitn(2, "\r\n\r\n");
    let head = parts.next().unwrap_or_default();
    let body = parts.next().unwrap_or_default().to_owned();
    let status = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .unwrap_or(0);
    (status, body)
}

async fn wait_until(label: &str, mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !condition() {
        assert!(Instant::now() < deadline, "timed out waiting for {label}");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

fn crop_body(task: &str, image: &[u8]) -> String {
    serde_json::json!({
        "model": MODEL,
        "task": task,
        "image_base64": base64::engine::general_purpose::STANDARD.encode(image),
    })
    .to_string()
}

fn service_with(
    keys: &Arc<KeyStore>,
    engine: Arc<dyn OcrEngine>,
    limits: OcrLimits,
) -> Arc<OcrService> {
    Arc::new(OcrService::new(keys.clone(), MODEL, [9u8; 32], limits, engine).expect("OCR service"))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ocr_route_auth_bounds_and_native_contract() {
    let dir = temp_dir("bounds");
    let keys = key_store(&dir);
    let user = keys.add_key(Some(101), true, false).expect("user key");
    let user_key = user.raw_key.clone();
    let engine = SyntheticEngine::new();
    let gate = engine.gate.clone();
    let limits = OcrLimits {
        max_body_bytes: 4_096,
        max_image_bytes: 1_024,
        max_source_pixels: 4_000,
        max_dimension: 512,
        max_new_tokens: 16,
        default_max_new_tokens: 8,
        ..Default::default()
    };
    let service = service_with(&keys, engine.clone(), limits);
    let app = TestApp::start(keys.clone(), Some(service.clone()), |config| {
        config.max_body_bytes = 4_096;
    })
    .await;

    let image = png_header(16, 16);
    let body = crop_body("ocr", &image);

    // Authentication comes before body parsing or engine access.
    let (status, _) = http_request(
        app.addr,
        "POST",
        "/v1/ocr/crop",
        None,
        "application/json",
        body.as_bytes(),
    )
    .await;
    assert_eq!(status, 401);
    let (status, _) = http_request(
        app.addr,
        "POST",
        "/v1/ocr/crop",
        Some("hm1_wrong_ocr_route_00000000000000000"),
        "application/json",
        body.as_bytes(),
    )
    .await;
    assert_eq!(status, 401);
    assert_eq!(gate.started_count(), 0);

    // Bounded request and image validation reject before the engine runs.
    let (status, _) = http_request(
        app.addr,
        "POST",
        "/v1/ocr/crop",
        Some(&user_key),
        "text/plain",
        body.as_bytes(),
    )
    .await;
    assert_eq!(status, 415);
    let oversized = vec![b'x'; 5_000];
    let (status, _) = http_request(
        app.addr,
        "POST",
        "/v1/ocr/crop",
        Some(&user_key),
        "application/json",
        &oversized,
    )
    .await;
    assert_eq!(status, 413);
    let (status, _) = http_request(
        app.addr,
        "POST",
        "/v1/ocr/crop",
        Some(&user_key),
        "application/json",
        b"{not json",
    )
    .await;
    assert_eq!(status, 400);
    let unknown_field = serde_json::json!({
        "model": MODEL,
        "task": "ocr",
        "image_base64": base64::engine::general_purpose::STANDARD.encode(&image),
        "extra": true,
    })
    .to_string();
    let (status, _) = http_request(
        app.addr,
        "POST",
        "/v1/ocr/crop",
        Some(&user_key),
        "application/json",
        unknown_field.as_bytes(),
    )
    .await;
    assert_eq!(status, 400);
    let wrong_model = serde_json::json!({
        "model": "other-model",
        "task": "ocr",
        "image_base64": base64::engine::general_purpose::STANDARD.encode(&image),
    })
    .to_string();
    let (status, _) = http_request(
        app.addr,
        "POST",
        "/v1/ocr/crop",
        Some(&user_key),
        "application/json",
        wrong_model.as_bytes(),
    )
    .await;
    assert_eq!(status, 400);
    let bad_base64 = serde_json::json!({
        "model": MODEL,
        "task": "ocr",
        "image_base64": "!!!!",
    })
    .to_string();
    let (status, _) = http_request(
        app.addr,
        "POST",
        "/v1/ocr/crop",
        Some(&user_key),
        "application/json",
        bad_base64.as_bytes(),
    )
    .await;
    assert_eq!(status, 400);
    for (label, png) in [
        ("pixel cap", png_header(100, 100)),
        ("aspect cap", png_header(1, 200)),
        ("zero dimension", png_header(0, 16)),
    ] {
        let payload = crop_body("ocr", &png);
        let (status, _) = http_request(
            app.addr,
            "POST",
            "/v1/ocr/crop",
            Some(&user_key),
            "application/json",
            payload.as_bytes(),
        )
        .await;
        assert_eq!(status, 400, "{label}");
    }
    for max_tokens in [0u32, 17u32] {
        let payload = serde_json::json!({
            "model": MODEL,
            "task": "ocr",
            "image_base64": base64::engine::general_purpose::STANDARD.encode(&image),
            "max_new_tokens": max_tokens,
        })
        .to_string();
        let (status, _) = http_request(
            app.addr,
            "POST",
            "/v1/ocr/crop",
            Some(&user_key),
            "application/json",
            payload.as_bytes(),
        )
        .await;
        assert_eq!(status, 400, "max_new_tokens {max_tokens}");
    }
    assert_eq!(gate.started_count(), 0, "rejected requests reached engine");

    // Valid crop response and exact engine inputs.
    let (status, response) = http_request(
        app.addr,
        "POST",
        "/v1/ocr/crop",
        Some(&user_key),
        "application/json",
        body.as_bytes(),
    )
    .await;
    assert_eq!(status, 200, "{response}");
    let json: serde_json::Value = serde_json::from_str(&response).expect("json");
    assert_eq!(json["object"], "ocr.crop");
    assert_eq!(json["model"], MODEL);
    assert_eq!(json["task"], "ocr");
    assert_eq!(json["engine"]["execution"], "cpu");
    assert_eq!(json["engine"]["layout_precision"], "f32");
    assert_eq!(json["engine"]["recognition_precision"], "bf16");
    assert_eq!(json["engine"]["native_weights"], true);
    assert_eq!(json["usage"]["visual_tokens"], 1);
    assert_eq!(json["token_ids"], serde_json::json!([21, 22]));
    let text = json["text"].as_str().expect("text");
    assert!(text.contains("owner=101"));
    assert!(text.contains(&sha16(&image)));
    // Model may be omitted (canonical configured model), but never arbitrary.
    let no_model_body = serde_json::json!({
        "task": "ocr",
        "image_base64": base64::engine::general_purpose::STANDARD.encode(&image),
    })
    .to_string();
    let (status, response) = http_request(
        app.addr,
        "POST",
        "/v1/ocr/crop",
        Some(&user_key),
        "application/json",
        no_model_body.as_bytes(),
    )
    .await;
    assert_eq!(status, 200, "{response}");
    let calls = gate.calls();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].owner, 101);
    assert_eq!(calls[0].route, "crop");
    assert_eq!(calls[0].task, OcrTask::Ocr);
    assert_eq!(calls[0].format, OcrImageFormat::Png);
    assert_eq!((calls[0].width, calls[0].height), (16, 16));
    assert_eq!(calls[0].image_len, image.len());
    assert_eq!(calls[0].image_sha, sha16(&image));
    assert!(calls[0].request_id > 0);
    assert_ne!(calls[0].scope_hash, 0);

    // Valid page parse: regions sorted by reading order, layout metadata intact.
    let (status, response) = http_request(
        app.addr,
        "POST",
        "/v1/ocr/parse",
        Some(&user_key),
        "application/json",
        body.as_bytes(),
    )
    .await;
    assert_eq!(status, 200, "{response}");
    let json: serde_json::Value = serde_json::from_str(&response).expect("json");
    assert_eq!(json["object"], "ocr.parse");
    assert_eq!(json["page"]["width"], 16);
    assert_eq!(json["regions"][0]["reading_order"], 0);
    assert_eq!(json["regions"][1]["reading_order"], 1);
    assert_eq!(json["regions"][0]["class_id"], 0);
    assert_eq!(json["regions"][0]["suggested_task"], "ocr");
    assert_eq!(json["regions"][0]["is_rectified"], true);
    assert_eq!(
        json["markdown"].as_str().unwrap_or(""),
        format!(
            "header owner=101 task=ocr sha={}\n\nbody owner=101 task=ocr sha={} w=16 h=16",
            sha16(&image),
            sha16(&image)
        )
    );
    assert_eq!(json["usage"]["output_tokens"], 4);

    // Engine error mapping is fail-closed and generic.
    gate.set_parse_error(Some(OcrEngineError::Failed));
    let (status, response) = http_request(
        app.addr,
        "POST",
        "/v1/ocr/crop",
        Some(&user_key),
        "application/json",
        body.as_bytes(),
    )
    .await;
    assert_eq!(status, 500, "{response}");
    assert!(!response.contains("owner=101"));
    gate.set_parse_error(Some(OcrEngineError::LayoutUnavailable));
    let (status, response) = http_request(
        app.addr,
        "POST",
        "/v1/ocr/crop",
        Some(&user_key),
        "application/json",
        body.as_bytes(),
    )
    .await;
    assert_eq!(status, 503, "{response}");
    gate.set_parse_error(None);

    // Revoked key is rejected before queueing.
    let (status, _) = http_request(
        app.addr,
        "POST",
        &format!("/admin/keys/{}/revoke", user.info.id),
        Some(ADMIN_KEY),
        "application/json",
        b"",
    )
    .await;
    assert_eq!(status, 200);
    let (status, _) = http_request(
        app.addr,
        "POST",
        "/v1/ocr/crop",
        Some(&user_key),
        "application/json",
        body.as_bytes(),
    )
    .await;
    assert_eq!(status, 401);

    let final_stats = service.stats();
    assert_eq!(final_stats.live_secret_bytes, 0);
    assert!(final_stats.scrubbed_bytes > 0);
    app.close().await;
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ocr_capability_and_layout_fail_closed() {
    let cases: Vec<(&str, OcrCapabilities, u16)> = vec![
        (
            "unavailable",
            {
                let mut caps = valid_caps();
                caps.available = false;
                caps
            },
            503,
        ),
        (
            "gpu execution",
            {
                let mut caps = valid_caps();
                caps.execution = OcrExecution::Gpu;
                caps
            },
            503,
        ),
        (
            "npu execution",
            {
                let mut caps = valid_caps();
                caps.execution = OcrExecution::Npu;
                caps
            },
            503,
        ),
        (
            "bf16 layout",
            {
                let mut caps = valid_caps();
                caps.layout_precision = OcrPrecision::Bf16;
                caps
            },
            503,
        ),
        (
            "f32 recognizer",
            {
                let mut caps = valid_caps();
                caps.recognition_precision = OcrPrecision::F32;
                caps
            },
            503,
        ),
        (
            "non-native weights",
            {
                let mut caps = valid_caps();
                caps.native_weights = false;
                caps
            },
            503,
        ),
        (
            "no purge",
            {
                let mut caps = valid_caps();
                caps.purge_supported = false;
                caps
            },
            503,
        ),
        (
            "model mismatch",
            {
                let mut caps = valid_caps();
                caps.model = "other".to_owned();
                caps
            },
            503,
        ),
        (
            "no layout provider",
            {
                let mut caps = valid_caps();
                caps.layout_attached = false;
                caps
            },
            200,
        ),
    ];
    let image = png_header(16, 16);
    let body = crop_body("ocr", &image);

    for (label, caps, expected_crop) in cases {
        let dir = temp_dir("caps");
        let keys = key_store(&dir);
        let user = keys.add_key(Some(11), true, false).expect("user");
        let engine = SyntheticEngine::with_caps(caps.clone());
        let gate = engine.gate.clone();
        let service = service_with(&keys, engine.clone(), OcrLimits::default());
        let app = TestApp::start(keys.clone(), Some(service), |_| {}).await;

        let (status, response) = http_request(
            app.addr,
            "POST",
            "/v1/ocr/crop",
            Some(&user.raw_key),
            "application/json",
            body.as_bytes(),
        )
        .await;
        assert_eq!(status, expected_crop, "{label}: {response}");
        if label == "no layout provider" {
            // Page parse must fail closed (no silent recognition-only fallback).
            let (status, response) = http_request(
                app.addr,
                "POST",
                "/v1/ocr/parse",
                Some(&user.raw_key),
                "application/json",
                body.as_bytes(),
            )
            .await;
            assert_eq!(status, 503, "{label}: {response}");
            assert_eq!(
                gate.started_count(),
                1,
                "parse reached engine without layout"
            );
            let json: serde_json::Value = serde_json::from_str(&response).expect("json");
            assert_eq!(json["error"]["type"], "service_unavailable");
        } else {
            assert_eq!(gate.started_count(), 0, "{label} reached engine");
        }
        app.close().await;
        let _ = fs::remove_dir_all(&dir);
    }

    // Unsupported task is rejected before queueing.
    let dir = temp_dir("task");
    let keys = key_store(&dir);
    let user = keys.add_key(Some(13), true, false).expect("user");
    let mut caps = valid_caps();
    caps.tasks = vec![OcrTask::Ocr];
    let engine = SyntheticEngine::with_caps(caps);
    let gate = engine.gate.clone();
    let service = service_with(&keys, engine.clone(), OcrLimits::default());
    let app = TestApp::start(keys.clone(), Some(service), |_| {}).await;
    let chart_body = crop_body("chart", &image);
    let (status, response) = http_request(
        app.addr,
        "POST",
        "/v1/ocr/crop",
        Some(&user.raw_key),
        "application/json",
        chart_body.as_bytes(),
    )
    .await;
    assert_eq!(status, 400, "{response}");
    assert_eq!(gate.started_count(), 0);
    app.close().await;
    let _ = fs::remove_dir_all(&dir);

    // No configured service fails closed with 503.
    let dir = temp_dir("noservice");
    let keys = key_store(&dir);
    let user = keys.add_key(Some(12), true, false).expect("user");
    let app = TestApp::start(keys.clone(), None, |_| {}).await;
    let (status, _) = http_request(
        app.addr,
        "POST",
        "/v1/ocr/crop",
        Some(&user.raw_key),
        "application/json",
        body.as_bytes(),
    )
    .await;
    assert_eq!(status, 503);
    app.close().await;
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ocr_multi_owner_scheduling_fairness_and_quota() {
    let dir = temp_dir("sched");
    let keys = key_store(&dir);
    let user_a = keys.add_key(Some(101), true, false).expect("A");
    let user_b = keys.add_key(Some(202), true, false).expect("B");
    let engine = SyntheticEngine::new();
    let gate = engine.gate.clone();
    gate.set_hold(true);
    let limits = OcrLimits {
        max_workers: 1,
        max_owner_running: 1,
        max_owner_in_flight: 4,
        max_global_in_flight: 8,
        ..Default::default()
    };
    let service = service_with(&keys, engine.clone(), limits);
    let app = TestApp::start(keys.clone(), Some(service.clone()), |_| {}).await;

    let spawn_crop = |key: String, width: u32| {
        let addr = app.addr;
        tokio::spawn(async move {
            let payload = crop_body("ocr", &png_header(width, 16));
            http_request(
                addr,
                "POST",
                "/v1/ocr/crop",
                Some(&key),
                "application/json",
                payload.as_bytes(),
            )
            .await
        })
    };

    // A holds the single worker; A2/A3 queue behind it; B arrives later.
    let a1 = spawn_crop(user_a.raw_key.clone(), 16);
    wait_until("A1 started", || gate.started_count() == 1).await;
    let a2 = spawn_crop(user_a.raw_key.clone(), 17);
    let a3 = spawn_crop(user_a.raw_key.clone(), 18);
    wait_until("A2/A3 queued", || service.stats().queued == 2).await;
    let b1 = spawn_crop(user_b.raw_key.clone(), 19);
    wait_until("B1 queued", || service.stats().queued == 3).await;
    assert_eq!(gate.started_count(), 1, "single worker must serialize");
    assert_eq!(gate.max_active(), 1);

    gate.release_all();
    for handle in [a1, a2, a3, b1] {
        let (status, response) = handle.await.expect("task");
        assert_eq!(status, 200, "{response}");
    }
    let order = gate.started_owners();
    assert_eq!(
        order,
        vec![101, 101, 202, 101],
        "round-robin must give owner B a turn before draining A's queue"
    );
    assert_eq!(gate.owner_max_active(101), 1);
    assert_eq!(gate.owner_max_active(202), 1);
    assert_eq!(gate.max_active(), 1);
    assert_eq!(service.stats().live_secret_bytes, 0);
    assert!(service.stats().scrubbed_bytes > 0);

    // Per-owner quota denies only the offending owner; another owner is admitted.
    let quota_engine = SyntheticEngine::new();
    let quota_gate = quota_engine.gate.clone();
    quota_gate.set_hold(true);
    let quota_limits = OcrLimits {
        max_workers: 1,
        max_owner_running: 1,
        max_owner_in_flight: 2,
        max_global_in_flight: 3,
        ..Default::default()
    };
    let quota_service = service_with(&keys, quota_engine.clone(), quota_limits);
    let quota_app = TestApp::start(keys.clone(), Some(quota_service.clone()), |_| {}).await;
    let spawn_on = |addr: std::net::SocketAddr, key: String, width: u32| async move {
        let payload = crop_body("ocr", &png_header(width, 16));
        http_request(
            addr,
            "POST",
            "/v1/ocr/crop",
            Some(&key),
            "application/json",
            payload.as_bytes(),
        )
        .await
    };
    let qa1 = tokio::spawn(spawn_on(quota_app.addr, user_a.raw_key.clone(), 21));
    wait_until("quota A1 started", || quota_gate.started_count() == 1).await;
    let qa2 = tokio::spawn(spawn_on(quota_app.addr, user_a.raw_key.clone(), 22));
    wait_until("quota A2 queued", || quota_service.stats().queued == 1).await;
    let (status, response) = spawn_on(quota_app.addr, user_a.raw_key.clone(), 23).await;
    assert_eq!(status, 429, "{response}");
    let qb1 = tokio::spawn(spawn_on(quota_app.addr, user_b.raw_key.clone(), 24));
    wait_until("quota B1 queued", || quota_service.stats().queued == 2).await;
    let (status, response) = spawn_on(quota_app.addr, user_b.raw_key.clone(), 25).await;
    assert_eq!(status, 429, "{response}");
    quota_gate.release_all();
    for handle in [qa1, qa2, qb1] {
        let (status, response) = handle.await.expect("task");
        assert_eq!(status, 200, "{response}");
    }
    assert_eq!(quota_service.stats().live_secret_bytes, 0);
    quota_app.close().await;
    app.close().await;
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ocr_parallel_workers_keep_per_owner_cap_and_singleflight() {
    let dir = temp_dir("parallel");
    let keys = key_store(&dir);
    let user_a = keys.add_key(Some(301), true, false).expect("A");
    let user_b = keys.add_key(Some(302), true, false).expect("B");
    let engine = SyntheticEngine::new();
    let gate = engine.gate.clone();
    gate.set_hold(true);
    let limits = OcrLimits {
        max_workers: 2,
        max_owner_running: 1,
        max_owner_in_flight: 4,
        max_global_in_flight: 8,
        ..Default::default()
    };
    let service = service_with(&keys, engine.clone(), limits);
    let app = TestApp::start(keys.clone(), Some(service.clone()), |_| {}).await;

    let spawn_crop = |key: String, width: u32| {
        let addr = app.addr;
        tokio::spawn(async move {
            let payload = crop_body("ocr", &png_header(width, 16));
            http_request(
                addr,
                "POST",
                "/v1/ocr/crop",
                Some(&key),
                "application/json",
                payload.as_bytes(),
            )
            .await
        })
    };

    // Two workers: A1 and B1 run concurrently; A2 must wait for A1 (per-owner cap).
    let a1 = spawn_crop(user_a.raw_key.clone(), 31);
    wait_until("A1 started", || gate.started_count() == 1).await;
    let a2 = spawn_crop(user_a.raw_key.clone(), 32);
    let b1 = spawn_crop(user_b.raw_key.clone(), 33);
    wait_until("A1+B1 started", || gate.started_count() == 2).await;
    assert_eq!(
        gate.max_active(),
        2,
        "two CPU workers must run owners in parallel"
    );
    assert_eq!(gate.owner_max_active(301), 1, "owner A serialized");
    assert_eq!(gate.owner_max_active(302), 1);
    gate.release_all();
    for handle in [a1, a2, b1] {
        let (status, response) = handle.await.expect("task");
        assert_eq!(status, 200, "{response}");
    }

    // Same owner + same image coalesces; another owner with the same image does not.
    let _ = service.stats();
    let sf_engine = SyntheticEngine::new();
    let sf_gate = sf_engine.gate.clone();
    sf_gate.set_hold(true);
    let sf_service = service_with(
        &keys,
        sf_engine.clone(),
        OcrLimits {
            max_workers: 2,
            max_owner_running: 1,
            max_owner_in_flight: 4,
            max_global_in_flight: 8,
            ..Default::default()
        },
    );
    let sf_app = TestApp::start(keys.clone(), Some(sf_service.clone()), |_| {}).await;
    let image = png_header(40, 40);
    let spawn_on = |addr: std::net::SocketAddr, key: String, image: Vec<u8>| async move {
        let payload = crop_body("ocr", &image);
        http_request(
            addr,
            "POST",
            "/v1/ocr/crop",
            Some(&key),
            "application/json",
            payload.as_bytes(),
        )
        .await
    };
    let a_1 = tokio::spawn(spawn_on(sf_app.addr, user_a.raw_key.clone(), image.clone()));
    wait_until("A first started", || sf_gate.started_count() == 1).await;
    let a_2 = tokio::spawn(spawn_on(sf_app.addr, user_a.raw_key.clone(), image.clone()));
    let b_1 = tokio::spawn(spawn_on(sf_app.addr, user_b.raw_key.clone(), image.clone()));
    wait_until("A+B started", || sf_gate.started_count() == 2).await;
    wait_until("singleflight hit recorded", || {
        sf_service.stats().singleflight_hits == 1
    })
    .await;
    assert_eq!(
        sf_gate.started_count(),
        2,
        "A duplicate must not call the engine"
    );
    sf_gate.release_all();
    let (sa1, ra1) = a_1.await.expect("A first");
    let (sa2, ra2) = a_2.await.expect("A second");
    let (sb1, rb1) = b_1.await.expect("B");
    assert_eq!((sa1, sa2, sb1), (200, 200, 200));
    let ja1: serde_json::Value = serde_json::from_str(&ra1).expect("json");
    let ja2: serde_json::Value = serde_json::from_str(&ra2).expect("json");
    let jb1: serde_json::Value = serde_json::from_str(&rb1).expect("json");
    assert_eq!(ja1["text"], ja2["text"]);
    assert!(ja1["text"].as_str().unwrap_or("").contains("owner=301"));
    assert!(jb1["text"].as_str().unwrap_or("").contains("owner=302"));
    assert!(!jb1["text"].as_str().unwrap_or("").contains("owner=301"));

    // No result caching: a later identical request calls the engine again.
    let calls_after_coalesce = sf_gate.started_count();
    let (status, response) = spawn_on(sf_app.addr, user_a.raw_key.clone(), image.clone()).await;
    assert_eq!(status, 200, "{response}");
    assert_eq!(sf_gate.started_count(), calls_after_coalesce + 1);
    assert_eq!(sf_service.stats().live_secret_bytes, 0);
    sf_app.close().await;
    app.close().await;
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ocr_revocation_purge_scrub_and_timeout_paths() {
    let dir = temp_dir("revoke");
    let keys = key_store(&dir);
    let user_a = keys.add_key(Some(501), true, false).expect("A");
    let user_b = keys.add_key(Some(502), true, false).expect("B");
    let engine = SyntheticEngine::new();
    let gate = engine.gate.clone();
    gate.set_hold(true);
    let limits = OcrLimits {
        max_workers: 2,
        max_owner_running: 1,
        max_owner_in_flight: 4,
        max_global_in_flight: 8,
        ..Default::default()
    };
    let service = service_with(&keys, engine.clone(), limits);
    let app = TestApp::start(keys.clone(), Some(service.clone()), |_| {}).await;

    let spawn_crop = |addr: std::net::SocketAddr, key: String, width: u32| async move {
        let payload = crop_body("ocr", &png_header(width, 16));
        http_request(
            addr,
            "POST",
            "/v1/ocr/crop",
            Some(&key),
            "application/json",
            payload.as_bytes(),
        )
        .await
    };

    let a1 = tokio::spawn(spawn_crop(app.addr, user_a.raw_key.clone(), 51));
    wait_until("A1 started", || gate.started_count() == 1).await;
    let a2 = tokio::spawn(spawn_crop(app.addr, user_a.raw_key.clone(), 52));
    wait_until("A2 queued", || service.stats().queued == 1).await;
    let b1 = tokio::spawn(spawn_crop(app.addr, user_b.raw_key.clone(), 53));
    wait_until("B1 started", || gate.started_count() == 2).await;

    // Revocation cancels A's active and queued jobs and waits for purge ack.
    let (revoke_status, revoke_body) = http_request(
        app.addr,
        "POST",
        &format!("/admin/keys/{}/revoke", user_a.info.id),
        Some(ADMIN_KEY),
        "application/json",
        b"",
    )
    .await;
    assert_eq!(revoke_status, 200, "{revoke_body}");

    let (sa1, ra1) = a1.await.expect("A1");
    let (sa2, ra2) = a2.await.expect("A2");
    assert_eq!(sa1, 401, "{ra1}");
    assert_eq!(sa2, 401, "{ra2}");
    assert!(!ra1.contains("owner=501"));
    assert!(!ra2.contains("owner=501"));
    let purges = gate.purge_logs();
    assert_eq!(purges.len(), 1);
    assert_eq!(purges[0].owner, 501);
    assert_eq!(purges[0].active_for_owner_at_ack, 0);
    assert!(
        purges[0].active_total_at_ack >= 1,
        "owner B was active while owner A was purged"
    );
    assert!(!purges[0].scopes.is_empty());
    assert!(purges[0].scopes.iter().all(|scope| *scope != 0));

    // Owner B was not affected by owner A's revocation.
    gate.release_all();
    let (sb1, rb1) = b1.await.expect("B1");
    assert_eq!(sb1, 200, "{rb1}");
    assert!(rb1.contains("owner=502"));
    let (status, _) = spawn_crop(app.addr, user_a.raw_key.clone(), 54).await;
    assert_eq!(status, 401, "revoked key must be rejected");
    let (status, response) = spawn_crop(app.addr, user_b.raw_key.clone(), 55).await;
    assert_eq!(status, 200, "{response}");

    // Concurrent identical requests coalesce; revoke cancels both and scrubs.
    let user_c = keys.add_key(Some(503), true, false).expect("C");
    gate.set_hold(true);
    let c1 = tokio::spawn(spawn_crop(app.addr, user_c.raw_key.clone(), 56));
    wait_until("C1 started", || gate.started_count() == 4).await;
    let c2 = tokio::spawn(spawn_crop(app.addr, user_c.raw_key.clone(), 56));
    wait_until("C singleflight", || service.stats().singleflight_hits == 1).await;
    let calls_before_c_revoke = gate.started_count();
    let (status, body) = http_request(
        app.addr,
        "POST",
        &format!("/admin/keys/{}/revoke", user_c.info.id),
        Some(ADMIN_KEY),
        "application/json",
        b"",
    )
    .await;
    assert_eq!(status, 200, "{body}");
    let (sc1, rc1) = c1.await.expect("C1");
    let (sc2, rc2) = c2.await.expect("C2");
    assert_eq!((sc1, sc2), (401, 401), "{rc1} {rc2}");
    assert_eq!(gate.started_count(), calls_before_c_revoke);
    let purges = gate.purge_logs();
    assert_eq!(purges.len(), 2);
    assert_eq!(purges[1].owner, 503);
    assert_eq!(purges[1].active_for_owner_at_ack, 0);
    wait_until("revoke scrub drain", || {
        service.stats().live_secret_bytes == 0
    })
    .await;
    assert_eq!(service.stats().purges, 2);
    app.close().await;
    let _ = fs::remove_dir_all(&dir);

    // Timeout path: 504, cancellation, full scrub, no leaked buffers.
    let dir = temp_dir("timeout");
    let keys = key_store(&dir);
    let user = keys.add_key(Some(601), true, false).expect("T");
    let engine = SyntheticEngine::new();
    let gate = engine.gate.clone();
    gate.set_hold(true);
    let timeout_service = service_with(
        &keys,
        engine.clone(),
        OcrLimits {
            request_timeout: Duration::from_millis(80),
            ..Default::default()
        },
    );
    let timeout_app = TestApp::start(keys.clone(), Some(timeout_service.clone()), |_| {}).await;
    let started = Instant::now();
    let (status, response) = spawn_crop(timeout_app.addr, user.raw_key.clone(), 61).await;
    assert_eq!(status, 504, "{response}");
    assert!(started.elapsed() < Duration::from_secs(3));
    wait_until("timeout job fully drained", || {
        let stats = timeout_service.stats();
        stats.running == 0 && stats.queued == 0 && stats.live_secret_bytes == 0
    })
    .await;
    assert_eq!(timeout_service.stats().timeouts, 1);
    assert!(timeout_service.stats().scrubbed_bytes > 0);
    timeout_app.close().await;
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ocr_purge_failure_latches_and_admin_paths() {
    // Revoke failure -> HTTP 500, service latched unavailable for all owners.
    let dir = temp_dir("purgefail");
    let keys = key_store(&dir);
    let user_d = keys.add_key(Some(701), true, false).expect("D");
    let engine = SyntheticEngine::new();
    let gate = engine.gate.clone();
    let service = service_with(&keys, engine.clone(), OcrLimits::default());
    let app = TestApp::start(keys.clone(), Some(service.clone()), |_| {}).await;
    let body = crop_body("ocr", &png_header(16, 16));
    let (status, response) = http_request(
        app.addr,
        "POST",
        "/v1/ocr/crop",
        Some(&user_d.raw_key),
        "application/json",
        body.as_bytes(),
    )
    .await;
    assert_eq!(status, 200, "{response}");
    gate.set_fail_purge(true);
    let (status, response) = http_request(
        app.addr,
        "POST",
        &format!("/admin/keys/{}/revoke", user_d.info.id),
        Some(ADMIN_KEY),
        "application/json",
        b"",
    )
    .await;
    assert_eq!(status, 500, "{response}");
    assert!(service.stats().broken);
    assert_eq!(service.stats().purge_failures, 1);
    let user_e = keys.add_key(Some(702), true, false).expect("E");
    let (status, response) = http_request(
        app.addr,
        "POST",
        "/v1/ocr/crop",
        Some(&user_e.raw_key),
        "application/json",
        body.as_bytes(),
    )
    .await;
    assert_eq!(status, 503, "{response}");
    app.close().await;
    let _ = fs::remove_dir_all(&dir);

    // Delete path: failure returns 500 and latches; success purges before 200.
    let dir = temp_dir("purgedelete");
    let keys = key_store(&dir);
    let user_f = keys.add_key(Some(711), true, false).expect("F");
    let engine = SyntheticEngine::new();
    let gate = engine.gate.clone();
    let service = service_with(&keys, engine.clone(), OcrLimits::default());
    let app = TestApp::start(keys.clone(), Some(service.clone()), |_| {}).await;
    let (status, response) = http_request(
        app.addr,
        "POST",
        "/v1/ocr/crop",
        Some(&user_f.raw_key),
        "application/json",
        body.as_bytes(),
    )
    .await;
    assert_eq!(status, 200, "{response}");
    gate.set_fail_purge(true);
    let (status, response) = http_request(
        app.addr,
        "DELETE",
        &format!("/admin/keys/{}", user_f.info.id),
        Some(ADMIN_KEY),
        "application/json",
        b"",
    )
    .await;
    assert_eq!(status, 500, "{response}");
    assert!(service.stats().broken);
    app.close().await;
    let _ = fs::remove_dir_all(&dir);

    let dir = temp_dir("purgedeleteok");
    let keys = key_store(&dir);
    let user_g = keys.add_key(Some(721), true, false).expect("G");
    let engine = SyntheticEngine::new();
    let gate = engine.gate.clone();
    let service = service_with(&keys, engine.clone(), OcrLimits::default());
    let app = TestApp::start(keys.clone(), Some(service.clone()), |_| {}).await;
    let (status, response) = http_request(
        app.addr,
        "POST",
        "/v1/ocr/crop",
        Some(&user_g.raw_key),
        "application/json",
        body.as_bytes(),
    )
    .await;
    assert_eq!(status, 200, "{response}");
    let (status, response) = http_request(
        app.addr,
        "DELETE",
        &format!("/admin/keys/{}", user_g.info.id),
        Some(ADMIN_KEY),
        "application/json",
        b"",
    )
    .await;
    assert_eq!(status, 200, "{response}");
    let purges = gate.purge_logs();
    assert_eq!(purges.len(), 1);
    assert_eq!(purges[0].owner, 721);
    assert_eq!(service.stats().live_secret_bytes, 0);
    app.close().await;
    let _ = fs::remove_dir_all(&dir);
}
