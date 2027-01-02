use std::cell::RefCell;
use std::ffi::{CStr, c_char, c_int};
use std::fs;
use std::mem::size_of;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::Engine as _;
use halomesh_control_plane::ffi::{MockBackend, UnavailableArmor, UnavailableAudio};
use halomesh_control_plane::http::{AppConfig, AppState, build_router};
use halomesh_control_plane::keys::KeyStore;
use halomesh_control_plane::metrics::Metrics;
use halomesh_control_plane::ocr::abi;
use halomesh_control_plane::ocr::{
    NativeOcrConfig, NativeOcrEngine, NativeOcrError, NativeOcrSymbols, OcrCall, OcrCapabilities,
    OcrCropRequest, OcrEngine, OcrEngineCrop, OcrEngineError, OcrEnginePage, OcrExecution,
    OcrLimits, OcrParseRequest, OcrPrecision, OcrPurgeAck, OcrService, OcrTask, OcrUsage,
};
use halomesh_control_plane::prefix::{MemoryBudget, PrefixCache, PrefixCoalescer};
use halomesh_control_plane::scheduler::{Scheduler, SchedulerConfig};
use halomesh_control_plane::tokenizer::HfTokenizer;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const ADMIN_KEY: &str = "hm1_test_ocr_admin_00000000000000000000000000";
const MODEL: &str = "test-ocr";
const MINIMAL_TOKENIZER: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}"#;

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let mut dir = std::env::temp_dir();
    dir.push(format!(
        "halomesh-ocr-wiring-{label}-{}-{}",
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

struct WiringEngine {
    caps: OcrCapabilities,
    fail_purge: AtomicBool,
}

impl WiringEngine {
    fn healthy() -> Arc<Self> {
        Arc::new(Self {
            caps: valid_caps(),
            fail_purge: AtomicBool::new(false),
        })
    }

    fn without_layout() -> Arc<Self> {
        let mut caps = valid_caps();
        caps.layout_attached = false;
        Arc::new(Self {
            caps,
            fail_purge: AtomicBool::new(false),
        })
    }

    fn fail_purge(&self) {
        self.fail_purge.store(true, Ordering::Release);
    }
}

impl OcrEngine for WiringEngine {
    fn capabilities(&self) -> OcrCapabilities {
        self.caps.clone()
    }

    fn parse_page(
        &self,
        _call: &OcrCall<'_>,
        _request: &OcrParseRequest<'_>,
    ) -> Result<OcrEnginePage, OcrEngineError> {
        Ok(OcrEnginePage {
            regions: Vec::new(),
            markdown: String::new(),
            usage: OcrUsage::default(),
        })
    }

    fn recognize_crop(
        &self,
        _call: &OcrCall<'_>,
        _request: &OcrCropRequest<'_>,
    ) -> Result<OcrEngineCrop, OcrEngineError> {
        Ok(OcrEngineCrop {
            text: "ok".to_owned(),
            token_ids: vec![7],
            usage: OcrUsage {
                input_tokens: 2,
                visual_tokens: 1,
                output_tokens: 1,
            },
        })
    }

    fn purge_owner(&self, owner: u32, scopes: &[u64]) -> Result<OcrPurgeAck, OcrEngineError> {
        if self.fail_purge.load(Ordering::Acquire) {
            return Err(OcrEngineError::Failed);
        }
        Ok(OcrPurgeAck {
            owner,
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
    async fn start(label: &str, keys: Arc<KeyStore>, service: Option<Arc<OcrService>>) -> Self {
        let dir = temp_dir(label);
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
        let config = AppConfig {
            ocr: service,
            ..Default::default()
        };
        let state = AppState {
            keys,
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

fn service_with(keys: Arc<KeyStore>, engine: Arc<dyn OcrEngine>) -> Arc<OcrService> {
    Arc::new(
        OcrService::new(keys, MODEL, [9u8; 32], OcrLimits::default(), engine).expect("OCR service"),
    )
}

fn crop_body() -> String {
    serde_json::json!({
        "model": MODEL,
        "task": "ocr",
        "image_base64": base64::engine::general_purpose::STANDARD.encode(png_header(16, 16)),
    })
    .to_string()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ocr_routes_authenticate_before_disabled_service_fails_closed() {
    let dir = temp_dir("disabled-auth");
    let keys = key_store(&dir);
    let user = keys.add_key(Some(91), true, false).expect("user key");
    let app = TestApp::start("disabled-auth-app", keys, None).await;
    let user_key = user.raw_key.clone();

    for route in ["/v1/ocr/parse", "/v1/ocr/crop"] {
        let (status, _) =
            http_request(app.addr, "POST", route, None, "application/json", b"{}").await;
        assert_eq!(
            status, 401,
            "{route} must authenticate before configuration"
        );
        let (status, body) = http_request(
            app.addr,
            "POST",
            route,
            Some(&user_key),
            "application/json",
            b"{}",
        )
        .await;
        assert_eq!(
            status, 503,
            "{route} disabled service must fail closed: {body}"
        );
        assert!(body.contains("service_unavailable"));
    }

    app.close().await;
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ready_reports_ocr_health_only_when_enabled() {
    // Disabled OCR does not affect readiness and reports `ocr: null`.
    let disabled_dir = temp_dir("ready-disabled");
    let disabled_keys = key_store(&disabled_dir);
    let disabled = TestApp::start("ready-disabled-app", disabled_keys, None).await;
    let (status, body) = http_request(disabled.addr, "GET", "/ready", None, "", b"").await;
    assert_eq!(status, 200);
    let json: serde_json::Value = serde_json::from_str(&body).expect("ready json");
    assert_eq!(json["status"], "ready");
    assert_eq!(json["backend"], true);
    assert!(json["ocr"].is_null());
    disabled.close().await;
    let _ = fs::remove_dir_all(&disabled_dir);

    // Valid native-boundary mock readiness proves both models and attached
    // layout, keeping enabled OCR ready.
    let healthy_dir = temp_dir("ready-healthy");
    let healthy_keys = key_store(&healthy_dir);
    reset_native_mock();
    let healthy_engine = Arc::new(
        NativeOcrEngine::from_symbols_native(
            symbols(),
            mock_open_native,
            MODEL,
            native_config(),
            "/tmp/mock-layout",
        )
        .expect("valid native readiness mock"),
    );
    let healthy_service = service_with(healthy_keys.clone(), healthy_engine);
    let healthy = TestApp::start("ready-healthy-app", healthy_keys, Some(healthy_service)).await;
    let (status, body) = http_request(healthy.addr, "GET", "/ready", None, "", b"").await;
    assert_eq!(status, 200);
    let json: serde_json::Value = serde_json::from_str(&body).expect("ready json");
    assert_eq!(json["status"], "ready");
    assert_eq!(json["ocr"], true);
    healthy.close().await;
    assert_eq!(with_native_mock(|state| state.validate_calls), 1);
    assert_eq!(with_native_mock(|state| state.readiness_calls), 1);
    let _ = fs::remove_dir_all(&healthy_dir);

    // Missing native layout attachment makes enabled OCR unready.
    let bad_dir = temp_dir("ready-no-layout");
    let bad_keys = key_store(&bad_dir);
    let bad_service = service_with(bad_keys.clone(), WiringEngine::without_layout());
    let bad = TestApp::start("ready-no-layout-app", bad_keys, Some(bad_service)).await;
    let (status, body) = http_request(bad.addr, "GET", "/ready", None, "", b"").await;
    assert_eq!(status, 503);
    let json: serde_json::Value = serde_json::from_str(&body).expect("ready json");
    assert_eq!(json["status"], "not_ready");
    assert_eq!(json["backend"], true);
    assert_eq!(json["ocr"], false);
    bad.close().await;
    let _ = fs::remove_dir_all(&bad_dir);

    // A failed OCR owner purge latches the service broken, and `/ready` reflects it.
    let broken_dir = temp_dir("ready-broken");
    let broken_keys = key_store(&broken_dir);
    let user = broken_keys
        .add_key(Some(92), true, false)
        .expect("user key");
    let engine = WiringEngine::healthy();
    let broken_service = service_with(broken_keys.clone(), engine.clone());
    let broken = TestApp::start(
        "ready-broken-app",
        broken_keys,
        Some(broken_service.clone()),
    )
    .await;
    let body = crop_body();
    let (status, response) = http_request(
        broken.addr,
        "POST",
        "/v1/ocr/crop",
        Some(&user.raw_key),
        "application/json",
        body.as_bytes(),
    )
    .await;
    assert_eq!(status, 200, "{response}");
    engine.fail_purge();
    let (status, response) = http_request(
        broken.addr,
        "POST",
        &format!("/admin/keys/{}/revoke", user.info.id),
        Some(ADMIN_KEY),
        "application/json",
        b"",
    )
    .await;
    assert_eq!(status, 500, "{response}");
    assert!(broken_service.stats().broken);
    let (status, body) = http_request(broken.addr, "GET", "/ready", None, "", b"").await;
    assert_eq!(status, 503);
    let json: serde_json::Value = serde_json::from_str(&body).expect("ready json");
    assert_eq!(json["status"], "not_ready");
    assert_eq!(json["ocr"], false);
    broken.close().await;
    let _ = fs::remove_dir_all(&broken_dir);
}

// ---------------------------------------------------------------------------
// Additive `hm_ocr_open_native` ABI tests
// ---------------------------------------------------------------------------

struct MockNativeEngine;

type ReadinessMutation = fn(&mut abi::HmOcrReadiness);

struct MockNativeState {
    validate_status: c_int,
    open_status: c_int,
    model_info_status: c_int,
    readiness_status: c_int,
    validate_calls: usize,
    open_calls: usize,
    readiness_calls: usize,
    close_calls: usize,
    layout_null: bool,
    cfg_ok: bool,
    layout_dir: String,
    readiness_proof: abi::HmOcrReadiness,
}

impl Default for MockNativeState {
    fn default() -> Self {
        Self {
            validate_status: abi::HM_OCR_OK,
            open_status: abi::HM_OCR_OK,
            model_info_status: abi::HM_OCR_OK,
            readiness_status: abi::HM_OCR_OK,
            validate_calls: 0,
            open_calls: 0,
            readiness_calls: 0,
            close_calls: 0,
            layout_null: false,
            cfg_ok: false,
            layout_dir: String::new(),
            readiness_proof: native_readiness(),
        }
    }
}

thread_local! {
    static NATIVE_MOCK: RefCell<MockNativeState> = RefCell::new(MockNativeState::default());
}

fn with_native_mock<R>(f: impl FnOnce(&mut MockNativeState) -> R) -> R {
    NATIVE_MOCK.with(|cell| f(&mut cell.borrow_mut()))
}

fn reset_native_mock() {
    with_native_mock(|state| *state = MockNativeState::default());
}

fn native_model_info() -> abi::HmOcrModelInfo {
    abi::HmOcrModelInfo {
        file_size: 1_917_255_968,
        header_bytes: 78_488,
        payload_bytes: 1_917_177_472,
        total_tensors: 620,
        bf16_tensors: 620,
        preserved_tensors: 620,
        vision_layers: 27,
        vision_hidden: 1_152,
        llm_layers: 18,
        llm_hidden: 1_024,
        vocab_size: 103_424,
        min_pixels: 112_896,
        max_pixels: 1_003_520,
    }
}

fn native_readiness() -> abi::HmOcrReadiness {
    abi::HmOcrReadiness {
        abi_version: abi::HM_OCR_ABI_VERSION,
        struct_size: size_of::<abi::HmOcrReadiness>() as u32,
        recognition_ready: 1,
        layout_attached: 1,
        layout_ready: 1,
        _reserved: 0,
        recognition: native_model_info(),
        layout: abi::HmOcrLayoutModelInfo {
            file_size: 1_500_000_000,
            header_bytes: 100_000,
            payload_bytes: 1_499_900_000,
            total_tensors: 931,
            f32_tensors: 889,
            i64_tensors: 42,
            active_f32_tensors: 858,
            dead_f32_tensors: 31,
            input_height: 800,
            input_width: 800,
            num_classes: 25,
            num_queries: 300,
            num_coords: 10,
        },
    }
}

unsafe extern "C" fn mock_abi_version() -> u32 {
    abi::HM_OCR_ABI_VERSION
}

unsafe extern "C" fn mock_status_string(_status: c_int) -> *const c_char {
    c"mock-status".as_ptr()
}

unsafe extern "C" fn mock_validate_model(
    _dir: *const c_char,
    info: *mut abi::HmOcrModelInfo,
    _err: *mut c_char,
    _err_len: usize,
) -> c_int {
    if info.is_null() {
        return abi::HM_OCR_ERR_INVALID;
    }
    with_native_mock(|state| {
        state.validate_calls += 1;
        // SAFETY: caller supplied a valid out pointer.
        unsafe { *info = native_model_info() };
        state.validate_status
    })
}

unsafe extern "C" fn mock_open_unused(
    _cfg: *const abi::HmOcrConfig,
    _out: *mut *mut abi::HmOcrEngine,
    _err: *mut c_char,
    _err_len: usize,
) -> c_int {
    abi::HM_OCR_ERR_UNSUPPORTED
}

unsafe extern "C" fn mock_open_native(
    cfg: *const abi::HmOcrConfig,
    layout_model_dir: *const c_char,
    out: *mut *mut abi::HmOcrEngine,
    _err: *mut c_char,
    _err_len: usize,
) -> c_int {
    if cfg.is_null() || layout_model_dir.is_null() || out.is_null() {
        return abi::HM_OCR_ERR_INVALID;
    }
    // SAFETY: caller supplied valid config, NUL-terminated layout dir, and out.
    let cfg = unsafe { &*cfg };
    let layout_dir = unsafe { CStr::from_ptr(layout_model_dir) }
        .to_string_lossy()
        .into_owned();
    with_native_mock(|state| {
        state.open_calls += 1;
        state.layout_null = cfg.layout.is_null();
        state.cfg_ok = cfg.abi_version == abi::HM_OCR_ABI_VERSION
            && cfg.struct_size == size_of::<abi::HmOcrConfig>() as u32;
        state.layout_dir = layout_dir;
        if state.open_status != abi::HM_OCR_OK {
            return state.open_status;
        }
        let engine = Box::new(MockNativeEngine);
        // SAFETY: out is valid; opaque pointer round-trips through mock_close.
        unsafe { *out = Box::into_raw(engine) as *mut abi::HmOcrEngine };
        abi::HM_OCR_OK
    })
}

unsafe extern "C" fn mock_close(engine: *mut abi::HmOcrEngine) {
    if engine.is_null() {
        return;
    }
    // SAFETY: pointer came from mock_open_native.
    let _ = unsafe { Box::from_raw(engine as *mut MockNativeEngine) };
    with_native_mock(|state| state.close_calls += 1);
}

unsafe extern "C" fn mock_readiness(
    engine: *const abi::HmOcrEngine,
    out: *mut abi::HmOcrReadiness,
    _err: *mut c_char,
    _err_len: usize,
) -> c_int {
    if engine.is_null() || out.is_null() {
        return abi::HM_OCR_ERR_INVALID;
    }
    with_native_mock(|state| {
        state.readiness_calls += 1;
        if state.readiness_status != abi::HM_OCR_OK {
            return state.readiness_status;
        }
        // SAFETY: out is valid.
        unsafe { *out = state.readiness_proof };
        abi::HM_OCR_OK
    })
}

unsafe extern "C" fn mock_model_info(
    engine: *const abi::HmOcrEngine,
    out: *mut abi::HmOcrModelInfo,
) -> c_int {
    if engine.is_null() || out.is_null() {
        return abi::HM_OCR_ERR_INVALID;
    }
    with_native_mock(|state| {
        if state.model_info_status != abi::HM_OCR_OK {
            return state.model_info_status;
        }
        // SAFETY: out is valid.
        unsafe { *out = native_model_info() };
        abi::HM_OCR_OK
    })
}

unsafe extern "C" fn mock_set_pacing(
    _engine: *mut abi::HmOcrEngine,
    _dram_cap_gbps: f32,
    _active_dp_workers: u32,
) -> c_int {
    abi::HM_OCR_OK
}

unsafe extern "C" fn mock_recognize_crops(
    _engine: *mut abi::HmOcrEngine,
    _owner_id: u64,
    _crops: *const abi::HmOcrCropInput,
    _n_crops: usize,
    _timeout_ms: u32,
    _out_result: *mut *mut abi::HmOcrResult,
    _err: *mut c_char,
    _err_len: usize,
) -> c_int {
    abi::HM_OCR_ERR_UNSUPPORTED
}

unsafe extern "C" fn mock_parse_page(
    _engine: *mut abi::HmOcrEngine,
    _owner_id: u64,
    _page_image: *const abi::HmOcrCropInput,
    _timeout_ms: u32,
    _out_result: *mut *mut abi::HmOcrResult,
    _err: *mut c_char,
    _err_len: usize,
) -> c_int {
    abi::HM_OCR_ERR_UNSUPPORTED
}

unsafe extern "C" fn mock_purge_owner(
    _engine: *mut abi::HmOcrEngine,
    _owner_id: u64,
    _err: *mut c_char,
    _err_len: usize,
) -> c_int {
    abi::HM_OCR_ERR_UNSUPPORTED
}

unsafe extern "C" fn mock_result_count(_res: *const abi::HmOcrResult) -> usize {
    0
}

unsafe extern "C" fn mock_result_text(
    _res: *const abi::HmOcrResult,
    _index: usize,
    _out_utf8: *mut *const c_char,
    _out_len: *mut usize,
) -> c_int {
    abi::HM_OCR_ERR_INVALID
}

unsafe extern "C" fn mock_result_tokens(
    _res: *const abi::HmOcrResult,
    _index: usize,
    _out_ids: *mut *const i32,
    _out_count: *mut usize,
) -> c_int {
    abi::HM_OCR_ERR_INVALID
}

unsafe extern "C" fn mock_result_stats(
    _res: *const abi::HmOcrResult,
    _index: usize,
    _out_stats: *mut abi::HmOcrCropStats,
) -> c_int {
    abi::HM_OCR_ERR_INVALID
}

unsafe extern "C" fn mock_result_region(
    _res: *const abi::HmOcrResult,
    _index: usize,
    _out_region: *mut abi::HmOcrLayoutRegion,
) -> c_int {
    abi::HM_OCR_ERR_INVALID
}

unsafe extern "C" fn mock_result_free(_res: *mut abi::HmOcrResult) {}

fn symbols() -> NativeOcrSymbols {
    NativeOcrSymbols {
        abi_version: mock_abi_version,
        status_string: mock_status_string,
        validate_model: mock_validate_model,
        open: mock_open_unused,
        close: mock_close,
        model_info: mock_model_info,
        readiness: mock_readiness,
        set_pacing: mock_set_pacing,
        recognize_crops: mock_recognize_crops,
        parse_page: mock_parse_page,
        purge_owner: mock_purge_owner,
        result_count: mock_result_count,
        result_text: mock_result_text,
        result_tokens: mock_result_tokens,
        result_stats: mock_result_stats,
        result_region: mock_result_region,
        result_free: mock_result_free,
    }
}

fn native_config() -> NativeOcrConfig {
    NativeOcrConfig {
        recognition_model_dir: "/tmp/mock-recognition".to_owned(),
        dp_workers: 2,
        threads_per_worker: 4,
        ..Default::default()
    }
}

#[test]
fn open_native_passes_layout_dir_with_null_vtable_and_attaches_layout() {
    reset_native_mock();
    let engine = NativeOcrEngine::from_symbols_native(
        symbols(),
        mock_open_native,
        "native-ocr",
        native_config(),
        "/tmp/mock-layout",
    )
    .expect("native open with layout");
    with_native_mock(|state| {
        assert_eq!(state.validate_calls, 1);
        assert_eq!(state.open_calls, 1);
        assert_eq!(state.readiness_calls, 1);
        assert_eq!(state.layout_dir, "/tmp/mock-layout");
        assert!(
            state.layout_null,
            "hm_ocr_open_native requires cfg.layout == NULL"
        );
        assert!(
            state.cfg_ok,
            "cfg ABI/struct_size must match halomesh_ocr.h"
        );
    });
    let caps = engine.capabilities();
    assert!(caps.available);
    assert!(caps.layout_attached);
    assert_eq!(caps.execution, OcrExecution::Cpu);
    assert_eq!(caps.layout_precision, OcrPrecision::F32);
    assert_eq!(caps.recognition_precision, OcrPrecision::Bf16);
    assert!(caps.native_weights);
    assert!(caps.purge_supported);
    assert_eq!(engine.model_info().total_tensors, 620);
    drop(engine);
    assert_eq!(with_native_mock(|state| state.close_calls), 1);
}

#[test]
fn open_native_rejects_incomplete_or_failed_readiness_proof() {
    reset_native_mock();
    with_native_mock(|state| state.readiness_status = abi::HM_OCR_ERR_LAYOUT);
    let err = NativeOcrEngine::from_symbols_native(
        symbols(),
        mock_open_native,
        "native-ocr",
        native_config(),
        "/tmp/mock-layout",
    );
    assert!(matches!(err, Err(NativeOcrError::Readiness(-10))));
    with_native_mock(|state| {
        assert_eq!(state.validate_calls, 1);
        assert_eq!(state.open_calls, 1);
        assert_eq!(state.readiness_calls, 1);
        assert_eq!(state.close_calls, 1);
    });

    let mutations: [(&str, ReadinessMutation); 6] = [
        ("recognition_ready", |proof| proof.recognition_ready = 0),
        ("layout_attached", |proof| proof.layout_attached = 0),
        ("layout_ready", |proof| proof.layout_ready = 0),
        ("reserved", |proof| proof._reserved = 1),
        ("abi", |proof| proof.abi_version = 2),
        ("layout_tensors", |proof| proof.layout.total_tensors = 930),
    ];
    for (name, mutate) in mutations {
        reset_native_mock();
        with_native_mock(|state| mutate(&mut state.readiness_proof));
        let err = NativeOcrEngine::from_symbols_native(
            symbols(),
            mock_open_native,
            "native-ocr",
            native_config(),
            "/tmp/mock-layout",
        );
        assert!(
            matches!(err, Err(NativeOcrError::ModelContract(_))),
            "{name} must fail readiness proof"
        );
        with_native_mock(|state| {
            assert_eq!(state.readiness_calls, 1, "{name}");
            assert_eq!(state.close_calls, 1, "{name}");
        });
    }
}

#[test]
fn open_native_rejects_validation_failure_before_open() {
    reset_native_mock();
    with_native_mock(|state| state.validate_status = abi::HM_OCR_ERR_MODEL);
    let err = NativeOcrEngine::from_symbols_native(
        symbols(),
        mock_open_native,
        "native-ocr",
        native_config(),
        "/tmp/mock-layout",
    );
    assert!(matches!(err, Err(NativeOcrError::EngineStatus(-4))));
    with_native_mock(|state| {
        assert_eq!(state.validate_calls, 1);
        assert_eq!(state.open_calls, 0);
        assert_eq!(state.readiness_calls, 0);
        assert_eq!(state.close_calls, 0);
    });
}

#[test]
fn open_native_rejects_incomplete_layout_configuration_and_open_errors() {
    reset_native_mock();
    let err = NativeOcrEngine::from_symbols_native(
        symbols(),
        mock_open_native,
        "native-ocr",
        native_config(),
        "",
    );
    assert!(matches!(
        err,
        Err(halomesh_control_plane::ocr::NativeOcrError::InvalidConfig(
            "layout_model_dir is required"
        ))
    ));
    assert_eq!(with_native_mock(|state| state.open_calls), 0);

    reset_native_mock();
    with_native_mock(|state| state.open_status = abi::HM_OCR_ERR_LAYOUT);
    let err = NativeOcrEngine::from_symbols_native(
        symbols(),
        mock_open_native,
        "native-ocr",
        native_config(),
        "/tmp/mock-layout",
    );
    assert!(matches!(
        err,
        Err(halomesh_control_plane::ocr::NativeOcrError::Open(-10))
    ));
    assert_eq!(with_native_mock(|state| state.open_calls), 1);
    assert_eq!(with_native_mock(|state| state.close_calls), 0);
}
