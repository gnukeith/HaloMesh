#![cfg(feature = "private-completion-receipt")]

use std::collections::BTreeSet;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::serve::ListenerExt;
use halomesh_control_plane::ffi::{
    Backend, BackendError, BatchRequest, BatchResult, DispatchTicket, FinishReason, TokenSink,
    UnavailableArmor, UnavailableAudio,
};
use halomesh_control_plane::http::{AppConfig, AppState, build_router};
use halomesh_control_plane::keys::KeyStore;
use halomesh_control_plane::metrics::Metrics;
use halomesh_control_plane::prefix::{MemoryBudget, PrefixCache, PrefixCoalescer};
use halomesh_control_plane::receipt::ReceiptSink;
use halomesh_control_plane::scheduler::{Scheduler, SchedulerConfig};
use halomesh_control_plane::tokenizer::HfTokenizer;
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

static COUNTER: AtomicU64 = AtomicU64::new(0);
const TEST_KEY: [u8; 32] = [0x5au8; 32];
const ADMIN_KEY: &str = "hm1_admin_key_for_tests_0123456789abcdef";
const TOKENIZER_JSON: &str = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "WordLevel",
    "vocab": {"<unk>": 0, "hello": 1, "halo": 2, "seed": 3, "receipt": 4},
    "unk_token": "<unk>"
  }
}"#;
const RECEIPT_FIELDS: [&str; 11] = [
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
];

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "halomesh-receipt-it-{label}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).expect("temp dir");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).expect("temp mode");
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct ScriptBackend {
    events: Vec<(u32, String, u32)>,
    output_tokens: u64,
    finish_reason: FinishReason,
    failure: Option<BackendError>,
    slow_cancel: bool,
}

impl ScriptBackend {
    fn new(events: Vec<(u32, &str, u32)>, output_tokens: u64) -> Arc<Self> {
        Arc::new(Self {
            events: events
                .into_iter()
                .map(|(id, text, flags)| (id, text.to_owned(), flags))
                .collect(),
            output_tokens,
            finish_reason: FinishReason::Stop,
            failure: None,
            slow_cancel: false,
        })
    }

    fn failure(error: BackendError) -> Arc<Self> {
        Arc::new(Self {
            events: Vec::new(),
            output_tokens: 0,
            finish_reason: FinishReason::Stop,
            failure: Some(error),
            slow_cancel: false,
        })
    }

    fn slow_cancel(token_id: u32, text: &str) -> Arc<Self> {
        Arc::new(Self {
            events: vec![(token_id, text.to_owned(), 0)],
            output_tokens: 1,
            finish_reason: FinishReason::Stop,
            failure: None,
            slow_cancel: true,
        })
    }
}

impl Backend for ScriptBackend {
    fn submit_batch(
        &self,
        _ticket: &DispatchTicket,
        request: &BatchRequest,
        sink: &dyn TokenSink,
    ) -> Result<BatchResult, BackendError> {
        if self.slow_cancel {
            let (token_id, text, flags) = &self.events[0];
            let _ = sink.emit(*token_id, text, 0, *flags);
            let deadline = Instant::now() + Duration::from_secs(5);
            while !request.cancel.load(Ordering::Acquire) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(2));
            }
            return Err(BackendError::Cancelled);
        }
        if let Some(error) = &self.failure {
            return Err(error.clone());
        }
        for (index, (token_id, text, flags)) in self.events.iter().enumerate() {
            if request.cancel.load(Ordering::Acquire) {
                return Err(BackendError::Cancelled);
            }
            let _ = sink.emit(*token_id, text, index as u32, *flags);
        }
        Ok(BatchResult {
            output_text: self
                .events
                .iter()
                .map(|(_, text, _)| text.as_str())
                .collect(),
            input_tokens: request.input_tokens.len() as u64,
            output_tokens: self.output_tokens,
            cache_hit_tokens: 0,
            finish_reason: self.finish_reason,
        })
    }

    fn supports_prefix_cache(&self) -> bool {
        false
    }

    fn supports_seed_drafts(&self) -> bool {
        false
    }
}

fn chat_body(prompt: &str, seed: u64, stream: bool) -> String {
    serde_json::json!({
        "model": "receipt-test-model",
        "messages": [{"role": "user", "content": prompt}],
        "stream": stream,
        "max_tokens": 8,
        "seed": seed,
    })
    .to_string()
}

fn make_state(
    dir: &Path,
    backend: Arc<dyn Backend>,
    receipt_path: &Path,
    key: [u8; 32],
) -> (AppState, String) {
    fs::write(dir.join("tokenizer.json"), TOKENIZER_JSON).expect("tokenizer file");
    let tokenizer =
        Arc::new(HfTokenizer::from_file(dir.join("tokenizer.json")).expect("tokenizer"));
    let keys = Arc::new(
        KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), Some(ADMIN_KEY)).expect("keys"),
    );
    let user = keys.add_key(Some(42), true, false).expect("user key");
    let bearer = format!("Bearer {}", user.raw_key);
    let budget = Arc::new(Mutex::new(
        MemoryBudget::new(512 * 1024 * 1024, 2_000_000, 1_000_000).expect("budget"),
    ));
    let cache = Arc::new(Mutex::new(PrefixCache::new(budget.clone())));
    let scheduler = Arc::new(Scheduler::new(
        keys.clone(),
        budget,
        backend,
        SchedulerConfig::default(),
    ));
    let config = AppConfig {
        receipt_sink: Some(Arc::new(
            ReceiptSink::open(receipt_path, key).expect("receipt sink"),
        )),
        ..AppConfig::default()
    };
    let publisher = halomesh_control_plane::checkpoint_publish::CheckpointPublisher::new(
        cache.clone(),
        keys.clone(),
        64,
    )
    .expect("publisher");
    let state = AppState {
        keys,
        cache,
        publisher,
        coalescer: Arc::new(PrefixCoalescer::new()),
        scheduler,
        armor: Arc::new(UnavailableArmor),
        audio: Arc::new(UnavailableAudio),
        metrics: Arc::new(Metrics::new()),
        tokenizer,
        config,
    };
    (state, bearer)
}

async fn spawn(state: AppState) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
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

async fn request(
    addr: std::net::SocketAddr,
    path: &str,
    headers: &[(&str, &str)],
    body: &str,
) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let mut message = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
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
    let status = text
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .unwrap_or(0);
    let body = text
        .split_once("\r\n\r\n")
        .map(|(_, body)| body.to_owned())
        .unwrap_or_default();
    (status, body)
}

fn parse_receipts(raw: &str) -> Vec<Value> {
    raw.lines()
        .map(|line| serde_json::from_str(line).expect("receipt json"))
        .collect()
}

fn assert_private_schema(line: &Value) {
    let keys: BTreeSet<&str> = line
        .as_object()
        .expect("receipt object")
        .keys()
        .map(String::as_str)
        .collect();
    let expected: BTreeSet<&str> = RECEIPT_FIELDS.into_iter().collect();
    assert_eq!(keys, expected);
    assert_eq!(line["version"], 1);
    assert_eq!(
        line["token_chains"].as_array().expect("chains").len(),
        line["emitted_count"].as_u64().expect("count") as usize
    );
}

async fn run_case(
    label: &str,
    backend: Arc<dyn Backend>,
    body: &str,
) -> (u16, String, Value, String) {
    let dir = TempDir::new(label);
    let receipt_path = dir.0.join("receipt.jsonl");
    let (state, bearer) = make_state(&dir.0, backend, &receipt_path, TEST_KEY);
    let (addr, server) = spawn(state).await;
    let (status, response_body) = request(
        addr,
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        body,
    )
    .await;
    server.abort();
    let _ = server.await;
    let raw = fs::read_to_string(&receipt_path).expect("receipt file");
    let entries = parse_receipts(&raw);
    assert_eq!(entries.len(), 1, "one terminal receipt");
    assert_private_schema(&entries[0]);
    assert_eq!(
        fs::metadata(&receipt_path)
            .expect("meta")
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
    (status, response_body, entries[0].clone(), raw)
}

#[tokio::test]
async fn completed_stream_and_nonstream_receipts_commit_hidden_and_eos_tokens() {
    let backend = ScriptBackend::new(
        vec![(314_159, "", 0), (271_828, "hello", 0), (161_803, "", 2)],
        3,
    );
    let prompt = "PROMPT_CANARY_ALPHA hello halo";
    let (status, _body, nonstream, raw) = run_case(
        "nonstream",
        backend.clone(),
        &chat_body(prompt, 424_242, false),
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(nonstream["seed"], 424_242);
    assert_eq!(nonstream["status"], "completed");
    assert_eq!(nonstream["finish_reason"], "stop");
    assert_eq!(nonstream["emitted_count"], 3);
    assert_eq!(nonstream["reported_output_tokens"], 3);
    assert!(nonstream["prompt_count"].as_u64().expect("prompt count") > 0);
    assert_eq!(
        nonstream["token_chains"].as_array().expect("chains").len(),
        3
    );
    for secret in ["PROMPT_CANARY_ALPHA", ADMIN_KEY, "hm1_"] {
        assert!(!raw.contains(secret), "receipt leaked canary {secret}");
    }

    let (status, body, stream, raw) =
        run_case("stream", backend, &chat_body(prompt, 424_243, true)).await;
    assert_eq!(status, 200);
    assert!(body.contains("data: [DONE]"));
    assert_eq!(stream["status"], "completed");
    assert_eq!(stream["emitted_count"], 3);
    assert_eq!(stream["reported_output_tokens"], 3);
    assert_eq!(stream["finish_reason"], "stop");
    assert_eq!(stream["token_chains"].as_array().expect("chains").len(), 3);
    for secret in ["PROMPT_CANARY_ALPHA", ADMIN_KEY, "hm1_"] {
        assert!(!raw.contains(secret), "receipt leaked canary {secret}");
    }
}

#[tokio::test]
async fn divergence_controls_locate_first_changed_token_and_prompt_mismatch() {
    let prompt_a = "hello halo seed receipt";
    let prompt_b = "halo hello seed receipt";
    let seed = 987_654_321_123;
    let left = ScriptBackend::new(
        vec![
            (111_111, "hello", 0),
            (222_222, "halo", 0),
            (333_333, "", 2),
        ],
        3,
    );
    let right = ScriptBackend::new(
        vec![
            (111_111, "hello", 0),
            (444_444, "halo", 0),
            (333_333, "", 2),
        ],
        3,
    );
    let (_, _, a, _) = run_case("left", left.clone(), &chat_body(prompt_a, seed, false)).await;
    let (_, _, b, _) = run_case("right", right, &chat_body(prompt_a, seed, false)).await;
    let (_, _, b_prompt, _) = run_case("prompt", left, &chat_body(prompt_b, seed, false)).await;

    assert_eq!(a["status"], "completed");
    assert_eq!(b["status"], "completed");
    assert_eq!(a["key_id"], b["key_id"]);
    assert_eq!(a["prompt_digest"], b["prompt_digest"]);
    let chain_a = a["token_chains"].as_array().expect("left chains");
    let chain_b = b["token_chains"].as_array().expect("right chains");
    assert_eq!(chain_a.len(), 3);
    assert_eq!(chain_b.len(), 3);
    assert_eq!(chain_a[0], chain_b[0]);
    assert_ne!(chain_a[1], chain_b[1]);
    assert_ne!(chain_a[2], chain_b[2]);

    assert_eq!(a["key_id"], b_prompt["key_id"]);
    assert_ne!(a["prompt_digest"], b_prompt["prompt_digest"]);
    assert_ne!(a["token_chains"], b_prompt["token_chains"]);
}

#[tokio::test]
async fn failed_overflow_and_dropped_receipts_are_distinct() {
    let canary = "SECRET_BACKEND_DETAIL_CANARY";
    let (status, _body, failed, raw) = run_case(
        "failed",
        ScriptBackend::failure(BackendError::Rejected(canary.to_owned())),
        &chat_body("hello halo", 555_001, false),
    )
    .await;
    assert_ne!(status, 200);
    assert_eq!(failed["status"], "failed");
    assert_eq!(failed["detail"], "request_error");
    assert_eq!(failed["emitted_count"], 0);
    assert!(!raw.contains(canary));

    let (status, _body, stream_failed, raw) = run_case(
        "stream-failed",
        ScriptBackend::failure(BackendError::Unavailable),
        &chat_body("hello halo", 555_002, true),
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(stream_failed["status"], "failed");
    assert_eq!(stream_failed["detail"], "stream_error");
    assert!(!raw.contains("Unavailable"));

    let overflow_text = "x".repeat(300);
    let (status, _body, overflow, raw) = run_case(
        "overflow",
        ScriptBackend::new(vec![(999_999, overflow_text.as_str(), 0)], 1),
        &chat_body("hello halo", 555_003, true),
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(overflow["status"], "overflow");
    assert_eq!(overflow["detail"], "token_ring");
    assert!(!raw.contains(&overflow_text));

    let dir = TempDir::new("dropped");
    let receipt_path = dir.0.join("receipt.jsonl");
    let backend = ScriptBackend::slow_cancel(777_777, "hello");
    let (state, bearer) = make_state(&dir.0, backend, &receipt_path, TEST_KEY);
    let (addr, server) = spawn(state).await;
    let body = chat_body("hello halo", 555_004, true);
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let request_head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nAuthorization: {bearer}\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(request_head.as_bytes())
        .await
        .expect("write drop request");
    let mut first = [0u8; 1024];
    let read = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut first))
        .await
        .expect("response headers timeout")
        .expect("read headers");
    assert!(read > 0);
    drop(stream);

    let deadline = Instant::now() + Duration::from_secs(3);
    let raw = loop {
        if let Ok(raw) = fs::read_to_string(&receipt_path)
            && raw.lines().count() >= 1
        {
            break raw;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for dropped receipt"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    };
    server.abort();
    let _ = server.await;
    let entries = parse_receipts(&raw);
    assert_eq!(entries.len(), 1);
    assert_private_schema(&entries[0]);
    assert_eq!(entries[0]["status"], "dropped");
    assert_eq!(entries[0]["detail"], "request_dropped");
    assert_eq!(
        fs::metadata(&receipt_path)
            .expect("dropped meta")
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
}
