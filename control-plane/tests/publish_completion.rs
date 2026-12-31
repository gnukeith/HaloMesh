mod common;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::{make_state, temp_dir};
use halomesh_control_plane::ffi::{
    Backend, BackendError, BatchRequest, BatchResult, DispatchTicket, FinishReason, TokenSink,
    UnavailableArmor, UnavailableAudio,
};
use halomesh_control_plane::http::{AppConfig, AppState, build_router};
use halomesh_control_plane::keys::KeyStore;
use halomesh_control_plane::trace_sink::DeliveryTraceSink;
use halomesh_control_plane::wire::{ChatRequest, build_prompt, resolve_format_options};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

struct Gate {
    started: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
    release: Mutex<std::sync::mpsc::Receiver<()>>,
}

struct GatedBackend {
    gate: Arc<Gate>,
}

impl Backend for GatedBackend {
    fn submit_batch(
        &self,
        _ticket: &DispatchTicket,
        request: &BatchRequest,
        sink: &dyn TokenSink,
    ) -> Result<BatchResult, BackendError> {
        if let Some(tx) = self.gate.started.lock().expect("started").take() {
            let _ = tx.send(());
        }
        let _ = self
            .gate
            .release
            .lock()
            .expect("release")
            .recv_timeout(Duration::from_secs(5));
        let chunks = ["mock reasoning", "</think>", "mock:stalled"];
        for (index, chunk) in chunks.iter().enumerate() {
            if !sink.emit(0, chunk, index as u32, 0) {
                return Err(BackendError::Rejected(
                    "token sink rejected output".to_owned(),
                ));
            }
        }
        let output_tokens = u64::from(request.max_tokens.min(8)).max(1);
        Ok(BatchResult {
            output_text: "mock reasoning</think>mock:stalled".to_owned(),
            input_tokens: request.input_tokens.len() as u64,
            output_tokens,
            cache_hit_tokens: request
                .prefix
                .as_ref()
                .map(|prefix| prefix.matched_tokens as u64)
                .unwrap_or(0),
            finish_reason: FinishReason::Stop,
        })
    }
}

fn dechunk(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut rest = bytes;
    loop {
        let Some(pos) = rest.windows(2).position(|w| w == b"\r\n") else {
            out.extend_from_slice(rest);
            break;
        };
        let size_text = String::from_utf8_lossy(&rest[..pos]);
        let size_text = size_text.split(';').next().unwrap_or("").trim();
        let Ok(size) = usize::from_str_radix(size_text, 16) else {
            break;
        };
        rest = &rest[pos + 2..];
        if size == 0 {
            break;
        }
        if rest.len() < size {
            out.extend_from_slice(rest);
            break;
        }
        out.extend_from_slice(&rest[..size]);
        rest = &rest[size..];
        if rest.starts_with(b"\r\n") {
            rest = &rest[2..];
        }
    }
    out
}

async fn request(
    addr: std::net::SocketAddr,
    headers: &[(&str, &str)],
    body: &str,
) -> (u16, String) {
    post(addr, "/v1/chat/completions", headers, body).await
}

async fn post(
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
    (status, response_body)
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

async fn stalled_publisher_case(stream: bool) {
    let label = if stream {
        "publish-stall-stream"
    } else {
        "publish-stall-nonstream"
    };
    let dir = temp_dir(label);
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(61), true, false).expect("user");
    let owner = user.info.user_id;
    let bearer = format!("Bearer {}", user.raw_key);
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let gate = Arc::new(Gate {
        started: Mutex::new(Some(started_tx)),
        release: Mutex::new(release_rx),
    });
    let trace_path = dir.join("delivery.jsonl");
    let trace = DeliveryTraceSink::spawn(
        trace_path.to_str().expect("trace path"),
        label,
        Some("allow"),
        "unpinned",
        false,
        None,
    )
    .expect("delivery trace");
    let config = AppConfig {
        delivery_trace: Some(trace.clone()),
        ..AppConfig::default()
    };
    let state = make_state(
        keys,
        Arc::new(GatedBackend { gate: gate.clone() }),
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        config,
    );
    let body = format!(
        r#"{{"model":"halomesh-model","messages":[{{"role":"user","content":"{}"}}],"stream":{},"max_tokens":3}}"#,
        "cached prefix ".repeat(160),
        stream
    );
    let request_json: ChatRequest = serde_json::from_str(&body).expect("request");
    let (thinking, _) = resolve_format_options(&request_json).expect("format options");
    let plan = build_prompt(&state.tokenizer, &request_json, thinking).expect("prompt");
    let cache = state.cache.clone();
    let publisher = state.publisher.clone();
    let checkpoint_id = cache
        .lock()
        .expect("cache")
        .insert_checkpoint(
            owner,
            halomesh_control_plane::ffi::model_scope_id(&state.config.served_model),
            state.tokenizer.hash(),
            plan.tokens.clone(),
        )
        .expect("insert checkpoint");
    let (addr, server) = spawn(state).await;

    let bearer_header = bearer.clone();
    let body_task = body.clone();
    let handle = tokio::spawn(async move {
        request(
            addr,
            &[("Authorization", bearer_header.as_str())],
            &body_task,
        )
        .await
    });
    tokio::time::timeout(Duration::from_secs(5), started_rx)
        .await
        .expect("backend start timeout")
        .expect("backend started");

    // Simulate a stalled publisher holding the cache lock after request setup.
    let (locked_tx, locked_rx) = tokio::sync::oneshot::channel();
    let (unlock_tx, unlock_rx) = std::sync::mpsc::channel::<()>();
    let cache_for_stall = cache.clone();
    let stall = std::thread::spawn(move || {
        let _guard = cache_for_stall.lock().expect("cache lock");
        let _ = locked_tx.send(());
        let _ = unlock_rx.recv();
    });
    tokio::time::timeout(Duration::from_secs(5), locked_rx)
        .await
        .expect("cache stall lock timeout")
        .expect("cache stall locked");

    release_tx.send(()).expect("release backend");
    let (status, response_body) = tokio::time::timeout(Duration::from_secs(2), handle)
        .await
        .expect("response must complete while the cache lock is stalled")
        .expect("request task");
    assert_eq!(status, 200, "body: {response_body}");
    assert!(response_body.contains("stalled"), "body: {response_body}");
    assert!(
        !publisher.wait_idle(Duration::from_millis(50)),
        "publisher must still be stalled behind the held cache lock"
    );

    unlock_tx.send(()).expect("unlock cache");
    tokio::task::spawn_blocking(move || stall.join().expect("stall thread"))
        .await
        .expect("join stall");
    assert!(publisher.wait_idle(Duration::from_secs(5)));
    let stats = publisher.stats();
    assert_eq!(
        stats.published, 1,
        "publish completes after the stall clears"
    );
    assert_eq!(
        cache
            .lock()
            .expect("cache")
            .checkpoint_refcount(checkpoint_id),
        Some(0),
        "deferred lease release must run and drop the checkpoint refcount"
    );

    trace.flush();
    let events: Vec<serde_json::Value> = std::fs::read_to_string(&trace_path)
        .expect("trace file")
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect();
    let end = events
        .iter()
        .rev()
        .find(|event| event["type"] == "stream_end")
        .expect("stream_end event");
    let done_ns = end["done_ns"].as_u64().expect("done_ns");
    let first_token_ns = end["first_token_ns"].as_u64().expect("first_token_ns");
    let publish_start = end["extras"]["checkpoint_publish_start_ns"]
        .as_u64()
        .expect("checkpoint_publish_start_ns");
    let publish_end = end["extras"]["checkpoint_publish_end_ns"]
        .as_u64()
        .expect("checkpoint_publish_end_ns");
    let finalize_start = end["extras"]["finalize_start_ns"]
        .as_u64()
        .expect("finalize_start_ns");
    assert!(first_token_ns <= publish_start);
    assert!(done_ns <= publish_start);
    assert!(publish_start <= publish_end);
    assert!(publish_end <= finalize_start);

    trace.shutdown();
    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn non_stream_completion_not_delayed_by_stalled_publisher() {
    stalled_publisher_case(false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn streaming_completion_not_delayed_by_stalled_publisher() {
    stalled_publisher_case(true).await;
}

async fn full_queue_lock_contention_case(stream: bool) {
    use halomesh_control_plane::checkpoint_publish::PublishJob;
    use halomesh_control_plane::keys::AuthContext;

    let label = if stream {
        "fullq-stream"
    } else {
        "fullq-nonstream"
    };
    let dir = temp_dir(label);
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(62), true, false).expect("user");
    let owner = user.info.user_id;
    let bearer = format!("Bearer {}", user.raw_key);
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let gate = Arc::new(Gate {
        started: Mutex::new(Some(started_tx)),
        release: Mutex::new(release_rx),
    });
    let state = make_state(
        keys,
        Arc::new(GatedBackend { gate: gate.clone() }),
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig::default(),
    );
    let body = format!(
        r#"{{"model":"halomesh-model","messages":[{{"role":"user","content":"{}"}}],"stream":{},"max_tokens":3}}"#,
        "cached prefix ".repeat(160),
        stream
    );
    let request_json: ChatRequest = serde_json::from_str(&body).expect("request");
    let (thinking, _) = resolve_format_options(&request_json).expect("format options");
    let plan = build_prompt(&state.tokenizer, &request_json, thinking).expect("prompt");
    let cache = state.cache.clone();
    let publisher = state.publisher.clone();
    let model_id = halomesh_control_plane::ffi::model_scope_id(&state.config.served_model);
    let tok_hash = state.tokenizer.hash();
    let checkpoint_id = cache
        .lock()
        .expect("cache")
        .insert_checkpoint(owner, model_id, tok_hash, plan.tokens.clone())
        .expect("insert checkpoint");
    let purge_epoch = cache.lock().expect("cache").owner_purge_epoch(owner);
    let auth = AuthContext {
        key_id: user.info.id,
        user_id: owner,
        armor_default: true,
        admin: false,
    };
    let (addr, server) = spawn(state).await;

    let bearer_header = bearer.clone();
    let body_task = body.clone();
    let handle = tokio::spawn(async move {
        request(
            addr,
            &[("Authorization", bearer_header.as_str())],
            &body_task,
        )
        .await
    });
    tokio::time::timeout(Duration::from_secs(5), started_rx)
        .await
        .expect("backend start timeout")
        .expect("backend started");

    // Hold the cache lock and fill the bounded publisher queue so both the
    // completion lease release and publication hit full-queue rollback paths.
    let (locked_tx, locked_rx) = tokio::sync::oneshot::channel();
    let (unlock_tx, unlock_rx) = std::sync::mpsc::channel::<()>();
    let cache_for_stall = cache.clone();
    let stall = std::thread::spawn(move || {
        let _guard = cache_for_stall.lock().expect("cache lock");
        let _ = locked_tx.send(());
        let _ = unlock_rx.recv();
    });
    tokio::time::timeout(Duration::from_secs(5), locked_rx)
        .await
        .expect("cache stall lock timeout")
        .expect("cache stall locked");
    let mut accepted = 0usize;
    for _ in 0..80 {
        if publisher.try_publish(PublishJob {
            auth: auth.clone(),
            owner,
            model_id,
            tok_hash,
            tokens: plan.tokens.clone(),
            image_digests: Vec::new(),
            purge_epoch,
        }) {
            accepted += 1;
        }
    }
    assert!(accepted >= 1, "at least one queued publication must fit");
    assert!(
        publisher.stats().dropped >= 1,
        "publisher queue must be full before the completion callback runs"
    );

    release_tx.send(()).expect("release backend");
    let (status, response_body) = tokio::time::timeout(Duration::from_secs(2), handle)
        .await
        .expect("response must complete with a full queue and stalled cache lock")
        .expect("request task");
    assert_eq!(status, 200, "body: {response_body}");
    assert!(response_body.contains("stalled"), "body: {response_body}");

    unlock_tx.send(()).expect("unlock cache");
    tokio::task::spawn_blocking(move || stall.join().expect("stall thread"))
        .await
        .expect("join stall");
    assert!(publisher.wait_idle(Duration::from_secs(10)));
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if cache
                .lock()
                .expect("cache")
                .checkpoint_refcount(checkpoint_id)
                == Some(0)
            {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("deferred lease release must drop the checkpoint refcount");
    assert!(
        publisher.stats().dropped >= 1,
        "completion publication rollback must count as dropped"
    );

    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn purge_during_pinned_request_blocks_completion_publication() {
    let dir = temp_dir("purge-pinned");
    let admin_key = "hm1_admin_key_for_tests_0123456789abcdef";
    let keys = Arc::new(
        KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), Some(admin_key)).expect("keys"),
    );
    let user = keys.add_key(Some(63), true, false).expect("user");
    let sibling = keys.add_key(Some(63), true, false).expect("sibling");
    let owner = user.info.user_id;
    let bearer = format!("Bearer {}", user.raw_key);
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let gate = Arc::new(Gate {
        started: Mutex::new(Some(started_tx)),
        release: Mutex::new(release_rx),
    });
    let state = make_state(
        keys,
        Arc::new(GatedBackend { gate: gate.clone() }),
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig::default(),
    );
    let body = format!(
        r#"{{"model":"halomesh-model","messages":[{{"role":"user","content":"{}"}}],"stream":false,"max_tokens":3}}"#,
        "cached prefix ".repeat(160)
    );
    let request_json: ChatRequest = serde_json::from_str(&body).expect("request");
    let (thinking, _) = resolve_format_options(&request_json).expect("format options");
    let plan = build_prompt(&state.tokenizer, &request_json, thinking).expect("prompt");
    let cache = state.cache.clone();
    let publisher = state.publisher.clone();
    let model_id = halomesh_control_plane::ffi::model_scope_id(&state.config.served_model);
    let tok_hash = state.tokenizer.hash();
    let checkpoint_id = cache
        .lock()
        .expect("cache")
        .insert_checkpoint(owner, model_id, tok_hash, plan.tokens.clone())
        .expect("insert checkpoint");
    let (addr, server) = spawn(state).await;
    let bearer_header = bearer.clone();
    let body_task = body.clone();
    let handle = tokio::spawn(async move {
        request(
            addr,
            &[("Authorization", bearer_header.as_str())],
            &body_task,
        )
        .await
    });
    tokio::time::timeout(Duration::from_secs(5), started_rx)
        .await
        .expect("backend start timeout")
        .expect("backend started");
    assert_eq!(
        cache
            .lock()
            .expect("cache")
            .checkpoint_refcount(checkpoint_id),
        Some(1),
        "request pins the pre-purge checkpoint lease"
    );
    let admin_bearer = format!("Bearer {admin_key}");
    let (revoke_status, revoke_body) = tokio::time::timeout(
        Duration::from_secs(5),
        post(
            addr,
            &format!("/admin/keys/{}/revoke", sibling.info.id),
            &[("Authorization", admin_bearer.as_str())],
            "",
        ),
    )
    .await
    .expect("admin revoke timeout");
    assert_eq!(revoke_status, 200, "revoke body: {revoke_body}");
    assert!(
        cache.lock().expect("cache").is_purge_pending(owner),
        "pinned lease keeps the purge fence pending"
    );
    release_tx.send(()).expect("release backend");
    let (status, response_body) = tokio::time::timeout(Duration::from_secs(2), handle)
        .await
        .expect("response completes")
        .expect("request task");
    assert_eq!(status, 200, "body: {response_body}");
    assert!(publisher.wait_idle(Duration::from_secs(5)));
    let stats = publisher.stats();
    assert_eq!(
        stats.published, 0,
        "pre-purge request must not repopulate cache"
    );
    assert_eq!(stats.rejected, 1);
    let mut guard = cache.lock().expect("cache");
    assert!(!guard.is_purge_pending(owner));
    assert!(
        guard
            .acquire_prefix(owner, model_id, tok_hash, &plan.tokens)
            .expect("acquire")
            .is_none()
    );
    drop(guard);
    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn non_stream_completion_full_queue_and_lock_contention() {
    full_queue_lock_contention_case(false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn streaming_completion_full_queue_and_lock_contention() {
    full_queue_lock_contention_case(true).await;
}
