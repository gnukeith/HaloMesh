mod common;

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use common::{dechunk, make_state, temp_dir};
use halomesh_control_plane::ffi::{
    Backend, BackendError, BatchRequest, BatchResult, DispatchTicket, FinishReason, StringSink,
    TokenSink, UnavailableArmor, UnavailableAudio,
};
use halomesh_control_plane::http::{AppConfig, build_router};
use halomesh_control_plane::keys::KeyStore;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

struct BlockingSecondCall {
    calls: AtomicU32,
    started: tokio::sync::mpsc::Sender<Arc<AtomicBool>>,
    release: Mutex<mpsc::Receiver<()>>,
}

impl Backend for BlockingSecondCall {
    fn submit_batch(
        &self,
        _ticket: &DispatchTicket,
        request: &BatchRequest,
        sink: &dyn TokenSink,
    ) -> Result<BatchResult, BackendError> {
        let call = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
        self.started
            .try_send(request.cancel.clone())
            .expect("started");
        if call >= 2 {
            self.release
                .lock()
                .expect("release")
                .recv_timeout(Duration::from_secs(5))
                .map_err(|_| BackendError::TimedOut)?;
        }
        let text = if call >= 2 { "second" } else { "first" };
        let _ = sink.emit(1, text, 0, 0);
        Ok(BatchResult {
            output_text: text.to_owned(),
            input_tokens: request.input_tokens.len() as u64,
            output_tokens: 1,
            cache_hit_tokens: 0,
            finish_reason: FinishReason::Stop,
        })
    }
}

#[tokio::test]
async fn timeout_keeps_prefix_lease_until_backend_actually_returns() {
    check_cancelled_request(false).await;
}

#[tokio::test]
async fn disconnect_cancels_non_streaming_request_without_releasing_its_lease() {
    check_cancelled_request(true).await;
}

async fn check_cancelled_request(disconnect: bool) {
    let dir = temp_dir("timeout-lease");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(80), true, false).expect("user");
    let key = user.raw_key.clone();
    let (started, mut calls) = tokio::sync::mpsc::channel(1);
    let (release, wait) = mpsc::channel();
    let backend = Arc::new(BlockingSecondCall {
        calls: AtomicU32::new(0),
        started,
        release: Mutex::new(wait),
    });
    let config = AppConfig {
        backend_timeout: if disconnect {
            Duration::from_secs(60)
        } else {
            Duration::from_millis(120)
        },
        ..Default::default()
    };
    let state = make_state(
        keys,
        backend,
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        config,
    );
    let cache = state.cache.clone();
    let scheduler = state.scheduler.clone();
    let app = build_router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (shutdown, stop) = tokio::sync::oneshot::channel();
    let server = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async { stop.await.expect("shutdown signal") })
            .await
            .expect("serve");
    });

    let bearer = format!("Bearer {key}");
    let body = r#"{"model":"fixture","messages":[{"role":"user","content":"prefix safety test"}],"max_tokens":4}"#;

    async fn request(addr: std::net::SocketAddr, bearer: &str, body: &str) -> TcpStream {
        let mut stream = TcpStream::connect(addr).await.expect("connect");
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nAuthorization: {bearer}\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        stream.write_all(head.as_bytes()).await.expect("head");
        stream.write_all(body.as_bytes()).await.expect("body");
        stream
    }

    async fn response(mut stream: TcpStream) -> (u16, String) {
        let mut bytes = Vec::new();
        tokio::time::timeout(Duration::from_secs(5), stream.read_to_end(&mut bytes))
            .await
            .expect("response timed out")
            .expect("read response");
        let text = String::from_utf8_lossy(&bytes).into_owned();
        let mut parts = text.splitn(2, "\r\n\r\n");
        let response_head = parts.next().unwrap_or_default().to_owned();
        let raw = parts.next().unwrap_or_default().as_bytes();
        let response_body = if response_head
            .to_ascii_lowercase()
            .contains("transfer-encoding: chunked")
        {
            String::from_utf8_lossy(&dechunk(raw)).into_owned()
        } else {
            String::from_utf8_lossy(raw).into_owned()
        };
        let status = response_head
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse::<u16>().ok())
            .unwrap_or(0);
        (status, response_body)
    }

    let first = request(addr, &bearer, body).await;
    let (status, _) = response(first).await;
    assert_eq!(status, 200);
    let completed = calls.try_recv().expect("first call");
    assert!(!completed.load(Ordering::Acquire));
    {
        let cache = cache.lock().expect("cache");
        assert_eq!(cache.checkpoint_count(), 1);
    }

    let second = request(addr, &bearer, body).await;
    let cancel = tokio::time::timeout(Duration::from_secs(2), calls.recv())
        .await
        .expect("backend did not start")
        .expect("second call");
    if disconnect {
        assert!(!cancel.load(Ordering::Acquire));
        second.set_zero_linger().expect("reset on close");
        drop(second);
    } else {
        let (status, body) = response(second).await;
        assert_eq!(status, 504);
        let error: serde_json::Value = serde_json::from_str(&body).expect("error body");
        assert_eq!(error["error"]["type"], "timeout");
    }
    shutdown.send(()).expect("shutdown");
    tokio::time::timeout(Duration::from_secs(2), server)
        .await
        .expect("server did not drain")
        .expect("server task");
    assert!(cancel.load(Ordering::Acquire), "backend work not cancelled");
    // Retaining the scheduler here could make the worker join itself on shutdown.
    let scheduler = Arc::into_inner(scheduler).expect("worker retained the scheduler");

    // Cancellation signals the worker, which still owns the lease until it returns.
    assert_eq!(scheduler.running(), 1);
    {
        let mut cache = cache.lock().expect("cache");
        assert_eq!(cache.checkpoint_refcount(1), Some(1));
        assert_eq!(cache.evict_lru_for(80).expect("evict"), None);
        assert_eq!(cache.checkpoint_count(), 1);
    }

    // Let the backend finish; the closure drops the lease only now.
    release.send(()).expect("release worker");
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    loop {
        {
            let mut cache = cache.lock().expect("cache");
            if cache.checkpoint_refcount(1) == Some(0) {
                assert_eq!(cache.evict_lru_for(80).expect("evict"), Some(1));
                break;
            }
        }
        assert!(
            std::time::Instant::now() < deadline,
            "lease was not released"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(scheduler.running(), 0);
    assert_eq!(
        cache
            .lock()
            .expect("cache")
            .budget()
            .lock()
            .expect("budget")
            .kv_used(),
        0
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[allow(dead_code)]
fn _unused(_: StringSink) {}
