mod common;

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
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
    started: (Mutex<bool>, Condvar),
    release: (Mutex<bool>, Condvar),
}

impl Backend for BlockingSecondCall {
    fn submit_batch(
        &self,
        _ticket: &DispatchTicket,
        request: &BatchRequest,
        sink: &dyn TokenSink,
    ) -> Result<BatchResult, BackendError> {
        let call = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
        if call >= 2 {
            {
                let mut started = self.started.0.lock().expect("started");
                *started = true;
                self.started.1.notify_all();
            }
            let mut release = self.release.0.lock().expect("release");
            while !*release {
                release = self.release.1.wait(release).expect("wait release");
            }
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
    let dir = temp_dir("timeout-lease");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(80), true, false).expect("user");
    let key = user.raw_key.clone();
    let backend = Arc::new(BlockingSecondCall {
        calls: AtomicU32::new(0),
        started: (Mutex::new(false), Condvar::new()),
        release: (Mutex::new(false), Condvar::new()),
    });
    let config = AppConfig {
        backend_timeout: Duration::from_millis(120),
        ..common::chat_config()
    };
    let state = make_state(
        keys,
        backend.clone(),
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        config,
    );
    let cache = state.cache.clone();
    let scheduler = state.scheduler.clone();
    let app = build_router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let bearer = format!("Bearer {key}");
    let body = r#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"timeout prefix safety test"}],"max_tokens":4}"#;

    async fn request(addr: std::net::SocketAddr, bearer: &str, body: &str) -> (u16, String) {
        let mut stream = TcpStream::connect(addr).await.expect("connect");
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nAuthorization: {bearer}\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        stream.write_all(head.as_bytes()).await.expect("head");
        stream.write_all(body.as_bytes()).await.expect("body");
        let mut bytes = Vec::new();
        let _ = tokio::time::timeout(Duration::from_secs(5), stream.read_to_end(&mut bytes)).await;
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

    let (status, _) = request(addr, &bearer, body).await;
    assert_eq!(status, 200);
    {
        let cache = cache.lock().expect("cache");
        assert_eq!(cache.checkpoint_count(), 1);
    }

    let second = tokio::spawn({
        let bearer = bearer.clone();
        let body = body.to_owned();
        async move { request(addr, &bearer, &body).await }
    });
    // Wait until the backend is inside the second call without blocking the
    // single-threaded test runtime.
    {
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        loop {
            if *backend.started.0.lock().expect("started") {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "backend did not start"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
    let (status, _) = second.await.expect("second task");
    assert_eq!(status, 504);

    // The handler timed out, but the lease is still held by the in-flight
    // backend task: the cached checkpoint must remain pinned and unevictable.
    {
        let mut cache = cache.lock().expect("cache");
        assert_eq!(cache.checkpoint_refcount(1), Some(1));
        assert_eq!(cache.evict_lru_for(80).expect("evict"), None);
        assert_eq!(cache.checkpoint_count(), 1);
    }

    // Let the backend finish; the closure drops the lease only now.
    {
        let mut release = backend.release.0.lock().expect("release");
        *release = true;
        backend.release.1.notify_all();
    }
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

    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[allow(dead_code)]
fn _unused(_: StringSink) {}
