use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use halomesh_control_plane::ffi::{
    AudioBackend, AudioError, AudioResult, Backend, MockBackend, UnavailableArmor,
};
use halomesh_control_plane::http::{AppConfig, AppState, build_router};
use halomesh_control_plane::keys::KeyStore;
use halomesh_control_plane::metrics::Metrics;
use halomesh_control_plane::prefix::{MemoryBudget, PrefixCache, PrefixCoalescer};
use halomesh_control_plane::scheduler::{Scheduler, SchedulerConfig};
use halomesh_control_plane::tokenizer::HfTokenizer;
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::Notify;

struct CountingAllocator;
static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to the system allocator and tracks successful allocations.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            LIVE_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            LIVE_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size(), Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        if !out.is_null() {
            if new_size >= layout.size() {
                LIVE_BYTES.fetch_add(new_size - layout.size(), Ordering::Relaxed);
            } else {
                LIVE_BYTES.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        out
    }
}

#[global_allocator]
static ALLOC: CountingAllocator = CountingAllocator;

fn live_bytes() -> usize {
    LIVE_BYTES.load(Ordering::SeqCst)
}

struct GateAudioBackend {
    started: Notify,
    release: Mutex<bool>,
    release_cv: Condvar,
    finished: AtomicBool,
    calls: AtomicUsize,
    skip_first: usize,
    expected_len: usize,
}

impl GateAudioBackend {
    fn new(skip_first: usize, expected_len: usize) -> Self {
        Self {
            started: Notify::new(),
            release: Mutex::new(false),
            release_cv: Condvar::new(),
            finished: AtomicBool::new(false),
            calls: AtomicUsize::new(0),
            skip_first,
            expected_len,
        }
    }

    fn release(&self) {
        *self.release.lock().expect("release lock") = true;
        self.release_cv.notify_all();
    }
}

impl AudioBackend for GateAudioBackend {
    fn transcribe(
        &self,
        _user_id: u32,
        _model: &str,
        _filename: &str,
        bytes: &[u8],
    ) -> Result<AudioResult, AudioError> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst);
        if call < self.skip_first {
            return Ok(AudioResult {
                text: "warm".to_owned(),
            });
        }
        assert_eq!(bytes.len(), self.expected_len);
        self.started.notify_one();
        let mut guard = self.release.lock().expect("release lock");
        while !*guard {
            guard = self.release_cv.wait(guard).expect("release wait");
        }
        self.finished.store(true, Ordering::SeqCst);
        Ok(AudioResult {
            text: "ok".to_owned(),
        })
    }
}

fn minimal_tokenizer(dir: &std::path::Path) -> Arc<HfTokenizer> {
    let path = dir.join("vocab.json");
    let mut vocab = serde_json::Map::new();
    vocab.insert("[UNK]".into(), json!(0));
    for ch in (' '..='~').chain("\n\t".chars()) {
        vocab.insert(ch.to_string(), json!(vocab.len()));
    }
    let bytes = serde_json::to_vec(&json!({
        "version": "2.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": { "type": "Fuse" },
        "model": { "type": "BPE", "unk_token": "[UNK]", "vocab": vocab, "merges": [] }
    }))
    .expect("vocab json");
    std::fs::write(&path, bytes).expect("write vocab");
    Arc::new(HfTokenizer::from_file(&path).expect("load tokenizer"))
}

fn upload_request(key: &str, file_len: usize, other_len: usize, extra_hdr_len: usize) -> Vec<u8> {
    let boundary = "retention-boundary";
    let file_part_head = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
    );
    let other_part_head =
        format!("\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"other\"\r\n\r\n");
    let tail = format!("\r\n--{boundary}--\r\n");
    let body_len = file_part_head.len() + file_len + other_part_head.len() + other_len + tail.len();
    let pad_hdr = if extra_hdr_len > 0 {
        format!("X-Pad: {}\r\n", "x".repeat(extra_hdr_len))
    } else {
        String::new()
    };
    let head = format!(
        "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {key}\r\n{pad_hdr}Content-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {body_len}\r\n\r\n"
    );
    let mut out = Vec::with_capacity(head.len() + body_len);
    out.extend_from_slice(head.as_bytes());
    out.extend_from_slice(file_part_head.as_bytes());
    out.resize(out.len() + file_len, b'A');
    out.extend_from_slice(other_part_head.as_bytes());
    out.resize(out.len() + other_len, b'B');
    out.extend_from_slice(tail.as_bytes());
    out
}

async fn read_warm_response(stream: &mut tokio::net::TcpStream) {
    let mut resp = vec![0u8; 4096];
    let mut got = 0usize;
    loop {
        let n = stream.read(&mut resp[got..]).await.expect("warm read");
        assert!(n > 0, "warm response EOF");
        got += n;
        let slice = &resp[..got];
        if slice.windows(4).any(|w| w == b"\r\n\r\n") && slice.windows(4).any(|w| w == b"warm") {
            assert!(slice.starts_with(b"HTTP/1.1 200 OK\r\n"));
            return;
        }
    }
}

async fn measure_drop_retention(
    label: &str,
    file_len: usize,
    other_len: usize,
    warm_len: usize,
    extra_hdr_len: usize,
    pipeline_pad_len: usize,
) -> (usize, usize) {
    let dir = std::env::temp_dir().join(format!(
        "halomesh-upload-retention-{}-{label}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    let keys = Arc::new(
        KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("key store"),
    );
    let key = keys.add_key(Some(1), true, false).expect("add key").raw_key;
    let budget = Arc::new(Mutex::new(
        MemoryBudget::new(64 * 1024 * 1024, 1_000_000, 500_000).expect("budget"),
    ));
    let cache = Arc::new(Mutex::new(PrefixCache::new(budget.clone())));
    let backend: Arc<dyn Backend> = Arc::new(MockBackend::new());
    let scheduler = Arc::new(Scheduler::new(
        keys.clone(),
        budget,
        backend,
        SchedulerConfig::default(),
    ));
    let skip_first = usize::from(warm_len > 0);
    let audio = Arc::new(GateAudioBackend::new(skip_first, file_len));
    let state = AppState {
        keys,
        cache,
        scheduler,
        coalescer: Arc::new(PrefixCoalescer::new()),
        armor: Arc::new(UnavailableArmor),
        audio: audio.clone(),
        metrics: Arc::new(Metrics::new()),
        tokenizer: minimal_tokenizer(&dir),
        config: AppConfig::default(),
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    tokio::time::sleep(Duration::from_millis(20)).await;
    let mut stream = tokio::net::TcpStream::connect(addr).await.expect("connect");
    stream.set_nodelay(true).expect("nodelay");

    if warm_len > 0 {
        let warm = upload_request(&key, warm_len, 0, 0);
        stream.write_all(&warm).await.expect("warm write");
        read_warm_response(&mut stream).await;
        drop(warm);
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    let before = live_bytes();
    let started = audio.started.notified();
    tokio::pin!(started);
    started.as_mut().enable();

    {
        let mut packet = upload_request(&key, file_len, other_len, extra_hdr_len);
        if pipeline_pad_len > 0 {
            packet.extend_from_slice(
                b"POST /v1/audio/transcriptions HTTP/1.1\r\nHost: localhost\r\nX-Pad: ",
            );
            packet.resize(packet.len() + pipeline_pad_len, b'P');
        }
        stream.write_all(&packet).await.expect("write");
    }

    let mut early = [0u8; 512];
    tokio::select! {
        _ = &mut started => {}
        read = stream.read(&mut early) => {
            let n = read.unwrap_or(0);
            panic!(
                "unexpected early response: {}",
                String::from_utf8_lossy(&early[..n])
            );
        }
        _ = tokio::time::sleep(Duration::from_secs(10)) => panic!("worker did not start"),
    }

    stream.set_zero_linger().expect("zero linger");
    drop(stream);
    tokio::time::sleep(Duration::from_millis(150)).await;
    let after_drop = live_bytes();

    audio.release();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while !audio.finished.load(Ordering::SeqCst) && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(audio.finished.load(Ordering::SeqCst), "worker did not exit");
    tokio::time::sleep(Duration::from_millis(150)).await;
    let after_done = live_bytes();

    server.abort();
    let _ = server.await;
    let _ = std::fs::remove_dir_all(&dir);
    (
        after_drop.saturating_sub(after_done),
        after_done.saturating_sub(before),
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn disconnected_upload_does_not_retain_oversized_backing_buffer() {
    // 64 KiB detach threshold + 16 KiB bookkeeping slack catches both oversized
    // non-file fields and retained hyper read buffers (~418-508 KiB).
    const EXTRA_LIMIT: usize = 64 * 1024 + 16 * 1024;
    const DONE_LIMIT: usize = 64 * 1024;
    const OTHER_LEN: usize = 4 * 1024 * 1024;

    for (label, file_len, other_len, warm_len, extra_hdr_len, pipeline_pad_len) in [
        ("fresh_64k_4m", 64 * 1024, OTHER_LEN, 0, 0, 0),
        ("fresh_65k_4m", 65 * 1024, OTHER_LEN, 0, 0, 0),
        ("fresh_128k_4m", 128 * 1024, OTHER_LEN, 0, 0, 0),
        (
            "fresh_8m1k_2m",
            8 * 1024 * 1024 + 1024,
            2 * 1024 * 1024,
            0,
            0,
            0,
        ),
        ("fresh_65k_0", 65 * 1024, 0, 0, 0, 0),
        ("keepalive_warm_1k", 1024, 0, 4 * 1024 * 1024, 0, 0),
        ("keepalive_warm_65k", 65 * 1024, 0, 4 * 1024 * 1024, 0, 0),
        ("big_http_hdr_350k", 1, 0, 0, 350 * 1024, 0),
        ("pipelined_1k_500k", 1024, 0, 0, 0, 500 * 1024),
    ] {
        let (blocked_delta, done_delta) = measure_drop_retention(
            label,
            file_len,
            other_len,
            warm_len,
            extra_hdr_len,
            pipeline_pad_len,
        )
        .await;
        assert!(
            blocked_delta <= file_len + EXTRA_LIMIT,
            "{label}: retained {blocked_delta} bytes while worker blocked (limit {})",
            file_len + EXTRA_LIMIT
        );
        assert!(
            done_delta <= DONE_LIMIT,
            "{label}: retained {done_delta} bytes after worker completion (limit {DONE_LIMIT})"
        );
    }
}
