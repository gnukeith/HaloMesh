//! Integration tests for TinyASR Unix-socket streaming, WebSocket native
//! streaming (`/v1/audio/transcriptions/stream`), OpenAI-compatible SSE
//! streaming (`POST /v1/audio/transcriptions` with `stream=true`), auth
//! enforcement before upgrade, and large (>64 KiB) transcript delivery.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use halomesh_control_plane::audio::{
    AudioBackend, UnavailableAudio, UnixAudioBackend, UnixAudioConfig,
};
use halomesh_control_plane::ffi::{MockBackend, UnavailableArmor};
use halomesh_control_plane::http::{AppConfig, AppState, build_router};
use halomesh_control_plane::keys::KeyStore;
use halomesh_control_plane::metrics::Metrics;
use halomesh_control_plane::prefix::{MemoryBudget, PrefixCache, PrefixCoalescer};
use halomesh_control_plane::scheduler::{Scheduler, SchedulerConfig};
use halomesh_control_plane::tokenizer::HfTokenizer;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream, UnixListener};

const TAG_PING: u8 = 0x01;
const TAG_START: u8 = 0x02;
const TAG_AUDIO: u8 = 0x03;
const TAG_FINISH: u8 = 0x04;
const TAG_PONG: u8 = 0x81;
const TAG_READY: u8 = 0x82;
const TAG_EVENT: u8 = 0x83;
const TAG_DONE: u8 = 0x84;
const TAG_ERROR: u8 = 0x8F;

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "halomesh-audio-stream-{label}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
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

fn make_state(
    dir: &std::path::Path,
    keys: Arc<KeyStore>,
    audio: Arc<dyn AudioBackend>,
) -> AppState {
    let budget = Arc::new(Mutex::new(
        MemoryBudget::new(64 * 1024 * 1024, 1_000_000, 500_000).expect("budget"),
    ));
    let cache = Arc::new(Mutex::new(PrefixCache::new(budget.clone())));
    let scheduler = Arc::new(Scheduler::new(
        keys.clone(),
        budget,
        Arc::new(MockBackend::new()),
        SchedulerConfig::default(),
    ));
    AppState {
        keys,
        cache,
        coalescer: Arc::new(PrefixCoalescer::new()),
        scheduler,
        armor: Arc::new(UnavailableArmor),
        audio,
        metrics: Arc::new(Metrics::new()),
        tokenizer: minimal_tokenizer(dir),
        config: AppConfig::default(),
    }
}

async fn write_ipc(stream: &mut tokio::net::UnixStream, tag: u8, payload: &[u8]) {
    let len = (payload.len() as u32).to_le_bytes();
    stream
        .write_all(&[tag, len[0], len[1], len[2], len[3]])
        .await
        .expect("write hdr");
    if !payload.is_empty() {
        stream.write_all(payload).await.expect("write payload");
    }
}

async fn read_ipc(stream: &mut tokio::net::UnixStream) -> Option<(u8, Vec<u8>)> {
    let mut hdr = [0u8; 5];
    match stream.read_exact(&mut hdr).await {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return None,
        Err(e) => panic!("ipc read error: {e}"),
    }
    let tag = hdr[0];
    let len = u32::from_le_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
    let mut buf = vec![0u8; len];
    if len > 0 {
        stream.read_exact(&mut buf).await.expect("ipc body");
    }
    Some((tag, buf))
}

/// Spawn a protocol-accurate fake HMA1 Unix-socket worker that supports PING,
/// live streaming (`partial` + `commit` + `eou` + `done`), and multi-segment
/// long transcripts (>256 KiB total text).
async fn spawn_fake_hma1_worker(
    sock_path: PathBuf,
    large_segment_count: usize,
) -> tokio::task::JoinHandle<()> {
    let listener = UnixListener::bind(&sock_path).expect("bind fake unix socket");
    tokio::spawn(async move {
        loop {
            let Ok((mut conn, _)) = listener.accept().await else {
                return;
            };
            tokio::spawn(async move {
                while let Some((tag, payload)) = read_ipc(&mut conn).await {
                    match tag {
                        TAG_PING => {
                            let pong = json!({
                                "version": 1,
                                "chunk_ms": 320,
                                "languages": ["en", "es"],
                                "has_lid": true,
                                "has_para": false,
                                "threads": 4
                            })
                            .to_string();
                            write_ipc(&mut conn, TAG_PONG, pong.as_bytes()).await;
                        }
                        TAG_START => {
                            let start: Value =
                                serde_json::from_slice(&payload).expect("start json");
                            let mode = start["mode"].as_str().unwrap_or("live");
                            let lang = start["language"].as_str().unwrap_or("en");
                            if lang == "zz" {
                                let err = json!({"code": "bad_request", "message": "unsupported language 'zz'"}).to_string();
                                write_ipc(&mut conn, TAG_ERROR, err.as_bytes()).await;
                                return;
                            }
                            let ready = json!({"type": "ready", "language": lang, "chunk_ms": 320})
                                .to_string();
                            write_ipc(&mut conn, TAG_READY, ready.as_bytes()).await;

                            let mut audio_bytes = 0usize;
                            let mut chunk_idx = 0usize;
                            while let Some((t, p)) = read_ipc(&mut conn).await {
                                match t {
                                    TAG_AUDIO => {
                                        audio_bytes += p.len();
                                        chunk_idx += 1;
                                        if mode == "live" {
                                            let partial = json!({
                                                "type": "partial",
                                                "text": format!("chunk {chunk_idx}"),
                                                "open": [],
                                                "tail": [{"text": format!("chunk {chunk_idx}"), "start": 0.0, "end": 0.32}]
                                            })
                                            .to_string();
                                            write_ipc(&mut conn, TAG_EVENT, partial.as_bytes())
                                                .await;
                                        }
                                    }
                                    TAG_FINISH => {
                                        if mode == "live" {
                                            let eou = json!({"type": "eou", "at": 0.96, "p": 0.94})
                                                .to_string();
                                            write_ipc(&mut conn, TAG_EVENT, eou.as_bytes()).await;
                                            let commit = json!({
                                                "type": "commit",
                                                "text": format!("Hello live stream ({audio_bytes} bytes)."),
                                                "words": [{"text": "Hello", "start": 0.0, "end": 0.3}]
                                            })
                                            .to_string();
                                            write_ipc(&mut conn, TAG_EVENT, commit.as_bytes())
                                                .await;
                                            let done = json!({
                                                "type": "done",
                                                "language": lang,
                                                "audio_ms": 960,
                                                "committed_segments": 1
                                            })
                                            .to_string();
                                            write_ipc(&mut conn, TAG_DONE, done.as_bytes()).await;
                                        } else {
                                            // Emit `large_segment_count` segments to exercise >64 KiB transcripts.
                                            let piece = "This is a long continuous spoken paragraph segment for HaloMesh streaming verification. ";
                                            for i in 0..large_segment_count {
                                                let seg_text = format!("[{i:04}] {piece}");
                                                let commit = json!({
                                                    "type": "commit",
                                                    "text": seg_text,
                                                    "words": []
                                                })
                                                .to_string();
                                                write_ipc(&mut conn, TAG_EVENT, commit.as_bytes())
                                                    .await;
                                            }
                                            let done = json!({
                                                "type": "done",
                                                "language": lang,
                                                "audio_ms": 120_000,
                                                "committed_segments": large_segment_count
                                            })
                                            .to_string();
                                            write_ipc(&mut conn, TAG_DONE, done.as_bytes()).await;
                                        }
                                        return;
                                    }
                                    _ => return,
                                }
                            }
                            return;
                        }
                        _ => return,
                    }
                }
            });
        }
    })
}

async fn send_ws_frame(stream: &mut TcpStream, opcode: u8, payload: &[u8]) {
    let mask = [0x12u8, 0x34, 0x56, 0x78];
    let mut frame = Vec::with_capacity(14 + payload.len());
    frame.push(0x80 | (opcode & 0x0F));
    if payload.len() < 126 {
        frame.push(0x80 | (payload.len() as u8));
    } else if payload.len() <= u16::MAX as usize {
        frame.push(0x80 | 126);
        frame.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    } else {
        frame.push(0x80 | 127);
        frame.extend_from_slice(&(payload.len() as u64).to_be_bytes());
    }
    frame.extend_from_slice(&mask);
    for (i, &b) in payload.iter().enumerate() {
        frame.push(b ^ mask[i & 3]);
    }
    stream.write_all(&frame).await.expect("ws write");
}

async fn read_ws_frame(stream: &mut TcpStream) -> Option<(u8, Vec<u8>)> {
    let mut hdr = [0u8; 2];
    if stream.read_exact(&mut hdr).await.is_err() {
        return None;
    }
    let opcode = hdr[0] & 0x0F;
    let masked = (hdr[1] & 0x80) != 0;
    let mut len = (hdr[1] & 0x7F) as u64;
    if len == 126 {
        let mut ext = [0u8; 2];
        stream.read_exact(&mut ext).await.ok()?;
        len = u16::from_be_bytes(ext) as u64;
    } else if len == 127 {
        let mut ext = [0u8; 8];
        stream.read_exact(&mut ext).await.ok()?;
        len = u64::from_be_bytes(ext);
    }
    let mut mask = [0u8; 4];
    if masked {
        stream.read_exact(&mut mask).await.ok()?;
    }
    let mut payload = vec![0u8; len as usize];
    if len > 0 {
        stream.read_exact(&mut payload).await.ok()?;
    }
    if masked {
        for (i, b) in payload.iter_mut().enumerate() {
            *b ^= mask[i & 3];
        }
    }
    Some((opcode, payload))
}

async fn raw_http_exchange(addr: std::net::SocketAddr, raw_req: &[u8]) -> (u16, String, Vec<u8>) {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    stream.write_all(raw_req).await.expect("write");
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let split = loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        let n = tokio::time::timeout(std::time::Duration::from_secs(5), stream.read(&mut tmp))
            .await
            .expect("http header read timeout")
            .expect("http header read");
        assert!(n > 0, "unexpected EOF before HTTP header end");
        buf.extend_from_slice(&tmp[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..split]).into_owned();
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .expect("status");
    let content_len = head.lines().find_map(|line| {
        let (k, v) = line.split_once(':')?;
        k.trim()
            .eq_ignore_ascii_case("content-length")
            .then(|| v.trim().parse::<usize>().ok())
            .flatten()
    });
    let mut body = buf[split + 4..].to_vec();
    if let Some(expected) = content_len {
        while body.len() < expected {
            let n = tokio::time::timeout(std::time::Duration::from_secs(5), stream.read(&mut tmp))
                .await
                .expect("http body read timeout")
                .expect("http body read");
            assert!(n > 0, "unexpected EOF reading Content-Length body");
            body.extend_from_slice(&tmp[..n]);
        }
        body.truncate(expected);
    } else {
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            stream.read_to_end(&mut body),
        )
        .await
        .expect("http eof read timeout")
        .expect("http eof read");
    }
    (status, head, body)
}

#[tokio::test]
async fn websocket_live_streaming_enforces_auth_validation_and_streams_events() {
    let dir = temp_dir("ws-live");
    let sock = dir.join("audio.sock");
    let worker = spawn_fake_hma1_worker(sock.clone(), 4).await;

    let audio = Arc::new(
        UnixAudioBackend::open_async(&UnixAudioConfig::new(&sock))
            .await
            .expect("open unix audio"),
    );
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(11), true, false).expect("user");
    let key = user.raw_key.clone();

    let state = make_state(&dir, keys.clone(), audio);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    // 1. Unauthenticated WebSocket upgrade must fail closed with 401 before touching worker.
    let unauth_req = format!(
        "GET /v1/audio/transcriptions/stream?language=en HTTP/1.1\r\nHost: {addr}\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
    );
    let (status, _, _) = raw_http_exchange(addr, unauth_req.as_bytes()).await;
    assert_eq!(status, 401);

    // 1b. Revoked API key must also fail closed with 401 before touching worker.
    let revoked = keys.add_key(Some(12), true, false).expect("revoked user");
    let revoked_key = revoked.raw_key.clone();
    keys.revoke(revoked.info.id).expect("revoke");
    let revoked_req = format!(
        "GET /v1/audio/transcriptions/stream?language=en HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {revoked_key}\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
    );
    let (status, _, _) = raw_http_exchange(addr, revoked_req.as_bytes()).await;
    assert_eq!(status, 401);

    // 2. Invalid query params must fail closed with 400 before upgrade.
    let bad_param_req = format!(
        "GET /v1/audio/transcriptions/stream?sample_rate=50 HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {key}\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
    );
    let (status, _, _) = raw_http_exchange(addr, bad_param_req.as_bytes()).await;
    assert_eq!(status, 400);

    // 3. Unsupported language rejected by worker handshake returns 400 before upgrade.
    let bad_lang_req = format!(
        "GET /v1/audio/transcriptions/stream?language=zz HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {key}\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
    );
    let (status, _, _) = raw_http_exchange(addr, bad_lang_req.as_bytes()).await;
    assert_eq!(status, 400);

    // 4. Valid authenticated WebSocket stream receives ready -> partial -> pong -> eou -> commit -> done.
    let mut ws = TcpStream::connect(addr).await.expect("connect ws");
    ws.set_nodelay(true).expect("nodelay");
    let upgrade_req = format!(
        "GET /v1/audio/transcriptions/stream?language=en&format=pcm16le&sample_rate=16000&beam=1 HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {key}\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
    );
    ws.write_all(upgrade_req.as_bytes()).await.expect("ws req");

    let mut hdr_buf = Vec::new();
    let mut tmp = [0u8; 1];
    while !hdr_buf.ends_with(b"\r\n\r\n") {
        let n = ws.read(&mut tmp).await.expect("read upgrade");
        assert!(n > 0);
        hdr_buf.push(tmp[0]);
    }
    let head = String::from_utf8_lossy(&hdr_buf);
    assert!(head.starts_with("HTTP/1.1 101"), "expected 101, got {head}");

    // Initial READY frame.
    let (op, ready_bytes) = read_ws_frame(&mut ws).await.expect("ready frame");
    assert_eq!(op, 1);
    let ready: Value = serde_json::from_slice(&ready_bytes).expect("ready json");
    assert_eq!(ready["type"], "ready");
    assert_eq!(ready["language"], "en");
    assert_eq!(ready["chunk_ms"], 320);

    // Send 2 binary audio chunks (640 PCM16 samples = 1280 bytes each).
    send_ws_frame(&mut ws, 2, &vec![0u8; 1280]).await;
    let (_, p1_bytes) = read_ws_frame(&mut ws).await.expect("partial 1");
    let p1: Value = serde_json::from_slice(&p1_bytes).expect("p1 json");
    assert_eq!(p1["type"], "partial");
    assert_eq!(p1["text"], "chunk 1");

    send_ws_frame(&mut ws, 2, &vec![0u8; 1280]).await;
    let (_, p2_bytes) = read_ws_frame(&mut ws).await.expect("partial 2");
    let p2: Value = serde_json::from_slice(&p2_bytes).expect("p2 json");
    assert_eq!(p2["type"], "partial");
    assert_eq!(p2["text"], "chunk 2");

    // Control ping -> pong.
    send_ws_frame(&mut ws, 1, br#"{"type":"ping"}"#).await;
    let (_, pong_bytes) = read_ws_frame(&mut ws).await.expect("pong");
    let pong: Value = serde_json::from_slice(&pong_bytes).expect("pong json");
    assert_eq!(pong["type"], "pong");

    // Finish -> eou, commit, done.
    send_ws_frame(&mut ws, 1, br#"{"type":"finish"}"#).await;
    let (_, eou_bytes) = read_ws_frame(&mut ws).await.expect("eou");
    let eou: Value = serde_json::from_slice(&eou_bytes).expect("eou json");
    assert_eq!(eou["type"], "eou");

    let (_, commit_bytes) = read_ws_frame(&mut ws).await.expect("commit");
    let commit: Value = serde_json::from_slice(&commit_bytes).expect("commit json");
    assert_eq!(commit["type"], "commit");
    assert_eq!(commit["text"], "Hello live stream (2560 bytes).");

    let (_, done_bytes) = read_ws_frame(&mut ws).await.expect("done");
    let done: Value = serde_json::from_slice(&done_bytes).expect("done json");
    assert_eq!(done["type"], "done");
    assert_eq!(done["language"], "en");

    server.abort();
    worker.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn large_transcript_over_256kib_succeeds_in_batch_and_sse_stream_modes() {
    let dir = temp_dir("large-text");
    let sock = dir.join("audio.sock");
    // 3,000 segments * ~95 bytes = ~285 KiB (>4x the legacy 64 KiB cap!).
    let worker = spawn_fake_hma1_worker(sock.clone(), 3_000).await;

    let audio = Arc::new(
        UnixAudioBackend::open_async(&UnixAudioConfig::new(&sock))
            .await
            .expect("open unix audio"),
    );
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(22), true, false).expect("user");
    let key = user.raw_key.clone();

    let state = make_state(&dir, keys, audio);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let build_multipart = |extra_fields: &str| {
        let boundary = "----tinyasrlarge";
        let mut body = Vec::new();
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nen\r\n{extra_fields}--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"long.pcm\"\r\nContent-Type: application/octet-stream\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(&[0u8; 640]);
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        let req = format!(
            "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {key}\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        let mut raw = req.into_bytes();
        raw.extend_from_slice(&body);
        raw
    };

    // 1. Non-streaming JSON mode returns full >256 KiB transcript intact.
    let (status, _, resp) = raw_http_exchange(addr, &build_multipart("")).await;
    assert_eq!(status, 200);
    let parsed: Value = serde_json::from_slice(&resp).expect("json");
    let text = parsed["text"].as_str().expect("text");
    assert!(
        text.len() > 256 * 1024,
        "expected >256 KiB transcript, got {} bytes",
        text.len()
    );
    assert!(text.contains("[0000]") && text.contains("[2999]"));

    // 1b. `response_format=text` returns plain text with >256 KiB intact.
    let text_fmt_extra = "------tinyasrlarge\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\ntext\r\n";
    let (status, head, resp) = raw_http_exchange(addr, &build_multipart(text_fmt_extra)).await;
    assert_eq!(status, 200);
    assert!(head.to_ascii_lowercase().contains("text/plain"));
    assert!(resp.len() > 256 * 1024);

    // 2. SSE streaming mode (`stream=true`) streams incremental delta events + final done.
    let sse_extra =
        "------tinyasrlarge\r\nContent-Disposition: form-data; name=\"stream\"\r\n\r\ntrue\r\n";
    let (status, head, resp) = raw_http_exchange(addr, &build_multipart(sse_extra)).await;
    assert_eq!(status, 200);
    assert!(
        head.to_ascii_lowercase().contains("text/event-stream"),
        "expected SSE content-type, got {head}"
    );
    let sse_text = String::from_utf8_lossy(&resp);
    let delta_count = sse_text.matches("event: transcript.text.delta").count();
    assert_eq!(
        delta_count, 3_000,
        "all 3,000 incremental deltas must stream"
    );
    assert!(sse_text.contains("event: transcript.text.done"));
    assert!(sse_text.contains("[2999]"));

    // 3. Unavailable worker fails closed on WebSocket endpoint with 503.
    let keys2 = Arc::new(
        KeyStore::open(dir.join("keys2.db"), dir.join("pepper2.bin"), None).expect("keys2"),
    );
    let user2 = keys2.add_key(Some(23), true, false).expect("user2");
    let state2 = make_state(&dir, keys2, Arc::new(UnavailableAudio));
    let listener2 = TcpListener::bind("127.0.0.1:0").await.expect("bind2");
    let addr2 = listener2.local_addr().expect("addr2");
    let server2 = tokio::spawn(async move {
        let _ = axum::serve(listener2, build_router(state2)).await;
    });
    let unavail_req = format!(
        "GET /v1/audio/transcriptions/stream HTTP/1.1\r\nHost: {addr2}\r\nAuthorization: Bearer {}\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
        user2.raw_key
    );
    let (status, _, _) = raw_http_exchange(addr2, unavail_req.as_bytes()).await;
    assert_eq!(status, 503);

    server.abort();
    server2.abort();
    worker.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn real_tinyasr_worker_end_to_end_websocket_and_sse() {
    let Ok(model_dir) = std::env::var("HALOMESH_TEST_TINYASR_DIR") else {
        eprintln!("skipping real TinyASR e2e test (set HALOMESH_TEST_TINYASR_DIR)");
        return;
    };
    let Ok(wav_path) = std::env::var("HALOMESH_TEST_TINYASR_WAV") else {
        eprintln!("skipping real TinyASR e2e test (set HALOMESH_TEST_TINYASR_WAV)");
        return;
    };
    let worker_bin = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../audio/target/release/halomesh-audio-tinyasr");
    assert!(
        worker_bin.is_file(),
        "build release worker first: {}",
        worker_bin.display()
    );

    let dir = temp_dir("real-tinyasr-e2e");
    let sock = dir.join("tinyasr.sock");
    let mut child = std::process::Command::new(&worker_bin)
        .args([
            "serve",
            "--model-dir",
            &model_dir,
            "--socket",
            sock.to_str().expect("sock utf8"),
            "--default-lang",
            "en",
            "--threads",
            "4",
            "--beam",
            "4",
        ])
        .stderr(std::process::Stdio::inherit())
        .spawn()
        .expect("spawn halomesh-audio-tinyasr");

    // Wait up to 5 s for the private socket to accept PING.
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
    let audio = loop {
        match UnixAudioBackend::open_async(&UnixAudioConfig::new(&sock)).await {
            Ok(backend) => break Arc::new(backend),
            Err(_) if tokio::time::Instant::now() < deadline => {
                tokio::time::sleep(std::time::Duration::from_millis(25)).await;
            }
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                panic!("worker failed to start: {err}");
            }
        }
    };

    // Verify private socket permissions (0600).
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::symlink_metadata(&sock)
            .expect("sock stat")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "audio Unix socket must be mode 0600");
    }

    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(99), true, false).expect("user");
    let key = user.raw_key.clone();
    let state = make_state(&dir, keys, audio);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let wav_bytes = std::fs::read(&wav_path).expect("read real wav");
    assert!(wav_bytes.len() > 44 && &wav_bytes[0..4] == b"RIFF");

    // 1. Live WebSocket streaming sending raw 40 ms WAV chunks end-to-end.
    let mut ws = TcpStream::connect(addr).await.expect("connect ws");
    ws.set_nodelay(true).expect("nodelay");
    let upgrade = format!(
        "GET /v1/audio/transcriptions/stream?language=en&format=wav&beam=4 HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {key}\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
    );
    ws.write_all(upgrade.as_bytes()).await.expect("ws upgrade");
    let mut hdr = Vec::new();
    let mut b = [0u8; 1];
    while !hdr.ends_with(b"\r\n\r\n") {
        assert!(ws.read(&mut b).await.expect("read hdr") > 0);
        hdr.push(b[0]);
    }
    assert!(String::from_utf8_lossy(&hdr).starts_with("HTTP/1.1 101"));

    let (_, ready_bytes) = read_ws_frame(&mut ws).await.expect("ready");
    let ready: Value = serde_json::from_slice(&ready_bytes).expect("ready json");
    assert_eq!(ready["type"], "ready");
    assert_eq!(ready["language"], "en");

    // Stream 1280-byte (40 ms PCM16) frames concurrently while reading live events.
    let t_ws = std::time::Instant::now();
    let mut ws_partials = 0usize;
    let mut ws_commits = Vec::new();
    let (mut ws_r, ws_w) = ws.into_split();
    let wav_clone = wav_bytes.clone();
    let writer_task = tokio::spawn(async move {
        let mut s = ws_w;
        for chunk in wav_clone.chunks(1280) {
            let mask = [0x21u8, 0x43, 0x65, 0x87];
            let mut frame = Vec::with_capacity(14 + chunk.len());
            frame.push(0x82); // FIN + binary
            if chunk.len() < 126 {
                frame.push(0x80 | (chunk.len() as u8));
            } else {
                frame.push(0x80 | 126);
                frame.extend_from_slice(&(chunk.len() as u16).to_be_bytes());
            }
            frame.extend_from_slice(&mask);
            for (i, &byte) in chunk.iter().enumerate() {
                frame.push(byte ^ mask[i & 3]);
            }
            s.write_all(&frame).await.expect("ws bin write");
        }
        let fin = br#"{"type":"finish"}"#;
        let mask = [0x11u8, 0x22, 0x33, 0x44];
        let mut frame = Vec::with_capacity(6 + fin.len());
        frame.push(0x81);
        frame.push(0x80 | (fin.len() as u8));
        frame.extend_from_slice(&mask);
        for (i, &byte) in fin.iter().enumerate() {
            frame.push(byte ^ mask[i & 3]);
        }
        s.write_all(&frame).await.expect("ws finish write");
    });

    let mut saw_done = false;
    loop {
        let mut fh = [0u8; 2];
        if ws_r.read_exact(&mut fh).await.is_err() {
            break;
        }
        let op = fh[0] & 0x0F;
        let mut len = (fh[1] & 0x7F) as u64;
        if len == 126 {
            let mut ext = [0u8; 2];
            ws_r.read_exact(&mut ext).await.expect("ext16");
            len = u16::from_be_bytes(ext) as u64;
        } else if len == 127 {
            let mut ext = [0u8; 8];
            ws_r.read_exact(&mut ext).await.expect("ext64");
            len = u64::from_be_bytes(ext);
        }
        let mut payload = vec![0u8; len as usize];
        if len > 0 {
            ws_r.read_exact(&mut payload).await.expect("payload");
        }
        if op == 8 {
            break;
        }
        if op == 1 {
            let ev: Value = serde_json::from_slice(&payload).expect("ws event json");
            match ev["type"].as_str() {
                Some("partial") => ws_partials += 1,
                Some("commit") => {
                    if let Some(t) = ev["text"].as_str() {
                        ws_commits.push(t.to_owned());
                    }
                }
                Some("done") => {
                    saw_done = true;
                    break;
                }
                Some("error") => panic!("unexpected ws error: {ev}"),
                _ => {}
            }
        }
    }
    writer_task.await.expect("writer join");
    let ws_elapsed_ms = t_ws.elapsed().as_secs_f64() * 1000.0;
    let ws_text = ws_commits.join(" ");
    eprintln!(
        "REAL WS e2e: elapsed={ws_elapsed_ms:.1}ms partials={ws_partials} commits={} text={ws_text:?}",
        ws_commits.len()
    );
    assert!(saw_done, "must receive done frame");
    assert!(ws_partials > 0, "must emit live partial updates");
    assert!(
        !ws_text.trim().is_empty(),
        "must produce non-empty transcript"
    );

    // 2. HTTP POST /v1/audio/transcriptions with language=auto (tinylid) + verbose_json AND stream=true SSE.
    let boundary = "----realwav";
    let mut mp_json = Vec::new();
    mp_json.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nauto\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"speech.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    mp_json.extend_from_slice(&wav_bytes);
    mp_json.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let mut req_json = format!(
        "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {key}\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        mp_json.len()
    )
    .into_bytes();
    req_json.extend_from_slice(&mp_json);
    let t_file = std::time::Instant::now();
    let (status, _, body) = raw_http_exchange(addr, &req_json).await;
    let file_ms = t_file.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(status, 200);
    let vjson: Value = serde_json::from_slice(&body).expect("verbose_json");
    eprintln!(
        "REAL HTTP verbose_json (auto LID): elapsed={file_ms:.1}ms lang={} text={:?}",
        vjson["language"], vjson["text"]
    );
    assert_eq!(vjson["language"], "en");
    assert!(!vjson["text"].as_str().unwrap_or("").is_empty());

    let mut mp_sse = Vec::new();
    mp_sse.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nen\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"stream\"\r\n\r\ntrue\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"speech.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    mp_sse.extend_from_slice(&wav_bytes);
    mp_sse.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let mut req_sse = format!(
        "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {key}\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        mp_sse.len()
    )
    .into_bytes();
    req_sse.extend_from_slice(&mp_sse);
    let (status, head, sse_body) = raw_http_exchange(addr, &req_sse).await;
    assert_eq!(status, 200);
    assert!(head.to_ascii_lowercase().contains("text/event-stream"));
    let sse_str = String::from_utf8_lossy(&sse_body);
    assert!(sse_str.contains("event: transcript.text.delta"));
    assert!(sse_str.contains("event: transcript.text.done"));

    server.abort();
    let _ = child.kill();
    let _ = child.wait();
    let _ = std::fs::remove_dir_all(&dir);
}
