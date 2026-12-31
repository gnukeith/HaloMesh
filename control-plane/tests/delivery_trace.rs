mod common;

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::{dechunk, temp_dir};
use halomesh_control_plane::ffi::{
    ArmorCancel, ArmorError, ArmorGuard, ArmorJob, ArmorVerdict, Backend, BackendError,
    BatchRequest, BatchResult, DispatchTicket, FinishReason, MockBackend, TokenSink,
    UnavailableArmor, UnavailableAudio,
};
use halomesh_control_plane::http::{AppConfig, AppState, build_router};
use halomesh_control_plane::keys::KeyStore;
use halomesh_control_plane::metrics::Metrics;
use halomesh_control_plane::prefix::{PrefixCache, PrefixCoalescer};
use halomesh_control_plane::scheduler::{Scheduler, SchedulerConfig};
use halomesh_control_plane::tokenizer::HfTokenizer;
use halomesh_control_plane::trace_sink::{DeliveryTraceSink, TraceSink};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const TINY_TOKENIZER: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"<unk>":0,"hello":1,"world":2,"from":3,"halomesh":4,"halo":5,"hi":6,"read":7,"a.rs":8,"user":9,"assistant":10},"unk_token":"<unk>"}}"#;

fn tiny_tokenizer(dir: &std::path::Path) -> Arc<HfTokenizer> {
    let path = dir.join("tok.json");
    std::fs::write(&path, TINY_TOKENIZER).expect("write tokenizer");
    Arc::new(HfTokenizer::from_file(&path).expect("parse tokenizer"))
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
    let app = build_router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (addr, server)
}

fn build_state(
    keys: Arc<KeyStore>,
    backend: Arc<dyn Backend>,
    armor: Arc<dyn ArmorGuard>,
    tokenizer: Arc<HfTokenizer>,
    config: AppConfig,
) -> AppState {
    let budget = common::large_budget();
    let cache = Arc::new(Mutex::new(PrefixCache::new(budget.clone())));
    let scheduler = Arc::new(Scheduler::new(
        keys.clone(),
        budget,
        backend,
        SchedulerConfig {
            tokenizer_fingerprint: tokenizer.hash(),
            ..SchedulerConfig::default()
        },
    ));
    AppState {
        keys,
        cache,
        coalescer: Arc::new(PrefixCoalescer::new()),
        scheduler,
        armor,
        audio: Arc::new(UnavailableAudio),
        metrics: Arc::new(Metrics::new()),
        tokenizer,
        config,
    }
}

fn read_jsonl(path: &std::path::Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(path)
        .expect("read delivery trace")
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("trace line json"))
        .collect()
}

async fn spawn_trace_capture() -> (
    std::net::SocketAddr,
    Arc<Mutex<Vec<serde_json::Value>>>,
    tokio::task::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind trace capture");
    let addr = listener.local_addr().expect("addr");
    let payloads = Arc::new(Mutex::new(Vec::<serde_json::Value>::new()));
    let payloads_bg = payloads.clone();
    let server = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let payloads = payloads_bg.clone();
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                loop {
                    let n = match sock.read(&mut chunk).await {
                        Ok(0) | Err(_) => break,
                        Ok(n) => n,
                    };
                    buf.extend_from_slice(&chunk[..n]);
                    let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") else {
                        continue;
                    };
                    let head = String::from_utf8_lossy(&buf[..pos]).into_owned();
                    let len: usize = head
                        .lines()
                        .find_map(|line| line.strip_prefix("Content-Length: "))
                        .and_then(|value| value.trim().parse().ok())
                        .unwrap_or(0);
                    while buf.len() < pos + 4 + len {
                        match sock.read(&mut chunk).await {
                            Ok(0) | Err(_) => break,
                            Ok(n) => buf.extend_from_slice(&chunk[..n]),
                        }
                    }
                    let body = &buf[pos + 4..(pos + 4 + len).min(buf.len())];
                    if let Ok(value) = serde_json::from_slice::<serde_json::Value>(body) {
                        payloads.lock().expect("payloads").push(value);
                    }
                    break;
                }
                let _ = sock
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    .await;
            });
        }
    });
    (addr, payloads, server)
}

struct TimedTokenIdBackend {
    token_ids: Vec<u32>,
}

impl Backend for TimedTokenIdBackend {
    fn submit_batch(
        &self,
        _ticket: &DispatchTicket,
        _request: &BatchRequest,
        sink: &dyn TokenSink,
    ) -> Result<BatchResult, BackendError> {
        for (idx, &tok) in self.token_ids.iter().enumerate() {
            if idx > 0 {
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(sink.emit(tok, "", idx as u32, 0));
        }
        Ok(BatchResult {
            input_tokens: 4,
            output_tokens: self.token_ids.len() as u64,
            cache_hit_tokens: 0,
            output_text: String::new(),
            finish_reason: FinishReason::Stop,
        })
    }

    fn is_available(&self) -> bool {
        true
    }

    fn emits_token_text(&self) -> bool {
        false
    }
}

fn assert_common_extras(extras: &serde_json::Value, label: &str) {
    for key in [
        "prefix_verify_start_ns",
        "prefix_verify_end_ns",
        "checkpoint_publish_start_ns",
        "checkpoint_publish_end_ns",
        "finalize_start_ns",
        "armor_verdict_ns",
        "tool_events_emit_ns",
        "first_visible_ns",
    ] {
        assert!(
            extras
                .get(key)
                .and_then(serde_json::Value::as_u64)
                .is_some(),
            "{label}: missing {key} in extras: {extras}"
        );
    }
    assert_eq!(
        extras
            .get("armor_verdict")
            .and_then(serde_json::Value::as_str),
        Some("allow"),
        "{label}: armor_verdict"
    );
}

#[tokio::test]
async fn delivery_trace_canonical_events_and_trace_payload_timeline_fields() {
    let dir = temp_dir("delivery_trace");
    let tokenizer = tiny_tokenizer(&dir);
    let admin_key = "hm1_admin_key_for_tests_0123456789abcdef";
    let keys = Arc::new(
        KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), Some(admin_key)).expect("keys"),
    );
    let user = keys.add_key(Some(88), false, false).expect("user key");
    let bearer = format!("Bearer {}", user.raw_key);
    let token_ids = vec![1u32, 2, 3, 4];
    let backend: Arc<dyn Backend> = Arc::new(TimedTokenIdBackend {
        token_ids: token_ids.clone(),
    });
    let trace_path = dir.join("delivery-trace.jsonl");
    let sink = DeliveryTraceSink::spawn(
        trace_path.to_str().expect("trace path"),
        "halo18-it-run",
        Some("candidate"),
        "pinned",
    )
    .expect("spawn delivery trace");
    let (trace_addr, payloads, trace_server) = spawn_trace_capture().await;
    let trace_sink =
        TraceSink::spawn(&format!("http://{trace_addr}/api/ingest"), None).expect("trace sink");
    let config = AppConfig {
        delivery_trace: Some(sink.clone()),
        trace_sink: Some(trace_sink.clone()),
        ..AppConfig::default()
    };
    let state = build_state(keys, backend, Arc::new(UnavailableArmor), tokenizer, config);
    let (addr, server) = spawn(state).await;

    let non_stream = r#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"hello halo"}],"stream":false,"max_tokens":8}"#;
    let stream = r#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"hello halo"}],"stream":true,"max_tokens":8}"#;
    let (status, _, body) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        non_stream,
    )
    .await;
    assert_eq!(status, 200, "non-stream body: {body}");
    let (status, head, body) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        stream,
    )
    .await;
    assert_eq!(status, 200, "stream body: {body}");
    assert!(head.to_ascii_lowercase().contains("text/event-stream"));
    assert!(body.contains("data: [DONE]"));

    let deadline = Instant::now() + Duration::from_secs(5);
    while payloads.lock().expect("payloads").len() < 2 && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let captured = payloads.lock().expect("payloads").clone();
    assert_eq!(captured.len(), 2, "expected two TracePayload posts");
    sink.flush();
    if let Ok(copy) = std::env::var("HALO18_TRACE_COPY") {
        std::fs::copy(&trace_path, copy).expect("copy canonical trace for analyzer interop");
    }
    let lines = read_jsonl(&trace_path);
    assert_eq!(lines[0]["schema"], "delivery-trace/1");
    assert_eq!(lines[0]["type"], "run_start");
    assert_eq!(lines[0]["run_id"], "halo18-it-run");
    assert_eq!(lines[0]["arm"], "candidate");
    assert_eq!(lines[0]["controls"]["suffix_store"]["state"], "pinned");
    assert_eq!(lines[0]["controls"]["suffix_store"]["pinned"], true);

    let payload_by_stream: std::collections::HashMap<bool, &serde_json::Value> = captured
        .iter()
        .map(|payload| (payload["stream"].as_bool().expect("stream flag"), payload))
        .collect();
    assert!(payload_by_stream.contains_key(&true));
    assert!(payload_by_stream.contains_key(&false));

    for (streaming, payload) in &payload_by_stream {
        let label = if *streaming { "stream" } else { "non-stream" };
        assert_eq!(payload["completion_tokens"], 4, "{label}");
        assert_eq!(payload["finish_reason"], "stop", "{label}");
        let arrival = payload["arrival_ns"].as_u64().expect("arrival_ns");
        let enqueued = payload["enqueued_ns"].as_u64().expect("enqueued_ns");
        let first_token = payload["first_token_ns"].as_u64().expect("first_token_ns");
        let done = payload["done_ns"].as_u64().expect("done_ns");
        let eof = payload["eof_ns"].as_u64().expect("eof_ns");
        assert!(
            arrival > 0 && enqueued >= arrival,
            "{label}: arrival/enqueue"
        );
        assert!(first_token >= enqueued, "{label}: first_token >= enqueued");
        assert!(done >= first_token, "{label}: done >= first_token");
        assert!(eof >= done, "{label}: eof >= done");
        assert_eq!(payload["queued_ttft_ns"], first_token - arrival, "{label}");
        assert_eq!(
            payload["queue_wait_ns"], 0,
            "{label}: no ffi first_scheduled hook yet"
        );
        assert_eq!(payload["prefill_wait_ns"], 0, "{label}");
        assert_common_extras(&payload["extras"], label);
    }

    let stream_id_for = |streaming: bool| -> String {
        payload_by_stream[&streaming]["request_id"]
            .as_str()
            .expect("request_id")
            .to_owned()
    };
    let stream_ids = [(true, stream_id_for(true)), (false, stream_id_for(false))];
    assert_ne!(stream_ids[0].1, stream_ids[1].1);

    for (streaming, stream_id) in &stream_ids {
        let label = if *streaming { "stream" } else { "non-stream" };
        let starts: Vec<&serde_json::Value> = lines
            .iter()
            .filter(|line| {
                line["type"] == "stream_start" && line["stream_id"].as_str() == Some(stream_id)
            })
            .collect();
        let ends: Vec<&serde_json::Value> = lines
            .iter()
            .filter(|line| {
                line["type"] == "stream_end" && line["stream_id"].as_str() == Some(stream_id)
            })
            .collect();
        assert_eq!(starts.len(), 1, "{label}: one stream_start");
        assert_eq!(ends.len(), 1, "{label}: one stream_end");
        let start = starts[0];
        let end = ends[0];
        assert_eq!(start["schema"], "delivery-trace/1");
        assert_eq!(start["arm"], serde_json::Value::Null);
        let arrival = start["arrival_ns"].as_u64().expect("arrival_ns");
        assert!(arrival > 0, "{label}: arrival_ns");
        assert!(
            start["enqueued_ns"].as_u64().is_some(),
            "{label}: enqueued_ns must be set before submit"
        );
        assert!(start["prompt_tokens"].as_u64().is_some());
        let first_token = end["first_token_ns"].as_u64().expect("first_token_ns");
        let done = end["done_ns"].as_u64().expect("done_ns");
        let eof = end["eof_ns"].as_u64().expect("eof_ns");
        assert!(first_token >= arrival, "{label}: first_token >= arrival");
        assert!(done >= first_token, "{label}: done >= first_token");
        assert!(eof >= done, "{label}: eof >= done");
        assert_eq!(end["queued_ttft_ns"], first_token - arrival, "{label}");
        assert_eq!(end["queue_wait_ns"], 0, "{label}");
        assert_eq!(end["prefill_wait_ns"], 0, "{label}");
        assert_eq!(
            end["first_scheduled_ns"],
            serde_json::Value::Null,
            "{label}"
        );
        assert_eq!(end["completion_tokens"], 4, "{label}");
        assert_eq!(end["finish_reason"], "stop", "{label}");
        assert_common_extras(&end["extras"], label);

        let tokens: Vec<&serde_json::Value> = lines
            .iter()
            .filter(|line| line["type"] == "token" && line["stream_id"].as_str() == Some(stream_id))
            .collect();
        if *streaming {
            assert_eq!(
                tokens.len(),
                token_ids.len(),
                "stream: committed token events"
            );
            let mut last_ns = 0u64;
            for (idx, token) in tokens.iter().enumerate() {
                assert_eq!(token["schema"], "delivery-trace/1");
                assert_eq!(token["committed"], true);
                assert_eq!(token["index"], idx as u64);
                assert_eq!(token["token_id"], u64::from(token_ids[idx]));
                let t_ns = token["t_ns"].as_u64().expect("t_ns");
                assert!(t_ns >= last_ns, "stream: token t_ns monotonic");
                assert!(t_ns >= arrival, "stream: token after arrival");
                last_ns = t_ns;
            }
            assert!(
                tokens[0]["t_ns"].as_u64().expect("first t_ns") <= done,
                "stream: producer first-token timestamp precedes done"
            );
            assert!(
                last_ns <= eof,
                "stream: consumer-side per-token timestamps precede stream EOF"
            );
        } else {
            assert!(tokens.is_empty(), "non-stream: no per-token events");
        }
    }

    server.abort();
    trace_server.abort();
    sink.shutdown();
    let _ = std::fs::remove_dir_all(&dir);
}

struct AllowArmor;

impl ArmorGuard for AllowArmor {
    fn preflight_tool_calls(
        &self,
        _job: &ArmorJob,
        _cancel: &ArmorCancel,
    ) -> Result<(), ArmorError> {
        Ok(())
    }

    fn inspect_tool_calls(&self, _job: &ArmorJob) -> Result<ArmorVerdict, ArmorError> {
        Ok(ArmorVerdict::Allow)
    }

    fn inspect_tool_calls_cancellable(
        &self,
        job: &ArmorJob,
        _deadline: Instant,
        _cancel: &ArmorCancel,
    ) -> Result<ArmorVerdict, ArmorError> {
        self.inspect_tool_calls(job)
    }
}

#[tokio::test]
async fn delivery_trace_records_armor_phase_hooks_for_tool_calls() {
    let dir = temp_dir("delivery_trace_armor");
    let tokenizer = tiny_tokenizer(&dir);
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(51), true, false).expect("user key");
    let bearer = format!("Bearer {}", user.raw_key);
    let bar = char::from_u32(0xff5c).expect("fullwidth bar").to_string();
    let tool_reply = r#"</think>I will read it.

<@DSML@ calls>
<@DSML@ invoke name="read">
<@DSML@ parameter name="path" string="true">a.rs</@DSML@ parameter>
</@DSML@ invoke>
</@DSML@ calls>"#
        .replace('@', &bar);
    let trace_path = dir.join("delivery-trace.jsonl");
    let sink = DeliveryTraceSink::spawn(
        trace_path.to_str().expect("trace path"),
        "halo18-armor-run",
        None,
        "unknown",
    )
    .expect("spawn delivery trace");
    let config = AppConfig {
        delivery_trace: Some(sink.clone()),
        ..AppConfig::default()
    };
    let state = build_state(
        keys,
        Arc::new(MockBackend::with_reply(tool_reply)),
        Arc::new(AllowArmor),
        tokenizer,
        config,
    );
    let (addr, server) = spawn(state).await;
    let body = r#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"read a.rs"}],"tools":[{"type":"function","function":{"name":"read"}}],"max_tokens":8}"#;
    let (status, _, response) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        body,
    )
    .await;
    assert_eq!(status, 200, "armor body: {response}");
    assert!(response.contains("tool_calls"));
    sink.flush();
    let lines = read_jsonl(&trace_path);
    let ends: Vec<&serde_json::Value> = lines
        .iter()
        .filter(|line| line["type"] == "stream_end")
        .collect();
    assert_eq!(ends.len(), 1, "one stream_end");
    let end = ends[0];
    let extras = &end["extras"];
    for key in [
        "armor_preflight_start_ns",
        "armor_preflight_end_ns",
        "fabric_gate_start_ns",
        "fabric_gate_end_ns",
        "armor_inspect_start_ns",
        "armor_inspect_end_ns",
        "armor_verdict_ns",
    ] {
        assert!(
            extras
                .get(key)
                .and_then(serde_json::Value::as_u64)
                .is_some(),
            "missing {key} in extras: {extras}"
        );
    }
    assert_common_extras(extras, "armor");
    let ns = |key: &str| extras[key].as_u64().expect(key);
    let start = lines
        .iter()
        .find(|line| line["type"] == "stream_start")
        .expect("stream_start");
    let arrival = start["arrival_ns"].as_u64().expect("arrival_ns");
    assert!(arrival <= ns("prefix_verify_start_ns"));
    assert!(ns("prefix_verify_start_ns") <= ns("prefix_verify_end_ns"));
    assert!(ns("prefix_verify_end_ns") <= ns("finalize_start_ns"));
    assert!(ns("finalize_start_ns") <= ns("armor_preflight_start_ns"));
    assert!(ns("armor_preflight_start_ns") <= ns("armor_preflight_end_ns"));
    assert!(ns("armor_preflight_end_ns") <= ns("fabric_gate_start_ns"));
    assert!(ns("fabric_gate_start_ns") <= ns("fabric_gate_end_ns"));
    assert!(ns("fabric_gate_end_ns") <= ns("armor_inspect_start_ns"));
    assert!(ns("armor_inspect_start_ns") <= ns("armor_inspect_end_ns"));
    assert!(ns("armor_inspect_end_ns") <= ns("armor_verdict_ns"));
    assert!(ns("armor_verdict_ns") <= ns("tool_events_emit_ns"));
    assert!(ns("tool_events_emit_ns") <= ns("first_visible_ns"));
    let done = end["done_ns"].as_u64().expect("done_ns");
    let eof = end["eof_ns"].as_u64().expect("eof_ns");
    assert!(done <= ns("finalize_start_ns"), "done_ns precedes finalize");
    assert!(eof >= ns("first_visible_ns"));
    assert!(end["completion_tokens"].as_u64().is_some());
    assert_eq!(end["finish_reason"], "tool_calls");

    server.abort();
    sink.shutdown();
    let _ = std::fs::remove_dir_all(&dir);
}
