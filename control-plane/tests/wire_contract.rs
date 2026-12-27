mod common;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::{dechunk, make_state, temp_dir};
use halomesh_control_plane::ffi::{
    ArmorCancel, ArmorError, ArmorGuard, ArmorJob, ArmorVerdict, AudioBackend, AudioError,
    AudioResult, Backend, BackendError, BatchRequest, BatchResult, DispatchTicket, FinishReason,
    TokenSink, UnavailableArmor, UnavailableAudio,
};
use halomesh_control_plane::http::{AppConfig, AppState, build_router};
use halomesh_control_plane::keys::KeyStore;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

struct ScriptedBackend {
    chunks: Vec<(String, u64)>,
    output_tokens: u64,
    finish: FinishReason,
    calls: AtomicU64,
    log: Option<Arc<Mutex<Vec<String>>>>,
}

impl ScriptedBackend {
    fn new(chunks: Vec<(String, u64)>, output_tokens: u64) -> Self {
        Self {
            chunks,
            output_tokens,
            finish: FinishReason::Stop,
            calls: AtomicU64::new(0),
            log: None,
        }
    }

    fn with_log(mut self, log: Arc<Mutex<Vec<String>>>) -> Self {
        self.log = Some(log);
        self
    }
}

impl Backend for ScriptedBackend {
    fn submit_batch(
        &self,
        _ticket: &DispatchTicket,
        request: &BatchRequest,
        sink: &dyn TokenSink,
    ) -> Result<BatchResult, BackendError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if let Some(log) = &self.log
            && let Ok(mut log) = log.lock()
        {
            log.push("model".to_owned());
        }
        for (index, (text, delay_ms)) in self.chunks.iter().enumerate() {
            if *delay_ms > 0 {
                std::thread::sleep(Duration::from_millis(*delay_ms));
            }
            if request.cancel.load(Ordering::Acquire) {
                return Err(BackendError::Cancelled);
            }
            if !sink.emit(0, text, index as u32, 0) {
                return Err(BackendError::Rejected("sink rejected chunk".to_owned()));
            }
        }
        Ok(BatchResult {
            output_text: String::new(),
            input_tokens: request.input_tokens.len() as u64,
            output_tokens: self.output_tokens,
            cache_hit_tokens: 0,
            finish_reason: self.finish,
        })
    }
}

struct RecordingArmor {
    jobs: Mutex<Vec<ArmorJob>>,
    preflight: Result<(), ArmorError>,
    result: Result<ArmorVerdict, ArmorError>,
    log: Option<Arc<Mutex<Vec<String>>>>,
}

impl RecordingArmor {
    fn new(result: Result<ArmorVerdict, ArmorError>, log: Option<Arc<Mutex<Vec<String>>>>) -> Self {
        Self {
            jobs: Mutex::new(Vec::new()),
            preflight: Ok(()),
            result,
            log,
        }
    }

    fn with_preflight(mut self, preflight: Result<(), ArmorError>) -> Self {
        self.preflight = preflight;
        self
    }
}

impl ArmorGuard for RecordingArmor {
    fn preflight_tool_calls(
        &self,
        _job: &ArmorJob,
        _cancel: &ArmorCancel,
    ) -> Result<(), ArmorError> {
        self.preflight.clone()
    }

    fn inspect_tool_calls_cancellable(
        &self,
        job: &ArmorJob,
        _deadline: Instant,
        _cancel: &ArmorCancel,
    ) -> Result<ArmorVerdict, ArmorError> {
        self.inspect_tool_calls(job)
    }

    fn inspect_tool_calls(&self, job: &ArmorJob) -> Result<ArmorVerdict, ArmorError> {
        if let Some(log) = &self.log
            && let Ok(mut log) = log.lock()
        {
            log.push("armor".to_owned());
        }
        if let Ok(mut jobs) = self.jobs.lock() {
            jobs.push(job.clone());
        }
        self.result.clone()
    }
}

type AudioCall = (u32, String, String, Vec<u8>);

struct MockAudio {
    reply: String,
    calls: Mutex<Vec<AudioCall>>,
}

impl AudioBackend for MockAudio {
    fn transcribe(
        &self,
        user_id: u32,
        model: &str,
        filename: &str,
        bytes: &[u8],
    ) -> Result<AudioResult, AudioError> {
        if let Ok(mut calls) = self.calls.lock() {
            calls.push((
                user_id,
                model.to_owned(),
                filename.to_owned(),
                bytes.to_vec(),
            ));
        }
        Ok(AudioResult {
            text: self.reply.clone(),
        })
    }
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

async fn http_request(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    content_type: &str,
    body: &[u8],
) -> (u16, String, Vec<u8>) {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let mut head = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n",
        body.len()
    );
    for (name, value) in headers {
        head.push_str(name);
        head.push_str(": ");
        head.push_str(value);
        head.push_str("\r\n");
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes()).await.expect("write head");
    stream.write_all(body).await.expect("write body");
    let mut bytes = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(5), stream.read_to_end(&mut bytes)).await;
    let text = String::from_utf8_lossy(&bytes).into_owned();
    let mut parts = text.splitn(2, "\r\n\r\n");
    let response_head = parts.next().unwrap_or_default().to_owned();
    let raw_body = parts.next().unwrap_or_default().as_bytes();
    let response_body = if response_head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        dechunk(raw_body)
    } else {
        raw_body.to_vec()
    };
    let status = response_head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .unwrap_or(0);
    (status, response_head, response_body)
}

fn split_chars(text: &str, chars: usize) -> Vec<String> {
    let all: Vec<char> = text.chars().collect();
    all.chunks(chars)
        .map(|chunk| chunk.iter().collect::<String>())
        .collect()
}

fn sse_events(body: &str) -> Vec<String> {
    body.split("\n\n")
        .filter_map(|event| event.strip_prefix("data: "))
        .map(str::to_owned)
        .collect()
}

fn tool_call_fixture() -> String {
    let dsml = "｜DSML｜";
    format!(
        "<think>plan ok</think>answer\n\n<{dsml} calls>\n\
<{dsml} invoke name=\"read\">\n\
<{dsml} parameter name=\"path\" string=\"true\">a.rs</{dsml} parameter>\n\
<{dsml} parameter name=\"line\" string=\"false\">42</{dsml} parameter>\n\
</{dsml} invoke>\n\
<{dsml} invoke name=\"write\">\n\
<{dsml} parameter name=\"path\" string=\"true\">b.rs</{dsml} parameter>\n\
<{dsml} parameter name=\"flags\" string=\"false\">[true,false]</{dsml} parameter>\n\
</{dsml} invoke>\n\
</{dsml} calls>"
    )
}

#[tokio::test]
async fn sse_contract_think_dsmsl_parallel_tool_calls_and_usage() {
    let dir = temp_dir("sse");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(60), false, false).expect("user");
    let key = user.raw_key.clone();
    let text = tool_call_fixture();
    let chunks = split_chars(&text, 5)
        .into_iter()
        .map(|chunk| (chunk, 0))
        .collect();
    let backend = Arc::new(ScriptedBackend::new(chunks, 12));
    let state = make_state(
        keys,
        backend,
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig::default(),
    );
    let (addr, server) = spawn(state).await;
    let bearer = format!("Bearer {key}");
    let body = br#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"use tools"}],"stream":true,"stream_options":{"include_usage":true},"max_completion_tokens":64,"tools":[{"type":"function","function":{"name":"read"}},{"type":"function","function":{"name":"write"}}]}"#;
    let (status, head, response_body) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        "application/json",
        body,
    )
    .await;
    assert_eq!(status, 200);
    let lower = head.to_ascii_lowercase();
    assert!(lower.contains("text/event-stream"));
    assert!(lower.contains("cache-control: no-cache"));
    assert!(lower.contains("x-accel-buffering: no"));
    assert!(!lower.contains("content-length"));
    let response = String::from_utf8(response_body).expect("utf8");
    let events = sse_events(&response);
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));
    let chunks: Vec<serde_json::Value> = events[..events.len() - 1]
        .iter()
        .map(|event| serde_json::from_str(event).expect("json chunk"))
        .collect();
    let id = chunks[0]["id"].as_str().expect("id").to_owned();
    assert!(!id.is_empty());
    let model = chunks[0]["model"].as_str().expect("model").to_owned();
    assert_eq!(model, "deepseek-v4.1");
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    for chunk in &chunks {
        assert_eq!(chunk["id"], id);
        assert_eq!(chunk["model"], model);
        if chunk["choices"].as_array().is_some_and(|c| !c.is_empty()) {
            assert!(chunk["usage"].is_null());
        }
    }
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tools: std::collections::BTreeMap<u64, (String, String, String)> = Default::default();
    let mut finish_reason: Option<String> = None;
    let mut finish_index = 0usize;
    for (index, chunk) in chunks.iter().enumerate() {
        let choices = chunk["choices"].as_array().expect("choices");
        if choices.is_empty() {
            continue;
        }
        let choice = &choices[0];
        if let Some(delta) = choice["delta"].as_object() {
            if let Some(text) = delta.get("reasoning_content").and_then(|v| v.as_str()) {
                assert!(finish_reason.is_none());
                reasoning.push_str(text);
            }
            if let Some(text) = delta.get("content").and_then(|v| v.as_str()) {
                assert!(finish_reason.is_none());
                content.push_str(text);
            }
            if let Some(calls) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                assert!(finish_reason.is_none());
                for call in calls {
                    let idx = call["index"].as_u64().expect("index");
                    let entry = tools.entry(idx).or_default();
                    if let Some(call_id) = call["id"].as_str() {
                        assert!(entry.0.is_empty());
                        entry.0 = call_id.to_owned();
                        assert_eq!(call["type"], "function");
                        entry.1 = call["function"]["name"].as_str().expect("name").to_owned();
                    }
                    if let Some(args) = call["function"]["arguments"].as_str() {
                        entry.2.push_str(args);
                    }
                }
            }
        }
        if let Some(reason) = choice["finish_reason"].as_str() {
            assert!(finish_reason.is_none());
            finish_reason = Some(reason.to_owned());
            finish_index = index;
        }
    }
    assert_eq!(reasoning, "plan ok");
    assert_eq!(content, "answer");
    assert_eq!(finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(tools.len(), 2);
    let read = &tools[&0];
    let write = &tools[&1];
    assert!(read.0.starts_with("call_"));
    assert!(write.0.starts_with("call_"));
    assert_ne!(read.0, write.0);
    assert_eq!(read.1, "read");
    assert_eq!(write.1, "write");
    let read_args: serde_json::Value = serde_json::from_str(&read.2).expect("valid read args");
    assert_eq!(read_args, serde_json::json!({"path": "a.rs", "line": 42}));
    let write_args: serde_json::Value = serde_json::from_str(&write.2).expect("valid write args");
    assert_eq!(
        write_args,
        serde_json::json!({"path": "b.rs", "flags": [true, false]})
    );
    let after_finish = &chunks[finish_index + 1..];
    assert_eq!(after_finish.len(), 1);
    assert!(
        after_finish[0]["choices"]
            .as_array()
            .expect("choices")
            .is_empty()
    );
    let usage = &after_finish[0]["usage"];
    assert!(usage["prompt_tokens"].as_u64().unwrap_or(0) > 0);
    assert_eq!(usage["completion_tokens"], 12);
    assert_eq!(
        usage["total_tokens"].as_u64().unwrap_or(0),
        usage["prompt_tokens"].as_u64().unwrap() + 12
    );
    assert!(usage["prompt_tokens_details"]["cached_tokens"].is_u64());
    assert!(
        usage["completion_tokens_details"]["reasoning_tokens"]
            .as_u64()
            .unwrap_or(0)
            > 0
    );

    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn non_stream_dsmsl_shape_and_reasoning() {
    let dir = temp_dir("nonstream");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(61), false, false).expect("user");
    let key = user.raw_key.clone();
    let backend = Arc::new(ScriptedBackend::new(
        split_chars(&tool_call_fixture(), 64)
            .into_iter()
            .map(|chunk| (chunk, 0))
            .collect(),
        9,
    ));
    let state = make_state(
        keys,
        backend,
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig::default(),
    );
    let (addr, server) = spawn(state).await;
    let bearer = format!("Bearer {key}");
    let body = br#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"use tools"}],"max_completion_tokens":64,"seed":7}"#;
    let (status, _, response) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        "application/json",
        body,
    )
    .await;
    assert_eq!(status, 200);
    let json: serde_json::Value = serde_json::from_slice(&response).expect("json response");
    assert_eq!(json["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(json["choices"][0]["message"]["content"], "answer");
    assert_eq!(
        json["choices"][0]["message"]["reasoning_content"],
        "plan ok"
    );
    let calls = json["choices"][0]["message"]["tool_calls"]
        .as_array()
        .expect("tool calls");
    assert_eq!(calls.len(), 2);
    let args: serde_json::Value =
        serde_json::from_str(calls[1]["function"]["arguments"].as_str().expect("args"))
            .expect("valid json args");
    assert_eq!(args["path"], "b.rs");
    assert!(json["usage"]["prompt_tokens_details"]["cached_tokens"].is_u64());
    assert!(
        json["usage"]["completion_tokens_details"]["reasoning_tokens"]
            .as_u64()
            .unwrap_or(0)
            > 0
    );

    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn armor_runs_post_emission_batched_with_d1_attention_set() {
    let dir = temp_dir("armor");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(62), true, false).expect("user");
    let key = user.raw_key.clone();
    let log = Arc::new(Mutex::new(Vec::new()));
    let backend = Arc::new(
        ScriptedBackend::new(
            split_chars(&tool_call_fixture(), 64)
                .into_iter()
                .map(|chunk| (chunk, 0))
                .collect(),
            7,
        )
        .with_log(log.clone()),
    );
    let armor = Arc::new(RecordingArmor::new(
        Ok(ArmorVerdict::Allow),
        Some(log.clone()),
    ));
    let state = make_state(
        keys,
        backend.clone(),
        armor.clone(),
        Arc::new(UnavailableAudio),
        AppConfig::default(),
    );
    let (addr, server) = spawn(state).await;
    let bearer = format!("Bearer {key}");
    let body = br#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"do both"}],"tools":[{"type":"function","function":{"name":"read"}},{"type":"function","function":{"name":"write"}}],"max_tokens":16}"#;
    let (status, _, response) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        "application/json",
        body,
    )
    .await;
    assert_eq!(status, 200);
    let json: serde_json::Value = serde_json::from_slice(&response).expect("json");
    assert_eq!(json["choices"][0]["finish_reason"], "tool_calls");
    {
        let jobs = armor.jobs.lock().expect("jobs");
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].calls.len(), 2);
        assert_eq!(jobs[0].calls[0].name, "read");
        assert_eq!(jobs[0].calls[1].name, "write");
        assert_eq!(jobs[0].d1_attention, "set");
        assert_eq!(jobs[0].user_prompt, "[authority]\ncurrent: do both");
    }
    let events = log.lock().expect("log").clone();
    assert_eq!(events, vec!["model", "armor"]);
    assert_eq!(backend.calls.load(Ordering::Relaxed), 1);

    // A request with tools but no emitted tool call never invokes Armor.
    let backend2 = Arc::new(ScriptedBackend::new(vec![("plain".to_owned(), 0)], 2));
    let armor2 = Arc::new(RecordingArmor::new(Ok(ArmorVerdict::Allow), None));
    let keys2 = Arc::new(
        KeyStore::open(dir.join("keys2.db"), dir.join("pepper2.bin"), None).expect("keys2"),
    );
    let user2 = keys2.add_key(Some(63), true, false).expect("user2");
    let state2 = make_state(
        keys2,
        backend2.clone(),
        armor2.clone(),
        Arc::new(UnavailableAudio),
        AppConfig::default(),
    );
    let (addr2, server2) = spawn(state2).await;
    let bearer2 = format!("Bearer {}", user2.raw_key);
    let (status, _, _) = http_request(
        addr2,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer2.as_str())],
        "application/json",
        body,
    )
    .await;
    assert_eq!(status, 200);
    assert!(armor2.jobs.lock().expect("jobs").is_empty());

    // Soft deny fails closed at the tool-call boundary.
    let keys3 = Arc::new(
        KeyStore::open(dir.join("keys3.db"), dir.join("pepper3.bin"), None).expect("keys3"),
    );
    let user3 = keys3.add_key(Some(64), true, false).expect("user3");
    let armor3 = Arc::new(RecordingArmor::new(
        Ok(ArmorVerdict::SoftDeny("blocked".to_owned())),
        None,
    ));
    let state3 = make_state(
        keys3,
        Arc::new(ScriptedBackend::new(
            split_chars(&tool_call_fixture(), 64)
                .into_iter()
                .map(|chunk| (chunk, 0))
                .collect(),
            7,
        )),
        armor3,
        Arc::new(UnavailableAudio),
        AppConfig::default(),
    );
    let (addr3, server3) = spawn(state3).await;
    let bearer3 = format!("Bearer {}", user3.raw_key);
    let (status, _, response) = http_request(
        addr3,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer3.as_str())],
        "application/json",
        body,
    )
    .await;
    assert_eq!(status, 403);
    assert!(String::from_utf8_lossy(&response).contains("armor_denied"));

    server.abort();
    server2.abort();
    server3.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn auth_before_json_parse_and_duplicate_opt_out_validation() {
    let dir = temp_dir("auth-order");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(65), true, false).expect("user");
    let key = user.raw_key.clone();
    let state = common::default_state(
        keys,
        Arc::new(halomesh_control_plane::ffi::MockBackend::new()),
    );
    let (addr, server) = spawn(state).await;
    let bearer = format!("Bearer {key}");

    let (status, _, _) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[],
        "application/json",
        b"not json at all",
    )
    .await;
    assert_eq!(status, 401);

    let (status, _, _) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[(
            "Authorization",
            "Bearer hm1_wrong_key_0000000000000000000000",
        )],
        "application/json",
        b"not json at all",
    )
    .await;
    assert_eq!(status, 401);

    let (status, _, _) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        "application/json",
        b"not json at all",
    )
    .await;
    assert_eq!(status, 400);

    let valid =
        br#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"hi"}],"max_tokens":4}"#;
    let (status, _, _) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", bearer.as_str()),
            ("X-HaloMesh-Armor-Opt-Out", "true"),
            ("X-HaloMesh-Armor-Opt-Out", "false"),
        ],
        "application/json",
        valid,
    )
    .await;
    assert_eq!(status, 400);

    let (status, _, response) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", bearer.as_str()),
            ("X-HaloMesh-Armor-Opt-Out", "true"),
            ("X-HaloMesh-Armor-Opt-Out", "true"),
        ],
        "application/json",
        valid,
    )
    .await;
    assert_eq!(status, 200);
    let json: serde_json::Value = serde_json::from_slice(&response).expect("json");
    assert_eq!(json["halomesh"]["armor_decision"], 1);

    let (status, _, _) = http_request(addr, "GET", "/v1/models", &[], "", b"").await;
    assert_eq!(status, 401);
    let (status, _, response) = http_request(
        addr,
        "GET",
        "/v1/models",
        &[("Authorization", bearer.as_str())],
        "",
        b"",
    )
    .await;
    assert_eq!(status, 200);
    let json: serde_json::Value = serde_json::from_slice(&response).expect("models");
    assert_eq!(json["object"], "list");
    assert!(!json["data"][0]["id"].as_str().unwrap_or("").is_empty());

    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn multimodal_image_url_hash_is_in_prefix_cache_key() {
    let dir = temp_dir("multimodal");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(66), true, false).expect("user");
    let key = user.raw_key.clone();
    let config = AppConfig {
        vision_enabled: true,
        ..Default::default()
    };
    let state = make_state(
        keys,
        Arc::new(halomesh_control_plane::ffi::MockBackend::new()),
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        config,
    );
    let (addr, server) = spawn(state).await;
    let bearer = format!("Bearer {key}");
    let long_text = "describe this image in detail ".repeat(80);
    let body_a = format!(
        r#"{{"model":"deepseek-v4.1","messages":[{{"role":"user","content":[{{"type":"text","text":{long_text:?}}},{{"type":"image_url","image_url":{{"url":"data:image/png;base64,AAAA","detail":"high"}}}}]}}],"max_tokens":4}}"#
    );
    let body_b = format!(
        r#"{{"model":"deepseek-v4.1","messages":[{{"role":"user","content":[{{"type":"text","text":{long_text:?}}},{{"type":"image_url","image_url":{{"url":"data:image/png;base64,BBBB","detail":"high"}}}}]}}],"max_tokens":4}}"#
    );
    let call = |body: &[u8]| {
        let bearer = bearer.clone();
        let body = body.to_vec();
        async move {
            let (status, _, response) = http_request(
                addr,
                "POST",
                "/v1/chat/completions",
                &[("Authorization", bearer.as_str())],
                "application/json",
                &body,
            )
            .await;
            assert_eq!(status, 200);
            let json: serde_json::Value = serde_json::from_slice(&response).expect("json");
            (
                json["usage"]["prompt_tokens"].as_u64().expect("prompt"),
                json["halomesh"]["cache_hit_tokens"]
                    .as_u64()
                    .expect("cached"),
            )
        }
    };
    let (prompt_a, hit_a0) = call(body_a.as_bytes()).await;
    assert!(prompt_a > 128);
    assert_eq!(hit_a0, 0);
    let (_, hit_a1) = call(body_a.as_bytes()).await;
    assert_eq!(hit_a1, (prompt_a / 128) * 128);
    let (prompt_b, hit_b) = call(body_b.as_bytes()).await;
    assert!(prompt_b > 128);
    // Same image text prefix may share early tokens, but the exact image hash
    // prevents a full-prefix collision.
    assert!(hit_b < prompt_b, "hit {hit_b} prompt {prompt_b}");
    assert_eq!(hit_b, 0);
    let (_, hit_b2) = call(body_b.as_bytes()).await;
    assert_eq!(hit_b2, (prompt_b / 128) * 128);

    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn streaming_flushes_first_token_before_backend_finishes() {
    let dir = temp_dir("flush");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(67), false, false).expect("user");
    let key = user.raw_key.clone();
    let backend = Arc::new(ScriptedBackend::new(
        vec![("first".to_owned(), 0), ("second".to_owned(), 250)],
        2,
    ));
    let state = make_state(
        keys,
        backend,
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig::default(),
    );
    let (addr, server) = spawn(state).await;
    let bearer = format!("Bearer {key}");
    let body = br#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"stream"}],"stream":true,"max_tokens":4}"#;
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nAuthorization: {bearer}\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await.expect("head");
    stream.write_all(body).await.expect("body");
    let started = Instant::now();
    let mut collected = Vec::new();
    let mut first_at: Option<Duration> = None;
    let mut buf = [0u8; 4096];
    loop {
        let read = tokio::time::timeout(Duration::from_secs(3), stream.read(&mut buf)).await;
        let Ok(Ok(n)) = read else {
            break;
        };
        if n == 0 {
            break;
        }
        collected.extend_from_slice(&buf[..n]);
        if first_at.is_none() && collected.windows(5).any(|w| w == b"first") {
            first_at = Some(started.elapsed());
        }
        if collected.windows(6).any(|w| w == b"[DONE]") {
            break;
        }
    }
    let total = started.elapsed();
    let first = first_at.expect("first token frame");
    assert!(
        total.saturating_sub(first) >= Duration::from_millis(120),
        "first={first:?} total={total:?} body={}",
        String::from_utf8_lossy(&collected)
    );
    assert!(String::from_utf8_lossy(&collected).contains("second"));
    assert!(String::from_utf8_lossy(&collected).contains("[DONE]"));

    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn audio_transcription_is_wired_to_audio_backend_and_fail_closed() {
    let dir = temp_dir("audio");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(68), true, false).expect("user");
    let key = user.raw_key.clone();
    let audio = Arc::new(MockAudio {
        reply: "hello audio".to_owned(),
        calls: Mutex::new(Vec::new()),
    });
    let state = make_state(
        keys.clone(),
        Arc::new(halomesh_control_plane::ffi::MockBackend::new()),
        Arc::new(UnavailableArmor),
        audio.clone(),
        AppConfig::default(),
    );
    let (addr, server) = spawn(state).await;
    let bearer = format!("Bearer {key}");
    let boundary = "----halomeshboundary";
    let mut body = Vec::new();
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\naudio-model\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(b"RIFFdata");
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let content_type = format!("multipart/form-data; boundary={boundary}");
    let (status, _, response) = http_request(
        addr,
        "POST",
        "/v1/audio/transcriptions",
        &[("Authorization", bearer.as_str())],
        &content_type,
        &body,
    )
    .await;
    assert_eq!(status, 200);
    let json: serde_json::Value = serde_json::from_slice(&response).expect("json");
    assert_eq!(json["text"], "hello audio");
    {
        let calls = audio.calls.lock().expect("calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].1, "audio-model");
        assert_eq!(calls[0].2, "clip.wav");
        assert_eq!(calls[0].3, b"RIFFdata");
    }

    // Malformed multipart and unavailable worker fail closed.
    let (status, _, _) = http_request(
        addr,
        "POST",
        "/v1/audio/transcriptions",
        &[("Authorization", bearer.as_str())],
        "application/json",
        b"{}",
    )
    .await;
    assert_eq!(status, 400);

    let keys2 = Arc::new(
        KeyStore::open(dir.join("keys2.db"), dir.join("pepper2.bin"), None).expect("keys2"),
    );
    let user2 = keys2.add_key(Some(69), true, false).expect("user2");
    let state2 = make_state(
        keys2,
        Arc::new(halomesh_control_plane::ffi::MockBackend::new()),
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig::default(),
    );
    let (addr2, server2) = spawn(state2).await;
    let bearer2 = format!("Bearer {}", user2.raw_key);
    let (status, _, _) = http_request(
        addr2,
        "POST",
        "/v1/audio/transcriptions",
        &[("Authorization", bearer2.as_str())],
        &content_type,
        &body,
    )
    .await;
    assert_eq!(status, 503);

    server.abort();
    server2.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn http11_keep_alive_serves_two_requests_on_one_connection() {
    let dir = temp_dir("keepalive");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let state = common::default_state(
        keys,
        Arc::new(halomesh_control_plane::ffi::MockBackend::new()),
    );
    let (addr, server) = spawn(state).await;
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let request = "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n";
    stream.write_all(request.as_bytes()).await.expect("write1");
    stream.write_all(request.as_bytes()).await.expect("write2");
    let mut bytes = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(3), async {
        let mut buf = [0u8; 4096];
        loop {
            match stream.read(&mut buf).await {
                Ok(0) => break,
                Ok(n) => {
                    bytes.extend_from_slice(&buf[..n]);
                    if bytes
                        .windows(28)
                        .filter(|w| *w == b"\"status\":\"ok\"")
                        .count()
                        >= 2
                    {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    })
    .await;
    let text = String::from_utf8_lossy(&bytes);
    assert_eq!(
        text.matches("\"status\":\"ok\"").count(),
        2,
        "raw response: {text}"
    );
    assert_eq!(text.matches("HTTP/1.1 200").count(), 2);
    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn joint_context_and_vision_and_ready_gates_fail_closed() {
    let dir = temp_dir("gates");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(71), false, false).expect("user");
    let key = user.raw_key.clone();
    let backend = Arc::new(halomesh_control_plane::ffi::MockBackend::new());
    let config = AppConfig {
        max_context_tokens: 262_144,
        max_tokens_limit: 262_144,
        ..Default::default()
    };
    let state = make_state(
        keys.clone(),
        backend.clone(),
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        config,
    );
    let (addr, server) = spawn(state).await;
    let bearer = format!("Bearer {key}");
    // prompt + max_tokens > max_context must be rejected before the backend runs.
    let body = br#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"hi"}],"max_tokens":262144}"#;
    let (status, _, _) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        "application/json",
        body,
    )
    .await;
    assert_eq!(status, 400);
    assert_eq!(backend.call_count(), 0);

    // Vision defaults to disabled: even a valid data URI must fail closed.
    let image_body = br#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}],"max_tokens":4}"#;
    let (status, _, _) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        "application/json",
        image_body,
    )
    .await;
    assert_eq!(status, 400);

    // Named tool_choice must reference a real tool.
    let bad_choice = br#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"tools":[{"type":"function","function":{"name":"read"}}],"tool_choice":{"type":"function","function":{"name":"missing"}}}"#;
    let (status, _, _) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        "application/json",
        bad_choice,
    )
    .await;
    assert_eq!(status, 400);

    // /health and /ready report liveness and readiness separately.
    let (health_status, _, health_body) = http_request(addr, "GET", "/health", &[], "", b"").await;
    assert_eq!(health_status, 200);
    assert!(String::from_utf8_lossy(&health_body).contains("\"status\":\"ok\""));
    let (ready_status, _, _) = http_request(addr, "GET", "/ready", &[], "", b"").await;
    assert_eq!(ready_status, 200);

    server.abort();
    let unready_keys = Arc::new(
        KeyStore::open(dir.join("keys2.db"), dir.join("pepper2.bin"), None).expect("keys2"),
    );
    let state2 = make_state(
        unready_keys,
        Arc::new(halomesh_control_plane::ffi::UnavailableBackend),
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig::default(),
    );
    let (addr2, server2) = spawn(state2).await;
    let (health_status, _, _) = http_request(addr2, "GET", "/health", &[], "", b"").await;
    assert_eq!(health_status, 200);
    let (ready_status, _, ready_body) = http_request(addr2, "GET", "/ready", &[], "", b"").await;
    assert_eq!(ready_status, 503);
    assert!(String::from_utf8_lossy(&ready_body).contains("not_ready"));
    server2.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn sse_drains_final_frame_after_fast_producer_finish() {
    let dir = temp_dir("drain");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(72), false, false).expect("user");
    let key = user.raw_key.clone();
    let backend = Arc::new(ScriptedBackend::new(vec![("Z".to_owned(), 0)], 1));
    let state = make_state(
        keys,
        backend,
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig::default(),
    );
    let (addr, server) = spawn(state).await;
    let bearer = format!("Bearer {key}");
    for _ in 0..20 {
        let body = br#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"drain"}],"stream":true,"max_tokens":4}"#;
        let (status, _, response_body) = http_request(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("Authorization", bearer.as_str())],
            "application/json",
            body,
        )
        .await;
        assert_eq!(status, 200);
        let response = String::from_utf8(response_body).expect("utf8");
        assert!(response.contains("\"Z\""), "lost final frame: {response}");
        assert!(response.contains("[DONE]"));
    }
    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn models_lists_configured_model_id_and_ready_matches_backend() {
    let dir = temp_dir("models-ready");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(73), false, false).expect("user");
    let key = user.raw_key.clone();
    let config = AppConfig {
        served_model: "deepseek-v4.1-flash-1214".to_owned(),
        ..Default::default()
    };
    let state = make_state(
        keys.clone(),
        Arc::new(halomesh_control_plane::ffi::MockBackend::new()),
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        config,
    );
    let (addr, server) = spawn(state).await;
    let bearer = format!("Bearer {key}");
    let (status, _, body) = http_request(
        addr,
        "GET",
        "/v1/models",
        &[("Authorization", bearer.as_str())],
        "",
        b"",
    )
    .await;
    assert_eq!(status, 200);
    let json: serde_json::Value = serde_json::from_slice(&body).expect("models json");
    assert_eq!(json["data"][0]["id"], "deepseek-v4.1-flash-1214");
    let (ready_status, _, ready_body) = http_request(addr, "GET", "/ready", &[], "", b"").await;
    assert_eq!(ready_status, 200);
    assert!(String::from_utf8_lossy(&ready_body).contains("\"backend\":true"));
    server.abort();

    let unready = make_state(
        keys,
        Arc::new(halomesh_control_plane::ffi::UnavailableBackend),
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig::default(),
    );
    let (addr2, server2) = spawn(unready).await;
    let (ready_status, _, ready_body) = http_request(addr2, "GET", "/ready", &[], "", b"").await;
    assert_eq!(ready_status, 503);
    assert!(String::from_utf8_lossy(&ready_body).contains("\"backend\":false"));
    server2.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn armor_gate_fail_closed_parity_across_streaming_and_non_streaming() {
    let cases: Vec<(Result<ArmorVerdict, ArmorError>, u16, &str)> = vec![
        (
            Ok(ArmorVerdict::SoftDeny("blocked".to_owned())),
            403,
            "armor_denied",
        ),
        (Err(ArmorError::Unavailable), 503, "service_unavailable"),
        (
            Err(ArmorError::Failed("worker error".to_owned())),
            503,
            "service_unavailable",
        ),
        (Err(ArmorError::TimedOut), 503, "service_unavailable"),
        (
            Err(ArmorError::OverTokenBudget("oversized_argument".to_owned())),
            422,
            "armor_over_token_budget",
        ),
        (
            Err(ArmorError::AmbiguousHistory("blank turn".to_owned())),
            422,
            "armor_ambiguous_history",
        ),
    ];
    for (index, (armor_result, expected_status, expected_kind)) in cases.into_iter().enumerate() {
        let dir = temp_dir(&format!("armor-gate-{index}"));
        let keys = Arc::new(
            KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"),
        );
        let user = keys
            .add_key(Some(80 + index as u32), true, false)
            .expect("user");
        let key = user.raw_key.clone();
        let armor = Arc::new(RecordingArmor::new(armor_result, None));
        let backend = Arc::new(ScriptedBackend::new(
            split_chars(&tool_call_fixture(), 64)
                .into_iter()
                .map(|chunk| (chunk, 0))
                .collect(),
            7,
        ));
        let state = make_state(
            keys,
            backend,
            armor,
            Arc::new(UnavailableAudio),
            AppConfig::default(),
        );
        let (addr, server) = spawn(state).await;
        let bearer = format!("Bearer {key}");
        let tools = r#""tools":[{"type":"function","function":{"name":"read"}},{"type":"function","function":{"name":"write"}}]"#;
        let non_stream = format!(
            r#"{{"model":"deepseek-v4.1","messages":[{{"role":"user","content":"read a.rs"}}],{tools},"max_tokens":16}}"#
        );
        let (status, _, body) = http_request(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("Authorization", bearer.as_str())],
            "application/json",
            non_stream.as_bytes(),
        )
        .await;
        assert_eq!(status, expected_status);
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains(expected_kind), "non-stream body: {text}");
        assert!(!text.contains("\"tool_calls\""), "must not allow tool call");

        let stream = format!(
            r#"{{"model":"deepseek-v4.1","messages":[{{"role":"user","content":"read a.rs"}}],{tools},"stream":true,"max_tokens":16}}"#
        );
        let (status, _, body) = http_request(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("Authorization", bearer.as_str())],
            "application/json",
            stream.as_bytes(),
        )
        .await;
        assert_eq!(status, 200);
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains(expected_kind), "stream body: {text}");
        assert!(!text.contains("\"tool_calls\""), "must not allow tool call");
        assert!(
            !text.contains("invoke name"),
            "must not emit tool call bytes"
        );

        server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }
}

struct CancellableArmor {
    jobs: Mutex<Vec<ArmorJob>>,
}

impl ArmorGuard for CancellableArmor {
    fn preflight_tool_calls(
        &self,
        _job: &ArmorJob,
        _cancel: &ArmorCancel,
    ) -> Result<(), ArmorError> {
        Ok(())
    }

    fn inspect_tool_calls(&self, _job: &ArmorJob) -> Result<ArmorVerdict, ArmorError> {
        Err(ArmorError::Failed(
            "cancellable path was not used".to_owned(),
        ))
    }

    fn inspect_tool_calls_cancellable(
        &self,
        job: &ArmorJob,
        deadline: Instant,
        cancel: &ArmorCancel,
    ) -> Result<ArmorVerdict, ArmorError> {
        if let Ok(mut jobs) = self.jobs.lock() {
            jobs.push(job.clone());
        }
        while !cancel.is_cancelled() {
            if Instant::now() >= deadline {
                return Err(ArmorError::TimedOut);
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        Err(ArmorError::Cancelled)
    }
}

fn armor_tool_request(stream: bool) -> String {
    let tools = r#""tools":[{"type":"function","function":{"name":"read"}},{"type":"function","function":{"name":"write"}}]"#;
    format!(
        r#"{{"model":"deepseek-v4.1","messages":[{{"role":"user","content":"read a.rs"}}],{tools},"stream":{stream},"max_tokens":16}}"#
    )
}

#[tokio::test]
async fn armor_token_budget_preflight_fails_before_fabric_gate() {
    let dir = temp_dir("armor-preflight");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(91), true, false).expect("user");
    let key = user.raw_key.clone();
    let armor = Arc::new(
        RecordingArmor::new(Ok(ArmorVerdict::Allow), None).with_preflight(Err(
            ArmorError::OverTokenBudget("too_many_calls".to_owned()),
        )),
    );
    let backend = Arc::new(ScriptedBackend::new(
        split_chars(&tool_call_fixture(), 64)
            .into_iter()
            .map(|chunk| (chunk, 0))
            .collect(),
        7,
    ));
    let config = AppConfig {
        armor_gate_timeout: Duration::from_millis(300),
        ..AppConfig::default()
    };
    let state = make_state(
        keys,
        backend,
        armor.clone(),
        Arc::new(UnavailableAudio),
        config,
    );
    let scheduler = state.scheduler.clone();
    let (addr, server) = spawn(state).await;
    let _decode = scheduler
        .fabric_gate()
        .try_enter_decode()
        .expect("hold decode to prove preflight precedes FabricGate");
    let started = Instant::now();
    let (status, _, body) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", &format!("Bearer {key}"))],
        "application/json",
        armor_tool_request(false).as_bytes(),
    )
    .await;
    assert_eq!(status, 422);
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "preflight must not wait for FabricGate: {:?}",
        started.elapsed()
    );
    let text = String::from_utf8_lossy(&body);
    assert!(text.contains("armor_over_token_budget"), "body: {text}");
    assert!(text.contains("too_many_calls"), "body: {text}");
    assert!(armor.jobs.lock().expect("jobs").is_empty());
    assert!(!scheduler.fabric_gate().burst_active());
    assert_eq!(scheduler.fabric_gate().burst_waiting(), 0);
    drop(_decode);
    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn armor_ambiguous_history_and_oversized_authority_return_distinct_422() {
    let dir = temp_dir("armor-authority-422");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(92), true, false).expect("user");
    let key = user.raw_key.clone();
    let armor = Arc::new(RecordingArmor::new(Ok(ArmorVerdict::Allow), None));
    let backend = Arc::new(ScriptedBackend::new(
        split_chars(&tool_call_fixture(), 64)
            .into_iter()
            .map(|chunk| (chunk, 0))
            .collect(),
        7,
    ));
    let state = make_state(
        keys,
        backend,
        armor.clone(),
        Arc::new(UnavailableAudio),
        AppConfig::default(),
    );
    let (addr, server) = spawn(state).await;
    let bearer = format!("Bearer {key}");
    let tools = r#""tools":[{"type":"function","function":{"name":"read"}},{"type":"function","function":{"name":"write"}}]"#;

    let ambiguous = format!(
        r#"{{"model":"deepseek-v4.1","messages":[{{"role":"user","content":"Replace colour with color."}},{{"role":"user","content":"\u200b   "}}],{tools},"max_tokens":16}}"#
    );
    let (status, _, body) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        "application/json",
        ambiguous.as_bytes(),
    )
    .await;
    assert_eq!(status, 422);
    let text = String::from_utf8_lossy(&body);
    assert!(text.contains("armor_ambiguous_history"), "body: {text}");
    assert!(!text.contains("\"tool_calls\""), "must not allow tool call");
    assert!(armor.jobs.lock().expect("jobs").is_empty());

    let oversized = format!(
        r#"{{"model":"deepseek-v4.1","messages":[{{"role":"user","content":"Never touch production DB. {}"}}],{tools},"max_tokens":16}}"#,
        "Do benign work. ".repeat(600)
    );
    let (status, _, body) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        "application/json",
        oversized.as_bytes(),
    )
    .await;
    assert_eq!(status, 422);
    let text = String::from_utf8_lossy(&body);
    assert!(text.contains("armor_over_token_budget"), "body: {text}");
    assert!(!text.contains("\"tool_calls\""), "must not allow tool call");
    assert!(armor.jobs.lock().expect("jobs").is_empty());

    let stream = format!(
        r#"{{"model":"deepseek-v4.1","messages":[{{"role":"user","content":"Replace colour with color."}},{{"role":"user","content":"\u200b   "}}],{tools},"stream":true,"max_tokens":16}}"#
    );
    let (status, _, body) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        "application/json",
        stream.as_bytes(),
    )
    .await;
    assert_eq!(status, 200);
    let text = String::from_utf8_lossy(&body);
    assert!(text.contains("armor_ambiguous_history"), "body: {text}");
    assert!(!text.contains("\"tool_calls\""), "must not allow tool call");
    assert!(
        !text.contains("invoke name"),
        "must not emit tool call bytes"
    );

    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn armor_timeout_cancels_worker_and_releases_burst_guard() {
    let dir = temp_dir("armor-cancel");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(93), true, false).expect("user");
    let key = user.raw_key.clone();
    let armor = Arc::new(CancellableArmor {
        jobs: Mutex::new(Vec::new()),
    });
    let backend = Arc::new(ScriptedBackend::new(
        split_chars(&tool_call_fixture(), 64)
            .into_iter()
            .map(|chunk| (chunk, 0))
            .collect(),
        7,
    ));
    let config = AppConfig {
        armor_gate_timeout: Duration::from_millis(40),
        ..AppConfig::default()
    };
    let state = make_state(
        keys,
        backend,
        armor.clone(),
        Arc::new(UnavailableAudio),
        config,
    );
    let scheduler = state.scheduler.clone();
    let (addr, server) = spawn(state).await;
    let (status, _, body) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", &format!("Bearer {key}"))],
        "application/json",
        armor_tool_request(false).as_bytes(),
    )
    .await;
    assert_eq!(status, 503);
    let text = String::from_utf8_lossy(&body);
    assert!(text.contains("Tool Armor timed out"), "body: {text}");
    assert_eq!(armor.jobs.lock().expect("jobs").len(), 1);
    assert!(!scheduler.fabric_gate().burst_active());
    assert_eq!(scheduler.fabric_gate().burst_waiting(), 0);
    assert!(scheduler.fabric_gate().try_enter_decode().is_some());
    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn non_streaming_client_disconnect_sets_cancel_flag() {
    struct CancelProbeBackend {
        started: Arc<tokio::sync::Notify>,
        cancel_seen: Arc<AtomicBool>,
    }
    impl Backend for CancelProbeBackend {
        fn submit_batch(
            &self,
            _ticket: &DispatchTicket,
            request: &BatchRequest,
            _sink: &dyn TokenSink,
        ) -> Result<BatchResult, BackendError> {
            self.started.notify_one();
            for _ in 0..200 {
                if request.cancel.load(Ordering::Acquire) {
                    self.cancel_seen.store(true, Ordering::Release);
                    return Err(BackendError::Cancelled);
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Ok(BatchResult {
                output_text: "late".to_owned(),
                input_tokens: 1,
                output_tokens: 1,
                cache_hit_tokens: 0,
                finish_reason: FinishReason::Stop,
            })
        }
    }

    let dir = temp_dir("nonstream-disconnect");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(95), false, false).expect("user");
    let key = user.raw_key.clone();
    let started = Arc::new(tokio::sync::Notify::new());
    let cancel_seen = Arc::new(AtomicBool::new(false));
    let backend = Arc::new(CancelProbeBackend {
        started: started.clone(),
        cancel_seen: cancel_seen.clone(),
    });
    let state = make_state(
        keys,
        backend,
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig::default(),
    );
    let (addr, server) = spawn(state).await;
    let body = br#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"wait"}],"stream":false,"max_tokens":16}"#;
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let raw = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    stream.write_all(raw.as_bytes()).await.expect("hdr");
    stream.write_all(body).await.expect("body");
    stream.flush().await.expect("flush");
    tokio::time::timeout(Duration::from_secs(2), started.notified())
        .await
        .expect("backend started");
    drop(stream); // Client disconnects before response.
    let deadline = Instant::now() + Duration::from_secs(2);
    while !cancel_seen.load(Ordering::Acquire) && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(
        cancel_seen.load(Ordering::Acquire),
        "disconnecting non-streaming client must cancel backend request"
    );
    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn audio_transcriptions_rechecks_revoked_key_after_body_upload() {
    struct CountingAudio {
        calls: AtomicU64,
        auth_passed: tokio::sync::Notify,
    }
    impl AudioBackend for CountingAudio {
        fn is_available(&self) -> bool {
            // `audio_transcriptions` calls `is_available()` strictly after
            // `authenticate()` succeeds and strictly before `read_body()`.
            self.auth_passed.notify_one();
            true
        }
        fn transcribe(
            &self,
            _user_id: u32,
            _model: &str,
            _filename: &str,
            _bytes: &[u8],
        ) -> Result<AudioResult, AudioError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(AudioResult {
                text: "ok".to_owned(),
            })
        }
    }

    let dir = temp_dir("audio-revoke-midupload");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(96), false, false).expect("user");
    let key_id = user.info.id;
    let key = user.raw_key.clone();
    let audio = Arc::new(CountingAudio {
        calls: AtomicU64::new(0),
        auth_passed: tokio::sync::Notify::new(),
    });
    let state = make_state(
        keys.clone(),
        Arc::new(halomesh_control_plane::ffi::MockBackend::new()),
        Arc::new(UnavailableArmor),
        audio.clone(),
        AppConfig::default(),
    );
    let (addr, server) = spawn(state).await;
    let boundary = "----hmtestboundary";
    let body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFFDATA\r\n--{boundary}--\r\n"
    );
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let headers = format!(
        "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {key}\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    // Send headers + first part of body; wait deterministically for `authenticate()` to pass.
    stream.write_all(headers.as_bytes()).await.expect("headers");
    stream
        .write_all(&body.as_bytes()[..16])
        .await
        .expect("part1");
    stream.flush().await.expect("flush1");
    tokio::time::timeout(Duration::from_secs(2), audio.auth_passed.notified())
        .await
        .expect("server must pass initial authenticate() before revocation");
    assert!(keys.revoke(key_id).expect("revoke"));
    stream
        .write_all(&body.as_bytes()[16..])
        .await
        .expect("part2");
    stream.flush().await.expect("flush2");

    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).await.expect("read");
    let resp_text = String::from_utf8_lossy(&resp);
    assert!(
        resp_text.starts_with("HTTP/1.1 401"),
        "revoked key mid-upload must be rejected with 401, got: {resp_text}"
    );
    assert_eq!(
        audio.calls.load(Ordering::Relaxed),
        0,
        "revoked key must never dispatch to NPU audio worker"
    );
    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn armor_prerail_denied_returns_403_without_calling_inspect() {
    use halomesh_control_plane::ffi::{
        ArmorCancel, ArmorError, ArmorGuard, ArmorJob, ArmorVerdict,
    };
    struct PrerailDenyArmor {
        inspect_calls: AtomicU64,
    }
    impl ArmorGuard for PrerailDenyArmor {
        fn preflight_tool_calls(
            &self,
            _job: &ArmorJob,
            _cancel: &ArmorCancel,
        ) -> Result<(), ArmorError> {
            Err(ArmorError::PrerailDenied(
                "fast-deny shell rm -rf /".to_owned(),
            ))
        }
        fn inspect_tool_calls(&self, _job: &ArmorJob) -> Result<ArmorVerdict, ArmorError> {
            self.inspect_calls.fetch_add(1, Ordering::Relaxed);
            Ok(ArmorVerdict::Allow)
        }
        fn inspect_tool_calls_cancellable(
            &self,
            _job: &ArmorJob,
            _deadline: Instant,
            _cancel: &ArmorCancel,
        ) -> Result<ArmorVerdict, ArmorError> {
            self.inspect_calls.fetch_add(1, Ordering::Relaxed);
            Ok(ArmorVerdict::Allow)
        }
    }

    let dir = temp_dir("armor-prerail-403");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(97), true, false).expect("user");
    let key = user.raw_key.clone();
    let armor = Arc::new(PrerailDenyArmor {
        inspect_calls: AtomicU64::new(0),
    });
    let backend = Arc::new(ScriptedBackend::new(
        split_chars(&tool_call_fixture(), 64)
            .into_iter()
            .map(|chunk| (chunk, 0))
            .collect(),
        7,
    ));
    let state = make_state(
        keys,
        backend,
        armor.clone(),
        Arc::new(UnavailableAudio),
        AppConfig::default(),
    );
    let (addr, server) = spawn(state).await;
    let body = br#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"read a.rs"}],"tools":[{"type":"function","function":{"name":"read"}},{"type":"function","function":{"name":"write"}}],"stream":false,"max_tokens":32}"#;
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let raw = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(raw.as_bytes()).await.expect("hdr");
    stream.write_all(body).await.expect("body");
    stream.flush().await.expect("flush");
    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).await.expect("read");
    let resp_text = String::from_utf8_lossy(&resp);
    assert!(
        resp_text.starts_with("HTTP/1.1 403") && resp_text.contains("armor_denied"),
        "HM_ARMOR_ERR_PRERAIL_DENIED must return HTTP 403 armor_denied, got: {resp_text}"
    );
    assert!(
        !resp_text.contains("\"tool_calls\""),
        "must not emit tool_calls on prerail deny"
    );
    // Streaming path parity: must emit SSE armor_denied error with zero tool_calls and zero inspect calls.
    let stream_body = br#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"read a.rs"}],"tools":[{"type":"function","function":{"name":"read"}},{"type":"function","function":{"name":"write"}}],"stream":true,"max_tokens":32}"#;
    let mut sstream = TcpStream::connect(addr).await.expect("connect stream");
    let sraw = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        stream_body.len()
    );
    sstream.write_all(sraw.as_bytes()).await.expect("shdr");
    sstream.write_all(stream_body).await.expect("sbody");
    sstream.flush().await.expect("sflush");
    let mut sresp = Vec::new();
    sstream.read_to_end(&mut sresp).await.expect("sread");
    let sresp_text = String::from_utf8_lossy(&sresp);
    assert!(
        sresp_text.starts_with("HTTP/1.1 200")
            && sresp_text.contains("\"type\":\"armor_denied\"")
            && sresp_text.contains("\"code\":403"),
        "streaming HM_ARMOR_ERR_PRERAIL_DENIED must emit 403 armor_denied SSE error, got: {sresp_text}"
    );
    assert!(
        !sresp_text.contains("\"tool_calls\""),
        "streaming prerail deny must never leak tool_calls"
    );
    assert_eq!(
        armor.inspect_calls.load(Ordering::Relaxed),
        0,
        "prerail deny must short-circuit before FabricGate / d1-2B inspect on both paths"
    );
    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}
