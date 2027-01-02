//! F01 tool-call protocol delta. Scratch copy only; never a production path.
//!
//! Transport: axum::serve over an in-memory tokio::io::duplex listener, so the
//! crate's real router runs with no socket, no port and no listening service.
//! Engine: shipped MockBackend replaying one fixed reply string (synthetic).
//! Guard: deterministic local pure policy double, plus the shipped
//! UnavailableArmor fail-closed default. No command execution, no network,
//! no clock or randomness in any decision.

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use halomesh_control_plane::ffi::{
    ArmorCancel, ArmorError, ArmorGuard, ArmorJob, ArmorVerdict, MockBackend, TOKEN_TEXT_CAP,
    UnavailableArmor, UnavailableAudio,
};
use halomesh_control_plane::http::{AppConfig, AppState, build_router};
use halomesh_control_plane::keys::KeyStore;
use halomesh_control_plane::metrics::Metrics;
use halomesh_control_plane::prefix::{
    MemoryBudget, PAGE_TOKENS, PrefixCache, PrefixCoalescer,
};
use halomesh_control_plane::scheduler::{Scheduler, SchedulerConfig};
use halomesh_control_plane::session::SESSION_HEADER;
use halomesh_control_plane::tokenizer::HfTokenizer;

const DSML: &str = "\u{ff5c}DSML\u{ff5c}";
const USER_TURN: &str = "Please add the two synthetic integers.";
const OTHER_TURN: &str = "Please add two other synthetic integers.";
const ALLOWED_TOOL: &str = "synth_add";
const DENIED_TOOL: &str = "synth_probe_denied";
const TAG: &str = "synthetic-fixture-alpha-0001";
const EXPECTED_ARGS: &str = r#"{"a":2,"b":3,"tag":"synthetic-fixture-alpha-0001"}"#;

// ---------------------------------------------------------------- fixtures

fn dsml_call(name: &str, params: &[(&str, bool, &str)]) -> String {
    let mut out = format!("<{DSML} calls>\n<{DSML} invoke name=\"{name}\">\n");
    for (param, is_string, value) in params {
        out.push_str(&format!(
            "<{DSML} parameter name=\"{param}\" string=\"{}\">{value}</{DSML} parameter>\n",
            if *is_string { "true" } else { "false" }
        ));
    }
    out.push_str(&format!("</{DSML} invoke>\n</{DSML} calls>"));
    out
}

fn allowed_reply() -> String {
    dsml_call(
        ALLOWED_TOOL,
        &[("a", false, "2"), ("b", false, "3"), ("tag", true, TAG)],
    )
}

fn denied_reply() -> String {
    dsml_call(
        DENIED_TOOL,
        &[("a", false, "2"), ("b", false, "3"), ("tag", true, TAG)],
    )
}

fn undeclared_reply() -> String {
    dsml_call(
        "synth_undeclared",
        &[("a", false, "2"), ("b", false, "3"), ("tag", true, TAG)],
    )
}

/// Fixed deterministic local pure function over synthetic arguments.
fn synth_add(arguments_json: &str) -> i64 {
    let value: Value = serde_json::from_str(arguments_json).expect("arguments json");
    let a = value.get("a").and_then(Value::as_i64).expect("a");
    let b = value.get("b").and_then(Value::as_i64).expect("b");
    a + b
}

fn tool_schema(name: &str) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": "fixed synthetic fixture tool",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"},
                    "tag": {"type": "string"}
                },
                "required": ["a", "b", "tag"]
            }
        }
    })
}

fn tools_decl() -> Value {
    json!([tool_schema(ALLOWED_TOOL), tool_schema(DENIED_TOOL)])
}

fn chat_body(model: &str, stream: bool, messages: Value) -> String {
    json!({
        "model": model,
        "stream": stream,
        "max_tokens": 64,
        "thinking_mode": "chat",
        "messages": messages,
        "tools": tools_decl()
    })
    .to_string()
}

fn user_messages(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

// ---------------------------------------------------------------- guard

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum GuardMode {
    Enforce,
    FailWorker,
}

/// Deterministic local pure policy over the ArmorJob. No I/O, no clock, no RNG.
struct FixedPolicyGuard {
    mode: GuardMode,
    allowed: Vec<String>,
    trace: Mutex<Vec<String>>,
    jobs: Mutex<Vec<ArmorJob>>,
}

impl FixedPolicyGuard {
    fn new(mode: GuardMode, allowed: &[&str]) -> Arc<Self> {
        Arc::new(Self {
            mode,
            allowed: allowed.iter().map(|name| (*name).to_owned()).collect(),
            trace: Mutex::new(Vec::new()),
            jobs: Mutex::new(Vec::new()),
        })
    }

    fn trace(&self) -> Vec<String> {
        self.trace.lock().expect("trace lock").clone()
    }

    fn jobs(&self) -> Vec<ArmorJob> {
        self.jobs.lock().expect("jobs lock").clone()
    }

    fn decide(&self, job: &ArmorJob) -> Result<ArmorVerdict, ArmorError> {
        if self.mode == GuardMode::FailWorker {
            return Err(ArmorError::Failed("fixed-policy worker fault".to_owned()));
        }
        for call in &job.calls {
            if !self.allowed.iter().any(|name| name == &call.name) {
                return Ok(ArmorVerdict::SoftDeny(format!(
                    "policy denies tool {}",
                    call.name
                )));
            }
            if !policy_arguments_ok(&call.arguments_json) {
                return Ok(ArmorVerdict::SoftDeny("policy denies arguments".to_owned()));
            }
        }
        Ok(ArmorVerdict::Allow)
    }
}

fn policy_arguments_ok(arguments_json: &str) -> bool {
    let Ok(value) = serde_json::from_str::<Value>(arguments_json) else {
        return false;
    };
    let Some(map) = value.as_object() else {
        return false;
    };
    let int_in_range = |key: &str| {
        map.get(key)
            .and_then(Value::as_i64)
            .is_some_and(|v| (-1000..=1000).contains(&v))
    };
    let tag_ok = map
        .get("tag")
        .and_then(Value::as_str)
        .is_some_and(|tag| tag.starts_with("synthetic-"));
    int_in_range("a") && int_in_range("b") && tag_ok
}

impl ArmorGuard for FixedPolicyGuard {
    fn preflight_tool_calls(
        &self,
        job: &ArmorJob,
        _cancel: &ArmorCancel,
    ) -> Result<(), ArmorError> {
        self.trace.lock().expect("trace lock").push("preflight".to_owned());
        self.jobs.lock().expect("jobs lock").push(job.clone());
        Ok(())
    }

    fn inspect_tool_calls(&self, job: &ArmorJob) -> Result<ArmorVerdict, ArmorError> {
        self.trace.lock().expect("trace lock").push("inspect".to_owned());
        self.decide(job)
    }

    fn inspect_tool_calls_cancellable(
        &self,
        job: &ArmorJob,
        _deadline: Instant,
        _cancel: &ArmorCancel,
    ) -> Result<ArmorVerdict, ArmorError> {
        self.trace.lock().expect("trace lock").push("inspect".to_owned());
        self.decide(job)
    }

    fn is_available(&self) -> bool {
        true
    }

    fn supports_prefix_cache(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------- tokenizer

fn temp_root(label: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "f01-{label}-{}",
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&root).expect("create scratch root");
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).expect("0700 root");
    root
}

/// Synthetic byte-level BPE tokenizer: 256 byte tokens, no merges, so any UTF-8
/// text round-trips exactly and deterministically. NOT the published tokenizer.
fn write_synthetic_tokenizer(dir: &Path) -> PathBuf {
    let mut bytes: Vec<u32> = (33u32..=126).chain(161..=172).chain(174..=255).collect();
    let mut chars: Vec<u32> = bytes.clone();
    let mut next = 0u32;
    for byte in 0u32..=255 {
        if !bytes.contains(&byte) {
            bytes.push(byte);
            chars.push(256 + next);
            next += 1;
        }
    }
    let mut vocab = serde_json::Map::new();
    for (index, code) in chars.iter().enumerate() {
        let key = char::from_u32(*code).expect("char").to_string();
        vocab.insert(key, Value::from(index as u64));
    }
    let doc = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "vocab": Value::Object(vocab),
            "merges": []
        }
    });
    let path = dir.join("synthetic-tokenizer.json");
    std::fs::write(&path, serde_json::to_vec(&doc).expect("tokenizer json")).expect("write");
    path
}

// ---------------------------------------------------------------- transport

struct MemListener {
    rx: tokio::sync::mpsc::Receiver<tokio::io::DuplexStream>,
}

impl axum::serve::Listener for MemListener {
    type Io = tokio::io::DuplexStream;
    type Addr = std::net::SocketAddr;

    fn accept(&mut self) -> impl std::future::Future<Output = (Self::Io, Self::Addr)> + Send {
        async move {
            let io = self.rx.recv().await.expect("in-memory connection");
            (io, std::net::SocketAddr::from(([127, 0, 0, 1], 0)))
        }
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        Ok(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))
    }
}

struct Reply {
    status: u16,
    headers: Vec<(String, String)>,
    body: String,
}

impl Reply {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or(Value::Null)
    }

    fn header(&self, name: &str) -> Option<String> {
        self.headers
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.clone())
    }

    fn error_message(&self) -> String {
        self.json()["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    }

    fn error_type(&self) -> String {
        self.json()["error"]["type"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn dechunk(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut rest = bytes;
    loop {
        let Some(pos) = find(rest, b"\r\n") else {
            out.extend_from_slice(rest);
            break;
        };
        let size_text = String::from_utf8_lossy(&rest[..pos]).to_string();
        let size_text = size_text.split(';').next().unwrap_or("").trim().to_owned();
        let Ok(size) = usize::from_str_radix(&size_text, 16) else {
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

fn parse_reply(raw: &[u8]) -> Reply {
    let Some(split) = find(raw, b"\r\n\r\n") else {
        return Reply {
            status: 0,
            headers: Vec::new(),
            body: String::from_utf8_lossy(raw).to_string(),
        };
    };
    let head = String::from_utf8_lossy(&raw[..split]).to_string();
    let payload = &raw[split + 4..];
    let mut lines = head.split("\r\n");
    let status = lines
        .next()
        .unwrap_or_default()
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse::<u16>().ok())
        .unwrap_or(0);
    let mut headers = Vec::new();
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            headers.push((name.trim().to_ascii_lowercase(), value.trim().to_owned()));
        }
    }
    let chunked = headers.iter().any(|(name, value)| {
        name == "transfer-encoding" && value.to_ascii_lowercase().contains("chunked")
    });
    let body = if chunked {
        String::from_utf8_lossy(&dechunk(payload)).to_string()
    } else {
        String::from_utf8_lossy(payload).to_string()
    };
    Reply {
        status,
        headers,
        body,
    }
}

fn sse_data(body: &str) -> Vec<String> {
    let mut out = Vec::new();
    for frame in body.split("\n\n") {
        for line in frame.lines() {
            if let Some(rest) = line.strip_prefix("data:") {
                out.push(rest.trim().to_owned());
            }
        }
    }
    out
}

#[derive(Default, Debug, Clone)]
struct AssembledCall {
    id: String,
    name: String,
    arguments: String,
    arg_frames: usize,
}

fn assemble_tool_calls(frames: &[String]) -> Vec<AssembledCall> {
    let mut calls: Vec<AssembledCall> = Vec::new();
    for frame in frames {
        let Ok(value) = serde_json::from_str::<Value>(frame) else {
            continue;
        };
        let Some(entries) = value["choices"][0]["delta"]["tool_calls"].as_array() else {
            continue;
        };
        for entry in entries {
            let index = entry["index"].as_u64().unwrap_or(0) as usize;
            while calls.len() <= index {
                calls.push(AssembledCall::default());
            }
            let call = &mut calls[index];
            if let Some(id) = entry["id"].as_str() {
                call.id = id.to_owned();
            }
            if let Some(name) = entry["function"]["name"].as_str() {
                call.name = name.to_owned();
            }
            if let Some(args) = entry["function"]["arguments"].as_str() {
                if !args.is_empty() {
                    call.arguments.push_str(args);
                    call.arg_frames += 1;
                }
            }
        }
    }
    calls
}

// ---------------------------------------------------------------- harness

struct Harness {
    tx: tokio::sync::mpsc::Sender<tokio::io::DuplexStream>,
    server: tokio::task::JoinHandle<()>,
    keys: Arc<KeyStore>,
    backend: Arc<MockBackend>,
    model: String,
}

impl Harness {
    fn spawn(reply: &str, armor: Arc<dyn ArmorGuard>) -> Self {
        let root = temp_root("app");
        let tokenizer_path = write_synthetic_tokenizer(&root);
        let tokenizer = Arc::new(HfTokenizer::from_file(&tokenizer_path).expect("tokenizer"));
        let keys = Arc::new(
            KeyStore::open(root.join("keys.db"), root.join("pepper.key"), None).expect("keys"),
        );
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(512 * 1024 * 1024, 2_000_000, 1_000_000).expect("budget"),
        ));
        let backend = Arc::new(MockBackend::with_reply(reply));
        let scheduler = Arc::new(Scheduler::new(
            keys.clone(),
            budget.clone(),
            backend.clone(),
            SchedulerConfig {
                tokenizer_fingerprint: tokenizer.hash(),
                ..SchedulerConfig::default()
            },
        ));
        let config = AppConfig::default();
        let model = config.served_model.clone();
        let state = AppState {
            keys: keys.clone(),
            cache: Arc::new(Mutex::new(PrefixCache::new(budget))),
            coalescer: Arc::new(PrefixCoalescer::new()),
            scheduler,
            armor,
            audio: Arc::new(UnavailableAudio),
            metrics: Arc::new(Metrics::new()),
            tokenizer,
            config,
        };
        let (tx, rx) = tokio::sync::mpsc::channel(4);
        let router = build_router(state);
        let server = tokio::spawn(async move {
            let _ = axum::serve(MemListener { rx }, router.into_make_service()).await;
        });
        Self {
            tx,
            server,
            keys,
            backend,
            model,
        }
    }

    fn key(&self, armor_default: bool) -> (u32, String) {
        let created = self.keys.add_key(None, armor_default, false).expect("add key");
        (created.info.user_id, created.raw_key)
    }

    async fn post(
        &self,
        path: &str,
        key: Option<&str>,
        extra: &[(&str, &str)],
        body: &str,
    ) -> Reply {
        let (mut client, server_io) = tokio::io::duplex(256 * 1024);
        self.tx.send(server_io).await.expect("queue connection");
        let mut head = format!(
            "POST {path} HTTP/1.1\r\nhost: f01.invalid\r\nconnection: close\r\ncontent-type: application/json\r\n"
        );
        if let Some(key) = key {
            head.push_str(&format!("authorization: Bearer {key}\r\n"));
        }
        for (name, value) in extra {
            head.push_str(&format!("{name}: {value}\r\n"));
        }
        head.push_str(&format!("content-length: {}\r\n\r\n", body.len()));
        let mut raw = Vec::new();
        let io = async {
            client.write_all(head.as_bytes()).await.expect("write head");
            client.write_all(body.as_bytes()).await.expect("write body");
            client.flush().await.expect("flush");
            client.read_to_end(&mut raw).await.expect("read response");
        };
        if tokio::time::timeout(Duration::from_secs(30), io).await.is_err() {
            return Reply {
                status: 0,
                headers: Vec::new(),
                body: "timeout waiting for response".to_owned(),
            };
        }
        parse_reply(&raw)
    }

    async fn chat(
        &self,
        key: &str,
        extra: &[(&str, &str)],
        body: &str,
    ) -> Reply {
        self.post("/v1/chat/completions", Some(key), extra, body).await
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        self.server.abort();
    }
}

fn cached_tokens(reply: &Reply) -> u64 {
    reply.json()["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(0)
}

fn prompt_tokens(reply: &Reply) -> u64 {
    reply.json()["usage"]["prompt_tokens"].as_u64().unwrap_or(0)
}

fn halo_cache_hit(reply: &Reply) -> u64 {
    reply.json()["halomesh"]["cache_hit_tokens"].as_u64().unwrap_or(0)
}

// ---------------------------------------------------------------- tests

#[test]
fn synthetic_tokenizer_roundtrips_arbitrary_text() {
    let root = temp_root("tok");
    let path = write_synthetic_tokenizer(&root);
    let tokenizer = HfTokenizer::from_file(&path).expect("load synthetic tokenizer");
    let samples = [
        USER_TURN,
        OTHER_TURN,
        TAG,
        &allowed_reply(),
        "<｜begin▁of▁sentence｜>",
    ];
    for text in samples {
        let ids = tokenizer.encode(text).expect("encode");
        assert!(!ids.is_empty(), "empty encode for {text:?}");
        assert_eq!(tokenizer.decode(&ids).expect("decode"), text, "roundtrip {text:?}");
        assert_eq!(ids.len(), text.len(), "one token per UTF-8 byte for {text:?}");
    }
    assert_eq!(
        tokenizer.encode(USER_TURN).expect("encode"),
        tokenizer.encode(USER_TURN).expect("encode"),
        "encode must be deterministic"
    );
    eprintln!("EVIDENCE tokenizer=synthetic-byte-level-bpe samples={}", samples.len());
}

#[test]
fn delta_opens_no_socket() {
    let source = include_str!("f01_tool_protocol.rs");
    let forbidden = [
        ["Tcp", "Listener"].concat(),
        ["Unix", "Listener"].concat(),
        ["Tcp", "Stream"].concat(),
        [".", "bind", "("].concat(),
    ];
    for token in forbidden {
        assert!(
            !source.contains(&token),
            "delta must not open a socket or listener: found {token}"
        );
    }
    eprintln!("EVIDENCE source-scan transport=in-memory-duplex listener_tokens=0");
}

#[test]
fn verified_scalar_guards_match_observed_contract() {
    assert_eq!(halomesh_core::armor_decision(7, 7, true, false), 2);
    assert_eq!(halomesh_core::armor_decision(7, 8, true, false), 0);
    assert_eq!(halomesh_core::armor_decision(7, 7, true, true), 1);
    assert_eq!(halomesh_core::armor_decision(7, 7, false, false), 1);
    assert_eq!(halomesh_core::armor_final_decision(2, true, 0, 0), 1);
    assert_eq!(halomesh_core::armor_final_decision(2, true, 1, 0), 0);
    assert_eq!(halomesh_core::armor_final_decision(2, true, 1, 1), 2);
    assert_eq!(halomesh_core::armor_final_decision(2, false, 1, 1), 1);
    assert_eq!(halomesh_core::armor_final_decision(1, true, 1, 0), 1);
    assert_eq!(halomesh_core::armor_final_decision(0, true, 0, 0), 0);
    assert!(halomesh_core::prefix_match_allowed(7, 7, 9, 9, true, true));
    assert!(!halomesh_core::prefix_match_allowed(7, 8, 9, 9, true, true));
    assert!(!halomesh_core::prefix_match_allowed(7, 7, 9, 9, false, true));
    assert!(!halomesh_core::prefix_match_allowed(7, 7, 9, 9, true, false));
    assert!(halomesh_core::cache_entry_admit(
        7, 7, 9, 9, true, true, true, true, false, false
    ));
    assert!(!halomesh_core::cache_entry_admit(
        7, 7, 9, 9, true, true, true, true, true, false
    ));
    assert!(!halomesh_core::cache_entry_admit(
        7, 7, 9, 9, true, true, true, true, false, true
    ));
    let page = halomesh_core::page_id_make(7, 3);
    assert_eq!(halomesh_core::page_id_owner(page), 7);
    assert!(halomesh_core::page_access_allowed(7, page, 7, 9, 9, true, true));
    assert!(!halomesh_core::page_access_allowed(
        7,
        halomesh_core::page_id_make(8, 3),
        7,
        9,
        9,
        true,
        true
    ));
    assert!(halomesh_core::purge_fence_blocks(true, false));
    assert!(!halomesh_core::purge_reclaim_complete(0, 1, 0));
    eprintln!("EVIDENCE verified-predicates=checked armor/caches/prefix/page");
}

#[tokio::test]
async fn guard_denial_blocks_the_tool_call_and_leaks_nothing() {
    let guard = FixedPolicyGuard::new(GuardMode::Enforce, &[ALLOWED_TOOL]);
    let app = Harness::spawn(&denied_reply(), guard.clone());
    let (_user, key) = app.key(true);
    let body = chat_body(&app.model, false, user_messages(USER_TURN));
    let reply = app.chat(&key, &[], &body).await;

    assert_eq!(reply.status, 403, "body={}", reply.body);
    assert_eq!(reply.error_type(), "armor_denied");
    assert!(reply.error_message().contains("Tool Armor denied"));
    assert!(!reply.body.contains("tool_calls"), "denial leaked tool_calls");
    assert!(!reply.body.contains(TAG), "denial leaked arguments");
    assert_eq!(app.backend.call_count(), 1, "guard must run after generation");
    assert_eq!(guard.trace(), vec!["preflight".to_owned(), "inspect".to_owned()]);
    let jobs = guard.jobs();
    assert_eq!(jobs.len(), 1);
    assert_eq!(jobs[0].calls.len(), 1);
    assert_eq!(jobs[0].calls[0].name, DENIED_TOOL);
    assert_eq!(jobs[0].calls[0].arguments_json, EXPECTED_ARGS);
    assert_eq!(jobs[0].d1_attention, "set");
    assert!(jobs[0].user_prompt.contains(USER_TURN));
    eprintln!(
        "EVIDENCE denial status={} type={} guard_calls={} backend_calls={}",
        reply.status,
        reply.error_type(),
        jobs.len(),
        app.backend.call_count()
    );
}

#[tokio::test]
async fn guard_pass_emits_the_tool_call_with_result_roles() {
    let guard = FixedPolicyGuard::new(GuardMode::Enforce, &[ALLOWED_TOOL]);
    let app = Harness::spawn(&allowed_reply(), guard.clone());
    let (user, key) = app.key(true);
    let body = chat_body(&app.model, false, user_messages(USER_TURN));
    let reply = app.chat(&key, &[], &body).await;

    assert_eq!(reply.status, 200, "body={}", reply.body);
    let value = reply.json();
    let choice = &value["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["role"], "assistant");
    assert!(choice["message"]["content"].is_null());
    let call = &choice["message"]["tool_calls"][0];
    assert_eq!(call["type"], "function");
    assert_eq!(call["function"]["name"], ALLOWED_TOOL);
    assert_eq!(call["function"]["arguments"], EXPECTED_ARGS);
    assert!(call["id"].as_str().is_some_and(|id| id.starts_with("call_")));
    assert_eq!(value["halomesh"]["armor_decision"], 2);
    assert_eq!(value["halomesh"]["armor_opt_out"], false);
    assert_eq!(cached_tokens(&reply), 0, "first request must be a cache miss");
    assert_eq!(halo_cache_hit(&reply), 0);
    assert_eq!(guard.jobs().len(), 1);
    assert_eq!(guard.jobs()[0].user_id, user);
    assert_eq!(synth_add(EXPECTED_ARGS), 5, "pure tool function");
    let request = app.backend.last_call().expect("recorded request");
    assert!(request.prefix.is_none(), "baseline must not attach a prefix");
    assert_eq!(request.armor_enabled, true);
    eprintln!(
        "EVIDENCE pass status={} finish={} args={} prompt_tokens={} sum={}",
        reply.status,
        choice["finish_reason"],
        call["function"]["arguments"],
        prompt_tokens(&reply),
        synth_add(EXPECTED_ARGS)
    );
}

#[tokio::test]
async fn streamed_chunks_assemble_to_the_same_tool_call() {
    let guard = FixedPolicyGuard::new(GuardMode::Enforce, &[ALLOWED_TOOL]);
    let app = Harness::spawn(&allowed_reply(), guard.clone());
    let (_user, key) = app.key(true);
    let body = chat_body(&app.model, true, user_messages(USER_TURN));
    let reply = app.chat(&key, &[], &body).await;

    assert_eq!(reply.status, 200, "body={}", reply.body);
    assert!(
        allowed_reply().len() > TOKEN_TEXT_CAP,
        "reply must span several transport chunks"
    );
    assert_eq!(
        reply.header("content-type").as_deref(),
        Some("text/event-stream; charset=utf-8")
    );
    let frames = sse_data(&reply.body);
    assert!(frames.iter().any(|frame| frame == "[DONE]"), "missing [DONE]");
    let calls = assemble_tool_calls(&frames);
    assert_eq!(calls.len(), 1, "frames={frames:?}");
    assert_eq!(calls[0].name, ALLOWED_TOOL);
    assert_eq!(calls[0].arguments, EXPECTED_ARGS);
    assert!(
        calls[0].arg_frames >= 2,
        "expected multi-frame argument assembly, got {}",
        calls[0].arg_frames
    );
    assert!(calls[0].id.starts_with("call_"));
    let finish = frames
        .iter()
        .filter_map(|frame| serde_json::from_str::<Value>(frame).ok())
        .find_map(|value| {
            value["choices"][0]["finish_reason"]
                .as_str()
                .map(|reason| reason.to_owned())
        })
        .expect("finish chunk");
    assert_eq!(finish, "tool_calls");
    assert!(
        !frames.iter().any(|frame| frame.contains("\"error\"")),
        "unexpected error frame"
    );
    eprintln!(
        "EVIDENCE stream frames={} arg_frames={} args={}",
        frames.len(),
        calls[0].arg_frames,
        calls[0].arguments
    );
}

#[tokio::test]
async fn streamed_denial_suppresses_tool_call_frames() {
    let guard = FixedPolicyGuard::new(GuardMode::Enforce, &[ALLOWED_TOOL]);
    let app = Harness::spawn(&denied_reply(), guard.clone());
    let (_user, key) = app.key(true);
    let body = chat_body(&app.model, true, user_messages(USER_TURN));
    let reply = app.chat(&key, &[], &body).await;

    assert_eq!(reply.status, 200, "stream status");
    let frames = sse_data(&reply.body);
    assert!(
        !frames.iter().any(|frame| frame.contains("tool_calls")),
        "denied stream leaked tool_calls: {frames:?}"
    );
    assert!(!reply.body.contains(TAG), "denied stream leaked arguments");
    let error_frame = frames
        .iter()
        .filter_map(|frame| serde_json::from_str::<Value>(frame).ok())
        .find(|value| value["error"]["type"] == "armor_denied")
        .expect("armor_denied error frame");
    assert_eq!(error_frame["error"]["code"], 403);
    eprintln!(
        "EVIDENCE stream-denial frames={} error={}",
        frames.len(),
        error_frame["error"]["type"]
    );
}

#[tokio::test]
async fn unavailable_and_failed_guards_fail_closed() {
    let app = Harness::spawn(&allowed_reply(), Arc::new(UnavailableArmor));
    let (_user, key) = app.key(true);
    let body = chat_body(&app.model, false, user_messages(USER_TURN));
    let unavailable = app.chat(&key, &[], &body).await;
    assert_eq!(unavailable.status, 503, "body={}", unavailable.body);
    assert_eq!(unavailable.error_type(), "service_unavailable");
    assert!(unavailable.error_message().contains("no CPU Tool Armor worker"));
    assert!(!unavailable.body.contains("tool_calls"));

    let failing = FixedPolicyGuard::new(GuardMode::FailWorker, &[ALLOWED_TOOL]);
    let app2 = Harness::spawn(&allowed_reply(), failing.clone());
    let (_user2, key2) = app2.key(true);
    let body2 = chat_body(&app2.model, false, user_messages(USER_TURN));
    let failed = app2.chat(&key2, &[], &body2).await;
    assert_eq!(failed.status, 503, "body={}", failed.body);
    assert_eq!(failed.error_type(), "service_unavailable");
    assert!(failed.error_message().contains("failed closed"));
    assert!(!failed.body.contains("tool_calls"));
    assert_eq!(failing.trace(), vec!["preflight".to_owned(), "inspect".to_owned()]);
    eprintln!(
        "EVIDENCE fail-closed unavailable={} worker_failure={}",
        unavailable.status, failed.status
    );
}

#[tokio::test]
async fn unapproved_tool_and_tool_choice_violations_are_refused_before_armor() {
    let guard = FixedPolicyGuard::new(GuardMode::Enforce, &[ALLOWED_TOOL]);
    let app = Harness::spawn(&undeclared_reply(), guard.clone());
    let (_user, key) = app.key(true);
    let body = chat_body(&app.model, false, user_messages(USER_TURN));
    let unknown = app.chat(&key, &[], &body).await;
    assert_eq!(unknown.status, 500, "body={}", unknown.body);
    assert!(unknown.error_message().contains("model emitted unknown tool"));
    assert!(guard.jobs().is_empty(), "armor must not run for a refused call");
    assert!(guard.trace().is_empty());

    let guard2 = FixedPolicyGuard::new(GuardMode::Enforce, &[ALLOWED_TOOL]);
    let app2 = Harness::spawn(&allowed_reply(), guard2.clone());
    let (_user2, key2) = app2.key(true);
    let mut value: Value = serde_json::from_str(&chat_body(&app2.model, false, user_messages(USER_TURN)))
        .expect("body json");
    value["tool_choice"] = json!({"type": "function", "function": {"name": DENIED_TOOL}});
    let forced = app2.chat(&key2, &[], &value.to_string()).await;
    assert_eq!(forced.status, 500, "body={}", forced.body);
    assert!(forced.error_message().contains("outside the named tool_choice"));
    assert!(guard2.jobs().is_empty(), "armor must not run for a refused call");
    eprintln!(
        "EVIDENCE unapproved-tool={} tool-choice={} armor_jobs={}",
        unknown.status,
        forced.status,
        guard.jobs().len() + guard2.jobs().len()
    );
}

#[tokio::test]
async fn result_roles_and_tool_resumption() {
    let guard = FixedPolicyGuard::new(GuardMode::Enforce, &[ALLOWED_TOOL]);
    let app = Harness::spawn(&allowed_reply(), guard.clone());
    let (_user, key) = app.key(true);

    let first_body = chat_body(&app.model, false, user_messages(USER_TURN));
    let first = app.chat(&key, &[], &first_body).await;
    assert_eq!(first.status, 200, "body={}", first.body);
    let first_json = first.json();
    let call_id = first_json["choices"][0]["message"]["tool_calls"][0]["id"]
        .as_str()
        .expect("call id")
        .to_owned();
    let result_text = synth_add(EXPECTED_ARGS).to_string();

    let resumed_messages = json!([
        {"role": "user", "content": USER_TURN},
        {"role": "assistant", "content": null, "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {"name": ALLOWED_TOOL, "arguments": EXPECTED_ARGS}
        }]},
        {"role": "tool", "tool_call_id": call_id, "content": result_text}
    ]);
    let second_body = chat_body(&app.model, false, resumed_messages);
    let second = app.chat(&key, &[], &second_body).await;
    assert_eq!(second.status, 200, "body={}", second.body);
    assert!(
        prompt_tokens(&second) > prompt_tokens(&first),
        "resumed prompt must grow: {} vs {}",
        prompt_tokens(&second),
        prompt_tokens(&first)
    );
    assert!(
        cached_tokens(&second) > 0,
        "resumed turn should reuse the cached prompt prefix"
    );
    let jobs = guard.jobs();
    assert_eq!(jobs.len(), 2, "guard must see both turns");
    assert!(
        jobs[1].user_prompt.contains(USER_TURN),
        "authority must carry the user turn"
    );
    assert!(
        !jobs[1].user_prompt.contains(&result_text),
        "authority must exclude untrusted tool text: {}",
        jobs[1].user_prompt
    );
    assert!(!jobs[1].user_prompt.contains(EXPECTED_ARGS));

    let missing_id = json!([
        {"role": "user", "content": USER_TURN},
        {"role": "tool", "content": result_text}
    ]);
    let bad_id = app
        .chat(&key, &[], &chat_body(&app.model, false, missing_id))
        .await;
    assert_eq!(bad_id.status, 400, "body={}", bad_id.body);
    assert!(bad_id.error_message().contains("tool messages require tool_call_id"));

    let bad_role = json!([{"role": "function", "content": "x"}]);
    let role = app
        .chat(&key, &[], &chat_body(&app.model, false, bad_role))
        .await;
    assert_eq!(role.status, 400, "body={}", role.body);
    assert!(role.error_message().contains("unsupported role: function"));

    eprintln!(
        "EVIDENCE resumption prompt1={} prompt2={} cached2={} authority_excludes_tool_text=true roles=checked",
        prompt_tokens(&first),
        prompt_tokens(&second),
        cached_tokens(&second)
    );
}

#[tokio::test]
async fn prefix_cache_baseline_miss_then_cached_return_and_isolation() {
    let guard = FixedPolicyGuard::new(GuardMode::Enforce, &[ALLOWED_TOOL]);
    let app = Harness::spawn(&allowed_reply(), guard.clone());
    let (user_a, key_a) = app.key(true);
    let (user_b, key_b) = app.key(true);
    let body = chat_body(&app.model, false, user_messages(USER_TURN));

    let first = app.chat(&key_a, &[], &body).await;
    assert_eq!(first.status, 200, "body={}", first.body);
    assert_eq!(cached_tokens(&first), 0, "baseline must miss");
    assert!(app.backend.last_call().expect("call").prefix.is_none());
    assert!(first.header("x-halomesh-prefix-first-diff-page").is_some());

    let second = app.chat(&key_a, &[], &body).await;
    assert_eq!(second.status, 200, "body={}", second.body);
    let cached = cached_tokens(&second);
    let total = prompt_tokens(&second);
    assert!(cached > 0, "identical repeat must hit the cache");
    assert_eq!(
        cached % PAGE_TOKENS as u64,
        0,
        "cached prefix must be 128-token page aligned: {cached}"
    );
    assert_eq!(
        cached,
        (total / PAGE_TOKENS as u64) * PAGE_TOKENS as u64,
        "cached prefix must be the largest page-aligned prefix: {cached}/{total}"
    );
    assert_eq!(halo_cache_hit(&second), cached);
    let attach = app
        .backend
        .last_call()
        .expect("call")
        .prefix
        .expect("cached prefix attach");
    assert_eq!(attach.matched_tokens as u64, cached);
    assert!(!attach.page_ids.is_empty());

    let other_user = app.chat(&key_b, &[], &body).await;
    assert_eq!(other_user.status, 200, "body={}", other_user.body);
    assert_eq!(
        cached_tokens(&other_user),
        0,
        "user {user_b} must not hit user {user_a} prefix"
    );
    assert!(app.backend.last_call().expect("call").prefix.is_none());

    let diverged = chat_body(&app.model, false, user_messages(OTHER_TURN));
    let miss = app.chat(&key_a, &[], &diverged).await;
    assert_eq!(miss.status, 200, "body={}", miss.body);
    assert_eq!(cached_tokens(&miss), 0, "diverged prompt must miss");

    eprintln!(
        "EVIDENCE prefix baseline_miss=0 repeat_cached={} cross_user=0 diverged=0 pages={}",
        cached_tokens(&second),
        attach.page_ids.len()
    );
}

#[tokio::test]
async fn cross_user_request_and_session_isolation() {
    let guard = FixedPolicyGuard::new(GuardMode::Enforce, &[ALLOWED_TOOL]);
    let app = Harness::spawn(&allowed_reply(), guard.clone());
    let (user_a, key_a) = app.key(true);
    let (user_b, key_b) = app.key(true);
    let body = chat_body(&app.model, false, user_messages(USER_TURN));
    let session_id = "0123456789abcdef0123456789abcdef";

    let mut cross: Value = serde_json::from_str(&body).expect("body json");
    cross["requested_user_id"] = json!(user_a);
    let denied = app.chat(&key_b, &[], &cross.to_string()).await;
    assert_eq!(denied.status, 403, "body={}", denied.body);
    assert_eq!(denied.error_type(), "permission_error");
    assert_eq!(app.backend.call_count(), 0, "cross-user request must not reach the engine");

    let a = app
        .chat(&key_a, &[(SESSION_HEADER, session_id)], &body)
        .await;
    assert_eq!(a.status, 200, "body={}", a.body);
    let session_a = app
        .backend
        .last_call()
        .expect("call")
        .session
        .expect("session request");
    assert_eq!(session_a.key.user_id, user_a);

    let b = app
        .chat(&key_b, &[(SESSION_HEADER, session_id)], &body)
        .await;
    assert_eq!(b.status, 200, "body={}", b.body);
    let session_b = app
        .backend
        .last_call()
        .expect("call")
        .session
        .expect("session request");
    assert_eq!(session_b.key.user_id, user_b);
    assert_ne!(session_a.key.user_id, session_b.key.user_id);

    let bad_id = app
        .chat(&key_a, &[(SESSION_HEADER, "not-a-session")], &body)
        .await;
    assert_eq!(bad_id.status, 400, "body={}", bad_id.body);
    let duplicate = app
        .chat(
            &key_a,
            &[(SESSION_HEADER, session_id), (SESSION_HEADER, session_id)],
            &body,
        )
        .await;
    assert_eq!(duplicate.status, 400, "body={}", duplicate.body);
    eprintln!(
        "EVIDENCE isolation cross_user_status={} session_user_a={} session_user_b={}",
        denied.status, session_a.key.user_id, session_b.key.user_id
    );
}

#[tokio::test]
async fn armor_opt_out_is_per_request_and_reported() {
    let guard = FixedPolicyGuard::new(GuardMode::Enforce, &[ALLOWED_TOOL]);
    let app = Harness::spawn(&allowed_reply(), guard.clone());
    let (_user, key) = app.key(true);
    let body = chat_body(&app.model, false, user_messages(USER_TURN));

    let opted_out = app
        .chat(&key, &[("x-halomesh-armor-opt-out", "true")], &body)
        .await;
    assert_eq!(opted_out.status, 200, "body={}", opted_out.body);
    assert_eq!(opted_out.json()["halomesh"]["armor_decision"], 1);
    assert_eq!(opted_out.json()["halomesh"]["armor_opt_out"], true);
    assert!(guard.jobs().is_empty(), "opt-out must skip the guard");

    let enforced = app.chat(&key, &[], &body).await;
    assert_eq!(enforced.status, 200, "body={}", enforced.body);
    assert_eq!(enforced.json()["halomesh"]["armor_decision"], 2);
    assert_eq!(guard.jobs().len(), 1, "opt-out must not mutate the key default");

    let conflicting = app
        .chat(
            &key,
            &[
                ("x-halomesh-armor-opt-out", "true"),
                ("x-halomesh-armor-opt-out", "false"),
            ],
            &body,
        )
        .await;
    assert_eq!(conflicting.status, 400, "body={}", conflicting.body);

    let off_key = app.key(false).1;
    let default_off = app.chat(&off_key, &[], &body).await;
    assert_eq!(default_off.status, 200, "body={}", default_off.body);
    assert_eq!(default_off.json()["halomesh"]["armor_decision"], 1);
    assert_eq!(guard.jobs().len(), 1, "key default off must skip the guard");
    eprintln!(
        "EVIDENCE opt-out decision={} enforced_decision={} guard_jobs={}",
        opted_out.json()["halomesh"]["armor_decision"],
        enforced.json()["halomesh"]["armor_decision"],
        guard.jobs().len()
    );
}

#[tokio::test]
async fn text_after_the_calls_block_is_surfaced_as_content() {
    let guard = FixedPolicyGuard::new(GuardMode::Enforce, &[ALLOWED_TOOL]);
    let reply_text = format!("{}trailing note\n", allowed_reply());
    let app = Harness::spawn(&reply_text, guard.clone());
    let (_user, key) = app.key(true);
    let body = chat_body(&app.model, false, user_messages(USER_TURN));
    let reply = app.chat(&key, &[], &body).await;

    assert_eq!(reply.status, 200, "body={}", reply.body);
    let choice = &reply.json()["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["content"], "trailing note\n");
    assert_eq!(
        choice["message"]["tool_calls"][0]["function"]["arguments"],
        EXPECTED_ARGS
    );
    eprintln!(
        "EVIDENCE post-block-text content={:?} finish={}",
        choice["message"]["content"], choice["finish_reason"]
    );
}

fn socket_inodes() -> Vec<u64> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir("/proc/self/fd") else {
        return out;
    };
    for entry in entries.filter_map(|entry| entry.ok()) {
        let Ok(target) = std::fs::read_link(entry.path()) else {
            continue;
        };
        let text = target.to_string_lossy().to_string();
        if let Some(rest) = text.strip_prefix("socket:[")
            && let Some(number) = rest.strip_suffix(']')
            && let Ok(inode) = number.parse::<u64>()
        {
            out.push(inode);
        }
    }
    out
}

fn listening_tcp_inodes() -> Vec<u64> {
    let mut out = Vec::new();
    for path in ["/proc/self/net/tcp", "/proc/self/net/tcp6"] {
        let Ok(text) = std::fs::read_to_string(path) else {
            continue;
        };
        for line in text.lines().skip(1) {
            let cols: Vec<&str> = line.split_whitespace().collect();
            if cols.len() >= 10
                && cols[3] == "0A"
                && let Ok(inode) = cols[9].parse::<u64>()
            {
                out.push(inode);
            }
        }
    }
    out
}

#[tokio::test]
async fn harness_opens_no_socket_and_holds_no_listener() {
    let before = socket_inodes().len();
    let guard = FixedPolicyGuard::new(GuardMode::Enforce, &[ALLOWED_TOOL]);
    let app = Harness::spawn(&allowed_reply(), guard.clone());
    let (_user, key) = app.key(true);
    let body = chat_body(&app.model, false, user_messages(USER_TURN));
    let reply = app.chat(&key, &[], &body).await;
    assert_eq!(reply.status, 200, "body={}", reply.body);
    let held = socket_inodes();
    assert_eq!(
        held.len(),
        before,
        "the harness plus one full request must not open a socket"
    );
    let listening = listening_tcp_inodes();
    let held_listeners = held
        .iter()
        .filter(|inode| listening.contains(inode))
        .count();
    assert_eq!(held_listeners, 0, "process must hold no listening socket");
    eprintln!(
        "EVIDENCE runtime inherited_socket_fds={before} after_request={} held_listening=0",
        held.len()
    );
}
