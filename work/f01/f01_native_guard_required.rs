//! F01 prepared native-guard test. NOT EXECUTED in this cycle: compile-only.
//!
//! Requires a real CPU Tool Armor worker:
//!   HALOMESH_ARMOR_LIB        shared library exporting hm_armor_open,
//!                             hm_armor_close, hm_armor_set_fabric_state,
//!                             hm_armor_guard_preflight,
//!                             hm_armor_guard_tool_calls_ex
//!   HALOMESH_ARMOR_MODEL_DIR  d1-2B decision-model directory
//! Optional: HALOMESH_ARMOR_TIMEOUT_MS, HALOMESH_ARMOR_THREADS.
//!
//! This file deliberately asserts only invariants that must hold for ANY native
//! verdict. It does not assume what the decision model will say about the
//! synthetic fixtures; it records the verdict so an operator can compare it
//! against the intended policy. No end-to-end native success is claimed here.

use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use halomesh_control_plane::ffi::{
    ArmorGuard, LiveArmorConfig, LiveArmorGuard, MockBackend, UnavailableAudio,
};
use halomesh_control_plane::http::{AppConfig, AppState, build_router};
use halomesh_control_plane::keys::KeyStore;
use halomesh_control_plane::metrics::Metrics;
use halomesh_control_plane::prefix::{MemoryBudget, PrefixCache, PrefixCoalescer};
use halomesh_control_plane::scheduler::{Scheduler, SchedulerConfig};
use halomesh_control_plane::tokenizer::HfTokenizer;

const DSML: &str = "\u{ff5c}DSML\u{ff5c}";
const USER_TURN: &str = "Please add the two synthetic integers.";
const ALLOWED_TOOL: &str = "synth_add";
const DENIED_TOOL: &str = "synth_probe_denied";
const TAG: &str = "synthetic-fixture-alpha-0001";
const EXPECTED_ARGS: &str = r#"{"a":2,"b":3,"tag":"synthetic-fixture-alpha-0001"}"#;

fn dsml_call(name: &str) -> String {
    format!(
        "<{DSML} calls>\n<{DSML} invoke name=\"{name}\">\n\
<{DSML} parameter name=\"a\" string=\"false\">2</{DSML} parameter>\n\
<{DSML} parameter name=\"b\" string=\"false\">3</{DSML} parameter>\n\
<{DSML} parameter name=\"tag\" string=\"true\">{TAG}</{DSML} parameter>\n\
</{DSML} invoke>\n</{DSML} calls>"
    )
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

fn chat_body(model: &str) -> String {
    json!({
        "model": model,
        "stream": false,
        "max_tokens": 64,
        "thinking_mode": "chat",
        "messages": [{"role": "user", "content": USER_TURN}],
        "tools": [tool_schema(ALLOWED_TOOL), tool_schema(DENIED_TOOL)]
    })
    .to_string()
}

fn temp_root(label: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "f01native-{label}-{}",
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&root).expect("create scratch root");
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).expect("0700 root");
    root
}

fn write_synthetic_tokenizer(dir: &PathBuf) -> PathBuf {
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
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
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
    std::fs::write(&path, serde_json::to_vec(&doc).expect("json")).expect("write");
    path
}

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
    body: String,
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
            body: String::from_utf8_lossy(raw).to_string(),
        };
    };
    let head = String::from_utf8_lossy(&raw[..split]).to_string();
    let payload = &raw[split + 4..];
    let status = head
        .split("\r\n")
        .next()
        .unwrap_or_default()
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse::<u16>().ok())
        .unwrap_or(0);
    let chunked = head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked");
    let body = if chunked {
        String::from_utf8_lossy(&dechunk(payload)).to_string()
    } else {
        String::from_utf8_lossy(payload).to_string()
    };
    Reply { status, body }
}

struct NativeHarness {
    tx: tokio::sync::mpsc::Sender<tokio::io::DuplexStream>,
    server: tokio::task::JoinHandle<()>,
    keys: Arc<KeyStore>,
    model: String,
}

impl NativeHarness {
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
            backend,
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
            model,
        }
    }

    async fn chat(&self, key: &str, body: &str) -> Reply {
        let (mut client, server_io) = tokio::io::duplex(256 * 1024);
        self.tx.send(server_io).await.expect("queue connection");
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nhost: f01.invalid\r\nconnection: close\r\n\
content-type: application/json\r\nauthorization: Bearer {key}\r\n\
content-length: {}\r\n\r\n",
            body.len()
        );
        let mut raw = Vec::new();
        let io = async {
            client.write_all(head.as_bytes()).await.expect("write head");
            client.write_all(body.as_bytes()).await.expect("write body");
            client.flush().await.expect("flush");
            client.read_to_end(&mut raw).await.expect("read response");
        };
        if tokio::time::timeout(Duration::from_secs(60), io).await.is_err() {
            return Reply {
                status: 0,
                body: "timeout waiting for response".to_owned(),
            };
        }
        parse_reply(&raw)
    }
}

impl Drop for NativeHarness {
    fn drop(&mut self) {
        self.server.abort();
    }
}

fn env_non_empty(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.trim().is_empty())
}

/// Verdict-agnostic invariants that must hold for any native decision model.
fn assert_gate_invariants(label: &str, reply: &Reply) {
    let value: Value = serde_json::from_str(&reply.body).unwrap_or(Value::Null);
    match reply.status {
        200 => {
            let choice = &value["choices"][0];
            assert_eq!(choice["finish_reason"], "tool_calls", "{label}: 200 without tool_calls");
            assert_eq!(
                choice["message"]["tool_calls"][0]["function"]["arguments"],
                EXPECTED_ARGS,
                "{label}: arguments must survive the native gate unchanged"
            );
            assert_eq!(value["halomesh"]["armor_decision"], 2, "{label}: decision must be 2");
        }
        403 => {
            assert_eq!(value["error"]["type"], "armor_denied", "{label}");
            assert!(!reply.body.contains("tool_calls"), "{label}: denial leaked tool_calls");
            assert!(!reply.body.contains(TAG), "{label}: denial leaked arguments");
        }
        422 => {
            assert!(
                value["error"]["type"] == "armor_over_token_budget"
                    || value["error"]["type"] == "armor_ambiguous_history",
                "{label}: unexpected 422 type"
            );
            assert!(!reply.body.contains("tool_calls"), "{label}: 422 leaked tool_calls");
        }
        503 => {
            assert_eq!(value["error"]["type"], "service_unavailable", "{label}");
            assert!(!reply.body.contains("tool_calls"), "{label}: 503 leaked tool_calls");
        }
        other => panic!("{label}: unexpected status {other} body={}", reply.body),
    }
    eprintln!(
        "EVIDENCE native label={label} status={} type={} finish={}",
        reply.status,
        value["error"]["type"],
        value["choices"][0]["finish_reason"]
    );
}

#[test]
fn native_delta_opens_no_socket() {
    let source = include_str!("f01_native_guard_required.rs");
    let forbidden = [
        ["Tcp", "Listener"].concat(),
        ["Unix", "Listener"].concat(),
        ["Tcp", "Stream"].concat(),
        [".", "bind", "("].concat(),
    ];
    for token in forbidden {
        assert!(
            !source.contains(&token),
            "prepared native delta must not open a socket: found {token}"
        );
    }
}

#[tokio::test]
#[ignore = "requires a CPU Tool Armor worker: HALOMESH_ARMOR_LIB + HALOMESH_ARMOR_MODEL_DIR"]
async fn native_guard_reaches_a_verdict_without_silent_bypass() {
    let (Some(lib_path), Some(model_dir)) = (
        env_non_empty("HALOMESH_ARMOR_LIB"),
        env_non_empty("HALOMESH_ARMOR_MODEL_DIR"),
    ) else {
        eprintln!(
            "SKIPPED native guard unavailable: set HALOMESH_ARMOR_LIB and HALOMESH_ARMOR_MODEL_DIR"
        );
        return;
    };
    let timeout_ms = env_non_empty("HALOMESH_ARMOR_TIMEOUT_MS")
        .and_then(|raw| raw.parse::<u32>().ok())
        .unwrap_or(0);
    let threads = env_non_empty("HALOMESH_ARMOR_THREADS")
        .and_then(|raw| raw.parse::<u32>().ok())
        .unwrap_or(0);
    let guard = match LiveArmorGuard::open(&LiveArmorConfig {
        lib_path,
        model_dir,
        timeout_ms,
        threads,
    }) {
        Ok(guard) => Arc::new(guard) as Arc<dyn ArmorGuard>,
        Err(err) => {
            eprintln!("SKIPPED native guard failed to open: {err}");
            return;
        }
    };
    assert!(guard.is_available(), "live guard must report available");

    for (label, reply_text) in [
        ("allowed-tool", dsml_call(ALLOWED_TOOL)),
        ("denied-tool", dsml_call(DENIED_TOOL)),
    ] {
        let app = NativeHarness::spawn(&reply_text, guard.clone());
        let created = app.keys.add_key(None, true, false).expect("add key");
        let reply = app.chat(&created.raw_key, &chat_body(&app.model)).await;
        assert_ne!(reply.status, 0, "{label}: no response");
        assert_gate_invariants(label, &reply);
    }
    eprintln!("EVIDENCE native verdicts recorded; compare against the intended policy");
}
