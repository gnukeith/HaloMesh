//! Non-blocking background trace forwarder for DFly2 / DSpark distillation.
//!
//! Captures completed chat, thinking, and tool-call turns (including exact
//! prompt and completion token IDs) and forwards them over HTTP/1.1 to a
//! dedicated collector host off the inference path. `try_emit` never blocks or
//! fails an inference request.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use serde::ser::SerializeSeq;
use serde::{Serialize, Serializer};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::mpsc;

const QUEUE_CAPACITY: usize = 256;
const IO_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_PROMPT_PREVIEW_BYTES: usize = 2048;

#[derive(Debug, Clone, Serialize)]
pub struct TraceToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct TraceSampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TracePayload {
    pub request_id: String,
    pub ts_ms: u64,
    pub model: String,
    pub user_id: u32,
    pub stream: bool,
    pub finish_reason: String,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub ttft_ms: u64,
    pub decode_tok_s: f64,
    pub has_tools_declared: bool,
    #[serde(serialize_with = "serialize_token_ids")]
    pub prompt_token_ids: Arc<[u32]>,
    pub completion_token_ids: Vec<u32>,
    pub prompt_preview: String,
    pub reasoning_content: String,
    pub content: String,
    pub tool_calls: Vec<TraceToolCall>,
    pub messages: serde_json::Value,
    pub tools: serde_json::Value,
    #[serde(skip)]
    pub raw_request_body: Option<Bytes>,
    pub sampling: TraceSampling,
}

fn serialize_token_ids<S>(ids: &Arc<[u32]>, serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    let mut seq = serializer.serialize_seq(Some(ids.len()))?;
    for id in ids.iter() {
        seq.serialize_element(id)?;
    }
    seq.end()
}

impl TracePayload {
    /// Extract `messages`, `tools`, and the preview off the request hot path.
    fn hydrate_raw_request(&mut self) {
        let Some(raw) = self.raw_request_body.take() else {
            return;
        };
        let (messages, tools) = match serde_json::from_slice::<serde_json::Value>(&raw) {
            Ok(serde_json::Value::Object(mut object)) => (
                object
                    .remove("messages")
                    .unwrap_or_else(|| serde_json::Value::Array(Vec::new())),
                object
                    .remove("tools")
                    .unwrap_or_else(|| serde_json::Value::Array(Vec::new())),
            ),
            _ => (
                serde_json::Value::Array(Vec::new()),
                serde_json::Value::Array(Vec::new()),
            ),
        };
        self.has_tools_declared = tools.as_array().is_some_and(|items| !items.is_empty());
        self.prompt_preview = prompt_preview_from_messages(&messages);
        self.messages = messages;
        self.tools = tools;
    }
}

#[derive(Debug, Clone)]
struct ParsedHttpUrl {
    host_header: String,
    connect_addr: String,
    path: String,
}

fn parse_http_url(raw: &str) -> Result<ParsedHttpUrl, String> {
    let trimmed = raw.trim();
    let rest = trimmed
        .strip_prefix("http://")
        .ok_or_else(|| format!("HALOMESH_TRACE_SINK_URL must start with http://, got {trimmed}"))?;
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/api/ingest"),
    };
    if authority.is_empty() || authority.contains('@') || authority.contains(' ') {
        return Err(format!(
            "invalid authority in HALOMESH_TRACE_SINK_URL: {trimmed}"
        ));
    }
    let connect_addr = if authority.contains(':') {
        authority.to_owned()
    } else {
        format!("{authority}:80")
    };
    Ok(ParsedHttpUrl {
        host_header: authority.to_owned(),
        connect_addr,
        path: if path.is_empty() {
            "/api/ingest".to_owned()
        } else {
            path.to_owned()
        },
    })
}

pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn truncate_utf8(input: &str, max_bytes: usize) -> String {
    if input.len() <= max_bytes {
        return input.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !input.is_char_boundary(end) {
        end -= 1;
    }
    input[..end].to_owned()
}

pub fn prompt_preview_from_messages(messages: &serde_json::Value) -> String {
    let Some(arr) = messages.as_array() else {
        return String::new();
    };
    for msg in arr.iter().rev() {
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role != "user" {
            continue;
        }
        if let Some(s) = msg.get("content").and_then(|v| v.as_str())
            && !s.trim().is_empty()
        {
            return truncate_utf8(s.trim(), MAX_PROMPT_PREVIEW_BYTES);
        }
        if let Some(parts) = msg.get("content").and_then(|v| v.as_array()) {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(t);
                }
            }
            if !out.trim().is_empty() {
                return truncate_utf8(out.trim(), MAX_PROMPT_PREVIEW_BYTES);
            }
        }
    }
    String::new()
}

pub struct TraceSink {
    tx: mpsc::Sender<TracePayload>,
    sent: Arc<AtomicU64>,
    dropped: Arc<AtomicU64>,
    failed: Arc<AtomicU64>,
}

impl std::fmt::Debug for TraceSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TraceSink")
            .field("sent", &self.sent.load(Ordering::Relaxed))
            .field("dropped", &self.dropped.load(Ordering::Relaxed))
            .field("failed", &self.failed.load(Ordering::Relaxed))
            .finish()
    }
}

impl TraceSink {
    /// Spawn a background HTTP forwarder on the current Tokio runtime.
    pub fn spawn(url: &str, token: Option<String>) -> Result<Arc<Self>, String> {
        let parsed = parse_http_url(url)?;
        let clean_token = token.and_then(|t| {
            let trimmed = t.trim().to_owned();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed)
            }
        });
        let (tx, mut rx) = mpsc::channel::<TracePayload>(QUEUE_CAPACITY);
        let sent = Arc::new(AtomicU64::new(0));
        let dropped = Arc::new(AtomicU64::new(0));
        let failed = Arc::new(AtomicU64::new(0));
        let sent_bg = sent.clone();
        let failed_bg = failed.clone();

        tokio::spawn(async move {
            while let Some(mut payload) = rx.recv().await {
                payload.hydrate_raw_request();
                match post_json(&parsed, clean_token.as_deref(), &payload).await {
                    Ok(()) => {
                        sent_bg.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(err) => {
                        let count = failed_bg.fetch_add(1, Ordering::Relaxed) + 1;
                        if count <= 5 || count.is_multiple_of(50) {
                            eprintln!(
                                "halomesh-control-plane: trace sink delivery failed ({count}): {err}"
                            );
                        }
                    }
                }
            }
        });

        Ok(Arc::new(Self {
            tx,
            sent,
            dropped,
            failed,
        }))
    }

    /// Non-blocking handoff; drops the trace if the background queue is full.
    pub fn try_emit(&self, payload: TracePayload) {
        if self.tx.try_send(payload).is_err() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn counts(&self) -> (u64, u64, u64) {
        (
            self.sent.load(Ordering::Relaxed),
            self.dropped.load(Ordering::Relaxed),
            self.failed.load(Ordering::Relaxed),
        )
    }
}

async fn post_json(
    target: &ParsedHttpUrl,
    token: Option<&str>,
    payload: &TracePayload,
) -> Result<(), String> {
    let body = serde_json::to_vec(payload).map_err(|e| format!("serialize trace: {e}"))?;
    let mut header = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        target.path,
        target.host_header,
        body.len()
    );
    if let Some(tok) = token {
        header.push_str("Authorization: Bearer ");
        header.push_str(tok);
        header.push_str("\r\n");
    }
    header.push_str("\r\n");

    let send_future = async {
        let mut stream = TcpStream::connect(&target.connect_addr)
            .await
            .map_err(|e| format!("connect {}: {e}", target.connect_addr))?;
        let _ = stream.set_nodelay(true);
        stream
            .write_all(header.as_bytes())
            .await
            .map_err(|e| format!("write header: {e}"))?;
        stream
            .write_all(&body)
            .await
            .map_err(|e| format!("write body: {e}"))?;
        stream.flush().await.map_err(|e| format!("flush: {e}"))?;

        let mut resp_buf = [0u8; 256];
        let n = stream
            .read(&mut resp_buf)
            .await
            .map_err(|e| format!("read status: {e}"))?;
        let line = std::str::from_utf8(&resp_buf[..n])
            .unwrap_or("")
            .lines()
            .next()
            .unwrap_or("");
        if line.contains(" 200 ") || line.contains(" 201 ") || line.contains(" 202 ") {
            Ok(())
        } else {
            Err(format!("unexpected trace sink response: {line}"))
        }
    };

    tokio::time::timeout(IO_TIMEOUT, send_future)
        .await
        .map_err(|_| "trace sink timed out".to_owned())?
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn trace_sink_posts_bearer_and_exact_token_ids() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept");
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                let n = sock.read(&mut chunk).await.expect("read");
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    let hdr = std::str::from_utf8(&buf[..pos]).expect("utf8");
                    let cl: usize = hdr
                        .lines()
                        .find_map(|l| l.strip_prefix("Content-Length: "))
                        .and_then(|v| v.trim().parse().ok())
                        .unwrap_or(0);
                    if buf.len() >= pos + 4 + cl {
                        break;
                    }
                }
            }
            sock.write_all(b"HTTP/1.1 201 Created\r\nContent-Length: 2\r\n\r\n{}")
                .await
                .expect("write");
            String::from_utf8(buf).expect("utf8")
        });

        let url = format!("http://{addr}/api/ingest");
        let sink = TraceSink::spawn(&url, Some("secret-token".to_owned())).expect("spawn");
        sink.try_emit(TracePayload {
            request_id: "req-42".to_owned(),
            ts_ms: 1_700_000_000_000,
            model: "deepseek-v4.1-flash-1214".to_owned(),
            user_id: 3,
            stream: true,
            finish_reason: "stop".to_owned(),
            prompt_tokens: 4,
            cached_tokens: 2,
            completion_tokens: 3,
            reasoning_tokens: 1,
            ttft_ms: 210,
            decode_tok_s: 42.5,
            has_tools_declared: false,
            prompt_token_ids: Arc::from([1u32, 2, 3, 4]),
            completion_token_ids: vec![10, 11, 12],
            prompt_preview: "hello".to_owned(),
            reasoning_content: "think".to_owned(),
            content: "world".to_owned(),
            tool_calls: vec![],
            messages: serde_json::json!([{"role":"user","content":"hello"}]),
            tools: serde_json::json!([]),
            raw_request_body: None,
            sampling: TraceSampling {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                seed: None,
            },
        });

        let raw = server.await.expect("server");
        assert!(raw.contains("POST /api/ingest HTTP/1.1"));
        assert!(raw.contains("Authorization: Bearer secret-token"));
        assert!(raw.contains("\"prompt_token_ids\":[1,2,3,4]"));
        assert!(raw.contains("\"completion_token_ids\":[10,11,12]"));
    }

    #[tokio::test]
    async fn trace_sink_extracts_messages_and_tools_from_raw_body_off_path() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept");
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                let n = sock.read(&mut chunk).await.expect("read");
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    let hdr = std::str::from_utf8(&buf[..pos]).expect("utf8");
                    let cl: usize = hdr
                        .lines()
                        .find_map(|l| l.strip_prefix("Content-Length: "))
                        .and_then(|v| v.trim().parse().ok())
                        .unwrap_or(0);
                    if buf.len() >= pos + 4 + cl {
                        break;
                    }
                }
            }
            sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
                .await
                .expect("write");
            String::from_utf8(buf).expect("utf8")
        });

        let url = format!("http://{addr}/api/ingest");
        let sink = TraceSink::spawn(&url, None).expect("spawn");
        let raw_request = r#"{"model":"m","messages":[{"role":"system","content":"static harness"},{"role":"user","content":"Fix the bug"}],"tools":[{"type":"function","function":{"name":"read"}}]}"#;
        sink.try_emit(TracePayload {
            request_id: "req-raw".to_owned(),
            ts_ms: 1_700_000_000_001,
            model: "deepseek-v4.1-flash-1214".to_owned(),
            user_id: 3,
            stream: false,
            finish_reason: "stop".to_owned(),
            prompt_tokens: 2,
            cached_tokens: 0,
            completion_tokens: 1,
            reasoning_tokens: 0,
            ttft_ms: 10,
            decode_tok_s: 1.0,
            has_tools_declared: false,
            prompt_token_ids: Arc::from([1u32, 2]),
            completion_token_ids: vec![3],
            prompt_preview: String::new(),
            reasoning_content: String::new(),
            content: "ok".to_owned(),
            tool_calls: vec![],
            messages: serde_json::Value::Null,
            tools: serde_json::Value::Null,
            raw_request_body: Some(Bytes::from_static(raw_request.as_bytes())),
            sampling: TraceSampling {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                seed: None,
            },
        });

        let raw = server.await.expect("server");
        assert!(raw.contains("\"messages\":[{\"role\":\"system\""));
        assert!(raw.contains("\"tools\":[{\"type\":\"function\""));
        assert!(raw.contains("\"has_tools_declared\":true"));
        assert!(raw.contains("\"prompt_preview\":\"Fix the bug\""));
    }
}
