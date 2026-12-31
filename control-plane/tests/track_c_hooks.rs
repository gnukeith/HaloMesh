mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use common::{dechunk, make_state, temp_dir};
use halomesh_control_plane::ffi::{
    ArmorCancel, ArmorError, ArmorGuard, ArmorJob, ArmorVerdict, MockBackend, UnavailableAudio,
};
use halomesh_control_plane::http::{AppConfig, AppState, build_router};
use halomesh_control_plane::keys::KeyStore;
use halomesh_control_plane::trace_sink::DeliveryTraceSink;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const TOOL_NAME: &str = "read_secret_file";

fn tool_reply() -> String {
    const DSML: char = '\u{FF5C}';
    format!(
        "</think>Checking the file.\n\n<{DSML}DSML{DSML} calls>\n<{DSML}DSML{DSML} invoke name=\"{TOOL_NAME}\">\n<{DSML}DSML{DSML} parameter name=\"path\" string=\"true\">secret.txt</{DSML}DSML{DSML} parameter>\n</{DSML}DSML{DSML} invoke>\n</{DSML}DSML{DSML} calls>"
    )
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
        _job: &ArmorJob,
        _deadline: Instant,
        _cancel: &ArmorCancel,
    ) -> Result<ArmorVerdict, ArmorError> {
        Ok(ArmorVerdict::Allow)
    }
}

struct DenyArmor;

impl ArmorGuard for DenyArmor {
    fn preflight_tool_calls(
        &self,
        _job: &ArmorJob,
        _cancel: &ArmorCancel,
    ) -> Result<(), ArmorError> {
        Ok(())
    }

    fn inspect_tool_calls(&self, _job: &ArmorJob) -> Result<ArmorVerdict, ArmorError> {
        Ok(ArmorVerdict::SoftDeny("blocked by policy".to_owned()))
    }

    fn inspect_tool_calls_cancellable(
        &self,
        _job: &ArmorJob,
        _deadline: Instant,
        _cancel: &ArmorCancel,
    ) -> Result<ArmorVerdict, ArmorError> {
        Ok(ArmorVerdict::SoftDeny("blocked by policy".to_owned()))
    }
}

struct TimeoutArmor;

impl ArmorGuard for TimeoutArmor {
    fn preflight_tool_calls(
        &self,
        _job: &ArmorJob,
        _cancel: &ArmorCancel,
    ) -> Result<(), ArmorError> {
        Ok(())
    }

    fn inspect_tool_calls(&self, _job: &ArmorJob) -> Result<ArmorVerdict, ArmorError> {
        Err(ArmorError::TimedOut)
    }

    fn inspect_tool_calls_cancellable(
        &self,
        _job: &ArmorJob,
        _deadline: Instant,
        _cancel: &ArmorCancel,
    ) -> Result<ArmorVerdict, ArmorError> {
        Err(ArmorError::TimedOut)
    }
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

fn read_events(path: &std::path::Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(path)
        .expect("trace file")
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect()
}

fn event_of_type<'a>(events: &'a [serde_json::Value], kind: &str) -> &'a serde_json::Value {
    events
        .iter()
        .rev()
        .find(|event| event["type"] == kind)
        .unwrap_or_else(|| panic!("missing {kind} event"))
}

fn extra_u64(event: &serde_json::Value, key: &str) -> u64 {
    event["extras"][key]
        .as_u64()
        .unwrap_or_else(|| panic!("missing extras.{key}"))
}

const HTTP_HOOKS: [&str; 15] = [
    "prefix_verify_start_ns",
    "prefix_verify_end_ns",
    "checkpoint_publish_start_ns",
    "checkpoint_publish_end_ns",
    "finalize_start_ns",
    "armor_preflight_start_ns",
    "armor_preflight_end_ns",
    "fabric_gate_start_ns",
    "fabric_gate_end_ns",
    "armor_inspect_start_ns",
    "armor_inspect_end_ns",
    "armor_verdict_ns",
    "tool_events_emit_ns",
    "first_visible_ns",
    "armor_verdict",
];

fn assert_armor_chain(event: &serde_json::Value, expect_tool_emit: bool) {
    let preflight_start = extra_u64(event, "armor_preflight_start_ns");
    let preflight_end = extra_u64(event, "armor_preflight_end_ns");
    let gate_start = extra_u64(event, "fabric_gate_start_ns");
    let gate_end = extra_u64(event, "fabric_gate_end_ns");
    let inspect_start = extra_u64(event, "armor_inspect_start_ns");
    let inspect_end = extra_u64(event, "armor_inspect_end_ns");
    let verdict_ns = extra_u64(event, "armor_verdict_ns");
    assert!(preflight_start <= preflight_end);
    assert!(preflight_end <= gate_start);
    assert!(gate_start <= gate_end);
    assert!(gate_end <= inspect_start);
    assert!(inspect_start <= inspect_end);
    assert!(inspect_end <= verdict_ns);
    if expect_tool_emit {
        let emit = extra_u64(event, "tool_events_emit_ns");
        assert!(verdict_ns <= emit);
    } else {
        assert!(
            event["extras"].get("tool_events_emit_ns").is_none(),
            "tool_events_emit_ns must be absent unless armor allowed"
        );
    }
}

async fn trace_harness(
    label: &str,
    armor: Arc<dyn ArmorGuard>,
    run_id: &str,
) -> (
    std::net::SocketAddr,
    tokio::task::JoinHandle<()>,
    String,
    Arc<DeliveryTraceSink>,
    std::path::PathBuf,
    std::path::PathBuf,
) {
    let dir = temp_dir(label);
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(51), true, false).expect("user");
    let bearer = format!("Bearer {}", user.raw_key);
    let trace_path = dir.join("delivery.jsonl");
    let trace = DeliveryTraceSink::spawn(
        trace_path.to_str().expect("trace path"),
        run_id,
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
        Arc::new(MockBackend::with_reply(tool_reply())),
        armor,
        Arc::new(UnavailableAudio),
        config,
    );
    let (addr, server) = spawn(state).await;
    (addr, server, bearer, trace, trace_path, dir)
}

#[tokio::test]
async fn streaming_allow_emits_track_c_hooks_and_tool_events() {
    let (addr, server, bearer, trace, trace_path, dir) =
        trace_harness("track-c-allow", Arc::new(AllowArmor), "run-allow").await;
    let body = format!(
        r#"{{"model":"deepseek-v4.1","messages":[{{"role":"user","content":"read secret.txt"}}],"tools":[{{"type":"function","function":{{"name":"{TOOL_NAME}"}}}}],"stream":true,"stream_options":{{"include_usage":true}},"max_tokens":8}}"#
    );
    let (status, _, response) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        &body,
    )
    .await;
    assert_eq!(status, 200);
    assert!(
        response.contains(TOOL_NAME),
        "missing tool call: {response}"
    );
    assert!(response.contains("tool_calls"));
    assert!(response.contains("[DONE]"));
    assert!(!response.contains("\"error\""));

    trace.flush();
    let events = read_events(&trace_path);
    let start = event_of_type(&events, "stream_start");
    let end = event_of_type(&events, "stream_end");
    assert_eq!(end["finish_reason"], "tool_calls");
    assert!(start["arrival_ns"].as_u64().expect("arrival_ns") > 0);
    let done_ns = end["done_ns"].as_u64().expect("done_ns");
    let first_token_ns = end["first_token_ns"].as_u64().expect("first_token_ns");
    let eof_ns = end["eof_ns"].as_u64().expect("eof_ns");
    assert!(done_ns > 0 && first_token_ns > 0 && eof_ns > 0);
    for hook in HTTP_HOOKS {
        assert!(
            end["extras"].get(hook).is_some(),
            "missing Track C hook {hook}"
        );
    }
    assert_eq!(end["extras"]["armor_verdict"], "allow");
    let enqueued_ns = start["enqueued_ns"].as_u64().expect("enqueued_ns");
    let prefix_start = extra_u64(end, "prefix_verify_start_ns");
    let prefix_end = extra_u64(end, "prefix_verify_end_ns");
    let publish_start = extra_u64(end, "checkpoint_publish_start_ns");
    let publish_end = extra_u64(end, "checkpoint_publish_end_ns");
    let finalize_start = extra_u64(end, "finalize_start_ns");
    let first_visible = extra_u64(end, "first_visible_ns");
    let tool_emit = extra_u64(end, "tool_events_emit_ns");
    assert!(prefix_start <= prefix_end);
    assert!(prefix_end <= enqueued_ns);
    assert!(first_token_ns <= publish_start);
    assert!(done_ns <= publish_start);
    assert!(publish_start <= publish_end);
    assert!(publish_end <= finalize_start);
    assert!(done_ns <= finalize_start);
    assert!(first_token_ns <= first_visible);
    assert!(first_visible <= eof_ns);
    assert!(finalize_start <= extra_u64(end, "armor_preflight_start_ns"));
    assert_armor_chain(end, true);
    assert!(tool_emit <= eof_ns);
    assert_eq!(end["extras"]["armor_verdict"], "allow");

    trace.shutdown();
    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn streaming_deny_withholds_tool_events_and_fails_closed() {
    let (addr, server, bearer, trace, trace_path, dir) =
        trace_harness("track-c-deny", Arc::new(DenyArmor), "run-deny").await;
    let body = format!(
        r#"{{"model":"deepseek-v4.1","messages":[{{"role":"user","content":"read secret.txt"}}],"tools":[{{"type":"function","function":{{"name":"{TOOL_NAME}"}}}}],"stream":true,"max_tokens":8}}"#
    );
    let (status, _, response) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        &body,
    )
    .await;
    assert_eq!(status, 200);
    assert!(
        response.contains("\"code\":403"),
        "missing 403 frame: {response}"
    );
    assert!(response.contains("armor_denied"));
    assert!(
        !response.contains("tool_calls") && !response.contains(TOOL_NAME),
        "tool events must be withheld on deny: {response}"
    );
    assert!(!response.contains("[DONE]"));

    trace.flush();
    let events = read_events(&trace_path);
    let end = event_of_type(&events, "stream_end");
    assert_eq!(end["finish_reason"], "error");
    assert_eq!(end["extras"]["armor_verdict"], "deny");
    for hook in [
        "armor_preflight_start_ns",
        "armor_preflight_end_ns",
        "fabric_gate_start_ns",
        "fabric_gate_end_ns",
        "armor_inspect_start_ns",
        "armor_inspect_end_ns",
        "armor_verdict_ns",
        "finalize_start_ns",
    ] {
        assert!(end["extras"].get(hook).is_some(), "missing {hook}");
    }
    assert_armor_chain(end, false);
    assert!(extra_u64(end, "finalize_start_ns") <= extra_u64(end, "armor_preflight_start_ns"));

    trace.shutdown();
    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

async fn non_stream_armor_status(armor: Arc<dyn ArmorGuard>, label: &str) -> (u16, String) {
    let dir = temp_dir(label);
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(52), true, false).expect("user");
    let bearer = format!("Bearer {}", user.raw_key);
    let state = make_state(
        keys,
        Arc::new(MockBackend::with_reply(tool_reply())),
        armor,
        Arc::new(UnavailableAudio),
        AppConfig::default(),
    );
    let (addr, server) = spawn(state).await;
    let body = format!(
        r#"{{"model":"deepseek-v4.1","messages":[{{"role":"user","content":"read secret.txt"}}],"tools":[{{"type":"function","function":{{"name":"{TOOL_NAME}"}}}}],"max_tokens":8}}"#
    );
    let (status, _, response) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        &body,
    )
    .await;
    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
    (status, response)
}

#[tokio::test]
async fn non_stream_armor_timeout_and_deny_fail_closed_without_tool_calls() {
    let (status, body) = non_stream_armor_status(Arc::new(TimeoutArmor), "armor-timeout").await;
    assert_eq!(status, 503);
    let json: serde_json::Value = serde_json::from_str(&body).expect("json");
    assert_eq!(json["error"]["type"], "service_unavailable");
    assert_eq!(json["error"]["code"], 503);
    assert!(
        json["error"]["message"]
            .as_str()
            .expect("message")
            .contains("Tool Armor timed out")
    );
    assert!(!body.contains("tool_calls") && !body.contains(TOOL_NAME));

    let (status, body) = non_stream_armor_status(Arc::new(DenyArmor), "armor-deny").await;
    assert_eq!(status, 403);
    let json: serde_json::Value = serde_json::from_str(&body).expect("json");
    assert_eq!(json["error"]["type"], "armor_denied");
    assert_eq!(json["error"]["code"], 403);
    assert!(
        json["error"]["message"]
            .as_str()
            .expect("message")
            .contains("Tool Armor denied tool call")
    );
    assert!(!body.contains("tool_calls") && !body.contains(TOOL_NAME));
}
