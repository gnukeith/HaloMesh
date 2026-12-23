mod common;

use std::sync::Arc;
use std::time::Duration;

use common::{dechunk, default_state, make_state, temp_dir};
use halomesh_control_plane::ffi::{MockBackend, UnavailableArmor, UnavailableAudio};
use halomesh_control_plane::http::{AppConfig, AppState, build_router};
use halomesh_control_plane::keys::KeyStore;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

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

#[tokio::test]
async fn http_chat_armor_revocation_cache_and_admin_surfaces() {
    let dir = temp_dir("gateway");
    let admin_key = "hm1_admin_key_for_tests_0123456789abcdef";
    let keys = Arc::new(
        KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), Some(admin_key)).expect("keys"),
    );
    let user = keys.add_key(Some(42), true, false).expect("user key");
    let user_key = user.raw_key.clone();
    let user_id = user.info.id;
    let mock = Arc::new(MockBackend::new());
    let state = default_state(keys.clone(), mock.clone());
    let (addr, server) = spawn(state).await;

    let bearer_user = format!("Bearer {user_key}");
    let bearer_admin = format!("Bearer {admin_key}");
    let chat_body = r#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"hello halo"}],"stream":false,"max_tokens":8}"#;

    let (status, _, _) = request(
        addr,
        "GET",
        "/admin/keys",
        &[("Authorization", bearer_user.as_str())],
        "",
    )
    .await;
    assert_eq!(status, 403);

    let (status, _, body) = request(
        addr,
        "GET",
        "/admin/keys",
        &[("Authorization", bearer_admin.as_str())],
        "",
    )
    .await;
    assert_eq!(status, 200);
    assert!(body.contains("\"keys\""));
    assert!(!body.contains(&user_key));

    let (status, _, body) = request(
        addr,
        "POST",
        "/admin/keys",
        &[("Authorization", bearer_admin.as_str())],
        r#"{"user_id":43,"armor_default":true}"#,
    )
    .await;
    assert_eq!(status, 201);
    assert!(body.contains("\"raw_key\":\"hm1_"));

    let (status, _, body) = request(
        addr,
        "GET",
        "/v1/models",
        &[("Authorization", bearer_user.as_str())],
        "",
    )
    .await;
    assert_eq!(status, 200);
    assert!(body.contains("\"object\":\"list\""));
    assert!(body.contains("\"owned_by\":\"halomesh\""));

    let (status, _, body) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer_user.as_str())],
        chat_body,
    )
    .await;
    assert_eq!(status, 200);
    let json: serde_json::Value = serde_json::from_str(&body).expect("json");
    assert_eq!(json["halomesh"]["armor_decision"], 2);
    assert!(
        json["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .contains("mock:")
    );
    assert!(json["usage"]["prompt_tokens"].as_u64().unwrap_or(0) > 0);
    assert_eq!(json["halomesh"]["cache_hit_tokens"], 0);
    assert_eq!(mock.call_count(), 1);

    let (status, _, _) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", bearer_user.as_str()),
            ("X-HaloMesh-Armor-Opt-Out", "maybe"),
        ],
        chat_body,
    )
    .await;
    assert_eq!(status, 400);

    let (status, _, body) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", bearer_user.as_str()),
            ("X-HaloMesh-Armor-Opt-Out", "true"),
        ],
        chat_body,
    )
    .await;
    assert_eq!(status, 200);
    let json: serde_json::Value = serde_json::from_str(&body).expect("json");
    assert_eq!(json["halomesh"]["armor_decision"], 1);
    let prompt_tokens = json["usage"]["prompt_tokens"].as_u64().expect("prompt");
    assert!(prompt_tokens > 0);
    assert_eq!(
        json["halomesh"]["cache_hit_tokens"]
            .as_u64()
            .expect("cached"),
        prompt_tokens
    );

    // Default armor remains enabled after the per-request opt-out.
    let (status, _, body) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer_user.as_str())],
        chat_body,
    )
    .await;
    assert_eq!(status, 200);
    let json: serde_json::Value = serde_json::from_str(&body).expect("json");
    assert_eq!(json["halomesh"]["armor_decision"], 2);

    let (status, head, body) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer_user.as_str())],
        r#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"stream me"}],"stream":true,"max_tokens":4}"#,
    )
    .await;
    assert_eq!(status, 200);
    let lower = head.to_ascii_lowercase();
    assert!(lower.contains("text/event-stream"));
    assert!(!lower.contains("content-length"));
    assert!(body.contains("data: [DONE]"));
    let first_data = body
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .expect("first data frame");
    let first: serde_json::Value = serde_json::from_str(first_data).expect("first json");
    assert_eq!(first["choices"][0]["delta"]["role"], "assistant");
    assert!(body.contains("mock:"));

    let (status, _, _) = request(
        addr,
        "GET",
        "/metrics",
        &[("Authorization", bearer_admin.as_str())],
        "",
    )
    .await;
    assert_eq!(status, 200);
    let (status, _, body) = request(
        addr,
        "GET",
        "/metrics",
        &[("Authorization", bearer_admin.as_str())],
        "",
    )
    .await;
    assert_eq!(status, 200);
    assert!(body.contains("halomesh_requests_total"));
    assert!(body.contains("halomesh_armor_opt_outs_total"));
    let tps_line = body
        .lines()
        .find(|line| line.starts_with("halomesh_tokens_per_second_avg "))
        .expect("tps metric");
    let tps_value = tps_line.split_whitespace().nth(1).expect("value");
    assert!(
        tps_value.contains('.'),
        "tok/s must be scaled in units: {tps_value}"
    );

    // Tools with no emitted tool call do not trigger Armor at all.
    let tool_body = r#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"run ls"}],"tools":[{"type":"function","function":{"name":"bash"}}],"max_tokens":4}"#;
    let (status, _, _) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer_user.as_str())],
        tool_body,
    )
    .await;
    assert_eq!(status, 200);

    // Cross-user requested_user_id must be rejected by proven armor_decision (403).
    let (status, _, _) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer_user.as_str())],
        r#"{"model":"deepseek-v4.1","requested_user_id":43,"messages":[{"role":"user","content":"hi"}],"max_tokens":4}"#,
    )
    .await;
    assert_eq!(status, 403);

    // Prometheus label injection via control chars in model name must be rejected (400).
    let (status, _, _) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer_user.as_str())],
        "{\"model\":\"bad\\nmetric\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4}",
    )
    .await;
    assert_eq!(status, 400);

    let (status, _, _) = request(
        addr,
        "POST",
        &format!("/admin/keys/{user_id}/revoke"),
        &[("Authorization", bearer_admin.as_str())],
        "",
    )
    .await;
    assert_eq!(status, 200);
    let (status, _, _) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer_user.as_str())],
        chat_body,
    )
    .await;
    assert_eq!(status, 401);

    let (status, _, _) = request(
        addr,
        "POST",
        "/v1/audio/transcriptions",
        &[("Authorization", bearer_admin.as_str())],
        "{}",
    )
    .await;
    assert_eq!(status, 503);

    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn armor_runs_only_on_emitted_tool_calls_and_fails_closed() {
    let dir = temp_dir("armor-post");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(50), true, false).expect("user");
    let key = user.raw_key.clone();

    let tool_reply = concat!(
        "</think>I will read it.\n\n<｜DSML｜ calls>\n",
        "<｜DSML｜ invoke name=\"read\">\n",
        "<｜DSML｜ parameter name=\"path\" string=\"true\">a.rs</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    );
    let state = make_state(
        keys,
        Arc::new(MockBackend::with_reply(tool_reply)),
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig::default(),
    );
    let (addr, server) = spawn(state).await;
    let bearer = format!("Bearer {key}");
    let body = r#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"read a.rs"}],"tools":[{"type":"function","function":{"name":"read"}}],"max_tokens":8}"#;

    let (status, _, _) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        body,
    )
    .await;
    assert_eq!(status, 503);

    let (status, _, response) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", bearer.as_str()),
            ("X-HaloMesh-Armor-Opt-Out", "true"),
        ],
        body,
    )
    .await;
    assert_eq!(status, 200);
    let json: serde_json::Value = serde_json::from_str(&response).expect("json");
    assert_eq!(json["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        json["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "read"
    );

    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}
