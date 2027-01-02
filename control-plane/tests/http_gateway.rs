mod common;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::{dechunk, default_state, make_state, temp_dir};
use halomesh_control_plane::ffi::{
    Backend, BackendError, BatchRequest, BatchResult, DispatchTicket, MockBackend, TokenSink,
    UnavailableArmor, UnavailableAudio, model_scope_id,
};
use halomesh_control_plane::http::{AppConfig, AppState, build_router};
use halomesh_control_plane::keys::KeyStore;
use halomesh_control_plane::metrics::Metrics;
use halomesh_control_plane::prefix::{
    Claim, CoalesceKey, MemoryBudget, NEMO_KV_PAGE_BYTES, NEMO_SEQ_STATE_BYTES, PrefixCache,
    PrefixCoalescer,
};
use halomesh_control_plane::scheduler::{Scheduler, SchedulerConfig};
use halomesh_control_plane::session::SESSION_HEADER;
use halomesh_control_plane::speculation::SpecScope;
use halomesh_control_plane::tokenizer::{HfTokenizer, ModelArch};
use halomesh_control_plane::wire::{ChatRequest, build_prompt};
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
    // Only 128-token materialized pages count as cached; a short prompt has an
    // aligned prefix of zero and its tail is always re-prefilled (R13).
    let aligned_hit = (prompt_tokens / 128) * 128;
    assert_eq!(
        json["halomesh"]["cache_hit_tokens"]
            .as_u64()
            .expect("cached"),
        aligned_hit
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
    let decode_tps_line = body
        .lines()
        .find(|line| line.starts_with("halomesh_decode_tokens_per_second_avg "))
        .expect("decode tps metric");
    let decode_tps_value = decode_tps_line.split_whitespace().nth(1).expect("value");
    assert!(
        decode_tps_value.contains('.'),
        "decode tok/s must be scaled in units: {decode_tps_value}"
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
async fn multi_key_revocation_purges_cache_coalescer_and_divergence_with_remaining_key() {
    let dir = temp_dir("multi-key-purge");
    let admin_key = "hm1_admin_key_for_tests_0123456789abcdef";
    let keys = Arc::new(
        KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), Some(admin_key)).expect("keys"),
    );
    let key_a = keys.add_key(Some(78), false, false).expect("key a");
    let key_b = keys.add_key(Some(78), false, false).expect("key b");
    let bearer_a = format!("Bearer {}", key_a.raw_key);
    let bearer_b = format!("Bearer {}", key_b.raw_key);
    let bearer_admin = format!("Bearer {admin_key}");
    let state = default_state(keys.clone(), Arc::new(MockBackend::new()));
    let cache = state.cache.clone();
    let coalescer = state.coalescer.clone();
    let (addr, server) = spawn(state).await;
    let body = r#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"hello halo"}],"max_tokens":8}"#;
    let chat = r#"{"model":"deepseek-v4.1","messages":[{"role":"system","content":"system prompt static text repeated for boundaries "},{"role":"user","content":"hello halo"}],"max_tokens":8}"#;
    let (status, head, _) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer_a.as_str())],
        chat,
    )
    .await;
    assert_eq!(status, 200);
    assert!(head.contains("x-halomesh-prefix-first-diff-page"));
    assert!(head.contains("x-halomesh-system-tools-page"));
    assert!(
        cache.lock().expect("cache").checkpoint_count() > 0,
        "successful chat must publish a cache checkpoint"
    );
    assert!(
        cache.lock().expect("cache").divergence_scope_count() > 0,
        "chat must track divergence scope"
    );
    let key = CoalesceKey {
        owner: 78,
        model: model_scope_id("deepseek-v4.1"),
        tokenizer: [7; 32],
        prefix_hash: [1; 32],
    };
    let Claim::Leader(old_leader) = coalescer.claim(key) else {
        panic!("leader before revoke");
    };

    let (status, _, _) = request(
        addr,
        "POST",
        &format!("/admin/keys/{}/revoke", key_a.info.id),
        &[("Authorization", bearer_admin.as_str())],
        "",
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(cache.lock().expect("cache").checkpoint_count(), 0);
    assert_eq!(cache.lock().expect("cache").divergence_scope_count(), 0);
    assert!(
        matches!(coalescer.claim(key), Claim::Leader(_)),
        "revocation must purge old coalescer entries"
    );
    drop(old_leader);
    let (status, _, _) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer_b.as_str())],
        body,
    )
    .await;
    assert_eq!(status, 200, "remaining key for the user must still work");

    let (status, _, metrics) = request(
        addr,
        "GET",
        "/metrics",
        &[("Authorization", bearer_admin.as_str())],
        "",
    )
    .await;
    assert_eq!(status, 200);
    for metric in [
        "halomesh_prefix_lookups_total",
        "halomesh_prefix_first_diff_page_last",
        "halomesh_prefix_diverged_before_system_tools_total",
        "halomesh_prefix_hit_ratio_milli_avg",
    ] {
        assert!(metrics.contains(metric), "missing {metric}");
    }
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

#[tokio::test]
async fn nemochonk_http_page_admission_returns_429_before_dispatch() {
    let Ok(shard0) = std::env::var("HALOMESH_GGUF_TEST_SHARD0") else {
        return;
    };
    let tokenizer = Arc::new(HfTokenizer::from_gguf_shard(&shard0).expect("nemo tokenizer"));
    assert_eq!(tokenizer.arch(), ModelArch::NemoChonk);
    let dir = temp_dir("nemo-page-429");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(61), true, false).expect("user");
    let bearer = format!("Bearer {}", user.raw_key);
    let mock = Arc::new(MockBackend::with_reply("[THINK]plan[/THINK]Checking."));
    let budget = Arc::new(Mutex::new(
        MemoryBudget::new(500_000 + 100_000 + NEMO_SEQ_STATE_BYTES, 500_000, 100_000)
            .expect("budget"),
    ));
    let scheduler = Arc::new(Scheduler::new(
        keys.clone(),
        budget.clone(),
        mock.clone(),
        SchedulerConfig {
            tokenizer_fingerprint: tokenizer.hash(),
            model_arch: ModelArch::NemoChonk,
            native_kv_pool_bytes: NEMO_KV_PAGE_BYTES * 2,
            ..SchedulerConfig::default()
        },
    ));
    let state = AppState {
        keys: keys.clone(),
        cache: Arc::new(Mutex::new(PrefixCache::new(budget))),
        coalescer: Arc::new(PrefixCoalescer::new()),
        scheduler,
        armor: Arc::new(UnavailableArmor),
        audio: Arc::new(UnavailableAudio),
        metrics: Arc::new(Metrics::new()),
        tokenizer: tokenizer.clone(),
        config: AppConfig {
            served_model: "nemochonk".to_owned(),
            ..AppConfig::default()
        },
    };
    let (addr, server) = spawn(state).await;
    let chat = |max_tokens: u32| {
        serde_json::json!({
            "model": "nemochonk",
            "stream": false,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": "look up q"}]
        })
        .to_string()
    };
    let sample: ChatRequest = serde_json::from_str(&chat(1)).expect("chat request");
    let prompt = build_prompt(&tokenizer, &sample, false).expect("prompt plan");
    let prompt_len = prompt.tokens.len();
    const POOL_TOKENS: u32 = 2 * 128;
    assert!(
        prompt_len < POOL_TOKENS as usize,
        "test prompt must fit the two-page pool: {prompt_len}"
    );
    let fit_max = POOL_TOKENS - u32::try_from(prompt_len).expect("prompt len") + 1;
    let over_max = fit_max + 1;
    let opt_out = [
        ("Authorization", bearer.as_str()),
        ("X-HaloMesh-Armor-Opt-Out", "true"),
    ];

    #[cfg(feature = "nemo-nano")]
    for stream in [false, true] {
        let mut session_chat: serde_json::Value = serde_json::from_str(&chat(fit_max)).unwrap();
        session_chat["stream"] = stream.into();
        let (status, _, body) = request(
            addr,
            "POST",
            "/v1/chat/completions",
            &[
                opt_out[0],
                opt_out[1],
                (SESSION_HEADER, "0123456789abcdef0123456789abcdef"),
            ],
            &session_chat.to_string(),
        )
        .await;
        assert_eq!(status, 400, "{body}");
        assert!(body.contains("session resumption"), "{body}");
        assert_eq!(mock.call_count(), 0);
    }

    let (status, _, body) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &opt_out,
        &chat(fit_max),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(mock.call_count(), 1);

    let (status, _, body) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &opt_out,
        &chat(over_max),
    )
    .await;
    assert_eq!(status, 429, "{body}");
    assert!(body.contains("batch capacity exceeded"), "{body}");
    assert_eq!(
        mock.call_count(),
        1,
        "page rejection must occur before backend dispatch"
    );
    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn nemochonk_http_tool_calls_are_guarded_and_fail_closed() {
    let Ok(shard0) = std::env::var("HALOMESH_GGUF_TEST_SHARD0") else {
        return;
    };
    let tokenizer = Arc::new(HfTokenizer::from_gguf_shard(&shard0).expect("nemo tokenizer"));
    assert_eq!(tokenizer.arch(), ModelArch::NemoChonk);
    let dir = temp_dir("nemo-parser");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(61), true, false).expect("user");
    let bearer = format!("Bearer {}", user.raw_key);
    let chat = |stream: bool| {
        serde_json::json!({
            "model": "nemochonk",
            "stream": stream,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "look up q"}],
            "tools": [
                {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}},
                {"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}
            ]
        })
        .to_string()
    };
    let non_stream = chat(false);
    let streaming = chat(true);
    let make_state = |reply: &str, state_bytes: u64| {
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(state_bytes + 3_000_000, 2_000_000, 1_000_000).expect("budget"),
        ));
        let cache = Arc::new(Mutex::new(PrefixCache::new(budget.clone())));
        let scheduler = Arc::new(Scheduler::new(
            keys.clone(),
            budget,
            Arc::new(MockBackend::with_reply(reply)),
            SchedulerConfig {
                tokenizer_fingerprint: tokenizer.hash(),
                model_arch: ModelArch::NemoChonk,
                ..SchedulerConfig::default()
            },
        ));
        AppState {
            keys: keys.clone(),
            cache,
            coalescer: Arc::new(PrefixCoalescer::new()),
            scheduler,
            armor: Arc::new(UnavailableArmor),
            audio: Arc::new(UnavailableAudio),
            metrics: Arc::new(Metrics::new()),
            tokenizer: tokenizer.clone(),
            config: AppConfig {
                served_model: "nemochonk".to_owned(),
                ..AppConfig::default()
            },
        }
    };
    let reply = concat!(
        "[THINK]plan[/THINK]Checking.",
        "[TOOL_CALLS]lookup[ARGS]{\"query\":\"q\",\"n\":1.50}",
        "[TOOL_CALLS]read[ARGS]{\"path\":\"a.rs\"}</s>"
    );
    let (addr, server) = spawn(make_state(reply, NEMO_SEQ_STATE_BYTES - 1)).await;
    let (status, _, body) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        &non_stream,
    )
    .await;
    assert_eq!(status, 503, "{body}");
    assert!(body.contains("memory budget exhausted"), "{body}");
    server.abort();

    let (addr, server) = spawn(make_state(reply, NEMO_SEQ_STATE_BYTES)).await;

    let (status, _, body) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer.as_str())],
        &non_stream,
    )
    .await;
    assert_eq!(status, 503, "{body}");
    assert!(
        body.contains("no CPU Tool Armor worker is connected"),
        "{body}"
    );
    assert!(!body.contains("[TOOL_CALLS]"));
    assert!(!body.contains("\"tool_calls\""));

    let opt_out = [
        ("Authorization", bearer.as_str()),
        ("X-HaloMesh-Armor-Opt-Out", "true"),
    ];
    let (status, _, body) =
        request(addr, "POST", "/v1/chat/completions", &opt_out, &non_stream).await;
    assert_eq!(status, 200, "{body}");
    let json: serde_json::Value = serde_json::from_str(&body).expect("json");
    assert_eq!(json["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(json["choices"][0]["message"]["content"], "Checking.");
    assert_eq!(json["choices"][0]["message"]["reasoning_content"], "plan");
    let calls = json["choices"][0]["message"]["tool_calls"]
        .as_array()
        .expect("tool_calls");
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0]["function"]["name"], "lookup");
    assert_eq!(
        calls[0]["function"]["arguments"],
        "{\"query\":\"q\",\"n\":1.50}"
    );
    assert_eq!(calls[1]["function"]["name"], "read");
    assert_eq!(calls[1]["function"]["arguments"], "{\"path\":\"a.rs\"}");
    assert_ne!(calls[0]["id"], calls[1]["id"]);

    let (status, head, body) =
        request(addr, "POST", "/v1/chat/completions", &opt_out, &streaming).await;
    assert_eq!(status, 200, "{body}");
    assert!(head.to_ascii_lowercase().contains("text/event-stream"));
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut calls: Vec<(u64, String, String)> = Vec::new();
    let mut finish = None;
    for line in body.lines().filter_map(|line| line.strip_prefix("data: ")) {
        if line == "[DONE]" {
            continue;
        }
        let frame: serde_json::Value = serde_json::from_str(line).expect("frame json");
        let delta = &frame["choices"][0]["delta"];
        if let Some(text) = delta.get("content").and_then(serde_json::Value::as_str) {
            assert!(!text.contains("[TOOL_CALLS]"), "{text}");
            assert!(!text.contains("[ARGS]"), "{text}");
            assert!(!text.contains("</s>"), "{text}");
            content.push_str(text);
        }
        if let Some(text) = delta
            .get("reasoning_content")
            .and_then(serde_json::Value::as_str)
        {
            assert!(!text.contains("[TOOL_CALLS]"), "{text}");
            reasoning.push_str(text);
        }
        if let Some(items) = delta
            .get("tool_calls")
            .and_then(serde_json::Value::as_array)
        {
            for call in items {
                let index = call["index"].as_u64().expect("index");
                if let Some(name) = call["function"]["name"].as_str() {
                    calls.push((index, name.to_owned(), String::new()));
                }
                if let Some(args) = call["function"]["arguments"].as_str() {
                    let position = calls
                        .iter()
                        .position(|call| call.0 == index)
                        .expect("call start");
                    calls[position].2.push_str(args);
                }
            }
        }
        if let Some(reason) = frame["choices"][0]["finish_reason"].as_str() {
            finish = Some(reason.to_owned());
        }
    }
    assert_eq!(content, "Checking.");
    assert_eq!(reasoning, "plan");
    assert_eq!(finish.as_deref(), Some("tool_calls"));
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].1, "lookup");
    assert_eq!(calls[0].2, "{\"query\":\"q\",\"n\":1.50}");
    assert_eq!(calls[1].1, "read");
    assert_eq!(calls[1].2, "{\"path\":\"a.rs\"}");
    server.abort();

    let (addr, server) = spawn(make_state(
        "[TOOL_CALLS]lookup[ARGS]{\"query\":",
        NEMO_SEQ_STATE_BYTES,
    ))
    .await;
    let (status, _, body) =
        request(addr, "POST", "/v1/chat/completions", &opt_out, &non_stream).await;
    assert_eq!(status, 500, "{body}");
    assert!(body.contains("malformed model output"), "{body}");
    assert!(!body.contains("[TOOL_CALLS]"));
    assert!(!body.contains("\"tool_calls\":"));
    server.abort();

    let (addr, server) = spawn(make_state("[TOOL_CALLS]bash[ARGS]{}", NEMO_SEQ_STATE_BYTES)).await;
    let (status, _, body) =
        request(addr, "POST", "/v1/chat/completions", &opt_out, &non_stream).await;
    assert_eq!(status, 500, "{body}");
    assert!(body.contains("unknown tool"), "{body}");
    assert!(!body.contains("[TOOL_CALLS]"));
    server.abort();

    let _ = std::fs::remove_dir_all(&dir);
}

struct PurgeSpy {
    inner: MockBackend,
    purged: Mutex<Vec<u32>>,
}

impl Backend for PurgeSpy {
    fn submit_batch(
        &self,
        ticket: &DispatchTicket,
        request: &BatchRequest,
        sink: &dyn TokenSink,
    ) -> Result<BatchResult, BackendError> {
        self.inner.submit_batch(ticket, request, sink)
    }

    fn purge_sessions(&self, user_id: u32) -> usize {
        match self.purged.lock() {
            Ok(mut purged) => {
                purged.push(user_id);
                purged.len()
            }
            Err(_) => 0,
        }
    }
}

#[tokio::test]
async fn session_header_is_strict_and_revoke_purges_speculation_and_sessions() {
    let dir = temp_dir("session-revoke");
    let admin_key = "hm1_admin_key_for_tests_0123456789abcdef";
    let keys = Arc::new(
        KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), Some(admin_key)).expect("keys"),
    );
    let key_a = keys.add_key(Some(77), false, false).expect("key a");
    let key_b = keys.add_key(Some(77), false, false).expect("key b");
    let bearer_a = format!("Bearer {}", key_a.raw_key);
    let bearer_b = format!("Bearer {}", key_b.raw_key);
    let bearer_admin = format!("Bearer {admin_key}");
    let spy = Arc::new(PurgeSpy {
        inner: MockBackend::new(),
        purged: Mutex::new(Vec::new()),
    });
    let state = make_state(
        keys.clone(),
        spy.clone(),
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig::default(),
    );
    let model = model_scope_id("deepseek-v4.1");
    let scope77 = SpecScope {
        user_id: 77,
        model_id: model,
        tokenizer_hash: [7; 32],
    };
    let scope88 = SpecScope {
        user_id: 88,
        model_id: model,
        tokenizer_hash: [8; 32],
    };
    let context = [1u32, 2, 3, 4, 5, 6];
    {
        let mut speculator = state.scheduler.speculator().lock().expect("speculator");
        let mut tokens77 = context.to_vec();
        tokens77.push(42);
        let mut tokens88 = context.to_vec();
        tokens88.push(43);
        speculator.commit_tokens(scope77, &tokens77);
        speculator.commit_tokens(scope88, &tokens88);
    }
    assert!(
        state
            .scheduler
            .speculator()
            .lock()
            .expect("speculator")
            .query(scope77, &context)
            .is_some()
    );
    let (addr, server) = spawn(state.clone()).await;
    let body = r#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"hello halo"}],"stream":false,"max_tokens":8}"#;

    let short = "0a".repeat(15);
    let (status, _, _) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", bearer_a.as_str()),
            (SESSION_HEADER, short.as_str()),
        ],
        body,
    )
    .await;
    assert_eq!(status, 400, "short session id must be rejected");

    let non_hex = format!("{}zz", "0a".repeat(15));
    let (status, _, _) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", bearer_a.as_str()),
            (SESSION_HEADER, non_hex.as_str()),
        ],
        body,
    )
    .await;
    assert_eq!(status, 400, "non-hex session id must be rejected");

    let valid = "0123456789abcdef0123456789abcdef";
    let (status, _, _) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", bearer_a.as_str()),
            (SESSION_HEADER, valid),
            (SESSION_HEADER, valid),
        ],
        body,
    )
    .await;
    assert_eq!(status, 400, "duplicate session headers must be rejected");

    let (status, _, _) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", bearer_a.as_str()),
            (SESSION_HEADER, valid),
        ],
        body,
    )
    .await;
    assert_eq!(status, 200, "valid 32-hex session id must be accepted");

    // Revoking one key purges the user's speculation memory and engine parked
    // sessions even though another key for that user remains active.
    let (status, _, _) = request(
        addr,
        "POST",
        &format!("/admin/keys/{}/revoke", key_a.info.id),
        &[("Authorization", bearer_admin.as_str())],
        "",
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(spy.purged.lock().expect("purged").as_slice(), &[77]);
    {
        let speculator = state.scheduler.speculator().lock().expect("speculator");
        assert!(
            speculator.query(scope77, &context).is_none(),
            "revoked user's speculation entries must be purged"
        );
        assert_eq!(
            speculator
                .query(scope88, &context)
                .expect("other tenant untouched")
                .draft_tokens,
            vec![43]
        );
    }
    let (status, _, _) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer_b.as_str())],
        body,
    )
    .await;
    assert_eq!(status, 200, "remaining key for the user must still work");

    let (status, _, _) = request(
        addr,
        "POST",
        &format!("/admin/keys/{}/revoke", key_b.info.id),
        &[],
        "",
    )
    .await;
    assert_eq!(status, 401, "missing bearer must be rejected");
    let (status, _, _) = request(
        addr,
        "POST",
        &format!("/admin/keys/{}/revoke", key_b.info.id),
        &[("Authorization", bearer_admin.as_str())],
        "",
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(spy.purged.lock().expect("purged").len(), 2);

    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn decode_metrics_measure_real_streaming_and_non_streaming_token_id_callbacks() {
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
                // Simulate native token-ID mode where callback text is empty.
                assert!(sink.emit(tok, "", idx as u32, 0));
            }
            Ok(BatchResult {
                input_tokens: 4,
                output_tokens: self.token_ids.len() as u64,
                cache_hit_tokens: 0,
                output_text: String::new(),
                finish_reason: halomesh_control_plane::ffi::FinishReason::Stop,
            })
        }

        fn is_available(&self) -> bool {
            true
        }

        fn emits_token_text(&self) -> bool {
            false
        }
    }

    let dir = temp_dir("decode_metrics");
    let admin_key = "hm1_admin_key_for_tests_0123456789abcdef";
    let keys = Arc::new(
        KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), Some(admin_key)).expect("keys"),
    );
    let user = keys.add_key(Some(77), false, false).expect("user key");
    let bearer_user = format!("Bearer {}", user.raw_key);
    let bearer_admin = format!("Bearer {admin_key}");
    let tokenizer = common::tokenizer();
    let token_ids = tokenizer
        .encode("hello world from halomesh")
        .expect("encode");
    assert!(token_ids.len() >= 4, "need multi-token output");
    let backend: Arc<dyn Backend> = Arc::new(TimedTokenIdBackend { token_ids });
    let state = make_state(
        keys,
        backend,
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig::default(),
    );
    let metrics = state.metrics.clone();
    let (addr, server) = spawn(state).await;

    // 1. Non-streaming token-ID completion.
    let non_stream = r#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"hi"}],"max_tokens":16,"stream":false}"#;
    let (status, _, _) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer_user.as_str())],
        non_stream,
    )
    .await;
    assert_eq!(status, 200);
    let snap1 = metrics.snapshot();
    assert_eq!(
        snap1.decode_tok_per_sec_x1000.samples, 1,
        "native non-streaming token-ID completion must record a decode sample"
    );
    assert!(
        snap1.decode_tok_per_sec_x1000.avg > 10_000 && snap1.decode_tok_per_sec_x1000.avg < 500_000,
        "unexpected non-streaming decode tok/s: {}",
        snap1.decode_tok_per_sec_x1000.avg
    );

    // 2. Streaming token-ID completion.
    let stream_req = r#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"hi"}],"max_tokens":16,"stream":true}"#;
    let (status, _, _) = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", bearer_user.as_str())],
        stream_req,
    )
    .await;
    assert_eq!(status, 200);
    let snap2 = metrics.snapshot();
    assert_eq!(
        snap2.decode_tok_per_sec_x1000.samples, 2,
        "streaming token-ID completion must also record a decode sample"
    );
    let (status, _, prom) = request(
        addr,
        "GET",
        "/metrics",
        &[("Authorization", bearer_admin.as_str())],
        "",
    )
    .await;
    assert_eq!(status, 200);
    let avg_val: f64 = prom
        .lines()
        .find(|line| line.starts_with("halomesh_decode_tokens_per_second_avg "))
        .expect("decode avg line")
        .split_whitespace()
        .nth(1)
        .expect("value")
        .parse()
        .expect("float");
    assert!(
        avg_val > 10.0 && avg_val < 500.0,
        "realistic decode tok/s: {avg_val}"
    );

    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}
