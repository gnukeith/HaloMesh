#[path = "../../work/halo23/prompt_prefix_cache.rs"]
mod prompt_prefix_cache;

use std::time::Instant;

use halomesh_control_plane::tokenizer::HfTokenizer;
use halomesh_control_plane::wire::{ChatRequest, build_prompt};
use prompt_prefix_cache::{CacheScope, PromptPrefixCache};

fn tokenizer() -> Option<HfTokenizer> {
    let path = std::env::var("HALOMESH_TOKENIZER_PATH").ok()?;
    HfTokenizer::from_file(path).ok()
}

fn scope_for(tokenizer: &HfTokenizer, user_id: u32, session_id: Option<[u8; 16]>) -> CacheScope {
    CacheScope {
        user_id,
        model_id: 7,
        tokenizer_hash: tokenizer.hash(),
        session_id,
    }
}

fn first_request(big_user: &str) -> ChatRequest {
    serde_json::from_str(&format!(
        r#"{{
            "model": "deepseek-v4.1",
            "messages": [
                {{"role": "system", "content": "You are a coding assistant. Use tools carefully."}},
                {{"role": "user", "content": {big_user:?}}}
            ],
            "tools": [{{
                "type": "function",
                "function": {{
                    "name": "read_file",
                    "description": "Read a file from disk",
                    "parameters": {{
                        "type": "object",
                        "properties": {{"path": {{"type": "string"}}}},
                        "required": ["path"]
                    }}
                }}
            }}]
        }}"#
    ))
    .expect("first request")
}

fn follow_up_request(big_user: &str, tool_result: &str, reasoning: Option<&str>) -> ChatRequest {
    let mut messages = serde_json::json!([
        {"role": "system", "content": "You are a coding assistant. Use tools carefully."},
        {"role": "user", "content": big_user},
        {
            "role": "assistant",
            "content": "I'll read that file.",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "read_file", "arguments": "{\"path\":\"src/main.rs\"}"}
            }]
        },
        {"role": "tool", "tool_call_id": "call_1", "content": tool_result}
    ]);
    if let Some(reasoning) = reasoning {
        messages[2]["reasoning_content"] = serde_json::Value::String(reasoning.to_owned());
    }
    let value = serde_json::json!({
        "model": "deepseek-v4.1",
        "messages": messages,
        "tools": [{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from disk",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"]
                }
            }
        }]
    });
    serde_json::from_value(value).expect("follow-up request")
}

fn long_text(target_bytes: usize) -> String {
    let unit = "The quick brown fox jumps over the lazy dog; 0123456789 alpha beta gamma delta. ";
    let mut out = String::with_capacity(target_bytes + unit.len());
    while out.len() < target_bytes {
        out.push_str(unit);
    }
    out
}

#[test]
fn incremental_tokenization_is_token_exact_for_tool_return() {
    let Some(tokenizer) = tokenizer() else {
        return;
    };
    let big_user = long_text(48_000);
    let first = build_prompt(&tokenizer, &first_request(&big_user), true).expect("first prompt");
    let tool_result = format!(
        "fn main() {{ println!(\"héllo 🌍\"); }}\n{}",
        long_text(2_000)
    );
    let follow = build_prompt(
        &tokenizer,
        &follow_up_request(&big_user, &tool_result, Some("Let me inspect the file.")),
        true,
    )
    .expect("follow-up prompt");
    assert!(
        follow.canonical.starts_with(&first.canonical),
        "previous canonical prompt must be an exact byte prefix of the tool-return prompt"
    );

    let mut cache = PromptPrefixCache::new(8);
    let scope = scope_for(&tokenizer, 42, None);
    let full = cache
        .encode_prompt(
            &tokenizer,
            scope,
            &first.canonical,
            first.system_tools_byte_end,
        )
        .expect("full encode");
    assert!(!full.reused);
    assert_eq!(full.tokens, first.tokens);
    assert_eq!(full.system_tools_page, first.system_tools_page);

    let incremental = cache
        .encode_prompt(
            &tokenizer,
            scope,
            &follow.canonical,
            follow.system_tools_byte_end,
        )
        .expect("incremental encode");
    assert!(incremental.reused, "expected prefix reuse: {incremental:?}");
    assert_eq!(incremental.fallback_reason, None);
    assert_eq!(
        incremental.tokens, follow.tokens,
        "incremental tokens must equal full build_prompt tokens"
    );
    assert_eq!(incremental.system_tools_page, follow.system_tools_page);
    assert!(incremental.reused_tokens > 0);
    assert!(
        incremental.reused_tokens * 10 >= follow.tokens.len() * 9,
        "expected >=90% of tokens reused, got {} of {}",
        incremental.reused_tokens,
        follow.tokens.len()
    );
    assert!(
        incremental.tokenized_bytes < follow.canonical.len() / 4,
        "tokenized bytes {} vs full {}",
        incremental.tokenized_bytes,
        follow.canonical.len()
    );
    let stats = cache.stats();
    assert_eq!(stats.hits, 1);
    assert_eq!(stats.misses, 1);
    assert_eq!(stats.fallbacks, 0);
    assert_eq!(stats.full_encodes, 1);
}

#[test]
fn incremental_parity_with_and_without_thinking_and_unicode_suffix() {
    let Some(tokenizer) = tokenizer() else {
        return;
    };
    let big_user = long_text(12_000);
    for thinking in [true, false] {
        for suffix in [
            "plain ASCII result",
            "  leading spaces\n\nnewlines\tand tabs  ",
            "unicode: héllo 🌍 世界 e\u{301} combining",
            "<｜User｜> marker-like text inside tool output </think><think>",
            "numbers 1234567890 and punctuation !@#$%^&*()_+-=[]{}|;:'\",.<>/?",
        ] {
            let first = build_prompt(&tokenizer, &first_request(&big_user), thinking)
                .expect("first prompt");
            let follow = build_prompt(
                &tokenizer,
                &follow_up_request(&big_user, suffix, None),
                thinking,
            )
            .expect("follow-up prompt");
            assert!(follow.canonical.starts_with(&first.canonical));
            let mut cache = PromptPrefixCache::new(8);
            let scope = scope_for(&tokenizer, 7, None);
            let a = cache
                .encode_prompt(
                    &tokenizer,
                    scope,
                    &first.canonical,
                    first.system_tools_byte_end,
                )
                .expect("first encode");
            let b = cache
                .encode_prompt(
                    &tokenizer,
                    scope,
                    &follow.canonical,
                    follow.system_tools_byte_end,
                )
                .expect("follow encode");
            assert_eq!(
                a.tokens, first.tokens,
                "thinking={thinking} suffix={suffix:?}"
            );
            assert_eq!(
                b.tokens, follow.tokens,
                "thinking={thinking} suffix={suffix:?} reused={} reason={:?}",
                b.reused, b.fallback_reason
            );
            assert_eq!(b.system_tools_page, follow.system_tools_page);
        }
    }
}

#[test]
fn scope_changes_and_changed_history_do_not_reuse_across_tenants() {
    let Some(tokenizer) = tokenizer() else {
        return;
    };
    let big_user = long_text(4_000);
    let first = build_prompt(&tokenizer, &first_request(&big_user), true).expect("first");
    let follow = build_prompt(
        &tokenizer,
        &follow_up_request(&big_user, "tool output", None),
        true,
    )
    .expect("follow");
    let mut cache = PromptPrefixCache::new(8);
    let s1 = scope_for(&tokenizer, 1, None);
    let _ = cache
        .encode_prompt(
            &tokenizer,
            s1,
            &first.canonical,
            first.system_tools_byte_end,
        )
        .expect("encode first");
    // Different user must not reuse another tenant's cached prompt.
    let s2 = scope_for(&tokenizer, 2, None);
    let other_user = cache
        .encode_prompt(
            &tokenizer,
            s2,
            &follow.canonical,
            follow.system_tools_byte_end,
        )
        .expect("encode other user");
    assert!(!other_user.reused);
    assert_eq!(other_user.tokens, follow.tokens);
    // Different session id is a separate scope.
    let s3 = scope_for(&tokenizer, 1, Some([3u8; 16]));
    let other_session = cache
        .encode_prompt(
            &tokenizer,
            s3,
            &follow.canonical,
            follow.system_tools_byte_end,
        )
        .expect("encode other session");
    assert!(!other_session.reused);
    assert_eq!(other_session.tokens, follow.tokens);
    // Same scope reuses.
    let same = cache
        .encode_prompt(
            &tokenizer,
            s1,
            &follow.canonical,
            follow.system_tools_byte_end,
        )
        .expect("encode same scope");
    assert!(same.reused);
    assert_eq!(same.tokens, follow.tokens);

    // Changed earlier message breaks the exact prefix; full encode fallback.
    let changed_user = format!("CHANGED {big_user}");
    let changed = build_prompt(
        &tokenizer,
        &follow_up_request(&changed_user, "tool output", None),
        true,
    )
    .expect("changed");
    let miss = cache
        .encode_prompt(
            &tokenizer,
            s1,
            &changed.canonical,
            changed.system_tools_byte_end,
        )
        .expect("encode changed");
    assert!(!miss.reused);
    assert_eq!(miss.tokens, changed.tokens);
}

#[test]
fn changed_system_boundary_falls_back_to_verified_full_encode() {
    let Some(tokenizer) = tokenizer() else {
        return;
    };
    let big_user = long_text(4_000);
    let first = build_prompt(&tokenizer, &first_request(&big_user), true).expect("first");
    let mut request = follow_up_request(&big_user, "tool output", None);
    request.tools = Some(vec![serde_json::json!({
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a file with a much longer description so the static system+tools block changes length",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"]
            }
        }
    })]);
    let changed_tools = build_prompt(&tokenizer, &request, true).expect("changed tools");
    let mut cache = PromptPrefixCache::new(8);
    let scope = scope_for(&tokenizer, 9, None);
    let a = cache
        .encode_prompt(
            &tokenizer,
            scope,
            &first.canonical,
            first.system_tools_byte_end,
        )
        .expect("first");
    assert_eq!(a.tokens, first.tokens);
    // The system block changed (tools differ), so the new prompt is not a
    // prefix extension of the old one; full verified encode must match.
    let b = cache
        .encode_prompt(
            &tokenizer,
            scope,
            &changed_tools.canonical,
            changed_tools.system_tools_byte_end,
        )
        .expect("changed tools");
    assert_eq!(b.tokens, changed_tools.tokens);
    assert_eq!(b.system_tools_page, changed_tools.system_tools_page);
}

#[test]
fn image_prompts_and_bounded_lru_never_lose_exactness() {
    let Some(tokenizer) = tokenizer() else {
        return;
    };
    let mut cache = PromptPrefixCache::new(2);
    let scope = scope_for(&tokenizer, 3, None);
    let prompts = [
        "<｜begin▁of▁sentence｜>alpha",
        "<｜begin▁of▁sentence｜>beta",
        "<｜begin▁of▁sentence｜>gamma",
    ];
    for prompt in prompts {
        let out = cache
            .encode_prompt(&tokenizer, scope, prompt, None)
            .expect("encode");
        assert_eq!(out.tokens, tokenizer.encode(prompt).expect("full"));
    }
    assert!(cache.len() <= 2);
    let with_image = "<｜begin▁of▁sentence｜><｜User｜>look <｜deepseek_image｜>";
    let out = cache
        .encode_prompt(&tokenizer, scope, with_image, None)
        .expect("image encode");
    assert_eq!(
        out.tokens,
        tokenizer.encode(with_image).expect("full image")
    );
}

#[test]
fn long_prefix_reuse_reduces_tokenized_bytes() {
    let Some(tokenizer) = tokenizer() else {
        return;
    };
    let big_user = long_text(120_000);
    let first = build_prompt(&tokenizer, &first_request(&big_user), true).expect("first");
    let follow = build_prompt(
        &tokenizer,
        &follow_up_request(&big_user, "short tool output", Some("reasoning")),
        true,
    )
    .expect("follow");
    assert!(follow.canonical.starts_with(&first.canonical));
    let mut cache = PromptPrefixCache::new(4);
    let scope = scope_for(&tokenizer, 5, None);
    let t0 = Instant::now();
    let a = cache
        .encode_prompt(
            &tokenizer,
            scope,
            &first.canonical,
            first.system_tools_byte_end,
        )
        .expect("first");
    let first_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(a.tokens, first.tokens);
    let t1 = Instant::now();
    let b = cache
        .encode_prompt(
            &tokenizer,
            scope,
            &follow.canonical,
            follow.system_tools_byte_end,
        )
        .expect("follow");
    let incremental_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert!(b.reused, "expected reuse: {b:?}");
    assert_eq!(b.tokens, follow.tokens);
    assert_eq!(b.system_tools_page, follow.system_tools_page);
    assert!(
        b.tokenized_bytes * 20 < follow.canonical.len(),
        "tokenized {} of {} bytes",
        b.tokenized_bytes,
        follow.canonical.len()
    );
    eprintln!(
        "prefix_tokens={} full_tokens={} first_encode_ms={:.1} incremental_ms={:.1} tokenized_bytes={} canonical_bytes={}",
        first.tokens.len(),
        follow.tokens.len(),
        first_ms,
        incremental_ms,
        b.tokenized_bytes,
        follow.canonical.len()
    );
}

#[test]
#[ignore]
fn parity_and_speed_at_409_600_tokens() {
    let Some(tokenizer) = tokenizer() else {
        return;
    };
    // ~409.6k tokens of realistic repeated text (~1.64 MB).
    let mut big_user = long_text(1_640_000);
    big_user.push_str("\nend of context");
    let first = build_prompt(&tokenizer, &first_request(&big_user), true).expect("first");
    assert!(
        first.tokens.len() >= 409_600,
        "need >=409.6k tokens, got {}",
        first.tokens.len()
    );
    let follow = build_prompt(
        &tokenizer,
        &follow_up_request(&big_user, "tool result: ok", Some("reasoning")),
        true,
    )
    .expect("follow");
    assert!(follow.canonical.starts_with(&first.canonical));
    let mut cache = PromptPrefixCache::new(4);
    let scope = scope_for(&tokenizer, 11, None);
    let t0 = Instant::now();
    let a = cache
        .encode_prompt(
            &tokenizer,
            scope,
            &first.canonical,
            first.system_tools_byte_end,
        )
        .expect("first");
    let full_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(a.tokens, first.tokens);
    let t1 = Instant::now();
    let b = cache
        .encode_prompt(
            &tokenizer,
            scope,
            &follow.canonical,
            follow.system_tools_byte_end,
        )
        .expect("follow");
    let incremental_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert!(b.reused);
    assert_eq!(b.tokens, follow.tokens);
    assert_eq!(b.system_tools_page, follow.system_tools_page);
    eprintln!(
        "409.6k parity ok: prefix_tokens={} follow_tokens={} full_ms={:.1} incremental_ms={:.1} tokenized_bytes={} canonical_bytes={}",
        first.tokens.len(),
        follow.tokens.len(),
        full_ms,
        incremental_ms,
        b.tokenized_bytes,
        follow.canonical.len()
    );
}
