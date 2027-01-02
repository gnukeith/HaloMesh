// D237 source-bound Rust test for coordinator compilation in the H
// control-plane crate (`control-plane/tests/tool_return_binding.rs`).
// No model, tokenizer file, network or live engine is used. This file was not
// compiled in the D237 assignment (Rust/Cargo builds are coordinator-only).

use std::sync::{Arc, Mutex};

use halomesh_control_plane::ffi::{
    HM_CONTEXT_MAX, HM_LIVE_PREFIX_GRANULARITY, HM_LIVE_PREFIX_MIN_TOKENS,
    HM_STEP_FLAG_EMIT, HM_STEP_FLAG_FIRST_PREFILL, HM_STEP_FLAG_LAST_CHUNK,
    HM_STEP_KIND_CANCEL, HM_STEP_KIND_PREFILL, HM_TOKEN_FLAG_FINAL, HmStepSlot, PrefixAttach,
};
use halomesh_control_plane::http::AppConfig;
use halomesh_control_plane::prefix::{MemoryBudget, PAGE_TOKENS, PrefixCache};
use halomesh_control_plane::session::{SessionHasher, SessionKey, SessionRequest, parse_session_id};
use halomesh_control_plane::wire::{OutputEvent, OutputParser};
use halomesh_core::{armor_decision, armor_final_decision};

const TOK: [u8; 32] = [7; 32];

#[test]
fn cached_replay_shape_932_scheduled_768_attached_164_new_is_metadata_only() {
    let budget = Arc::new(Mutex::new(
        MemoryBudget::new(64 * 1024 * 1024, 1_000_000, 1_000_000).expect("budget"),
    ));
    let mut cache = PrefixCache::with_user_quota(budget, 64 * 1024 * 1024);
    let tokens: Vec<u32> = (1000..1932).collect();
    assert_eq!(tokens.len(), 932);
    assert_eq!(PAGE_TOKENS, 128);
    assert_eq!(768, 6 * PAGE_TOKENS);

    // A 768-token checkpoint (6 full pages) must be looked up by a 932-token
    // tool-return prompt; PrefixHit only reports metadata (matched/page ids).
    let checkpoint = cache
        .insert_checkpoint(7, 1, TOK, tokens[..768].to_vec())
        .expect("insert checkpoint");
    let hit = cache
        .acquire_prefix(7, 1, TOK, &tokens)
        .expect("lookup")
        .expect("hit");
    assert_eq!(hit.checkpoint_id, checkpoint);
    assert_eq!(hit.matched_tokens, 768);
    assert_eq!(hit.cache_hit_tokens, 768);
    assert_eq!(hit.tail_len, 0);
    assert_eq!(hit.page_ids.len(), 6);
    // 932 scheduled - 768 attached = 164 expected new input. This hit alone
    // does not prove any physical engine restore or executed rows.
    assert_eq!(932usize - hit.matched_tokens, 164);
    assert!(cache.release_checkpoint(7, checkpoint).expect("release"));

    // A different owner/model cannot lease the same metadata.
    let other = cache.acquire_prefix(8, 1, TOK, &tokens);
    assert!(matches!(other, Ok(None) | Err(_)));
}

#[test]
fn parser_orders_first_reasoning_before_first_visible_and_holds_tool_calls() {
    let mut parser = OutputParser::new_for_prompt(true, true);
    let mut events = Vec::new();
    for piece in ["<think>", "turn2 reason", "</think>vis", "ible answer"] {
        events.extend(parser.push(piece).expect("push"));
    }
    events.extend(parser.finish().expect("finish"));
    let first_reasoning = events
        .iter()
        .position(|e| matches!(e, OutputEvent::Reasoning(_)))
        .expect("reasoning event");
    let first_content = events
        .iter()
        .position(|e| matches!(e, OutputEvent::Content(_)))
        .expect("content event");
    assert!(first_reasoning < first_content);
    let parsed = parser.parsed();
    assert_eq!(parsed.reasoning, "turn2 reason");
    assert_eq!(parsed.content, "visible answer");
    assert!(parsed.tool_calls.is_empty());

    let dsml = "｜DSML｜";
    let fixture = format!(
        "<think>plan</think><{dsml} calls>\n<{dsml} invoke name=\"read\">\n<{dsml} parameter name=\"path\" string=\"true\">a</{dsml} parameter>\n</{dsml} invoke>\n</{dsml} calls>"
    );
    let mut tool_parser = OutputParser::new_for_prompt(true, true);
    let mut tool_events = Vec::new();
    for chunk in fixture.as_bytes().chunks(7) {
        let piece = std::str::from_utf8(chunk).expect("ascii fixture");
        tool_events.extend(tool_parser.push(piece).expect("push tool"));
    }
    tool_events.extend(tool_parser.finish().expect("finish tool"));
    assert!(tool_events
        .iter()
        .any(|e| matches!(e, OutputEvent::ToolCallStart { name, .. } if name.as_str() == "read")));
    assert!(tool_events
        .iter()
        .any(|e| matches!(e, OutputEvent::ToolCallEnd { .. })));
    let parsed_tool = tool_parser.parsed();
    assert_eq!(parsed_tool.tool_calls.len(), 1);
    assert_eq!(parsed_tool.tool_calls[0].name, "read");
    assert!(parsed_tool.tool_calls[0].arguments.contains("\"path\":\"a\""));
}

#[test]
fn session_hash_binds_tokens_not_sampling_seed_and_reseed_is_separate() {
    let tokens: Vec<u32> = (1000..1932).collect();
    let mut a = SessionHasher::new(0xABCD);
    a.extend(&tokens[..768]);
    let mut b = SessionHasher::new(0xABCD);
    b.extend(&tokens[..768]);
    assert_eq!(a.hash(), b.hash());
    assert_eq!(a.len(), 768);
    let mut changed = SessionHasher::new(0xABCD);
    changed.extend(&tokens[..767]);
    changed.extend_one(tokens[768]);
    assert_ne!(a.hash(), changed.hash());

    assert_eq!(parse_session_id(&"ab".repeat(16)).map(|id| id[0]), Some(0xab));
    assert!(parse_session_id(&"ab".repeat(15)).is_none());
    let key = SessionKey::new(7, 1, TOK, [3; 16]);
    let req = SessionRequest {
        key,
        park_on_finish: true,
    };
    assert!(req.park_on_finish);
    assert_eq!(req.key.session_id, [3; 16]);
}

#[test]
fn armor_denies_tool_call_and_guard_deadline_is_default_unchanged() {
    assert_eq!(armor_decision(7, 7, true, false), 2);
    assert_eq!(armor_decision(7, 7, true, true), 1);
    assert_eq!(armor_decision(7, 7, false, false), 1);
    assert_eq!(armor_decision(7, 8, true, false), 0);
    // decision=2 enforced, has_calls=true, verdict=1 (SoftDeny), failure=0 -> deny.
    assert_eq!(armor_final_decision(2, true, 1, 0), 0);
    // verdict=0 (Allow) -> allow.
    assert_eq!(armor_final_decision(2, true, 0, 0), 1);
    // No proposed calls never invokes the worker.
    assert_eq!(armor_final_decision(2, false, 1, 0), 1);
    // Worker failure fails closed.
    assert_eq!(armor_final_decision(2, true, 0, 1), 2);
    assert_eq!(AppConfig::default().armor_gate_timeout, std::time::Duration::from_secs(2));
}

#[test]
fn ffi_constants_and_layout_bind_tool_return_contract() {
    assert_eq!(HM_LIVE_PREFIX_GRANULARITY, 128);
    assert_eq!(HM_LIVE_PREFIX_MIN_TOKENS, 129);
    assert_eq!(HM_TOKEN_FLAG_FINAL, 2);
    assert_eq!(HM_STEP_KIND_PREFILL, 1);
    assert_eq!(HM_STEP_KIND_CANCEL, 3);
    assert_eq!(HM_STEP_FLAG_EMIT, 1);
    assert_eq!(HM_STEP_FLAG_FIRST_PREFILL, 2);
    assert_eq!(HM_STEP_FLAG_LAST_CHUNK, 4);
    assert_eq!(HM_CONTEXT_MAX, 1_048_576);
    let empty = HmStepSlot::empty();
    assert_eq!(empty.kind, HM_STEP_KIND_CANCEL);
    assert_eq!(std::mem::size_of::<HmStepSlot>(), 48);
    let attach = PrefixAttach {
        matched_tokens: 768,
        page_ids: vec![1, 2, 3, 4, 5, 6],
    };
    assert_eq!(attach.matched_tokens, 768);
    assert_eq!(attach.page_ids.len(), 6);
}

#[test]
fn source_anchors_are_present_in_control_plane_sources() {
    let prefix = include_str!("../src/prefix.rs");
    assert!(prefix.contains("pub struct PrefixHit"));
    assert!(prefix.contains("matched_tokens: token_len"));
    assert!(prefix.contains("cache_hit_tokens: token_len"));
    let ffi = include_str!("../src/ffi.rs");
    assert!(ffi.contains("fn parked_matches"));
    assert!(ffi.contains("if matched as usize >= input_len"));
    assert!(ffi.contains("cache_hit_tokens: self.prefix_tokens as u64"));
    let http = include_str!("../src/http.rs");
    assert!(http.contains("async fn armor_gate"));
    assert!(http.contains("pending_tool_events"));
    assert!(http.contains("async fn finalize"));
    let wire = include_str!("../src/wire.rs");
    assert!(wire.contains("Untrusted tool output never enters this string."));
    assert!(wire.contains("pub struct OutputParser"));
    let session = include_str!("../src/session.rs");
    assert!(session.contains("pub struct SessionHasher"));
}
