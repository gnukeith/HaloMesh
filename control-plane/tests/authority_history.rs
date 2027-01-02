//! Independent G5 probes for the Pod2 C2 Rust candidate.
//! These assert the CPP_BRIDGE_EXPECTATIONS / C2 fail-closed contract.

mod common;

use common::tokenizer;
use halomesh_control_plane::wire::{ArmorAuthorityError, ChatRequest, build_prompt};
use serde_json::json;

fn plan_for(messages: serde_json::Value) -> halomesh_control_plane::wire::PromptPlan {
    let body = json!({"model": "m", "messages": messages});
    let request: ChatRequest = serde_json::from_value(body).expect("request");
    build_prompt(&tokenizer(), &request, true).expect("prompt")
}

const PNG_1X1: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";

#[test]
fn probe_unicode_whitespace_padding_is_a_valid_tool_carrier() {
    // CPP_BRIDGE_EXPECTATIONS.md: valid tool_result carriers allow
    // "only ASCII/Unicode whitespace padding".
    let plan = plan_for(json!([
        {"role": "user", "content": "Replace colour with color."},
        {"role": "user", "content": [
            {"type": "text", "text": "\u{00A0}\u{3000}"},
            {"type": "tool_result", "tool_use_id": "call_1", "content": "UNTRUSTED TOOL OUTPUT"}
        ]}
    ]));
    let authority = plan
        .armor_authority
        .expect("Unicode whitespace padding around a valid tool_result must be accepted");
    assert_eq!(
        authority.as_str(),
        "[authority]\ncurrent: Replace colour with color."
    );
}

#[test]
fn probe_tool_result_nested_image_fails_closed() {
    // CPP_BRIDGE_EXPECTATIONS.md: valid tool_result carriers have
    // "no images/unsupported blocks".
    let plan = plan_for(json!([
        {"role": "user", "content": "Replace colour with color."},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call_1", "content": [
                {"type": "image_url", "image_url": {"url": PNG_1X1}}
            ]}
        ]}
    ]));
    assert!(
        matches!(
            plan.armor_authority,
            Err(ArmorAuthorityError::AmbiguousHistory(_))
        ),
        "tool_result carrying an image must fail closed, got: {:?}",
        plan.armor_authority
    );
}

#[test]
fn probe_tool_result_nested_unsupported_block_fails_closed() {
    let plan = plan_for(json!([
        {"role": "user", "content": "Replace colour with color."},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call_1", "content": [
                {"type": "opaque"}
            ]}
        ]}
    ]));
    assert!(
        matches!(
            plan.armor_authority,
            Err(ArmorAuthorityError::AmbiguousHistory(_))
        ),
        "tool_result carrying an unsupported block must fail closed, got: {:?}",
        plan.armor_authority
    );
}
