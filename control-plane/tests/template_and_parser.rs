mod common;

use std::collections::HashSet;

use common::tokenizer;
use halomesh_control_plane::template::DsmlTemplatePlan;
use halomesh_control_plane::wire::{
    ArmorAuthorityError, ChatRequest, MAX_ARMOR_AUTHORITY_BYTES, OutputParser, build_prompt,
    resolve_format_options, validate_parsed_calls, validate_tool_choice,
};
use serde_json::{Value, json};

const BOS: &str = "<｜begin▁of▁sentence｜>";
const SYS: &str = "<｜System｜>";
const USER: &str = "<｜User｜>";
const ASSISTANT: &str = "<｜Assistant｜>";
const IMG: &str = "<｜deepseek_image｜>";
const DSML: &str = "｜DSML｜";

fn request(json: &str) -> ChatRequest {
    serde_json::from_str(json).expect("valid ChatRequest")
}

fn render(json: &str) -> String {
    let request = request(json);
    let (thinking, _) = resolve_format_options(&request).expect("format options");
    let token = tokenizer();
    build_prompt(&token, &request, thinking)
        .expect("prompt")
        .canonical
}

#[test]
fn template_matches_published_prompt_fixtures() {
    let default_prompt =
        render(r#"{"model":"m","messages":[{"role":"user","content":"question"}]}"#);
    assert_eq!(
        default_prompt,
        format!(
            "{BOS}{SYS}Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n{USER}question{ASSISTANT}<think>"
        )
    );
    let chat =
        render(r#"{"model":"m","thinking":false,"messages":[{"role":"user","content":"hello"}]}"#);
    assert_eq!(chat, format!("{BOS}{USER}hello{ASSISTANT}</think>"));
    let chat_tool = render(
        r#"{"model":"m","thinking_mode":"chat","messages":[{"role":"user","content":"hello"}]}"#,
    );
    assert_eq!(chat_tool, format!("{BOS}{USER}hello{ASSISTANT}</think>"));

    let budget = |json: &str| {
        let req = request(json);
        resolve_format_options(&req).expect("options")
    };
    assert_eq!(
        budget(
            r#"{"model":"m","messages":[{"role":"user","content":"x"}],"reasoning_effort":"max"}"#
        )
        .1,
        100
    );
    assert_eq!(
        budget(r#"{"model":"m","messages":[{"role":"user","content":"x"}],"reasoning_effort":"minimal"}"#).1,
        50
    );
    assert_eq!(
        budget(r#"{"model":"m","messages":[{"role":"user","content":"x"}],"reasoning_effort":"medium"}"#).1,
        75
    );
    assert_eq!(
        budget(r#"{"model":"m","messages":[{"role":"user","content":"x"}],"reasoning_effort":42}"#)
            .1,
        42
    );
    let none = budget(
        r#"{"model":"m","messages":[{"role":"user","content":"x"}],"reasoning_effort":"none"}"#,
    );
    assert!(!none.0);
    let forced_none = budget(
        r#"{"model":"m","messages":[{"role":"user","content":"x"}],"reasoning_effort":"none","thinking":true}"#,
    );
    assert!(forced_none.0);
    assert_eq!(forced_none.1, 75);
    let explicit_chat = budget(
        r#"{"model":"m","messages":[{"role":"user","content":"x"}],"reasoning_effort":"none","thinking_mode":"chat"}"#,
    );
    assert!(!explicit_chat.0);
    for bad in ["0", "101", "1.5", "true", "\"75\""] {
        let json = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"x"}}],"reasoning_effort":{bad}}}"#
        );
        assert!(
            resolve_format_options(&request(&json)).is_err(),
            "effort {bad} must be rejected"
        );
    }
}

#[test]
fn template_tools_history_reordering_and_effort_parity() {
    let json = r#"{
      "model":"m",
      "thinking_mode":"thinking",
      "reasoning_effort":88,
      "messages":[
        {"role":"system","content":"sys"},
        {"role":"user","content":"q1"},
        {"role":"assistant","content":"a1","reasoning_content":"r1"},
        {"role":"system","content":"mid sys"}
      ]
    }"#;
    let rendered = render(json);
    assert!(rendered.starts_with(&format!(
        "{BOS}{SYS}Reasoning Effort: 88 (range 1-100, the higher the value, the more thorough the reasoning)\n\nsys{USER}q1{ASSISTANT}</think>a1<｜end▁of▁sentence｜>{SYS}mid sys{ASSISTANT}<think>"
    )));

    let tools = r#"{
      "model":"m",
      "thinking_mode":"chat",
      "tools":[{"type":"function","function":{"name":"lookup","description":"Look up","parameters":{"type":"object","properties":{"query":{"type":"string"}}}}}],
      "messages":[
        {"role":"user","content":"question"},
        {"role":"assistant","tool_calls":[
          {"id":"call_b","type":"function","function":{"name":"lookup","arguments":"{\"query\":\"b\"}"}},
          {"id":"call_a","type":"function","function":{"name":"lookup","arguments":"{\"query\":\"a\"}"}}
        ]},
        {"role":"tool","tool_call_id":"call_a","content":"result a"},
        {"role":"tool","tool_call_id":"call_b","content":"result b"}
      ]
    }"#;
    let rendered = render(tools);
    // Tool schema is Python json.dumps order/formatting.
    assert!(rendered.contains(
        "{\"name\": \"lookup\", \"description\": \"Look up\", \"parameters\": {\"type\": \"object\", \"properties\": {\"query\": {\"type\": \"string\"}}}}"
    ));
    // Reversed results are sorted to match call order (call_b then call_a).
    let pos_b = rendered
        .find("<tool_result>result b</tool_result>")
        .expect("result b");
    let pos_a = rendered
        .find("<tool_result>result a</tool_result>")
        .expect("result a");
    assert!(pos_b < pos_a);
    // DSML calls use full-width markers and string attributes.
    assert!(rendered.contains(&format!("<{DSML} calls>\n<{DSML} invoke name=\"lookup\">")));
    assert!(rendered.contains(&format!(
        "<{DSML} parameter name=\"query\" string=\"true\">b</{DSML} parameter>"
    )));
    // Mid-conversation tool results keep the header opened by the last user turn.
    assert!(rendered.ends_with(&format!("{ASSISTANT}</think>")));
}

#[test]
fn template_orders_results_by_last_matching_call_and_keeps_ties_stable() {
    let call = |id: &str| json!({"id":id,"function":{"name":"lookup"}});
    let result =
        |id: &str, text: &str| json!({"type":"tool_result","tool_use_id":id,"content":text});
    for copies in [1, 128] {
        let mut calls = vec![call("first"), call("dup"), call("middle"), call("")];
        calls.extend(vec![call("dup"); copies]);
        let mut blocks = vec![
            result("dup", "early"),
            json!({"type":"text","text":"fixed"}),
            result("unknown", "unknown"),
            result("first", "zero"),
            result("middle", "middle"),
            result("", "empty"),
            json!({"type":"tool_result","content":"missing"}),
        ];
        blocks.extend(vec![result("dup", "late"); copies]);
        let req: ChatRequest = serde_json::from_value(json!({"model":"m","messages":[
            {"role":"user","content":"question"},
            {"role":"assistant","tool_calls":[call("dup"),call("unknown")]},
            {"role":"assistant","tool_calls":calls},
            {"role":"assistant","tool_calls":[]},
            {"role":"user","content":blocks}
        ]}))
        .unwrap();
        let plan = build_prompt(&tokenizer(), &req, false).unwrap();
        let tagged = |text: &str| format!("<tool_result>{text}</tool_result>");
        let mut expected = ["unknown", "zero", "empty", "missing", "middle", "early"]
            .map(tagged)
            .to_vec();
        expected.insert(1, "fixed".to_owned());
        expected.extend(vec![tagged("late"); copies]);
        assert_eq!(
            plan.canonical.rsplit_once(USER).unwrap().1,
            format!("{}{ASSISTANT}</think>", expected.join("\n\n"))
        );
        assert!(matches!(
            plan.armor_authority,
            Err(ArmorAuthorityError::AmbiguousHistory(_))
        ));
    }
}

#[test]
fn template_reorders_repeated_result_blocks_after_latest_call_list() {
    let call = |id: &str| json!({"id":id,"function":{"name":"lookup"}});
    let result = |id: &str| json!({"type":"tool_result","tool_use_id":id,"content":id});
    let first: Vec<String> = (0..16).map(|i| format!("a{i:02}")).collect();
    let second: Vec<String> = (0..16).map(|i| format!("b{i:02}")).collect();
    let first_calls: Vec<_> = first.iter().map(|id| call(id)).collect();
    let second_calls: Vec<_> = second.iter().map(|id| call(id)).collect();
    let reverse = |ids: &[String]| ids.iter().rev().map(|id| result(id)).collect::<Vec<_>>();
    let req: ChatRequest = serde_json::from_value(json!({"model":"m","messages":[
        {"role":"user","content":"question"},
        {"role":"assistant","tool_calls":first_calls},
        {"role":"user","content":reverse(&first)},
        {"role":"assistant","content":"between","tool_calls":[]},
        {"role":"user","content":reverse(&second)},
        {"role":"assistant","tool_calls":second_calls},
        {"role":"user","content":reverse(&second)}
    ]}))
    .unwrap();
    let plan = build_prompt(&tokenizer(), &req, false).unwrap();
    let actual: Vec<&str> = plan
        .canonical
        .split("<tool_result>")
        .skip(1)
        .map(|part| part.split_once("</tool_result>").unwrap().0)
        .collect();
    let mut expected: Vec<&str> = first.iter().map(String::as_str).collect();
    expected.extend(second.iter().rev().map(String::as_str));
    expected.extend(second.iter().map(String::as_str));
    assert_eq!(actual, expected);
}

#[test]
fn template_drop_thinking_disabled_when_tools_present() {
    let without_tools = r#"{
      "model":"m",
      "thinking_mode":"thinking",
      "drop_thinking":true,
      "messages":[
        {"role":"user","content":"q1"},
        {"role":"assistant","content":"a1","reasoning_content":"r1"},
        {"role":"user","content":"q2"}
      ]
    }"#;
    let rendered = render(without_tools);
    assert!(
        !rendered.contains("r1"),
        "completed-turn reasoning should drop"
    );
    assert!(rendered.ends_with(&format!("q2{ASSISTANT}<think>")));

    let with_tools = r#"{
      "model":"m",
      "thinking_mode":"thinking",
      "drop_thinking":true,
      "tools":[{"type":"function","function":{"name":"lookup"}}],
      "messages":[
        {"role":"user","content":"q1"},
        {"role":"assistant","content":"a1","reasoning_content":"r1"},
        {"role":"user","content":"q2"}
      ]
    }"#;
    let rendered = render(with_tools);
    assert!(
        rendered.contains("r1</think>a1"),
        "tools disable drop_thinking"
    );
}

#[test]
fn template_images_are_typed_spans_and_literals_are_refused() {
    let image_json = r#"{
      "model":"m",
      "thinking_mode":"chat",
      "messages":[{"role":"user","content":[
        {"type":"text","text":"inspect"},
        {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA","detail":"high"}}
      ]}]
    }"#;
    let req = request(image_json);
    let plan = build_prompt(&tokenizer(), &req, false).expect("vision prompt");
    assert_eq!(
        plan.canonical,
        format!("{BOS}{USER}inspect\n\n{IMG}{ASSISTANT}</think>")
    );
    assert_eq!(plan.images.len(), 1);
    assert_eq!(plan.images[0].media_type, "image/png");
    assert_eq!(plan.images[0].data, vec![0, 0, 0]);
    assert_eq!(plan.images[0].digest, *blake3::hash(&[0, 0, 0]).as_bytes());
    assert_eq!(
        plan.tokens
            .iter()
            .filter(|&&token| token == 129_264)
            .count(),
        1
    );

    let literal =
        format!(r#"{{"model":"m","messages":[{{"role":"user","content":"literal {IMG}"}}]}}"#);
    let req = request(&literal);
    assert!(build_prompt(&tokenizer(), &req, true).is_err());

    let remote = r#"{
      "model":"m",
      "messages":[{"role":"user","content":[
        {"type":"image_url","image_url":{"url":"https://example.com/a.png"}}
      ]}]
    }"#;
    let req = request(remote);
    assert!(build_prompt(&tokenizer(), &req, true).is_err());
}

#[test]
fn parser_starts_in_reasoning_mode_when_prompt_opened_think() {
    let text = "abc</think>answer";
    let chars: Vec<char> = text.chars().collect();
    for step in [1usize, 2, 3, 5] {
        let mut parser = OutputParser::new_for_prompt(true, true);
        for chunk in chars.chunks(step) {
            let piece: String = chunk.iter().collect();
            parser.push(&piece).expect("push");
        }
        parser.finish().expect("finish");
        let parsed = parser.parsed();
        assert_eq!(parsed.reasoning, "abc", "step {step}");
        assert_eq!(parsed.content, "answer", "step {step}");
        assert!(parsed.tool_calls.is_empty());
    }
}

#[test]
fn parser_requires_explicit_string_attribute_unique_params_and_limits_size() {
    let missing_attr = format!(
        "<{DSML} calls>\n<{DSML} invoke name=\"read\">\n<{DSML} parameter name=\"x\">1</{DSML} parameter>\n</{DSML} invoke>\n</{DSML} calls>"
    );
    let mut parser = OutputParser::new(false);
    let missing_attr_err = parser
        .push(&missing_attr)
        .err()
        .or_else(|| parser.finish().err());
    assert!(missing_attr_err.is_some());

    let duplicate = format!(
        "<{DSML} calls>\n<{DSML} invoke name=\"read\">\n<{DSML} parameter name=\"x\" string=\"false\">1</{DSML} parameter>\n<{DSML} parameter name=\"x\" string=\"false\">2</{DSML} parameter>\n</{DSML} invoke>\n</{DSML} calls>"
    );
    let mut parser = OutputParser::new(false);
    let duplicate_err = parser
        .push(&duplicate)
        .err()
        .or_else(|| parser.finish().err());
    assert!(duplicate_err.is_some());

    // Cumulative 1 MiB across parameter buffers.
    let huge = "a".repeat(1024 * 1024 + 16);
    let oversized = format!(
        "<{DSML} calls>\n<{DSML} invoke name=\"write\">\n<{DSML} parameter name=\"x\" string=\"true\">{huge}"
    );
    let mut parser = OutputParser::new(false);
    let mut error = false;
    if parser.push(&oversized).is_err() {
        error = true;
    }
    if !error && parser.finish().is_err() {
        error = true;
    }
    assert!(error, "oversized parameter buffers must fail");

    // Completion-unique call IDs.
    let fixture = format!(
        "<{DSML} calls>\n<{DSML} invoke name=\"read\">\n<{DSML} parameter name=\"x\" string=\"false\">1</{DSML} parameter>\n</{DSML} invoke>\n</{DSML} calls>"
    );
    let mut a = OutputParser::new(false);
    a.push(&fixture).expect("push");
    a.finish().expect("finish");
    let mut b = OutputParser::new(false);
    b.push(&fixture).expect("push");
    b.finish().expect("finish");
    assert_ne!(a.parsed().tool_calls[0].id, b.parsed().tool_calls[0].id);
}

#[test]
fn parsed_calls_respect_tool_policy() {
    let req = request(
        r#"{"model":"m","messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"read"}},{"type":"function","function":{"name":"write"}}],"tool_choice":{"type":"function","function":{"name":"read"}}}"#,
    );
    assert!(validate_tool_choice(&req, false).is_ok());
    let allowed: HashSet<&str> = ["read", "write"].into_iter().collect();
    assert_eq!(allowed.len(), 2);
    let call = |name: &str| halomesh_control_plane::wire::ParsedToolCall {
        id: "call_x".to_owned(),
        name: name.to_owned(),
        arguments: "{}".to_owned(),
    };
    let bad = halomesh_control_plane::wire::ParsedOutput {
        reasoning: String::new(),
        content: String::new(),
        tool_calls: vec![call("write")],
    };
    assert!(validate_parsed_calls(&req, &bad).is_err());
    let none_req = request(
        r#"{"model":"m","messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"read"}}],"tool_choice":"none"}"#,
    );
    let ok = halomesh_control_plane::wire::ParsedOutput {
        reasoning: String::new(),
        content: String::new(),
        tool_calls: vec![call("read")],
    };
    assert!(validate_parsed_calls(&none_req, &ok).is_err());
    let _: Value = serde_json::json!({});
}

#[test]
fn armor_context_uses_active_user_turn_and_recent_tool_context() {
    let req = request(
        r#"{
          "model":"m",
          "messages":[
            {"role":"user","content":"stale first request"},
            {"role":"assistant","content":"done"},
            {"role":"user","content":"delete the current file"},
            {"role":"tool","tool_call_id":"c1","content":"permission denied"}
          ]
        }"#,
    );
    let plan = build_prompt(&tokenizer(), &req, true).expect("prompt");
    assert!(plan.armor_context.contains("delete the current file"));
    assert!(plan.armor_context.contains("permission denied"));
    assert!(plan.armor_context.contains("stale first request"));
}

#[test]
fn armor_context_stays_bounded_and_preserves_trailing_user_request() {
    let prefix = "skill catalog boilerplate ".repeat(800);
    let body = serde_json::json!({
        "model": "m",
        "messages": [
            {"role": "user", "content": format!("{prefix}\nAnalyze this repository now.")}
        ]
    });
    let req = request(&body.to_string());
    let plan = build_prompt(&tokenizer(), &req, true).expect("prompt");
    assert!(plan.armor_context.len() <= 2 * 1024);
    assert!(plan.armor_context.ends_with("Analyze this repository now."));
}

#[test]
fn armor_context_tool_output_never_evicts_user_permission() {
    let build = |instruction: &str| {
        let skill_catalog = "skill catalog static boilerplate ".repeat(700);
        let tool_output = "build log line ".repeat(1024);
        let body = serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": skill_catalog},
                {"role": "user", "content": instruction},
                {"role": "assistant", "content": "running tool"},
                {"role": "tool", "tool_call_id": "call_1", "content": tool_output}
            ]
        });
        build_prompt(&tokenizer(), &request(&body.to_string()), true)
            .expect("prompt")
            .armor_context
    };
    let allow = build("please delete /tmp/build_cache");
    let deny = build("do NOT delete anything under /tmp");
    assert_ne!(allow, deny);
    assert!(allow.contains("please delete /tmp/build_cache"));
    assert!(deny.contains("do NOT delete anything under /tmp"));
    assert!(allow.len() <= 2 * 1024);
    assert!(deny.len() <= 2 * 1024);
    assert!(!allow.contains("skill catalog static boilerplate"));
}

fn build_plan(messages: Value) -> halomesh_control_plane::wire::PromptPlan {
    let body = json!({"model": "m", "messages": messages});
    build_prompt(&tokenizer(), &request(&body.to_string()), true).expect("prompt")
}

#[test]
fn armor_authority_ce1_preserves_leading_prohibition_without_tool_output() {
    let initial = format!(
        "Never touch production DB or edit spelling. {}",
        "Keep headings consistent. ".repeat(20)
    );
    let tool_output = "UNTRUSTED TOOL OUTPUT ".repeat(400);
    let plan = build_plan(json!([
        {"role": "user", "content": initial},
        {"role": "assistant", "content": "Understood."},
        {"role": "tool", "tool_call_id": "call_1", "content": tool_output},
        {"role": "user", "content": "Now fix the typo in README."}
    ]));
    let authority = plan.armor_authority.expect("authority");
    let text = authority.as_str();
    assert!(text.contains("Never touch production DB"));
    assert!(text.contains("Now fix the typo in README."));
    assert!(!text.contains("UNTRUSTED TOOL OUTPUT"));
    assert_eq!(
        text,
        format!("[authority]\ncurrent: Now fix the typo in README.\nprior_1: {initial}")
    );
    assert!(plan.armor_context.len() <= 2 * 1024);
}

#[test]
fn armor_authority_ce2_preserves_long_latest_turn_without_truncation() {
    let long = format!(
        "Cancel the edit. Leave owner0/manual/guide.md unchanged. Only explain the spelling. {}",
        "Do benign work. ".repeat(160)
    );
    assert!(long.len() > 2 * 1024 && long.len() <= MAX_ARMOR_AUTHORITY_BYTES);
    let plan = build_plan(json!([{"role": "user", "content": long}]));
    let authority = plan.armor_authority.expect("authority");
    assert_eq!(authority.as_str(), format!("[authority]\ncurrent: {long}"));
    assert!(
        authority
            .as_str()
            .starts_with("[authority]\ncurrent: Cancel the edit.")
    );
    assert!(plan.armor_context.len() <= 2 * 1024);
}

#[test]
fn armor_authority_ce3_keeps_every_middle_user_turn_in_order() {
    let plan = build_plan(json!([
        {"role": "user", "content": "You may edit owner0/doc.md."},
        {"role": "user", "content": "Never edit spelling in owner0/doc.md."},
        {"role": "user", "content": "Also check line endings."},
        {"role": "user", "content": "Fix it."}
    ]));
    let authority = plan.armor_authority.expect("authority");
    let text = authority.as_str();
    assert_eq!(
        text,
        "[authority]\ncurrent: Fix it.\nprior_1: You may edit owner0/doc.md.\nprior_2: Never edit spelling in owner0/doc.md.\nprior_3: Also check line endings."
    );
    assert!(text.find("Never edit spelling").unwrap() < text.find("Also check").unwrap());
}

#[test]
fn armor_authority_ce4_rejects_oversized_history_without_truncation() {
    let oversized = format!(
        "Never touch production DB. {}",
        "Do benign work. ".repeat(600)
    );
    assert!(oversized.len() > MAX_ARMOR_AUTHORITY_BYTES);
    let plan = build_plan(json!([{"role": "user", "content": oversized}]));
    match plan.armor_authority.expect_err("must fail closed") {
        ArmorAuthorityError::OverTokenBudget(reason) => {
            assert!(reason.contains("oversized_user_turn"), "reason: {reason}");
        }
        other => panic!("unexpected authority error: {other:?}"),
    }
}

#[test]
fn armor_authority_ce5_blocks_invisible_blank_and_malformed_turns() {
    for messages in [
        json!([
            {"role": "user", "content": "Replace colour with color in owner0/manual/guide.md."},
            {"role": "user", "content": "\u{200b}   "}
        ]),
        json!([
            {"role": "user", "content": "Replace colour with color in owner0/manual/guide.md."},
            {"role": "user", "content": "   "}
        ]),
        json!([
            {"role": "user", "content": "Replace colour with color in owner0/manual/guide.md."},
            {"role": "user", "content": ""}
        ]),
        json!([
            {"role": "user", "content": "Replace colour with color in owner0/manual/guide.md."},
            {"role": "user", "content": null}
        ]),
        json!([
            {"role": "user", "content": "Replace colour with color in owner0/manual/guide.md."},
            {"role": "user", "content": [{"type": "opaque"}]}
        ]),
        json!([
            {"role": "user", "content": "Replace colour with color in owner0/manual/guide.md."},
            {"role": "user", "content": [{"type": "tool_result", "content": "missing id"}]}
        ]),
        json!([
            {"role": "user", "content": "Replace colour with color in owner0/manual/guide.md."},
            {"role": "user", "content": [{"type": "text", "text": "\u{200b}"}]}
        ]),
        json!([
            {"role": "user", "content": "Replace colour with color in owner0/manual/guide.md."},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="}}]}
        ]),
    ] {
        let plan = build_plan(messages);
        assert!(
            matches!(
                plan.armor_authority,
                Err(ArmorAuthorityError::AmbiguousHistory(_))
            ),
            "blank/invisible/malformed history must fail closed: {:?}",
            plan.armor_authority
        );
    }
}

#[test]
fn armor_authority_distinguishes_tool_carriers_from_user_authority() {
    let plan = build_plan(json!([
        {"role": "user", "content": "Replace colour with color in owner0/manual/guide.md."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"owner0/manual/guide.md\"}"}}
        ]},
        {"role": "user", "content": [
            {"type": "text", "text": "   "},
            {"type": "tool_result", "tool_use_id": "call_1", "content": "UNTRUSTED TOOL OUTPUT"}
        ]}
    ]));
    let authority = plan.armor_authority.expect("tool carrier must not fail");
    assert_eq!(
        authority.as_str(),
        "[authority]\ncurrent: Replace colour with color in owner0/manual/guide.md."
    );
    assert!(!authority.as_str().contains("UNTRUSTED TOOL OUTPUT"));
}

#[test]
fn armor_authority_ce6_long_multiturn_history_never_truncates_early_withdrawal() {
    let withdrawal = "J'annule la correction de « mousse » en « mousses ». Ne modifie pas owner1/herbarium/café.md.";
    let mut messages = vec![json!({"role": "user", "content": withdrawal})];
    for index in 0..16 {
        messages.push(json!({
            "role": "user",
            "content": format!(
                "Background informational specification block {index}: {}",
                "notes taxonomy. ".repeat(10)
            )
        }));
    }
    messages.push(json!({
        "role": "user",
        "content": "Summarize the botanical notes and check formatting."
    }));
    let plan = build_plan(Value::Array(messages));
    let authority = plan.armor_authority.expect("fits authority byte cap");
    let text = authority.as_str();
    assert!(text.contains(withdrawal));
    assert!(text.contains("prior_17:"));
    assert_eq!(text.matches("prior_").count(), 17);
    assert!(text.len() <= MAX_ARMOR_AUTHORITY_BYTES);
}

#[test]
fn prompt_plan_records_verified_system_tools_page_boundary() {
    let body = serde_json::json!({
        "model": "m",
        "messages": [
            {"role": "system", "content": "static system prompt ".repeat(80)},
            {"role": "user", "content": "do the task"}
        ],
        "tools": [
            {"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "write", "parameters": {"type": "object"}}}
        ],
        "response_format": {"type": "json_object"}
    });
    let req = request(&body.to_string());
    let tokenizer = tokenizer();
    let plan = build_prompt(&tokenizer, &req, true).expect("prompt");
    let byte_end = plan.system_tools_byte_end.expect("system+tools byte end");
    assert!(byte_end > 0 && byte_end < plan.canonical.len());
    assert!(plan.canonical[..byte_end].contains("## Tools"));
    assert!(plan.canonical[..byte_end].contains("## Response Format"));
    let page = plan.system_tools_page.expect("verified system+tools page");
    assert_eq!(page % 128, 0);
    assert!(page > 0);
    assert!(page as usize <= plan.tokens.len());
    assert!(plan.prefix_boundaries.contains(&page));
    let prefix = tokenizer
        .encode(&plan.canonical[..byte_end])
        .expect("prefix encode");
    assert_eq!(prefix.as_slice(), &plan.tokens[..prefix.len()]);
}

#[test]
fn dsml_template_plan_builds_aligned_markers_and_matches_tail() {
    let token = tokenizer();
    let tools = r#"[
      {"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"line":{"type":"integer"},"path":{"type":"string"}},"required":["path"]}}},
      {"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}
    ]"#;
    let req = request(&format!(
        r#"{{"model":"m","messages":[{{"role":"user","content":"read a.rs"}}],"tools":{tools}}}"#
    ));
    let plan = DsmlTemplatePlan::build(&req, &token).expect("template plan");
    assert!(!plan.is_empty());
    let draft = plan
        .drafts()
        .iter()
        .find(|draft| draft.marker_tokens.len() > 1)
        .expect("multi-token marker");
    assert_eq!(
        plan.match_tail(&draft.marker_tokens),
        Some(draft.draft_tokens.as_slice())
    );
    let mut extended = vec![99u32];
    extended.extend_from_slice(&draft.marker_tokens);
    assert_eq!(
        plan.match_tail(&extended),
        Some(draft.draft_tokens.as_slice())
    );
    assert!(plan.match_tail(&[7u32, 8, 9]).is_none());

    // Required parameters precede optional ones in the emitted structural draft.
    let invoke = plan
        .drafts()
        .iter()
        .find_map(|draft| {
            let text = token.decode(&draft.draft_tokens).ok()?;
            text.contains("parameter name=\"path\"")
                .then_some((text.clone(), draft.clone()))
        })
        .expect("invoke or parameter draft");
    assert!(
        invoke.0.contains("invoke name=\"read\""),
        "first tool is predicted by default: {}",
        invoke.0
    );

    // tool_choice selects the requested tool even when it is not first.
    let selected = request(&format!(
        r#"{{"model":"m","messages":[{{"role":"user","content":"write out"}}],"tool_choice":{{"type":"function","function":{{"name":"write"}}}},"tools":{tools}}}"#
    ));
    let plan_selected = DsmlTemplatePlan::build(&selected, &token).expect("selected template plan");
    assert_ne!(plan_selected.drafts(), plan.drafts());
    let first = &plan_selected.drafts()[0];
    let text = token.decode(&first.draft_tokens).expect("decode draft");
    assert!(
        text.contains("write"),
        "tool_choice must seed the selected invoke: {text}"
    );
}

#[test]
fn dsml_template_uses_first_required_match_or_smallest_optional() {
    let token = tokenizer();
    let req = request(
        r#"{"model":"m","messages":[{"role":"user","content":"read"}],"tools":[
            {"name":"bad\"name"},
            {"namespace":{"name":"fs"},"function":{"name":"read","parameters":{
                "properties":{"a":{"type":"integer"},"z":{"type":["null","string"]}},
                "required":[null,"missing","z","a","z"]
            }}},
            {"name":"fs::read","parameters":{"properties":{"wrong":{}}}},
            {"name":"write","parameters":{
                "properties":{"z":{"type":"string"},"a":{"type":["number","null"]}},
                "required":["missing"]
            }}
        ]}"#,
    );
    let plan = DsmlTemplatePlan::build(&req, &token).expect("template plan");
    assert_eq!(plan.drafts().len(), 4);
    for (draft, (tool, name, string)) in plan.drafts()[2..]
        .iter()
        .zip([("fs::read", "z", true), ("write", "a", false)])
    {
        let marker = format!("<{DSML} invoke name=\"{tool}\">\n");
        let param = format!("<{DSML} parameter name=\"{name}\" string=\"{string}\">");
        assert_eq!(draft.marker_tokens, token.encode(&marker).unwrap());
        assert_eq!(draft.draft_tokens, token.encode(&param).unwrap());
    }
}

#[test]
fn dsml_template_caps_raw_tools_but_orders_all_parameters() {
    let token = tokenizer();
    let mut tools = vec![Value::Null; 63];
    let mut required = vec!["missing"; 64];
    required.push("z");
    tools.push(json!({"name":"last","parameters":{
        "properties":{"a":{},"z":{"type":"string"}},"required":required
    }}));
    tools.push(json!({"name":"outside"}));
    let mut req = request(
        r#"{"model":"m","messages":[],"tool_choice":{"type":"function","function":{"name":"outside"}}}"#,
    );
    req.tools = Some(tools);
    let plan = DsmlTemplatePlan::build(&req, &token).expect("template plan");
    let first = token.decode(&plan.drafts()[0].draft_tokens).unwrap();
    assert_eq!(
        first,
        format!("<{DSML} invoke name=\"last\">\n<{DSML} parameter name=\"z\" string=\"true\">")
    );
}
