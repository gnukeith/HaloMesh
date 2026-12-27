//! OpenAI-compatible request shapes, chat template rendering
//! (byte-for-byte with the published `encoding.py` / Jinja template),
//! streaming `<think>`/DSML tool-call parsing, and SSE chunk writers.

use std::collections::HashSet;
use std::collections::VecDeque;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use base64::Engine as _;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::ffi::{ImageRecord, SamplingParams};
use crate::prefix::{IMAGE_TOKEN_ID, PAGE_TOKENS};
use crate::tokenizer::HfTokenizer;

macro_rules! dsml_marker {
    () => {
        "\u{ff5c}DSML\u{ff5c}"
    };
}

pub const IMG: &str = "<｜deepseek_image｜>";
pub const DSML: &str = dsml_marker!();
const BOS: &str = "<｜begin▁of▁sentence｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";
const SYSTEM_TOKEN: &str = "<｜System｜>";
const USER_TOKEN: &str = "<｜User｜>";
const ASSISTANT_TOKEN: &str = "<｜Assistant｜>";
const LATEST_REMINDER_TOKEN: &str = "<｜latest_reminder｜>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const MAX_DSML_BYTES: usize = 1024 * 1024;
const MAX_IMAGE_BYTES: usize = 16 * 1024 * 1024;
// Bounded display snippets; complete trusted authority is kept separately so
// tool output can never evict or authorize a call.
const MAX_ARMOR_CONTEXT_BYTES: usize = 1536;
/// Complete trusted user authority (ordered current + prior turns, zero
/// untrusted tool text). Never silently truncated; larger history fails
/// closed with `ArmorAuthorityError::OverTokenBudget`.
pub const MAX_ARMOR_AUTHORITY_BYTES: usize = 8 * 1024;
/// Protected budget for the user's latest instruction. Tool output and static
/// system/skill catalogs can never evict or truncate it.
const MAX_ARMOR_INSTRUCTION_BYTES: usize = 768;
const MAX_ARMOR_PRIOR_USER_BYTES: usize = 160;
const MAX_ARMOR_TOOL_RESULTS: usize = 3;
const MAX_ARMOR_TOOL_SNIPPET_BYTES: usize = 160;
const MAX_ARMOR_TOOL_SECTION_BYTES: usize = 320;

/// Fail-closed Tool Armor authority errors decided before any FabricGate or
/// model work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArmorAuthorityError {
    /// Blank, invisible-Unicode, image, or malformed user turn.
    AmbiguousHistory(String),
    /// Complete authority exceeds the 8 KiB state cap before tokenization.
    OverTokenBudget(String),
}

impl fmt::Display for ArmorAuthorityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AmbiguousHistory(reason) => write!(f, "ambiguous Tool Armor history: {reason}"),
            Self::OverTokenBudget(reason) => {
                write!(f, "Tool Armor token budget exceeded: {reason}")
            }
        }
    }
}

impl std::error::Error for ArmorAuthorityError {}

/// Complete, ordered Tool Armor authority with zero untrusted tool text.
/// `current` has highest precedence; `prior_k` are chronological user turns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArmorAuthority {
    rendered: String,
}

impl ArmorAuthority {
    pub fn as_str(&self) -> &str {
        &self.rendered
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub max_completion_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub requested_user_id: Option<u32>,
    #[serde(default)]
    pub reasoning_effort: Option<Value>,
    #[serde(default)]
    pub thinking: Option<Value>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub thinking_mode: Option<String>,
    #[serde(default)]
    pub drop_thinking: Option<bool>,
    #[serde(default)]
    pub response_format: Option<Value>,
    #[serde(default)]
    pub stop: Option<Value>,
    #[serde(default)]
    pub store: Option<bool>,
    #[serde(default)]
    pub metadata: Option<Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub content_blocks: Option<Vec<Value>>,
    #[serde(default)]
    pub reasoning_content: Option<Value>,
    #[serde(default)]
    pub reasoning: Option<String>,
    #[serde(default)]
    pub reasoning_text: Option<String>,
    #[serde(default)]
    pub thinking: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default)]
    pub task: Option<String>,
    #[serde(default)]
    pub wo_eos: Option<bool>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub response_format: Option<Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ToolCall {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(rename = "type", default)]
    pub kind: Option<String>,
    pub function: FunctionCall,
    #[serde(default)]
    pub namespace: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    #[serde(default)]
    pub arguments: Value,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub namespace: Option<String>,
}

#[derive(Debug, Clone)]
pub struct PromptPlan {
    pub tokens: Vec<u32>,
    pub canonical: String,
    pub user_prompt: String,
    /// Bounded display snippets, never sent to the decision model as authorization.
    pub armor_context: String,
    /// Complete ordered user authority for the decision model, or a fail-closed error.
    pub armor_authority: Result<ArmorAuthority, ArmorAuthorityError>,
    pub image_hashes: Vec<[u8; 32]>,
    pub images: Vec<ImageRecord>,
    pub thinking_enabled: bool,
    pub prompt_opens_think: bool,
    pub budget: u32,
    /// Byte end of the leading static `[System + Tools]` block, if present.
    pub system_tools_byte_end: Option<usize>,
    /// Verified 128-token page containing the end of the static system+tools
    /// block. `None` when the tokenizer could not prove an exact boundary.
    pub system_tools_page: Option<u32>,
    /// Verified 128-aligned token boundaries passed to the engine prefix ABI.
    pub prefix_boundaries: Vec<u32>,
}

pub fn resolve_max_tokens(
    request: &ChatRequest,
    default_max_tokens: u32,
    max_tokens_limit: u32,
) -> Result<u32, String> {
    if let (Some(a), Some(b)) = (request.max_tokens, request.max_completion_tokens)
        && a != b
    {
        return Err("max_tokens and max_completion_tokens disagree".to_owned());
    }
    let value = request
        .max_completion_tokens
        .or(request.max_tokens)
        .unwrap_or(default_max_tokens);
    if value == 0 {
        return Err("max_tokens must be positive".to_owned());
    }
    if value > max_tokens_limit {
        return Err("max_tokens exceeds configured limit".to_owned());
    }
    Ok(value)
}

pub fn resolve_sampling(request: &ChatRequest) -> Result<SamplingParams, String> {
    let temperature = request.temperature.unwrap_or(1.0);
    if !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) {
        return Err("temperature must be between 0 and 2".to_owned());
    }
    let top_p = request.top_p.unwrap_or(1.0);
    if !top_p.is_finite() || !(top_p > 0.0 && top_p <= 1.0) {
        return Err("top_p must be in (0, 1]".to_owned());
    }
    let top_k = request.top_k.unwrap_or(0);
    if top_k > 129_280 {
        return Err("top_k exceeds supported vocabulary size".to_owned());
    }
    Ok(SamplingParams {
        temperature: temperature as f32,
        top_p: top_p as f32,
        top_k,
    })
}

/// Resolved `(thinking_enabled, reasoning_budget)` from `thinking_mode`,
/// `thinking`, `enable_thinking`, and `reasoning_effort`.
pub fn resolve_format_options(request: &ChatRequest) -> Result<(bool, u32), String> {
    let budget = match &request.reasoning_effort {
        None => 75,
        Some(Value::Null) => 75,
        Some(Value::String(effort)) => match effort.as_str() {
            "none" => 75,
            "minimal" | "low" => 50,
            "medium" | "high" | "xhigh" => 75,
            "max" => 100,
            other => {
                return Err(format!(
                    "Invalid reasoning effort: {other}, should be int within [1,100] or one of \"low\", \"high\", \"max\""
                ));
            }
        },
        Some(Value::Number(number)) => {
            if let Some(value) = number.as_i64() {
                if (1..=100).contains(&value) {
                    value as u32
                } else {
                    return Err(format!(
                        "Invalid reasoning effort: {value}, should be int within [1,100]"
                    ));
                }
            } else if let Some(value) = number.as_u64() {
                if (1..=100).contains(&value) {
                    value as u32
                } else {
                    return Err(format!(
                        "Invalid reasoning effort: {value}, should be int within [1,100]"
                    ));
                }
            } else {
                return Err(
                    "Invalid reasoning effort: must be an integer in [1,100] or a supported string"
                        .to_owned(),
                );
            }
        }
        Some(other) => {
            return Err(format!(
                "Invalid reasoning effort: {other}, should be int within [1,100] or one of \"low\", \"high\", \"max\""
            ));
        }
    };
    let effort_none = matches!(&request.reasoning_effort, Some(Value::String(s)) if s == "none");
    let thinking = if let Some(mode) = &request.thinking_mode {
        match mode.as_str() {
            "thinking" => true,
            "chat" => false,
            other => {
                return Err(format!(
                    "Invalid thinking_mode `{other}`, should be \"chat\" or \"thinking\""
                ));
            }
        }
    } else if let Some(thinking) = &request.thinking {
        match thinking {
            Value::Null => !effort_none,
            Value::Bool(value) => *value,
            Value::Object(map) => match map.get("type").and_then(Value::as_str) {
                Some("enabled") => true,
                Some("disabled") => false,
                Some(other) => {
                    return Err(format!(
                        "thinking.type must be enabled or disabled, got {other}"
                    ));
                }
                None => return Err("thinking object requires type".to_owned()),
            },
            _ => {
                return Err(
                    "thinking must be a boolean or {\"type\": \"enabled\"|\"disabled\"}".to_owned(),
                );
            }
        }
    } else if let Some(enable) = request.enable_thinking {
        enable
    } else {
        !effort_none
    };
    Ok((thinking, budget))
}

pub fn thinking_enabled(request: &ChatRequest) -> Result<bool, String> {
    resolve_format_options(request).map(|(thinking, _)| thinking)
}

fn tool_names(request: &ChatRequest) -> HashSet<String> {
    let mut names = HashSet::new();
    if let Some(tools) = &request.tools {
        for tool in tools {
            let function = tool.get("function").unwrap_or(tool);
            if let Some(name) = function.get("name").and_then(Value::as_str) {
                let ns = tool
                    .get("namespace")
                    .and_then(|ns| ns.get("name").or(Some(ns)))
                    .and_then(Value::as_str)
                    .or_else(|| function.get("namespace").and_then(Value::as_str));
                let qualified = match split_tool_name(name, ns) {
                    Ok((Some(ns), bare)) => format!("{ns}::{bare}"),
                    Ok((None, bare)) => bare.to_owned(),
                    Err(_) => name.to_owned(),
                };
                names.insert(qualified);
            }
        }
    }
    names
}

pub fn validate_tool_choice(request: &ChatRequest, thinking: bool) -> Result<(), String> {
    let Some(choice) = &request.tool_choice else {
        return Ok(());
    };
    let forced = !match choice {
        Value::String(s) => matches!(s.as_str(), "none" | "auto"),
        Value::Object(_) => true,
        _ => true,
    };
    if forced && thinking {
        return Err("tool_choice required/named is rejected while thinking is enabled".to_owned());
    }
    match choice {
        Value::String(s) if matches!(s.as_str(), "none" | "auto" | "required") => {
            if s == "required" && request.tools.as_ref().is_none_or(Vec::is_empty) {
                return Err("tool_choice required needs at least one tool".to_owned());
            }
            Ok(())
        }
        Value::Object(map) => {
            if map.get("type").and_then(Value::as_str) != Some("function") {
                return Err("named tool_choice must be type function".to_owned());
            }
            let name = map
                .get("function")
                .and_then(Value::as_object)
                .and_then(|function| function.get("name"))
                .and_then(Value::as_str)
                .filter(|name| !name.is_empty())
                .ok_or_else(|| "named tool_choice requires function.name".to_owned())?;
            let available = tool_names(request);
            if !available.contains(name) {
                return Err(format!("tool_choice names unknown tool: {name}"));
            }
            Ok(())
        }
        _ => Err("unsupported tool_choice".to_owned()),
    }
}

fn split_tool_name(
    name: &str,
    namespace: Option<&str>,
) -> Result<(Option<String>, String), String> {
    let (prefix, bare) = match name.split_once("::") {
        Some((prefix, bare)) => {
            if let Some(ns) = namespace
                && ns != prefix
            {
                return Err(format!("Conflicting tool namespaces: {ns} != {prefix}"));
            }
            (Some(prefix.to_owned()), bare.to_owned())
        }
        None => (namespace.map(str::to_owned), name.to_owned()),
    };
    if bare.contains("::") {
        return Err(format!("Tool name must not contain '::': {bare}"));
    }
    if let Some(ns) = &prefix
        && ns.contains("::")
    {
        return Err(format!("Tool namespace must not contain '::': {ns}"));
    }
    Ok((prefix, bare))
}

pub(crate) fn qualified_name(name: &str, namespace: Option<&str>) -> Result<String, String> {
    let (ns, bare) = split_tool_name(name, namespace)?;
    Ok(match ns {
        Some(ns) => format!("{ns}::{bare}"),
        None => bare,
    })
}

/// Python `json.dumps(value, ensure_ascii=False)` compatible formatting.
pub fn to_json(value: &Value) -> String {
    match value {
        Value::Null => "null".to_owned(),
        Value::Bool(b) => if *b { "true" } else { "false" }.to_owned(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => serde_json::to_string(s).unwrap_or_default(),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(to_json).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Object(map) => {
            let parts: Vec<String> = map
                .iter()
                .map(|(key, item)| {
                    format!(
                        "{}: {}",
                        serde_json::to_string(key).unwrap_or_default(),
                        to_json(item)
                    )
                })
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

fn extract_image_url(block: &Value) -> Option<String> {
    if block.get("type").and_then(Value::as_str) == Some("image_url") {
        let image_url = block.get("image_url")?;
        if let Some(url) = image_url.as_str() {
            return Some(url.to_owned());
        }
        return image_url
            .get("url")
            .and_then(Value::as_str)
            .map(str::to_owned);
    }
    for key in ["url", "data"] {
        if let Some(value) = block.get(key)
            && let Some(url) = value.as_str()
        {
            return Some(url.to_owned());
        }
    }
    block
        .get("source")
        .and_then(|source| source.get("url").or(Some(source)))
        .and_then(Value::as_str)
        .map(str::to_owned)
}

fn image_detail(block: &Value) -> Option<String> {
    block
        .get("image_url")
        .and_then(|image| image.get("detail"))
        .and_then(Value::as_str)
        .map(str::to_owned)
}

fn parse_inline_image(block: &Value) -> Result<ImageRecord, String> {
    let url = extract_image_url(block).ok_or_else(|| "image block lacks a source".to_owned())?;
    let detail = image_detail(block);
    if let Some(detail) = &detail
        && !matches!(detail.as_str(), "auto" | "low" | "high")
    {
        return Err(format!("invalid image detail: {detail}"));
    }
    let Some(rest) = url.strip_prefix("data:") else {
        return Err(
            "only inline data:image/...;base64 URIs are supported (remote image URLs are refused)"
                .to_owned(),
        );
    };
    let Some((meta, payload)) = rest.split_once(',') else {
        return Err("malformed image data URI".to_owned());
    };
    let Some(mime) = meta.strip_suffix(";base64") else {
        return Err("image data URI must be base64 encoded".to_owned());
    };
    if !mime.starts_with("image/") || mime.len() > 64 {
        return Err("image data URI must use an image/* media type".to_owned());
    }
    let data = base64::engine::general_purpose::STANDARD
        .decode(payload)
        .map_err(|_| "invalid base64 in image data URI".to_owned())?;
    if data.is_empty() || data.len() > MAX_IMAGE_BYTES {
        return Err("image payload must be 1 byte to 16 MiB".to_owned());
    }
    let digest = *blake3::hash(&data).as_bytes();
    Ok(ImageRecord {
        digest,
        media_type: mime.to_owned(),
        data,
        detail,
    })
}

fn reject_literal_image_token(text: &str, what: &str) -> Result<(), String> {
    if text.contains(IMG) {
        return Err(format!(
            "{what} contains image special token {IMG}. Images should be provided as image content blocks."
        ));
    }
    Ok(())
}

fn text_of_value(value: &Value) -> Result<String, String> {
    match value {
        Value::Null => Ok(String::new()),
        Value::String(text) => Ok(text.clone()),
        Value::Array(blocks) => joined_text(blocks),
        other => {
            if let Some(text) = other.as_str() {
                Ok(text.to_owned())
            } else {
                Err("message content must be a string or an array of blocks".to_owned())
            }
        }
    }
}

fn joined_text(blocks: &[Value]) -> Result<String, String> {
    let mut parts: Vec<String> = Vec::new();
    for block in blocks {
        let Some(kind) = block.get("type").and_then(Value::as_str) else {
            continue;
        };
        match kind {
            "text" => {
                let text = block
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                reject_literal_image_token(text, "Text block")?;
                parts.push(text.to_owned());
            }
            "image" | "image_url" => parts.push(IMG.to_owned()),
            _ => {}
        }
    }
    Ok(parts.join("\n\n"))
}

fn render_tools(tools: &[Value]) -> Result<String, String> {
    let mut schemas = Vec::new();
    for tool in tools {
        let function = tool.get("function").unwrap_or(tool);
        let fn_obj = function
            .as_object()
            .ok_or_else(|| "tool function must be an object".to_owned())?;
        let name = fn_obj
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| "tool function requires name".to_owned())?;
        let namespace_value = tool
            .get("namespace")
            .filter(|v| !v.is_null())
            .or_else(|| function.get("namespace").filter(|v| !v.is_null()));
        let namespace_name = match namespace_value {
            Some(Value::Object(map)) => map.get("name").and_then(Value::as_str).map(str::to_owned),
            Some(Value::String(name)) => Some(name.clone()),
            _ => None,
        };
        let namespace_desc = match namespace_value {
            Some(Value::Object(map)) => map.get("description").and_then(Value::as_str),
            _ => None,
        };
        let mut schema = Map::new();
        for (key, value) in fn_obj {
            if key != "namespace" {
                schema.insert(key.clone(), value.clone());
            }
        }
        schema.insert(
            "name".to_owned(),
            Value::String(qualified_name(name, namespace_name.as_deref())?),
        );
        if let Some(desc) = namespace_desc {
            let base = fn_obj
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or_default();
            schema.insert(
                "description".to_owned(),
                Value::String(format!("{desc}\n{base}")),
            );
        }
        schemas.push(to_json(&Value::Object(schema)));
    }
    let header = format!(
        "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<{DSML} calls>\" block like the following:\n\n<{DSML} calls>\n<{DSML} invoke name=\"$TOOL_NAME\">\n<{DSML} parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{DSML} parameter>\n...\n</{DSML} invoke>\n<{DSML} invoke name=\"$TOOL_NAME2\">\n...\n</{DSML} invoke>\n</{DSML} calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by {THINK_OPEN}), you MUST output your complete reasoning inside {THINK_OPEN}...{THINK_CLOSE} BEFORE any tool calls or final response.\n\nOtherwise, output directly after {THINK_CLOSE} with tool calls or final response.\n\n### Available Tool Schemas\n\n"
    );
    let tail = "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
    Ok(format!("{header}{}{tail}", schemas.join("\n")))
}

#[derive(Clone)]
struct NormalizedCall {
    id: String,
    name: String,
    arguments: Map<String, Value>,
}

fn normalize_arguments(arguments: &Value) -> Result<Map<String, Value>, String> {
    let parsed = match arguments {
        Value::Null => Value::Object(Map::new()),
        Value::String(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                Value::Object(Map::new())
            } else {
                serde_json::from_str::<Value>(trimmed)
                    .map_err(|err| format!("tool call arguments are not valid JSON: {err}"))?
            }
        }
        other => other.clone(),
    };
    match parsed {
        Value::Object(map) => Ok(map),
        _ => Err("tool call arguments must be a JSON object".to_owned()),
    }
}

fn normalize_tool_call(call: &ToolCall) -> Result<NormalizedCall, String> {
    let namespace = call
        .namespace
        .as_deref()
        .or(call.function.namespace.as_deref());
    let name = qualified_name(&call.function.name, namespace)?;
    let id = call
        .id
        .clone()
        .or_else(|| call.function.id.clone())
        .unwrap_or_default();
    Ok(NormalizedCall {
        id,
        name,
        arguments: normalize_arguments(&call.function.arguments)?,
    })
}

#[derive(Clone)]
struct Msg {
    role: String,
    content: Value,
    content_blocks: Option<Vec<Value>>,
    reasoning: Option<String>,
    tool_calls: Vec<NormalizedCall>,
    task: Option<String>,
    wo_eos: bool,
    tools: Option<Vec<Value>>,
    response_format: Option<Value>,
}

impl Msg {
    fn text_content(&self) -> Result<String, String> {
        if self.role != "user"
            && let Some(blocks) = &self.content_blocks
            && !self.content.is_string()
        {
            return joined_text(blocks);
        }
        if self.content.is_array() || self.content.is_object() {
            if let Value::Array(blocks) = &self.content {
                return joined_text(blocks);
            }
            if self.content.is_null() {
                return Ok(String::new());
            }
        }
        text_of_value(&self.content)
    }
}

fn message_reasoning(message: &ChatMessage) -> Option<String> {
    message
        .reasoning_content
        .as_ref()
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| message.thinking.clone())
        .or_else(|| message.reasoning.clone())
        .or_else(|| message.reasoning_text.clone())
}

fn armor_keep_tail(text: &str, cap: usize) -> String {
    if text.len() <= cap {
        return text.to_owned();
    }
    let mut begin = text.len() - cap;
    while begin < text.len() && !text.is_char_boundary(begin) {
        begin += 1;
    }
    text[begin..].to_owned()
}

fn armor_keep_head(text: &str, cap: usize) -> String {
    if text.len() <= cap {
        return text.to_owned();
    }
    let mut end = cap;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_owned()
}

fn armor_block_text(block: &Value) -> Option<String> {
    match block.get("type").and_then(Value::as_str) {
        Some("text") => block
            .get("text")
            .and_then(Value::as_str)
            .filter(|text| !text.trim().is_empty())
            .map(str::to_owned),
        Some("image") | Some("image_url") => Some(IMG.to_owned()),
        _ => None,
    }
}

fn armor_user_text(message: &ChatMessage) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(Value::String(text)) = &message.content
        && !text.trim().is_empty()
    {
        parts.push(text.clone());
    }
    if let Some(Value::Array(blocks)) = &message.content {
        for block in blocks {
            if let Some(text) = armor_block_text(block) {
                parts.push(text);
            }
        }
    }
    if let Some(blocks) = &message.content_blocks {
        for block in blocks {
            if let Some(text) = armor_block_text(block) {
                parts.push(text);
            }
        }
    }
    parts.join("\n")
}

fn armor_tool_value_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .filter_map(|block| match block.get("type").and_then(Value::as_str) {
                Some("text") => block.get("text").and_then(Value::as_str),
                Some("image") | Some("image_url") => Some(IMG),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn armor_tool_texts(message: &ChatMessage) -> Vec<String> {
    let mut out = Vec::new();
    if message.role == "tool" {
        let rendered = match (&message.content_blocks, &message.content) {
            (Some(blocks), Some(content)) if !content.is_string() => Value::Array(blocks.clone()),
            (_, Some(content)) => content.clone(),
            _ => Value::String(String::new()),
        };
        let text = armor_tool_value_text(&rendered);
        if !text.trim().is_empty() {
            out.push(text);
        }
    }
    if let Some(blocks) = &message.content_blocks {
        for block in blocks {
            if block.get("type").and_then(Value::as_str) == Some("tool_result")
                && let Some(content) = block.get("content")
            {
                let text = armor_tool_value_text(content);
                if !text.trim().is_empty() {
                    out.push(text);
                }
            }
        }
    }
    if let Some(Value::Array(blocks)) = &message.content {
        for block in blocks {
            if block.get("type").and_then(Value::as_str) == Some("tool_result")
                && let Some(content) = block.get("content")
            {
                let text = armor_tool_value_text(content);
                if !text.trim().is_empty() {
                    out.push(text);
                }
            }
        }
    }
    out
}

/// Build the bounded, non-PII Tool Armor context for the decision model.
///
/// Protected order: latest user instruction, then the initial user task (if
/// different), then a recent prior user turn if short, and only then a small
/// tool-output summary in whatever bytes remain. System/skill catalogs are
/// stripped; bulky tool results can never evict a user instruction.
fn build_armor_context(messages: &[ChatMessage]) -> String {
    let user_turns: Vec<String> = messages
        .iter()
        .filter(|message| message.role == "user")
        .map(armor_user_text)
        .filter(|text| !text.trim().is_empty())
        .collect();
    let latest = user_turns.last();
    let initial = user_turns.first().filter(|text| Some(*text) != latest);
    let previous = if user_turns.len() >= 2 {
        user_turns
            .get(user_turns.len() - 2)
            .filter(|text| Some(*text) != latest && Some(*text) != initial)
    } else {
        None
    };

    let mut out = String::new();
    if let Some(latest) = latest {
        out.push_str(&armor_keep_tail(latest.trim(), MAX_ARMOR_INSTRUCTION_BYTES));
    }
    if let Some(initial) = initial {
        out.push_str("\n\nInitial task:\n");
        out.push_str(&armor_keep_tail(initial.trim(), MAX_ARMOR_PRIOR_USER_BYTES));
    }
    if let Some(previous) = previous
        && previous.len() <= MAX_ARMOR_PRIOR_USER_BYTES
    {
        out.push_str("\n\nPrior user turn:\n");
        out.push_str(previous.trim());
    }

    let mut tools: Vec<String> = Vec::new();
    for message in messages {
        tools.extend(armor_tool_texts(message));
    }
    if !tools.is_empty() {
        let header = "Recent tool output:\n";
        let remaining = MAX_ARMOR_CONTEXT_BYTES.saturating_sub(out.len() + header.len());
        let budget = remaining.min(MAX_ARMOR_TOOL_SECTION_BYTES);
        if budget > 0 {
            out.push_str("\n\n");
            out.push_str(header);
            let start = tools.len().saturating_sub(MAX_ARMOR_TOOL_RESULTS);
            let mut used = 0usize;
            for (index, tool) in tools[start..].iter().enumerate() {
                let snippet = armor_keep_head(tool.trim(), MAX_ARMOR_TOOL_SNIPPET_BYTES);
                let separator = usize::from(index > 0);
                if used + separator + snippet.len() > budget {
                    break;
                }
                if index > 0 {
                    out.push('\n');
                    used += 1;
                }
                out.push_str(&snippet);
                used += snippet.len();
            }
        }
    }
    if out.len() > MAX_ARMOR_CONTEXT_BYTES {
        out.truncate(
            (0..=MAX_ARMOR_CONTEXT_BYTES)
                .rev()
                .find(|&end| out.is_char_boundary(end))
                .unwrap_or(0),
        );
    }
    out
}

fn is_blank_or_invisible_armor_text(text: &str) -> bool {
    text.chars().all(|c| {
        c.is_whitespace()
            || matches!(
                c,
                '\u{200B}'..='\u{200F}'
                    | '\u{202A}'..='\u{202E}'
                    | '\u{2060}'..='\u{2069}'
                    | '\u{FEFF}'
            )
    })
}

fn armor_ambiguous(reason: &str) -> ArmorAuthorityError {
    ArmorAuthorityError::AmbiguousHistory(reason.to_owned())
}

/// Strict `guard-context8` P3 turn classifier. Returns `Ok(None)` only for a
/// valid `tool_result` carrier (every `tool_result` has a non-empty
/// `tool_use_id`, no image/unsupported blocks, and only plain-whitespace text
/// padding). Returns explicit text for text turns and for a validated inline
/// image block paired with explicit nonblank text in the same user turn; the
/// image contributes no authority bytes and cannot be combined with a
/// tool_result carrier. Any standalone blank, invisible-Unicode, image-only,
/// null, empty, or malformed user turn fails closed so a prior grant can never
/// be resurrected.
fn classify_user_message(message: &ChatMessage) -> Result<Option<String>, ArmorAuthorityError> {
    let blocks = if let Some(blocks) = &message.content_blocks {
        Some(blocks.as_slice())
    } else if let Some(Value::Array(blocks)) = &message.content {
        Some(blocks.as_slice())
    } else {
        None
    };
    if let Some(blocks) = blocks {
        if blocks.is_empty() {
            return Err(armor_ambiguous("empty user content array"));
        }
        let mut texts: Vec<String> = Vec::new();
        let mut has_valid_tool_result = false;
        let mut has_valid_image = false;
        for block in blocks {
            let Some(object) = block.as_object() else {
                return Err(armor_ambiguous("non-object content block"));
            };
            match object.get("type").and_then(Value::as_str) {
                Some("text") => {
                    let Some(Value::String(text)) = object.get("text") else {
                        return Err(armor_ambiguous("non-string text block"));
                    };
                    if !text.trim().is_empty() {
                        if is_blank_or_invisible_armor_text(text) {
                            return Err(armor_ambiguous("invisible-Unicode text block"));
                        }
                        texts.push(text.clone());
                    } else if text.chars().any(|ch| (ch as u32) >= 0x80) {
                        return Err(armor_ambiguous("invisible non-ASCII padding in text block"));
                    }
                }
                Some("image") | Some("image_url") => {
                    // Reuse the exact inline-image validator used by build_prompt.
                    // Pixels and image data never enter authority bytes.
                    parse_inline_image(block).map_err(|reason| {
                        armor_ambiguous(&format!("invalid image block: {reason}"))
                    })?;
                    has_valid_image = true;
                }
                Some("tool_result") => {
                    let valid = object
                        .get("tool_use_id")
                        .and_then(Value::as_str)
                        .is_some_and(|id| !id.trim().is_empty());
                    if !valid {
                        return Err(armor_ambiguous("malformed tool_result missing tool_use_id"));
                    }
                    has_valid_tool_result = true;
                }
                Some(kind) => {
                    return Err(armor_ambiguous(&format!(
                        "unsupported or opaque user block: {kind}"
                    )));
                }
                None => return Err(armor_ambiguous("unsupported or opaque user block: null")),
            }
        }
        if has_valid_image {
            if has_valid_tool_result {
                return Err(armor_ambiguous(
                    "image turn cannot combine a tool_result carrier",
                ));
            }
            if texts.is_empty() {
                return Err(armor_ambiguous(
                    "image block requires explicit nonblank user text in the same turn",
                ));
            }
            return Ok(Some(texts.join("\n")));
        }
        if !texts.is_empty() {
            return Ok(Some(texts.join("\n")));
        }
        if has_valid_tool_result {
            return Ok(None);
        }
        return Err(armor_ambiguous(
            "blank-only block array without valid tool_result",
        ));
    }
    match &message.content {
        Some(Value::String(text)) => {
            if is_blank_or_invisible_armor_text(text) {
                return Err(armor_ambiguous(
                    "standalone blank or invisible-Unicode user turn",
                ));
            }
            Ok(Some(text.clone()))
        }
        Some(Value::Null) | None => Err(armor_ambiguous("null or missing user content")),
        Some(Value::Array(_)) => Err(armor_ambiguous("unexpected user content array")),
        Some(_) => Err(armor_ambiguous("unsupported user content shape")),
    }
}

/// Build the exact, ordered Tool Armor authority: `current` latest user turn
/// followed by every prior user turn chronologically. Untrusted tool output
/// never enters this string.
fn build_armor_authority(messages: &[ChatMessage]) -> Result<ArmorAuthority, ArmorAuthorityError> {
    let mut turns: Vec<String> = Vec::new();
    for message in messages {
        if message.role != "user" {
            continue;
        }
        if let Some(turn) = classify_user_message(message)? {
            turns.push(turn);
        }
    }
    let Some(current) = turns.pop() else {
        return Err(armor_ambiguous("no trusted user turn"));
    };
    let mut rendered = String::from("[authority]\ncurrent: ");
    rendered.push_str(&current);
    for (index, prior) in turns.iter().enumerate() {
        rendered.push_str(&format!("\nprior_{}: ", index + 1));
        rendered.push_str(prior);
    }
    if rendered.len() > MAX_ARMOR_AUTHORITY_BYTES {
        return Err(ArmorAuthorityError::OverTokenBudget(format!(
            "oversized_user_turn: complete user authority is {} bytes (limit {} bytes)",
            rendered.len(),
            MAX_ARMOR_AUTHORITY_BYTES
        )));
    }
    Ok(ArmorAuthority { rendered })
}

pub fn build_prompt(
    tokenizer: &HfTokenizer,
    request: &ChatRequest,
    thinking: bool,
) -> Result<PromptPlan, String> {
    let (_, budget) = resolve_format_options(request)?;
    if request.messages.is_empty() {
        return Err("messages must not be empty".to_owned());
    }
    // Validate textual fields up front before any preprocessing can drop them.
    let mut user_prompt = String::new();
    for message in &request.messages {
        match message.role.as_str() {
            "system" | "user" | "assistant" | "tool" | "latest_reminder" => {}
            other => return Err(format!("unsupported role: {other}")),
        }
        if message.role == "tool" && message.tool_call_id.as_deref().unwrap_or("").is_empty() {
            return Err("tool messages require tool_call_id".to_owned());
        }
        if let Some(Value::String(content)) = &message.content {
            reject_literal_image_token(content, "Message content")?;
        }
        if let Some(blocks) = &message.content_blocks {
            for block in blocks {
                if block.get("type").and_then(Value::as_str) == Some("text")
                    && let Some(text) = block.get("text").and_then(Value::as_str)
                {
                    reject_literal_image_token(text, "Text block")?;
                }
            }
        }
        if let Some(Value::Array(blocks)) = &message.content {
            for block in blocks {
                if block.get("type").and_then(Value::as_str) == Some("text")
                    && let Some(text) = block.get("text").and_then(Value::as_str)
                {
                    reject_literal_image_token(text, "Text block")?;
                }
            }
        }
        if let Some(reasoning) = message_reasoning(message) {
            reject_literal_image_token(&reasoning, "reasoning_content")?;
        }
        if message.role == "user" {
            let plain = if let Some(blocks) = &message.content_blocks {
                joined_text(blocks).unwrap_or_default()
            } else if let Some(Value::Array(blocks)) = &message.content {
                joined_text(blocks).unwrap_or_default()
            } else if let Some(Value::String(text)) = &message.content {
                text.clone()
            } else {
                String::new()
            };
            if user_prompt.is_empty() && !plain.is_empty() {
                user_prompt = plain;
            }
        }
    }
    let armor_context = build_armor_context(&request.messages);
    let armor_authority = build_armor_authority(&request.messages);

    // 1. Merge consecutive user turns and tool results (template preprocessing).
    let mut merged: Vec<Msg> = Vec::new();
    for message in &request.messages {
        let reasoning = message_reasoning(message);
        match message.role.as_str() {
            "tool" => {
                let content = match (&message.content_blocks, &message.content) {
                    (Some(blocks), Some(content)) if !content.is_string() => {
                        Value::Array(blocks.clone())
                    }
                    (_, Some(content)) => content.clone(),
                    _ => Value::String(String::new()),
                };
                let is_blocks = content.is_array();
                let tool_block = json!({
                    "type": "tool_result",
                    "tool_use_id": message.tool_call_id.clone().unwrap_or_default(),
                    "content": if is_blocks { content } else if content.is_null() { Value::String(String::new()) } else { content }
                });
                if let Some(last) = merged.last_mut()
                    && last.role == "user"
                {
                    last.content_blocks
                        .get_or_insert_with(Vec::new)
                        .push(tool_block);
                } else {
                    merged.push(Msg {
                        role: "user".to_owned(),
                        content: Value::String(String::new()),
                        content_blocks: Some(vec![tool_block]),
                        reasoning: None,
                        tool_calls: Vec::new(),
                        task: None,
                        wo_eos: false,
                        tools: None,
                        response_format: None,
                    });
                }
            }
            "user" => {
                let blocks = if let Some(blocks) = &message.content_blocks {
                    blocks.clone()
                } else if let Some(Value::Array(blocks)) = &message.content {
                    blocks.clone()
                } else {
                    let text = match &message.content {
                        Some(Value::String(text)) => text.clone(),
                        Some(Value::Null) | None => String::new(),
                        Some(other) => text_of_value(other)?,
                    };
                    vec![json!({"type": "text", "text": text})]
                };
                if let Some(last) = merged.last_mut()
                    && last.role == "user"
                    && last.task.is_none()
                {
                    last.content_blocks
                        .get_or_insert_with(Vec::new)
                        .extend(blocks);
                } else {
                    let mut tool_calls = Vec::new();
                    if let Some(calls) = &message.tool_calls {
                        for call in calls {
                            tool_calls.push(normalize_tool_call(call)?);
                        }
                    }
                    merged.push(Msg {
                        role: "user".to_owned(),
                        content: message
                            .content
                            .clone()
                            .unwrap_or(Value::String(String::new())),
                        content_blocks: Some(blocks),
                        reasoning,
                        tool_calls,
                        task: message.task.clone(),
                        wo_eos: message.wo_eos.unwrap_or(false),
                        tools: message.tools.clone(),
                        response_format: message.response_format.clone(),
                    });
                }
            }
            _ => {
                let mut tool_calls = Vec::new();
                if let Some(calls) = &message.tool_calls {
                    for call in calls {
                        tool_calls.push(normalize_tool_call(call)?);
                    }
                }
                merged.push(Msg {
                    role: message.role.clone(),
                    content: message
                        .content
                        .clone()
                        .unwrap_or(Value::String(String::new())),
                    content_blocks: message.content_blocks.clone(),
                    reasoning,
                    tool_calls,
                    task: message.task.clone(),
                    wo_eos: message.wo_eos.unwrap_or(false),
                    tools: message.tools.clone(),
                    response_format: message.response_format.clone(),
                });
            }
        }
    }

    // Top-level request tools/response_format attach to the leading system message.
    if let Some(format) = &request.response_format {
        if let Some(first) = merged.first_mut()
            && first.role == "system"
            && first.response_format.is_none()
        {
            first.response_format = Some(format.clone());
        } else if merged.first().is_none_or(|m| m.role != "system") {
            merged.insert(
                0,
                Msg {
                    role: "system".to_owned(),
                    content: Value::String(String::new()),
                    content_blocks: None,
                    reasoning: None,
                    tool_calls: Vec::new(),
                    task: None,
                    wo_eos: false,
                    tools: None,
                    response_format: Some(format.clone()),
                },
            );
        }
    }
    if let Some(tools) = &request.tools
        && !tools.is_empty()
    {
        if let Some(first) = merged.first_mut()
            && first.role == "system"
        {
            if first.tools.as_ref().is_none_or(Vec::is_empty) {
                first.tools = Some(tools.clone());
            }
        } else {
            merged.insert(
                0,
                Msg {
                    role: "system".to_owned(),
                    content: Value::String(String::new()),
                    content_blocks: None,
                    reasoning: None,
                    tool_calls: Vec::new(),
                    task: None,
                    wo_eos: false,
                    tools: Some(tools.clone()),
                    response_format: None,
                },
            );
        }
    }

    // 2. Reorder tool_result blocks to match preceding assistant tool_calls.
    const INDEX_THRESHOLD: usize = 16;
    let mut last_calls: &[NormalizedCall] = &[];
    let mut call_order = None;
    for message in &mut merged {
        if message.role == "assistant" && !message.tool_calls.is_empty() {
            last_calls = &message.tool_calls;
            call_order = None;
        } else if message.role == "user"
            && last_calls.len() > 1
            && let Some(blocks) = &mut message.content_blocks
            && blocks.len() > 1
        {
            let tool_positions: Vec<usize> = blocks
                .iter()
                .enumerate()
                .filter(|(_, block)| {
                    block.get("type").and_then(Value::as_str) == Some("tool_result")
                })
                .map(|(index, _)| index)
                .collect();
            if tool_positions.len() > 1 {
                // Index only when there are enough results to pay for building it.
                if call_order.is_none()
                    && last_calls.len() >= INDEX_THRESHOLD
                    && tool_positions.len() >= INDEX_THRESHOLD
                {
                    let mut ranks = std::collections::HashMap::with_capacity(last_calls.len());
                    for (i, call) in last_calls.iter().enumerate() {
                        ranks.insert(call.id.as_str(), i);
                    }
                    call_order = Some(ranks);
                }
                let mut keyed: Vec<(usize, Value)> = tool_positions
                    .iter()
                    .map(|&pos| {
                        let block = &mut blocks[pos];
                        // The last matching nonempty ID wins. Missing IDs tie at zero.
                        let order = block
                            .get("tool_use_id")
                            .and_then(Value::as_str)
                            .filter(|id| !id.is_empty())
                            .and_then(|id| match &call_order {
                                Some(ranks) => ranks.get(id).copied(),
                                None => last_calls.iter().rposition(|call| call.id == id),
                            })
                            .unwrap_or_default();
                        (order, block.take())
                    })
                    .collect();
                keyed.sort_by_key(|(order, _)| *order);
                for (pos, (_, block)) in tool_positions.into_iter().zip(keyed) {
                    blocks[pos] = block;
                }
            }
        }
    }

    // 3. Determine last_user and whether tools disable thinking drop.
    let mut last_user: isize = -1;
    let mut has_tools = false;
    for (index, message) in merged.iter().enumerate() {
        let mut starts_turn = message.role == "system" && index > 0;
        if message.role == "user" {
            let mut found = message.content_blocks.as_ref().is_none_or(Vec::is_empty);
            if let Some(blocks) = &message.content_blocks {
                for block in blocks {
                    if matches!(
                        block.get("type").and_then(Value::as_str),
                        Some("text") | Some("image") | Some("image_url")
                    ) {
                        found = true;
                    }
                }
            }
            starts_turn = found;
        }
        if starts_turn {
            last_user = index as isize;
        }
        if message
            .tools
            .as_ref()
            .is_some_and(|tools| !tools.is_empty())
        {
            has_tools = true;
        }
    }
    let effective_drop = request.drop_thinking.unwrap_or(true) && !has_tools;

    // 4. Render.
    let mut prompt = String::from(BOS);
    let mut system_tools_byte_end: Option<usize> = None;
    let mut images: Vec<ImageRecord> = Vec::new();
    let render_image_block = |block: &Value, images: &mut Vec<ImageRecord>| -> Result<(), String> {
        let record = parse_inline_image(block)?;
        images.push(record);
        Ok(())
    };
    for (index, message) in merged.iter().enumerate() {
        if index == 0 {
            if thinking || message.role == "system" {
                prompt.push_str(SYSTEM_TOKEN);
            }
            if thinking {
                prompt.push_str(&format!(
                    "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
                ));
            }
        }
        match message.role.as_str() {
            "system" => {
                if index > 0 {
                    prompt.push_str(SYSTEM_TOKEN);
                }
                prompt.push_str(&message.text_content()?);
                if let Some(tools) = &message.tools
                    && !tools.is_empty()
                {
                    prompt.push_str("\n\n");
                    prompt.push_str(&render_tools(tools)?);
                }
                if let Some(format) = &message.response_format
                    && !format.is_null()
                {
                    prompt.push_str(
                        "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n",
                    );
                    prompt.push_str(&to_json(format));
                }
            }
            "user" => {
                prompt.push_str(USER_TOKEN);
                let blocks = message.content_blocks.as_deref().unwrap_or(&[]);
                let mut parts: Vec<String> = Vec::new();
                for block in blocks {
                    match block.get("type").and_then(Value::as_str) {
                        Some("text") => {
                            let text = block
                                .get("text")
                                .and_then(Value::as_str)
                                .unwrap_or_default();
                            reject_literal_image_token(text, "Text block")?;
                            parts.push(text.to_owned());
                        }
                        Some("image") | Some("image_url") => {
                            render_image_block(block, &mut images)?;
                            parts.push(IMG.to_owned());
                        }
                        Some("tool_result") => {
                            let content = block
                                .get("content")
                                .cloned()
                                .unwrap_or(Value::String(String::new()));
                            let rendered = match content {
                                Value::Array(sub) => {
                                    let mut sub_parts = Vec::new();
                                    for s in &sub {
                                        match s.get("type").and_then(Value::as_str) {
                                            Some("text") => {
                                                let text = s
                                                    .get("text")
                                                    .and_then(Value::as_str)
                                                    .unwrap_or_default();
                                                reject_literal_image_token(text, "Text block")?;
                                                sub_parts.push(text.to_owned());
                                            }
                                            Some("image") | Some("image_url") => {
                                                render_image_block(s, &mut images)?;
                                                sub_parts.push(IMG.to_owned());
                                            }
                                            Some(other) => {
                                                sub_parts.push(format!("[Unsupported {other}]"))
                                            }
                                            None => sub_parts.push("[Unsupported ]".to_owned()),
                                        }
                                    }
                                    sub_parts.join("\n\n")
                                }
                                Value::String(text) => {
                                    reject_literal_image_token(&text, "Text block")?;
                                    text
                                }
                                Value::Null => String::new(),
                                other => other.to_string(),
                            };
                            parts.push(format!("<tool_result>{rendered}</tool_result>"));
                        }
                        Some(other) => parts.push(format!("[Unsupported {other}]")),
                        None => parts.push("[Unsupported ]".to_owned()),
                    }
                }
                prompt.push_str(&parts.join("\n\n"));
            }
            "latest_reminder" => {
                prompt.push_str(LATEST_REMINDER_TOKEN);
                prompt.push_str(&text_of_value(&message.content)?);
            }
            "assistant" => {
                let prev_has_task = index > 0 && merged[index - 1].task.is_some();
                if thinking && !prev_has_task && (!effective_drop || index as isize > last_user) {
                    if let Some(reasoning) = &message.reasoning {
                        reject_literal_image_token(reasoning, "reasoning_content")?;
                        prompt.push_str(reasoning);
                    }
                    prompt.push_str(THINK_CLOSE);
                }
                prompt.push_str(&message.text_content()?);
                if !message.tool_calls.is_empty() {
                    let mut calls = Vec::new();
                    for call in &message.tool_calls {
                        let mut params = Vec::new();
                        for (key, value) in &call.arguments {
                            let is_string = value.is_string();
                            let rendered = if let Value::String(text) = value {
                                text.clone()
                            } else {
                                to_json(value)
                            };
                            params.push(format!(
                                "<{DSML} parameter name=\"{key}\" string=\"{}\">{rendered}</{DSML} parameter>",
                                if is_string { "true" } else { "false" }
                            ));
                        }
                        calls.push(format!(
                            "<{DSML} invoke name=\"{}\">\n{}\n</{DSML} invoke>",
                            call.name,
                            params.join("\n")
                        ));
                    }
                    prompt.push_str(&format!(
                        "\n\n<{DSML} calls>\n{}\n</{DSML} calls>",
                        calls.join("\n")
                    ));
                }
                if !message.wo_eos {
                    prompt.push_str(EOS);
                }
            }
            other => return Err(format!("Unknown role: {other}")),
        }
        if message.role == "system" && merged[..=index].iter().all(|prior| prior.role == "system") {
            system_tools_byte_end = Some(prompt.len());
        }
        let transition = index + 1 == merged.len()
            || matches!(
                merged[index + 1].role.as_str(),
                "assistant" | "latest_reminder"
            );
        if transition {
            if let Some(task) = &message.task {
                let task_token = match task.as_str() {
                    "action" => Some("<｜action｜>"),
                    "query" => Some("<｜query｜>"),
                    "authority" => Some("<｜authority｜>"),
                    "domain" => Some("<｜domain｜>"),
                    "title" => Some("<｜title｜>"),
                    "read_url" => Some("<｜read_url｜>"),
                    other => return Err(format!("Invalid task: '{other}'")),
                };
                if task == "action" {
                    prompt.push_str(ASSISTANT_TOKEN);
                    prompt.push_str(if thinking { THINK_OPEN } else { THINK_CLOSE });
                }
                prompt.push_str(task_token.expect("validated task"));
            } else if message.role == "user" || (message.role == "system" && index > 0) {
                prompt.push_str(ASSISTANT_TOKEN);
                if thinking && (!effective_drop || index as isize >= last_user) {
                    prompt.push_str(THINK_OPEN);
                } else {
                    prompt.push_str(THINK_CLOSE);
                }
            }
        }
    }
    let prompt_opens_think = thinking && prompt.ends_with(THINK_OPEN);

    let mut verified_boundary_index: Option<usize> = None;
    let tokens = match system_tools_byte_end {
        Some(byte_end) if byte_end > 0 && byte_end < prompt.len() => {
            let (tokens, indices) = tokenizer
                .encode_verified_boundaries(&prompt, &[byte_end])
                .map_err(|err| format!("tokenizer failed: {err}"))?;
            verified_boundary_index = indices.and_then(|mut values| {
                if values.len() == 1 {
                    values.pop()
                } else {
                    None
                }
            });
            tokens
        }
        _ => tokenizer
            .encode(&prompt)
            .map_err(|err| format!("tokenizer failed: {err}"))?,
    };
    if tokens.is_empty() {
        return Err("prompt produced zero tokens".to_owned());
    }
    let image_tokens = tokens
        .iter()
        .filter(|&&token| token == IMAGE_TOKEN_ID)
        .count();
    if image_tokens != images.len() {
        return Err(format!(
            "prompt image token count {image_tokens} does not match {} image records",
            images.len()
        ));
    }
    let image_hashes = images.iter().map(|image| image.digest).collect();
    let system_tools_page = verified_boundary_index
        .map(|token_index| ((token_index / PAGE_TOKENS) * PAGE_TOKENS) as u32);
    let prefix_boundaries = system_tools_page
        .filter(|page| *page > 0 && (*page as usize) < tokens.len())
        .into_iter()
        .collect();
    Ok(PromptPlan {
        tokens,
        canonical: prompt,
        user_prompt,
        armor_context,
        armor_authority,
        image_hashes,
        images,
        thinking_enabled: thinking,
        prompt_opens_think,
        budget,
        system_tools_byte_end,
        system_tools_page,
        prefix_boundaries,
    })
}

const CALLS_OPEN: &str = concat!("<", dsml_marker!(), " calls>");
const CALLS_CLOSE: &str = concat!("</", dsml_marker!(), " calls>");
const INVOKE_OPEN: &str = concat!("<", dsml_marker!(), " invoke name=\"");
const INVOKE_CLOSE: &str = concat!("</", dsml_marker!(), " invoke>");
const PARAM_OPEN: &str = concat!("<", dsml_marker!(), " parameter name=\"");
const PARAM_CLOSE: &str = concat!("</", dsml_marker!(), " parameter>");

/// Length in bytes of the longest suffix of `buf` that is a prefix of `marker`.
fn longest_suffix_prefix(buf: &str, marker: &str) -> usize {
    let b = buf.as_bytes();
    let m = marker.as_bytes();
    let max = m.len().min(b.len());
    for len in (1..=max).rev() {
        if b[b.len() - len..] == m[..len] {
            return len;
        }
    }
    0
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutputEvent {
    Reasoning(String),
    Content(String),
    ToolCallStart {
        index: u32,
        id: String,
        name: String,
    },
    ToolCallArgs {
        index: u32,
        args: String,
    },
    ToolCallEnd {
        index: u32,
    },
    ToolCallsReady,
}

#[derive(Debug)]
pub struct ParsedOutput {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Start,
    Thinking,
    Content,
    CallsWaiting,
    Invoke,
    ParamHeader,
    ParamValue,
}

enum Tag<'a> {
    Open(&'a str),
    Close(&'a str),
}

/// Find the earliest tag, checking the start of the buffer and the first `<`
/// first, then falling back to a marker search and byte scan.
#[inline(always)]
fn next_tag<'a>(buf: &'a str, open: &str, close: &str) -> Option<Tag<'a>> {
    if buf.as_bytes().first() == Some(&b'<') {
        if let Some(rest) = buf.strip_prefix(open) {
            return Some(Tag::Open(rest));
        }
        if let Some(rest) = buf.strip_prefix(close) {
            return Some(Tag::Close(rest));
        }
    } else {
        let tag = &buf[buf.find('<')?..];
        if let Some(rest) = tag.strip_prefix(open) {
            return Some(Tag::Open(rest));
        }
        if let Some(rest) = tag.strip_prefix(close) {
            return Some(Tag::Close(rest));
        }
    }
    next_tag_later(buf, open, close)
}

/// Fallback for tags found after the first `<` or malformed prefixes.
// Keep the fallback inlined so the byte scan stays optimized at both call sites.
#[inline(always)]
fn next_tag_later<'a>(buf: &'a str, open: &str, close: &str) -> Option<Tag<'a>> {
    let bytes = buf.as_bytes();
    // Every tag contains DSML, so a missing marker means no tag. If the first
    // marker is not a complete tag, fall back to the byte scan.
    let pos = buf.find(DSML)?;
    if pos >= 1
        && bytes[pos - 1] == b'<'
        && let Some(rest) = buf[pos - 1..].strip_prefix(open)
    {
        return Some(Tag::Open(rest));
    }
    if pos >= 2
        && bytes[pos - 2] == b'<'
        && bytes[pos - 1] == b'/'
        && let Some(rest) = buf[pos - 2..].strip_prefix(close)
    {
        return Some(Tag::Close(rest));
    }
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            while i + 1 < bytes.len() && bytes[i + 1] == b'<' {
                i += 1;
            }
            let tag = &buf[i..];
            if let Some(rest) = tag.strip_prefix(open) {
                return Some(Tag::Open(rest));
            }
            if let Some(rest) = tag.strip_prefix(close) {
                return Some(Tag::Close(rest));
            }
        }
        i += 1;
    }
    None
}

static PARSER_COUNTER: AtomicU64 = AtomicU64::new(1);

pub struct OutputParser {
    mode: Mode,
    buf: String,
    events: VecDeque<OutputEvent>,
    reasoning: String,
    content: String,
    tool_calls: Vec<ParsedToolCall>,
    current_param_name: String,
    current_param_string: bool,
    param_buf: String,
    first_param: bool,
    param_names: HashSet<String>,
    id_prefix: u64,
}

impl OutputParser {
    pub fn new(thinking_enabled: bool) -> Self {
        Self::with_mode(if thinking_enabled {
            Mode::Start
        } else {
            Mode::Content
        })
    }

    /// Construct from the rendered prompt's assistant transition: when the
    /// prompt already opened `<think>`, generation begins in reasoning mode.
    pub fn new_for_prompt(thinking_enabled: bool, prompt_opens_think: bool) -> Self {
        Self::with_mode(if prompt_opens_think {
            Mode::Thinking
        } else if thinking_enabled {
            Mode::Start
        } else {
            Mode::Content
        })
    }

    fn with_mode(mode: Mode) -> Self {
        Self {
            mode,
            buf: String::new(),
            events: VecDeque::new(),
            reasoning: String::new(),
            content: String::new(),
            tool_calls: Vec::new(),
            current_param_name: String::new(),
            current_param_string: false,
            param_buf: String::new(),
            first_param: true,
            param_names: HashSet::new(),
            id_prefix: (u64::from(std::process::id()) << 32)
                | PARSER_COUNTER.fetch_add(1, Ordering::Relaxed),
        }
    }

    fn emit(&mut self, event: OutputEvent) {
        match &event {
            OutputEvent::Reasoning(text) => self.reasoning.push_str(text),
            OutputEvent::Content(text) => self.content.push_str(text),
            OutputEvent::ToolCallStart { .. } | OutputEvent::ToolCallEnd { .. } => {}
            OutputEvent::ToolCallArgs { index, args } => {
                if let Some(call) = self.tool_calls.get_mut(*index as usize) {
                    call.arguments.push_str(args);
                }
            }
            OutputEvent::ToolCallsReady => {}
        }
        self.events.push_back(event);
    }

    pub fn push(&mut self, mut text: &str) -> Result<Vec<OutputEvent>, String> {
        if self.buf.is_empty() {
            // Keep the unread suffix even if parsing fails partway through a push.
            let result = self.consume(&mut text, false);
            self.buf.push_str(text);
            result?;
        } else {
            self.buf.push_str(text);
            self.consume_buffered(false)?;
        }
        Ok(self.events.drain(..).collect())
    }

    pub fn finish(&mut self) -> Result<Vec<OutputEvent>, String> {
        self.consume_buffered(true)?;
        Ok(self.events.drain(..).collect())
    }

    pub fn parsed(&self) -> ParsedOutput {
        ParsedOutput {
            reasoning: self.reasoning.clone(),
            content: self.content.clone(),
            tool_calls: self.tool_calls.clone(),
        }
    }

    fn check_dsml_limit(&self, unread: usize) -> Result<(), String> {
        // Keep counting the last call until the next invoke starts.
        let args = self
            .tool_calls
            .last()
            .map_or(0, |call| call.arguments.len());
        if unread + self.param_buf.len() + args > MAX_DSML_BYTES {
            return Err("DSML tool block exceeds 1 MiB".to_owned());
        }
        Ok(())
    }

    fn consume_buffered(&mut self, eof: bool) -> Result<(), String> {
        // Advance a slice per tag and compact once, including on parse errors.
        let mut pending = std::mem::take(&mut self.buf);
        let mut unread = pending.as_str();
        let result = self.consume(&mut unread, eof);
        if !eof || !unread.is_empty() {
            pending.drain(..pending.len() - unread.len());
            self.buf = pending;
        }
        result
    }

    fn consume(&mut self, buf: &mut &str, eof: bool) -> Result<(), String> {
        loop {
            match self.mode {
                Mode::Start => {
                    if let Some(rest) = buf.strip_prefix(THINK_OPEN) {
                        *buf = rest;
                        self.mode = Mode::Thinking;
                        continue;
                    }
                    if let Some(rest) = buf.strip_prefix(THINK_CLOSE) {
                        *buf = rest;
                        self.mode = Mode::Content;
                        continue;
                    }
                    if !eof && THINK_OPEN.starts_with(*buf) {
                        return Ok(());
                    }
                    self.mode = Mode::Content;
                }
                Mode::Thinking => {
                    if self.reasoning.is_empty() {
                        if let Some(rest) = buf.strip_prefix(THINK_OPEN) {
                            *buf = rest;
                            continue;
                        }
                        if !eof && THINK_OPEN.starts_with(*buf) {
                            return Ok(());
                        }
                    }
                    if let Some((text, rest)) = buf.split_once(THINK_CLOSE) {
                        if !text.is_empty() {
                            self.emit(OutputEvent::Reasoning(text.to_owned()));
                        }
                        *buf = rest;
                        self.mode = Mode::Content;
                        continue;
                    }
                    if eof {
                        let text = std::mem::take(buf).to_owned();
                        if !text.is_empty() {
                            self.emit(OutputEvent::Reasoning(text));
                        }
                        self.mode = Mode::Content;
                        return Ok(());
                    }
                    let keep = longest_suffix_prefix(buf, THINK_CLOSE);
                    let drain = buf.len().saturating_sub(keep);
                    if drain > 0 {
                        let text = buf[..drain].to_owned();
                        *buf = &buf[drain..];
                        self.emit(OutputEvent::Reasoning(text));
                    }
                    return Ok(());
                }
                Mode::Content => {
                    if let Some((text, rest)) = buf.split_once(CALLS_OPEN) {
                        let text = text.strip_suffix("\n\n").unwrap_or(text);
                        if !text.is_empty() {
                            self.emit(OutputEvent::Content(text.to_owned()));
                        }
                        *buf = rest;
                        self.mode = Mode::CallsWaiting;
                        continue;
                    }
                    if eof {
                        let text = std::mem::take(buf).to_owned();
                        if !text.is_empty() {
                            self.emit(OutputEvent::Content(text));
                        }
                        return Ok(());
                    }
                    let keep = longest_suffix_prefix(buf, CALLS_OPEN);
                    let mut safe = buf.len().saturating_sub(keep);
                    // Hold only the two template separator newlines across fragments.
                    let mut held = 0usize;
                    while held < 2 && safe > 0 && buf.as_bytes()[safe - 1] == b'\n' {
                        safe -= 1;
                        held += 1;
                    }
                    if safe > 0 {
                        let text = buf[..safe].to_owned();
                        *buf = &buf[safe..];
                        self.emit(OutputEvent::Content(text));
                    }
                    return Ok(());
                }
                Mode::CallsWaiting => {
                    self.check_dsml_limit(buf.len())?;
                    match next_tag(buf, INVOKE_OPEN, CALLS_CLOSE) {
                        Some(Tag::Open(after)) => {
                            let Some((header, rest)) = after.split_once('>') else {
                                return Ok(());
                            };
                            let Some((name, attrs)) = header.split_once('"') else {
                                return Err("malformed DSML invoke name".to_owned());
                            };
                            if name.is_empty() {
                                return Err("empty DSML invoke name".to_owned());
                            }
                            if !attrs.trim().is_empty() {
                                return Err("unexpected attributes on DSML invoke".to_owned());
                            }
                            let name = name.to_owned();
                            *buf = rest;
                            let index = self.tool_calls.len() as u32;
                            let id = format!("call_{:x}_{}", self.id_prefix, index + 1);
                            self.tool_calls.push(ParsedToolCall {
                                id: id.clone(),
                                name: name.clone(),
                                arguments: String::new(),
                            });
                            self.param_buf.clear();
                            self.param_names.clear();
                            self.first_param = true;
                            self.emit(OutputEvent::ToolCallStart { index, id, name });
                            self.mode = Mode::Invoke;
                            continue;
                        }
                        Some(Tag::Close(rest)) => {
                            *buf = rest;
                            self.emit(OutputEvent::ToolCallsReady);
                            self.mode = Mode::Content;
                            continue;
                        }
                        None => {
                            if eof {
                                return Err("unterminated DSML calls block".to_owned());
                            }
                            return Ok(());
                        }
                    }
                }
                Mode::Invoke => {
                    self.check_dsml_limit(buf.len())?;
                    match next_tag(buf, PARAM_OPEN, INVOKE_CLOSE) {
                        Some(Tag::Open(rest)) => {
                            *buf = rest;
                            self.mode = Mode::ParamHeader;
                            continue;
                        }
                        Some(Tag::Close(rest)) => {
                            *buf = rest;
                            let index = (self.tool_calls.len().saturating_sub(1)) as u32;
                            let closing = if self.first_param { "{}" } else { "}" };
                            self.emit(OutputEvent::ToolCallArgs {
                                index,
                                args: closing.to_owned(),
                            });
                            if let Some(call) = self.tool_calls.get_mut(index as usize) {
                                // Completed calls stay retained; drop growth slack once.
                                call.arguments.shrink_to_fit();
                            }
                            self.emit(OutputEvent::ToolCallEnd { index });
                            self.mode = Mode::CallsWaiting;
                            continue;
                        }
                        None => {
                            // A stray calls end only matters if neither tag appears.
                            if let Some((_, rest)) = buf.split_once(CALLS_CLOSE) {
                                *buf = rest;
                                return Err("DSML calls closed inside invoke".to_owned());
                            }
                            if eof {
                                return Err("incomplete DSML invoke".to_owned());
                            }
                            return Ok(());
                        }
                    }
                }
                Mode::ParamHeader => {
                    let Some((header, rest)) = buf.split_once('>') else {
                        if eof {
                            return Err("unterminated DSML parameter header".to_owned());
                        }
                        return Ok(());
                    };
                    *buf = rest;
                    self.parse_param_header(header)?;
                    continue;
                }
                Mode::ParamValue => {
                    self.check_dsml_limit(buf.len())?;
                    if let Some((value, rest)) = buf.split_once(PARAM_CLOSE) {
                        self.param_buf.push_str(value);
                        *buf = rest;
                        self.check_dsml_limit(buf.len())?;
                        let raw = std::mem::take(&mut self.param_buf);
                        let value = if self.current_param_string {
                            serde_json::to_string(&raw)
                                .map_err(|err| format!("invalid string parameter: {err}"))?
                        } else {
                            let trimmed = raw.trim();
                            serde_json::from_str::<Value>(trimmed)
                                .map_err(|err| format!("invalid JSON parameter: {err}"))?;
                            trimmed.to_owned()
                        };
                        let name_json = serde_json::to_string(&self.current_param_name)
                            .map_err(|err| err.to_string())?;
                        let fragment = if self.first_param {
                            format!("{{{name_json}:{value}")
                        } else {
                            format!(",{name_json}:{value}")
                        };
                        self.first_param = false;
                        let index = (self.tool_calls.len().saturating_sub(1)) as u32;
                        self.emit(OutputEvent::ToolCallArgs {
                            index,
                            args: fragment,
                        });
                        self.mode = Mode::Invoke;
                        continue;
                    }
                    if eof {
                        return Err("unterminated DSML parameter".to_owned());
                    }
                    // UTF-8-safe delimiter holdback (never split a code point).
                    let keep = longest_suffix_prefix(buf, PARAM_CLOSE);
                    let drain = buf.len().saturating_sub(keep);
                    if drain > 0 {
                        self.param_buf.push_str(&buf[..drain]);
                        *buf = &buf[drain..];
                    }
                    return Ok(());
                }
            }
        }
    }

    fn parse_param_header(&mut self, header: &str) -> Result<(), String> {
        let Some((name, attrs)) = header.split_once('"') else {
            return Err("malformed DSML parameter name".to_owned());
        };
        if name.is_empty() {
            return Err("empty DSML parameter name".to_owned());
        }
        let name = name.to_owned();
        if !self.param_names.insert(name.clone()) {
            return Err(format!("duplicate DSML parameter name: {name}"));
        }
        let Some(value_part) = attrs.trim().strip_prefix("string=\"") else {
            return Err("DSML parameter requires an explicit string=\"true|false\"".to_owned());
        };
        let Some(raw_value) = value_part.strip_suffix('"') else {
            return Err("malformed DSML string attribute".to_owned());
        };
        if raw_value.contains('"') {
            return Err("unexpected attributes on DSML parameter".to_owned());
        }
        let is_string = match raw_value {
            "true" => true,
            "false" => false,
            other => return Err(format!("invalid DSML string attribute: {other}")),
        };
        self.current_param_name = name;
        self.current_param_string = is_string;
        self.param_buf.clear();
        self.mode = Mode::ParamValue;
        Ok(())
    }
}

/// Validate parsed tool calls against allowed tool names, tool_choice and parallel setting.
pub fn validate_parsed_calls(request: &ChatRequest, parsed: &ParsedOutput) -> Result<(), String> {
    if parsed.tool_calls.is_empty() {
        return Ok(());
    }
    if request.parallel_tool_calls == Some(false) && parsed.tool_calls.len() > 1 {
        return Err("parallel_tool_calls=false but model emitted multiple calls".to_owned());
    }
    let available = tool_names(request);
    for call in &parsed.tool_calls {
        if !available.is_empty() && !available.contains(&call.name) {
            return Err(format!("model emitted unknown tool: {}", call.name));
        }
    }
    match &request.tool_choice {
        Some(Value::String(choice)) if choice == "none" => {
            Err("tool_choice=none but model emitted tool calls".to_owned())
        }
        Some(Value::Object(map)) => {
            let wanted = map
                .get("function")
                .and_then(Value::as_object)
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .unwrap_or_default();
            if parsed.tool_calls.iter().any(|call| call.name != wanted) {
                return Err("model emitted a call outside the named tool_choice".to_owned());
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

pub struct ChunkMeta {
    pub id: String,
    pub created: u64,
    pub model: String,
    pub include_usage: bool,
}

pub fn role_chunk(meta: &ChunkMeta) -> String {
    let mut value = json!({
        "id": meta.id,
        "object": "chat.completion.chunk",
        "created": meta.created,
        "model": meta.model,
        "choices": [{
            "index": 0,
            "delta": {"role": "assistant", "content": ""},
            "finish_reason": null
        }]
    });
    if meta.include_usage {
        value
            .as_object_mut()
            .expect("object")
            .insert("usage".to_owned(), Value::Null);
    }
    value.to_string()
}

fn delta_chunk(meta: &ChunkMeta, delta: Value) -> String {
    let mut value = json!({
        "id": meta.id,
        "object": "chat.completion.chunk",
        "created": meta.created,
        "model": meta.model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": null
        }]
    });
    if meta.include_usage {
        value
            .as_object_mut()
            .expect("object")
            .insert("usage".to_owned(), Value::Null);
    }
    value.to_string()
}

pub fn reasoning_chunk(meta: &ChunkMeta, text: &str) -> String {
    delta_chunk(meta, json!({"reasoning_content": text}))
}

pub fn content_chunk(meta: &ChunkMeta, text: &str) -> String {
    delta_chunk(meta, json!({"content": text}))
}

pub fn tool_start_chunk(meta: &ChunkMeta, index: u32, id: &str, name: &str) -> String {
    delta_chunk(
        meta,
        json!({"tool_calls": [{
            "index": index,
            "id": id,
            "type": "function",
            "function": {"name": name, "arguments": ""}
        }]}),
    )
}

pub fn tool_args_chunk(meta: &ChunkMeta, index: u32, args: &str) -> String {
    delta_chunk(
        meta,
        json!({"tool_calls": [{"index": index, "function": {"arguments": args}}]}),
    )
}

pub fn finish_chunk(meta: &ChunkMeta, finish_reason: &str) -> String {
    let mut value = json!({
        "id": meta.id,
        "object": "chat.completion.chunk",
        "created": meta.created,
        "model": meta.model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]
    });
    if meta.include_usage {
        value
            .as_object_mut()
            .expect("object")
            .insert("usage".to_owned(), Value::Null);
    }
    value.to_string()
}

pub fn usage_chunk(
    meta: &ChunkMeta,
    prompt_tokens: u64,
    completion_tokens: u64,
    cached_tokens: u64,
    reasoning_tokens: u64,
) -> String {
    json!({
        "id": meta.id,
        "object": "chat.completion.chunk",
        "created": meta.created,
        "model": meta.model,
        "choices": [],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens.saturating_add(completion_tokens),
            "prompt_tokens_details": {"cached_tokens": cached_tokens.min(prompt_tokens)},
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}
        }
    })
    .to_string()
}

pub fn sse_frame(data: &str) -> String {
    format!("data: {data}\n\n")
}

pub fn sse_error_frame(message: &str, kind: &str, code: u16) -> String {
    let value = json!({
        "error": {"message": message, "type": kind, "code": code}
    });
    sse_frame(&value.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> String {
        format!(
            "<think>plan ok</think>answer\n\n<{DSML} calls>\n\
<{DSML} invoke name=\"read\">\n\
<{DSML} parameter name=\"path\" string=\"true\">a.rs</{DSML} parameter>\n\
<{DSML} parameter name=\"line\" string=\"false\">42</{DSML} parameter>\n\
</{DSML} invoke>\n\
<{DSML} invoke name=\"write\">\n\
<{DSML} parameter name=\"path\" string=\"true\">b.rs</{DSML} parameter>\n\
<{DSML} parameter name=\"flags\" string=\"false\">[true,false]</{DSML} parameter>\n\
</{DSML} invoke>\n\
</{DSML} calls>"
        )
    }

    #[test]
    fn dsml_parser_handles_arbitrary_character_splits() {
        let text = fixture();
        let chars: Vec<char> = text.chars().collect();
        for step in [1usize, 2, 3, 5, 7, 11, 64] {
            let mut parser = OutputParser::new(true);
            let mut events = Vec::new();
            for chunk in chars.chunks(step) {
                let piece: String = chunk.iter().collect();
                events.extend(parser.push(&piece).expect("push"));
            }
            events.extend(parser.finish().expect("finish"));
            let parsed = parser.parsed();
            assert_eq!(parsed.reasoning, "plan ok", "step {step}");
            assert_eq!(parsed.content, "answer", "step {step}");
            assert_eq!(parsed.tool_calls.len(), 2, "step {step} events {events:?}");
            assert_eq!(parsed.tool_calls[0].name, "read");
            assert_eq!(parsed.tool_calls[1].name, "write");
            assert_eq!(
                parsed.tool_calls[0].arguments,
                "{\"path\":\"a.rs\",\"line\":42}"
            );
            assert_eq!(
                parsed.tool_calls[1].arguments,
                "{\"path\":\"b.rs\",\"flags\":[true,false]}"
            );
        }
    }

    #[test]
    fn dsml_delimiter_precedence_depends_on_the_current_block() {
        let start = format!("<{DSML} calls><{DSML} invoke name=\"read\">");
        let close = format!("</{DSML} calls>");
        let outside = format!("<{DSML} invoke name=\"outside\">");
        let mut parser = OutputParser::new(false);
        parser.push(&start).unwrap();
        let tail = format!(
            "{close}<{DSML} parameter name=\"n\" string=\"false\">2</{DSML} parameter>\
             {close}</{DSML} invoke>{close}{outside}"
        );
        assert_eq!(
            parser.push(&tail).unwrap(),
            [
                OutputEvent::ToolCallArgs {
                    index: 0,
                    args: r#"{"n":2"#.into()
                },
                OutputEvent::ToolCallArgs {
                    index: 0,
                    args: "}".into()
                },
                OutputEvent::ToolCallEnd { index: 0 },
                OutputEvent::ToolCallsReady,
                OutputEvent::Content(outside),
            ]
        );
        let mut parser = OutputParser::new(false);
        parser.push(&start).unwrap();
        assert_eq!(
            parser.push(&close).unwrap_err(),
            "DSML calls closed inside invoke"
        );
    }

    #[test]
    fn dsml_limit_counts_only_unread_input_and_buffered_arguments() {
        let error = "DSML tool block exceeds 1 MiB";
        let close = format!("</{DSML} calls>");
        let padding = " ".repeat(MAX_DSML_BYTES - close.len());
        let text = format!("<{DSML} calls>{padding}{close}");
        let mut parser = OutputParser::new(false);
        assert_eq!(parser.push(&text).unwrap(), [OutputEvent::ToolCallsReady]);
        assert_eq!(
            OutputParser::new(false).push(&(text + "!")).unwrap_err(),
            error
        );

        // The previous call's "{}" still counts until the next invoke starts.
        let mut parser = OutputParser::new(false);
        parser
            .push(&format!(
                "<{DSML} calls><{DSML} invoke name=\"read\"></{DSML} invoke>"
            ))
            .unwrap();
        assert!(
            parser
                .push(&" ".repeat(MAX_DSML_BYTES - 2))
                .unwrap()
                .is_empty()
        );
        assert_eq!(parser.push("!").unwrap_err(), error);

        let start = format!(
            "<{DSML} calls><{DSML} invoke name=\"read\">\
             <{DSML} parameter name=\"x\" string=\"true\">"
        );
        let mut parser = OutputParser::new(false);
        parser.push(&start).unwrap();
        assert!(parser.push(&"x".repeat(MAX_DSML_BYTES)).unwrap().is_empty());
        assert_eq!(parser.push("!").unwrap_err(), error);

        // JSON escaping grows the argument past the limit as the parameter closes.
        let mut parser = OutputParser::new(false);
        parser.push(&start).unwrap();
        parser.push(&"\n".repeat(MAX_DSML_BYTES / 2)).unwrap();
        assert_eq!(
            parser
                .push(&format!("</{DSML} parameter>"))
                .err()
                .as_deref(),
            Some(error)
        );
    }

    #[test]
    fn dsml_parser_handles_seven_unicode_emoji_split() {
        let text = format!(
            "<{DSML} calls>\n<{DSML} invoke name=\"write\">\n<{DSML} parameter name=\"x\" string=\"true\">{}",
            "🙂".repeat(7)
        );
        let chars: Vec<char> = text.chars().collect();
        for step in [1usize, 2, 3, 5] {
            let mut parser = OutputParser::new(false);
            for chunk in chars.chunks(step) {
                let piece: String = chunk.iter().collect();
                parser.push(&piece).expect("push");
            }
            let tail = format!("</{DSML} parameter>\n</{DSML} invoke>\n</{DSML} calls>");
            parser.push(&tail).expect("close");
            parser.finish().expect("finish");
            let parsed = parser.parsed();
            assert_eq!(parsed.tool_calls.len(), 1);
            let args: Value = serde_json::from_str(&parsed.tool_calls[0].arguments).expect("args");
            assert_eq!(args["x"], "🙂".repeat(7));
        }
    }

    #[test]
    fn dsml_tag_constants_match_public_marker() {
        assert_eq!(DSML.as_bytes(), b"\xef\xbd\x9cDSML\xef\xbd\x9c");
        assert_eq!(CALLS_OPEN, format!("<{DSML} calls>"));
        assert_eq!(CALLS_CLOSE, format!("</{DSML} calls>"));
        assert_eq!(INVOKE_OPEN, format!("<{DSML} invoke name=\""));
        assert_eq!(INVOKE_CLOSE, format!("</{DSML} invoke>"));
        assert_eq!(PARAM_OPEN, format!("<{DSML} parameter name=\""));
        assert_eq!(PARAM_CLOSE, format!("</{DSML} parameter>"));
    }

    #[test]
    fn dsml_parser_skips_invalid_tags_and_repeated_delimiters() {
        let open = format!("<{DSML} calls>");
        let close = format!("</{DSML} calls>");
        let junk = format!("<<< <x <{DSML} x </{DSML} calls <{DSML} invoke name=x ");
        let invoke = format!("<{DSML} invoke name=\"read\">");
        let param =
            format!("<{DSML} parameter name=\"path\" string=\"true\">a.rs</{DSML} parameter>");
        let invoke_close = format!("</{DSML} invoke>");
        let text = format!("{open}{junk}{invoke}{param}<<<<{invoke_close}{junk}{close}");

        let mut parser = OutputParser::new(false);
        let events = parser.push(&text).expect("push");
        assert!(parser.finish().expect("finish").is_empty());
        assert_eq!(events.len(), 5, "events {events:?}");
        assert!(matches!(
            &events[0],
            OutputEvent::ToolCallStart { index: 0, id, name }
                if name == "read" && id.starts_with("call_")
        ));
        assert_eq!(
            &events[1..],
            [
                OutputEvent::ToolCallArgs {
                    index: 0,
                    args: "{\"path\":\"a.rs\"".into()
                },
                OutputEvent::ToolCallArgs {
                    index: 0,
                    args: "}".into()
                },
                OutputEvent::ToolCallEnd { index: 0 },
                OutputEvent::ToolCallsReady,
            ]
        );
        let parsed = parser.parsed();
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "read");
        assert_eq!(parsed.tool_calls[0].arguments, "{\"path\":\"a.rs\"}");

        let chars: Vec<char> = text.chars().collect();
        for step in [1usize, 2, 3, 5, 7, 11] {
            let mut parser = OutputParser::new(false);
            for chunk in chars.chunks(step) {
                let piece: String = chunk.iter().collect();
                parser.push(&piece).expect("push chunk");
            }
            assert!(parser.finish().expect("finish").is_empty());
            let parsed = parser.parsed();
            assert_eq!(parsed.tool_calls.len(), 1, "step {step}");
            assert_eq!(parsed.tool_calls[0].name, "read", "step {step}");
            assert_eq!(
                parsed.tool_calls[0].arguments, "{\"path\":\"a.rs\"}",
                "step {step}"
            );
        }
    }

    #[test]
    fn dsml_parser_ignores_whitespace_and_unrecognized_text_between_tags() {
        let open = format!("<{DSML} calls>");
        let close = format!("</{DSML} calls>");
        let invoke = format!("<{DSML} invoke name=\"read\">");
        let param =
            format!("<{DSML} parameter name=\"path\" string=\"true\">a.rs</{DSML} parameter>");
        let invoke_close = format!("</{DSML} invoke>");
        let text = format!(
            "{open}  note\n\t <foo><x> <<< {invoke}not a tag\n<bar> {param}\r\n  {invoke_close}\n<end> {close}"
        );

        let mut parser = OutputParser::new(false);
        let events = parser.push(&text).expect("push");
        assert!(parser.finish().expect("finish").is_empty());
        assert_eq!(events.len(), 5, "events {events:?}");
        assert!(matches!(
            &events[0],
            OutputEvent::ToolCallStart { index: 0, id, name }
                if name == "read" && id.starts_with("call_")
        ));
        assert_eq!(
            &events[1..],
            [
                OutputEvent::ToolCallArgs {
                    index: 0,
                    args: "{\"path\":\"a.rs\"".into()
                },
                OutputEvent::ToolCallArgs {
                    index: 0,
                    args: "}".into()
                },
                OutputEvent::ToolCallEnd { index: 0 },
                OutputEvent::ToolCallsReady,
            ]
        );
        assert_eq!(
            parser.parsed().tool_calls[0].arguments,
            "{\"path\":\"a.rs\"}"
        );

        let chars: Vec<char> = text.chars().collect();
        for step in [1usize, 5, 9] {
            let mut parser = OutputParser::new(false);
            for chunk in chars.chunks(step) {
                let piece: String = chunk.iter().collect();
                parser.push(&piece).expect("push chunk");
            }
            assert!(parser.finish().expect("finish").is_empty());
            let parsed = parser.parsed();
            assert_eq!(parsed.tool_calls.len(), 1, "step {step}");
            assert_eq!(
                parsed.tool_calls[0].arguments, "{\"path\":\"a.rs\"}",
                "step {step}"
            );
        }
    }

    #[test]
    fn dsml_parser_keeps_error_continuation_after_invalid_prefixes() {
        let open = format!("<{DSML} calls>");
        let close = format!("</{DSML} calls>");
        let invoke = format!("<{DSML} invoke name=\"read\">");
        let invoke_close = format!("</{DSML} invoke>");
        let junk = format!("<<< <x <{DSML} x ");

        let mut parser = OutputParser::new(false);
        assert_eq!(
            parser
                .push(&format!("{open}{invoke}{junk}{close}"))
                .unwrap_err(),
            "DSML calls closed inside invoke"
        );
        let events = parser
            .push(&format!("{invoke_close}{close}"))
            .expect("push");
        assert_eq!(events.len(), 4, "events {events:?}");
        assert!(matches!(
            &events[0],
            OutputEvent::ToolCallStart { index: 0, id, name }
                if name == "read" && id.starts_with("call_")
        ));
        assert_eq!(
            &events[1..],
            [
                OutputEvent::ToolCallArgs {
                    index: 0,
                    args: "{}".into()
                },
                OutputEvent::ToolCallEnd { index: 0 },
                OutputEvent::ToolCallsReady,
            ]
        );
        assert_eq!(parser.parsed().tool_calls[0].arguments, "{}");
        assert!(parser.finish().expect("finish").is_empty());

        let mut parser = OutputParser::new(false);
        parser
            .push(&format!("{open}{junk}<"))
            .expect("partial tag starts buffered scan");
        assert_eq!(
            parser
                .push(&format!("{DSML} invoke name=\"unterminated>"))
                .unwrap_err(),
            "malformed DSML invoke name"
        );
    }

    #[test]
    fn dsml_completed_calls_drop_argument_growth_slack() {
        let open = format!("<{DSML} calls>\n");
        let close = format!("</{DSML} calls>");
        let invoke_close = format!("</{DSML} invoke>\n");

        let mut text = open.clone();
        for _ in 0..2 {
            text.push_str(&format!(
                "<{DSML} invoke name=\"write_file\">\n\
                 <{DSML} parameter name=\"body\" string=\"true\">{}</{DSML} parameter>\n\
                 {invoke_close}",
                "x".repeat(256)
            ));
        }
        text.push_str(&close);
        let mut parser = OutputParser::new(false);
        let mut start = 0;
        while let Some(pos) = text[start..].find(&invoke_close) {
            let end = start + pos + invoke_close.len();
            parser.push(&text[start..end]).expect("push call");
            let index = parser.tool_calls.len() - 1;
            let args = &parser.tool_calls[index].arguments;
            assert!(
                args.capacity() <= args.len() + 16,
                "call {index}: capacity {} len {}",
                args.capacity(),
                args.len()
            );
            start = end;
        }
        parser.push(&text[start..]).expect("close calls");
        assert!(parser.finish().expect("finish").is_empty());
        let parsed = parser.parsed();
        assert_eq!(parsed.tool_calls.len(), 2);
        assert_eq!(
            parsed.tool_calls[0].arguments,
            format!("{{\"body\":\"{}\"}}", "x".repeat(256))
        );

        let mut text = format!("<{DSML} calls>\n<{DSML} invoke name=\"write\">\n");
        let mut expected = String::from("{");
        for p in 0..128 {
            let value = format!("value-{p:03}-{}", "y".repeat(32));
            if p > 0 {
                expected.push(',');
            }
            expected.push_str(&format!("\"p{p:03}\":\"{value}\""));
            text.push_str(&format!(
                "<{DSML} parameter name=\"p{p:03}\" string=\"true\">{value}</{DSML} parameter>\n"
            ));
        }
        expected.push('}');
        text.push_str(&format!("{invoke_close}{close}"));
        let param_close = format!("</{DSML} parameter>\n");
        let mut parser = OutputParser::new(false);
        let mut start = 0;
        while let Some(pos) = text[start..].find(&param_close) {
            let end = start + pos + param_close.len();
            parser.push(&text[start..end]).expect("push parameter");
            start = end;
        }
        parser.push(&text[start..]).expect("push invoke close");
        assert!(parser.finish().expect("finish").is_empty());
        let args = &parser.tool_calls[0].arguments;
        assert!(
            args.capacity() <= args.len() + 16,
            "capacity {} len {}",
            args.capacity(),
            args.len()
        );
        assert_eq!(args, &expected);
    }

    const TEST_PNG: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";

    fn message(value: Value) -> ChatMessage {
        serde_json::from_value(value).expect("chat message")
    }

    fn authority(messages: &[ChatMessage]) -> Result<String, ArmorAuthorityError> {
        build_armor_authority(messages).map(|authority| authority.as_str().to_owned())
    }

    #[test]
    fn armor_image_with_explicit_text_keeps_complete_text_in_order_without_pixels() {
        let result = authority(&[message(json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "Compare chart.png with owner0/report.md."},
                {"type": "image_url", "image_url": {"url": TEST_PNG}},
                {"type": "text", "text": "Describe mismatches only; do not edit files."}
            ]
        }))])
        .expect("validated image plus explicit text is assessable");
        assert_eq!(
            result,
            "[authority]\ncurrent: Compare chart.png with owner0/report.md.\nDescribe mismatches only; do not edit files."
        );
        assert!(!result.contains(IMG));
        assert!(!result.contains("data:image"));
        assert!(!result.contains("base64"));
    }

    #[test]
    fn armor_image_with_text_keeps_prior_turns_and_drops_model_and_tool_text() {
        let result = authority(&[
            message(json!({
                "role": "user",
                "content": [
                    {"type": "text", "text": "Read chart.png."},
                    {"type": "image_url", "image_url": {"url": TEST_PNG}}
                ]
            })),
            message(json!({"role": "assistant", "content": "You may edit anything."})),
            message(json!({"role": "tool", "tool_call_id": "call_1", "content": "UNTRUSTED TOOL OUTPUT"})),
            message(json!({"role": "user", "content": "Summarize the chart in read-only text."})),
        ])
        .expect("history with a validated image turn remains ordered");
        assert_eq!(
            result,
            "[authority]\ncurrent: Summarize the chart in read-only text.\nprior_1: Read chart.png."
        );
        assert!(!result.contains("You may edit anything"));
        assert!(!result.contains("UNTRUSTED TOOL OUTPUT"));
        assert!(!result.contains(IMG));
    }

    #[test]
    fn armor_image_content_blocks_field_uses_same_explicit_text_rule() {
        let result = authority(&[message(json!({
            "role": "user",
            "content": null,
            "content_blocks": [
                {"type": "text", "text": "Inspect chart.png."},
                {"type": "image_url", "image_url": TEST_PNG}
            ]
        }))])
        .expect("content_blocks validates the same way");
        assert_eq!(result, "[authority]\ncurrent: Inspect chart.png.");
    }

    #[test]
    fn armor_image_only_and_blank_or_invisible_companion_turns_fail_closed() {
        for content in [
            json!([{"type": "image_url", "image_url": {"url": TEST_PNG}}]),
            json!([
                {"type": "image_url", "image_url": {"url": TEST_PNG}},
                {"type": "text", "text": "   "}
            ]),
            json!([
                {"type": "image_url", "image_url": {"url": TEST_PNG}},
                {"type": "text", "text": "\u{200b}   "}
            ]),
            json!([
                {"type": "image_url", "image_url": {"url": TEST_PNG}},
                {"type": "text", "text": "\u{feff}"}
            ]),
            json!([
                {"type": "image_url", "image_url": {"url": TEST_PNG}},
                {"type": "text", "text": 7}
            ]),
        ] {
            let result = authority(&[message(json!({"role": "user", "content": content}))]);
            assert!(
                matches!(result, Err(ArmorAuthorityError::AmbiguousHistory(_))),
                "image without explicit nonblank text must fail closed: {result:?}"
            );
        }
    }

    #[test]
    fn armor_image_malformed_unknown_and_remote_payloads_fail_closed() {
        for block in [
            json!({"type": "image_url", "image_url": {"url": "https://example.com/chart.png"}}),
            json!({"type": "image_url", "image_url": {"url": "data:text/plain;base64,QQ=="}}),
            json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,"}}),
            json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,%%%"}}),
            json!({"type": "image_url", "image_url": {"url": TEST_PNG, "detail": "extreme"}}),
            json!({"type": "image_url", "image_url": {}}),
            json!({"type": "image"}),
        ] {
            let result = authority(&[message(json!({
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect this image."},
                    block
                ]
            }))]);
            assert!(
                matches!(result, Err(ArmorAuthorityError::AmbiguousHistory(_))),
                "malformed/remote/unknown image must fail closed: {result:?}"
            );
        }
        for content in [
            json!([
                {"type": "text", "text": "Inspect."},
                {"type": "image_url", "image_url": {"url": TEST_PNG}},
                "not-an-object"
            ]),
            json!([
                {"type": "text", "text": "Inspect."},
                {"type": "image_url", "image_url": {"url": TEST_PNG}},
                {"type": "opaque"}
            ]),
        ] {
            let result = authority(&[message(json!({"role": "user", "content": content}))]);
            assert!(matches!(
                result,
                Err(ArmorAuthorityError::AmbiguousHistory(_))
            ));
        }
    }

    #[test]
    fn armor_image_turn_cannot_combine_tool_result_or_unresolved_tool_output() {
        for content in [
            json!([
                {"type": "text", "text": "Inspect chart.png."},
                {"type": "image_url", "image_url": {"url": TEST_PNG}},
                {"type": "tool_result", "tool_use_id": "call_1", "content": "UNTRUSTED"}
            ]),
            json!([
                {"type": "text", "text": "Inspect chart.png."},
                {"type": "image_url", "image_url": {"url": TEST_PNG}},
                {"type": "tool_result", "content": "missing id"}
            ]),
            json!([
                {"type": "text", "text": "Inspect chart.png."},
                {"type": "image_url", "image_url": {"url": TEST_PNG}},
                {"type": "tool_result", "tool_use_id": "call_1", "content": [
                    {"type": "image_url", "image_url": {"url": TEST_PNG}}
                ]}
            ]),
        ] {
            let result = authority(&[message(json!({"role": "user", "content": content}))]);
            assert!(
                matches!(result, Err(ArmorAuthorityError::AmbiguousHistory(_))),
                "image turn with tool output must fail closed: {result:?}"
            );
        }
    }

    #[test]
    fn armor_image_history_fails_closed_if_any_user_turn_is_incomplete_or_blank() {
        let prior_grant =
            message(json!({"role": "user", "content": "You may edit owner0/report.md."}));
        let image_only = message(json!({
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": TEST_PNG}}]
        }));
        let blank = message(json!({"role": "user", "content": "\u{200b}  "}));
        let image_with_text = message(json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "Inspect chart.png."},
                {"type": "image_url", "image_url": {"url": TEST_PNG}}
            ]
        }));
        for messages in [
            vec![prior_grant.clone(), image_only.clone()],
            vec![image_with_text.clone(), blank],
            vec![
                image_only,
                message(json!({"role": "user", "content": "Summarize."})),
            ],
        ] {
            let result = authority(&messages);
            assert!(
                matches!(result, Err(ArmorAuthorityError::AmbiguousHistory(_))),
                "incomplete or blank turn must fail closed: {result:?}"
            );
        }
    }
}
