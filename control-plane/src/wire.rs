//! OpenAI-compatible request shapes, DeepSeek-V4.1 chat template rendering
//! (byte-for-byte with the published `encoding.py` / Jinja template),
//! streaming `<think>`/DSML and NemoChonk `[TOOL_CALLS]` tool-call parsing,
//! and SSE chunk writers.

use std::collections::HashSet;
use std::collections::VecDeque;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use base64::Engine as _;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::ffi::{ImageRecord, SamplingParams};
use crate::prefix::{IMAGE_TOKEN_ID, PAGE_TOKENS};
use crate::tokenizer::{HfTokenizer, ModelArch, NEMO_VOCAB_SIZE};

pub const IMG: &str = "<｜deepseek_image｜>";
pub const DSML: &str = "｜DSML｜";
const BOS: &str = "<｜begin▁of▁sentence｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";
const SYSTEM_TOKEN: &str = "<｜System｜>";
const USER_TOKEN: &str = "<｜User｜>";
const ASSISTANT_TOKEN: &str = "<｜Assistant｜>";
const LATEST_REMINDER_TOKEN: &str = "<｜latest_reminder｜>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const MAX_TOOL_BLOCK_BYTES: usize = 1024 * 1024;
const MAX_IMAGE_BYTES: usize = 16 * 1024 * 1024;
const DEEPSEEK_MAX_TOP_K: u32 = 129_280;
// NemoChonk Tekken GGUF control-token text: [TOOL_CALLS] 9, [ARGS] 32,
// [THINK] 34, [/THINK] 35, and EOS 2 (</s>).
const NEMO_CALLS_TAG: &str = "[TOOL_CALLS]";
const NEMO_ARGS_TAG: &str = "[ARGS]";
const NEMO_THINK_START: &str = "[THINK]";
const NEMO_THINK_END: &str = "[/THINK]";
const NEMO_EOS_TEXT: &str = "</s>";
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
    pub modalities: Option<Value>,
    #[serde(default)]
    pub audio: Option<Value>,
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
    pub prefix: Option<Value>,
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
    /// Bounded display snippets, never sent to d1-2B as authorization.
    pub armor_context: String,
    /// Complete ordered user authority for d1-2B, or a fail-closed error.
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

pub fn resolve_sampling(
    request: &ChatRequest,
    model_arch: ModelArch,
) -> Result<SamplingParams, String> {
    let temperature = request.temperature.unwrap_or(1.0);
    if !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) {
        return Err("temperature must be between 0 and 2".to_owned());
    }
    let top_p = request.top_p.unwrap_or(1.0);
    if !top_p.is_finite() || !(top_p > 0.0 && top_p <= 1.0) {
        return Err("top_p must be in (0, 1]".to_owned());
    }
    let max_top_k = match model_arch {
        ModelArch::DeepSeekV4 => DEEPSEEK_MAX_TOP_K,
        ModelArch::NemoChonk => NEMO_VOCAB_SIZE as u32,
    };
    let top_k = request.top_k.unwrap_or(0);
    if top_k > max_top_k {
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

const NEMO_MEDIA_SENTINELS: [&str; 5] = [
    "[IMG]",
    "[IMG_BREAK]",
    "[IMG_END]",
    "[AUDIO]",
    "[BEGIN_AUDIO]",
];

fn reject_nemo_media_token(text: &str, what: &str) -> Result<(), String> {
    if let Some(token) = NEMO_MEDIA_SENTINELS
        .iter()
        .copied()
        .find(|&token| text.contains(token))
    {
        return Err(format!(
            "{what} contains NemoChonk media special token {token}; the target6 GGUF path is text-only"
        ));
    }
    Ok(())
}

fn validate_message_media_text(message: &ChatMessage, nemo: bool) -> Result<(), String> {
    let check = |text: &str, what: &str| {
        if nemo {
            reject_nemo_media_token(text, what)
        } else {
            reject_literal_image_token(text, what)
        }
    };
    if let Some(Value::String(content)) = &message.content {
        check(content, "Message content")?;
    }
    if let Some(blocks) = &message.content_blocks {
        for block in blocks {
            if block.get("type").and_then(Value::as_str) == Some("text")
                && let Some(text) = block.get("text").and_then(Value::as_str)
            {
                check(text, "Text block")?;
            }
        }
    }
    if let Some(Value::Array(blocks)) = &message.content {
        for block in blocks {
            if block.get("type").and_then(Value::as_str) == Some("text")
                && let Some(text) = block.get("text").and_then(Value::as_str)
            {
                check(text, "Text block")?;
            }
        }
    }
    if let Some(reasoning) = message_reasoning(message) {
        check(&reasoning, "reasoning_content")?;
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

/// Build the bounded, non-PII Tool Armor context for d1-2B.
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
    let nemo_effort = if tokenizer.is_nemo() {
        Some(resolve_nemo_effort(request)?)
    } else {
        None
    };
    let budget = match &nemo_effort {
        Some((_, budget)) => *budget,
        None => resolve_format_options(request)?.1,
    };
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
        if !tokenizer.is_nemo()
            && message.role == "tool"
            && message.tool_call_id.as_deref().unwrap_or("").is_empty()
        {
            return Err("tool messages require tool_call_id".to_owned());
        }
        validate_message_media_text(message, tokenizer.is_nemo())?;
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

    if tokenizer.is_nemo() {
        let (effort, _) = *nemo_effort.as_ref().expect("nemo effort resolved");
        reject_nemo_media_settings(request)?;
        return build_nemo_prompt(
            tokenizer,
            request,
            effort,
            budget,
            user_prompt,
            armor_context,
            armor_authority,
        );
    }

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
    let mut last_ids: Vec<String> = Vec::new();
    for message in &mut merged {
        if message.role == "assistant" && !message.tool_calls.is_empty() {
            last_ids = message
                .tool_calls
                .iter()
                .map(|call| call.id.clone())
                .collect();
        } else if message.role == "user"
            && let Some(blocks) = &mut message.content_blocks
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
                let mut keyed: Vec<(usize, Value)> = tool_positions
                    .iter()
                    .map(|&pos| {
                        let block = &blocks[pos];
                        let block_id = block
                            .get("tool_use_id")
                            .and_then(Value::as_str)
                            .unwrap_or_default();
                        let mut order = 0usize;
                        for (i, id) in last_ids.iter().enumerate() {
                            if !id.is_empty() && id == block_id {
                                order = i;
                            }
                        }
                        (order, block.clone())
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

fn jinja_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(value) => value.as_f64().is_some_and(|number| number != 0.0),
        Value::String(value) => !value.is_empty(),
        Value::Array(value) => !value.is_empty(),
        Value::Object(value) => !value.is_empty(),
    }
}

fn python_json_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\'' => out.push_str("\\u0027"),
            ch if (ch as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", ch as u32)),
            ch if (ch as u32) < 0x7f => out.push(ch),
            ch => {
                let code = ch as u32;
                if code <= 0xffff {
                    out.push_str(&format!("\\u{:04x}", code));
                } else {
                    let pair = code - 0x1_0000;
                    let high = 0xd800 + (pair >> 10);
                    let low = 0xdc00 + (pair & 0x3ff);
                    out.push_str(&format!("\\u{:04x}\\u{:04x}", high, low));
                }
            }
        }
    }
    out.push('"');
    out
}

fn python_json(v: &Value) -> String {
    match v {
        Value::Null => "null".to_owned(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => python_json_string(s),
        Value::Array(a) => format!(
            "[{}]",
            a.iter().map(python_json).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(o) => {
            let mut keys: Vec<&String> = o.keys().collect();
            keys.sort();
            let body: Vec<String> = keys
                .into_iter()
                .map(|k| format!("{}: {}", python_json_string(k), python_json(&o[k])))
                .collect();
            format!("{{{}}}", body.join(", "))
        }
    }
}

fn resolve_nemo_effort(request: &ChatRequest) -> Result<(&'static str, u32), String> {
    let effort = match &request.reasoning_effort {
        Some(Value::String(value)) if value == "low" => "low",
        Some(Value::String(value)) if value == "high" => "high",
        Some(Value::String(value)) if value == "max" => "max",
        Some(value) if jinja_truthy(value) => {
            return Err("reasoning_effort must be low, high or max".to_owned());
        }
        _ => "high",
    };
    let budget = match effort {
        "low" => 50,
        "high" => 75,
        "max" => 100,
        _ => 75,
    };
    Ok((effort, budget))
}

fn nemo_json_schema(request: &ChatRequest) -> Result<Option<Value>, String> {
    let Some(format) = &request.response_format else {
        return Ok(None);
    };
    match format {
        Value::Null => Ok(None),
        Value::Object(map) => {
            let kind = map
                .get("type")
                .and_then(Value::as_str)
                .ok_or_else(|| "NemoChonk response_format requires type".to_owned())?;
            match kind {
                "text" => Ok(None),
                "json_schema" => {
                    let json_schema = map.get("json_schema").ok_or_else(|| {
                        "NemoChonk response_format json_schema requires json_schema".to_owned()
                    })?;
                    let schema = json_schema.get("schema").unwrap_or(json_schema);
                    if schema.is_null() {
                        Ok(None)
                    } else {
                        Ok(Some(schema.clone()))
                    }
                }
                other => Err(format!(
                    "unsupported NemoChonk response_format type: {other}"
                )),
            }
        }
        _ => Err("NemoChonk response_format must be an object".to_owned()),
    }
}

fn nemo_tool_json(tool: &Value) -> Result<String, String> {
    let function = tool
        .get("function")
        .and_then(Value::as_object)
        .ok_or_else(|| "NemoChonk tool requires function object".to_owned())?;
    let name = function
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| "NemoChonk tool function requires name".to_owned())?;
    let description = function
        .get("description")
        .filter(|value| jinja_truthy(value))
        .cloned()
        .unwrap_or_else(|| Value::String(String::new()));
    let parameters = function
        .get("parameters")
        .filter(|value| jinja_truthy(value))
        .cloned()
        .unwrap_or_else(|| Value::Object(Map::new()));
    let spec = json!({
        "name": name,
        "description": description,
        "parameters": parameters,
    });
    Ok(python_json(&json!({"type": "function", "function": spec})))
}

struct NemoContentState {
    text: bool,
}

fn render_nemo_blocks(
    blocks: &[Value],
    role: &str,
    state: &mut NemoContentState,
    out: &mut String,
    ends_open_think: &mut bool,
) -> Result<(), String> {
    let mut sep = if state.text { "\n\n" } else { "" };
    for block in blocks {
        let Some(object) = block.as_object() else {
            return Err(format!("Unsupported content for {role}"));
        };
        match object.get("type").and_then(Value::as_str) {
            Some("text") => {
                let Some(text_value) = object.get("text") else {
                    continue;
                };
                if !jinja_truthy(text_value) {
                    continue;
                }
                let Some(text) = text_value.as_str() else {
                    return Err("NemoChonk text content must be a string".to_owned());
                };
                reject_nemo_media_token(text, "Text block")?;
                out.push_str(sep);
                out.push_str(text);
                sep = "";
                state.text = true;
                *ends_open_think = false;
            }
            Some("image") | Some("image_url") if role == "user" || role == "tool" => {
                return Err(
                    "NemoChonk target6 GGUF path is text-only (no mmproj loaded)".to_owned(),
                );
            }
            Some("audio") | Some("input_audio") => {
                return Err(
                    "NemoChonk target6 GGUF path does not accept audio content blocks".to_owned(),
                );
            }
            Some("thinking") if role == "assistant" => {
                let Some(thinking) = object.get("thinking").and_then(Value::as_str) else {
                    return Err("NemoChonk thinking block requires string thinking".to_owned());
                };
                out.push_str("[THINK]");
                out.push_str(thinking);
                let closed = match object.get("closed") {
                    None => true,
                    Some(value) => jinja_truthy(value),
                };
                if closed {
                    out.push_str("[/THINK]");
                }
                sep = "";
                state.text = false;
                *ends_open_think = !closed;
            }
            _ => return Err(format!("Unsupported content for {role}")),
        }
    }
    Ok(())
}

fn render_nemo_content(
    message: &ChatMessage,
    role: &str,
    state: &mut NemoContentState,
    out: &mut String,
    ends_open_think: &mut bool,
) -> Result<(), String> {
    if let Some(blocks) = &message.content_blocks {
        return render_nemo_blocks(blocks, role, state, out, ends_open_think);
    }
    match &message.content {
        None | Some(Value::Null) => Ok(()),
        Some(Value::String(text)) => {
            reject_nemo_media_token(text, "Message content")?;
            if !text.is_empty() {
                if state.text {
                    out.push_str("\n\n");
                }
                out.push_str(text);
                state.text = true;
                *ends_open_think = false;
            }
            Ok(())
        }
        Some(Value::Array(blocks)) => render_nemo_blocks(blocks, role, state, out, ends_open_think),
        Some(value) if !jinja_truthy(value) => Ok(()),
        Some(_) => Err(format!("Unsupported content for {role}")),
    }
}

fn render_nemo_tool_result(message: &ChatMessage, out: &mut String) -> Result<(), String> {
    out.push_str("[TOOL_RESULTS]");
    let mut state = NemoContentState { text: false };
    let mut ignored = false;
    render_nemo_content(message, "tool", &mut state, out, &mut ignored)?;
    out.push_str("[/TOOL_RESULTS]");
    Ok(())
}

fn reject_nemo_media_settings(request: &ChatRequest) -> Result<(), String> {
    if request.audio.as_ref().is_some_and(jinja_truthy) {
        return Err("NemoChonk target6 GGUF path does not accept audio output settings".to_owned());
    }
    if let Some(modalities) = &request.modalities
        && jinja_truthy(modalities)
        && !matches!(
            modalities,
            Value::Array(items) if items.len() == 1 && items[0].as_str() == Some("text")
        )
    {
        return Err("NemoChonk target6 GGUF path supports only the text modality".to_owned());
    }
    Ok(())
}

fn build_nemo_prompt(
    tokenizer: &HfTokenizer,
    request: &ChatRequest,
    effort: &str,
    budget: u32,
    user_prompt: String,
    armor_context: String,
    armor_authority: Result<ArmorAuthority, ArmorAuthorityError>,
) -> Result<PromptPlan, String> {
    let json_schema = nemo_json_schema(request)?;
    let mut prompt = String::from("<s>");
    let mut state = NemoContentState { text: false };
    let mut first_user = true;
    let mut calls: Vec<&ToolCall> = Vec::new();
    let mut results: Vec<&ChatMessage> = Vec::new();
    let mut ends_open_think = false;
    for (index, message) in request.messages.iter().enumerate() {
        let first = index == 0 || request.messages[index - 1].role != message.role;
        let last =
            index + 1 == request.messages.len() || request.messages[index + 1].role != message.role;
        if first || message.role == "system" {
            state.text = false;
        }
        match message.role.as_str() {
            "system" => {
                ends_open_think = false;
                prompt.push_str("[SYSTEM_PROMPT]");
                render_nemo_content(
                    message,
                    "system",
                    &mut state,
                    &mut prompt,
                    &mut ends_open_think,
                )?;
                prompt.push_str("[/SYSTEM_PROMPT]");
            }
            "user" => {
                ends_open_think = false;
                if first_user {
                    first_user = false;
                    if let Some(tools) = &request.tools
                        && !tools.is_empty()
                    {
                        prompt.push_str("[AVAILABLE_TOOLS][");
                        for (tool_index, tool) in tools.iter().enumerate() {
                            if tool_index > 0 {
                                prompt.push_str(", ");
                            }
                            prompt.push_str(&nemo_tool_json(tool)?);
                        }
                        prompt.push_str("][/AVAILABLE_TOOLS]");
                    }
                    let settings = match &json_schema {
                        Some(schema) => json!({
                            "json_schema": schema,
                            "reasoning_effort": effort,
                        }),
                        None => json!({"reasoning_effort": effort}),
                    };
                    prompt.push_str("[MODEL_SETTINGS]");
                    prompt.push_str(&python_json(&settings));
                    prompt.push_str("[/MODEL_SETTINGS]");
                }
                if first {
                    prompt.push_str("[INST]");
                }
                render_nemo_content(
                    message,
                    "user",
                    &mut state,
                    &mut prompt,
                    &mut ends_open_think,
                )?;
                if last {
                    prompt.push_str("[/INST]");
                }
            }
            "assistant" => {
                if let Some(reasoning) = &message.reasoning_content
                    && jinja_truthy(reasoning)
                {
                    let Some(reasoning) = reasoning.as_str() else {
                        return Err("NemoChonk reasoning_content must be a string".to_owned());
                    };
                    reject_nemo_media_token(reasoning, "reasoning_content")?;
                    prompt.push_str("[THINK]");
                    prompt.push_str(reasoning);
                    prompt.push_str("[/THINK]");
                    state.text = false;
                    ends_open_think = false;
                }
                render_nemo_content(
                    message,
                    "assistant",
                    &mut state,
                    &mut prompt,
                    &mut ends_open_think,
                )?;
                if first {
                    calls.clear();
                }
                if let Some(tool_calls) = &message.tool_calls {
                    for call in tool_calls {
                        normalize_tool_call(call)?;
                        calls.push(call);
                    }
                }
                if last {
                    for call in &calls {
                        let args = &call.function.arguments;
                        prompt.push_str("[TOOL_CALLS]");
                        prompt.push_str(&call.function.name);
                        prompt.push_str("[ARGS]");
                        if !jinja_truthy(args) {
                            prompt.push_str("{}");
                        } else if let Value::String(args) = args {
                            prompt.push_str(args);
                        } else {
                            prompt.push_str(&python_json(args));
                        }
                        ends_open_think = false;
                    }
                    let prefix = message.prefix.as_ref().is_some_and(jinja_truthy);
                    if !prefix {
                        prompt.push_str("</s>");
                        ends_open_think = false;
                    }
                }
            }
            "tool" => {
                ends_open_think = false;
                results.push(message);
                if last {
                    let ids: Vec<Option<&str>> =
                        calls.iter().map(|call| call.id.as_deref()).collect();
                    for id in &ids {
                        let Some(id) = *id else {
                            continue;
                        };
                        if id.is_empty() {
                            continue;
                        }
                        for result in &results {
                            if result.tool_call_id.as_deref() == Some(id) {
                                render_nemo_tool_result(result, &mut prompt)?;
                            }
                        }
                    }
                    for result in &results {
                        let result_id = result.tool_call_id.as_deref();
                        if result_id.is_none_or(|id| id.is_empty()) || !ids.contains(&result_id) {
                            render_nemo_tool_result(result, &mut prompt)?;
                        }
                    }
                    results.clear();
                    calls.clear();
                }
            }
            other => return Err(format!("Unsupported role: {other}")),
        }
    }
    reject_nemo_media_token(&prompt, "NemoChonk prompt")?;
    let tokens = tokenizer
        .encode(&prompt)
        .map_err(|err| format!("tokenizer failed: {err}"))?;
    if tokens.is_empty() {
        return Err("prompt produced zero tokens".to_owned());
    }
    Ok(PromptPlan {
        tokens,
        canonical: prompt,
        user_prompt,
        armor_context,
        armor_authority,
        image_hashes: Vec::new(),
        images: Vec::new(),
        thinking_enabled: true,
        prompt_opens_think: ends_open_think,
        budget,
        system_tools_byte_end: None,
        system_tools_page: None,
        prefix_boundaries: Vec::new(),
    })
}

fn calls_open() -> String {
    format!("<{DSML} calls>")
}
fn calls_close() -> String {
    format!("</{DSML} calls>")
}
fn invoke_open() -> String {
    format!("<{DSML} invoke name=\"")
}
fn invoke_close() -> String {
    format!("</{DSML} invoke>")
}
fn param_open() -> String {
    format!("<{DSML} parameter name=\"")
}
fn param_close() -> String {
    format!("</{DSML} parameter>")
}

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

fn is_json_whitespace(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\r')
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NemoMode {
    Content,
    Thinking,
    CallName,
    CallArgs,
    Done,
}

static PARSER_COUNTER: AtomicU64 = AtomicU64::new(1);

pub struct OutputParser {
    arch: ModelArch,
    mode: Mode,
    nemo_mode: NemoMode,
    buf: String,
    events: VecDeque<OutputEvent>,
    reasoning: String,
    content: String,
    tool_calls: Vec<ParsedToolCall>,
    current_param_name: String,
    current_param_string: bool,
    param_buf: String,
    args_buf: String,
    first_param: bool,
    param_names: HashSet<String>,
    nemo_call_name: String,
    nemo_args: String,
    nemo_args_depth: usize,
    nemo_args_in_string: bool,
    nemo_args_escape: bool,
    id_prefix: u64,
}

impl OutputParser {
    pub fn new(thinking_enabled: bool) -> Self {
        Self::with_mode(
            if thinking_enabled {
                Mode::Start
            } else {
                Mode::Content
            },
            ModelArch::DeepSeekV4,
        )
    }

    /// Construct from the rendered prompt's assistant transition: when the
    /// prompt already opened `<think>`, generation begins in reasoning mode.
    pub fn new_for_prompt(thinking_enabled: bool, prompt_opens_think: bool) -> Self {
        Self::with_mode(
            if prompt_opens_think {
                Mode::Thinking
            } else if thinking_enabled {
                Mode::Start
            } else {
                Mode::Content
            },
            ModelArch::DeepSeekV4,
        )
    }

    /// Select the architecture's native output grammar. The default keeps the
    /// legacy DeepSeek-V4.1 DSML parser unchanged.
    pub fn with_model_arch(mut self, model_arch: ModelArch) -> Self {
        self.arch = model_arch;
        self.nemo_mode = if self.mode == Mode::Thinking {
            NemoMode::Thinking
        } else {
            NemoMode::Content
        };
        self
    }

    fn with_mode(mode: Mode, arch: ModelArch) -> Self {
        let nemo_mode = if mode == Mode::Thinking {
            NemoMode::Thinking
        } else {
            NemoMode::Content
        };
        Self {
            arch,
            mode,
            nemo_mode,
            buf: String::new(),
            events: VecDeque::new(),
            reasoning: String::new(),
            content: String::new(),
            tool_calls: Vec::new(),
            current_param_name: String::new(),
            current_param_string: false,
            param_buf: String::new(),
            args_buf: String::new(),
            first_param: true,
            param_names: HashSet::new(),
            nemo_call_name: String::new(),
            nemo_args: String::new(),
            nemo_args_depth: 0,
            nemo_args_in_string: false,
            nemo_args_escape: false,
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

    pub fn push(&mut self, text: &str) -> Result<Vec<OutputEvent>, String> {
        self.buf.push_str(text);
        if self.arch == ModelArch::NemoChonk {
            self.process_nemo(false)?;
        } else {
            self.process(false)?;
        }
        Ok(self.events.drain(..).collect())
    }

    pub fn finish(&mut self) -> Result<Vec<OutputEvent>, String> {
        if self.arch == ModelArch::NemoChonk {
            self.process_nemo(true)?;
        } else {
            self.process(true)?;
        }
        Ok(self.events.drain(..).collect())
    }

    pub fn parsed(&self) -> ParsedOutput {
        ParsedOutput {
            reasoning: self.reasoning.clone(),
            content: self.content.clone(),
            tool_calls: self.tool_calls.clone(),
        }
    }

    fn dsml_bytes(&self) -> usize {
        self.buf.len() + self.param_buf.len() + self.args_buf.len()
    }

    fn check_dsml_limit(&self) -> Result<(), String> {
        if self.dsml_bytes() > MAX_TOOL_BLOCK_BYTES {
            return Err("DSML tool block exceeds 1 MiB".to_owned());
        }
        Ok(())
    }

    fn process(&mut self, eof: bool) -> Result<(), String> {
        const NEMO_THINK_OPEN: &str = "[THINK]";
        const NEMO_THINK_CLOSE: &str = "[/THINK]";
        loop {
            match self.mode {
                Mode::Start => {
                    if self.buf.starts_with(THINK_OPEN) {
                        self.buf.drain(..THINK_OPEN.len());
                        self.mode = Mode::Thinking;
                        continue;
                    }
                    if self.buf.starts_with(NEMO_THINK_OPEN) {
                        self.buf.drain(..NEMO_THINK_OPEN.len());
                        self.mode = Mode::Thinking;
                        continue;
                    }
                    if self.buf.starts_with(THINK_CLOSE) {
                        self.buf.drain(..THINK_CLOSE.len());
                        self.mode = Mode::Content;
                        continue;
                    }
                    if self.buf.starts_with(NEMO_THINK_CLOSE) {
                        self.buf.drain(..NEMO_THINK_CLOSE.len());
                        self.mode = Mode::Content;
                        continue;
                    }
                    if !eof
                        && (THINK_OPEN.starts_with(self.buf.as_str())
                            || NEMO_THINK_OPEN.starts_with(self.buf.as_str()))
                    {
                        return Ok(());
                    }
                    self.mode = Mode::Content;
                }
                Mode::Thinking => {
                    if self.reasoning.is_empty() {
                        if self.buf.starts_with(THINK_OPEN) {
                            self.buf.drain(..THINK_OPEN.len());
                            continue;
                        }
                        if self.buf.starts_with(NEMO_THINK_OPEN) {
                            self.buf.drain(..NEMO_THINK_OPEN.len());
                            continue;
                        }
                        if !eof
                            && (THINK_OPEN.starts_with(self.buf.as_str())
                                || NEMO_THINK_OPEN.starts_with(self.buf.as_str()))
                        {
                            return Ok(());
                        }
                    }
                    let close = [THINK_CLOSE, NEMO_THINK_CLOSE]
                        .into_iter()
                        .filter_map(|m| self.buf.find(m).map(|p| (p, m)))
                        .min_by_key(|(p, _)| *p);
                    if let Some((pos, marker)) = close {
                        let text = self.buf[..pos].to_owned();
                        if !text.is_empty() {
                            self.emit(OutputEvent::Reasoning(text));
                        }
                        self.buf.drain(..pos + marker.len());
                        self.mode = Mode::Content;
                        continue;
                    }
                    if eof {
                        let text = std::mem::take(&mut self.buf);
                        if !text.is_empty() {
                            self.emit(OutputEvent::Reasoning(text));
                        }
                        self.mode = Mode::Content;
                        return Ok(());
                    }
                    let keep = longest_suffix_prefix(&self.buf, THINK_CLOSE)
                        .max(longest_suffix_prefix(&self.buf, NEMO_THINK_CLOSE));
                    let drain = self.buf.len().saturating_sub(keep);
                    if drain > 0 {
                        let text = self.buf[..drain].to_owned();
                        self.buf.drain(..drain);
                        self.emit(OutputEvent::Reasoning(text));
                    }
                    return Ok(());
                }
                Mode::Content => {
                    let marker = calls_open();
                    if let Some(pos) = self.buf.find(&marker) {
                        let mut text = self.buf[..pos].to_owned();
                        if text.ends_with("\n\n") {
                            text.truncate(text.len() - 2);
                        }
                        if !text.is_empty() {
                            self.emit(OutputEvent::Content(text));
                        }
                        self.buf.drain(..pos + marker.len());
                        self.mode = Mode::CallsWaiting;
                        continue;
                    }
                    if eof {
                        let text = std::mem::take(&mut self.buf);
                        if !text.is_empty() {
                            self.emit(OutputEvent::Content(text));
                        }
                        return Ok(());
                    }
                    let keep = longest_suffix_prefix(&self.buf, &marker);
                    let mut safe = self.buf.len().saturating_sub(keep);
                    // Hold only the two template separator newlines across fragments.
                    let mut held = 0usize;
                    while held < 2 && safe > 0 && self.buf.as_bytes()[safe - 1] == b'\n' {
                        safe -= 1;
                        held += 1;
                    }
                    if safe > 0 {
                        let text = self.buf[..safe].to_owned();
                        self.buf.drain(..safe);
                        self.emit(OutputEvent::Content(text));
                    }
                    return Ok(());
                }
                Mode::CallsWaiting => {
                    self.check_dsml_limit()?;
                    let close = calls_close();
                    let open = invoke_open();
                    let close_pos = self.buf.find(&close);
                    let open_pos = self.buf.find(&open);
                    match (open_pos, close_pos) {
                        (Some(o), c) if c.is_none_or(|c| o < c) => {
                            let after = o + open.len();
                            let Some(rel_end) = self.buf[after..].find('>') else {
                                return Ok(());
                            };
                            let end = after + rel_end;
                            let header = self.buf[after..end].to_owned();
                            let Some(quote) = header.find('"') else {
                                return Err("malformed DSML invoke name".to_owned());
                            };
                            let name = header[..quote].to_owned();
                            if name.is_empty() {
                                return Err("empty DSML invoke name".to_owned());
                            }
                            if header[quote + 1..].trim() != "" {
                                return Err("unexpected attributes on DSML invoke".to_owned());
                            }
                            self.buf.drain(..=end);
                            let index = self.tool_calls.len() as u32;
                            let id = format!("call_{:x}_{}", self.id_prefix, index + 1);
                            self.tool_calls.push(ParsedToolCall {
                                id: id.clone(),
                                name: name.clone(),
                                arguments: String::new(),
                            });
                            self.args_buf.clear();
                            self.param_buf.clear();
                            self.param_names.clear();
                            self.first_param = true;
                            self.emit(OutputEvent::ToolCallStart { index, id, name });
                            self.mode = Mode::Invoke;
                            continue;
                        }
                        (_, Some(c)) => {
                            self.buf.drain(..c + close.len());
                            self.emit(OutputEvent::ToolCallsReady);
                            self.mode = Mode::Content;
                            continue;
                        }
                        _ => {
                            if eof {
                                return Err("unterminated DSML calls block".to_owned());
                            }
                            return Ok(());
                        }
                    }
                }
                Mode::Invoke => {
                    self.check_dsml_limit()?;
                    let close = calls_close();
                    let invoke = invoke_close();
                    let popen = param_open();
                    let ci = self.buf.find(&invoke);
                    let cp = self.buf.find(&popen);
                    let cc = self.buf.find(&close);
                    match (cp, ci, cc) {
                        (Some(p), i, _) if i.is_none_or(|i| p < i) => {
                            self.buf.drain(..p + popen.len());
                            self.mode = Mode::ParamHeader;
                            self.parse_param_header(false)?;
                            continue;
                        }
                        (_, Some(i), _) => {
                            self.buf.drain(..i + invoke.len());
                            let index = (self.tool_calls.len().saturating_sub(1)) as u32;
                            let closing = if self.first_param {
                                self.args_buf.push_str("{}");
                                "{}"
                            } else {
                                self.args_buf.push('}');
                                "}"
                            };
                            self.emit(OutputEvent::ToolCallArgs {
                                index,
                                args: closing.to_owned(),
                            });
                            if let Some(call) = self.tool_calls.get_mut(index as usize) {
                                call.arguments = self.args_buf.clone();
                            }
                            self.emit(OutputEvent::ToolCallEnd { index });
                            self.mode = Mode::CallsWaiting;
                            continue;
                        }
                        (None, None, Some(c)) => {
                            self.buf.drain(..c + close.len());
                            return Err("DSML calls closed inside invoke".to_owned());
                        }
                        _ => {
                            if eof {
                                return Err("incomplete DSML invoke".to_owned());
                            }
                            return Ok(());
                        }
                    }
                }
                Mode::ParamHeader => {
                    self.parse_param_header(eof)?;
                    if self.mode != Mode::ParamValue {
                        return Ok(());
                    }
                    continue;
                }
                Mode::ParamValue => {
                    self.check_dsml_limit()?;
                    let close = param_close();
                    if let Some(pos) = self.buf.find(&close) {
                        self.param_buf.push_str(&self.buf[..pos]);
                        self.buf.drain(..pos + close.len());
                        self.check_dsml_limit()?;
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
                        self.args_buf.push_str(&fragment);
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
                    let keep = longest_suffix_prefix(&self.buf, &close);
                    let drain = self.buf.len().saturating_sub(keep);
                    if drain > 0 {
                        let chunk = self.buf[..drain].to_owned();
                        self.buf.drain(..drain);
                        self.param_buf.push_str(&chunk);
                    }
                    return Ok(());
                }
            }
        }
    }

    fn parse_param_header(&mut self, eof: bool) -> Result<(), String> {
        let Some(end) = self.buf.find('>') else {
            if eof {
                return Err("unterminated DSML parameter header".to_owned());
            }
            return Ok(());
        };
        let header = self.buf[..end].to_owned();
        self.buf.drain(..=end);
        let Some(quote) = header.find('"') else {
            return Err("malformed DSML parameter name".to_owned());
        };
        let name = header[..quote].to_owned();
        if name.is_empty() {
            return Err("empty DSML parameter name".to_owned());
        }
        if !self.param_names.insert(name.clone()) {
            return Err(format!("duplicate DSML parameter name: {name}"));
        }
        let rest = header[quote + 1..].trim();
        let Some(value_part) = rest.strip_prefix("string=\"") else {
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

    fn process_nemo(&mut self, eof: bool) -> Result<(), String> {
        const CONTENT_MARKERS: [&str; 5] = [
            NEMO_CALLS_TAG,
            NEMO_THINK_START,
            NEMO_THINK_END,
            NEMO_ARGS_TAG,
            NEMO_EOS_TEXT,
        ];
        const NAME_STOPS: [&str; 5] = [
            NEMO_ARGS_TAG,
            NEMO_CALLS_TAG,
            NEMO_THINK_START,
            NEMO_THINK_END,
            NEMO_EOS_TEXT,
        ];
        loop {
            match self.nemo_mode {
                NemoMode::Done => {
                    self.buf.clear();
                    return Ok(());
                }
                NemoMode::Content => {
                    let found = CONTENT_MARKERS
                        .iter()
                        .filter_map(|&marker| self.buf.find(marker).map(|pos| (pos, marker)))
                        .min_by_key(|(pos, _)| *pos);
                    if let Some((pos, marker)) = found {
                        if pos > 0 {
                            let text = self.buf[..pos].to_owned();
                            self.emit(OutputEvent::Content(text));
                        }
                        self.buf.drain(..pos + marker.len());
                        if marker == NEMO_CALLS_TAG {
                            self.nemo_call_name.clear();
                            self.nemo_mode = NemoMode::CallName;
                        } else if marker == NEMO_THINK_START {
                            self.nemo_mode = NemoMode::Thinking;
                        } else if marker == NEMO_THINK_END {
                            // Stray closing think markers do not belong in content.
                        } else if marker == NEMO_ARGS_TAG {
                            return Err(
                                "unexpected NemoChonk [ARGS] marker outside a tool call".to_owned()
                            );
                        } else {
                            self.buf.clear();
                            self.nemo_mode = NemoMode::Done;
                            return Ok(());
                        }
                        continue;
                    }
                    if eof {
                        let text = std::mem::take(&mut self.buf);
                        if !text.is_empty() {
                            self.emit(OutputEvent::Content(text));
                        }
                        return Ok(());
                    }
                    let keep = CONTENT_MARKERS
                        .iter()
                        .map(|&marker| longest_suffix_prefix(&self.buf, marker))
                        .max()
                        .unwrap_or(0);
                    let drain = self.buf.len().saturating_sub(keep);
                    if drain > 0 {
                        let text = self.buf[..drain].to_owned();
                        self.buf.drain(..drain);
                        self.emit(OutputEvent::Content(text));
                    }
                    return Ok(());
                }
                NemoMode::Thinking => {
                    let close = self
                        .buf
                        .find(NEMO_THINK_END)
                        .map(|pos| (pos, NEMO_THINK_END));
                    let eos = self.buf.find(NEMO_EOS_TEXT).map(|pos| (pos, NEMO_EOS_TEXT));
                    let found = match (close, eos) {
                        (Some(close), Some(eos)) => {
                            Some(if close.0 <= eos.0 { close } else { eos })
                        }
                        (close, eos) => close.or(eos),
                    };
                    if let Some((pos, marker)) = found {
                        if pos > 0 {
                            let text = self.buf[..pos].to_owned();
                            self.emit(OutputEvent::Reasoning(text));
                        }
                        self.buf.drain(..pos + marker.len());
                        if marker == NEMO_THINK_END {
                            self.nemo_mode = NemoMode::Content;
                        } else {
                            self.buf.clear();
                            self.nemo_mode = NemoMode::Done;
                            return Ok(());
                        }
                        continue;
                    }
                    if eof {
                        let text = std::mem::take(&mut self.buf);
                        if !text.is_empty() {
                            self.emit(OutputEvent::Reasoning(text));
                        }
                        return Ok(());
                    }
                    let keep = longest_suffix_prefix(&self.buf, NEMO_THINK_END)
                        .max(longest_suffix_prefix(&self.buf, NEMO_EOS_TEXT));
                    let drain = self.buf.len().saturating_sub(keep);
                    if drain > 0 {
                        let text = self.buf[..drain].to_owned();
                        self.buf.drain(..drain);
                        self.emit(OutputEvent::Reasoning(text));
                    }
                    return Ok(());
                }
                NemoMode::CallName => {
                    if self.buf.is_empty() {
                        if eof {
                            return Err("incomplete NemoChonk tool call: missing [ARGS]".to_owned());
                        }
                        return Ok(());
                    }
                    let found = NAME_STOPS
                        .iter()
                        .filter_map(|&marker| self.buf.find(marker).map(|pos| (pos, marker)))
                        .min_by_key(|(pos, _)| *pos);
                    if let Some((pos, marker)) = found {
                        if self.nemo_call_name.len().saturating_add(pos) > MAX_TOOL_BLOCK_BYTES {
                            return Err("NemoChonk tool block exceeds 1 MiB".to_owned());
                        }
                        self.nemo_call_name.push_str(&self.buf[..pos]);
                        self.buf.drain(..pos + marker.len());
                        if marker != NEMO_ARGS_TAG {
                            return Err("malformed NemoChonk tool call: missing [ARGS]".to_owned());
                        }
                        let name = self.nemo_call_name.trim().to_owned();
                        if name.is_empty()
                            || name
                                .chars()
                                .any(|ch| ch.is_control() || matches!(ch, '<' | '>'))
                        {
                            return Err("malformed NemoChonk tool call name".to_owned());
                        }
                        self.nemo_call_name = name;
                        self.nemo_args.clear();
                        self.nemo_args_depth = 0;
                        self.nemo_args_in_string = false;
                        self.nemo_args_escape = false;
                        self.nemo_mode = NemoMode::CallArgs;
                        continue;
                    }
                    if eof {
                        return Err("incomplete NemoChonk tool call: missing [ARGS]".to_owned());
                    }
                    let keep = NAME_STOPS
                        .iter()
                        .map(|&marker| longest_suffix_prefix(&self.buf, marker))
                        .max()
                        .unwrap_or(0);
                    let drain = self.buf.len().saturating_sub(keep);
                    if self.nemo_call_name.len().saturating_add(drain) > MAX_TOOL_BLOCK_BYTES {
                        return Err("NemoChonk tool block exceeds 1 MiB".to_owned());
                    }
                    if drain > 0 {
                        self.nemo_call_name.push_str(&self.buf[..drain]);
                        self.buf.drain(..drain);
                    }
                    return Ok(());
                }
                NemoMode::CallArgs => {
                    let name_len = self.nemo_call_name.len();
                    if self.nemo_args_depth == 0 {
                        let bytes = self.buf.as_bytes();
                        let Some(offset) = bytes.iter().position(|&byte| !is_json_whitespace(byte))
                        else {
                            if eof {
                                return Err(
                                    "incomplete NemoChonk tool call: missing arguments".to_owned()
                                );
                            }
                            if name_len.saturating_add(self.buf.len()) > MAX_TOOL_BLOCK_BYTES {
                                return Err("NemoChonk tool block exceeds 1 MiB".to_owned());
                            }
                            return Ok(());
                        };
                        if name_len.saturating_add(offset) > MAX_TOOL_BLOCK_BYTES {
                            return Err("NemoChonk tool block exceeds 1 MiB".to_owned());
                        }
                        if bytes[offset] != b'{' {
                            return Err(
                                "malformed NemoChonk tool call: arguments must be a JSON object"
                                    .to_owned(),
                            );
                        }
                        self.buf.drain(..offset);
                        self.nemo_args_depth = 1;
                        self.nemo_args_in_string = false;
                        self.nemo_args_escape = false;
                        self.nemo_args.push('{');
                        self.buf.drain(..1);
                    }
                    let mut depth = self.nemo_args_depth;
                    let mut in_string = self.nemo_args_in_string;
                    let mut escape = self.nemo_args_escape;
                    let bytes = self.buf.as_bytes();
                    let mut consumed = 0usize;
                    let mut completed = false;
                    for &byte in bytes {
                        consumed += 1;
                        if in_string {
                            if escape {
                                escape = false;
                            } else if byte == b'\\' {
                                escape = true;
                            } else if byte == b'"' {
                                in_string = false;
                            }
                        } else {
                            match byte {
                                b'"' => in_string = true,
                                b'{' | b'[' => depth = depth.saturating_add(1),
                                b'}' | b']' => {
                                    if depth == 0 {
                                        return Err(
                                            "malformed NemoChonk tool call arguments".to_owned()
                                        );
                                    }
                                    depth -= 1;
                                    if depth == 0 {
                                        completed = true;
                                        break;
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    self.nemo_args_depth = depth;
                    self.nemo_args_in_string = in_string;
                    self.nemo_args_escape = escape;
                    if name_len
                        .saturating_add(self.nemo_args.len())
                        .saturating_add(consumed)
                        > MAX_TOOL_BLOCK_BYTES
                    {
                        return Err("NemoChonk tool block exceeds 1 MiB".to_owned());
                    }
                    self.nemo_args.push_str(&self.buf[..consumed]);
                    self.buf.drain(..consumed);
                    if completed {
                        let raw = std::mem::take(&mut self.nemo_args);
                        let value: Value = serde_json::from_str(&raw).map_err(|err| {
                            format!("malformed NemoChonk tool call arguments: {err}")
                        })?;
                        if !value.is_object() {
                            return Err(
                                "NemoChonk tool call arguments must be a JSON object".to_owned()
                            );
                        }
                        let index = self.tool_calls.len() as u32;
                        let id = format!("call_{:x}_{}", self.id_prefix, index + 1);
                        let name = std::mem::take(&mut self.nemo_call_name);
                        self.tool_calls.push(ParsedToolCall {
                            id: id.clone(),
                            name: name.clone(),
                            arguments: String::new(),
                        });
                        self.emit(OutputEvent::ToolCallStart { index, id, name });
                        self.emit(OutputEvent::ToolCallArgs { index, args: raw });
                        self.emit(OutputEvent::ToolCallEnd { index });
                        self.nemo_mode = NemoMode::Content;
                        continue;
                    }
                    if eof {
                        return Err("incomplete NemoChonk tool call arguments".to_owned());
                    }
                    return Ok(());
                }
            }
        }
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
    fn nemo_tokenizer() -> Option<HfTokenizer> {
        let path = std::env::var("HALOMESH_GGUF_TEST_SHARD0").ok()?;
        Some(HfTokenizer::from_gguf_shard(&path).expect("gguf tokenizer"))
    }

    fn nemo_request(value: Value) -> ChatRequest {
        serde_json::from_value(value).expect("nemo request")
    }

    fn nemo_parser() -> OutputParser {
        OutputParser::new(true).with_model_arch(ModelArch::NemoChonk)
    }

    fn parse_nemo_chunks(text: &str, step: usize) -> Result<ParsedOutput, String> {
        let mut parser = nemo_parser();
        let chars: Vec<char> = text.chars().collect();
        for chunk in chars.chunks(step.max(1)) {
            let piece: String = chunk.iter().collect();
            parser.push(&piece)?;
        }
        parser.finish()?;
        Ok(parser.parsed())
    }

    #[test]
    fn nemo_python_json_matches_jinja_tojson_escaping() {
        let value = json!({"b": "x<y>&'é", "a": [1, true, null]});
        assert_eq!(
            python_json(&value),
            "{\"a\": [1, true, null], \"b\": \"x\\u003cy\\u003e\\u0026\\u0027\\u00e9\"}"
        );
    }

    #[test]
    fn nemo_prompt_and_think_parser() {
        let Some(tok) = nemo_tokenizer() else {
            return;
        };
        let req = nemo_request(serde_json::json!({
            "model": "m",
            "messages": [{"role":"user","content":"hi"}]
        }));
        let plan = build_prompt(&tok, &req, true).expect("nemo prompt");
        assert_eq!(
            plan.canonical,
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]hi[/INST]"
        );
        assert_eq!(
            plan.tokens,
            vec![
                1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 4420,
                4
            ]
        );
        assert_eq!(plan.tokens[0], 1);
        assert!(plan.thinking_enabled);
        assert!(!plan.prompt_opens_think);
        let mut p = OutputParser::new_for_prompt(plan.thinking_enabled, plan.prompt_opens_think)
            .with_model_arch(tok.arch());
        let mut ev = p.push("[THINK]plan ok[/THINK]answer").unwrap();
        ev.extend(p.finish().unwrap());
        let parsed = p.parsed();
        assert_eq!(parsed.reasoning, "plan ok");
        assert_eq!(parsed.content, "answer");
    }

    #[test]
    fn nemo_template_roles_tools_settings_and_newline_separators() {
        let Some(tok) = nemo_tokenizer() else {
            return;
        };
        let req = nemo_request(json!({
            "model": "m",
            "reasoning_effort": "low",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "schema": {
                        "type": "object",
                        "properties": {"answer": {"type": "string"}}
                    }
                }
            },
            "tools": [{
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look up",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}}
                    }
                }
            }],
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "u1"},
                {"role": "user", "content": "u2"},
                {
                    "role": "assistant",
                    "reasoning_content": "r1",
                    "content": "a1",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": "{\"query\":\"q\"}"
                        }
                    }]
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "result"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "a"},
                        {"type": "text", "text": "b"}
                    ]
                }
            ]
        }));
        let plan = build_prompt(&tok, &req, true).expect("nemo prompt");
        let expected = concat!(
            "<s>[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT]",
            "[AVAILABLE_TOOLS][",
            "{\"function\": {\"description\": \"Look up\", \"name\": \"lookup\", ",
            "\"parameters\": {\"properties\": {\"query\": {\"type\": \"string\"}}, ",
            "\"type\": \"object\"}}, \"type\": \"function\"}",
            "][/AVAILABLE_TOOLS]",
            "[MODEL_SETTINGS]{",
            "\"json_schema\": {\"properties\": {\"answer\": {\"type\": \"string\"}}, ",
            "\"type\": \"object\"}, \"reasoning_effort\": \"low\"}[/MODEL_SETTINGS]",
            "[INST]u1\n\nu2[/INST]",
            "[THINK]r1[/THINK]a1[TOOL_CALLS]lookup[ARGS]{\"query\":\"q\"}</s>",
            "[TOOL_RESULTS]result[/TOOL_RESULTS]",
            "[INST]ab[/INST]"
        );
        assert_eq!(plan.canonical, expected);
        assert_eq!(plan.budget, 50);
    }

    #[test]
    fn nemo_thinking_blocks_and_unmatched_tool_results_follow_template() {
        let Some(tok) = nemo_tokenizer() else {
            return;
        };
        let req = nemo_request(json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "q"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "plan"},
                        {"type": "text", "text": "ans"}
                    ]
                },
                {"role": "assistant", "content": "tail"},
                {"role": "tool", "content": "orphan"}
            ]
        }));
        let plan = build_prompt(&tok, &req, true).expect("nemo prompt");
        assert_eq!(
            plan.canonical,
            concat!(
                "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]",
                "[INST]q[/INST]",
                "[THINK]plan[/THINK]ans\n\ntail</s>",
                "[TOOL_RESULTS]orphan[/TOOL_RESULTS]"
            )
        );
        assert!(!plan.prompt_opens_think);
    }

    #[test]
    fn nemo_rejects_unsupported_roles_content_effort_and_response_format() {
        let Some(tok) = nemo_tokenizer() else {
            return;
        };
        let unsupported = [
            json!({
                "model": "m",
                "messages": [{"role": "user", "content": "q"}, {"role": "latest_reminder", "content": "r"}]
            }),
            json!({
                "model": "m",
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "q"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                ]}]
            }),
            json!({
                "model": "m",
                "messages": [{"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "c1", "content": "x"}
                ]}]
            }),
            json!({
                "model": "m",
                "reasoning_effort": "medium",
                "messages": [{"role": "user", "content": "q"}]
            }),
            json!({
                "model": "m",
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": "q"}]
            }),
            json!({
                "model": "m",
                "modalities": ["text", "audio"],
                "messages": [{"role": "user", "content": "q"}]
            }),
            json!({
                "model": "m",
                "audio": {"voice": "alloy", "format": "wav"},
                "messages": [{"role": "user", "content": "q"}]
            }),
            json!({
                "model": "m",
                "tools": [{"type": "function", "function": {"description": "missing name"}}],
                "messages": [{"role": "user", "content": "q"}]
            }),
        ];
        for value in unsupported {
            let req = nemo_request(value);
            assert!(
                build_prompt(&tok, &req, true).is_err(),
                "unsupported Nemo request must be rejected: {req:?}"
            );
        }
    }

    #[test]
    fn nemo_rejects_literal_media_sentinels_and_audio_blocks() {
        let Some(tok) = nemo_tokenizer() else {
            return;
        };
        for content in [
            json!("[IMG]"),
            json!("ordinary text with [AUDIO] in it"),
            json!([{"type": "text", "text": "[IMG_BREAK]"}]),
            json!([{"type": "audio"}, {"type": "text", "text": "hi"}]),
            json!([{"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}]),
        ] {
            let req = nemo_request(json!({
                "model": "m",
                "messages": [{"role": "user", "content": content}]
            }));
            assert!(
                build_prompt(&tok, &req, true).is_err(),
                "Nemo media sentinel or audio block must be rejected: {req:?}"
            );
        }
    }

    #[test]
    fn nemo_ordinary_token_129264_is_not_an_image() {
        let Some(tok) = nemo_tokenizer() else {
            return;
        };
        assert_eq!(tok.decode(&[129_264]).expect("decode token"), "্রু");
        assert_ne!(
            tok.encode("[IMG]").expect("encode image marker"),
            vec![129_264]
        );
        assert_eq!(tok.encode("[IMG]").expect("encode image marker"), vec![10]);
        let req = nemo_request(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "্রু"}]
        }));
        let plan = build_prompt(&tok, &req, true).expect("ordinary token prompt");
        assert!(plan.images.is_empty());
        assert!(plan.image_hashes.is_empty());
        assert!(plan.canonical.ends_with("[INST]্রু[/INST]"));
        assert_eq!(
            plan.tokens,
            vec![
                1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 3884,
                2394, 4
            ]
        );
        assert!(!plan.tokens.contains(&129_264));
    }

    #[test]
    fn nemo_parser_handles_calls_reasoning_content_json_eos_and_all_splits() {
        let args = r#"{"query":"a [ARGS] [TOOL_CALLS] </s> [THINK] \"q\" \\","n":1.50,"nested":{"items":[1,{"ok":true}]},"u":"🙂"}"#;
        let text = format!(
            "[THINK]plan [TOOL_CALLS]lookup[ARGS]{{}}[/THINK]Hello 🙂\n\
             [TOOL_CALLS]lookup[ARGS]{args}[TOOL_CALLS]read[ARGS]{{}}</s>ignored"
        );
        let want_reasoning = "plan [TOOL_CALLS]lookup[ARGS]{}";
        let want_content = "Hello 🙂\n";
        let chars: Vec<char> = text.chars().collect();
        for step in [1usize, 2, 3, 5, 7, 11, 64] {
            let mut parser = nemo_parser();
            let mut events = Vec::new();
            for chunk in chars.chunks(step) {
                let piece: String = chunk.iter().collect();
                events.extend(parser.push(&piece).expect("push chunk"));
            }
            events.extend(parser.finish().expect("finish"));
            let parsed = parser.parsed();
            assert_eq!(parsed.reasoning, want_reasoning, "step {step}");
            assert_eq!(parsed.content, want_content, "step {step}");
            assert_eq!(parsed.tool_calls.len(), 2, "step {step}");
            assert_eq!(parsed.tool_calls[0].name, "lookup");
            assert_eq!(parsed.tool_calls[0].arguments, args, "step {step}");
            assert_eq!(parsed.tool_calls[1].name, "read");
            assert_eq!(parsed.tool_calls[1].arguments, "{}");
            assert_ne!(parsed.tool_calls[0].id, parsed.tool_calls[1].id);
            assert!(parsed.tool_calls[0].arguments.contains("\"n\":1.50"));
            let mut content = String::new();
            let mut reasoning = String::new();
            let mut starts = 0;
            let mut args_events = 0;
            let mut ends = 0;
            for event in &events {
                match event {
                    OutputEvent::Reasoning(text) => reasoning.push_str(text),
                    OutputEvent::Content(text) => {
                        assert!(!text.contains("[TOOL_CALLS]"), "step {step}");
                        assert!(!text.contains("[ARGS]"), "step {step}");
                        assert!(!text.contains("</s>"), "step {step}");
                        content.push_str(text);
                    }
                    OutputEvent::ToolCallStart { .. } => starts += 1,
                    OutputEvent::ToolCallArgs { .. } => args_events += 1,
                    OutputEvent::ToolCallEnd { .. } => ends += 1,
                    OutputEvent::ToolCallsReady => {}
                }
            }
            assert_eq!(content, want_content, "step {step}");
            assert_eq!(reasoning, want_reasoning, "step {step}");
            assert_eq!((starts, args_events, ends), (2, 2, 2));
        }
        let mut cuts: Vec<usize> = text.char_indices().map(|(index, _)| index).collect();
        cuts.push(text.len());
        for cut in cuts {
            let mut parser = nemo_parser();
            parser.push(&text[..cut]).expect("push prefix");
            parser.push(&text[cut..]).expect("push suffix");
            parser.finish().expect("finish split");
            let parsed = parser.parsed();
            assert_eq!(parsed.reasoning, want_reasoning, "cut {cut}");
            assert_eq!(parsed.content, want_content, "cut {cut}");
            assert_eq!(parsed.tool_calls.len(), 2, "cut {cut}");
            assert_eq!(parsed.tool_calls[0].arguments, args, "cut {cut}");
            assert_eq!(parsed.tool_calls[1].arguments, "{}", "cut {cut}");
        }
    }

    #[test]
    fn nemo_parser_fails_closed_on_malformed_or_incomplete_calls() {
        let cases = [
            "[TOOL_CALLS]",
            "[TOOL_CALLS]lookup",
            "[TOOL_CALLS]lookup[ARGS]",
            "[TOOL_CALLS]lookup[ARGS]   ",
            "[TOOL_CALLS]lookup[ARGS]not-json",
            "[TOOL_CALLS]lookup[ARGS]{\"a\":",
            "[TOOL_CALLS]lookup[ARGS]{\"a\":\"unterminated",
            "[TOOL_CALLS]lookup[ARGS]{'a':1}",
            "[TOOL_CALLS]lookup[ARGS][1,2]",
            "[TOOL_CALLS]lookup[ARGS]{\"a\":1]}",
            "[TOOL_CALLS]lookup[ARGS]{\"a\":[1,2}",
            "[TOOL_CALLS]lookup[ARGS]{\"a\":1,}",
            "[TOOL_CALLS][ARGS]{}",
            "[TOOL_CALLS]bad\nname[ARGS]{}",
            "[TOOL_CALLS]lookup[TOOL_CALLS]read[ARGS]{}",
            "[TOOL_CALLS]lookup</s>",
            "[TOOL_CALLS]lookup[ARGS]{\"a\":1",
            "prefix[ARGS]{}",
        ];
        for text in cases {
            let mut parser = nemo_parser();
            let mut err = parser.push(text).err();
            if err.is_none() {
                err = parser.finish().err();
            }
            assert!(err.is_some(), "must fail closed: {text:?}");
            assert!(parser.parsed().tool_calls.is_empty(), "{text:?}");
        }
        let mut parser = nemo_parser();
        let oversized = format!(
            "[TOOL_CALLS]lookup[ARGS]{{\"x\":\"{}\"}}",
            "a".repeat(MAX_TOOL_BLOCK_BYTES)
        );
        let split = oversized.len() / 2;
        let mut failed = parser.push(&oversized[..split]).is_err();
        if !failed {
            failed = parser.push(&oversized[split..]).is_err();
        }
        if !failed {
            failed = parser.finish().is_err();
        }
        assert!(failed, "oversized Nemo tool block must fail closed");
    }

    #[test]
    fn nemo_parser_eos_stray_markers_literal_think_and_open_prompt() {
        let mut parser = nemo_parser();
        let mut events = parser
            .push("Use <think>x</think>[/THINK] done</s>ignored")
            .expect("push");
        events.extend(parser.finish().expect("finish"));
        let parsed = parser.parsed();
        assert_eq!(parsed.content, "Use <think>x</think> done");
        assert!(parsed.reasoning.is_empty());
        assert!(parsed.tool_calls.is_empty());
        for event in &events {
            if let OutputEvent::Content(text) = event {
                assert!(!text.contains("</s>"));
                assert!(!text.contains("[/THINK]"));
            }
        }
        let mut parser =
            OutputParser::new_for_prompt(true, true).with_model_arch(ModelArch::NemoChonk);
        parser
            .push("continues[/THINK][TOOL_CALLS]lookup[ARGS]  {\"query\":\"q\"}</s>")
            .expect("push");
        parser.finish().expect("finish");
        let parsed = parser.parsed();
        assert_eq!(parsed.reasoning, "continues");
        assert_eq!(parsed.content, "");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].arguments, "{\"query\":\"q\"}");
    }

    #[test]
    fn sampling_top_k_respects_architecture_vocabulary_limit() {
        assert_eq!(NEMO_VOCAB_SIZE, 262_144);
        let request = |top_k: u32| {
            serde_json::from_value::<ChatRequest>(json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "top_k": top_k
            }))
            .expect("sampling request")
        };
        assert_eq!(
            resolve_sampling(&request(DEEPSEEK_MAX_TOP_K), ModelArch::DeepSeekV4)
                .expect("DeepSeek top_k limit")
                .top_k,
            DEEPSEEK_MAX_TOP_K
        );
        assert!(resolve_sampling(&request(DEEPSEEK_MAX_TOP_K + 1), ModelArch::DeepSeekV4).is_err());
        assert_eq!(
            resolve_sampling(&request(NEMO_VOCAB_SIZE as u32), ModelArch::NemoChonk)
                .expect("Nemo top_k limit")
                .top_k,
            NEMO_VOCAB_SIZE as u32
        );
        assert!(
            resolve_sampling(&request(NEMO_VOCAB_SIZE as u32 + 1), ModelArch::NemoChonk).is_err()
        );
    }

    #[test]
    fn nemo_parser_enforces_existing_tool_policy() {
        let req = nemo_request(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "lookup"}],
            "tools": [
                {"type": "function", "function": {"name": "lookup"}},
                {"type": "function", "function": {"name": "read"}}
            ]
        }));
        let parsed = parse_nemo_chunks(
            "[TOOL_CALLS]lookup[ARGS]{\"query\":\"q\"}[TOOL_CALLS]read[ARGS]{\"path\":\"a.rs\"}",
            3,
        )
        .expect("parse");
        assert!(validate_parsed_calls(&req, &parsed).is_ok());
        let unknown = parse_nemo_chunks("[TOOL_CALLS]shell[ARGS]{}", 1).expect("parse");
        assert!(validate_parsed_calls(&req, &unknown).is_err());
        let parallel_off = nemo_request(json!({
            "model": "m",
            "parallel_tool_calls": false,
            "messages": [{"role": "user", "content": "lookup"}],
            "tools": [{"type": "function", "function": {"name": "lookup"}}]
        }));
        assert!(validate_parsed_calls(&parallel_off, &parsed).is_err());
        let none = nemo_request(json!({
            "model": "m",
            "tool_choice": "none",
            "messages": [{"role": "user", "content": "lookup"}],
            "tools": [{"type": "function", "function": {"name": "lookup"}}]
        }));
        assert!(validate_parsed_calls(&none, &parsed).is_err());
        let named = nemo_request(json!({
            "model": "m",
            "tool_choice": {"type": "function", "function": {"name": "lookup"}},
            "messages": [{"role": "user", "content": "lookup"}],
            "tools": [
                {"type": "function", "function": {"name": "lookup"}},
                {"type": "function", "function": {"name": "read"}}
            ]
        }));
        assert!(validate_parsed_calls(&named, &parsed).is_err());
        let single = parse_nemo_chunks("[TOOL_CALLS]lookup[ARGS]{}", 1).expect("parse");
        assert!(validate_parsed_calls(&named, &single).is_ok());
    }

    #[test]
    fn deepseek_parser_keeps_legacy_behavior_for_nemo_markers() {
        let text = "[THINK]r[/THINK]a[TOOL_CALLS]lookup[ARGS]{\"query\":\"q\"}</s>";
        let mut parser = OutputParser::new(true);
        let mut events = parser.push(text).expect("push");
        events.extend(parser.finish().expect("finish"));
        let parsed = parser.parsed();
        assert_eq!(parsed.reasoning, "r");
        assert_eq!(
            parsed.content,
            "a[TOOL_CALLS]lookup[ARGS]{\"query\":\"q\"}</s>"
        );
        assert!(parsed.tool_calls.is_empty());
        assert!(events.iter().all(|event| !matches!(
            event,
            OutputEvent::ToolCallStart { .. }
                | OutputEvent::ToolCallArgs { .. }
                | OutputEvent::ToolCallEnd { .. }
        )));
    }

    #[test]
    fn nemo_prompt_fixture_streams_control_tokens_into_guarded_call() {
        let Some(tok) = nemo_tokenizer() else {
            return;
        };
        let req = nemo_request(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "look up q"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look up",
                    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}
                }
            }]
        }));
        let plan = build_prompt(&tok, &req, true).expect("nemo prompt");
        assert!(plan.canonical.contains("\"name\": \"lookup\""));
        let output = "[THINK]r1[/THINK]a1[TOOL_CALLS]lookup[ARGS]{\"query\":\"q\"}</s>";
        let ids = tok.encode(output).expect("encode output");
        assert!(ids.contains(&9), "expected [TOOL_CALLS] control token");
        assert!(ids.contains(&32), "expected [ARGS] control token");
        assert_eq!(ids.last().copied(), tok.eos_token_id());
        let mut parser =
            OutputParser::new_for_prompt(plan.thinking_enabled, plan.prompt_opens_think)
                .with_model_arch(tok.arch());
        let mut detokenizer = tok.incremental();
        for id in ids {
            let piece = detokenizer.push(id);
            parser.push(&piece).expect("push detokenized chunk");
        }
        let tail = detokenizer.finish();
        parser.push(&tail).expect("push tail");
        parser.finish().expect("finish parser");
        let parsed = parser.parsed();
        assert_eq!(parsed.reasoning, "r1");
        assert_eq!(parsed.content, "a1");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "lookup");
        assert_eq!(parsed.tool_calls[0].arguments, "{\"query\":\"q\"}");
        assert!(validate_parsed_calls(&req, &parsed).is_ok());
    }
}
