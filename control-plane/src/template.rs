//! Deterministic DSML tool-call skeleton drafter.
//!
//! Builds token-aligned structural proposals once per request from the declared
//! tool schemas. The worker matches the current token tail against pre-tokenized
//! DSML markers and seeds only the deterministic markup prefix, never parameter
//! values.

use serde_json::Value;

use crate::prefix::IMAGE_TOKEN_ID;
use crate::tokenizer::HfTokenizer;
use crate::wire::{ChatRequest, DSML, qualified_name};

const MAX_TEMPLATE_TOOLS: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TemplateDraft {
    pub marker_tokens: Vec<u32>,
    pub draft_tokens: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct DsmlTemplatePlan {
    drafts: Vec<TemplateDraft>,
}

struct TemplateTool<'a> {
    name: String,
    parameters: Option<&'a Value>,
}

impl DsmlTemplatePlan {
    /// Build structural drafts from `request.tools` using the exact tokenizer.
    pub fn build(request: &ChatRequest, tokenizer: &HfTokenizer) -> Option<Self> {
        let tools = extract_tools(request.tools.as_deref()?);
        let predicted = predicted_tool(request, &tools)?;
        let mut drafts = Vec::new();
        let mut add_draft = |marker: &str, continuation: &str| {
            if let Some(draft) = aligned_draft(tokenizer, marker, continuation) {
                drafts.push(draft);
            }
        };
        let invoke = invoke_marker(predicted);
        let param = first_param_segment(predicted);
        add_draft(&format!("<{DSML} calls>\n"), &format!("{invoke}{param}"));
        add_draft(
            &format!("<{DSML} invoke name=\""),
            &format!("{}\">\n{param}", predicted.name),
        );
        add_draft(&invoke, &param);
        if let Some(other) = tools.iter().find(|tool| tool.name != predicted.name) {
            add_draft(&invoke_marker(other), &first_param_segment(other));
        }
        if drafts.is_empty() {
            return None;
        }
        Some(Self { drafts })
    }

    pub fn match_tail(&self, tail: &[u32]) -> Option<&[u32]> {
        for draft in &self.drafts {
            if draft.marker_tokens.is_empty() || tail.len() < draft.marker_tokens.len() {
                continue;
            }
            let start = tail.len() - draft.marker_tokens.len();
            if tail[start..] == draft.marker_tokens[..] {
                return Some(&draft.draft_tokens);
            }
        }
        None
    }

    pub fn drafts(&self) -> &[TemplateDraft] {
        &self.drafts
    }

    pub fn is_empty(&self) -> bool {
        self.drafts.is_empty()
    }
}

fn invoke_marker(tool: &TemplateTool<'_>) -> String {
    format!("<{DSML} invoke name=\"{}\">\n", tool.name)
}

fn first_param_segment(tool: &TemplateTool<'_>) -> String {
    let Some((name, schema)) = tool.parameters.and_then(first_parameter) else {
        return format!("\n</{DSML} invoke>\n</{DSML} calls>");
    };
    let is_string = match schema.get("type") {
        Some(Value::String(kind)) => kind == "string",
        Some(Value::Array(kinds)) => kinds.iter().any(|kind| kind.as_str() == Some("string")),
        _ => false,
    };
    format!("<{DSML} parameter name=\"{name}\" string=\"{is_string}\">")
}

fn first_parameter(parameters: &Value) -> Option<(&String, &Value)> {
    let properties = parameters.get("properties")?.as_object()?;
    // Limit the result only after ordering. A late entry can still rank first.
    parameters
        .get("required")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .find_map(|item| properties.get_key_value(item.as_str()?))
        .or_else(|| properties.iter().min_by_key(|(name, _)| *name))
}

fn aligned_draft(
    tokenizer: &HfTokenizer,
    marker_text: &str,
    continuation_text: &str,
) -> Option<TemplateDraft> {
    let marker_tokens = tokenizer.encode(marker_text).ok()?;
    if marker_tokens.is_empty() {
        return None;
    }
    let combined = tokenizer
        .encode(&format!("{marker_text}{continuation_text}"))
        .ok()?;
    if combined.len() <= marker_tokens.len() || !combined.starts_with(&marker_tokens) {
        return None;
    }
    let draft_tokens = combined[marker_tokens.len()..].to_vec();
    if draft_tokens.contains(&IMAGE_TOKEN_ID) {
        return None;
    }
    Some(TemplateDraft {
        marker_tokens,
        draft_tokens,
    })
}

fn extract_tools(tools: &[Value]) -> Vec<TemplateTool<'_>> {
    let mut out = Vec::with_capacity(tools.len().min(MAX_TEMPLATE_TOOLS));
    for tool in tools.iter().take(MAX_TEMPLATE_TOOLS) {
        let function = tool.get("function").unwrap_or(tool);
        let Some(fn_obj) = function.as_object() else {
            continue;
        };
        let Some(name) = fn_obj.get("name").and_then(Value::as_str) else {
            continue;
        };
        let namespace = tool
            .get("namespace")
            .filter(|value| !value.is_null())
            .or_else(|| function.get("namespace").filter(|value| !value.is_null()))
            .and_then(|value| match value {
                Value::Object(map) => map.get("name").and_then(Value::as_str),
                Value::String(name) => Some(name.as_str()),
                _ => None,
            });
        let Ok(name) = qualified_name(name, namespace) else {
            continue;
        };
        if name.is_empty() || name.chars().any(|c| c == '"' || c.is_control()) {
            continue;
        }
        out.push(TemplateTool {
            name,
            parameters: fn_obj.get("parameters"),
        });
    }
    out
}

fn predicted_tool<'a>(
    request: &ChatRequest,
    tools: &'a [TemplateTool<'a>],
) -> Option<&'a TemplateTool<'a>> {
    if let Some(Value::Object(choice)) = &request.tool_choice
        && let Some(name) = choice
            .get("function")
            .and_then(Value::as_object)
            .and_then(|function| function.get("name"))
            .and_then(Value::as_str)
        && let Some(tool) = tools.iter().find(|tool| tool.name == name)
    {
        return Some(tool);
    }
    tools.first()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_schema_parameter_order_is_deterministic() {
        let parameters = serde_json::json!({
            "properties": {"line": {"type": "integer"}, "path": {"type": "string"}},
            "required": ["path"]
        });
        let tool = TemplateTool {
            name: "read".to_owned(),
            parameters: Some(&parameters),
        };
        assert_eq!(
            first_param_segment(&tool),
            format!("<{DSML} parameter name=\"path\" string=\"true\">")
        );
        assert_eq!(
            invoke_marker(&tool),
            format!("<{DSML} invoke name=\"read\">\n")
        );
    }
}
