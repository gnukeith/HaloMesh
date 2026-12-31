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
const MAX_TEMPLATE_PARAMS: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TemplateDraft {
    pub marker_tokens: Vec<u32>,
    pub draft_tokens: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct DsmlTemplatePlan {
    drafts: Vec<TemplateDraft>,
}

#[derive(Clone, Debug)]
struct TemplateTool {
    name: String,
    params: Vec<(String, bool)>,
}

impl DsmlTemplatePlan {
    /// Build structural drafts from `request.tools` using the exact tokenizer.
    pub fn build(request: &ChatRequest, tokenizer: &HfTokenizer) -> Option<Self> {
        if tokenizer.is_nemo() {
            // NemoChonk uses [TOOL_CALLS]/[ARGS] control tokens, not DeepSeek
            // DSML markup. Fail closed instead of seeding incompatible drafts.
            return None;
        }
        let tools = extract_tools(request.tools.as_deref()?);
        if tools.is_empty() {
            return None;
        }
        let predicted = predicted_tool(request, &tools);
        let mut drafts = Vec::new();
        let calls_marker = format!("<{DSML} calls>\n");
        if let Some(tool) = predicted
            && let Some(draft) =
                aligned_draft(tokenizer, &calls_marker, &first_invoke_segment(tool))
        {
            drafts.push(draft);
        }
        if let Some(tool) = predicted {
            let typed_marker = format!("<{DSML} invoke name=\"");
            if let Some(draft) = aligned_draft(
                tokenizer,
                &typed_marker,
                &format!("{}\">\n{}", tool.name, first_param_segment(tool)),
            ) {
                drafts.push(draft);
            }
        }
        for tool in predicted
            .into_iter()
            .chain(
                tools
                    .iter()
                    .filter(|tool| predicted.is_none_or(|predicted| predicted.name != tool.name)),
            )
            .take(2)
        {
            let marker = format!("<{DSML} invoke name=\"{}\">\n", tool.name);
            if let Some(draft) = aligned_draft(tokenizer, &marker, &first_param_segment(tool)) {
                drafts.push(draft);
            }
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

fn first_invoke_segment(tool: &TemplateTool) -> String {
    format!(
        "<{DSML} invoke name=\"{}\">\n{}",
        tool.name,
        first_param_segment(tool)
    )
}

fn first_param_segment(tool: &TemplateTool) -> String {
    match tool.params.first() {
        Some((name, is_string)) => format!(
            "<{DSML} parameter name=\"{name}\" string=\"{}\">",
            if *is_string { "true" } else { "false" }
        ),
        None => format!("\n</{DSML} invoke>\n</{DSML} calls>"),
    }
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

fn extract_tools(tools: &[Value]) -> Vec<TemplateTool> {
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
        let params = parameter_order(fn_obj.get("parameters"));
        out.push(TemplateTool { name, params });
    }
    out
}

fn parameter_order(parameters: Option<&Value>) -> Vec<(String, bool)> {
    let Some(parameters) = parameters.and_then(Value::as_object) else {
        return Vec::new();
    };
    let properties = parameters
        .get("properties")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let required: Vec<String> = parameters
        .get("required")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let mut seen = Vec::new();
    for name in required {
        if !seen.contains(&name) && properties.contains_key(&name) {
            seen.push(name);
        }
    }
    let mut optional: Vec<String> = properties
        .keys()
        .filter(|name| !seen.contains(name))
        .cloned()
        .collect();
    optional.sort();
    seen.extend(optional);
    seen.truncate(MAX_TEMPLATE_PARAMS);
    seen.into_iter()
        .map(|name| {
            let is_string = properties
                .get(&name)
                .and_then(|schema| schema.get("type"))
                .is_some_and(|kind| match kind {
                    Value::String(kind) => kind == "string",
                    Value::Array(kinds) => kinds.iter().any(|kind| kind.as_str() == Some("string")),
                    _ => false,
                });
            (name, is_string)
        })
        .collect()
}

fn predicted_tool<'a>(
    request: &ChatRequest,
    tools: &'a [TemplateTool],
) -> Option<&'a TemplateTool> {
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
    if tools.len() == 1 {
        return tools.first();
    }
    tools.first()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_schema_parameter_order_is_deterministic() {
        let tool = TemplateTool {
            name: "read".to_owned(),
            params: vec![("path".to_owned(), true), ("line".to_owned(), false)],
        };
        assert_eq!(
            first_param_segment(&tool),
            format!("<{DSML} parameter name=\"path\" string=\"true\">")
        );
        assert!(first_invoke_segment(&tool).contains("invoke name=\"read\""));
    }
}
