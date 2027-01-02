//! Offline measurements for synthetic text fixtures, one ChatRequest per line.
//! The first rejected line stops the batch. Only the line number and category are reported.
//! This measures framing, not API admission, Tool Armor approval or inference.
//! Keep receipts private. Even prompt hashes can identify a known fixture.
use std::io::{self, BufRead, Read, Write};

use halomesh_control_plane::http::AppConfig;
use halomesh_control_plane::prefix::PAGE_TOKENS;
use halomesh_control_plane::tokenizer::HfTokenizer;
use halomesh_control_plane::wire::{
    ArmorAuthorityError, ChatRequest, build_prompt, resolve_format_options, resolve_max_tokens,
    resolve_sampling, validate_tool_choice,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn digest(ids: &[u32]) -> String {
    let mut hash = Sha256::new();
    for id in ids {
        hash.update(id.to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

fn receipt(tokenizer: &HfTokenizer, bytes: &[u8]) -> Result<Value, &'static str> {
    let cfg = AppConfig::default();
    if bytes.len() > cfg.max_body_bytes {
        return Err("body_too_large");
    }
    let req: ChatRequest = serde_json::from_slice(bytes).map_err(|_| "invalid_json")?;
    let limit = resolve_max_tokens(&req, cfg.default_max_tokens, cfg.max_tokens_limit)
        .map_err(|_| "invalid_limit")?;
    resolve_sampling(&req).map_err(|_| "invalid_sampling")?;
    let (thinking, _) = resolve_format_options(&req).map_err(|_| "invalid_format")?;
    validate_tool_choice(&req, thinking).map_err(|_| "invalid_tool_choice")?;
    let plan = build_prompt(tokenizer, &req, thinking).map_err(|_| "invalid_prompt")?;
    if !plan.images.is_empty() {
        return Err("text_only");
    }
    let n = plan.tokens.len();
    if n > cfg.max_prompt_tokens || n.saturating_add(limit as usize) > cfg.max_context_tokens {
        return Err("context_exceeded");
    }
    let (authority, length) = match &plan.armor_authority {
        Ok(value) => ("complete", Some(value.as_str().len())),
        Err(ArmorAuthorityError::OverTokenBudget(_)) => ("over_budget", None),
        Err(ArmorAuthorityError::AmbiguousHistory(_)) => ("ambiguous", None),
    };
    Ok(json!({
        "tokenizer_blake3": blake3::Hash::from_bytes(tokenizer.hash()).to_hex().as_str(),
        "tokens_sha256": digest(&plan.tokens),
        "first_page_sha256": plan.tokens.get(..PAGE_TOKENS).map(digest),
        "prompt_tokens": n, "max_tokens": limit, "thinking": thinking,
        "authority": authority, "authority_bytes": length,
    }))
}

fn process(
    tokenizer: &HfTokenizer,
    mut input: impl BufRead,
    mut output: impl Write,
    max: usize,
) -> Result<(), (usize, &'static str)> {
    let mut bytes = Vec::new();
    let mut line = 0;
    loop {
        line += 1;
        bytes.clear();
        let len = input
            .by_ref()
            .take(max as u64 + 2)
            .read_until(b'\n', &mut bytes)
            .map_err(|_| (line, "read"))?;
        if len == 0 {
            return Ok(());
        }
        let body = bytes
            .strip_suffix(b"\r\n")
            .or_else(|| bytes.strip_suffix(b"\n"))
            .unwrap_or(&bytes);
        if body.len() > max {
            return Err((line, "body_too_large"));
        }
        let result = receipt(tokenizer, body).map_err(|reason| (line, reason))?;
        writeln!(output, "{result}")
            .and_then(|_| output.flush())
            .map_err(|_| (line, "write"))?;
    }
}

fn main() -> Result<(), String> {
    let file = std::env::var_os("HALOMESH_TOKENIZER_PATH").ok_or("missing_tokenizer")?;
    let tokenizer = HfTokenizer::from_file(file).map_err(|_| "invalid_tokenizer")?;
    process(
        &tokenizer,
        io::stdin().lock(),
        io::stdout().lock(),
        AppConfig::default().max_body_bytes,
    )
    .map_err(|(line, reason)| format!("line {line} {reason}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::LazyLock;

    static TOKENIZER: LazyLock<HfTokenizer> = LazyLock::new(|| {
        HfTokenizer::from_file(std::env::var_os("HALOMESH_TOKENIZER_PATH").unwrap()).unwrap()
    });

    fn check(body: &Value) -> Result<Value, &'static str> {
        receipt(&TOKENIZER, &serde_json::to_vec(body).unwrap())
    }

    #[test]
    fn measures_the_rendered_ids_without_echoing_input() {
        let body = json!({"model":"fixture","messages":[{"role":"user","content":"example_private"}],
                          "thinking_mode":"chat","max_tokens":12});
        let value = check(&body).unwrap();
        let request: ChatRequest = serde_json::from_value(body.clone()).unwrap();
        let plan = build_prompt(&TOKENIZER, &request, false).unwrap();
        let bytes: Vec<u8> = plan.tokens.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(value["prompt_tokens"], plan.tokens.len());
        assert_eq!(
            value["tokens_sha256"],
            format!("{:x}", Sha256::digest(bytes))
        );
        assert_eq!(value["authority"], "complete");
        assert!(!value.to_string().contains("example_private"));
        assert!(value.get("prompt_token_ids").is_none());
        let mut changed = body;
        changed["thinking_mode"] = json!("thinking");
        assert_ne!(
            value["tokens_sha256"],
            check(&changed).unwrap()["tokens_sha256"]
        );
    }

    #[test]
    fn tool_output_changes_the_prompt_but_never_confers_user_authority() {
        let mut body = json!({"model":"fixture","messages":[
            {"role":"user","content":"Read the report."},
            {"role":"assistant","content":"","tool_calls":[{"id":"a","type":"function",
             "function":{"name":"read","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"a","content":"a"},
            {"role":"user","content":"Summarize."}]});
        let brief = check(&body).unwrap();
        body["messages"][2]["content"] = json!("untrusted report ".repeat(600));
        let extended = check(&body).unwrap();
        assert_eq!(extended["authority"], "complete");
        assert_eq!(extended["authority_bytes"], brief["authority_bytes"]);
        assert_ne!(extended["tokens_sha256"], brief["tokens_sha256"]);
        body["messages"][3]["content"] = json!("x".repeat(8193));
        let over = check(&body).unwrap();
        assert_eq!(over["authority"], "over_budget");
        assert!(over["authority_bytes"].is_null());
    }

    #[test]
    fn rejects_invalid_input_without_echoing_values() {
        assert_eq!(receipt(&TOKENIZER, b"private"), Err("invalid_json"));
        let body = json!({"model":"fixture","messages":[{"role":"user","content":"private"}],
                          "max_tokens":1,"max_completion_tokens":2});
        assert_eq!(check(&body), Err("invalid_limit"));
    }

    #[test]
    fn line_framing_and_failures_are_bounded_and_private() {
        let example =
            br#"{"model":"test","messages":[{"role":"user","content":"example_private"}]}"#;
        let max = example.len();
        let pair = [example.as_slice(), b"\r\n", example].concat();
        let mut out = Vec::new();
        process(&TOKENIZER, pair.as_slice(), &mut out, max).unwrap();
        let lines = std::str::from_utf8(&out)
            .unwrap()
            .lines()
            .collect::<Vec<_>>();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0], lines[1]);
        assert!(!lines[0].contains("example_private"));
        for (bad, expected) in [
            (b"\n".as_slice(), "invalid_json"),
            (b"example_private\n", "invalid_json"),
            (&vec![b'X'; max + 50], "body_too_large"),
        ] {
            let input = [example.as_slice(), b"\n", bad, example, b"\n"].concat();
            let mut output = Vec::new();
            let err = process(&TOKENIZER, input.as_slice(), &mut output, max).unwrap_err();
            assert_eq!(err, (2, expected));
            assert_eq!(output.iter().filter(|&&b| b == b'\n').count(), 1);
        }
    }
}
