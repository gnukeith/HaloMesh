//! Real HuggingFace `tokenizer.json` loading and chat prompt tokenization.
//!
//! Uses the official `tokenizers` crate so the four-stage DeepSeek-V4.1
//! pre-tokenizer, ByteLevel BPE, and added special tokens match Python
//! `AutoTokenizer` token for token.

use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde_json::{Value, json};
use tokenizers::{DecodeOptions, DecodeStream, EncodeOptions};

pub const TEKKEN_NUM3_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// Exact NemoChonk Tekken-num3 vocabulary size (Flash and Nano).
pub const NEMO_VOCAB_SIZE: usize = 262_144;

/// Model architecture drives token semantics that must stay explicit:
/// DeepSeek-V4.1 keeps legacy vision image token 129264 while NemoChonk's
/// target6 GGUF is text-only and token 129264 is an ordinary BPE token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArch {
    DeepSeekV4,
    NemoChonk,
}

#[derive(Debug)]
pub enum TokenizerError {
    Io(std::io::Error),
    Load(String),
    Encode(String),
    Decode(String),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "tokenizer I/O error: {err}"),
            Self::Load(msg) => write!(f, "tokenizer load error: {msg}"),
            Self::Encode(msg) => write!(f, "tokenizer encode error: {msg}"),
            Self::Decode(msg) => write!(f, "tokenizer decode error: {msg}"),
        }
    }
}

impl std::error::Error for TokenizerError {}

impl From<std::io::Error> for TokenizerError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

pub struct HfTokenizer {
    inner: tokenizers::Tokenizer,
    hash: [u8; 32],
    arch: ModelArch,
    eos_token_id: Option<u32>,
}

impl HfTokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)?;
        let hash = *blake3::hash(&bytes).as_bytes();
        let inner =
            tokenizers::from_bytes(&bytes).map_err(|err| TokenizerError::Load(err.to_string()))?;
        Ok(Self {
            inner,
            hash,
            arch: ModelArch::DeepSeekV4,
            eos_token_id: None,
        })
    }

    /// Load a tokenizer directly from the `tokenizer.ggml.*` metadata of target
    /// GGUF shard 0 (Tekken-num3 byte-level BPE, 1000 control specials).
    pub fn from_gguf_shard(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let meta = parse_gguf_tokenizer(path.as_ref())?;
        let mut vocab = serde_json::Map::with_capacity(meta.tokens.len());
        for (id, tok) in meta.tokens.iter().enumerate() {
            vocab.insert(tok.clone(), Value::from(id as u64));
        }
        let mut merges = Vec::with_capacity(meta.merges.len());
        for merge in &meta.merges {
            let Some((a, b)) = merge.split_once(' ') else {
                return Err(TokenizerError::Load(format!("malformed merge {merge:?}")));
            };
            merges.push(json!([a, b]));
        }
        let mut added = Vec::new();
        for (id, (tok, ty)) in meta.tokens.iter().zip(&meta.types).enumerate() {
            if *ty == 3 {
                added.push(json!({
                    "id": id, "content": tok, "single_word": false,
                    "lstrip": false, "rstrip": false, "normalized": false,
                    "special": true, "control": true
                }));
            }
        }
        let doc = json!({
            "version": "2.0",
            "added_tokens": added,
            "normalizer": null,
            "piece_normalizer": null,
            "pre_tokenizer": {
                "type": "Split",
                "pattern": {"Regex": {"pattern": TEKKEN_NUM3_PATTERN, "syntax": "fancy_regex"}},
                "behavior": "Isolated",
                "invert": false
            },
            "post_processor": null,
            "decoder": {"type": "ByteLevel"},
            "model": {
                "type": "BPE", "byte_level": true,
                "dropout": null, "unk_token": null,
                "continuing_subword_prefix": null, "end_of_word_suffix": null,
                "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                "vocab": vocab, "merges": merges
            },
            "padding": null,
            "truncation": null,
            "role_to_token": null
        });
        let bytes = serde_json::to_vec(&doc).map_err(|e| TokenizerError::Load(e.to_string()))?;
        let hash = *blake3::hash(&bytes).as_bytes();
        let inner =
            tokenizers::from_bytes(&bytes).map_err(|err| TokenizerError::Load(err.to_string()))?;
        Ok(Self {
            inner,
            hash,
            arch: ModelArch::NemoChonk,
            eos_token_id: meta.eos_token_id,
        })
    }

    pub fn hash(&self) -> [u8; 32] {
        self.hash
    }

    pub fn arch(&self) -> ModelArch {
        self.arch
    }

    pub fn is_nemo(&self) -> bool {
        self.arch == ModelArch::NemoChonk
    }

    /// Terminator token parsed from GGUF metadata for NemoChonk output.
    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    /// Encode raw text with the exact published tokenizer vocabulary.
    /// Added special tokens match literally; no post-processor tokens are added.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let encodings = self
            .inner
            .encode(text, &EncodeOptions::no_specials())
            .wait()
            .map_err(|err| TokenizerError::Encode(err.to_string()))?;
        let ids = encodings
            .first()
            .map(|encoding| encoding.ids().to_vec())
            .unwrap_or_default();
        Ok(ids)
    }

    /// Map byte boundaries to token indices with an exact token-ID identity
    /// check against `encode(text)`.
    ///
    /// The installed `tokenizers` 1.0 API does not expose per-token offsets, so
    /// this splits at the requested boundaries and verifies that the
    /// concatenated segment IDs equal the full encode token-for-token. Any
    /// mismatch (or invalid boundary) fails closed to `None`, keeping the full
    /// token stream intact.
    pub fn encode_verified_boundaries(
        &self,
        text: &str,
        boundaries: &[usize],
    ) -> Result<(Vec<u32>, Option<Vec<usize>>), TokenizerError> {
        let full = self.encode(text)?;
        if boundaries.is_empty() {
            return Ok((full, Some(Vec::new())));
        }
        let mut cuts = boundaries.to_vec();
        cuts.sort_unstable();
        let valid = cuts.iter().all(|&boundary| {
            boundary > 0 && boundary < text.len() && text.is_char_boundary(boundary)
        }) && cuts.windows(2).all(|pair| pair[0] < pair[1]);
        if !valid {
            return Ok((full, None));
        }
        let mut combined: Vec<u32> = Vec::with_capacity(full.len());
        let mut token_indices: Vec<usize> = Vec::with_capacity(cuts.len());
        let mut start = 0usize;
        for &boundary in &cuts {
            let segment = self.encode(&text[start..boundary])?;
            combined.extend_from_slice(&segment);
            token_indices.push(combined.len());
            start = boundary;
        }
        let tail = self.encode(&text[start..])?;
        combined.extend_from_slice(&tail);
        if combined != full || token_indices.iter().any(|&index| index >= full.len()) {
            return Ok((full, None));
        }
        Ok((full, Some(token_indices)))
    }

    fn decode_options(&self) -> DecodeOptions {
        if self.is_nemo() {
            DecodeOptions::keep_specials()
        } else {
            DecodeOptions::default()
        }
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        self.inner
            .decode(ids, &self.decode_options())
            .map_err(|err| TokenizerError::Decode(err.to_string()))
    }

    /// Create an incremental detokenizer bound to this tokenizer.
    pub fn incremental(&self) -> IncrementalDetokenizer {
        IncrementalDetokenizer::new(self)
    }
}

/// Incremental API-side detokenizer matching full-tokenizer decode semantics.
///
/// Uses the tokenizer's streaming decode so byte-split UTF-8 sequences are held
/// until the final byte arrives, never emitting a premature replacement char.
pub struct IncrementalDetokenizer {
    stream: DecodeStream,
    tokenizer: tokenizers::Tokenizer,
    options: DecodeOptions,
    all_ids: Vec<u32>,
    emitted_len: usize,
    error: Option<String>,
    /// NemoChonk streams token ids, so the EOS terminator reaches the API-side
    /// detokenizer. Drop it instead of leaking literal `</s>` into content.
    skip_eos: Option<u32>,
}

impl IncrementalDetokenizer {
    pub fn new(tokenizer: &HfTokenizer) -> Self {
        let options = tokenizer.decode_options();
        Self {
            stream: tokenizer.inner.decode_stream(Vec::new(), options.clone()),
            tokenizer: tokenizer.inner.clone(),
            options,
            all_ids: Vec::new(),
            emitted_len: 0,
            error: None,
            skip_eos: if tokenizer.is_nemo() {
                tokenizer.eos_token_id()
            } else {
                None
            },
        }
    }

    /// Push one token id and return any newly completed UTF-8 text.
    pub fn push(&mut self, token_id: u32) -> String {
        if self.skip_eos == Some(token_id) {
            return String::new();
        }
        self.all_ids.push(token_id);
        match self.stream.step(&[token_id]) {
            Ok(Some(text)) => {
                self.emitted_len += text.len();
                text
            }
            Ok(None) => String::new(),
            Err(err) => {
                self.error = Some(err.to_string());
                String::new()
            }
        }
    }

    /// Push multiple token ids in one decode step and return newly completed text.
    pub fn push_tokens(&mut self, token_ids: &[u32]) -> String {
        if token_ids.is_empty() {
            return String::new();
        }
        if self.skip_eos.is_some_and(|skip| token_ids.contains(&skip)) {
            let mut out = String::new();
            for &token_id in token_ids {
                out.push_str(&self.push(token_id));
            }
            return out;
        }
        self.all_ids.extend_from_slice(token_ids);
        match self.stream.step(token_ids) {
            Ok(Some(text)) => {
                self.emitted_len += text.len();
                text
            }
            Ok(None) => String::new(),
            Err(err) => {
                self.error = Some(err.to_string());
                String::new()
            }
        }
    }

    /// Flush any incomplete trailing bytes the same way full decode would
    /// (lossy U+FFFD replacement). Call only when the stream is finished.
    pub fn finish(&mut self) -> String {
        let Ok(decoded) = self.tokenizer.decode(&self.all_ids, &self.options) else {
            return String::new();
        };
        if decoded.len() <= self.emitted_len {
            return String::new();
        }
        let mut boundary = self.emitted_len.min(decoded.len());
        while boundary < decoded.len() && !decoded.is_char_boundary(boundary) {
            boundary += 1;
        }
        let suffix = decoded[boundary..].to_owned();
        self.emitted_len = decoded.len();
        suffix
    }

    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }
}

struct GgufTokMeta {
    tokens: Vec<String>,
    types: Vec<i32>,
    merges: Vec<String>,
    eos_token_id: Option<u32>,
}

struct BufCursor<'a> {
    b: &'a [u8],
    p: usize,
    err: Option<String>,
}
impl<'a> BufCursor<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let Some(end) = self.p.checked_add(n) else {
            self.err = Some("truncated GGUF header".to_owned());
            return &[];
        };
        if end > self.b.len() {
            self.err = Some("truncated GGUF header".to_owned());
            return &[];
        }
        let s = &self.b[self.p..end];
        self.p = end;
        s
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap_or([0; 4]))
    }
    fn i32(&mut self) -> i32 {
        i32::from_le_bytes(self.take(4).try_into().unwrap_or([0; 4]))
    }
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take(8).try_into().unwrap_or([0; 8]))
    }
    fn str(&mut self) -> String {
        let n = self.u64() as usize;
        let bytes = self.take(n);
        String::from_utf8(bytes.to_vec()).unwrap_or_default()
    }
    fn skip_scalar(&mut self, t: u32) -> bool {
        match t {
            0 | 1 | 7 => {
                self.take(1);
                true
            }
            2 | 3 => {
                self.take(2);
                true
            }
            4..=6 => {
                self.take(4);
                true
            }
            10..=12 => {
                self.take(8);
                true
            }
            8 => {
                self.str();
                true
            }
            _ => false,
        }
    }
}

fn parse_gguf_tokenizer(path: &Path) -> Result<GgufTokMeta, TokenizerError> {
    let mut f = File::open(path)?;
    let size = f.metadata()?.len() as usize;
    // Header is ~19 MB for the real c6d17ad5 shard 0; cap avoids reading payload.
    let mut buf = vec![0u8; size.min(64 << 20)];
    f.read_exact(&mut buf)?;
    let mut c = BufCursor {
        b: &buf,
        p: 0,
        err: None,
    };
    if c.take(4) != b"GGUF" {
        return Err(TokenizerError::Load("bad GGUF magic".to_owned()));
    }
    let ver = c.u32();
    let _n_tensors = c.u64();
    let n_kv = c.u64();
    if ver != 3 {
        return Err(TokenizerError::Load(format!(
            "unsupported GGUF version {ver}"
        )));
    }
    let mut tokens: Vec<String> = Vec::new();
    let mut types: Vec<i32> = Vec::new();
    let mut merges: Vec<String> = Vec::new();
    let mut architecture = String::new();
    let mut tokenizer_model = String::new();
    let mut tokenizer_pre = String::new();
    let mut eos_token_id = None;
    for _ in 0..n_kv {
        let key = c.str();
        let t = c.u32();
        if t == 8 {
            let value = c.str();
            match key.as_str() {
                "general.architecture" => architecture = value,
                "tokenizer.ggml.model" => tokenizer_model = value,
                "tokenizer.ggml.pre" => tokenizer_pre = value,
                _ => {}
            }
        } else if t == 9 {
            let sub = c.u32();
            let n = c.u64() as usize;
            if n > (1usize << 30) {
                return Err(TokenizerError::Load(format!("oversized array {key}")));
            }
            if sub == 8 {
                let keep = key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges";
                if keep {
                    let dst = if key == "tokenizer.ggml.tokens" {
                        &mut tokens
                    } else {
                        &mut merges
                    };
                    dst.reserve(n);
                    for _ in 0..n {
                        let s = c.str();
                        if c.err.is_some() {
                            break;
                        }
                        dst.push(s);
                    }
                } else {
                    for _ in 0..n {
                        let _ = c.str();
                        if c.err.is_some() {
                            break;
                        }
                    }
                }
            } else if key == "tokenizer.ggml.token_type" && sub == 5 {
                types.reserve(n);
                for _ in 0..n {
                    types.push(c.i32());
                    if c.err.is_some() {
                        break;
                    }
                }
            } else {
                let esz = match sub {
                    0 | 1 | 7 => 1usize,
                    2 | 3 => 2,
                    4..=6 => 4,
                    10..=12 => 8,
                    _ => 0,
                };
                if esz == 0 {
                    return Err(TokenizerError::Load(format!("array subtype {sub}")));
                }
                let Some(total) = n.checked_mul(esz) else {
                    return Err(TokenizerError::Load(format!("oversized array {key}")));
                };
                c.take(total);
            }
        } else if (t == 4 || t == 5) && key == "tokenizer.ggml.eos_token_id" {
            let value = if t == 4 {
                let raw = c.u32();
                (raw != 0).then_some(raw)
            } else {
                let raw = c.i32();
                u32::try_from(raw).ok().filter(|&id| id != 0)
            };
            if let Some(value) = value {
                eos_token_id = Some(value);
            }
        } else if !c.skip_scalar(t) {
            return Err(TokenizerError::Load(format!("kv type {t} for {key}")));
        }
        if let Some(e) = c.err.take() {
            return Err(TokenizerError::Load(e));
        }
    }
    if architecture != "nemochonk" || tokenizer_model != "gpt2" || tokenizer_pre != "tekken-num3" {
        return Err(TokenizerError::Load(format!(
            "unexpected GGUF tokenizer architecture={architecture:?} model={tokenizer_model:?} pre={tokenizer_pre:?}"
        )));
    }
    if tokens.len() != NEMO_VOCAB_SIZE || types.len() != tokens.len() || merges.is_empty() {
        return Err(TokenizerError::Load(format!(
            "GGUF tokenizer arrays: tokens={} types={} merges={}",
            tokens.len(),
            types.len(),
            merges.len()
        )));
    }
    let Some(eos) = eos_token_id.filter(|&id| (id as usize) < tokens.len() && id != 0) else {
        return Err(TokenizerError::Load(
            "GGUF tokenizer eos_token_id missing or invalid".to_owned(),
        ));
    };
    Ok(GgufTokMeta {
        tokens,
        types,
        merges,
        eos_token_id: Some(eos),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_tokenizer() -> Option<HfTokenizer> {
        let path = std::env::var("HALOMESH_TOKENIZER_PATH").ok()?;
        HfTokenizer::from_file(path).ok()
    }

    #[test]
    fn gguf_shard0_tokenizer_parity() {
        let Some(path) = std::env::var("HALOMESH_GGUF_TEST_SHARD0").ok() else {
            return;
        };
        let tok = HfTokenizer::from_gguf_shard(&path).expect("gguf tokenizer");
        assert!(tok.is_nemo());
        assert_eq!(tok.arch(), ModelArch::NemoChonk);
        assert_eq!(tok.eos_token_id(), Some(2));
        let fixture: Value = serde_json::from_str(include_str!(
            "../tests/fixtures/nemo_gguf_tokenizer_parity.json"
        ))
        .expect("nemo tokenizer fixture");
        for case in fixture["cases"].as_array().expect("cases") {
            let text = case["text"].as_str().expect("text");
            let want: Vec<u32> = case["ids"]
                .as_array()
                .expect("ids")
                .iter()
                .map(|id| id.as_u64().expect("id") as u32)
                .collect();
            assert_eq!(tok.encode(text).expect("fixture encode"), want, "{text:?}");
            assert_eq!(tok.decode(&want).expect("fixture decode"), text, "{text:?}");
        }
        let token_129264 = fixture["ordinary_token_129264"]
            .as_u64()
            .expect("ordinary token id") as u32;
        assert_eq!(token_129264, 129_264);
        let text_129264 = fixture["ordinary_token_129264_text"]
            .as_str()
            .expect("ordinary token text");
        assert_eq!(
            tok.decode(&[token_129264]).expect("decode 129264"),
            text_129264
        );
        let mut detok = tok.incremental();
        let mut streamed = String::new();
        streamed.push_str(&detok.push(token_129264));
        assert_eq!(streamed, text_129264);
        assert_eq!(detok.push(2), "", "Nemo EOS must not stream as text");
        assert_eq!(detok.push(3), "[INST]");
        assert_eq!(detok.finish(), "");
        let cases = [
            "hello world",
            "Hello, world!",
            "The quick brown fox jumps over the lazy dog 1234567890.",
            "[INST] hi [/INST]",
            "[THINK]plan[/THINK]answer",
            "café naïve résumé 你好世界 🚀",
            "fn main() { println!(\"x\"); }",
        ];
        for text in cases {
            let ids = tok.encode(text).expect("encode");
            assert!(!ids.is_empty(), "empty ids for {text:?}");
            let dec = tok.decode(&ids).expect("decode");
            assert_eq!(dec, text, "roundtrip {text:?}");
            let mut inc = tok.incremental();
            let mut out = String::new();
            for &id in &ids {
                out.push_str(&inc.push(id));
            }
            out.push_str(&inc.finish());
            assert_eq!(out, text, "incremental {text:?}");
        }
        // Special token literals map to their control IDs without post-processing.
        assert_eq!(tok.encode("<s>").unwrap(), vec![1]);
        assert_eq!(tok.encode("</s>").unwrap(), vec![2]);
        assert_eq!(tok.encode("[INST]").unwrap(), vec![3]);
        assert_eq!(tok.encode("[IMG]").unwrap(), vec![10]);
        assert_ne!(tok.encode(text_129264).unwrap(), vec![129_264]);
        // Right-aligned digit groups: 1234 -> "1" + "234".
        let a = tok.encode("1234").unwrap();
        let b = tok.encode("1").unwrap();
        let c = tok.encode("234").unwrap();
        assert_eq!(a, [b, c].concat());
    }

    #[test]
    fn gguf_shard0_tokenizer_emits_parity_fixture() {
        let (Some(path), Some(outp)) = (
            std::env::var("HALOMESH_GGUF_TEST_SHARD0").ok(),
            std::env::var("HALOMESH_GGUF_PARITY_OUT").ok(),
        ) else {
            return;
        };
        let tok = HfTokenizer::from_gguf_shard(&path).expect("gguf tokenizer");
        let cases = [
            "hello world",
            "Hello, world!",
            "",
            " ",
            "\n\n",
            "\t\t",
            "The quick brown fox jumps over the lazy dog 1234567890.",
            "fn main() { println!(\"hello, world!\"); }",
            "SELECT * FROM users WHERE id = 42;",
            "0 1 10 123 9999 12345 123456789 3.14159 -42 1e-9",
            "用户发来了一条消息，请帮我检查代码。",
            "こんにちは世界。日本語のテキストとコードの混在。",
            "한국어 텍스트와 emoji 🚀🔥✨ 混在 12345",
            "🚀🔥✨🎉👨‍👩‍👧‍👦🇺🇸🇯🇵",
            "<s>hello</s>",
            "[INST] reason [/INST]",
            "[THINK]x[/THINK]y",
            "café naïve résumé façade coöperate",
            "CamelCase_snake_case-kebab.case123",
            "path/to/file.rs::function_name<T, U>(arg: &str) -> Result<(), Error>",
            "a   b\tc\n\nd",
            "   leading and trailing   ",
            "Math: $\\sum_{i=1}^n i = n(n+1)/2$",
            "http://example.com/a?b=c&d=e#frag",
            "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
            "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]hi[/INST]",
        ];
        let mut lines = String::new();
        for text in cases {
            let ids = tok.encode(text).expect("encode");
            let dec = tok.decode(&ids).expect("decode");
            let row = json!({"text": text, "ids": ids, "decoded": dec});
            lines.push_str(&row.to_string());
            lines.push('\n');
        }
        std::fs::write(outp, lines).expect("write parity");
    }

    #[test]
    fn incremental_matches_full_decode_on_byte_split_text() {
        let Some(tokenizer) = fixture_tokenizer() else {
            return;
        };
        let texts = [
            "hello halo",
            "Hello, world!",
            "fn main() { println!(\"héllo 🌍 世界\"); }",
            "emoji: 😀🚀🧪 and combining e\u{301}",
            "",
        ];
        for text in texts {
            let ids = tokenizer.encode(text).expect("encode");
            let full = tokenizer.decode(&ids).expect("decode");
            let mut inc = tokenizer.incremental();
            let mut streamed = String::new();
            for &id in &ids {
                streamed.push_str(&inc.push(id));
            }
            streamed.push_str(&inc.finish());
            assert_eq!(streamed, full, "parity mismatch for {text:?}");
        }
    }
}
