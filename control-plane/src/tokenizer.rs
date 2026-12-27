//! Real HuggingFace `tokenizer.json` loading and chat prompt tokenization.
//!
//! Uses the official `tokenizers` crate so the four-stage DeepSeek-V4.1
//! pre-tokenizer, ByteLevel BPE, and added special tokens match Python
//! `AutoTokenizer` token for token.

use std::fmt;
use std::path::Path;

use tokenizers::{DecodeOptions, DecodeStream, EncodeOptions};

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

/// (byte end in the rendered text, exclusive token end in the full encoding).
type PromptCuts = Vec<(usize, usize)>;

#[derive(Clone, Copy, Default)]
struct Piece {
    bytes: u16,
    isolated: bool,
}

pub struct HfTokenizer {
    inner: tokenizers::Tokenizer,
    hash: [u8; 32],
    pieces: Vec<Piece>,
}

impl HfTokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)?;
        let hash = *blake3::hash(&bytes).as_bytes();
        let inner =
            tokenizers::from_bytes(&bytes).map_err(|err| TokenizerError::Load(err.to_string()))?;
        // The raw and normalized added-token passes both precede regex splitting.
        // With identity normalization they match literal strings. Reject the
        // entire shortcut if any match can depend on its neighbors.
        let mut pieces = Vec::new();
        let added = inner.get_added_vocabulary();
        if matches!(inner.get_model(), tokenizers::pipeline::Model::BPE(bpe) if bpe.is_byte_level())
            && inner.get_normalizers().is_empty()
            && inner.get_piece_normalizer().is_none()
            && inner.get_truncation().is_none()
            && inner.get_padding().is_none()
            && added
                .get_added_tokens_decoder()
                .all(|(_, a)| !a.single_word && !a.lstrip && !a.rstrip && !a.control)
        {
            pieces.resize(inner.get_vocab_size(true), Piece::default());
            for (id, token) in added.get_added_tokens_decoder() {
                if let Some(piece) = pieces.get_mut(id as usize) {
                    piece.bytes = u16::try_from(token.content.len()).unwrap_or(0);
                    piece.isolated = true;
                }
            }
            // ByteLevel spells each raw byte as one character. A shared ID
            // can also come from ordinary BPE, so it cannot prove isolation.
            for (text, id) in inner.get_vocab(false) {
                if let Some(piece) = pieces.get_mut(id as usize) {
                    piece.bytes = u16::try_from(text.chars().count()).unwrap_or(0);
                    piece.isolated = false;
                }
            }
        }
        Ok(Self {
            inner,
            hash,
            pieces,
        })
    }

    pub fn hash(&self) -> [u8; 32] {
        self.hash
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

    /// Map sorted byte ends onto the canonical encoding. A ByteLevel merge
    /// across one cut invalidates only that cut.
    pub(crate) fn encode_prompt(
        &self,
        text: &str,
        ends: &[usize],
    ) -> Result<(Vec<u32>, PromptCuts), TokenizerError> {
        let ends = ends
            .chunk_by(|a, b| a == b)
            .map(|group| group[0])
            .filter(|&end| end > 0 && end < text.len() && text.is_char_boundary(end));
        let mut matched = Vec::new();
        if self.pieces.is_empty() {
            let ids = self.encode(text)?;
            for end in ends {
                let prefix = self.encode(&text[..end])?;
                if !prefix.is_empty() && prefix.len() < ids.len() && ids.starts_with(&prefix) {
                    matched.push((end, prefix.len()));
                }
            }
            return Ok((ids, matched));
        }
        let mut ids = Vec::with_capacity(text.len() / 4);
        self.inner
            .encode_into(text, &EncodeOptions::no_specials(), &mut ids)
            .map_err(|err| TokenizerError::Encode(err.to_string()))?;
        let ids: Vec<u32> = ids.into_iter().map(tokenizers::Token::id).collect();
        let mut cuts = ends.peekable();
        if cuts.peek().is_none() || ids.is_empty() {
            return Ok((ids, matched));
        }
        // Ensure piece offsets refer to the original input, including specials.
        let decoded = self
            .inner
            .decode(&ids, &DecodeOptions::keep_specials())
            .map_err(|err| TokenizerError::Decode(err.to_string()))?;
        if decoded != text {
            return Ok((ids, matched));
        }
        let mut offset = 0;
        let (mut start_byte, mut start_token) = (0, 0);
        for (index, &id) in ids.iter().enumerate() {
            let Some(piece) = self.pieces.get(id as usize).filter(|p| p.bytes != 0) else {
                return Ok((ids, Vec::new()));
            };
            offset += usize::from(piece.bytes);
            let next = index + 1;
            if piece.isolated {
                (start_byte, start_token) = (offset, next);
            }
            while let Some(&end) = cuts.peek()
                && end <= offset
            {
                cuts.next();
                if end != offset || next == ids.len() {
                    continue;
                }
                // Leftmost literal matches before a cut survive truncation.
                // At an added token the preceding regex input is complete.
                // Otherwise recheck just the open piece, since even trailing
                // whitespace can change token IDs with right context.
                if piece.isolated
                    || self
                        .pieces
                        .get(ids[next] as usize)
                        .is_some_and(|p| p.isolated)
                    || self.encode(&text[start_byte..end])? == ids[start_token..next]
                {
                    matched.push((end, next));
                }
            }
        }
        if offset != text.len() {
            matched.clear();
        }
        Ok((ids, matched))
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

    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        self.inner
            .decode(ids, &DecodeOptions::default())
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
    all_ids: Vec<u32>,
    emitted_len: usize,
    error: Option<String>,
}

impl IncrementalDetokenizer {
    pub fn new(tokenizer: &HfTokenizer) -> Self {
        Self {
            stream: tokenizer
                .inner
                .decode_stream(Vec::new(), DecodeOptions::default()),
            tokenizer: tokenizer.inner.clone(),
            all_ids: Vec::new(),
            emitted_len: 0,
            error: None,
        }
    }

    /// Push one token id and return any newly completed UTF-8 text.
    pub fn push(&mut self, token_id: u32) -> String {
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
        let Ok(decoded) = self
            .tokenizer
            .decode(&self.all_ids, &DecodeOptions::default())
        else {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_tokenizer() -> Option<HfTokenizer> {
        let path = std::env::var("HALOMESH_TOKENIZER_PATH").ok()?;
        Some(HfTokenizer::from_file(path).expect("configured tokenizer"))
    }

    #[test]
    fn prompt_cuts_ignore_splits_inside_special_tokens_and_bpe_pieces() {
        let Some(t) = fixture_tokenizer() else {
            return;
        };
        assert!(!t.pieces.is_empty());
        let left = "\u{1f30d} hello";
        let right = "<｜User｜>";
        let text = format!("{left}{right}world");
        let ends = [
            left.len() - 1,
            left.len(),
            left.len() + 1,
            left.len() + right.len(),
        ];
        let (ids, cuts) = t.encode_prompt(&text, &ends).unwrap();
        assert_eq!(ids, t.encode(&text).unwrap());
        let expected = [ends[1], ends[3]].map(|end| {
            let prefix = t.encode(&text[..end]).unwrap();
            assert!(ids.starts_with(&prefix));
            (end, prefix.len())
        });
        assert_eq!(cuts, expected);
    }

    #[test]
    fn context_sensitive_whitespace_requires_prefix_identity() {
        let Some(t) = fixture_tokenizer() else {
            return;
        };
        let (ids, cuts) = t.encode_prompt("ab  ｜", &[4]).unwrap();
        assert_eq!(ids, [425, 223, 223, 28217]);
        assert_eq!(t.encode("ab  ").unwrap(), [425, 262]);
        assert!(cuts.is_empty(), "{cuts:?}");
    }

    #[test]
    fn adversarial_prompt_cuts_match_independent_prefix_encodes() {
        let Some(mut t) = fixture_tokenizer() else {
            return;
        };
        let starts = [
            "",
            "ab",
            "中",
            "e\u{301}",
            "0",
            "<｜",
            "<｜User",
            "｜DSML",
            "<think>",
            "<｜User｜>",
            "<｜end▁of▁sentence｜>",
            "<｜Assistant｜>x",
        ];
        let tails = [
            "ab",
            "a",
            "1234",
            "文",
            "｜",
            "<",
            "<｜Us",
            "｜DSML｜",
            "<｜Assistant｜>",
            "…",
            "\u{1f30d}",
            "x\r\n",
        ];
        let spaces = [
            "", " ", "  ", "   ", "\t", "\t ", " \t", "\n", "\r", "\r\n", "\n  ", "  \n", "\u{a0}",
            "\u{3000}", " \t  ",
        ];
        let suffixes = [
            "｜",
            "｜abc",
            "!",
            "。",
            "中",
            "  A",
            "\t",
            "\r\n",
            "<｜User｜>",
            "<｜Assistant｜>next",
            "<｜end▁of▁sentence｜>",
            "er｜>",
        ];
        let raw: Vec<_> = t
            .inner
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .filter(|(id, a)| !a.normalized && t.pieces[*id as usize].isolated)
            .take(12)
            .map(|(_, a)| a.content)
            .collect();
        assert_eq!(raw.len(), 12);
        let mut checked = 0;
        for start in starts {
            for tail in tails {
                for space in spaces {
                    let prefix = format!("{start}{tail}{space}");
                    let end = prefix.len();
                    let left = t.encode(&prefix).unwrap();
                    for suffix in suffixes.into_iter().chain(raw.iter().map(String::as_str)) {
                        let text = format!("{prefix}{suffix}");
                        let full = t.encode(&text).unwrap();
                        let (ids, cuts) = t
                            .encode_prompt(&text, &[0, end, end, text.len(), text.len()])
                            .unwrap();
                        assert_eq!(ids, full);
                        let expected = full.starts_with(&left).then_some((end, left.len()));
                        assert_eq!(cuts, expected.as_slice(), "{prefix:?} + {suffix:?}");
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, 51_840);
        t.pieces.clear();
        let text = "ab  ｜<｜User｜>x";
        let (_, cuts) = t
            .encode_prompt(text, &[0, 4, 4, 7, 7, text.len(), text.len()])
            .unwrap();
        assert_eq!(cuts, [(7, 4)]);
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
