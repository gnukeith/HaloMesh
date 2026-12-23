//! Real HuggingFace `tokenizer.json` loading and chat prompt tokenization.
//!
//! Uses the official `tokenizers` crate so the four-stage DeepSeek-V4.1
//! pre-tokenizer, ByteLevel BPE, and added special tokens match Python
//! `AutoTokenizer` token for token.

use std::fmt;
use std::path::Path;

use tokenizers::{DecodeOptions, EncodeOptions};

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
}

impl HfTokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)?;
        let hash = *blake3::hash(&bytes).as_bytes();
        let inner =
            tokenizers::from_bytes(&bytes).map_err(|err| TokenizerError::Load(err.to_string()))?;
        Ok(Self { inner, hash })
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

    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        self.inner
            .decode(ids, &DecodeOptions::default())
            .map_err(|err| TokenizerError::Decode(err.to_string()))
    }
}
