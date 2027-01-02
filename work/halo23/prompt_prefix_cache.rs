//! Prototype lossless incremental tokenization / session-prefix reuse.
//!
//! The gateway currently re-tokenizes the entire rendered canonical prompt on
//! every request (`wire::build_prompt` -> `HfTokenizer::encode`). For a
//! prefix-cached tool return at ~409.6k tokens, the previous request's prompt
//! is an exact byte prefix of the follow-up prompt (previous prompt ends after
//! `<｜Assistant｜><think>`/`</think>`, and the follow-up appends the assistant
//! message, tool result, and next assistant turn). This cache reuses the
//! cached token prefix and tokenizes only the appended suffix, with a cheap
//! window verification that fails closed to a full encode on any doubt.
//!
//! Losslessness argument:
//! 1. All prompt markers (`BOS`, `EOS`, `<｜System｜>`, `<｜User｜>`,
//!    `<｜Assistant｜>`, `<｜latest_reminder｜>`, `<think>`, `</think>`) are
//!    added tokens in the published tokenizer; each must encode to exactly one
//!    token id (verified once per tokenizer hash) and is isolated by the
//!    tokenizer's added-token splitter.
//! 2. The cached prefix must end exactly after a verified marker, and the new
//!    prompt must start with the cached prompt byte-for-byte.
//! 3. A verification window starts at a verified marker inside the cached
//!    prefix (including the preceding marker when it lies within 4 KiB of the
//!    boundary), so earlier context cannot affect its tokenization. We re-encode
//!    `window` (must equal the cached token suffix) and `window + suffix`; the
//!    incremental result is accepted only if
//!    `encode(window + suffix) == encode(window) + encode(suffix)`. Otherwise
//!    the cache falls back to a full `encode(prompt)`.
//! 4. System+tools byte boundaries are reused only when the byte offset is
//!    unchanged from the cached entry and the cached token index was verified;
//!    any changed/missing boundary forces a full verified-boundary encode.
//!
//! This module is a standalone prototype for Track C; it is not yet wired into
//! `build_prompt`/`http.rs`.

use std::collections::HashMap;
use std::sync::Arc;

use halomesh_control_plane::tokenizer::{HfTokenizer, TokenizerError};

pub const DEFAULT_MAX_ENTRIES: usize = 32;
pub const MIN_WINDOW_BYTES: usize = 256;
pub const MAX_WINDOW_BYTES: usize = 4096;
pub const PAGE_TOKENS: usize = 128;
pub const IMAGE_TOKEN_MARKER: &str = "<｜deepseek_image｜>";

/// Prompt markers that are added tokens in the published DeepSeek-V4.1
/// tokenizer. `IMAGE_TOKEN_MARKER` is excluded: image prompts fall back to a
/// full encode in this prototype.
pub const BOUNDARY_MARKERS: &[&str] = &[
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜System｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜latest_reminder｜>",
    "<think>",
    "</think>",
];

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct CacheScope {
    pub user_id: u32,
    pub model_id: u64,
    pub tokenizer_hash: [u8; 32],
    pub session_id: Option<[u8; 16]>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodeOutcome {
    pub tokens: Vec<u32>,
    pub reused_tokens: usize,
    pub tokenized_bytes: usize,
    pub avoided_bytes: usize,
    pub system_tools_page: Option<u32>,
    pub reused: bool,
    pub fallback_reason: Option<&'static str>,
}

#[derive(Clone)]
struct Entry {
    scope: CacheScope,
    prompt: String,
    tokens: Arc<[u32]>,
    system_tools_byte_end: Option<usize>,
    system_tools_token_index: Option<usize>,
    last_used: u64,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub fallbacks: u64,
    pub full_encodes: u64,
    pub reused_tokens: u64,
    pub tokenized_bytes: u64,
    pub avoided_bytes: u64,
}

pub struct PromptPrefixCache {
    entries: Vec<Entry>,
    max_entries: usize,
    clock: u64,
    verified_markers: HashMap<[u8; 32], Vec<&'static str>>,
    stats: CacheStats,
}

impl PromptPrefixCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            entries: Vec::new(),
            max_entries: max_entries.max(1),
            clock: 0,
            verified_markers: HashMap::new(),
            stats: CacheStats::default(),
        }
    }

    pub fn stats(&self) -> CacheStats {
        self.stats
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }

    fn markers_for(&mut self, tokenizer: &HfTokenizer) -> Vec<&'static str> {
        let hash = tokenizer.hash();
        if let Some(markers) = self.verified_markers.get(&hash) {
            return markers.clone();
        }
        let verified: Vec<&'static str> = BOUNDARY_MARKERS
            .iter()
            .copied()
            .filter(|marker| {
                tokenizer
                    .encode(marker)
                    .map(|ids| ids.len() == 1)
                    .unwrap_or(false)
            })
            .collect();
        self.verified_markers.insert(hash, verified.clone());
        verified
    }

    /// Encode `prompt` for `scope`, reusing an exact cached prefix when safe.
    /// Falls back to a full encode (still exact) on any boundary doubt.
    pub fn encode_prompt(
        &mut self,
        tokenizer: &HfTokenizer,
        scope: CacheScope,
        prompt: &str,
        system_tools_byte_end: Option<usize>,
    ) -> Result<EncodeOutcome, TokenizerError> {
        let markers = self.markers_for(tokenizer);
        let has_image = prompt.contains(IMAGE_TOKEN_MARKER);

        let mut candidate_index: Option<usize> = None;
        let mut best_len = 0usize;
        if !has_image && scope.tokenizer_hash == tokenizer.hash() {
            for (index, entry) in self.entries.iter().enumerate() {
                if entry.scope != scope {
                    continue;
                }
                if entry.prompt.len() >= prompt.len() || entry.prompt.len() <= best_len {
                    continue;
                }
                if !prompt.starts_with(&entry.prompt) {
                    continue;
                }
                if !markers.iter().any(|marker| entry.prompt.ends_with(marker)) {
                    continue;
                }
                best_len = entry.prompt.len();
                candidate_index = Some(index);
            }
        }

        if let Some(index) = candidate_index {
            let entry = self.entries[index].clone();
            let suffix = &prompt[entry.prompt.len()..];
            let window = self.choose_window(&entry.prompt, &markers);
            match window {
                None => {
                    self.stats.fallbacks += 1;
                    let outcome = self.full_encode(
                        tokenizer,
                        scope,
                        prompt,
                        system_tools_byte_end,
                        Some("no_verified_window"),
                    )?;
                    return Ok(outcome);
                }
                Some(window_start) => {
                    let window = &entry.prompt[window_start..];
                    let window_tokens = tokenizer.encode(window)?;
                    if window_tokens.is_empty()
                        || entry.tokens.len() < window_tokens.len()
                        || !entry.tokens.ends_with(&window_tokens)
                    {
                        self.stats.fallbacks += 1;
                        return self.full_encode(
                            tokenizer,
                            scope,
                            prompt,
                            system_tools_byte_end,
                            Some("window_cache_mismatch"),
                        );
                    }
                    let suffix_tokens = tokenizer.encode(suffix)?;
                    let combined_text = format!("{window}{suffix}");
                    let combined_tokens = tokenizer.encode(&combined_text)?;
                    let mut expected =
                        Vec::with_capacity(window_tokens.len() + suffix_tokens.len());
                    expected.extend_from_slice(&window_tokens);
                    expected.extend_from_slice(&suffix_tokens);
                    if combined_tokens != expected {
                        self.stats.fallbacks += 1;
                        return self.full_encode(
                            tokenizer,
                            scope,
                            prompt,
                            system_tools_byte_end,
                            Some("boundary_mismatch"),
                        );
                    }
                    let reused_prefix = &entry.tokens[..entry.tokens.len() - window_tokens.len()];
                    let reused_tokens = reused_prefix.len();
                    let mut tokens = Vec::with_capacity(reused_tokens + combined_tokens.len());
                    tokens.extend_from_slice(reused_prefix);
                    tokens.extend_from_slice(&combined_tokens);

                    let (system_tools_page, system_tools_token_index) = match system_tools_byte_end
                    {
                        None => (None, None),
                        Some(byte_end) => {
                            if byte_end == 0
                                || byte_end >= entry.prompt.len()
                                || entry.system_tools_byte_end != Some(byte_end)
                            {
                                self.stats.fallbacks += 1;
                                return self.full_encode(
                                    tokenizer,
                                    scope,
                                    prompt,
                                    system_tools_byte_end,
                                    Some("system_boundary_changed"),
                                );
                            }
                            let index = entry.system_tools_token_index;
                            let page = index.map(|idx| ((idx / PAGE_TOKENS) * PAGE_TOKENS) as u32);
                            (page, index)
                        }
                    };

                    let tokenized_bytes = window.len() + suffix.len();
                    let avoided_bytes = entry.prompt.len() - window.len();
                    self.stats.hits += 1;
                    self.stats.reused_tokens += reused_tokens as u64;
                    self.stats.tokenized_bytes += tokenized_bytes as u64;
                    self.stats.avoided_bytes += avoided_bytes as u64;
                    let now = self.tick();
                    self.entries[index] = Entry {
                        scope,
                        prompt: prompt.to_owned(),
                        tokens: Arc::from(tokens.clone()),
                        system_tools_byte_end,
                        system_tools_token_index,
                        last_used: now,
                    };
                    return Ok(EncodeOutcome {
                        tokens,
                        reused_tokens,
                        tokenized_bytes,
                        avoided_bytes,
                        system_tools_page,
                        reused: true,
                        fallback_reason: None,
                    });
                }
            }
        }

        self.stats.misses += 1;
        self.full_encode(tokenizer, scope, prompt, system_tools_byte_end, None)
    }

    fn choose_window(&self, prefix: &str, markers: &[&'static str]) -> Option<usize> {
        // Prefer a marker occurrence that starts at least MIN_WINDOW_BYTES
        // before the boundary (so the verification window covers any short
        // added-token overlap), but never grow beyond MAX_WINDOW_BYTES.
        let mut starts: Vec<usize> = Vec::new();
        for marker in markers {
            let mut from = 0usize;
            while let Some(rel) = prefix[from..].find(marker) {
                let start = from + rel;
                starts.push(start);
                from = start + marker.len();
                if from >= prefix.len() {
                    break;
                }
            }
        }
        starts.sort_unstable();
        starts.dedup();
        let boundary = prefix.len();
        // Latest marker start that leaves at least MIN_WINDOW_BYTES after it,
        // capped at MAX_WINDOW_BYTES before the boundary.
        let min_start = boundary.saturating_sub(MAX_WINDOW_BYTES);
        let preferred: Vec<usize> = starts
            .iter()
            .copied()
            .filter(|&start| start >= min_start && boundary - start >= MIN_WINDOW_BYTES)
            .collect();
        if let Some(&start) = preferred.last() {
            return Some(start);
        }
        // Otherwise use the last marker before the boundary if it starts
        // within MAX_WINDOW_BYTES; short prompts may start at byte 0 (BOS).
        if let Some(&start) = starts.iter().rev().find(|&&start| start >= min_start) {
            return Some(start);
        }
        if starts.first() == Some(&0) && boundary <= MAX_WINDOW_BYTES {
            return Some(0);
        }
        None
    }

    fn full_encode(
        &mut self,
        tokenizer: &HfTokenizer,
        scope: CacheScope,
        prompt: &str,
        system_tools_byte_end: Option<usize>,
        fallback_reason: Option<&'static str>,
    ) -> Result<EncodeOutcome, TokenizerError> {
        let (tokens, system_tools_token_index) = match system_tools_byte_end {
            Some(byte_end) if byte_end > 0 && byte_end < prompt.len() => {
                let (tokens, indices) =
                    tokenizer.encode_verified_boundaries(prompt, &[byte_end])?;
                let index = indices.and_then(|mut values| {
                    if values.len() == 1 {
                        values.pop()
                    } else {
                        None
                    }
                });
                (tokens, index)
            }
            _ => (tokenizer.encode(prompt)?, None),
        };
        let system_tools_page =
            system_tools_token_index.map(|idx| ((idx / PAGE_TOKENS) * PAGE_TOKENS) as u32);
        self.stats.full_encodes += 1;
        self.stats.tokenized_bytes += prompt.len() as u64;
        let now = self.tick();
        let tokens_arc: Arc<[u32]> = Arc::from(tokens.clone());
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|entry| entry.scope == scope && entry.prompt == prompt)
        {
            existing.tokens = tokens_arc;
            existing.system_tools_byte_end = system_tools_byte_end;
            existing.system_tools_token_index = system_tools_token_index;
            existing.last_used = now;
        } else {
            if self.entries.len() >= self.max_entries {
                if let Some((oldest_index, _)) = self
                    .entries
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, entry)| entry.last_used)
                {
                    self.entries.swap_remove(oldest_index);
                }
            }
            self.entries.push(Entry {
                scope,
                prompt: prompt.to_owned(),
                tokens: tokens_arc,
                system_tools_byte_end,
                system_tools_token_index,
                last_used: now,
            });
        }
        Ok(EncodeOutcome {
            tokens,
            reused_tokens: 0,
            tokenized_bytes: prompt.len(),
            avoided_bytes: 0,
            system_tools_page,
            reused: false,
            fallback_reason,
        })
    }
}
