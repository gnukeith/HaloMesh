//! Deterministic public-DSML FactorSpec spans.
//!
//! Rules are token-aligned relational continuations over the public DSML
//! structural markup. They never predict tool names, parameter values, or any
//! owner-authored content: a span is only a proposal, and every emitted token
//! still goes through the target verifier. Shapes and token IDs match the
//! native template ABI so a registered rule can be bridged without conversion.

use std::fmt;

use crate::wire::DSML;

pub const MODEL_VOCAB: u32 = 129_280;
pub const IMAGE_TOKEN_ID: u32 = 129_264;
pub const MAX_RULES: usize = 64;
pub const MAX_MARKER_TOKENS: usize = 32;
pub const MAX_DRAFT_TOKENS: usize = 128;
pub const MAX_PROPOSAL_DRAFTS: usize = 512;

#[inline]
pub fn valid_draft_token(token: u32) -> bool {
    token < MODEL_VOCAB && token != IMAGE_TOKEN_ID
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FactorSpecRule {
    pub marker_tokens: Vec<u32>,
    pub draft_tokens: Vec<u32>,
    pub priority: u16,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FactorSpan {
    pub tokens: Vec<u32>,
    pub matched_marker: usize,
    pub priority: u16,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FactorSpecError {
    InvalidShape,
    InvalidToken,
    TooManyRules,
}

impl fmt::Display for FactorSpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape => write!(f, "factor-spec rule marker/draft shape is invalid"),
            Self::InvalidToken => {
                write!(
                    f,
                    "factor-spec rule contains an out-of-vocab or image token"
                )
            }
            Self::TooManyRules => write!(f, "factor-spec catalog exceeds the rule limit"),
        }
    }
}

impl std::error::Error for FactorSpecError {}

fn validate_rule(rule: &FactorSpecRule) -> Result<(), FactorSpecError> {
    if rule.marker_tokens.is_empty()
        || rule.marker_tokens.len() > MAX_MARKER_TOKENS
        || rule.draft_tokens.is_empty()
        || rule.draft_tokens.len() > MAX_DRAFT_TOKENS
    {
        return Err(FactorSpecError::InvalidShape);
    }
    if !rule
        .marker_tokens
        .iter()
        .chain(rule.draft_tokens.iter())
        .all(|token| valid_draft_token(*token))
    {
        return Err(FactorSpecError::InvalidToken);
    }
    Ok(())
}

/// Public DSML structural catalog. The five rules mirror the public DSML wire
/// transitions (`wire.rs`): calls/invoke/parameter delimiters and thinking
/// close. Schema-dependent names and values are intentionally absent.
#[derive(Clone, Debug, Default)]
pub struct PublicDsmlFactorCatalog {
    rules: Vec<FactorSpecRule>,
}

impl PublicDsmlFactorCatalog {
    pub fn new() -> Self {
        Self::default()
    }

    /// Build the public catalog with the exact tokenizer encoder. A rule is
    /// kept only when `encode(marker + continuation)` starts with
    /// `encode(marker)`, proving the seam is BPE aligned and no draft token
    /// merges across the marker boundary. Unaligned or invalid rules are
    /// omitted rather than approximated.
    pub fn build_from_encoder<E>(&mut self, mut encode: E) -> usize
    where
        E: FnMut(&str) -> Option<Vec<u32>>,
    {
        let d = DSML;
        let specs = [
            (
                format!("</think>\n\n<{d}"),
                format!(" calls>\n<{d} invoke name=\""),
                80u16,
            ),
            (
                format!("<{d} calls>\n"),
                format!("<{d} invoke name=\""),
                80u16,
            ),
            (format!("<{d} invoke"), " name=\"".to_owned(), 70u16),
            (format!("<{d} parameter"), " name=\"".to_owned(), 70u16),
            (format!("</{d} invoke>\n"), format!("</{d} calls>"), 50u16),
        ];
        let mut rules = Vec::new();
        for (marker_text, continuation_text, priority) in specs {
            let Some(marker) = encode(&marker_text) else {
                continue;
            };
            let Some(combined) = encode(&format!("{marker_text}{continuation_text}")) else {
                continue;
            };
            if marker.is_empty() || marker.len() > MAX_MARKER_TOKENS {
                continue;
            }
            if combined.len() <= marker.len() || !combined.starts_with(&marker) {
                continue;
            }
            let draft = combined[marker.len()..].to_vec();
            if draft.len() > MAX_DRAFT_TOKENS {
                continue;
            }
            if !marker
                .iter()
                .chain(draft.iter())
                .all(|token| valid_draft_token(*token))
            {
                continue;
            }
            rules.push(FactorSpecRule {
                marker_tokens: marker,
                draft_tokens: draft,
                priority,
            });
            if rules.len() == MAX_RULES {
                break;
            }
        }
        self.rules = rules;
        self.rules.len()
    }

    pub fn push_rule(&mut self, rule: FactorSpecRule) -> Result<(), FactorSpecError> {
        validate_rule(&rule)?;
        if self.rules.len() >= MAX_RULES {
            return Err(FactorSpecError::TooManyRules);
        }
        self.rules.push(rule);
        Ok(())
    }

    pub fn rules(&self) -> &[FactorSpecRule] {
        &self.rules
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    pub fn len(&self) -> usize {
        self.rules.len()
    }

    /// Match the longest highest-priority marker ending at `tail`. Ties keep
    /// the first registered rule, matching the native template matcher.
    pub fn match_tail(&self, tail: &[u32], limit: u32) -> Option<FactorSpan> {
        if tail.is_empty() || limit == 0 {
            return None;
        }
        let mut best: Option<&FactorSpecRule> = None;
        for rule in &self.rules {
            if rule.marker_tokens.is_empty() || tail.len() < rule.marker_tokens.len() {
                continue;
            }
            let start = tail.len() - rule.marker_tokens.len();
            if tail[start..] != rule.marker_tokens[..] {
                continue;
            }
            let better = best.is_none_or(|current| {
                rule.priority > current.priority
                    || (rule.priority == current.priority
                        && rule.marker_tokens.len() > current.marker_tokens.len())
            });
            if better {
                best = Some(rule);
            }
        }
        let rule = best?;
        let count = rule
            .draft_tokens
            .len()
            .min(limit as usize)
            .min(MAX_PROPOSAL_DRAFTS);
        if count == 0 {
            return None;
        }
        Some(FactorSpan {
            tokens: rule.draft_tokens[..count].to_vec(),
            matched_marker: rule.marker_tokens.len(),
            priority: rule.priority,
        })
    }
}
