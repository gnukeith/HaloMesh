//! Strictly causal alphanumeric resynchronization for lossless CTC speculative
//! decoding.
//!
//! The alignment head's CTC draft is normalized to lowercase ASCII alphanumeric
//! characters. Emitted AED tokens advance the resync cursor by cumulative
//! normalized character offset, with a bounded 6-character tail search over the
//! next 24 characters to recover from dropped fillers. Only already-emitted
//! decoder tokens are observed; no future decoder target is inspected.
//!
//! Naive cursor stepping (`cursor += emitted`) is deliberately not used: it
//! stalls on punctuation, casing, contractions, and filler removal.

/// Maximum rows verified in one causal CTC speculative pass.
pub const CTC_SPEC_MAX_K: usize = 8;
const RESYNC_TAIL_CHARS: usize = 6;
const RESYNC_LOOKAHEAD_CHARS: usize = 24;

/// Normalize transcript text to lowercase ASCII alphanumerics.
///
/// ASCII matches the alignment tokenizer's lexical overlap with the AED
/// vocabulary; byte-fallback tokens are not decoded here.
pub fn normalize_alphanumeric(text: &str) -> String {
    text.chars()
        .filter_map(|ch| {
            if ch.is_ascii_alphanumeric() {
                Some(ch.to_ascii_lowercase())
            } else {
                None
            }
        })
        .collect()
}

/// Validate a CTC speculative verify width. `K = 1` is naive stepping and is
/// rejected; callers must use at least 2 draft rows.
pub fn causal_verify_k(k: usize) -> Result<usize, &'static str> {
    if k < 2 {
        return Err("CTC verify width must be >= 2; K=1 is naive stepping");
    }
    if k > CTC_SPEC_MAX_K {
        return Err("CTC verify width exceeds the K=8 cap");
    }
    Ok(k)
}

/// Cursor state mapping normalized CTC tokens onto accepted AED tokens.
#[derive(Debug, Clone)]
pub struct CausalAlnumResync {
    ctc_tokens: Vec<String>,
    ctc_starts: Vec<usize>,
    ctc_full: String,
    cursor: usize,
    emitted_norm: String,
    sentence_start: bool,
}

impl CausalAlnumResync {
    pub fn new<I, S>(ctc_tokens: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let ctc_tokens: Vec<String> = ctc_tokens
            .into_iter()
            .map(|token| token.as_ref().to_owned())
            .collect();
        let mut ctc_starts = Vec::with_capacity(ctc_tokens.len());
        let mut ctc_full = String::new();
        for token in &ctc_tokens {
            ctc_starts.push(ctc_full.len());
            ctc_full.push_str(&normalize_alphanumeric(token));
        }
        Self {
            ctc_tokens,
            ctc_starts,
            ctc_full,
            cursor: 0,
            emitted_norm: String::new(),
            sentence_start: true,
        }
    }

    pub fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn emitted_normalized(&self) -> &str {
        &self.emitted_norm
    }

    pub fn sentence_start(&self) -> bool {
        self.sentence_start
    }

    /// Observe newly accepted decoder tokens and resynchronize the CTC cursor.
    ///
    /// Strictly causal: accepts only tokens already emitted by the verified
    /// decoder, never a future target prefix.
    pub fn observe_emitted<I, S>(&mut self, tokens: I)
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        for token in tokens {
            let text = token.as_ref();
            self.emitted_norm.push_str(&normalize_alphanumeric(text));
            self.advance_sentence_state(text);
        }
        self.resync();
    }

    /// Next `k - 1` CTC draft tokens, optionally applying the deterministic
    /// `<|pnc|>` capitalization rule when `vocab_contains` confirms the
    /// capitalized token exists.
    pub fn next_draft<V>(&self, k: usize, pnc: bool, vocab_contains: V) -> Vec<String>
    where
        V: Fn(&str) -> bool,
    {
        let take = k
            .saturating_sub(1)
            .min(self.ctc_tokens.len().saturating_sub(self.cursor));
        let mut draft = self.ctc_tokens[self.cursor..self.cursor + take].to_vec();
        if !pnc {
            return draft;
        }
        if let Some(first) = draft.first_mut()
            && self.sentence_start
        {
            *first = capitalized_sentence_token(first, &vocab_contains);
        }
        for token in draft.iter_mut() {
            if token == "▁i" && vocab_contains("▁I") {
                *token = "▁I".to_owned();
            }
        }
        draft
    }

    fn advance_sentence_state(&mut self, token: &str) {
        let stripped = token.replace('▁', "");
        if stripped.ends_with(['.', '?', '!']) {
            self.sentence_start = true;
        } else if stripped.chars().any(|ch| ch.is_alphanumeric()) {
            self.sentence_start = false;
        }
    }

    fn resync(&mut self) {
        let cur_len = self.emitted_norm.len();
        while self.cursor < self.ctc_tokens.len() && self.ctc_starts[self.cursor] < cur_len {
            self.cursor += 1;
        }
        if self.emitted_norm.len() < 3 || self.cursor >= self.ctc_tokens.len() {
            return;
        }
        let tail_start = self.emitted_norm.len().saturating_sub(RESYNC_TAIL_CHARS);
        let tail = &self.emitted_norm[tail_start..];
        let cursor_start = self.ctc_starts[self.cursor];
        let lo = cursor_start.saturating_sub(RESYNC_TAIL_CHARS);
        let hi = (cursor_start + RESYNC_LOOKAHEAD_CHARS).min(self.ctc_full.len());
        if lo > hi {
            return;
        }
        // `ctc_full` and the tail are ASCII alphanumeric, so byte offsets are
        // character boundaries.
        if let Some(relative) = self.ctc_full[lo..hi].find(tail) {
            let target_ch = lo + relative + tail.len();
            while self.cursor < self.ctc_tokens.len() && self.ctc_starts[self.cursor] < target_ch {
                self.cursor += 1;
            }
        }
    }
}

fn capitalized_sentence_token<V>(token: &str, vocab_contains: &V) -> String
where
    V: Fn(&str) -> bool,
{
    let Some(rest) = token.strip_prefix('▁') else {
        return token.to_owned();
    };
    let Some(ch) = rest.chars().next() else {
        return token.to_owned();
    };
    if !ch.is_lowercase() {
        return token.to_owned();
    }
    let mut upper = ch.to_uppercase();
    let first_upper = upper.next().unwrap_or(ch);
    let mut candidate = String::with_capacity(token.len() + 1);
    candidate.push('▁');
    candidate.push(first_upper);
    candidate.extend(upper);
    candidate.push_str(&rest[ch.len_utf8()..]);
    if vocab_contains(&candidate) {
        candidate
    } else {
        token.to_owned()
    }
}

/// Word error rate over whitespace-delimited tokens.
///
/// Returns substitutions + deletions + insertions divided by the reference word
/// count. Empty reference yields `0.0` for an empty hypothesis and `1.0`
/// otherwise.
pub fn word_error_rate(reference: &str, hypothesis: &str) -> f64 {
    let reference: Vec<&str> = reference.split_whitespace().collect();
    let hypothesis: Vec<&str> = hypothesis.split_whitespace().collect();
    if reference.is_empty() {
        return if hypothesis.is_empty() { 0.0 } else { 1.0 };
    }
    let mut previous: Vec<usize> = (0..=hypothesis.len()).collect();
    let mut current = vec![0usize; hypothesis.len() + 1];
    for (i, ref_word) in reference.iter().enumerate() {
        current[0] = i + 1;
        for (j, hyp_word) in hypothesis.iter().enumerate() {
            let substitution = previous[j] + usize::from(ref_word != hyp_word);
            let insertion = current[j] + 1;
            let deletion = previous[j + 1] + 1;
            current[j + 1] = substitution.min(insertion).min(deletion);
        }
        std::mem::swap(&mut previous, &mut current);
    }
    previous[hypothesis.len()] as f64 / reference.len() as f64
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[derive(Clone, Copy)]
    enum SimMode {
        Naive,
        Causal,
    }

    fn simulate(
        mode: SimMode,
        decoder: &[&str],
        ctc: &[&str],
        k: usize,
        pnc: bool,
        vocab: &HashSet<&str>,
        error_every: usize,
    ) -> (usize, Vec<String>) {
        let decoder: Vec<String> = decoder.iter().map(|token| (*token).to_owned()).collect();
        let ctc: Vec<String> = ctc.iter().map(|token| (*token).to_owned()).collect();
        let mut resync = CausalAlnumResync::new(ctc.iter());
        let mut i = 0usize;
        let mut naive_cursor = 0usize;
        let mut passes = 0usize;
        let mut emitted_all = Vec::new();
        let mut pass_index = 0usize;
        while i < decoder.len() {
            let draft: Vec<String> = match mode {
                SimMode::Naive => {
                    let end = (naive_cursor + k.saturating_sub(1)).min(ctc.len());
                    ctc[naive_cursor.min(ctc.len())..end].to_vec()
                }
                SimMode::Causal => resync.next_draft(k, pnc, |token| vocab.contains(token)),
            };
            passes += 1;
            pass_index += 1;
            let mut matched = 0usize;
            for (offset, candidate) in draft.iter().enumerate() {
                if i + offset >= decoder.len() {
                    break;
                }
                if error_every > 0 && pass_index.is_multiple_of(error_every) {
                    break;
                }
                if candidate == &decoder[i + offset] {
                    matched += 1;
                } else {
                    break;
                }
            }
            let emitted = (matched + 1).min(decoder.len() - i);
            let accepted: Vec<String> = decoder[i..i + emitted].to_vec();
            emitted_all.extend(accepted.iter().cloned());
            match mode {
                SimMode::Naive => naive_cursor += emitted,
                SimMode::Causal => resync.observe_emitted(accepted.iter()),
            }
            i += emitted;
        }
        (passes, emitted_all)
    }

    fn detokenize(tokens: &[String]) -> String {
        let mut text = String::new();
        for token in tokens {
            text.push_str(&token.replace('▁', " "));
        }
        text.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    fn fluent_tokens() -> (Vec<&'static str>, Vec<&'static str>) {
        (
            vec![
                "▁When",
                "▁we",
                "▁run",
                "▁seven",
                "▁streams",
                ",",
                "▁each",
                "▁node",
                "▁handles",
                "▁two",
                "▁or",
                "▁three",
                ".",
            ],
            vec![
                "▁when",
                "▁we",
                "▁run",
                "▁seven",
                "▁streams",
                "▁each",
                "▁node",
                "▁handles",
                "▁two",
                "▁or",
                "▁three",
            ],
        )
    }

    fn contraction_tokens() -> (Vec<&'static str>, Vec<&'static str>) {
        (
            vec![
                "▁Hey",
                ",",
                "▁I",
                "▁don",
                "'",
                "t",
                "▁think",
                "▁we",
                "▁should",
                "▁deploy",
                "▁that",
                "▁change",
                "▁today",
                ".",
            ],
            vec![
                "▁hey",
                "▁i",
                "▁dont",
                "▁think",
                "▁we",
                "▁should",
                "▁deploy",
                "▁that",
                "▁change",
                "▁today",
            ],
        )
    }

    fn filler_removed_tokens() -> (Vec<&'static str>, Vec<&'static str>) {
        (
            vec![
                "▁When",
                "▁we",
                "▁run",
                "▁seven",
                "▁streams",
                ",",
                "▁each",
                "▁node",
                "▁handles",
                "▁two",
                "▁or",
                "▁three",
                ".",
            ],
            vec![
                "▁um",
                "▁when",
                "▁we",
                "▁uh",
                "▁run",
                "▁seven",
                "▁streams",
                "▁each",
                "▁node",
                "▁handles",
                "▁two",
                "▁or",
                "▁three",
            ],
        )
    }

    #[test]
    fn causal_resync_recovers_punctuation_case_and_contractions_losslessly() {
        let (decoder, ctc) = contraction_tokens();
        let vocab: HashSet<&str> = ["▁Hey", "▁I"].into_iter().collect();
        let (naive_passes, naive_out) =
            simulate(SimMode::Naive, &decoder, &ctc, 8, true, &vocab, 0);
        let (causal_passes, causal_out) =
            simulate(SimMode::Causal, &decoder, &ctc, 8, true, &vocab, 0);
        assert_eq!(causal_out, decoder);
        assert_eq!(
            naive_out, decoder,
            "speculative verifier still emits target tokens"
        );
        assert!(
            causal_passes < naive_passes,
            "causal resync must accept more draft rows than naive stepping: causal={causal_passes} naive={naive_passes}"
        );
        let target = "Hey, I don't think we should deploy that change today.";
        assert_eq!(word_error_rate(target, &detokenize(&causal_out)), 0.0);
    }

    #[test]
    fn causal_resync_handles_dropped_filler_with_tail_recovery() {
        let (decoder, ctc) = filler_removed_tokens();
        let mut state = CausalAlnumResync::new(&ctc);
        state.observe_emitted(["▁When"]);
        assert_eq!(
            state.cursor(),
            2,
            "cursor lands on the next unspoken CTC token"
        );
        state.observe_emitted(["▁we", "▁run"]);
        let draft = state.next_draft(8, false, |_| false);
        assert_eq!(draft.first().map(String::as_str), Some("▁run"));
        // After the next emitted word, tail recovery skips the dropped "uh".
        state.observe_emitted(["▁seven"]);
        let draft = state.next_draft(8, false, |_| false);
        assert_eq!(draft.first().map(String::as_str), Some("▁streams"));
        let vocab: HashSet<&str> = ["▁When"].into_iter().collect();
        let (causal_passes, causal_out) =
            simulate(SimMode::Causal, &decoder, &ctc, 8, true, &vocab, 0);
        assert_eq!(causal_out, decoder);
        assert_eq!(
            word_error_rate(
                "When we run seven streams, each node handles two or three.",
                &detokenize(&causal_out)
            ),
            0.0
        );
        assert!(causal_passes <= decoder.len());
    }

    #[test]
    fn pnc_capitalization_is_gated_and_sentence_aware() {
        let ctc = ["▁hey", "▁i", "▁think", "▁it", "▁is", "▁done"];
        let vocab: HashSet<&str> = ["▁Hey", "▁I"].into_iter().collect();
        let state = CausalAlnumResync::new(ctc);
        let pnc = state.next_draft(8, true, |token| vocab.contains(token));
        assert_eq!(pnc[0], "▁Hey");
        assert_eq!(pnc[1], "▁I");
        let nopnc = state.next_draft(8, false, |token| vocab.contains(token));
        assert_eq!(nopnc, ctc, "nopnc mode must never change casing");
        let mut after_sentence = CausalAlnumResync::new(["▁done", ".", "▁hey"]);
        after_sentence.observe_emitted(["▁done", "."]);
        assert!(after_sentence.sentence_start());
        let mut mid_sentence = CausalAlnumResync::new(["▁when", "▁we", "▁hey"]);
        mid_sentence.observe_emitted(["▁when", "▁we"]);
        assert!(!mid_sentence.sentence_start());
        let mid_draft = mid_sentence.next_draft(4, true, |token| vocab.contains(token));
        assert_eq!(mid_draft[0], "▁hey", "only sentence starts capitalize");
    }

    #[test]
    fn verify_width_rejects_naive_k1_and_over_cap() {
        assert!(causal_verify_k(1).is_err());
        assert!(causal_verify_k(0).is_err());
        assert_eq!(causal_verify_k(2), Ok(2));
        assert_eq!(causal_verify_k(8), Ok(8));
        assert!(causal_verify_k(9).is_err());
        let state = CausalAlnumResync::new(["▁a", "▁b"]);
        assert!(state.next_draft(1, false, |_| false).is_empty());
    }

    #[test]
    fn resync_cursor_is_causal_and_prefix_stable() {
        let ctc = ["▁when", "▁we", "▁run", "▁seven", "▁streams"];
        let mut first = CausalAlnumResync::new(ctc);
        first.observe_emitted(["▁When", "▁we"]);
        let draft = first.next_draft(8, true, |_| false);
        let mut second = CausalAlnumResync::new(ctc);
        second.observe_emitted(["▁When", "▁we"]);
        assert_eq!(draft, second.next_draft(8, true, |_| false));
        assert_eq!(first.cursor(), 2);
        assert_eq!(draft[0], "▁run");
        // Advancing only the observed prefix cannot move the cursor backwards.
        first.observe_emitted(["▁run"]);
        assert!(first.cursor() >= 3);
    }

    #[test]
    fn causal_spec_keeps_zero_wer_under_acoustic_disagreement_and_pnc_rule() {
        for (decoder, ctc) in [
            fluent_tokens(),
            contraction_tokens(),
            filler_removed_tokens(),
        ] {
            let vocab: HashSet<&str> = ["▁When", "▁Hey", "▁I"].into_iter().collect();
            let (raw_passes, raw_out) =
                simulate(SimMode::Causal, &decoder, &ctc, 8, false, &vocab, 0);
            let (pnc_passes, pnc_out) =
                simulate(SimMode::Causal, &decoder, &ctc, 8, true, &vocab, 0);
            assert_eq!(raw_out, decoder);
            assert_eq!(pnc_out, decoder);
            let target = detokenize(&decoder.iter().map(|t| (*t).to_owned()).collect::<Vec<_>>());
            assert_eq!(word_error_rate(&target, &detokenize(&pnc_out)), 0.0);
            assert!(
                pnc_passes <= raw_passes,
                "pnc cap rule must not add passes: pnc={pnc_passes} raw={raw_passes}"
            );
            for error_every in [3, 5, 7] {
                let (_, noisy_out) = simulate(
                    SimMode::Causal,
                    &decoder,
                    &ctc,
                    8,
                    true,
                    &vocab,
                    error_every,
                );
                assert_eq!(noisy_out, decoder, "verify must always emit target tokens");
                assert_eq!(word_error_rate(&target, &detokenize(&noisy_out)), 0.0);
            }
        }
    }

    #[test]
    fn wer_helper_matches_known_edit_distance() {
        assert_eq!(
            word_error_rate("the quick brown fox", "the quick brown fox"),
            0.0
        );
        assert_eq!(
            word_error_rate("the quick brown fox", "the quick brown"),
            0.25
        );
        assert_eq!(
            word_error_rate("the quick brown fox", "the slow brown cat"),
            0.5
        );
        assert_eq!(word_error_rate("", ""), 0.0);
        assert_eq!(word_error_rate("", "extra"), 1.0);
    }
}
