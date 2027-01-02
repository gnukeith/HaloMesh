#include "ctc_spec.hpp"

#include <algorithm>
#include <cctype>

namespace hm::audio::xdna2 {

namespace {

bool starts_with_sp_space(std::string_view s) {
    return s.size() >= 3 && static_cast<unsigned char>(s[0]) == 0xe2u &&
           static_cast<unsigned char>(s[1]) == 0x96u && static_cast<unsigned char>(s[2]) == 0x81u;
}

bool ends_with_sentence_punct(std::string_view piece) {
    // Strip leading SentencePiece ▁ if present.
    std::string_view s = starts_with_sp_space(piece) ? piece.substr(3) : piece;
    if (s.empty()) return false;
    const char back = s.back();
    return back == '.' || back == '?' || back == '!';
}

bool has_ascii_alnum(std::string_view piece) {
    for (unsigned char c : piece) {
        if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'))
            return true;
    }
    return false;
}

} // namespace

void append_norm_alnum(std::string_view piece, std::string &dst) {
    for (unsigned char c : piece) {
        if (c >= 'A' && c <= 'Z') {
            dst.push_back(char(c - 'A' + 'a'));
        } else if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            dst.push_back(char(c));
        }
    }
}

void collapse_ctc_frames(const uint32_t *frame_ctc_ids, size_t n_frames, uint32_t blank_id,
                         const CohereTokenizer &tok, CtcDraftSequence &out) {
    out = CtcDraftSequence{};
    if (!frame_ctc_ids || n_frames == 0) return;

    std::vector<uint32_t> collapsed_dec;
    collapsed_dec.reserve(n_frames / 2 + 1);
    uint32_t prev = kInvalidTokenId;
    for (size_t t = 0; t < n_frames; ++t) {
        const uint32_t cid = frame_ctc_ids[t];
        if (cid == prev) continue;
        prev = cid;
        // Skip blank, <unk> (0), out-of-range, or sparse unmapped classes.
        if (cid == blank_id || cid == 0u || cid >= kAlignmentCtcClasses) continue;
        const uint32_t did = tok.map_ctc_to_decoder(cid);
        if (did == kInvalidTokenId || tok.is_special_token(did)) continue;
        collapsed_dec.push_back(did);
    }
    build_ctc_draft_from_dec_ids(collapsed_dec.data(), collapsed_dec.size(), tok, out);
}

void build_ctc_draft_from_dec_ids(const uint32_t *dec_ids, size_t n_tokens,
                                  const CohereTokenizer &tok, CtcDraftSequence &out) {
    out = CtcDraftSequence{};
    if (!dec_ids || n_tokens == 0) return;
    out.dec_ids.reserve(n_tokens);
    out.char_starts.reserve(n_tokens);
    out.norm_full.reserve(n_tokens * 4);
    for (size_t i = 0; i < n_tokens; ++i) {
        const uint32_t did = dec_ids[i];
        out.dec_ids.push_back(did);
        out.char_starts.push_back(uint32_t(out.norm_full.size()));
        append_norm_alnum(tok.decoder_piece(did), out.norm_full);
    }
}

CtcSpecSession::CtcSpecSession(CtcSpecConfig cfg) : cfg_(cfg) {
    if (cfg_.k_verify < 1u) cfg_.k_verify = 1u;
    if (cfg_.k_verify > kMaxCtcVerifyK) cfg_.k_verify = kMaxCtcVerifyK;
    reset();
}

void CtcSpecSession::reset() {
    spec_enabled_ = (cfg_.k_verify > 1u);
    cursor_hint_ = 0;
    emitted_norm_.clear();
    sentence_start_ = true;
    total_passes_ = 0;
    total_emitted_ = 0;
}

size_t CtcSpecSession::compute_causal_cursor(const CtcDraftSequence &draft) const {
    const size_t n_c = draft.dec_ids.size();
    if (n_c == 0) return 0;

    const size_t cur_len = emitted_norm_.size();
    const size_t anchor_idx = std::min(cursor_hint_, n_c);
    size_t p = anchor_idx;
    while (p < n_c && draft.char_starts[p] < cur_len) ++p;

    // Sliding 6-char suffix recovery handles both dropped spoken fillers (HM_AUDIO_CLEAN,
    // forward shift) and AED word expansions/plurals (backward shift) without ever peeking
    // ahead of emitted AED output.
    if (cur_len >= 3) {
        const size_t tail_len = std::min<size_t>(6, cur_len);
        const std::string_view tail(emitted_norm_.data() + (cur_len - tail_len), tail_len);
        const size_t anchor_ch =
            (anchor_idx < n_c) ? draft.char_starts[anchor_idx] : draft.norm_full.size();
        const size_t ref_ch = (p < n_c) ? draft.char_starts[p] : draft.norm_full.size();
        const size_t target_ref = std::min(cur_len, draft.norm_full.size());
        const size_t lo_base = std::min({anchor_ch, ref_ch, target_ref});
        const size_t hi_base = std::max({anchor_ch, ref_ch, target_ref});
        const size_t lo = (lo_base > 24) ? (lo_base - 24) : 0;
        const size_t hi = std::min(draft.norm_full.size(), hi_base + 24);
        if (hi > lo) {
            const std::string_view window(draft.norm_full.data() + lo, hi - lo);
            size_t best_end = std::string_view::npos;
            size_t best_dist = std::string_view::npos;
            for (size_t pos = window.find(tail); pos != std::string_view::npos;
                 pos = window.find(tail, pos + 1)) {
                const size_t end_ch = lo + pos + tail_len;
                const size_t dist =
                    (end_ch >= target_ref) ? (end_ch - target_ref) : (target_ref - end_ch);
                if (best_end == std::string_view::npos || dist < best_dist ||
                    (dist == best_dist && end_ch >= target_ref)) {
                    best_end = end_ch;
                    best_dist = dist;
                }
            }
            if (best_end != std::string_view::npos) {
                const auto it = std::lower_bound(
                    draft.char_starts.begin(), draft.char_starts.end(), best_end,
                    [](uint32_t start, size_t target) { return size_t(start) < target; });
                p = size_t(it - draft.char_starts.begin());
            }
        }
    }
    cursor_hint_ = p;
    return p;
}

void CtcSpecSession::propose_draft(const CtcDraftSequence &draft, const CohereTokenizer &tok,
                                   std::vector<uint32_t> &out_draft) const {
    out_draft.clear();
    if (!spec_enabled_ || cfg_.k_verify <= 1u || draft.dec_ids.empty()) return;

    const size_t p = compute_causal_cursor(draft);
    const size_t n_c = draft.dec_ids.size();
    if (p >= n_c) return;

    const size_t max_draft = size_t(cfg_.k_verify - 1u);
    const size_t take = std::min(max_draft, n_c - p);
    out_draft.reserve(take);
    for (size_t j = 0; j < take; ++j) out_draft.push_back(draft.dec_ids[p + j]);

    // Deterministic <|pnc|> capitalization rule (disabled when pnc_enabled == false).
    if (cfg_.pnc_enabled && !out_draft.empty()) {
        if (sentence_start_) {
            const std::string_view first = tok.decoder_piece(out_draft[0]);
            if (starts_with_sp_space(first) && first.size() > 3 &&
                first[3] >= 'a' && first[3] <= 'z') {
                std::string cand(first);
                cand[3] = char(cand[3] - 'a' + 'A');
                const uint32_t cid = tok.find_decoder_id(cand);
                if (cid != kInvalidTokenId) out_draft[0] = cid;
            }
        }
        if (cfg_.english_cap_i && tok.lower_i_decoder_id() != kInvalidTokenId &&
            tok.cap_i_decoder_id() != kInvalidTokenId) {
            for (uint32_t &id : out_draft) {
                if (id == tok.lower_i_decoder_id()) id = tok.cap_i_decoder_id();
            }
        }
    }
}

void CtcSpecSession::advance_causal_state(uint32_t dec_id, const CohereTokenizer &tok) {
    const std::string_view piece = tok.decoder_piece(dec_id);
    append_norm_alnum(piece, emitted_norm_);
    if (ends_with_sentence_punct(piece)) {
        sentence_start_ = true;
    } else if (has_ascii_alnum(piece)) {
        sentence_start_ = false;
    }
}

bool CtcSpecSession::verify_greedy_step(const std::vector<uint32_t> &proposed_draft,
                                        const uint32_t *npu_greedy_outputs, size_t n_outputs,
                                        uint32_t kv_len_before, const CohereTokenizer &tok,
                                        CtcVerifyResult &out, std::string &err) {
    out = CtcVerifyResult{};
    if (proposed_draft.size() >= kMaxCtcVerifyK) {
        err = "proposed draft length exceeds K-1 limit (7)";
        return false;
    }
    if (!npu_greedy_outputs || n_outputs != proposed_draft.size() + 1) {
        err = "npu_greedy_outputs count must equal proposed_draft.size() + 1";
        return false;
    }

    const uint32_t eos_id = tok.eos_token_id();
    out.emitted_tokens.reserve(n_outputs);

    bool matched_all = true;
    for (size_t j = 0; j < proposed_draft.size(); ++j) {
        const uint32_t y = npu_greedy_outputs[j];
        out.emitted_tokens.push_back(y);
        if (y == eos_id) {
            out.hit_eos = true;
            matched_all = false;
            break;
        }
        if (y == proposed_draft[j]) {
            ++out.accepted_draft_count;
        } else {
            matched_all = false;
            break;
        }
    }
    if (matched_all) {
        const uint32_t bonus = npu_greedy_outputs[proposed_draft.size()];
        out.emitted_tokens.push_back(bonus);
        if (bonus == eos_id) out.hit_eos = true;
    }

    // Exact atomic KV rollback: commit only the input positions whose tokens were verified
    // (last_accepted + accepted_draft_count == emitted_tokens.size()).
    out.kv_len_after = kv_len_before + uint32_t(out.emitted_tokens.size());

    for (uint32_t id : out.emitted_tokens) {
        if (id == eos_id) break;
        advance_causal_state(id, tok);
    }

    ++total_passes_;
    total_emitted_ += uint32_t(out.emitted_tokens.size());
    if (spec_enabled_ && total_passes_ >= cfg_.min_passes_for_gate &&
        rolling_tau() < cfg_.min_rolling_tau) {
        spec_enabled_ = false;
    }
    return true;
}

} // namespace hm::audio::xdna2
