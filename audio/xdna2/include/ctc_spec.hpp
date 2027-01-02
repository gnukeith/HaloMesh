#pragma once

#include "tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace hm::audio::xdna2 {

inline constexpr uint32_t kDefaultCtcVerifyK = 8u;
inline constexpr uint32_t kMaxCtcVerifyK = 8u;

struct CtcDraftSequence {
    std::vector<uint32_t> dec_ids;
    std::vector<uint32_t> char_starts; // cumulative normalized alnum offset per draft token
    std::string norm_full;             // concatenated lowercase [a-z0-9] over dec_ids
};

struct CtcSpecConfig {
    uint32_t k_verify = kDefaultCtcVerifyK; // 1 = pure AR; 2..8 = K-way parallel verify
    uint32_t ctc_blank_id = kDefaultCtcBlankId;
    bool pnc_enabled = true;           // Cohere prompt emits <|pnc|> in verbatim & clean
    bool english_cap_i = true;         // enable standalone "▁i" -> "▁I" rule when pnc_enabled
    double min_rolling_tau = 1.5;      // auto-disable CTC drafting below this acceptance rate
    uint32_t min_passes_for_gate = 8u; // avoid premature shutoff on filler-heavy openings
};

struct CtcVerifyResult {
    std::vector<uint32_t> emitted_tokens; // 1..K exact greedy AED tokens
    uint32_t accepted_draft_count = 0;    // 0..(K-1) matched draft prefix length
    uint32_t kv_len_after = 0;            // atomic KV cache length after rollback of rejected slots
    bool hit_eos = false;
};

// Extracts lowercase ASCII alphanumeric characters used by strictly causal offset resync.
void append_norm_alnum(std::string_view piece, std::string &dst);

// Collapses raw aux_ctc.heads.8 per-frame argmax IDs (repeat collapse + blank/unmapped removal)
// into a decoder-ID draft sequence with precomputed normalized alphanumeric offsets.
void collapse_ctc_frames(const uint32_t *frame_ctc_ids, size_t n_frames, uint32_t blank_id,
                         const CohereTokenizer &tok, CtcDraftSequence &out);

// Builds a CtcDraftSequence directly from already-collapsed decoder token IDs.
void build_ctc_draft_from_dec_ids(const uint32_t *dec_ids, size_t n_tokens,
                                  const CohereTokenizer &tok, CtcDraftSequence &out);

// Strictly causal 100% lossless K=8 CTC-assisted speculative decoder state machine.
// Never reads future target tokens; guarantees bit-identical greedy output vs K=1 AR decoding.
class CtcSpecSession {
public:
    explicit CtcSpecSession(CtcSpecConfig cfg = {});

    void reset();

    // Proposes up to (k_verify - 1) candidate draft tokens for the next K-way verify pass.
    // Returns empty vector when speculative drafting is disabled or exhausted.
    void propose_draft(const CtcDraftSequence &draft, const CohereTokenizer &tok,
                       std::vector<uint32_t> &out_draft) const;

    // Exact lossless greedy verifier + atomic KV rollback calculator.
    // `npu_greedy_outputs` has length `proposed_draft.size() + 1`:
    //   outputs[0]   = argmax at `last_accepted`
    //   outputs[j+1] = argmax at `proposed_draft[j]`
    // `kv_len_before` is the number of committed KV entries prior to feeding
    // `[last_accepted, proposed_draft...]`.
    bool verify_greedy_step(const std::vector<uint32_t> &proposed_draft,
                            const uint32_t *npu_greedy_outputs, size_t n_outputs,
                            uint32_t kv_len_before, const CohereTokenizer &tok,
                            CtcVerifyResult &out, std::string &err);

    bool spec_enabled() const { return spec_enabled_; }
    uint32_t total_passes() const { return total_passes_; }
    uint32_t total_emitted() const { return total_emitted_; }
    double rolling_tau() const {
        return total_passes_ == 0 ? 0.0 : double(total_emitted_) / double(total_passes_);
    }

private:
    size_t compute_causal_cursor(const CtcDraftSequence &draft) const;
    void advance_causal_state(uint32_t dec_id, const CohereTokenizer &tok);

    CtcSpecConfig cfg_{};
    bool spec_enabled_ = true;
    mutable size_t cursor_hint_ = 0;
    std::string emitted_norm_;
    bool sentence_start_ = true;
    uint32_t total_passes_ = 0;
    uint32_t total_emitted_ = 0;
};

} // namespace hm::audio::xdna2
