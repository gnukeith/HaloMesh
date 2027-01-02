#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace hm::audio::xdna2 {

inline constexpr uint32_t kDecoderVocabSize = 16384u;
inline constexpr uint32_t kAlignmentCtcClasses = 14965u;
inline constexpr uint32_t kInvalidTokenId = 0xffffffffu;
inline constexpr uint32_t kDefaultEosTokenId = 3u;
inline constexpr uint32_t kDefaultCtcBlankId = 14964u; // vocab_size - 1; highest CTC bias (+1.32)

class CohereTokenizer {
public:
    // Loads processor_config.json, tokenizer.json, and alignment_tokenizer/tokenizer.json
    // strictly read-only. Builds exact ctc_to_dec[14965] lookup table.
    bool load(const std::string &model_dir, std::string &err);

    // Builds the exact 6-token Cohere prompt:
    // [▁, <|startofcontext|>, <|startoftranscript|>, <|pnc|>, <|verbatim|>/<|clean|>, <|lang|>]
    // Rejects unknown languages or invalid transcript_mode fail-closed.
    bool build_prompt_ids(const char *language, int transcript_mode,
                          std::array<uint32_t, 6> &out_ids, std::string &err) const;

    // Detokenizes decoder token IDs to UTF-8 text (skips special tokens, replaces SentencePiece ▁,
    // decodes <0xXX> byte-fallback tokens, and strips a single leading space).
    bool detokenize(const uint32_t *ids, size_t count, std::string &out_text,
                    std::string &err) const;

    uint32_t find_decoder_id(std::string_view piece) const;
    std::string_view decoder_piece(uint32_t id) const;
    bool is_special_token(uint32_t id) const;

    // Maps an alignment_tokenizer / aux_ctc.heads.8 class id in [0, 14964] to its decoder vocab id,
    // or kInvalidTokenId for sparse/unmapped entries.
    uint32_t map_ctc_to_decoder(uint32_t ctc_id) const;
    std::string_view alignment_piece(uint32_t ctc_id) const;

    uint32_t eos_token_id() const { return eos_id_; }
    uint32_t cap_i_decoder_id() const { return cap_i_id_; }
    uint32_t lower_i_decoder_id() const { return lower_i_id_; }
    size_t alignment_mapped_count() const { return alignment_mapped_count_; }
    bool is_supported_language(std::string_view lang) const;

private:
    std::vector<std::string> dec_id_to_piece_;
    std::vector<uint8_t> dec_is_special_;
    std::unordered_map<std::string, uint32_t> dec_piece_to_id_;

    std::array<uint32_t, kAlignmentCtcClasses> ctc_to_dec_{};
    std::vector<std::string> aln_id_to_piece_;
    size_t alignment_mapped_count_ = 0;

    std::unordered_set<std::string> supported_languages_;
    std::string auto_language_ = "unklang";

    uint32_t eos_id_ = kDefaultEosTokenId;
    uint32_t prompt_space_id_ = kInvalidTokenId;
    uint32_t prompt_soc_id_ = kInvalidTokenId;
    uint32_t prompt_sot_id_ = kInvalidTokenId;
    uint32_t prompt_pnc_id_ = kInvalidTokenId;
    uint32_t prompt_verbatim_id_ = kInvalidTokenId;
    uint32_t prompt_clean_id_ = kInvalidTokenId;
    uint32_t cap_i_id_ = kInvalidTokenId;
    uint32_t lower_i_id_ = kInvalidTokenId;
};

} // namespace hm::audio::xdna2
