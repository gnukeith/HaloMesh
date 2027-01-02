#pragma once

#include "halomesh_ocr.h"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace hm::ocr {

struct OtslTokenIds {
    int32_t ecel = -1; // <ecel> 101308
    int32_t fcel = -1; // <fcel> 101309
    int32_t xcel = -1; // <xcel> 101310
    int32_t lcel = -1; // <lcel> 101311
    int32_t ucel = -1; // <ucel> 101312
    int32_t nl = -1;   // <nl>   101313
    int32_t eos = 2;   // </s>
    int32_t end_of_sentence = 100272;
    int32_t begin_of_sentence = 100273;
    int32_t image_placeholder = 100295;
    int32_t image_start = 101305;
    int32_t image_end = 101306;
};

class Tokenizer {
public:
    Tokenizer() = default;

    // Loads SentencePiece-style BPE directly from tokenizer.json (no Python).
    hm_ocr_status_t load(const std::string &path, std::string &err);
    bool is_loaded() const { return loaded_; }

    // Encodes text with exact Replace(" " -> "▁") normalizer, longest-match added_tokens,
    // UTF-8 byte_fallback (<0xXX>), and BPE merges.
    std::vector<int32_t> encode(std::string_view text) const;

    // Decodes token IDs with Replace("▁" -> " ") + ByteFallback + Fuse.
    // For HM_OCR_TASK_TABLE and HM_OCR_TASK_SPOTTING, callers must pass skip_special_tokens=false.
    std::string decode(const std::vector<int32_t> &ids, bool skip_special_tokens) const;

    // Builds exact PaddleOCR-VL-1.8 chat template prompt with `num_visual_tokens` placeholders.
    hm_ocr_status_t build_task_prompt(hm_ocr_task_t task, uint32_t num_visual_tokens,
                                      std::vector<int32_t> &out_ids, std::string &err) const;

    int32_t token_id(std::string_view piece) const;
    bool is_special(int32_t id) const;
    bool is_eos(int32_t id) const;
    const OtslTokenIds &special_ids() const { return special_; }
    size_t vocab_count() const { return id_to_piece_.size(); }
    size_t merge_count() const { return merges_.size(); }

    static const char *task_prompt_text(hm_ocr_task_t task);
    static bool task_preserves_special_tokens(hm_ocr_task_t task);

private:
    struct Merge {
        uint32_t rank = 0;
        int32_t result_id = -1;
    };
    struct AddedEntry {
        std::string content;
        int32_t id = -1;
        bool special = false;
    };

    static uint64_t pair_key(int32_t a, int32_t b) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(b));
    }

    void encode_segment(std::string_view norm_seg, std::vector<int32_t> &out) const;

    bool loaded_ = false;
    int32_t unk_id_ = 0;
    std::array<int32_t, 256> byte_fallback_id_{};
    std::unordered_map<std::string, int32_t> vocab_;
    std::unordered_map<uint64_t, Merge> merges_;
    std::vector<std::string> id_to_piece_;
    std::vector<uint8_t> id_is_special_;
    // Indexed by first byte for O(1) added-token lookup (longest first within each bucket).
    std::array<std::vector<AddedEntry>, 256> added_by_first_;
    OtslTokenIds special_;
};

// Converts PaddleOCR-VL OTSL markup (<fcel>/<ecel>/<lcel>/<ucel>/<xcel>/<nl>) to safe HTML.
std::string convert_otsl_to_html(std::string_view otsl);

// Truncates trailing runaway n-gram repetition loops on token IDs; returns true if truncated.
bool truncate_repetitive_tokens(std::vector<int32_t> &tokens, uint32_t max_ngram = 32,
                                uint32_t min_repeats = 10);

} // namespace hm::ocr
