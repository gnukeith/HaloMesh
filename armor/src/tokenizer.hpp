#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace hm::tok {

class Tokenizer {
public:
    bool load(const std::string &path, std::string &err);
    bool load_json(std::string_view raw, std::string &err);

    // Byte-level BPE encode without adding special tokens (matches tokenizer.json).
    std::vector<int> encode(std::string_view text) const;
    // For a prefix followed by newlines, return its exact shared token count
    // with the complete encoding, excluding any tokens already in out.
    size_t encode_append(std::string_view text, std::vector<int> &out,
                         size_t prefix_bytes = 0) const;

    // Single-token encoding, or -1 when the text is not exactly one token.
    int encode_single(std::string_view text) const;

    // Exact added-token id (e.g. <|im_start|>), or -1.
    int added_id(std::string_view content) const;

    // Escapes special tokens in caller text with a zero-width space after the first
    // character, matching the reference prompt's plain().
    std::string plain(std::string_view text) const;

private:
    static constexpr int kNoMerge = std::numeric_limits<int>::max();
    struct Merge {
        uint64_t key = 0;
        int rank = kNoMerge;
        uint32_t result_id = 0;
    };
    struct AddedToken {
        std::string content;
        int id;
    };
    static uint64_t pair_key(uint32_t a, uint32_t b) {
        return (uint64_t(a) << 32) | uint64_t(b);
    }
    size_t merge_slot(uint64_t key) const;
    void encode_piece(std::string_view piece, std::vector<int> &out) const;
    static bool is_letter(uint32_t c);
    static bool is_number(uint32_t c);
    static bool is_space(uint32_t c);

    std::unordered_map<std::string, int> vocab_;
    std::vector<Merge> merges_;
    std::unordered_map<std::string, int> added_;
    std::vector<AddedToken> added_sorted_;
    std::vector<size_t> added_starts_[256];
    std::vector<std::string> specials_;
    uint32_t byte_symbol_id_[256]{};
    std::string byte_symbol_utf8_[256];
};

} // namespace hm::tok
