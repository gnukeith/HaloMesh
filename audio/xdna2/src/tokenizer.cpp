#include "tokenizer.hpp"
#include "halomesh_audio.h"
#include "halomesh_json.hpp"

#include <fcntl.h>
#include <unistd.h>

namespace hm::audio::xdna2 {

namespace {

bool read_file_bounded(const std::string &path, size_t max_bytes, std::string &out,
                       std::string &err) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open tokenizer file: " + path;
        return false;
    }
    out.clear();
    char buf[65536];
    for (;;) {
        const ssize_t r = ::read(fd, buf, sizeof(buf));
        if (r == 0) break;
        if (r < 0) {
            ::close(fd);
            err = "read failed: " + path;
            return false;
        }
        if (out.size() + size_t(r) > max_bytes) {
            ::close(fd);
            err = "tokenizer file exceeds size cap: " + path;
            return false;
        }
        out.append(buf, size_t(r));
    }
    ::close(fd);
    return true;
}

bool parse_byte_fallback_token(std::string_view piece, uint8_t &out_byte) {
    // SentencePiece byte-fallback tokens have exact 6-byte form "<0xXX>".
    if (piece.size() != 6 || piece[0] != '<' || piece[1] != '0' || piece[2] != 'x' ||
        piece[5] != '>') {
        return false;
    }
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        return -1;
    };
    const int hi = hex(piece[3]);
    const int lo = hex(piece[4]);
    if (hi < 0 || lo < 0) return false;
    out_byte = uint8_t((hi << 4) | lo);
    return true;
}

} // namespace

bool CohereTokenizer::load(const std::string &model_dir, std::string &err) {
    dec_id_to_piece_.assign(kDecoderVocabSize, {});
    dec_is_special_.assign(kDecoderVocabSize, 0);
    dec_piece_to_id_.clear();
    dec_piece_to_id_.reserve(kDecoderVocabSize);
    ctc_to_dec_.fill(kInvalidTokenId);
    aln_id_to_piece_.assign(kAlignmentCtcClasses, {});
    alignment_mapped_count_ = 0;
    supported_languages_.clear();

    // 1. Parse processor_config.json for exact supported language allowlist & auto token.
    {
        std::string raw;
        if (!read_file_bounded(model_dir + "/processor_config.json", 4ull * 1024 * 1024, raw, err))
            return false;
        try {
            const hm::json::Value root = hm::json::parse(raw);
            const hm::json::Value &slots = root.at("prompt_slots");
            const hm::json::Value &lang_slot = slots.at("language");
            const hm::json::Value &vals = lang_slot.at("values");
            if (vals.kind != hm::json::Value::Kind::Array || vals.array.empty()) {
                err = "processor_config.json language values list is empty";
                return false;
            }
            for (const auto &v : vals.array) supported_languages_.emplace(v.string());
            auto_language_ = std::string(lang_slot.at("auto").string());
        } catch (const std::exception &e) {
            err = std::string("processor_config.json: ") + e.what();
            return false;
        }
    }

    // 2. Parse decoder tokenizer.json (16,384 tokens + 255 added special tokens).
    {
        std::string raw;
        if (!read_file_bounded(model_dir + "/tokenizer.json", 32ull * 1024 * 1024, raw, err))
            return false;
        try {
            const hm::json::Value root = hm::json::parse(raw);
            const hm::json::Value &vocab = root.at("model").at("vocab");
            if (vocab.kind != hm::json::Value::Kind::Object ||
                vocab.object_keys.size() != kDecoderVocabSize) {
                err = "decoder tokenizer vocab size mismatch (expected 16384)";
                return false;
            }
            for (size_t i = 0; i < vocab.object_keys.size(); ++i) {
                const int64_t id = vocab.object_values[i].integer();
                if (id < 0 || id >= int64_t(kDecoderVocabSize)) {
                    err = "decoder token id out of range";
                    return false;
                }
                dec_id_to_piece_[size_t(id)] = vocab.object_keys[i];
                dec_piece_to_id_.emplace(vocab.object_keys[i], uint32_t(id));
            }
            if (const hm::json::Value *added = root.find("added_tokens")) {
                if (added->kind != hm::json::Value::Kind::Array) {
                    err = "tokenizer.json added_tokens is not an array";
                    return false;
                }
                for (const auto &entry : added->array) {
                    const int64_t id = entry.at("id").integer();
                    const hm::json::Value &sp = entry.at("special");
                    if (id >= 0 && id < int64_t(kDecoderVocabSize) &&
                        sp.kind == hm::json::Value::Kind::Bool && sp.boolean) {
                        dec_is_special_[size_t(id)] = 1;
                    }
                }
            }
        } catch (const std::exception &e) {
            err = std::string("tokenizer.json: ") + e.what();
            return false;
        }
    }

    prompt_space_id_ = find_decoder_id("\xe2\x96\x81");
    prompt_soc_id_ = find_decoder_id("<|startofcontext|>");
    prompt_sot_id_ = find_decoder_id("<|startoftranscript|>");
    prompt_pnc_id_ = find_decoder_id("<|pnc|>");
    prompt_verbatim_id_ = find_decoder_id("<|verbatim|>");
    prompt_clean_id_ = find_decoder_id("<|clean|>");
    eos_id_ = find_decoder_id("<|endoftext|>");
    cap_i_id_ = find_decoder_id("\xe2\x96\x81" "I");
    lower_i_id_ = find_decoder_id("\xe2\x96\x81" "i");

    if (prompt_space_id_ == kInvalidTokenId || prompt_soc_id_ == kInvalidTokenId ||
        prompt_sot_id_ == kInvalidTokenId || prompt_pnc_id_ == kInvalidTokenId ||
        prompt_verbatim_id_ == kInvalidTokenId || prompt_clean_id_ == kInvalidTokenId ||
        eos_id_ == kInvalidTokenId) {
        err = "tokenizer.json missing required Cohere ASR prompt/EOS tokens";
        return false;
    }

    // 3. Parse alignment_tokenizer/tokenizer.json and build exact ctc_to_dec[14965] LUT.
    {
        std::string raw;
        if (!read_file_bounded(model_dir + "/alignment_tokenizer/tokenizer.json",
                               32ull * 1024 * 1024, raw, err))
            return false;
        try {
            const hm::json::Value root = hm::json::parse(raw);
            const hm::json::Value &vocab = root.at("model").at("vocab");
            if (vocab.kind != hm::json::Value::Kind::Object || vocab.object_keys.empty()) {
                err = "alignment_tokenizer vocab is empty";
                return false;
            }
            for (size_t i = 0; i < vocab.object_keys.size(); ++i) {
                const int64_t aid = vocab.object_values[i].integer();
                if (aid < 0 || aid >= int64_t(kAlignmentCtcClasses)) {
                    err = "alignment token id out of [0, 14964] range";
                    return false;
                }
                const std::string &piece = vocab.object_keys[i];
                aln_id_to_piece_[size_t(aid)] = piece;
                const uint32_t did = find_decoder_id(piece);
                if (did == kInvalidTokenId) {
                    err = "alignment token missing from decoder vocab: " + piece;
                    return false;
                }
                ctc_to_dec_[size_t(aid)] = did;
                ++alignment_mapped_count_;
            }
        } catch (const std::exception &e) {
            err = std::string("alignment_tokenizer/tokenizer.json: ") + e.what();
            return false;
        }
    }
    return true;
}

bool CohereTokenizer::is_supported_language(std::string_view lang) const {
    return supported_languages_.find(std::string(lang)) != supported_languages_.end();
}

bool CohereTokenizer::build_prompt_ids(const char *language, int transcript_mode,
                                       std::array<uint32_t, 6> &out_ids, std::string &err) const {
    uint32_t mode_id = kInvalidTokenId;
    if (transcript_mode == HM_AUDIO_VERBATIM) {
        mode_id = prompt_verbatim_id_;
    } else if (transcript_mode == HM_AUDIO_CLEAN) {
        mode_id = prompt_clean_id_;
    } else {
        err = "invalid transcript_mode (must be HM_AUDIO_VERBATIM or HM_AUDIO_CLEAN)";
        return false;
    }

    std::string lang_tok;
    if (!language || !*language) {
        lang_tok = "<|" + auto_language_ + "|>";
    } else {
        const std::string_view lv(language);
        if (!is_supported_language(lv)) {
            err = "unsupported language code '" + std::string(lv) + "'";
            return false;
        }
        lang_tok = "<|" + std::string(lv) + "|>";
    }
    const uint32_t lang_id = find_decoder_id(lang_tok);
    if (lang_id == kInvalidTokenId) {
        err = "language token not found in decoder vocab: " + lang_tok;
        return false;
    }

    out_ids = {prompt_space_id_, prompt_soc_id_, prompt_sot_id_, prompt_pnc_id_, mode_id, lang_id};
    return true;
}

bool CohereTokenizer::detokenize(const uint32_t *ids, size_t count, std::string &out_text,
                                 std::string &err) const {
    out_text.clear();
    if (!ids && count > 0) {
        err = "null token id buffer";
        return false;
    }
    std::string raw;
    raw.reserve(count * 4);
    for (size_t i = 0; i < count; ++i) {
        const uint32_t id = ids[i];
        if (id >= dec_id_to_piece_.size()) {
            err = "decoder token id out of range: " + std::to_string(id);
            return false;
        }
        if (id == eos_id_) break;
        if (dec_is_special_[id]) continue;
        const std::string &piece = dec_id_to_piece_[id];
        uint8_t byte_val = 0;
        if (parse_byte_fallback_token(piece, byte_val)) {
            raw.push_back(char(byte_val));
            continue;
        }
        // Replace SentencePiece U+2581 ("▁", 0xE2 0x96 0x81) with ASCII space.
        for (size_t p = 0; p < piece.size();) {
            if (p + 2 < piece.size() && static_cast<unsigned char>(piece[p]) == 0xe2u &&
                static_cast<unsigned char>(piece[p + 1]) == 0x96u &&
                static_cast<unsigned char>(piece[p + 2]) == 0x81u) {
                raw.push_back(' ');
                p += 3;
            } else {
                raw.push_back(piece[p]);
                ++p;
            }
        }
    }
    // Match tokenizer.json decoder Strip(content=" ", start=1, stop=0).
    if (!raw.empty() && raw.front() == ' ') {
        out_text.assign(raw.data() + 1, raw.size() - 1);
    } else {
        out_text = std::move(raw);
    }
    return true;
}

uint32_t CohereTokenizer::find_decoder_id(std::string_view piece) const {
    const auto it = dec_piece_to_id_.find(std::string(piece));
    return (it == dec_piece_to_id_.end()) ? kInvalidTokenId : it->second;
}

std::string_view CohereTokenizer::decoder_piece(uint32_t id) const {
    if (id >= dec_id_to_piece_.size()) return {};
    return dec_id_to_piece_[id];
}

bool CohereTokenizer::is_special_token(uint32_t id) const {
    return id < dec_is_special_.size() && dec_is_special_[id] != 0;
}

uint32_t CohereTokenizer::map_ctc_to_decoder(uint32_t ctc_id) const {
    if (ctc_id >= kAlignmentCtcClasses) return kInvalidTokenId;
    return ctc_to_dec_[ctc_id];
}

std::string_view CohereTokenizer::alignment_piece(uint32_t ctc_id) const {
    if (ctc_id >= aln_id_to_piece_.size()) return {};
    return aln_id_to_piece_[ctc_id];
}

} // namespace hm::audio::xdna2
