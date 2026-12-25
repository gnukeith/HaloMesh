#include "tokenizer.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace hm::ocr {

namespace {

constexpr size_t kMaxTokenizerBytes = 64u * 1024u * 1024u;
constexpr std::string_view kSpSpace = "\xe2\x96\x81"; // U+2581 LOWER ONE EIGHTH BLOCK

// Fast streaming JSON scanner tailored for large tokenizer.json (11+ MiB) without building
// hundreds of thousands of heap DOM nodes.
class JsonStream {
public:
    explicit JsonStream(std::string_view s) : s_(s) {}

    void skip_ws() {
        while (p_ < s_.size() &&
               (s_[p_] == ' ' || s_[p_] == '\n' || s_[p_] == '\r' || s_[p_] == '\t')) {
            ++p_;
        }
    }

    char peek() {
        skip_ws();
        return p_ < s_.size() ? s_[p_] : '\0';
    }

    bool consume(char c) {
        skip_ws();
        if (p_ < s_.size() && s_[p_] == c) {
            ++p_;
            return true;
        }
        return false;
    }

    void expect(char c) {
        if (!consume(c)) fail("unexpected character");
    }

    static void append_utf8(std::string &out, uint32_t cp) {
        if (cp <= 0x7fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7ffu) {
            out.push_back(static_cast<char>(0xc0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
        } else if (cp <= 0xffffu) {
            out.push_back(static_cast<char>(0xe0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
        } else {
            out.push_back(static_cast<char>(0xf0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
        }
    }

    uint32_t hex4() {
        if (p_ + 4 > s_.size()) fail("truncated unicode escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[p_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else fail("invalid hex escape");
        }
        return v;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (p_ < s_.size()) {
            unsigned char c = static_cast<unsigned char>(s_[p_++]);
            if (c == '"') return out;
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                continue;
            }
            if (p_ >= s_.size()) fail("truncated escape");
            char e = s_[p_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xd800u && cp <= 0xdbffu) {
                        if (p_ + 2 > s_.size() || s_[p_] != '\\' || s_[p_ + 1] != 'u') {
                            fail("bad surrogate pair");
                        }
                        p_ += 2;
                        uint32_t lo = hex4();
                        if (lo < 0xdc00u || lo > 0xdfffu) fail("bad low surrogate");
                        cp = 0x10000u + ((cp - 0xd800u) << 10) + (lo - 0xdc00u);
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: fail("invalid escape");
            }
        }
        fail("unterminated string");
    }

    int64_t parse_int() {
        skip_ws();
        size_t start = p_;
        if (p_ < s_.size() && s_[p_] == '-') ++p_;
        while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
        if (p_ == start) fail("expected integer");
        int64_t v = 0;
        auto res = std::from_chars(s_.data() + start, s_.data() + p_, v);
        if (res.ec != std::errc{} || res.ptr != s_.data() + p_) fail("bad integer");
        return v;
    }

    bool parse_bool() {
        skip_ws();
        if (s_.substr(p_, 4) == "true") {
            p_ += 4;
            return true;
        }
        if (s_.substr(p_, 5) == "false") {
            p_ += 5;
            return false;
        }
        fail("expected boolean");
    }

    void skip_value(int depth = 0) {
        if (depth > 128) fail("nesting too deep");
        char c = peek();
        if (c == '"') {
            (void)parse_string();
            return;
        }
        if (c == '{') {
            ++p_;
            if (consume('}')) return;
            for (;;) {
                (void)parse_string();
                expect(':');
                skip_value(depth + 1);
                if (consume('}')) return;
                expect(',');
            }
        }
        if (c == '[') {
            ++p_;
            if (consume(']')) return;
            for (;;) {
                skip_value(depth + 1);
                if (consume(']')) return;
                expect(',');
            }
        }
        if (s_.substr(p_, 4) == "true") { p_ += 4; return; }
        if (s_.substr(p_, 5) == "false") { p_ += 5; return; }
        if (s_.substr(p_, 4) == "null") { p_ += 4; return; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            if (s_[p_] == '-') ++p_;
            while (p_ < s_.size() &&
                   ((s_[p_] >= '0' && s_[p_] <= '9') || s_[p_] == '.' || s_[p_] == 'e' ||
                    s_[p_] == 'E' || s_[p_] == '+' || s_[p_] == '-')) {
                ++p_;
            }
            return;
        }
        fail("unexpected JSON value");
    }

private:
    [[noreturn]] void fail(const char *msg) const {
        throw std::runtime_error(std::string("tokenizer JSON error at ") + std::to_string(p_) +
                                 ": " + msg);
    }
    std::string_view s_;
    size_t p_ = 0;
};

size_t utf8_char_len(unsigned char lead) {
    if (lead < 0x80u) return 1;
    if ((lead >> 5) == 0x6u) return 2;
    if ((lead >> 4) == 0xeu) return 3;
    if ((lead >> 3) == 0x1eu) return 4;
    return 1;
}

bool parse_byte_token(std::string_view piece, uint8_t &out_byte) {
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
    out_byte = static_cast<uint8_t>((hi << 4) | lo);
    return true;
}

void append_html_escaped(std::string &out, std::string_view text) {
    for (char c : text) {
        switch (c) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"': out += "&quot;"; break;
            default: out.push_back(c); break;
        }
    }
}

} // namespace

const char *Tokenizer::task_prompt_text(hm_ocr_task_t task) {
    switch (task) {
        case HM_OCR_TASK_OCR: return "OCR:";
        case HM_OCR_TASK_TABLE: return "Table Recognition:";
        case HM_OCR_TASK_FORMULA: return "Formula Recognition:";
        case HM_OCR_TASK_CHART: return "Chart Recognition:";
        case HM_OCR_TASK_SPOTTING: return "Spotting:";
        case HM_OCR_TASK_SEAL: return "Seal Recognition:";
    }
    return nullptr;
}

bool Tokenizer::task_preserves_special_tokens(hm_ocr_task_t task) {
    return task == HM_OCR_TASK_TABLE || task == HM_OCR_TASK_SPOTTING;
}

hm_ocr_status_t Tokenizer::load(const std::string &path, std::string &err) {
    loaded_ = false;
    vocab_.clear();
    merges_.clear();
    id_to_piece_.clear();
    id_is_special_.clear();
    for (auto &b : added_by_first_) b.clear();
    byte_fallback_id_.fill(-1);
    special_ = OtslTokenIds{};

    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open tokenizer: " + path + ": " + std::strerror(errno);
        return HM_OCR_ERR_IO;
    }
    struct stat sb {};
    if (::fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode) || sb.st_size <= 0 ||
        static_cast<size_t>(sb.st_size) > kMaxTokenizerBytes) {
        ::close(fd);
        err = "invalid tokenizer file size: " + path;
        return HM_OCR_ERR_MODEL;
    }
    std::string raw(static_cast<size_t>(sb.st_size), '\0');
    size_t got = 0;
    while (got < raw.size()) {
        ssize_t r = ::pread(fd, raw.data() + got, raw.size() - got, static_cast<off_t>(got));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            ::close(fd);
            err = "short read on tokenizer: " + path;
            return HM_OCR_ERR_IO;
        }
        got += static_cast<size_t>(r);
    }
    ::close(fd);

    std::vector<AddedEntry> added_all;
    std::vector<std::pair<std::string, std::string>> merge_pairs;
    bool saw_bpe = false;

    try {
        JsonStream js(raw);
        js.expect('{');
        if (!js.consume('}')) {
            for (;;) {
                std::string top_key = js.parse_string();
                js.expect(':');
                if (top_key == "added_tokens") {
                    js.expect('[');
                    if (!js.consume(']')) {
                        for (;;) {
                            js.expect('{');
                            AddedEntry e;
                            if (!js.consume('}')) {
                                for (;;) {
                                    std::string k = js.parse_string();
                                    js.expect(':');
                                    if (k == "id") e.id = static_cast<int32_t>(js.parse_int());
                                    else if (k == "content") e.content = js.parse_string();
                                    else if (k == "special") e.special = js.parse_bool();
                                    else js.skip_value();
                                    if (js.consume('}')) break;
                                    js.expect(',');
                                }
                            }
                            if (e.id >= 0 && !e.content.empty()) added_all.push_back(std::move(e));
                            if (js.consume(']')) break;
                            js.expect(',');
                        }
                    }
                } else if (top_key == "model") {
                    js.expect('{');
                    if (!js.consume('}')) {
                        for (;;) {
                            std::string mk = js.parse_string();
                            js.expect(':');
                            if (mk == "type") {
                                std::string t = js.parse_string();
                                if (t != "BPE") {
                                    err = "tokenizer model.type must be BPE, got " + t;
                                    return HM_OCR_ERR_MODEL;
                                }
                                saw_bpe = true;
                            } else if (mk == "vocab") {
                                js.expect('{');
                                vocab_.reserve(131072);
                                if (!js.consume('}')) {
                                    for (;;) {
                                        std::string piece = js.parse_string();
                                        js.expect(':');
                                        int32_t id = static_cast<int32_t>(js.parse_int());
                                        if (id < 0) {
                                            err = "negative vocab ID";
                                            return HM_OCR_ERR_MODEL;
                                        }
                                        if (static_cast<size_t>(id) >= id_to_piece_.size()) {
                                            id_to_piece_.resize(static_cast<size_t>(id) + 1);
                                            id_is_special_.resize(static_cast<size_t>(id) + 1, 0);
                                        }
                                        id_to_piece_[static_cast<size_t>(id)] = piece;
                                        vocab_.emplace(std::move(piece), id);
                                        if (js.consume('}')) break;
                                        js.expect(',');
                                    }
                                }
                            } else if (mk == "merges") {
                                js.expect('[');
                                merge_pairs.reserve(200000);
                                if (!js.consume(']')) {
                                    for (;;) {
                                        if (js.peek() == '[') {
                                            js.expect('[');
                                            std::string a = js.parse_string();
                                            js.expect(',');
                                            std::string b = js.parse_string();
                                            js.expect(']');
                                            merge_pairs.emplace_back(std::move(a), std::move(b));
                                        } else {
                                            std::string s = js.parse_string();
                                            size_t sp = s.find(' ');
                                            if (sp != std::string::npos) {
                                                merge_pairs.emplace_back(s.substr(0, sp),
                                                                         s.substr(sp + 1));
                                            }
                                        }
                                        if (js.consume(']')) break;
                                        js.expect(',');
                                    }
                                }
                            } else {
                                js.skip_value();
                            }
                            if (js.consume('}')) break;
                            js.expect(',');
                        }
                    }
                } else {
                    js.skip_value();
                }
                if (js.consume('}')) break;
                js.expect(',');
            }
        }
    } catch (const std::exception &e) {
        err = e.what();
        return HM_OCR_ERR_MODEL;
    }

    if (!saw_bpe || vocab_.empty()) {
        err = "tokenizer missing BPE model or vocab";
        return HM_OCR_ERR_MODEL;
    }

    // Register added_tokens into id_to_piece_, special mask, vocab fallback, and first-byte buckets.
    for (const auto &a : added_all) {
        if (static_cast<size_t>(a.id) >= id_to_piece_.size()) {
            id_to_piece_.resize(static_cast<size_t>(a.id) + 1);
            id_is_special_.resize(static_cast<size_t>(a.id) + 1, 0);
        }
        id_to_piece_[static_cast<size_t>(a.id)] = a.content;
        if (a.special) id_is_special_[static_cast<size_t>(a.id)] = 1;
        vocab_.emplace(a.content, a.id);
        const unsigned char fb = static_cast<unsigned char>(a.content[0]);
        added_by_first_[fb].push_back(a);
    }
    for (auto &bucket : added_by_first_) {
        std::sort(bucket.begin(), bucket.end(), [](const AddedEntry &x, const AddedEntry &y) {
            return x.content.size() > y.content.size();
        });
    }

    // Build BPE merge lookup table (pair of IDs -> (rank, merged ID)).
    merges_.reserve(merge_pairs.size() * 2 + 1);
    for (size_t rank = 0; rank < merge_pairs.size(); ++rank) {
        auto ia = vocab_.find(merge_pairs[rank].first);
        auto ib = vocab_.find(merge_pairs[rank].second);
        if (ia == vocab_.end() || ib == vocab_.end()) continue;
        std::string merged = merge_pairs[rank].first + merge_pairs[rank].second;
        auto ir = vocab_.find(merged);
        if (ir == vocab_.end()) continue;
        merges_.emplace(pair_key(ia->second, ib->second),
                        Merge{static_cast<uint32_t>(rank), ir->second});
    }

    // Cache byte-fallback IDs (<0x00>..<0xFF>) and special/OTSL token IDs.
    char hex_tok[8];
    for (int b = 0; b < 256; ++b) {
        std::snprintf(hex_tok, sizeof(hex_tok), "<0x%02X>", b);
        auto it = vocab_.find(hex_tok);
        byte_fallback_id_[static_cast<size_t>(b)] = (it != vocab_.end()) ? it->second : -1;
    }

    auto find_or = [&](std::string_view k, int32_t def) -> int32_t {
        auto it = vocab_.find(std::string(k));
        return it == vocab_.end() ? def : it->second;
    };
    unk_id_ = find_or("<unk>", 0);
    special_.eos = find_or("</s>", 2);
    special_.end_of_sentence = find_or("<|end_of_sentence|>", 100272);
    special_.begin_of_sentence = find_or("<|begin_of_sentence|>", 100273);
    special_.image_placeholder = find_or("<|IMAGE_PLACEHOLDER|>", 100295);
    special_.image_start = find_or("<|IMAGE_START|>", 101305);
    special_.image_end = find_or("<|IMAGE_END|>", 101306);
    special_.ecel = find_or("<ecel>", -1);
    special_.fcel = find_or("<fcel>", -1);
    special_.xcel = find_or("<xcel>", -1);
    special_.lcel = find_or("<lcel>", -1);
    special_.ucel = find_or("<ucel>", -1);
    special_.nl = find_or("<nl>", -1);

    loaded_ = true;
    return HM_OCR_OK;
}

int32_t Tokenizer::token_id(std::string_view piece) const {
    auto it = vocab_.find(std::string(piece));
    return it == vocab_.end() ? -1 : it->second;
}

bool Tokenizer::is_special(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_is_special_.size()) return false;
    return id_is_special_[static_cast<size_t>(id)] != 0;
}

bool Tokenizer::is_eos(int32_t id) const {
    return id == special_.eos || id == special_.end_of_sentence;
}

void Tokenizer::encode_segment(std::string_view norm_seg, std::vector<int32_t> &out) const {
    if (norm_seg.empty()) return;
    std::vector<int32_t> syms;
    syms.reserve(norm_seg.size());

    for (size_t i = 0; i < norm_seg.size();) {
        size_t len = utf8_char_len(static_cast<unsigned char>(norm_seg[i]));
        if (i + len > norm_seg.size()) len = 1;
        std::string piece(norm_seg.substr(i, len));
        auto it = vocab_.find(piece);
        if (it != vocab_.end()) {
            syms.push_back(it->second);
        } else {
            for (size_t k = 0; k < len; ++k) {
                const unsigned char b = static_cast<unsigned char>(norm_seg[i + k]);
                const int32_t bid = byte_fallback_id_[b];
                syms.push_back(bid >= 0 ? bid : unk_id_);
            }
        }
        i += len;
    }

    while (syms.size() >= 2) {
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        size_t best_idx = 0;
        int32_t best_res = -1;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            auto it = merges_.find(pair_key(syms[i], syms[i + 1]));
            if (it != merges_.end() && it->second.rank < best_rank) {
                best_rank = it->second.rank;
                best_idx = i;
                best_res = it->second.result_id;
            }
        }
        if (best_res < 0) break;
        syms[best_idx] = best_res;
        syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_idx + 1));
    }

    out.insert(out.end(), syms.begin(), syms.end());
}

std::vector<int32_t> Tokenizer::encode(std::string_view text) const {
    std::vector<int32_t> out;
    if (!loaded_ || text.empty()) return out;

    // Normalizer: Replace(" " -> "▁")
    std::string norm;
    norm.reserve(text.size() + text.size() / 4);
    for (char c : text) {
        if (c == ' ') norm.append(kSpSpace);
        else norm.push_back(c);
    }

    size_t i = 0;
    size_t seg_start = 0;
    while (i < norm.size()) {
        const auto &bucket = added_by_first_[static_cast<unsigned char>(norm[i])];
        const AddedEntry *hit = nullptr;
        for (const auto &entry : bucket) {
            if (i + entry.content.size() <= norm.size() &&
                norm.compare(i, entry.content.size(), entry.content) == 0) {
                hit = &entry;
                break;
            }
        }
        if (hit) {
            if (i > seg_start) {
                encode_segment(std::string_view(norm).substr(seg_start, i - seg_start), out);
            }
            out.push_back(hit->id);
            i += hit->content.size();
            seg_start = i;
        } else {
            ++i;
        }
    }
    if (seg_start < norm.size()) {
        encode_segment(std::string_view(norm).substr(seg_start), out);
    }
    return out;
}

namespace {
// Match HuggingFace SentencePiece ByteFallback decoder: valid UTF-8 sequences
// built from consecutive <0xXX> tokens pass through verbatim; lone or invalid
// bytes emit U+FFFD (EF BF BD) instead of raw invalid UTF-8.
void flush_byte_fallback(std::string &byte_buf, std::string &out) {
    if (byte_buf.empty()) return;
    size_t i = 0;
    const size_t n = byte_buf.size();
    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(byte_buf[i]);
        if (b0 < 0x80u) {
            out.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }
        size_t need = 0;
        uint32_t cp = 0;
        uint32_t min_cp = 0;
        if ((b0 & 0xE0u) == 0xC0u) {
            need = 2; cp = b0 & 0x1Fu; min_cp = 0x80u;
        } else if ((b0 & 0xF0u) == 0xE0u) {
            need = 3; cp = b0 & 0x0Fu; min_cp = 0x800u;
        } else if ((b0 & 0xF8u) == 0xF0u) {
            need = 4; cp = b0 & 0x07u; min_cp = 0x10000u;
        }
        bool ok = (need >= 2 && i + need <= n);
        for (size_t k = 1; ok && k < need; ++k) {
            const uint8_t bk = static_cast<uint8_t>(byte_buf[i + k]);
            if ((bk & 0xC0u) != 0x80u) ok = false;
            else cp = (cp << 6) | (bk & 0x3Fu);
        }
        if (ok && cp >= min_cp && cp <= 0x10FFFFu && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
            out.append(byte_buf, i, need);
            i += need;
        } else {
            out.append("\xEF\xBF\xBD", 3);
            ++i;
        }
    }
    byte_buf.clear();
}
} // namespace

std::string Tokenizer::decode(const std::vector<int32_t> &ids, bool skip_special_tokens) const {
    std::string out;
    if (!loaded_) return out;
    std::string byte_buf;

    for (int32_t id : ids) {
        if (id < 0 || static_cast<size_t>(id) >= id_to_piece_.size()) continue;
        if (skip_special_tokens && is_special(id)) continue;
        const std::string &piece = id_to_piece_[static_cast<size_t>(id)];
        if (piece.empty()) continue;

        // ByteFallback decoder: "<0xXX>" -> UTF-8 validated bytes (U+FFFD on invalid).
        uint8_t raw_byte = 0;
        if (parse_byte_token(piece, raw_byte)) {
            byte_buf.push_back(static_cast<char>(raw_byte));
            continue;
        }
        flush_byte_fallback(byte_buf, out);

        // Replace("▁" -> " ") + Fuse.
        size_t pos = 0;
        while (pos < piece.size()) {
            size_t hit = piece.find(kSpSpace, pos);
            if (hit == std::string::npos) {
                out.append(piece, pos, piece.size() - pos);
                break;
            }
            out.append(piece, pos, hit - pos);
            out.push_back(' ');
            pos = hit + kSpSpace.size();
        }
    }
    flush_byte_fallback(byte_buf, out);
    return out;
}

hm_ocr_status_t Tokenizer::build_task_prompt(hm_ocr_task_t task, uint32_t num_visual_tokens,
                                             std::vector<int32_t> &out_ids,
                                             std::string &err) const {
    if (!loaded_) {
        err = "tokenizer not loaded";
        return HM_OCR_ERR_MODEL;
    }
    const char *prompt = task_prompt_text(task);
    if (!prompt) {
        err = "invalid OCR task enum";
        return HM_OCR_ERR_INVALID;
    }
    if (num_visual_tokens == 0) {
        err = "num_visual_tokens must be positive";
        return HM_OCR_ERR_INVALID;
    }

    const std::vector<int32_t> prefix = encode("<|begin_of_sentence|>User: <|IMAGE_START|>");
    const std::string suffix_str = std::string("<|IMAGE_END|>") + prompt + "\nAssistant:\n";
    const std::vector<int32_t> suffix = encode(suffix_str);

    out_ids.clear();
    out_ids.reserve(prefix.size() + num_visual_tokens + suffix.size());
    out_ids.insert(out_ids.end(), prefix.begin(), prefix.end());
    out_ids.insert(out_ids.end(), num_visual_tokens, special_.image_placeholder);
    out_ids.insert(out_ids.end(), suffix.begin(), suffix.end());
    return HM_OCR_OK;
}

std::string convert_otsl_to_html(std::string_view otsl) {
    // Parse OTSL token stream into a 2D grid of cell tags + payload text.
    enum class Tag { None, Fcel, Ecel, Lcel, Ucel, Xcel };
    struct Cell {
        Tag tag = Tag::None;
        std::string text;
    };

    std::vector<std::vector<Cell>> grid;
    std::vector<Cell> cur_row;

    size_t pos = 0;
    auto starts_with_at = [&](size_t p, std::string_view tok) {
        return p + tok.size() <= otsl.size() && otsl.substr(p, tok.size()) == tok;
    };

    while (pos < otsl.size()) {
        if (starts_with_at(pos, "<nl>")) {
            if (!cur_row.empty()) {
                grid.push_back(std::move(cur_row));
                cur_row.clear();
            }
            pos += 4;
            continue;
        }
        Tag tag = Tag::None;
        size_t adv = 0;
        if (starts_with_at(pos, "<fcel>")) { tag = Tag::Fcel; adv = 6; }
        else if (starts_with_at(pos, "<ecel>")) { tag = Tag::Ecel; adv = 6; }
        else if (starts_with_at(pos, "<lcel>")) { tag = Tag::Lcel; adv = 6; }
        else if (starts_with_at(pos, "<ucel>")) { tag = Tag::Ucel; adv = 6; }
        else if (starts_with_at(pos, "<xcel>")) { tag = Tag::Xcel; adv = 6; }

        if (tag != Tag::None) {
            pos += adv;
            size_t next = pos;
            while (next < otsl.size()) {
                if (starts_with_at(next, "<fcel>") || starts_with_at(next, "<ecel>") ||
                    starts_with_at(next, "<lcel>") || starts_with_at(next, "<ucel>") ||
                    starts_with_at(next, "<xcel>") || starts_with_at(next, "<nl>")) {
                    break;
                }
                ++next;
            }
            Cell c;
            c.tag = tag;
            if (tag == Tag::Fcel) c.text = std::string(otsl.substr(pos, next - pos));
            cur_row.push_back(std::move(c));
            pos = next;
        } else {
            // Leading text before any tag: treat as a single cell text or advance safely.
            ++pos;
        }
    }
    if (!cur_row.empty()) grid.push_back(std::move(cur_row));
    if (grid.empty()) return std::string(otsl);

    size_t max_cols = 0;
    for (const auto &r : grid) max_cols = std::max(max_cols, r.size());
    for (auto &r : grid) {
        while (r.size() < max_cols) r.push_back(Cell{Tag::Ecel, ""});
    }

    const size_t nrows = grid.size();
    std::string html = "<table>";
    for (size_t r = 0; r < nrows; ++r) {
        html += "<tr>";
        for (size_t c = 0; c < max_cols; ++c) {
            const Cell &cell = grid[r][c];
            if (cell.tag == Tag::Lcel || cell.tag == Tag::Ucel || cell.tag == Tag::Xcel) {
                continue;
            }
            size_t colspan = 1;
            while (c + colspan < max_cols && grid[r][c + colspan].tag == Tag::Lcel) {
                ++colspan;
            }
            size_t rowspan = 1;
            while (r + rowspan < nrows && grid[r + rowspan][c].tag == Tag::Ucel) {
                ++rowspan;
            }
            html += "<td";
            if (colspan > 1) html += " colspan=\"" + std::to_string(colspan) + "\"";
            if (rowspan > 1) html += " rowspan=\"" + std::to_string(rowspan) + "\"";
            html += ">";
            append_html_escaped(html, cell.text);
            html += "</td>";
        }
        html += "</tr>";
    }
    html += "</table>";
    return html;
}

bool truncate_repetitive_tokens(std::vector<int32_t> &tokens, uint32_t max_ngram,
                                uint32_t min_repeats) {
    if (tokens.size() < min_repeats || max_ngram == 0 || min_repeats < 2) return false;
    const size_t n = tokens.size();
    const size_t lim = std::min<size_t>(max_ngram, n / min_repeats);
    for (size_t k = 1; k <= lim; ++k) {
        size_t reps = 1;
        while ((reps + 1) * k <= n) {
            bool eq = true;
            const size_t a = n - (reps + 1) * k;
            const size_t b = n - k;
            for (size_t j = 0; j < k; ++j) {
                if (tokens[a + j] != tokens[b + j]) {
                    eq = false;
                    break;
                }
            }
            if (!eq) break;
            ++reps;
        }
        if (reps >= min_repeats) {
            // Retain exactly one occurrence of the repeating n-gram.
            tokens.resize(n - (reps - 1) * k);
            return true;
        }
    }
    return false;
}

} // namespace hm::ocr
