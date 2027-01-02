#include "tokenizer.hpp"
#include "json.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <limits>
#include <memory_resource>
#include <sstream>

namespace hm::tok {

namespace {

void append_utf8(std::string &out, uint32_t cp) {
    if (cp <= 0x7f) out.push_back(char(cp));
    else if (cp <= 0x7ff) {
        out.push_back(char(0xc0 | (cp >> 6)));
        out.push_back(char(0x80 | (cp & 0x3f)));
    } else if (cp <= 0xffff) {
        out.push_back(char(0xe0 | (cp >> 12)));
        out.push_back(char(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(char(0x80 | (cp & 0x3f)));
    } else {
        out.push_back(char(0xf0 | (cp >> 18)));
        out.push_back(char(0x80 | ((cp >> 12) & 0x3f)));
        out.push_back(char(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(char(0x80 | (cp & 0x3f)));
    }
}

uint32_t decode_one(std::string_view s, size_t i, size_t &len) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) { len = 1; return c; }
    if ((c >> 5) == 0x6 && i + 1 < s.size()) {
        len = 2;
        return ((c & 0x1f) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3f);
    }
    if ((c >> 4) == 0xe && i + 2 < s.size()) {
        len = 3;
        return ((c & 0x0f) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3f) << 6) |
               (static_cast<unsigned char>(s[i + 2]) & 0x3f);
    }
    if ((c >> 3) == 0x1e && i + 3 < s.size()) {
        len = 4;
        return ((c & 0x07) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3f) << 12) |
               ((static_cast<unsigned char>(s[i + 2]) & 0x3f) << 6) |
               (static_cast<unsigned char>(s[i + 3]) & 0x3f);
    }
    len = 1;
    return 0xfffd;
}

struct Cp {
    uint32_t v;
    size_t byte_off;
};

} // namespace

bool Tokenizer::is_letter(uint32_t c) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return true;
    if (c < 0x80) return false;
    if (is_space(c)) return false;
    // Common non-ASCII letter ranges; other high code points are treated as letters.
    if (c == 0x200b) return false;
    if (c >= 0x00c0 && c <= 0x00ff) return c != 0x00d7 && c != 0x00f7;
    if (c >= 0x0100 && c <= 0x02af) return true;
    if (c >= 0x0370 && c <= 0x052f) return true;
    if (c >= 0x0590 && c <= 0x08ff) return true;
    if (c >= 0x0900 && c <= 0x0dff) return true;
    if (c >= 0x1e00 && c <= 0x1eff) return true;
    if (c >= 0x3040 && c <= 0x30ff) return true;
    if (c >= 0x3400 && c <= 0x9fff) return true;
    if (c >= 0xac00 && c <= 0xd7af) return true;
    if (c >= 0xf900 && c <= 0xfaff) return true;
    if (c >= 0xff21 && c <= 0xff3a) return true;
    if (c >= 0xff41 && c <= 0xff5a) return true;
    return false;
}

bool Tokenizer::is_number(uint32_t c) {
    if (c >= '0' && c <= '9') return true;
    return (c >= 0xff10 && c <= 0xff19);
}

bool Tokenizer::is_space(uint32_t c) {
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v') return true;
    return c == 0x00a0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200a) || c == 0x2028 ||
           c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}

bool Tokenizer::load(const std::string &path, std::string &err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { err = "cannot open tokenizer: " + path; return false; }
    std::ostringstream ss;
    ss << in.rdbuf();
    return load_json(ss.str(), err);
}

bool Tokenizer::load_json(std::string_view raw, std::string &err) {
    vocab_.clear();
    merges_.clear();
    added_.clear();
    added_sorted_.clear();
    specials_.clear();
    for (auto &bucket : added_starts_) bucket.clear();
    json::Value root;
    try {
        root = json::parse(raw);
    } catch (const std::exception &e) {
        err = std::string("bad tokenizer JSON: ") + e.what();
        return false;
    }
    try {
        const json::Value &model = root.at("model");
        if (model.at("type").string() != "BPE") { err = "tokenizer is not BPE"; return false; }
        const json::Value &vocab = model.at("vocab");
        if (vocab.kind != json::Value::Kind::Object) { err = "tokenizer vocab is not an object"; return false; }
        vocab_.reserve(vocab.object.size() * 2);
        for (const auto &kv : vocab.object) vocab_.emplace(kv.first, int(kv.second.integer()));

        const json::Value &merges = model.at("merges");
        if (merges.kind != json::Value::Kind::Array) { err = "tokenizer merges missing"; return false; }
        merges_.reserve(merges.array.size() * 2);
        for (size_t rank = 0; rank < merges.array.size(); ++rank) {
            const json::Value &m = merges.array[rank];
            std::string a, b;
            if (m.kind == json::Value::Kind::Array && m.array.size() == 2) {
                a = std::string(m.array[0].string());
                b = std::string(m.array[1].string());
            } else if (m.kind == json::Value::Kind::String) {
                std::string_view sv = m.string();
                size_t sp = sv.find(' ');
                if (sp == std::string_view::npos) continue;
                a = std::string(sv.substr(0, sp));
                b = std::string(sv.substr(sp + 1));
            } else {
                continue;
            }
            auto ia = vocab_.find(a), ib = vocab_.find(b), ir = vocab_.find(a + b);
            if (ia == vocab_.end() || ib == vocab_.end() || ir == vocab_.end()) continue;
            uint64_t key = pair_key(uint32_t(ia->second), uint32_t(ib->second));
            merges_.emplace(key, Merge{int(rank), uint32_t(ir->second)});
        }

        const json::Value *added = root.find("added_tokens");
        if (added && added->kind == json::Value::Kind::Array) {
            for (const json::Value &a : added->array) {
                std::string content = std::string(a.at("content").string());
                int id = int(a.at("id").integer());
                bool special = a.find("special") && a.find("special")->boolean_value();
                added_.emplace(content, id);
                if (special && content.size() > 1 && content.find("\xe2\x80\x8b") == std::string::npos) {
                    specials_.push_back(content);
                }
                if (content.size() > 1) added_sorted_.push_back({std::move(content), id});
            }
        }
    } catch (const std::exception &e) {
        err = std::string("tokenizer parse failed: ") + e.what();
        return false;
    }
    std::sort(added_sorted_.begin(), added_sorted_.end(),
              [](const AddedToken &x, const AddedToken &y) { return x.content.size() > y.content.size(); });
    for (size_t idx = 0; idx < added_sorted_.size(); ++idx) {
        unsigned char first = static_cast<unsigned char>(added_sorted_[idx].content[0]);
        added_starts_[first].push_back(idx);
    }
    std::sort(specials_.begin(), specials_.end(), [](const std::string &x, const std::string &y) {
        return x.size() != y.size() ? x.size() > y.size() : x < y;
    });
    specials_.erase(std::unique(specials_.begin(), specials_.end()), specials_.end());

    // GPT-2 byte -> unicode symbol table.
    std::vector<int> bs;
    for (int b = 33; b <= 126; ++b) bs.push_back(b);
    for (int b = 161; b <= 172; ++b) bs.push_back(b);
    for (int b = 174; b <= 255; ++b) bs.push_back(b);
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n);
            ++n;
        }
    }
    for (size_t i = 0; i < bs.size(); ++i) {
        std::string sym;
        append_utf8(sym, uint32_t(cs[i]));
        byte_symbol_utf8_[bs[i]] = sym;
        auto it = vocab_.find(sym);
        if (it == vocab_.end()) {
            err = "tokenizer vocab lacks byte symbol for byte " + std::to_string(bs[i]);
            return false;
        }
        byte_symbol_id_[bs[i]] = uint32_t(it->second);
    }
    return true;
}

int Tokenizer::added_id(std::string_view content) const {
    auto it = added_.find(std::string(content));
    return it == added_.end() ? -1 : it->second;
}

int Tokenizer::encode_single(std::string_view text) const {
    auto ids = encode(text);
    return ids.size() == 1 ? ids[0] : -1;
}

std::string Tokenizer::plain(std::string_view text) const {
    std::string out(text);
    bool changed = true;
    while (changed) {
        changed = false;
        for (const std::string &tok : specials_) {
            size_t pos = 0;
            while ((pos = out.find(tok, pos)) != std::string::npos) {
                // Insert after the first character (all special tokens are ASCII-prefixed).
                out.insert(pos + 1, "\xe2\x80\x8b");
                pos += tok.size() + 3;
                changed = true;
            }
        }
    }
    return out;
}

void Tokenizer::encode_piece(std::string_view piece, std::vector<int> &out) const {
    // Compact merges in place, without crossing a pretokenizer boundary.
    const size_t start = out.size();
    for (unsigned char c : piece) out.push_back(int(byte_symbol_id_[c]));
    while (out.size() - start >= 2) {
        int best_rank = std::numeric_limits<int>::max();
        int best_a = 0, best_b = 0, best_r = 0;
        for (size_t i = start; i + 1 < out.size(); ++i) {
            auto it = merges_.find(pair_key(out[i], out[i + 1]));
            if (it != merges_.end() && it->second.rank < best_rank) {
                best_rank = it->second.rank;
                best_a = out[i];
                best_b = out[i + 1];
                best_r = int(it->second.result_id);
            }
        }
        if (best_rank == std::numeric_limits<int>::max()) break;
        size_t write = start;
        for (size_t i = start; i < out.size();) {
            if (i + 1 < out.size() && out[i] == best_a && out[i + 1] == best_b) {
                out[write++] = best_r;
                i += 2;
            } else {
                out[write++] = out[i++];
            }
        }
        out.resize(write);
    }
}

std::vector<int> Tokenizer::encode(std::string_view text) const {
    std::vector<int> out;
    encode_append(text, out);
    return out;
}

void Tokenizer::encode_append(std::string_view text, std::vector<int> &out) const {
    std::byte storage[8192];
    std::pmr::monotonic_buffer_resource memory(storage, sizeof(storage));
    std::pmr::vector<Cp> cps(&memory);
    size_t i = 0;
    while (i < text.size()) {
        // Longest added token at this byte position.
        const AddedToken *hit = nullptr;
        for (size_t idx : added_starts_[static_cast<unsigned char>(text[i])]) {
            const auto &a = added_sorted_[idx];
            if (text.substr(i, a.content.size()) == a.content) { hit = &a; break; }
        }
        if (hit) {
            out.push_back(hit->id);
            i += hit->content.size();
            continue;
        }
        // Find the next added token; everything before it is one pretokenizer segment.
        size_t next_added = text.size();
        for (size_t j = i + 1; j < text.size() && next_added == text.size(); ++j) {
            const auto &bucket = added_starts_[static_cast<unsigned char>(text[j])];
            for (size_t idx : bucket) {
                const auto &a = added_sorted_[idx];
                if (j + a.content.size() <= text.size() &&
                    text.substr(j, a.content.size()) == a.content) {
                    next_added = j;
                    break;
                }
            }
        }
        std::string_view seg = text.substr(i, next_added - i);
        i = next_added;

        cps.clear();
        cps.reserve(seg.size());
        for (size_t p = 0; p < seg.size();) {
            size_t len = 1;
            uint32_t cp = decode_one(seg, p, len);
            cps.push_back({cp, p});
            p += len;
        }
        size_t n = cps.size();
        size_t q = 0;
        while (q < n) {
            size_t start = q;
            size_t end = q;
            auto cp_at = [&](size_t idx) -> uint32_t { return idx < n ? cps[idx].v : 0; };
            bool matched = false;

            // Alt 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (cp_at(q) == '\'') {
                uint32_t c1 = cp_at(q + 1);
                uint32_t c1l = (c1 >= 'A' && c1 <= 'Z') ? c1 + 32 : c1;
                if (c1l == 's' || c1l == 't' || c1l == 'm' || c1l == 'd') {
                    end = q + 2; matched = true;
                } else {
                    uint32_t c2 = cp_at(q + 2);
                    uint32_t c2l = (c2 >= 'A' && c2 <= 'Z') ? c2 + 32 : c2;
                    if ((c1l == 'r' && c2l == 'e') || (c1l == 'v' && c2l == 'e') ||
                        (c1l == 'l' && c2l == 'l')) {
                        end = q + 3; matched = true;
                    }
                }
            }
            // Alt 2: [^\r\n\p{L}\p{N}]?\p{L}+
            if (!matched) {
                size_t p = q;
                if (p < n && cp_at(p) != '\r' && cp_at(p) != '\n' && !is_letter(cp_at(p)) && !is_number(cp_at(p))) {
                    if (p + 1 < n && is_letter(cp_at(p + 1))) ++p;
                }
                if (p < n && is_letter(cp_at(p))) {
                    while (p < n && is_letter(cp_at(p))) ++p;
                    end = p; matched = true;
                }
            }
            // Alt 3: \p{N}{1,3}
            if (!matched && is_number(cp_at(q))) {
                size_t p = q;
                while (p < n && p - q < 3 && is_number(cp_at(p))) ++p;
                end = p; matched = true;
            }
            // Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n]*
            if (!matched) {
                size_t p = q;
                if (cp_at(p) == ' ' && p + 1 < n && !is_space(cp_at(p + 1)) && !is_letter(cp_at(p + 1)) && !is_number(cp_at(p + 1))) ++p;
                if (p < n && !is_space(cp_at(p)) && !is_letter(cp_at(p)) && !is_number(cp_at(p))) {
                    while (p < n && !is_space(cp_at(p)) && !is_letter(cp_at(p)) && !is_number(cp_at(p))) ++p;
                    while (p < n && (cp_at(p) == '\r' || cp_at(p) == '\n')) ++p;
                    end = p; matched = true;
                }
            }
            // Alt 5: \s*[\r\n]+
            if (!matched) {
                size_t p = q;
                while (p < n && is_space(cp_at(p)) && cp_at(p) != '\r' && cp_at(p) != '\n') ++p;
                if (p < n && (cp_at(p) == '\r' || cp_at(p) == '\n')) {
                    while (p < n && (cp_at(p) == '\r' || cp_at(p) == '\n')) ++p;
                    end = p; matched = true;
                }
            }
            // Alt 6: \s+(?!\S) (backtracks one whitespace when followed by non-space)
            if (!matched && is_space(cp_at(q))) {
                size_t p = q;
                while (p < n && is_space(cp_at(p))) ++p;
                if (p == n) { end = p; matched = true; }
                else if (p - 1 > q) { end = p - 1; matched = true; }
            }
            // Alt 7: \s+
            if (!matched && is_space(cp_at(q))) {
                size_t p = q;
                while (p < n && is_space(cp_at(p))) ++p;
                end = p; matched = true;
            }
            if (!matched) {
                // Should not happen: every codepoint matches some alternative. Emit one.
                end = q + 1;
            }
            size_t b0 = cps[start].byte_off;
            size_t b1 = end < n ? cps[end].byte_off : seg.size();
            encode_piece(seg.substr(b0, b1 - b0), out);
            q = end;
        }
    }
}

} // namespace hm::tok
