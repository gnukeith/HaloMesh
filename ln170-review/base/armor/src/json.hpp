// Minimal JSON reader/writer for safetensors headers, config.json and tokenizer.json.
#pragma once

#include <cstdint>
#include <memory_resource>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace hm::json {

struct Value {
    enum class Kind { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool boolean = false;
    std::string text; // string value, or number lexeme
    std::pmr::vector<Value> array;
    std::pmr::vector<std::pair<std::string, Value>> object;

    explicit Value(std::pmr::memory_resource *memory = std::pmr::get_default_resource())
        : array(memory), object(memory) {}

    const Value *find(std::string_view key) const {
        if (kind != Kind::Object) return nullptr;
        for (const auto &kv : object)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }
    const Value &at(std::string_view key) const {
        const Value *v = find(key);
        if (!v) throw std::runtime_error("missing JSON key: " + std::string(key));
        return *v;
    }
    std::string_view string() const {
        if (kind != Kind::String) throw std::runtime_error("JSON value is not a string");
        return text;
    }
    int64_t integer() const {
        if (kind != Kind::Number) throw std::runtime_error("JSON value is not a number");
        size_t used = 0;
        int64_t v = std::stoll(text, &used);
        if (used != text.size()) throw std::runtime_error("JSON number is not an integer");
        return v;
    }
    double number() const {
        if (kind != Kind::Number) throw std::runtime_error("JSON value is not a number");
        return std::stod(text);
    }
    bool boolean_value() const {
        if (kind != Kind::Bool) throw std::runtime_error("JSON value is not a bool");
        return boolean;
    }
};

class Parser {
public:
    explicit Parser(std::string_view input,
                    std::pmr::memory_resource *memory = std::pmr::get_default_resource())
        : s_(input), memory_(memory) {}

    Value parse() {
        skip();
        Value v = value(0);
        skip();
        if (p_ != s_.size()) fail("trailing data");
        return v;
    }

private:
    std::string_view s_;
    std::pmr::memory_resource *memory_;
    size_t p_ = 0;

    [[noreturn]] void fail(const char *what) const {
        throw std::runtime_error(std::string("JSON parse error at ") + std::to_string(p_) + ": " + what);
    }
    void skip() {
        while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\n' || s_[p_] == '\r' || s_[p_] == '\t')) ++p_;
    }
    bool consume(char c) {
        if (p_ < s_.size() && s_[p_] == c) { ++p_; return true; }
        return false;
    }
    void expect(char c) {
        if (!consume(c)) fail("unexpected character");
    }
    static void append_utf8(std::string &out, uint32_t cp) {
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
    uint32_t hex4() {
        if (p_ + 4 > s_.size()) fail("truncated unicode escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[p_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
            else fail("bad unicode escape");
        }
        return v;
    }
    std::string string_literal() {
        expect('"');
        std::string out;
        while (p_ < s_.size()) {
            size_t chunk_start = p_;
            while (p_ < s_.size()) {
                unsigned char c = static_cast<unsigned char>(s_[p_]);
                if (c == '"' || c == '\\') break;
                if (c < 0x20) fail("unescaped control character");
                ++p_;
            }
            if (p_ > chunk_start) {
                if (out.empty() && p_ < s_.size() && s_[p_] == '"') {
                    std::string fast(s_.data() + chunk_start, p_ - chunk_start);
                    ++p_;
                    return fast;
                }
                out.append(s_.data() + chunk_start, p_ - chunk_start);
            }
            if (p_ >= s_.size()) break;
            unsigned char c = static_cast<unsigned char>(s_[p_++]);
            if (c == '"') return out;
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
                    if (cp >= 0xd800 && cp <= 0xdbff) {
                        if (p_ + 2 > s_.size() || s_[p_] != '\\' || s_[p_ + 1] != 'u') fail("bad surrogate");
                        p_ += 2;
                        uint32_t lo = hex4();
                        if (lo < 0xdc00 || lo > 0xdfff) fail("bad surrogate");
                        cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: fail("bad escape");
            }
        }
        fail("unterminated string");
    }
    Value value(int depth) {
        if (depth > 128) fail("nesting too deep");
        skip();
        if (p_ >= s_.size()) fail("unexpected end");
        char c = s_[p_];
        Value v(memory_);
        if (c == '{') {
            ++p_;
            v.kind = Value::Kind::Object;
            skip();
            if (consume('}')) return v;
            // Small objects scan linearly without heap allocation; larger objects
            // (e.g. tokenizer.json's 128k vocab) promote to a hash set to stay O(N).
            constexpr size_t kHashThreshold = 16;
            std::unordered_set<std::string> seen;
            for (;;) {
                skip();
                std::string key = string_literal();
                if (v.object.size() < kHashThreshold) {
                    for (const auto &kv : v.object) {
                        if (kv.first == key) fail("duplicate object key");
                    }
                } else {
                    if (seen.empty()) {
                        seen.reserve(v.object.size() * 2);
                        for (const auto &kv : v.object) seen.insert(kv.first);
                    }
                    if (!seen.insert(key).second) fail("duplicate object key");
                }
                skip();
                expect(':');
                v.object.emplace_back(std::move(key), value(depth + 1));
                skip();
                if (consume('}')) return v;
                expect(',');
            }
        }
        if (c == '[') {
            ++p_;
            v.kind = Value::Kind::Array;
            skip();
            if (consume(']')) return v;
            for (;;) {
                v.array.push_back(value(depth + 1));
                skip();
                if (consume(']')) return v;
                expect(',');
            }
        }
        if (c == '"') {
            v.kind = Value::Kind::String;
            v.text = string_literal();
            return v;
        }
        if (c == 't' && s_.substr(p_, 4) == "true") { p_ += 4; v.kind = Value::Kind::Bool; v.boolean = true; return v; }
        if (c == 'f' && s_.substr(p_, 5) == "false") { p_ += 5; v.kind = Value::Kind::Bool; return v; }
        if (c == 'n' && s_.substr(p_, 4) == "null") { p_ += 4; return v; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            size_t start = p_;
            if (s_[p_] == '-') ++p_;
            while (p_ < s_.size() && ((s_[p_] >= '0' && s_[p_] <= '9') || s_[p_] == '.' || s_[p_] == 'e' || s_[p_] == 'E' || s_[p_] == '+' || s_[p_] == '-')) ++p_;
            if (p_ == start) fail("bad number");
            v.kind = Value::Kind::Number;
            v.text = std::string(s_.substr(start, p_ - start));
            return v;
        }
        fail("unexpected value");
    }
};

inline Value parse(std::string_view input) { return Parser(input).parse(); }

// Python json.dumps(..., ensure_ascii=False, indent=2) compatible string escaping.
inline std::string escape_string(std::string_view s) {
    static const char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    out += "\\u00";
                    out.push_back(hex[c >> 4]);
                    out.push_back(hex[c & 15]);
                } else {
                    out.push_back(char(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

inline void dump_value(const Value &v, std::string &out, int indent, int level) {
    auto newline = [&](int lv) {
        out.push_back('\n');
        out.append(size_t(lv) * 2, ' ');
    };
    switch (v.kind) {
        case Value::Kind::Null: out += "null"; break;
        case Value::Kind::Bool: out += v.boolean ? "true" : "false"; break;
        case Value::Kind::Number: out += v.text; break;
        case Value::Kind::String: out += escape_string(v.text); break;
        case Value::Kind::Array: {
            if (v.array.empty()) { out += "[]"; break; }
            out.push_back('[');
            for (size_t i = 0; i < v.array.size(); ++i) {
                if (i) out.push_back(',');
                newline(level + 1);
                dump_value(v.array[i], out, indent, level + 1);
            }
            newline(level);
            out.push_back(']');
            break;
        }
        case Value::Kind::Object: {
            if (v.object.empty()) { out += "{}"; break; }
            out.push_back('{');
            for (size_t i = 0; i < v.object.size(); ++i) {
                if (i) out.push_back(',');
                newline(level + 1);
                out += escape_string(v.object[i].first);
                out += ": ";
                dump_value(v.object[i].second, out, indent, level + 1);
            }
            newline(level);
            out.push_back('}');
            break;
        }
    }
}

inline std::string dump_pretty(const Value &v) {
    std::string out;
    dump_value(v, out, 2, 0);
    return out;
}

inline void dump_value_compact(const Value &v, std::string &out) {
    switch (v.kind) {
        case Value::Kind::Null: out += "null"; break;
        case Value::Kind::Bool: out += v.boolean ? "true" : "false"; break;
        case Value::Kind::Number: out += v.text; break;
        case Value::Kind::String: out += escape_string(v.text); break;
        case Value::Kind::Array:
            out.push_back('[');
            for (size_t i = 0; i < v.array.size(); ++i) {
                if (i) out.push_back(',');
                dump_value_compact(v.array[i], out);
            }
            out.push_back(']');
            break;
        case Value::Kind::Object:
            out.push_back('{');
            for (size_t i = 0; i < v.object.size(); ++i) {
                if (i) out.push_back(',');
                out += escape_string(v.object[i].first);
                out.push_back(':');
                dump_value_compact(v.object[i].second, out);
            }
            out.push_back('}');
            break;
    }
}

} // namespace hm::json
