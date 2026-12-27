// Minimal JSON reader for Cohere config / processor_config / safetensors headers.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace hm::json {

struct Value {
    enum class Kind { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool boolean = false;
    std::string text;
    std::vector<Value> array;
    // Parallel key/value storage keeps Value complete-vector-only, which Clang rejects for
    // a vector of std::pair<std::string, Value> while Value is still being defined.
    std::vector<std::string> object_keys;
    std::vector<Value> object_values;

    const Value *find(std::string_view key) const {
        if (kind != Kind::Object) return nullptr;
        for (size_t i = 0; i < object_keys.size(); ++i)
            if (object_keys[i] == key) return &object_values[i];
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
};

class Parser {
public:
    explicit Parser(std::string_view input) : s_(input) {}
    Value parse() {
        skip();
        Value v = value(0);
        skip();
        if (p_ != s_.size()) fail("trailing data");
        return v;
    }

private:
    std::string_view s_;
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
            unsigned char c = static_cast<unsigned char>(s_[p_++]);
            if (c == '"') return out;
            if (c != '\\') { out.push_back(char(c)); continue; }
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
                    } else if (cp >= 0xdc00 && cp <= 0xdfff) {
                        fail("lone low surrogate");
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
        Value v;
        if (c == '{') {
            ++p_;
            v.kind = Value::Kind::Object;
            skip();
            if (consume('}')) return v;
            std::unordered_set<std::string> seen;
            for (;;) {
                skip();
                std::string key = string_literal();
                if (v.object_keys.size() < 16) {
                    for (const auto &existing : v.object_keys) {
                        if (existing == key) fail("duplicate JSON object key");
                    }
                } else {
                    if (seen.empty()) {
                        seen.reserve(v.object_keys.size() * 2);
                        for (const auto &existing : v.object_keys) seen.insert(existing);
                    }
                    if (!seen.insert(key).second) fail("duplicate JSON object key");
                }
                skip();
                expect(':');
                Value member = value(depth + 1);
                v.object_keys.push_back(std::move(key));
                v.object_values.push_back(std::move(member));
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
            while (p_ < s_.size() && ((s_[p_] >= '0' && s_[p_] <= '9') || s_[p_] == '.' ||
                                      s_[p_] == 'e' || s_[p_] == 'E' || s_[p_] == '+' || s_[p_] == '-'))
                ++p_;
            if (p_ == start) fail("bad number");
            v.kind = Value::Kind::Number;
            v.text = std::string(s_.substr(start, p_ - start));
            return v;
        }
        fail("unexpected value");
    }
};

inline Value parse(std::string_view input) { return Parser(input).parse(); }

} // namespace hm::json
