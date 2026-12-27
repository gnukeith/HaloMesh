// Minimal strict RFC 8259 JSON parser and serializer shared across HaloMesh C++
// subsystems (armor, audio, ocr, ocr/layout). Zero external dependencies,
// Clang-safe parallel object vectors, optional std::pmr arena storage, fast
// unescaped string scanning, bounded depth, and O(N) duplicate-key rejection.
#pragma once

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory_resource>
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
    std::string text; // string value, or exact number lexeme
    std::pmr::vector<Value> array;
    // Parallel key/value vectors avoid std::pair<std::string, Value> incomplete-type
    // issues under Clang while keeping std::pmr stack-arena allocation intact.
    std::pmr::vector<std::string> object_keys;
    std::pmr::vector<Value> object_values;

    explicit Value(std::pmr::memory_resource *memory = std::pmr::get_default_resource())
        : array(memory), object_keys(memory), object_values(memory) {}

    const Value *find(std::string_view key) const {
        if (kind != Kind::Object) return nullptr;
        for (size_t i = 0; i < object_keys.size(); ++i) {
            if (object_keys[i] == key) return &object_values[i];
        }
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
    std::string_view as_string() const { return string(); }

    bool boolean_value() const {
        if (kind != Kind::Bool) throw std::runtime_error("JSON value is not a bool");
        return boolean;
    }
    bool as_bool() const { return boolean_value(); }

    int64_t integer() const {
        if (kind != Kind::Number) throw std::runtime_error("JSON value is not a number");
        int64_t v = 0;
        const char *begin = text.data();
        const char *end = begin + text.size();
        auto res = std::from_chars(begin, end, v);
        if (res.ec != std::errc{} || res.ptr != end) {
            throw std::runtime_error("JSON number is not a valid int64: " + text);
        }
        return v;
    }
    int64_t as_int() const { return integer(); }

    uint64_t uinteger() const {
        if (kind != Kind::Number) throw std::runtime_error("JSON value is not a number");
        uint64_t v = 0;
        const char *begin = text.data();
        const char *end = begin + text.size();
        auto res = std::from_chars(begin, end, v);
        if (res.ec != std::errc{} || res.ptr != end) {
            throw std::runtime_error("JSON number is not a valid uint64: " + text);
        }
        return v;
    }

    double number() const {
        if (kind != Kind::Number) throw std::runtime_error("JSON value is not a number");
        char *end = nullptr;
        double v = std::strtod(text.c_str(), &end);
        if (!end || static_cast<size_t>(end - text.c_str()) != text.size() || !std::isfinite(v)) {
            throw std::runtime_error("JSON number is not a finite double: " + text);
        }
        return v;
    }
    double as_double() const { return number(); }
};

class Parser {
public:
    explicit Parser(std::string_view input,
                    std::pmr::memory_resource *memory = std::pmr::get_default_resource(),
                    bool reject_duplicate_keys = true, int max_depth = 128)
        : s_(input),
          memory_(memory ? memory : std::pmr::get_default_resource()),
          reject_dup_(reject_duplicate_keys),
          max_depth_(max_depth) {}

    Parser(std::string_view input, bool reject_duplicate_keys, int max_depth = 128)
        : Parser(input, std::pmr::get_default_resource(), reject_duplicate_keys, max_depth) {}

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
    bool reject_dup_ = true;
    int max_depth_ = 128;

    [[noreturn]] void fail(const char *what) const {
        throw std::runtime_error(std::string("JSON parse error at ") + std::to_string(p_) + ": " +
                                 what);
    }

    void skip() {
        while (p_ < s_.size() &&
               (s_[p_] == ' ' || s_[p_] == '\n' || s_[p_] == '\r' || s_[p_] == '\t')) {
            ++p_;
        }
    }

    bool consume(char c) {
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
                if (c < 0x20u) fail("unescaped control character in string");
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
                    if (cp >= 0xd800u && cp <= 0xdbffu) {
                        if (p_ + 2 > s_.size() || s_[p_] != '\\' || s_[p_ + 1] != 'u') {
                            fail("missing low surrogate");
                        }
                        p_ += 2;
                        uint32_t lo = hex4();
                        if (lo < 0xdc00u || lo > 0xdfffu) fail("invalid low surrogate");
                        cp = 0x10000u + ((cp - 0xd800u) << 10) + (lo - 0xdc00u);
                    } else if (cp >= 0xdc00u && cp <= 0xdfffu) {
                        fail("unpaired low surrogate");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: fail("bad escape sequence");
            }
        }
        fail("unterminated string");
    }

    Value value(int depth) {
        if (depth > max_depth_) fail("nesting too deep");
        skip();
        if (p_ >= s_.size()) fail("unexpected end of input");
        char c = s_[p_];
        Value v(memory_);
        if (c == '{') {
            ++p_;
            v.kind = Value::Kind::Object;
            skip();
            if (consume('}')) return v;
            // Small objects scan linearly without heap allocation; larger objects
            // (e.g. tokenizer vocab) promote to a hash set to stay O(N).
            constexpr size_t kHashThreshold = 16;
            std::unordered_set<std::string> seen;
            for (;;) {
                skip();
                std::string key = string_literal();
                if (reject_dup_) {
                    if (v.object_keys.size() < kHashThreshold) {
                        for (const auto &existing : v.object_keys) {
                            if (existing == key) fail("duplicate object key");
                        }
                    } else {
                        if (seen.empty()) {
                            seen.reserve(v.object_keys.size() * 2);
                            for (const auto &existing : v.object_keys) seen.insert(existing);
                        }
                        if (!seen.insert(key).second) fail("duplicate object key");
                    }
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
        if (c == 't' && s_.substr(p_, 4) == "true") {
            p_ += 4;
            v.kind = Value::Kind::Bool;
            v.boolean = true;
            return v;
        }
        if (c == 'f' && s_.substr(p_, 5) == "false") {
            p_ += 5;
            v.kind = Value::Kind::Bool;
            v.boolean = false;
            return v;
        }
        if (c == 'n' && s_.substr(p_, 4) == "null") {
            p_ += 4;
            v.kind = Value::Kind::Null;
            return v;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            size_t start = p_;
            if (s_[p_] == '-') ++p_;
            if (p_ >= s_.size() || s_[p_] < '0' || s_[p_] > '9') fail("bad number");
            if (s_[p_] == '0') {
                ++p_;
            } else {
                while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
            }
            if (p_ < s_.size() && s_[p_] == '.') {
                ++p_;
                if (p_ >= s_.size() || s_[p_] < '0' || s_[p_] > '9') fail("bad fraction");
                while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
            }
            if (p_ < s_.size() && (s_[p_] == 'e' || s_[p_] == 'E')) {
                ++p_;
                if (p_ < s_.size() && (s_[p_] == '+' || s_[p_] == '-')) ++p_;
                if (p_ >= s_.size() || s_[p_] < '0' || s_[p_] > '9') fail("bad exponent");
                while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
            }
            v.kind = Value::Kind::Number;
            v.text = std::string(s_.substr(start, p_ - start));
            return v;
        }
        fail("unexpected token");
    }
};

inline Value parse(std::string_view input, bool reject_duplicate_keys = true, int max_depth = 128) {
    return Parser(input, std::pmr::get_default_resource(), reject_duplicate_keys, max_depth)
        .parse();
}

inline Value parse(std::string_view input, std::pmr::memory_resource *memory,
                   bool reject_duplicate_keys = true, int max_depth = 128) {
    return Parser(input, memory, reject_duplicate_keys, max_depth).parse();
}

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
                if (c < 0x20u) {
                    out += "\\u00";
                    out.push_back(hex[c >> 4]);
                    out.push_back(hex[c & 15]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

inline void dump_value(const Value &v, std::string &out, int indent, int level) {
    auto newline = [&](int lv) {
        out.push_back('\n');
        out.append(static_cast<size_t>(lv) * static_cast<size_t>(indent), ' ');
    };
    switch (v.kind) {
        case Value::Kind::Null: out += "null"; break;
        case Value::Kind::Bool: out += v.boolean ? "true" : "false"; break;
        case Value::Kind::Number: out += v.text; break;
        case Value::Kind::String: out += escape_string(v.text); break;
        case Value::Kind::Array: {
            if (v.array.empty()) {
                out += "[]";
                break;
            }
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
            if (v.object_keys.empty()) {
                out += "{}";
                break;
            }
            out.push_back('{');
            for (size_t i = 0; i < v.object_keys.size(); ++i) {
                if (i) out.push_back(',');
                newline(level + 1);
                out += escape_string(v.object_keys[i]);
                out += ": ";
                dump_value(v.object_values[i], out, indent, level + 1);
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
            for (size_t i = 0; i < v.object_keys.size(); ++i) {
                if (i) out.push_back(',');
                out += escape_string(v.object_keys[i]);
                out.push_back(':');
                dump_value_compact(v.object_values[i], out);
            }
            out.push_back('}');
            break;
    }
}

} // namespace hm::json
