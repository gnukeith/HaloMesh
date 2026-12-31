#include "wide_host.hpp"

#include "formats.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <thread>

namespace halo46 {

// ---------------------------------------------------------------------------
// Geometry / fixed tables
// ---------------------------------------------------------------------------
Geometry make_geometry(const std::string& name) {
    if (name == "g-small") return Geometry{"g-small", 1024, 256, 16, kTopK};
    if (name == "g-real") return Geometry{"g-real", 5120, 768, 384, kTopK};
    return Geometry{};
}

const std::vector<uint32_t>& required_m_values() {
    static const std::vector<uint32_t> ms = {1, 8, 16, 40, 64, 65, 72, 136, 264, 513, 576};
    return ms;
}

const std::vector<std::string>& routing_modes() {
    static const std::vector<std::string> r = {"uniform", "hot"};
    return r;
}

const std::vector<std::string>& format_names() {
    static const std::vector<std::string> f = {"raw_fp8_shared", "u2_routed_raw_fp8_shared"};
    return f;
}

const std::vector<PinnedSource>& pinned_sources() {
    static const std::vector<PinnedSource> pins = {
        {"halo28/dedup_wide.hip",
         "edb3ec953c3e9ef9e1271f258f5457bcc4b7522f49d96c196e12abfd625d369d"},
        {"halo28/dedup_wide.h",
         "dafa6ecc3ce04ac11c1eb733f14d0bf2f3dd8a965dd4dd9f070c7bdda2c32db0"},
        {"halo28/wide_dedup_helpers.hpp",
         "f38ad1072ebbc63a96f955ec5fc7f50052e63ee71703e3a053d1fe22cd0ef4a4"},
        {"kernels/linear.hip",
         "40bf078d575bcafaef0e01aaaa7f9c74f0195303ffc278c953fd59b156325366"},
        {"kernels/common.hpp",
         "6478b37af0fb6afca798a9aadf8d2902fa9e4f4ca89706742bf74d35b80b6081"},
        {"kernels/formats.hpp",
         "345477d29bb5c3efbe6d4840e652ce84704443dda711e418a645ca72efadb666"},
        {"kernels/wave.hpp",
         "82ba307856708625f38ce023dd2c35e48156122de76a09a1134fdc5dc58d7c0e"},
        {"kernels/packed.hpp",
         "87a7ef8e6b0a2f7d018640f0a7defa7b67eedbd72b5683e9d1ea271267d010b2"},
        {"kernels/grouped.hpp",
         "61d81dac553af09c2d5c27ab3f94a4638face87310514d7942997d65a4901c25"},
        {"kernels/selection.hpp",
         "f6a44f62730e1546659fef958144c93ff25949179695b39da191c8e7cbbf4044"},
        {"kernels/variants.hpp",
         "13da32cb966f1ed9d3cd25f1216d0d68bb4a71acd3f0f1d73a85671c1ecd5c82"},
        {"kernels/router.hpp",
         "0956bbbc7d4275985bcdb284d29f50eabea4591c907a34b5ccad78ef4e35afe5"},
        {"kernels/hc.hpp",
         "21cf58c2ea05e80cf3d95a122f8b9e5c7c827669698722ab6e477afe1da70f88"},
        {"kernels/ops.hip",
         "3a47a5833bc16bfa8176fb6685eea48caa3bd892f81d8f3994befb6f9a3d47c9"},
        {"kernels/include/halomesh_kernels.h",
         "b301adf819986ef8b029a0c105652cadf5c5b6b53a67005cf32e30ff18d24ac4"},
    };
    return pins;
}

// ---------------------------------------------------------------------------
// SHA-256
// ---------------------------------------------------------------------------
namespace {
constexpr uint32_t kShaK[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
    0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
    0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
    0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
    0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

inline uint32_t rotr(uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }

struct Sha256 {
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint64_t total = 0;
    uint8_t buf[64];
    size_t used = 0;

    void block(const uint8_t* p) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(p[4 * i]) << 24) | (uint32_t(p[4 * i + 1]) << 16) |
                   (uint32_t(p[4 * i + 2]) << 8) | uint32_t(p[4 * i + 3]);
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6],
                 hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ (~e & g);
            uint32_t t1 = hh + S1 + ch + kShaK[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f;
        h[6] += g;
        h[7] += hh;
    }

    void update(const uint8_t* data, size_t len) {
        total += len;
        while (len) {
            size_t take = std::min(len, sizeof(buf) - used);
            std::memcpy(buf + used, data, take);
            used += take;
            data += take;
            len -= take;
            if (used == 64) {
                block(buf);
                used = 0;
            }
        }
    }

    std::string finish_hex() {
        uint64_t bits = total * 8;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t zero = 0;
        while (used != 56) update(&zero, 1);
        uint8_t lenb[8];
        for (int i = 0; i < 8; ++i) lenb[i] = uint8_t(bits >> (56 - 8 * i));
        total -= 8;
        update(lenb, 8);
        char out[65];
        for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", h[i]);
        out[64] = '\0';
        return std::string(out);
    }
};
} // namespace

std::string sha256_hex(const uint8_t* data, size_t len) {
    Sha256 s;
    s.update(data, len);
    return s.finish_hex();
}

std::string sha256_hex(const std::string& s) {
    return sha256_hex(reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

bool sha256_file(const std::string& path, std::string& out_hex, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    Sha256 s;
    uint8_t buf[65536];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) s.update(buf, n);
    bool bad = std::ferror(f) != 0;
    std::fclose(f);
    if (bad) {
        err = "read error " + path;
        return false;
    }
    out_hex = s.finish_hex();
    return true;
}

// ---------------------------------------------------------------------------
// PRNG / hash / formatting
// ---------------------------------------------------------------------------
uint64_t SplitMix64::next_u64() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

uint32_t SplitMix64::next_u32() { return static_cast<uint32_t>(next_u64() >> 32); }

uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

uint32_t hash4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return mix32(a ^ mix32(b ^ mix32(c ^ mix32(d + 0x9e3779b9u))));
}

float unit(uint32_t h) { return float(int32_t(h >> 8) - (1 << 23)) / float(1 << 23); }

std::string hex32(uint32_t v) {
    char b[16];
    std::snprintf(b, sizeof(b), "0x%08x", v);
    return std::string(b);
}

std::string hex16(uint16_t v) {
    char b[16];
    std::snprintf(b, sizeof(b), "0x%04x", v);
    return std::string(b);
}

std::string fmt_double(double v) {
    if (!std::isfinite(v)) return "0";
    if (v == 0.0) return "0";
    char b[64];
    std::snprintf(b, sizeof(b), "%.12g", v);
    return std::string(b);
}

// ---------------------------------------------------------------------------
// Minimal strict JSON parser/emitter
// ---------------------------------------------------------------------------
JsonValue JsonValue::make_null() { return JsonValue(); }
JsonValue JsonValue::make_bool(bool v) {
    JsonValue j;
    j.type = Type::Bool;
    j.b = v;
    return j;
}
JsonValue JsonValue::make_number(double v) {
    JsonValue j;
    j.type = Type::Number;
    j.num = v;
    j.is_integer = false;
    return j;
}
JsonValue JsonValue::make_int(int64_t v) {
    if (v >= 0) return make_uint(static_cast<uint64_t>(v));
    JsonValue j;
    j.type = Type::Number;
    j.num = static_cast<double>(v);
    j.is_integer = false;
    return j;
}
JsonValue JsonValue::make_uint(uint64_t v) {
    JsonValue j;
    j.type = Type::Number;
    j.uint_val = v;
    j.num = static_cast<double>(v);
    j.is_integer = true;
    return j;
}
JsonValue JsonValue::make_string(const std::string& s) {
    JsonValue j;
    j.type = Type::String;
    j.str = s;
    return j;
}
JsonValue JsonValue::make_array() {
    JsonValue j;
    j.type = Type::Array;
    return j;
}
JsonValue JsonValue::make_object() {
    JsonValue j;
    j.type = Type::Object;
    return j;
}
JsonValue& JsonValue::set(const std::string& key, JsonValue value) {
    for (size_t i = 0; i < obj_keys.size(); ++i) {
        if (obj_keys[i] == key) {
            obj_values[i] = std::move(value);
            return obj_values[i];
        }
    }
    obj_keys.push_back(key);
    obj_values.push_back(std::move(value));
    return obj_values.back();
}
JsonValue* JsonValue::find_mut(const std::string& key) {
    for (size_t i = 0; i < obj_keys.size(); ++i)
        if (obj_keys[i] == key) return &obj_values[i];
    return nullptr;
}
const JsonValue* JsonValue::get(const std::string& key) const {
    for (size_t i = 0; i < obj_keys.size(); ++i)
        if (obj_keys[i] == key) return &obj_values[i];
    return nullptr;
}
JsonValue& JsonValue::push(JsonValue value) {
    arr.push_back(std::move(value));
    return arr.back();
}

std::string json_escape(const std::string& s) {
    std::string out = "\"";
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
                char b[8];
                std::snprintf(b, sizeof(b), "\\u%04x", c);
                out += b;
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
    }
    out += "\"";
    return out;
}

namespace {
struct JsonParser {
    const std::string& s;
    size_t i = 0;
    std::string err;
    int depth = 0;

    explicit JsonParser(const std::string& text) : s(text) {}

    void skip_ws() {
        while (i < s.size()) {
            char c = s[i];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++i;
            else break;
        }
    }
    bool fail(const std::string& msg) {
        if (err.empty()) err = msg + " at byte " + std::to_string(i);
        return false;
    }
    bool parse_value(JsonValue& out) {
        if (++depth > 64) return fail("nesting too deep");
        skip_ws();
        bool ok = false;
        if (i >= s.size()) ok = fail("unexpected end");
        else if (s[i] == '{') ok = parse_object(out);
        else if (s[i] == '[') ok = parse_array(out);
        else if (s[i] == '"') {
            out = JsonValue::make_string("");
            ok = parse_string(out.str);
        } else if (s[i] == 't' && s.compare(i, 4, "true") == 0) {
            out = JsonValue::make_bool(true);
            i += 4;
            ok = true;
        } else if (s[i] == 'f' && s.compare(i, 5, "false") == 0) {
            out = JsonValue::make_bool(false);
            i += 5;
            ok = true;
        } else if (s[i] == 'n' && s.compare(i, 4, "null") == 0) {
            out = JsonValue::make_null();
            i += 4;
            ok = true;
        } else if (s[i] == '-' || (s[i] >= '0' && s[i] <= '9')) {
            ok = parse_number(out);
        } else {
            ok = fail("unexpected character");
        }
        --depth;
        return ok;
    }
    bool parse_hex4(uint32_t& v) {
        if (i + 4 > s.size()) return fail("truncated \\u escape");
        v = 0;
        for (int k = 0; k < 4; ++k) {
            char c = s[i++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
            else return fail("bad \\u hex digit");
        }
        return true;
    }
    static void append_utf8(std::string& out, uint32_t cp) {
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
    bool parse_string(std::string& out) {
        if (s[i] != '"') return fail("expected string");
        ++i;
        out.clear();
        while (i < s.size()) {
            unsigned char c = static_cast<unsigned char>(s[i++]);
            if (c == '"') return true;
            if (c < 0x20) return fail("control character in string");
            if (c != '\\') {
                out.push_back(char(c));
                continue;
            }
            if (i >= s.size()) return fail("truncated escape");
            char e = s[i++];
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
                uint32_t cp;
                if (!parse_hex4(cp)) return false;
                if (cp >= 0xd800 && cp <= 0xdbff) {
                    if (i + 2 > s.size() || s[i] != '\\' || s[i + 1] != 'u')
                        return fail("unpaired high surrogate");
                    i += 2;
                    uint32_t lo;
                    if (!parse_hex4(lo)) return false;
                    if (lo < 0xdc00 || lo > 0xdfff) return fail("bad low surrogate");
                    cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
                } else if (cp >= 0xdc00 && cp <= 0xdfff) {
                    return fail("unpaired low surrogate");
                }
                append_utf8(out, cp);
                break;
            }
            default: return fail("bad escape");
            }
        }
        return fail("unterminated string");
    }
    bool parse_number(JsonValue& out) {
        size_t start = i;
        bool neg = false;
        if (s[i] == '-') {
            neg = true;
            ++i;
        }
        if (i >= s.size()) return fail("bad number");
        if (s[i] == '0') {
            ++i;
            if (i < s.size() && s[i] >= '0' && s[i] <= '9') return fail("leading zero");
        } else if (s[i] >= '1' && s[i] <= '9') {
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        } else {
            return fail("bad number");
        }
        bool is_float = false;
        if (i < s.size() && s[i] == '.') {
            is_float = true;
            ++i;
            if (i >= s.size() || s[i] < '0' || s[i] > '9') return fail("bad fraction");
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        }
        if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            is_float = true;
            ++i;
            if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
            if (i >= s.size() || s[i] < '0' || s[i] > '9') return fail("bad exponent");
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        }
        std::string tok = s.substr(start, i - start);
        if (!is_float && !neg) {
            uint64_t v = 0;
            bool overflow = false;
            for (char c : tok) {
                uint64_t d = uint64_t(c - '0');
                if (v > (std::numeric_limits<uint64_t>::max() - d) / 10) {
                    overflow = true;
                    break;
                }
                v = v * 10 + d;
            }
            if (!overflow) {
                out = JsonValue::make_uint(v);
                return true;
            }
        }
        char* end = nullptr;
        double d = std::strtod(tok.c_str(), &end);
        if (end != tok.c_str() + tok.size() || !std::isfinite(d)) return fail("number out of range");
        out = JsonValue::make_number(d);
        return true;
    }
    bool parse_array(JsonValue& out) {
        out = JsonValue::make_array();
        ++i;
        skip_ws();
        if (i < s.size() && s[i] == ']') {
            ++i;
            return true;
        }
        while (true) {
            JsonValue v;
            if (!parse_value(v)) return false;
            out.arr.push_back(std::move(v));
            skip_ws();
            if (i >= s.size()) return fail("unterminated array");
            if (s[i] == ',') {
                ++i;
                continue;
            }
            if (s[i] == ']') {
                ++i;
                return true;
            }
            return fail("expected ',' or ']'");
        }
    }
    bool parse_object(JsonValue& out) {
        out = JsonValue::make_object();
        ++i;
        skip_ws();
        if (i < s.size() && s[i] == '}') {
            ++i;
            return true;
        }
        while (true) {
            skip_ws();
            if (i >= s.size() || s[i] != '"') return fail("expected object key");
            std::string key;
            if (!parse_string(key)) return false;
            if (out.get(key)) return fail("duplicate object key");
            skip_ws();
            if (i >= s.size() || s[i] != ':') return fail("expected ':'");
            ++i;
            JsonValue v;
            if (!parse_value(v)) return false;
            out.obj_keys.push_back(std::move(key));
            out.obj_values.push_back(std::move(v));
            skip_ws();
            if (i >= s.size()) return fail("unterminated object");
            if (s[i] == ',') {
                ++i;
                continue;
            }
            if (s[i] == '}') {
                ++i;
                return true;
            }
            return fail("expected ',' or '}'");
        }
    }
};
} // namespace

JsonValue parse_json(const std::string& text, std::string& err) {
    JsonParser p(text);
    JsonValue out;
    if (!p.parse_value(out)) {
        err = p.err.empty() ? "parse error" : p.err;
        return JsonValue::make_null();
    }
    p.skip_ws();
    if (p.i != text.size()) {
        err = "trailing data at byte " + std::to_string(p.i);
        return JsonValue::make_null();
    }
    return out;
}

namespace {
void dump_json_into(const JsonValue& v, int indent, int level, std::string& out) {
    auto newline = [&](int lvl) {
        if (indent > 0) {
            out.push_back('\n');
            out.append(size_t(indent) * lvl, ' ');
        }
    };
    switch (v.type) {
    case JsonValue::Type::Null: out += "null"; break;
    case JsonValue::Type::Bool: out += v.b ? "true" : "false"; break;
    case JsonValue::Type::Number:
        if (v.is_integer) out += std::to_string(v.uint_val);
        else out += fmt_double(v.num);
        break;
    case JsonValue::Type::String: out += json_escape(v.str); break;
    case JsonValue::Type::Array: {
        bool simple = true;
        for (const auto& e : v.arr)
            if (e.type == JsonValue::Type::Array || e.type == JsonValue::Type::Object) {
                simple = false;
                break;
            }
        if (v.arr.empty()) {
            out += "[]";
        } else if (simple) {
            out.push_back('[');
            for (size_t k = 0; k < v.arr.size(); ++k) {
                if (k) out += ", ";
                dump_json_into(v.arr[k], indent, level + 1, out);
            }
            out.push_back(']');
        } else {
            out.push_back('[');
            for (size_t k = 0; k < v.arr.size(); ++k) {
                if (k) out.push_back(',');
                newline(level + 1);
                dump_json_into(v.arr[k], indent, level + 1, out);
            }
            newline(level);
            out.push_back(']');
        }
        break;
    }
    case JsonValue::Type::Object: {
        if (v.obj_keys.empty()) {
            out += "{}";
            break;
        }
        out.push_back('{');
        for (size_t k = 0; k < v.obj_keys.size(); ++k) {
            if (k) out.push_back(',');
            newline(level + 1);
            out += json_escape(v.obj_keys[k]);
            out += indent > 0 ? ": " : ":";
            dump_json_into(v.obj_values[k], indent, level + 1, out);
        }
        newline(level);
        out.push_back('}');
        break;
    }
    }
}
} // namespace

std::string dump_json(const JsonValue& v, int indent) {
    std::string out;
    dump_json_into(v, indent, 0, out);
    if (indent > 0) out.push_back('\n');
    return out;
}

// ---------------------------------------------------------------------------
// Router model
// ---------------------------------------------------------------------------
RouteRow route_row_model(const float* logits, const float* bias, uint32_t experts) {
    RouteRow r;
    r.ok = true;
    std::vector<float> raw(experts, 0.f), score(experts, -std::numeric_limits<float>::infinity());
    for (uint32_t e = 0; e < experts; ++e) {
        float z = logits[e], b = bias[e];
        if (!std::isfinite(z) || !std::isfinite(b)) {
            r.ok = false;
            return r;
        }
        float v = std::sqrt(hm::softplus(z));
        raw[e] = v;
        score[e] = v + b;
    }
    float total = 0.f;
    for (uint32_t slot = 0; slot < kTopK; ++slot) {
        float best = -std::numeric_limits<float>::infinity();
        uint32_t chosen = UINT32_MAX;
        for (uint32_t e = 0; e < experts; ++e) {
            if (score[e] > best) {
                best = score[e];
                chosen = e;
            }
        }
        if (chosen == UINT32_MAX) {
            r.ok = false;
            return r;
        }
        float value = raw[chosen];
        total += value;
        r.ids[slot] = chosen;
        r.raw[slot] = value;
        score[chosen] = -std::numeric_limits<float>::infinity();
    }
    for (uint32_t slot = 0; slot < kTopK; ++slot)
        r.routes[slot] = (r.raw[slot] / (total + 1.e-20f)) * 1.5f;
    return r;
}

uint32_t expert_order_model(const uint32_t* ids, uint32_t experts, uint32_t topk) {
    uint32_t order = 0, next = 0;
    for (uint32_t i = 0; i < topk; ++i) {
        uint32_t id = experts, slot = 0;
        for (uint32_t j = 0; j < topk; ++j) {
            if (ids[j] >= next && ids[j] < id) {
                id = ids[j];
                slot = j;
            }
        }
        if (id == experts) return UINT32_MAX;
        order |= slot << (3 * i);
        next = id + 1;
    }
    return order;
}

RouterFixture make_router_fixture(const Geometry& g, uint32_t m, const std::string& routing) {
    RouterFixture f;
    f.m = m;
    f.experts = g.experts;
    f.logits.resize(size_t(m) * g.experts);
    f.bias.resize(g.experts);
    for (uint32_t r = 0; r < m; ++r)
        for (uint32_t e = 0; e < g.experts; ++e)
            f.logits[size_t(r) * g.experts + e] =
                unit(hash4(0x554e4946u, r, e, 1u)) * 1.5f;
    for (uint32_t e = 0; e < g.experts; ++e)
        f.bias[e] = unit(hash4(0x554e4249u, e, 0u, 2u)) * 0.75f;
    if (routing == "hot") {
        f.bias[0] = 8.0f;
        if (g.experts > 1) f.bias[1] = 7.0f;
    }
    f.ids.resize(size_t(m) * kTopK);
    f.routes.resize(size_t(m) * kTopK);
    f.raw.resize(size_t(m) * kTopK);
    f.order.resize(m);
    bool ok = routing == "uniform" || routing == "hot";
    for (uint32_t r = 0; r < m && ok; ++r) {
        RouteRow rr = route_row_model(f.logits.data() + size_t(r) * g.experts, f.bias.data(),
                                      g.experts);
        if (!rr.ok) {
            ok = false;
            break;
        }
        for (uint32_t s = 0; s < kTopK; ++s) {
            f.ids[size_t(r) * kTopK + s] = rr.ids[s];
            f.routes[size_t(r) * kTopK + s] = rr.routes[s];
            f.raw[size_t(r) * kTopK + s] = rr.raw[s];
        }
        uint32_t ord = expert_order_model(rr.ids.data(), g.experts, kTopK);
        if (ord == UINT32_MAX) {
            ok = false;
            break;
        }
        f.order[r] = ord;
        if (routing == "hot") {
            bool has0 = false, has1 = false;
            for (uint32_t s = 0; s < kTopK; ++s) {
                if (rr.ids[s] == 0) has0 = true;
                if (rr.ids[s] == 1) has1 = true;
            }
            if (!has0 || !has1) ok = false;
        }
    }
    f.ok = ok;
    return f;
}

std::vector<uint16_t> make_input_rows(const Geometry& g, uint32_t m) {
    std::vector<uint16_t> x(size_t(m) * g.k);
    for (uint32_t r = 0; r < m; ++r)
        for (uint32_t c = 0; c < g.k; ++c)
            x[size_t(r) * g.k + c] = hm::bf16(unit(hash4(0x58414354u, r, c, 7u)) * 2.0f);
    return x;
}

// ---------------------------------------------------------------------------
// Weight fixtures
// ---------------------------------------------------------------------------
namespace {
template <class F>
void parallel_for(size_t n, F fn) {
    unsigned hw = std::thread::hardware_concurrency();
    unsigned nt = hw ? hw : 1;
    if (nt > 16) nt = 16;
    if (n < 32) nt = 1;
    if (nt <= 1) {
        for (size_t i = 0; i < n; ++i) fn(i);
        return;
    }
    std::vector<std::thread> th;
    std::atomic<size_t> next{0};
    for (unsigned t = 0; t < nt; ++t) {
        th.emplace_back([&]() {
            for (;;) {
                size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                fn(i);
            }
        });
    }
    for (auto& t : th) t.join();
}
} // namespace

HostWeights make_host_weights(const Geometry& g, bool with_u2) {
    HostWeights w;
    w.g = g;
    w.with_u2 = with_u2;
    const uint32_t E = g.experts + 1;
    for (uint32_t mat = 0; mat < 3; ++mat) {
        w.data[mat].resize(E);
        w.scales[mat].resize(E);
        if (with_u2) {
            w.u2_codes[mat].resize(g.experts);
            w.u2_pages[mat].resize(g.experts);
            w.u2_exceptions[mat].resize(g.experts);
            w.u2_values[mat].resize(g.experts);
        }
    }
    if (with_u2) w.u2_lut.assign(3, 0x86827D78u);
    parallel_for(E, [&](size_t e) {
        bool shared = (e == g.experts);
        for (uint32_t mat = 0; mat < 3; ++mat) {
            uint32_t n = (mat == 2) ? g.k : g.hidden;
            uint32_t blocks = (mat == 2) ? g.hblocks() : g.kblocks();
            size_t groups = size_t(n) * blocks;
            size_t dbytes = groups * (shared ? 32 : 16);
            size_t sbytes = shared ? size_t((n + 31) / 32) * blocks : groups;
            auto& d = w.data[mat][e];
            auto& s = w.scales[mat][e];
            d.resize(dbytes);
            s.resize(sbytes);
            for (size_t i = 0; i < dbytes; ++i) {
                uint8_t b = uint8_t(hash4(0x5EEDu, uint32_t(e * 3 + mat), uint32_t(i), 0xDA7Au));
                if (shared && (b & 0x7f) == 0x7f) b ^= 0x01;
                d[i] = b;
            }
            for (size_t i = 0; i < sbytes; ++i)
                s[i] = uint8_t(120 + (hash4(0x5CA1Eu, uint32_t(e * 3 + mat), uint32_t(i), 3u) % 15));
            if (with_u2 && !shared) {
                size_t nwords = (groups + 15) / 16;
                auto& codes = w.u2_codes[mat][e];
                codes.resize(nwords);
                for (size_t i = 0; i < nwords; ++i)
                    codes[i] = hash4(0xC0DEu, uint32_t(e * 3 + mat), uint32_t(i), 9u);
                size_t pages = (groups + 1023) / 1024;
                auto& pg = w.u2_pages[mat][e];
                pg.resize(pages);
                auto& ex = w.u2_exceptions[mat][e];
                ex.resize(pages * 32);
                for (size_t p = 0; p < pages; ++p) {
                    pg[p] = uint32_t(p * 32);
                    for (uint32_t j = 0; j < 32; ++j) {
                        ex[p * 32 + j].mask = (j == 0) ? 1u : 0u;
                        ex[p * 32 + j].base = 0;
                    }
                }
                w.u2_values[mat][e].assign(1, 0x7d);
            }
        }
    });
    return w;
}

uint64_t weight_bytes_routed(const Geometry& g, uint32_t mat, bool u2) {
    uint32_t n = (mat == 2) ? g.k : g.hidden;
    uint32_t blocks = (mat == 2) ? g.hblocks() : g.kblocks();
    uint64_t groups = uint64_t(n) * blocks;
    if (!u2) return groups * 16 + groups;
    uint64_t codes = ((groups + 15) / 16) * 4;
    uint64_t pages = (groups + 1023) / 1024;
    return groups * 16 + codes + 4 + pages * 4 + pages * 32 * 8 + 1;
}

uint64_t weight_bytes_shared(const Geometry& g, uint32_t mat) {
    uint32_t n = (mat == 2) ? g.k : g.hidden;
    uint32_t blocks = (mat == 2) ? g.hblocks() : g.kblocks();
    uint64_t groups = uint64_t(n) * blocks;
    return groups * 32 + uint64_t((n + 31) / 32) * blocks;
}

uint64_t host_weights_total_bytes(const HostWeights& w) {
    uint64_t total = 0;
    for (uint32_t mat = 0; mat < 3; ++mat) {
        for (const auto& d : w.data[mat]) total += d.size();
        for (const auto& s : w.scales[mat]) total += s.size();
        if (w.with_u2) {
            for (const auto& c : w.u2_codes[mat]) total += c.size() * 4;
            for (const auto& p : w.u2_pages[mat]) total += p.size() * 4;
            for (const auto& e : w.u2_exceptions[mat]) total += e.size() * sizeof(U2Exception);
            for (const auto& v : w.u2_values[mat]) total += v.size();
        }
    }
    return total;
}

// ---------------------------------------------------------------------------
// Grouped CSR
// ---------------------------------------------------------------------------
Csr make_csr(const Geometry& g, uint32_t m, const std::vector<uint32_t>& ids) {
    Csr c;
    c.counts.assign(g.experts, 0);
    c.offsets.assign(g.experts + 1, 0);
    for (uint32_t j = 0; j < m * kTopK; ++j)
        if (ids[j] < g.experts) c.counts[ids[j]]++;
    uint32_t run = 0;
    for (uint32_t e = 0; e < g.experts; ++e) {
        c.offsets[e] = run;
        run += c.counts[e];
    }
    c.offsets[g.experts] = run;
    c.jobs.resize(size_t(m) * kTopK);
    uint32_t pos = 0;
    for (uint32_t e = 0; e < g.experts; ++e)
        for (uint32_t j = 0; j < m * kTopK; ++j)
            if (ids[j] == e) c.jobs[pos++] = j;
    return c;
}

bool check_csr(const Csr& c, const Geometry& g, uint32_t m, const std::vector<uint32_t>& ids) {
    if (c.counts.size() != g.experts || c.offsets.size() != g.experts + 1 ||
        c.jobs.size() != size_t(m) * kTopK)
        return false;
    Csr ref = make_csr(g, m, ids);
    if (c.counts != ref.counts || c.offsets != ref.offsets || c.jobs != ref.jobs) return false;
    uint32_t run = 0;
    for (uint32_t e = 0; e < g.experts; ++e) {
        if (c.offsets[e] != run || c.offsets[e + 1] - c.offsets[e] != c.counts[e]) return false;
        run += c.counts[e];
    }
    return c.offsets[g.experts] == m * kTopK;
}

// ---------------------------------------------------------------------------
// Wide schedule parse + validation
// ---------------------------------------------------------------------------
namespace {
uint32_t rd_u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
uint16_t rd_u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}
} // namespace

WideSchedule parse_wide_schedule(const uint8_t* bytes, size_t len, const Geometry&, uint32_t) {
    WideSchedule s;
    if (!bytes || len < kWideScheduleBytes) return s;
    s.count = rd_u32(bytes + 0);
    s.jobs_total = rd_u32(bytes + 4);
    s.long_count = rd_u32(bytes + 8);
    s.reserved = rd_u32(bytes + 12);
    s.order.resize(kMaxWideRows);
    for (uint32_t i = 0; i < kMaxWideRows; ++i) s.order[i] = rd_u32(bytes + 16 + 4 * i);
    s.counts.resize(kMaxWideExperts + 1);
    for (uint32_t i = 0; i <= kMaxWideExperts; ++i)
        s.counts[i] = rd_u32(bytes + 2320 + 4 * i);
    s.jobs.resize(size_t(kMaxWideRows) * kTopK);
    for (uint32_t i = 0; i < kMaxWideRows * kTopK; ++i)
        s.jobs[i] = rd_u32(bytes + 3860 + 4 * i);
    s.slabs.resize(kMaxWideSlabs);
    for (uint32_t i = 0; i < kMaxWideSlabs; ++i) {
        const uint8_t* p = bytes + 17684 + 8 * i;
        s.slabs[i].id = rd_u32(p);
        s.slabs[i].begin = rd_u16(p + 4);
        s.slabs[i].count = rd_u16(p + 6);
    }
    return s;
}

ScheduleCheck validate_wide_schedule(const WideSchedule& s, const Geometry& g, uint32_t m,
                                     const std::vector<uint32_t>& ids) {
    ScheduleCheck c;
    c.expert_counts.assign(g.experts, 0);
    c.jobs_total_ok = (s.jobs_total == m * kTopK);
    bool ids_valid = ids.size() == size_t(m) * kTopK;
    for (uint32_t j = 0; j < m * kTopK && ids_valid; ++j) {
        if (ids[j] >= g.experts) {
            ids_valid = false;
            break;
        }
        c.expert_counts[ids[j]]++;
    }
    c.live_rows_ok = ids_valid;
    uint32_t expected_slabs = 0;
    for (uint32_t e = 0; e < g.experts; ++e)
        expected_slabs += (c.expert_counts[e] + kSlabJobs - 1) / kSlabJobs;
    c.expected_slab_count = expected_slabs;
    c.slab_count = s.count;
    c.slab_count_le_438_ok = (s.count >= 1 && s.count <= kMaxWideSlabs);
    c.no_dummy_rows_ok = c.jobs_total_ok && ids_valid;

    // order bits
    c.order_ok = true;
    for (uint32_t r = 0; r < m; ++r) {
        uint32_t want = expert_order_model(ids.data() + size_t(r) * kTopK, g.experts, kTopK);
        if (want == UINT32_MAX || s.order[r] != want) {
            c.order_ok = false;
            break;
        }
    }
    // counts offsets
    c.counts_ok = (s.counts[0] == 0);
    for (uint32_t e = 0; e < g.experts && c.counts_ok; ++e) {
        if (s.counts[e + 1] - s.counts[e] != c.expert_counts[e]) c.counts_ok = false;
    }
    if (s.counts[g.experts] != m * kTopK) c.counts_ok = false;
    if (!c.counts_ok) c.no_dummy_rows_ok = false;

    // jobs permutation + ascending flat index per expert
    c.jobs_cover_ok = true;
    c.jobs_ascending_ok = true;
    std::vector<uint8_t> seen_jobs(size_t(m) * kTopK, 0);
    for (uint32_t e = 0; e < g.experts; ++e) {
        uint32_t pos = s.counts[e];
        uint32_t end = s.counts[e + 1];
        if (end > m * kTopK || pos > end) {
            c.jobs_cover_ok = false;
            break;
        }
        for (uint32_t j = 0; j < m * kTopK; ++j) {
            if (ids[j] != e) continue;
            if (pos >= end || s.jobs[pos] != j) c.jobs_ascending_ok = false;
            if (pos < end && s.jobs[pos] < m * kTopK) seen_jobs[s.jobs[pos]] = 1;
            pos++;
        }
        if (pos != end) c.jobs_ascending_ok = false;
    }
    for (uint32_t j = 0; j < m * kTopK; ++j)
        if (!seen_jobs[j]) c.jobs_cover_ok = false;

    // slabs
    c.slabs_cover_ok = true;
    c.slabs_le_64_ok = true;
    c.max_slab_count = 0;
    c.min_slab_count = UINT32_MAX;
    c.max_expert_slabs = 0;
    std::vector<uint8_t> covered(size_t(m) * kTopK, 0);
    uint32_t idx = 0;
    uint64_t slab_jobs = 0;
    for (uint32_t e = 0; e < g.experts; ++e) {
        uint32_t cnt = c.expert_counts[e];
        uint32_t nsl = (cnt + kSlabJobs - 1) / kSlabJobs;
        if (nsl > c.max_expert_slabs) c.max_expert_slabs = nsl;
        for (uint32_t k = 0; k < nsl; ++k) {
            uint32_t want_begin = s.counts[e] + k * kSlabJobs;
            uint32_t want_count = std::min<uint32_t>(kSlabJobs, cnt - k * kSlabJobs);
            if (idx >= s.count || idx >= kMaxWideSlabs) {
                c.slabs_cover_ok = false;
                break;
            }
            const WideSlab& sl = s.slabs[idx];
            if (sl.id != e || sl.begin != want_begin || sl.count != want_count)
                c.slabs_cover_ok = false;
            if (sl.count < 1 || sl.count > kSlabJobs) c.slabs_le_64_ok = false;
            c.max_slab_count = std::max<uint32_t>(c.max_slab_count, sl.count);
            c.min_slab_count = std::min<uint32_t>(c.min_slab_count, sl.count);
            if (sl.begin + sl.count > m * kTopK) {
                c.slabs_cover_ok = false;
            } else {
                for (uint32_t j = sl.begin; j < sl.begin + sl.count; ++j) {
                    uint32_t flat = s.jobs[j];
                    if (flat >= m * kTopK || covered[flat]) c.slabs_cover_ok = false;
                    else covered[flat] = 1;
                }
            }
            slab_jobs += sl.count;
            idx++;
        }
    }
    if (idx != s.count) c.slabs_cover_ok = false;
    if (slab_jobs != m * kTopK) c.no_dummy_rows_ok = false;
    if (s.count == 0) c.min_slab_count = 0;
    if (c.min_slab_count == UINT32_MAX) c.min_slab_count = 0;

    c.ok = c.jobs_total_ok && c.order_ok && c.counts_ok && c.jobs_cover_ok &&
           c.jobs_ascending_ok && c.slabs_cover_ok && c.slabs_le_64_ok &&
           c.slab_count_le_438_ok && c.no_dummy_rows_ok && c.live_rows_ok &&
           s.count == expected_slabs;
    if (!c.ok) {
        if (!c.jobs_total_ok) c.error = "jobs_total != 6*M";
        else if (!c.live_rows_ok) c.error = "invalid live row id";
        else if (!c.order_ok) c.error = "order bits mismatch";
        else if (!c.counts_ok) c.error = "expert counts/offsets mismatch";
        else if (!c.jobs_ascending_ok) c.error = "jobs not ascending per expert";
        else if (!c.jobs_cover_ok) c.error = "jobs not a permutation of 0..6M-1";
        else if (!c.slabs_cover_ok) c.error = "slabs do not match ceil(c_e/64) segments";
        else if (!c.slabs_le_64_ok) c.error = "slab count outside 1..64";
        else if (!c.slab_count_le_438_ok) c.error = "slab count outside 1..438";
        else if (s.count != expected_slabs) c.error = "slab count != sum ceil(c_e/64)";
        else c.error = "schedule invariant failed";
    }
    return c;
}

// ---------------------------------------------------------------------------
// Bitwise comparison
// ---------------------------------------------------------------------------
int lowest_set_bit(uint32_t v) {
    if (!v) return -1;
    return (v & -v) ? __builtin_ctz(v) : -1;
}

BitCompare compare_f32_rows(const float* a, const float* b, uint32_t rows, uint32_t cols) {
    BitCompare c;
    c.elements = uint64_t(rows) * cols;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t col = 0; col < cols; ++col) {
            uint32_t ua, ub;
            size_t i = size_t(r) * cols + col;
            std::memcpy(&ua, a + i, 4);
            std::memcpy(&ub, b + i, 4);
            if (ua != ub) {
                if (c.mismatch_total == 0) {
                    c.first_index = int64_t(i);
                    c.first_xor = ua ^ ub;
                    c.first_bit = lowest_set_bit(c.first_xor);
                    c.first_row = r;
                    c.first_col = col;
                    c.first_detail = "row=" + std::to_string(r) +
                                      " col=" + std::to_string(col) +
                                      " expected=" + hex32(ua) + " actual=" + hex32(ub) +
                                      " xor=" + hex32(c.first_xor);
                }
                c.mismatch_total++;
            }
        }
    }
    return c;
}

BitCompare compare_f32_vectors(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) {
        BitCompare c;
        c.elements = a.size();
        c.mismatch_total = a.size() + b.size() + 1;
        c.first_detail = "size mismatch " + std::to_string(a.size()) + " vs " +
                         std::to_string(b.size());
        return c;
    }
    if (a.empty()) return BitCompare{};
    return compare_f32_rows(a.data(), b.data(), 1, uint32_t(a.size()));
}

BitCompare compare_u16_vectors(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    BitCompare c;
    if (a.size() != b.size()) {
        c.elements = a.size();
        c.mismatch_total = a.size() + b.size() + 1;
        c.first_detail = "size mismatch";
        return c;
    }
    c.elements = a.size();
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            if (c.mismatch_total == 0) {
                c.first_index = int64_t(i);
                c.first_xor = uint32_t(a[i] ^ b[i]);
                c.first_bit = lowest_set_bit(c.first_xor);
                c.first_detail = "index=" + std::to_string(i) + " expected=" + hex16(a[i]) +
                                 " actual=" + hex16(b[i]) + " xor=" + hex16(uint16_t(c.first_xor));
            }
            c.mismatch_total++;
        }
    }
    return c;
}

BitCompare compare_bytes(const uint8_t* a, const uint8_t* b, size_t n) {
    BitCompare c;
    c.elements = n;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            if (c.mismatch_total == 0) {
                c.first_index = int64_t(i);
                c.first_xor = uint32_t(a[i] ^ b[i]);
                c.first_bit = lowest_set_bit(c.first_xor);
                c.first_detail = "byte=" + std::to_string(i) + " expected=" + hex16(a[i]) +
                                 " actual=" + hex16(b[i]);
            }
            c.mismatch_total++;
        }
    }
    return c;
}

BitCompare compose_partials_check(const uint16_t* partial, const uint32_t* order,
                                  const float* y_ref, uint32_t m, uint32_t k) {
    BitCompare c;
    c.elements = uint64_t(m) * k;
    for (uint32_t r = 0; r < m; ++r) {
        uint32_t ord = order[r];
        for (uint32_t col = 0; col < k; ++col) {
            float sum = 0.f;
            uint32_t o = ord;
            for (uint32_t j = 0; j < kTopK; ++j, o >>= 3) {
                uint32_t slot = o & 7;
                sum += hm::expand(partial[size_t(m + r * kTopK + slot) * k + col]);
            }
            sum = sum + hm::expand(partial[size_t(r) * k + col]);
            uint32_t ua, ub;
            std::memcpy(&ua, &sum, 4);
            std::memcpy(&ub, y_ref + size_t(r) * k + col, 4);
            if (ua != ub) {
                if (c.mismatch_total == 0) {
                    c.first_index = int64_t(size_t(r) * k + col);
                    c.first_xor = ua ^ ub;
                    c.first_bit = lowest_set_bit(c.first_xor);
                    c.first_row = r;
                    c.first_col = col;
                    c.first_detail = "row=" + std::to_string(r) + " col=" + std::to_string(col) +
                                     " composed=" + hex32(ua) + " expected=" + hex32(ub);
                }
                c.mismatch_total++;
            }
        }
    }
    return c;
}

BitCompare compare_mid_vs_ref(const uint8_t* wide_mid,
                              const std::vector<std::vector<uint8_t>>& ref_groups,
                              const Geometry& g, uint32_t m) {
    BitCompare c;
    uint32_t hb = g.hblocks(), kb = g.kblocks();
    size_t group_bytes = kGroupBytes;
    c.elements = uint64_t(7) * m * hb * group_bytes;
    for (uint32_t r = 0; r < m; ++r) {
        if (ref_groups[r].size() < (size_t(kb) + 7 * hb) * group_bytes) {
            c.mismatch_total += 1;
            c.first_detail = "reference groups buffer too small";
            return c;
        }
        for (uint32_t slot = 0; slot <= 6; ++slot) {
            uint32_t wide_row = (slot == 6) ? r : (m + r * kTopK + slot);
            const uint8_t* wm = wide_mid + (size_t(wide_row) * hb) * group_bytes;
            const uint8_t* rm = ref_groups[r].data() + (size_t(kb) + size_t(slot) * hb) * group_bytes;
            for (uint32_t b = 0; b < hb; ++b) {
                for (size_t o = 0; o < group_bytes; ++o) {
                    size_t i = (size_t(wide_row) * hb + b) * group_bytes + o;
                    if (wm[b * group_bytes + o] != rm[b * group_bytes + o]) {
                        if (c.mismatch_total == 0) {
                            c.first_index = int64_t(i);
                            c.first_xor = uint32_t(wm[b * group_bytes + o] ^ rm[b * group_bytes + o]);
                            c.first_bit = lowest_set_bit(c.first_xor);
                            c.first_row = r;
                            c.first_col = b;
                            c.first_detail = "row=" + std::to_string(r) + " slot=" +
                                             std::to_string(slot) + " block=" + std::to_string(b) +
                                             " byte=" + std::to_string(o);
                        }
                        c.mismatch_total++;
                    }
                }
            }
        }
    }
    return c;
}

BitCompare compare_input_vs_ref(const uint8_t* wide_input,
                                const std::vector<std::vector<uint8_t>>& ref_groups,
                                const Geometry& g, uint32_t m) {
    BitCompare c;
    uint32_t kb = g.kblocks();
    size_t group_bytes = kGroupBytes;
    c.elements = uint64_t(m) * kb * group_bytes;
    for (uint32_t r = 0; r < m; ++r) {
        if (ref_groups[r].size() < size_t(kb) * group_bytes) {
            c.mismatch_total += 1;
            c.first_detail = "reference groups buffer too small";
            return c;
        }
        const uint8_t* wi = wide_input + size_t(r) * kb * group_bytes;
        const uint8_t* ri = ref_groups[r].data();
        for (size_t i = 0; i < size_t(kb) * group_bytes; ++i) {
            if (wi[i] != ri[i]) {
                if (c.mismatch_total == 0) {
                    c.first_index = int64_t(size_t(r) * kb * group_bytes + i);
                    c.first_xor = uint32_t(wi[i] ^ ri[i]);
                    c.first_bit = lowest_set_bit(c.first_xor);
                    c.first_row = r;
                    c.first_col = uint32_t(i / group_bytes);
                    c.first_detail = "row=" + std::to_string(r) + " block=" +
                                     std::to_string(i / group_bytes) + " byte=" +
                                     std::to_string(i % group_bytes);
                }
                c.mismatch_total++;
            }
        }
    }
    return c;
}

// ---------------------------------------------------------------------------
// Statistics
// ---------------------------------------------------------------------------
namespace {
double median_sorted(const std::vector<double>& s) {
    size_t n = s.size();
    if (!n) return 0.0;
    if (n & 1) return s[n / 2];
    return 0.5 * (s[n / 2 - 1] + s[n / 2]);
}
double quantile_sorted(const std::vector<double>& s, double q) {
    if (s.empty()) return 0.0;
    if (s.size() == 1) return s[0];
    double pos = q * double(s.size() - 1);
    size_t lo = size_t(std::floor(pos));
    size_t hi = size_t(std::ceil(pos));
    if (lo == hi) return s[lo];
    double frac = pos - double(lo);
    return s[lo] * (1.0 - frac) + s[hi] * frac;
}
} // namespace

Stats compute_stats(const std::vector<double>& values, uint64_t bootstrap_seed,
                    uint32_t bootstrap_resamples) {
    Stats st;
    st.n = values.size();
    if (values.empty()) return st;
    std::vector<double> s = values;
    std::sort(s.begin(), s.end());
    st.median = median_sorted(s);
    st.min = s.front();
    st.max = s.back();
    double sum = 0.0;
    for (double v : values) sum += v;
    st.mean = sum / double(values.size());
    if (values.size() > 1) {
        double ss = 0.0;
        for (double v : values) {
            double d = v - st.mean;
            ss += d * d;
        }
        st.stdev = std::sqrt(ss / double(values.size() - 1));
    }
    std::vector<double> dev;
    dev.reserve(values.size());
    for (double v : values) dev.push_back(std::fabs(v - st.median));
    std::sort(dev.begin(), dev.end());
    st.mad = median_sorted(dev);
    if (values.size() == 1 || bootstrap_resamples == 0) {
        st.ci95_lo = st.median;
        st.ci95_hi = st.median;
        return st;
    }
    SplitMix64 rng(bootstrap_seed ^ (uint64_t(values.size()) * 0x9e3779b97f4a7c15ull));
    std::vector<double> meds;
    meds.reserve(bootstrap_resamples);
    std::vector<double> sample(values.size());
    for (uint32_t b = 0; b < bootstrap_resamples; ++b) {
        for (size_t i = 0; i < values.size(); ++i)
            sample[i] = values[size_t(rng.next_u64() % values.size())];
        std::sort(sample.begin(), sample.end());
        meds.push_back(median_sorted(sample));
    }
    std::sort(meds.begin(), meds.end());
    st.ci95_lo = quantile_sorted(meds, 0.025);
    st.ci95_hi = quantile_sorted(meds, 0.975);
    return st;
}

bool paired_ratios(const std::vector<double>& num, const std::vector<double>& den,
                   std::vector<double>& out) {
    if (num.size() != den.size()) return false;
    out.resize(num.size());
    for (size_t i = 0; i < num.size(); ++i) {
        if (!(den[i] > 0.0) || !std::isfinite(num[i]) || !std::isfinite(den[i])) return false;
        out[i] = num[i] / den[i];
    }
    return true;
}

// ---------------------------------------------------------------------------
// Counterbalanced round schedule
// ---------------------------------------------------------------------------
namespace {
const std::array<std::array<uint32_t, 3>, 6> kBase3 = {{
    {{0, 1, 2}},
    {{0, 2, 1}},
    {{1, 0, 2}},
    {{1, 2, 0}},
    {{2, 0, 1}},
    {{2, 1, 0}},
}};
const std::array<std::array<uint32_t, 2>, 2> kBase2 = {{{{0, 1}}, {{1, 0}}}};
} // namespace

std::vector<RoundPlan> make_round_schedule(uint32_t rounds, uint32_t path_count,
                                           std::string& err) {
    if (rounds < 10) {
        err = "rounds must be >= 10 (>=10 counterbalanced interleaved rounds)";
        return {};
    }
    if (rounds > 4096) {
        err = "rounds too large (max 4096)";
        return {};
    }
    if (path_count < 1 || path_count > 3) {
        err = "path_count must be 1..3";
        return {};
    }
    if (path_count == 3 && rounds % 6 != 0) {
        err = "rounds must be a multiple of 6 for exact 3-path counterbalance";
        return {};
    }
    if (path_count == 2 && rounds % 2 != 0) {
        err = "rounds must be even for exact 2-path counterbalance";
        return {};
    }
    std::vector<RoundPlan> plan;
    plan.reserve(rounds);
    if (path_count == 1) {
        for (uint32_t r = 0; r < rounds; ++r) {
            RoundPlan p;
            p.round = r;
            p.order = {0};
            plan.push_back(p);
        }
        return plan;
    }
    if (path_count == 2) {
        for (uint32_t r = 0; r < rounds; ++r) {
            RoundPlan p;
            p.round = r;
            p.order = {kBase2[r % 2][0], kBase2[r % 2][1]};
            plan.push_back(p);
        }
        return plan;
    }
    for (uint32_t r = 0; r < rounds; ++r) {
        RoundPlan p;
        p.round = r;
        const auto& b = kBase3[r % 6];
        p.order = {b[0], b[1], b[2]};
        plan.push_back(p);
    }
    return plan;
}

ScheduleBalance balance_schedule(const std::vector<RoundPlan>& schedule, uint32_t path_count) {
    ScheduleBalance b;
    b.samples_per_path = uint32_t(schedule.size());
    b.path_count = path_count;
    b.position_counts.assign(path_count, std::vector<uint32_t>(path_count, 0));
    b.pair_order_counts.assign(path_count, std::vector<uint32_t>(path_count, 0));
    for (const auto& p : schedule) {
        if (p.order.size() != path_count) continue;
        for (uint32_t pos = 0; pos < path_count; ++pos) {
            uint32_t a = p.order[pos];
            if (a >= path_count) continue;
            b.position_counts[a][pos]++;
            for (uint32_t q = pos + 1; q < path_count; ++q) {
                uint32_t c = p.order[q];
                if (c < path_count) b.pair_order_counts[a][c]++;
            }
        }
    }
    uint32_t max_pos = 0, max_pair = 0;
    for (uint32_t a = 0; a < path_count; ++a) {
        uint32_t mn = UINT32_MAX, mx = 0;
        for (uint32_t pos = 0; pos < path_count; ++pos) {
            mn = std::min(mn, b.position_counts[a][pos]);
            mx = std::max(mx, b.position_counts[a][pos]);
        }
        if (mn == UINT32_MAX) mn = 0;
        max_pos = std::max(max_pos, mx - mn);
    }
    for (uint32_t a = 0; a < path_count; ++a)
        for (uint32_t c = 0; c < path_count; ++c)
            if (a != c)
                max_pair = std::max(max_pair, uint32_t(std::abs(int(b.pair_order_counts[a][c]) -
                                                               int(b.pair_order_counts[c][a]))));
    b.max_position_imbalance = max_pos;
    b.max_pair_imbalance = max_pair;
    return b;
}

// ---------------------------------------------------------------------------
// Bandwidth model
// ---------------------------------------------------------------------------
uint32_t expert_rows_for_grouped(uint32_t m, uint32_t experts) {
    if (6 * m <= 16 * experts) return 16;
    return 6 * m < 32 * experts ? 32 : 64;
}

BandwidthModel bandwidth_model(const Geometry& g, uint32_t m, const std::string& path,
                               const std::vector<uint32_t>& expert_counts,
                               const std::vector<uint32_t>& ids, bool u2) {
    BandwidthModel bm;
    uint64_t shared_bytes = 0;
    for (uint32_t mat = 0; mat < 3; ++mat) shared_bytes += weight_bytes_shared(g, mat);
    uint64_t routed_total = 0;
    for (uint32_t e = 0; e < g.experts && e < expert_counts.size(); ++e) {
        uint64_t per = 0;
        for (uint32_t mat = 0; mat < 3; ++mat) per += weight_bytes_routed(g, mat, u2);
        uint32_t c = expert_counts[e];
        if (path == "wide")
            routed_total += uint64_t((c + kSlabJobs - 1) / kSlabJobs) * per;
        else if (path == "grouped") {
            uint32_t rows = expert_rows_for_grouped(m, g.experts);
            routed_total += uint64_t((c + rows - 1) / rows) * per;
        }
    }
    if (path == "wide") {
        bm.weights_bytes = routed_total + uint64_t((m + kSlabJobs - 1) / kSlabJobs) * shared_bytes;
    } else if (path == "grouped") {
        bm.weights_bytes = routed_total + uint64_t((m + 63) / 64) * shared_bytes;
    } else {
        // m1_serial: one persistent_fast launch per row (6 routed + shared).
        (void)ids;
        uint64_t per_row_routed = 0;
        for (uint32_t mat = 0; mat < 3; ++mat) per_row_routed += weight_bytes_routed(g, mat, u2);
        bm.weights_bytes = uint64_t(m) * (kTopK * per_row_routed + shared_bytes);
    }
    bm.x_bytes = uint64_t(m) * g.k * 2;
    bm.y_bytes = uint64_t(m) * g.k * 4;
    bm.total_bytes = bm.weights_bytes + bm.x_bytes + bm.y_bytes;
    return bm;
}

double gbps_from_bytes(uint64_t bytes, double ms) {
    if (!(ms > 0.0) || !std::isfinite(ms)) return 0.0;
    return double(bytes) / (ms * 1e6);
}

// ---------------------------------------------------------------------------
// Scratch formulas + memory budget
// ---------------------------------------------------------------------------
uint64_t wide_scratch_formula(uint32_t m, uint32_t k, uint32_t hidden, uint32_t experts,
                              uint32_t topk) {
    if (m < 2 || m > kMaxWideRows || topk != kTopK || experts < topk || experts > kMaxWideExperts ||
        !k || k % 32 || k > 65536 || !hidden || hidden % 32 || hidden > 65536)
        return 0;
    uint64_t jobs = uint64_t(m) * (topk + 1);
    return kWideScheduleBytes + jobs * k * 2 + ((jobs * hidden + uint64_t(m) * k) / 32) * kGroupBytes;
}

uint64_t grouped_scratch_formula(uint32_t m, uint32_t k, uint32_t hidden, uint32_t experts) {
    if (!m || m > 65535 || !k || k % 32 || k > 65536 || !hidden || hidden % 32 || hidden > 65536 ||
        experts < 6 || experts > 512)
        return 0;
    uint32_t active = 6 * m < experts ? 6 * m : experts;
    uint32_t rows = expert_rows_for_grouped(m, experts);
    uint32_t tile_limit = active + (6 * m - active) / rows;
    uint32_t tile_cap;
    if (6 * m <= 16 * experts) {
        tile_cap = tile_limit;
    } else {
        uint32_t dense = experts + (6 * m + 31) / 32;
        tile_cap = dense < 2 * experts ? 2 * experts : dense;
    }
    return uint64_t(m) * (2 * (6 * uint64_t(k) + 7 * uint64_t(hidden)) +
                          4 * (7 * uint64_t(hidden / 32) + 7)) +
           4 + uint64_t(tile_cap) * 12;
}

MemoryBudget compute_memory_budget(const Geometry& g, uint32_t max_m, bool with_u2) {
    MemoryBudget b;
    HostWeights w = make_host_weights(g, with_u2);
    b.host_weights_bytes = host_weights_total_bytes(w);
    b.device_weights_bytes = b.host_weights_bytes;
    b.wide_scratch_bytes = wide_scratch_formula(max_m, g.k, g.hidden, g.experts, g.topk);
    // Installed dedup scratch at chunk size min(64, max_m); schedule bytes are
    // 9296 for m<=16 and 135440 for m>16.
    uint32_t cm = std::min<uint32_t>(max_m, kMaxDecodeDedupRows);
    if (cm >= 1) {
        uint64_t sched = cm <= 16 ? 9296 : 135440;
        uint64_t jobs = uint64_t(cm) * (g.topk + 1);
        b.dedup_scratch_bytes = sched + jobs * g.k * 2 +
                                ((jobs * g.hidden + uint64_t(cm) * g.k) / 32) * kGroupBytes;
    }
    uint64_t per_row_groups = uint64_t(g.kblocks() + 7 * g.hblocks()) * kGroupBytes + 7 * 4;
    b.m1_groups_bytes = uint64_t(max_m) * ((per_row_groups + 255) & ~uint64_t(255));
    b.grouped_scratch_bytes = grouped_scratch_formula(max_m, g.k, g.hidden, g.experts);
    b.outputs_bytes = 4 * uint64_t(max_m) * g.k * 4 + uint64_t(max_m) * g.k * 2 +
                      uint64_t(max_m) * kTopK * 8 +
                      (uint64_t(max_m) * g.experts * 4 + uint64_t(g.experts) * 4) +
                      (uint64_t(max_m) * kTopK * 4 * 2 + uint64_t(g.experts + 1) * 4) +
                      4 * 1024 * 1024;
    b.misc_bytes = 16ull * 1024 * 1024;
    b.hip_overhead_bytes = 1ull << 30;
    b.total_peak_bytes = b.host_weights_bytes + b.device_weights_bytes + b.wide_scratch_bytes +
                         b.dedup_scratch_bytes + b.m1_groups_bytes + b.grouped_scratch_bytes +
                         b.outputs_bytes + b.misc_bytes + b.hip_overhead_bytes;
    return b;
}

// ---------------------------------------------------------------------------
// Status / exit-code contract
// ---------------------------------------------------------------------------
OverallStatus decide_overall(const StatusFlags& f) {
    if (f.dry_run || f.wrong_arch_or_usage) return OverallStatus::NotRun;
    if (f.hip_error) return OverallStatus::HipError;
    if (f.parity_fail) return OverallStatus::ParityFail;
    if (f.verify_only) return OverallStatus::Incomplete;
    if (f.incomplete || !f.bench_expected || !f.timings_ok) return OverallStatus::Incomplete;
    return OverallStatus::MeasuredSuccess;
}

const char* status_name(OverallStatus s) {
    switch (s) {
    case OverallStatus::MeasuredSuccess: return "measured_success";
    case OverallStatus::NotRun: return "not_run";
    case OverallStatus::Incomplete: return "incomplete";
    case OverallStatus::ParityFail: return "parity_fail";
    case OverallStatus::HipError: return "hip_error";
    }
    return "hip_error";
}

int exit_code_for(OverallStatus s) {
    switch (s) {
    case OverallStatus::MeasuredSuccess: return 0;
    case OverallStatus::NotRun: return 2;
    case OverallStatus::Incomplete: return 3;
    case OverallStatus::ParityFail: return 4;
    case OverallStatus::HipError: return 5;
    }
    return 5;
}

} // namespace halo46
