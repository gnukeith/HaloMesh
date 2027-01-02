// Strict, allocation-light JSON reader used by the ML5 loader.
// Dev-machine host code only: no GPU, no network, no external dependency.
//
// Deliberately strict.  Anything the grammar does not allow is an error, so a
// malformed header can never be partially published.
//
// Each object owns one contiguous block of members and each array one
// contiguous block of elements.  Nested values append their own blocks, so a
// parent's children never alias a child's.
#ifndef HM_ML5_JSON_H
#define HM_ML5_JSON_H

#include <cerrno>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace hml5 {

enum JType : uint8_t { J_NULL = 0, J_BOOL = 1, J_NUM = 2, J_STR = 3, J_ARR = 4, J_OBJ = 5 };

struct JMember {
    uint32_t koff, klen, node;
};

struct JVal {
    uint8_t t = J_NULL;
    bool b = false;
    bool isint = false;
    double d = 0.0;
    int64_t i = 0;
    uint32_t soff = 0, slen = 0;   // string payload inside JDoc::arena
    uint32_t first = 0, count = 0; // members (object) or elems (array)
};

class JDoc {
public:
    std::vector<JVal> v;
    std::vector<JMember> m;
    std::vector<uint32_t> e;
    std::string arena;

    static constexpr int kMaxDepth = 32;
    static constexpr size_t kMaxNodes = 64u << 20;

    void clear() { v.clear(); m.clear(); e.clear(); arena.clear(); }

    // Parses exactly one JSON value spanning the whole [p, p+n) range.
    bool parse(const char *p, size_t n, std::string *err) {
        clear();
        const char *end = p + n;
        if (!value(p, end, 0, err)) return false;
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
        if (p != end) { if (err) *err = "trailing bytes after JSON value"; return false; }
        return true;
    }

    const JVal &root() const { return v[0]; }

    std::string_view str(const JVal &x) const {
        return std::string_view(arena.data() + x.soff, x.slen);
    }

    // -1 when absent.  Only valid on objects.
    int find(const JVal &obj, const char *key) const {
        if (obj.t != J_OBJ) return -1;
        const size_t kl = std::strlen(key);
        for (uint32_t k = 0; k < obj.count; ++k) {
            const JMember &mm = m[obj.first + k];
            if (mm.klen == kl && std::memcmp(arena.data() + mm.koff, key, kl) == 0)
                return (int)mm.node;
        }
        return -1;
    }

private:
    bool fail(std::string *err, const char *msg) { if (err) *err = msg; return false; }

    static bool hex4(const char *s, uint32_t *out) {
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s[k];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else return false;
        }
        *out = v;
        return true;
    }

    static void utf8(std::string &a, uint32_t cp) {
        if (cp < 0x80) {
            a.push_back((char)cp);
        } else if (cp < 0x800) {
            a.push_back((char)(0xC0 | (cp >> 6)));
            a.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            a.push_back((char)(0xE0 | (cp >> 12)));
            a.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            a.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            a.push_back((char)(0xF0 | (cp >> 18)));
            a.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            a.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            a.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    bool string_lit(const char *&p, const char *end, uint32_t *off, uint32_t *len,
                    std::string *err) {
        if (p >= end || *p != '"') return fail(err, "expected string");
        ++p;
        const size_t start = arena.size();
        while (true) {
            if (p >= end) return fail(err, "unterminated string");
            const unsigned char c = (unsigned char)*p;
            if (c == '"') { ++p; break; }
            if (c < 0x20) return fail(err, "control character in string");
            if (c != 0x5C) { arena.push_back((char)c); ++p; continue; }
            ++p;
            if (p >= end) return fail(err, "unterminated escape");
            const char x = *p++;
            switch (x) {
            case '"': arena.push_back('"'); break;
            case 0x5C: arena.push_back((char)0x5C); break;
            case '/': arena.push_back('/'); break;
            case 'b': arena.push_back((char)0x08); break;
            case 'f': arena.push_back((char)0x0C); break;
            case 'n': arena.push_back((char)0x0A); break;
            case 'r': arena.push_back((char)0x0D); break;
            case 't': arena.push_back((char)0x09); break;
            case 'u': {
                if (end - p < 4) return fail(err, "short unicode escape");
                uint32_t cp = 0;
                if (!hex4(p, &cp)) return fail(err, "bad unicode escape");
                p += 4;
                if (cp >= 0xD800 && cp <= 0xDBFF) {
                    if (end - p < 6 || p[0] != 0x5C || p[1] != 'u')
                        return fail(err, "unpaired surrogate");
                    uint32_t lo = 0;
                    if (!hex4(p + 2, &lo) || lo < 0xDC00 || lo > 0xDFFF)
                        return fail(err, "bad low surrogate");
                    p += 6;
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                    return fail(err, "unpaired low surrogate");
                }
                utf8(arena, cp);
                break;
            }
            default: return fail(err, "bad escape");
            }
            if (arena.size() > kMaxNodes) return fail(err, "string arena overflow");
        }
        *off = (uint32_t)start;
        *len = (uint32_t)(arena.size() - start);
        return true;
    }

    bool number(const char *&p, const char *end, JVal *out, std::string *err) {
        const char *s = p;
        if (p < end && *p == '-') ++p;
        if (p >= end) return fail(err, "truncated number");
        if (*p == '0') ++p;
        else if (*p >= '1' && *p <= '9') { while (p < end && *p >= '0' && *p <= '9') ++p; }
        else return fail(err, "bad number");
        bool integral = true;
        if (p < end && *p == '.') {
            integral = false;
            ++p;
            if (p >= end || *p < '0' || *p > '9') return fail(err, "bad fraction");
            while (p < end && *p >= '0' && *p <= '9') ++p;
        }
        if (p < end && (*p == 'e' || *p == 'E')) {
            integral = false;
            ++p;
            if (p < end && (*p == '+' || *p == '-')) ++p;
            if (p >= end || *p < '0' || *p > '9') return fail(err, "bad exponent");
            while (p < end && *p >= '0' && *p <= '9') ++p;
        }
        const size_t n = (size_t)(p - s);
        if (n == 0 || n >= 64) return fail(err, "number too long");
        char buf[64];
        std::memcpy(buf, s, n);
        buf[n] = 0;
        out->t = J_NUM;
        out->d = std::strtod(buf, nullptr);
        if (integral) {
            errno = 0;
            char *tail = nullptr;
            const long long q = std::strtoll(buf, &tail, 10);
            if (errno == 0 && tail && *tail == 0) { out->i = (int64_t)q; out->isint = true; }
        }
        return true;
    }

    bool value(const char *&p, const char *end, int depth, std::string *err) {
        if (depth > kMaxDepth) return fail(err, "JSON nesting too deep");
        if (v.size() >= kMaxNodes) return fail(err, "JSON node limit");
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
        if (p >= end) return fail(err, "unexpected end of input");
        const uint32_t self = (uint32_t)v.size();
        v.emplace_back();
        const char c = *p;

        if (c == '{') {
            ++p;
            v[self].t = J_OBJ;
            std::vector<JMember> local;
            bool any = false;
            while (true) {
                while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
                if (p < end && *p == '}') { ++p; break; }
                if (any) {
                    if (p >= end || *p != ',') return fail(err, "expected , or } in object");
                    ++p;
                    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
                }
                any = true;
                JMember mm{};
                if (!string_lit(p, end, &mm.koff, &mm.klen, err)) return false;
                while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
                if (p >= end || *p != ':') return fail(err, "expected : in object");
                ++p;
                const uint32_t before = (uint32_t)v.size();
                if (!value(p, end, depth + 1, err)) return false;
                mm.node = before;
                local.push_back(mm);
                if (local.size() > kMaxNodes) return fail(err, "JSON member limit");
            }
            const uint32_t count = (uint32_t)local.size();
            // Duplicate keys are rejected: a header must not name a tensor twice.
            if (count > 64) {
                std::unordered_set<std::string_view> seen;
                seen.reserve(count * 2);
                for (uint32_t k = 0; k < count; ++k) {
                    const JMember &mm = local[k];
                    if (!seen.insert(std::string_view(arena.data() + mm.koff, mm.klen)).second)
                        return fail(err, "duplicate object key");
                }
            } else {
                for (uint32_t a = 0; a < count; ++a)
                    for (uint32_t b = a + 1; b < count; ++b) {
                        const JMember &x = local[a], &y = local[b];
                        if (x.klen == y.klen &&
                            std::memcmp(arena.data() + x.koff, arena.data() + y.koff, x.klen) == 0)
                            return fail(err, "duplicate object key");
                    }
            }
            const uint32_t first = (uint32_t)m.size();
            m.insert(m.end(), local.begin(), local.end());
            v[self].first = first;
            v[self].count = count;
            return true;
        }

        if (c == '[') {
            ++p;
            v[self].t = J_ARR;
            std::vector<uint32_t> local;
            bool any = false;
            while (true) {
                while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
                if (p < end && *p == ']') { ++p; break; }
                if (any) {
                    if (p >= end || *p != ',') return fail(err, "expected , or ] in array");
                    ++p;
                }
                any = true;
                const uint32_t before = (uint32_t)v.size();
                if (!value(p, end, depth + 1, err)) return false;
                local.push_back(before);
                if (local.size() > kMaxNodes) return fail(err, "JSON element limit");
            }
            const uint32_t first = (uint32_t)e.size();
            e.insert(e.end(), local.begin(), local.end());
            v[self].first = first;
            v[self].count = (uint32_t)local.size();
            return true;
        }

        if (c == '"') {
            v[self].t = J_STR;
            return string_lit(p, end, &v[self].soff, &v[self].slen, err);
        }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            p += 4; v[self].t = J_BOOL; v[self].b = true; return true;
        }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            p += 5; v[self].t = J_BOOL; v[self].b = false; return true;
        }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            p += 4; v[self].t = J_NULL; return true;
        }
        return number(p, end, &v[self], err);
    }
};

} // namespace hml5

#endif
