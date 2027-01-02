#include "df2_capture.hpp"
#include "runtime_internal.hpp"

#if HM_ENABLE_DF2_CAPTURE
#include <hip/hip_runtime.h>
#endif
#include <openssl/evp.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace hmrt::df2 {

namespace {

bool set_err(std::string *err, const std::string &msg) {
    if (err) *err = msg;
    return false;
}

size_t align256(size_t bytes) { return (bytes + 255u) & ~size_t(255u); }

uint32_t rd_u32_le(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
           (uint32_t(p[3]) << 24);
}

void wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = uint8_t(v & 0xFFu);
    p[1] = uint8_t((v >> 8) & 0xFFu);
    p[2] = uint8_t((v >> 16) & 0xFFu);
    p[3] = uint8_t((v >> 24) & 0xFFu);
}

void pack_header(const Header &h, uint8_t out[sizeof(Header)]) {
    std::memcpy(out, h.magic, 8);
    wr_u32_le(out + 8, h.version);
    wr_u32_le(out + 12, h.flags);
    wr_u32_le(out + 16, h.n);
    wr_u32_le(out + 20, h.p);
    wr_u32_le(out + 24, h.teacher_k);
    wr_u32_le(out + 28, h.n_taps);
    wr_u32_le(out + 32, h.n_stages);
    wr_u32_le(out + 36, h.reserved);
    std::memcpy(out + 40, h.target_id, 32);
    std::memcpy(out + 72, h.tokenizer_id, 32);
    std::memcpy(out + 104, h.checksum, 32);
}

Header unpack_header(const uint8_t in[sizeof(Header)]) {
    Header h{};
    std::memcpy(h.magic, in, 8);
    h.version = rd_u32_le(in + 8);
    h.flags = rd_u32_le(in + 12);
    h.n = rd_u32_le(in + 16);
    h.p = rd_u32_le(in + 20);
    h.teacher_k = rd_u32_le(in + 24);
    h.n_taps = rd_u32_le(in + 28);
    h.n_stages = rd_u32_le(in + 32);
    h.reserved = rd_u32_le(in + 36);
    std::memcpy(h.target_id, in + 40, 32);
    std::memcpy(h.tokenizer_id, in + 72, 32);
    std::memcpy(h.checksum, in + 104, 32);
    return h;
}

bool ends_with(const std::string &s, const char *suffix) {
    const size_t slen = std::strlen(suffix);
    return s.size() > slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

bool check_picks_row(const int32_t *picks, uint32_t abs_pos, std::string *err) {
    const uint32_t time_limit = abs_pos + 1u;
    const uint32_t expected_valid = std::min<uint32_t>(time_limit, uint32_t(kIndexTopK));
    std::array<int32_t, kIndexTopK> seen{};
    uint32_t n_valid = 0;
    for (int i = 0; i < kIndexTopK; ++i) {
        const int32_t v = picks[i];
        if (v < -1 || (v >= 0 && uint32_t(v) >= time_limit))
            return set_err(err, "noncausal pick detected");
        if (v >= 0) seen[n_valid++] = v;
    }
    if (n_valid != expected_valid) return set_err(err, "missing causal picks");
    std::sort(seen.begin(), seen.begin() + n_valid);
    for (uint32_t i = 1; i < n_valid; ++i) {
        if (seen[i] == seen[i - 1]) return set_err(err, "duplicate pick detected");
    }
    return true;
}

// Strict, bounded JSON reader for the capture authorization manifest.
// Rejects duplicate object keys, non-integer numbers, malformed strings,
// deep nesting, and trailing data.
struct JsonValue {
    enum Kind { Null, Bool, Int, String, Array, Object } kind = Null;
    bool boolean = false;
    int64_t integer = 0;
    std::string text;
    std::vector<JsonValue> array;
    struct Member {
        std::string key;
        std::unique_ptr<JsonValue> value;
    };
    std::vector<Member> object;

    const JsonValue *find(const std::string &key) const {
        if (kind != Object) return nullptr;
        for (const auto &m : object)
            if (m.key == key) return m.value.get();
        return nullptr;
    }
};

struct JsonParser {
    const std::string &s;
    size_t p = 0;
    std::string *err;
    JsonParser(const std::string &text, std::string *error) : s(text), err(error) {}

    [[noreturn]] void fail(const char *msg) {
        std::string detail = std::string("manifest JSON error at byte ") + std::to_string(p) +
                             ": " + msg;
        throw std::runtime_error(detail);
    }
    void skip() {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t'))
            ++p;
    }
    bool consume(char c) {
        if (p < s.size() && s[p] == c) {
            ++p;
            return true;
        }
        return false;
    }
    void expect(char c) {
        if (!consume(c)) fail("unexpected character");
    }
    static void put_utf8(std::string &out, uint32_t cp) {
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
        if (p + 4 > s.size()) fail("truncated unicode escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s[p++];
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
        while (p < s.size()) {
            unsigned char c = static_cast<unsigned char>(s[p++]);
            if (c == '"') return out;
            if (c < 0x20) fail("unescaped control character in string");
            if (c != '\\') {
                out.push_back(char(c));
                continue;
            }
            if (p >= s.size()) fail("truncated string escape");
            char e = s[p++];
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
                    if (p + 2 > s.size() || s[p] != '\\' || s[p + 1] != 'u')
                        fail("bad surrogate pair");
                    p += 2;
                    uint32_t lo = hex4();
                    if (lo < 0xdc00 || lo > 0xdfff) fail("bad surrogate pair");
                    cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
                } else if (cp >= 0xdc00 && cp <= 0xdfff) {
                    fail("unpaired low surrogate");
                }
                put_utf8(out, cp);
                break;
            }
            default: fail("bad string escape");
            }
        }
        fail("unterminated string");
    }
    JsonValue value(int depth) {
        if (depth > 32) fail("nesting too deep");
        skip();
        if (p >= s.size()) fail("unexpected end");
        char c = s[p];
        JsonValue v;
        if (c == '{') {
            ++p;
            v.kind = JsonValue::Object;
            skip();
            if (consume('}')) return v;
            for (;;) {
                skip();
                std::string key = string_literal();
                if (v.find(key)) fail("duplicate object key");
                skip();
                expect(':');
                JsonValue member = value(depth + 1);
                JsonValue::Member entry;
                entry.key = std::move(key);
                entry.value = std::make_unique<JsonValue>(std::move(member));
                v.object.push_back(std::move(entry));
                skip();
                if (consume('}')) return v;
                expect(',');
            }
        }
        if (c == '[') {
            ++p;
            v.kind = JsonValue::Array;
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
            v.kind = JsonValue::String;
            v.text = string_literal();
            return v;
        }
        if (c == 't') {
            if (s.compare(p, 4, "true") != 0) fail("bad literal");
            p += 4;
            v.kind = JsonValue::Bool;
            v.boolean = true;
            return v;
        }
        if (c == 'f') {
            if (s.compare(p, 5, "false") != 0) fail("bad literal");
            p += 5;
            v.kind = JsonValue::Bool;
            v.boolean = false;
            return v;
        }
        if (c == 'n') {
            if (s.compare(p, 4, "null") != 0) fail("bad literal");
            p += 4;
            v.kind = JsonValue::Null;
            return v;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const size_t start = p;
            bool neg = consume('-');
            if (p >= s.size() || s[p] < '0' || s[p] > '9') fail("bad integer");
            if (s[p] == '0') {
                ++p;
                if (p < s.size() && s[p] >= '0' && s[p] <= '9') fail("leading zero integer");
            } else {
                while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
            }
            if (p < s.size() && (s[p] == '.' || s[p] == 'e' || s[p] == 'E'))
                fail("non-integer number");
            std::string lex = s.substr(start, p - start);
            if (neg && lex == "-0") fail("ambiguous negative zero");
            size_t used = 0;
            long long parsed = 0;
            try {
                parsed = std::stoll(lex, &used, 10);
            } catch (...) {
                fail("integer out of range");
            }
            if (used != lex.size()) fail("bad integer");
            v.kind = JsonValue::Int;
            v.integer = int64_t(parsed);
            return v;
        }
        fail("unexpected value");
    }
    bool parse(JsonValue &out) {
        try {
            skip();
            out = value(0);
            skip();
            if (p != s.size()) fail("trailing data");
            return true;
        } catch (const std::exception &e) {
            if (err) *err = e.what();
            return false;
        }
    }
};

bool json_exact_keys(const JsonValue &obj, const char *const *keys, size_t count,
                     std::string *err, const char *what) {
    if (obj.kind != JsonValue::Object) return set_err(err, std::string(what) + " must be an object");
    if (obj.object.size() != count)
        return set_err(err, std::string(what) + " has missing or unexpected fields");
    for (size_t i = 0; i < count; ++i) {
        if (!obj.find(keys[i]))
            return set_err(err, std::string(what) + " missing field: " + keys[i]);
    }
    return true;
}

bool json_string_field(const JsonValue &obj, const char *key, std::string &out,
                       std::string *err, const char *what) {
    const JsonValue *v = obj.find(key);
    if (!v || v->kind != JsonValue::String)
        return set_err(err, std::string(what) + "." + key + " must be a string");
    out = v->text;
    return true;
}

bool json_int_field(const JsonValue &obj, const char *key, int64_t &out, std::string *err,
                    const char *what) {
    const JsonValue *v = obj.find(key);
    if (!v || v->kind != JsonValue::Int)
        return set_err(err, std::string(what) + "." + key + " must be an integer");
    out = v->integer;
    return true;
}

bool json_bool_field(const JsonValue &obj, const char *key, bool &out, std::string *err,
                     const char *what) {
    const JsonValue *v = obj.find(key);
    if (!v || v->kind != JsonValue::Bool)
        return set_err(err, std::string(what) + "." + key + " must be a boolean");
    out = v->boolean;
    return true;
}

bool is_hex64_lower(const std::string &s);
bool any_nonzero(const std::array<uint8_t, 32> &v);

bool strict_hex32(const std::string &s, std::array<uint8_t, 32> &out) {
    if (!is_hex64_lower(s)) return false;
    return parse_hex32(s.c_str(), out);
}

bool check_teacher_row(const int32_t *ids, const float *lp, uint32_t tk, std::string *err) {
    std::vector<int32_t> sorted_ids(tk);
    double sum_p = 0.0;
    for (uint32_t j = 0; j < tk; ++j) {
        if (ids[j] < 0 || ids[j] >= kVocab) return set_err(err, "out-of-range teacher_id");
        sorted_ids[j] = ids[j];
        if (!std::isfinite(lp[j]) || lp[j] > 1e-6f) return set_err(err, "invalid teacher_logp");
        if (j > 0 && lp[j] > lp[j - 1] + 1e-6f) return set_err(err, "unsorted teacher_logp");
        sum_p += std::exp(double(lp[j]));
    }
    if (!std::isfinite(lp[tk]) || lp[tk] > 1e-6f) return set_err(err, "invalid tail teacher_logp");
    sum_p += std::exp(double(lp[tk]));
    if (!(sum_p > 0.0) || std::abs(std::log(sum_p)) >= 2e-5)
        return set_err(err, "unnormalized teacher_logp");
    std::sort(sorted_ids.begin(), sorted_ids.end());
    for (uint32_t j = 1; j < tk; ++j) {
        if (sorted_ids[j] == sorted_ids[j - 1]) return set_err(err, "duplicate teacher_id");
    }
    return true;
}

bool all_bf16_finite(const uint16_t *data, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (!bf16_isfinite(data[i])) return false;
    }
    return true;
}

bool any_u16_nonzero(const uint16_t *data, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (data[i] != 0) return true;
    }
    return false;
}

bool sha256_bytes_raw(const uint8_t *data, size_t len, uint8_t out[32]) {
    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    if (!ctx) return false;
    unsigned int out_len = 0;
    bool ok = EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) == 1 &&
              (len == 0 || EVP_DigestUpdate(ctx, data, len) == 1) &&
              EVP_DigestFinal_ex(ctx, out, &out_len) == 1 && out_len == 32u;
    EVP_MD_CTX_free(ctx);
    return ok;
}

bool is_hex64_lower(const std::string &s) {
    if (s.size() != 64) return false;
    for (char c : s)
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    return true;
}

bool any_nonzero(const std::array<uint8_t, 32> &v) {
    for (uint8_t b : v)
        if (b) return true;
    return false;
}

bool read_file_nofollow(const std::string &path, size_t max_bytes, std::string &out,
                        std::string *err) {
    if (path.empty()) return set_err(err, "empty input path");
    int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return set_err(err, "cannot open input file (or symlink refused): " + path);
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
        uint64_t(st.st_size) > uint64_t(max_bytes)) {
        ::close(fd);
        return set_err(err, "invalid input file type or size: " + path);
    }
    out.assign(size_t(st.st_size), '\0');
    size_t off = 0;
    while (off < out.size()) {
        ssize_t r = ::read(fd, out.data() + off, out.size() - off);
        if (r < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            return set_err(err, "read error on input file: " + path);
        }
        if (r == 0) {
            ::close(fd);
            return set_err(err, "unexpected EOF on input file: " + path);
        }
        off += size_t(r);
    }
    ::close(fd);
    return true;
}

bool sha256_file_nofollow(const std::string &path, size_t max_bytes, uint8_t out[32],
                          std::string *err) {
    if (path.empty()) return set_err(err, "empty tokenizer path");
    int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return set_err(err, "cannot open tokenizer file (or symlink refused): " + path);
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
        uint64_t(st.st_size) > uint64_t(max_bytes)) {
        ::close(fd);
        return set_err(err, "invalid tokenizer file type or size");
    }
    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    if (!ctx) {
        ::close(fd);
        return set_err(err, "OpenSSL SHA-256 init failed");
    }
    std::vector<uint8_t> buf(64 * 1024);
    uint64_t total = 0;
    bool ok = EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) == 1;
    while (ok) {
        ssize_t r = ::read(fd, buf.data(), buf.size());
        if (r < 0) {
            if (errno == EINTR) continue;
            ok = false;
            break;
        }
        if (r == 0) break;
        total += uint64_t(r);
        if (total > uint64_t(max_bytes) ||
            EVP_DigestUpdate(ctx, buf.data(), size_t(r)) != 1) {
            ok = false;
            break;
        }
    }
    unsigned int out_len = 0;
    ok = ok && total > 0 && EVP_DigestFinal_ex(ctx, out, &out_len) == 1 && out_len == 32u;
    EVP_MD_CTX_free(ctx);
    ::close(fd);
    if (!ok) return set_err(err, "failed hashing tokenizer file: " + path);
    return true;
}

bool write_all(int fd, const uint8_t *buf, size_t n) {
    size_t off = 0;
    while (off < n) {
        ssize_t w = ::write(fd, buf + off, n - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        off += size_t(w);
    }
    return true;
}

bool fsync_parent_dir(const std::string &path) {
    const size_t slash = path.find_last_of('/');
    const std::string dir = (slash == std::string::npos) ? "." : (slash == 0 ? "/" : path.substr(0, slash));
    int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (dfd < 0) return false;
    bool ok = ::fsync(dfd) == 0;
    ::close(dfd);
    return ok;
}

uint64_t splitmix64(uint64_t &x) {
    x += 0x9e3779b97f4a7c15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Strictly causal synthetic target step simulator: row r depends ONLY on tokens[0..r].
struct CausalSimStep {
    std::array<std::vector<uint16_t>, kTaps> taps;
    std::vector<uint16_t> kv;
    std::array<std::vector<uint16_t>, kStages> win;
    std::array<std::vector<int32_t>, kStages> picks;
    std::vector<int32_t> teacher_ids;
    std::vector<float> teacher_logp;
    std::vector<uint32_t> next_tokens;
};

bool run_causal_sim_rows(const std::vector<uint32_t> &prefix_tokens, uint32_t p0, uint32_t count,
                         uint32_t teacher_k, uint64_t seed, CausalSimStep &out, std::string *err) {
    if (prefix_tokens.size() < size_t(p0) + count)
        return set_err(err, "sim prefix shorter than requested span");
    for (uint32_t t = 0; t < kTaps; ++t) out.taps[t].resize(size_t(count) * kHidden);
    out.kv.resize(size_t(count) * kKVDim);
    for (uint32_t s = 0; s < kStages; ++s) {
        out.win[s].resize(size_t(count) * kKVDim);
        out.picks[s].assign(size_t(count) * kIndexTopK, -1);
    }
    if (teacher_k > 0) {
        out.teacher_ids.resize(size_t(count) * teacher_k);
        out.teacher_logp.resize(size_t(count) * (teacher_k + 1u));
    }
    out.next_tokens.resize(count);

    // Strictly causal running state updated only with prefix_tokens[0..pos].
    uint64_t h_state = seed ^ 0x517cc1b727220a95ULL;
    for (uint32_t pos = 0; pos < p0; ++pos) {
        uint64_t mix = h_state ^ (uint64_t(prefix_tokens[pos]) * 0x9e3779b97f4a7c15ULL) ^ pos;
        h_state = splitmix64(mix);
    }

    std::vector<float> full_logits;
    if (teacher_k > 0) full_logits.resize(kVocab);

    for (uint32_t r = 0; r < count; ++r) {
        const uint32_t pos = p0 + r;
        const uint32_t cur_tok = prefix_tokens[pos];
        uint64_t mix = h_state ^ (uint64_t(cur_tok) * 0x9e3779b97f4a7c15ULL) ^ pos;
        h_state = splitmix64(mix);

        // 4 deterministic causal hidden taps {8, 14, 20, 39}.
        for (uint32_t t = 0; t < kTaps; ++t) {
            uint64_t s_t = h_state ^ (uint64_t(kTapLayers[t]) * 0x2545F4914F6CDD1DULL);
            uint16_t *dst = out.taps[t].data() + size_t(r) * kHidden;
            for (int c = 0; c < kHidden; ++c) {
                float v = 0.05f * float(int((s_t + uint64_t(c) * 13u) % 41u) - 20) +
                          0.125f * float(t + 1);
                dst[c] = f32_to_bf16(v);
            }
        }
        // Layer-20 post-RoPE global KV.
        {
            uint64_t s_k = h_state ^ 0xA0761D6478BD642FULL;
            uint16_t *dst = out.kv.data() + size_t(r) * kKVDim;
            for (int c = 0; c < kKVDim; ++c) {
                float v = 0.04f * float(int((s_k + uint64_t(c) * 7u) % 31u) - 15) + 0.25f;
                dst[c] = f32_to_bf16(v);
            }
        }
        // 4 stages {24, 28, 32, 36} rotated windows + strictly causal unique top-512 picks (< pos + 1).
        for (uint32_t st = 0; st < kStages; ++st) {
            uint64_t s_w = h_state ^ (uint64_t(kStageLayers[st]) * 0xE7037ED1A0B428DBULL);
            uint16_t *wdst = out.win[st].data() + size_t(r) * kKVDim;
            for (int c = 0; c < kKVDim; ++c) {
                float v = 0.03f * float(int((s_w + uint64_t(c) * 11u) % 29u) - 14) -
                          0.25f * float(st + 1);
                wdst[c] = f32_to_bf16(v);
            }
            int32_t *pdst = out.picks[st].data() + size_t(r) * kIndexTopK;
            const uint32_t avail = pos + 1u;
            const uint32_t lim = std::min<uint32_t>(avail, uint32_t(kIndexTopK));
            // Deterministic permutation over [0, avail) for unique causal picks.
            const uint32_t stride = avail > 1 ? 1u : 0u;
            const uint32_t start = uint32_t((s_w >> 16) % avail);
            for (uint32_t k = 0; k < lim; ++k) {
                pdst[k] = int32_t((start + k * stride) % avail);
            }
        }

        // Causal deterministic next token + full-vocab target logits when teacher_k > 0.
        const uint32_t base_next = uint32_t(3u + ((h_state >> 8) % 60000u));
        out.next_tokens[r] = base_next;
        if (teacher_k > 0) {
            // Smooth full-vocab background logits + sharp causal top modes (strictly finite).
            const float bg = -12.0f;
            std::fill(full_logits.begin(), full_logits.end(), bg);
            // Populate 96 causal modes around h_state so top-k and tail are both non-trivial.
            for (uint32_t m = 0; m < 96u; ++m) {
                uint32_t tid = (m == 0) ? base_next : uint32_t(3u + ((base_next + m * 997u) % 120000u));
                if (tid == kImageToken || tid == kEosId) tid = 5u + m;
                float val = (m == 0) ? 4.5f : (3.2f - 0.08f * float(m));
                if (val > full_logits[tid]) full_logits[tid] = val;
            }
            int32_t *tids = out.teacher_ids.data() + size_t(r) * teacher_k;
            float *tlp = out.teacher_logp.data() + size_t(r) * (teacher_k + 1u);
            if (!extract_teacher_topk_row(full_logits.data(), uint32_t(kVocab), teacher_k, tids,
                                          tlp, err))
                return false;
            out.next_tokens[r] = uint32_t(tids[0]);
        }
    }
    return true;
}

} // namespace

size_t stage_bytes(uint32_t max_rows) {
    if (!max_rows) return 0;
    const size_t r = max_rows;
    return align256(size_t(kTaps) * r * size_t(kHidden) * 2u) +
           align256(r * size_t(kKVDim) * 2u) +
           align256(size_t(kStages) * r * size_t(kKVDim) * 2u) +
           align256(size_t(kStages) * r * size_t(kIndexTopK) * 4u);
}

bool valid_trace_filename_for_mode(const std::string &path, uint32_t mode) {
    if (path.empty()) return false;
    if (mode == HM_DF2_MODE_FEATURE_ONLY) return ends_with(path, kSuffixFeatureOnly);
    if (mode == HM_DF2_MODE_TEACHER) return ends_with(path, kSuffixTeacherEnabled);
    return false;
}

bool parse_hex32(const char *hex, std::array<uint8_t, 32> &out) {
    if (!hex || std::strlen(hex) != 64) return false;
    auto nibble = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    for (size_t i = 0; i < 32; ++i) {
        int hi = nibble(hex[2 * i]), lo = nibble(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = uint8_t((hi << 4) | lo);
    }
    return true;
}

bool bf16_isfinite(uint16_t bits) { return (bits & 0x7F80u) != 0x7F80u; }

bool compute_header_payload_sha256(const Header &hdr, const uint8_t *payload, size_t payload_bytes,
                                   uint8_t out_sha[32]) {
    uint8_t raw_hdr[sizeof(Header)];
    pack_header(hdr, raw_hdr);
    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    if (!ctx) return false;
    unsigned int out_len = 0;
    bool ok = EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) == 1 &&
              EVP_DigestUpdate(ctx, raw_hdr, offsetof(Header, checksum)) == 1 &&
              (payload_bytes == 0 || EVP_DigestUpdate(ctx, payload, payload_bytes) == 1) &&
              EVP_DigestFinal_ex(ctx, out_sha, &out_len) == 1 && out_len == 32u;
    EVP_MD_CTX_free(ctx);
    return ok;
}

bool prompt_sha256_v1(const uint32_t *tokens, size_t count,
                      const std::array<uint8_t, 32> &tokenizer_id, uint8_t out_sha256[32]) {
    if (!tokens || !count || count > size_t(HM_STEP_PREFILL_RING_TOKENS) ||
        count > size_t(UINT32_MAX) || !out_sha256)
        return false;
    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    if (!ctx) return false;
    uint8_t count_le[4];
    wr_u32_le(count_le, uint32_t(count));
    bool ok = EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) == 1 &&
              EVP_DigestUpdate(ctx, kPromptHashDomain, std::strlen(kPromptHashDomain)) == 1 &&
              EVP_DigestUpdate(ctx, tokenizer_id.data(), tokenizer_id.size()) == 1 &&
              EVP_DigestUpdate(ctx, count_le, sizeof(count_le)) == 1;
    uint8_t tok_le[4];
    for (size_t i = 0; ok && i < count; ++i) {
        wr_u32_le(tok_le, tokens[i]);
        ok = EVP_DigestUpdate(ctx, tok_le, sizeof(tok_le)) == 1;
    }
    unsigned int out_len = 0;
    ok = ok && EVP_DigestFinal_ex(ctx, out_sha256, &out_len) == 1 && out_len == 32u;
    EVP_MD_CTX_free(ctx);
    return ok;
}

bool validate_real_capture_input(const std::string &manifest_path,
                                 const std::string &expected_manifest_sha256,
                                 const std::string &expected_approval_digest,
                                 const std::string &expected_owner_scope,
                                 const std::string &tokenizer_path,
                                 const std::string &expected_tokenizer_sha256,
                                 bool allow_test_fixture, RealCaptureInput &out,
                                 std::string *err) {
    out = RealCaptureInput{};
    if (!is_hex64_lower(expected_manifest_sha256))
        return set_err(err, "manifest sha256 must be 64 lowercase hex");
    if (!is_hex64_lower(expected_approval_digest))
        return set_err(err, "expected approval digest must be 64 lowercase hex");
    std::array<uint8_t, 32> expected_approval{};
    if (!parse_hex32(expected_approval_digest.c_str(), expected_approval))
        return set_err(err, "invalid expected approval digest");
    if (!any_nonzero(expected_approval))
        return set_err(err, "expected approval digest must be nonzero");
    std::array<uint8_t, 32> expected_owner{};
    if (!is_hex64_lower(expected_owner_scope) ||
        !parse_hex32(expected_owner_scope.c_str(), expected_owner) || !any_nonzero(expected_owner))
        return set_err(err, "expected owner_scope must be 64 lowercase nonzero hex");
    if (!is_hex64_lower(expected_tokenizer_sha256))
        return set_err(err, "tokenizer sha256 must be 64 lowercase hex");

    std::string raw;
    if (!read_file_nofollow(manifest_path, 4u * 1024u * 1024u, raw, err)) return false;
    uint8_t got_manifest[32]{};
    if (!sha256_bytes_raw(reinterpret_cast<const uint8_t *>(raw.data()), raw.size(),
                          got_manifest))
        return set_err(err, "OpenSSL SHA-256 failed for manifest");
    std::array<uint8_t, 32> want_manifest{};
    if (!parse_hex32(expected_manifest_sha256.c_str(), want_manifest))
        return set_err(err, "invalid expected manifest sha256");
    if (std::memcmp(got_manifest, want_manifest.data(), 32) != 0)
        return set_err(err, "manifest digest mismatch");

    JsonValue root;
    JsonParser parser(raw, err);
    if (!parser.parse(root)) return false;

    static const char *const kRootKeys[] = {
        "schema", "test_fixture", "source_split", "owner_scope", "target_id",
        "tokenizer_sha256", "approval_digest", "heldout_overlap_count", "prompt"};
    if (!json_exact_keys(root, kRootKeys, std::size(kRootKeys), err, "manifest"))
        return false;

    std::string schema, source_split, owner_scope, target_id, manifest_tok_sha,
        manifest_approval;
    bool test_fixture = false;
    if (!json_string_field(root, "schema", schema, err, "manifest") ||
        !json_bool_field(root, "test_fixture", test_fixture, err, "manifest") ||
        !json_string_field(root, "source_split", source_split, err, "manifest") ||
        !json_string_field(root, "owner_scope", owner_scope, err, "manifest") ||
        !json_string_field(root, "target_id", target_id, err, "manifest") ||
        !json_string_field(root, "tokenizer_sha256", manifest_tok_sha, err, "manifest") ||
        !json_string_field(root, "approval_digest", manifest_approval, err, "manifest"))
        return false;
    if (schema != "halomesh-df2trc2-capture-v1")
        return set_err(err, "unsupported capture manifest schema");
    if (test_fixture && !allow_test_fixture)
        return set_err(err, "test fixture input forbidden for real training/capture");
    if (source_split != "train")
        return set_err(err, "real capture accepts train-only sources (rejected split: " +
                                source_split + ")");

    std::array<uint8_t, 32> owner_bytes{};
    if (!is_hex64_lower(owner_scope) || !parse_hex32(owner_scope.c_str(), owner_bytes) ||
        !any_nonzero(owner_bytes))
        return set_err(err, "invalid owner_scope");
    if (owner_scope != expected_owner_scope)
        return set_err(err, "owner_scope mismatch");
    if (target_id != kDefaultTargetIdHex)
        return set_err(err, "target_id does not match pinned target");
    if (!is_hex64_lower(manifest_tok_sha) ||
        manifest_tok_sha != expected_tokenizer_sha256)
        return set_err(err, "tokenizer sha256 mismatch");
    if (!test_fixture && manifest_tok_sha != kDefaultTokenizerIdHex)
        return set_err(err, "real capture tokenizer must match pinned tokenizer id");
    if (!is_hex64_lower(manifest_approval) ||
        manifest_approval != expected_approval_digest)
        return set_err(err, "approval digest mismatch");

    int64_t overlap = -1;
    if (!json_int_field(root, "heldout_overlap_count", overlap, err, "manifest"))
        return false;
    if (overlap != 0) return set_err(err, "heldout overlap must be zero");

    const JsonValue *prompt = root.find("prompt");
    static const char *const kPromptKeys[] = {"token_ids", "prompt_sha256"};
    if (!prompt || !json_exact_keys(*prompt, kPromptKeys, std::size(kPromptKeys), err, "prompt"))
        return false;
    const JsonValue *ids_v = prompt->find("token_ids");
    if (!ids_v || ids_v->kind != JsonValue::Array)
        return set_err(err, "prompt.token_ids must be an array");
    if (ids_v->array.empty() || ids_v->array.size() > size_t(HM_STEP_PREFILL_RING_TOKENS))
        return set_err(err, "prompt.token_ids length out of range");
    std::vector<uint32_t> tokens;
    tokens.reserve(ids_v->array.size());
    for (const JsonValue &item : ids_v->array) {
        if (item.kind != JsonValue::Int)
            return set_err(err, "prompt.token_ids entries must be integers");
        if (item.integer < 0 || item.integer >= int64_t(kVocab))
            return set_err(err, "prompt token id out of range");
        const uint32_t tok = uint32_t(item.integer);
        if (tok < 3u || tok == uint32_t(kImageToken) || tok == uint32_t(kEosId))
            return set_err(err, "prompt token id is disallowed");
        tokens.push_back(tok);
    }
    std::string prompt_sha_hex;
    if (!json_string_field(*prompt, "prompt_sha256", prompt_sha_hex, err, "prompt"))
        return false;
    std::array<uint8_t, 32> tok_id_bytes{}, prompt_sha{};
    if (!strict_hex32(manifest_tok_sha, tok_id_bytes))
        return set_err(err, "invalid tokenizer sha256");
    if (!prompt_sha256_v1(tokens.data(), tokens.size(), tok_id_bytes, prompt_sha.data()))
        return set_err(err, "failed computing prompt sha256");
    if (!strict_hex32(prompt_sha_hex, tok_id_bytes) ||
        std::memcmp(tok_id_bytes.data(), prompt_sha.data(), 32) != 0)
        return set_err(err, "prompt sha256 mismatch");

    uint8_t tokenizer_file_sha[32]{};
    if (!sha256_file_nofollow(tokenizer_path, 64u * 1024u * 1024u, tokenizer_file_sha, err))
        return false;
    std::array<uint8_t, 32> expected_tok{};
    if (!parse_hex32(expected_tokenizer_sha256.c_str(), expected_tok) ||
        std::memcmp(tokenizer_file_sha, expected_tok.data(), 32) != 0)
        return set_err(err, "tokenizer file digest mismatch");

    out.test_fixture = test_fixture;
    out.owner_scope = owner_scope;
    out.approval_digest = manifest_approval;
    out.tokenizer_sha256 = manifest_tok_sha;
    out.prompt_tokens = std::move(tokens);
    out.prompt_sha256 = prompt_sha;
    return true;
}

bool validate_real_batch_input(const std::string &batch_path,
                               const std::string &expected_batch_sha256,
                               const std::string &expected_approval_digest,
                               const std::string &expected_owner_scope,
                               const std::string &tokenizer_path,
                               const std::string &expected_tokenizer_sha256,
                               uint32_t base_seq_id, bool allow_test_fixture,
                               RealBatchInput &out, std::string *err) {
    out = RealBatchInput{};
    if (base_seq_id == 0) return set_err(err, "real batch requires nonzero base seq_id");
    if (!is_hex64_lower(expected_batch_sha256))
        return set_err(err, "batch sha256 must be 64 lowercase hex");
    std::array<uint8_t, 32> expected_batch{};
    if (!parse_hex32(expected_batch_sha256.c_str(), expected_batch))
        return set_err(err, "invalid batch sha256");
    std::array<uint8_t, 32> expected_approval{};
    if (!is_hex64_lower(expected_approval_digest) ||
        !parse_hex32(expected_approval_digest.c_str(), expected_approval) ||
        !any_nonzero(expected_approval))
        return set_err(err, "expected approval digest must be 64 lowercase nonzero hex");
    std::array<uint8_t, 32> expected_owner{};
    if (!is_hex64_lower(expected_owner_scope) ||
        !parse_hex32(expected_owner_scope.c_str(), expected_owner) || !any_nonzero(expected_owner))
        return set_err(err, "expected owner_scope must be 64 lowercase nonzero hex");
    if (!is_hex64_lower(expected_tokenizer_sha256))
        return set_err(err, "tokenizer sha256 must be 64 lowercase hex");

    std::string raw;
    if (!read_file_nofollow(batch_path, 4u * 1024u * 1024u, raw, err)) return false;
    uint8_t got_batch[32]{};
    if (!sha256_bytes_raw(reinterpret_cast<const uint8_t *>(raw.data()), raw.size(), got_batch))
        return set_err(err, "OpenSSL SHA-256 failed for batch file");
    if (std::memcmp(got_batch, expected_batch.data(), 32) != 0)
        return set_err(err, "batch digest mismatch");

    JsonValue root;
    JsonParser parser(raw, err);
    if (!parser.parse(root)) return false;
    static const char *const kRootKeys[] = {"schema", "test_fixture", "sequences"};
    if (!json_exact_keys(root, kRootKeys, std::size(kRootKeys), err, "batch")) return false;
    std::string schema;
    bool test_fixture = false;
    if (!json_string_field(root, "schema", schema, err, "batch") ||
        !json_bool_field(root, "test_fixture", test_fixture, err, "batch"))
        return false;
    if (schema != "halomesh-df2trc2-real-batch-v1")
        return set_err(err, "unsupported capture batch schema");
    if (test_fixture && !allow_test_fixture)
        return set_err(err, "test fixture batch forbidden for real training/capture");
    const JsonValue *seqs = root.find("sequences");
    if (!seqs || seqs->kind != JsonValue::Array)
        return set_err(err, "batch.sequences must be an array");
    if (seqs->array.empty() || seqs->array.size() > size_t(kMaxBatchSequences))
        return set_err(err, "batch.sequences length out of range");

    std::set<std::string> seen_manifest_paths, seen_manifest_shas, seen_out_paths;
    std::set<std::array<uint8_t, 32>> seen_prompt_shas;
    auto valid_path = [](const std::string &p) {
        return !p.empty() && p.size() <= 4096u &&
               p.find('\0') == std::string::npos;
    };
    for (size_t i = 0; i < seqs->array.size(); ++i) {
        const JsonValue &item = seqs->array[i];
        static const char *const kItemKeys[] = {"manifest_path", "manifest_sha256", "out_path"};
        std::string what = "sequences[" + std::to_string(i) + "]";
        if (!json_exact_keys(item, kItemKeys, std::size(kItemKeys), err, what.c_str()))
            return false;
        RealBatchItem bi;
        if (!json_string_field(item, "manifest_path", bi.manifest_path, err, what.c_str()) ||
            !json_string_field(item, "manifest_sha256", bi.manifest_sha256, err, what.c_str()) ||
            !json_string_field(item, "out_path", bi.out_path, err, what.c_str()))
            return false;
        if (!valid_path(bi.manifest_path) || !valid_path(bi.out_path) ||
            !valid_path(tokenizer_path) || !valid_path(batch_path))
            return set_err(err, what + ": invalid or too-long path");
        if (!is_hex64_lower(bi.manifest_sha256))
            return set_err(err, what + ": manifest_sha256 must be 64 lowercase hex");
        if (bi.out_path == bi.manifest_path || bi.out_path == batch_path ||
            bi.out_path == tokenizer_path)
            return set_err(err, what + ": out_path collides with an input path");
        if (!valid_trace_filename_for_mode(bi.out_path, HM_DF2_MODE_TEACHER))
            return set_err(err, what + ": out_path must end in .teacher.df2trc2");
        if (!seen_manifest_paths.insert(bi.manifest_path).second)
            return set_err(err, what + ": duplicate manifest_path");
        if (!seen_manifest_shas.insert(bi.manifest_sha256).second)
            return set_err(err, what + ": duplicate manifest_sha256");
        if (!seen_out_paths.insert(bi.out_path).second)
            return set_err(err, what + ": duplicate out_path");

        const uint64_t sid64 = uint64_t(base_seq_id) + uint64_t(i);
        if (sid64 > uint64_t(UINT32_MAX))
            return set_err(err, "batch seq_id overflow");
        std::string item_err;
        if (!validate_real_capture_input(bi.manifest_path, bi.manifest_sha256,
                                         expected_approval_digest, expected_owner_scope,
                                         tokenizer_path, expected_tokenizer_sha256,
                                         allow_test_fixture, bi.input, &item_err))
            return set_err(err, what + ": " + item_err);
        if (bi.input.test_fixture != test_fixture)
            return set_err(err, what + ": test_fixture metadata mismatch");
        if (!seen_prompt_shas.insert(bi.input.prompt_sha256).second)
            return set_err(err, what + ": duplicate prompt_sha256");
        bi.seq_ordinal = uint32_t(i + 1u);
        bi.seq_id = uint32_t(sid64);
        out.items.push_back(std::move(bi));
    }
    out.test_fixture = test_fixture;
    out.owner_scope = expected_owner_scope;
    out.approval_digest = expected_approval_digest;
    out.tokenizer_sha256 = expected_tokenizer_sha256;
    return true;
}

bool SequenceBoundaryState::accept(uint32_t seq_ordinal, uint32_t seq_phase, uint32_t seq_id,
                                   std::string *err) {
    if (seq_ordinal == 0 || seq_ordinal > kMaxBoundaryOrdinal)
        return set_err(err, "sequence boundary ordinal out of range");
    if (seq_phase > 1u) return set_err(err, "sequence boundary phase must be 0 or 1");
    if (seq_id == 0) return set_err(err, "sequence boundary seq_id must be nonzero");
    const uint64_t key64 = (uint64_t(seq_ordinal) << 1) | uint64_t(seq_phase);
    if (key64 != uint64_t(next_key))
        return set_err(err, "sequence boundary order mismatch");
    if (seq_phase == 0u) {
        if (active_seq_id != 0)
            return set_err(err, "previous sequence boundary was not closed");
        active_seq_id = seq_id;
    } else {
        if (active_seq_id != seq_id)
            return set_err(err, "post boundary does not match active pre boundary seq_id");
        active_seq_id = 0;
    }
    next_key = uint32_t(key64 + 1u);
    return true;
}

bool extract_teacher_topk_row(const float *logits, uint32_t vocab, uint32_t teacher_k,
                              int32_t *ids_out, float *logp_out, std::string *err) {
    if (!logits || !ids_out || !logp_out || vocab == 0 || teacher_k == 0 ||
        teacher_k > kMaxTeacherK || teacher_k >= vocab) {
        return set_err(err, "invalid teacher top-k extraction arguments");
    }

    double max_v = -INFINITY;
    for (uint32_t v = 0; v < vocab; ++v) {
        const float lv = logits[v];
        if (!std::isfinite(lv)) return set_err(err, "non-finite target logit during teacher capture");
        if (double(lv) > max_v) max_v = double(lv);
    }

    std::vector<uint32_t> order(vocab);
    std::iota(order.begin(), order.end(), 0u);
    // Deterministic descending order breaking exact ties strictly by lower token ID.
    auto cmp = [&](uint32_t a, uint32_t b) {
        const float la = logits[a], lb = logits[b];
        if (la != lb) return la > lb;
        return a < b;
    };
    std::partial_sort(order.begin(), order.begin() + teacher_k, order.end(), cmp);

    // Exact FP64 LogSumExp split into top-k and non-top-k to prevent cancellation in tail mass.
    double top_sum_exp = 0.0;
    for (uint32_t j = 0; j < teacher_k; ++j) {
        top_sum_exp += std::exp(double(logits[order[j]]) - max_v);
    }
    double tail_max = -INFINITY;
    for (uint32_t j = teacher_k; j < vocab; ++j) {
        const double lv = double(logits[order[j]]);
        if (lv > tail_max) tail_max = lv;
    }
    double tail_scaled_sum = 0.0;
    for (uint32_t j = teacher_k; j < vocab; ++j) {
        tail_scaled_sum += std::exp(double(logits[order[j]]) - tail_max);
    }
    const double tail_lse = tail_max + std::log(tail_scaled_sum);
    const double top_lse = max_v + std::log(top_sum_exp);
    const double hi = std::max(top_lse, tail_lse);
    const double log_z = hi + std::log(std::exp(top_lse - hi) + std::exp(tail_lse - hi));
    if (!std::isfinite(log_z)) return set_err(err, "non-finite teacher log-normalizer");

    double stored_top_mass = 0.0;
    for (uint32_t j = 0; j < teacher_k; ++j) {
        ids_out[j] = int32_t(order[j]);
        double lp = double(logits[order[j]]) - log_z;
        if (lp > 0.0) lp = 0.0;
        float lp_f = float(lp);
        if (j > 0 && lp_f > logp_out[j - 1]) lp_f = logp_out[j - 1];
        logp_out[j] = lp_f;
        stored_top_mass += std::exp(double(lp_f));
    }

    // Match residual probability to the exact float32-rounded top-k mass when well-conditioned,
    // falling back to exact cancellation-free tail_lse - log_z when peaked near 1.0.
    double tail_lp = tail_lse - log_z;
    if (stored_top_mass < 1.0 - 1e-7) {
        tail_lp = std::log(1.0 - stored_top_mass);
    }
    if (tail_lp > 0.0) tail_lp = 0.0;
    logp_out[teacher_k] = float(tail_lp);

    // Final fail-closed normalization verification.
    double total_p = stored_top_mass + std::exp(double(logp_out[teacher_k]));
    if (!(total_p > 0.0) || !std::isfinite(total_p) || std::abs(std::log(total_p)) >= 2e-5) {
        return set_err(err, "teacher top-k logp failed normalization gate");
    }
    return true;
}

void SeqCapture::configure(uint32_t id, uint32_t cap_mode, uint32_t tk, uint32_t sflags,
                           float temp, float top_p, int32_t top_k) {
    clear();
    seq_id = id;
    mode = cap_mode;
    teacher_k = tk;
    session_flags = sflags;
    sample_temp = temp;
    sample_top_p = top_p;
    sample_top_k = top_k;
}

void SeqCapture::clear() {
    seq_id = 0;
    mode = HM_DF2_MODE_FEATURE_ONLY;
    teacher_k = 0;
    session_flags = 0;
    sample_temp = 0.0f;
    sample_top_p = 0.0f;
    sample_top_k = 0;
    prompt = 0;
    prompt_locked = false;
    tokens.clear();
    for (auto &t : taps) t.clear();
    global_kv.clear();
    for (auto &w : windows) w.clear();
    for (auto &p : picks) p.clear();
    teacher_ids.clear();
    teacher_logp.clear();
}

bool SeqCapture::commit_host_span(const StepMasks &masks, uint32_t p0, uint32_t valid_rows,
                                  bool prefill, const uint32_t *step_tokens,
                                  const std::array<const uint16_t *, kTaps> &step_taps,
                                  const uint16_t *step_kv,
                                  const std::array<const uint16_t *, kStages> &step_win,
                                  const std::array<const int32_t *, kStages> &step_picks,
                                  const int32_t *step_teacher_ids,
                                  const float *step_teacher_logp,
                                  std::string *err) {
    if (!masks.complete()) {
        return set_err(err, "incomplete DF2TRC2 step staging masks (refusing to synthesize)");
    }
    if (!masks.rows || valid_rows > masks.rows) {
        return set_err(err, "commit span exceeds staged step rows");
    }
    if (valid_rows == 0 || !step_tokens || !step_kv) {
        return set_err(err, "empty commit span or null buffer");
    }
    if (!prefill && p0 == 0) {
        return set_err(err, "decode anchor commit refused at processed == 0");
    }
    if (p0 != committed_rows()) {
        return set_err(err, "non-contiguous DF2TRC2 capture commit position");
    }
    if (uint64_t(p0) + valid_rows > kMaxSeqLen) {
        return set_err(err, "DF2TRC2 capture sequence exceeds kMaxSeqLen");
    }
    if (mode == HM_DF2_MODE_TEACHER) {
        if (teacher_k == 0 || !step_teacher_ids || !step_teacher_logp)
            return set_err(err, "teacher-enabled session requires teacher top-k buffers on commit");
    } else if (mode == HM_DF2_MODE_FEATURE_ONLY) {
        if (teacher_k != 0 || step_teacher_ids != nullptr || step_teacher_logp != nullptr)
            return set_err(err, "feature-only session forbids teacher top-k buffers on commit");
    } else {
        return set_err(err, "invalid capture mode");
    }

    for (uint32_t t = 0; t < kTaps; ++t) {
        if (!step_taps[t]) return set_err(err, "null tap buffer");
        if (!all_bf16_finite(step_taps[t], size_t(valid_rows) * size_t(kHidden)))
            return set_err(err, "non-finite BF16 in target hidden tap");
    }
    if (!all_bf16_finite(step_kv, size_t(valid_rows) * size_t(kKVDim)))
        return set_err(err, "non-finite BF16 in Layer-20 global KV");
    for (uint32_t s = 0; s < kStages; ++s) {
        if (!step_win[s] || !step_picks[s]) return set_err(err, "null window/picks buffer");
        if (!all_bf16_finite(step_win[s], size_t(valid_rows) * size_t(kKVDim)))
            return set_err(err, "non-finite BF16 in stage window KV");
    }
    for (uint32_t r = 0; r < valid_rows; ++r) {
        if (step_tokens[r] >= uint32_t(kVocab) || step_tokens[r] == kImageToken)
            return set_err(err, "token out of text vocab range");
        for (uint32_t s = 0; s < kStages; ++s) {
            if (!check_picks_row(step_picks[s] + size_t(r) * kIndexTopK, p0 + r, err))
                return false;
        }
        if (mode == HM_DF2_MODE_TEACHER) {
            if (!check_teacher_row(step_teacher_ids + size_t(r) * teacher_k,
                                   step_teacher_logp + size_t(r) * (teacher_k + 1u), teacher_k,
                                   err))
                return false;
        }
    }

    if (prefill) {
        if (prompt_locked) return set_err(err, "prefill commit after decode started");
        prompt = p0 + valid_rows;
    } else {
        if (prompt == 0) return set_err(err, "decode commit without prompt");
        prompt_locked = true;
    }

    for (uint32_t r = 0; r < valid_rows; ++r) tokens.push_back(int32_t(step_tokens[r]));
    for (uint32_t t = 0; t < kTaps; ++t) {
        const size_t n_el = size_t(valid_rows) * size_t(kHidden);
        taps[t].insert(taps[t].end(), step_taps[t], step_taps[t] + n_el);
    }
    const size_t kv_el = size_t(valid_rows) * size_t(kKVDim);
    global_kv.insert(global_kv.end(), step_kv, step_kv + kv_el);
    for (uint32_t s = 0; s < kStages; ++s) {
        windows[s].insert(windows[s].end(), step_win[s], step_win[s] + kv_el);
        const size_t p_el = size_t(valid_rows) * size_t(kIndexTopK);
        picks[s].insert(picks[s].end(), step_picks[s], step_picks[s] + p_el);
    }
    if (mode == HM_DF2_MODE_TEACHER) {
        teacher_ids.insert(teacher_ids.end(), step_teacher_ids,
                           step_teacher_ids + size_t(valid_rows) * teacher_k);
        teacher_logp.insert(teacher_logp.end(), step_teacher_logp,
                            step_teacher_logp + size_t(valid_rows) * (teacher_k + 1u));
    }
    return true;
}

bool SeqCapture::export_trace(TraceBuffer &out, const std::array<uint8_t, 32> &target_id,
                              const std::array<uint8_t, 32> &tokenizer_id,
                              std::string *err) const {
    const uint32_t n = committed_rows();
    const uint32_t p = prompt;
    if (p == 0 || n < p + kMinTail || n > kMaxSeqLen) {
        return set_err(err, "insufficient committed rows for DF2TRC2 export");
    }
    const bool synthetic = (session_flags & HM_DF2_SESSION_SYNTHETIC) != 0;
    const bool full_hidden = (session_flags & HM_DF2_SESSION_FULL_HIDDEN) != 0;
    const bool has_sampled = (session_flags & HM_DF2_SESSION_SAMPLED) != 0;

    const uint32_t c = n - p + 1u;
    const uint32_t h_rows = full_hidden ? n : c;
    const uint32_t h_off = full_hidden ? 0u : (p - 1u);
    const uint32_t win_origin = p > uint32_t(kWindow) ? (p - uint32_t(kWindow)) : 0u;
    const uint32_t w_len = n - win_origin;

    out = TraceBuffer{};
    out.flags = (synthetic ? kFlagSynthetic : 0u) | (full_hidden ? kFlagFullHidden : 0u) |
                (has_sampled ? kFlagHasSampledMeta : 0u) |
                (mode == HM_DF2_MODE_TEACHER ? kFlagTeacherEnabled : kFlagFeatureOnly);
    out.prompt = p;
    out.teacher_k = (mode == HM_DF2_MODE_TEACHER) ? teacher_k : 0u;
    out.target_id = target_id;
    out.tokenizer_id = tokenizer_id;
    out.tokens = tokens;

    out.taps.resize(size_t(kTaps) * size_t(h_rows) * size_t(kHidden));
    for (uint32_t t = 0; t < kTaps; ++t) {
        const uint16_t *src = taps[t].data() + size_t(h_off) * size_t(kHidden);
        uint16_t *dst = out.taps.data() + size_t(t) * size_t(h_rows) * size_t(kHidden);
        std::memcpy(dst, src, size_t(h_rows) * size_t(kHidden) * sizeof(uint16_t));
    }

    out.global_kv = global_kv;

    out.windows.resize(size_t(kStages) * size_t(w_len) * size_t(kKVDim));
    for (uint32_t s = 0; s < kStages; ++s) {
        const uint16_t *src = windows[s].data() + size_t(win_origin) * size_t(kKVDim);
        uint16_t *dst = out.windows.data() + size_t(s) * size_t(w_len) * size_t(kKVDim);
        std::memcpy(dst, src, size_t(w_len) * size_t(kKVDim) * sizeof(uint16_t));
    }

    out.picks.resize(size_t(kStages) * size_t(c) * size_t(kIndexTopK));
    for (uint32_t s = 0; s < kStages; ++s) {
        const int32_t *src = picks[s].data() + size_t(p - 1u) * size_t(kIndexTopK);
        int32_t *dst = out.picks.data() + size_t(s) * size_t(c) * size_t(kIndexTopK);
        std::memcpy(dst, src, size_t(c) * size_t(kIndexTopK) * sizeof(int32_t));
    }

    if (mode == HM_DF2_MODE_TEACHER) {
        out.teacher_ids = teacher_ids;
        out.teacher_logp = teacher_logp;
    }
    if (has_sampled) {
        out.sample_temp = sample_temp;
        out.sample_top_p = sample_top_p;
        out.sample_top_k = sample_top_k;
    }
    return true;
}

void CaptureSession::ensure_ids() {
    if (ids_initialized) return;
    parse_hex32(kDefaultTargetIdHex, target_id);
    parse_hex32(kDefaultTokenizerIdHex, tokenizer_id);
    ids_initialized = true;
}

bool CaptureSession::begin(const hm_df2_session_cfg_t &cfg, uint32_t engine_teacher_k,
                           std::string *err) {
    ensure_ids();
    if (active) return set_err(err, "offline DF2TRC2 capture session already active");
    if (cfg.abi_version != HM_DF2_CAPTURE_ABI_VERSION)
        return set_err(err, "unsupported DF2TRC2 session ABI version");
    if (cfg.seq_id == 0) return set_err(err, "DF2TRC2 session seq_id must be nonzero");
    if ((cfg.flags & ~kAllowedSessionFlags) != 0)
        return set_err(err, "unknown DF2TRC2 session flags");

    if (cfg.mode == HM_DF2_MODE_FEATURE_ONLY) {
        if (cfg.teacher_k != 0 || engine_teacher_k != 0)
            return set_err(err, "feature-only session requires teacher_k == 0 on session and engine");
    } else if (cfg.mode == HM_DF2_MODE_TEACHER) {
        if (cfg.teacher_k < kMinRealTeacherK || cfg.teacher_k > kMaxTeacherK)
            return set_err(err, "teacher-enabled session requires teacher_k in [32, 512]");
        if (!(cfg.flags & HM_DF2_SESSION_SYNTHETIC) &&
            cfg.teacher_k < kMinProductionTeacherK)
            return set_err(err, "real teacher-enabled session requires teacher_k >= 64");
        if (cfg.teacher_k != engine_teacher_k)
            return set_err(err, "session teacher_k must match engine HALOMESH_DF2TRC2_TEACHER_K");
    } else {
        return set_err(err, "invalid DF2TRC2 capture mode");
    }

    const bool has_sampled = (cfg.flags & HM_DF2_SESSION_SAMPLED) != 0;
    if (has_sampled) {
        if (!std::isfinite(cfg.sample_temp) || !(cfg.sample_temp > 0.0f) ||
            !std::isfinite(cfg.sample_top_p) || !(cfg.sample_top_p > 0.0f) ||
            cfg.sample_top_p > 1.0f || cfg.sample_top_k < 0 || cfg.sample_top_k > kVocab)
            return set_err(err, "invalid sampling metadata on DF2TRC2 session");
    } else if (cfg.sample_temp != 0.0f || cfg.sample_top_p != 0.0f || cfg.sample_top_k != 0) {
        return set_err(err, "non-zero sampling metadata requires HM_DF2_SESSION_SAMPLED");
    }

    active = true;
    bound_seq_id = cfg.seq_id;
    seq.configure(cfg.seq_id, cfg.mode, cfg.teacher_k, cfg.flags, cfg.sample_temp,
                  cfg.sample_top_p, cfg.sample_top_k);
    return true;
}

bool CaptureSession::validate_step_isolation(const StepPlan &plan, uint32_t rank,
                                             std::string *err) const {
    if (plan.slots.size() != 1u) {
        return set_err(err, "offline DF2TRC2 capture forbids multi-slot or empty steps");
    }
    const auto &sm = plan.slots[0];
    if (plan.n_image_rows != 0u) {
        return set_err(err, "offline DF2TRC2 capture forbids multimodal/image rows");
    }
    if (sm.prefix.id != kNoPrefix || sm.prefix.target != 0u) {
        return set_err(err, "offline DF2TRC2 capture forbids prefix-cache reuse/capture");
    }
    if (rank == 0u) {
        if (!active) {
            // Allow only post-session cleanup cancel (kind == 3) when no capture session is open;
            // fail closed on any serving prefill/decode/verify traffic.
            if (sm.kind == 3u && plan.rows.empty()) return true;
            return set_err(err, "serving traffic rejected fail-closed on armed DF2TRC2 engine "
                                "without active offline session");
        }
        if (sm.seq_id != bound_seq_id) {
            return set_err(err, "serving seq_id rejected: does not match bound offline DF2TRC2 session");
        }
        if (sm.kind != 0u && sm.kind != 1u) {
            return set_err(err, "only prefill/decode steps permitted during active DF2TRC2 session");
        }
    } else {
        // Worker ranks enforce strict single-slot text-only non-prefix invariant.
        if (sm.kind > 1u && !(sm.kind == 3u && plan.rows.empty())) {
            return set_err(err, "invalid step kind on DF2TRC2 capture worker");
        }
    }
    return true;
}

bool CaptureSession::flush(const hm_df2_flush_req_t &req, hm_df2_flush_out_t *out,
                           std::string *err) {
    ensure_ids();
    if (!active) return set_err(err, "no active DF2TRC2 capture session to flush");
    if (req.abi_version != HM_DF2_CAPTURE_ABI_VERSION || !req.out_path || !*req.out_path)
        return set_err(err, "invalid DF2TRC2 flush request");
    if (req.seq_id != bound_seq_id)
        return set_err(err, "DF2TRC2 flush seq_id does not match active session");

    const std::string out_path(req.out_path);
    if (!valid_trace_filename_for_mode(out_path, seq.mode)) {
        return set_err(err, seq.mode == HM_DF2_MODE_TEACHER
                                ? "teacher-enabled DF2TRC2 file must end in .teacher.df2trc2"
                                : "feature-only DF2TRC2 file must end in .features.df2trc2");
    }

    TraceBuffer tb;
    if (!seq.export_trace(tb, target_id, tokenizer_id, err)) return false;

    const bool allow_synth = (seq.session_flags & HM_DF2_SESSION_SYNTHETIC) != 0;
    uint8_t file_sha[32]{};
    uint64_t bytes_written = 0;
    if (!write_trace_atomic(out_path, tb, allow_synth, err, /*refuse_existing=*/true, file_sha,
                            &bytes_written)) {
        return false;
    }

    // Independent read-back verification before declaring atomic flush complete.
    TraceBuffer verified;
    if (!read_trace_verified(out_path, verified, allow_synth, err)) {
        (void)::unlink(out_path.c_str());
        (void)fsync_parent_dir(out_path);
        return false;
    }

    if (out) {
        out->bytes_written = bytes_written;
        out->committed_rows = seq.committed_rows();
        out->prompt_rows = seq.prompt;
        out->mode = seq.mode;
        out->teacher_k = seq.teacher_k;
        std::memcpy(out->sha256, file_sha, 32);
    }

    reset_all();
    return true;
}

bool CaptureSession::abort(uint32_t seq_id, std::string *err) {
    if (!active) return set_err(err, "no active DF2TRC2 capture session to abort");
    if (seq_id != 0 && seq_id != bound_seq_id)
        return set_err(err, "abort seq_id does not match active session");
    reset_all();
    return true;
}

void CaptureSession::reset_all() {
    active = false;
    bound_seq_id = 0;
    seq.clear();
}

bool validate_trace(const TraceBuffer &buf, bool allow_synthetic, std::string *err) {
    if ((buf.flags & ~kAllFlagsMask) != 0) return set_err(err, "unknown DF2TRC2 flags");
    const bool is_synth = (buf.flags & kFlagSynthetic) != 0;
    const bool has_pre = (buf.flags & kFlagHasPreNorm) != 0;
    const bool is_full = (buf.flags & kFlagFullHidden) != 0;
    const bool has_sampled = (buf.flags & kFlagHasSampledMeta) != 0;
    const bool flag_feat_only = (buf.flags & kFlagFeatureOnly) != 0;
    const bool flag_teacher = (buf.flags & kFlagTeacherEnabled) != 0;

    {
        std::array<uint8_t, 32> expected_target{}, expected_tokenizer{};
        if (!parse_hex32(kDefaultTargetIdHex, expected_target) ||
            !parse_hex32(kDefaultTokenizerIdHex, expected_tokenizer) ||
            buf.target_id != expected_target || buf.tokenizer_id != expected_tokenizer)
            return set_err(err, "wrong DF2TRC2 target/tokenizer id");
    }
    if (!flag_feat_only && !flag_teacher)
        return set_err(err, "missing DF2TRC2 feature-only/teacher-enabled flag");
    if (flag_feat_only && flag_teacher)
        return set_err(err, "conflicting DF2TRC2 flags: feature-only and teacher-enabled both set");
    if (flag_feat_only && buf.teacher_k != 0)
        return set_err(err, "feature-only DF2TRC2 trace must have teacher_k == 0");
    if (flag_teacher && buf.teacher_k == 0)
        return set_err(err, "teacher-enabled DF2TRC2 trace must have teacher_k > 0");
    if (is_synth && !allow_synthetic) return set_err(err, "synthetic trace forbidden in real mode");

    const size_t n_sz = buf.tokens.size();
    if (n_sz > kMaxSeqLen || buf.prompt < 1u || n_sz < size_t(buf.prompt) + kMinTail)
        return set_err(err, "bad DF2TRC2 sequence/prompt dimensions");
    const uint32_t n = uint32_t(n_sz);
    const uint32_t p = buf.prompt;
    const uint32_t tk = buf.teacher_k;
    if (tk > kMaxTeacherK) return set_err(err, "bad DF2TRC2 teacher_k");

    for (uint32_t i = 0; i < n; ++i) {
        int32_t tok = buf.tokens[i];
        if (tok < 0 || tok >= kVocab || uint32_t(tok) == kImageToken)
            return set_err(err, "token out of range or image token present");
        if (i >= p && i + 1u < n && uint32_t(tok) == kEosId)
            return set_err(err, "trajectory extends after EOS");
    }

    const uint32_t c = n - p + 1u;
    const uint32_t h = is_full ? n : c;
    const uint32_t win_origin = p > uint32_t(kWindow) ? (p - uint32_t(kWindow)) : 0u;
    const uint32_t w_len = n - win_origin;

    const size_t tap_plane = size_t(h) * size_t(kHidden);
    if (buf.taps.size() != size_t(kTaps) * tap_plane) return set_err(err, "invalid taps size");
    if (!all_bf16_finite(buf.taps.data(), buf.taps.size()))
        return set_err(err, "non-finite taps_bf16");

    if (has_pre) {
        if (buf.pre_norm.size() != tap_plane) return set_err(err, "invalid pre_norm size");
        if (!all_bf16_finite(buf.pre_norm.data(), buf.pre_norm.size()))
            return set_err(err, "non-finite pre_norm_bf16");
    } else if (!buf.pre_norm.empty()) {
        return set_err(err, "unexpected pre_norm data without flag");
    }

    if (buf.global_kv.size() != size_t(n) * size_t(kKVDim))
        return set_err(err, "invalid global_kv size");
    if (!all_bf16_finite(buf.global_kv.data(), buf.global_kv.size()))
        return set_err(err, "non-finite global_kv_bf16");

    const size_t win_plane = size_t(w_len) * size_t(kKVDim);
    if (buf.windows.size() != size_t(kStages) * win_plane)
        return set_err(err, "invalid windows size");
    if (!all_bf16_finite(buf.windows.data(), buf.windows.size()))
        return set_err(err, "non-finite windows_bf16");

    const size_t pick_plane = size_t(c) * size_t(kIndexTopK);
    if (buf.picks.size() != size_t(kStages) * pick_plane)
        return set_err(err, "invalid picks size");
    for (uint32_t s = 0; s < kStages; ++s) {
        for (uint32_t idx = 0; idx < c; ++idx) {
            const int32_t *row = buf.picks.data() + (size_t(s) * c + idx) * size_t(kIndexTopK);
            if (!check_picks_row(row, p - 1u + idx, err)) return false;
        }
    }

    if (!is_synth) {
        for (uint32_t t = 0; t < kTaps; ++t) {
            if (!any_u16_nonzero(buf.taps.data() + size_t(t) * tap_plane, tap_plane))
                return set_err(err, "real DF2TRC2 tap is identically zero (missing real feature)");
        }
        if (!any_u16_nonzero(buf.global_kv.data(), buf.global_kv.size()))
            return set_err(err, "real DF2TRC2 Layer-20 global_kv is identically zero");
        for (uint32_t s = 0; s < kStages; ++s) {
            if (!any_u16_nonzero(buf.windows.data() + size_t(s) * win_plane, win_plane))
                return set_err(err, "real DF2TRC2 stage window is identically zero");
        }
        if (!flag_feat_only && tk < kMinProductionTeacherK)
            return set_err(err, "real teacher-enabled DF2TRC2 requires teacher_k >= 64");
    }

    if (tk > 0) {
        if (buf.teacher_ids.size() != size_t(n) * size_t(tk) ||
            buf.teacher_logp.size() != size_t(n) * size_t(tk + 1u))
            return set_err(err, "invalid teacher_ids/teacher_logp size");
        for (uint32_t r = 0; r < n; ++r) {
            if (!check_teacher_row(buf.teacher_ids.data() + size_t(r) * tk,
                                   buf.teacher_logp.data() + size_t(r) * (tk + 1u), tk, err))
                return false;
        }
        if (!is_synth && !has_sampled) {
            for (uint32_t r = p - 1u; r + 1u < n; ++r) {
                if (buf.teacher_ids[size_t(r) * tk] != buf.tokens[r + 1u])
                    return set_err(err, "greedy replay disagrees with teacher top-1");
            }
        }
    } else if (!buf.teacher_ids.empty() || !buf.teacher_logp.empty()) {
        return set_err(err, "unexpected teacher data when teacher_k == 0");
    }

    if (has_sampled) {
        if (!std::isfinite(buf.sample_temp) || !(buf.sample_temp > 0.0f))
            return set_err(err, "invalid sample_temp");
        if (!std::isfinite(buf.sample_top_p) || !(buf.sample_top_p > 0.0f) ||
            buf.sample_top_p > 1.0f)
            return set_err(err, "invalid sample_top_p");
        if (buf.sample_top_k < 0 || buf.sample_top_k > kVocab)
            return set_err(err, "invalid sample_top_k");
    } else if (buf.sample_temp != 0.0f || buf.sample_top_p != 0.0f || buf.sample_top_k != 0) {
        return set_err(err, "unexpected sample metadata without sampled flag");
    }
    return true;
}

bool serialize_trace(const TraceBuffer &buf, std::vector<uint8_t> &bytes, bool allow_synthetic,
                     std::string *err) {
    if (!validate_trace(buf, allow_synthetic, err)) return false;

    const bool has_pre = (buf.flags & kFlagHasPreNorm) != 0;
    const bool has_sampled = (buf.flags & kFlagHasSampledMeta) != 0;
    const size_t payload_bytes =
        buf.tokens.size() * sizeof(int32_t) + buf.taps.size() * sizeof(uint16_t) +
        (has_pre ? buf.pre_norm.size() * sizeof(uint16_t) : 0u) +
        buf.global_kv.size() * sizeof(uint16_t) + buf.windows.size() * sizeof(uint16_t) +
        buf.picks.size() * sizeof(int32_t) +
        (buf.teacher_k ? buf.teacher_ids.size() * sizeof(int32_t) +
                             buf.teacher_logp.size() * sizeof(float)
                       : 0u) +
        (has_sampled ? sizeof(float) + sizeof(float) + sizeof(int32_t) : 0u);

    if (sizeof(Header) + payload_bytes > kMaxTraceBytes)
        return set_err(err, "DF2TRC2 trace exceeds 1 GiB limit");

    Header hdr{};
    std::memcpy(hdr.magic, kMagicV2, 8);
    hdr.version = kVersion;
    hdr.flags = buf.flags | (buf.teacher_k > 0 ? kFlagTeacherEnabled : kFlagFeatureOnly);
    hdr.n = uint32_t(buf.tokens.size());
    hdr.p = buf.prompt;
    hdr.teacher_k = buf.teacher_k;
    hdr.n_taps = kTaps;
    hdr.n_stages = kStages;
    hdr.reserved = 0;
    std::memcpy(hdr.target_id, buf.target_id.data(), 32);
    std::memcpy(hdr.tokenizer_id, buf.tokenizer_id.data(), 32);

    bytes.resize(sizeof(Header) + payload_bytes);
    uint8_t *dst = bytes.data() + sizeof(Header);
    auto append = [&](const void *src, size_t nbytes) {
        if (nbytes) {
            std::memcpy(dst, src, nbytes);
            dst += nbytes;
        }
    };
    append(buf.tokens.data(), buf.tokens.size() * sizeof(int32_t));
    append(buf.taps.data(), buf.taps.size() * sizeof(uint16_t));
    if (has_pre) append(buf.pre_norm.data(), buf.pre_norm.size() * sizeof(uint16_t));
    append(buf.global_kv.data(), buf.global_kv.size() * sizeof(uint16_t));
    append(buf.windows.data(), buf.windows.size() * sizeof(uint16_t));
    append(buf.picks.data(), buf.picks.size() * sizeof(int32_t));
    if (buf.teacher_k) {
        append(buf.teacher_ids.data(), buf.teacher_ids.size() * sizeof(int32_t));
        append(buf.teacher_logp.data(), buf.teacher_logp.size() * sizeof(float));
    }
    if (has_sampled) {
        append(&buf.sample_temp, sizeof(float));
        append(&buf.sample_top_p, sizeof(float));
        append(&buf.sample_top_k, sizeof(int32_t));
    }
    if (size_t(dst - (bytes.data() + sizeof(Header))) != payload_bytes)
        return set_err(err, "internal payload size mismatch");

    if (!compute_header_payload_sha256(hdr, bytes.data() + sizeof(Header), payload_bytes,
                                       hdr.checksum))
        return set_err(err, "OpenSSL SHA-256 failed");
    pack_header(hdr, bytes.data());
    return true;
}

bool parse_trace_bytes(const uint8_t *data, size_t size, TraceBuffer &out, bool allow_synthetic,
                       std::string *err) {
    if (!data || size <= sizeof(Header) || size > kMaxTraceBytes)
        return set_err(err, "invalid DF2TRC2 trace size");
    if (std::memcmp(data, kMagicV1, 8) == 0) {
        return set_err(err,
                       "DF2TRC1 trace lacks Layer 8/14/20 taps and Layer 24 picks; refusing to "
                       "synthesize missing real features");
    }
    const Header hdr = unpack_header(data);
    if (std::memcmp(hdr.magic, kMagicV2, 8) != 0 || hdr.version != kVersion || hdr.reserved != 0)
        return set_err(err, "bad DF2TRC2 header magic/version/reserved");
    if (hdr.n_taps != kTaps || hdr.n_stages != kStages)
        return set_err(err, "bad DF2TRC2 n_taps/n_stages");
    if ((hdr.flags & ~kAllFlagsMask) != 0) return set_err(err, "unknown DF2TRC2 flags");

    uint8_t digest[32];
    if (!compute_header_payload_sha256(hdr, data + sizeof(Header), size - sizeof(Header), digest))
        return set_err(err, "OpenSSL SHA-256 failed");
    if (std::memcmp(digest, hdr.checksum, 32) != 0)
        return set_err(err, "DF2TRC2 checksum mismatch");

    const bool has_pre = (hdr.flags & kFlagHasPreNorm) != 0;
    const bool is_full = (hdr.flags & kFlagFullHidden) != 0;
    const bool has_sampled = (hdr.flags & kFlagHasSampledMeta) != 0;
    if (hdr.n > kMaxSeqLen || hdr.p < 1u || hdr.n < hdr.p + kMinTail ||
        hdr.teacher_k > kMaxTeacherK)
        return set_err(err, "bad DF2TRC2 header dimensions");

    const uint32_t n = hdr.n;
    const uint32_t p = hdr.p;
    const uint32_t c = n - p + 1u;
    const uint32_t h = is_full ? n : c;
    const uint32_t win_origin = p > uint32_t(kWindow) ? (p - uint32_t(kWindow)) : 0u;
    const uint32_t w_len = n - win_origin;

    out = TraceBuffer{};
    out.flags = hdr.flags;
    out.prompt = p;
    out.teacher_k = hdr.teacher_k;
    std::memcpy(out.target_id.data(), hdr.target_id, 32);
    std::memcpy(out.tokenizer_id.data(), hdr.tokenizer_id, 32);

    size_t off = sizeof(Header);
    auto take = [&](void *dst, size_t nbytes) -> bool {
        if (nbytes > size - off) return false;
        if (nbytes) std::memcpy(dst, data + off, nbytes);
        off += nbytes;
        return true;
    };

    out.tokens.resize(n);
    out.taps.resize(size_t(kTaps) * size_t(h) * size_t(kHidden));
    if (has_pre) out.pre_norm.resize(size_t(h) * size_t(kHidden));
    out.global_kv.resize(size_t(n) * size_t(kKVDim));
    out.windows.resize(size_t(kStages) * size_t(w_len) * size_t(kKVDim));
    out.picks.resize(size_t(kStages) * size_t(c) * size_t(kIndexTopK));
    if (hdr.teacher_k) {
        out.teacher_ids.resize(size_t(n) * size_t(hdr.teacher_k));
        out.teacher_logp.resize(size_t(n) * size_t(hdr.teacher_k + 1u));
    }

    if (!take(out.tokens.data(), out.tokens.size() * sizeof(int32_t)) ||
        !take(out.taps.data(), out.taps.size() * sizeof(uint16_t)) ||
        (has_pre && !take(out.pre_norm.data(), out.pre_norm.size() * sizeof(uint16_t))) ||
        !take(out.global_kv.data(), out.global_kv.size() * sizeof(uint16_t)) ||
        !take(out.windows.data(), out.windows.size() * sizeof(uint16_t)) ||
        !take(out.picks.data(), out.picks.size() * sizeof(int32_t)) ||
        (hdr.teacher_k && (!take(out.teacher_ids.data(), out.teacher_ids.size() * sizeof(int32_t)) ||
                           !take(out.teacher_logp.data(), out.teacher_logp.size() * sizeof(float)))) ||
        (has_sampled && (!take(&out.sample_temp, sizeof(float)) ||
                         !take(&out.sample_top_p, sizeof(float)) ||
                         !take(&out.sample_top_k, sizeof(int32_t))))) {
        return set_err(err, "truncated DF2TRC2 payload");
    }
    if (off != size) return set_err(err, "trailing bytes in DF2TRC2 payload");
    return validate_trace(out, allow_synthetic, err);
}

bool write_trace_atomic(const std::string &path, const TraceBuffer &buf, bool allow_synthetic,
                        std::string *err, bool refuse_existing, uint8_t out_file_sha256[32],
                        uint64_t *out_bytes_written) {
    if (path.empty()) return set_err(err, "empty DF2TRC2 output path");
    struct stat st{};
    if (::lstat(path.c_str(), &st) == 0) {
        if (S_ISLNK(st.st_mode))
            return set_err(err, "refusing to overwrite symlinked DF2TRC2 path");
        if (refuse_existing)
            return set_err(err, "refusing to overwrite existing DF2TRC2 trace file");
    }

    std::vector<uint8_t> bytes;
    if (!serialize_trace(buf, bytes, allow_synthetic, err)) return false;

    static std::atomic<uint64_t> tmp_seq{0};
    const std::string tmp =
        path + ".tmp." + std::to_string(static_cast<long long>(::getpid())) + "." +
        std::to_string(tmp_seq.fetch_add(1, std::memory_order_relaxed));
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    if (fd < 0) return set_err(err, "failed to create DF2TRC2 temp file");

    bool ok = ::fchmod(fd, 0600) == 0 && write_all(fd, bytes.data(), bytes.size()) &&
              ::fsync(fd) == 0;
    int close_rc = ::close(fd);
    if (!ok || close_rc != 0) {
        ::unlink(tmp.c_str());
        return set_err(err, "failed writing DF2TRC2 temp file");
    }

    if (refuse_existing) {
        // Atomic no-clobber link + unlink avoids TOCTOU overwrite races.
        if (::link(tmp.c_str(), path.c_str()) != 0) {
            ::unlink(tmp.c_str());
            return set_err(err, "atomic no-clobber publish failed for DF2TRC2 trace");
        }
        ::unlink(tmp.c_str());
    } else if (::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        return set_err(err, "atomic rename failed for DF2TRC2 trace");
    }
    if (!fsync_parent_dir(path)) {
        return set_err(err, "failed to fsync parent directory for DF2TRC2 trace");
    }

    if (out_file_sha256 && !sha256_bytes_raw(bytes.data(), bytes.size(), out_file_sha256))
        return set_err(err, "OpenSSL file SHA-256 failed");
    if (out_bytes_written) *out_bytes_written = uint64_t(bytes.size());
    return true;
}

bool read_trace_verified(const std::string &path, TraceBuffer &out, bool allow_synthetic,
                         std::string *err) {
    if (path.empty()) return set_err(err, "empty DF2TRC2 input path");
    int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return set_err(err, "failed to open DF2TRC2 trace (or symlink refused)");
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= int64_t(sizeof(Header)) ||
        uint64_t(st.st_size) > kMaxTraceBytes) {
        ::close(fd);
        return set_err(err, "invalid DF2TRC2 file type or size");
    }
    std::vector<uint8_t> data(size_t(st.st_size));
    size_t off = 0;
    while (off < data.size()) {
        ssize_t r = ::read(fd, data.data() + off, data.size() - off);
        if (r < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            return set_err(err, "read error on DF2TRC2 trace");
        }
        if (r == 0) {
            ::close(fd);
            return set_err(err, "unexpected EOF on DF2TRC2 trace");
        }
        off += size_t(r);
    }
    ::close(fd);
    return parse_trace_bytes(data.data(), data.size(), out, allow_synthetic, err);
}

bool simulate_offline_capture(const SimConfig &cfg, SimResult &res, std::string *err) {
    res = SimResult{};
    if (cfg.prompt_len < 1u || cfg.gen_len < kMinTail ||
        cfg.prompt_len + cfg.gen_len > kMaxSeqLen)
        return set_err(err, "invalid simulation prompt_len/gen_len");

    std::vector<uint32_t> tokens;
    if (!cfg.prompt_tokens.empty()) {
        if (cfg.prompt_tokens.size() != cfg.prompt_len)
            return set_err(err, "prompt_tokens length != prompt_len");
        for (uint32_t tok : cfg.prompt_tokens) {
            if (tok < 3u || tok >= uint32_t(kVocab) || tok == kImageToken || tok == kEosId)
                return set_err(err, "invalid authorized synthetic prompt token ID");
        }
        tokens = cfg.prompt_tokens;
    } else {
        uint64_t st = cfg.seed ^ 0xD1B54A32D192ED03ULL;
        tokens.resize(cfg.prompt_len);
        for (uint32_t i = 0; i < cfg.prompt_len; ++i) {
            tokens[i] = uint32_t(3u + (splitmix64(st) % 60000u));
        }
    }

    const uint32_t tk = (cfg.mode == HM_DF2_MODE_TEACHER) ? cfg.teacher_k : 0u;
    hm_df2_session_cfg_t scfg{};
    scfg.abi_version = HM_DF2_CAPTURE_ABI_VERSION;
    scfg.seq_id = cfg.seq_id;
    scfg.mode = cfg.mode;
    scfg.teacher_k = tk;
    scfg.flags = cfg.session_flags;
    scfg.sample_temp = cfg.sample_temp;
    scfg.sample_top_p = cfg.sample_top_p;
    scfg.sample_top_k = cfg.sample_top_k;

    CaptureSession sess;
    if (!sess.begin(scfg, tk, err)) return false;

    auto commit_sim = [&](const CausalSimStep &step, uint32_t p0, uint32_t valid_rows, bool prefill,
                          const uint32_t *step_toks) -> bool {
        StepMasks masks{kTapFullMask, kStageFullMask, kStageFullMask, true, valid_rows};
        std::array<const uint16_t *, kTaps> tp{};
        std::array<const uint16_t *, kStages> wp{};
        std::array<const int32_t *, kStages> pp{};
        for (uint32_t t = 0; t < kTaps; ++t) tp[t] = step.taps[t].data();
        for (uint32_t s = 0; s < kStages; ++s) {
            wp[s] = step.win[s].data();
            pp[s] = step.picks[s].data();
        }
        return sess.seq.commit_host_span(
            masks, p0, valid_rows, prefill, step_toks, tp, step.kv.data(), wp, pp,
            tk ? step.teacher_ids.data() : nullptr, tk ? step.teacher_logp.data() : nullptr, err);
    };

    // 1. Prefill span [0, prompt_len).
    CausalSimStep pre_step;
    if (!run_causal_sim_rows(tokens, 0u, cfg.prompt_len, tk, cfg.seed, pre_step, err)) return false;
    if (!commit_sim(pre_step, 0u, cfg.prompt_len, true, tokens.data())) return false;
    uint32_t next_tok = pre_step.next_tokens.back();

    // 2. Decode gen_len tokens, including one simulated 3-row spec step with 2 rejected drafts
    //    to prove rejected rows never contaminate the trace.
    uint32_t generated = 0;
    while (generated < cfg.gen_len) {
        const uint32_t p0 = uint32_t(tokens.size());
        if (generated == 2u && cfg.gen_len - generated >= 2u) {
            // Stage 3 rows [next_tok, fake_reject_1, fake_reject_2], commit only valid_rows == 1.
            std::vector<uint32_t> staged_prefix = tokens;
            staged_prefix.push_back(next_tok);
            staged_prefix.push_back(99991u);
            staged_prefix.push_back(99992u);
            CausalSimStep spec_step;
            if (!run_causal_sim_rows(staged_prefix, p0, 3u, tk, cfg.seed, spec_step, err))
                return false;
            if (!commit_sim(spec_step, p0, 1u, false, staged_prefix.data() + p0)) return false;
            tokens.push_back(next_tok);
            next_tok = spec_step.next_tokens[0];
            ++generated;
            res.speculative_rejection_excluded = true;
            continue;
        }
        tokens.push_back(next_tok);
        CausalSimStep dec_step;
        if (!run_causal_sim_rows(tokens, p0, 1u, tk, cfg.seed, dec_step, err)) return false;
        if (!commit_sim(dec_step, p0, 1u, false, tokens.data() + p0)) return false;
        next_tok = dec_step.next_tokens[0];
        ++generated;
    }

    // Verify rejected sentinel tokens never entered the session.
    for (int32_t t : sess.seq.tokens) {
        if (t == 99991 || t == 99992)
            return set_err(err, "rejected speculative sentinel leaked into trace");
    }

    // 3. Strictly verify zero future conditioning leakage: mutate tokens[anchor..] and re-run
    //    prefix [0, anchor); every tap, global_kv, window, pick, and teacher top-k row < anchor
    //    must be bit-for-bit identical!
    const uint32_t anchor = cfg.prompt_len + 2u;
    std::vector<uint32_t> mutated = tokens;
    for (uint32_t i = anchor; i < mutated.size(); ++i) {
        mutated[i] = uint32_t(3u + ((mutated[i] + 1337u) % 60000u));
    }
    CausalSimStep ref_prefix, mut_prefix;
    if (!run_causal_sim_rows(tokens, 0u, anchor, tk, cfg.seed, ref_prefix, err) ||
        !run_causal_sim_rows(mutated, 0u, anchor, tk, cfg.seed, mut_prefix, err))
        return false;
    bool causal_ok = (ref_prefix.kv == mut_prefix.kv) &&
                     (ref_prefix.teacher_ids == mut_prefix.teacher_ids) &&
                     (ref_prefix.teacher_logp == mut_prefix.teacher_logp);
    for (uint32_t t = 0; t < kTaps; ++t) causal_ok &= (ref_prefix.taps[t] == mut_prefix.taps[t]);
    for (uint32_t s = 0; s < kStages; ++s) {
        causal_ok &= (ref_prefix.win[s] == mut_prefix.win[s]) &&
                     (ref_prefix.picks[s] == mut_prefix.picks[s]);
    }
    // Also verify committed session rows [0, anchor) match ref_prefix bit-for-bit.
    causal_ok &= std::memcmp(sess.seq.global_kv.data(), ref_prefix.kv.data(),
                             ref_prefix.kv.size() * sizeof(uint16_t)) == 0;
    for (uint32_t t = 0; t < kTaps; ++t) {
        causal_ok &= std::memcmp(sess.seq.taps[t].data(), ref_prefix.taps[t].data(),
                                 ref_prefix.taps[t].size() * sizeof(uint16_t)) == 0;
    }
    if (tk > 0) {
        causal_ok &= std::memcmp(sess.seq.teacher_ids.data(), ref_prefix.teacher_ids.data(),
                                 ref_prefix.teacher_ids.size() * sizeof(int32_t)) == 0 &&
                     std::memcmp(sess.seq.teacher_logp.data(), ref_prefix.teacher_logp.data(),
                                 ref_prefix.teacher_logp.size() * sizeof(float)) == 0;
    }
    if (!causal_ok) return set_err(err, "future conditioning leakage detected in simulation");
    res.zero_future_leakage_verified = true;

    res.tokens = sess.seq.tokens;
    hm_df2_flush_req_t freq{};
    freq.abi_version = HM_DF2_CAPTURE_ABI_VERSION;
    freq.seq_id = cfg.seq_id;
    freq.out_path = cfg.out_path.c_str();
    if (!sess.flush(freq, &res.flush_out, err)) return false;
    return true;
}

#if HM_ENABLE_DF2_CAPTURE

hm_engine_status_t validate_runtime_step_isolation(const Engine &e, const StepPlan &plan) {
    if (!e.df2_capture_active()) return HM_ENGINE_OK;
    std::string err;
    if (!e.df2_session) {
        // On rank 0, an armed capture engine with no session rejects all non-cancel serving traffic.
        CaptureSession empty{};
        if (!empty.validate_step_isolation(plan, e.cfg.rank, &err)) {
            std::fprintf(stderr, "halomesh_runtime: df2 isolation rejected step: %s\n", err.c_str());
            return HM_ENGINE_E_PROTOCOL;
        }
        return HM_ENGINE_OK;
    }
    if (!e.df2_session->validate_step_isolation(plan, e.cfg.rank, &err)) {
        std::fprintf(stderr, "halomesh_runtime: df2 isolation rejected step: %s\n", err.c_str());
        return HM_ENGINE_E_PROTOCOL;
    }
    return HM_ENGINE_OK;
}

hm_engine_status_t commit_device_span(Engine &e, const SeqState &s, uint32_t row0,
                                      uint32_t valid_rows, const uint32_t *tokens, uint32_t p0,
                                      bool prefill) {
    if (!e.df2_capture_active()) return HM_ENGINE_OK;
    if (!e.df2_step.complete()) return HM_ENGINE_E_PROTOCOL;
    if (!e.df2_step.rows || !valid_rows ||
        uint64_t(row0) + uint64_t(valid_rows) > uint64_t(e.df2_step.rows) ||
        uint64_t(row0) + uint64_t(valid_rows) > uint64_t(e.df2_capture_rows) ||
        !e.df2_tap_staged || !e.df2_kv_staged || !e.df2_win_staged || !e.df2_picks_staged) {
        return HM_ENGINE_E_CAPACITY;
    }
    if (e.cfg.rank == 0) {
        if (!e.df2_session || !e.df2_session->active || e.df2_session->bound_seq_id != s.seq_id)
            return HM_ENGINE_E_PROTOCOL;
    }

    // Opt-in offline target top-k teacher extraction (lockstep across all 3 TP3 ranks when
    // df2_teacher_k > 0; projects ONLY accepted valid_rows from final Layer-39 tap[3], leaving
    // sampling completely untouched).
    std::vector<int32_t> host_teacher_ids;
    std::vector<float> host_teacher_logp;
    const uint32_t tk = e.df2_teacher_k;
    if (tk > 0) {
        if (!e.w.head_rows || e.w.head_rows != e.w.head.rows) return HM_ENGINE_E_CAPACITY;
        if (e.p_raw_buf.size() < size_t(kVocab)) e.p_raw_buf.resize(kVocab);
        if (e.cfg.rank == 0) {
            host_teacher_ids.resize(size_t(valid_rows) * tk);
            host_teacher_logp.resize(size_t(valid_rows) * (tk + 1u));
        }
        const uint16_t *tap3_base =
            e.df2_tap_staged + (size_t(3) * e.df2_capture_rows + row0) * size_t(kHidden);
        // Use the exact serving head chunk policy (head_chunk/cap/balance in half-open row
        // order) so teacher logits match HeadProjection::load rather than an ad-hoc row tile.
        for (uint32_t done = 0; done < valid_rows;) {
            HeadChunk chunk = head_chunk(done, valid_rows, e.w.head_rows);
            if (!chunk.count || chunk.first != done || chunk.count > valid_rows - done)
                return HM_ENGINE_E_CAPACITY;
            hm_engine_status_t lst = linear_bf16_to_f32(
                e, tap3_base + size_t(chunk.first) * size_t(kHidden), e.w.head, chunk.count,
                e.index_logits);
            if (lst != HM_ENGINE_OK) return lst;
            for (uint32_t i = 0; i < chunk.count; ++i) {
                hm_engine_status_t gst = gather_full_logits(
                    e, e.index_logits + size_t(i) * e.w.head_rows, e.w.head_rows, e.w.head_off,
                    e.p_raw_buf.data());
                if (gst != HM_ENGINE_OK) return gst;
                if (e.cfg.rank == 0) {
                    std::string terr;
                    const uint32_t r = chunk.first + i;
                    if (!extract_teacher_topk_row(e.p_raw_buf.data(), uint32_t(kVocab), tk,
                                                  host_teacher_ids.data() + size_t(r) * tk,
                                                  host_teacher_logp.data() + size_t(r) * (tk + 1u),
                                                  &terr)) {
                        std::fprintf(stderr, "halomesh_runtime: df2 teacher extract failed: %s\n",
                                     terr.c_str());
                        return HM_ENGINE_E_NONFINITE;
                    }
                }
            }
            done += chunk.count;
        }
    }

    if (e.cfg.rank != 0) return HM_ENGINE_OK;

    // Opt-in offline trace collection path only (never runs when df2_capture_rows == 0).
    // Queue all accepted-span D2H copies asynchronously and synchronize once before host commit.
    auto stream = static_cast<hipStream_t>(e.stream);
    const size_t tap_row_el = size_t(valid_rows) * size_t(kHidden);
    const size_t kv_row_el = size_t(valid_rows) * size_t(kKVDim);
    const size_t pick_row_el = size_t(valid_rows) * size_t(kIndexTopK);

    std::array<std::vector<uint16_t>, kTaps> host_taps;
    std::vector<uint16_t> host_kv(kv_row_el);
    std::array<std::vector<uint16_t>, kStages> host_win;
    std::array<std::vector<int32_t>, kStages> host_picks;

    for (uint32_t t = 0; t < kTaps; ++t) {
        host_taps[t].resize(tap_row_el);
        const uint16_t *src =
            e.df2_tap_staged + (size_t(t) * e.df2_capture_rows + row0) * size_t(kHidden);
        if (hipMemcpyAsync(host_taps[t].data(), src, tap_row_el * sizeof(uint16_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess)
            return HM_ENGINE_E_HIP;
    }
    if (hipMemcpyAsync(host_kv.data(), e.df2_kv_staged + size_t(row0) * size_t(kKVDim),
                       kv_row_el * sizeof(uint16_t), hipMemcpyDeviceToHost, stream) != hipSuccess)
        return HM_ENGINE_E_HIP;

    for (uint32_t st = 0; st < kStages; ++st) {
        host_win[st].resize(kv_row_el);
        const uint16_t *wsrc =
            e.df2_win_staged + (size_t(st) * e.df2_capture_rows + row0) * size_t(kKVDim);
        if (hipMemcpyAsync(host_win[st].data(), wsrc, kv_row_el * sizeof(uint16_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess)
            return HM_ENGINE_E_HIP;

        host_picks[st].resize(pick_row_el);
        const int32_t *psrc =
            e.df2_picks_staged + (size_t(st) * e.df2_capture_rows + row0) * size_t(kIndexTopK);
        if (hipMemcpyAsync(host_picks[st].data(), psrc, pick_row_el * sizeof(int32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess)
            return HM_ENGINE_E_HIP;
    }
    if (hipStreamSynchronize(stream) != hipSuccess) return HM_ENGINE_E_HIP;

    std::array<const uint16_t *, kTaps> tap_ptrs{};
    std::array<const uint16_t *, kStages> win_ptrs{};
    std::array<const int32_t *, kStages> pick_ptrs{};
    for (uint32_t t = 0; t < kTaps; ++t) tap_ptrs[t] = host_taps[t].data();
    for (uint32_t st = 0; st < kStages; ++st) {
        win_ptrs[st] = host_win[st].data();
        pick_ptrs[st] = host_picks[st].data();
    }
    std::string err;
    if (!e.df2_session->seq.commit_host_span(
            e.df2_step, p0, valid_rows, prefill, tokens, tap_ptrs, host_kv.data(), win_ptrs,
            pick_ptrs, tk ? host_teacher_ids.data() : nullptr,
            tk ? host_teacher_logp.data() : nullptr, &err)) {
        std::fprintf(stderr, "halomesh_runtime: df2 capture commit rejected: %s\n", err.c_str());
        return HM_ENGINE_E_PROTOCOL;
    }
    return HM_ENGINE_OK;
}

#endif // HM_ENABLE_DF2_CAPTURE

} // namespace hmrt::df2
