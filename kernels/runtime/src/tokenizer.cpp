#include "runtime_internal.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace hmrt {

/* ----------------------------- minimal JSON ----------------------------- */
struct J {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } t = NUL;
    bool b = false;
    double n = 0;
    std::string s;
    std::vector<J> a;
    std::vector<std::pair<std::string, J>> o;
    const J *get(const char *key) const {
        if (t != OBJ) return nullptr;
        for (const auto &kv : o)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }
};

struct JP {
    const char *p, *end;
    bool fail = false;
    void ws() {
        while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
    }
    uint32_t hex4() {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            if (p >= end) { fail = true; return 0; }
            char c = *p++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
            else { fail = true; return 0; }
        }
        return v;
    }
    static void put_utf8(std::string &out, uint32_t cp) {
        if (cp < 0x80) out.push_back(char(cp));
        else if (cp < 0x800) {
            out.push_back(char(0xC0 | (cp >> 6)));
            out.push_back(char(0x80 | (cp & 63)));
        } else if (cp < 0x10000) {
            out.push_back(char(0xE0 | (cp >> 12)));
            out.push_back(char(0x80 | ((cp >> 6) & 63)));
            out.push_back(char(0x80 | (cp & 63)));
        } else {
            out.push_back(char(0xF0 | (cp >> 18)));
            out.push_back(char(0x80 | ((cp >> 12) & 63)));
            out.push_back(char(0x80 | ((cp >> 6) & 63)));
            out.push_back(char(0x80 | (cp & 63)));
        }
    }
    std::string str() {
        if (p >= end || *p != '"') { fail = true; return {}; }
        ++p;
        std::string out;
        while (p < end) {
            char c = *p++;
            if (c == '"') return out;
            if (c != '\\') { out.push_back(c); continue; }
            if (p >= end) break;
            char e = *p++;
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
                if (cp >= 0xD800 && cp <= 0xDBFF && p + 1 < end && p[0] == '\\' && p[1] == 'u') {
                    p += 2;
                    uint32_t lo = hex4();
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                }
                put_utf8(out, cp);
                break;
            }
            default: fail = true; break;
            }
        }
        fail = true;
        return out;
    }
    J val() {
        ws();
        J v;
        if (p >= end) { fail = true; return v; }
        char c = *p;
        if (c == '"') {
            v.t = J::STR;
            v.s = str();
        } else if (c == '{') {
            v.t = J::OBJ;
            ++p;
            ws();
            if (p < end && *p == '}') { ++p; return v; }
            while (!fail) {
                ws();
                std::string k = str();
                ws();
                if (p >= end || *p != ':') { fail = true; break; }
                ++p;
                J x = val();
                v.o.emplace_back(std::move(k), std::move(x));
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; break; }
                fail = true;
            }
        } else if (c == '[') {
            v.t = J::ARR;
            ++p;
            ws();
            if (p < end && *p == ']') { ++p; return v; }
            while (!fail) {
                v.a.push_back(val());
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; break; }
                fail = true;
            }
        } else if (c == 't') {
            v.t = J::BOOL; v.b = true; p += 4;
        } else if (c == 'f') {
            v.t = J::BOOL; v.b = false; p += 5;
        } else if (c == 'n') {
            v.t = J::NUL; p += 4;
        } else {
            v.t = J::NUM;
            const char *s = p;
            while (p < end && (std::isdigit((unsigned char)*p) || *p == '-' || *p == '+' || *p == '.' ||
                               *p == 'e' || *p == 'E')) ++p;
            v.n = std::strtod(std::string(s, p).c_str(), nullptr);
        }
        return v;
    }
};

/* ----------------------------- tokenizer ------------------------------- */
struct AddedTok {
    uint32_t id;
    std::string content;
    bool special;
};

enum class TokFlavor { DeepSeek, Tekken };
struct Tok {
    TokFlavor flavor = TokFlavor::DeepSeek;
    uint32_t unk_id = 2, bos_id = 0;
    bool add_bos = false;
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, uint32_t> vocab;
    std::unordered_map<std::string, uint32_t> ranks;
    std::vector<AddedTok> added;
    uint32_t b2u[256];
    int u2b[0x300];
    uint32_t max_added_len = 0;
    std::array<std::vector<uint32_t>, 256> added_by_first;
};

#include "unicode_tables.inc"
template<size_t N>
static bool in_ranges(uint32_t cp, const uint32_t (&r)[N]) {
    static_assert(N % 2 == 0);
    size_t lo = 0, hi = N / 2;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp < r[2 * mid]) hi = mid;
        else if (cp > r[2 * mid + 1]) lo = mid + 1;
        else return true;
    }
    return false;
}
static bool is_L(uint32_t c) { return in_ranges(c, kL); }
static bool is_M(uint32_t c) { return in_ranges(c, kM); }
static bool is_N(uint32_t c) { return in_ranges(c, kN); }
static bool is_P(uint32_t c) { return in_ranges(c, kP); }
static bool is_S(uint32_t c) { return in_ranges(c, kS); }
static bool is_WS(uint32_t c) { return in_ranges(c, kWS); }
static bool is_cjk(uint32_t c) {
    return (c >= 0x4E00 && c <= 0x9FA5) || (c >= 0x3040 && c <= 0x309F) ||
           (c >= 0x30A0 && c <= 0x30FF);
}
static bool is_ascii_punct(uint32_t c) {
    if (c < 33 || c > 126) return false;
    switch (c) {
    case '!': case '"': case '#': case '$': case '%': case '&': case '\'': case '(':
    case ')': case '*': case '+': case ',': case '-': case '.': case '/': case ':':
    case ';': case '<': case '=': case '>': case '?': case '@': case '[': case '\\':
    case ']': case '^': case '_': case '`': case '{': case '|': case '}': case '~':
        return true;
    default: return false;
    }
}

static std::vector<uint32_t> utf8_cps(const std::string &s, std::vector<size_t> *offsets = nullptr) {
    std::vector<uint32_t> cps;
    if (offsets) { offsets->clear(); offsets->push_back(0); }
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = (unsigned char)s[i];
        uint32_t cp = 0xFFFD;
        size_t len = 1;
        if (c < 0x80) { cp = c; len = 1; }
        else if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = ((c & 31) << 6) | ((unsigned char)s[i + 1] & 63); len = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((c & 15) << 12) | (((unsigned char)s[i + 1] & 63) << 6) |
                 ((unsigned char)s[i + 2] & 63);
            len = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp = ((c & 7) << 18) | (((unsigned char)s[i + 1] & 63) << 12) |
                 (((unsigned char)s[i + 2] & 63) << 6) | ((unsigned char)s[i + 3] & 63);
            len = 4;
        }
        cps.push_back(cp);
        i += len;
        if (offsets) offsets->push_back(i);
    }
    return cps;
}
static void put_utf8(std::string &out, uint32_t cp) { JP::put_utf8(out, cp); }

static void split_isolated(const std::vector<uint32_t> &cps, std::vector<uint32_t> &ranges,
                           int kind) {
    size_t i = 0, n = cps.size();
    while (i < n) {
        size_t j = i;
        if (kind == 0) { /* \p{N}{1,3} */
            while (j < n && is_N(cps[j]) && j - i < 3) ++j;
        } else {
            while (j < n && is_cjk(cps[j])) ++j;
        }
        if (j > i) {
            ranges.push_back(uint32_t(i));
            ranges.push_back(uint32_t(j));
            i = j;
        } else
            ++i;
    }
}

static void split_isolated_ranges(const std::vector<uint32_t> &cps, std::vector<uint32_t> &segs,
                                  int kind) {
    std::vector<uint32_t> matches;
    split_isolated(cps, matches, kind);
    size_t cursor = 0;
    for (size_t m = 0; m < matches.size(); m += 2) {
        uint32_t s = matches[m], e = matches[m + 1];
        if (s > cursor) {
            segs.push_back(uint32_t(cursor));
            segs.push_back(s);
        }
        segs.push_back(s);
        segs.push_back(e);
        cursor = e;
    }
    if (cursor < cps.size()) {
        segs.push_back(uint32_t(cursor));
        segs.push_back(uint32_t(cps.size()));
    }
}

/* Returns match length at i for the DeepSeek GPT-style split pattern. */
static size_t match_main(const std::vector<uint32_t> &cps, size_t i) {
    size_t n = cps.size();
    if (i >= n) return 0;
    uint32_t c = cps[i];
    /* alt a: [ASCII punct][A-Za-z]+ */
    if (is_ascii_punct(c) && i + 1 < n && cps[i + 1] < 128 &&
        std::isalpha((unsigned char)cps[i + 1])) {
        size_t j = i + 1;
        while (j < n && cps[j] < 128 && std::isalpha((unsigned char)cps[j])) ++j;
        return j - i;
    }
    /* alt b: optional non-CR/LF non-L/P/S char, then [L M]+ */
    if (!(c == '\r' || c == '\n' || is_L(c) || is_P(c) || is_S(c))) {
        if (i + 1 < n && (is_L(cps[i + 1]) || is_M(cps[i + 1]))) {
            size_t j = i + 1;
            while (j < n && (is_L(cps[j]) || is_M(cps[j]))) ++j;
            return j - i;
        }
    }
    if (is_L(c) || is_M(c)) {
        size_t j = i;
        while (j < n && (is_L(cps[j]) || is_M(cps[j]))) ++j;
        return j - i;
    }
    /* alt c: optional space, [P S]+, CR/LF* */
    {
        size_t j = i;
        if (c == ' ' && i + 1 < n && (is_P(cps[i + 1]) || is_S(cps[i + 1]))) j = i + 1;
        if (is_P(cps[j]) || is_S(cps[j])) {
            while (j < n && (is_P(cps[j]) || is_S(cps[j]))) ++j;
            while (j < n && (cps[j] == '\r' || cps[j] == '\n')) ++j;
            return j - i;
        }
    }
    if (is_WS(c)) {
        size_t j = i;
        while (j < n && is_WS(cps[j])) ++j;
        /* alt d: \s*[\r\n]+ -> ends with one or more newlines */
        size_t k = j;
        while (k > i && (cps[k - 1] == '\r' || cps[k - 1] == '\n')) --k;
        if (k < j) return j - i;
        /* alt e: \s+(?!\S): all but the last whitespace before non-space */
        if (j == n) return j - i;
        if (j - i >= 2) return (j - i) - 1;
        /* alt f: \s+ */
        return j - i;
    }
    return 0;
}

static void split_main(const std::vector<uint32_t> &cps, std::vector<uint32_t> &segs) {
    size_t n = cps.size(), i = 0, cursor = 0;
    while (i < n) {
        size_t len = match_main(cps, i);
        if (len > 0) {
            if (i > cursor) {
                segs.push_back(uint32_t(cursor));
                segs.push_back(uint32_t(i));
            }
            segs.push_back(uint32_t(i));
            segs.push_back(uint32_t(i + len));
            i += len;
            cursor = i;
        } else
            ++i;
    }
    if (cursor < n) {
        segs.push_back(uint32_t(cursor));
        segs.push_back(uint32_t(n));
    }
}

static void initialize_byte_map(Tok &t) {
    std::memset(t.u2b, 0xff, sizeof(t.u2b));
    uint32_t next = 256;
    for (int b = 0; b < 256; ++b) {
        bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        uint32_t cp = direct ? uint32_t(b) : next++;
        t.b2u[b] = cp;
        if (cp < 0x300) t.u2b[cp] = b;
    }
}

static void bpe_piece(const Tok &t, const std::vector<uint8_t> &bytes, std::vector<uint32_t> &out) {
    std::vector<std::string> syms;
    syms.reserve(bytes.size());
    for (uint8_t b : bytes) {
        std::string s;
        put_utf8(s, t.b2u[b]);
        syms.push_back(std::move(s));
    }
    while (syms.size() > 1) {
        uint32_t best_rank = UINT32_MAX;
        size_t best_pos = 0;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            std::string key = syms[i];
            key.push_back('\0');
            key += syms[i + 1];
            auto it = t.ranks.find(key);
            if (it != t.ranks.end() && it->second < best_rank) {
                best_rank = it->second;
                best_pos = i;
            }
        }
        if (best_rank == UINT32_MAX) break;
        std::string key = syms[best_pos];
        key.push_back('\0');
        key += syms[best_pos + 1];
        std::string merged = syms[best_pos] + syms[best_pos + 1];
        std::vector<std::string> next;
        next.reserve(syms.size());
        for (size_t i = 0; i < syms.size();) {
            if (i + 1 < syms.size()) {
                std::string k2 = syms[i];
                k2.push_back('\0');
                k2 += syms[i + 1];
                if (k2 == key) {
                    next.push_back(merged);
                    i += 2;
                    continue;
                }
            }
            next.push_back(syms[i]);
            ++i;
        }
        syms.swap(next);
    }
    for (const auto &s : syms) {
        auto it = t.vocab.find(s);
        if (it == t.vocab.end()) {
            out.push_back(t.unk_id);
            continue;
        }
        out.push_back(it->second);
    }
}


static size_t tekken_match(const std::vector<uint32_t> &cps, size_t i) {
    const size_t n = cps.size();
    if (i >= n) return 0;
    const uint32_t c = cps[i];
    auto is_ws = [](uint32_t x) { return is_WS(x); };
    // 1: [^\r\n\p{L}\p{N}]?\p{L}+
    {
        size_t j = i;
        if (!(c == '\r' || c == '\n' || is_L(c) || is_N(c)) && i + 1 < n && is_L(cps[i + 1]))
            j = i + 1;
        if (j < n && is_L(cps[j])) {
            while (j < n && is_L(cps[j])) ++j;
            return j - i;
        }
    }
    // 2: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) -- right aligned 3s
    if (is_N(c)) {
        size_t r = i;
        while (r < n && is_N(cps[r])) ++r;
        size_t len = r - i;
        return (len % 3) ? (len % 3) : std::min<size_t>(3, len);
    }
    // 3:  ?[^\s\p{L}\p{N}]+[\r\n]*
    {
        size_t j = i;
        auto sym = [&](uint32_t x) { return !is_ws(x) && !is_L(x) && !is_N(x); };
        if (c == ' ' && i + 1 < n && sym(cps[i + 1])) j = i + 1;
        if (j < n && sym(cps[j])) {
            while (j < n && sym(cps[j])) ++j;
            while (j < n && (cps[j] == '\r' || cps[j] == '\n')) ++j;
            return j - i;
        }
    }
    // 4: \s*[\r\n]+
    if (is_ws(c)) {
        size_t j = i;
        while (j < n && is_ws(cps[j])) ++j;
        size_t last_nl = 0;
        bool has_nl = false;
        for (size_t k = i; k < j; ++k)
            if (cps[k] == '\r' || cps[k] == '\n') { last_nl = k + 1; has_nl = true; }
        if (has_nl) return last_nl - i;
        // 5: \s+(?!\S) then 6: \s+
        if (j == n) return j - i;
        if (j - i >= 2) return (j - i) - 1;
        return j - i;
    }
    return 0;
}
static void encode_segment_tekken(const Tok &t, const std::string &seg,
                                  std::vector<uint32_t> &out) {
    std::vector<size_t> offs;
    auto cps = utf8_cps(seg, &offs);
    size_t i = 0, cursor = 0;
    auto flush = [&](size_t a, size_t b) {
        if (b > a) {
            std::vector<uint8_t> bytes(seg.begin() + offs[a], seg.begin() + offs[b]);
            bpe_piece(t, bytes, out);
        }
    };
    while (i < cps.size()) {
        size_t len = tekken_match(cps, i);
        if (!len) { ++i; continue; }
        if (i > cursor) flush(cursor, i);
        flush(i, i + len);
        i += len;
        cursor = i;
    }
    if (cursor < cps.size()) flush(cursor, cps.size());
}

static void encode_segment(const Tok &t, const std::string &seg, std::vector<uint32_t> &out) {
    if (t.flavor == TokFlavor::Tekken) { encode_segment_tekken(t, seg, out); return; }
    std::vector<size_t> offs;
    auto cps = utf8_cps(seg, &offs);
    auto run = [&](const std::vector<uint32_t> &in, int step) {
        std::vector<uint32_t> r;
        if (step == 0) split_isolated_ranges(in, r, 0);
        else if (step == 1) split_isolated_ranges(in, r, 1);
        else split_main(in, r);
        return r;
    };
    std::vector<uint32_t> step1 = run(cps, 0);
    for (size_t q = 0; q < step1.size(); q += 2) {
        std::vector<uint32_t> sub(cps.begin() + step1[q], cps.begin() + step1[q + 1]);
        std::vector<uint32_t> step2 = run(sub, 1);
        for (size_t p = 0; p < step2.size(); p += 2) {
            std::vector<uint32_t> sub2(sub.begin() + step2[p], sub.begin() + step2[p + 1]);
            std::vector<uint32_t> step3 = run(sub2, 2);
            for (size_t z = 0; z < step3.size(); z += 2) {
                size_t a = step1[q] + step2[p] + step3[z];
                size_t b = step1[q] + step2[p] + step3[z + 1];
                std::vector<uint8_t> bytes(seg.begin() + offs[a], seg.begin() + offs[b]);
                bpe_piece(t, bytes, out);
            }
        }
    }
}

hm_engine_status_t tokenizer_load(Engine &e, const char *path) {
    if (!path || !*path) return HM_ENGINE_OK;
    std::string file = path;
    if (file.size() >= 5 && file.substr(file.size() - 5) == ".json") {
        /* already the tokenizer file */
    } else {
        if (!file.empty() && file.back() != '/') file.push_back('/');
        file += "tokenizer.json";
    }
    std::ifstream in(file, std::ios::binary);
    if (!in) return HM_ENGINE_E_TOKENIZER;
    std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    JP parser{data.data(), data.data() + data.size()};
    J root = parser.val();
    if (parser.fail || root.t != J::OBJ) return HM_ENGINE_E_TOKENIZER;
    auto *model = root.get("model");
    auto *vocab = model ? model->get("vocab") : nullptr;
    auto *merges = model ? model->get("merges") : nullptr;
    auto *added = root.get("added_tokens");
    if (!vocab || vocab->t != J::OBJ || !merges || merges->t != J::ARR) return HM_ENGINE_E_TOKENIZER;
    auto tok = std::make_unique<Tok>();
    tok->id_to_token.resize(kVocab);
    initialize_byte_map(*tok);
    for (const auto &kv : vocab->o) {
        uint32_t id = uint32_t(kv.second.n);
        if (id >= kVocab) return HM_ENGINE_E_TOKENIZER;
        tok->vocab.emplace(kv.first, id);
        tok->id_to_token[id] = kv.first;
    }
    for (size_t i = 0; i < merges->a.size(); ++i) {
        const std::string &m = merges->a[i].s;
        size_t sp = m.find(' ');
        if (sp == std::string::npos) return HM_ENGINE_E_TOKENIZER;
        std::string key = m.substr(0, sp);
        key.push_back('\0');
        key += m.substr(sp + 1);
        tok->ranks.emplace(std::move(key), uint32_t(i));
    }
    if (added && added->t == J::ARR) {
        for (const auto &a : added->a) {
            auto *id = a.get("id");
            auto *content = a.get("content");
            auto *special = a.get("special");
            if (!id || !content || content->t != J::STR) return HM_ENGINE_E_TOKENIZER;
            AddedTok at{uint32_t(id->n), content->s, special && special->t == J::BOOL && special->b};
            if (at.id >= kVocab) return HM_ENGINE_E_TOKENIZER;
            tok->id_to_token[at.id] = at.content;
            tok->added.push_back(at);
            tok->max_added_len = std::max<uint32_t>(tok->max_added_len, uint32_t(at.content.size()));
        }
    }
    std::sort(tok->added.begin(), tok->added.end(), [](const AddedTok &a, const AddedTok &b) {
        return a.content.size() > b.content.size();
    });
    for (size_t i = 0; i < tok->added.size(); ++i) {
        unsigned char c = (unsigned char)tok->added[i].content[0];
        tok->added_by_first[c].push_back(uint32_t(i));
    }
    e.tok = tok.release();
    return HM_ENGINE_OK;
}


hm_engine_status_t tokenizer_load_nemo(Engine &e, const nemo::TokenizerMeta &meta) {
    if (meta.tokens.size() != size_t(nemo::kV) || meta.types.size() != meta.tokens.size())
        return HM_ENGINE_E_TOKENIZER;
    auto tok = std::make_unique<Tok>();
    tok->flavor = TokFlavor::Tekken;
    tok->unk_id = meta.unk;
    tok->bos_id = meta.bos;
    tok->add_bos = meta.add_bos;
    initialize_byte_map(*tok);
    tok->id_to_token = meta.tokens;
    tok->vocab.reserve(meta.tokens.size() * 2);
    for (size_t i = 0; i < meta.tokens.size(); ++i)
        tok->vocab.emplace(meta.tokens[i], uint32_t(i));
    tok->ranks.reserve(meta.merges.size() * 2);
    for (size_t i = 0; i < meta.merges.size(); ++i) {
        const std::string &m = meta.merges[i];
        size_t sp = m.find(' ');
        if (sp == std::string::npos) return HM_ENGINE_E_TOKENIZER;
        std::string key = m.substr(0, sp);
        key.push_back('\0');
        key += m.substr(sp + 1);
        tok->ranks.emplace(std::move(key), uint32_t(i));
    }
    for (size_t i = 0; i < meta.tokens.size(); ++i) {
        if (meta.types[i] != 3) continue; // CONTROL special tokens
        tok->added.push_back({uint32_t(i), meta.tokens[i], true});
        tok->max_added_len = std::max<uint32_t>(tok->max_added_len,
                                                uint32_t(meta.tokens[i].size()));
    }
    std::sort(tok->added.begin(), tok->added.end(), [](const AddedTok &a, const AddedTok &b) {
        return a.content.size() > b.content.size();
    });
    for (size_t i = 0; i < tok->added.size(); ++i) {
        if (tok->added[i].content.empty()) continue;
        unsigned char c = (unsigned char)tok->added[i].content[0];
        tok->added_by_first[c].push_back(uint32_t(i));
    }
    e.tok = tok.release();
    return HM_ENGINE_OK;
}

size_t tokenizer_resident_bytes(const Engine &e) {
    if (!e.tok) return 0;
    const Tok &t = *e.tok;
    auto heap = [](const std::string &s) -> size_t {
        return s.capacity() > 15 ? s.capacity() + 1 : 0;
    };
    auto strings = [&](const std::vector<std::string> &v) {
        size_t bytes = v.capacity() * sizeof(std::string);
        for (const auto &s : v) bytes += heap(s);
        return bytes;
    };
    size_t total = sizeof(Tok) + strings(t.id_to_token);
    total += t.vocab.bucket_count() * sizeof(void *);
    total += t.vocab.size() * (sizeof(std::pair<const std::string, uint32_t>) + sizeof(void *));
    for (const auto &entry : t.vocab) total += heap(entry.first);
    total += t.ranks.bucket_count() * sizeof(void *);
    total += t.ranks.size() * (sizeof(std::pair<const std::string, uint32_t>) + sizeof(void *));
    for (const auto &entry : t.ranks) total += heap(entry.first);
    total += t.added.capacity() * sizeof(AddedTok);
    for (const auto &added : t.added) total += heap(added.content);
    for (const auto &list : t.added_by_first) total += list.capacity() * sizeof(uint32_t);
    return total;
}

std::string tokenizer_decode(const Tok &t, uint32_t token_id, bool *special) {
    if (token_id >= t.id_to_token.size()) return {};
    const std::string &s = t.id_to_token[token_id];
    bool is_added = false;
    for (const auto &a : t.added)
        if (a.id == token_id) { is_added = true; if (special) *special = a.special; break; }
    if (special && !is_added) *special = false;
    if (is_added) return s;
    std::string out;
    auto cps = utf8_cps(s);
    std::string bytes;
    for (uint32_t cp : cps) {
        if (cp < 0x300 && t.u2b[cp] >= 0) {
            bytes.push_back(char(t.u2b[cp]));
        } else {
            /* unknown mapped char: emit raw UTF-8 */
            put_utf8(bytes, cp);
        }
    }
    /* UTF-8 lossy decode */
    for (size_t i = 0; i < bytes.size();) {
        unsigned char c = (unsigned char)bytes[i];
        size_t len = 1;
        uint32_t cp = 0xFFFD;
        if (c < 0x80) { cp = c; }
        else if ((c & 0xE0) == 0xC0 && i + 1 < bytes.size() && ((unsigned char)bytes[i + 1] & 0xC0) == 0x80) {
            cp = ((c & 31) << 6) | ((unsigned char)bytes[i + 1] & 63); len = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < bytes.size() &&
                   ((unsigned char)bytes[i + 1] & 0xC0) == 0x80 && ((unsigned char)bytes[i + 2] & 0xC0) == 0x80) {
            cp = ((c & 15) << 12) | (((unsigned char)bytes[i + 1] & 63) << 6) |
                 ((unsigned char)bytes[i + 2] & 63);
            len = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < bytes.size() &&
                   ((unsigned char)bytes[i + 1] & 0xC0) == 0x80 &&
                   ((unsigned char)bytes[i + 2] & 0xC0) == 0x80 &&
                   ((unsigned char)bytes[i + 3] & 0xC0) == 0x80) {
            cp = ((c & 7) << 18) | (((unsigned char)bytes[i + 1] & 63) << 12) |
                 (((unsigned char)bytes[i + 2] & 63) << 6) | ((unsigned char)bytes[i + 3] & 63);
            len = 4;
        }
        put_utf8(out, cp);
        i += len;
    }
    return out;
}

static void encode_text(const Tok &t, const std::string &text, std::vector<uint32_t> &out) {
    size_t i = 0, seg_start = 0;
    while (i < text.size()) {
        unsigned char c = (unsigned char)text[i];
        const AddedTok *match = nullptr;
        for (uint32_t idx : t.added_by_first[c]) {
            const AddedTok &a = t.added[idx];
            if (text.size() - i >= a.content.size() &&
                text.compare(i, a.content.size(), a.content) == 0) {
                match = &a;
                break;
            }
        }
        if (match) {
            if (i > seg_start) encode_segment(t, text.substr(seg_start, i - seg_start), out);
            out.push_back(match->id);
            i += match->content.size();
            seg_start = i;
        } else
            ++i;
    }
    if (seg_start < text.size()) encode_segment(t, text.substr(seg_start), out);
}

hm_engine_status_t tokenizer_encode(Engine &e, const hm_tokenize_req_t &req, hm_tokenize_out_t *out) {
    if (!out || (!req.text && req.text_len)) return HM_ENGINE_E_INVALID;
    out->out_len = 0;
    out->truncated = 0;
    if (!e.tok) return HM_ENGINE_E_TOKENIZER;
    std::string text(reinterpret_cast<const char *>(req.text), req.text_len);
    std::vector<uint32_t> ids;
    encode_text(*e.tok, text, ids);
    if ((req.flags & 1u) && e.tok->add_bos) ids.insert(ids.begin(), e.tok->bos_id);
    out->out_len = uint32_t(ids.size());
    if (ids.size() > req.out_cap) {
        out->truncated = 1;
        if (req.out_ids && req.out_cap)
            std::memcpy(req.out_ids, ids.data(), sizeof(uint32_t) * req.out_cap);
        return HM_ENGINE_E_CAPACITY;
    }
    if (ids.size() && !req.out_ids) return HM_ENGINE_E_INVALID;
    if (ids.size()) std::memcpy(req.out_ids, ids.data(), sizeof(uint32_t) * ids.size());
    return HM_ENGINE_OK;
}

void tokenizer_free(Engine &e) {
    delete e.tok;
    e.tok = nullptr;
}

std::string tokenizer_decode_id(const Engine &e, uint32_t token_id, bool *special) {
    return e.tok ? tokenizer_decode(*e.tok, token_id, special) : std::string();
}

void tokenizer_text(Engine &e, SeqState &seq, uint32_t token_id, std::string *out) {
    if (!e.tok || !out) return;
    const Tok &t = *e.tok;
    bool is_added = false;
    bool special = false;
    for (const auto &a : t.added)
        if (a.id == token_id) { is_added = true; special = a.special; break; }
    if (is_added) {
        out->append(t.id_to_token[token_id]);
        return;
    }
    if (token_id >= t.id_to_token.size()) return;
    const std::string &raw = t.id_to_token[token_id];
    auto cps = utf8_cps(raw);
    for (uint32_t cp : cps) {
        if (cp < 0x300 && t.u2b[cp] >= 0) seq.pending_utf8.push_back(char(t.u2b[cp]));
        else put_utf8(seq.pending_utf8, cp);
    }
    std::string &p = seq.pending_utf8;
    size_t i = 0;
    while (i < p.size()) {
        unsigned char c = (unsigned char)p[i];
        size_t need = 0;
        uint32_t cp = 0xFFFD;
        if (c < 0x80) { cp = c; need = 1; }
        else if ((c & 0xE0) == 0xC0) { need = 2; cp = c & 31; }
        else if ((c & 0xF0) == 0xE0) { need = 3; cp = c & 15; }
        else if ((c & 0xF8) == 0xF0) { need = 4; cp = c & 7; }
        else { out->append("\xEF\xBF\xBD"); ++i; continue; }
        if (p.size() - i < need) break;
        bool ok = true;
        for (size_t k = 1; k < need; ++k) {
            if (((unsigned char)p[i + k] & 0xC0) != 0x80) { ok = false; break; }
            cp = (cp << 6) | ((unsigned char)p[i + k] & 63);
        }
        if (!ok) {
            out->append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        put_utf8(*out, cp);
        i += need;
    }
    p.erase(0, i);
    (void)special;
}

} // namespace hmrt
