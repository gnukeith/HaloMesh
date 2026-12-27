#include "runtime_internal.hpp"

#include <algorithm>
#include <array>
#include <bit>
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

struct Tok {
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, uint32_t> vocab;
    std::unordered_map<std::string, uint32_t> ranks;
    std::vector<AddedTok> added;
    uint32_t b2u[256];
    int u2b[0x300];
    uint32_t max_added_len = 0;
    std::array<std::vector<uint32_t>, 256> added_by_first;
    std::array<std::string, 256> byte_syms;
    std::array<uint32_t, 256> byte_vocab{};
    uint32_t max_rank = 0;
    bool add_bos = false;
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

static constexpr uint32_t kBpeNoRank = UINT32_MAX;
static constexpr uint32_t kBpeDeadSym = UINT32_MAX;
static constexpr uint32_t kBpeUnknownVocab = UINT32_MAX;
static constexpr int32_t kBpeNoNode = -1;

/* Bitset of active pair ranks with constant-time minimum lookup. */
class RankSet {
    std::vector<std::vector<uint64_t>> levels_;

public:
    void init(uint32_t max_rank) {
        levels_.clear();
        size_t words = (size_t(max_rank) + 64) / 64;
        levels_.emplace_back(words, 0);
        while (levels_.back().size() > 1) {
            size_t next = (levels_.back().size() + 63) / 64;
            levels_.emplace_back(next, 0);
        }
    }
    bool empty() const { return levels_.back()[0] == 0; }
    void add(uint32_t rank) {
        size_t word = size_t(rank) >> 6;
        uint64_t mask = uint64_t(1) << (rank & 63);
        uint64_t &low = levels_[0][word];
        if (low & mask) return;
        bool was_zero = low == 0;
        low |= mask;
        size_t lower = word;
        for (size_t lvl = 1; was_zero && lvl < levels_.size(); ++lvl) {
            size_t upper_word = lower >> 6;
            uint64_t upper_mask = uint64_t(1) << (lower & 63);
            uint64_t &word_ref = levels_[lvl][upper_word];
            was_zero = word_ref == 0;
            word_ref |= upper_mask;
            lower = upper_word;
        }
    }
    void remove(uint32_t rank) {
        size_t word = size_t(rank) >> 6;
        uint64_t mask = uint64_t(1) << (rank & 63);
        uint64_t &low = levels_[0][word];
        if (!(low & mask)) return;
        low &= ~mask;
        bool became_zero = low == 0;
        size_t lower = word;
        for (size_t lvl = 1; became_zero && lvl < levels_.size(); ++lvl) {
            size_t upper_word = lower >> 6;
            uint64_t upper_mask = uint64_t(1) << (lower & 63);
            uint64_t &word_ref = levels_[lvl][upper_word];
            word_ref &= ~upper_mask;
            became_zero = word_ref == 0;
            lower = upper_word;
        }
    }
    uint32_t min() const {
        size_t word = size_t(std::countr_zero(levels_.back()[0]));
        for (size_t lvl = levels_.size() - 1; lvl-- > 0;) {
            word = word * 64 + size_t(std::countr_zero(levels_[lvl][word]));
        }
        return uint32_t(word);
    }
};

struct BpeNode {
    int32_t prev = kBpeNoNode;
    int32_t next = kBpeNoNode;
    int32_t bprev = kBpeNoNode;
    int32_t bnext = kBpeNoNode;
    uint32_t sym = kBpeDeadSym;
    uint32_t edge_rank = kBpeNoRank;
    uint32_t egen = 0;
};

struct BpeOcc {
    uint32_t node;
    uint32_t gen;
};

struct BpePairEntry {
    uint64_t key = 0;
    uint32_t rank = kBpeNoRank;
    uint32_t epoch = 0;
};

struct BpeWorkspace {
    static constexpr uint32_t kCacheBits = 9;
    static constexpr size_t kCacheSize = size_t(1) << kCacheBits;
    static constexpr uint32_t kBucketBlockBits = 12;
    static constexpr size_t kBucketBlockSize = size_t(1) << kBucketBlockBits;
    static constexpr uint32_t kPersistentEpoch = UINT32_MAX;
    static constexpr size_t kSmallPieceLimit = 64;

    std::vector<BpeNode> nodes;
    std::array<uint32_t, kSmallPieceLimit> small_a{};
    std::array<uint32_t, kSmallPieceLimit> small_b{};
    std::vector<std::string> merged_syms;
    std::vector<uint32_t> merged_vocab;
    std::vector<std::vector<int32_t>> bucket_heads;
    std::vector<BpeOcc> occ;
    std::array<BpePairEntry, kCacheSize> pair_cache{};
    RankSet ranks;
    std::string keybuf;
    uint32_t epoch = 0;
    uint32_t live = 0;
    bool large_ready = false;

    void prepare_large(uint32_t max_rank) {
        if (large_ready) return;
        ranks.init(max_rank);
        bucket_heads.resize(size_t(max_rank >> kBucketBlockBits) + 1);
        large_ready = true;
    }
    const std::string &sym(const Tok &t, uint32_t id) const {
        return id < 256 ? t.byte_syms[id] : merged_syms[id - 256];
    }
    int32_t bucket_head(uint32_t rank) const {
        const auto &block = bucket_heads[rank >> kBucketBlockBits];
        return block.empty() ? kBpeNoNode : block[rank & (kBucketBlockSize - 1)];
    }
    int32_t &bucket_head_ref(uint32_t rank) {
        auto &block = bucket_heads[rank >> kBucketBlockBits];
        if (block.empty()) block.assign(kBucketBlockSize, kBpeNoNode);
        return block[rank & (kBucketBlockSize - 1)];
    }
};

static uint32_t pair_rank_ids(const Tok &t, BpeWorkspace &ws, uint32_t left, uint32_t right) {
    uint64_t key = (uint64_t(left) << 32) | right;
    size_t slot = size_t((key * 0x9E3779B97F4A7C15ull) >> (64 - BpeWorkspace::kCacheBits));
    BpePairEntry &entry = ws.pair_cache[slot];
    bool fresh = entry.epoch == ws.epoch || entry.epoch == BpeWorkspace::kPersistentEpoch;
    if (fresh && entry.key == key) return entry.rank;
    const std::string &left_str = ws.sym(t, left);
    const std::string &right_str = ws.sym(t, right);
    ws.keybuf.clear();
    ws.keybuf.append(left_str);
    ws.keybuf.push_back('\0');
    ws.keybuf.append(right_str);
    auto it = t.ranks.find(ws.keybuf);
    uint32_t rank = it == t.ranks.end() ? kBpeNoRank : it->second;
    entry.key = key;
    entry.rank = rank;
    entry.epoch = (left < 256 && right < 256) ? BpeWorkspace::kPersistentEpoch : ws.epoch;
    return rank;
}

static uint32_t pair_rank(const Tok &t, BpeWorkspace &ws, uint32_t l, uint32_t r) {
    return pair_rank_ids(t, ws, ws.nodes[l].sym, ws.nodes[r].sym);
}

static void edge_remove(BpeWorkspace &ws, uint32_t l) {
    BpeNode &node = ws.nodes[l];
    uint32_t rank = node.edge_rank;
    if (rank != kBpeNoRank) {
        int32_t bp = node.bprev;
        int32_t bn = node.bnext;
        if (bp != kBpeNoNode) ws.nodes[bp].bnext = bn;
        else ws.bucket_head_ref(rank) = bn;
        if (bn != kBpeNoNode) ws.nodes[bn].bprev = bp;
        if (ws.bucket_head(rank) == kBpeNoNode) ws.ranks.remove(rank);
        node.edge_rank = kBpeNoRank;
    }
    node.bprev = kBpeNoNode;
    node.bnext = kBpeNoNode;
    ++node.egen;
}

static void edge_add(const Tok &t, BpeWorkspace &ws, uint32_t l, uint32_t r) {
    uint32_t rank = pair_rank(t, ws, l, r);
    BpeNode &node = ws.nodes[l];
    node.edge_rank = rank;
    if (rank != kBpeNoRank) {
        int32_t &head = ws.bucket_head_ref(rank);
        bool was_empty = head == kBpeNoNode;
        node.bprev = kBpeNoNode;
        node.bnext = head;
        if (head != kBpeNoNode) ws.nodes[head].bprev = int32_t(l);
        head = int32_t(l);
        if (was_empty) ws.ranks.add(rank);
    }
}

static uint32_t make_merged_symbol(const Tok &t, BpeWorkspace &ws, uint32_t left, uint32_t right) {
    std::string merged = ws.sym(t, left);
    merged.append(ws.sym(t, right));
    uint32_t id = 256 + uint32_t(ws.merged_syms.size());
    ws.merged_syms.push_back(std::move(merged));
    ws.merged_vocab.push_back(kBpeUnknownVocab);
    return id;
}

static uint32_t symbol_vocab_id(const Tok &t, BpeWorkspace &ws, uint32_t sym) {
    if (sym < 256) return t.byte_vocab[sym];
    uint32_t pool = sym - 256;
    uint32_t id = ws.merged_vocab[pool];
    if (id == kBpeUnknownVocab) {
        auto it = t.vocab.find(ws.merged_syms[pool]);
        id = it == t.vocab.end() ? kPadId : it->second;
        ws.merged_vocab[pool] = id;
    }
    return id;
}

static void merge_nodes(const Tok &t, BpeWorkspace &ws, uint32_t l, uint32_t merged_sym) {
    BpeNode &left = ws.nodes[l];
    uint32_t r = uint32_t(left.next);
    BpeNode &right = ws.nodes[r];
    int32_t p = left.prev;
    int32_t q = right.next;
    edge_remove(ws, l);
    edge_remove(ws, r);
    if (p != kBpeNoNode) edge_remove(ws, uint32_t(p));
    left.sym = merged_sym;
    left.next = q;
    if (q != kBpeNoNode) ws.nodes[q].prev = int32_t(l);
    right.prev = kBpeNoNode;
    right.next = kBpeNoNode;
    right.bprev = kBpeNoNode;
    right.bnext = kBpeNoNode;
    right.edge_rank = kBpeNoRank;
    right.sym = kBpeDeadSym;
    ++right.egen;
    --ws.live;
    if (p != kBpeNoNode) edge_add(t, ws, uint32_t(p), l);
    if (q != kBpeNoNode) edge_add(t, ws, l, uint32_t(q));
}

static void bpe_piece(const Tok &t, const std::vector<uint8_t> &bytes, std::vector<uint32_t> &out,
                      BpeWorkspace &ws) {
    if (bytes.empty()) return;
    if (bytes.size() == 1) {
        out.push_back(t.byte_vocab[bytes[0]]);
        return;
    }
    if (t.ranks.empty()) {
        for (uint8_t b : bytes) out.push_back(t.byte_vocab[b]);
        return;
    }
    ++ws.epoch;
    if (ws.epoch == 0) {
        for (auto &entry : ws.pair_cache) entry.epoch = 0;
        ws.epoch = 1;
    }
    ws.merged_syms.clear();
    ws.merged_vocab.clear();
    size_t n = bytes.size();
    if (n <= BpeWorkspace::kSmallPieceLimit) {
        for (size_t i = 0; i < n; ++i) ws.small_a[i] = bytes[i];
        uint32_t *cur = ws.small_a.data();
        uint32_t *next = ws.small_b.data();
        size_t count = n;
        while (count > 1) {
            uint32_t best = kBpeNoRank;
            size_t best_pos = 0;
            for (size_t i = 0; i + 1 < count; ++i) {
                uint32_t rank = pair_rank_ids(t, ws, cur[i], cur[i + 1]);
                if (rank < best) {
                    best = rank;
                    best_pos = i;
                }
            }
            if (best == kBpeNoRank) break;
            uint32_t merged = make_merged_symbol(t, ws, cur[best_pos], cur[best_pos + 1]);
            size_t out_count = 0;
            for (size_t i = 0; i < count;) {
                if (i + 1 < count && pair_rank_ids(t, ws, cur[i], cur[i + 1]) == best) {
                    next[out_count++] = merged;
                    i += 2;
                } else {
                    next[out_count++] = cur[i++];
                }
            }
            std::swap(cur, next);
            count = out_count;
        }
        for (size_t i = 0; i < count; ++i) out.push_back(symbol_vocab_id(t, ws, cur[i]));
        return;
    }
    ws.prepare_large(t.max_rank);
    if (ws.nodes.size() < n) ws.nodes.resize(n);
    for (size_t i = 0; i < n; ++i) {
        BpeNode &node = ws.nodes[i];
        node.prev = i ? int32_t(i - 1) : kBpeNoNode;
        node.next = i + 1 < n ? int32_t(i + 1) : kBpeNoNode;
        node.bprev = kBpeNoNode;
        node.bnext = kBpeNoNode;
        node.sym = bytes[i];
        node.edge_rank = kBpeNoRank;
        node.egen = 0;
    }
    ws.live = uint32_t(n);
    for (size_t i = 0; i + 1 < n; ++i) edge_add(t, ws, uint32_t(i), uint32_t(i + 1));
    while (!ws.ranks.empty()) {
        uint32_t winner = ws.ranks.min();
        int32_t head = ws.bucket_head(winner);
        uint32_t first = uint32_t(head);
        BpeNode &first_node = ws.nodes[first];
        uint32_t first_right = uint32_t(first_node.next);
        uint32_t left_sym = first_node.sym;
        uint32_t right_sym = ws.nodes[first_right].sym;
        bool same_symbol = left_sym == right_sym || ws.sym(t, left_sym) == ws.sym(t, right_sym);
        uint32_t merged_sym = make_merged_symbol(t, ws, left_sym, right_sym);
        ws.occ.clear();
        for (int32_t x = head; x != kBpeNoNode; x = ws.nodes[x].bnext)
            ws.occ.push_back({uint32_t(x), ws.nodes[x].egen});
        if (same_symbol && ws.occ.size() * 4 >= ws.live) {
            uint32_t cur = 0;
            while (cur != uint32_t(kBpeNoNode)) {
                if (ws.nodes[cur].edge_rank == winner) {
                    merge_nodes(t, ws, cur, merged_sym);
                    int32_t next = ws.nodes[cur].next;
                    cur = next == kBpeNoNode ? uint32_t(kBpeNoNode) : uint32_t(next);
                } else {
                    int32_t next = ws.nodes[cur].next;
                    cur = next == kBpeNoNode ? uint32_t(kBpeNoNode) : uint32_t(next);
                }
            }
        } else {
            if (same_symbol)
                std::sort(ws.occ.begin(), ws.occ.end(),
                          [](const BpeOcc &a, const BpeOcc &b) { return a.node < b.node; });
            for (const BpeOcc &item : ws.occ) {
                BpeNode &node = ws.nodes[item.node];
                if (node.sym == kBpeDeadSym || node.egen != item.gen ||
                    node.edge_rank != winner)
                    continue;
                merge_nodes(t, ws, item.node, merged_sym);
            }
        }
    }
    for (uint32_t cur = 0; cur != uint32_t(kBpeNoNode);) {
        out.push_back(symbol_vocab_id(t, ws, ws.nodes[cur].sym));
        int32_t next = ws.nodes[cur].next;
        cur = next == kBpeNoNode ? uint32_t(kBpeNoNode) : uint32_t(next);
    }
}

static void encode_segment(const Tok &t, const std::string &seg, std::vector<uint32_t> &out,
                           BpeWorkspace &ws) {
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
                bpe_piece(t, bytes, out, ws);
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
    for (int b = 0; b < 256; ++b) {
        put_utf8(tok->byte_syms[b], tok->b2u[b]);
        auto it = tok->vocab.find(tok->byte_syms[b]);
        tok->byte_vocab[b] = it == tok->vocab.end() ? kPadId : it->second;
    }
    for (size_t i = 0; i < merges->a.size(); ++i) {
        const std::string &m = merges->a[i].s;
        size_t sp = m.find(' ');
        if (sp == std::string::npos) return HM_ENGINE_E_TOKENIZER;
        std::string key = m.substr(0, sp);
        key.push_back('\0');
        key += m.substr(sp + 1);
        if (tok->ranks.emplace(std::move(key), uint32_t(i)).second)
            tok->max_rank = std::max(tok->max_rank, uint32_t(i));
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
    std::unique_ptr<BpeWorkspace> bpe;
    size_t i = 0, seg_start = 0;
    while (i < text.size()) {
        unsigned char c = (unsigned char)text[i];
        const AddedTok *match = nullptr;
        size_t remaining = text.size() - i;
        for (uint32_t idx : t.added_by_first[c]) {
            const AddedTok &a = t.added[idx];
            if (remaining < a.content.size()) continue;
            if (a.content.size() > 1 && text[i + 1] != a.content[1]) continue;
            if (text.compare(i, a.content.size(), a.content) == 0) {
                match = &a;
                break;
            }
        }
        if (match) {
            if (i > seg_start) {
                if (!bpe) bpe = std::make_unique<BpeWorkspace>();
                encode_segment(t, text.substr(seg_start, i - seg_start), out, *bpe);
            }
            out.push_back(match->id);
            i += match->content.size();
            seg_start = i;
        } else
            ++i;
    }
    if (seg_start < text.size()) {
        if (!bpe) bpe = std::make_unique<BpeWorkspace>();
        encode_segment(t, text.substr(seg_start), out, *bpe);
    }
}

hm_engine_status_t tokenizer_encode(Engine &e, const hm_tokenize_req_t &req, hm_tokenize_out_t *out) {
    if (!out || (!req.text && req.text_len)) return HM_ENGINE_E_INVALID;
    out->out_len = 0;
    out->truncated = 0;
    if (!e.tok) return HM_ENGINE_E_TOKENIZER;
    std::string text(reinterpret_cast<const char *>(req.text), req.text_len);
    std::vector<uint32_t> ids;
    encode_text(*e.tok, text, ids);
    if (req.flags & 1u) {
        /* tokenizer_config add_bos_token is false for this model; keep as configured. */
    }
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
