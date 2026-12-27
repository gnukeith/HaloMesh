#include "runtime_internal.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <limits>
#include <new>
#include <sstream>
#include <string_view>
#include <type_traits>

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
    std::array<std::vector<uint32_t>, 256> added_by_first;
    std::array<std::string, 256> byte_syms;
    std::array<uint32_t, 256> byte_vocab{};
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

using BpeSym = uint64_t;

static constexpr uint32_t kBpeNoRank = UINT32_MAX;
static constexpr BpeSym kBpeDeadSym = UINT64_MAX;
static constexpr uint32_t kBpeUnknownVocab = UINT32_MAX;
static constexpr uint32_t kBpeNoNode = UINT32_MAX;

// Bounds for the full uint32_t ABI text length (4,294,967,295 bytes):
// node indices fit in uint32_t below the sentinel; encoded offsets and symbol IDs need 33 bits.
// A node's generation grows at most once per merge while live plus twice when it dies, <= n.
// Each piece advancing epoch has at least two bytes, so epochs stay at floor(n / 2) < UINT32_MAX.
static constexpr uint64_t kMaxAbiTextBytes = UINT32_MAX;
static constexpr uint64_t kMaxEncodedPieceBytes = kMaxAbiTextBytes * 2;
static constexpr uint64_t kMaxBpeMergedSymbols = kMaxAbiTextBytes - 1;
static constexpr uint64_t kMaxBpeSymbolId = 256 + kMaxBpeMergedSymbols - 1;
static constexpr uint64_t kMaxBpePieces = kMaxAbiTextBytes / 2;
static constexpr uint64_t kMaxBpeNodeGeneration = kMaxAbiTextBytes;
static constexpr uint64_t kMaxBpeBucketEntries = 3 * (kMaxAbiTextBytes - 1);

struct RankGreater {
    bool operator()(uint32_t a, uint32_t b) const { return a > b; }
};

struct BpeNode {
    uint32_t prev = kBpeNoNode;
    uint32_t next = kBpeNoNode;
    uint32_t bprev = kBpeNoNode;
    uint32_t bnext = kBpeNoNode;
    BpeSym sym = kBpeDeadSym;
    uint32_t edge_rank = kBpeNoRank;
    uint32_t egen = 0;
    // Encoded-byte start; the span ends at the next live node's off, or piece_data.size().
    uint64_t off = 0;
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

struct BpeDesc {
    uint64_t off;
    uint64_t len;
};

struct SmallSym {
    BpeSym sym;
    uint64_t off;
};

struct BpeBucket {
    uint32_t rank;
    uint32_t head;
};

struct RankCacheEntry {
    uint32_t rank;
    size_t slot;
};

struct BpeWorkspace {
    static constexpr uint32_t kSmallCacheBits = 4;
    static constexpr size_t kSmallCacheSize = size_t(1) << kSmallCacheBits;
    static constexpr uint32_t kMaxCacheBits = 9;
    static constexpr size_t kMaxCacheSize = size_t(1) << kMaxCacheBits;
    static constexpr uint32_t kPersistentEpoch = UINT32_MAX;
    static constexpr uint32_t kBpeEmptyBucket = UINT32_MAX;
    static constexpr size_t kSmallPieceLimit = 64;

    std::vector<BpeNode> nodes;
    // Merged symbols are offsets into piece_data, keeping retained symbol storage linear.
    std::string piece_data;
    std::vector<BpeDesc> merged_desc;
    std::vector<uint32_t> merged_vocab;
    // Sparse rank heads plus a lazy min-heap keep large-piece bookkeeping O(active edges).
    std::vector<BpeBucket> bucket_table;
    std::vector<uint32_t> rank_heap;
    std::array<RankCacheEntry, 16> rank_cache;
    std::vector<BpeOcc> occ;
    std::array<BpePairEntry, kSmallCacheSize> small_cache{};
    std::vector<BpePairEntry> large_cache;
    BpePairEntry *pair_entries = nullptr;
    std::string keybuf;
    uint32_t cache_bits = kSmallCacheBits;
    size_t bucket_used = 0;
    uint32_t skip_bucket_rank = kBpeNoRank;
    uint32_t epoch = 0;
    uint32_t live = 0;

    explicit BpeWorkspace(uint32_t bits) {
        if (bits < kSmallCacheBits) bits = kSmallCacheBits;
        if (bits > kMaxCacheBits) bits = kMaxCacheBits;
        cache_bits = bits;
        if (bits > kSmallCacheBits)
            large_cache.assign(size_t(1) << bits, BpePairEntry{});
        pair_entries = large_cache.empty() ? small_cache.data() : large_cache.data();
    }
    BpePairEntry &pair_entry(uint64_t key) {
        size_t slot = size_t((key * 0x9E3779B97F4A7C15ull) >> (64 - cache_bits));
        return pair_entries[slot];
    }
    static uint32_t rank_hash(uint32_t rank) {
        uint32_t x = rank;
        x ^= x >> 16;
        x *= 0x7feb352dU;
        x ^= x >> 15;
        x *= 0x846ca68bU;
        x ^= x >> 16;
        return x;
    }
    size_t bucket_slot(uint32_t rank) const {
        size_t mask = bucket_table.size() - 1;
        size_t slot = size_t(rank_hash(rank)) & mask;
        while (bucket_table[slot].rank != kBpeEmptyBucket &&
               bucket_table[slot].rank != rank)
            slot = (slot + 1) & mask;
        return slot;
    }
    RankCacheEntry &cache_entry(uint32_t rank) {
        return rank_cache[rank & (rank_cache.size() - 1)];
    }
    void clear_rank_cache() {
        for (auto &entry : rank_cache) entry.rank = kBpeEmptyBucket;
    }
    void grow_buckets() {
        size_t new_size = bucket_table.empty() ? 64 : bucket_table.size() * 2;
        std::vector<BpeBucket> old;
        old.swap(bucket_table);
        bucket_table.assign(new_size, BpeBucket{kBpeEmptyBucket, kBpeNoNode});
        size_t mask = new_size - 1;
        for (const BpeBucket &entry : old) {
            if (entry.rank == kBpeEmptyBucket) continue;
            size_t slot = size_t(rank_hash(entry.rank)) & mask;
            while (bucket_table[slot].rank != kBpeEmptyBucket)
                slot = (slot + 1) & mask;
            bucket_table[slot] = entry;
        }
        clear_rank_cache();
    }
    void prepare_large() {
        bucket_table.assign(64, BpeBucket{kBpeEmptyBucket, kBpeNoNode});
        bucket_used = 0;
        skip_bucket_rank = kBpeNoRank;
        rank_heap.clear();
        clear_rank_cache();
    }
    void detach_rank(uint32_t rank) {
        size_t slot = bucket_slot(rank);
        if (bucket_table[slot].rank == rank) bucket_table[slot].head = kBpeNoNode;
    }
    uint32_t bucket_head(uint32_t rank) {
        RankCacheEntry &cached = cache_entry(rank);
        if (cached.rank == rank) return bucket_table[cached.slot].head;
        size_t slot = bucket_slot(rank);
        if (bucket_table[slot].rank != rank) return kBpeNoNode;
        cached = RankCacheEntry{rank, slot};
        return bucket_table[slot].head;
    }
    uint32_t &bucket_head_ref(uint32_t rank) {
        RankCacheEntry &cached = cache_entry(rank);
        if (cached.rank == rank) return bucket_table[cached.slot].head;
        size_t slot = bucket_slot(rank);
        if (bucket_table[slot].rank == rank) {
            cached = RankCacheEntry{rank, slot};
            return bucket_table[slot].head;
        }
        if (bucket_used + 1 > bucket_table.size() / 2) {
            grow_buckets();
            return bucket_head_ref(rank);
        }
        bucket_table[slot] = BpeBucket{rank, kBpeNoNode};
        ++bucket_used;
        cached = RankCacheEntry{rank, slot};
        return bucket_table[slot].head;
    }
    void add_rank(uint32_t rank) {
        rank_heap.push_back(rank);
        std::push_heap(rank_heap.begin(), rank_heap.end(), RankGreater{});
    }
    void drop_empty_ranks() {
        while (!rank_heap.empty()) {
            uint32_t rank = rank_heap.front();
            if (bucket_head(rank) != kBpeNoNode) break;
            std::pop_heap(rank_heap.begin(), rank_heap.end(), RankGreater{});
            rank_heap.pop_back();
        }
    }
    bool ranks_empty() {
        drop_empty_ranks();
        return rank_heap.empty();
    }
    uint32_t min_rank() const { return rank_heap.front(); }
};

using BpeNodeLink = decltype(BpeNode::prev);
using BpeOffset = decltype(BpeNode::off);
using BpeGeneration = decltype(BpeNode::egen);
using BpeEpoch = decltype(BpeWorkspace::epoch);
using BpeBucketCount = decltype(BpeWorkspace::bucket_used);

static_assert(std::is_same_v<BpeNodeLink, uint32_t>);
static_assert(std::is_same_v<decltype(BpeNode::next), BpeNodeLink>);
static_assert(std::is_same_v<decltype(BpeNode::bprev), BpeNodeLink>);
static_assert(std::is_same_v<decltype(BpeNode::bnext), BpeNodeLink>);
static_assert(std::is_same_v<decltype(BpeBucket::head), BpeNodeLink>);
static_assert(std::is_same_v<decltype(BpeOcc::node), BpeNodeLink>);
static_assert(std::is_unsigned_v<BpeNodeLink>);
static_assert(std::numeric_limits<BpeNodeLink>::max() == kBpeNoNode);
static_assert(kMaxAbiTextBytes - 1 < uint64_t(std::numeric_limits<BpeNodeLink>::max()));

static_assert(std::is_same_v<BpeOffset, uint64_t>);
static_assert(std::is_same_v<decltype(BpeDesc::off), BpeOffset>);
static_assert(std::is_same_v<decltype(BpeDesc::len), BpeOffset>);
static_assert(std::is_same_v<decltype(SmallSym::off), BpeOffset>);
static_assert(kMaxEncodedPieceBytes > uint64_t(UINT32_MAX));
static_assert(std::numeric_limits<BpeOffset>::max() > kMaxEncodedPieceBytes);

static_assert(std::is_same_v<BpeSym, uint64_t>);
static_assert(std::is_same_v<decltype(BpeNode::sym), BpeSym>);
static_assert(std::is_same_v<decltype(SmallSym::sym), BpeSym>);
static_assert(std::is_same_v<decltype(BpePairEntry::key), uint64_t>);
static_assert(std::is_unsigned_v<BpeSym>);
static_assert(std::numeric_limits<BpeSym>::max() == kBpeDeadSym);
static_assert(kMaxBpeSymbolId > uint64_t(UINT32_MAX));
static_assert(kMaxBpeSymbolId < std::numeric_limits<BpeSym>::max());

static_assert(std::is_same_v<BpeGeneration, uint32_t>);
static_assert(std::is_same_v<decltype(BpeOcc::gen), BpeGeneration>);
static_assert(std::is_unsigned_v<BpeGeneration>);
static_assert(std::numeric_limits<BpeGeneration>::max() >= kMaxBpeNodeGeneration);

static_assert(std::is_same_v<BpeEpoch, uint32_t>);
static_assert(std::is_same_v<decltype(BpePairEntry::epoch), BpeEpoch>);
static_assert(std::is_unsigned_v<BpeEpoch>);
static_assert(BpeWorkspace::kPersistentEpoch == std::numeric_limits<BpeEpoch>::max());
static_assert(kMaxBpePieces < std::numeric_limits<BpeEpoch>::max());

static_assert(std::is_same_v<BpeBucketCount, size_t>);
static_assert(std::is_unsigned_v<BpeBucketCount>);
static_assert(kMaxBpeBucketEntries > uint64_t(UINT32_MAX));
static_assert(kMaxBpeBucketEntries <= std::numeric_limits<BpeBucketCount>::max());

struct LazyWorkspace {
    alignas(BpeWorkspace) unsigned char storage[sizeof(BpeWorkspace)];
    BpeWorkspace *ptr = nullptr;
    LazyWorkspace() = default;
    LazyWorkspace(const LazyWorkspace &) = delete;
    LazyWorkspace &operator=(const LazyWorkspace &) = delete;
    ~LazyWorkspace() {
        if (ptr) ptr->~BpeWorkspace();
    }
    BpeWorkspace &emplace(uint32_t bits) {
        ptr = new (static_cast<void *>(storage)) BpeWorkspace(bits);
        return *ptr;
    }
    explicit operator bool() const { return ptr != nullptr; }
    BpeWorkspace &operator*() { return *ptr; }
};

static std::string_view sym_view(const Tok &t, const BpeWorkspace &ws, BpeSym id) {
    if (id < 256) return t.byte_syms[size_t(id)];
    const BpeDesc &desc = ws.merged_desc[size_t(id - 256)];
    return std::string_view(ws.piece_data.data() + size_t(desc.off), size_t(desc.len));
}

static uint32_t lookup_pair_rank(const Tok &t, BpeWorkspace &ws, BpeSym left, BpeSym right) {
    std::string_view left_str = sym_view(t, ws, left);
    std::string_view right_str = sym_view(t, ws, right);
    ws.keybuf.clear();
    ws.keybuf.append(left_str.data(), left_str.size());
    ws.keybuf.push_back('\0');
    ws.keybuf.append(right_str.data(), right_str.size());
    auto it = t.ranks.find(ws.keybuf);
    return it == t.ranks.end() ? kBpeNoRank : it->second;
}

static constexpr bool bpe_pair_cacheable(BpeSym left, BpeSym right) {
    return left <= UINT32_MAX && right <= UINT32_MAX;
}

static_assert(bpe_pair_cacheable(BpeSym(UINT32_MAX), BpeSym(UINT32_MAX)));
static_assert(!bpe_pair_cacheable(BpeSym(UINT32_MAX) + 1, 0));
static_assert(!bpe_pair_cacheable(0, BpeSym(UINT32_MAX) + 1));

static uint32_t pair_rank_ids(const Tok &t, BpeWorkspace &ws, BpeSym left, BpeSym right) {
    // The cache packs two cacheable IDs into 64 bits; rare IDs >= 2^32 bypass it exactly.
    if (bpe_pair_cacheable(left, right)) {
        uint64_t key = (uint64_t(left) << 32) | uint64_t(right);
        BpePairEntry &entry = ws.pair_entry(key);
        bool fresh = entry.epoch == ws.epoch || entry.epoch == BpeWorkspace::kPersistentEpoch;
        if (fresh && entry.key == key) return entry.rank;
        uint32_t rank = lookup_pair_rank(t, ws, left, right);
        entry.key = key;
        entry.rank = rank;
        entry.epoch = (left < 256 && right < 256) ? BpeWorkspace::kPersistentEpoch : ws.epoch;
        return rank;
    }
    return lookup_pair_rank(t, ws, left, right);
}

static uint32_t pair_rank(const Tok &t, BpeWorkspace &ws, uint32_t l, uint32_t r) {
    return pair_rank_ids(t, ws, ws.nodes[l].sym, ws.nodes[r].sym);
}

static void edge_remove(BpeWorkspace &ws, uint32_t l) {
    BpeNode &node = ws.nodes[l];
    uint32_t rank = node.edge_rank;
    if (rank != kBpeNoRank) {
        if (rank != ws.skip_bucket_rank) {
            uint32_t bp = node.bprev;
            uint32_t bn = node.bnext;
            if (bp != kBpeNoNode) ws.nodes[bp].bnext = bn;
            else ws.bucket_head_ref(rank) = bn;
            if (bn != kBpeNoNode) ws.nodes[bn].bprev = bp;
        }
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
        uint32_t &head = ws.bucket_head_ref(rank);
        bool was_empty = head == kBpeNoNode;
        node.bprev = kBpeNoNode;
        node.bnext = head;
        if (head != kBpeNoNode) ws.nodes[head].bprev = l;
        head = l;
        if (was_empty) ws.add_rank(rank);
    }
}

static BpeSym make_merged_symbol(BpeWorkspace &ws, uint64_t off, uint64_t len) {
    BpeSym id = BpeSym(256) + BpeSym(ws.merged_desc.size());
    ws.merged_desc.push_back({off, len});
    ws.merged_vocab.push_back(kBpeUnknownVocab);
    return id;
}

static uint32_t symbol_vocab_id(const Tok &t, BpeWorkspace &ws, BpeSym sym) {
    if (sym < 256) return t.byte_vocab[size_t(sym)];
    size_t pool = size_t(sym - 256);
    uint32_t id = ws.merged_vocab[pool];
    if (id == kBpeUnknownVocab) {
        std::string_view view = sym_view(t, ws, sym);
        ws.keybuf.assign(view.data(), view.size());
        auto it = t.vocab.find(ws.keybuf);
        id = it == t.vocab.end() ? kPadId : it->second;
        ws.merged_vocab[pool] = id;
    }
    return id;
}

static void prepare_piece_data(const Tok &t, const std::vector<uint8_t> &bytes,
                               BpeWorkspace &ws) {
    ws.piece_data.clear();
    ws.merged_desc.clear();
    ws.merged_vocab.clear();
    size_t total = 0;
    for (uint8_t b : bytes) total += t.byte_syms[b].size();
    ws.piece_data.reserve(total);
    for (uint8_t b : bytes) ws.piece_data.append(t.byte_syms[b]);
}

static void merge_nodes(const Tok &t, BpeWorkspace &ws, uint32_t l, BpeSym merged_sym) {
    BpeNode &left = ws.nodes[l];
    uint32_t r = left.next;
    BpeNode &right = ws.nodes[r];
    uint32_t p = left.prev;
    uint32_t q = right.next;
    edge_remove(ws, l);
    edge_remove(ws, r);
    if (p != kBpeNoNode) edge_remove(ws, p);
    left.sym = merged_sym;
    left.next = q;
    if (q != kBpeNoNode) ws.nodes[q].prev = l;
    right.prev = kBpeNoNode;
    right.next = kBpeNoNode;
    right.bprev = kBpeNoNode;
    right.bnext = kBpeNoNode;
    right.edge_rank = kBpeNoRank;
    right.sym = kBpeDeadSym;
    ++right.egen;
    --ws.live;
    if (p != kBpeNoNode) edge_add(t, ws, p, l);
    if (q != kBpeNoNode) edge_add(t, ws, l, q);
}

static void bpe_small_piece(const Tok &t, const std::vector<uint8_t> &bytes,
                            std::vector<uint32_t> &out, BpeWorkspace &ws) {
    std::array<SmallSym, BpeWorkspace::kSmallPieceLimit> first;
    std::array<SmallSym, BpeWorkspace::kSmallPieceLimit> second;
    size_t n = bytes.size();
    uint64_t off = 0;
    for (size_t i = 0; i < n; ++i) {
        uint64_t len = uint64_t(t.byte_syms[bytes[i]].size());
        first[i] = {bytes[i], off};
        off += len;
    }
    SmallSym *cur = first.data();
    SmallSym *next = second.data();
    size_t count = n;
    while (count > 1) {
        uint32_t best = kBpeNoRank;
        size_t best_pos = 0;
        for (size_t i = 0; i + 1 < count; ++i) {
            uint32_t rank = pair_rank_ids(t, ws, cur[i].sym, cur[i + 1].sym);
            if (rank < best) {
                best = rank;
                best_pos = i;
            }
        }
        if (best == kBpeNoRank) break;
        uint64_t end = best_pos + 2 < count ? cur[best_pos + 2].off
                                            : uint64_t(ws.piece_data.size());
        BpeSym merged = make_merged_symbol(ws, cur[best_pos].off, end - cur[best_pos].off);
        size_t out_count = 0;
        for (size_t i = 0; i < count;) {
            if (i + 1 < count &&
                pair_rank_ids(t, ws, cur[i].sym, cur[i + 1].sym) == best) {
                next[out_count++] = {merged, cur[i].off};
                i += 2;
            } else {
                next[out_count++] = cur[i++];
            }
        }
        std::swap(cur, next);
        count = out_count;
    }
    for (size_t i = 0; i < count; ++i) out.push_back(symbol_vocab_id(t, ws, cur[i].sym));
}

static void bpe_piece(const Tok &t, const std::vector<uint8_t> &bytes, std::vector<uint32_t> &out,
                      LazyWorkspace &ws_opt, uint32_t cache_bits) {
    if (bytes.empty()) return;
    if (bytes.size() == 1) {
        out.push_back(t.byte_vocab[bytes[0]]);
        return;
    }
    if (t.ranks.empty()) {
        for (uint8_t b : bytes) out.push_back(t.byte_vocab[b]);
        return;
    }
    if (!ws_opt) ws_opt.emplace(cache_bits);
    BpeWorkspace &ws = *ws_opt;
    ++ws.epoch; // Pieces advancing epoch need >=2 bytes, so epoch never reaches kPersistentEpoch.
    prepare_piece_data(t, bytes, ws);
    size_t n = bytes.size();
    if (n <= BpeWorkspace::kSmallPieceLimit) {
        bpe_small_piece(t, bytes, out, ws);
        return;
    }
    ws.prepare_large();
    if (ws.nodes.size() < n) ws.nodes.resize(n);
    uint64_t off = 0;
    for (size_t i = 0; i < n; ++i) {
        BpeNode &node = ws.nodes[i];
        node.prev = i ? uint32_t(i - 1) : kBpeNoNode;
        node.next = i + 1 < n ? uint32_t(i + 1) : kBpeNoNode;
        node.bprev = kBpeNoNode;
        node.bnext = kBpeNoNode;
        node.sym = bytes[i];
        node.edge_rank = kBpeNoRank;
        node.egen = 0;
        node.off = off;
        off += t.byte_syms[bytes[i]].size();
    }
    ws.live = uint32_t(n);
    for (size_t i = 0; i + 1 < n; ++i) edge_add(t, ws, uint32_t(i), uint32_t(i + 1));
    while (!ws.ranks_empty()) {
        uint32_t winner = ws.min_rank();
        uint32_t head = ws.bucket_head(winner);
        uint32_t first = head;
        BpeNode &first_node = ws.nodes[first];
        uint32_t first_right = first_node.next;
        BpeSym left_sym = first_node.sym;
        BpeSym right_sym = ws.nodes[first_right].sym;
        bool same_symbol =
            left_sym == right_sym || sym_view(t, ws, left_sym) == sym_view(t, ws, right_sym);
        uint32_t after_right = ws.nodes[first_right].next;
        uint64_t right_end =
            after_right == kBpeNoNode ? uint64_t(ws.piece_data.size()) : ws.nodes[after_right].off;
        BpeSym merged_sym =
            make_merged_symbol(ws, first_node.off, right_end - first_node.off);
        ws.occ.clear();
        for (uint32_t x = head; x != kBpeNoNode; x = ws.nodes[x].bnext)
            ws.occ.push_back({x, ws.nodes[x].egen});
        if (ws.occ.size() * 4 >= ws.live) {
            ws.detach_rank(winner);
            ws.skip_bucket_rank = winner;
            uint32_t cur = 0;
            while (cur != kBpeNoNode) {
                if (ws.nodes[cur].edge_rank == winner) merge_nodes(t, ws, cur, merged_sym);
                cur = ws.nodes[cur].next;
            }
            ws.skip_bucket_rank = kBpeNoRank;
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
    for (uint32_t cur = 0; cur != kBpeNoNode;) {
        out.push_back(symbol_vocab_id(t, ws, ws.nodes[cur].sym));
        cur = ws.nodes[cur].next;
    }
}

static void encode_segment(const Tok &t, const std::string &seg, std::vector<uint32_t> &out,
                           LazyWorkspace &ws, uint32_t cache_bits) {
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
                bpe_piece(t, bytes, out, ws, cache_bits);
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
    if (text.empty()) return;
    LazyWorkspace bpe;
    uint32_t cache_bits = BpeWorkspace::kSmallCacheBits;
    size_t cache_cap = BpeWorkspace::kSmallCacheSize;
    while (text.size() > 8 && cache_cap < BpeWorkspace::kMaxCacheSize &&
           cache_cap < text.size() * 4) {
        cache_cap <<= 1;
        ++cache_bits;
    }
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
            if (i > seg_start)
                encode_segment(t, text.substr(seg_start, i - seg_start), out, bpe, cache_bits);
            out.push_back(match->id);
            i += match->content.size();
            seg_start = i;
        } else
            ++i;
    }
    if (seg_start < text.size())
        encode_segment(t, text.substr(seg_start), out, bpe, cache_bits);
}

hm_engine_status_t tokenizer_encode(Engine &e, const hm_tokenize_req_t &req, hm_tokenize_out_t *out) {
    if (!out || (!req.text && req.text_len)) return HM_ENGINE_E_INVALID;
    out->out_len = 0;
    out->truncated = 0;
    if (!e.tok) return HM_ENGINE_E_TOKENIZER;
    std::string text(reinterpret_cast<const char *>(req.text), req.text_len);
    std::vector<uint32_t> ids;
    if (!text.empty()) encode_text(*e.tok, text, ids);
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
