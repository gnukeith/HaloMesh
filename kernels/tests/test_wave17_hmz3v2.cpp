// Independent oracle tests for the HMZ3-v2 (version 3, 256-weight superblock
// prefix) BF16 format. Host-only, no device calls. Validates the reference
// codec below against the shared candidate helpers in kernels/hip/zip3v2.hpp.
#include "../hip/zip3v2.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using std::vector;

[[noreturn]] static void fail(const char *what) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::puts("{\"correct\": false}");
    std::exit(1);
}

static void require(bool ok, const char *what) {
    if (!ok) fail(what);
}

static uint32_t rd32(const uint8_t *p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
static uint64_t rd64(const uint8_t *p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}
static void put32(vector<uint8_t> &out, uint32_t v) {
    uint8_t b[4];
    std::memcpy(b, &v, 4);
    out.insert(out.end(), b, b + 4);
}
static void put64(vector<uint8_t> &out, uint64_t v) {
    uint8_t b[8];
    std::memcpy(b, &v, 8);
    out.insert(out.end(), b, b + 8);
}

constexpr uint8_t kVersion = 3;
constexpr size_t kHeader = 40;
static const char kMagic[4] = {'H', 'M', 'Z', '3'};

// Same 7-exponent window search as the current HMZ3 packer; zero LUTs.
static uint8_t best_window(const vector<uint16_t> &words) {
    uint64_t hist[256]{};
    for (uint16_t w : words) hist[(w >> 7) & 255]++;
    uint64_t best = 0;
    uint8_t base = 0;
    for (unsigned b = 0; b <= 249; ++b) {
        uint64_t sum = 0;
        for (unsigned k = 0; k < 7; ++k) sum += hist[b + k];
        if (sum > best) {
            best = sum;
            base = uint8_t(b);
        }
    }
    return base;
}

[[gnu::noinline]] static vector<uint8_t> pack_v3(const vector<uint16_t> &words,
                                                 int force_base = -1) {
    const size_t n = words.size();
    require(n > 0, "empty input");
    const size_t blocks = (n + 31) / 32;
    const size_t supers = (blocks + 7) / 8;
    uint8_t first = force_base >= 0 ? uint8_t(force_base) : best_window(words);
    require(first <= 249, "base out of range");
    vector<uint8_t> sign_mant(n);
    vector<uint32_t> planes(blocks * 3, 0);
    vector<uint8_t> exponents;
    vector<uint32_t> masks(blocks, 0);
    for (size_t i = 0; i < n; ++i) {
        const uint16_t u = words[i];
        const unsigned e = (u >> 7) & 255;
        sign_mant[i] = uint8_t((((u >> 15) & 1u) << 7) | (u & 0x7fu));
        unsigned code;
        if (e >= first && e < unsigned(first) + 7)
            code = e - first;
        else {
            code = 7;
            exponents.push_back(uint8_t(e));
        }
        const size_t b = i / 32, lane = i % 32;
        for (unsigned k = 0; k < 3; ++k)
            if ((code >> k) & 1u) planes[3 * b + k] |= 1u << lane;
        if (code == 7) masks[b] |= 1u << lane;
    }
    vector<uint32_t> super_prefix(supers, 0);
    uint64_t running = 0;
    for (size_t b = 0; b < blocks; ++b) {
        if (b % 8 == 0) super_prefix[b / 8] = uint32_t(running);
        running += __builtin_popcount(masks[b]);
    }
    require(running == exponents.size(), "internal escape count");
    vector<uint8_t> out;
    out.reserve(kHeader + n + blocks * 12 + supers * 4 + exponents.size() + 1);
    out.insert(out.end(), kMagic, kMagic + 4);
    put32(out, kVersion);
    put64(out, n);
    out.push_back(first);
    out.insert(out.end(), 7, 0);
    put64(out, blocks);
    put64(out, exponents.size());
    out.insert(out.end(), sign_mant.begin(), sign_mant.end());
    for (uint32_t w : planes) put32(out, w);
    for (uint32_t w : super_prefix) put32(out, w);
    out.insert(out.end(), exponents.begin(), exponents.end());
    out.push_back(0); // trailing sentinel
    return out;
}

struct Decoded {
    size_t n = 0;
    vector<uint16_t> words;
    vector<uint32_t> block_bases;
};

// Strict fail-closed decoder. Rejects any non-canonical prefix, padding,
// length, count, or header field.
static bool unpack_v3(const vector<uint8_t> &packed, Decoded &out, std::string *why = nullptr) {
    auto bad = [&](const char *msg) {
        if (why) *why = msg;
        return false;
    };
    if (packed.size() < kHeader) return bad("short header");
    if (std::memcmp(packed.data(), kMagic, 4) != 0) return bad("magic");
    const uint32_t version = rd32(packed.data() + 4);
    const uint64_t n = rd64(packed.data() + 8);
    const uint8_t first = packed[16];
    const uint64_t blocks = rd64(packed.data() + 24);
    const uint64_t escapes = rd64(packed.data() + 32);
    if (version != kVersion) return bad("version");
    if (n == 0 || n > UINT64_MAX / 4) return bad("n");
    if (first > 249) return bad("base");
    if (blocks != (n + 31) / 32) return bad("blocks");
    if (escapes > n) return bad("escape count");
    const uint64_t supers = (blocks + 7) / 8;
    const uint64_t expected = kHeader + n + blocks * 12 + supers * 4 + escapes + 1;
    if (packed.size() != expected) return bad("length");
    if (packed.back() != 0) return bad("sentinel");
    const uint8_t *sm = packed.data() + kHeader;
    const uint8_t *pl = sm + n;
    const uint8_t *sp = pl + blocks * 12;
    const uint8_t *ex = sp + supers * 4;
    if (n % 32) {
        const uint32_t tail = uint32_t((1u << (n % 32)) - 1u);
        const uint8_t *last = pl + (blocks - 1) * 12;
        for (unsigned k = 0; k < 3; ++k)
            if (rd32(last + 4 * k) & ~tail) return bad("tail padding");
    }
    vector<uint32_t> bases(blocks);
    uint64_t running = 0;
    for (uint64_t b = 0; b < blocks; ++b) {
        if (b % 8 == 0) {
            const uint32_t stored = rd32(sp + 4 * (b / 8));
            if (stored != running) return bad("super prefix");
            if (b && stored < rd32(sp + 4 * ((b / 8) - 1)))
                return bad("non-monotonic super prefix");
        }
        const uint8_t *q = pl + 12 * b;
        const uint32_t mask = rd32(q) & rd32(q + 4) & rd32(q + 8);
        bases[b] = uint32_t(running);
        running += __builtin_popcount(mask);
        if (running > escapes) return bad("prefix overflow");
    }
    if (running != escapes) return bad("escape count mismatch");
    out.n = size_t(n);
    out.words.resize(out.n);
    out.block_bases = bases;
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t b = i / 32, lane = i % 32;
        const uint8_t *q = pl + 12 * b;
        const uint32_t p0 = rd32(q), p1 = rd32(q + 4), p2 = rd32(q + 8);
        const uint32_t mask = p0 & p1 & p2;
        const uint32_t code = ((p0 >> lane) & 1u) | (((p1 >> lane) & 1u) << 1) |
                              (((p2 >> lane) & 1u) << 2);
        unsigned e = (unsigned(first) + code) & 255u;
        if ((mask >> lane) & 1u) {
            const size_t at = bases[b] + __builtin_popcount(mask & ((1u << lane) - 1u));
            if (at >= escapes) return bad("escape out of range");
            e = ex[at];
        }
        const uint8_t s = sm[i];
        out.words[i] = uint16_t((s & 0x7fu) | (e << 7) | ((s & 0x80u) << 8));
    }
    return true;
}

// Existing HMZ3 version-2 encoder for cross-checking block bases/decoded words.
static vector<uint8_t> pack_v2(const vector<uint16_t> &words, uint8_t first) {
    const size_t n = words.size(), blocks = (n + 31) / 32;
    vector<uint8_t> sm(n);
    vector<uint32_t> planes(blocks * 3, 0), prefix(blocks, 0), masks(blocks, 0);
    vector<uint8_t> ex;
    for (size_t i = 0; i < n; ++i) {
        uint16_t u = words[i];
        unsigned e = (u >> 7) & 255;
        sm[i] = uint8_t((((u >> 15) & 1u) << 7) | (u & 0x7fu));
        unsigned code = (e >= first && e < unsigned(first) + 7) ? e - first : 7;
        if (code == 7) ex.push_back(uint8_t(e));
        size_t b = i / 32, lane = i % 32;
        for (unsigned k = 0; k < 3; ++k)
            if ((code >> k) & 1u) planes[3 * b + k] |= 1u << lane;
        if (code == 7) masks[b] |= 1u << lane;
    }
    uint64_t running = 0;
    for (size_t b = 0; b < blocks; ++b) {
        prefix[b] = uint32_t(running);
        running += __builtin_popcount(masks[b]);
    }
    vector<uint8_t> out;
    out.insert(out.end(), kMagic, kMagic + 4);
    put32(out, 2);
    put64(out, n);
    out.push_back(first);
    out.insert(out.end(), 7, 0);
    put64(out, blocks);
    put64(out, ex.size());
    out.insert(out.end(), sm.begin(), sm.end());
    for (uint32_t w : planes) put32(out, w);
    for (uint32_t w : prefix) put32(out, w);
    out.insert(out.end(), ex.begin(), ex.end());
    out.push_back(0);
    return out;
}

static void decode_v2_bench(const vector<uint8_t> &p, vector<uint16_t> &words,
                            vector<uint32_t> &prefix, uint8_t &first, size_t &n) {
    require(p.size() >= kHeader && std::memcmp(p.data(), kMagic, 4) == 0, "v2 header");
    require(rd32(p.data() + 4) == 2, "v2 version");
    n = size_t(rd64(p.data() + 8));
    first = p[16];
    const size_t blocks = size_t(rd64(p.data() + 24));
    const size_t escapes = size_t(rd64(p.data() + 32));
    const uint8_t *sm = p.data() + kHeader;
    const uint8_t *pl = sm + n;
    const uint8_t *pr = pl + blocks * 12;
    const uint8_t *ex = pr + blocks * 4;
    prefix.resize(blocks);
    for (size_t b = 0; b < blocks; ++b) prefix[b] = rd32(pr + 4 * b);
    words.resize(n);
    for (size_t i = 0; i < n; ++i) {
        size_t b = i / 32, lane = i % 32;
        uint32_t p0 = rd32(pl + 12 * b), p1 = rd32(pl + 12 * b + 4), p2 = rd32(pl + 12 * b + 8);
        uint32_t mask = p0 & p1 & p2;
        unsigned code = ((p0 >> lane) & 1u) | (((p1 >> lane) & 1u) << 1) |
                        (((p2 >> lane) & 1u) << 2);
        unsigned e = (first + code) & 255u;
        if ((mask >> lane) & 1u) {
            size_t at = prefix[b] + __builtin_popcount(mask & ((1u << lane) - 1u));
            require(at < escapes, "v2 escape index");
            e = ex[at];
        }
        uint8_t s = sm[i];
        words[i] = uint16_t((s & 0x7fu) | (e << 7) | ((s & 0x80u) << 8));
    }
}

static void check_roundtrip(const vector<uint16_t> &words, int force_base, const char *label) {
    const auto packed = pack_v3(words, force_base);
    const size_t n = words.size(), blocks = (n + 31) / 32, supers = (blocks + 7) / 8;
    const uint8_t first = force_base >= 0 ? uint8_t(force_base) : best_window(words);
    size_t esc = 0;
    for (uint16_t u : words) {
        unsigned e = (u >> 7) & 255;
        if (!(e >= first && e < unsigned(first) + 7)) ++esc;
    }
    const size_t expected_size = kHeader + n + blocks * 12 + supers * 4 + esc + 1;
    if (packed.size() != expected_size) fail(label);
    Decoded got;
    std::string why;
    if (!unpack_v3(packed, got, &why)) {
        std::fprintf(stderr, "%s: %s\n", label, why.c_str());
        fail("roundtrip rejected");
    }
    require(got.words == words, label);
    const uint8_t *sm = packed.data() + kHeader;
    const uint8_t *pl = sm + n;
    const uint8_t *sp = pl + blocks * 12;
    const uint8_t *ex = sp + supers * 4;
    hm::hm_zip3_v2 view{sm, reinterpret_cast<const uint32_t *>(pl),
                        reinterpret_cast<const uint32_t *>(sp), ex, first};
    for (size_t i = 0; i < n; i += 8) {
        auto strip = hm::unzip8(view, hm::zip_block(view, i / 32), i);
        for (unsigned j = 0; j < 8 && i + j < n; ++j) {
            if (strip[j] != got.words[i + j]) fail("zip3v2 unzip8 strip");
        }
    }
    for (size_t i = 0; i < n; ++i)
        if (hm::unzip(view, i) != got.words[i]) fail("zip3v2 scalar unzip");
    auto old = pack_v2(words, first);
    vector<uint16_t> old_words;
    vector<uint32_t> old_prefix;
    uint8_t old_first;
    size_t old_n;
    decode_v2_bench(old, old_words, old_prefix, old_first, old_n);
    require(old_n == n && old_words == words, "v2 cross roundtrip");
    for (size_t b = 0; b < blocks; ++b) {
        if (hm::zip3v2_block_base(view, b) != old_prefix[b])
            fail("superblock derived base differs from v2 prefix");
    }
}

static void test_patterns() {
    for (size_t n : {size_t(32), size_t(64), size_t(96), size_t(224), size_t(256),
                     size_t(288), size_t(512), size_t(1024), size_t(4096), size_t(8192),
                     size_t(65536)}) {
        vector<uint16_t> words(n);
        std::mt19937_64 rng(0x17a3u + n);
        for (size_t i = 0; i < n; ++i) words[i] = uint16_t(rng());
        check_roundtrip(words, -1, "random bf16 bits");
        const uint16_t specials[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x007f,
                                     0x7f80, 0xff80, 0x7fc0, 0x7fff, 0xffff,
                                     0x3f80, 0xbf80};
        vector<uint16_t> special(n, 0x3f80);
        for (size_t i = 0; i < n; ++i)
            special[i] = specials[(i * 7 + i / 31) % (sizeof(specials) / sizeof(specials[0]))];
        check_roundtrip(special, -1, "special bf16 values");
        vector<uint16_t> all_esc(n), no_esc(n), alt(n);
        for (size_t i = 0; i < n; ++i) {
            all_esc[i] = uint16_t((((i % 32) + 32) << 7) | (i & 0x7f) | ((i & 1) << 15));
            no_esc[i] = uint16_t(((120 + (i % 7)) << 7) | (i & 0x7f) | (((i >> 1) & 1) << 15));
            alt[i] = uint16_t((((i % 32) ? (120 + (i % 7)) : 200) << 7) | (i & 0x7f));
        }
        check_roundtrip(all_esc, 120, "all escapes");
        check_roundtrip(no_esc, 120, "no escapes");
        check_roundtrip(alt, 120, "alternating escapes");
        vector<uint16_t> edge(n, uint16_t(121 << 7));
        for (size_t b : {size_t(0), size_t(7), size_t(8), size_t(15), size_t(16)}) {
            if (b < (n + 31) / 32) {
                edge[b * 32] = uint16_t(250 << 7);
                if (b * 32 + 31 < n) edge[b * 32 + 31] = uint16_t((251 << 7) | 0x7f);
            }
        }
        check_roundtrip(edge, 120, "superblock boundaries");
    }
    {
        vector<uint16_t> w(512);
        for (size_t i = 0; i < w.size(); ++i) {
            unsigned e = (i % 5 == 0) ? 249 : (i % 5 == 1 ? 255 : (i % 5 == 2 ? 0 : 250));
            w[i] = uint16_t((e << 7) | (i & 0x7f) | ((i & 1) << 15));
        }
        check_roundtrip(w, 249, "base 249 carry");
    }
}

static void test_negative() {
    vector<uint16_t> words(600);
    for (size_t i = 0; i < words.size(); ++i)
        words[i] = uint16_t(((i % 7 == 3 ? 200 : 120 + int(i % 7)) << 7) | (i & 0x7f));
    auto good = pack_v3(words, 120);
    Decoded ok;
    require(unpack_v3(good, ok), "baseline valid");
    auto rejects = [&](vector<uint8_t> p, const char *label) {
        Decoded d;
        if (unpack_v3(p, d)) {
            std::fprintf(stderr, "accepted invalid container: %s\n", label);
            fail("negative test");
        }
    };
    auto put = [](vector<uint8_t> &p, size_t off, const void *src, size_t bytes) {
        for (size_t i = 0; i < bytes; ++i) p.at(off + i) = static_cast<const uint8_t *>(src)[i];
    };
    auto put32_at = [&](vector<uint8_t> &p, size_t off, uint32_t v) { put(p, off, &v, 4); };
    auto put64_at = [&](vector<uint8_t> &p, size_t off, uint64_t v) { put(p, off, &v, 8); };
    auto get32_at = [](const vector<uint8_t> &p, size_t off) {
        uint8_t b[4];
        for (size_t i = 0; i < 4; ++i) b[i] = p.at(off + i);
        return rd32(b);
    };
    auto get64_at = [](const vector<uint8_t> &p, size_t off) {
        uint8_t b[8];
        for (size_t i = 0; i < 8; ++i) b[i] = p.at(off + i);
        return rd64(b);
    };
    rejects({}, "empty");
    rejects(vector<uint8_t>(good.begin(), good.begin() + 39), "short header");
    rejects(vector<uint8_t>(good.begin(), good.begin() + good.size() - 1), "truncated");
    { auto p = good; p.push_back(0); rejects(p, "appended byte"); }
    { auto p = good; p[0] = 'X'; rejects(p, "bad magic"); }
    { auto p = good; put32_at(p, 4, 2); rejects(p, "v2 version"); }
    { auto p = good; put32_at(p, 4, 4); rejects(p, "unknown version"); }
    { auto p = good; p[16] = 250; rejects(p, "base 250"); }
    { auto p = good; p.at(p.size() - 1) = 1; rejects(p, "nonzero sentinel"); }
    {
        auto p = good;
        put64_at(p, 24, get64_at(p, 24) + 1);
        rejects(p, "blocks mismatch");
    }
    {
        auto p = good;
        put64_at(p, 32, get64_at(p, 32) + 1);
        rejects(p, "escape count mismatch");
    }
    {
        auto p = good;
        const size_t n = words.size(), blocks = (n + 31) / 32;
        const size_t sp_off = kHeader + n + blocks * 12;
        put32_at(p, sp_off + 4, get32_at(p, sp_off + 4) + 1);
        rejects(p, "noncanonical super prefix");
    }
    {
        auto p = good;
        const size_t n = words.size(), blocks = (n + 31) / 32;
        const size_t sp_off = kHeader + n + blocks * 12;
        put32_at(p, sp_off, 1);
        rejects(p, "nonzero first super prefix");
    }
    {
        auto p = good;
        const size_t n = words.size(), blocks = (n + 31) / 32;
        const size_t pl_off = kHeader + n + 12 * (blocks - 1);
        put32_at(p, pl_off, get32_at(p, pl_off) | (1u << 30));
        rejects(p, "tail mask beyond tensor");
    }
    {
        vector<uint16_t> tail(40, uint16_t(120 << 7));
        auto p = pack_v3(tail, 120);
        const size_t blocks = (tail.size() + 31) / 32;
        const size_t off = kHeader + tail.size() + 12 * (blocks - 1);
        put32_at(p, off, get32_at(p, off) | (1u << 12));
        rejects(p, "tail code padding");
    }
}

int main() {
    test_patterns();
    test_negative();
    std::puts("{\"correct\": true}");
    return 0;
}
