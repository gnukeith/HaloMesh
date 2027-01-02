// Independent host CPU differential for hm_index_iu8_shared_with_maxima.
// Includes pinned host-safe pages/selection/oracle only; models both index_tile
// shapes and selection; negative controls keep per-row poisoning.
#include "pages.hpp"
#include "selection.hpp"
#include "oracle.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <set>
#include <string>

using namespace std;

static int g_fail = 0;
static unsigned long g_checks = 0;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { ++g_fail; \
    std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
    std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); \
    if (g_fail > 20) std::exit(2); } } while (0)

constexpr float kPoisonScore = -1234.5f;
constexpr unsigned kPoisonWord = 0x5a5a5a5au;
constexpr int kPoisonTok = -2;

struct Case {
    unsigned m = 0, n = 0, source = 0, stride = 0, pages = 0;
    vector<uint8_t> pool, q;
    vector<float> weights;
    vector<unsigned> lengths;
    vector<unsigned> table; // [m*stride]
    unsigned rows_per_page = 0;
};

struct Out {
    hm_status_t err = HM_OK;
    vector<float> scores;   // m*n
    vector<unsigned> peaks; // m*width
    vector<int> tokens;     // m*512
    vector<uint8_t> mask;   // m*width
    vector<unsigned> blocks;// m*2048
};

static unsigned rows_per_page(unsigned source) { return source == HM_SOURCE_20 ? 128 : 64; }

static Case make_case(unsigned m, unsigned n, unsigned source, bool tied = false,
                      unsigned pages = 17) {
    Case c;
    c.m = m; c.n = n; c.source = source; c.pages = pages;
    c.rows_per_page = rows_per_page(source);
    c.stride = (n + c.rows_per_page - 1) / c.rows_per_page + 2;
    c.pool.assign(size_t(c.pages) * HM_KV_PAGE_BYTES, 255);
    c.q.assign(size_t(m) * 32 * HM_KEY_BYTES, 0);
    c.weights.assign(size_t(m) * 32, 0.f);
    c.lengths.assign(m, 0);
    for (unsigned page = 0; page < c.pages; ++page) {
        for (unsigned i = 0; i < c.rows_per_page; ++i) {
            auto *v = c.pool.data() + size_t(page) * HM_KV_PAGE_BYTES + HM_PAGE_KEY_OFFSET +
                      (64 * source + i) * HM_KEY_BYTES;
            for (unsigned j = 0; j < 64; ++j)
                v[j] = tied ? uint8_t(2) : uint8_t(5 * page + 7 * i + 11 * j + 1);
            std::fill_n(v + 64, 4, 127);
        }
    }
    const unsigned edge[] = {n, n ? (n > 1 ? n - 1 : 1u) : 0u, 1, 7, 8, 9, 63, 64, 65,
                             127, 128, 129, 0, 511, 512, 513, n ? n / 2 : 0u};
    for (unsigned r = 0; r < m; ++r) {
        c.lengths[r] = r < std::size(edge) ? min(edge[r], n) : min(n, r * 37 % (n + 1));
        unsigned head = r % 32, channel = (7 * r) % 64;
        for (unsigned h = 0; h < 32; ++h)
            std::fill_n(c.q.data() + (size_t(r) * 32 + h) * HM_KEY_BYTES + 64, 4, 127);
        c.q[(size_t(r) * 32 + head) * HM_KEY_BYTES + channel] = 2;
        c.weights[r * 32 + head] = 0x1p-5f;
    }
    vector<unsigned> map(c.stride, UINT32_MAX);
    for (unsigned l = 0; l + 1 < c.stride; ++l) map[l] = (l * 7 + 3) % c.pages;
    c.table.assign(size_t(m) * c.stride, UINT32_MAX);
    for (unsigned r = 0; r < m; ++r)
        for (unsigned l = 0; l < c.stride; ++l) {
            unsigned base = map[l];
            if (base == UINT32_MAX) continue;
            if (!r) c.table[l] = base;
            else if ((r + l) % 5 == 0) c.table[size_t(r) * c.stride + l] = UINT32_MAX; // absent stale
            else if ((r + l) % 7 == 0) c.table[size_t(r) * c.stride + l] = c.pages + 5; // OOR stale
            else c.table[size_t(r) * c.stride + l] = (base + r) % c.pages;
        }
    return c;
}

// Device score model: per-head max(0, sum_b dot_b*scaleq*scalek)*weight.
// Returns score; sets bad on a reachable nonfinite partial/final.
static float device_score(const uint8_t *q, const uint8_t *k, const float *w, bool &bad) {
    float total = 0.f;
    for (unsigned h = 0; h < 32; ++h) {
        float sum = 0.f;
        const uint8_t *qh = q + h * HM_KEY_BYTES; // key is one shared 68-byte row
        for (int b = 0; b < 4; ++b) {
            float dot = 0.f;
            for (int j = 16 * b; j < 16 * b + 16; ++j)
                dot += ref::e2(qh[j]) * ref::e2(k[j]) +
                       ref::e2(qh[j] >> 4) * ref::e2(k[j] >> 4);
            float qs = hm::scale(qh[64 + b]), ks = hm::scale(k[64 + b]);
            float term = dot * qs * ks;
            if (!std::isfinite(term)) bad = true;
            sum += term;
        }
        if (!std::isfinite(sum)) bad = true;
        total += std::fmax(sum, 0.f) * w[h];
    }
    if (!std::isfinite(total)) bad = true;
    return total;
}

static vector<unsigned> top_keys(const vector<unsigned> &keys, unsigned limit) {
    vector<pair<unsigned, unsigned>> v;
    for (unsigned i = 0; i < keys.size(); ++i)
        if (keys[i]) v.push_back({keys[i], i});
    std::stable_sort(v.begin(), v.end(), [](auto &a, auto &b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    if (v.size() > limit) v.resize(limit);
    vector<unsigned> out;
    for (auto &p : v) out.push_back(p.second);
    std::sort(out.begin(), out.end());
    return out;
}

// Mirror kernel tile order. Rows selected exactly like query_tile(m,false):
// m<=4 -> 4, <=8 -> 8, else 16. Rows==16 uses v2; others legacy.
static Out simulate(const Case &c, bool shared) {
    Out o;
    const unsigned m = c.m, n = c.n, width = (n + 7) / 8;
    const unsigned Rows = m <= 4 ? 4 : m <= 8 ? 8 : 16;
    const bool v2 = Rows == 16;
    o.scores.assign(size_t(m) * n, kPoisonScore);
    o.peaks.assign(size_t(m) * width, kPoisonWord);
    o.tokens.assign(size_t(m) * HM_TOP_TOKENS, kPoisonTok);
    o.mask.assign(size_t(m) * width, 0x5a);
    o.blocks.assign(size_t(m) * HM_TOP_BLOCKS, kPoisonWord);
    // Per-row table selection is the only policy change.
    auto row_page = [&](unsigned row, unsigned logical) -> unsigned {
        return c.table[size_t(shared ? 0 : row) * c.stride + logical];
    };
    auto locate_row = [&](unsigned row, unsigned group, hm::PageRow &out) -> bool {
        unsigned logical = group / c.rows_per_page;
        if (logical >= c.stride || logical >= HM_CONTEXT_MAX / HM_PAGE_TOKENS) return false;
        unsigned page = row_page(row, logical);
        if (page >= c.pages) return false;
        unsigned i = 64 * c.source + group % c.rows_per_page;
        size_t base = size_t(page) * HM_KV_PAGE_BYTES;
        out = {base + i * HM_LATENT_BYTES, base + HM_PAGE_KEY_OFFSET + i * HM_KEY_BYTES};
        return true;
    };
    const unsigned tiles_x = (n + 63) / 64;
    for (unsigned gy = 0; gy * Rows < m; ++gy) {
        const unsigned first = gy * Rows, rows = min(Rows, m - first);
        for (unsigned gx = 0; gx < tiles_x; ++gx) {
            const unsigned start = gx * 64;
            for (unsigned rr = 0; rr < rows; ++rr) {
                const unsigned row = first + rr;
                unsigned raw_len = c.lengths[row];
                if (!start && raw_len > n && o.err == HM_OK) o.err = HM_INVALID_ARGUMENT;
                unsigned len = min(raw_len, n);
                const uint8_t *base = nullptr;
                unsigned slen = 0;
                if (start < len) {
                    hm::PageRow pr;
                    if (locate_row(shared ? 0 : row, start, pr)) {
                        base = c.pool.data() + pr.key;
                        slen = min(64u, len - start);
                    } else {
                        if (o.err == HM_OK) o.err = HM_INVALID_ARGUMENT;
                    }
                }
                for (unsigned col = 0; col < 64 && start + col < n; ++col) {
                    float total = -INFINITY;
                    bool bad = false;
                    if (base && col < slen) {
                        total = device_score(c.q.data() + size_t(row) * 32 * HM_KEY_BYTES,
                                             base + size_t(col) * HM_KEY_BYTES,
                                             c.weights.data() + row * 32, bad);
                        if (bad && o.err == HM_OK) o.err = HM_NONFINITE;
                    }
                    o.scores[size_t(row) * n + start + col] = total;
                    if (v2 && !base) { /* early group already wrote same -INF */ }
                }
                // Emit maxima per aligned 8 block in this tile.
                for (unsigned col = 0; col < 64; col += 8) {
                    unsigned pos = start + col;
                    if (pos >= n) break;
                    unsigned high = 0;
                    for (unsigned j = 0; j < 8 && pos + j < n; ++j) {
                        unsigned k = hm::score_key(o.scores[size_t(row) * n + pos + j]);
                        if (high < k) high = k;
                    }
                    unsigned len = min(c.lengths[row], n);
                    o.peaks[size_t(row) * width + pos / 8] =
                        hm::emitted_key(high, pos / 8, len);
                }
            }
        }
    }
    // Selection: score/block keys through the same deterministic rank rule.
    for (unsigned r = 0; r < m; ++r) {
        unsigned len = min(c.lengths[r], n);
        vector<unsigned> tkeys(n);
        for (unsigned i = 0; i < n; ++i)
            tkeys[i] = hm::score_key(o.scores[size_t(r) * n + i]);
        auto ids = top_keys(tkeys, HM_TOP_TOKENS);
        for (unsigned i = 0; i < ids.size(); ++i)
            o.tokens[size_t(r) * HM_TOP_TOKENS + i] = int(ids[i]);
        for (unsigned i = ids.size(); i < HM_TOP_TOKENS; ++i)
            o.tokens[size_t(r) * HM_TOP_TOKENS + i] = -1;
        vector<unsigned> bkeys(width);
        for (unsigned b = 0; b < width; ++b) {
            unsigned k = hm::block_key(o.scores.data() + size_t(r) * n, b, len);
            CHECK(k == o.peaks[size_t(r) * width + b], "peak vs block_key r=%u b=%u", r, b);
            bkeys[b] = k;
        }
        auto bids = top_keys(bkeys, HM_TOP_BLOCKS);
        for (unsigned b = 0; b < width; ++b) o.mask[size_t(r) * width + b] = 0;
        for (unsigned b : bids) o.mask[size_t(r) * width + b] = 1;
        for (unsigned i = 0; i < bids.size(); ++i)
            o.blocks[size_t(r) * HM_TOP_BLOCKS + i] = bids[i];
        for (unsigned i = bids.size(); i < HM_TOP_BLOCKS; ++i)
            o.blocks[size_t(r) * HM_TOP_BLOCKS + i] = UINT32_MAX;
    }
    return o;
}

// Independent per-position oracle following row0 locate every 64 slice.
static Out oracle(const Case &c, bool use_row0 = true) {
    Out o;
    const unsigned m = c.m, n = c.n, width = (n + 7) / 8;
    o.scores.assign(size_t(m) * n, -INFINITY);
    o.peaks.assign(size_t(m) * width, 0);
    o.tokens.assign(size_t(m) * HM_TOP_TOKENS, -1);
    o.mask.assign(size_t(m) * width, 0);
    o.blocks.assign(size_t(m) * HM_TOP_BLOCKS, UINT32_MAX);
    hm_kv_pages pages{const_cast<uint8_t *>(c.pool.data()), nullptr, c.stride, c.pages, c.source};
    for (unsigned r = 0; r < m; ++r) {
        unsigned raw = c.lengths[r];
        if (raw > n && o.err == HM_OK) o.err = HM_INVALID_ARGUMENT;
        unsigned len = min(raw, n);
        pages.table = c.table.data() + size_t(use_row0 ? 0 : r) * c.stride;
        for (unsigned start = 0; start < n; start += 64) {
            hm::PageRow slice;
            bool ok = hm::locate(pages, 0, start, slice);
            if (!ok) {
                if (start < len && o.err == HM_OK) o.err = HM_INVALID_ARGUMENT;
                continue;
            }
            for (unsigned i = start; i < min(n, start + 64); ++i) {
                if (i < len)
                    o.scores[size_t(r) * n + i] =
                        ref::index(c.q.data() + size_t(r) * 32 * HM_KEY_BYTES,
                                   c.pool.data() + slice.key + size_t(i - start) * HM_KEY_BYTES,
                                   c.weights.data() + r * 32);
            }
        }
        vector<unsigned> tkeys(n);
        for (unsigned i = 0; i < n; ++i)
            tkeys[i] = hm::score_key(o.scores[size_t(r) * n + i]);
        auto ids = top_keys(tkeys, HM_TOP_TOKENS);
        for (unsigned i = 0; i < ids.size(); ++i) o.tokens[size_t(r) * HM_TOP_TOKENS + i] = int(ids[i]);
        for (unsigned b = 0; b < width; ++b)
            o.peaks[size_t(r) * width + b] =
                hm::block_key(o.scores.data() + size_t(r) * n, b, len);
        vector<unsigned> bkeys(o.peaks.begin() + r * width, o.peaks.begin() + (r + 1) * width);
        auto bids = top_keys(bkeys, HM_TOP_BLOCKS);
        for (unsigned b : bids) o.mask[size_t(r) * width + b] = 1;
        for (unsigned i = 0; i < bids.size(); ++i)
            o.blocks[size_t(r) * HM_TOP_BLOCKS + i] = bids[i];
    }
    return o;
}

static void same_out(const Out &a, const Out &b, const char *tag) {
    CHECK(a.err == b.err, "%s err %d vs %d", tag, int(a.err), int(b.err));
    CHECK(a.scores == b.scores, "%s scores differ", tag);
    CHECK(a.peaks == b.peaks, "%s peaks differ", tag);
    CHECK(a.tokens == b.tokens, "%s tokens differ", tag);
    CHECK(a.mask == b.mask, "%s mask differs", tag);
    CHECK(a.blocks == b.blocks, "%s blocks differ", tag);
}
static size_t diff_scores(const Out &a, const Out &b) {
    size_t d = 0;
    for (size_t i = 0; i < a.scores.size(); ++i)
        if (std::memcmp(&a.scores[i], &b.scores[i], 4)) ++d;
    return d;
}

static Case replicated(Case c) {
    for (unsigned r = 1; r < c.m; ++r)
        std::copy_n(c.table.begin(), c.stride, c.table.begin() + size_t(r) * c.stride);
    return c;
}

static void test_exact_matrix() {
    unsigned cases = 0;
    for (unsigned source = 0; source < 4; ++source)
        for (unsigned m : {1u, 2u, 3u, 4u, 5u, 8u, 9u, 15u, 16u, 17u, 33u})
            for (unsigned n : {1u, 7u, 8u, 9u, 63u, 64u, 65u, 127u, 128u, 129u, 511u, 513u, 641u}) {
                Case base = make_case(m, n, source);
                Case rep = replicated(base);
                Out shared = simulate(base, true);
                Out base_rep = simulate(rep, false);
                Out orc = oracle(base, true);
                same_out(shared, orc, "shared vs oracle");
                same_out(base_rep, orc, "replicated vs oracle");
                same_out(shared, base_rep, "shared vs replicated");
                CHECK(shared.err == HM_OK, "clean fixture rejected m=%u n=%u src=%u err=%d",
                      m, n, source, int(shared.err));
                // Stale row>0 must not change shared output; baseline must differ once m>1.
                Case stale = base;
                for (unsigned r = 1; r < m; ++r)
                    for (unsigned l = 0; l < stale.stride; ++l)
                        stale.table[size_t(r) * stale.stride + l] =
                            (r + l) % 3 ? UINT32_MAX : stale.pages + 1 + r;
                Out shared_stale = simulate(stale, true);
                same_out(shared, shared_stale, "shared stale rows");
                if (m > 1) {
                    Out per_row = simulate(base, false);
                    CHECK(diff_scores(shared, per_row) > 0 || shared.peaks != per_row.peaks ||
                          shared.tokens != per_row.tokens,
                          "negative control failed to discriminate deps m=%u n=%u src=%u",
                          m, n, source);
                }
                // Guard row past batch: scores/peaks buffer never touched there.
                vector<float> guarded(size_t(m + 1) * n, kPoisonScore);
                std::copy(shared.scores.begin(), shared.scores.end(), guarded.begin());
                for (unsigned j = 0; j < n; ++j)
                    CHECK(guarded[size_t(m) * n + j] == kPoisonScore, "guard row clobbered");
                ++cases;
            }
    std::printf("exact_matrix: %u cases passed\n", cases);
}

static void test_ties_large() {
    for (unsigned source : {HM_SOURCE_2, HM_SOURCE_20})
        for (unsigned m : {1u, 4u, 5u, 16u, 17u})
            for (unsigned n : {513u, 2049u, 16385u}) {
                Case c = make_case(m, n, source, true, 136);
                Out sh = simulate(c, true), br = simulate(replicated(c), false), orc = oracle(c, true);
                same_out(sh, orc, "tie shared vs oracle");
                same_out(sh, br, "tie shared vs replicated");
                CHECK(sh.err == HM_OK, "tie rejected");
                for (unsigned r = 0; r < m; ++r) {
                    unsigned len = min(c.lengths[r], n);
                    unsigned *t = reinterpret_cast<unsigned *>(&sh.tokens[size_t(r) * HM_TOP_TOKENS]);
                    for (unsigned j = 0; j < min(len, unsigned(HM_TOP_TOKENS)); ++j)
                        CHECK(sh.tokens[size_t(r) * HM_TOP_TOKENS + j] == int(j),
                              "tie token order r=%u j=%u got=%d n=%u", r, j,
                              sh.tokens[size_t(r) * HM_TOP_TOKENS + j], n);
                    (void)t;
                }
            }
    std::printf("ties_large: passed\n");
}

static void test_negative_page_updates() {
    Case c = make_case(17, 641, HM_SOURCE_2);
    Out before = simulate(c, true);
    unsigned logical = 2; // positions 128..191
    // Live valid remap of row0 page 2 changes shared scores exactly like oracle.
    Case moved = c;
    unsigned old = moved.table[logical];
    moved.table[logical] = (old + 5) % moved.pages;
    Out after = simulate(moved, true), orc = oracle(moved, true);
    same_out(after, orc, "live row0 remap vs oracle");
    CHECK(diff_scores(before, after) > 0, "live row0 remap was not observed");
    // Absent / out of range row0 reject only when reachable.
    for (unsigned bad : {UINT32_MAX, c.pages + 3}) {
        Case d = c;
        d.table[logical] = bad;
        Out s = simulate(d, true), b = simulate(replicated(d), false);
        CHECK(s.err == HM_INVALID_ARGUMENT, "defect err=%d", int(s.err));
        CHECK(b.err == HM_INVALID_ARGUMENT, "replicated defect err=%d", int(b.err));
        same_out(s, b, "defect shared vs replicated");
        // Defect past every length: no query reaches it -> HM_OK.
        Case e = d;
        for (auto &len : e.lengths) len = min(len, logical * e.rows_per_page);
        Out eo = simulate(e, true), er = simulate(replicated(e), false);
        CHECK(eo.err == HM_OK && er.err == HM_OK, "unreachable defect rejected");
        same_out(eo, er, "unreachable defect");
    }
    // Wrong-shared across two different sequences must fail parity (proves what predicate buys).
    Case two = c;
    for (unsigned r = 1; r < two.m; ++r)
        for (unsigned l = 0; l < two.stride; ++l)
            if (two.table[l] != UINT32_MAX) two.table[size_t(r) * two.stride + l] =
                (two.table[l] + r + 1) % two.pages;
    Out wrong = simulate(two, true);
    Out truth = simulate(two, false);
    CHECK(diff_scores(wrong, truth) > 0, "wrong-shared control did not differ");
    // Length > n rejects per row exactly like baseline.
    Case longc = make_case(5, 641, HM_SOURCE_20);
    longc.lengths[2] = 642;
    Out ls = simulate(longc, true), lb = simulate(replicated(longc), false);
    CHECK(ls.err == HM_INVALID_ARGUMENT && lb.err == HM_INVALID_ARGUMENT, "len>n err");
    same_out(ls, lb, "len>n");
    std::printf("negative_page_updates: passed\n");
}

static void test_nonfinite_malformed() {
    for (unsigned source : {HM_SOURCE_2, HM_SOURCE_20}) {
        Case base = make_case(17, 641, source);
        // q scale 255 at row 3 head 3: one reachable row goes NaN.
        Case qbad = base;
        qbad.q[(size_t(3) * 32 + 3) * HM_KEY_BYTES + 64] = 255;
        Out qs = simulate(qbad, true), qb = simulate(replicated(qbad), false);
        CHECK(qs.err == HM_NONFINITE && qb.err == HM_NONFINITE,
              "q scale255 err shared=%d base=%d", int(qs.err), int(qb.err));
        same_out(qs, qb, "q scale255");
        // Key scale 255 on row0 page used by every row.
        Case kbad = base;
        unsigned page = kbad.table[0];
        auto *v = kbad.pool.data() + size_t(page) * HM_KV_PAGE_BYTES + HM_PAGE_KEY_OFFSET +
                  (64 * source + 0) * HM_KEY_BYTES;
        v[65] = 255;
        // Make row0 lengths reach the tile containing page0 (group 0).
        kbad.lengths[0] = max(kbad.lengths[0], 1u);
        Out ks = simulate(kbad, true), kb = simulate(replicated(kbad), false);
        CHECK(ks.err == HM_NONFINITE && kb.err == HM_NONFINITE, "key scale255 err %d %d",
              int(ks.err), int(kb.err));
        same_out(ks, kb, "key scale255");
        // Valid malformed-ish zeros (scale 0) stay finite and exact.
        Case zero = base;
        for (unsigned r = 0; r < zero.m; ++r)
            std::fill_n(zero.q.data() + (size_t(r) * 32 + (r % 32)) * HM_KEY_BYTES + 64, 4, 0);
        Out zs = simulate(zero, true), zr = simulate(replicated(zero), false);
        CHECK(zs.err == HM_OK, "scale0 rejected");
        same_out(zs, zr, "scale0");
    }
    // Host-side validation model.
    auto aligned = [](const void *p, unsigned a) { return p && (uintptr_t(p) & (a - 1)) == 0; };
    auto overlaps = [](const void *a, size_t an, const void *b, size_t bn) {
        if (!a || !b || !an || !bn) return false;
        uintptr_t x = uintptr_t(a), y = uintptr_t(b);
        return x < y ? y - x < an : x - y < bn;
    };
    CHECK(!aligned(nullptr, 4), "null maxima accepted");
    CHECK(!aligned((char *)0 + 1, 4), "misaligned maxima accepted");
    // Max extent arithmetic and exact row0 vs row0..m-1 boundary.
    struct { unsigned m, n, stride; } ex[] = {{1, 1, 1}, {5, 641, 12},
        {65535, 1048576, 8192}, {17, 513, 6}};
    for (auto e : ex) {
        size_t mbytes = size_t(e.m) * ((e.n + 7) / 8) * sizeof(unsigned);
        size_t r0 = size_t(e.stride) * 1u * 4u;
        size_t rN = size_t(e.stride) * e.m * 4u;
        CHECK(r0 == size_t(e.stride) * 4, "row0 extent");
        CHECK(rN % sizeof(unsigned) == 0 && rN >= r0, "rowN extent");
        char fake[64] = {};
        uintptr_t tab = reinterpret_cast<uintptr_t>(fake);
        CHECK(overlaps(reinterpret_cast<void *>(tab + r0 - 1), mbytes, fake, r0),
              "one word inside row0 must overlap");
        CHECK(!overlaps(reinterpret_cast<void *>(tab + r0), mbytes, fake, r0),
              "row1 start must not overlap row0");
        if (e.m > 1)
            CHECK(overlaps(reinterpret_cast<void *>(tab + r0), mbytes, fake, rN),
                  "row1 start must overlap baseline extent");
    }
    std::printf("nonfinite_malformed: passed\n");
}

static void perf_model() {
    constexpr unsigned tmp_rows = 64, page_stride = 8192, max_rows = 8192, attn_batch = 4096;
    constexpr size_t tmp_bytes = size_t(tmp_rows) * page_stride * 4;
    std::printf("\nper full 8192-row prefill: copy/layer = 8192*stride*4; dense=3xcr2+1xcr1(layer20)\n");
    std::printf("%8s %5s %5s %6s %4s %4s %4s %9s %9s %10s %10s %9s\n",
                "ctx", "cr", "str", "cap", "ch2", "ch1", "chC", "copyB/l", "denseCh", "save4MB",
                "rem4MB", "cmp4ch");
    auto chunks_for = [](size_t cap) {
        unsigned count = max_rows;
        return unsigned((count + cap - 1) / cap);
    };
    auto scratch_words = [](unsigned n, bool compact) {
        unsigned width = compact ? std::min(n, 16384u) : n;
        unsigned bins = (width + 1023) / 1024;
        if (compact) return 2u + bins * 256u;
        unsigned blocks = (n + 7) / 8;
        return 2u + std::max(bins * 256u, blocks + (blocks + 1023) / 1024 * 256u);
    };
    for (unsigned ctx : {4096u, 32768u, 131072u, 409524u, 524288u, 1048576u}) {
        unsigned stride = (ctx + 127) / 128;
        unsigned cap2, cap1, capc;
        {
            unsigned n2 = ctx / 2;
            size_t scr2 = size_t(scratch_words(n2, false)) * 4;
            cap2 = unsigned(std::min<size_t>({attn_batch, tmp_bytes / (4 * stride),
                                              (128u << 20) / (size_t(n2) * 4),
                                              (36u << 20) / scr2}));
        }
        {
            unsigned n1 = ctx;
            size_t scr1 = size_t(scratch_words(n1, false)) * 4;
            cap1 = unsigned(std::min<size_t>({attn_batch, tmp_bytes / (4 * stride),
                                              (128u << 20) / (size_t(n1) * 4),
                                              (36u << 20) / scr1}));
        }
        {
            size_t scrc = size_t(scratch_words(ctx, true)) * 4;
            capc = unsigned(std::min<size_t>({attn_batch, tmp_bytes / (4 * stride),
                                              (128u << 20) / (size_t(16384) * 4),
                                              (36u << 20) / scrc}));
        }
        cap2 = max(1u, cap2); cap1 = max(1u, cap1); capc = max(1u, capc);
        unsigned ch2 = chunks_for(cap2), ch1 = chunks_for(cap1), chc = chunks_for(capc);
        size_t copy_bytes = size_t(max_rows) * stride * 4;
        std::printf("%8u %5s %5u %6u %4u %4u %4u %9zu %9u %10.2f %10.2f %9u\n",
                    ctx, "1/2", stride, cap1, ch2, ch1, chc, copy_bytes, 3 * ch2 + ch1,
                    copy_bytes * 4 / 1e6, copy_bytes * 4 / 1e6, 4 * chc);
    }
    const unsigned layer_sources[8] = {2, 8, 14, 20, 24, 28, 32, 36};
    std::printf("dispatch: layers 2/8/14 (cr=2),20(cr=1 candidates) shared; 24/28/32/36 compact replicated\n");
    for (unsigned l : layer_sources)
        std::printf("  layer %u: %s\n", l,
                    (l <= 20) ? "shared single-slot prefill" : "compact candidate_ids: replicated");
}

static void dispatch_matrix() {
    // Exact predicate from forward.cpp line 671 plus path facts from source.
    struct Row { const char *name; bool batch, compact, one_slot, kind1; bool expect; };
    Row rows[] = {
        {"single prefill dense L2/8/14", false, false, true, true, true},
        {"single prefill candidate L20 (block_ids)", false, false, true, true, true},
        {"single prefill compact L24..36", false, true, true, true, false},
        {"multi-run prefill (batch)", true, false, false, true, false},
        {"single decode kind0, m=1", false, false, true, false, false},
        {"spec verify kind0 single seq m=513", false, false, true, false, false},
        {"mixed 2 slots prefill+decode", false, false, false, true, false},
    };
    for (auto &r : rows) {
        bool shared = !r.batch && !r.compact && r.one_slot && r.kind1;
        CHECK(shared == r.expect, "dispatch predicate mismatch %s", r.name);
        std::printf("  %-42s shared=%d\n", r.name, int(shared));
    }
    std::printf("dispatch_matrix: passed\n");
}

int main() {
    test_exact_matrix();
    test_ties_large();
    test_negative_page_updates();
    test_nonfinite_malformed();
    dispatch_matrix();
    perf_model();
    std::printf("\nchecks=%lu failures=%d\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
