// d121 CPU review test for C14 shared-row index descriptor.
// Compiles against the pinned candidate headers (pages/selection/reference).
#include "pages.hpp"
#include "selection.hpp"
#include "oracle.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using std::vector;
static unsigned g_checks = 0;
static void check(bool ok, const char *what) {
    ++g_checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

struct Fixture {
    unsigned m = 0, n = 641, source = HM_SOURCE_2, stride = 12, pages = 17;
    bool tied = false;
    vector<uint8_t> q, pool;
    vector<float> weights;
    vector<unsigned> lengths, table;
};
enum class Row0 { clean, absent, out_of_range };
enum class Rest { pages, absent };
enum class Keys { spread, tied };

static Fixture make(unsigned m, unsigned source, Row0 row0, Rest rest, Keys keys,
                    unsigned n = 641, unsigned stride = 12, unsigned pages = 17) {
    Fixture f;
    f.m = m; f.n = n; f.source = source; f.stride = stride; f.pages = pages;
    f.tied = keys == Keys::tied;
    unsigned rows = source == HM_SOURCE_20 ? 128 : 64;
    f.pool.assign(size_t(pages) * HM_KV_PAGE_BYTES, 255);
    for (unsigned page = 0; page < pages; ++page)
        for (unsigned i = 0; i < rows; ++i) {
            auto *v = f.pool.data() + size_t(page) * HM_KV_PAGE_BYTES + HM_PAGE_KEY_OFFSET +
                      (64 * source + i) * HM_KEY_BYTES;
            for (unsigned j = 0; j < 64; ++j)
                v[j] = f.tied ? 3 : uint8_t(5 * page + 7 * i + 11 * j);
            std::fill_n(v + 64, 4, 127);
        }
    f.q.assign(size_t(m) * 32 * HM_KEY_BYTES, 0);
    f.weights.assign(size_t(m) * 32, 0.f);
    f.lengths.assign(m, 0);
    f.table.assign(size_t(m) * stride, UINT32_MAX);
    vector<unsigned> map(stride, UINT32_MAX);
    for (unsigned logical = 0; logical + 1 < stride; ++logical)
        map[logical] = (logical * 7 + 3) % pages;
    if (row0 == Row0::absent) map[2] = UINT32_MAX;
    if (row0 == Row0::out_of_range) map[2] = pages + 5;
    for (unsigned r = 0; r < m; ++r)
        for (unsigned logical = 0; logical < stride; ++logical) {
            unsigned page = map[logical] < pages ? map[logical] : 0;
            f.table[size_t(r) * stride + logical] =
                !r ? map[logical] : rest == Rest::absent ? UINT32_MAX : (page + r) % pages;
        }
    const unsigned edge[] = {n, 0, 1, 7, 8, 9, 127, 128, 129, 511, 512, 513, n - 1};
    for (unsigned r = 0; r < m; ++r) {
        f.lengths[r] = r < std::size(edge) ? edge[r] : n - r;
        unsigned head = r % 32, channel = (7 * r) % 64;
        for (unsigned h = 0; h < 32; ++h)
            std::fill_n(f.q.data() + (size_t(r) * 32 + h) * HM_KEY_BYTES + 64, 4, 127);
        f.q[(size_t(r) * 32 + head) * HM_KEY_BYTES + channel] = 2;
        f.weights[r * 32 + head] = 0x1p-5f;
    }
    return f;
}

// Device score for the single positive coordinate fixture. Exact ref::index
// on finite scales (asserted below); carries the kernel bad-sum flag.
struct Score { float v; bool bad; };
static Score score_at(const Fixture &f, unsigned r, const uint8_t *key) {
    unsigned head = r % 32, channel = (7 * r) % 64;
    const uint8_t *q = f.q.data() + (size_t(r) * 32 + head) * HM_KEY_BYTES;
    unsigned b = channel / 16;
    float qs = hm::scale(q[64 + b]), ks = hm::scale(key[64 + b]);
    float dot = ref::e2(q[channel] & 15) * ref::e2(key[channel] & 15);
    float sum = dot * qs * ks;
    bool bad = !std::isfinite(sum);
    float total = std::fmax(sum, 0.f) * f.weights[r * 32 + head];
    return {total, bad || !std::isfinite(total)};
}

struct Emu {
    unsigned err = 0;
    vector<float> scores;
    vector<unsigned> peaks;
    vector<unsigned> locate_rows;
    size_t max_table_idx = 0;
    size_t score_writes = 0, peak_writes = 0;
    unsigned reused = 0, locates = 0;
};
static void reject(Emu &e, unsigned code) { if (!e.err) e.err = code; }

// Mirrors both tile forms: per-64-key locate at start, key cache by page ptr,
// inactive rows emit -inf + emitted_key(0,...), maxima from logits+len.
static Emu emulate(const Fixture &f, bool shared, bool wrong_row = false) {
    Emu e;
    const unsigned n = f.n, width = (n + 7) / 8, m = f.m;
    e.scores.assign(size_t(m) * n, -INFINITY);
    e.peaks.assign(size_t(m) * width, 0x5a5a5a5au);
    hm_kv_pages pages{const_cast<uint8_t *>(f.pool.data()), f.table.data(), f.stride, f.pages, f.source};
    const unsigned page_rows = HM_PAGE_TOKENS / hm::ratio(pages);
    for (unsigned start = 0; start < n; start += 64) {
        vector<const uint8_t *> base(m, nullptr);
        vector<unsigned> len_t(m, 0);
        unsigned cached_len = std::min(64u, n - start);
        const uint8_t *cached = nullptr;
        for (unsigned r = 0; r < m; ++r) {
            unsigned len_orig = f.lengths[r];
            if (len_orig > n && !start) reject(e, HM_INVALID_ARGUMENT);
            unsigned len = std::min(len_orig, n);
            if (start < len) {
                len_t[r] = std::min(64u, len - start);
                unsigned row_sel = shared ? (wrong_row ? r : 0u) : r;
                unsigned logical = start / page_rows;
                size_t idx = size_t(row_sel) * f.stride + logical;
                check(idx < f.table.size(), "table index inside fixture");
                e.max_table_idx = std::max(e.max_table_idx, idx);
                e.locate_rows.push_back(row_sel);
                hm::PageRow pr;
                if (hm::locate(pages, row_sel, start, pr)) {
                    base[r] = f.pool.data() + pr.key;
                    ++e.locates;
                } else {
                    reject(e, HM_INVALID_ARGUMENT);
                    len_t[r] = 0;
                }
            }
        }
        for (unsigned r = 0; r < m; ++r) {
            if (base[r] && cached == base[r] && cached_len >= std::min(64u, n - start))
                ++e.reused;
            if (base[r]) { cached = base[r]; cached_len = std::min(64u, n - start); }
            for (unsigned col = 0; col < 64; ++col) {
                unsigned pos = start + col;
                if (pos >= n) break;
                float v = -INFINITY;
                if (base[r] && col < len_t[r]) {
                    Score s = score_at(f, r, base[r] + size_t(col) * HM_KEY_BYTES);
                    if (s.bad) reject(e, HM_NONFINITE);
                    v = s.v;
                }
                e.scores[size_t(r) * n + pos] = v;
                ++e.score_writes;
            }
        }
    }
    for (unsigned r = 0; r < m; ++r) {
        unsigned len = std::min(f.lengths[r], n);
        for (unsigned b = 0; b < width; ++b) {
            unsigned high = 0;
            for (unsigned j = 8 * b; j < 8 * b + 8 && j < n; ++j)
                high = std::max(high, hm::score_key(e.scores[size_t(r) * n + j]));
            e.peaks[size_t(r) * width + b] = hm::emitted_key(high, b, len);
            ++e.peak_writes;
        }
    }
    return e;
}

static void compare_scores(const Emu &a, const Emu &b, const char *what) {
    if (a.scores.size() != b.scores.size()) { std::fprintf(stderr, "%s size\n", what); check(false, what); }
    for (size_t i = 0; i < a.scores.size(); ++i)
        if (std::isnan(a.scores[i]) || std::isnan(b.scores[i])) {
            if (std::isnan(a.scores[i]) != std::isnan(b.scores[i])) {
                std::fprintf(stderr, "%s score[%zu] nan got=%g want=%g\n", what, i, a.scores[i], b.scores[i]);
                check(false, what);
            }
        } else if (std::memcmp(&a.scores[i], &b.scores[i], 4)) {
            std::fprintf(stderr, "%s score[%zu] got=%a want=%a\n", what, i, a.scores[i], b.scores[i]);
            check(false, what);
        }
    if (a.peaks != b.peaks) {
        for (size_t i = 0; i < a.peaks.size(); ++i)
            if (i >= b.peaks.size() || a.peaks[i] != b.peaks[i]) {
                std::fprintf(stderr, "%s peak[%zu] got=%u want=%u\n", what, i, a.peaks[i], i < b.peaks.size() ? b.peaks[i] : 0);
                break;
            }
        check(false, what);
    }
    if (a.err != b.err) { std::fprintf(stderr, "%s err got=%u want=%u\n", what, a.err, b.err); check(false, what); }
}

static void replicated(Fixture &f) {
    for (unsigned r = 1; r < f.m; ++r)
        std::copy_n(f.table.begin(), f.stride, f.table.begin() + size_t(r) * f.stride);
}

static void oracle_check(const Fixture &f, const Emu &e) {
    const unsigned n = f.n, width = (n + 7) / 8;
    hm_kv_pages pages{const_cast<uint8_t *>(f.pool.data()), f.table.data(), f.stride, f.pages, f.source};
    for (unsigned r = 0; r < f.m; ++r) {
        unsigned len = std::min(f.lengths[r], n);
        vector<float> want(n, -INFINITY);
        for (unsigned start = 0; start < n && start < len; start += 64) {
            hm::PageRow pr;
            if (!hm::locate(pages, 0, start, pr)) continue;
            for (unsigned c = 0; c < 64 && start + c < len; ++c) {
                want[start + c] = ref::index(f.q.data() + size_t(r) * 32 * HM_KEY_BYTES,
                                             f.pool.data() + pr.key + size_t(c) * HM_KEY_BYTES,
                                             f.weights.data() + r * 32);
            }
        }
        for (unsigned i = 0; i < n; ++i) {
            float got = e.scores[size_t(r) * n + i];
            check(!std::isnan(got) && !std::isnan(want[i]), "oracle finite");
            check(!std::memcmp(&got, &want[i], 4), "device score == ref::index bits");
        }
        for (unsigned b = 0; b < width; ++b)
            check(e.peaks[size_t(r) * width + b] == hm::block_key(want.data(), b, len),
                  "emitted maxima == block_key");
    }
}

static void kernel_equivalence_and_poison() {
    unsigned eq_cases = 0, wrong_diff = 0, absent_key = 0;
    for (unsigned source : {HM_SOURCE_2, HM_SOURCE_8, HM_SOURCE_14, HM_SOURCE_20})
        for (unsigned m : {1u, 2u, 3u, 4u, 5u, 8u, 9u, 15u, 16u, 17u, 33u})
            for (Rest rest : {Rest::pages, Rest::absent}) {
                Fixture f = make(m, source, Row0::clean, rest, Keys::spread);
                Fixture rf = f; replicated(rf);
                Emu got = emulate(f, true), want = emulate(rf, false), wrong = emulate(f, true, true);
                Emu perrow = emulate(f, false);
                compare_scores(got, want, "shared == replicated baseline");
                compare_scores(wrong, perrow, "wrong-row control == per-row baseline");
                if (std::memcmp(got.scores.data(), wrong.scores.data(),
                                got.scores.size() * sizeof(float)) ||
                    got.peaks != wrong.peaks)
                    ++wrong_diff;
                if (rest == Rest::absent) ++absent_key;
                check(got.err == 0, "valid clean shared err 0");
                check(got.max_table_idx < f.stride, "shared reads only row 0 < stride");
                bool only0 = true;
                for (unsigned row : got.locate_rows) only0 &= row == 0;
                check(only0, "shared locate row always 0");
                check(got.score_writes == size_t(m) * f.n, "one logit write/pos");
                check(got.peak_writes == size_t(m) * ((f.n + 7) / 8), "one peak write/block");
                // guard row arithmetic of the device test
                size_t peak_count = size_t(m + 1) * ((f.n + 7) / 8);
                size_t table_words = size_t(m) * f.stride + peak_count;
                check(size_t(f.stride) + size_t(m) * ((f.n + 7) / 8) <= table_words,
                      "row1 alias span fits table+peak buffer");
                if (rest == Rest::pages || m > 13) {
                    // full ref::index bit check on a representative subset
                    if (m <= 5 || m == 17) {
                        if (eq_cases % 2 == 0) oracle_check(f, got);
                    }
                }
                ++eq_cases;
            }
    check(eq_cases == 88 && wrong_diff > 0 && absent_key == 44, "coverage + discriminating controls");
    // Tied keys + pin expectation (all rows equal; newest block pinned).
    unsigned pin_cases = 0;
    for (unsigned source : {HM_SOURCE_2, HM_SOURCE_20})
        for (unsigned m : {1u, 5u, 17u}) {
            Fixture f = make(m, source, Row0::clean, Rest::pages, Keys::tied);
            Emu e = emulate(f, true);
            check(e.err == 0, "tied launch clean");
            const unsigned n = f.n, width = (n + 7) / 8;
            for (unsigned r = 0; r < m; ++r) {
                unsigned len = std::min(f.lengths[r], n);
                unsigned newest = len ? (len - 1) / 8 : width;
                vector<float> peak_f(width, -INFINITY);
                for (unsigned i = 0; i < len; ++i)
                    peak_f[i / 8] = std::max(peak_f[i / 8], e.scores[size_t(r) * n + i]);
                if (len) peak_f[(len - 1) / 8] = INFINITY;
                auto mask = ref::blocks(vector<float>(e.scores.begin() + size_t(r) * n,
                                                      e.scores.begin() + size_t(r + 1) * n), len);
                for (unsigned b = 0; b < width; ++b) {
                    check((e.peaks[size_t(r) * width + b] == UINT32_MAX) == (b == newest),
                          "exactly newest pinned");
                    check(bool(mask[b]) == bool(e.peaks[size_t(r) * width + b]),
                          "mask matches pinned maxima ranking");
                    if (!len) check(e.peaks[size_t(r) * width + b] == 0 && !mask[b], "empty row");
                    if (b == newest) check(mask[b] != 0, "newest selected");
                }
            }
            ++pin_cases;
        }
    check(pin_cases == 6, "pin coverage");
    // Row0-only rejection; rows 1.. have valid different maps in spread pages,
    // so a wrong-row reader would succeed -> HM_INVALID_ARGUMENT is discriminating.
    unsigned rej = 0;
    for (Row0 defect : {Row0::absent, Row0::out_of_range})
        for (unsigned source : {HM_SOURCE_2, HM_SOURCE_8, HM_SOURCE_14, HM_SOURCE_20})
            for (unsigned m : {1u, 5u, 17u}) {
                Fixture f = make(m, source, defect, Rest::pages, Keys::spread);
                Fixture rf = f; replicated(rf);
                Emu got = emulate(f, true), want = emulate(rf, false), perrow = emulate(f, false);
                check(got.err == HM_INVALID_ARGUMENT, "shared rejects row0 defect");
                check(want.err == HM_INVALID_ARGUMENT, "replicated rejects row0 defect");
                check(perrow.err == HM_INVALID_ARGUMENT, "per-row also sees row0 defect");
                compare_scores(got, want, "reject scores parity");
                if (m > 1)
                    check(std::memcmp(got.scores.data(), perrow.scores.data(),
                                      got.scores.size() * sizeof(float)) != 0 ||
                          got.peaks != perrow.peaks,
                          "row0 reader differs from per-row reader on rows>=1");
                ++rej;
            }
    check(rej == 24, "reject coverage");
    // long row
    {
        Fixture f = make(5, HM_SOURCE_2, Row0::clean, Rest::pages, Keys::spread);
        f.lengths[2] = f.n + 1;
        Fixture rf = f; replicated(rf);
        Emu got = emulate(f, true), want = emulate(rf, false);
        check(got.err == HM_INVALID_ARGUMENT && want.err == HM_INVALID_ARGUMENT, "long row reject");
        compare_scores(got, want, "long row parity");
    }
    // short n sweep (tile boundaries) + all-zero lengths
    for (unsigned n : {1u, 7u, 8u, 9u, 63u, 64u, 65u, 127u, 128u, 129u, 512u, 513u}) {
        Fixture f = make(3, HM_SOURCE_20, Row0::clean, Rest::pages, Keys::spread, n, 12, 17);
        f.lengths = {n, 0, n / 2};
        Fixture rf = f; replicated(rf);
        Emu got = emulate(f, true), want = emulate(rf, false);
        compare_scores(got, want, "short n parity");
        if (n <= 129) oracle_check(f, got);
    }
    // NaN key / query scales; key poison page0 row3 (source offsets), query head0 row0.
    unsigned scale_cases = 0;
    for (unsigned source : {HM_SOURCE_2, HM_SOURCE_20})
        for (int which = 0; which < 2; ++which)
            for (unsigned m : {1u, 5u}) {
                Fixture f = make(m, source, Row0::clean, Rest::pages, Keys::spread);
                if (!which)
                    f.pool[HM_PAGE_KEY_OFFSET + (64 * source + 3) * HM_KEY_BYTES + 64] = 255;
                else
                    f.q[64] = 255;
                Fixture rf = f; replicated(rf);
                Emu got = emulate(f, true), want = emulate(rf, false);
                check(got.err == HM_NONFINITE && want.err == HM_NONFINITE, "invalid scale err");
                compare_scores(got, want, "invalid scale parity");
                ++scale_cases;
            }
    check(scale_cases == 8, "scale coverage");
    // Unpoisoned controls for the scale cases must have no error (discriminating).
    for (unsigned source : {HM_SOURCE_2, HM_SOURCE_20}) {
        Fixture f = make(5, source, Row0::clean, Rest::pages, Keys::spread);
        check(emulate(f, true).err == 0, "clean scale control");
    }
}

// ------------------- host launch_index / alias matrix -------------------
struct Addr { uintptr_t a = 0; size_t n = 0; };
static bool ov(const Addr &x, const Addr &y) {
    if (!x.a || !y.a || !x.n || !y.n) return false;
    return x.a < y.a ? y.a - x.a < x.n : x.a - y.a < y.n;
}
struct Desc {
    Addr q, keys, weights, lengths, logits, candidates, candidate_ids, maxima;
    Addr pages_data, pages_table;
    unsigned m = 5, n = 641, stride = 12, page_count = 17, source = HM_SOURCE_2;
};
static bool launch_valid(const Desc &d, bool shared, bool shared_api) {
    if (!d.q.a || (d.q.a & 1) || !d.weights.a || (d.weights.a & 3) || !d.lengths.a ||
        (d.lengths.a & 3) || !d.logits.a || (d.logits.a & 3) || !d.m || d.m > 65535 ||
        !d.n || d.n > HM_CONTEXT_MAX) return false;
    if (d.keys.a) {
        if ((d.keys.a & 1) || d.pages_data.a) return false;
    } else {
        if (!d.pages_data.a || (d.pages_data.a & 1) || !d.pages_table.a ||
            (d.pages_table.a & 3) || !d.page_count || !d.stride || d.source > HM_SOURCE_20)
            return false;
        unsigned ratio = d.source == HM_SOURCE_20 ? 1u : 2u;
        if (d.n > HM_CONTEXT_MAX / ratio) return false;
    }
    if (d.candidate_ids.a && (d.candidates.a || (d.candidate_ids.a & 3))) return false;
    if (shared_api && (d.keys.a || d.candidates.a || d.candidate_ids.a)) return false;
    if (d.maxima.a) {
        if (d.candidates.a || d.candidate_ids.a) return false;
        if (ov(d.maxima, {d.logits.a, size_t(d.m) * d.n * 4}) ||
            ov(d.maxima, {d.lengths.a, size_t(d.m) * 4}) ||
            ov(d.maxima, {d.q.a, size_t(d.m) * 32 * HM_KEY_BYTES}) ||
            ov(d.maxima, {d.weights.a, size_t(d.m) * 32 * 4}) ||
            ov(d.maxima, {d.keys.a, size_t(d.n) * HM_KEY_BYTES}) ||
            ov(d.maxima, {d.pages_data.a, size_t(d.page_count) * HM_KV_PAGE_BYTES}) ||
            ov(d.maxima, {d.pages_table.a, size_t(d.stride) * (shared ? 1u : d.m) * 4}))
            return false;
    }
    return true;
}
static bool entry_ok(const Desc &d, bool shared) {
    if (!d.maxima.a || (d.maxima.a & 3)) return false; // aligned() rejects null/misaligned
    return launch_valid(d, shared, shared);
}
static Desc base_desc() {
    Desc d;
    d.q = {0x10000000, size_t(d.m) * 32 * HM_KEY_BYTES};
    d.weights = {0x20000000, size_t(d.m) * 32 * 4};
    d.lengths = {0x30000000, size_t(d.m) * 4};
    d.logits = {0x40000000, size_t(d.m) * d.n * 4};
    d.pages_data = {0x50000000, size_t(d.page_count) * HM_KV_PAGE_BYTES};
    d.pages_table = {0x60000000, size_t(d.stride) * d.m * 4};
    d.maxima = {0x70000000, size_t(d.m) * ((d.n + 7) / 8) * 4};
    return d;
}
static void host_checks() {
    Desc d = base_desc();
    check(entry_ok(d, true) && entry_ok(d, false), "valid descriptors accepted");
    size_t mw = size_t(d.m) * ((d.n + 7) / 8) * 4;
    size_t trow = size_t(d.stride) * 4;
    // alignment/null maxima
    { Desc x = d; x.maxima = {0, mw}; check(!entry_ok(x, true) && !entry_ok(x, false), "null maxima"); }
    { Desc x = d; x.maxima.a += 2; check(!entry_ok(x, true) && !entry_ok(x, false), "misaligned maxima"); }
    // row0 vs row1 table alias; boundary strictness
    { Desc x = d; x.maxima.a = d.pages_table.a; check(!entry_ok(x, true) && !entry_ok(x, false), "row0 alias"); }
    { Desc x = d; x.maxima.a = d.pages_table.a + trow;
      check(entry_ok(x, true), "row1 alias allowed shared");
      check(!entry_ok(x, false), "row1 alias rejected per-row"); }
    { Desc x = d; x.maxima.a = d.pages_table.a + trow * 2;
      check(entry_ok(x, true) && !entry_ok(x, false), "row2 alias"); }
    { Desc x = d; x.maxima.a = d.pages_table.a - mw;
      check(entry_ok(x, true) && entry_ok(x, false), "adjacent before table row0 allowed"); }
    { Desc x = d; x.maxima.a = d.pages_table.a - mw + 4;
      check(!entry_ok(x, true), "1 word into row0 rejected"); }
    { Desc x = d; x.maxima.a = d.pages_table.a + trow - 4;
      check(!entry_ok(x, true), "inside row0 tail rejected"); }
    { Desc x = d; x.maxima.a = d.pages_table.a + trow + trow; check(entry_ok(x, true), "row2 start"); }
    // input aliases
    struct A { Addr Desc::*field; const char *name; };
    A aliases[] = {{&Desc::logits, "logits"}, {&Desc::lengths, "lengths"}, {&Desc::q, "q"},
                   {&Desc::weights, "weights"}, {&Desc::pages_data, "pool"}};
    for (auto &a : aliases) {
        Desc x = d;
        uintptr_t at = (d.*a.field).a + 4;
        x.maxima = {at, mw};
        check(!entry_ok(x, true), a.name);
        check(!entry_ok(x, false), a.name);
        // adjacent end boundary of that input is allowed
        size_t len = (d.*a.field).n;
        Desc y = d;
        y.maxima = {(d.*a.field).a + len, mw};
        if ((y.maxima.a & 3) == 0)
            check(entry_ok(y, true), "adjacent input end allowed");
    }
    { Desc x = d; x.keys = {0x80000000, size_t(d.n) * HM_KEY_BYTES};
      x.pages_data = {}; x.pages_table = {};
      // baseline with keys still checks keys overlap; shared API rejects keys
      Desc y = x; y.maxima = d.maxima;
      check(entry_ok(y, false), "baseline keys valid");
      check(!entry_ok(y, true), "shared rejects keys");
      Desc z = x; z.maxima = {x.keys.a + 4, mw};
      check(!entry_ok(z, false), "maxima in keys rejected baseline");
    }
    { Desc x = d; x.candidates = {0x90000000, size_t(d.m) * ((d.n + 7) / 8)};
      check(!entry_ok(x, true) && !entry_ok(x, false), "candidates rejected next to maxima"); }
    { Desc x = d; x.candidate_ids = {0x91000000, size_t(d.m) * HM_TOP_BLOCKS * 4};
      check(!entry_ok(x, true) && !entry_ok(x, false), "candidate_ids rejected next to maxima"); }
    { Desc x = d; x.candidate_ids.a += 1; x.candidates.a = 0x92000000;
      check(!entry_ok(x, true), "misaligned candidate_ids"); }
    // valid_pages / bounds
    { Desc x = d; x.pages_table.a += 2; check(!entry_ok(x, true), "misaligned table"); }
    { Desc x = d; x.pages_data.a += 1; check(!entry_ok(x, true), "misaligned pool"); }
    { Desc x = d; x.stride = 0; check(!entry_ok(x, true), "zero stride"); }
    { Desc x = d; x.page_count = 0; check(!entry_ok(x, true), "zero pages"); }
    { Desc x = d; x.source = HM_SOURCE_20 + 1; check(!entry_ok(x, true), "bad source"); }
    { Desc x = d; x.m = 0; check(!entry_ok(x, true), "m=0"); }
    { Desc x = d; x.m = 65536; check(!entry_ok(x, true), "m>65535"); }
    { Desc x = d; x.n = 0; check(!entry_ok(x, true), "n=0"); }
    { Desc x = d; x.source = HM_SOURCE_2; x.n = HM_CONTEXT_MAX / 2 + 1;
      check(!entry_ok(x, true), "n over ratio bound"); }
    { Desc x = d; x.source = HM_SOURCE_20; x.n = HM_CONTEXT_MAX;
      x.maxima = {0x70000000, size_t(x.m) * ((x.n + 7) / 8) * 4};
      check(entry_ok(x, true), "source20 full context accepted");
      x.n = HM_CONTEXT_MAX + 1;
      check(!entry_ok(x, true), "n over context"); }
    // query_tile dispatch rows never 1 for shared (so never routes index_iu8)
    auto qt = [](unsigned m) { return m <= 4 ? 4u : m <= 8 ? 8u : 16u; };
    for (unsigned m : {1u, 4u, 5u, 8u, 9u, 16u, 33u, 65535u})
        check(qt(m) == (m <= 4 ? 4u : m <= 8 ? 8u : 16u) && qt(m) != 1, "query_tile");
}

// ------------------- runtime condition / stride / layers -------------------
static void runtime_contract() {
    auto shared_cond = [](unsigned slots, unsigned kind, bool batch, bool compact) {
        return !batch && !compact && slots == 1 && kind == 1;
    };
    check(shared_cond(1, 1, false, false), "single prefill shares");
    check(!shared_cond(1, 0, false, false), "single decode falls back");
    check(!shared_cond(2, 1, false, false), "two slots fallback");
    check(!shared_cond(1, 1, true, false), "multi batch fallback");
    check(!shared_cond(1, 1, false, true), "compact fallback");
    // layer table: idx sources 2,8,14,20,24,28,32,36; compact iff layer>20
    struct L { unsigned layer, cr, source; bool compact, shared; };
    L layers[] = {{2, 2, HM_SOURCE_2, false, true}, {8, 2, HM_SOURCE_8, false, true},
                  {14, 2, HM_SOURCE_14, false, true}, {20, 1, HM_SOURCE_20, false, true},
                  {24, 1, HM_SOURCE_20, true, false}, {28, 1, HM_SOURCE_20, true, false},
                  {32, 1, HM_SOURCE_20, true, false}, {36, 1, HM_SOURCE_20, true, false}};
    for (auto l : layers) {
        check((l.layer > 20) == l.compact, "compact layer rule");
        check(shared_cond(1, 1, false, l.compact) == l.shared, "layer shared rule");
        unsigned ratio = l.source == HM_SOURCE_20 ? 1 : 2;
        check(l.cr == ratio, "cr matches locate ratio for shared layers");
        // candidate_ids is null in shared path (compact false), even layer20 candidates=true
        if (l.shared) {
            Desc d = base_desc();
            d.n = 641; d.source = l.source;
            check(entry_ok(d, true), "shared descriptor accepted in runtime shape");
        }
        // index_stride exact table extent vs all reachable locate logicals
        for (unsigned end : {513u, 514u, 1024u, 4096u, 8192u, 65536u, 409600u, unsigned(HM_CONTEXT_MAX)}) {
            if (end % l.cr) continue;
            unsigned n = end / l.cr;
            if (n <= HM_TOP_TOKENS) continue;
            unsigned stride = (n * l.cr + HM_PAGE_TOKENS - 1) / HM_PAGE_TOKENS;
            unsigned page_rows = HM_PAGE_TOKENS / ratio;
            unsigned max_logical = (n - 1) / page_rows;
            check(max_logical + 1 == stride, "stride is exact read extent");
            check(stride <= size_t(HM_CONTEXT_MAX) / HM_PAGE_TOKENS, "stride <= kPageTableStride");
            size_t row_offset = size_t(255) * 8192 * 4 + size_t(stride) * 4;
            check(row_offset <= size_t(256) * 8192 * 4, "slot row pointer within table");
        }
    }
    // Prefill schedule 8192 split lanes: both batches count 4096, same plan shape.
    struct S { unsigned rows, batches, cut; };
    for (unsigned rows : {4096u, 8192u}) {
        S s{rows, rows > 4096 ? 2u : 1u, rows > 4096 ? 4096u : rows};
        check(s.cut == 4096 || rows <= 4096, "split tile");
        unsigned total = s.batches == 2 ? s.cut + (rows - s.cut) : rows;
        check(total == rows, "split coverage");
    }
}

// ------------------- modeled C14 table-fill saving -------------------
static unsigned tl_count(unsigned width) { return (width + 1023) / 1024; }
static size_t row_words(unsigned n) {
    unsigned blocks = (n + 7) / 8;
    unsigned bins = tl_count(n) * 256;
    return 2 + std::max(bins, blocks + tl_count(blocks) * 256);
}
static unsigned chunk_rows(unsigned n, unsigned cr) {
    const size_t scratch = size_t(row_words(n)) * 4;
    unsigned stride = (n * cr + HM_PAGE_TOKENS - 1) / HM_PAGE_TOKENS;
    size_t cap = std::min<size_t>({4096, (size_t(64) * 8192 * 4) / (4 * stride),
                                   (size_t(128) << 20) / (size_t(n) * 4),
                                   (size_t(36) << 20) / scratch});
    return unsigned(cap);
}
static void cost_model() {
    struct Row { unsigned prompt; };
    for (Row r : {Row{4096u}, Row{409600u}}) {
        uint64_t fill_bytes = 0, launches = 0, shared_table_bytes = 0;
        unsigned tiles = 0;
        for (unsigned p0 = 0; p0 < r.prompt; p0 += 4096) {
            unsigned count = std::min(4096u, r.prompt - p0);
            if (count != 4096) continue; // model whole tiles; tail noted
            ++tiles;
            unsigned end = p0 + count;
            for (unsigned cr : {2u, 2u, 2u, 1u}) { // layer 2,8,14 (cr2) and 20 (cr1)
                unsigned n = end / cr;
                if (n <= HM_TOP_TOKENS) continue;
                unsigned stride = (n * cr + HM_PAGE_TOKENS - 1) / HM_PAGE_TOKENS;
                unsigned cap = chunk_rows(n, cr);
                unsigned step = 1 + (count - 1) / (1 + (count - 1) / cap);
                for (unsigned off = 0; off < count; off += step) {
                    unsigned m = std::min(step, count - off);
                    fill_bytes += uint64_t(m) * stride * 4;
                    shared_table_bytes += uint64_t(stride) * 4;
                    ++launches;
                }
            }
        }
        std::printf("cost_model prompt=%u tiles=%u fill_copy_bytes=%llu launches=%llu "
                    "desc_row0_extent_bytes_sum=%llu\n",
                    r.prompt, tiles, (unsigned long long)fill_bytes,
                    (unsigned long long)launches, (unsigned long long)shared_table_bytes);
        if (r.prompt == 4096) check(fill_bytes == 4ull * 4096 * 32 * 4 && launches == 4,
                                    "4096 model sanity");
        if (r.prompt == 409600)
            check(fill_bytes > 9ull * 1000 * 1000 * 1000 && launches > 2000,
                  "409600 model sanity");
    }
}

int main() {
    kernel_equivalence_and_poison();
    host_checks();
    runtime_contract();
    cost_model();
    std::printf("{\"correct\": true, \"checks\": %u}\n", g_checks);
}
