// Host C++20 unit, exhaustive 0.25f-fold, adversarial and edge-case tests for
// index_tile16_v2_spec.hpp (legacy vs v2 index_tile<16, false, Emit, 1>).
#include "index_tile16_v2_spec.hpp"

#define IDX16_BENCH_NO_MAIN
#define IDX16_BENCH_NO_DEVICE
#define IDX16_HOST_MOCK_ONLY
#include "mock_hip/hip/hip_runtime.h"

// Test hooks: single-shot operator new[] failure injection and a deterministic
// D2H stub so run_edge_suite parity passes under the host mock and reaches the
// later edge cases (query/keys/weights/lengths/page_table edit blocks).
namespace idx16_test {

inline size_t fail_new_bytes = 0;
inline int fail_new_ord = -1;
inline int fail_new_seen = 0;
inline int fail_new_fired = 0;

inline void arm_bad_alloc(size_t bytes, int ordinal) {
    fail_new_bytes = bytes;
    fail_new_ord = ordinal;
    fail_new_seen = 0;
    fail_new_fired = 0;
}
inline void disarm_bad_alloc() { fail_new_ord = -1; }
inline int bad_alloc_fired() { return fail_new_fired; }

struct SliceCfg {
    unsigned row0 = 0, rows = 0, n = 0;
    uint32_t err = 0;
    uint32_t lens[16]{};
};

constexpr int kMaxSlices = 32;
inline SliceCfg slices[kMaxSlices];
inline int slice_n = 0;
inline int next_slice_i = 0;
inline int phase = 0; // 0 A logits, 1 A maxima, 2 errA, 3 errB, 4 B logits, 5 B maxima
inline size_t off_words = 0;
inline bool fake_on = false;

inline void reset_slices() { slice_n = 0; }
inline void add_slice(unsigned row0, unsigned rows, unsigned n, uint32_t err,
                      std::initializer_list<uint32_t> lens = {}) {
    SliceCfg &c = slices[slice_n++];
    c = SliceCfg{};
    c.row0 = row0;
    c.rows = rows;
    c.n = n;
    c.err = err;
    for (unsigned r = 0; r < rows; ++r) c.lens[r] = n;
    unsigned i = 0;
    for (uint32_t v : lens)
        if (i < rows) c.lens[i++] = v;
}
inline int slice_count() { return slice_n; }
inline int slices_consumed() { return next_slice_i; }
inline void begin_fake() {
    next_slice_i = 0;
    phase = 0;
    off_words = 0;
    fake_on = true;
}
inline void end_fake() { fake_on = false; }

inline void fill_logits(uint32_t *dst, size_t words, size_t base, const SliceCfg &c) {
    const size_t total = size_t(c.rows) * c.n;
    for (size_t i = 0; i < words; ++i) {
        const size_t idx = base + i;
        uint32_t v = 0xff800000u;
        if (idx < total) {
            const unsigned r = unsigned(idx / c.n);
            const unsigned pos = unsigned(idx % c.n);
            if (pos < std::min(c.lens[r], c.n)) v = 0u; // finite 0.0f score_key
        }
        dst[i] = v;
    }
}
inline void fill_maxima(uint32_t *dst, size_t words, size_t base, const SliceCfg &c) {
    const unsigned blocks = (c.n + 7) / 8;
    const size_t total = size_t(c.rows) * blocks;
    for (size_t i = 0; i < words; ++i) {
        const size_t idx = base + i;
        uint32_t want = 0;
        if (idx < total) {
            const unsigned r = unsigned(idx / blocks);
            const unsigned b = unsigned(idx % blocks);
            const uint32_t len = std::min(c.lens[r], c.n);
            // All in-range logits are 0.0f => score_key 0x80000000.
            if (len && b * 8 < len) want = b == (len - 1) / 8 ? UINT32_MAX : 0x80000000u;
        }
        dst[i] = want;
    }
}

inline hipError_t hook_hipMemcpy(void *dst, const void *src, std::size_t n,
                                 hipMemcpyKind kind) {
    if (!fake_on || kind != hipMemcpyDeviceToHost) {
        std::memcpy(dst, src, n);
        return hipSuccess;
    }
    if (n == sizeof(uint32_t) && (phase == 2 || phase == 3)) {
        const uint32_t e = next_slice_i < slice_n ? slices[next_slice_i].err : 0u;
        std::memcpy(dst, &e, sizeof(e));
        phase = phase == 2 ? 3 : 4;
        off_words = 0;
        return hipSuccess;
    }
    if (next_slice_i >= slice_n) {
        std::memcpy(dst, src, n);
        return hipSuccess;
    }
    const SliceCfg &c = slices[next_slice_i];
    const size_t words = n / sizeof(uint32_t);
    uint32_t *out = static_cast<uint32_t *>(dst);
    if (phase == 0) {
        fill_logits(out, words, 0, c);
        phase = 1;
    } else if (phase == 1) {
        fill_maxima(out, words, 0, c);
        phase = 2;
    } else if (phase == 4) {
        fill_logits(out, words, off_words, c);
        off_words += words;
        if (off_words >= size_t(c.rows) * c.n) {
            phase = 5;
            off_words = 0;
        }
    } else if (phase == 5) {
        fill_maxima(out, words, off_words, c);
        off_words += words;
        if (off_words >= size_t(c.rows) * ((c.n + 7) / 8)) {
            phase = 0;
            off_words = 0;
            ++next_slice_i;
        }
    } else {
        std::memcpy(dst, src, n);
    }
    return hipSuccess;
}

} // namespace idx16_test

#define hipMemcpy idx16_test::hook_hipMemcpy
#include "index_tile16_v2_bench.hip"
#undef hipMemcpy

void *operator new[](std::size_t n) {
    if (idx16_test::fail_new_ord >= 0 && n == idx16_test::fail_new_bytes) {
        if (idx16_test::fail_new_seen == idx16_test::fail_new_ord) {
            idx16_test::fail_new_ord = -1;
            idx16_test::fail_new_fired = 1;
            throw std::bad_alloc();
        }
        ++idx16_test::fail_new_seen;
    }
    void *p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void *operator new[](std::size_t n, const std::nothrow_t &) noexcept {
    try {
        return ::operator new[](n);
    } catch (...) {
        return nullptr;
    }
}
void operator delete[](void *p) noexcept { std::free(p); }
void operator delete[](void *p, std::size_t) noexcept { std::free(p); }

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

using namespace idx16;
namespace ib = idx16_bench;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

void section(const char* name) { std::printf("SECTION %s\n", name); }

uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

void fill_row(uint8_t* dst, uint64_t seed, const std::array<uint8_t, 4>& scales) {
    for (unsigned j = 0; j < 8; ++j) {
        const uint64_t v = mix64(seed + j);
        std::memcpy(dst + 8 * j, &v, sizeof(v));
    }
    for (unsigned b = 0; b < 4; ++b) dst[64 + b] = scales[b];
}

constexpr std::array<uint8_t, 4> kScalesModerate{127, 126, 125, 124};
constexpr std::array<uint8_t, 4> kScalesTiny{0, 1, 2, 127};

struct Fixture {
    uint32_t m = 0, n = 0;
    bool use_pages = false;
    uint32_t source = kSource20;
    uint32_t stride = 0, page_count = 0;
    std::vector<uint8_t> q;
    std::vector<uint8_t> keys;
    std::vector<uint8_t> pages_data;
    std::vector<float> weights;
    std::vector<uint32_t> lengths;
    std::vector<uint32_t> table;

    Fixture(uint32_t m_, uint32_t n_, bool pages = false, uint32_t source_ = kSource20)
        : m(m_), n(n_), use_pages(pages), source(source_) {
        q.resize(size_t(m) * 32 * kKeyBytes);
        weights.resize(size_t(m) * 32);
        lengths.assign(m, n);
        if (!use_pages) {
            keys.resize(size_t(n) * kKeyBytes);
        } else {
            const uint32_t ratio = source == kSource20 ? 1u : 2u;
            const uint32_t tpp = kPageTokens / ratio;
            stride = (n + tpp - 1) / tpp;
            page_count = 8;
            if (stride > page_count) page_count = stride;
            pages_data.assign(size_t(page_count) * kKvPageBytes, 0);
            table.assign(size_t(m) * stride, 0);
        }
    }

    void fill_common(uint64_t seed, const std::array<uint8_t, 4>& sc) {
        for (uint32_t r = 0; r < m; ++r) {
            for (uint32_t h = 0; h < 32; ++h) {
                std::array<uint8_t, 4> s{};
                for (unsigned b = 0; b < 4; ++b) s[b] = sc[(b + h) % 4];
                fill_row(q.data() + (size_t(r) * 32 + h) * kKeyBytes,
                         seed ^ (uint64_t(r) * 0x1000003u + h * 0x10001u), s);
                const uint64_t wv = mix64(seed ^ (0x5000ull + uint64_t(r) * 32 + h));
                weights[size_t(r) * 32 + h] =
                    static_cast<float>(int((wv >> 32) % 2001u) - 1000) * 1e-3f;
            }
        }
    }

    void fill_flat(uint64_t seed, const std::array<uint8_t, 4>& sc) {
        fill_common(seed, sc);
        for (uint32_t k = 0; k < n; ++k) {
            std::array<uint8_t, 4> s{};
            for (unsigned b = 0; b < 4; ++b) s[b] = sc[(b + k) % 4];
            fill_row(keys.data() + size_t(k) * kKeyBytes,
                     seed ^ (uint64_t(k) * 0x9e3779b97f4a7c15ull), s);
        }
    }

    void fill_paged(uint64_t seed, const std::array<uint8_t, 4>& sc) {
        fill_common(seed, sc);
        for (uint32_t pg = 0; pg < page_count; ++pg) {
            uint8_t* base = pages_data.data() + size_t(pg) * kKvPageBytes + kPageKeyOffset;
            for (uint32_t i = 0; i < kPageRows; ++i) {
                std::array<uint8_t, 4> s{};
                for (unsigned b = 0; b < 4; ++b) s[b] = sc[(b + i + pg) % 4];
                fill_row(base + size_t(i) * kKeyBytes,
                         seed ^ (uint64_t(pg) * 0x9e3779b97f4a7c15ull ^
                                 uint64_t(i) * 0x1000003ull),
                         s);
            }
        }
        for (uint32_t r = 0; r < m; ++r)
            for (uint32_t l = 0; l < stride; ++l)
                table[size_t(r) * stride + l] = (r * 7 + l * 3 + 1) % page_count;
    }

    View view() const {
        View v{};
        v.q = q.data();
        v.keys = use_pages ? nullptr : keys.data();
        v.weights = weights.data();
        v.lengths = lengths.data();
        v.m = m;
        v.n = n;
        if (use_pages) {
            v.pages.data = pages_data.data();
            v.pages.table = table.data();
            v.pages.table_stride = stride;
            v.pages.page_count = page_count;
            v.pages.source = source;
            v.pages_bytes = pages_data.size();
            v.table_words = table.size();
        }
        v.q_bytes = q.size();
        v.keys_bytes = keys.size();
        v.weights_count = weights.size();
        v.lengths_count = lengths.size();
        return v;
    }
};

template <bool Fused, bool Emit>
uint64_t compare_grid(const View& v, bool& ok, std::string& why) {
    const unsigned gx = (v.n + kKeyTile - 1) / kKeyTile;
    const unsigned gy = (v.m + kRowTile - 1) / kRowTile;
    uint64_t values = 0;
    for (unsigned by = 0; by < gy && ok; ++by) {
        for (unsigned bx = 0; bx < gx && ok; ++bx) {
            const CompareResult r = compare_block<Fused, Emit>(v, bx, by);
            values += r.values;
            if (!r.ok) {
                ok = false;
                why = "block bx=" + std::to_string(bx) + " by=" + std::to_string(by) + ": " +
                      r.why;
            }
        }
    }
    return values;
}

void test_fold_exhaustive() {
    section("exhaustive 0.25f fold");
    const FoldStats st = exhaustive_fold(524288);
    check(st.ok, "exhaustive fold mismatch scale=" + std::to_string(st.first_scale) +
                     " d=" + std::to_string(st.first_d) + " legacy=0x" +
                     std::to_string(st.legacy_bits) + " folded=0x" +
                     std::to_string(st.folded_bits));
    check(st.checked == 256ull * 1048577ull, "exhaustive fold count");
    std::printf("FOLD scale_codes=256 d_range=[-524288,524288] checked=%llu ok=%d\n",
                static_cast<unsigned long long>(st.checked), st.ok ? 1 : 0);
}

void test_adversarial_fold() {
    section("adversarial fold/overflow");
    const int32_t d = 2;
    const float qs = scale(254);
    const float ks = scale(10);
    const float fd = static_cast<float>(d);
    const float legacy = fmul(fmul(fmul(fd, 0.25f), qs), ks);
    const float folded = fmul(fmul(fd, fmul(qs, 0.25f)), ks);
    check(bits(legacy) == bits(512.0f), "adversarial legacy equals 512.0f");
    check(bits(folded) == bits(legacy), "adversarial folded bit-equals legacy");
    // Forbidden fold into ks: (2 * 2^127) overflows to +Inf before * 2^-119.
    const float into_ks = fmul(fmul(fd, qs), fmul(ks, 0.25f));
    check(bits(into_ks) == 0x7f800000u, "forbidden fold into ks overflows to +Inf");
    // Forbidden pre-multiply qs*ks: d=0 with qs=ks=scale(254) -> 0 * Inf = NaN.
    const float qs_max = scale(254), ks_max = scale(254);
    const float legacy_zero = fmul(fmul(fmul(0.0f, 0.25f), qs_max), ks_max);
    const float pre_zero = fmul(0.0f, fmul(qs_max, ks_max));
    check(bits(legacy_zero) == 0x00000000u, "d=0 legacy stays +0");
    check(bits(pre_zero) == 0x7fc00000u || std::isnan(pre_zero),
          "forbidden pre-multiply turns 0 into NaN");
    check(std::isinf(fmul(qs_max, ks_max)), "qs_max*ks_max overflows");
    // Direct score_row check with d=2 for one head, s=512 finite.
    int8_t qexp[32][128]{};
    int8_t kexp[64][128]{};
    float qs_arr[32][4]{};
    float ks_arr[64][4]{};
    float w[32]{};
    qexp[0][0] = 1;
    kexp[0][0] = 2;
    qs_arr[0][0] = qs;
    ks_arr[0][0] = ks;
    w[0] = 1.0f;
    float p0_legacy[64], p1_legacy[64], p0_folded[64], p1_folded[64];
    bool inv_legacy[64], inv_folded[64];
    score_row<false, true>(qexp, qs_arr, w, kexp, ks_arr, p0_legacy, p1_legacy, inv_legacy);
    float qs_folded[32][4]{};
    qs_folded[0][0] = fmul(qs, 0.25f);
    score_row<true, true>(qexp, qs_folded, w, kexp, ks_arr, p0_folded, p1_folded, inv_folded);
    check(bits(p0_legacy[0]) == bits(512.0f), "score_row legacy d=2 yields 512");
    check(bits(p0_folded[0]) == bits(p0_legacy[0]), "score_row folded d=2 equals legacy");
    check(bits(p1_legacy[0]) == 0 && bits(p1_folded[0]) == 0, "group1 zero");
    check(!inv_legacy[0] && !inv_folded[0], "adversarial finite not invalid");
    std::printf("ADVERSARIAL d=2 legacy=0x%08x folded=0x%08x into_ks=0x%08x pre_zero=0x%08x\n",
                bits(legacy), bits(folded), bits(into_ks), bits(pre_zero));
}

void test_layout() {
    section("thread/layout invariants");
    const LayoutCheck lc = verify_layout();
    check(lc.ok, "layout: " + lc.why);
    check(lc.checks > 0, "layout checks ran");
    std::printf("LAYOUT checks=%llu ok=%d\n", static_cast<unsigned long long>(lc.checks),
                lc.ok ? 1 : 0);
}

void test_small_valid() {
    section("small valid partial rows/tile");
    Fixture f(17, 131, false);
    f.fill_flat(0x1111u, kScalesModerate);
    for (uint32_t r = 0; r < f.m; ++r) f.lengths[r] = f.n;
    bool ok = true;
    std::string why;
    uint64_t values = 0;
    values += compare_grid<true, true>(f.view(), ok, why);
    check(ok, "small valid fused: " + why);
    uint64_t values2 = 0;
    bool ok2 = true;
    std::string why2;
    values2 += compare_grid<false, true>(f.view(), ok2, why2);
    check(ok2, "small valid non-fused: " + why2);
    // Also exercise the tiny subnormal scale codes with a smaller row tile.
    Fixture g(11, 129, false);
    g.fill_flat(0x2222u, kScalesTiny);
    for (uint32_t r = 0; r < g.m; ++r) g.lengths[r] = g.n;
    bool ok3 = true;
    std::string why3;
    uint64_t values3 = compare_grid<true, true>(g.view(), ok3, why3);
    check(ok3, "tiny-scale m=11 partial rows: " + why3);
    std::printf("SMALL_VALID values_fused=%llu values_nonfused=%llu values_m11=%llu\n",
                static_cast<unsigned long long>(values),
                static_cast<unsigned long long>(values2),
                static_cast<unsigned long long>(values3));
}

void test_ragged_null_base() {
    section("ragged lengths and !base[r]");
    Fixture f(16, 257, false);
    f.fill_flat(0x3333u, kScalesModerate);
    const uint32_t lens[16] = {257, 0,   1,   63,  64,  65,  128, 192,
                               193, 255, 256, 257, 129, 130, 200, 5};
    for (uint32_t r = 0; r < 16; ++r) f.lengths[r] = lens[r];
    bool ok = true;
    std::string why;
    const uint64_t values = compare_grid<true, true>(f.view(), ok, why);
    check(ok, "ragged compare: " + why);
    // Explicit v2 checks on tile start=128 (bx=2).
    const View v = f.view();
    const BlockResult r = emulate_v2<true, true>(v, 2, 0);
    check(!r.oob, "ragged v2 no oob");
    check(r.err == kErrOk, "ragged v2 err ok");
    const unsigned start = 128;
    // Row 1 has len=0 -> inactive at every tile; all logits -INF, maxima 0.
    bool null_ok = true;
    for (unsigned p = 0; p < 64; ++p) {
        if (!r.logits_written[1][p]) null_ok = false;
        if (r.logits[1][p] != 0xff800000u) null_ok = false;
    }
    for (unsigned b = 0; b < kBlocksPerTile; ++b) {
        if (!r.maxima_written[1][b]) null_ok = false;
        if (r.maxima[1][b] != 0u) null_ok = false;
    }
    check(null_ok, "null row emits -INF logits and 0 maxima");
    // Row 12 has len=129 -> only col 0 valid in tile start=128; last block 16 pinned.
    check(r.maxima_written[12][0] && r.maxima[12][0] == UINT32_MAX,
          "pinned last block when only col0 valid");
    bool tail_ok = true;
    for (unsigned p = 1; p < 64; ++p)
        if (r.logits[12][p] != 0xff800000u) tail_ok = false;
    for (unsigned b = 1; b < kBlocksPerTile; ++b)
        if (r.maxima[12][b] != 0u) tail_ok = false;
    check(tail_ok, "row len=129 tail beyond len emits -INF/0");
    // Row 7 has len=192 -> full 64-key tile; its last block (global 23) pinned.
    check(r.maxima_written[7][7] && r.maxima[7][7] == UINT32_MAX,
          "row len=192 last tile block7 pinned");
    // All rows with length >0: every block matching (len-1)/8 is pinned.
    bool pin_ok = true;
    for (unsigned row = 0; row < 16; ++row) {
        const uint32_t len = std::min(f.lengths[row], f.n);
        if (!len) continue;
        const unsigned blk_global = start / 8 + 7;
        if (blk_global == (len - 1) / 8 && r.maxima[row][7] != UINT32_MAX) pin_ok = false;
    }
    check(pin_ok, "pinned block rule across rows");
    std::printf("RAGGED values=%llu err=%u\n",
                static_cast<unsigned long long>(values), r.err);
}

void test_partial_tail_409647() {
    section("partial last 64-key tile L=409647");
    Fixture f(16, 409647, false);
    f.fill_flat(0x4444u, kScalesModerate);
    for (uint32_t r = 0; r < f.m; ++r) f.lengths[r] = f.n;
    const View v = f.view();
    const unsigned gx = (f.n + 63) / 64;
    const unsigned bx = gx - 1; // 6400, start=409600, count=47
    check(bx == 6400 && bx * 64 == 409600, "tail tile index");
    for (bool fused : {true, false}) {
        const CompareResult cr = fused ? compare_block<true, true>(v, bx, 0)
                                       : compare_block<false, true>(v, bx, 0);
        check(cr.ok,
              std::string("tail compare fused=") + (fused ? "1" : "0") + ": " + cr.why);
    }
    const BlockResult r = emulate_v2<true, true>(v, bx, 0);
    check(!r.oob, "tail no oob key read");
    check(r.err == kErrOk, "tail err ok");
    const unsigned valid_cols = 47;
    bool mask_ok = true;
    for (unsigned row = 0; row < 16; ++row) {
        for (unsigned p = 0; p < 64; ++p)
            if ((r.logits_written[row][p] != 0) != (p < valid_cols)) mask_ok = false;
        for (unsigned b = 0; b < kBlocksPerTile; ++b)
            if ((r.maxima_written[row][b] != 0) != (b < 6)) mask_ok = false;
    }
    check(mask_ok, "tail writes only 47 logits and 6 maxima blocks");
    bool maxima_ok = true;
    for (unsigned row = 0; row < 16; ++row) {
        for (unsigned b = 0; b < 6; ++b) {
            uint32_t high = 0;
            for (unsigned j = 0; j < 8; ++j) {
                const uint32_t w = (b * 8 + j < valid_cols) ? r.logits[row][b * 8 + j]
                                                             : 0xff800000u;
                high = std::max(high, score_key(from_bits(w)));
            }
            const uint32_t block = (bx * 64 + b * 8) / 8;
            const uint32_t want = emitted_key(high, block, f.n);
            if (r.maxima[row][b] != want) maxima_ok = false;
            if (b == 5 && r.maxima[row][b] != UINT32_MAX) maxima_ok = false;
        }
    }
    check(maxima_ok, "tail maxima match emitted_key and pinned block");
    std::printf("TAIL n=%u bx=%u valid_cols=%u err=%u ok=%d\n", f.n, bx, valid_cols, r.err,
                maxima_ok ? 1 : 0);
}

void test_nan_inf_overflow() {
    section("NaN/+inf/-inf/overflow");
    auto base_fixture = [](uint64_t seed) {
        Fixture f(16, 67, false);
        f.fill_flat(seed, kScalesModerate);
        for (uint32_t r = 0; r < f.m; ++r) f.lengths[r] = f.n;
        return f;
    };
    auto check_fixture = [&](Fixture& f, bool expect_nonfinite, const char* name) {
        bool ok = true;
        std::string why;
        const uint64_t values = compare_grid<true, true>(f.view(), ok, why);
        check(ok, std::string(name) + " compare: " + why);
        const BlockResult r = emulate_v2<true, true>(f.view(), 0, 0);
        check(r.err == (expect_nonfinite ? kErrNonfinite : kErrOk),
              std::string(name) + " err=" + std::to_string(r.err));
        std::printf("EDGE %-24s values=%llu err=%u\n", name,
                    static_cast<unsigned long long>(values), r.err);
    };
    {
        Fixture f = base_fixture(0x5101u);
        f.q[(0 * 32 + 3) * kKeyBytes + 64] = 255; // reachable q NaN scale
        check_fixture(f, true, "q_scale_255");
    }
    {
        Fixture f = base_fixture(0x5102u);
        f.keys[size_t(5) * kKeyBytes + 64] = 255; // reachable key NaN scale
        check_fixture(f, true, "k_scale_255_reachable");
    }
    {
        Fixture f = base_fixture(0x5103u);
        for (uint32_t r = 0; r < f.m; ++r) f.lengths[r] = 10;
        f.keys[size_t(20) * kKeyBytes + 64] = 255; // beyond row length -> ignored
        check_fixture(f, false, "k_scale_255_beyond_len");
        const BlockResult r = emulate_v2<true, true>(f.view(), 0, 0);
        bool inf_ok = true;
        for (unsigned row = 0; row < 16; ++row)
            for (unsigned p = 10; p < 64; ++p)
                if (r.logits[row][p] != 0xff800000u) inf_ok = false;
        check(inf_ok, "logits beyond len are -INF bits");
    }
    {
        Fixture f = base_fixture(0x5104u);
        // q and k scale 254 -> product overflow to +Inf.
        for (uint32_t r = 0; r < f.m; ++r)
            for (uint32_t h = 0; h < 32; ++h)
                for (uint32_t b = 0; b < 4; ++b)
                    f.q[(size_t(r) * 32 + h) * kKeyBytes + 64 + b] = 254;
        for (uint32_t k = 0; k < f.n; ++k)
            for (uint32_t b = 0; b < 4; ++b) f.keys[size_t(k) * kKeyBytes + 64 + b] = 254;
        check_fixture(f, true, "sum_pos_inf_overflow");
    }
    {
        Fixture f = base_fixture(0x5105u);
        f.weights[0] = INFINITY;
        check_fixture(f, true, "weight_pos_inf");
    }
    {
        Fixture f = base_fixture(0x5106u);
        f.weights[0] = -INFINITY;
        f.weights[3] = NAN;
        check_fixture(f, true, "weight_neg_inf_and_nan");
    }
}

void test_pages() {
    section("pages and locate failure");
    const uint32_t sources[4] = {kSource2, kSource8, kSource14, kSource20};
    for (uint32_t src : sources) {
        Fixture f(16, 67, true, src);
        f.fill_paged(0x6000u + src, kScalesModerate);
        for (uint32_t r = 0; r < f.m; ++r) f.lengths[r] = f.n;
        bool ok = true;
        std::string why;
        const uint64_t values = compare_grid<true, true>(f.view(), ok, why);
        check(ok, "pages src=" + std::to_string(src) + ": " + why);
        if (src == kSource20) {
            bool ok2 = true;
            std::string why2;
            compare_grid<false, true>(f.view(), ok2, why2);
            check(ok2, "pages non-fused: " + why2);
        }
        std::printf("PAGES src=%u values=%llu ok=%d\n", src,
                    static_cast<unsigned long long>(values), ok ? 1 : 0);
    }
    // Locate failure on the last block must still emit -INF and pinned maxima.
    Fixture f(16, 129, true, kSource20);
    f.fill_paged(0x7000u, kScalesModerate);
    for (uint32_t r = 0; r < f.m; ++r) f.lengths[r] = f.n;
    f.table[0 * f.stride + 1] = UINT32_MAX; // row0, pos=128 -> locate fails
    const CompareResult cr = compare_block<true, true>(f.view(), 2, 0);
    check(cr.ok, "locate fail compare: " + cr.why);
    const BlockResult r = emulate_v2<true, true>(f.view(), 2, 0);
    check(r.err == kErrInvalid, "locate fail err invalid");
    check(r.maxima_written[0][0] && r.maxima[0][0] == UINT32_MAX,
          "locate fail pinned last block emits UINT32_MAX");
    check(r.logits_written[0][0] && r.logits[0][0] == 0xff800000u,
          "locate fail logit -INF");
    bool only_first = true;
    for (unsigned b = 1; b < kBlocksPerTile; ++b)
        if (r.maxima_written[0][b]) only_first = false;
    for (unsigned p = 1; p < 64; ++p)
        if (r.logits_written[0][p]) only_first = false;
    check(only_first, "locate fail writes only the single tail column/block");
    std::printf("PAGES locate_fail err=%u\n", r.err);
}

void test_ties_and_score_key() {
    section("maxima ties and score_key");
    check(score_key(0.0f) == 0x80000000u && score_key(-0.0f) == 0x80000000u,
          "score_key canonicalizes zeros");
    check(score_key(-INFINITY) == 0, "score_key(-inf)=0");
    check(score_key(INFINITY) == UINT32_MAX && score_key(NAN) == UINT32_MAX,
          "score_key(+inf/nan)=max");
    check(emitted_key(0x12345678u, 5, 64) == 0x12345678u, "emitted_key unpinned");
    check(emitted_key(0x12345678u, 7, 64) == UINT32_MAX, "emitted_key pinned");
    check(emitted_key(0x12345678u, 5, 47) == UINT32_MAX, "emitted_key pinned 47");
    check(emitted_key(0u, 0, 0) == 0u, "emitted_key len=0 -> 0");
    Fixture f(16, 131, false);
    f.fill_flat(0x7777u, kScalesModerate);
    for (uint32_t r = 0; r < f.m; ++r) f.lengths[r] = f.n;
    // Identical key row everywhere => every position has the same score.
    for (uint32_t k = 1; k < f.n; ++k)
        std::memcpy(f.keys.data() + size_t(k) * kKeyBytes, f.keys.data(), kKeyBytes);
    bool ok = true;
    std::string why;
    const uint64_t values = compare_grid<true, true>(f.view(), ok, why);
    check(ok, "ties compare: " + why);
    const View v = f.view();
    const BlockResult r0 = emulate_v2<true, true>(v, 0, 0);
    const BlockResult r2 = emulate_v2<true, true>(v, 2, 0);
    check(r0.err == kErrOk && r2.err == kErrOk, "ties err ok");
    bool tie_ok = true;
    for (unsigned row = 0; row < 16; ++row) {
        for (unsigned p = 1; p < 64; ++p)
            if (r0.logits[row][p] != r0.logits[row][0]) tie_ok = false;
        const uint32_t high = score_key(from_bits(r0.logits[row][0]));
        for (unsigned b = 0; b < kBlocksPerTile; ++b)
            if (r0.maxima[row][b] != high) tie_ok = false;
        // Last tile has width 131 -> cols 0..2 valid; block 16 pinned.
        if (r2.maxima[row][0] != UINT32_MAX) tie_ok = false;
        for (unsigned b = 1; b < kBlocksPerTile; ++b)
            if (r2.maxima_written[row][b]) tie_ok = false;
    }
    check(tie_ok, "tied logits emit identical tie maxima and pinned last block");
    std::printf("TIES values=%llu\n", static_cast<unsigned long long>(values));
}

void test_emit_false() {
    section("Emit=false variant");
    Fixture f(16, 67, false);
    f.fill_flat(0x8800u, kScalesModerate);
    const uint32_t lens[16] = {67, 0, 1, 64, 65, 32, 66, 10,
                               20, 40, 50, 60, 63, 64, 67, 7};
    for (uint32_t r = 0; r < 16; ++r) f.lengths[r] = lens[r];
    bool ok = true;
    std::string why;
    const uint64_t values = compare_grid<true, false>(f.view(), ok, why);
    check(ok, "emit=false compare: " + why);
    const BlockResult r = emulate_v2<true, false>(f.view(), 0, 0);
    bool none = true;
    for (unsigned row = 0; row < 16; ++row)
        for (unsigned b = 0; b < kBlocksPerTile; ++b)
            if (r.maxima_written[row][b]) none = false;
    check(none, "emit=false never writes maxima");
    std::printf("EMIT_FALSE values=%llu\n", static_cast<unsigned long long>(values));
}

struct TrackedHost {
    static inline int ctor_calls = 0;
    static inline int dtor_calls = 0;
    static inline int throw_countdown = 0;
    static inline size_t* cur_ptr = nullptr;
    static inline size_t cur_at_ctor = SIZE_MAX;
    uint32_t value = 0;
    TrackedHost() {
        if (throw_countdown > 0 && --throw_countdown == 0)
            throw std::runtime_error("ctor boom");
        ++ctor_calls;
        if (cur_ptr) cur_at_ctor = *cur_ptr;
    }
    ~TrackedHost() { ++dtor_calls; }
};

void test_host_budget_and_precheck() {
    section("host budget precheck and HostBuf charge order");
    const ib::ShapePeaks worst = ib::shape_peaks(64, 409647, 64);
    check(worst.upload_fixture == size_t(56007672), "worst upload_fixture");
    check(worst.parity_after_release == size_t(176525508), "worst parity_after_release");
    check(worst.timing_upload == size_t(123116540), "worst timing_upload");
    check(worst.timing_after_release == size_t(213091208), "worst timing_after_release");
    size_t plan = 0;
    check(ib::precheck_shape(64, 409647, 64, plan) && plan == size_t(213091208),
          "worst default shape peak");
    const unsigned ms[3] = {16, 32, 64};
    const unsigned ns[5] = {65536, 131072, 262144, 409600, 409647};
    size_t max_plan = 0;
    int passed = 0;
    for (unsigned m : ms)
        for (unsigned n : ns) {
            size_t p = 0;
            if (ib::precheck_shape(m, n, 64, p)) {
                ++passed;
                if (p > max_plan) max_plan = p;
            }
        }
    check(passed == 15, "all 15 default shapes pass precheck");
    check(max_plan == size_t(213091208), "largest default peak is 213091208");
    check(ib::precheck_shape(64, 409647, 0, plan) && plan == size_t(176525508),
          "flush-mb 0 peak (parity dominates)");

    const ib::ShapePeaks bad = ib::shape_peaks(54500, 1, 64);
    check(bad.upload_fixture == size_t(251790136), "m54500 upload_fixture");
    check(!ib::precheck_shape(54500, 1, 64, plan), "m54500 n1 rejected");
    check(plan == size_t(318899004), "m54500 n1 peak");
    ib::Options bad_opts;
    bad_opts.ms = {54500};
    bad_opts.ns = {1};
    unsigned bad_m = 0, bad_n = 0;
    size_t bad_peak = 0;
    hip_mock::reset();
    ib::MemTracker tr;
    check(!ib::validate_requested_shapes(bad_opts, bad_m, bad_n, bad_peak),
          "requested shape validation rejects before run");
    check(bad_m == 54500 && bad_n == 1 && bad_peak == size_t(318899004),
          "requested shape reports failing shape/peak");
    check(tr.cur == 0 && tr.peak == 0 && !tr.overflow, "zero tracker bytes on early reject");
    check(hip_mock::alloc_calls == 0, "zero HIP allocations on early reject");

    check(!ib::fits_budget_peak(251658240), "exact 251658240 rejected");
    check(ib::fits_budget_peak(251658239), "251658239 accepted");
    check(!ib::precheck_shape(94, 444746, 0, plan) && plan == size_t(251658240),
          "real shape at exact limit rejected");
    check(ib::precheck_shape(40956, 840, 2, plan) && plan == size_t(251658236),
          "real shape at limit-4 accepted");

    TrackedHost::cur_ptr = nullptr;
    {
        ib::MemTracker m;
        check(m.add(ib::kMemLimit - 64), "charge near limit");
        const size_t before = m.cur;
        TrackedHost::ctor_calls = 0;
        TrackedHost::dtor_calls = 0;
        TrackedHost::throw_countdown = 0;
        TrackedHost::cur_ptr = &m.cur;
        ib::HostBuf<TrackedHost> hb;
        check(!hb.alloc(m, 16), "HostBuf rejects current+bytes == limit");
        check(TrackedHost::ctor_calls == 0, "no ctor before budget reject");
        check(m.cur == before && m.overflow, "tracker unchanged + overflow on reject");
        check(hb.size() == 0 && hb.bytes == 0 && hb.ptr() == nullptr && hb.tracker == nullptr,
              "HostBuf stays empty on reject");
    }
    {
        ib::MemTracker m;
        check(m.add(ib::kMemLimit - 65), "charge limit-65");
        TrackedHost::ctor_calls = 0;
        TrackedHost::dtor_calls = 0;
        TrackedHost::throw_countdown = 0;
        TrackedHost::cur_ptr = &m.cur;
        ib::HostBuf<TrackedHost> hb;
        check(hb.alloc(m, 16), "HostBuf fits at limit-1");
        check(TrackedHost::ctor_calls == 16, "all 16 elements constructed");
        check(TrackedHost::cur_at_ctor == ib::kMemLimit - 1, "budget charged before ctor");
        check(m.cur == ib::kMemLimit - 1, "tracker holds exact payload");
        check(hb.size() == 16 && hb.bytes == 64 && hb.ptr() != nullptr && hb[0].value == 0,
              "exact size/zero-init HostBuf");
        hb.release();
        check(m.cur == ib::kMemLimit - 65, "release restores tracker");
        check(hb.ptr() == nullptr && hb.size() == 0, "release clears storage");
        check(hb.alloc(m, 16), "realloc after release");
        hb.release();
    }
    {
        ib::MemTracker m;
        TrackedHost::ctor_calls = 0;
        TrackedHost::dtor_calls = 0;
        TrackedHost::throw_countdown = 3;
        TrackedHost::cur_ptr = &m.cur;
        ib::HostBuf<TrackedHost> hb;
        check(!hb.alloc(m, 10), "HostBuf reports ctor throw");
        check(m.cur == 0 && !m.overflow, "charge rolled back on throw");
        check(TrackedHost::ctor_calls == 2 && TrackedHost::dtor_calls == 2,
              "partial elements destroyed on throw");
        check(hb.size() == 0 && hb.bytes == 0 && hb.ptr() == nullptr && hb.tracker == nullptr,
              "HostBuf empty after throw");
        TrackedHost::throw_countdown = 0;
        check(hb.alloc(m, 4) && m.cur == 16, "alloc works after rollback");
        hb.release();
        check(m.cur == 0, "clean rollback release");
    }
    TrackedHost::cur_ptr = nullptr;
    {
        ib::MemTracker m;
        ib::HostBuf<uint32_t> h;
        check(h.alloc(m, 1000), "HostBuf uint32 alloc");
        check(h.size() == 1000 && h.bytes == 4000 && h[999] == 0u, "exact uint32 capacity");
        h.release();
        check(m.cur == 0, "uint32 release");
        check(h.alloc(m, 0), "zero-count HostBuf alloc");
        check(h.size() == 0 && h.bytes == 0 && m.cur == 0 && h.ptr() == nullptr,
              "zero-count HostBuf no charge");
        h.release();
    }
    std::printf("HOST_BUDGET worst=213091208 m54500=318899004 eq=251658240 ok\n");
}

void test_distinct_poison_missing_store() {
    section("distinct A/B poison catches shared missing store");
    check(ib::kPoisonA == 0xA5 && ib::kPoisonB == 0x5A && ib::kPoisonA != ib::kPoisonB,
          "distinct poison bytes");
    check(ib::poison_word(ib::kPoisonA) == 0xA5A5A5A5u, "A poison word");
    check(ib::poison_word(ib::kPoisonB) == 0x5A5A5A5Au, "B poison word");
    const size_t words = 4096 + 16;
    const size_t missing = 37;
    const uint32_t kOut = 0x3f800000u;
    std::vector<uint32_t> a(words), b(words);
    ib::poison_fill(a.data(), words, ib::kPoisonA);
    ib::poison_fill(b.data(), words, ib::kPoisonB);
    for (size_t i = 0; i < words; ++i) {
        if (i == missing) continue;
        a[i] = kOut;
        b[i] = kOut;
    }
    check(!ib::parity_words_match(a.data(), b.data(), words),
          "distinct poison catches shared missing store");
    size_t first_mismatch = words;
    for (size_t i = 0; i < words; ++i)
        if (a[i] != b[i]) {
            first_mismatch = i;
            break;
        }
    check(first_mismatch == missing, "mismatch localized to missing store");
    check(a[missing] == 0xA5A5A5A5u && b[missing] == 0x5A5A5A5Au,
          "missing word keeps distinct poison");
    std::vector<uint32_t> c(words), d(words);
    ib::poison_fill(c.data(), words, ib::kPoisonA);
    ib::poison_fill(d.data(), words, ib::kPoisonA);
    for (size_t i = 0; i < words; ++i)
        if (i != missing) c[i] = d[i] = kOut;
    check(ib::parity_words_match(c.data(), d.data(), words),
          "control: common poison would miss shared store");
    a[missing] = b[missing] = kOut;
    check(ib::parity_words_match(a.data(), b.data(), words), "complete writes match");
    std::printf("POISON A=0xA5A5A5A5 B=0x5A5A5A5A missing_idx=%zu caught=1\n", first_mismatch);
}

void test_strict_cli_grammar() {
    section("strict unsigned decimal CLI grammar");
    auto u32_ok = [](const char* s, unsigned max_value, unsigned want) {
        unsigned v = 12345;
        return ib::parse_u32(s, v, max_value) && v == want;
    };
    auto u32_bad = [](const char* s, unsigned max_value) {
        unsigned v = 12345;
        return !ib::parse_u32(s, v, max_value);
    };
    check(u32_ok("0", 100, 0), "parse 0");
    check(u32_ok("1", 100, 1), "parse 1");
    check(u32_ok("0064", 100, 64), "parse leading zeros");
    check(u32_ok("65535", 65535, 65535), "parse max");
    check(u32_bad("65536", 65535), "reject above max");
    const char* bad_u32[] = {"",      " ",        " 1",     "1 ",      "+1",
                             "-1",    "-0",       "10x",    "x10",     "1.0",
                             "0x10",  "1e2",      "4294967296", "18446744073709551616",
                             "99999999999999999999999999999999999999"};
    for (const char* s : bad_u32) check(u32_bad(s, 65535), std::string("reject u32: ") + s);

    std::vector<unsigned> out;
    check(ib::parse_list("16,32,64", out, 65535) &&
              out == std::vector<unsigned>{16, 32, 64},
          "parse list");
    check(ib::parse_list("1", out, 65535) && out == std::vector<unsigned>{1},
          "parse single list");
    const char* bad_lists[] = {"",       ",",    "1,",   ",1",    "1,,2",   " 1",
                               "1, 2",   "+1",   "-1",   "10x",   "0",      "1,0",
                               "65536",  "1,2,0", "18446744073709551616"};
    for (const char* s : bad_lists) {
        check(!ib::parse_list(s, out, 65535), std::string("reject list: ") + s);
        check(out.empty(), std::string("list cleared on reject: ") + s);
    }

    auto run_opts = [](std::initializer_list<const char*> args, ib::Options& opts) {
        std::vector<std::string> storage;
        storage.push_back("bench");
        for (const char* s : args) storage.push_back(s);
        std::vector<char*> argv;
        for (std::string& s : storage) argv.push_back(s.data());
        return ib::parse_options(static_cast<int>(argv.size()), argv.data(), opts);
    };
    ib::Options opts;
    check(opts.ms == std::vector<unsigned>{16, 32, 64}, "default ms");
    check(opts.ns == std::vector<unsigned>{65536, 131072, 262144, 409600, 409647},
          "default ns");
    check(opts.reps == 10 && opts.warmup == 2 && opts.flush_mb == 64, "default scalar options");
    check(run_opts({"--m", "17,32", "--n", "131,4096", "--reps", "1", "--warmup", "0",
                    "--flush-mb", "0"},
                   opts),
          "valid CLI with zero warmup/flush");
    check(opts.ms == std::vector<unsigned>{17, 32} &&
              opts.ns == std::vector<unsigned>{131, 4096} && opts.reps == 1 &&
              opts.warmup == 0 && opts.flush_mb == 0,
          "valid CLI values");
    check(run_opts({"--flush-mb", "256"}, opts) && opts.flush_mb == 256, "flush cap 256");
    check(run_opts({"--flush-mb", "257"}, opts) && opts.flush_mb == 256, "flush capped 257");
    check(run_opts({"--m", "16", "--m", "32"}, opts) &&
              opts.ms == std::vector<unsigned>{32},
          "duplicate option last wins");
    struct BadCase {
        std::initializer_list<const char*> args;
        const char* name;
    };
    const BadCase bad_opts[] = {
        {{"--m", " 1"}, "leading space"},
        {{"--m", "+1"}, "plus sign"},
        {{"--m", "-1"}, "minus sign"},
        {{"--n", "10x"}, "trailing junk"},
        {{"--reps", "0"}, "reps zero"},
        {{"--reps", "+2"}, "reps plus"},
        {{"--warmup", "-1"}, "warmup minus"},
        {{"--warmup", "10001"}, "warmup over max"},
        {{"--flush-mb", "1000001"}, "flush over max"},
        {{"--flush-mb", " 1"}, "flush space"},
        {{"--m", "65536"}, "m over max"},
        {{"--n", "1048577"}, "n over max"},
        {{"--m", ""}, "empty m"},
        {{"--m"}, "missing value"},
        {{"--bogus", "1"}, "unknown option"},
        {{"--reps", "999999999999999999999999"}, "overflow"},
    };
    for (const BadCase& bc : bad_opts)
        check(!run_opts(bc.args, opts), std::string("reject option: ") + bc.name);
    std::printf("CLI_STRICT parse_u32=ok parse_list=ok parse_options=ok\n");
}

void test_unsliced_grid_math() {
    section("unsliced grid.y > 1 math and row coverage");
    const ib::Grid g17 = ib::tile_grid(17, 131);
    check(g17.x == 3 && g17.y == 2, "tile_grid(17,131)");
    check(g17.x * 64 >= 131 && (g17.x - 1) * 64 < 131, "grid.x covers n=131");
    const ib::Grid g32 = ib::tile_grid(32, 4096);
    check(g32.x == 64 && g32.y == 2, "tile_grid(32,4096)");
    const ib::Grid g64 = ib::tile_grid(64, 409647);
    check(g64.x == 6401 && g64.y == 4, "tile_grid(64,409647)");
    const ib::Grid g1 = ib::tile_grid(16, 67);
    check(g1.x == 2 && g1.y == 1, "tile_grid(16,67)");
    const ib::RowBlock r0 = ib::row_block(0, 17);
    const ib::RowBlock r1 = ib::row_block(1, 17);
    const ib::RowBlock r2 = ib::row_block(2, 17);
    check(r0.first == 0 && r0.rows == 16, "m17 block0 rows16");
    check(r1.first == 16 && r1.rows == 1, "m17 block1 rows1");
    check(r2.first == 32 && r2.rows == 0, "m17 block2 rows0");
    const ib::RowBlock s0 = ib::row_block(0, 32);
    const ib::RowBlock s1 = ib::row_block(1, 32);
    check(s0.first == 0 && s0.rows == 16 && s1.first == 16 && s1.rows == 16,
          "m32 both blocks rows16");
    check(sizeof(ib::kUnslicedShapes) / sizeof(ib::kUnslicedShapes[0]) == 2,
          "two unsliced GPU shapes");
    bool shapes_ok = true;
    for (const ib::ShapeCase& sc : ib::kUnslicedShapes) {
        if (ib::tile_grid(sc.m, sc.n).y < 2) shapes_ok = false;
    }
    check(shapes_ok, "all unsliced shapes have grid.y >= 2");
    // Host simulation of full m=17 readback: block y=0 writes rows 0..15,
    // block y=1 writes row 16; a missing store in row 16 is caught by poison.
    const unsigned m = 17, n = 131;
    const size_t words = size_t(m) * n;
    std::vector<uint32_t> a(words), b(words);
    ib::poison_fill(a.data(), words, ib::kPoisonA);
    ib::poison_fill(b.data(), words, ib::kPoisonB);
    for (unsigned by = 0; by < 2; ++by) {
        const ib::RowBlock rb = ib::row_block(by, m);
        for (unsigned r = 0; r < rb.rows; ++r) {
            const unsigned row = rb.first + r;
            for (unsigned c = 0; c < n; ++c) {
                if (row == 16) continue; // both arms miss row 16
                const uint32_t v = 0x40000000u + row * 1024u + c;
                a[size_t(row) * n + c] = v;
                b[size_t(row) * n + c] = v;
            }
        }
    }
    check(!ib::parity_words_match(a.data(), b.data(), words),
          "unsliced m17 catches missing blockIdx.y=1 row");
    size_t first = words;
    for (size_t i = 0; i < words; ++i)
        if (a[i] != b[i]) {
            first = i;
            break;
        }
    check(first >= size_t(16) * n && first < size_t(17) * n,
          "mismatch lies in blockIdx.y=1 row 16");
    for (unsigned c = 0; c < n; ++c) {
        const uint32_t v = 0x40000000u + 16 * 1024u + c;
        a[size_t(16) * n + c] = v;
        b[size_t(16) * n + c] = v;
    }
    check(ib::parity_words_match(a.data(), b.data(), words), "full m17 writes match");
    std::printf("UNSLICED grid17=(%u,%u) grid32=(%u,%u) missing_row_caught=1\n", g17.x, g17.y,
                g32.x, g32.y);
}

void test_cleanup_sticky_gate() {
    section("HIP cleanup errors sticky gate");
    hip_mock::reset();
    ib::reset_hip_cleanup_errors();
    check(ib::hip_cleanup_errors() == 0, "cleanup count starts 0");
    check(ib::final_pass(true, true), "final_pass clean true/true");
    check(!ib::final_pass(false, true) && !ib::final_pass(true, false),
          "final_pass rejects budget/speed fail");
    {
        ib::MemTracker tr;
        ib::DevBuf<uint32_t> db;
        check(db.alloc(tr, 8), "DevBuf alloc");
        check(tr.cur == 32, "DevBuf tracked 32");
        hip_mock::fail_free = 1;
        db.release();
        check(ib::hip_cleanup_errors() == 1, "hipFree failure recorded");
        check(db.p == nullptr && tr.cur == 0, "release clears state despite hipFree fail");
        db.release();
        check(ib::hip_cleanup_errors() == 1, "second release no double count");
        hip_mock::fail_free = 0;
    }
    check(!ib::final_pass(true, true), "cleanup failure fails final_pass");
    ib::reset_hip_cleanup_errors();
    check(ib::hip_cleanup_errors() == 0, "cleanup reset");
    {
        ib::EventGuard ev;
        check(ev.create(), "EventGuard create");
        hip_mock::fail_event_destroy = 1;
        ev.release();
        check(ib::hip_cleanup_errors() == 1, "hipEventDestroy failure recorded");
        check(ev.ev == nullptr, "event cleared after failure");
        ev.release();
        check(ib::hip_cleanup_errors() == 1, "event release idempotent");
        hip_mock::fail_event_destroy = 0;
    }
    ib::reset_hip_cleanup_errors();
    {
        ib::StreamGuard sg;
        check(sg.create(), "StreamGuard create");
        hip_mock::fail_stream_destroy = 1;
        sg.release();
        check(ib::hip_cleanup_errors() == 1, "hipStreamDestroy failure recorded");
        check(sg.stream == nullptr, "stream cleared after failure");
        sg.release();
        check(ib::hip_cleanup_errors() == 1, "stream release idempotent");
        hip_mock::fail_stream_destroy = 0;
    }
    ib::reset_hip_cleanup_errors();
    hip_mock::reset();
    {
        ib::MemTracker tr;
        int free_start = 0;
        {
            ib::DevBuf<uint32_t> d1, d2;
            check(d1.alloc(tr, 4) && d2.alloc(tr, 4), "two DevBuf allocs");
            hip_mock::fail_free = 1;
            free_start = hip_mock::free_calls;
        }
        check(ib::hip_cleanup_errors() == 2, "both hipFree failures recorded");
        check(hip_mock::free_calls - free_start == 2, "both hipFree attempts ran");
        check(tr.cur == 0, "both tracker charges released");
        hip_mock::fail_free = 0;
    }
    ib::reset_hip_cleanup_errors();
    std::printf("CLEANUP_STICKY free/event/stream failures surfaced=1\n");
}

void test_edge_suite_bad_alloc_guards() {
    section("edge suite host alloc guards");
    idx16_test::reset_slices();
    // Parity slices in run_edge_suite order: (row0, rows, n, err, lengths).
    idx16_test::add_slice(0, 16, 67, 0);
    idx16_test::add_slice(0, 16, 131, 0);
    idx16_test::add_slice(0, 16, 64, 0);
    idx16_test::add_slice(0, 16, 64, 3);
    idx16_test::add_slice(0, 16, 67, 3);
    idx16_test::add_slice(0, 16, 67, 3);
    idx16_test::add_slice(0, 16, 131, 0,
                          {10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10});
    idx16_test::add_slice(0, 16, 67, 3);
    idx16_test::add_slice(0, 16, 67, 3);
    idx16_test::add_slice(0, 16, 409647, 0);
    idx16_test::add_slice(0, 16, 1025, 0,
                          {1025, 0, 1, 63, 64, 65, 128, 192, 193, 512, 513, 1023, 1024, 1025,
                           257, 77});
    idx16_test::add_slice(0, 16, 1025, 0,
                          {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
    idx16_test::add_slice(0, 16, 257, 1,
                          {258, 257, 257, 257, 257, 257, 257, 257, 257, 257, 257, 257, 257, 257,
                           257, 257});
    idx16_test::add_slice(0, 16, 129, 1);
    for (int i = 0; i < 4; ++i) idx16_test::add_slice(0, 16, 131, 0); // pages_src
    idx16_test::add_slice(0, 16, 131, 0); // ties
    idx16_test::add_slice(0, 11, 129, 0); // m11
    idx16_test::add_slice(0, 16, 131, 0); // m17 slice 0
    idx16_test::add_slice(16, 1, 131, 0); // m17 slice 1
    check(idx16_test::slice_count() == 22, "22 edge parity slices");

    {
        ib::MemTracker tr;
        hip_mock::reset();
        ib::reset_hip_cleanup_errors();
        idx16_test::begin_fake();
        const bool ok = ib::run_edge_suite(tr, nullptr);
        idx16_test::end_fake();
        check(ok, "host-mock edge suite baseline passes");
        check(idx16_test::slices_consumed() == idx16_test::slice_count(),
              "baseline exercised every edge slice");
        check(tr.cur == 0, "baseline tracker balanced");
        check(ib::hip_cleanup_errors() == 0, "baseline cleanup clean");
    }

    struct Slot {
        const char *name;
        size_t bytes;
        int ordinal; // 0-based occurrence of this exact new[] size
    };
    const Slot slots[] = {
        {"query", size_t(16) * 32 * ib::HM_KEY_BYTES, 4},
        {"keys", size_t(67) * ib::HM_KEY_BYTES, 2},
        {"weights", size_t(16) * 32 * sizeof(float), 7},
        {"lengths", size_t(16) * sizeof(uint32_t), 12},
        {"page_table", size_t(16) * 2 * sizeof(uint32_t), 0},
    };
    for (const Slot &s : slots) {
        ib::MemTracker tr;
        hip_mock::reset();
        ib::reset_hip_cleanup_errors();
        idx16_test::arm_bad_alloc(s.bytes, s.ordinal);
        idx16_test::begin_fake();
        const bool ok = ib::run_edge_suite(tr, nullptr);
        idx16_test::end_fake();
        idx16_test::disarm_bad_alloc();
        const std::string tag = s.name;
        check(idx16_test::bad_alloc_fired() == 1, "injected bad_alloc fired: " + tag);
        check(!ok, "edge suite false on failed " + tag);
        check(tr.cur == 0 && tr.peak > 0, "tracker returns to zero: " + tag);
        check(ib::hip_cleanup_errors() == 0, "cleanup errors zero: " + tag);
        check(hip_mock::alloc_calls == hip_mock::free_calls, "HIP alloc/free balanced: " + tag);
    }
    std::printf("EDGE_ALLOC_GUARDS slots=5 injected=5 null_edits=0\n");
}

} // namespace

int main() {
    test_fold_exhaustive();
    test_adversarial_fold();
    test_layout();
    test_small_valid();
    test_ragged_null_base();
    test_partial_tail_409647();
    test_nan_inf_overflow();
    test_pages();
    test_ties_and_score_key();
    test_emit_false();
    test_host_budget_and_precheck();
    test_distinct_poison_missing_store();
    test_strict_cli_grammar();
    test_unsliced_grid_math();
    test_cleanup_sticky_gate();
    test_edge_suite_bad_alloc_guards();
    std::printf("SUMMARY checks=%d failures=%d verdict=%s\n", g_checks, g_failures,
                g_failures == 0 ? "PASS" : "FAIL");
    return g_failures == 0 ? 0 : 1;
}
