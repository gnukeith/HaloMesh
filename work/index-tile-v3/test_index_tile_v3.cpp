// Host C++20 tests for index_tile_v3_spec.hpp + bench harness guards:
// exhaustive 0.25f fold, v3 layout/pair/slot invariants, legacy vs v3 0-ULP
// parity across fused/non-fused, tiny scales, ragged/null rows, 409647 tail,
// NaN/Inf/overflow/NaN-payload sum order, paged sources, ties, Emit=false,
// host budget/precheck, distinct poison, strict CLI, unsliced grid math,
// cleanup sticky gate, and std::bad_alloc guard regression.
#include "index_tile_v3_spec.hpp"

#define IDX16_BENCH_NO_MAIN
#define IDX16_BENCH_NO_DEVICE
#define IDX16_HOST_MOCK_ONLY
#include "mock_hip/hip/hip_runtime.h"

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
    uint32_t lens[32]{};
};

constexpr int kMaxSlices = 32;
inline SliceCfg slices[kMaxSlices];
inline int slice_n = 0;
inline int next_slice_i = 0;
inline int phase = 0;
inline size_t off_words = 0;
inline bool fake_on = false;

inline void reset_slices() { slice_n = 0; }
inline void add_slice(unsigned row0, unsigned rows, unsigned n, uint32_t err,
                      std::initializer_list<uint32_t> lens = {}) {
    SliceCfg& c = slices[slice_n++];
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

inline void fill_logits(uint32_t* dst, size_t words, size_t base, const SliceCfg& c) {
    const size_t total = size_t(c.rows) * c.n;
    for (size_t i = 0; i < words; ++i) {
        const size_t idx = base + i;
        uint32_t v = 0xff800000u;
        if (idx < total) {
            const unsigned r = unsigned(idx / c.n);
            const unsigned pos = unsigned(idx % c.n);
            if (pos < std::min(c.lens[r], c.n)) v = 0u;
        }
        dst[i] = v;
    }
}
inline void fill_maxima(uint32_t* dst, size_t words, size_t base, const SliceCfg& c) {
    const unsigned blocks = (c.n + 7) / 8;
    const size_t total = size_t(c.rows) * blocks;
    for (size_t i = 0; i < words; ++i) {
        const size_t idx = base + i;
        uint32_t want = 0;
        if (idx < total) {
            const unsigned r = unsigned(idx / blocks);
            const unsigned b = unsigned(idx % blocks);
            const uint32_t len = std::min(c.lens[r], c.n);
            if (len && b * 8 < len) want = b == (len - 1) / 8 ? UINT32_MAX : 0x80000000u;
        }
        dst[i] = want;
    }
}

inline hipError_t hook_hipMemcpy(void* dst, const void* src, std::size_t n, hipMemcpyKind kind) {
    if (!fake_on || kind != hipMemcpyDeviceToHost) {
        std::memcpy(dst, src, n);
        return hipSuccess;
    }
    if (n == sizeof(uint32_t) && (phase == 2 || phase == 3 || phase == 6)) {
        const uint32_t e = next_slice_i < slice_n ? slices[next_slice_i].err : 0u;
        std::memcpy(dst, &e, sizeof(e));
        if (phase == 2) phase = 3;
        else if (phase == 3) phase = 4;
        else phase = 7;
        off_words = 0;
        return hipSuccess;
    }
    if (next_slice_i >= slice_n) {
        std::memcpy(dst, src, n);
        return hipSuccess;
    }
    const SliceCfg& c = slices[next_slice_i];
    const size_t words = n / sizeof(uint32_t);
    uint32_t* out = static_cast<uint32_t*>(dst);
    const size_t logit_total = size_t(c.rows) * c.n;
    const size_t max_total = size_t(c.rows) * ((c.n + 7) / 8);
    if (phase == 0) {
        fill_logits(out, words, 0, c);
        phase = 1;
    } else if (phase == 1) {
        fill_maxima(out, words, 0, c);
        phase = 2;
    } else if (phase == 4) {
        fill_logits(out, words, off_words, c);
        off_words += words;
        if (off_words >= logit_total) {
            phase = 5;
            off_words = 0;
        }
    } else if (phase == 5) {
        fill_maxima(out, words, off_words, c);
        off_words += words;
        if (off_words >= max_total) {
            phase = 6;
            off_words = 0;
        }
    } else if (phase == 7) {
        fill_logits(out, words, off_words, c);
        off_words += words;
        if (off_words >= logit_total) {
            phase = 8;
            off_words = 0;
        }
    } else if (phase == 8) {
        fill_maxima(out, words, off_words, c);
        off_words += words;
        if (off_words >= max_total) {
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
#include "index_tile_v3_bench.hip"
#undef hipMemcpy

void* operator new[](std::size_t n) {
    if (idx16_test::fail_new_ord >= 0 && n == idx16_test::fail_new_bytes) {
        if (idx16_test::fail_new_seen == idx16_test::fail_new_ord) {
            idx16_test::fail_new_ord = -1;
            idx16_test::fail_new_fired = 1;
            throw std::bad_alloc();
        }
        ++idx16_test::fail_new_seen;
    }
    void* p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept {
    try {
        return ::operator new[](n);
    } catch (...) {
        return nullptr;
    }
}
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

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
    std::vector<uint8_t> q, keys, pages_data;
    std::vector<float> weights;
    std::vector<uint32_t> lengths, table;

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
        for (uint32_t r = 0; r < m; ++r)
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
    const unsigned gx = (v.n + kV3KeyTile - 1) / kV3KeyTile;
    const unsigned gy = (v.m + kV3RowTile - 1) / kV3RowTile;
    uint64_t values = 0;
    for (unsigned by = 0; by < gy && ok; ++by)
        for (unsigned bx = 0; bx < gx && ok; ++bx) {
            const CompareResult r = compare_region<Fused, Emit>(v, bx, by);
            values += r.values;
            if (!r.ok) {
                ok = false;
                why = "region bx=" + std::to_string(bx) + " by=" + std::to_string(by) +
                      ": " + r.why;
            }
        }
    return values;
}

void test_fold_exhaustive() {
    section("exhaustive 0.25f fold");
    const FoldStats st = exhaustive_fold(524288);
    check(st.ok, "exhaustive fold mismatch scale=" + std::to_string(st.first_scale) +
                     " d=" + std::to_string(st.first_d));
    check(st.checked == 256ull * 1048577ull, "exhaustive fold count");
    std::printf("FOLD scale_codes=256 d_range=[-524288,524288] checked=%llu ok=%d\n",
                static_cast<unsigned long long>(st.checked), st.ok ? 1 : 0);
}

void test_adversarial_fold() {
    section("adversarial fold/overflow");
    const float qs = scale(254), ks = scale(10);
    const float fd = 2.0f;
    const float legacy = fmul(fmul(fmul(fd, 0.25f), qs), ks);
    const float folded = fmul(fmul(fd, fmul(qs, 0.25f)), ks);
    check(bits(legacy) == bits(512.0f), "adversarial legacy 512");
    check(bits(folded) == bits(legacy), "adversarial folded bit-equals");
    const float into_ks = fmul(fmul(fd, qs), fmul(ks, 0.25f));
    check(bits(into_ks) == 0x7f800000u, "fold into ks overflows");
    const float qs_max = scale(254), ks_max = scale(254);
    const float pre_zero = fmul(0.0f, fmul(qs_max, ks_max));
    check(std::isnan(pre_zero), "pre-multiply turns 0 into NaN");
    int8_t qexp[32][128]{};
    int8_t kexp[64][128]{};
    float qs_arr[32][4]{}, qs_f[32][4]{}, ks_arr[64][4]{}, w[32]{};
    qexp[0][0] = 1;
    kexp[0][0] = 2;
    qs_arr[0][0] = qs;
    qs_f[0][0] = fmul(qs, 0.25f);
    ks_arr[0][0] = ks;
    w[0] = 1.0f;
    float p0l[64], p1l[64], p0f[64], p1f[64];
    bool invl[64], invf[64];
    score_cols<false, true>(qexp, qs_arr, w, kexp, ks_arr, 64, p0l, p1l, invl);
    score_cols<true, true>(qexp, qs_f, w, kexp, ks_arr, 64, p0f, p1f, invf);
    check(bits(p0l[0]) == bits(512.0f) && bits(p0f[0]) == bits(p0l[0]),
          "score_cols d=2 yields 512 both");
    check(!invl[0] && !invf[0], "adversarial finite");
    std::printf("ADVERSARIAL d=2 legacy=0x%08x folded=0x%08x into_ks=0x%08x pre_zero=0x%08x\n",
                bits(legacy), bits(folded), bits(into_ks), bits(pre_zero));
}

void test_layout() {
    section("v3 thread/layout/pair invariants");
    const LayoutCheck lc = verify_layout_v3();
    check(lc.ok, "layout_v3: " + lc.why);
    check(lc.checks > 0, "layout checks ran");
    std::printf("LAYOUT_V3 checks=%llu ok=%d\n", static_cast<unsigned long long>(lc.checks),
                lc.ok ? 1 : 0);
}

void test_sum_order() {
    section("FP32 sum order proof (partial1 + partial0)");
    // Mirror one group: tg = 8 weight terms then tg += exchange16(tg). Half0
    // sees (even-head sum) + (odd-head sum). Final = total_g1 + total_g0,
    // identical to legacy partial[1] + partial[0].
    const float evens[8] = {0.25f, -0.5f, 1.0f, 0.125f, -2.0f, 4.0f, -0.75f, 0.5f};
    const float odds[8] = {0.5f, 0.25f, -1.0f, 0.75f, 2.0f, -4.0f, 0.125f, -0.25f};
    float he = 0.0f, ho = 0.0f;
    for (unsigned i = 0; i < 8; ++i) {
        he += evens[i];
        ho += odds[i];
    }
    const float tg0 = fadd(he, ho);
    const float tg1 = fadd(fadd(0.0f, -0.125f), 0.5f);
    const float leg = fadd(tg1, tg0);
    float tot[2];
    tot[0] = tg0;
    tot[1] = tg1;
    const float v3 = fadd(tot[1], tot[0]);
    check(bits(leg) == bits(v3), "operand order bit-equal");
    // Two distinct NaN payloads: force runtime operand order matching the
    // kernel (left = group1, right = group0); both sides must bit-match.
    float n1 = from_bits(0x7fc00011u);
    float n0 = from_bits(0x7fc00022u);
    auto add_ord = [](float a, float b) {
        asm volatile("" : "+x"(a), "+x"(b));
        return a + b;
    };
    const float leg_nan = add_ord(n1, n0);
    tot[1] = n1;
    tot[0] = n0;
    const float v3_nan = add_ord(tot[1], tot[0]);
    check(bits(leg_nan) == bits(v3_nan), "NaN left-operand payload bit-equal");
    std::printf("SUM_ORDER tg0=0x%08x tg1=0x%08x out=0x%08x nan=0x%08x\n", bits(tg0), bits(tg1),
                bits(v3), bits(v3_nan));
}

void test_small_valid() {
    section("small valid partial rows/tiles");
    Fixture f(17, 131, false);
    f.fill_flat(0x1111u, kScalesModerate);
    bool ok = true, ok2 = true, ok3 = true;
    std::string why, why2, why3;
    const uint64_t v1 = compare_grid<true, true>(f.view(), ok, why);
    const uint64_t v2 = compare_grid<false, true>(f.view(), ok2, why2);
    check(ok, "m17 n131 fused: " + why);
    check(ok2, "m17 n131 nonfused: " + why2);
    Fixture g(11, 129, false);
    g.fill_flat(0x2222u, kScalesTiny);
    const uint64_t v3 = compare_grid<true, true>(g.view(), ok3, why3);
    check(ok3, "m11 n129 tiny: " + why3);
    std::printf("SMALL_VALID fused=%llu nonfused=%llu m11=%llu\n",
                static_cast<unsigned long long>(v1), static_cast<unsigned long long>(v2),
                static_cast<unsigned long long>(v3));
}

void test_ragged_null_base() {
    section("ragged lengths and inactive rows");
    Fixture f(16, 257, false);
    f.fill_flat(0x3333u, kScalesModerate);
    const uint32_t lens[16] = {257, 0,   1,   63,  64,  65,  128, 192,
                               193, 255, 256, 257, 129, 130, 200, 5};
    for (uint32_t r = 0; r < 16; ++r) f.lengths[r] = lens[r];
    bool ok = true;
    std::string why;
    const uint64_t values = compare_grid<true, true>(f.view(), ok, why);
    check(ok, "ragged compare: " + why);
    const View v = f.view();
    const V3Result r0 = emulate_v3<true, true>(v, 0, 0);
    check(!r0.oob && r0.err == kErrOk, "ragged v3 tile0 clean");
    bool null_ok = true;
    for (unsigned p = 0; p < 128; ++p)
        if (!r0.logits_written[1][p] || r0.logits[1][p] != 0xff800000u) null_ok = false;
    for (unsigned b = 0; b < 16; ++b)
        if (!r0.maxima_written[1][b] || r0.maxima[1][b] != 0u) null_ok = false;
    check(null_ok, "null row emits -INF logits and 0 maxima");
    // n=257: tile bx=1 start=128 covers 128..255; tile bx=2 start=256.
    const V3Result r1 = emulate_v3<true, true>(v, 1, 0);
    check(r1.maxima_written[12][0] && r1.maxima[12][0] == UINT32_MAX,
          "row12 len129 tile start128 block0 pinned");
    bool r12_ok = true;
    for (unsigned p = 1; p < 128; ++p)
        if (r1.logits[12][p] != 0xff800000u) r12_ok = false;
    for (unsigned b = 1; b < 16; ++b)
        if (r1.maxima[12][b] != 0u) r12_ok = false;
    check(r12_ok, "row12 tail beyond len emits -INF/0");
    check(r1.maxima_written[7][7] && r1.maxima[7][7] == UINT32_MAX,
          "row7 len192 tile start128 sub0 block7 pinned");
    const V3Result r2 = emulate_v3<true, true>(v, 2, 0);
    bool r2_ok = r2.logits_written[0][0] && r2.maxima_written[0][0] &&
                 r2.maxima[0][0] == UINT32_MAX;
    for (unsigned p = 1; p < 128; ++p)
        if (r2.logits_written[0][p]) r2_ok = false;
    for (unsigned b = 1; b < 16; ++b)
        if (r2.maxima_written[0][b]) r2_ok = false;
    check(r2_ok, "n=257 last tile writes only col0/block0 pinned");
    std::printf("RAGGED values=%llu err=%u\n", static_cast<unsigned long long>(values), r0.err);
}

void test_partial_tail_409647() {
    section("partial last 128-key tile L=409647");
    Fixture f(16, 409647, false);
    f.fill_flat(0x4444u, kScalesModerate);
    const View v = f.view();
    const unsigned bx = (f.n + 127) / 128 - 1;
    check(bx == 3200 && bx * 128 == 409600, "v3 tail tile index");
    const CompareResult cr = compare_region<true, true>(v, bx, 0);
    check(cr.ok, "tail compare: " + cr.why);
    const V3Result r = emulate_v3<true, true>(v, bx, 0);
    check(!r.oob && r.err == kErrOk, "tail clean/no oob");
    bool mask_ok = true;
    for (unsigned row = 0; row < 16; ++row) {
        for (unsigned p = 0; p < 128; ++p)
            if ((r.logits_written[row][p] != 0) != (p < 47)) mask_ok = false;
        for (unsigned b = 0; b < 16; ++b)
            if ((r.maxima_written[row][b] != 0) != (b < 6)) mask_ok = false;
    }
    check(mask_ok, "tail writes only 47 logits and 6 maxima blocks");
    bool maxima_ok = true;
    for (unsigned row = 0; row < 16; ++row)
        for (unsigned b = 0; b < 6; ++b) {
            uint32_t high = 0;
            for (unsigned j = 0; j < 8; ++j) {
                const uint32_t w = (b * 8 + j < 47) ? r.logits[row][b * 8 + j]
                                                    : 0xff800000u;
                high = std::max(high, score_key(from_bits(w)));
            }
            const uint32_t block = (bx * 128 + b * 8) / 8;
            const uint32_t want = emitted_key(high, block, f.n);
            if (r.maxima[row][b] != want) maxima_ok = false;
            if (b == 5 && r.maxima[row][b] != UINT32_MAX) maxima_ok = false;
        }
    check(maxima_ok, "tail maxima and pinned block5");
    std::printf("TAIL n=%u bx=%u valid_cols=47 err=%u ok=%d\n", f.n, bx, r.err,
                maxima_ok ? 1 : 0);
}

void test_nan_inf_overflow() {
    section("NaN/+inf/-inf/overflow/NaN-payload");
    auto base_fixture = [](uint64_t seed) {
        Fixture f(32, 67, false);
        f.fill_flat(seed, kScalesModerate);
        return f;
    };
    auto run = [&](Fixture& f, bool expect_nonfinite, const char* name) {
        bool ok = true;
        std::string why;
        const uint64_t values = compare_grid<true, true>(f.view(), ok, why);
        check(ok, std::string(name) + " compare: " + why);
        const V3Result r = emulate_v3<true, true>(f.view(), 0, 0);
        check(r.err == (expect_nonfinite ? kErrNonfinite : kErrOk),
              std::string(name) + " err=" + std::to_string(r.err));
        std::printf("EDGE %-24s values=%llu err=%u\n", name,
                    static_cast<unsigned long long>(values), r.err);
    };
    {
        Fixture f = base_fixture(0x5101u);
        f.q[(0 * 32 + 3) * kKeyBytes + 64] = 255;
        run(f, true, "q_scale_255");
    }
    {
        Fixture f = base_fixture(0x5102u);
        f.keys[size_t(5) * kKeyBytes + 64] = 255;
        run(f, true, "k_scale_255_reachable");
    }
    {
        Fixture f = base_fixture(0x5103u);
        for (uint32_t r = 0; r < f.m; ++r) f.lengths[r] = 10;
        f.keys[size_t(20) * kKeyBytes + 64] = 255;
        run(f, false, "k_scale_255_beyond_len");
        const V3Result r = emulate_v3<true, true>(f.view(), 0, 0);
        bool inf_ok = true;
        for (unsigned row = 0; row < 32; ++row)
            for (unsigned p = 10; p < f.n; ++p)
                if (r.logits[row][p] != 0xff800000u) inf_ok = false;
        check(inf_ok, "logits beyond len are -INF");
    }
    {
        Fixture f = base_fixture(0x5104u);
        for (uint32_t r = 0; r < f.m; ++r)
            for (uint32_t h = 0; h < 32; ++h)
                for (uint32_t b = 0; b < 4; ++b)
                    f.q[(size_t(r) * 32 + h) * kKeyBytes + 64 + b] = 254;
        for (uint32_t k = 0; k < f.n; ++k)
            for (uint32_t b = 0; b < 4; ++b) f.keys[size_t(k) * kKeyBytes + 64 + b] = 254;
        run(f, true, "sum_pos_inf_overflow");
    }
    {
        Fixture f = base_fixture(0x5105u);
        f.weights[0] = INFINITY;
        run(f, true, "weight_pos_inf");
    }
    {
        Fixture f = base_fixture(0x5106u);
        f.weights[0] = -INFINITY;
        f.weights[3] = NAN;
        run(f, true, "weight_neg_inf_and_nan");
    }
    {
        // Distinct qNaN payloads in even/odd heads of both groups force the
        // half-exchange and group-total add order (g1+g0) to be bit-exact.
        Fixture f = base_fixture(0x5107u);
        for (uint32_t r = 0; r < f.m; ++r) {
            for (uint32_t h = 0; h < 32; ++h) f.weights[size_t(r) * 32 + h] = 0.0f;
            f.weights[size_t(r) * 32 + 0] = from_bits(0x7fc00001u);
            f.weights[size_t(r) * 32 + 1] = from_bits(0x7fc00002u);
            f.weights[size_t(r) * 32 + 16] = from_bits(0x7fc00003u);
            f.weights[size_t(r) * 32 + 17] = from_bits(0x7fc00004u);
        }
        bool ok = true;
        std::string why;
        compare_grid<true, true>(f.view(), ok, why);
        check(ok, "weight_nan_payloads compare: " + why);
        const V3Result r = emulate_v3<true, true>(f.view(), 0, 0);
        std::printf("EDGE weight_nan_payloads      logit0_bits=0x%08x err=%u\n", r.logits[0][0],
                    r.err);
    }
}

void test_pages() {
    section("pages and locate failure");
    const uint32_t sources[4] = {kSource2, kSource8, kSource14, kSource20};
    for (uint32_t src : sources) {
        Fixture f(33, 131, true, src);
        f.fill_paged(0x6000u + src, kScalesModerate);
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
    Fixture f(16, 129, true, kSource20);
    f.fill_paged(0x7000u, kScalesModerate);
    f.table[0 * f.stride + 1] = UINT32_MAX;
    bool ok = true;
    std::string why;
    compare_grid<true, true>(f.view(), ok, why);
    check(ok, "locate fail compare: " + why);
    const V3Result r = emulate_v3<true, true>(f.view(), 1, 0);
    check(r.err == kErrInvalid, "locate fail err invalid");
    check(r.maxima_written[0][0] && r.maxima[0][0] == UINT32_MAX,
          "locate fail pinned max");
    check(r.logits_written[0][0] && r.logits[0][0] == 0xff800000u, "locate fail logit -INF");
    bool only_first = true;
    for (unsigned b = 1; b < 16; ++b)
        if (r.maxima_written[0][b]) only_first = false;
    for (unsigned p = 1; p < 128; ++p)
        if (r.logits_written[0][p]) only_first = false;
    check(only_first, "locate fail only tail col0/block0");
    std::printf("PAGES locate_fail err=%u\n", r.err);
}

void test_ties_and_score_key() {
    section("maxima ties and score_key");
    check(score_key(0.0f) == 0x80000000u && score_key(-0.0f) == 0x80000000u, "zeros");
    check(score_key(-INFINITY) == 0, "score_key(-inf)");
    check(score_key(INFINITY) == UINT32_MAX && score_key(NAN) == UINT32_MAX, "inf/nan key");
    check(emitted_key(0x12345678u, 5, 64) == 0x12345678u, "unpinned");
    check(emitted_key(0x12345678u, 7, 64) == UINT32_MAX, "pinned64");
    check(emitted_key(0x12345678u, 5, 47) == UINT32_MAX, "pinned47");
    check(emitted_key(0u, 0, 0) == 0u, "len0");
    Fixture f(32, 131, false);
    f.fill_flat(0x7777u, kScalesModerate);
    for (uint32_t k = 1; k < f.n; ++k)
        std::memcpy(f.keys.data() + size_t(k) * kKeyBytes, f.keys.data(), kKeyBytes);
    bool ok = true;
    std::string why;
    const uint64_t values = compare_grid<true, true>(f.view(), ok, why);
    check(ok, "ties compare: " + why);
    const V3Result r0 = emulate_v3<true, true>(f.view(), 0, 0);
    const V3Result r1 = emulate_v3<true, true>(f.view(), 1, 0);
    check(r0.err == kErrOk && r1.err == kErrOk, "ties err ok");
    bool tie_ok = true;
    for (unsigned row = 0; row < 32; ++row) {
        for (unsigned p = 1; p < 128; ++p)
            if (r0.logits[row][p] != r0.logits[row][0]) tie_ok = false;
        const uint32_t high = score_key(from_bits(r0.logits[row][0]));
        for (unsigned b = 0; b < 16; ++b)
            if (r0.maxima[row][b] != high) tie_ok = false;
        if (r1.maxima[row][0] != UINT32_MAX) tie_ok = false;
        for (unsigned b = 1; b < 16; ++b)
            if (r1.maxima_written[row][b]) tie_ok = false;
    }
    check(tie_ok, "ties identical maxima + pinned block");
    std::printf("TIES values=%llu\n", static_cast<unsigned long long>(values));
}

void test_emit_false() {
    section("Emit=false variant");
    Fixture f(32, 67, false);
    f.fill_flat(0x8800u, kScalesModerate);
    const uint32_t lens[16] = {67, 0, 1, 64, 65, 32, 66, 10,
                               20, 40, 50, 60, 63, 64, 67, 7};
    for (uint32_t r = 0; r < 16; ++r) f.lengths[r] = lens[r];
    for (uint32_t r = 16; r < 32; ++r) f.lengths[r] = 65;
    bool ok = true;
    std::string why;
    const uint64_t values = compare_grid<true, false>(f.view(), ok, why);
    check(ok, "emit=false compare: " + why);
    const V3Result r = emulate_v3<true, false>(f.view(), 0, 0);
    bool none = true;
    for (unsigned row = 0; row < 32; ++row)
        for (unsigned b = 0; b < 16; ++b)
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
    check(worst.parity_after_release == size_t(206020104), "worst parity_after_release");
    check(worst.timing_upload == size_t(123116540), "worst timing_upload");
    check(worst.timing_after_release == size_t(213091212), "worst timing_after_release");
    size_t plan = 0;
    check(ib::precheck_shape(64, 409647, 64, plan) && plan == size_t(213091212),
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
    check(max_plan == size_t(213091212), "largest default peak");
    check(ib::precheck_shape(64, 409647, 0, plan) && plan == size_t(206020104),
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
    check(tr.cur == 0 && tr.peak == 0 && !tr.overflow, "zero tracker early reject");
    check(hip_mock::alloc_calls == 0, "zero HIP alloc early reject");
    check(!ib::fits_budget_peak(251658240), "exact limit rejected");
    check(ib::fits_budget_peak(251658239), "limit-1 accepted");
    check(!ib::precheck_shape(94, 444746, 0, plan) && plan == size_t(283680004),
          "rows32 shape rejected with exact plan");
    check(ib::precheck_shape(64, 500922, 0, plan) && plan == size_t(251657844),
          "real rows32 parity shape below limit accepted");
    check(!ib::precheck_shape(64, 500923, 0, plan) && plan == size_t(251658296),
          "real rows32 parity shape at limit+52 rejected");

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
        check(!hb.alloc(m, 16), "HostBuf rejects at limit");
        check(TrackedHost::ctor_calls == 0, "no ctor before reject");
        check(m.cur == before && m.overflow, "tracker unchanged overflow");
        check(hb.size() == 0 && hb.bytes == 0 && hb.ptr() == nullptr && hb.tracker == nullptr,
              "HostBuf empty reject");
    }
    {
        ib::MemTracker m;
        check(m.add(ib::kMemLimit - 65), "charge limit-65");
        TrackedHost::ctor_calls = 0;
        TrackedHost::dtor_calls = 0;
        TrackedHost::throw_countdown = 0;
        TrackedHost::cur_ptr = &m.cur;
        ib::HostBuf<TrackedHost> hb;
        check(hb.alloc(m, 16), "HostBuf fits limit-1");
        check(TrackedHost::ctor_calls == 16, "all 16 constructed");
        check(TrackedHost::cur_at_ctor == ib::kMemLimit - 1, "charged before ctor");
        check(m.cur == ib::kMemLimit - 1, "exact payload");
        check(hb.size() == 16 && hb.bytes == 64 && hb.ptr() != nullptr && hb[0].value == 0,
              "exact zero-init HostBuf");
        hb.release();
        check(m.cur == ib::kMemLimit - 65, "release restores");
        check(hb.ptr() == nullptr && hb.size() == 0, "release clears");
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
        check(m.cur == 0 && !m.overflow, "charge rolled back");
        check(TrackedHost::ctor_calls == 2 && TrackedHost::dtor_calls == 2,
              "partial destroyed on throw");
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
        check(h.alloc(m, 1000), "uint32 alloc");
        check(h.size() == 1000 && h.bytes == 4000 && h[999] == 0u, "exact uint32");
        h.release();
        check(m.cur == 0, "uint32 release");
        check(h.alloc(m, 0), "zero-count alloc");
        check(h.size() == 0 && h.bytes == 0 && m.cur == 0 && h.ptr() == nullptr,
              "zero-count no charge");
        h.release();
    }
    std::printf("HOST_BUDGET worst=213091212 parity0=206020104 eq=251658240 ok\n");
}

void test_distinct_poison_missing_store() {
    section("distinct A/B poison catches shared missing store");
    check(ib::kPoisonA == 0xA5 && ib::kPoisonB == 0x5A, "distinct poison");
    const size_t words = 4096 + 16, missing = 37;
    const uint32_t kOut = 0x3f800000u;
    std::vector<uint32_t> a(words), b(words);
    ib::poison_fill(a.data(), words, ib::kPoisonA);
    ib::poison_fill(b.data(), words, ib::kPoisonB);
    for (size_t i = 0; i < words; ++i)
        if (i != missing) a[i] = b[i] = kOut;
    check(!ib::parity_words_match(a.data(), b.data(), words), "caught shared miss");
    size_t first_mismatch = words;
    for (size_t i = 0; i < words; ++i)
        if (a[i] != b[i]) {
            first_mismatch = i;
            break;
        }
    check(first_mismatch == missing, "localized mismatch");
    check(a[missing] == 0xA5A5A5A5u && b[missing] == 0x5A5A5A5Au, "distinct poison words");
    std::vector<uint32_t> c(a), d(a);
    c[missing] = d[missing] = kOut;
    check(ib::parity_words_match(c.data(), d.data(), words), "control complete writes");
    std::printf("POISON A=0xA5A5A5A5 B=0x5A5A5A5A missing_idx=%zu caught=1\n", first_mismatch);
}

void test_strict_cli_grammar() {
    section("strict unsigned decimal CLI grammar");
    unsigned v = 12345;
    check(ib::parse_u32("0064", v, 100) && v == 64, "parse leading zeros");
    check(!ib::parse_u32(" 1", v, 100) && !ib::parse_u32("1 ", v, 100) &&
              !ib::parse_u32("+1", v, 100) && !ib::parse_u32("-1", v, 100) &&
              !ib::parse_u32("0x10", v, 100) && !ib::parse_u32("1e2", v, 100),
          "reject bad u32 grammar");
    std::vector<unsigned> out;
    check(ib::parse_list("16,32,64", out, 65535) && out == std::vector<unsigned>{16, 32, 64},
          "parse list");
    const char* bad_lists[] = {"", ",", "1,", ",1", "1,,2", " 1", "1, 2", "+1", "-1", "0",
                               "1,0", "65536", "1,2,0"};
    for (const char* s : bad_lists) {
        check(!ib::parse_list(s, out, 65535), std::string("reject list: ") + s);
        check(out.empty(), std::string("list cleared: ") + s);
    }
    auto run_opts = [](std::initializer_list<const char*> args, ib::Options& opts) {
        std::vector<std::string> storage{"bench"};
        for (const char* s : args) storage.push_back(s);
        std::vector<char*> argv;
        for (std::string& s : storage) argv.push_back(s.data());
        return ib::parse_options(static_cast<int>(argv.size()), argv.data(), opts);
    };
    ib::Options opts;
    check(opts.ms == std::vector<unsigned>{16, 32, 64}, "default ms");
    check(opts.ns == std::vector<unsigned>{65536, 131072, 262144, 409600, 409647},
          "default ns");
    check(opts.reps == 10 && opts.warmup == 2 && opts.flush_mb == 64, "default scalars");
    check(run_opts({"--m", "17,32", "--n", "131,4096", "--reps", "1", "--warmup", "0",
                    "--flush-mb", "0"},
                   opts),
          "valid CLI");
    check(opts.ms == std::vector<unsigned>{17, 32} &&
              opts.ns == std::vector<unsigned>{131, 4096} && opts.reps == 1 &&
              opts.warmup == 0 && opts.flush_mb == 0,
          "valid CLI values");
    check(run_opts({"--flush-mb", "257"}, opts) && opts.flush_mb == 256, "flush cap");
    const char* bad_u32[] = {"", " ", " 1", "1 ", "+1", "-1", "-0", "10x", "x10", "1.0",
                             "0x10", "1e2", "4294967296", "18446744073709551616"};
    for (const char* s : bad_u32)
        check(!ib::parse_u32(s, v, 65535), std::string("reject u32: ") + s);
    struct BadCase {
        std::initializer_list<const char*> args;
        const char* name;
    };
    const BadCase bad_opts[] = {
        {{"--m", " 1"}, "space"}, {{"--m", "+1"}, "plus"}, {{"--n", "10x"}, "junk"},
        {{"--reps", "0"}, "reps0"}, {{"--warmup", "10001"}, "warmupmax"},
        {{"--flush-mb", "1000001"}, "flushmax"}, {{"--m", "65536"}, "mmax"},
        {{"--n", "1048577"}, "nmax"}, {{"--m"}, "missing"}, {{"--bogus", "1"}, "unknown"},
    };
    for (const BadCase& bc : bad_opts)
        check(!run_opts(bc.args, opts), std::string("reject option: ") + bc.name);
    std::printf("CLI_STRICT parse_u32=ok parse_list=ok parse_options=ok\n");
}

void test_unsliced_grid_math() {
    section("unsliced grid math (v3 128x32, legacy 64x16)");
    const ib::Grid g16 = ib::tile_grid(33, 131);
    const ib::Grid g32 = ib::tile_grid_v3(33, 131);
    check(g16.x == 3 && g16.y == 3, "legacy grid(33,131)");
    check(g32.x == 2 && g32.y == 2, "v3 grid(33,131)");
    const ib::Grid g64_16 = ib::tile_grid(64, 4096);
    const ib::Grid g64_32 = ib::tile_grid_v3(64, 4096);
    check(g64_16.x == 64 && g64_16.y == 4, "legacy grid(64,4096)");
    check(g64_32.x == 32 && g64_32.y == 2, "v3 grid(64,4096)");
    check(sizeof(ib::kUnslicedShapes) / sizeof(ib::kUnslicedShapes[0]) == 2,
          "two unsliced GPU shapes");
    bool shapes_ok = true;
    for (const ib::ShapeCase& sc : ib::kUnslicedShapes) {
        if (ib::tile_grid(sc.m, sc.n).y < 2 || ib::tile_grid_v3(sc.m, sc.n).y < 2)
            shapes_ok = false;
    }
    check(shapes_ok, "all unsliced shapes grid.y >= 2 both arms");
    const ib::RowBlock s0 = ib::row_block_v3(0, 33);
    const ib::RowBlock s1 = ib::row_block_v3(1, 33);
    check(s0.first == 0 && s0.rows == 32 && s1.first == 32 && s1.rows == 1,
          "m33 v3 row blocks 32+1");
    const unsigned m = 33, n = 131;
    const size_t words = size_t(m) * n;
    std::vector<uint32_t> a(words), b(words);
    ib::poison_fill(a.data(), words, ib::kPoisonA);
    ib::poison_fill(b.data(), words, ib::kPoisonB);
    for (unsigned by = 0; by < 2; ++by) {
        const ib::RowBlock rb = ib::row_block_v3(by, m);
        for (unsigned r = 0; r < rb.rows; ++r) {
            const unsigned row = rb.first + r;
            for (unsigned c = 0; c < n; ++c) {
                if (row == 32) continue;
                const uint32_t val = 0x40000000u + row * 1024u + c;
                a[size_t(row) * n + c] = b[size_t(row) * n + c] = val;
            }
        }
    }
    check(!ib::parity_words_match(a.data(), b.data(), words), "catches missing y=1 row");
    size_t first = words;
    for (size_t i = 0; i < words; ++i)
        if (a[i] != b[i]) {
            first = i;
            break;
        }
    check(first >= size_t(32) * n && first < size_t(33) * n, "mismatch row 32");
    for (unsigned c = 0; c < n; ++c)
        a[size_t(32) * n + c] = b[size_t(32) * n + c] = 0x40000000u + 32 * 1024u + c;
    check(ib::parity_words_match(a.data(), b.data(), words), "full m33 match");
    std::printf("UNSLICED g16=(%u,%u) v3=(%u,%u) missing_row_caught=1\n", g16.x, g16.y, g32.x,
                g32.y);
}

void test_cleanup_sticky_gate() {
    section("HIP cleanup errors sticky gate");
    hip_mock::reset();
    ib::reset_hip_cleanup_errors();
    check(ib::hip_cleanup_errors() == 0 && ib::final_pass(true, true), "clean pass");
    check(!ib::final_pass(false, true) && !ib::final_pass(true, false), "final_pass gates");
    {
        ib::MemTracker tr;
        ib::DevBuf<uint32_t> db;
        check(db.alloc(tr, 8) && tr.cur == 32, "DevBuf alloc tracked");
        hip_mock::fail_free = 1;
        db.release();
        check(ib::hip_cleanup_errors() == 1 && db.p == nullptr && tr.cur == 0,
              "hipFree failure recorded + state cleared");
        db.release();
        check(ib::hip_cleanup_errors() == 1, "idempotent release");
        hip_mock::fail_free = 0;
    }
    check(!ib::final_pass(true, true), "cleanup fail fails final_pass");
    ib::reset_hip_cleanup_errors();
    {
        ib::EventGuard ev;
        check(ev.create(), "EventGuard create");
        hip_mock::fail_event_destroy = 1;
        ev.release();
        check(ib::hip_cleanup_errors() == 1 && ev.ev == nullptr, "event destroy fail");
        hip_mock::fail_event_destroy = 0;
    }
    ib::reset_hip_cleanup_errors();
    {
        ib::StreamGuard sg;
        check(sg.create(), "StreamGuard create");
        hip_mock::fail_stream_destroy = 1;
        sg.release();
        check(ib::hip_cleanup_errors() == 1 && sg.stream == nullptr, "stream destroy fail");
        hip_mock::fail_stream_destroy = 0;
    }
    ib::reset_hip_cleanup_errors();
    {
        ib::MemTracker tr;
        int free_start = 0;
        {
            ib::DevBuf<uint32_t> d1, d2;
            check(d1.alloc(tr, 4) && d2.alloc(tr, 4), "two DevBufs");
            hip_mock::fail_free = 1;
            free_start = hip_mock::free_calls;
        }
        check(ib::hip_cleanup_errors() == 2 && hip_mock::free_calls - free_start == 2 &&
                  tr.cur == 0,
              "both hipFree failures surfaced");
        hip_mock::fail_free = 0;
    }
    ib::reset_hip_cleanup_errors();
    hip_mock::reset();
    std::printf("CLEANUP_STICKY free/event/stream failures surfaced=1\n");
}

void test_edge_suite_bad_alloc_guards() {
    section("edge suite host alloc guards");
    idx16_test::reset_slices();
    // 21 edge slices (rows_per = 32 in v3 parity_shape).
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
    for (int i = 0; i < 4; ++i) idx16_test::add_slice(0, 16, 131, 0);
    idx16_test::add_slice(0, 16, 131, 0);
    idx16_test::add_slice(0, 11, 129, 0);
    idx16_test::add_slice(0, 17, 131, 0);
    check(idx16_test::slice_count() == 21, "21 edge parity slices");

    {
        ib::MemTracker tr;
        hip_mock::reset();
        ib::reset_hip_cleanup_errors();
        idx16_test::begin_fake();
        const bool ok = ib::run_edge_suite(tr, nullptr);
        idx16_test::end_fake();
        check(ok, "host-mock edge suite baseline passes");
        check(idx16_test::slices_consumed() == idx16_test::slice_count(),
              "baseline consumed every slice");
        check(tr.cur == 0 && ib::hip_cleanup_errors() == 0, "baseline balanced/clean");
    }

    struct Slot {
        const char* name;
        size_t bytes;
        int ordinal;
    };
    const Slot slots[] = {
        {"query", size_t(16) * 32 * ib::HM_KEY_BYTES, 4},
        {"keys", size_t(67) * ib::HM_KEY_BYTES, 2},
        {"weights", size_t(16) * 32 * sizeof(float), 7},
        {"lengths", size_t(16) * sizeof(uint32_t), 12},
        {"page_table", size_t(16) * 2 * sizeof(uint32_t), 0},
    };
    for (const Slot& s : slots) {
        ib::MemTracker tr;
        hip_mock::reset();
        ib::reset_hip_cleanup_errors();
        idx16_test::arm_bad_alloc(s.bytes, s.ordinal);
        idx16_test::begin_fake();
        const bool ok = ib::run_edge_suite(tr, nullptr);
        idx16_test::end_fake();
        idx16_test::disarm_bad_alloc();
        const std::string tag = s.name;
        check(idx16_test::bad_alloc_fired() == 1, "bad_alloc fired: " + tag);
        check(!ok, "edge suite false on failed " + tag);
        check(tr.cur == 0 && tr.peak > 0, "tracker zero: " + tag);
        check(ib::hip_cleanup_errors() == 0, "cleanup zero: " + tag);
        check(hip_mock::alloc_calls == hip_mock::free_calls, "HIP balanced: " + tag);
    }
    std::printf("EDGE_ALLOC_GUARDS slots=5 injected=5 null_edits=0\n");
}

} // namespace

int main() {
    test_fold_exhaustive();
    test_adversarial_fold();
    test_layout();
    test_sum_order();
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
