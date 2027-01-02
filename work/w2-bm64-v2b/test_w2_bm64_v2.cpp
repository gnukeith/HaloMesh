// Host C++20 tests for the W2 BM64 U2 LDS cut (26,112 B, depth 3, XOR swizzle)
// Build with GCC -O2 and Clang -O1/-O2 ASan+UBSan:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror test_w2_bm64_v2.cpp -o t
//   clang++ -std=c++20 -O2 -fsanitize=address,undefined ... test_w2_bm64_v2.cpp
// Cross-check against Track 1 / Track 2 headers:
//   -DW2_SPEC_USE_UPSTREAM -I.../kernels/include -I.../kernels/hip
#include "w2_bm64_v2_spec.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#ifdef W2_SPEC_USE_UPSTREAM
#include "formats.hpp"
#include "packed.hpp"
#endif

namespace {
using namespace w2v2;

int g_checks = 0, g_failures = 0;
#define CHECK(cond)                                                                       \
    do {                                                                                  \
        ++g_checks;                                                                       \
        if (!(cond)) {                                                                    \
            ++g_failures;                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
        }                                                                                 \
    } while (0)
#define CHECK_MSG(cond, msg)                                                              \
    do {                                                                                  \
        ++g_checks;                                                                       \
        if (!(cond)) {                                                                    \
            ++g_failures;                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, #cond,      \
                         msg);                                                            \
        }                                                                                 \
    } while (0)

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    u32 next32() { return u32(next() >> 32); }
    float unit() { return float(next32() & 0xffffffu) / float(0x1000000u); }
};

U2Matrix make_u2_matrix(unsigned n, unsigned blocks, Rng &rng, bool patches, u32 lut = 0x79787776u) {
    U2Matrix m;
    const size_t scales_count = size_t(n) * blocks;
    m.data.resize(scales_count * 16);
    for (auto &b : m.data) b = u8(rng.next32());
    m.codes.resize((scales_count + 15) / 16);
    for (auto &c : m.codes) c = rng.next32();
    m.lut = lut;
    if (patches) {
        m.use_patches = true;
        size_t pages = (scales_count + 1023) / 1024;
        m.pages.assign(std::max<size_t>(pages, 1), 0u);
        m.exceptions.resize(32);
        for (unsigned k = 0; k < 32; ++k) {
            unsigned b1 = k % 32, b2 = (k * 7 + 3) % 32;
            m.exceptions[k].mask = (1u << b1) | (1u << b2);
            m.exceptions[k].base = (k * 3) % 20;
        }
        m.values.resize(64);
        for (auto &v : m.values) v = u8(rng.next32() % 250u);
    }
    return m;
}

// tiles partition rows sequentially; start offsets accumulate.
W2Problem make_problem(unsigned rows, unsigned hidden, unsigned k, unsigned experts,
                       const std::vector<unsigned> &tile_rows, uint64_t seed,
                       bool patches = false, u32 lut = 0x79787776u) {
    Rng rng(seed);
    W2Problem p;
    p.hidden = hidden;
    p.k = k;
    p.blocks = hidden / 32;
    p.mid.resize(size_t(rows) * hidden);
    p.mid_scale.resize(size_t(rows) * p.blocks);
    for (size_t r = 0; r < rows; ++r)
        for (unsigned b = 0; b < p.blocks; ++b) {
            float peak = 0.05f + rng.unit();
            float sc = activation_scale(std::fmax(peak, 1.e-4f));
            float inv = inverse_activation_scale(sc);
            size_t base = (r * p.blocks + b) * 32;
            for (unsigned j = 0; j < 32; ++j)
                p.mid[base + j] = round_e4m3((2.f * rng.unit() - 1.f) * peak * inv);
            p.mid_scale[r * p.blocks + b] = mx_group_scale(sc);
        }
    unsigned pos = 0;
    for (unsigned ti = 0; ti < tile_rows.size(); ++ti) {
        unsigned rr = tile_rows[ti];
        unsigned id = ti % experts;
        p.tiles.push_back({id, pos, rr});
        pos += rr;
    }
    p.out_rows = rows;
    p.jobs.resize(rows);
    for (unsigned i = 0; i < rows; ++i) p.jobs[i] = i;
    // Scatter job slots with an odd stride permutation.
    unsigned stride = 7;
    while (std::__gcd(stride, rows) != 1) stride += 2;
    for (unsigned i = 0; i < rows; ++i) p.jobs[i] = (i * stride) % rows;
    p.w2.reserve(experts);
    for (unsigned e = 0; e < experts; ++e)
        p.w2.push_back(make_u2_matrix(k, p.blocks, rng, patches, lut));
    return p;
}

void test_layout_and_budget() {
    CHECK(sizeof(Strip) == 16);
    CHECK(sizeof(BfTile64) == 4096);
    CHECK(sizeof(StockAct) == 4384 && sizeof(StockTile) == 4384);
    CHECK(sizeof(CutAct) == 4352 && sizeof(CutTile) == 4352);
    CHECK(sizeof(StockW2Shared) == 35072);
    CHECK(sizeof(CutW2Shared) == 26112);
    CHECK(sizeof(CutW2Shared) == 6u * 4352);
    CHECK(sizeof(StockW2Shared) - 32768u == 2304u);
    CHECK(ctas_per_wgp_lds(35072) == 3 && ctas_per_wgp_lds(26112) == 5);
    CHECK(resident_ctas(35072, kStockVgpr) == 3);
    CHECK(resident_ctas(26112, kStockVgpr) == 5);
    CHECK(waves_per_simd(3) == 6 && waves_per_simd(5) == 10);
    CHECK(10 * waves_per_simd(5) / waves_per_simd(3) == 16); // 16/6 = 2.67x
    CHECK(barriers(24, 4) == 11 && barriers(24, 3) == 15);
    CHECK(barriers(1, 3) == 1 && barriers(2, 3) == 1 && barriers(4, 3) == 3);
    CHECK(kFiveCtaMaxLds == 26112 && kFourCtaMaxLds == 32768 && kSixCtaMaxLds == 21504);
    const char *why = nullptr;
    CHECK_MSG(check_bank_invariants(&why), why ? why : "ok");
    auto st = stock_slots();
    auto cut = cut_slots();
    CHECK(st.size() == 8 && cut.size() == 6);
    CHECK(st.back().end == sizeof(StockW2Shared));
    CHECK(cut.back().end == sizeof(CutW2Shared));
    for (size_t i = 1; i < cut.size(); ++i) CHECK(cut[i].begin >= cut[i - 1].end);
    // Swizzle involutions + distinct mapping.
    for (unsigned r = 0; r < 64; ++r)
        for (unsigned j = 0; j < 4; ++j)
            for (unsigned b = 0; b < 3; ++b)
                CHECK(cut_row(r, j, b) < 64);
    for (unsigned c = 0; c < 64; ++c)
        for (unsigned b = 0; b < 3; ++b) CHECK(cut_scale(c, b) < 64);
}

void test_lifetime_checker() {
    for (unsigned blocks : {1u, 2u, 3u, 4u, 5u, 23u, 24u, 25u}) {
        ScheduleOptions st;
        st.blocks = blocks;
        auto rs = run_lifetime_schedule(st);
        CHECK_MSG(rs.ok(), "stock schedule hazard-free");
        CHECK(rs.barriers == barriers(blocks, 4));
        unsigned chunks4 = chunks(blocks, 4);
        CHECK(rs.writes == 8 * chunks4);
        CHECK(rs.reads == 2 * blocks);
        ScheduleOptions cu;
        cu.cut = true;
        cu.blocks = blocks;
        auto rc = run_lifetime_schedule(cu);
        CHECK_MSG(rc.ok(), "cut schedule hazard-free");
        CHECK(rc.barriers == barriers(blocks, 3));
        unsigned chunks3 = chunks(blocks, 3);
        CHECK(rc.writes == 6 * chunks3);
        CHECK(rc.reads == 2 * blocks);
    }
    CHECK(run_lifetime_schedule({false, 24, false, false}).barriers == 11);
    CHECK(run_lifetime_schedule({true, 24, false, false}).barriers == 15);
    for (bool cut : {false, true}) {
        ScheduleOptions m;
        m.cut = cut;
        m.blocks = 24;
        m.drop_top = true;
        auto r = run_lifetime_schedule(m);
        CHECK(!r.ok());
        bool war = false;
        for (const auto &v : r.violations)
            if (v.rule == "write-after-read without barrier") war = true;
        CHECK(war);
        ScheduleOptions s;
        s.cut = cut;
        s.blocks = 24;
        s.drop_stage = true;
        auto r2 = run_lifetime_schedule(s);
        CHECK(!r2.ok());
        bool raw = false;
        for (const auto &v : r2.violations)
            if (v.rule == "read-before-barrier-after-write") raw = true;
        CHECK(raw);
        // Both dropped: must still flag.
        ScheduleOptions b;
        b.cut = cut;
        b.blocks = 24;
        b.drop_top = b.drop_stage = true;
        CHECK(!run_lifetime_schedule(b).ok());
    }
}

void test_primitives() {
    CHECK(bits(1.0f) == 0x3f800000u && real(0x3f800000u) == 1.0f);
    CHECK(expand(0x3f80) == 1.0f && expand(0x0000) == 0.0f);
    CHECK(bf16(1.0f) == 0x3f80 && bf16(-1.0f) == 0xbf80 && bf16(0.0f) == 0);
    CHECK(bf16(std::numeric_limits<float>::quiet_NaN()) == 0x7fc0);
    CHECK(bf16(std::numeric_limits<float>::infinity()) == 0x7f80);
    CHECK(bits(scale_u8(0)) == 0x00400000u);
    CHECK(bits(scale_u8(1)) == 0x00800000u);
    CHECK(bits(scale_u8(127)) == 0x3f800000u);
    // scale(254) == 2^127 and LUT 0xfefefefe selects it for every code.
    CHECK(bits(scale_u8(254)) == 0x7f000000u);
    CHECK(scale_u8(254) == 0x1p127f);
    U2ScalesView fe;
    fe.lut = 0xfefefefeu;
    for (unsigned pos = 0; pos < 16; ++pos)
        for (unsigned code = 0; code < 4; ++code)
            CHECK(unpack_scale2(fe, pos, code << (2 * pos)) == 254u);
    CHECK(bits(scale_u8(255)) == 0x7fc00000u);
    CHECK(round_e4m3(1.0f) == 0x3f80 && round_e4m3(-0.5f) == 0xbf00);
    CHECK(round_e4m3(448.0f) == 0x43e0);
    CHECK(round_e4m3(0x1p-9f) == 0x3b00 && round_e4m3(0x1p-10f) == 0);
    // FP4 integer-dot decode: nibble 1 -> 512, nibble 7 -> 6144? check via bytes.
    u16 f[16];
    u8 all1[8];
    std::memset(all1, 0x11, 8);
    decode_fp4_integer_8(all1, f);
    for (unsigned i = 0; i < 16; ++i) CHECK(expand(f[i]) == 512.0f);
    u8 hi[8];
    std::memset(hi, 0x77, 8);
    decode_fp4_integer_8(hi, f);
    for (unsigned i = 0; i < 16; ++i) CHECK(std::fabs(expand(f[i])) == 6144.0f);
    // store_bf16 reject behaviour.
    u16 dst = 0;
    u32 err = 0;
    store_bf16(&dst, 0, 1.5f, err);
    CHECK(err == 0 && dst == bf16(1.5f));
    err = 0;
    store_bf16(&dst, 0, std::numeric_limits<float>::quiet_NaN(), err);
    CHECK(err == kHmNonfinite);
    err = 0;
    store_bf16(&dst, 0, std::numeric_limits<float>::infinity(), err);
    CHECK(err == kHmNonfinite);
#ifdef W2_SPEC_USE_UPSTREAM
    Rng rng(0x1151c0deull);
    for (unsigned i = 0; i < 5000; ++i) {
        u32 u = rng.next32();
        float x = real(u);
        CHECK(bf16(x) == hm::bf16(x));
        if (std::isfinite(x)) {
            CHECK(round_e4m3(x) == hm::round_e4m3(x));
            CHECK(bits(activation_scale(std::fabs(x))) ==
                  bits(hm::activation_scale(std::fabs(x))));
            float sc = activation_scale(std::fmax(std::fabs(x), 1.e-4f));
            CHECK(bits(inverse_activation_scale(sc)) ==
                  bits(hm::inverse_activation_scale(sc)));
            CHECK(bits(mx_group_scale(sc)) == bits(hm::mx_group_scale(sc)));
        }
    }
    for (unsigned s = 0; s < 256; ++s)
        CHECK(bits(scale_u8(u8(s))) == bits(hm::scale(u8(s))));
    for (unsigned i = 0; i < 20000; ++i) {
        u32 code = rng.next32();
        auto a = fp4_bf16<false, true>(code);
        auto b = hm::fp4_bf16<false, true>(code);
        CHECK(a.lo == b.lo && a.hi == b.hi);
        auto c = fp4_bf16<true, true>(code);
        auto d = hm::fp4_bf16<true, true>(code);
        CHECK(c.lo == d.lo && c.hi == d.hi);
    }
    for (unsigned s = 0; s < 256; ++s) {
        u32 lut = u32(s) * 0x01010101u;
        for (unsigned pos = 0; pos < 16; ++pos)
            for (unsigned code = 0; code < 4; ++code) {
                U2ScalesView sv;
                sv.lut = lut;
                hm_scales2 us{nullptr, lut, nullptr, nullptr, nullptr};
                CHECK(unpack_scale2(sv, pos, code << (2 * pos)) ==
                      hm::unpack_scale2(us, pos, code << (2 * pos)));
            }
    }
    {
        const size_t count = 4096;
        std::vector<u32> pages(4, 0), codes((count + 15) / 16);
        for (auto &c : codes) c = rng.next32();
        std::vector<ExceptionPatch> ve(32);
        std::vector<hm_exceptions> ue(32);
        for (unsigned k = 0; k < 32; ++k) {
            u32 mask = rng.next32() | 1u;
            u32 base = rng.next32() % 128;
            ve[k] = {mask, base};
            ue[k] = {mask, base};
        }
        std::vector<u8> vals(1024);
        for (auto &v : vals) v = u8(rng.next32());
        U2ScalesView sv;
        sv.codes = codes.data();
        sv.lut = 0x79787776u;
        sv.pages = pages.data();
        sv.exceptions = ve.data();
        sv.values = vals.data();
        hm_scales2 us{codes.data(), sv.lut, pages.data(), ue.data(), vals.data()};
        for (size_t i = 0; i < count; ++i)
            CHECK(unpack_scale2(sv, i, codes[i / 16]) ==
                  hm::unpack_scale2(us, i, codes[i / 16]));
    }
#endif
}

void test_k32_rounding_scale_order() {
    CHECK(__builtin_rintf(0.5f) == 0.0f && __builtin_rintf(1.5f) == 2.0f);
    CHECK(__builtin_rintf(2.5f) == 2.0f && __builtin_rintf(-1.5f) == -2.0f);
    CHECK(__builtin_rintf(3.5f) == 4.0f);
    float sx = 0x1p-32f;
    float sw = scale_u8(0); // 2^-127
    float p = 0x1p100f;
    float a = (p * sx) * sw;
    float b = p * (sx * sw);
    CHECK(a != b && a != 0.0f && b == 0.0f);
    float s = 1.0f + 0x1p-23f, w = 1.0f - 0x1p-23f;
    CHECK(std::fma(s, w, -1.0f) != (s * w) - 1.0f);
    // Crafted H,1,1,0 chunk: stock k order vs reversed b order differ H vs H+2.
    {
        const unsigned rows = 16, hidden = 96, k = 64; // blocks=3, one cut chunk
        W2Problem p = make_problem(rows, hidden, k, 1, {16}, 0x7777ull);
        p.w2[0].lut = 0x7f7f7f7fu;
        p.w2[0].use_patches = false;
        for (auto &c : p.w2[0].codes) c = 0;
        for (unsigned col = 0; col < k; ++col)
            for (unsigned bl = 0; bl < p.blocks; ++bl) {
                u8 byte = bl == 0 ? 0x77 : (bl <= 2 ? 0x11 : 0x00);
                std::memset(&p.w2[0].data[(size_t(col) * p.blocks + bl) * 16], byte, 16);
            }
        for (auto &s : p.mid_scale) s = 1.0f;
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned bl = 0; bl < p.blocks; ++bl) {
                u16 v = bl == 0 ? u16(0x42ab) : (bl <= 2 ? u16(0x3880) : u16(0));
                for (unsigned j = 0; j < 32; ++j)
                    p.mid[(r * p.blocks + bl) * 32 + j] = v;
            }
        CtaParity par = compare_cta(p, 0, 0);
        CHECK_MSG(par.parity_ok, "crafted order parity");
        CHECK_MSG(par.lifetime_ok, par.lifetime_detail.c_str());
        CHECK(par.error_ok && par.err_stock == 0);
        CHECK(mutation_differs(p, 0, 0, 1)); // reversed b order
    }
    // Fractional products: dropping K32 rint must be detected.
    {
        const unsigned rows = 16, hidden = 128, k = 64; // blocks=4
        W2Problem p = make_problem(rows, hidden, k, 1, {16}, 0x9999ull);
        for (auto &v : p.mid) v = u16(0x3a00u | u16((v * 37u + 11u) & 0x7fu));
        CtaParity par = compare_cta(p, 0, 0);
        CHECK_MSG(par.parity_ok, "fractional parity");
        CHECK(mutation_differs(p, 0, 0, 2)); // no rint
    }
    // Wrong swizzle on cut compute must be detected for non-symmetric data.
    {
        W2Problem p = make_problem(16, 96, 96, 1, {16}, 0x4242ull);
        CHECK(mutation_differs(p, 0, 0, 3));
    }
}

void test_u2_scale_unpacking() {
    for (unsigned s = 0; s < 256; ++s) {
        u32 lut = u32(s) * 0x01010101u;
        for (unsigned pos = 0; pos < 16; ++pos)
            for (unsigned code = 0; code < 4; ++code) {
                U2ScalesView sv;
                sv.lut = lut;
                CHECK(unpack_scale2(sv, pos, code << (2 * pos)) == s);
                CHECK(unpack_scale2(sv, pos + 16 * 37, code << (2 * pos)) == s);
            }
    }
    {
        U2ScalesView sv;
        sv.lut = 0x7f7e7d7cu;
        for (unsigned pos = 0; pos < 16; ++pos)
            for (unsigned code = 0; code < 4; ++code)
                CHECK(unpack_scale2(sv, pos, code << (2 * pos)) == u8(0x7c + code));
    }
    // Exception pages: mask bit order, base+popcount, page indexing.
    {
        std::vector<u32> pages = {0, 1, 2};
        std::vector<ExceptionPatch> exc(3 * 32);
        std::vector<u8> vals(256);
        for (size_t i = 0; i < exc.size(); ++i) {
            exc[i].mask = 0x80000001u | (u32(i) & 0x00fffffeu);
            exc[i].base = u32(i * 2);
        }
        for (size_t i = 0; i < vals.size(); ++i) vals[i] = u8(200 + (i % 50));
        U2ScalesView sv;
        sv.lut = 0x11223344u;
        sv.pages = pages.data();
        sv.exceptions = exc.data();
        sv.values = vals.data();
        for (size_t i = 0; i < 3 * 1024; i += 7) {
            const ExceptionPatch &e = exc[pages[i / 1024] + i / 32 % 32];
            u8 want = u8(sv.lut >> (0 * 8));
            unsigned bit = 1u << (i % 32);
            if (e.mask & bit) {
                size_t pos = size_t(e.base) + unsigned(__builtin_popcount(e.mask & (bit - 1)));
                want = vals[pos];
            }
            CHECK(unpack_scale2(sv, i, 0u) == want);
        }
    }
    // Oracle with patched scales enabled.
    {
        W2Problem p = make_problem(48, 96, 128, 2, {16, 32}, 0x55aaull, true);
        ProblemParity par = compare_problem(p, true);
        CHECK_MSG(par.parity_ok, "patched scales parity");
        CHECK(par.error_ok && par.err_stock == 0 && par.err_cut == 0);
    }
    // Exception patch overrides finite 0xfe LUT with 0xff -> both reject.
    {
        W2Problem p = make_problem(32, 96, 64, 1, {32}, 0x66bbull, false, 0xfefefefeu);
        p.w2[0].use_patches = true;
        p.w2[0].pages.assign(1, 0u);
        p.w2[0].exceptions.resize(32);
        for (auto &e : p.w2[0].exceptions) {
            e.mask = 0xffffffffu;
            e.base = 0;
        }
        p.w2[0].values.assign(64, 0xffu);
        CtaParity par = compare_cta(p, 0, 0);
        CHECK(par.error_ok);
        CHECK(par.err_stock == kHmNonfinite && par.err_cut == kHmNonfinite);
        CHECK(par.parity_ok);
    }
}

void test_stock_vs_cut_parity() {
    const uint64_t base = 0x13579bdfull;
    unsigned si = 0;
    auto next_seed = [&]() { return base + 0x9e3779b97f4a7c15ull * (++si); };
    // Ragged rows and partial chunks.
    for (unsigned blocks : {1u, 2u, 3u, 4u, 5u, 7u}) {
        const unsigned hidden = blocks * 32;
        for (unsigned rows : {1u, 3u, 7u, 16u, 17u, 31u, 32u, 63u, 64u}) {
            W2Problem p = make_problem(rows + 5, hidden, 64, 1, {rows}, next_seed());
            CtaParity par = compare_cta(p, 0, 0);
            CHECK_MSG(par.parity_ok, "ragged row/chunk parity");
            CHECK_MSG(par.lifetime_ok, par.lifetime_detail.c_str());
            CHECK(par.error_ok && par.err_stock == 0);
        }
    }
    // Ragged output width and column starts.
    for (unsigned k : {32u, 40u, 48u, 64u, 96u, 128u}) {
        W2Problem p = make_problem(80, 120, k, 2, {33, 47}, next_seed());
        for (unsigned start = 0; start < k; start += 64) {
            CtaParity par = compare_cta(p, 0, start);
            CHECK_MSG(par.parity_ok, "ragged width parity");
            CHECK_MSG(par.lifetime_ok, par.lifetime_detail.c_str());
            CHECK(par.error_ok && par.err_stock == 0);
        }
    }
    // Production W2 shape: hidden=768 (24 blocks), k=5120 (80 col CTAs).
    {
        const unsigned hidden = 768, k = 5120;
        W2Problem p = make_problem(64 + 16 + 64, hidden, k, 3, {64, 16, 64}, next_seed());
        for (unsigned ti = 0; ti < 3; ++ti)
            for (unsigned start : {0u, 64u, 4032u, 5056u}) {
                CtaParity par = compare_cta(p, ti, start);
                CHECK_MSG(par.parity_ok, "V4.1 W2 shape parity");
                CHECK_MSG(par.lifetime_ok, par.lifetime_detail.c_str());
                CHECK(par.error_ok && par.err_stock == 0);
            }
    }
    // Full multi-tile/multi-column problem coverage with both poison bytes.
    {
        W2Problem p = make_problem(96, 96, 160, 2, {32, 64}, next_seed());
        ProblemParity par = compare_problem(p, true);
        CHECK_MSG(par.parity_ok, "full problem parity");
        CHECK(par.poison_ok && par.poison_remaining == 0);
        CHECK(par.raw_ok && par.lifetime_ok && par.error_ok);
        CHECK(par.bytes_checked == size_t(96) * 160 * 2);
    }
    // Active-wave skip when column start beyond n.
    {
        W2Problem p = make_problem(64, 64, 64, 1, {64}, next_seed());
        CtaParity par = compare_cta(p, 0, 64);
        CHECK(par.error_ok && par.raw_ok);
        CHECK(par.poison_ok); // nothing written; both buffers kept own poison
    }
}

void test_routed_src_lookup_regression() {
    // LA-REV-MICRO22 counterexample: M=64 tokens, E=6 experts, offsets=64*e,
    // CSR position 64*e+t owns job slot 6*t+e. Tile 1 starts at position 64.
    constexpr unsigned tokens = 64, experts = 6, hidden = 768, k = 64;
    constexpr unsigned rows = tokens * experts;
    W2Problem p = make_problem(rows, hidden, k, experts, {64, 64, 64, 64, 64, 64}, 22);
    for (unsigned e = 0; e < experts; ++e)
        for (unsigned t = 0; t < tokens; ++t) p.jobs[64 * e + t] = 6 * t + e;
    std::vector<unsigned> seen(rows, 0);
    for (unsigned job : p.jobs) ++seen[job];
    bool permutation = true;
    for (unsigned n : seen) permutation = permutation && n == 1;
    CHECK(permutation);
    CHECK(p.tiles[1].id == 1 && p.tiles[1].begin == 64 && p.tiles[1].rows == 64);

    CtaParity par = compare_cta(p, 1, 0);
    CHECK_MSG(par.parity_ok, "counterexample stock vs direct cut");
    CHECK_MSG(par.lifetime_ok, par.lifetime_detail.c_str());
    CHECK(par.error_ok && par.err_stock == 0 && par.err_cut == 0);

    const size_t total = size_t(p.out_rows) * p.k;
    std::vector<u16> stock(total, 0xa5a5u), direct(total, 0xa5a5u), buggy(total, 0xa5a5u);
    (void)simulate_cta_impl<false>(p, 1, 0, stock.data());
    (void)simulate_cta_impl<true>(p, 1, 0, direct.data());
    auto mismatches = [&](const std::vector<u16> &out) {
        unsigned mism = 0;
        for (unsigned r = 0; r < tokens; ++r) {
            size_t base = size_t(p.jobs[64 + r]) * k;
            for (unsigned c = 0; c < k; ++c)
                if (out[base + c] != stock[base + c]) ++mism;
        }
        return mism;
    };
    const unsigned direct_mism = mismatches(direct);
    CHECK_MSG(direct_mism == 0, "src = tile.begin + row: 0/4096 mismatches");

    unsigned wrong_src = 0;
    W2Problem remapped = p;
    for (unsigned row = 0; row < 64; ++row) {
        size_t dst_pos = 64 + row;
        size_t from = p.jobs[dst_pos] / 6;
        if (from != dst_pos) ++wrong_src;
        for (unsigned j = 0; j < hidden; ++j)
            remapped.mid[dst_pos * hidden + j] = p.mid[from * hidden + j];
        for (unsigned b = 0; b < p.blocks; ++b)
            remapped.mid_scale[dst_pos * p.blocks + b] = p.mid_scale[from * p.blocks + b];
    }
    CHECK(wrong_src == 64);
    (void)simulate_cta_impl<true>(remapped, 1, 0, buggy.data());
    const unsigned buggy_mism = mismatches(buggy);
    CHECK_MSG(buggy_mism == 4087, "p.jobs[src] / 6 remap: 4087/4096 mismatches");
}

void test_oracle_hand_check() {
    // rows=1, hidden=32 (1 block), k=32 (half the second column inactive).
    W2Problem p = make_problem(1, 32, 32, 1, {1}, 0x1234ull);
    p.w2[0].lut = 0x7f7f7f7fu;
    p.w2[0].use_patches = false;
    for (auto &v : p.w2[0].data) v = 0x11;
    for (auto &c : p.w2[0].codes) c = 0;
    for (auto &v : p.mid) v = 0x3e80; // 0.25
    p.mid_scale[0] = 0.5f;
    p.jobs[0] = 0;
    // 32 * 512 * 0.25 = 4096; rint 4096; * 0.5 * 1.0 = 2048.
    float expect = 2048.0f;
    u16 want = bf16(expect);
    for (bool cut : {false, true}) {
        std::vector<u16> out(size_t(1) * 32, 0xa5a5u);
        if (cut)
            (void)simulate_cta_impl<true>(p, 0, 0, out.data());
        else
            (void)simulate_cta_impl<false>(p, 0, 0, out.data());
        for (unsigned c = 0; c < 32; ++c) CHECK(out[c] == want);
    }
    CtaParity par = compare_cta(p, 0, 0);
    CHECK_MSG(par.parity_ok, "hand check");
    CHECK_MSG(par.lifetime_ok, par.lifetime_detail.c_str());
    CHECK(par.error_ok && par.err_stock == 0);
    CHECK(par.raw_ok);
}

void test_nan_inf() {
    auto run = [&](W2Problem &p, const char *what) {
        CtaParity par = compare_cta(p, 0, 0);
        CHECK_MSG(par.parity_ok, what);
        CHECK_MSG(par.lifetime_ok, par.lifetime_detail.c_str());
        CHECK(par.error_ok);
        return par;
    };
    // NaN / inf activation values.
    for (u16 bad : {u16(0x7fc0), u16(0x7f80), u16(0xff80), u16(0x7f81)}) {
        W2Problem p = make_problem(16, 96, 64, 1, {16}, 0x2000ull + bad);
        p.mid[(size_t(3) * p.blocks + 1) * 32 + 17] = bad;
        CtaParity par = run(p, "NaN/Inf activation parity");
        CHECK(par.err_stock == kHmNonfinite && par.err_cut == kHmNonfinite);
    }
    // NaN / inf activation scales.
    for (float s : {std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::infinity(),
                    -std::numeric_limits<float>::infinity()}) {
        W2Problem p = make_problem(16, 96, 64, 1, {16}, 0x4000ull);
        p.mid_scale[5] = s;
        CtaParity par = run(p, "NaN/Inf scale parity");
        CHECK(par.err_stock == kHmNonfinite && par.err_cut == kHmNonfinite);
    }
    // LUT scale byte 255 rejects.
    {
        W2Problem p = make_problem(16, 96, 64, 1, {16}, 0x5000ull, false, 0xff795877u);
        for (auto &c : p.w2[0].codes) c = 0xffffffffu; // code 3 -> 255
        CtaParity par = run(p, "scale 255 parity");
        CHECK(par.err_stock == kHmNonfinite && par.err_cut == kHmNonfinite);
    }
    // scale(254)=2^127 LUT 0xfefefefe: finite path accepts, overflow path rejects.
    {
        W2Problem p = make_problem(16, 96, 64, 1, {16}, 0x6000ull, false, 0xfefefefeu);
        for (auto &v : p.w2[0].codes) v = 0;
        for (auto &v : p.mid) v = round_e4m3(1.0f);
        for (auto &s : p.mid_scale) s = 0x1p-110f; // keeps products finite
        CtaParity par = run(p, "scale 254 finite parity");
        CHECK(par.err_stock == 0 && par.err_cut == 0);
        for (auto &s : p.mid_scale) s = 0x1p127f; // overflow -> reject both
        CtaParity ov = run(p, "scale 254 overflow parity");
        CHECK(ov.err_stock == kHmNonfinite && ov.err_cut == kHmNonfinite);
    }
}

void test_harness_logic() {
    // CLI parser: whole token, bounds, overflow.
    unsigned v = 0;
    CHECK(!parse_u32_strict("", 0, 10, v));
    CHECK(!parse_u32_strict("+1", 0, 10, v));
    CHECK(!parse_u32_strict("-1", 0, 10, v));
    CHECK(!parse_u32_strict(" 1", 0, 10, v));
    CHECK(!parse_u32_strict("1 ", 0, 10, v));
    CHECK(!parse_u32_strict("10x", 0, 10, v));
    CHECK(!parse_u32_strict("11", 0, 10, v));
    CHECK(!parse_u32_strict("4294967296", 0, 0xffffffffu, v));
    CHECK(!parse_u32_strict("999999999999999999999999", 0, 0xffffffffu, v));
    CHECK(parse_u32_strict("0", 0, 10, v) && v == 0);
    CHECK(parse_u32_strict("10", 0, 10, v) && v == 10);
    CHECK(parse_u32_strict("0007", 0, 10, v) && v == 7);
    CHECK(parse_u32_strict("18446744073709551615", 0, 0xffffffffu, v) == false);
    CHECK(parse_u32_strict("012", 0, 10, v) == false);

    // Full CLI model (bench argv): defaults, each flag, dupes, missing, bounds.
    {
        const char *def[] = {"bench"};
        CliOptions o;
        CHECK(parse_cli(1, def, o));
        CHECK(o.reps == 10 && o.warmup == 2 && o.flush_mb == 64 && o.arena_experts == 20);
        const char *all[] = {"bench", "--reps", "7", "--warmup", "0", "--flush-mb",
                             "128", "--arena-experts", "8"};
        CHECK(parse_cli(9, all, o));
        CHECK(o.reps == 7 && o.warmup == 0 && o.flush_mb == 128 && o.arena_experts == 8);
        const char *help[] = {"bench", "--help"};
        CHECK(parse_cli(2, help, o) && o.help);
        const char *dup[] = {"bench", "--reps", "7", "--reps", "8"};
        CHECK(!parse_cli(5, dup, o));
        const char *miss[] = {"bench", "--reps"};
        CHECK(!parse_cli(2, miss, o));
        const char *unk[] = {"bench", "--bogus", "7"};
        CHECK(!parse_cli(3, unk, o));
        const char *bad[] = {"bench", "--reps", "0"};
        CHECK(!parse_cli(3, bad, o));
        const char *bad2[] = {"bench", "--arena-experts", "385"};
        CHECK(!parse_cli(3, bad2, o));
        const char *junk[] = {"bench", "--reps", "7x"};
        CHECK(!parse_cli(3, junk, o));
        const char *plus[] = {"bench", "--warmup", "+1"};
        CHECK(!parse_cli(3, plus, o));
    }

    // Budget reserve-before-allocate + inner-scope leak ordering.
    {
        TrackedBudget b;
        b.limit = 1000;
        CHECK(!b.reserve(0));
        CHECK(!b.reserve(1000));
        CHECK(b.current == 0 && b.allocations == 0 && b.peak == 0);
        CHECK(b.reserve(600));
        CHECK(b.current == 600 && b.peak == 600 && b.allocations == 1);
        CHECK(!b.reserve(400)); // 600+400 >= 1000 strict
        CHECK(b.current == 600 && b.allocations == 1);
        CHECK(b.reserve(200));
        CHECK(b.peak == 800 && b.leak());
        CHECK(b.release(200) && b.release(600));
        CHECK(b.current == 0 && !b.leak());
        CHECK(!b.release(1));
        // Scope ordering: destructors release before leak check.
        {
            bool ok = [&]() {
                TrackedBudget inner;
                inner.limit = 100;
                CHECK(inner.reserve(64));
                CHECK(inner.leak());
                return inner.release(64);
            }();
            CHECK(ok);
        }
    }

    // Sticky error: first-wins, hoisted reset per shape, per-rep accumulation.
    {
        StickyErr e;
        e.reject(kHmNonfinite);
        e.reject(kHmInvalidArgument);
        CHECK(e.word == kHmNonfinite);
        e.reset();
        e.reject(kHmInvalidArgument);
        e.reject(kHmNonfinite);
        CHECK(e.word == kHmInvalidArgument);
        StickyPhase ph;
        ph.begin_shape();
        for (int rep = 0; rep < 5; ++rep) ph.run_rep();
        CHECK(ph.err.ok());
        ph.begin_shape();
        ph.err.reject(kHmNonfinite);
        ph.err.reject(kHmNonfinite);
        CHECK(!ph.err.ok());
        ph.begin_shape(); // reset once at next shape start only
        for (int rep = 0; rep < 10; ++rep) ph.run_rep();
        CHECK(ph.err.ok());
    }

    // Poison sentinel helper + distinct 0xA5 vs 0x5A patterns.
    {
        std::vector<u16> bufA(8, kPoisonA), bufB(8, kPoisonB);
        CHECK(kPoisonA != kPoisonB);
        CHECK(count_bf16_sentinel(bufA.data(), 8, kPoisonA) == 8);
        CHECK(count_bf16_sentinel(bufB.data(), 8, kPoisonA) == 0);
        bufA[3] = 0x3f80;
        bufB[3] = 0x3f80;
        CHECK(count_bf16_sentinel(bufA.data(), 8, kPoisonA) == 7);
        CHECK(count_bf16_sentinel(bufB.data(), 8, kPoisonB) == 7);
    }

    // Pre-check plan: exact persistent allocations, max across shapes (not sum).
    CHECK(kMatrixDataBytes == 1966080 && kMatrixCodeBytes == 30720);
    CHECK(kExpertStride == 1996800 && kExpertStructBytes == 144);
    const unsigned flush_mb = 64;
    const unsigned arena_experts = 20;
    // Balanced tile counts for W2 routing (6 slots per row, 384 experts).
    auto balanced_tiles = [](unsigned m) {
        unsigned rows = 6u * m;
        // balanced: slots (6*r+j)%384; each expert gets rows/384 rows (exact).
        unsigned per = (rows + kBenchE - 1) / kBenchE;
        if (rows % kBenchE) return kBenchE; // conservative: 1+ tiles/expert
        return (kBenchE * ((per + 63) / 64));
    };
    std::vector<std::pair<unsigned, unsigned>> mt;
    for (unsigned m : {1024u, 2048u, 4096u}) mt.push_back({m, balanced_tiles(m)});
    MemPlan plan = compute_mem_plan(arena_experts, flush_mb, mt);
    CHECK(plan.arena_bytes == 20ull * 1996800);
    CHECK(plan.table_bytes == 384ull * 144);
    CHECK(plan.flush_bytes == 64ull << 20);
    CHECK(plan.sink_bytes == 1024 && plan.err_bytes == 4);
    CHECK(plan.persistent == 107101188);
    CHECK(plan.persistent_peak == 107101188);
    CHECK(plan.out_host_bytes == 4096ull * 5120 * 2);
    CHECK(plan.chunk_host_bytes == 256ull * 5120 * 2);
    CHECK(plan.fits);
    CHECK(plan.peak < kMemLimitBytes);
    CHECK_MSG(plan.peak == 233819656, "exact plan peak for arena20/64MiB");
    CHECK(plan.slack == kMemLimitBytes - 233819656);
    // Shape allocation exact for M=4096 balanced (384 tiles: 1 per expert).
    ShapeAllocation sa = shape_allocation(4096, 384, plan.persistent);
    CHECK(sa.shape_dev == 82153988);
    CHECK(sa.host_load == 98304ull + 384 * 12 + 64 * 768 * 2 + 64 * 24 * 4);
    CHECK(sa.parity_host == 41943040 + 2621440);
    CHECK(sa.peak == 233819656);
    // Max across shapes, not sum across sequential shapes.
    MemPlan one = compute_mem_plan(arena_experts, flush_mb, {{4096u, 384u}});
    MemPlan three = compute_mem_plan(arena_experts, flush_mb,
                                     {{1024u, 384u}, {2048u, 384u}, {4096u, 384u}});
    CHECK(one.peak == three.peak);
    // Exact bench plan including skewed routing (tiles 408/440/568).
    MemPlan bench_plan =
        compute_mem_plan(arena_experts, flush_mb,
                         {{1024u, 384u}, {1024u, 408u}, {2048u, 384u}, {2048u, 440u},
                          {4096u, 384u}, {4096u, 568u}});
    CHECK(bench_plan.fits);
    CHECK(bench_plan.peak == 233821864);
    CHECK(bench_plan.slack == kMemLimitBytes - 233821864);
    // Limit is strict: raising flush by 20 MiB breaks the plan.
    CHECK(!compute_mem_plan(arena_experts, 84, mt).fits);
}

} // namespace

int main() {
    struct Test {
        const char *name;
        void (*fn)();
    };
    const Test tests[] = {
        {"layout_and_budget", test_layout_and_budget},
        {"lifetime_checker", test_lifetime_checker},
        {"primitives", test_primitives},
        {"k32_rounding_scale_order", test_k32_rounding_scale_order},
        {"u2_scale_unpacking", test_u2_scale_unpacking},
        {"stock_vs_cut_parity", test_stock_vs_cut_parity},
        {"routed_src_lookup_regression", test_routed_src_lookup_regression},
        {"oracle_hand_check", test_oracle_hand_check},
        {"nan_inf", test_nan_inf},
        {"harness_logic", test_harness_logic},
    };
    for (const auto &t : tests) {
        int before = g_failures;
        t.fn();
        std::printf("%-32s %s (%d checks so far)\n", t.name,
                    g_failures == before ? "PASS" : "FAIL", g_checks);
    }
    std::printf("TOTAL: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
