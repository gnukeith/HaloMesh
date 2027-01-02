// Host C++20 unit tests for the W13 BM64 U2 LDS stage-reuse specification,
// aliasing/lifetime checker, bank-conflict invariants and CPU bit-exact
// oracle. Builds with GCC -O2 -Wall -Wextra -Werror and Clang ASan+UBSan.
//
// Optional cross-checks against the upstream headers:
//   -DW13_SPEC_USE_UPSTREAM -I.../kernels/include -I.../kernels/hip
// includes formats.hpp and packed.hpp and compares our ported field-exact
// primitives against them across exhaustive / random sweeps.
#include "w13_bm64_v2_spec.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#ifdef W13_SPEC_USE_UPSTREAM
#include "formats.hpp"
#include "packed.hpp"
#endif

namespace {

using namespace w13v2;

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        ++g_checks;                                                                        \
        if (!(cond)) {                                                                     \
            ++g_failures;                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
        }                                                                                  \
    } while (0)

#define CHECK_MSG(cond, msg)                                                               \
    do {                                                                                   \
        ++g_checks;                                                                        \
        if (!(cond)) {                                                                     \
            ++g_failures;                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, #cond, msg); \
        }                                                                                  \
    } while (0)

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    uint32_t next32() { return uint32_t(next() >> 32); }
    float unit() { return float(next32() & 0xffffffu) / float(0x1000000u); }
};

u16 grid_bf16(float x) { return round_e4m3(x); }

float scale_from_peak(float peak) {
    return mx_group_scale(activation_scale(std::fmax(peak, 1.e-4f)));
}

U2Matrix make_u2_matrix(unsigned n, unsigned blocks, Rng &rng, bool with_patches) {
    U2Matrix m;
    const size_t scales_count = size_t(n) * blocks;
    m.data.resize(scales_count * 16);
    for (auto &b : m.data) b = u8(rng.next32());
    m.codes.resize((scales_count + 15) / 16);
    for (auto &c : m.codes) c = rng.next32();
    m.lut = 0x79787776u; // bytes 0x76..0x79 = finite scales
    if (with_patches) {
        m.use_patches = true;
        const size_t pages_count = (scales_count + 1023) / 1024;
        m.pages.assign(std::max<size_t>(pages_count, 1), 0u);
        m.exceptions.resize(32);
        for (unsigned k = 0; k < 32; ++k) {
            // Patch one or two bits per 32-value block; base stays in range.
            unsigned bit = k % 32;
            unsigned bit2 = (k * 7 + 3) % 32;
            m.exceptions[k].mask = (1u << bit) | (1u << bit2);
            m.exceptions[k].base = (k * 3) % 20;
        }
        m.values.resize(64);
        for (auto &v : m.values) v = u8(rng.next32() % 250u); // avoid 255 here
    }
    return m;
}

// Build a problem with one or more expert tiles.
W13Problem make_problem(unsigned m, unsigned k, unsigned hidden, unsigned experts,
                        const std::vector<ExpertTile> &tiles, uint64_t seed,
                        bool with_patches = false) {
    Rng rng(seed);
    W13Problem p;
    p.m = m;
    p.k = k;
    p.hidden = hidden;
    p.blocks = k / 32;
    p.act.resize(size_t(m) * k);
    for (auto &v : p.act) v = grid_bf16((int(rng.next32() % 4001) - 2000) / 1024.f);
    p.act_scale.resize(size_t(m) * p.blocks);
    for (auto &s : p.act_scale) s = scale_from_peak(0.05f + rng.unit());
    p.jobs.resize(size_t(6) * m);
    for (unsigned pos = 0; pos < 6 * m; ++pos)
        p.jobs[pos] = (pos % m) * 6 + (pos / m);
    p.routes.resize(size_t(6) * m);
    for (auto &r : p.routes) r = 0.2f + 0.6f * rng.unit();
    p.tiles = tiles;
    p.w1.reserve(experts);
    p.w3.reserve(experts);
    for (unsigned e = 0; e < experts; ++e) {
        p.w1.push_back(make_u2_matrix(hidden, p.blocks, rng, with_patches));
        p.w3.push_back(make_u2_matrix(hidden, p.blocks, rng, with_patches));
    }
    return p;
}

void test_layout_and_budget() {
    CHECK(sizeof(Strip) == 16);
    CHECK(sizeof(BfTile64) == 4096);
    CHECK(sizeof(ActTile64) == 4384);
    CHECK(sizeof(Tile64) == 4384);
    CHECK(sizeof(StockW13Shared) == 52608);
    CHECK(sizeof(V2W13Shared) == 35072);
    CHECK(sizeof(StockW2Shared) == 35072);
    CHECK(sizeof(V2W13Shared) <= 43520);
    CHECK(sizeof(V2W13Shared) == 8u * sizeof(Tile64));
    CHECK(sizeof(StockW13Shared) == 12u * sizeof(Tile64));
    CHECK(kPanelPayloadBytes == 4096);
    CHECK(kPanelScaleBytes == 256);
    CHECK(kPanelPaddingBytes == 32);

    // Occupancy: 2 -> 3 CTAs/WGP, 4 -> 6 waves/SIMD (+50%).
    CHECK(ctas_per_wgp_lds(52608) == 2);
    CHECK(ctas_per_wgp_lds(35072) == 3);
    CHECK(ctas_per_wgp_lds(43520) == 3);
    CHECK(ctas_per_wgp_lds(44032) == 2);
    CHECK(ctas_per_wgp_lds(32768) == 4);
    CHECK(lds_bytes_rounded(35072) == 35328);
    CHECK(resident_ctas(sizeof(StockW13Shared), kStockW13Vgpr) == 2);
    CHECK(resident_ctas(sizeof(V2W13Shared), kStockW13Vgpr) == 3);
    CHECK(waves_per_simd(2) == 4);
    CHECK(waves_per_simd(3) == 6);
    CHECK(10 * waves_per_simd(3) / waves_per_simd(2) == 15); // +50%
    // VGPR headroom for 3 CTAs/WGP: V <= 240 (roundup(240,24)=240 -> 6 waves).
    CHECK(vgpr_waves_per_simd(175) == 8);
    CHECK(vgpr_waves_per_simd(192) == 8);
    CHECK(vgpr_waves_per_simd(193) == 7);
    CHECK(vgpr_waves_per_simd(240) == 6);
    CHECK(vgpr_waves_per_simd(241) == 5);
    CHECK(ctas_per_wgp_vgpr(175) == 4);
    CHECK(ctas_per_wgp_vgpr(240) == 3);
    // Routed W2 BM64 stays 35,072 B -> 3 CTAs/WGP; 4 CTAs need <= 32,768 B.
    CHECK(ctas_per_wgp_lds(sizeof(StockW2Shared)) == 3);
    CHECK(sizeof(StockW2Shared) - 32768u == 2304u);
    CHECK(sizeof(StockW2Shared) - 32768u == 8u * (kPanelScaleBytes + kPanelPaddingBytes));

    // Bank-conflict invariants for the retained padding/layout.
    const char *why = nullptr;
    CHECK_MSG(check_bank_invariants(&why), why ? why : "ok");

    // Slot maps: V2 keeps a[0..3] and the first 4 weight tiles at the same
    // addresses as stock; only stock's second projection plane is dropped.
    auto stock = stock_slots();
    auto v2 = v2_slots();
    CHECK(stock.size() == 12);
    CHECK(v2.size() == 8);
    for (unsigned i = 0; i < 8; ++i) {
        CHECK(stock[i].begin == v2[i].begin);
        CHECK(stock[i].end == v2[i].end);
    }
    CHECK(v2.back().end == sizeof(V2W13Shared));
    CHECK(stock.back().end == sizeof(StockW13Shared));
    for (size_t i = 1; i < v2.size(); ++i)
        CHECK(v2[i].begin >= v2[i - 1].end);
    for (size_t i = 1; i < stock.size(); ++i)
        CHECK(stock[i].begin >= stock[i - 1].end);
}

void test_lifetime_checker() {
    for (unsigned chunks = 1; chunks <= 4; ++chunks) {
        ScheduleOptions stock;
        stock.phased = false;
        stock.chunks = chunks;
        auto rs = run_lifetime_schedule(stock);
        CHECK_MSG(rs.ok(), "stock schedule must be hazard-free");
        CHECK(rs.barriers == 2 * chunks - 1);
        CHECK(rs.writes == 12 * chunks);
        CHECK(rs.reads == 12 * chunks);

        ScheduleOptions v2;
        v2.phased = true;
        v2.chunks = chunks;
        auto rv = run_lifetime_schedule(v2);
        CHECK_MSG(rv.ok(), "v2 schedule must be hazard-free");
        CHECK(rv.barriers == 4 * chunks - 1);
        // Per chunk: q=0 writes A(4)+W(4), q=1 rewrites W(4) => 12 writes.
        CHECK(rv.writes == 12 * chunks);
        CHECK(rv.reads == 16 * chunks);
    }

    // Mutations must be rejected by the checker (two-edit sensitivity).
    {
        ScheduleOptions m;
        m.phased = true;
        m.chunks = 2;
        m.drop_projection_barrier = true;
        auto r = run_lifetime_schedule(m);
        CHECK(!r.ok());
        bool found = false;
        for (const auto &v : r.violations)
            if (v.rule == "write-after-read without barrier") found = true;
        CHECK(found);
    }
    {
        ScheduleOptions m;
        m.phased = true;
        m.chunks = 2;
        m.drop_stage_barrier = true;
        auto r = run_lifetime_schedule(m);
        CHECK(!r.ok());
        bool found = false;
        for (const auto &v : r.violations)
            if (v.rule == "read-before-barrier-after-write") found = true;
        CHECK(found);
    }
    {
        ScheduleOptions m;
        m.phased = true;
        m.chunks = 2;
        m.drop_q1_stage_barrier = true;
        auto r = run_lifetime_schedule(m);
        CHECK(!r.ok());
        bool found = false;
        for (const auto &v : r.violations)
            if (v.rule == "read-before-barrier-after-write") found = true;
        CHECK(found);
    }
    {
        ScheduleOptions m;
        m.phased = true;
        m.chunks = 2;
        m.drop_top_barrier = true;
        auto r = run_lifetime_schedule(m);
        CHECK(!r.ok());
        bool found = false;
        for (const auto &v : r.violations)
            if (v.rule == "write-after-read without barrier") found = true;
        CHECK(found);
    }
    // Stock mutations also trip the checker.
    {
        ScheduleOptions m;
        m.phased = false;
        m.chunks = 2;
        m.drop_stage_barrier = true;
        CHECK(!run_lifetime_schedule(m).ok());
    }
    {
        ScheduleOptions m;
        m.phased = false;
        m.chunks = 2;
        m.drop_top_barrier = true;
        CHECK(!run_lifetime_schedule(m).ok());
    }
}

void test_primitives() {
    CHECK(bits(1.0f) == 0x3f800000u);
    CHECK(real(0x3f800000u) == 1.0f);
    CHECK(expand(0x3f80) == 1.0f);
    CHECK(expand(0x0000) == 0.0f);
    CHECK(bf16(1.0f) == 0x3f80);
    CHECK(bf16(-1.0f) == 0xbf80);
    CHECK(bf16(0.0f) == 0x0000);
    CHECK(bf16(std::numeric_limits<float>::quiet_NaN()) == 0x7fc0);
    CHECK(bf16(std::numeric_limits<float>::infinity()) == 0x7f80);
    CHECK(scale_u8(0) == real(0x00400000u));
    CHECK(scale_u8(1) == real(0x00800000u));
    CHECK(scale_u8(127) == 1.0f);
    CHECK(scale_u8(254) == real(0x7f000000u));
    CHECK(scale_u8(254) == 0x1p127f);
    CHECK(bits(scale_u8(255)) == 0x7fc00000u);

    // round_e4m3 E4M3FN grid / saturation check.
    CHECK(round_e4m3(1.0f) == 0x3f80);
    CHECK(round_e4m3(1.5f) == 0x3fc0);
    CHECK(round_e4m3(-0.5f) == 0xbf00);
    CHECK(round_e4m3(0.0f) == 0x0000);
    CHECK(round_e4m3(0x1p-9f) == 0x3b00);
    CHECK(round_e4m3(0x1p-10f) == 0x0000); // below half of min subnormal
    CHECK(round_e4m3(448.0f) == 0x43e0);
    // E4M3 values used by the kernel are exact multiples of 2^-9.
    for (int i = -64; i <= 64; ++i) {
        u16 q = round_e4m3(float(i) * 0x1p-6f);
        CHECK((bits(expand(q)) & 0x0000ffffu) == 0);
    }

    CHECK(activation_scale(1.0f) == real(0x3b800000u)); // 2^-8
    CHECK(inverse_activation_scale(activation_scale(3.0f)) == 0x1p7f);
    CHECK(mx_group_scale(1.0f) == 0x1p-10f);
    CHECK(bits(mx_group_scale(activation_scale(2.0f))) == bits(0x1p-17f));
    // For any positive finite peak, activation_scale returns a power of two.
    for (float peak : {1.e-4f, 0.37f, 1.0f, 3.14159f, 448.0f}) {
        float s = activation_scale(std::fmax(peak, 1.e-4f));
        CHECK(s > 0.0f);
        CHECK((bits(s) & 0x007fffffu) == 0);
    }

    CHECK(swiglu(0.0f, 1.0f) == 0.0f);
    CHECK(swiglu(10.0f, 1.0f) > 0.0f);
    CHECK(projected_swiglu(100.0f, -100.0f) == projected_swiglu(10.0f, -10.0f));

    u32 err = 0;
    float v = finish_hidden(1.0f, 2.0f, 0.5f, err);
    CHECK(err == 0);
    CHECK(v == expand(bf16(projected_swiglu(1.0f, 2.0f) * 0.5f)));
    err = 0;
    (void)finish_hidden(std::numeric_limits<float>::quiet_NaN(), 1.0f, 1.0f, err);
    CHECK(err == kHmNonfinite);
    err = 0;
    (void)finish_hidden(1.0f, std::numeric_limits<float>::infinity(), 1.0f, err);
    CHECK(err == kHmNonfinite);

#ifdef W13_SPEC_USE_UPSTREAM
    // Field-exact cross-checks against the real headers.
    Rng rng(0x1151c0deull);
    for (unsigned i = 0; i < 5000; ++i) {
        u32 u = rng.next32();
        float f = real(u);
        CHECK(bf16(f) == hm::bf16(f));
        if (std::isfinite(f)) {
            CHECK(bits(round_e4m3(f)) == bits(hm::round_e4m3(f)));
            CHECK(bits(activation_scale(std::fabs(f))) == bits(hm::activation_scale(std::fabs(f))));
            float sc = activation_scale(std::fmax(std::fabs(f), 1.e-4f));
            CHECK(bits(inverse_activation_scale(sc)) == bits(hm::inverse_activation_scale(sc)));
            float op = (int(rng.next32() % 2001) - 1000) / 64.f;
            CHECK(bits(swiglu(f * 1e-3f, op)) == bits(hm::swiglu(f * 1e-3f, op)));
            CHECK(bits(projected_swiglu(f * 1e-3f, op)) ==
                  bits(hm::projected_swiglu(f * 1e-3f, op)));
        }
    }
    for (unsigned s = 0; s < 256; ++s) {
        CHECK(bits(scale_u8(u8(s))) == bits(hm::scale(u8(s))));
    }
    for (unsigned i = 0; i < 20000; ++i) {
        u32 code = rng.next32();
        auto a = fp4_bf16<false, true>(code);
        auto b = hm::fp4_bf16<false, true>(code);
        CHECK(a.lo == b.lo && a.hi == b.hi);
        auto c = fp4_bf16<true, true>(code);
        auto d = hm::fp4_bf16<true, true>(code);
        CHECK(c.lo == d.lo && c.hi == d.hi);
    }
    // Exhaustive low-nibble / high-nibble pairs for both halves.
    for (unsigned x = 0; x < 65536; ++x) {
        u32 code = (u32(x & 255u)) | ((u32(x >> 8) & 255u) << 8) |
                   (u32(rng.next32()) << 16);
        auto a = fp4_bf16<false, true>(code);
        auto b = hm::fp4_bf16<false, true>(code);
        CHECK(a.lo == b.lo && a.hi == b.hi);
    }
    // U2 unpack_scale2 matches packed.hpp for raw LUT and patched cases.
    for (unsigned s = 0; s < 256; ++s) {
        u32 lut = u32(s) * 0x01010101u;
        for (unsigned pos = 0; pos < 16; ++pos) {
            u32 word = 0u;
            for (unsigned code = 0; code < 4; ++code) {
                word = code << (2 * pos);
                U2ScalesView sv;
                sv.lut = lut;
                hm_scales2 us{nullptr, lut, nullptr, nullptr, nullptr};
                CHECK(unpack_scale2(sv, pos, word) == hm::unpack_scale2(us, pos, word));
            }
        }
    }
    {
        Rng r(0xabcdef01ull);
        const unsigned count = 4096;
        std::vector<u32> pages(4, 0), codes((count + 15) / 16);
        for (auto &c : codes) c = r.next32();
        std::vector<::hm_exceptions> ue(32);
        std::vector<ExceptionPatch> ve(32);
        for (unsigned k = 0; k < 32; ++k) {
            u32 mask = r.next32() | 1u;
            u32 base = r.next32() % 128;
            ue[k] = {mask, base};
            ve[k] = {mask, base};
        }
        std::vector<u8> vals(1024);
        for (auto &v : vals) v = u8(r.next32());
        // All pages point at exception group 0..3 (hm_exceptions pages).
        std::vector<u32> ue_pages(4, 0);
        U2ScalesView sv;
        sv.codes = codes.data();
        sv.lut = 0x79787776u;
        sv.pages = pages.data();
        sv.exceptions = ve.data();
        sv.values = vals.data();
        hm_scales2 us{codes.data(), sv.lut, pages.data(), ue.data(), vals.data()};
        for (size_t i = 0; i < count; ++i) {
            u8 a = unpack_scale2(sv, i, codes[i / 16]);
            u8 b = hm::unpack_scale2(us, i, codes[i / 16]);
            CHECK(a == b);
        }
        (void)ue_pages;
    }
#endif
}

void test_k32_rounding_and_scale_order() {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF // GCC rejects this pragma as unknown under -Werror.
#endif
    // __builtin_rintf: round-to-nearest-even at K32 boundary.
    CHECK(__builtin_rintf(0.5f) == 0.0f);
    CHECK(__builtin_rintf(1.5f) == 2.0f);
    CHECK(__builtin_rintf(2.5f) == 2.0f);
    CHECK(__builtin_rintf(-0.5f) == -0.0f);
    CHECK(__builtin_rintf(-1.5f) == -2.0f);
    CHECK(__builtin_rintf(-2.5f) == -2.0f);
    CHECK(__builtin_rintf(3.5f) == 4.0f);
    CHECK(__builtin_rintf(1.4999999f) == 1.0f);
    CHECK(bits(__builtin_rintf(1.0f)) == 0x3f800000u);

    // Scale-order sensitivity: (rint(p) * sx) * sw differs from
    // rint(p) * (sx * sw) for kernel-domain values (sx = mx_group_scale of
    // the minimum clamped peak, sw = scale(0) = 2^-127).
    float sx = mx_group_scale(activation_scale(0x1p-22f)); // ~2^-32
    float sw = scale_u8(0);
    CHECK(sw == 0x1p-127f);
    float p_rint = 0x1p100f; // exact integer
    float a = (p_rint * sx) * sw;
    float b = p_rint * (sx * sw);
    CHECK(a != b);
    CHECK(a != 0.0f);
    CHECK(b == 0.0f);
    // Kernel uses fmaf(s, sw, total): verify fused rounding vs separate.
    float s = 1.0f + 0x1p-23f, w = 1.0f - 0x1p-23f;
    float fused = std::fma(s, w, -1.0f);
    volatile float prod = s * w; // force the intermediate float rounding
    float separate = prod - 1.0f;
    CHECK(fused != separate);
    CHECK(fused == -0x1p-46f);
    CHECK(separate == 0.0f);

    // maximum<16> matches a full reduction of 16 values in the XOR tree order.
    for (int trial = 0; trial < 16; ++trial) {
        Rng rng(1000 + trial);
        float v[16];
        float want = 0.f;
        for (auto &x : v) {
            x = std::fabs(rng.unit() * 100.f);
            want = std::fmax(want, x);
        }
        v[7] = 1000.f;
        want = 1000.f;
        CHECK(maximum16(v) == want);
    }
}

void test_u2_scale_unpacking() {
    // All 256 LUT bytes, all 16 code positions, all 4 codes.
    for (unsigned s = 0; s < 256; ++s) {
        u32 lut = u32(s) * 0x01010101u;
        for (unsigned pos = 0; pos < 16; ++pos) {
            for (unsigned code = 0; code < 4; ++code) {
                u32 word = code << (2 * pos);
                U2ScalesView sv;
                sv.lut = lut;
                CHECK(unpack_scale2(sv, pos, word) == s);
                CHECK(unpack_scale2(sv, pos + 16 * 37, word) == s);
            }
        }
    }
    // Distinct byte per code selects the right LUT byte.
    {
        U2ScalesView sv;
        sv.lut = 0x7f7e7d7cu; // code 0 -> 0x7c, 1 -> 0x7d, 2 -> 0x7e, 3 -> 0x7f
        for (unsigned pos = 0; pos < 16; ++pos)
            for (unsigned code = 0; code < 4; ++code)
                CHECK(unpack_scale2(sv, pos, code << (2 * pos)) == u8(0x7c + code));
    }
    // Exception patch: bit ordering, base + popcount, and page indexing.
    {
        std::vector<u32> pages = {0, 1, 2};
        std::vector<ExceptionPatch> exceptions(3 * 32);
        std::vector<u8> values(256);
        for (size_t i = 0; i < exceptions.size(); ++i) {
            exceptions[i].mask = 0x80000001u | (u32(i) & 0x00fffffeu);
            exceptions[i].base = u32(i * 2);
        }
        for (size_t i = 0; i < values.size(); ++i) values[i] = u8(200 + (i % 50));
        U2ScalesView sv;
        sv.lut = 0x11223344u;
        sv.pages = pages.data();
        sv.exceptions = exceptions.data();
        sv.values = values.data();
        for (size_t i = 0; i < 3 * 1024; i += 7) {
            const ExceptionPatch &e = exceptions[pages[i / 1024] + i / 32 % 32];
            unsigned bit = 1u << (i % 32);
            u8 want = u8(sv.lut >> (0 * 8));
            if (e.mask & bit) {
                size_t pos = size_t(e.base) + unsigned(__builtin_popcount(e.mask & (bit - 1)));
                want = values[pos];
            }
            // pick code 0 for deterministic expectation
            CHECK(unpack_scale2(sv, i, 0u) == want);
        }
    }
    // Full oracle test with patched scales enabled.
    {
        std::vector<ExpertTile> tiles = {{0, 0, 16}};
        W13Problem p = make_problem(16, 128, 64, 1, tiles, 0x55aaull, true);
        CtaParity par = compare_cta(p, 0, 0);
        CHECK_MSG(par.parity_ok, "patched U2 scale parity");
        CHECK_MSG(par.lifetime_ok, par.lifetime_detail.c_str());
        CHECK(par.error_ok);
        CHECK(par.err_stock == 0);
    }
}

void test_stock_vs_v2_parity() {
    const std::uint64_t base_seed = 0x13579bdfull;
    unsigned seed_ix = 0;
    auto next_seed = [&]() { return base_seed + 0x9e3779b97f4a7c15ull * (++seed_ix); };

    // Tiny tile, partial blocks (blocks = 1, 2, 3, 5) and idempotent starts.
    for (unsigned blocks : {1u, 2u, 3u, 5u}) {
        const unsigned k = blocks * 32;
        for (unsigned rows : {1u, 3u, 7u, 16u, 17u, 31u, 32u, 63u, 64u}) {
            const unsigned m = 40;
            std::vector<ExpertTile> tiles = {{0, 5, rows}};
            W13Problem p = make_problem(m, k, 64, 1, tiles, next_seed());
            CtaParity par = compare_cta(p, 0, 0);
            CHECK_MSG(par.parity_ok, "stock/v2 parity ragged tile");
            CHECK_MSG(par.lifetime_ok, par.lifetime_detail.c_str());
            CHECK(par.error_ok);
            CHECK(par.err_stock == 0);
        }
    }

    // Multi-column CTA grid with ragged width (hidden = 32, 64, 96).
    for (unsigned hidden : {32u, 64u, 96u, 128u}) {
        const unsigned k = 160; // blocks = 5, not a multiple of depth 4
        const unsigned m = 64;
        std::vector<ExpertTile> tiles = {{0, 11, 33}, {1, 40, 64}};
        W13Problem p = make_problem(m, k, hidden, 2, tiles, next_seed());
        for (unsigned ti = 0; ti < tiles.size(); ++ti) {
            for (unsigned start = 0; start < hidden; start += 64) {
                CtaParity par = compare_cta(p, ti, start);
                CHECK_MSG(par.parity_ok, "stock/v2 parity ragged width");
                CHECK_MSG(par.lifetime_ok, par.lifetime_detail.c_str());
                CHECK(par.error_ok);
                CHECK(par.err_stock == 0);
            }
        }
    }

    // Real DeepSeek V4.1 W13 BM64 shape: K=5120 (blocks=160), hidden=768
    // (12 column CTAs), 64-row tile, plus balanced (16-row) and skewed (64-row)
    // tile shapes. Check first, middle, and last column CTAs bit-exactly.
    {
        const unsigned k = 5120, hidden = 768, m = 64;
        std::vector<ExpertTile> tiles = {{0, 0, 64}, {1, 0, 16}, {2, 64, 64}};
        W13Problem p = make_problem(m, k, hidden, 3, tiles, next_seed());
        // Populate jobs beyond tile 0 begin=0 by setting begin within 6*m.
        for (unsigned ti = 0; ti < tiles.size(); ++ti) {
            if (ti == 2) p.tiles[ti].begin = 6 * m - 64;
            for (unsigned start : {0u, 64u, 384u, 704u}) {
                CtaParity par = compare_cta(p, ti, start);
                CHECK_MSG(par.parity_ok, "stock/v2 parity V4.1 shape");
                CHECK_MSG(par.lifetime_ok, par.lifetime_detail.c_str());
                CHECK(par.error_ok);
                CHECK(par.err_stock == 0);
            }
        }
    }

    // Oracle sensitivity: reversing the K32 stage order or dropping the K32
    // rint must change outputs. Use tiny BF16 activations (extra mantissa
    // bits) so exact products are fractional and rint is observable.
    {
        const unsigned m = 16, k = 256, hidden = 64;
        std::vector<ExpertTile> tiles = {{0, 0, 16}};
        W13Problem p = make_problem(m, k, hidden, 1, tiles, next_seed());
        // Make activations non-E4M3 tiny BF16 values with fractional products
        // against 512-multiple weights (forced via bit patterns).
        for (size_t i = 0; i < p.act.size(); ++i) {
            // BF16 ~2^-11 * (1 + m/128) => 0x3a00 | (i % 128)
            p.act[i] = u16(0x3a00u | u16((i * 37u) & 0x7fu));
        }
        CtaParity par = compare_cta(p, 0, 0);
        CHECK_MSG(par.parity_ok, "non-grid BF16 parity");
        CHECK(par.lifetime_ok);
        CHECK(compare_stock_vs_mutation(p, 0, 0, 2)); // missing K32 rint
        // And the exact kernel-domain grid still matches stock == v2.
        W13Problem g = make_problem(m, k, hidden, 1, tiles, next_seed());
        CHECK(compare_cta(g, 0, 0).parity_ok);
    }
    // Oracle sensitivity to K32 stage order: craft terms H, 1, 1, 0 in the
    // single chunk so ((H + 1) + 1) != (((0 + 1) + 1) + H):
    // H = 32 * 6144 * 85.5 = 16,809,984 (ulp 2, tie-to-even at H+1),
    // 1 = 32 * 512 * 2^-14.
    {
        const unsigned m = 16, k = 128, hidden = 64; // blocks = 4
        std::vector<ExpertTile> tiles = {{0, 0, 16}};
        W13Problem p = make_problem(m, k, hidden, 1, tiles, 0x7777ull);
        p.w1[0].lut = 0x7f7f7f7fu; // scale(127) = 1.0
        p.w3[0].lut = 0x7f7f7f7fu;
        p.w1[0].use_patches = false;
        p.w3[0].use_patches = false;
        for (auto &c : p.w1[0].codes) c = 0;
        for (auto &c : p.w3[0].codes) c = 0;
        for (auto *mat : {&p.w1[0], &p.w3[0]}) {
            for (unsigned col = 0; col < hidden; ++col)
                for (unsigned b = 0; b < p.blocks; ++b) {
                    u8 byte = b == 0 ? 0x77 : ((b == 1 || b == 2) ? 0x11 : 0x00);
                    std::memset(&mat->data[(size_t(col) * p.blocks + b) * 16], byte, 16);
                }
        }
        for (auto &s : p.act_scale) s = 1.0f;
        for (unsigned row = 0; row < m; ++row)
            for (unsigned b = 0; b < p.blocks; ++b) {
                u16 v = b == 0 ? u16(0x42ab) : ((b == 1 || b == 2) ? u16(0x3880) : u16(0));
                for (unsigned j = 0; j < 32; ++j)
                    p.act[(size_t(row) * p.blocks + b) * 32 + j] = v;
            }
        CtaParity par = compare_cta(p, 0, 0);
        CHECK_MSG(par.parity_ok, "crafted stage-order parity");
        CHECK_MSG(par.lifetime_ok, par.lifetime_detail.c_str());
        CHECK(par.error_ok);
        CHECK(par.err_stock == 0);
        CHECK(compare_stock_vs_mutation(p, 0, 0, 1));
    }
}

void test_oracle_hand_check() {
    // 1 row x 32 columns (hidden=32: bc=32 waves inactive), K=32 (blocks=1).
    const unsigned m = 1, k = 32, hidden = 32;
    std::vector<ExpertTile> tiles = {{0, 0, 1}};
    W13Problem p = make_problem(m, k, hidden, 1, tiles, 0x1234ull);
    // Deterministic weights: all nibbles 1 -> 512, scale byte 0x7f -> 1.0.
    for (auto *mat : {&p.w1[0], &p.w3[0]}) {
        mat->lut = 0x7f7f7f7fu;
        mat->use_patches = false;
        for (auto &v : mat->data) v = 0x11;
        for (auto &c : mat->codes) c = 0;
    }
    // Activation 0.25 (0x3e80) * weight 512 = 128; x32 = 4096.
    for (auto &v : p.act) v = 0x3e80;
    p.act_scale[0] = 0.5f;
    p.routes[0] = 1.0f;
    CHECK(p.jobs[0] == 0);

    float gate = std::fma(4096.0f * 0.5f, 1.0f, 0.0f);
    u32 err = 0;
    float lo = finish_hidden(gate, gate, 1.0f, err);
    CHECK(err == 0);
    float sc = activation_scale(std::fmax(std::fabs(lo), 1.e-4f));
    u16 expect_val = round_e4m3(lo * inverse_activation_scale(sc));
    float expect_scale = mx_group_scale(sc);

    CtaParity par = compare_cta(p, 0, 0);
    CHECK_MSG(par.parity_ok, "hand-check parity");
    CHECK_MSG(par.raw_acc_ok, "hand-check raw accumulators");
    CHECK_MSG(par.lifetime_ok, par.lifetime_detail.c_str());
    CHECK(par.error_ok);
    CHECK(par.err_stock == 0);

    const size_t mid_size = size_t(6) * m * hidden;
    const size_t scale_size = size_t(6) * m * (hidden / 32);
    for (bool phased : {false, true}) {
        std::vector<u16> mid(mid_size);
        std::vector<float> ms(scale_size);
        std::memset(mid.data(), 0xa5, mid_size * sizeof(u16));
        std::memset(ms.data(), 0xa5, scale_size * sizeof(float));
        if (phased)
            (void)simulate_cta_impl<true>(p, 0, 0, mid, ms);
        else
            (void)simulate_cta_impl<false>(p, 0, 0, mid, ms);
        for (unsigned col = 0; col < 32; ++col)
            CHECK(mid[col] == expect_val);
        for (size_t i = 32; i < mid_size; ++i)
            CHECK(mid[i] == 0xa5a5u);
        CHECK(bits(ms[0]) == bits(expect_scale));
        for (size_t i = 1; i < scale_size; ++i)
            CHECK(bits(ms[i]) == 0xa5a5a5a5u);
    }
}

void test_nan_inf() {
    const unsigned m = 16, k = 128, hidden = 64;
    std::vector<ExpertTile> tiles = {{0, 0, 16}};
    auto run = [&](W13Problem &p, const char *what) {
        CtaParity par = compare_cta(p, 0, 0);
        CHECK_MSG(par.parity_ok, what);
        CHECK_MSG(par.lifetime_ok, par.lifetime_detail.c_str());
        CHECK(par.error_ok);
        return par;
    };

    // NaN / +inf / -inf activation values.
    for (u16 bad : {u16(0x7fc0), u16(0x7f80), u16(0xff80), u16(0x7f81)}) {
        W13Problem p = make_problem(m, k, hidden, 1, tiles, 0x2000ull + bad);
        p.act[3 * k + 17] = bad;
        CtaParity par = run(p, "NaN/Inf activation parity");
        CHECK(par.err_stock == kHmNonfinite);
        CHECK(par.err_v2 == kHmNonfinite);
    }

    // NaN / +inf / -inf route weights must reject with HM_NONFINITE.
    for (float r : {std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::infinity(),
                    -std::numeric_limits<float>::infinity()}) {
        W13Problem p = make_problem(m, k, hidden, 1, tiles, 0x3000ull);
        p.routes[0] = r;
        // Map tile row 5 to job slot 0 (whose route is p.routes[0]).
        std::swap(p.jobs[0], p.jobs[5]);
        CtaParity par = run(p, "route NaN/Inf parity");
        CHECK(par.err_stock == kHmNonfinite);
        CHECK(par.err_v2 == kHmNonfinite);
    }
    // Huge finite route: parity and error state must match bit-exactly.
    {
        W13Problem p = make_problem(m, k, hidden, 1, tiles, 0x3500ull);
        p.routes[0] = 1.e38f;
        std::swap(p.jobs[0], p.jobs[5]);
        CtaParity par = run(p, "huge finite route parity");
        CHECK(par.err_stock == par.err_v2);
    }

    // NaN / inf activation scale.
    for (float s : {std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::infinity(),
                    -std::numeric_limits<float>::infinity()}) {
        W13Problem p = make_problem(m, k, hidden, 1, tiles, 0x4000ull);
        p.act_scale[1] = s;
        CtaParity par = run(p, "activation scale NaN/Inf parity");
        CHECK(par.err_stock == kHmNonfinite);
        CHECK(par.err_v2 == kHmNonfinite);
    }

    // U2 scale byte 255 in LUT for one code: stage_weight rejects and stores
    // scale(255) = NaN; both arms must reach the same result/error bits.
    {
        W13Problem p = make_problem(m, k, hidden, 1, tiles, 0x5000ull);
        p.w1[0].lut = 0xff797877u; // code 3 -> 255
        p.w3[0].lut = 0xff797877u;
        p.w1[0].use_patches = false;
        p.w3[0].use_patches = false;
        // Ensure at least one code 3 appears: force all codes to 3.
        for (auto &c : p.w1[0].codes) c = 0xffffffffu;
        for (auto &c : p.w3[0].codes) c = 0xffffffffu;
        CtaParity par = run(p, "scale 255 parity");
        CHECK(par.err_stock == kHmNonfinite);
        CHECK(par.err_v2 == kHmNonfinite);
    }

    // Finite overflow through weight scale 254 (2^127) and large activations.
    {
        W13Problem p = make_problem(m, k, hidden, 1, tiles, 0x6000ull);
        p.w1[0].lut = 0xfefefefeu; // every byte 0xfe = 254 -> scale(254) = 2^127
        p.w3[0].lut = 0xfefefefeu;
        p.w1[0].use_patches = false;
        p.w3[0].use_patches = false;
        for (auto &c : p.w1[0].codes) c = 0xffffffffu;
        for (auto &c : p.w3[0].codes) c = 0xffffffffu;
        for (auto &v : p.act) v = round_e4m3(448.0f);
        for (auto &s : p.act_scale) s = 1.0f;
        CtaParity par = compare_cta(p, 0, 0);
        // Either both accept or both reject identically (bit-exact outputs).
        CHECK_MSG(par.parity_ok, "overflow parity");
        CHECK_MSG(par.lifetime_ok, par.lifetime_detail.c_str());
        CHECK(par.error_ok);
        CHECK(par.err_stock == par.err_v2);
        CHECK(par.err_stock == kHmNonfinite);
        CHECK(par.err_v2 == kHmNonfinite);
    }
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
        {"k32_rounding_and_scale_order", test_k32_rounding_and_scale_order},
        {"u2_scale_unpacking", test_u2_scale_unpacking},
        {"stock_vs_v2_parity", test_stock_vs_v2_parity},
        {"oracle_hand_check", test_oracle_hand_check},
        {"nan_inf", test_nan_inf},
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
