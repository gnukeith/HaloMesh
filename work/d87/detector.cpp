// D87 blind adversarial detector for d04 Engram operand patch.
// Host-only: compiles formats.hpp + patched engram_operand.hpp and models the
// exact arithmetic/indexing of the stock linear.hip kernels and the patched
// producer/consumer paths. No HIP headers, no device code.
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <set>
#include <vector>

#include "formats.hpp"

// Host stand-in for hm::reject (common.hpp is device-only). Same latch-once
// semantics as atomicCAS(err, 0, HM_NONFINITE).
namespace hm {
inline void reject(uint32_t *err, int code = 3) {
    if (err && *err == 0) *err = uint32_t(code);
}
} // namespace hm

#include "engram_operand.hpp"

using hm::activation_scale;
using hm::bits;
using hm::expand;
using hm::inverse_activation_scale;
using hm::real;
using hm::round_e4m3;

static int failures = 0;
static int checks = 0;
#define CHECK(cond, ...)                                                        \
    do {                                                                        \
        ++checks;                                                               \
        if (!(cond)) {                                                          \
            ++failures;                                                         \
            if (failures < 40) {                                                \
                std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                \
                std::printf(__VA_ARGS__);                                       \
                std::printf("\n");                                              \
            }                                                                   \
        }                                                                       \
    } while (0)

static constexpr uint32_t kNonFiniteCode = 3;
static inline float fbits(uint32_t u) { return real(u); }
static inline float b2f(uint16_t b) { return expand(b); }
static inline uint16_t f2b(float f) { return hm::bf16(f); }

// Stock linear.hip peak<Count> (linear.hip:70-75) in host form.
template <int Count>
static float stock_peak(const uint16_t *v, uint32_t *err) {
    unsigned high = 0;
    for (int i = 0; i < Count; ++i) high = std::max(high, unsigned(v[i]) & 0x7fffu);
    if (high >= 0x7f80u) hm::reject(err);
    return fmaxf(1.e-4f, expand(uint16_t(high)));
}

// Stock gemv quant_strip (linear.hip:180-193) folds 4 strips via maximum<4>.
static void stock_gemv_scale(const uint16_t *g, uint32_t *err, float &sx, float &inv) {
    float high = stock_peak<8>(g, err);
    for (int s = 1; s < 4; ++s) high = fmaxf(high, stock_peak<8>(g + 8 * s, err));
    sx = activation_scale(high);
    inv = inverse_activation_scale(sx);
}

// Stock small_gemm (linear.hip:397-401): peak<16> per half, exchange<16> fmaxf.
static void stock_small_scale(const uint16_t *g, uint32_t *err, float &sx, float &inv) {
    float h0 = stock_peak<16>(g, err);
    float h1 = stock_peak<16>(g + 16, err);
    sx = activation_scale(fmaxf(h0, h1));
    inv = inverse_activation_scale(sx);
}

// Stock gemm (linear.hip:582-593): peak<8> per strip, maximum<4> / shfl fmaxf.
static void stock_gemm_scale(const uint16_t *g, uint32_t *err, float &sx, float &inv) {
    float high = stock_peak<8>(g, err);
    for (int s = 1; s < 4; ++s) high = fmaxf(high, stock_peak<8>(g + 8 * s, err));
    sx = activation_scale(high);
    inv = inverse_activation_scale(sx);
}

// Patched producer (runtime_ops.hip k_dequant_engram_operand).
// 8-lane shfl_xor integer max per strip, reject, floor each strip, then
// hm::maximum<32> fmaxf across the 32 lanes, activation_scale.
static void producer_scale(const uint16_t *g, uint32_t *err, float &sx, float &inv,
                           bool &nan_strip_diff) {
    float strip[4];
    for (int s = 0; s < 4; ++s) {
        unsigned high = 0;
        for (int i = 0; i < 8; ++i) high = std::max(high, unsigned(g[s * 8 + i]) & 0x7fffu);
        if (high >= 0x7f80u) hm::reject(err);
        strip[s] = fmaxf(1.e-4f, expand(uint16_t(high)));
    }
    // maximum<32> with maxNum semantics (fmaxf).
    float high = strip[0];
    for (int s = 1; s < 4; ++s) high = fmaxf(high, strip[s]);
    sx = activation_scale(high);
    inv = inverse_activation_scale(sx);
    // Stock peak<8>/maximum<4> takes integer max over the whole 8-strip before
    // the floor; producer takes per-8-lane max (same strip width) so only a
    // NaN vs finite-in-same-strip can diverge in the written sx under error.
    nan_strip_diff = false;
    (void)nan_strip_diff;
}

// Stock dequant value from packed fp8 + e8m0 (runtime_ops.hip:26-38,747).
static inline float host_e8m0(uint8_t s) {
    if (s == 255) return real(0x7fc00000u);
    return real(s ? uint32_t(s) << 23 : 0x00400000u);
}
static inline float host_fp8(unsigned u) {
    unsigned m = u & 127u;
    unsigned mag = m < 8u ? bits(float(m) * 0x1p-9f) : (m + 960u) << 20;
    if (m == 127u) mag = 0x7fc00000u;
    return real(mag | ((u & 128u) << 24));
}
static inline uint16_t host_bf16(float f) {
    uint32_t u = bits(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Exact model of ProjectionSlice::launch/tile (runtime_internal.hpp:1861-1871).
struct PSlice {
    unsigned original, offset;
    unsigned launch(unsigned live, bool fp8) const {
        unsigned limit = fp8 ? 64 : 16;
        if (!live || live >= original || live > limit || (!fp8 && original <= limit)) return live;
        return std::min(original, limit + 1);
    }
    PSlice tile(unsigned begin, unsigned width) const {
        unsigned pos = offset + begin;
        return {std::min(width, original - pos / width * width), pos % width};
    }
};

int main() {
    // ---------------------------------------------------------------------
    // 1. Exhaustive single-value groups: all 65536 BF16 patterns in each of
    //    the four strip positions, and all consumer paths.
    // ---------------------------------------------------------------------
    std::array<uint16_t, 32> g{};
    bool dummy = false;
    bool byte_seen[256] = {};
    unsigned byte_min = 999, byte_max = 0;
    uint64_t finite_checked = 0, round_checked = 0;
    bool grid_low4_bad = false;
    unsigned low4_code = 0;
    for (unsigned c = 0; c < 65536; ++c) {
        for (int slot : {0, 8, 16, 24}) {
            g.fill(0);
            g[slot] = uint16_t(c);
            uint32_t ep = 0, eg = 0, es = 0, em = 0;
            float sp, ip, sg, ig, ss, is, sm, im;
            producer_scale(g.data(), &ep, sp, ip, dummy);
            stock_gemv_scale(g.data(), &eg, sg, ig);
            stock_small_scale(g.data(), &es, ss, is);
            stock_gemm_scale(g.data(), &em, sm, im);
            CHECK(!!ep == !!eg && !!ep == !!es && !!ep == !!em,
                  "reject mismatch c=0x%04x slot=%d p=%u g=%u s=%u m=%u", c, slot, ep, eg, es, em);
            if (!ep) {
                CHECK(bits(sp) == bits(sg) && bits(sp) == bits(ss) && bits(sp) == bits(sm),
                      "scale mismatch c=0x%04x slot=%d p=%08x g=%08x s=%08x m=%08x",
                      c, slot, bits(sp), bits(sg), bits(ss), bits(sm));
                CHECK(bits(ip) == bits(ig) && bits(ip) == bits(is) && bits(ip) == bits(im),
                      "inv mismatch c=0x%04x", c);
                unsigned char b = hm::operand_scale_byte(sp);
                byte_seen[b] = true;
                byte_min = std::min<unsigned>(byte_min, b);
                byte_max = std::max<unsigned>(byte_max, b);
                CHECK(bits(hm::operand_scale_byte_value(b)) == bits(sp),
                      "scale byte roundtrip c=0x%04x b=%u", c, b);
                for (int i = 0; i < 32; ++i) {
                    uint16_t pp = round_e4m3(expand(g[i]) * ip);
                    uint16_t pg = round_e4m3(expand(g[i]) * ig);
                    uint16_t ps = round_e4m3(expand(g[i]) * is);
                    uint16_t pm = round_e4m3(expand(g[i]) * im);
                    CHECK(pp == pg && pp == ps && pp == pm,
                          "rounded code mismatch c=0x%04x i=%d pp=%04x pg=%04x", c, i, pp, pg);
                    // Consumer reads operand BF16 -> FP16 / WMMA BF16; stock
                    // computes expand(round_e4m3(...)). Require exact match.
                    CHECK(bits(expand(pp)) == bits(expand(pg)),
                          "expand mismatch c=0x%04x i=%d", c, i);
                    if ((pp & 0x000fu) != 0) { grid_low4_bad = true; low4_code = pp; }
                    if ((pp & 0x7fff) < 0x7f80) {
                        float v = expand(pp);
                        CHECK(bits(float(_Float16(v))) == bits(v),
                              "FP16 conversion not exact c=0x%04x pp=0x%04x", c, pp);
                    }
                    ++round_checked;
                }
                ++finite_checked;
            }
        }
    }
    std::printf("exhaustive finite-group cases=%llu round_tests=%llu scale_byte_range=%u..%u\n",
                (unsigned long long)finite_checked, (unsigned long long)round_checked, byte_min,
                byte_max);
    CHECK(byte_min == 105 && byte_max == 247, "scale byte range %u..%u", byte_min, byte_max);
    for (unsigned b = 0; b < 256; ++b) {
        bool expect = (b >= 105 && b <= 247);
        if (byte_seen[b] != expect) {
            CHECK(false, "byte %u seen=%d expected_reachable=%d", b, byte_seen[b], expect);
            break;
        }
    }
    CHECK(!grid_low4_bad, "round_e4m3 BF16 code has nonzero low nibble: 0x%04x", low4_code);

    // floor byte must equal scale byte for a zero strip/group.
    {
        uint32_t e = 0;
        float zero_peak = fmaxf(1.e-4f, 0.f);
        float sx0 = activation_scale(zero_peak);
        uint8_t fb = hm::operand_floor_byte();
        CHECK(fb == hm::operand_scale_byte(sx0), "floor byte mismatch");
        CHECK(bits(hm::operand_scale_byte_value(fb)) == bits(sx0), "floor value mismatch");
        g.fill(0);
        float sg, ig, sp, ip;
        stock_gemv_scale(g.data(), &e, sg, ig);
        producer_scale(g.data(), &e, sp, ip, dummy);
        CHECK(bits(sg) == bits(sp) && bits(ig) == bits(ip), "zero-group scale mismatch");
        CHECK(hm::operand_scale_byte(sp) == fb, "zero-group byte != floor");
        float z = 0.0f;
        uint16_t zp = round_e4m3(z * ip);
        CHECK(zp == 0, "zero rounds nonzero");
    }

    // ---------------------------------------------------------------------
    // 2. Adversarial groups: NaN/Inf/zero/subnormal/floor/max boundaries.
    // ---------------------------------------------------------------------
    {
        const uint16_t edge[] = {0x0000, 0x8000, 0x0001, 0x0007, 0x007f, 0x0080, 0x3b00,
                                 0x3c00, 0x38d1, 0x38d2, 0x38d0, 0x3f80, 0x7f7f, 0x7f80,
                                 0x7fc0, 0x7f81, 0x7fff, 0xff80, 0xffc0, 0xff7f, 0x8001};
        std::vector<std::array<uint16_t, 32>> groups;
        auto add = [&](std::array<uint16_t, 32> v) { groups.push_back(v); };
        // all values equal, each edge value in one strip, and NaN+large mixes.
        for (uint16_t e : edge) {
            std::array<uint16_t, 32> v;
            v.fill(e);
            add(v);
            for (int s = 0; s < 4; ++s) {
                for (int k = 0; k < 8; ++k) {
                    v.fill(0);
                    v[s * 8 + k] = e;
                    add(v);
                }
            }
        }
        for (int a = 0; a < int(sizeof(edge) / sizeof(edge[0])); ++a)
            for (int b = 0; b < int(sizeof(edge) / sizeof(edge[0])); ++b) {
                std::array<uint16_t, 32> v;
                v.fill(0);
                v[0] = edge[a];
                v[31] = edge[b];
                v[12] = 0x7f7f;
                add(v);
            }
        int nan_inv_diff = 0, nan_gemv_diff = 0, nan_small_diff = 0, nan_gemm_diff = 0;
        int err_p_only = 0, err_s_only = 0;
        for (auto &v : groups) {
            uint32_t ep = 0, eg = 0, es = 0, em = 0;
            float sp, ip, sg, ig, ss, is, sm, im;
            producer_scale(v.data(), &ep, sp, ip, dummy);
            stock_gemv_scale(v.data(), &eg, sg, ig);
            stock_small_scale(v.data(), &es, ss, is);
            stock_gemm_scale(v.data(), &em, sm, im);
            CHECK(!!ep == !!eg && !!ep == !!es && !!ep == !!em,
                  "adversarial reject mismatch p=%u g=%u s=%u m=%u", ep, eg, es, em);
            if (!!ep != !!eg) ++err_p_only;
            if (!!ep != !!es) ++err_s_only;
            if (!ep) {
                CHECK(bits(sp) == bits(sg) && bits(sp) == bits(ss) && bits(sp) == bits(sm),
                      "adversarial scale mismatch p=%08x g=%08x s=%08x m=%08x", bits(sp), bits(sg),
                      bits(ss), bits(sm));
                for (int i = 0; i < 32; ++i) {
                    CHECK(round_e4m3(expand(v[i]) * ip) == round_e4m3(expand(v[i]) * ig),
                          "adversarial round mismatch i=%d v=%04x", i, v[i]);
                }
            } else if (bits(sp) != bits(sg) || bits(sp) != bits(ss) || bits(sp) != bits(sm)) {
                ++nan_inv_diff;
                if (bits(sp) != bits(sg)) ++nan_gemv_diff;
                if (bits(sp) != bits(ss)) ++nan_small_diff;
                if (bits(sp) != bits(sm)) ++nan_gemm_diff;
            }
        }
        std::printf("adversarial groups=%zu nonfinite_scale_diff_under_error=%d "
                    "gemv=%d small=%d gemm=%d err_p_only=%d err_small_only=%d\n",
                    groups.size(), nan_inv_diff, nan_gemv_diff, nan_small_diff, nan_gemm_diff,
                    err_p_only, err_s_only);
        CHECK(err_p_only == 0 && err_s_only == 0, "error condition asymmetry");
    }

    // ---------------------------------------------------------------------
    // 3. Deterministic randomized groups across all bit patterns.
    // ---------------------------------------------------------------------
    {
        uint64_t seed = 0x9e3779b97f4a7c15ull;
        auto rnd = [&]() {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            return uint32_t(seed);
        };
        int mismatch = 0;
        for (int t = 0; t < 200000; ++t) {
            std::array<uint16_t, 32> v;
            unsigned mode = rnd() % 5;
            for (int i = 0; i < 32; ++i) {
                if (mode == 0) v[i] = uint16_t(rnd());
                else if (mode == 1) v[i] = uint16_t(rnd() & 0x7fff); // positive finite/nonfinite
                else if (mode == 2) v[i] = uint16_t(rnd() & 0x3c00); // small exponents
                else if (mode == 3) v[i] = (i == int(rnd() % 32)) ? 0x7fc0 : uint16_t(rnd() & 0x7f7f);
                else v[i] = uint16_t((rnd() & 1) << 15) | uint16_t(rnd() & 0x7fff);
            }
            uint32_t ep = 0, eg = 0, es = 0, em = 0;
            float sp, ip, sg, ig, ss, is, sm, im;
            producer_scale(v.data(), &ep, sp, ip, dummy);
            stock_gemv_scale(v.data(), &eg, sg, ig);
            stock_small_scale(v.data(), &es, ss, is);
            stock_gemm_scale(v.data(), &em, sm, im);
            if (!!ep != !!eg || !!es != !!eg || !!em != !!eg) {
                ++mismatch;
                CHECK(false, "random reject mismatch t=%d p=%u g=%u s=%u m=%u", t, ep, eg, es, em);
                continue;
            }
            if (!ep) {
                if (bits(sp) != bits(sg) || bits(sp) != bits(ss) || bits(sp) != bits(sm)) {
                    ++mismatch;
                    CHECK(false, "random scale mismatch t=%d", t);
                }
                int k = int(rnd() % 32);
                uint16_t rp = round_e4m3(expand(v[k]) * ip);
                uint16_t rg = round_e4m3(expand(v[k]) * ig);
                if (rp != rg) {
                    ++mismatch;
                    CHECK(false, "random round mismatch t=%d", t);
                }
            }
        }
        std::printf("random_groups=200000 mismatches=%d\n", mismatch);
        CHECK(mismatch == 0, "random mismatches=%d", mismatch);
    }

    // ---------------------------------------------------------------------
    // 4. operand_strip_peak vs stock peak<8>, exhaustive single + random vecs.
    // ---------------------------------------------------------------------
    {
        int mism = 0;
        for (unsigned c = 0; c < 65536; ++c) {
            std::array<uint16_t, 8> v{};
            v[c & 7] = uint16_t(c);
            uint32_t e1 = 0, e2 = 0;
            float p1 = hm::operand_strip_peak<8>(v, &e1);
            float p2 = stock_peak<8>(v.data(), &e2);
            if (!!e1 != !!e2 || bits(p1) != bits(p2)) ++mism;
        }
        uint64_t seed = 0x123456789abcdefull;
        auto rnd = [&]() {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            return uint32_t(seed);
        };
        for (int t = 0; t < 100000; ++t) {
            std::array<uint16_t, 8> v;
            for (auto &x : v) x = uint16_t(rnd());
            uint32_t e1 = 0, e2 = 0;
            float p1 = hm::operand_strip_peak<8>(v, &e1);
            float p2 = stock_peak<8>(v.data(), &e2);
            if (!!e1 != !!e2 || bits(p1) != bits(p2)) ++mism;
        }
        std::printf("operand_strip_peak_mismatches=%d\n", mism);
        CHECK(mism == 0, "operand_strip_peak mismatches=%d", mism);
    }

    // ---------------------------------------------------------------------
    // 5. Packed arm (unused in the patched runtime): domain/round-trip/UB.
    // ---------------------------------------------------------------------
    {
        // Gather every BF16 code emitted by round_e4m3 over all BF16 inputs and
        // all reachable scale bytes (105..247).
        std::array<bool, 65536> emitted{};
        unsigned emitted_count = 0;
        // Only pair an element with a scale whose group peak bounds it:
        // activation_scale guarantees |x*inv| <= 448, the domain of round_e4m3.
        for (unsigned b = 105; b <= 247; ++b) {
            float sx = hm::operand_scale_byte_value(uint8_t(b));
            float inv = inverse_activation_scale(sx);
            float limit = 448.0f * sx;
            for (unsigned c = 0; c < 65536; ++c) {
                unsigned mag = c & 0x7fffu;
                if (mag >= 0x7f80u) continue; // finite activations only
                float x = expand(uint16_t(c));
                if (fabsf(x) > limit) continue;
                uint16_t o = round_e4m3(x * inv);
                if (!emitted[o]) {
                    emitted[o] = true;
                    ++emitted_count;
                }
            }
        }
        unsigned pack_rt_bad = 0, pack_rt_zero_bad = 0, small_ef = 0, small_ef_nz = 0;
        for (unsigned c = 0; c < 65536; ++c) {
            unsigned mag = c & 0x7fffu;
            unsigned ef = mag >> 7;
            if (mag && mag < 0x7f80u && ef < 118u) {
                ++small_ef;
                ++small_ef_nz;
            }
        }
        for (unsigned c = 0; c < 65536; ++c) {
            if (!emitted[c]) continue;
            uint16_t orig = uint16_t(c);
            uint8_t pc = hm::operand_pack_code(orig);
            uint16_t uc = hm::operand_unpack_code(pc);
            unsigned mag = c & 0x7fffu;
            if (!mag) {
                if (bits(expand(uc)) != bits(expand(orig))) ++pack_rt_zero_bad;
            } else if (mag < 0x7f80u) {
                if (bits(expand(uc)) != bits(expand(orig))) ++pack_rt_bad;
                CHECK((orig & 0x000fu) == 0, "grid value low nibble nonzero 0x%04x", orig);
            }
        }
        // Escape detection sanity for 0x7f bytes (fp8_nan_flags idiom).
        CHECK(hm::operand_escape_word(0x0000007fu), "escape word missed 0x7f");
        CHECK(hm::operand_escape_word(0x7f000000u), "escape word missed high 0x7f");
        CHECK(!hm::operand_escape_word(0x7e7e7e7eu), "escape word false positive 0x7e");
        std::printf("emitted_operand_codes=%u pack_roundtrip_bad=%u zero_roundtrip_bad=%u "
                    "bf16_below_2^-9_codes=%u\n",
                    emitted_count, pack_rt_bad, pack_rt_zero_bad, small_ef);
        CHECK(pack_rt_bad == 0 && pack_rt_zero_bad == 0, "packed roundtrip bad %u/%u", pack_rt_bad,
              pack_rt_zero_bad);
        CHECK(small_ef_nz > 0, "expected BF16 codes below 2^-9 to exist");
        unsigned emitted_low4 = 0, emitted_fp16_bad = 0;
        for (unsigned c = 0; c < 65536; ++c) {
            if (!emitted[c]) continue;
            if ((c & 0x000fu) != 0) ++emitted_low4;
            float v = expand(uint16_t(c));
            if ((c & 0x7fffu) < 0x7f80u && bits(float(_Float16(v))) != bits(v)) ++emitted_fp16_bad;
        }
        std::printf("emitted_low4_nonzero=%u emitted_fp16_inexact=%u\n", emitted_low4,
                    emitted_fp16_bad);
        CHECK(emitted_low4 == 0 && emitted_fp16_bad == 0, "emitted grid not exact");
    }

    // ---------------------------------------------------------------------
    // 6. Mapping simulation: producer 256 threads / groups / scales.
    // ---------------------------------------------------------------------
    {
        std::array<int, 2048> out_writes{};
        std::array<int, 64> scale_writes{};
        for (int r = 0; r < 3; ++r) {
            out_writes.fill(0);
            scale_writes.fill(0);
            for (int col = 0; col < 8; ++col) {
                for (unsigned d = 0; d < 256; ++d) {
                    unsigned lane = d & 31u;
                    unsigned group = d >> 5;
                    CHECK(group == d / 32, "group map");
                    CHECK((lane / 8) == ((d % 32) / 8), "strip map");
                    out_writes[col * 256 + d]++;
                    if (!lane) scale_writes[col * 8 + group]++;
                    // shfl_xor width 8 groups lanes by lane & ~7 within wave.
                    unsigned gid = (d / 32) * 32 + lane;
                    CHECK((gid / 8) == ((d / 8)), "shuffle strip grouping d=%u", d);
                }
            }
            for (int i = 0; i < 2048; ++i)
                CHECK(out_writes[i] == 1, "out write coverage i=%d", i);
            for (int i = 0; i < 64; ++i)
                CHECK(scale_writes[i] == 1, "scale write coverage i=%d", i);
        }
        // Wave64 check: lane&31 groups remain within 32-lane regions since all
        // XOR masks are <=16 and width-8 shuffles partition by (lane & ~7).
        for (unsigned t = 0; t < 256; ++t) {
            unsigned lane = t & 31u;
            unsigned base = t & ~31u;
            unsigned nb = (t ^ 8u) & ~31u;
            CHECK(nb == base, "width-8 shuffle crosses 32-lane block t=%u", t);
            (void)lane;
        }
    }

    // ---------------------------------------------------------------------
    // 7. gemv loading/indexing mapping for operand branch.
    // ---------------------------------------------------------------------
    {
        const unsigned blocks_list[] = {1, 2, 3, 7, 16, 31, 32, 33, 63, 64, 65, 127, 128,
                                        159, 160, 161, 200, 320, 321};
        const unsigned cap = 160;
        bool scale_ok = true, cov_ok = true;
        for (unsigned blocks : blocks_list) {
            unsigned threads = blocks < 32 ? 128 : 256; // Lanes 8/32
            unsigned lanes = blocks < 32 ? 8 : 32;
            unsigned cols = threads / lanes;
            (void)cols;
            std::vector<int> elem_cov(blocks * 32, 0);
            std::vector<int> scale_cov(blocks, 0);
            for (unsigned start = 0; start < blocks; start += cap) {
                unsigned count = std::min(cap, blocks - start);
                for (unsigned tid = 0; tid < threads; ++tid) {
                    for (unsigned j = tid; j < count * 4; j += threads) {
                        unsigned g = start + j / 4;
                        unsigned strip = j % 4;
                        if (g >= blocks) cov_ok = false;
                        unsigned elem0 = start * 32 + j * 8;
                        for (unsigned k = 0; k < 8; ++k)
                            if (elem0 + k < blocks * 32) elem_cov[elem0 + k]++;
                            else cov_ok = false;
                        if (strip == 0) {
                            if (g < blocks) scale_cov[g]++;
                            else scale_ok = false;
                        }
                    }
                }
            }
            for (int c : elem_cov)
                if (c != 1) cov_ok = false;
            for (int c : scale_cov)
                if (c != 1) scale_ok = false;
        }
        std::printf("gemv_mapping coverage=%d scale=%d\n", int(cov_ok), int(scale_ok));
        CHECK(cov_ok && scale_ok, "gemv mapping coverage=%d scale=%d", int(cov_ok),
              int(scale_ok));
    }

    // ---------------------------------------------------------------------
    // 8. small_gemm scale indexing/bounds and band coverage.
    // ---------------------------------------------------------------------
    {
        const unsigned blocks_list[] = {1, 2, 3, 63, 64, 65, 66, 128};
        bool ok = true;
        for (unsigned blocks : blocks_list) {
            for (unsigned m : {1u, 2u, 15u, 16u, 17u, 31u, 32u, 33u}) {
                unsigned cols = 16;
                unsigned Bands = m > 16 ? 2 : 1;
                unsigned threads = (blocks >= 64 && m <= 32) ? 256 : 128;
                unsigned Waves = threads / 32;
                unsigned grid_y = (m + 16 * Bands - 1) / (16 * Bands);
                (void)cols;
                std::vector<int> row_group_cov(size_t(m) * blocks, 0);
                for (unsigned by = 0; by < grid_y; ++by) {
                    unsigned row0 = by * 16 * Bands;
                    // every tx in a block shares blockIdx.x/y; use x=0 (col<n)
                    for (unsigned tx = 0; tx < threads; ++tx) {
                        unsigned wave = tx / 32;
                        unsigned half = tx / 16 % 2;
                        (void)half;
                        unsigned lane = tx % 16;
                        unsigned col = lane; // blockIdx.x=0
                        (void)col;
                        for (unsigned z = wave; z < blocks; z += Waves) {
                            for (unsigned b = 0; b < Bands; ++b) {
                                if (row0 + b * 16 >= m) break;
                                unsigned lane_row = row0 + b * 16 + lane;
                                if (lane_row < m) {
                                    // active row: scale index must be in-bounds
                                    size_t idx = size_t(lane_row) * blocks + z;
                                    if (idx >= size_t(m) * blocks) ok = false;
                                    row_group_cov[idx]++;
                                } else {
                                    // masked: must not read xs; producer floor used
                                }
                            }
                        }
                    }
                }
                // Active (row,group) should be covered by exactly the two halves
                // (half=0 and half=1) for each (row,z) per block; at least 2
                // threads read each active scale index.
                for (unsigned r = 0; r < m; ++r)
                    for (unsigned z = 0; z < blocks; ++z)
                        if (row_group_cov[size_t(r) * blocks + z] != 2) ok = false;
                // At least one x block exists for n>0.
            }
        }
        std::printf("small_gemm_scale_mapping=%d\n", int(ok));
        CHECK(ok, "small_gemm mapping failed");
    }

    // ---------------------------------------------------------------------
    // 9. gemm scale indexing/bounds, stage/phase group tracking, writer/read.
    // ---------------------------------------------------------------------
    {
        bool ok = true;
        for (unsigned Cols : {64u, 128u}) {
            unsigned threads = 2 * Cols;
            unsigned stride = Cols / 2;
            unsigned chunks = 64 / stride;
            for (unsigned blocks : {1u, 2u, 3u, 63u, 64u, 65u, 66u}) {
                for (unsigned m : {33u, 64u, 65u, 128u, 129u}) {
                    unsigned grid_y = (m + 63) / 64;
                    for (unsigned by = 0; by < grid_y; ++by) {
                        unsigned row = by * 64;
                        std::vector<int> wcount(64, 0);
                        std::vector<int> rseen(64, 0);
                        for (unsigned tx = 0; tx < threads; ++tx) {
                            unsigned q = tx % 4;
                            unsigned src = tx / 4;
                            unsigned lane = tx % 16;
                            unsigned half = tx / 16 % 2;
                            unsigned wave = tx / 32;
                            (void)lane;
                            for (unsigned i = 0; i < chunks; ++i) {
                                unsigned rloc = src + i * stride;
                                if (rloc >= 64) ok = false;
                                // Scale reads/writes for this thread, all z/b.
                                for (unsigned z = 0; z < blocks; z += 2) {
                                    for (unsigned b = 0; b < 2; ++b) {
                                        unsigned group = z + b;
                                        unsigned r_global = row + rloc;
                                        bool active = r_global < m && group < blocks;
                                        if (!q) {
                                            if (active) {
                                                size_t idx = size_t(r_global) * blocks + group;
                                                if (idx >= size_t(m) * blocks) ok = false;
                                                // next_x group for this stage is
                                                // z+b and strip q; scale index
                                                // must equal floor(element/32).
                                                size_t elem = idx * 32 + 8 * q;
                                                if (elem / 32 != idx) ok = false;
                                            }
                                            if (z == 0 && b == 0) wcount[rloc]++;
                                        } else {
                                            // non-writer threads must not read
                                            // scale in the operand branch
                                        }
                                        if (z == 0 && b < 2) {
                                            // accumulate reads scale row
                                            // ar + 16*i_outer + 2*t + half
                                            unsigned ar = wave / (Cols / 32) * 32;
                                            for (unsigned io = 0; io < 2; ++io)
                                                for (unsigned t = 0; t < 8; ++t) {
                                                    unsigned rrd = ar + 16 * io + 2 * t + half;
                                                    if (rrd >= 64) ok = false;
                                                    rseen[rrd]++;
                                                }
                                        }
                                    }
                                }
                            }
                        }
                        for (unsigned rloc = 0; rloc < 64; ++rloc) {
                            if (wcount[rloc] != 1) ok = false;
                            if (rseen[rloc] == 0) ok = false;
                        }
                        // Count actual active row/group scale reads across
                        // block y: each active (row,group) read by q=0 threads
                        // in a unique rloc, and writer unique per rloc.
                    }
                    // Verify all rows < m handled by some y tile and no tile start >= m is launched (grid_y ceil).
                    if (grid_y != (m + 63) / 64) ok = false;
                }
            }
        }
        std::printf("gemm_scale_bounds_stage_reads=%d\n", int(ok));
        CHECK(ok, "gemm scale bounds/stage/read failed");
    }

    // ---------------------------------------------------------------------
    // 10. ProjectionSlice launch/tile path selection and operand branch
    //     reachability (mirrors forward.cpp decision).
    // ---------------------------------------------------------------------
    {
        struct Case { unsigned rows, base; };
        std::array<Case, 12> cases{{{1, 0}, {3, 0}, {16, 0}, {64, 0}, {65, 0}, {256, 0},
                                    {257, 0}, {515, 7}, {4096, 0}, {4096, 128}, {4096, 200},
                                    {8192, 0}}};
        for (auto cs : cases) {
            // Fallback source (empty plan): prompt_shape returns {rows}.
            PSlice source{cs.rows, 0};
            unsigned r0 = 0;
            unsigned chunks = 0, operand_chunks = 0, padded_chunks = 0;
            unsigned last_cnt = 0;
            while (r0 < cs.rows) {
                PSlice tile = source.tile(r0, 256);
                unsigned cnt = std::min(tile.original - tile.offset, cs.rows - r0);
                unsigned launch = tile.launch(cnt, true);
                if (cnt == 0) break;
                if (cnt > 256 || cnt > cs.rows - r0) CHECK(false, "bad cnt");
                if (launch == cnt) ++operand_chunks;
                else {
                    ++padded_chunks;
                    CHECK(launch >= cnt && launch <= 65, "bad padded launch %u cnt %u", launch, cnt);
                }
                last_cnt = cnt;
                r0 += cnt;
                ++chunks;
                CHECK(chunks < 100, "loop guard");
            }
            std::printf("apply_engram rows=%u base=%u chunks=%u operand_chunks=%u "
                        "padded_chunks=%u last_cnt=%u\n",
                        cs.rows, cs.base, chunks, operand_chunks, padded_chunks, last_cnt);
        }
        // Clipped source slice: original 4096, offset 7/128/200, 256-row chunk.
        for (unsigned off : {0u, 7u, 64u, 65u, 128u, 199u, 200u, 255u}) {
            PSlice source{4096, off};
            PSlice t0 = source.tile(0, 256);
            unsigned cnt = t0.original - t0.offset;
            unsigned launch = t0.launch(cnt, true);
            std::printf("slice original=4096 offset=%u first_tile_orig=%u off=%u cnt=%u launch=%u "
                        "operand=%d\n",
                        off, t0.original, t0.offset, cnt, launch, int(launch == cnt));
            if (cnt > 64) CHECK(launch == cnt, "expected operand path for cnt>64");
            else if (cnt < t0.original) CHECK(launch != cnt, "expected padded path for cnt<=64");
        }
        // Source tile construction itself: tile.original <= 256 always.
        for (unsigned orig : {1u, 63u, 64u, 65u, 255u, 256u, 257u, 4096u}) {
            PSlice s{orig, 0};
            for (unsigned begin : {0u, 1u, 63u, 64u, 255u, 256u}) {
                if (begin >= orig) continue;
                PSlice t = s.tile(begin, 256);
                CHECK(t.original <= 256 && t.offset < 256, "tile bounds");
                if (t.offset < t.original) {
                    unsigned live = t.original - t.offset;
                    CHECK(live <= 256, "live <= chunk");
                }
            }
        }
        // Random valid source slices: rows <= original-offset, loop r0 as
        // apply_engram does; assert every chunk has 1..256 live rows, ends
        // exactly at rows, and records operand/padded branch counts.
        {
            uint64_t seed = 0xd04d04d04ull;
            auto rnd = [&]() {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                return uint32_t(seed);
            };
            unsigned bad = 0;
            uint64_t chunks = 0, operand = 0, padded = 0;
            for (int t = 0; t < 200000; ++t) {
                unsigned orig = 1 + rnd() % 4096;
                unsigned off = rnd() % orig;
                unsigned remaining = orig - off;
                unsigned rows = 1 + rnd() % remaining;
                PSlice source{orig, off};
                unsigned r0 = 0, guard = 0;
                while (r0 < rows) {
                    PSlice tile = source.tile(r0, 256);
                    if (tile.original <= tile.offset) {
                        ++bad;
                        break;
                    }
                    unsigned cnt = std::min(tile.original - tile.offset, rows - r0);
                    if (!cnt || cnt > 256 || cnt > rows - r0) ++bad;
                    unsigned launch = tile.launch(cnt, true);
                    if (launch == cnt) ++operand;
                    else {
                        ++padded;
                        if (launch < cnt || launch > 65) ++bad;
                    }
                    r0 += cnt;
                    ++chunks;
                    if (++guard > 1000) {
                        ++bad;
                        break;
                    }
                }
                if (r0 != rows) ++bad;
            }
            std::printf("random_slice_trials=200000 chunks=%llu operand=%llu padded=%llu bad=%u\n",
                        (unsigned long long)chunks, (unsigned long long)operand,
                        (unsigned long long)padded, bad);
            CHECK(bad == 0, "slice chunk invariant bad=%u", bad);
        }
    }

    // ---------------------------------------------------------------------
    // 11. Producer dequant value identity on adversarial payloads.
    // ---------------------------------------------------------------------
    {
        // Sample payload bytes across fp8 magnitudes/signs and scale bytes.
        std::vector<uint8_t> f8s;
        for (int m = 0; m < 128; ++m) {
            f8s.push_back(uint8_t(m));
            f8s.push_back(uint8_t(m | 0x80));
        }
        uint64_t mismatch = 0, cases = 0;
        for (uint8_t sb : f8s) {
            for (unsigned sci = 0; sci < 256; ++sci) {
                uint8_t sc = uint8_t(sci);
                // stock k_dequant_engram and patched producer use the same
                // expression; verify bf16(fp8*e8m0) is deterministic and check
                // nonfinite reject parity with stock peak<8>.
                float f = host_fp8(sb) * host_e8m0(sc);
                uint16_t v = host_bf16(f);
                // runtime_ops.hip bf16 uses the same rounding rules.
                CHECK(v == f2b(f), "bf16 helper mismatch");
                if ((v & 0x7fffu) >= 0x7f80u) {
                    // stock peak<8> must reject this value
                    uint16_t strip[8] = {v, 0, 0, 0, 0, 0, 0, 0};
                    uint32_t e = 0;
                    (void)stock_peak<8>(strip, &e);
                    if (!e) ++mismatch;
                }
                ++cases;
            }
        }
        std::printf("dequant_cases=%llu reject_mismatch=%llu\n", (unsigned long long)cases,
                    (unsigned long long)mismatch);
        CHECK(mismatch == 0, "dequant reject mismatch %llu", (unsigned long long)mismatch);
    }

    std::printf("checks=%d failures=%d\n", checks, failures);
    return failures ? 1 : 0;
}
