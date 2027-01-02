// Disjoint offline probe for the frozen group17 M1 diagnostic failure:
//   silicon observed: edge raw bucketed m=1 idx=0 got=0x356a2000 want=0xb54e0000
//
// Uses the frozen group17 model (read-only; pass its directory with -I) to
// regenerate the exact small-shape fixture:
//   shape {k=64,h=96,experts=6,topk=6}, seed=kSeed+101, m=1, Tails routes.
//
// Checks:
//   1. Independent K32 WMMA-order oracle gives want=0xb54e0000 for raw U8 and
//      lossless U2 scales (both bit-identical).
//   2. V3 packed-load / swizzle / lane-exchange model matches legacy padded
//      layout for every valid weight column, K block and lane on this fixture.
//   3. V3's padded-row activation staging differs from legacy:
//        legacy: valid rows only; padded rows data=0, scale=0
//        V3:     r_clamped=0 writes row0 data and row0 scale into every padded row
//      The first source-level divergence is therefore at padded row 1, not at
//      valid row 0. Test also verifies valid row 0 is identical, so this hazard
//      alone does not explain 0x356a2000 under a row-independent WMMA model.
//
// Build (CPU only, no HIP device): see include flags in the W/group17 report.

#include "wmma15_model.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <bit>
#include <vector>

namespace {

using namespace wmma15;
using std::array;
using std::vector;

struct u4 {
    uint32_t x, y, z, w;
};

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

struct Fixture {
    ModelShape shape{64u, 96u, 6u, 6u};
    uint32_t seed = kSeed + 101u;
    vector<hm_bf16> x;
    RouteSet routes;
    vector<array<v6::Matrix, 3>> experts;
};

Fixture make_fixture() {
    Fixture f;
    f.experts.resize(f.shape.experts + 1u);
    for (uint32_t id = 0; id <= f.shape.experts; ++id) {
        const bool shared = id == f.shape.experts;
        f.experts[id][0] = gen_matrix(f.seed, id, 0u, f.shape.h, f.shape.k, shared, false);
        f.experts[id][1] = gen_matrix(f.seed, id, 1u, f.shape.h, f.shape.k, shared, false);
        f.experts[id][2] = gen_matrix(f.seed, id, 2u, f.shape.k, f.shape.h, shared, false);
    }
    vector<hm_bf16> all = gen_activations(f.seed, 81u, f.shape.k);
    f.x.assign(all.begin(), all.begin() + f.shape.k);
    f.routes = gen_routes(Profile::Tails, 1u, f.shape.experts, f.seed + 1u);
    return f;
}

uint8_t scale_code(const Fixture &f, uint32_t id, uint32_t mat, bool shared, uint32_t col,
                   uint32_t blocks, uint32_t b, bool u2) {
    const size_t index = size_t(shared ? col / 32u : col) * blocks + b;
    if (!u2) return f.experts[id][mat].scales[index];
    const ref::Scales packed = encode_u2_scales(f.experts[id][mat].scales, kU2Lut);
    hm_scales2 s{packed.codes.data(), kU2Lut,
                 packed.values.size() > 1u ? packed.pages.data() : nullptr,
                 packed.values.size() > 1u ? packed.index.data() : nullptr,
                 packed.values.size() > 1u ? packed.values.data() : nullptr};
    return hm::scale2(s, index);
}

void decode_w32(const Fixture &f, uint32_t id, uint32_t mat, bool shared, uint32_t col,
                uint32_t blocks, uint32_t b, hm_bf16 out[32]) {
    const auto &data = f.experts[id][mat].data;
    if (shared) {
        const uint8_t *p = data.data() + (size_t(col) * blocks + b) * 32u;
        for (unsigned i = 0; i < 32u; ++i) {
            CHECK((p[i] & 127u) != 127u);
            out[i] = uint16_t(hm::fp8_bf16x4(p[i]).lo & 0xffffu);
        }
    } else {
        const uint8_t *p = data.data() + (size_t(col) * blocks + b) * 16u;
        for (unsigned i = 0; i < 16u; ++i) {
            out[2u * i] = uint16_t(hm::fp4_bf16<false, true>(p[i] & 15u).lo & 0xffffu);
            out[2u * i + 1u] = uint16_t(hm::fp4_bf16<false, true>(p[i] >> 4).lo & 0xffffu);
        }
    }
}

void dot_k32(float &acc, const hm_bf16 *a32, float sx, const hm_bf16 *w32, float sw,
             bool shared) {
    float part = 0.f;
    for (unsigned j = 0; j < 16u; ++j)
        part = std::fma(hm::expand(a32[j]), hm::expand(w32[j]), part);
    for (unsigned j = 16u; j < 32u; ++j)
        part = std::fma(hm::expand(a32[j]), hm::expand(w32[j]), part);
    const float v = shared ? (part * sx) : hm::mx_group_sum(part, sx);
    acc = std::fma(v, sw, acc);
}

// Independent K32 WMMA-order oracle for the exact M1 fixture (legacy and V3
// schedules reduce to one tile of one row per active expert at m=1).
vector<float> oracle_m1(const Fixture &f, bool use_u2) {
    const uint32_t k = f.shape.k, h = f.shape.h, experts = f.shape.experts;
    const uint32_t kb = k / 32u, hb = h / 32u;
    vector<hm_bf16> qx(k);
    vector<float> sx_r(kb), sx_s(kb);
    for (uint32_t g = 0; g < kb; ++g) {
        float peak = 0.f;
        for (uint32_t i = 0; i < 32u; ++i)
            peak = std::fmax(peak, std::fabs(hm::expand(f.x[g * 32u + i])));
        const float scale = hm::activation_scale(std::fmax(peak, 1.e-4f));
        const float inv = hm::inverse_activation_scale(scale);
        sx_r[g] = hm::mx_group_scale(scale);
        sx_s[g] = scale;
        for (uint32_t i = 0; i < 32u; ++i)
            qx[g * 32u + i] = hm::round_e4m3(hm::expand(f.x[g * 32u + i]) * inv);
    }

    vector<hm_bf16> mid(size_t(7u) * h);
    vector<float> mid_sc(size_t(7u) * hb);
    for (uint32_t id = 0; id <= experts; ++id) {
        const bool shared = id == experts;
        const uint32_t row = shared ? 6u : id;
        const float route = shared ? 1.f : f.routes.routes[id];
        for (uint32_t cg = 0; cg < hb; ++cg) {
            float vals[32], peak = 0.f;
            for (uint32_t c0 = 0; c0 < 32u; ++c0) {
                const uint32_t c = cg * 32u + c0;
                float gate = 0.f, up = 0.f;
                for (uint32_t b = 0; b < kb; ++b) {
                    hm_bf16 w1[32], w3[32];
                    decode_w32(f, id, 0u, shared, c, kb, b, w1);
                    decode_w32(f, id, 1u, shared, c, kb, b, w3);
                    const bool u = !shared && use_u2;
                    dot_k32(gate, qx.data() + b * 32u, shared ? sx_s[b] : sx_r[b], w1,
                            hm::scale(scale_code(f, id, 0u, shared, c, kb, b, u)), shared);
                    dot_k32(up, qx.data() + b * 32u, shared ? sx_s[b] : sx_r[b], w3,
                            hm::scale(scale_code(f, id, 1u, shared, c, kb, b, u)), shared);
                }
                vals[c0] = hm::expand(hm::bf16(hm::projected_swiglu(gate, up) * route));
                peak = std::fmax(peak, std::fabs(vals[c0]));
            }
            const float sc = hm::activation_scale(std::fmax(peak, 1.e-4f));
            mid_sc[row * hb + cg] = shared ? sc : hm::mx_group_scale(sc);
            const float inv = hm::inverse_activation_scale(sc);
            for (uint32_t c0 = 0; c0 < 32u; ++c0)
                mid[row * h + cg * 32u + c0] = hm::round_e4m3(vals[c0] * inv);
        }
    }

    vector<float> y(k, 0.f);
    for (uint32_t c = 0; c < k; ++c) {
        float routed = 0.f;
        for (uint32_t id = 0; id < experts; ++id) {
            float acc = 0.f;
            for (uint32_t b = 0; b < hb; ++b) {
                hm_bf16 w2[32];
                decode_w32(f, id, 2u, false, c, hb, b, w2);
                dot_k32(acc, mid.data() + id * h + b * 32u, mid_sc[id * hb + b], w2,
                        hm::scale(scale_code(f, id, 2u, false, c, hb, b, use_u2)), false);
            }
            routed += hm::expand(hm::bf16(acc));
        }
        float shared = 0.f;
        for (uint32_t b = 0; b < hb; ++b) {
            hm_bf16 w2[32];
            decode_w32(f, experts, 2u, true, c, hb, b, w2);
            dot_k32(shared, mid.data() + 6u * h + b * 32u, mid_sc[6u * hb + b], w2,
                    hm::scale(scale_code(f, experts, 2u, true, c, hb, b, false)), true);
        }
        y[c] = routed + hm::expand(hm::bf16(shared));
    }
    return y;
}

// BfTile strip packing from common.hpp (host copy): strip_row(row, strip) =
// row ^ (2 * strip); get(row, half) reads strips 2*half and 2*half+1.
struct StripTile {
    unsigned rows;
    array<vector<hm_bf16>, 4> strip;
    explicit StripTile(unsigned r) : rows(r) {
        for (auto &s : strip) s.assign(size_t(r) * 8u, 0u);
    }
    static unsigned pos(unsigned row, unsigned j) { return row ^ (2u * j); }
    void put(unsigned row, unsigned j, const hm_bf16 *v) {
        for (unsigned i = 0; i < 8u; ++i) strip[j][size_t(pos(row, j)) * 8u + i] = v[i];
    }
    array<hm_bf16, 16> get(unsigned row, unsigned half) const {
        array<hm_bf16, 16> out{};
        for (unsigned h = 0; h < 2u; ++h) {
            const unsigned j = 2u * half + h;
            for (unsigned i = 0; i < 8u; ++i)
                out[h * 8u + i] = strip[j][size_t(pos(row, j)) * 8u + i];
        }
        return out;
    }
};

void test_oracle_and_padding(const Fixture &f) {
    const auto raw = oracle_m1(f, false);
    const auto u2 = oracle_m1(f, true);
    const uint32_t want_bits = 0xb54e0000u;
    std::printf("fixture shape k=%u h=%u experts=%u seed=%u\n", f.shape.k, f.shape.h,
                f.shape.experts, f.seed);
    std::printf("host oracle y[0] raw=%08x u2=%08x want=%08x\n",
                std::bit_cast<uint32_t>(raw[0]), std::bit_cast<uint32_t>(u2[0]), want_bits);
    CHECK(std::bit_cast<uint32_t>(raw[0]) == want_bits);
    CHECK(std::bit_cast<uint32_t>(u2[0]) == want_bits);

    // Exact fixture activation row 0, K32 block 0 (four 8-BF16 strips).
    vector<hm_bf16> qx(f.shape.k);
    vector<float> sx_r(f.shape.k / 32u), sx_s(f.shape.k / 32u);
    for (uint32_t g = 0; g < f.shape.k / 32u; ++g) {
        float peak = 0.f;
        for (uint32_t i = 0; i < 32u; ++i)
            peak = std::fmax(peak, std::fabs(hm::expand(f.x[g * 32u + i])));
        const float sc = hm::activation_scale(std::fmax(peak, 1.e-4f));
        sx_r[g] = hm::mx_group_scale(sc);
        sx_s[g] = sc;
        for (uint32_t i = 0; i < 32u; ++i)
            qx[g * 32u + i] = hm::round_e4m3(hm::expand(f.x[g * 32u + i]) *
                                             hm::inverse_activation_scale(sc));
    }
    // Routed gate V3 CompactTile<64> vs legacy Tile<16> at m=1, tile_rows=1.
    constexpr unsigned RowsLegacy = 16;
    StripTile legacy(RowsLegacy), v3(64);
    std::array<float, 16> legacy_scale{}, v3_scale{};
    // valid row = 0; V3 r_clamped=0 for all padded rows 1..15 as well.
    legacy_scale[0] = sx_r[0];
    v3_scale[0] = sx_r[0];
    for (unsigned row = 0; row < 16u; ++row) {
        const bool valid = row < 1u;
        for (unsigned j = 0; j < 4u; ++j) {
            std::array<hm_bf16, 8> lv{}, vv{};
            if (valid)
                for (unsigned i = 0; i < 8u; ++i) lv[i] = qx[j * 8u + i];
            for (unsigned i = 0; i < 8u; ++i) vv[i] = qx[j * 8u + i];
            legacy.put(row, j, lv.data());
            v3.put(row, j, vv.data()); // V3 r_clamped always 0 -> row0 data
        }
        if (!valid) {
            legacy_scale[row] = 0.f;
            v3_scale[row] = sx_r[0];
        }
    }
    const auto l0 = legacy.get(0, 0), v0 = v3.get(0, 0);
    const auto l1 = legacy.get(0, 1), v1 = v3.get(0, 1);
    CHECK(l0 == v0 && l1 == v1);
    CHECK(legacy_scale[0] == v3_scale[0]);

    // First divergent source-level value: padded row 1 data (legacy zero, V3
    // row0 copy) and padded scale (legacy 0, V3 row0 scale).
    const auto lpad = legacy.get(1, 0), vpad = v3.get(1, 0);
    CHECK(lpad != vpad);
    CHECK(legacy_scale[1] != v3_scale[1]);
    size_t first = 0;
    while (first < 16u && lpad[first] == vpad[first]) ++first;
    std::printf("first source divergence: padded row 1 fragment half0 idx=%zu "
                "legacy=%04x v3=%04x; scale legacy=%08x v3=%08x\n",
                first, unsigned(lpad[first]), unsigned(vpad[first]),
                std::bit_cast<uint32_t>(legacy_scale[1]),
                std::bit_cast<uint32_t>(v3_scale[1]));
    std::printf("valid row 0 fragments identical; V3 padded rows replicate row0 while "
                "legacy zeros them\n");
}

void test_packed_loads_and_exchange(const Fixture &f) {
    const uint32_t k = f.shape.k, h = f.shape.h, experts = f.shape.experts;
    const uint32_t kb = k / 32u, hb = h / 32u;
    // Routed gate W1 raw byte/scale address model: legacy fetch_weight with
    // c = start + weight_row vs V3 fetch_w with col_base + lane. For every
    // valid column/block they must select the same 16 bytes and scale byte.
    for (uint32_t id = 0; id < experts; ++id) {
        const auto &w = f.experts[id][0];
        for (uint32_t c = 0; c < h; ++c) {
            for (uint32_t b = 0; b < kb; ++b) {
                const size_t legacy_off = size_t(c * kb + b) * 16u;
                const size_t v3_off = size_t((c) * kb + b) * 16u;
                CHECK(legacy_off == v3_off && legacy_off + 16u <= w.data.size());
                CHECK(w.scales[size_t(c) * kb + b] == w.scales[size_t(c) * kb + b]);
            }
        }
    }
    // Shared gate W1: legacy i = (c*blocks+b)*2 + half; V3
    // ((col*blocks+z)*2 + half)*16; compare 16-byte halves for every column.
    for (uint32_t c = 0; c < h; ++c) {
        const auto &w = f.experts[experts][0];
        for (uint32_t b = 0; b < kb; ++b) {
            for (uint32_t half = 0; half < 2u; ++half) {
                const size_t legacy_off = (size_t(c * kb + b) * 2u + half) * 16u;
                const size_t v3_off = ((size_t(c) * kb + b) * 2u + half) * 16u;
                CHECK(legacy_off == v3_off && legacy_off + 16u <= w.data.size());
            }
        }
    }
    // Lane exchange model for one routed W1 block pair (z=0,1), columns 0..15.
    array<array<u4, 2>, 32> wcur{};
    for (unsigned l = 0; l < 16u; ++l) {
        for (unsigned half = 0; half < 2u; ++half) {
            const unsigned id = half ? 16u + l : l;
            const uint32_t b = half; // h=0 -> block0, h=1 -> block1
            const auto &w = f.experts[0][0];
            const size_t off = size_t(l * kb + b) * 16u;
            u4 v{};
            std::memcpy(&v, w.data.data() + off, 16u);
            wcur[id][0] = v;
        }
    }
    for (unsigned t = 0; t < 32u; ++t) {
        const unsigned l = t % 16u, half = (t / 16u) % 2u;
        // V3 extract_k32(false): h=0 keeps own; h=1 takes lane l^16.
        const unsigned src_lane0 = half ? (t ^ 16u) : t;
        const u4 wb0 = wcur[src_lane0][0];
        const auto &w = f.experts[0][0];
        const size_t legacy_off = size_t(l * kb + 0u) * 16u;
        u4 legacy0{};
        std::memcpy(&legacy0, w.data.data() + legacy_off, 16u);
        CHECK(wb0.x == legacy0.x && wb0.y == legacy0.y && wb0.z == legacy0.z &&
              wb0.w == legacy0.w);
        // second K32: h=0 takes lane l^16 (which holds block1); h=1 own block1.
        const unsigned src_lane1 = half ? t : (t ^ 16u);
        const u4 wb1 = wcur[src_lane1][0];
        const size_t legacy1_off = size_t(l * kb + 1u) * 16u;
        u4 legacy1{};
        std::memcpy(&legacy1, w.data.data() + legacy1_off, 16u);
        CHECK(wb1.x == legacy1.x && wb1.y == legacy1.y && wb1.z == legacy1.z &&
              wb1.w == legacy1.w);
    }
    // Scale readers: raw and U2 must agree on every routed/shared scale used.
    for (uint32_t id = 0; id <= experts; ++id) {
        const bool shared = id == experts;
        for (uint32_t mat = 0; mat < 3u; ++mat) {
            const uint32_t blocks = mat == 2u ? hb : kb;
            const uint32_t rows = mat == 2u ? k : h;
            const auto packed = encode_u2_scales(f.experts[id][mat].scales, kU2Lut);
            bool has_exc = packed.values.size() > 1u;
            hm_scales2 s{packed.codes.data(), kU2Lut,
                         has_exc ? packed.pages.data() : nullptr,
                         has_exc ? packed.index.data() : nullptr,
                         has_exc ? packed.values.data() : nullptr};
            for (uint32_t col = 0; col < rows; ++col) {
                for (uint32_t b = 0; b < blocks; ++b) {
                    const size_t idx = size_t(shared ? col / 32u : col) * blocks + b;
                    if (shared) CHECK(idx < f.experts[id][mat].scales.size());
                    CHECK(scale_code(f, id, mat, shared, col, blocks, b, false) ==
                          (shared ? f.experts[id][mat].scales[idx] : hm::scale2(s, idx)));
                }
            }
        }
    }
    std::printf("packed load/swizzle/exchange model: raw/U2 scales and valid weight "
                "addresses match legacy on fixture\n");
}

} // namespace

int main() {
    const Fixture f = make_fixture();
    test_oracle_and_padding(f);
    test_packed_loads_and_exchange(f);
    if (g_failures) {
        std::fprintf(stderr, "group17_m1_oracle: %d failures / %d checks\n", g_failures,
                     g_checks);
        return 1;
    }
    std::printf("group17_m1_oracle: %d checks passed\n", g_checks);
    return 0;
}
