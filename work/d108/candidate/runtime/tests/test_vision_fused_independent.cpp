// Independent CPU exactness audit for wave17 vision transfers.
// Compiles against vision_order.hpp (slice1), vision_v1b.hpp (slice2), and
// vision_shard.hpp (vis9-ds shard reclaim). Does not call HIP devices.

#include "vision_order.hpp"
#include "vision_v1b.hpp"
#include "vision_shard.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

constexpr uint32_t kHeads = 16u;
constexpr uint32_t kHeadDim = 64u;
constexpr uint32_t kHidden = 1024u;
constexpr uint32_t kQkvCols = 3072u;
constexpr uint32_t kPart = kHeads * kHeadDim;
constexpr uint32_t kTileLargeMin = 257u;

inline uint32_t f32_bits(float x) { return std::bit_cast<uint32_t>(x); }
inline float f32_from_bits(uint32_t u) { return std::bit_cast<float>(u); }
inline float bf16_to_f32(uint16_t b) { return f32_from_bits(uint32_t(b) << 16); }
inline uint16_t f32_to_bf16(float f) {
    uint32_t u = f32_bits(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float add32(float a, float b) { return a + b; }
inline float mul32(float a, float b) { return a * b; }
inline float sub32(float a, float b) { return a - b; }
inline float exp32(float x) { return float(std::exp(double(x))); }

inline uint32_t lcg(uint32_t &state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

inline uint16_t random_bf16(uint32_t &state) {
    int v = int((lcg(state) >> 16) % 201u) - 100;
    return f32_to_bf16(float(v) * 0.0625f);
}

inline uint16_t qkv_at(const std::vector<uint16_t> &qkv, uint32_t tok, uint32_t part,
                       uint32_t head, uint32_t dim) {
    return qkv[size_t(tok) * kQkvCols + part * kPart + head * kHeadDim + dim];
}

struct AttnResult {
    std::vector<uint16_t> out;
    bool invalid = false;
};

// Exact baseline k_vision_attn_tiled_strict semantics: per-lane online softmax
// state, 4-term lane dot, descending XOR(8,4,2,1) reduction.
void strict_head(const std::vector<uint16_t> &qkv, uint32_t n_tokens, uint32_t head,
                 std::vector<uint16_t> &out, bool &invalid) {
    for (uint32_t q = 0; q < n_tokens; ++q) {
        float qv[16][4];
        for (unsigned lane = 0; lane < 16; ++lane)
            for (unsigned d = 0; d < 4; ++d)
                qv[lane][d] = bf16_to_f32(qkv_at(qkv, q, 0, head, lane * 4 + d));
        float m[16], l[16], acc[16][4];
        for (unsigned lane = 0; lane < 16; ++lane) {
            m[lane] = -std::numeric_limits<float>::infinity();
            l[lane] = 0.f;
            for (unsigned d = 0; d < 4; ++d) acc[lane][d] = 0.f;
        }
        for (uint32_t k = 0; k < n_tokens; ++k) {
            float kv[16][4], vv[16][4];
            for (unsigned lane = 0; lane < 16; ++lane)
                for (unsigned d = 0; d < 4; ++d) {
                    kv[lane][d] = bf16_to_f32(qkv_at(qkv, k, 1, head, lane * 4 + d));
                    vv[lane][d] = bf16_to_f32(qkv_at(qkv, k, 2, head, lane * 4 + d));
                }
            std::array<float, 16> partial{};
            for (unsigned lane = 0; lane < 16; ++lane) {
                float dot = 0.f;
                for (unsigned d = 0; d < 4; ++d)
                    dot = add32(dot, mul32(qv[lane][d], kv[lane][d]));
                partial[lane] = dot;
            }
            // Baseline each lane sees its own XOR(8,4,2,1) tree.
            for (unsigned lane = 0; lane < 16; ++lane) {
                std::array<float, 16> cur = partial;
                for (unsigned mask : {8u, 4u, 2u, 1u}) {
                    std::array<float, 16> next{};
                    for (unsigned i = 0; i < 16; ++i)
                        next[i] = add32(cur[i], cur[i ^ mask]);
                    cur = next;
                }
                float dot = cur[lane];
                float sc = mul32(dot, 0.125f);
                float nm = std::fmax(m[lane], sc);
                float alpha = exp32(sub32(m[lane], nm));
                float p = exp32(sub32(sc, nm));
                l[lane] = add32(mul32(l[lane], alpha), p);
                for (unsigned d = 0; d < 4; ++d)
                    acc[lane][d] = add32(mul32(acc[lane][d], alpha), mul32(p, vv[lane][d]));
                m[lane] = nm;
            }
        }
        for (unsigned lane = 0; lane < 16; ++lane) {
            bool bad = !std::isfinite(l[lane]) || !std::isfinite(m[lane]);
            float inv = l[lane] > 0.f ? 1.f / l[lane] : 0.f;
            for (unsigned d = 0; d < 4; ++d) {
                float val = mul32(acc[lane][d], inv);
                bad |= !std::isfinite(val);
                out[size_t(q) * kHidden + head * kHeadDim + lane * 4 + d] =
                    f32_to_bf16(val);
            }
            invalid |= bad;
        }
    }
}

AttnResult strict_attention(const std::vector<uint16_t> &qkv, uint32_t n_tokens,
                            uint32_t head_off = 0, uint32_t head_count = kHeads) {
    AttnResult r;
    r.out.assign(size_t(n_tokens) * kHidden, 0u);
    for (uint32_t hi = 0; hi < head_count; ++hi)
        strict_head(qkv, n_tokens, head_off + hi, r.out, r.invalid);
    return r;
}

// Loads one 32-key tile exactly as vision_tile_linear does.
void load_key_tile(uint32_t tile[2048], const std::vector<uint16_t> &qkv, uint32_t base,
                   uint32_t n_tokens, uint32_t head) {
    for (uint32_t r = 0; r < 32; ++r) {
        bool live = base + r < n_tokens;
        for (uint32_t lane = 0; lane < 32; ++lane) {
            tile[r * 32 + lane] = live ? qkv_at(qkv, base + r, 1, head, lane * 2) |
                                             (uint32_t(qkv_at(qkv, base + r, 1, head, lane * 2 + 1)) << 16)
                                       : 0u;
            tile[1024 + r * 32 + lane] =
                live ? qkv_at(qkv, base + r, 2, head, lane * 2) |
                           (uint32_t(qkv_at(qkv, base + r, 2, head, lane * 2 + 1)) << 16)
                     : 0u;
        }
    }
}

// Exact host simulation of k_vision_attn_dpp_v2 for the selected heads. It
// follows the kernel's physical-lane Gray mapping, DPP masks (15,7,3,1),
// packed 8-query expf broadcast via permlane16, and uniform !rise fast path.
AttnResult dpp_v2_sim(const std::vector<uint16_t> &qkv, uint32_t n_tokens,
                      uint32_t head_off = 0, uint32_t head_count = kHeads,
                      bool force_large = false) {
    AttnResult r;
    r.out.assign(size_t(n_tokens) * kHidden, 0u);
    const uint32_t br = (force_large || n_tokens >= kTileLargeMin)
                            ? hmrt::vision_order::kDppV2TileLarge
                            : hmrt::vision_order::kDppV2TileSmall;
    const uint32_t half_waves = br / 8u;
    const uint32_t q_tiles = (n_tokens + br - 1u) / br;
    for (uint32_t hi = 0; hi < head_count; ++hi) {
        uint32_t h = head_off + hi;
        for (uint32_t qtile = 0; qtile < q_tiles; ++qtile) {
            for (uint32_t hw = 0; hw < half_waves; ++hw) {
                uint32_t q0 = qtile * br + hw * 8u;
                float q[16][8][4]{}, acc[16][8][4]{};
                float m[16][8], l[16][8];
                for (unsigned p = 0; p < 16; ++p) {
                    unsigned lane = hmrt::vision_order::group(p);
                    for (unsigned qi = 0; qi < 8; ++qi) {
                        uint32_t t = q0 + qi;
                        if (t < n_tokens) {
                            for (unsigned d = 0; d < 4; ++d)
                                q[p][qi][d] =
                                    bf16_to_f32(qkv_at(qkv, t, 0, h, lane * 4 + d));
                        }
                        m[p][qi] = -std::numeric_limits<float>::infinity();
                        l[p][qi] = 0.f;
                        for (unsigned d = 0; d < 4; ++d) acc[p][qi][d] = 0.f;
                    }
                }
                uint32_t tile[2048]{};
                for (uint32_t base = 0; base < n_tokens; base += 32u) {
                    load_key_tile(tile, qkv, base, n_tokens, h);
                    uint32_t limit = std::min(32u, n_tokens - base);
                    for (uint32_t k = 0; k < limit; ++k) {
                        float kv[16][4], vv[16][4];
                        for (unsigned p = 0; p < 16; ++p) {
                            unsigned lane = hmrt::vision_order::group(p);
                            uint32_t kw0 = tile[32u * k + lane * 2u];
                            uint32_t kw1 = tile[32u * k + lane * 2u + 1u];
                            uint32_t vw0 = tile[1024u + 32u * k + lane * 2u];
                            uint32_t vw1 = tile[1024u + 32u * k + lane * 2u + 1u];
                            kv[p][0] = bf16_to_f32(uint16_t(kw0));
                            kv[p][1] = bf16_to_f32(uint16_t(kw0 >> 16));
                            kv[p][2] = bf16_to_f32(uint16_t(kw1));
                            kv[p][3] = bf16_to_f32(uint16_t(kw1 >> 16));
                            vv[p][0] = bf16_to_f32(uint16_t(vw0));
                            vv[p][1] = bf16_to_f32(uint16_t(vw0 >> 16));
                            vv[p][2] = bf16_to_f32(uint16_t(vw1));
                            vv[p][3] = bf16_to_f32(uint16_t(vw1 >> 16));
                        }
                        float dots[16][8];
                        for (unsigned qi = 0; qi < 8; ++qi) {
                            std::array<float, 16> cur{};
                            for (unsigned p = 0; p < 16; ++p) {
                                float dot = 0.f;
                                for (unsigned d = 0; d < 4; ++d)
                                    dot = add32(dot, mul32(q[p][qi][d], kv[p][d]));
                                cur[p] = dot;
                            }
                            for (unsigned mask : {15u, 7u, 3u, 1u}) {
                                std::array<float, 16> next{};
                                for (unsigned p = 0; p < 16; ++p)
                                    next[p] = add32(cur[p], cur[p ^ mask]);
                                cur = next;
                            }
                            for (unsigned p = 0; p < 16; ++p) dots[p][qi] = cur[p];
                        }
                        hmrt::vision_order::SoftmaxStep st[16][8];
                        for (unsigned p = 0; p < 16; ++p)
                            for (unsigned qi = 0; qi < 8; ++qi)
                                st[p][qi] = hmrt::vision_order::prepare(m[p][qi], dots[p][qi]);
                        uint32_t packed_fac[16];
                        for (unsigned p = 0; p < 16; ++p) {
                            unsigned qslot = p & 7u;
                            float packed_arg = st[p][qslot].arg;
                            packed_fac[p] = f32_bits(exp32(packed_arg));
                        }
                        for (unsigned p = 0; p < 16; ++p) {
                            for (unsigned qi = 0; qi < 8; ++qi) {
                                // permlane16(0, packed_fac, 0x11111111*qi, ..., false, true)
                                float fac = f32_from_bits(packed_fac[qi]);
                                if (!st[p][qi].rise) {
                                    l[p][qi] = add32(l[p][qi], fac);
                                    for (unsigned d = 0; d < 4; ++d)
                                        acc[p][qi][d] =
                                            add32(acc[p][qi][d], mul32(fac, vv[p][d]));
                                } else {
                                    float pval = st[p][qi].rise_nonfinite
                                                     ? sub32(m[p][qi], m[p][qi])
                                                     : 1.f;
                                    l[p][qi] = add32(mul32(l[p][qi], fac), pval);
                                    for (unsigned d = 0; d < 4; ++d)
                                        acc[p][qi][d] =
                                            add32(mul32(acc[p][qi][d], fac),
                                                  mul32(pval, vv[p][d]));
                                }
                            }
                        }
                    }
                }
                for (unsigned p = 0; p < 16; ++p) {
                    unsigned lane = hmrt::vision_order::group(p);
                    for (unsigned qi = 0; qi < 8; ++qi) {
                        uint32_t t = q0 + qi;
                        if (t >= n_tokens) continue;
                        bool bad = !std::isfinite(l[p][qi]) || !std::isfinite(m[p][qi]);
                        float inv = l[p][qi] > 0.f ? 1.f / l[p][qi] : 0.f;
                        for (unsigned d = 0; d < 4; ++d) {
                            float val = mul32(acc[p][qi][d], inv);
                            bad |= !std::isfinite(val);
                            r.out[size_t(t) * kHidden + h * kHeadDim + lane * 4 + d] =
                                f32_to_bf16(val);
                        }
                        r.invalid |= bad;
                    }
                }
            }
        }
    }
    return r;
}

void test_dpp_reduction_lane_mapping() {
    std::array<bool, 16> seen{};
    for (unsigned i = 0; i < 16; ++i) {
        unsigned g = hmrt::vision_order::group(i);
        CHECK(g < 16u && !seen[g]);
        seen[g] = true;
        CHECK(hmrt::vision_order::inv_group(g) == i);
        for (unsigned u = 0; u < 16; ++u)
            CHECK(hmrt::vision_order::group(i ^ u) ==
                  (hmrt::vision_order::group(i) ^ hmrt::vision_order::group(u)));
    }
    CHECK(hmrt::vision_order::group(15u) == 8u);
    CHECK(hmrt::vision_order::group(7u) == 4u);
    CHECK(hmrt::vision_order::group(3u) == 2u);
    CHECK(hmrt::vision_order::group(1u) == 1u);

    // Non-associative FP32 values chosen so that different XOR pairings round
    // differently: DPP masks (15,7,3,1) must equal strict logical masks
    // (8,4,2,1) at logical lane group(p) for every physical lane.
    const std::array<uint32_t, 16> logical_bits = {
        0xb85c59bbu, 0xc027b601u, 0x3f71dabdu, 0x482dcc3cu,
        0xc0a93304u, 0xc12b40adu, 0xbd71f483u, 0x3a4fc499u,
        0x376a9415u, 0x451ea3a8u, 0xc7077f28u, 0xbc133c5cu,
        0xbee5edf4u, 0xba06a8a2u, 0xbd9968e0u, 0xb74a4855u};
    std::array<float, 16> logical{};
    for (unsigned i = 0; i < 16; ++i) logical[i] = f32_from_bits(logical_bits[i]);
    std::array<float, 16> phys{};
    for (unsigned i = 0; i < 16; ++i) phys[i] = logical[hmrt::vision_order::group(i)];
    auto reduce = [](std::array<float, 16> cur, unsigned lane,
                     const unsigned (&masks)[4]) -> float {
        for (unsigned mask : masks) {
            std::array<float, 16> next{};
            for (unsigned i = 0; i < 16; ++i) next[i] = add32(cur[i], cur[i ^ mask]);
            cur = next;
        }
        return cur[lane];
    };
    const unsigned dpp_masks[4] = {15u, 7u, 3u, 1u};
    const unsigned ref_masks[4] = {8u, 4u, 2u, 1u};
    for (unsigned p = 0; p < 16; ++p) {
        float got = reduce(phys, p, dpp_masks);
        float want = reduce(logical, hmrt::vision_order::group(p), ref_masks);
        CHECK(f32_bits(got) == f32_bits(want));
    }
    // Negative control: applying the logical XOR masks directly to Gray-mapped
    // physical lanes pairs the wrong operands and must diverge on non-associative
    // FP32 values.
    bool wrong_detected = false;
    for (unsigned p = 0; p < 16; ++p) {
        float got = reduce(phys, p, ref_masks);
        float want = reduce(logical, hmrt::vision_order::group(p), ref_masks);
        if (f32_bits(got) != f32_bits(want)) wrong_detected = true;
    }
    CHECK(wrong_detected);
}

void test_dpp_attention_cases() {
    // HaloMesh BF16 cancellation control: V=[1,-113/128], S=[-1/8,0].
    for (uint32_t n : {2u, 32u, 33u}) {
        std::vector<uint16_t> qkv(size_t(n) * kQkvCols, 0u);
        qkv[size_t(0) * kQkvCols + 0] = f32_to_bf16(1.f);
        qkv[size_t(0) * kQkvCols + kPart + 0] = f32_to_bf16(-1.f);
        qkv[size_t(0) * kQkvCols + 2 * kPart + 0] = f32_to_bf16(1.f);
        if (n > 1)
            qkv[size_t(1) * kQkvCols + 2 * kPart + 0] = f32_to_bf16(-113.f / 128.f);
        auto ref = strict_attention(qkv, n, 0, 1);
        auto got = dpp_v2_sim(qkv, n, 0, 1);
        CHECK(!ref.invalid && !got.invalid);
        CHECK(got.out == ref.out);
        if (n == 2) CHECK(ref.out[0] == 0xb930u);
        if (n == 32) CHECK(ref.out[0] == 0xb726u);
        if (n == 33) CHECK(ref.out[0] == 0xb721u);
    }

    // All 16 heads over tile/head boundaries, with full patch tails.
    const std::vector<uint32_t> full_n = {1u, 2u, 17u, 33u, 65u, 129u, 257u};
    for (uint32_t n : full_n) {
        std::vector<uint16_t> qkv(size_t(n) * kQkvCols);
        uint32_t state = 0x51a7c0deu ^ (n * 2654435761u);
        for (auto &v : qkv) v = random_bf16(state);
        // Include BF16 subnormals and signed zero in V without changing finiteness.
        if (n >= 2) {
            qkv[size_t(0) * kQkvCols + 2 * kPart + 2048 + 0] = 0x0001u;
            qkv[size_t(0) * kQkvCols + 2 * kPart + 2048 + 1] = 0x8001u;
            qkv[size_t(0) * kQkvCols + 2 * kPart + 2048 + 2] = 0x8000u;
        }
        auto ref = strict_attention(qkv, n);
        auto got = dpp_v2_sim(qkv, n);
        CHECK(!ref.invalid && !got.invalid);
        CHECK(got.out == ref.out);
        // Force the other Br choice too, still within the same mapping contract.
        auto alt = dpp_v2_sim(qkv, n, 0, kHeads, n < kTileLargeMin);
        CHECK(alt.out == ref.out);
    }

    // Every tail remainder modulo 64/128/32 with a representative head subset.
    const std::vector<uint32_t> tail_n = {3u,   4u,   15u,  16u,  31u,  32u,
                                          63u,  64u,  127u, 128u, 255u, 256u};
    const std::array<uint32_t, 6> head_sel = {0u, 1u, 7u, 8u, 14u, 15u};
    for (uint32_t n : tail_n) {
        std::vector<uint16_t> qkv(size_t(n) * kQkvCols);
        uint32_t state = 0x9e3779b9u ^ (n * 0x9e3779b9u);
        for (auto &v : qkv) v = random_bf16(state);
        // qkv has all 16 heads; strict and DPP each run on a chosen subset.
        for (uint32_t hi : head_sel) {
            auto ref = strict_attention(qkv, n, hi, 1);
            auto got = dpp_v2_sim(qkv, n, hi, 1);
            CHECK(!ref.invalid && !got.invalid);
            CHECK(got.out == ref.out);
        }
    }

    // Head-offset / head-count slice contract and partial query tile.
    {
        const uint32_t n = 17u;
        std::vector<uint16_t> qkv(size_t(n) * kQkvCols);
        uint32_t state = 0x1234abcdu;
        for (auto &v : qkv) v = random_bf16(state);
        auto ref = strict_attention(qkv, n, 5u, 3u);
        auto got = dpp_v2_sim(qkv, n, 5u, 3u);
        CHECK(!ref.invalid && !got.invalid);
        CHECK(got.out == ref.out);
    }

    // Nonfinite rejection must match, and padded queries must not false reject.
    {
        const uint32_t n = 17u;
        std::vector<uint16_t> qkv(size_t(n) * kQkvCols, 0u);
        qkv[size_t(0) * kQkvCols + 2 * kPart + 0] = 0x7fc0u; // NaN V
        auto ref = strict_attention(qkv, n, 0, 1);
        auto got = dpp_v2_sim(qkv, n, 0, 1);
        CHECK(ref.invalid && got.invalid);
    }
    {
        const uint32_t n = 17u;
        std::vector<uint16_t> qkv(size_t(n) * kQkvCols, 0u);
        qkv[0] = 0x7f80u;                       // +Inf Q
        qkv[size_t(0) * kQkvCols + kPart] = f32_to_bf16(1.f); // K
        auto ref = strict_attention(qkv, n, 0, 1);
        auto got = dpp_v2_sim(qkv, n, 0, 1);
        CHECK(ref.invalid && got.invalid);
    }
}

void test_dpp_prepare_edges() {
    // prepare must preserve the exact baseline online-softmax branch semantics,
    // including +inf/-inf/NaN and signed zero/dot edges.
    const std::array<float, 14> edges = {
        -std::numeric_limits<float>::infinity(),
        -100.f,
        -0.125f,
        f32_from_bits(0x80010000u),
        -0.f,
        0.f,
        f32_from_bits(0x00000001u),
        2.f,
        0.125f,
        1.f,
        42.5f,
        1e20f,
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
    };
    for (float peak0 : edges) {
        for (float dot : edges) {
            float m_ref = peak0, l_ref = 1.25f, acc_ref = f32_from_bits(0x00010000u);
            float vv = f32_from_bits(0x80010000u);
            float sc = mul32(dot, 0.125f);
            float nm = std::fmax(m_ref, sc);
            float alpha = exp32(sub32(m_ref, nm));
            float p = exp32(sub32(sc, nm));
            l_ref = add32(mul32(l_ref, alpha), p);
            acc_ref = add32(mul32(acc_ref, alpha), mul32(p, vv));
            m_ref = nm;
            bool ref_bad = !std::isfinite(m_ref) || !std::isfinite(l_ref) ||
                           !std::isfinite(acc_ref);

            float m_v2 = peak0, l_v2 = 1.25f, acc_v2 = f32_from_bits(0x00010000u);
            auto st = hmrt::vision_order::prepare(m_v2, dot);
            float fac = exp32(st.arg);
            if (!st.rise) {
                l_v2 = add32(l_v2, fac);
                acc_v2 = add32(acc_v2, mul32(fac, vv));
            } else {
                float pval = st.rise_nonfinite ? sub32(m_v2, m_v2) : 1.f;
                l_v2 = add32(mul32(l_v2, fac), pval);
                acc_v2 = add32(mul32(acc_v2, fac), mul32(pval, vv));
            }
            bool v2_bad = !std::isfinite(m_v2) || !std::isfinite(l_v2) ||
                          !std::isfinite(acc_v2);
            CHECK(ref_bad == v2_bad);
            if (!ref_bad) {
                CHECK(f32_bits(m_ref) == f32_bits(m_v2));
                CHECK(f32_bits(l_ref) == f32_bits(l_v2));
                CHECK(f32_bits(acc_ref) == f32_bits(acc_v2));
            }
        }
    }
}

void test_partial_batches_and_scratch() {
    using namespace hmrt::vision_v1b;
    // Baseline vision chunks by 2048 and uses launch_rows only when cnt <= 16
    // (all vision GEMMs have k % 32 == 0 and n large). V1b split must assign
    // every row the same method as the chunk containing it.
    for (uint32_t n = 1; n <= 10240; ++n) {
        auto sp = split_vision_rows(n);
        CHECK(sp.wmma_rows + sp.tail_rows == n);
        for (uint32_t row = 0; row < n; ++row) {
            uint32_t chunk_start = (row / kVisionChunkRows) * kVisionChunkRows;
            uint32_t cnt = std::min(kVisionChunkRows, n - chunk_start);
            bool baseline_wmma = cnt > kLaunchRowsMax;
            bool v1b_wmma = row < sp.wmma_rows;
            CHECK(baseline_wmma == v1b_wmma);
        }
    }
    // Boundary semantics are explicit, including N<=16 and N%2048==1..16.
    for (uint32_t n : {1u, 2u, 15u, 16u, 17u, 31u, 32u, 2048u, 2049u, 2050u, 2064u,
                       2065u, 4096u, 4097u, 8418u, 10240u}) {
        auto sp = split_vision_rows(n);
        if (n <= 16) {
            CHECK(sp.wmma_rows == 0u && sp.tail_rows == n);
        } else if (n % 2048u >= 1u && n % 2048u <= 16u) {
            CHECK(sp.wmma_rows == n - n % 2048u && sp.tail_rows == n % 2048u);
        } else {
            CHECK(sp.wmma_rows == n && sp.tail_rows == 0u);
        }
    }
    CHECK(aligner_uses_wmma(16u) == false);
    CHECK(aligner_uses_wmma(17u) == true);

    // Scratch layout bounds, alignment, and non-overlap through max geometry.
    const size_t baseline_scratch =
        size_t(13504) * 10240u + size_t(18432) * 1024u + size_t(39424) * 2048u + 4096u;
    for (auto [n, l] : {std::pair{1u, 1u}, std::pair{17u, 3u}, std::pair{2050u, 230u},
                        std::pair{8418u, 943u}, std::pair{10240u, 1024u}}) {
        auto s = plan_scratch(n, l);
        CHECK(s.total_bytes <= baseline_scratch);
        const std::array<std::pair<size_t, size_t>, 10> segs = {{
            {s.patch_dev_off, size_t(n) * kPatchPad * 2u},
            {s.qkv_off, size_t(n) * kQkvCols * 2u},
            {s.x_off, size_t(n) * kHidden * 2u},
            {s.y_off, size_t(n) * kHidden * 2u},
            {s.attn_off, size_t(n) * kHidden * 2u},
            {s.grid_off, size_t(l) * kAlignIn * 2u},
            {s.mid_off, size_t(n) * kMlpInter * 2u},
            {s.align_mid_off, size_t(l) * kAlignHidden * 2u},
            {s.tail_f32_off, size_t(kLaunchRowsMax) * (2u * kMlpInter) * 4u},
            {s.tail_b16_off, size_t(kLaunchRowsMax) * (2u * kMlpInter) * 2u},
        }};
        for (size_t i = 0; i < segs.size(); ++i) {
            CHECK((segs[i].first & 255u) == 0u);
            CHECK(segs[i].first + segs[i].second <= s.total_bytes);
            if (i + 1u < segs.size())
                CHECK(segs[i].first + segs[i].second <= segs[i + 1u].first);
        }
    }
    // Vision scratch constant itself must have room for max V1b layout.
    auto max_layout = plan_scratch(10240u, 1024u);
    CHECK(max_layout.total_bytes <= baseline_scratch);
}

inline float sum_wave32(const std::array<float, 32> &vals, unsigned lane = 0) {
    std::array<float, 32> cur = vals;
    for (unsigned mask : {16u, 8u, 4u, 2u, 1u}) {
        std::array<float, 32> next{};
        for (unsigned i = 0; i < 32; ++i) next[i] = add32(cur[i], cur[i ^ mask]);
        cur = next;
    }
    return cur[lane];
}

inline float rsqrt_model(float x) {
    // Both fused and baseline kernels call device rsqrtf on the same FP32 sum.
    return 1.f / std::sqrt(x);
}

std::vector<uint16_t> baseline_rmsnorm_1024(const std::vector<uint16_t> &x,
                                            const std::vector<uint16_t> &w, uint32_t rows) {
    std::vector<uint16_t> y(size_t(rows) * 1024u);
    for (uint32_t r = 0; r < rows; ++r) {
        std::array<float, 8> sums{};
        for (unsigned warp = 0; warp < 8; ++warp) {
            std::array<float, 32> lane_ss{};
            for (unsigned lane = 0; lane < 32; ++lane) {
                unsigned tid = warp * 32 + lane;
                unsigned i = tid * 8u;
                float ss = 0.f;
                if (i < 1024u) {
                    for (unsigned j = 0; j < 8; ++j) {
                        float f = bf16_to_f32(x[size_t(r) * 1024u + i + j]);
                        ss = std::fmaf(f, f, ss);
                    }
                }
                lane_ss[lane] = ss;
            }
            sums[warp] = sum_wave32(lane_ss, 0u);
        }
        std::array<float, 32> top{};
        for (unsigned i = 0; i < 8; ++i) top[i] = sums[i];
        float sum = sum_wave32(top, 0u);
        float inv = rsqrt_model(sum / 1024.f + 1e-6f);
        for (unsigned c = 0; c < 1024u; ++c) {
            float v = bf16_to_f32(x[size_t(r) * 1024u + c]);
            float wv = bf16_to_f32(w[c]);
            y[size_t(r) * 1024u + c] = f32_to_bf16(mul32(mul32(v, inv), wv));
        }
    }
    return y;
}

std::vector<uint16_t> fused_rmsnorm_1024(const std::vector<uint16_t> &x,
                                         const std::vector<uint16_t> &w, uint32_t rows) {
    std::vector<uint16_t> y(size_t(rows) * 1024u);
    for (uint32_t r = 0; r < rows; ++r) {
        // 128 threads = four warps per row: the fold used by vision_rms_pair_1024.
        // Baseline sum_wave with four zero warps reduces to (s0+s2)+(s1+s3).
        std::array<float, 4> warp_sums{};
        for (unsigned warp = 0; warp < 4; ++warp) {
            std::array<float, 32> lane_src{};
            for (unsigned lane = 0; lane < 32; ++lane) {
                unsigned tid = warp * 32 + lane;
                unsigned i = tid * 8u;
                float ss = 0.f;
                for (unsigned j = 0; j < 8; ++j) {
                    float f = bf16_to_f32(x[size_t(r) * 1024u + i + j]);
                    ss = std::fmaf(f, f, ss);
                }
                lane_src[lane] = ss;
            }
            warp_sums[warp] = sum_wave32(lane_src, 0u);
        }
        float sum = add32(add32(warp_sums[0], warp_sums[2]),
                          add32(warp_sums[1], warp_sums[3]));
        float inv = rsqrt_model(sum / 1024.f + 1e-6f);
        for (unsigned c = 0; c < 1024u; ++c) {
            float v = bf16_to_f32(x[size_t(r) * 1024u + c]);
            float wv = bf16_to_f32(w[c]);
            y[size_t(r) * 1024u + c] = f32_to_bf16(mul32(mul32(v, inv), wv));
        }
    }
    return y;
}

void test_rmsnorm_and_grid_parity() {
    uint32_t state = 0x7f4a7c15u;
    const uint32_t nh = 5u, nw = 7u, n = nh * nw;
    std::vector<uint16_t> x(size_t(n) * 1024u), norm_w(1024u);
    for (auto &v : x) v = random_bf16(state);
    for (auto &v : norm_w) v = random_bf16(state);
    x[0] = 0x0001u;
    x[1] = 0x8000u;
    auto yb = baseline_rmsnorm_1024(x, norm_w, n);
    auto yf = fused_rmsnorm_1024(x, norm_w, n);
    CHECK(yb == yf);
    // sanity: all initial rows are finite
    bool finite_trace = true;
    for (size_t i = 0; i < 1024u; ++i)
        finite_trace = finite_trace && std::isfinite(bf16_to_f32(yb[i]));
    CHECK(finite_trace);

    // Baseline final norm + aligner grid vs fused norm_grid.
    uint32_t lh = (nh + 2u) / 3u, lw = (nw + 2u) / 3u, L = lh * lw;
    std::vector<uint16_t> grid_ref(size_t(L) * 9216u, 0xffffu);
    for (uint32_t l = 0; l < L; ++l) {
        uint32_t oh = l / lw, ow = l % lw;
        for (uint32_t c = 0; c < 1024u; ++c)
            for (uint32_t dy = 0; dy < 3u; ++dy)
                for (uint32_t dx = 0; dx < 3u; ++dx) {
                    uint32_t ih = oh * 3u + dy, iw = ow * 3u + dx;
                    uint16_t val = (ih < nh && iw < nw)
                                       ? yb[size_t(ih * nw + iw) * 1024u + c]
                                       : 0u;
                    grid_ref[size_t(l) * 9216u + c * 9u + dy * 3u + dx] = val;
                }
    }
    std::vector<uint16_t> grid_fused(size_t(L) * 9216u, 0xaaaau);
    for (uint32_t l = 0; l < L; ++l) {
        uint32_t oh = l / lw, ow = l % lw;
        for (uint32_t dy = 0; dy < 3u; ++dy)
            for (uint32_t dx = 0; dx < 3u; ++dx) {
                uint32_t ih = oh * 3u + dy, iw = ow * 3u + dx;
                if (ih < nh && iw < nw) {
                    std::vector<uint16_t> row(size_t(1024u));
                    for (uint32_t c = 0; c < 1024u; ++c)
                        row[c] = x[size_t(ih * nw + iw) * 1024u + c];
                    auto yr = fused_rmsnorm_1024(row, norm_w, 1u);
                    for (uint32_t c = 0; c < 1024u; ++c)
                        grid_fused[size_t(l) * 9216u + c * 9u + dy * 3u + dx] = yr[c];
                } else {
                    for (uint32_t c = 0; c < 1024u; ++c)
                        grid_fused[size_t(l) * 9216u + c * 9u + dy * 3u + dx] = 0u;
                }
            }
    }
    CHECK(grid_fused == grid_ref);

    // Nonfinite propagation parity.
    x[size_t(n - 1u) * 1024u + 17u] = 0x7fc0u;
    auto bad_b = baseline_rmsnorm_1024(x, norm_w, n);
    auto bad_f = fused_rmsnorm_1024(x, norm_w, n);
    CHECK(bad_b == bad_f);
}

constexpr float kVisionInv[16] = {
    1.f, 0.562341325f, 0.316227766f, 0.177827941f, 0.1f, 0.0562341325f, 0.0316227766f,
    0.0177827941f, 0.01f, 0.00562341325f, 0.00316227766f, 0.00177827941f, 0.001f,
    0.000562341325f, 0.000316227766f, 0.000177827941f};

inline float deterministic_acc(uint32_t row, uint32_t col) {
    uint32_t h = row * 73856093u ^ col * 19349663u;
    h ^= h >> 13;
    h *= 0x5bd1e995u;
    h ^= h >> 15;
    // Keep values well-conditioned for BF16 epilogues, with non-zero frac.
    return float(int(h % 4001) - 2000) * 0.03125f + 0.0009765625f;
}

inline uint16_t deterministic_bias(uint32_t col) {
    uint32_t h = col * 2654435761u;
    h ^= h >> 16;
    return f32_to_bf16(float(int(h % 401) - 200) * 0.0078125f);
}

// Reference for fused norm1 + wqkv + bias + RoPE output epilogue.
std::vector<uint16_t> rope_reference(uint32_t n_rows, uint32_t n_w, uint32_t row_start,
                                     uint32_t rows, uint32_t cols = 3072u) {
    (void)n_rows;
    std::vector<uint16_t> out(size_t(rows) * cols, 0u);
    for (uint32_t rl = 0; rl < rows; ++rl) {
        uint32_t r = row_start + rl;
        uint32_t ih = r / n_w, iw = r % n_w;
        for (uint32_t c = 0; c < cols; ++c) {
            uint16_t biased = f32_to_bf16(
                add32(deterministic_acc(r, c), bf16_to_f32(deterministic_bias(c))));
            out[size_t(rl) * cols + c] = biased;
        }
        // Q and K only (parts 0 and 1).
        for (uint32_t part = 0; part < 2u; ++part)
            for (uint32_t h = 0; h < kHeads; ++h)
                for (uint32_t pair = 0; pair < 32u; ++pair) {
                    float pos = float(pair < 16u ? ih : iw);
                    float phase = mul32(pos, kVisionInv[pair & 15u]);
                    float s = float(std::sin(phase)), c = float(std::cos(phase));
                    uint32_t base = part * kPart + h * kHeadDim;
                    float a = bf16_to_f32(out[size_t(rl) * cols + base + pair]);
                    float b = bf16_to_f32(out[size_t(rl) * cols + base + pair + 32u]);
                    out[size_t(rl) * cols + base + pair] =
                        f32_to_bf16(sub32(mul32(a, c), mul32(b, s)));
                    out[size_t(rl) * cols + base + pair + 32u] =
                        f32_to_bf16(add32(mul32(b, c), mul32(a, s)));
                }
    }
    return out;
}

void test_rope_and_norm_wqkv_mapping() {
    auto run_case = [&](uint32_t n_rows, uint32_t block_row, uint32_t rows_template, uint32_t n_w) {
        const uint32_t live = std::min(rows_template, n_rows > block_row ? n_rows - block_row : 0u);
        std::vector<uint16_t> got(size_t(rows_template) * 3072u, 0xbeefu);
        std::vector<uint8_t> count(size_t(rows_template) * 3072u, 0);
        // Model every wave/lane output exactly as k_vision_norm_wqkv_rope.
        for (uint32_t c_tile = 0; c_tile < 24u; ++c_tile) {
            uint32_t col = c_tile * 128u;
            bool is_qk = c_tile < 16u;
            for (uint32_t wave = 0; wave < 8u; ++wave) {
                uint32_t ar = (rows_template == 64u) ? (wave / 2u) * 16u : (wave / 4u) * 16u;
                if (rows_template == 64u) {
                    uint32_t head_sub = (wave % 2u) * 64u;
                    for (unsigned p = 0; p < 2u; ++p) {
                        uint32_t pair = p * 16u;
                        for (unsigned l = 0; l < 16u; ++l) {
                            uint32_t pair_idx = pair + l;
                            uint32_t c_lo = col + head_sub + pair_idx;
                            uint32_t c_hi = c_lo + 32u;
                            uint32_t c_lo_bias = col + head_sub + pair_idx;
                            uint32_t c_hi_bias = c_hi;
                            for (unsigned d = 0; d < 8u; ++d) {
                                uint32_t r_loc = ar + 2u * d + (0u);
                                // half=0 and half=1 are separate lanes in wave32.
                                for (unsigned half = 0; half < 2u; ++half) {
                                    uint32_t rl = r_loc + half;
                                    if (rl >= rows_template) continue;
                                    uint32_t r = block_row + rl;
                                    if (r >= n_rows) continue;
                                    float va = deterministic_acc(r, c_lo_bias);
                                    float vb = deterministic_acc(r, c_hi_bias);
                                    uint16_t qa = f32_to_bf16(
                                        add32(va, bf16_to_f32(deterministic_bias(c_lo_bias))));
                                    uint16_t qb = f32_to_bf16(
                                        add32(vb, bf16_to_f32(deterministic_bias(c_hi_bias))));
                                    if (is_qk) {
                                        uint32_t ih = r / n_w, iw = r % n_w;
                                        float pos = float(pair_idx < 16u ? ih : iw);
                                        float phase = mul32(pos, kVisionInv[pair_idx & 15u]);
                                        float s = float(std::sin(phase)), c = float(std::cos(phase));
                                        float fa = bf16_to_f32(qa), fb = bf16_to_f32(qb);
                                        qa = f32_to_bf16(sub32(mul32(fa, c), mul32(fb, s)));
                                        qb = f32_to_bf16(add32(mul32(fb, c), mul32(fa, s)));
                                    }
                                    got[size_t(rl) * 3072u + c_lo] = qa;
                                    got[size_t(rl) * 3072u + c_hi] = qb;
                                    ++count[size_t(rl) * 3072u + c_lo];
                                    ++count[size_t(rl) * 3072u + c_hi];
                                }
                            }
                        }
                    }
                } else {
                    uint32_t head_sub = ((wave % 4u) / 2u) * 64u;
                    uint32_t pair_sub = ((wave % 4u) % 2u) * 16u;
                    for (unsigned l = 0; l < 16u; ++l) {
                        uint32_t pair_idx = pair_sub + l;
                        uint32_t c_lo = col + head_sub + pair_idx;
                        uint32_t c_hi = c_lo + 32u;
                        for (unsigned half = 0; half < 2u; ++half) {
                            for (unsigned d = 0; d < 8u; ++d) {
                                uint32_t rl = ar + 2u * d + half;
                                if (rl >= rows_template) continue;
                                uint32_t r = block_row + rl;
                                if (r >= n_rows) continue;
                                float va = deterministic_acc(r, c_lo);
                                float vb = deterministic_acc(r, c_hi);
                                uint16_t qa = f32_to_bf16(
                                    add32(va, bf16_to_f32(deterministic_bias(c_lo))));
                                uint16_t qb = f32_to_bf16(
                                    add32(vb, bf16_to_f32(deterministic_bias(c_hi))));
                                if (is_qk) {
                                    uint32_t ih = r / n_w, iw = r % n_w;
                                    float pos = float(pair_idx < 16u ? ih : iw);
                                    float phase = mul32(pos, kVisionInv[pair_idx & 15u]);
                                    float s = float(std::sin(phase)), c = float(std::cos(phase));
                                    float fa = bf16_to_f32(qa), fb = bf16_to_f32(qb);
                                    qa = f32_to_bf16(sub32(mul32(fa, c), mul32(fb, s)));
                                    qb = f32_to_bf16(add32(mul32(fb, c), mul32(fa, s)));
                                }
                                got[size_t(rl) * 3072u + c_lo] = qa;
                                got[size_t(rl) * 3072u + c_hi] = qb;
                                ++count[size_t(rl) * 3072u + c_lo];
                                ++count[size_t(rl) * 3072u + c_hi];
                            }
                        }
                    }
                }
            }
        }
        for (uint32_t rl = 0; rl < live; ++rl)
            for (uint32_t c = 0; c < 3072u; ++c) CHECK(count[size_t(rl) * 3072u + c] == 1);
        auto ref = rope_reference(n_rows, n_w, block_row, live);
        for (uint32_t i = 0; i < live * 3072u; ++i) CHECK(got[i] == ref[i]);
    };

    // Rows=32 (rows<2048) full block and partial block.
    run_case(45u, 0u, 32u, 7u);
    run_case(45u, 32u, 32u, 7u);
    // Rows=64 (rows>=2048) full block, 2-row tail at N=2050, and the
    // production Case-9 partial block at N=8418 (block row 8384, 34 live rows).
    run_case(70u, 0u, 64u, 11u);
    run_case(2050u, 2048u, 64u, 17u);
    run_case(8418u, 8384u, 64u, 122u);

    // vision_rope_range tail must match baseline k_vision_rope for the targeted
    // rows and leave every other row untouched.
    auto apply_rope_token = [&](std::vector<uint16_t> &arr, uint32_t tok, uint32_t n_w) {
        uint32_t ih = tok / n_w, iw = tok % n_w;
        for (uint32_t pair = 0; pair < 32u; ++pair) {
            float pos = float(pair < 16u ? ih : iw);
            float phase = mul32(pos, kVisionInv[pair & 15u]);
            float s = float(std::sin(phase)), c = float(std::cos(phase));
            for (uint32_t part = 0; part < 2u; ++part)
                for (uint32_t h = 0; h < kHeads; ++h) {
                    uint32_t off = part * kPart + h * kHeadDim + pair;
                    float a = bf16_to_f32(arr[size_t(tok) * 3072u + off]);
                    float b = bf16_to_f32(arr[size_t(tok) * 3072u + off + 32u]);
                    arr[size_t(tok) * 3072u + off] =
                        f32_to_bf16(sub32(mul32(a, c), mul32(b, s)));
                    arr[size_t(tok) * 3072u + off + 32u] =
                        f32_to_bf16(add32(mul32(b, c), mul32(a, s)));
                }
        }
    };
    auto run_rope_range = [&](uint32_t n_w, uint32_t row_off, uint32_t count) {
        uint32_t total = row_off + count;
        std::vector<uint16_t> base(size_t(total) * 3072u);
        uint32_t state = 0xabcdef01u ^ row_off;
        for (auto &v : base) v = random_bf16(state);
        auto baseline_all = base;
        for (uint32_t tok = 0; tok < total; ++tok) apply_rope_token(baseline_all, tok, n_w);
        auto range = base;
        for (uint32_t i = 0; i < count; ++i) apply_rope_token(range, row_off + i, n_w);
        for (uint32_t tok = 0; tok < total; ++tok) {
            bool in_range = tok >= row_off && tok < row_off + count;
            for (uint32_t c = 0; c < 3072u; ++c) {
                uint16_t want = in_range
                                    ? baseline_all[size_t(tok) * 3072u + c]
                                    : base[size_t(tok) * 3072u + c];
                CHECK(range[size_t(tok) * 3072u + c] == want);
            }
        }
    };
    run_rope_range(7u, 17u, 7u);
    run_rope_range(1u, 3u, 4u);
    run_rope_range(13u, 100u, 9u);
}

void test_gemm_epilogue_mapping_and_cancellation() {
    // 64x128 GEMM tile coverage: each (row,col) written exactly once.
    {
        std::vector<uint8_t> count(64u * 128u, 0);
        for (uint32_t wave = 0; wave < 8u; ++wave) {
            uint32_t ar = (wave / 2u) * 16u;
            for (uint32_t l = 0; l < 16u; ++l) {
                uint32_t bc = (wave % 2u) * 64u + l;
                for (uint32_t j = 0; j < 4u; ++j)
                    for (uint32_t d = 0; d < 8u; ++d)
                        for (uint32_t half = 0; half < 2u; ++half) {
                            uint32_t r = ar + 2u * d + half;
                            uint32_t c = bc + 16u * j;
                            CHECK(r < 64u && c < 128u);
                            ++count[r * 128u + c];
                        }
            }
        }
        for (auto v : count) CHECK(v == 1u);
    }
    // mlp_w1_silu 64x64 paired gate/up coverage.
    {
        std::vector<uint8_t> count(64u * 64u, 0);
        for (uint32_t wave = 0; wave < 8u; ++wave) {
            uint32_t ar = (wave / 2u) * 16u;
            uint32_t sub = (wave % 2u) * 32u;
            for (uint32_t l = 0; l < 16u; ++l)
                for (uint32_t p = 0; p < 2u; ++p)
                    for (uint32_t d = 0; d < 8u; ++d)
                        for (uint32_t half = 0; half < 2u; ++half) {
                            uint32_t r = ar + 2u * d + half;
                            uint32_t c = sub + 16u * p + l;
                            CHECK(r < 64u && c < 64u);
                            ++count[r * 64u + c];
                        }
        }
        for (auto v : count) CHECK(v == 1u);
    }
    // wo_res_norm Rows=32 and Rows=64 coverage.
    for (uint32_t rows : {32u, 64u}) {
        std::vector<uint8_t> count(size_t(rows) * 128u, 0);
        const uint32_t groups = rows == 64u ? 4u : 2u;
        for (uint32_t wave = 0; wave < 8u; ++wave) {
            uint32_t ar = (rows == 64u) ? (wave / 2u) * 16u : (wave / 4u) * 16u;
            uint32_t bc0 = (rows == 64u) ? (wave % 2u) * 64u : (wave % 4u) * 32u;
            for (uint32_t l = 0; l < 16u; ++l) {
                uint32_t bc = bc0 + l;
                for (uint32_t j = 0; j < groups; ++j)
                    for (uint32_t d = 0; d < 8u; ++d)
                        for (uint32_t half = 0; half < 2u; ++half) {
                            uint32_t r = ar + 2u * d + half;
                            uint32_t c = bc + 16u * j;
                            CHECK(r < rows && c < 128u);
                            ++count[r * 128u + c];
                        }
            }
        }
        for (auto v : count) CHECK(v == 1u);
    }

    // BF16 cancellation/rounding witness for residual epilogues.
    auto baseline_res_add = [](uint16_t x, float proj, uint16_t bias) -> uint16_t {
        uint16_t p = f32_to_bf16(add32(proj, bf16_to_f32(bias)));
        return f32_to_bf16(add32(bf16_to_f32(x), bf16_to_f32(p)));
    };
    auto fused_res_add = [](uint16_t x, float proj, uint16_t bias) -> uint16_t {
        uint16_t p = f32_to_bf16(add32(proj, bf16_to_f32(bias)));
        uint16_t xnew = f32_to_bf16(add32(bf16_to_f32(x), bf16_to_f32(p)));
        return xnew;
    };
    {
        const uint16_t x = f32_to_bf16(128.f);
        const uint16_t bias = f32_to_bf16(0.f);
        const float proj = 0.501953125f; // BF16 rounds to 0.5
        uint16_t ref = baseline_res_add(x, proj, bias);
        uint16_t got = fused_res_add(x, proj, bias);
        CHECK(got == ref);
        CHECK(ref == f32_to_bf16(128.f));
        uint16_t if_f32_kept = f32_to_bf16(add32(bf16_to_f32(x), add32(proj, 0.f)));
        CHECK(if_f32_kept != ref); // proves the intermediate BF16 rounding is observable
    }
    {
        const uint16_t x = f32_to_bf16(1.f);
        const uint16_t bias = f32_to_bf16(-1.f);
        const float proj = 0.001953125f; // rounds away to 0 in BF16
        uint16_t ref = baseline_res_add(x, proj, bias);
        CHECK(ref == 0u);
        CHECK(fused_res_add(x, proj, bias) == ref);
    }
}

void test_yield_contract_and_flags() {
    // Stage-dependency model of layers_v1b: only x survives a layer boundary.
    // Poison y/qkv/attn/mid at each slice boundary; result must be unchanged.
    auto run = [](unsigned slice, bool poison) -> std::vector<uint32_t> {
        std::vector<uint32_t> x(8), y(8), qkv(24), attn(8), mid(16);
        for (uint32_t i = 0; i < x.size(); ++i) x[i] = 0x10000000u + i * 17u;
        for (uint32_t i = 0; i < y.size(); ++i) y[i] = i;
        for (uint32_t i = 0; i < qkv.size(); ++i) qkv[i] = i * 3u;
        for (uint32_t i = 0; i < attn.size(); ++i) attn[i] = i * 5u;
        for (uint32_t i = 0; i < mid.size(); ++i) mid[i] = i * 7u;
        auto layer = [&](uint32_t b) {
            // stage 1: norm_wqkv_rope writes y and qkv from x.
            for (uint32_t i = 0; i < 8u; ++i) y[i] = (x[i] ^ (0x9e3779b9u * (b + 1u)));
            for (uint32_t i = 0; i < 24u; ++i)
                qkv[i] = y[i % 8u] + 0x1111u * (i + 1u) + b;
            // stage 2: attention writes attn from qkv.
            for (uint32_t i = 0; i < 8u; ++i)
                attn[i] = qkv[i] ^ qkv[8u + i] ^ qkv[16u + i] ^ b;
            // stage 3: wo_res_norm reads attn and x, writes x and y.
            for (uint32_t i = 0; i < 8u; ++i) {
                uint32_t proj = attn[i] * 3u + b;
                x[i] = x[i] + (proj & 0xffffu);
                y[i] = (x[i] ^ (0x85ebca6bu * (b + 1u)));
            }
            // stage 4: mlp_w1_silu writes mid from y.
            for (uint32_t i = 0; i < 16u; ++i)
                mid[i] = (y[i % 8u] * 5u + 0x2222u * (i + 1u) + b);
            // stage 5: mlp_w2_res reads mid, updates x.
            for (uint32_t i = 0; i < 8u; ++i)
                x[i] = x[i] + (mid[i] ^ mid[8u + i] ^ 0x3333u);
        };
        const unsigned step = slice ? slice : 32u;
        for (uint32_t first = 0; first < 32u; first += step) {
            uint32_t end = std::min(first + step, 32u);
            for (uint32_t b = first; b < end; ++b) layer(b);
            if (end < 32u && poison) {
                std::fill(y.begin(), y.end(), 0xdeadbeefu);
                std::fill(qkv.begin(), qkv.end(), 0xdeadbeefu);
                std::fill(attn.begin(), attn.end(), 0xdeadbeefu);
                std::fill(mid.begin(), mid.end(), 0xdeadbeefu);
            }
        }
        // Final norm_grid only consumes x.
        std::vector<uint32_t> out(16);
        for (uint32_t i = 0; i < 16u; ++i)
            out[i] = (x[i % 8u] ^ (0xc2b2ae35u * (i + 1u)));
        return out;
    };
    auto baseline = run(32u, false);
    for (unsigned slice : {1u, 2u, 3u, 5u, 7u, 16u, 31u, 32u, 0u, 33u}) {
        CHECK(run(slice, true) == baseline);
    }

    // Flag parser fails closed on any non-0/1 value.
    auto parse = [](const char *name, uint32_t &out) {
        return hmrt::vision_v1b::parse_flag_01(name, out);
    };
    uint32_t out = 99u;
    unsetenv("HM_AUDIT_FLAG_ONLY");
    CHECK(parse("HM_AUDIT_FLAG_ONLY", out) && out == 0u);
    for (const char *bad : {"", "2", "-1", " 1", "1 ", "true", "0x1", "10"}) {
        setenv("HM_AUDIT_FLAG_ONLY", bad, 1);
        CHECK(!parse("HM_AUDIT_FLAG_ONLY", out));
    }
    setenv("HM_AUDIT_FLAG_ONLY", "1", 1);
    CHECK(parse("HM_AUDIT_FLAG_ONLY", out) && out == 1u);
    unsetenv("HM_AUDIT_FLAG_ONLY");
}

struct FakeArena {
    uint8_t *host = nullptr;
    uint8_t *dev = nullptr;
    size_t bytes = 0;
    void release() {
        host = nullptr;
        dev = nullptr;
        bytes = 0;
    }
};
struct FakeTensorRef {
    const uint8_t *ptr = nullptr;
    uint64_t bytes = 0;
};
struct FakeVisionTensor {
    FakeTensorRef local;
    const uint8_t *full_dev = nullptr;
};
struct FakeBlock {
    FakeVisionTensor wqkv_w, wqkv_b, wo_w, wo_b, mlp_w1, mlp_w2, norm1, norm2;
};
struct FakeModelWeights {
    FakeArena vision_arena;
    struct Meta {
        uint64_t resident_bytes = 0;
    } meta;
    std::unordered_map<std::string, FakeTensorRef> tensors;
    FakeVisionTensor patch_w, patch_b, norm_w, aligner_w1, aligner_w1_b, aligner_w2,
        aligner_w2_b, image_start, image_end, image_newline;
    std::vector<FakeBlock> vision_blocks;
};

void test_shard_layout_and_release() {
    using namespace hmrt;
    // Layout must reproduce legacy monolithic 2 MiB arena accounting exactly.
    auto legacy = [](uint64_t s0, uint64_t s1, uint64_t s2) -> std::array<uint64_t, 4> {
        uint64_t base[3], total = 0;
        const uint64_t sz[3] = {s0, s1, s2};
        for (int k = 0; k < 3; ++k) {
            base[k] = total;
            total = arena_align_2m(total + sz[k]);
        }
        return {base[0], base[1], base[2], total};
    };
    const uint64_t cases[][3] = {
        {0, 0, 0},
        {1, 0, 323502080},
        {12345, 67890, 323502080},
        {2ull << 20, 3ull << 20, 2ull << 20},
        {4097, 4097, 323502081},
        {100ull << 20, 2ull, 1ull},
    };
    for (const auto &c : cases) {
        uint64_t sec[4] = {c[0], c[1], c[2], 0};
        auto layout = load_arena_layout(sec);
        auto old = legacy(c[0], c[1], c[2]);
        CHECK(layout.base[0] == old[0]);
        CHECK(layout.base[1] == old[1]);
        CHECK(layout.main_arena_bytes == old[1] + arena_align_2m(c[1]));
        CHECK(layout.vision_arena_bytes == arena_align_2m(c[2]));
        CHECK(layout.resident_total_bytes == old[3]);
    }
    CHECK(arena_align_2m(0) == 0u);
    CHECK(arena_align_2m(1) == (2ull << 20));
    CHECK(resident_bytes_after_release(1000, 100) == 900);
    CHECK(resident_bytes_after_release(100, 100) == 0);
    CHECK(resident_bytes_after_release(50, 100) == 0);

    // Release contract: exact accounting, only released device range cleared,
    // local refs cleared, gathered full_dev refs retained, second release no-op.
    const uintptr_t base = 0x10000000ull;
    const uint64_t released = 323502080ull;
    FakeModelWeights w;
    w.vision_arena.host = reinterpret_cast<uint8_t *>(base + (1ull << 30));
    w.vision_arena.dev = reinterpret_cast<uint8_t *>(base);
    w.vision_arena.bytes = released;
    w.meta.resident_bytes = 2000000000ull;
    w.patch_w.local = {reinterpret_cast<const uint8_t *>(base + 16), 32};
    w.patch_w.full_dev = reinterpret_cast<const uint8_t *>(base + (2ull << 30));
    w.patch_b.local = {reinterpret_cast<const uint8_t *>(base + released - 1), 2};
    w.norm_w.local = {reinterpret_cast<const uint8_t *>(base + 128), 2048};
    w.image_start.local = {reinterpret_cast<const uint8_t *>(base + 256), 2048};
    w.vision_blocks.resize(1);
    w.vision_blocks[0].wqkv_w.local = {reinterpret_cast<const uint8_t *>(base + 4096), 6144};
    w.vision_blocks[0].wqkv_w.full_dev = reinterpret_cast<const uint8_t *>(base + (3ull << 30));
    w.tensors["inside_lo"] = {reinterpret_cast<const uint8_t *>(base), 16};
    w.tensors["inside_hi"] = {reinterpret_cast<const uint8_t *>(base + released - 1), 16};
    w.tensors["outside_hi"] = {reinterpret_cast<const uint8_t *>(base + released), 16};
    w.tensors["outside_lo"] = {reinterpret_cast<const uint8_t *>(base - 1), 16};
    w.tensors["null"] = {nullptr, 0};

    const uint64_t freed = release_vision_shard_arena(w);
    CHECK(freed == released);
    CHECK(w.vision_arena.bytes == 0 && w.vision_arena.dev == nullptr && w.vision_arena.host == nullptr);
    CHECK(w.meta.resident_bytes == 2000000000ull - released);
    CHECK(w.tensors["inside_lo"].ptr == nullptr && w.tensors["inside_lo"].bytes == 0);
    CHECK(w.tensors["inside_hi"].ptr == nullptr && w.tensors["inside_hi"].bytes == 0);
    CHECK(w.tensors["outside_hi"].ptr == reinterpret_cast<const uint8_t *>(base + released));
    CHECK(w.tensors["outside_lo"].ptr == reinterpret_cast<const uint8_t *>(base - 1));
    CHECK(w.tensors["null"].ptr == nullptr);
    CHECK(w.patch_w.local.ptr == nullptr && w.patch_w.local.bytes == 0);
    CHECK(w.patch_w.full_dev == reinterpret_cast<const uint8_t *>(base + (2ull << 30)));
    CHECK(w.patch_b.local.ptr == nullptr && w.norm_w.local.ptr == nullptr);
    CHECK(w.image_start.local.ptr == nullptr);
    CHECK(w.vision_blocks[0].wqkv_w.local.ptr == nullptr);
    CHECK(w.vision_blocks[0].wqkv_w.full_dev ==
          reinterpret_cast<const uint8_t *>(base + (3ull << 30)));

    const uint64_t second = release_vision_shard_arena(w);
    CHECK(second == 0u);
    CHECK(w.meta.resident_bytes == 2000000000ull - released);
}

} // namespace

int main() {
    test_dpp_reduction_lane_mapping();
    test_dpp_prepare_edges();
    test_dpp_attention_cases();
    test_partial_batches_and_scratch();
    test_rmsnorm_and_grid_parity();
    test_rope_and_norm_wqkv_mapping();
    test_gemm_epilogue_mapping_and_cancellation();
    test_yield_contract_and_flags();
    test_shard_layout_and_release();
    if (g_failures) {
        std::fprintf(stderr, "test_vision_fused_independent: %d FAILURE(S)\n", g_failures);
        return 1;
    }
    std::printf("test_vision_fused_independent: all independent checks passed\n");
    return 0;
}
