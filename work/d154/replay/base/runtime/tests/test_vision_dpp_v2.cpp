#include "vision_order.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

inline uint32_t f32_bits(float x) { return std::bit_cast<uint32_t>(x); }
inline float f32_from_bits(uint32_t u) { return std::bit_cast<float>(u); }
inline float bf16_to_f32(uint16_t b) { return f32_from_bits(uint32_t(b) << 16); }

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = f32_bits(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline bool bits_equal_or_both_nan(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    return f32_bits(a) == f32_bits(b);
}

inline float sim_dpp_reduce16(const std::array<float, 16> &phys_vals, unsigned phys_lane) {
    // Exact hardware execution of the 4 physical DPP instructions in k_vision_attn_dpp_v2:
    //   row_mirror        -> i ^ 15
    //   row_half_mirror   -> i ^ 7
    //   quad_perm:[3,2,1,0] -> i ^ 3
    //   quad_perm:[1,0,3,2] -> i ^ 1
    std::array<float, 16> cur = phys_vals;
    for (unsigned mask : {15u, 7u, 3u, 1u}) {
        std::array<float, 16> next{};
        for (unsigned i = 0; i < 16; ++i) next[i] = cur[i] + cur[i ^ mask];
        cur = next;
    }
    return cur[phys_lane];
}

inline float sim_ref_reduce16(const std::array<float, 16> &logical_vals, unsigned logical_lane) {
    std::array<float, 16> cur = logical_vals;
    for (unsigned mask : {8u, 4u, 2u, 1u}) {
        std::array<float, 16> next{};
        for (unsigned i = 0; i < 16; ++i) next[i] = cur[i] + cur[i ^ mask];
        cur = next;
    }
    return cur[logical_lane];
}

struct AttnResult {
    std::vector<uint16_t> out;
    bool invalid = false;
};

// Bit-exact host simulation of baseline k_vision_attn_tiled_strict (runtime_ops.hip:1370)
// compiled under -fno-fast-math -ffp-contract=off.
AttnResult run_strict_reference(const std::vector<uint16_t> &qkv, uint32_t n_tokens,
                                uint32_t heads = 2) {
    AttnResult r;
    r.out.assign(size_t(n_tokens) * heads * 64u, 0u);
    const float scale = 0.125f;
    for (uint32_t h = 0; h < heads; ++h) {
        for (uint32_t q_idx = 0; q_idx < n_tokens; ++q_idx) {
            std::array<std::array<float, 4>, 16> q{};
            std::array<std::array<float, 4>, 16> acc{};
            std::array<float, 16> m{}, l{};
            for (unsigned lane = 0; lane < 16; ++lane) {
                for (int d = 0; d < 4; ++d)
                    q[lane][d] = bf16_to_f32(qkv[size_t(q_idx) * 3072u + h * 64u + lane * 4u + d]);
                m[lane] = -INFINITY;
                l[lane] = 0.f;
            }
            for (uint32_t k = 0; k < n_tokens; ++k) {
                std::array<std::array<float, 4>, 16> kv{}, vv{};
                std::array<float, 16> partial{};
                for (unsigned lane = 0; lane < 16; ++lane) {
                    for (int d = 0; d < 4; ++d) {
                        kv[lane][d] = bf16_to_f32(
                            qkv[size_t(k) * 3072u + 1024u + h * 64u + lane * 4u + d]);
                        vv[lane][d] = bf16_to_f32(
                            qkv[size_t(k) * 3072u + 2048u + h * 64u + lane * 4u + d]);
                    }
                    float dot = 0.f;
                    for (int d = 0; d < 4; ++d) dot += q[lane][d] * kv[lane][d];
                    partial[lane] = dot;
                }
                for (unsigned lane = 0; lane < 16; ++lane) {
                    float dot = sim_ref_reduce16(partial, lane);
                    float sc = dot * scale;
                    float nm = std::fmax(m[lane], sc);
                    float alpha = std::exp(m[lane] - nm);
                    float p = std::exp(sc - nm);
                    l[lane] = l[lane] * alpha + p;
                    for (int d = 0; d < 4; ++d)
                        acc[lane][d] = acc[lane][d] * alpha + p * vv[lane][d];
                    m[lane] = nm;
                }
            }
            for (unsigned lane = 0; lane < 16; ++lane) {
                bool inv_flag = !std::isfinite(l[lane]) || !std::isfinite(m[lane]);
                float inv = l[lane] > 0.f ? 1.f / l[lane] : 0.f;
                for (int d = 0; d < 4; ++d) {
                    float val = acc[lane][d] * inv;
                    inv_flag |= !std::isfinite(val);
                    r.out[size_t(q_idx) * heads * 64u + h * 64u + lane * 4u + d] = f32_to_bf16(val);
                }
                r.invalid |= inv_flag;
            }
        }
    }
    return r;
}

// Bit-exact host simulation of k_vision_attn_dpp_v2<Threads>, including linear
// 32-key LDS double-buffering, Gray-code DPP reduction, 8-query wave32 SFU
// packing + v_permlane16 broadcast, uniform !rise fast path, and padded tail queries.
AttnResult run_dpp_v2_sim(const std::vector<uint16_t> &qkv, uint32_t n_tokens,
                          uint32_t heads = 2, bool force_large_tile = false) {
    AttnResult r;
    r.out.assign(size_t(n_tokens) * heads * 64u, 0u);
    const unsigned br = (force_large_tile || hmrt::vision_order::use_large_tile(n_tokens))
                            ? hmrt::vision_order::kDppV2TileLarge
                            : hmrt::vision_order::kDppV2TileSmall;
    const unsigned half_waves = br / 8u;
    const unsigned q_tiles = (n_tokens + br - 1u) / br;
    std::array<std::array<uint32_t, 2048>, 2> tile{};

    auto load_tile = [&](unsigned slot, unsigned base, unsigned h) {
        for (unsigned row = 0; row < 32u; ++row) {
            bool live = base + row < n_tokens;
            for (unsigned w = 0; w < 32u; ++w) {
                if (live) {
                    size_t k_off = size_t(base + row) * 3072u + 1024u + size_t(h) * 64u + w * 2u;
                    size_t v_off = k_off + 1024u;
                    tile[slot][row * 32u + w] =
                        uint32_t(qkv[k_off]) | (uint32_t(qkv[k_off + 1]) << 16);
                    tile[slot][1024u + row * 32u + w] =
                        uint32_t(qkv[v_off]) | (uint32_t(qkv[v_off + 1]) << 16);
                } else {
                    tile[slot][row * 32u + w] = 0u;
                    tile[slot][1024u + row * 32u + w] = 0u;
                }
            }
        }
    };

    for (uint32_t h = 0; h < heads; ++h) {
        for (unsigned qt_blk = 0; qt_blk < q_tiles; ++qt_blk) {
            for (unsigned hw = 0; hw < half_waves; ++hw) {
                unsigned q0 = qt_blk * br + hw * 8u;
                // State per physical lane 0..15, 8 queries each
                std::array<std::array<std::array<float, 4>, 8>, 16> q{}, acc{};
                std::array<std::array<float, 8>, 16> m{}, l{};
                for (unsigned hl = 0; hl < 16; ++hl) {
                    unsigned lane = hmrt::vision_order::group(hl);
                    for (unsigned qi = 0; qi < 8; ++qi) {
                        uint32_t qt = q0 + qi;
                        if (qt < n_tokens) {
                            for (int d = 0; d < 4; ++d)
                                q[hl][qi][d] = bf16_to_f32(
                                    qkv[size_t(qt) * 3072u + size_t(h) * 64u + lane * 4u + d]);
                        }
                        m[hl][qi] = -INFINITY;
                        l[hl][qi] = 0.f;
                    }
                }
                load_tile(0u, 0u, h);
                for (unsigned base = 0; base < n_tokens; base += 32u) {
                    unsigned slot = (base / 32u) & 1u;
                    if (base + 32u < n_tokens) load_tile(slot ^ 1u, base + 32u, h);
                    unsigned limit = std::min(32u, n_tokens - base);
                    for (unsigned k = 0; k < limit; ++k) {
                        std::array<std::array<float, 4>, 16> kv{}, vv{};
                        for (unsigned hl = 0; hl < 16; ++hl) {
                            unsigned lane = hmrt::vision_order::group(hl);
                            uint32_t kw0 = tile[slot][32u * k + lane * 2u];
                            uint32_t kw1 = tile[slot][32u * k + lane * 2u + 1u];
                            uint32_t vw0 = tile[slot][1024u + 32u * k + lane * 2u];
                            uint32_t vw1 = tile[slot][1024u + 32u * k + lane * 2u + 1u];
                            kv[hl] = {bf16_to_f32(uint16_t(kw0)), bf16_to_f32(uint16_t(kw0 >> 16)),
                                      bf16_to_f32(uint16_t(kw1)), bf16_to_f32(uint16_t(kw1 >> 16))};
                            vv[hl] = {bf16_to_f32(uint16_t(vw0)), bf16_to_f32(uint16_t(vw0 >> 16)),
                                      bf16_to_f32(uint16_t(vw1)), bf16_to_f32(uint16_t(vw1 >> 16))};
                        }
                        std::array<std::array<float, 8>, 16> dots{};
                        for (unsigned qi = 0; qi < 8; ++qi) {
                            std::array<float, 16> p{};
                            for (unsigned hl = 0; hl < 16; ++hl) {
                                float dot = 0.f;
                                for (int d = 0; d < 4; ++d) dot += q[hl][qi][d] * kv[hl][d];
                                p[hl] = dot;
                            }
                            for (unsigned hl = 0; hl < 16; ++hl)
                                dots[hl][qi] = sim_dpp_reduce16(p, hl);
                        }
                        std::array<std::array<hmrt::vision_order::SoftmaxStep, 8>, 16> st{};
                        std::array<float, 16> packed_fac{};
                        for (unsigned hl = 0; hl < 16; ++hl) {
                            for (unsigned qi = 0; qi < 8; ++qi)
                                st[hl][qi] = hmrt::vision_order::prepare(m[hl][qi], dots[hl][qi]);
                            packed_fac[hl] = std::exp(st[hl][hl & 7u].arg);
                        }
                        for (unsigned hl = 0; hl < 16; ++hl) {
                            for (unsigned qi = 0; qi < 8; ++qi) {
                                // v_permlane16_b32(0, packed_fac, 0x11111111*qi, ...)
                                float fac = packed_fac[qi];
                                if (!st[hl][qi].rise) {
                                    l[hl][qi] = l[hl][qi] + fac;
                                    for (int d = 0; d < 4; ++d)
                                        acc[hl][qi][d] = acc[hl][qi][d] + fac * vv[hl][d];
                                } else {
                                    float p_val = st[hl][qi].rise_nonfinite
                                                      ? (m[hl][qi] - m[hl][qi])
                                                      : 1.f;
                                    l[hl][qi] = l[hl][qi] * fac + p_val;
                                    for (int d = 0; d < 4; ++d)
                                        acc[hl][qi][d] = acc[hl][qi][d] * fac + p_val * vv[hl][d];
                                }
                            }
                        }
                    }
                }
                for (unsigned hl = 0; hl < 16; ++hl) {
                    unsigned lane = hmrt::vision_order::group(hl);
                    for (unsigned qi = 0; qi < 8; ++qi) {
                        uint32_t qt = q0 + qi;
                        if (qt >= n_tokens) continue;
                        bool inv_flag = !std::isfinite(l[hl][qi]) || !std::isfinite(m[hl][qi]);
                        float inv = l[hl][qi] > 0.f ? 1.f / l[hl][qi] : 0.f;
                        for (int d = 0; d < 4; ++d) {
                            float val = acc[hl][qi][d] * inv;
                            inv_flag |= !std::isfinite(val);
                            r.out[size_t(qt) * heads * 64u + size_t(h) * 64u + lane * 4u + d] =
                                f32_to_bf16(val);
                        }
                        r.invalid |= inv_flag;
                    }
                }
            }
        }
    }
    return r;
}

void test_gray_code_homomorphism() {
    std::array<bool, 16> seen{};
    for (unsigned i = 0; i < 16; ++i) {
        unsigned g = hmrt::vision_order::group(i);
        CHECK(g < 16 && !seen[g]);
        seen[g] = true;
        CHECK(hmrt::vision_order::inv_group(g) == i);
        for (unsigned u = 0; u < 16; ++u) {
            CHECK(hmrt::vision_order::group(i ^ u) ==
                  (hmrt::vision_order::group(i) ^ hmrt::vision_order::group(u)));
        }
    }
    CHECK(hmrt::vision_order::group(15u) == 8u);
    CHECK(hmrt::vision_order::group(7u) == 4u);
    CHECK(hmrt::vision_order::group(3u) == 2u);
    CHECK(hmrt::vision_order::group(1u) == 1u);

    // Verify 16-lane reduction bit-identity on non-associative floats with large dynamic range.
    std::array<float, 16> logical{};
    for (unsigned i = 0; i < 16; ++i) {
        float sign = (i & 1) ? -1.f : 1.f;
        logical[i] = sign * std::ldexp(1.f + float(i) * 0.0625f, int((i * 5) % 19) - 9);
    }
    std::array<float, 16> phys{};
    for (unsigned i = 0; i < 16; ++i) phys[i] = logical[hmrt::vision_order::group(i)];
    for (unsigned i = 0; i < 16; ++i) {
        float got = sim_dpp_reduce16(phys, i);
        float want = sim_ref_reduce16(logical, hmrt::vision_order::group(i));
        CHECK(f32_bits(got) == f32_bits(want));
    }
}

void test_prepare_and_edge_cases() {
    // Exhaustive edge pairs including subnormals, +/-0, equalities, +/-inf, NaN.
    const std::array<float, 14> edges = {
        -INFINITY,
        -100.f,
        -0.125f,
        f32_from_bits(0x80010000u), // -2^-133 (BF16 subnormal)
        -0.f,
        0.f,
        f32_from_bits(0x00000001u), // FP32 min subnormal
        f32_from_bits(0x00010000u), // +2^-133 (BF16 subnormal)
        0.125f,
        1.f,
        42.5f,
        1e20f,
        INFINITY,
        std::nanf(""),
    };
    for (float peak0 : edges) {
        for (float dot : edges) {
            float m_ref = peak0, l_ref = 1.25f, acc_ref = f32_from_bits(0x00010000u);
            float vv = f32_from_bits(0x80010000u);
            float sc = dot * 0.125f;
            float nm = std::fmax(m_ref, sc);
            float alpha = std::exp(m_ref - nm);
            float p = std::exp(sc - nm);
            l_ref = l_ref * alpha + p;
            acc_ref = acc_ref * alpha + p * vv;
            m_ref = nm;

            float m_v2 = peak0, l_v2 = 1.25f, acc_v2 = f32_from_bits(0x00010000u);
            auto st = hmrt::vision_order::prepare(m_v2, dot);
            float fac = std::exp(st.arg);
            if (!st.rise) {
                l_v2 = l_v2 + fac;
                acc_v2 = acc_v2 + fac * vv;
            } else {
                float p_val = st.rise_nonfinite ? (m_v2 - m_v2) : 1.f;
                l_v2 = l_v2 * fac + p_val;
                acc_v2 = acc_v2 * fac + p_val * vv;
            }
            bool ref_bad = !std::isfinite(m_ref) || !std::isfinite(l_ref) || !std::isfinite(acc_ref);
            bool v2_bad = !std::isfinite(m_v2) || !std::isfinite(l_v2) || !std::isfinite(acc_v2);
            CHECK(ref_bad == v2_bad);
            if (!ref_bad) {
                CHECK(bits_equal_or_both_nan(m_ref, m_v2));
                CHECK(bits_equal_or_both_nan(l_ref, l_v2));
                CHECK(bits_equal_or_both_nan(acc_ref, acc_v2));
            }
        }
    }
}

void test_full_dpp_v2_parity() {
    // 1. HaloMesh Cancellation Control across N = 2, 32, 33:
    //    V = [1, -113/128], S = [-1/8, 0] (dot = [-1, 0]) -> 0 BF16 ULP exact.
    for (uint32_t n : {2u, 32u, 33u}) {
        std::vector<uint16_t> qkv(size_t(n) * 3072u, 0u);
        // Set Q[0, h=0, d=0] = 1.0, K[0, h=0, d=0] = -1.0 -> dot = -1.0, sc = -0.125.
        // All other keys have K = 0 -> dot = 0.0, sc = 0.0.
        qkv[0] = f32_to_bf16(1.f);
        qkv[1024] = f32_to_bf16(-1.f);
        qkv[2048] = f32_to_bf16(1.f);
        qkv[3072 + 2048] = f32_to_bf16(-113.f / 128.f);
        auto ref = run_strict_reference(qkv, n, 1u);
        auto got_small = run_dpp_v2_sim(qkv, n, 1u, false);
        auto got_large = run_dpp_v2_sim(qkv, n, 1u, true);
        CHECK(!ref.invalid && !got_small.invalid && !got_large.invalid);
        CHECK(got_small.out == ref.out);
        CHECK(got_large.out == ref.out);
        if (n == 2u) CHECK(got_small.out[0] == 0xb930u);
        if (n == 32u) CHECK(got_small.out[0] == 0xb726u);
        if (n == 33u) CHECK(got_small.out[0] == 0xb721u);
    }

    // 2. Deterministic random panels across tile boundaries (Br=64 and Br=128).
    for (uint32_t n : {1u, 2u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 129u, 256u, 257u}) {
        std::vector<uint16_t> qkv(size_t(n) * 3072u, 0u);
        uint32_t state = 0x12345678u ^ (n * 2654435761u);
        auto next_bf16 = [&]() -> uint16_t {
            state = state * 1664525u + 1013904223u;
            int v = int((state >> 16) % 101u) - 50;
            return f32_to_bf16(float(v) * 0.0625f);
        };
        for (uint32_t t = 0; t < n; ++t) {
            for (uint32_t part = 0; part < 3u; ++part) {
                for (uint32_t c = 0; c < 128u; ++c) // First 2 heads populated
                    qkv[size_t(t) * 3072u + part * 1024u + c] = next_bf16();
            }
        }
        // Inject BF16 subnormal & negative zero to verify denorm preservation.
        qkv[2048] = 0x0001u;
        qkv[2049] = 0x8000u;
        if (n > 1) qkv[(n - 1) * 3072u + 2048] = f32_to_bf16(1.f);

        auto ref = run_strict_reference(qkv, n, 2u);
        auto got = run_dpp_v2_sim(qkv, n, 2u, false);
        CHECK(!ref.invalid && !got.invalid);
        CHECK(got.out == ref.out);
    }

    // 3. Nonfinite rejection check: NaN in V rejects; padded queries never false-reject.
    {
        std::vector<uint16_t> qkv(size_t(17u) * 3072u, 0u);
        qkv[2048] = 0x7fc0u; // NaN in V[0]
        auto ref = run_strict_reference(qkv, 17u, 1u);
        auto got = run_dpp_v2_sim(qkv, 17u, 1u, false);
        CHECK(ref.invalid && got.invalid);
    }
    {
        std::vector<uint16_t> qkv(size_t(17u) * 3072u, 0u);
        qkv[0] = 0x7f80u;    // +Inf in Q[0]
        qkv[1024] = 0x3f80u; // 1.0 in K[0]
        auto ref = run_strict_reference(qkv, 17u, 1u);
        auto got = run_dpp_v2_sim(qkv, 17u, 1u, false);
        CHECK(ref.invalid && got.invalid);
    }
}

void test_env_parser_fail_closed() {
    uint32_t out = 99;
    unsetenv("HALOMESH_TEST_VISION_FLAG");
    CHECK(hmrt::vision_order::parse_flag_01("HALOMESH_TEST_VISION_FLAG", out) && out == 0u);
    setenv("HALOMESH_TEST_VISION_FLAG", "0", 1);
    CHECK(hmrt::vision_order::parse_flag_01("HALOMESH_TEST_VISION_FLAG", out) && out == 0u);
    setenv("HALOMESH_TEST_VISION_FLAG", "1", 1);
    CHECK(hmrt::vision_order::parse_flag_01("HALOMESH_TEST_VISION_FLAG", out) && out == 1u);
    for (const char *bad : {"", "2", "-1", "1 ", " 1", "true", "0x1", "10"}) {
        setenv("HALOMESH_TEST_VISION_FLAG", bad, 1);
        CHECK(!hmrt::vision_order::parse_flag_01("HALOMESH_TEST_VISION_FLAG", out));
    }
    unsetenv("HALOMESH_TEST_VISION_FLAG");
}

void test_ozaki3_explicit_rejection_proof() {
    auto ozaki3 = [](float p) -> std::array<float, 3> {
        float p0 = bf16_to_f32(f32_to_bf16(p));
        float r1 = p - p0;
        float p1 = bf16_to_f32(f32_to_bf16(r1));
        float r2 = r1 - p1;
        float p2 = bf16_to_f32(f32_to_bf16(r2));
        return {p0, p1, p2};
    };

    // Counterexample 1: All 16 normal FP32 exponent bands e in [-126 .. -111] fail exact
    // residual representation (P0 + P1 + P2 != P) because 2^(e-23) <= 2^-134 < 2^-133
    // (smallest positive BF16 subnormal).
    for (int e = -126; e <= -111; ++e) {
        uint32_t u = (uint32_t(e + 127) << 23) | 1u;
        float p = f32_from_bits(u);
        auto t = ozaki3(p);
        double reconstructed = double(t[0]) + double(t[1]) + double(t[2]);
        CHECK(reconstructed != double(p));
    }
    // Verify exact boundary at e == -110 (2^-133 fits BF16 subnormal 0x0001).
    {
        uint32_t u = (uint32_t(-110 + 127) << 23) | 1u;
        float p = f32_from_bits(u);
        auto t = ozaki3(p);
        CHECK(double(t[0]) + double(t[1]) + double(t[2]) == double(p));
    }

    // Counterexample 2: Cross-block catastrophic cancellation in ascending Ozaki-3
    // accumulation (((acc + P2*V) + P1*V) + P0*V), even when P0+P1+P2 == P is 0-bit exact.
    {
        const float p_k2 = std::exp(-0.125f);
        auto t = ozaki3(p_k2);
        CHECK(double(t[0]) + double(t[1]) + double(t[2]) == double(p_k2));
        CHECK(t[0] == 113.f / 128.f);

        // Strict per-key online softmax over k=0..3:
        // V = [+2^20, -2^20, +1.0, -113/128], S = [0, 0, -1/8, 0] (all exact BF16 V).
        const float v_vals[4] = {1048576.f, -1048576.f, 1.f, -113.f / 128.f};
        const float p_vals[4] = {1.f, 1.f, p_k2, 1.f};
        float acc_strict = 0.f, denom = 0.f;
        for (int k = 0; k < 4; ++k) {
            denom = denom + p_vals[k];
            acc_strict = acc_strict + p_vals[k] * v_vals[k];
        }
        uint16_t out_strict = f32_to_bf16(acc_strict / denom);
        CHECK(out_strict == 0xb8aau);

        // Ozaki-3 ascending accumulation across Block 0 (k=0) and Block 1 (k=1..3):
        float acc_oz = 1048576.f;
        float t2 = t[2] * 1.f;
        float t1 = t[1] * 1.f;
        float t0 = (1.f * (-1048576.f) + t[0] * 1.f) + 1.f * (-113.f / 128.f);
        acc_oz = ((acc_oz + t2) + t1) + t0;
        uint16_t out_oz = f32_to_bf16(acc_oz / denom);
        // Proves 100% catastrophic cancellation: strict 0xb8aa collapses to 0x0000.
        CHECK(acc_oz == 0.f && out_oz == 0x0000u && out_oz != out_strict);
    }

    // Counterexample 3: Even with a fresh per-tile accumulator (single block), changing
    // reduction order across P0/P1/P2 diverges by 25x (602 BF16 ULPs) from strict order.
    {
        const float p_k2 = std::exp(-0.125f);
        auto t = ozaki3(p_k2);
        const float v_vals[4] = {1048576.f, 1.f, -1048576.f, -113.f / 128.f};
        const float p_vals[4] = {1.f, p_k2, 1.f, 1.f};
        float acc_strict = 0.f, denom = 0.f;
        for (int k = 0; k < 4; ++k) {
            denom = denom + p_vals[k];
            acc_strict = acc_strict + p_vals[k] * v_vals[k];
        }
        uint16_t out_strict = f32_to_bf16(acc_strict / denom);
        float t0_sep = (1048576.f + (-1048576.f)) + (t[0] - 113.f / 128.f);
        float acc_oz_sep = t0_sep + (t[1] + t[2]);
        uint16_t out_oz_sep = f32_to_bf16(acc_oz_sep / denom);
        CHECK(out_strict == 0xbb04u && out_oz_sep == 0xb8aau && out_strict != out_oz_sep);
    }
}

} // namespace

int main() {
    test_gray_code_homomorphism();
    test_prepare_and_edge_cases();
    test_full_dpp_v2_parity();
    test_env_parser_fail_closed();
    test_ozaki3_explicit_rejection_proof();
    if (g_failures) {
        std::fprintf(stderr, "test_vision_dpp_v2: %d FAILURE(S)\n", g_failures);
        return 1;
    }
    std::printf("test_vision_dpp_v2: all exact parity and Ozaki-3 rejection proofs passed\n");
    return 0;
}
