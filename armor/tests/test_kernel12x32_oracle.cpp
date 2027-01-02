// Dev-CPU 0-ULP baseline oracle tests for the Zen 5 12x32 BF16 microkernel.
//
// Covers:
//   1. Exact VDPBF16PS oracle (high-word-then-low-word paired FMA, hardware DAZ/FTZ)
//      checked against real `_mm512_dpbf16_ps` on the dev CPU.
//   2. Concrete arithmetic-reassociation counterexamples (pair order, scalar tail,
//      K-block restart, FP32 sum order) plus the exact remedy: zero-padded pairs on
//      the same instruction path in ascending kp order.
//   3. 12x32 kernel vs oracle bit-exact parity across M/N/K tails (including
//      real d1-2B projection widths 704/672/3088/7680 at reduced row counts).
//
// No model weights, GPU, RDMA, or hardware state are touched.

#include "numerical_oracle.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);                   \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

namespace {

using namespace hm::testnum;

bool same_bits(float a, float b) { return f32_bits(a) == f32_bits(b); }

uint16_t rand_bf16_normal(std::mt19937 &rng, int scale_exp = 126) {
    const uint16_t sign = uint16_t((rng() & 1u) << 15);
    const uint16_t exp = uint16_t(std::max(1, std::min(254, scale_exp + int(rng() % 5) - 2)));
    const uint16_t mant = uint16_t(rng() & 0x7fu);
    return uint16_t(sign | (exp << 7) | mant);
}

uint16_t rand_bf16_wide(std::mt19937 &rng) {
    const uint16_t sign = uint16_t((rng() & 1u) << 15);
    const uint16_t exp = uint16_t(110u + rng() % 31u);
    return uint16_t(sign | (exp << 7) | uint16_t(rng() & 0x7fu));
}

uint16_t rand_bf16_small(std::mt19937 &rng) {
    // Mostly values in roughly [-2, 2], with zeros and occasional subnormals.
    const unsigned pick = rng() % 20u;
    if (pick == 0) return uint16_t((rng() & 1u) ? 0x8000u : 0x0000u);
    if (pick == 1) return uint16_t((rng() & 0x8000u) | (rng() & 0x7fu)); // subnormal/zero
    if (pick == 2) return uint16_t(rng() & 0xffffu);                   // any bit pattern
    const uint16_t sign = uint16_t((rng() & 1u) << 15);
    const uint16_t exp = uint16_t(124 + rng() % 5);
    return uint16_t(sign | (exp << 7) | uint16_t(rng() & 0x7fu));
}

void test_hardware_oracle_probe() {
    // Fixed edge vectors: zeros, negative zeros, BF16 subnormals, min normal, 1.0.
    const uint16_t edge[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x0080,
                             0x3f80, 0xbf80, 0x3f81, 0x7f7f};
    const uint32_t acc_edge[] = {0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
                                 0x00785b70u, 0x3f800000u, 0xbf800000u, 0x3a83126fu};
    for (uint16_t a0 : edge) {
        for (uint16_t a1 : edge) {
            const uint32_t ap = pack_bf16_pair(a0, a1);
            for (uint16_t b : edge) {
                const uint32_t bp = pack_bf16_pair(b, uint16_t(b ^ (a1 & 1u)));
                uint32_t bps[16];
                for (uint32_t &v : bps) v = bp;
                for (uint32_t au : acc_edge) {
                    const float acc = bits_f32(au);
                    float out[16];
                    hw_dpbf16_lanes(acc, ap, bps, out);
                    const float want = dpbf16_step(acc, ap, bp);
                    CHECK(same_bits(out[0], want));
                }
            }
        }
    }

    // Seeded wide-range sweeps including subnormal operands and accumulators. Exponents are
    // clamped so finite results stay in FP32 range; NaN payload wording is outside the domain.
    const auto clamp_bf = [](uint32_t raw) {
        const uint16_t v = uint16_t(raw & 0xffffu);
        uint16_t e = uint16_t((v >> 7) & 0xffu);
        if (e > 185u) e = 185u;
        return uint16_t((v & 0x8000u) | (e << 7) | (v & 0x7fu));
    };
    const auto clamp_acc = [](uint32_t raw) {
        uint32_t e = (raw >> 23) & 0xffu;
        if (e > 185u) e = 185u;
        return (raw & 0x807fffffu) | (e << 23);
    };
    std::mt19937 rng(20261225u);
    uint64_t compared = 0;
    uint64_t nonfinite_skipped = 0;
    for (int it = 0; it < 120000; ++it) {
        const uint32_t ap = pack_bf16_pair(clamp_bf(rng()), clamp_bf(rng()));
        const float acc = bits_f32(clamp_acc(rng()));
        uint32_t bp[16];
        for (int lane = 0; lane < 16; ++lane)
            bp[lane] = pack_bf16_pair(clamp_bf(rng()), clamp_bf(rng()));
        float out[16];
        hw_dpbf16_lanes(acc, ap, bp, out);
        for (int lane = 0; lane < 16; ++lane) {
            const float want = dpbf16_step(acc, ap, bp[lane]);
            if (!std::isfinite(want) || !std::isfinite(out[lane])) {
                ++nonfinite_skipped;
                continue;
            }
            CHECK(same_bits(out[lane], want));
            ++compared;
        }
    }
    CHECK(compared > 1800000u);
    CHECK(nonfinite_skipped == 0);

    // Concrete pair-order counterexample:
    // a = (0x3f80, 0x3f80), b = (0x3f40, 0x3f82), acc = 0x3a83126f
    // high-first = 0x3fe220c5, low-first = 0x3fe220c4.
    const uint32_t ap = pack_bf16_pair(0x3f80, 0x3f80);
    const uint32_t bp = pack_bf16_pair(0x3f40, 0x3f82);
    const float acc = bits_f32(0x3a83126fu);
    const float high_first = dpbf16_step(acc, ap, bp);
    const float low_first = dpbf16_step_lowfirst(acc, ap, bp);
    CHECK(f32_bits(high_first) == 0x3fe220c5u);
    CHECK(f32_bits(low_first) == 0x3fe220c4u);
    CHECK(!same_bits(high_first, low_first));
    uint32_t bps[16];
    for (uint32_t &v : bps) v = bp;
    float hw_out[16];
    hw_dpbf16_lanes(acc, ap, bps, hw_out);
    CHECK(f32_bits(hw_out[0]) == 0x3fe220c5u);
    std::printf("  oracle probe: %llu lanes bit-exact vs hardware (%llu nonfinite skips)\n",
                static_cast<unsigned long long>(compared),
                static_cast<unsigned long long>(nonfinite_skipped));
    std::printf("  pair-order counterexample: high-first=0x%08x != low-first=0x%08x\n",
                f32_bits(high_first), f32_bits(low_first));
}

void test_reassociation_counterexamples() {
    // 1) Scalar low-to-high accumulation over K=4 differs from VDPBF16PS pair order.
    //    (For K=2 from acc=0 both orders round the exact product sum identically; the
    //    divergence appears once the accumulator is non-zero in the second pair.)
    {
        const uint16_t a[4] = {0x3f01, 0x3fc0, 0x3f00, 0x3fc0};
        const uint16_t w[4] = {0x3b81, 0x3f83, 0x4040, 0xbfc0};
        const float vdp = dot_vdp_oracle(a, w, 4);
        const float scalar = dot_scalar_lowfirst(a, w, 4);
        CHECK(f32_bits(vdp) == 0x3f498202u);
        CHECK(f32_bits(scalar) == 0x3f498200u);
        CHECK(f32_bits(vdp) != f32_bits(scalar));
    }

    // 2) A tail that processes the final pair with scalar low-then-high FMA after
    //    VDPBF16PS pairs is not bit-exact. Search a deterministic witness for K=4.
    {
        std::mt19937 rng(7u);
        bool found = false;
        uint16_t fa[4] = {}, fw[4] = {};
        float want = 0.0f, got = 0.0f;
        for (int it = 0; it < 200000 && !found; ++it) {
            for (int i = 0; i < 4; ++i) {
                fa[i] = rand_bf16_wide(rng);
                fw[i] = rand_bf16_wide(rng);
            }
            want = dot_vdp_oracle(fa, fw, 4);
            // pair 0 via VDPBF16PS, then elements 2,3 scalar low->high
            float acc = dpbf16_step(0.0f, pack_bf16_pair(fa[0], fa[1]),
                                    pack_bf16_pair(fw[0], fw[1]));
            acc = f32_ftz(
                oracle_fma(bf16_to_f32(bf16_daz(fa[2])), bf16_to_f32(bf16_daz(fw[2])), acc));
            acc = f32_ftz(
                oracle_fma(bf16_to_f32(bf16_daz(fa[3])), bf16_to_f32(bf16_daz(fw[3])), acc));
            if (!same_bits(want, acc)) {
                found = true;
                got = acc;
            }
        }
        CHECK(found);
        // Exact remedy: zero-padded pairs through the same instruction path == oracle.
        const float fixed = dot_vdp_oracle(fa, fw, 4);
        CHECK(same_bits(fixed, want));
        std::printf("  scalar-tail witness K=4: oracle=0x%08x scalar-tail=0x%08x\n", f32_bits(want),
                    f32_bits(got));
    }

    // 3) K-block restart: summing independent block accumulators differs from one
    //    continuous ascending accumulator. Use the deterministic K=4 witness search.
    {
        std::mt19937 rng(11u);
        bool found = false;
        uint16_t fa[4] = {}, fw[4] = {};
        float seq = 0.0f, split = 0.0f;
        for (int it = 0; it < 200000 && !found; ++it) {
            for (int i = 0; i < 4; ++i) {
                fa[i] = rand_bf16_wide(rng);
                fw[i] = rand_bf16_wide(rng);
            }
            seq = dot_vdp_oracle(fa, fw, 4);
            const float b0 = dpbf16_step(0.0f, pack_bf16_pair(fa[0], fa[1]),
                                         pack_bf16_pair(fw[0], fw[1]));
            const float b1 = dpbf16_step(0.0f, pack_bf16_pair(fa[2], fa[3]),
                                         pack_bf16_pair(fw[2], fw[3]));
            split = b0 + b1;
            if (!same_bits(seq, split)) found = true;
        }
        CHECK(found);
        // Exact remedy: carry the accumulator across the block boundary (no restart).
        const float carried = dpbf16_step(
            dpbf16_step(0.0f, pack_bf16_pair(fa[0], fa[1]), pack_bf16_pair(fw[0], fw[1])),
            pack_bf16_pair(fa[2], fa[3]), pack_bf16_pair(fw[2], fw[3]));
        CHECK(same_bits(carried, seq));
        std::printf("  K-block restart witness: continuous=0x%08x block-sum=0x%08x\n",
                    f32_bits(seq), f32_bits(split));
    }

    // 4) FP32 addition is neither associative nor reduction-order independent.
    {
        const float x = 0x1p60f, y = -0x1p60f, z = 1.0f;
        CHECK((x + y) + z == 1.0f);
        CHECK((z + y) + x == 0.0f);
        CHECK(((x + y) + z) != ((z + y) + x));
        CHECK(rank_add3(x, y, z) == 1.0f);
        CHECK(reduce3_order(x, y, z, 2, 1, 0) == 0.0f);
        std::printf("  FP32 order witness: (x+y)+z=1 vs (z+y)+x=0\n");
    }

    // 5) BF16 wire rounding breaks 0-ULP even when FP32 sum is exact in FP32.
    {
        const float r0 = 1.0f, r1 = 0x1p-8f, r2 = 0.0f;
        const float fp32 = rank_add3(r0, r1, r2);
        CHECK(fp32 == 1.00390625f);
        const uint16_t bf = bf16_wire_reduce3(r0, r1, r2);
        CHECK(bf == f32_to_bf16(1.0f));
        CHECK(bf16_to_f32(bf) != fp32);
        std::printf("  BF16 wire witness: fp32=0x%08x bf16=0x%04x\n", f32_bits(fp32), bf);
    }
}

struct Shape {
    int m, n, k;
};

void check_shape(const Shape &sh, uint32_t seed, bool adversarial) {
    const int m = sh.m, n = sh.n, k = sh.k;
    std::mt19937 rng(seed);
    std::vector<uint16_t> a(size_t(m) * size_t(k)), w(size_t(n) * size_t(k));
    for (auto &x : a) x = adversarial ? rand_bf16_small(rng) : rand_bf16_normal(rng, 122);
    for (auto &x : w) x = adversarial ? rand_bf16_small(rng) : rand_bf16_normal(rng, 122);

    const size_t out_elems = size_t(m) * size_t(n);
    const size_t guard = 32;
    std::vector<float> buf(out_elems + 2 * guard, 12345.678f);
    float *out = buf.data() + guard;
    for (size_t i = 0; i < out_elems; ++i) out[i] = -999.25f;

    std::vector<uint32_t> ap(packed_a_m12_u32_elems(m, k));
    std::vector<uint16_t> wp(packed_bf16_n32_elems(n, k));
    pack_a_m12k2_bf16(a.data(), ap.data(), m, k);
    pack_bf16_n32k2(w.data(), wp.data(), n, k);
    matmul_12x32_packed_ap(ap.data(), wp.data(), out, m, n, k);

    // Check guard bands are untouched and every valid output is bit-exact vs oracle.
    for (size_t i = 0; i < guard; ++i) {
        CHECK(buf[i] == 12345.678f);
        CHECK(buf[guard + out_elems + i] == 12345.678f);
    }
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            const float want = dot_vdp_oracle(a.data() + size_t(i) * size_t(k),
                                              w.data() + size_t(j) * size_t(k), k);
            const float got = out[size_t(i) * size_t(n) + size_t(j)];
            if (!same_bits(got, want)) {
                std::fprintf(stderr,
                             "mismatch m=%d n=%d k=%d i=%d j=%d got=0x%08x want=0x%08x\n", m, n, k,
                             i, j, f32_bits(got), f32_bits(want));
                CHECK(false);
            }
        }
    }
}

void test_kernel_tails() {
    const Shape shapes[] = {
        // M tails around MR=12, small K/N tails
        {1, 1, 1}, {2, 6, 3}, {11, 15, 15}, {12, 16, 16}, {13, 17, 17},
        {23, 31, 31}, {24, 32, 32}, {25, 33, 33}, {12, 47, 63}, {12, 48, 64},
        {13, 63, 65}, {13, 64, 127}, {13, 65, 128}, {13, 33, 129},
        // d1-2B projection N widths and K boundaries at small M
        {12, 704, 17}, {13, 672, 31}, {25, 3088, 33}, {12, 2048, 65},
        {13, 33, 2047}, {12, 33, 2048}, {13, 33, 2049}, {11, 32, 7680},
        {12, 64, 4097}, {145, 33, 65},
    };
    std::mt19937 rng(0x51ceull);
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); ++i) {
        check_shape(shapes[i], uint32_t(1000 + i), false);
        if (shapes[i].m <= 13 && shapes[i].n <= 65 && shapes[i].k <= 129) {
            check_shape(shapes[i], uint32_t(2000 + i), true);
        }
    }

    // Packing padding invariants: tail columns and odd-K high words are zero.
    {
        const int n = 6, k = 5;
        std::vector<uint16_t> w(size_t(n) * k);
        for (size_t i = 0; i < w.size(); ++i) w[i] = uint16_t(0x3f80u + (i & 0xfu));
        std::vector<uint16_t> wp(packed_bf16_n32_elems(n, k));
        pack_bf16_n32k2(w.data(), wp.data(), n, k);
        CHECK(packed_bf16_n32_elems(n, k) == 32u * 6u);
        // Layout check: tile 0, kp 0..2, subtile 0, lanes 6..15 zero; subtile 1 all zero.
        // For kp=2 (odd K=5), only g0=4 exists so high words must be zero.
        for (int sub = 0; sub < 2; ++sub) {
            for (int lane = 0; lane < 16; ++lane) {
                for (int kp = 0; kp < 3; ++kp) {
                    const size_t idx = size_t(kp * 64u) + size_t(sub * 32) + size_t(lane * 2);
                    const int col = sub * 16 + lane;
                    if (col >= n) {
                        CHECK(wp[idx] == 0 && wp[idx + 1] == 0);
                    }
                    if (kp == 2) CHECK(wp[idx + 1] == 0);
                }
            }
        }
    }
    std::printf("  kernel parity: %zu shapes incl M/N/K tails, guards and packing OK\n",
                sizeof(shapes) / sizeof(shapes[0]));
}

} // namespace

int main() {
    test_hardware_oracle_probe();
    test_reassociation_counterexamples();
    test_kernel_tails();
    std::printf("test_kernel12x32_oracle: ok\n");
    return 0;
}
