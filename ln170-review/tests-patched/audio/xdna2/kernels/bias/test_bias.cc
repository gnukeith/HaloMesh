// Dev only. Validate the host packing against the stream order and exact dyadic sums.
#include "bias_abi.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <iostream>
#include <set>
#include <stdexcept>
#include <vector>

using hm::audio::xdna2::bias::Layout;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("bias GEMM oracle mismatch");
}

static uint16_t bf(float v) {
    uint32_t bits = std::bit_cast<uint32_t>(v);
    return (bits + 32767 + (bits >> 16 & 1)) >> 16;
}
static float fp(uint16_t v) { return std::bit_cast<float>(uint32_t(v) << 16); }

// Independent ties-to-even reference for integer multiples of 1/256.
static float rounded(int numerator) {
    if (!numerator) return 0;
    const int shift = std::max(0, std::ilogb(float(std::abs(numerator))) - 7);
    return std::ldexp(std::nearbyint(std::ldexp(float(numerator), -shift)), shift - 8);
}

// Consume one output lane in the order dictated by the split and multicast FIFOs.
static float lane(Layout l, const std::vector<uint16_t> &a, const std::vector<uint16_t> &b,
                  size_t row, size_t col) {
    float sum = 0;
    for (size_t t = 0; t < l.padded_k() / 64; ++t) {
        for (size_t k = 0; k < 64 && 64 * t + k < l.k; ++k) {
            float x = fp(a.at(t * 1024 + row / 4 * 256 + k * 4 + row % 4));
            float y = fp(b.at(t * 4160 + k * 64 + col));
            sum = std::fma(x, y, sum);
        }
    }
    return sum + fp(b.at(b.size() - 64 + col));
}

static void verify(Layout l) {
    check(l.valid());
    const size_t tiles = (l.k + 63) / 64, panels = l.n / (l.cols * 64);
    check(l.a_bytes() == l.m / 16 * tiles * 2048);
    check(l.b_bytes() == l.cols * panels * tiles * 8320);
    check(l.c_bytes() == 2 * l.m * l.n);
    // Complete packing coverage. For a given (cols,K,N) B is independent of M.
    if (l.m == 16) {
        for (size_t col = 0; col < l.n; ++col) {
            const size_t p = (col / 64 % l.cols) * panels + col / (64 * l.cols);
            const size_t base = p * tiles * 4160;
            for (size_t k = 0; k < l.padded_k(); ++k)
                check(l.b(k, col) == base + k / 64 * 4160 + k % 64 * 64 + col % 64);
            check(l.bias(col) == base + tiles * 4160 - 64 + col % 64);
        }
    }
    for (size_t row = 0; row < l.m; ++row) {
        for (size_t k = 0; k < l.padded_k(); ++k)
            check(l.a(row, k) == (row / 16 * tiles + k / 64) * 1024 +
                  row % 16 / 4 * 256 + k % 64 * 4 + row % 4);
        for (size_t col = 0; col < l.n; ++col) {
            const size_t stream = col / 64 % l.cols;
            const size_t panel = col / (64 * l.cols);
            check(l.c(row, col) == ((stream * (l.m / 16) + row / 16) * panels + panel) *
                  1024 + row % 16 * 64 + col % 64);
        }
    }

    // Poison unused K lanes and intermediate bias tails. Sample both edge panels
    // in each column and all four cores, including the final logical CTC channel.
    std::vector<uint16_t> a(tiles * 1024, 0x7fc0), b(tiles * 4160, 0x7fc0);
    for (size_t stream = 0; stream < l.cols; ++stream) {
        for (size_t edge : {0u, 1u}) {
            const size_t start = (stream + edge * (panels - 1) * l.cols) * 64;
            for (size_t r = 0; r < 16; ++r) {
                const size_t row = edge * (l.m - 16) + r;
                size_t col = start + (r * 17) % 64;
                if (edge && r == 15) col = l.logical_n() - 1;
                const size_t ai = row / 16 * tiles * 1024;
                const size_t bi = (col / 64 % l.cols * panels + col / (64 * l.cols)) * tiles * 4160;
                int exact = 0;
                for (size_t k = 0; k < l.k; ++k) {
                    int x = int((row * 7 + k * 3) % 31) - 15;
                    int y = col < l.logical_n() ? int((col * 3 + k * 11) % 29) - 14 : 0;
                    a.at(l.a(row, k) - ai) = bf(x / 16.f);
                    b.at(l.b(k, col) - bi) = bf(y / 16.f);
                    exact += x * y;
                }
                const int bias = col < l.logical_n() ? int(col % 113) - 56 : 0;
                b.at(l.bias(col) - bi) = bf(bias / 256.f);
                float sum = lane(l, a, b, r, col % 64);
                check(sum == (exact + bias) / 256.f);
                check(fp(bf(sum)) == rounded(exact + bias));
            }
        }
    }

    // If the sum is rounded to BF16 before bias, the 1/256 term disappears.
    for (size_t k = 0; k < l.k; ++k) {
        a.at(l.a(0, k)) = bf(1);
        b.at(l.b(k, 0)) = bf(k == 0 ? 1.f : k == l.k - 1 ? 1.f / 256 : 0.f);
    }
    b.at(l.bias(0)) = bf(-1);
    check(fp(bf(lane(l, a, b, 0, 0))) == 1.f / 256);
    check(fp(bf(1.f + 1.f / 256)) - 1.f == 0);

    // FP32 sequential addition drops 1 after 2^24, then cancels the large term.
    b.at(l.b(0, 0)) = bf(0x1p24f);
    b.at(l.b(1, 0)) = bf(1);
    b.at(l.b(l.k - 1, 0)) = bf(-0x1p24f);
    check(lane(l, a, b, 0, 0) == -1.f);
}

int main() {
    check(!Layout{3, 16, 768, 768}.valid() && !Layout{1, 438, 768, 768}.valid());
    check(!Layout{2, 448, 64, 256}.valid() && !Layout{2, 16, 768, 14965}.valid());
    check(Layout{2, 16, 768, 15104}.logical_n() == 14965);
    check(fp(bf(1.00390625f)) == 1 && fp(bf(1.01171875f)) == 1.015625f);
    std::set<std::vector<size_t>> seen;
    Layout l{};
    while (std::cin >> l.cols >> l.m >> l.k >> l.n) {
        check(seen.insert({l.cols, l.m, l.k, l.n}).second);
        verify(l);
    }
    check(std::cin.eof() && seen.size() == 96);
    std::cout << "96 bias GEMM layouts, arithmetic, K-tail, order and rounding checks passed\n";
}
