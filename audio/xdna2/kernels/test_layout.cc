// Dev-only packed-layout oracle. No device or model access.
#include "gemm_bf16_arg_spec.hpp"

#include <bit>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using hm::audio::xdna2::kernel::Layout;

static void require(bool condition) {
    if (!condition) throw std::runtime_error("BF16 layout or arithmetic mismatch");
}

static float rounded(float x) {
    auto bits = std::bit_cast<uint32_t>(x);
    bits += 0x7fff + ((bits >> 16) & 1);
    return std::bit_cast<float>(bits & 0xffff0000);
}

static uint16_t bf16(float x) { return std::bit_cast<uint32_t>(x) >> 16; }
static float fp32(uint16_t x) { return std::bit_cast<float>(uint32_t(x) << 16); }

// Check DMA panel boundaries in every column, including both halves of Dec-One.
static void check(Layout l, size_t valid_k) {
    const size_t rows = l.dec_one ? 8 : 16;
    const size_t width = l.dec_one ? 128 : 64;
    const size_t groups = l.cols == 8 ? 4 : l.cols;
    const size_t mi = l.m / (l.cols / groups * rows), ni = l.n / (width * groups);
    std::vector<uint16_t> a(l.k * rows), b(l.k * width);
    for (size_t col = 0; col < l.cols; ++col) {
        for (size_t core = 0; core < 4; ++core) {
            const size_t ah = l.dec_one ? core / 2 : core, bh = l.dec_one ? core % 2 : 0;
            for (size_t edge : {0u, 1u}) {
                const size_t i = edge * (mi - 1), j = edge * (ni - 1);
                const size_t r = (i * (l.cols / groups) + col / groups) * rows + ah * 4 + edge * 3;
                const size_t n = (j * groups + col % groups) * width + bh * 64 + edge * 63;
                const size_t ai = (col / groups * mi + i) * l.k * rows;
                const size_t bi = (col % groups * ni + j) * l.k * width;
                const size_t ci = ((col * mi + i) * ni + j) * 1024;
                require(l.c(r, n) == ci + core * 256 + edge * 255 && l.c(r, n) < l.m * l.n);

                // Small dyadic products sum exactly in FP32 even at K=4096.
                int exact = 0;
                for (size_t k = 0; k < l.k; ++k) {
                    int x = int((r * 13 + k * 7) % 31) - 15;
                    int y = int((n * 11 + k * 3) % 29) - 14;
                    if (k < valid_k) exact += x * y;
                    a.at(l.a(r, k) - ai) = k < valid_k ? bf16(x / 16.0f) : 0x7fc0;
                    b.at(l.b(k, n) - bi) = k < valid_k ? bf16(y / 16.0f) : 0x7fc0;
                }
                float sum = 0;
                for (size_t t = 0; t < l.k / 64; ++t) {
                    for (size_t k = 0; k < 64 && t * 64 + k < valid_k; ++k) {
                        size_t u = t * rows * 64 + ah * 256 + k * 4 + edge * 3;
                        size_t v = t * width * 64 + bh * 4096 + k * 64 + edge * 63;
                        require(ai + u == l.a(r, t * 64 + k) && bi + v == l.b(t * 64 + k, n));
                        sum = std::fma(fp32(a.at(u)), fp32(b.at(v)), sum);
                    }
                }
                float expected = exact / 256.0f;
                require(sum == expected);
                if (exact) {
                    float ulp = std::ldexp(1.0f, std::ilogb(expected) - 7);
                    require(rounded(sum) == std::nearbyint(expected / ulp) * ulp);
                }
            }
        }
    }
}

int main() {
    require(rounded(1.00390625f) == 1 && rounded(1.01171875f) == 1.015625f);
    require(rounded(rounded(1.00390625f) - 1) != rounded(1.00390625f - 1));
    check({false, 1, 16, 128, 64}, 65);
    Layout l{};
    int count = 0;
    while (std::cin >> l.dec_one >> l.cols >> l.m >> l.k >> l.n) {
        check(l, l.k);
        ++count;
    }
    require(std::cin.eof() && count == 174);
    std::cout << count << " shape layouts, K-tail and RNE checks passed\n";
}
