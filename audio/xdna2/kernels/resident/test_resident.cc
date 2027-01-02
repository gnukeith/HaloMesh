// Dev only. Independent wire-order oracle, including optional bias and decoder packing.
#include "resident_abi.hpp"
#include <bit>
#include <cmath>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace hm::audio::xdna2::resident;
static void check(bool ok) {
    if (!ok) throw std::runtime_error("resident GEMM mismatch");
}
static uint16_t bf(float f) {
    uint32_t v = std::bit_cast<uint32_t>(f);
    return (v + 32767 + (v >> 16 & 1)) >> 16;
}
static float fp(uint16_t v) { return std::bit_cast<float>(uint32_t(v) << 16); }

static void verify(Matrix l) {
    check(l.valid());
    unsigned matched = 0;
    for (unsigned slot = 0; slot < 9; ++slot) matched += l.accepts(slot, 1);
    check(matched == 1 && !l.accepts(7, 1));
    const size_t kt = (l.k + 63) / 64;
    check(l.a_bytes() == l.m * kt * 128 && l.b_bytes() == l.n * kt * 130);
    check(l.c_bytes() == l.m * l.n * 2);
    const bool bias = l.family == Family::Bias;
    std::vector<uint16_t> a(kt * 1024, 0x7fc0), b(kt * 4160, 0x7fc0);
    for (size_t row = 0; row < 16; ++row) {
        const size_t m = (row % 2 ? l.m - 16 : 0) + row;
        const size_t n = row == 15 ? l.logical_n() - 1 : row * (l.n / 16);
        const size_t ai = m / 16 * kt * 1024, bi = n / 64 * kt * 4160;
        check(l.c(m, n) == ((m / 16) * (l.n / 64) + n / 64) * 1024 + row * 64 + n % 64);
        int exact = 0;
        for (size_t k = 0; k < l.k; ++k) {
            int x = int((m * 3 + k) % 31) - 15;
            int w = int((n + k * 7) % 29) - 14;
            a.at(l.a(m, k) - ai) = bf(x / 16.f);
            b.at(l.b(k, n) - bi) = bf(w / 16.f);
            exact += x * w;
        }
        if (bias) b.at(l.bias(n) - bi) = bf(-17.f / 256);
        float sum = 0;
        for (size_t k = 0; k < l.k; ++k) {
            size_t u = k / 64 * 1024 + row / 4 * 256 + k % 64 * 4 + row % 4;
            size_t v = k / 64 * 4160 + k % 64 * 64 + n % 64;
            check(ai + u == l.a(m, k) && bi + v == l.b(k, n));
            sum = std::fma(fp(a.at(u)), fp(b.at(v)), sum);
        }
        check(bi + b.size() - 64 + n % 64 == l.bias(n));
        if (bias) sum += fp(b.at(b.size() - 64 + n % 64));
        check(sum == (exact - (bias ? 17 : 0)) / 256.f);
    }
}

int main() {
    std::array<uint64_t, 9> slots{};
    check(!one_unit(slots));
    slots.fill(17);
    check(one_unit(slots));
    for (auto &slot : slots) {
        slot = 18;
        check(!one_unit(slots));
        slot = 17;
    }
    check(!Matrix{Family::Decoder, 8, 1024, 512}.valid());
    check(!Matrix{Family::Encoder, 448, 768, 768}.accepts(5, 439));
    check(!Matrix{Family::Bias, 16, 768, 768}.accepts(0, 1));
    check(!Matrix{Family::Encoder, 16, 768, 768}.accepts(8, 1));
    check(!Matrix{Family::Encoder, 16, 768, 768}.accepts(0, 0));
    check(!Matrix{Family::Decoder, 16, 1024, 512}.accepts(6, 17));
    std::string mode;
    std::set<std::array<size_t, 4>> seen;
    Matrix l{};
    while (std::cin >> mode >> l.m >> l.k >> l.n) {
        check(mode == "dec" || mode == "enc" || mode == "bias");
        l.family = mode == "dec" ? Family::Decoder : mode == "enc" ? Family::Encoder : Family::Bias;
        check(seen.insert({size_t(l.family), l.m, l.k, l.n}).second);
        verify(l);
    }
    check(std::cin.eof() && seen.size() == 101);
    std::cout << "One unit, nine slot aliases and 101 matrix switch layouts passed\n";
}
