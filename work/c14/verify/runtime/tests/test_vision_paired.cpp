// CPU arithmetic oracle for the build-gated large DPP kernel. Compile with
// -std=c++20 -fno-fast-math -ffp-contract=off. No device or model is needed.
#include "vision_order.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using Words = std::vector<uint16_t>;
using Lanes = std::array<float, 16>;
constexpr unsigned stride = 3072, width = 64;
uint64_t pairs, words, invalid_rows;

[[noreturn]] void fail(const char *what, unsigned n, unsigned h, unsigned q, unsigned d) {
    std::fprintf(stderr, "%s n=%u head=%u query=%u dimension=%u\n", what, n, h, q, d);
    std::exit(1);
}

float expand(uint16_t v) { return std::bit_cast<float>(uint32_t(v) << 16); }
uint16_t round_bf(float v) {
    if (std::isnan(v)) return 0x7fc0u;
    uint32_t u = std::bit_cast<uint32_t>(v);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
bool same(float a, float b) {
    return (std::isnan(a) && std::isnan(b)) ||
           std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
}

struct Row {
    float peak = -INFINITY, sum = 0, acc[width]{};
};

// Independent logical lane zero of the strict 8,4,2,1 XOR tree.
Row strict(const Words &x, unsigned n, unsigned head, unsigned query) {
    Row r;
    auto *q = &x[query * stride + head * width];
    for (unsigned k = 0; k < n; ++k) {
        auto *key = &x[k * stride + 1024 + head * width];
        Lanes part{};
        for (unsigned d = 0; d < width; ++d)
            part[d / 4] += expand(q[d]) * expand(key[d]);
        for (unsigned gap = 8; gap; gap >>= 1)
            for (unsigned i = 0; i < gap; ++i) part[i] += part[i + gap];
        float score = part[0] * 0.125f;
        float nm = std::fmax(r.peak, score);
        float a = std::exp(r.peak - nm), p = std::exp(score - nm);
        r.peak = nm;
        r.sum = r.sum * a + p;
        for (unsigned d = 0; d < width; ++d)
            r.acc[d] = r.acc[d] * a + p * expand(key[1024 + d]);
    }
    return r;
}

// Both selector words are identical. Physical lane i reads nibble i%8.
float permute(const Lanes &src, uint32_t select, unsigned i) {
    return src[(select >> (4 * (i % 8))) & 15];
}

uint16_t check_group(const Words &x, unsigned head, unsigned q0) {
    unsigned n = unsigned(x.size() / stride);
    Lanes peak, sum{};
    peak.fill(-INFINITY);
    float acc[8][16][4]{};
    for (unsigned base = 0; base < n; base += 32) {
        for (unsigned k = base; k < std::min(base + 32, n); ++k) {
            Lanes selected{}, factors{};
            unsigned key = k * stride + 1024 + head * width;
            for (unsigned qi = 0; qi < 8; ++qi) {
                Lanes dot{};
                if (q0 + qi < n) {
                    unsigned q = (q0 + qi) * stride + head * width;
                    for (unsigned i = 0; i < 16; ++i) {
                        unsigned lane = hmrt::vision_order::group(i);
                        for (unsigned j = 0; j < 4; ++j) {
                            unsigned d = 4 * lane + j;
                            dot[i] += expand(x[q + d]) * expand(x[key + d]);
                        }
                    }
                }
                for (unsigned mask : {15u, 7u, 3u, 1u}) {
                    Lanes prev = dot;
                    for (unsigned i = 0; i < 16; ++i) dot[i] = prev[i] + prev[i ^ mask];
                }
                selected[qi] = dot[qi];
                selected[qi + 8] = dot[qi + 8];
            }
            for (unsigned i = 0; i < 16; ++i) {
                float sc = selected[i] * 0.125f;
                float next = std::fmax(peak[i], sc);
                factors[i] = std::exp((i < 8 ? peak[i] : sc) - next);
                peak[i] = next;
            }
            for (unsigned i = 0; i < 16; ++i) {
                sum[i] = sum[i] * permute(factors, 0x76543210u, i) + permute(factors, 0xfedcba98u, i);
                unsigned v = key + 1024 + 4 * hmrt::vision_order::group(i);
                for (unsigned qi = 0; qi < 8; ++qi) {
                    float a = permute(factors, 0x11111111u * qi, i);
                    float p = permute(factors, 0x11111111u * (qi + 8), i);
                    for (unsigned d = 0; d < 4; ++d)
                        acc[qi][i][d] = acc[qi][i][d] * a + p * expand(x[v + d]);
                }
            }
        }
    }
    uint16_t first = 0;
    for (unsigned qi = 0; qi < 8 && q0 + qi < n; ++qi) {
        unsigned q = q0 + qi;
        Row ref = strict(x, n, head, q);
        pairs += n;
        bool bad = !std::isfinite(ref.peak) || !std::isfinite(ref.sum);
        bool seen = false;
        for (unsigned i = 0; i < 16; ++i) {
            float l = permute(sum, 0x11111111u * qi, i);
            float m = permute(peak, 0x11111111u * qi, i);
            if (!same(l, ref.sum) || !same(m, ref.peak) || !same(sum[qi + 8], l))
                fail("peak or denominator", n, head, q, i);
            seen |= !std::isfinite(m) || !std::isfinite(l);
            for (unsigned j = 0; j < 4; ++j) {
                unsigned d = 4 * hmrt::vision_order::group(i) + j;
                float expected = ref.acc[d] * (ref.sum > 0 ? 1.f / ref.sum : 0.f);
                float actual = acc[qi][i][j] * (l > 0 ? 1.f / l : 0.f);
                bad |= !std::isfinite(expected);
                seen |= !std::isfinite(actual);
                if (!same(acc[qi][i][j], ref.acc[d]) || !same(actual, expected) ||
                    round_bf(actual) != round_bf(expected))
                    fail("accumulator or output", n, head, q, d);
                if (qi == 0 && d == 0) first = round_bf(actual);
                ++words;
            }
        }
        if (bad != seen) fail("nonfinite signal", n, head, q, 0);
        invalid_rows += seen;
    }
    return first;
}

Words input(unsigned n) {
    Words x(n * stride);
    uint32_t seed = n + 41;
    for (uint16_t &w : x) {
        seed = seed * 1664525u + 1013904223u;
        w = round_bf(float(int(seed >> 20) - 2048) * 0x1p-10f);
    }
    return x;
}

void cancellation(unsigned n, unsigned row, uint16_t expected) {
    Words x(n * stride);
    x[0] = round_bf(1);
    x[1024 + row * stride] = round_bf(-1);
    if (n == 4) {
        x[2048] = round_bf(1048576.f);
        x[2048 + (3 - row) * stride] = round_bf(-1048576.f);
    }
    x[2048 + row * stride] = round_bf(1);
    x[2048 + (n == 4 ? 3 : 1) * stride] = round_bf(-113.f / 128.f);
    uint16_t got = check_group(x, 0, 0);
    if (got != expected) fail("cancellation", n, 0, 0, row);
    std::printf("cancellation n=%u score_index=%u output=0x%04x\n", n, row, unsigned(got));
}
} // namespace

int main() {
    cancellation(2, 0, 0xb930);
    cancellation(32, 0, 0xb726);
    cancellation(33, 0, 0xb721);
    cancellation(4, 2, 0xb8aa);
    cancellation(4, 1, 0xbb04);

    for (unsigned n : {1u, 7u, 8u, 9u, 31u, 32u, 33u, 127u, 128u, 129u, 256u, 257u}) {
        Words x = input(n);
        for (unsigned h = 0; h < 16; ++h)
            for (unsigned q = 0; q < n; q += 8) check_group(x, h, q);
    }
    for (uint16_t edge : {0x0000, 0x8000, 0x0001, 0x8001, 0x0080, 0x7f7f, 0x7f80, 0xff80, 0x7fc1}) {
        for (unsigned region : {0u, 1024u, 2048u}) {
            Words x = input(259);
            x[258 * stride + region + 1023] = edge;
            check_group(x, 15, 256);
        }
    }
    // Full 69x122 patch grid. Sweep one entire head, plus middle and tail
    // groups on each other head. The final half-wave has two live queries.
    Words large = input(8418);
    for (unsigned q = 0; q < 8418; q += 8) check_group(large, 0, q);
    for (unsigned h = 1; h < 16; ++h) {
        check_group(large, h, 4208);
        check_group(large, h, 8416);
    }
    // The two nonzero values straddle a 32-key LDS buffer switch.
    std::fill(large.begin(), large.end(), 0);
    large[8416 * stride] = round_bf(1);
    large[4095 * stride + 1024] = round_bf(-1);
    large[4095 * stride + 2048] = round_bf(1);
    large[4096 * stride + 2048] = round_bf(-113.f / 128.f);
    uint16_t residual = check_group(large, 0, 8416);
    if (!(residual & 0x7fffu)) fail("lost cross-tile residual", 8418, 0, 8416, 0);
    std::printf("cancellation n=8418 keys=4095,4096 output=0x%04x\n", unsigned(residual));
    if (!invalid_rows) fail("missing nonfinite coverage", 0, 0, 0, 0);
    std::printf("paired DPP matches strict: %llu query-key pairs, %llu BF16 words, "
                "%llu invalid rows, zero mismatches\n",
                (unsigned long long)pairs, (unsigned long long)words, (unsigned long long)invalid_rows);
}
