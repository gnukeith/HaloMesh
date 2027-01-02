#include "formats.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <limits>
#include <numeric>

#ifdef NDEBUG
#error This experiment requires assertions
#endif
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);

// Lane zero of both descending XOR and descending shuffle-down.
template<size_t N>
float tree(std::array<float, N> v) {
    for (unsigned d = N / 2; d; d /= 2)
        for (unsigned i = 0; i < d; ++i) v[i] += v[i + d];
    return v[0];
}

float hc(unsigned original, float tail) {
    // All-one expanded embedding, one FP32 coefficient per active 8-value chunk.
    std::array<float, 2560> chunks{};
    chunks[0] = 1;
    chunks[320] = -1;
    chunks[640] = tail;
    std::array<float, 8> partial{};
    for (unsigned split = 0; split < 8; ++split) {
        std::array<float, 8> waves{};
        for (unsigned w = 0; w < (original == 1 ? 8u : 1u); ++w) {
            std::array<float, 32> lanes{};
            unsigned start = original == 1 ? split * 320 + w * 32 : split * 32;
            unsigned end = original == 1 ? (split + 1) * 320 : chunks.size();
            for (unsigned lane = 0; lane < 32; ++lane)
                for (unsigned i = start + lane; i < end; i += 256)
                    lanes[lane] = std::fma(1.f, chunks[i], lanes[lane]);
            waves[w] = tree(lanes);
        }
        partial[split] = original == 1 ? tree(waves) : waves[0];
    }
    return original == 1 ? std::accumulate(partial.begin(), partial.end(), 0.f) : tree(partial);
}

uint16_t dense(unsigned m, float tail) {
    // Raw BF16 output column zero, no K shift. One product per K16 fragment.
    std::array<uint16_t, 5120> x{}, w{};
    x.fill(hm::bf16(1));
    w[0] = hm::bf16(1);
    w[16] = hm::bf16(-1);
    w[32] = hm::bf16(tail);
    if (m > 16) {
        float acc = 0;
        for (unsigned i = 0; i < x.size(); i += 16)
            acc = std::fma(hm::expand(x[i]), hm::expand(w[i]), acc);
        return hm::bf16(acc);
    }
    std::array<float, 32> lanes{};
    for (unsigned lane = 0; lane < 32; ++lane) {
        float acc[4]{};
        for (unsigned i = 8 * lane; i < x.size(); i += 256)
            hm::dense_accumulate(acc, w.data() + i, x.data() + i);
        lanes[lane] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    }
    return hm::bf16(tree(lanes));
}

// Column zero, one nonzero product per active group. The block and lane offsets are zero.
template<unsigned Blocks>
uint16_t fp8_projection(unsigned m, uint8_t tail_scale) {
    static_assert(Blocks == 128 || Blocks == 160);
    std::array<float, Blocks> group{};
    float sx = hm::activation_scale(1);
    float a = hm::expand(hm::round_e4m3(hm::inverse_activation_scale(sx)));
    for (unsigned b = 0; b < 3; ++b)
        group[b] = a * hm::fp8(b == 1 ? 0xb8 : 0x38) * sx * hm::scale(b == 2 ? tail_scale : 127);
    if (m > (Blocks == 160 ? 1u : 16u)) {
        std::array<float, 8> partial{};
        for (unsigned b = 0; b < group.size(); ++b) partial[b % 8] += group[b];
        return hm::bf16(std::accumulate(partial.begin(), partial.end(), 0.f));
    }
    std::array<float, 32> lanes{};
    for (unsigned b = 0; b < group.size(); ++b) lanes[b % 32] += group[b];
    return hm::bf16(tree(lanes));
}

int main() {
    constexpr float tiny = 0x1p-25f;
    for (unsigned m : {4, 8, 16, 17, 32}) {
        auto q = dense(m, tiny);
        auto o = fp8_projection<128>(m, 102);
        std::printf("M=%u  BF16 Q_A=%04x  FP8 WO_A->BF16=%04x\n", m, unsigned(q), unsigned(o));
        assert(q == (m <= 16 ? 0 : 0x3300));
        assert(o == (m <= 16 ? 0 : 0x3300));
        assert(dense(m, 0x1p-8f) == 0x3b80 && fp8_projection<128>(m, 119) == 0x3b80);
    }
    for (unsigned m : {1, 2, 4, 8, 16, 17, 32}) {
        auto q = fp8_projection<160>(m, 102);
        std::printf("M=%u  FP8 Q_A->BF16=%04x\n", m, unsigned(q));
        assert(q == (m == 1 ? 0 : 0x3300));
        assert(fp8_projection<160>(m, 119) == 0x3b80);
    }
    for (unsigned original : {1, 2, 4, 8, 16, 32, 129}) {
        auto dot = hm::bits(hc(original, tiny));
        std::printf("original=%u  HC dot=%08x\n", original, dot);
        assert(dot == (original == 1 ? 0x33000000u : 0u));
        assert(hc(original, 0x1p-8f) == 0x1p-8f);
    }
}
