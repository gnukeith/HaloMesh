#include "nemo_q8.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <vector>

// Compare every lane before the unchanged wave sum, including the last
// complete tile in a partially occupied four-wave workgroup.
template <unsigned Cols>
static bool check_prompt(unsigned k, unsigned col) {
    constexpr unsigned row = 8;
    std::vector<float> x((row + 8) * k), w((col + Cols) * k);
    std::vector<nemo::Q8Block> blocks(w.size() / 32);
    for (unsigned i = 0; i < x.size(); ++i)
        x[i] = float(int((i * 101u) % 1021) - 510) / 113.f;
    for (unsigned b = 0; b < blocks.size(); ++b) {
        auto &block = blocks[b];
        block.scale = uint16_t((b * 97u) % 0x7c00u | ((b & 1u) << 15));
        for (unsigned i = 0; i < 32; ++i) {
            block.q[i] = int8_t(int((b * 29u + i * 17u) % 256) - 128);
            w[b * 32 + i] = float(std::bit_cast<_Float16>(block.scale)) * block.q[i];
        }
    }
    for (unsigned lane = 0; lane < 32; ++lane) {
        float acc[Cols][8] = {}, raw[Cols][8] = {};
        nemo::prompt_accumulate(acc, x.data(), blocks.data(), k, row, col, lane);
        nemo::prompt_accumulate(raw, x.data(), w.data(), k, row, col, lane);
        for (unsigned c = 0; c < Cols; ++c) {
            for (unsigned r = 0; r < 8; ++r) {
                float ref = 0.f;
                for (unsigned i = lane; i < k; i += 32)
                    ref = std::fma(x[(row + r) * k + i], w[(col + c) * k + i], ref);
                const auto want = std::bit_cast<uint32_t>(ref);
                if (want != std::bit_cast<uint32_t>(acc[c][r]) ||
                    want != std::bit_cast<uint32_t>(raw[c][r])) {
                    std::fprintf(stderr, "prompt tile mismatch k=%u row=%u col=%u lane=%u\n",
                                 k, row + r, col + c, lane);
                    return false;
                }
            }
        }
    }
    return true;
}

int main() {
    // Independent IEEE binary16 oracle, including subnormal scales, signed
    // zero, and the largest finite scale. Use both ends of the signed range.
    std::array<nemo::Q8Block, 2> blocks{};
    for (unsigned bits = 0; bits < 65536; ++bits) {
        if ((bits & 0x7c00u) == 0x7c00u) continue;
        const unsigned index = bits % 2;
        auto &b = blocks[index];
        b.scale = uint16_t(bits);
        float scale = float(std::bit_cast<_Float16>(b.scale));
        for (int lane = 0; lane < 32; ++lane) {
            b.q[lane] = int8_t((lane * 17 + bits) % 256 - 128);
            const float want = scale * float(b.q[lane]);
            const float got = nemo::q8_value(blocks.data(), index * 32 + lane);
            if (std::bit_cast<uint32_t>(got) != std::bit_cast<uint32_t>(want)) {
                std::fprintf(stderr, "wrong Q8 value at scale %u lane %d\n", bits, lane);
                return 1;
            }
        }
    }
    if (!check_prompt<8>(3072, 32) || !check_prompt<4>(3072, 0) ||
        !check_prompt<4>(1536, 0) || !check_prompt<4>(12288, 0) ||
        !check_prompt<4>(32, 0) || !check_prompt<4>(1376, 16)) return 1;
    return 0;
}
