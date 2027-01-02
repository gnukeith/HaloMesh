#include "nemo_q8.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdio>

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
    return 0;
}
