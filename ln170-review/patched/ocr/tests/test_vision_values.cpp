#include "test_common.hpp"
#include "kernels.hpp"
#include "vision_values.hpp"

#include <algorithm>
#include <vector>
#include <bit>
#include <random>

int main() {
    using hm::ocr::detail::weighted_values;
    using hm::ocr::kernels::round_bf16;
    std::mt19937 rng(181);
    for (size_t width : {16u, 64u, 80u, 96u}) {
        for (size_t n : {1u, 2u, 3u, 4u, 47u, 48u, 49u, 576u, 2436u, 5120u, 8192u}) {
            const size_t rows = std::min<size_t>(n, 48);
            std::vector<float> weights(rows * n), values(n * width), out(rows * width);
            for (float &w : weights) w = round_bf16(float(rng() % 1024) / 1024);
            for (float &v : values) v = round_bf16((int(rng() % 8193) - 4096) / 3.0f);
            if (n >= 3) {
                // A serial sum keeps the unit after cancellation. The two partials lose it.
                weights[0] = weights[1] = weights[2] = 1.0f;
                values[0] = 0x1p28f;
                values[width] = -0x1p28f;
                values[2 * width] = 1.0f;
            }
            weighted_values(weights.data(), values.data(), out.data(), rows, n, width);
            for (size_t r = 0; r < rows; ++r) {
                for (size_t j = 0; j < width; ++j) {
                    float sums[2]{};
                    for (size_t k = 0; k < n; ++k)
                        sums[k % 2] += weights[r * n + k] * values[k * width + j];
                    HM_CHECK(std::bit_cast<uint32_t>(out[r * width + j]) ==
                             std::bit_cast<uint32_t>(sums[0] + sums[1]));
                }
            }
        }
    }
}
