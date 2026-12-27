#include "kernels.hpp"
#include "test_common.hpp"

#include <cstring>
#include <random>
#include <vector>

using namespace hm::ocr::kernels;

int main() {
    // Identity inputs expose every pair and lane, including the second panel and its tail.
    constexpr int k = 32, n = 65;
    std::vector<uint16_t> identity(k * k), weights(n * k + 1);
    for (int i = 0; i < k; ++i) identity[i * k + i] = f32_to_bf16(1.0f);
    for (int i = 1; i <= n * k; ++i) weights[i] = static_cast<uint16_t>(0x3000 + i);
    std::vector<float> out(k * n);
    matmul_bf16_direct(identity.data(), weights.data() + 1, nullptr, out.data(), k, n, k, 1, true);
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < n; ++j)
            HM_CHECK(out[i * n + j] == bf16_to_f32(weights[1 + j * k + i]));

    // Compare every FP32 bit against the prepacked path across decode block boundaries.
    std::mt19937 rng(42);
    auto sample = [&] { return f32_to_bf16(static_cast<int>(rng() % 65536) - 32768.0f); };
    for (int width : {31, 33, 512, 544, 1024, 2048, 3072}) {
        std::vector<uint16_t> w(n * width), bias(n), packed(packed_bf16_elems_n32k2(n, width));
        for (auto &x : w) x = sample();
        for (auto &x : bias) x = sample();
        pack_bf16_n32k2(w.data(), packed.data(), n, width);
        for (int rows : {1, 3, 5, 8, 12, 13}) {
            std::vector<uint16_t> a(rows * width);
            for (auto &x : a) x = sample();
            std::vector<uint32_t> ap(packed_a_u32_elems_m12k2(rows, width));
            pack_a_m12k2_bf16(a.data(), ap.data(), rows, width);
            std::vector<float> direct(rows * n), expected(rows * n);
            matmul_bf16_packed_n32(ap.data(), packed.data(), bias.data(), expected.data(), rows, n,
                                   width, 1, true);
            for (int threads : {1, 4, 16}) {
                matmul_bf16_direct(a.data(), w.data(), bias.data(), direct.data(), rows, n, width,
                                   threads, true);
                HM_CHECK(std::memcmp(direct.data(), expected.data(), direct.size() * sizeof(float)) == 0);
            }
        }
    }
}
