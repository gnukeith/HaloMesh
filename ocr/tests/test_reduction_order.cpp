#include "kernels.hpp"
#include "test_common.hpp"
#include "vision.hpp"

#include <array>
#include <bit>
#include <vector>

using namespace hm::ocr;

namespace {

void test_block_sum(int k, int block, bool decoding = false) {
    // Inside the second FP32 partial, adding one to -2^28 rounds back to
    // -2^28. A single accumulator instead cancels first and keeps the one.
    std::vector<uint16_t> x(k, kernels::f32_to_bf16(1.0f)), w(k);
    w[0] = kernels::f32_to_bf16(0x1p28f);
    w[block] = kernels::f32_to_bf16(-0x1p28f);
    w[block + 2] = kernels::f32_to_bf16(1.0f);
    const auto bias = kernels::f32_to_bf16(1.5f);
    float result = 0.0f;
    kernels::matmul_bf16_direct(x.data(), w.data(), &bias, &result, 1, 1, k, 1, decoding);
    HM_CHECK(result == 1.5f);

    std::vector<uint16_t> packed(kernels::packed_bf16_elems_n32k2(1, k));
    kernels::pack_bf16_n32k2(w.data(), packed.data(), 1, k);
    std::vector<uint32_t> ap(kernels::packed_a_u32_elems_m12k2(1, k));
    kernels::pack_a_m12k2_bf16(x.data(), ap.data(), 1, k);
    kernels::matmul_bf16_packed_n32(ap.data(), packed.data(), &bias, &result, 1, 1, k, 1, decoding);
    HM_CHECK(result == 1.5f);
}

} // namespace

int main() {
    test_block_sum(1024, 512);
    test_block_sum(1152, 1024);
    test_block_sum(2048, 1024);
    test_block_sum(2048, 512, true);
    test_block_sum(3072, 1024);
    test_block_sum(3072, 512, true);

    // CPU BF16 eager results on consecutive representable inputs.
    constexpr std::array<uint16_t, 7> expected{
        0xb4a0, 0xb421, 0x8000, 0x8000, 0x8000, 0x8000, 0x8000};
    for (size_t i = 0; i < expected.size(); ++i)
        HM_CHECK(kernels::f32_to_bf16(kernels::gelu_pytorch_tanh(-5.0f - i / 32.0f)) == expected[i]);
    HM_CHECK(kernels::f32_to_bf16(kernels::silu_f32(-90.0f)) == 0x8000);

    // Synthetic inputs checked with CPU BF16 eager LayerNorm, FP32 softmax
    // and the Transformers 5.27.1 half-pixel interpolation helper.
    std::array<float, 1152> x{}, y{};
    std::array<uint16_t, 1152> weight{}, bias{};
    weight.fill(kernels::f32_to_bf16(1.0f));
    bias.fill(kernels::f32_to_bf16(0.5f));
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = kernels::round_bf16(((13 * i + 1) % 12) * 0.001f - 1.0f);
    kernels::layernorm_f32(x.data(), weight.data(), bias.data(), y.data(), x.size(), 1e-6f);
    HM_CHECK(kernels::round_bf16(y[1]) == -0.004486083984375f);

    x.fill(1.0f);
    x[0] = 8192.0f;
    kernels::rmsnorm_f32(x.data(), nullptr, y.data(), 1024, 1e-5f);
    HM_CHECK(std::bit_cast<uint32_t>(y[1]) == 0x3b7fff82u);

    std::array<float, 960> scores{};
    scores[0] = 1.0f;
    HM_CHECK(kernels::softmax_inplace_f32(scores.data(), scores.size()));
    HM_CHECK(std::bit_cast<uint32_t>(scores[0]) == 0x3b393c82u);

    std::array<uint16_t, 27 * 27> pos{};
    for (size_t i = 0; i < pos.size(); ++i)
        pos[i] = kernels::f32_to_bf16(static_cast<int>(13 * i % 31) - 15);
    std::vector<float> out;
    interpolate_pos_embedding_2d(pos.data(), 27, 1, 20, 40, out);
    HM_CHECK(kernels::round_bf16(out[4 * 40 + 12]) == 3.234375f);
}
