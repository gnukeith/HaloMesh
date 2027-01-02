#include "kernels.hpp"
#include "llm.hpp"
#include "test_common.hpp"
#include "vision.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <vector>

using namespace hm::ocr;

int main() {
    // The first sixteen lanes must preserve the same subnormal probabilities as the tail.
    std::array<float, 17> scores{};
    scores.fill(-90.0f);
    scores[15] = 0;
    HM_CHECK(kernels::softmax_inplace_f32(scores.data(), scores.size()));
    HM_CHECK(scores[0] == std::exp(-90.0f) && scores[0] == scores[16]);

    std::array<uint16_t, 17> probabilities{};
    kernels::f32_to_bf16_vec(scores.data(), probabilities.data(), scores.size());
    HM_CHECK(probabilities[0] != 0 && probabilities[0] == probabilities[16]);

    // BF16 inputs, including the region where the tanh rounds to -1 in FP32.
    std::array<float, 129> x{};
    std::array<uint16_t, 129> y{};
    for (size_t i = 0; i < x.size(); ++i) x[i] = (static_cast<int>(i) - 96) / 16.0f;
    kernels::gelu_pytorch_tanh_to_bf16_vec(x.data(), y.data(), x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const float v = x[i];
        const float z = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        // The eager CPU BF16 oracle gives negative zero on the first
        // sixteen inputs of this sweep, including -5.125 and -5.0625.
        const uint16_t expected = i < 16 ? 0x8000u :
            kernels::f32_to_bf16(0.5f * v * (1.0f + std::tanh(z)));
        HM_CHECK(y[i] == expected);
    }

    SmartResizeResult geometry{};
    std::string error;
    HM_CHECK(compute_smart_resize(350, 378, 14, 2, 112896, 1003520, geometry, error) == HM_OCR_OK);
    HM_CHECK(geometry.resized_h == 336 && geometry.resized_w == 392);

    // Pillow RGB BICUBIC output, including horizontal clipping before the vertical pass.
    std::array<uint8_t, 18> pixels{};
    for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = 15 * i;
    const std::vector<uint8_t> expected{0,4,19,16,31,46,56,71,86,83,98,113,
                                        67,81,96,93,108,123,133,148,163,160,175,189,
                                        142,157,172,169,184,199,209,224,239,236,251,255};
    std::vector<uint8_t> resized;
    resize_bicubic_rgb8(pixels.data(), 3, 2, 9, 4, 3, resized);
    HM_CHECK(resized == expected);

    const char *dir = std::getenv("HALOMESH_OCR_MODEL_DIR");
    HM_CHECK(dir);
    RecognitionModel model;
    HM_CHECK(model.load(dir, false, error) == HM_OCR_OK);
    VisionOutput out;
    HM_CHECK(run_vision_encoder(model, nullptr, pixels.data(), 3, 2, 9, 784, 784, 1,
                                nullptr, out, error) == HM_OCR_OK);
    HM_CHECK(out.visual_embeds.size() == 1024);
    for (float v : out.visual_embeds) HM_CHECK((std::bit_cast<uint32_t>(v) & 0xffffu) == 0);

    KvCache kv;
    LlmWorkspace workspace;
    HM_CHECK(kv.init(18, 1, 256));
    const int32_t pos = 1;
    std::vector<float> logits;
    HM_CHECK(run_llm_forward(model, nullptr, kv, workspace, out.visual_embeds.data(), 1,
                             &pos, &pos, &pos, 1, 1, nullptr, logits, error) == HM_OCR_OK);
    HM_CHECK(logits.size() == 103424);
    for (float v : logits) HM_CHECK((std::bit_cast<uint32_t>(v) & 0xffffu) == 0);
}
