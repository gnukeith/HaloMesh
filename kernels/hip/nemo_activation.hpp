#pragma once
#include <cmath>

namespace nemo {
constexpr float kReluClamp = 16.0f;

// LLM_FFN_RELU_SQR / build_relu_clamp: scale(tanh(scale(x, 1/limit)), limit),
// relu, then square (src-llama-graph.cpp:2281-2285,2407-2414,2842-2849).
#ifdef __HIPCC__
__host__ __device__ __forceinline__
#else
inline
#endif
float squared_relu_clamp(float x) {
    const float v = kReluClamp * tanhf(x * (1.0f / kReluClamp));
    const float r = v > 0.0f ? v : 0.0f;
    return r * r;
}

} // namespace nemo
