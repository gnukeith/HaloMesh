// Native FP32 CPU tensor primitives for PP-DocLayoutV4 (AVX-512 + portable fallback).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <vector>

namespace hm::layout::ops {

enum class Act : uint8_t {
    None = 0,
    ReLU = 1,
    SiLU = 2,
    GELU = 3,
};

struct BatchNormParams {
    const float *weight = nullptr;
    const float *bias = nullptr;
    const float *running_mean = nullptr;
    const float *running_var = nullptr;
    float eps = 1e-5f;
    bool frozen = true;
};

struct LayerNormParams {
    const float *weight = nullptr;
    const float *bias = nullptr;
    float eps = 1e-5f;
};

// Lightweight caller-owned CPU thread dispatcher (threads <= 1 runs inline).
class ExecPool {
public:
    explicit ExecPool(uint32_t threads = 1);
    uint32_t threads() const noexcept { return threads_; }

    // Runs fn(tid, begin, end) partitioning [0, count) across <= threads_ workers.
    void parallel_for(size_t count, const std::function<void(size_t tid, size_t begin, size_t end)> &fn) const;

private:
    uint32_t threads_ = 1;
};

// Exact FP32 activations.
// Match the CPU vector activation's F32 range reduction and rounding.
// The decoder softmax uses this same path. Flash attention uses its own exponent.
// Provenance: the ln(2) split and degree-5 polynomial constants below match
// SLEEF exp_u10 (typically distributed under Boost Software License 1.0, e.g.
// via PyTorch third_party/sleef). Upstream SLEEF source and LICENSE.txt are not
// vendored in this snapshot and must be pinned and attached before source
// distribution.
inline float activation_exp_f32(float x) noexcept {
    if (x > 88.722839f) return std::numeric_limits<float>::infinity();
    if (x < -105.0f) return 0.0f;
    if (std::isnan(x)) return x;
    const float n = std::nearbyint(x * 0x1.715476p+0f);
    float r = std::fma(-n, 0.693145751953125f, x);
    r = std::fma(-n, 1.428606765330187e-6f, r);
    float p = std::fma(0.00019852761761285365f, r, 0.0013930435525253415f);
    p = std::fma(p, r, 0.008333360776003523f);
    p = std::fma(p, r, 0.041666485369205475f);
    p = std::fma(p, r, 0.1666666716337204f);
    p = std::fma(p, r, 0.5f);
    return std::ldexp(std::fma(p, r * r, r) + 1.0f, static_cast<int>(n));
}
inline float silu_f32(float x) noexcept { return x / (1.0f + activation_exp_f32(-x)); }
inline float sigmoid_f32(float x) noexcept { return 1.0f / (1.0f + activation_exp_f32(-x)); }
// CPU TensorIterator processes two 16-float vectors per iteration.
// The contiguous remainder uses the scalar libm exponential.
inline float sigmoid_element_f32(float x, size_t index, size_t count) noexcept {
    if (index < count - count % 32u) return sigmoid_f32(x);
    return 1.0f / (1.0f + std::exp(-x));
}
float gelu_exact_f32(float x) noexcept;
float layout_log_f32(float x) noexcept;
inline float inverse_sigmoid_f32(float x, float eps = 1e-5f) noexcept {
    if (x < 0.0f) x = 0.0f;
    if (x > 1.0f) x = 1.0f;
    float x1 = x < eps ? eps : x;
    float x2 = (1.0f - x) < eps ? eps : (1.0f - x);
    return layout_log_f32(x1 / x2);
}

void apply_activation_inplace(float *data, size_t n, Act act) noexcept;

// C[M, N] = A[M, K] * B[K, N] (+ optional bias[M] per row when row_bias != nullptr).
// Used directly by Conv2d (W[C_out, K] * Col[K, N_spatial]) with zero weight copy.
void gemm_nn_f32(const float *a,
                 const float *b,
                 float *c,
                 size_t m,
                 size_t n,
                 size_t k,
                 size_t ldc,
                 const float *row_bias = nullptr);

// Prepack W[n, k] into exact kPanelN=32 transposed panels matching linear_f32.
// Total size is exactly n * k floats (zero padding overhead).
void pack_linear_weight_f32(const float *w, float *dst, size_t k, size_t n);

// Y[M, N] = X[M, K] * W[N, K]^T (+ optional bias[N]).
// Matches PyTorch nn.Linear weight layout [out_features, in_features] unmodified.
// If packed_w is non-null, it must hold pack_linear_weight_f32(w, ..., k, n).
void linear_f32(const ExecPool &pool,
                const float *x,
                const float *w,
                const float *bias,
                float *y,
                size_t m,
                size_t k,
                size_t n,
                Act act = Act::None,
                const float *packed_w = nullptr);

// General groups==1 Conv2d (NCHW, batch=1):
// x[c_in, h_in, w_in], w[c_out, c_in, kh, kw], optional bias[c_out], optional BN + activation.
// Uses tiled im2col (bounded L2 scratch) and zero-copy fast path for 1x1 stride=1 pad=0.
void conv2d_f32(const ExecPool &pool,
                const float *x,
                size_t c_in,
                size_t h_in,
                size_t w_in,
                const float *w,
                const float *bias,
                size_t c_out,
                size_t kh,
                size_t kw,
                size_t stride,
                size_t pad,
                size_t dilation,
                const BatchNormParams *bn,
                Act act,
                float *y);

// Depthwise Conv2d (groups == c, NCHW, batch=1): w[c, 1, kh, kw].
void depthwise_conv2d_f32(const ExecPool &pool,
                          const float *x,
                          size_t c,
                          size_t h_in,
                          size_t w_in,
                          const float *w,
                          const float *bias,
                          size_t kh,
                          size_t kw,
                          size_t stride,
                          size_t pad,
                          const BatchNormParams *bn,
                          Act act,
                          float *y);

// In-place FrozenBatchNorm2d matching PPDocLayoutV4FrozenBatchNorm2d + optional activation.
void batch_norm_2d_inplace(const ExecPool &pool,
                           float *x,
                           size_t c,
                           size_t hw,
                           const BatchNormParams &bn,
                           Act act = Act::None);

// LayerNorm over last dim `d` for `rows` rows (can operate in-place when x == y).
void layer_norm_f32(const float *x,
                    float *y,
                    size_t rows,
                    size_t d,
                    const LayerNormParams &ln);

// Exact F.pad(x, (0, 1, 0, 1)) zero-padding right & bottom by 1 for HGNetV2 stem.
void pad_right_bottom_1_f32(const float *x, size_t c, size_t h, size_t w, float *y);

// Exact MaxPool2d(kernel_size=2, stride=1) on (h, w) -> (h-1, w-1) for HGNetV2 stem.
void max_pool2d_k2s1_f32(const float *x, size_t c, size_t h, size_t w, float *y);

// Exact 2x nearest-neighbor upsample for FPN: [c, h, w] -> [c, 2*h, 2*w].
void upsample_nearest_2x_f32(const float *x, size_t c, size_t h, size_t w, float *y);

float layout_sum_f32(const float *x, size_t n) noexcept;

// Numerically stable softmax along last dimension `cols` for `rows` rows.
void softmax_rows_f32(float *x, size_t rows, size_t cols);

// Multi-head self-attention (PPDocLayoutV4SelfAttention):
// x[seq, d], optional pos_embed[seq, d] added to Q & K inputs (NOT V).
// Weights are unmodified F32 [d, d] + bias [d] for q/k/v/out projections.
void self_attention_f32(const ExecPool &pool,
                        const float *x,
                        const float *pos_embed,
                        size_t seq,
                        size_t d,
                        size_t num_heads,
                        const float *wq, const float *bq,
                        const float *wk, const float *bk,
                        const float *wv, const float *bv,
                        const float *wo, const float *bo,
                        float *out, bool transposed_input = false,
                        const float *packed_wq = nullptr,
                        const float *packed_wk = nullptr,
                        const float *packed_wv = nullptr,
                        const float *packed_wo = nullptr);

// Exact PyTorch F.grid_sample(mode="bilinear", padding_mode="zeros", align_corners=False)
// specialized for MultiScaleDeformableAttention:
// - value: [total_hw, num_heads, head_dim]
// - spatial_shapes: num_levels pairs of (H_l, W_l)
// - sampling_locations: [num_queries, num_heads, num_levels, num_points, 2] in [0, 1]
// - attention_weights: [num_queries, num_heads, num_levels, num_points] (post-softmax)
// - out: [num_queries, num_heads * head_dim]
void ms_deform_attn_core_f32(const ExecPool &pool,
                             const float *value,
                             const std::vector<std::pair<size_t, size_t>> &spatial_shapes,
                             const float *sampling_locations,
                             const float *attention_weights,
                             size_t num_queries,
                             size_t num_heads,
                             size_t head_dim,
                             size_t num_points,
                             float *out);

} // namespace hm::layout::ops
