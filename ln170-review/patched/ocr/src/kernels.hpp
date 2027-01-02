#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hm::ocr::kernels {

// Exact IEEE-754 Round-to-Nearest-Even FP32 -> BF16 (preserves quiet NaNs).
inline uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t x) {
    uint32_t u = static_cast<uint32_t>(x) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Float scratch represents BF16 tensors between model operations. Round before
// a consumer can observe extra mantissa bits, including before residual adds.
inline float round_bf16(float value) {
    return bf16_to_f32(f32_to_bf16(value));
}

inline void round_bf16_inplace(float *values, size_t n) {
    for (size_t i = 0; i < n; ++i) values[i] = round_bf16(values[i]);
}

void f32_to_bf16_vec(const float *src, uint16_t *dst, size_t n);
void bf16_to_f32_vec(const uint16_t *src, float *dst, size_t n);

inline bool is_all_finite(const float *x, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(x[i])) return false;
    }
    return true;
}

// 12x32 Zen 5 AVX-512 VDPBF16PS packing parameters (24 acc + 2 W + 4 A = 30/32 ZMM, zero spills).
constexpr int kPackN = 32;
constexpr int kPackM = 12;

size_t packed_bf16_elems_n32k2(int n, int k);
size_t packed_a_u32_elems_m12k2(int m, int k);

// Bit-exact BF16 packing: zero modification to published BF16 values.
void pack_bf16_n32k2(const uint16_t *w, uint16_t *dst, int n, int k);
void pack_a_m12k2_bf16(const uint16_t *a, uint32_t *dst, int m, int k);

// C[M, N] = A_packed[M, K] * W_packed[N, K]^T + optional bias[N] (BF16).
// Decoding and speculative verification use the same single-token K order
// regardless of M. Prompt and vision projections use the default order.
void matmul_bf16_packed_n32(const uint32_t *ap, const uint16_t *wp, const uint16_t *bias_bf16,
                            float *c, int m, int n, int k, int threads, bool decoding = false);

// Convenience wrapper that packs A then runs matmul_bf16_packed_n32.
void matmul_bf16_packed(const uint16_t *a, const uint16_t *wp, const uint16_t *bias_bf16, float *c,
                        int m, int n, int k, int threads, bool decoding = false);

// Direct read-only mmap BF16 matmul (one transient N32 panel per worker):
// C[M, N] = A[M, K] * W[N, K]^T + optional bias[N] (BF16).
// Identical per-row accumulation order for M=1 and M>1 (0-ULP row invariance).
void matmul_bf16_direct(const uint16_t *a, const uint16_t *w, const uint16_t *bias_bf16, float *c,
                        int m, int n, int k, int threads, bool decoding = false);

// Scalar FP32 reference oracle over the exact same BF16 inputs.
void matmul_bf16_ref(const uint16_t *a, const uint16_t *w, const uint16_t *bias_bf16, float *c,
                     int m, int n, int k);

// Exact FP32 normalization and activation primitives.
void layernorm_f32(const float *x, const uint16_t *w_bf16, const uint16_t *b_bf16, float *y,
                   int dim, float eps);
void rmsnorm_f32(const float *x, const uint16_t *w_bf16, float *y, int dim, float eps,
                 bool bf16 = false);

inline float gelu_pytorch_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float z = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    // The CPU BF16 tanh saturates when the numerator of
    // (1 - exp(-2|z|)) / (1 + exp(-2|z|)) rounds to one in FP32.
    const float t = std::expm1(-2.0f * std::abs(z)) == -1.0f
                        ? std::copysign(1.0f, z) : std::tanh(z);
    return (0.5f * x) * (1.0f + t);
}

void gelu_pytorch_tanh_to_bf16_vec(const float *src, uint16_t *dst, size_t n);

inline float gelu_exact(float x) {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

// Numerically stable max-subtracted FP32 softmax; returns false on non-finite / zero sum.
bool softmax_inplace_f32(float *x, size_t n);

// Eager attention casts the matmul and scaled scores to BF16 independently,
// computes softmax in FP32, then casts probabilities back to the query dtype.
bool attention_probabilities(float *scores, size_t n, float scale, bool bf16);

// Contiguous padded-head bidirectional FP32 self-attention:
// q, k, v, out are [seq_len, hd_pad] (hd_pad % 16 == 0, tail cols zero-padded).
// Returns false on non-finite attention softmax.
bool attn_bidirectional_head_f32(const float *q, const float *k, const float *v, float *out,
                                 float *scores, uint32_t seq_len, uint32_t hd_pad, float scale,
                                 bool bf16 = false);

// Deterministic single-query FP32 x BF16 dot product and weighted accumulation for causal GQA.
// Accumulation order is independent of batch size M (preserves 0-ULP speculative parity).
float dot_f32_bf16_vec(const float *q, const uint16_t *k_bf16, uint32_t dim);
void axpy_f32_bf16_vec(float *o, float w, const uint16_t *v_bf16, uint32_t dim);

} // namespace hm::ocr::kernels
