#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hm::pool {
class PersistentThreadPool;
} // namespace hm::pool

namespace hm::kernels {

inline uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

inline float bf16_to_f32(uint16_t x) {
    uint32_t u = uint32_t(x) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// C[M,N] = A[M,K] * W[N,K]^T. Inputs are BF16, accumulation is FP32 (VDPBF16PS).
void matmul_bf16(const uint16_t *a, const uint16_t *w, float *c, int m, int n, int k, int threads);

// Bit-exact N32_K2 weight packing (zero modification to BF16 values) and
// packed-A 12x32 AVX-512 VDPBF16PS GEMM (24 accumulators + 2 W + 4 A = 30/32 ZMMs, 2 spare).
constexpr int kPackN = 32;
constexpr int kPackM = 12;
// L2-native K-blocking: 1024 K-pairs = KC=2048 (128 KiB weight tile + packed A fits 1 MiB L2).
constexpr int kBlockKP = 1024;
constexpr int kBlockStrips = 16;

struct WeightSlice {
    const uint16_t *w;
    int n;
};

size_t packed_bf16_elems(int n, int k);
// Strip stride in uint32_t for M12_K2 packed A: 64-byte aligned and padded off 4 KiB L1D aliases.
size_t packed_a_strip_stride_u32(int k);
size_t packed_a_u32_elems(int m, int k);

void pack_bf16_n32k2(const uint16_t *w, uint16_t *dst, int n, int k);
void pack_bf16_concat_n32k2(const WeightSlice *slices, size_t n_slices, uint16_t *dst, int k);
// Pack a contiguous K-column slice [k_begin, k_begin + k_len) of W[n, k_total] into N32_K2.
// Both k_begin and k_len must be non-negative and k_begin + k_len <= k_total; for 0-ULP pair
// alignment with the full K stream, k_begin must be even.
void pack_bf16_kslice_n32k2(const uint16_t *w, uint16_t *dst, int n, int k_total, int k_begin,
                            int k_len);
void pack_a_m12k2_bf16(const uint16_t *a, uint32_t *dst, int m, int k, int threads);
void pack_a_m12k2_bf16(const uint16_t *a, uint32_t *dst, int m, int k,
                       pool::PersistentThreadPool *pool);

void matmul_bf16_packed_ap(const uint32_t *ap, const uint16_t *wp, float *c, int m, int n, int k,
                           int threads);
void matmul_bf16_packed_ap(const uint32_t *ap, const uint16_t *wp, float *c, int m, int n, int k,
                           pool::PersistentThreadPool *pool);
// Compute output column range [n_begin, n_begin + n_chunk) of C[m, n_total] into c_chunk[m, ldc]
// where column j in [0, n_chunk) corresponds to global column (n_begin + j).
// n_begin must be a multiple of kPackN, n_begin + n_chunk <= n_total, and ldc >= n_chunk.
void matmul_bf16_packed_ap_cols(const uint32_t *ap, const uint16_t *wp, float *c_chunk, int m,
                                int n_total, int n_begin, int n_chunk, int ldc, int k,
                                int threads);
void matmul_bf16_packed_ap_cols(const uint32_t *ap, const uint16_t *wp, float *c_chunk, int m,
                                int n_total, int n_begin, int n_chunk, int ldc, int k,
                                pool::PersistentThreadPool *pool);
void matmul_bf16_packed(const uint16_t *a, const uint16_t *wp, float *c, int m, int n, int k,
                        int threads);

// Fused FFN: computes BF16(silu(A * W1^T) * (A * W3^T)) directly into packed-A M12_K2 layout
// for W2 (eliminating intermediate DRAM traffic and large stack accumulator arrays).
void ffn_swiglu_pack_a(const uint32_t *ap, const uint16_t *w1p, const uint16_t *w3p,
                       uint32_t *ap_next, int m, int inter, int hidden, int threads);
void ffn_swiglu_pack_a(const uint32_t *ap, const uint16_t *w1p, const uint16_t *w3p,
                       uint32_t *ap_next, int m, int inter, int hidden,
                       pool::PersistentThreadPool *pool);

// Scalar FP32 reference over the same BF16 inputs.
void matmul_fp32_ref(const uint16_t *a, const uint16_t *w, float *c, int m, int n, int k);

// Exact VDPBF16PS ascending K-pair accumulation oracle (unblocked 1x1, hardware instruction).
// Every 12x32 packed GEMM output must match this oracle bit-for-bit (0 ULP, memcmp == 0).
void matmul_bf16_dpbf16_oracle(const uint16_t *a, const uint16_t *w, float *c, int m, int n,
                               int k);

// Pure-scalar high-word-first VDPBF16PS model (DAZ BF16 inputs, FTZ FP32 intermediate/output,
// two rounded FMAs: high word k=2kp+1 first, then low word k=2kp).
float dpbf16_step_high_first_scalar(float acc, uint32_t a_pair, uint32_t b_pair);
void matmul_bf16_high_first_scalar_oracle(const uint16_t *a, const uint16_t *w, float *c, int m,
                                          int n, int k);

// Exact unfused FFN SiLU*mul + RNE BF16 oracle matching ffn_swiglu_pack_a bit-for-bit (0 ULP).
void ffn_swiglu_bf16_oracle(const uint16_t *a, const uint16_t *w1, const uint16_t *w3,
                            uint16_t *out_bf16, int m, int inter, int hidden);

int default_threads();

} // namespace hm::kernels
