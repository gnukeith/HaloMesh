#pragma once

#include <cstdint>
#include <cstddef>
#include <cstring>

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

// Bit-exact N48_K2 weight packing (zero modification to BF16 values) and
// packed-A 8x48 AVX-512 VDPBF16PS GEMM (24 ZMM accumulators, 11 loads per 24 FMAs).
constexpr int kPackN = 48;
constexpr int kPackM = 8;

struct WeightSlice {
    const uint16_t *w;
    int n;
};

size_t packed_bf16_elems(int n, int k);
size_t packed_a_u32_elems(int m, int k);
void pack_bf16_n48k2(const uint16_t *w, uint16_t *dst, int n, int k);
void pack_bf16_concat_n48k2(const WeightSlice *slices, size_t n_slices, uint16_t *dst, int k);
void pack_a_m8k2_bf16(const uint16_t *a, uint32_t *dst, int m, int k, int threads);
void matmul_bf16_packed_ap(const uint32_t *ap, const uint16_t *wp, float *c, int m, int n, int k,
                           int threads);
void matmul_bf16_packed(const uint16_t *a, const uint16_t *wp, float *c, int m, int n, int k,
                        int threads);

// Fused FFN: computes BF16(silu(A * W1^T) * (A * W3^T)) directly into packed-A layout
// for W2 (eliminating intermediate p1/p2 DRAM traffic and single-threaded activation passes).
void ffn_swiglu_pack_a(const uint32_t *ap, const uint16_t *w1p, const uint16_t *w3p,
                       uint32_t *ap_next, int m, int inter, int hidden, int threads);

// Scalar FP32 reference over the same BF16 inputs (parity oracle).
void matmul_fp32_ref(const uint16_t *a, const uint16_t *w, float *c, int m, int n, int k);

int default_threads();

} // namespace hm::kernels
