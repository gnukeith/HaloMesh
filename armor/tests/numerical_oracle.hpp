#pragma once

// Dev-CPU numerical oracle and 12x32 BF16 microkernel reference for armor tests.
//
// Scope: synthetic arithmetic only. No model weights, real RDMA, GPU, or cluster state.
//
// VDPBF16PS semantics on the Zen 5 dev host (verified empirically in
// test_kernel12x32_oracle against 5M random all-bit vectors):
//   - each 32-bit accumulator lane holds two BF16 inputs (low word k=2kp, high word k=2kp+1);
//   - subnormal BF16 operands are treated as zero, subnormal FP32 accumulators/results are
//     flushed to signed zero (independent of MXCSR DAZ/FTZ);
//   - the two products are applied as two rounded FMAs, HIGH word first then LOW word:
//       t = RNE(acc + a_high*b_high); dst = RNE(t + a_low*b_low).
//     A low-first or pairwise-summed scalar oracle is therefore NOT bit-exact.
//   - NaN payloads are not canonicalized identically by the reference `std::fma`; the
//     parity tests restrict inputs/results to finite values (the model's contract domain).

#include "../src/kernels.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace hm::testnum {

inline uint16_t f32_to_bf16(float x) { return kernels::f32_to_bf16(x); }
inline float bf16_to_f32(uint16_t x) { return kernels::bf16_to_f32(x); }

inline uint32_t f32_bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

inline float bits_f32(uint32_t u) {
    float x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

// Hardware DAZ/FTZ observed on VDPBF16PS: subnormals are replaced by signed zero.
inline uint16_t bf16_daz(uint16_t x) {
    return ((x & 0x7f80u) == 0u) ? uint16_t(x & 0x8000u) : x;
}

inline float f32_ftz(float x) {
    const uint32_t u = f32_bits(x);
    if ((u & 0x7f800000u) == 0u) return bits_f32(u & 0x80000000u);
    return x;
}

inline float oracle_fma(float a, float b, float c) { return std::fma(a, b, c); }

// Bit-exact scalar model of one VDPBF16PS lane update for one K pair.
inline float dpbf16_step(float acc, uint32_t a_pair, uint32_t b_pair) {
    const uint16_t al = bf16_daz(uint16_t(a_pair & 0xffffu));
    const uint16_t ah = bf16_daz(uint16_t(a_pair >> 16));
    const uint16_t bl = bf16_daz(uint16_t(b_pair & 0xffffu));
    const uint16_t bh = bf16_daz(uint16_t(b_pair >> 16));
    acc = f32_ftz(acc);
    float t = oracle_fma(bf16_to_f32(ah), bf16_to_f32(bh), acc); // high word first
    t = f32_ftz(t);
    float r = oracle_fma(bf16_to_f32(al), bf16_to_f32(bl), t); // low word second
    return f32_ftz(r);
}

// Deliberately wrong low-word-first order: used only to prove the oracle discriminates.
inline float dpbf16_step_lowfirst(float acc, uint32_t a_pair, uint32_t b_pair) {
    const uint16_t al = bf16_daz(uint16_t(a_pair & 0xffffu));
    const uint16_t ah = bf16_daz(uint16_t(a_pair >> 16));
    const uint16_t bl = bf16_daz(uint16_t(b_pair & 0xffffu));
    const uint16_t bh = bf16_daz(uint16_t(b_pair >> 16));
    acc = f32_ftz(acc);
    float t = oracle_fma(bf16_to_f32(al), bf16_to_f32(bl), acc);
    t = f32_ftz(t);
    float r = oracle_fma(bf16_to_f32(ah), bf16_to_f32(bh), t);
    return f32_ftz(r);
}

inline uint32_t pack_bf16_pair(uint16_t lo, uint16_t hi) {
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

// Scalar exact oracle for C = A * W^T over [k_begin, k_end), VDPBF16PS order.
// k_begin must be even; k_end may be odd (the final high word is zero).
inline float dot_vdp_oracle_range(const uint16_t *a, const uint16_t *w, int k_begin, int k_end) {
    float acc = 0.0f;
    for (int kp = k_begin / 2; kp * 2 < k_end; ++kp) {
        const int k0 = kp * 2;
        const uint16_t al = a[k0];
        const uint16_t ah = (k0 + 1 < k_end) ? a[k0 + 1] : uint16_t(0);
        const uint16_t bl = w[k0];
        const uint16_t bh = (k0 + 1 < k_end) ? w[k0 + 1] : uint16_t(0);
        acc = dpbf16_step(acc, pack_bf16_pair(al, ah), pack_bf16_pair(bl, bh));
    }
    return acc;
}

inline float dot_vdp_oracle(const uint16_t *a, const uint16_t *w, int k) {
    return dot_vdp_oracle_range(a, w, 0, k);
}

// Naive scalar tail: low-to-high FP32 FMA over K elements. Differs from VDPBF16PS pairs
// whenever the pair order matters; tests use it only as a negative control.
inline float dot_scalar_lowfirst(const uint16_t *a, const uint16_t *w, int k) {
    float acc = 0.0f;
    for (int i = 0; i < k; ++i) {
        acc = oracle_fma(bf16_to_f32(bf16_daz(a[i])), bf16_to_f32(bf16_daz(w[i])), acc);
        acc = f32_ftz(acc);
    }
    return acc;
}

// Hardware vector probe: 16 independent lanes, all sharing A pair, distinct B pairs.
inline void hw_dpbf16_lanes(float acc, uint32_t a_pair, const uint32_t *b_pairs, float *out) {
    alignas(64) uint32_t av[16];
    alignas(64) uint32_t bv[16];
    alignas(64) float cv[16];
    for (int i = 0; i < 16; ++i) {
        av[i] = a_pair;
        bv[i] = b_pairs[i];
        cv[i] = acc;
    }
    const __m512bh a = reinterpret_cast<__m512bh>(_mm512_load_si512(av));
    const __m512bh b = reinterpret_cast<__m512bh>(_mm512_load_si512(bv));
    const __m512 c = _mm512_load_ps(cv);
    const __m512 d = _mm512_dpbf16_ps(c, a, b);
    _mm512_storeu_ps(out, d);
}

// 12x32 microkernel geometry: MR=12, NR=32 (24 accumulator ZMMs, 2 weight ZMMs).
constexpr int kMr12 = 12;
constexpr int kNr32 = 32;
constexpr int kSubN = 16; // columns per ZMM accumulator

inline size_t packed_bf16_n32_elems(int n, int k) {
    const size_t n_pad = size_t((n + kNr32 - 1) / kNr32) * size_t(kNr32);
    const size_t k_pad = size_t((k + 1) / 2) * 2u;
    return n_pad * k_pad;
}

inline size_t packed_bf16_n32_bytes(int n, int k) {
    return packed_bf16_n32_elems(n, k) * sizeof(uint16_t);
}

inline size_t packed_a_m12_u32_elems(int m, int k) {
    const size_t strips = size_t((m + kMr12 - 1) / kMr12);
    const size_t k_pairs = size_t((k + 1) / 2);
    return strips * k_pairs * size_t(kMr12);
}

// Layout: [n_tile (32 cols)][kp][subtile 0..1 (16 cols)][16 lanes x 2 bf16]
// Each 64-byte line feeds one ZMM accumulator column group for a broadcast A pair.
inline void pack_bf16_n32k2(const uint16_t *w, uint16_t *dst, int n, int k) {
    const int n_tiles = (n + kNr32 - 1) / kNr32;
    const int k_pairs = (k + 1) / 2;
    uint16_t *out = dst;
    for (int nt = 0; nt < n_tiles; ++nt) {
        const int n0 = nt * kNr32;
        for (int kp = 0; kp < k_pairs; ++kp) {
            const int g0 = kp * 2;
            const int g1 = g0 + 1;
            for (int sub = 0; sub < 2; ++sub) {
                const int base = n0 + sub * kSubN;
                for (int lane = 0; lane < kSubN; ++lane) {
                    const int col = base + lane;
                    if (col < n) {
                        const uint16_t *row = w + size_t(col) * size_t(k);
                        out[lane * 2 + 0] = (g0 < k) ? row[g0] : uint16_t(0);
                        out[lane * 2 + 1] = (g1 < k) ? row[g1] : uint16_t(0);
                    } else {
                        out[lane * 2 + 0] = 0;
                        out[lane * 2 + 1] = 0;
                    }
                }
                out += 32;
            }
        }
    }
}

// Layout: [m_strip (12 rows)][kp][12 rows x 2 bf16] as uint32 words.
inline void pack_a_m12k2_bf16(const uint16_t *a, uint32_t *dst, int m, int k) {
    const int strips = (m + kMr12 - 1) / kMr12;
    const int k_pairs = (k + 1) / 2;
    for (int s = 0; s < strips; ++s) {
        const int m0 = s * kMr12;
        const int rows = std::min(kMr12, m - m0);
        uint32_t *out = dst + size_t(s) * size_t(k_pairs) * size_t(kMr12);
        for (int kp = 0; kp < k_pairs; ++kp) {
            uint32_t *cell = out + size_t(kp) * size_t(kMr12);
            const int g0 = kp * 2;
            const int g1 = g0 + 1;
            for (int r = 0; r < rows; ++r) {
                const uint16_t *row = a + size_t(m0 + r) * size_t(k);
                const uint16_t lo = (g0 < k) ? row[g0] : uint16_t(0);
                const uint16_t hi = (g1 < k) ? row[g1] : uint16_t(0);
                cell[r] = pack_bf16_pair(lo, hi);
            }
            for (int r = rows; r < kMr12; ++r) cell[r] = 0u;
        }
    }
}

// A strip of MR=12 rows x NR=32 columns, K sweeps in ascending kp order so every
// output's FMA sequence matches the scalar oracle. K blocking is an outer-loop cache
// concern only; it must never restart or reorder the accumulator.
inline __attribute__((noinline))
void kernel_12x32_strip(const uint32_t *ap, const uint16_t *w_tile, int k_pairs, float *out,
                        int out_stride, int rows, int rem_n) {
    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
    __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
    __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
    __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
    __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
    __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();
    __m512 c60 = _mm512_setzero_ps(), c61 = _mm512_setzero_ps();
    __m512 c70 = _mm512_setzero_ps(), c71 = _mm512_setzero_ps();
    __m512 c80 = _mm512_setzero_ps(), c81 = _mm512_setzero_ps();
    __m512 c90 = _mm512_setzero_ps(), c91 = _mm512_setzero_ps();
    __m512 ca0 = _mm512_setzero_ps(), ca1 = _mm512_setzero_ps();
    __m512 cb0 = _mm512_setzero_ps(), cb1 = _mm512_setzero_ps();
    const uint32_t *app = ap;
    const uint16_t *wp = w_tile;
    for (int kp = 0; kp < k_pairs; ++kp, app += 12, wp += 64) {
        const __m512bh w0 =
            reinterpret_cast<__m512bh>(_mm512_loadu_si512(reinterpret_cast<const void *>(wp)));
        const __m512bh w1 =
            reinterpret_cast<__m512bh>(_mm512_loadu_si512(reinterpret_cast<const void *>(wp + 32)));
#define HM_12X32_ROW(R, A, B)                                                                      \
    {                                                                                              \
        const __m512bh bv = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(app[R])));            \
        A = _mm512_dpbf16_ps(A, bv, w0);                                                           \
        B = _mm512_dpbf16_ps(B, bv, w1);                                                           \
    }
        HM_12X32_ROW(0, c00, c01)
        HM_12X32_ROW(1, c10, c11)
        HM_12X32_ROW(2, c20, c21)
        HM_12X32_ROW(3, c30, c31)
        HM_12X32_ROW(4, c40, c41)
        HM_12X32_ROW(5, c50, c51)
        HM_12X32_ROW(6, c60, c61)
        HM_12X32_ROW(7, c70, c71)
        HM_12X32_ROW(8, c80, c81)
        HM_12X32_ROW(9, c90, c91)
        HM_12X32_ROW(10, ca0, ca1)
        HM_12X32_ROW(11, cb0, cb1)
#undef HM_12X32_ROW
    }
    __mmask16 mask0 = 0xffffu;
    __mmask16 mask1 = 0xffffu;
    if (rem_n <= 0) {
        mask0 = mask1 = 0;
    } else if (rem_n < 16) {
        mask0 = __mmask16((1u << rem_n) - 1u);
        mask1 = 0;
    } else if (rem_n < 32) {
        mask0 = 0xffffu;
        mask1 = __mmask16((1u << (rem_n - 16)) - 1u);
    }
    if (rows > 0) {
        float *dst = out;
        if (mask0) _mm512_mask_storeu_ps(dst, mask0, c00);
        if (mask1) _mm512_mask_storeu_ps(dst + kSubN, mask1, c01);
    }
    if (rows > 1) {
        float *dst = out + size_t(1) * size_t(out_stride);
        if (mask0) _mm512_mask_storeu_ps(dst, mask0, c10);
        if (mask1) _mm512_mask_storeu_ps(dst + kSubN, mask1, c11);
    }
    if (rows > 2) {
        float *dst = out + size_t(2) * size_t(out_stride);
        if (mask0) _mm512_mask_storeu_ps(dst, mask0, c20);
        if (mask1) _mm512_mask_storeu_ps(dst + kSubN, mask1, c21);
    }
    if (rows > 3) {
        float *dst = out + size_t(3) * size_t(out_stride);
        if (mask0) _mm512_mask_storeu_ps(dst, mask0, c30);
        if (mask1) _mm512_mask_storeu_ps(dst + kSubN, mask1, c31);
    }
    if (rows > 4) {
        float *dst = out + size_t(4) * size_t(out_stride);
        if (mask0) _mm512_mask_storeu_ps(dst, mask0, c40);
        if (mask1) _mm512_mask_storeu_ps(dst + kSubN, mask1, c41);
    }
    if (rows > 5) {
        float *dst = out + size_t(5) * size_t(out_stride);
        if (mask0) _mm512_mask_storeu_ps(dst, mask0, c50);
        if (mask1) _mm512_mask_storeu_ps(dst + kSubN, mask1, c51);
    }
    if (rows > 6) {
        float *dst = out + size_t(6) * size_t(out_stride);
        if (mask0) _mm512_mask_storeu_ps(dst, mask0, c60);
        if (mask1) _mm512_mask_storeu_ps(dst + kSubN, mask1, c61);
    }
    if (rows > 7) {
        float *dst = out + size_t(7) * size_t(out_stride);
        if (mask0) _mm512_mask_storeu_ps(dst, mask0, c70);
        if (mask1) _mm512_mask_storeu_ps(dst + kSubN, mask1, c71);
    }
    if (rows > 8) {
        float *dst = out + size_t(8) * size_t(out_stride);
        if (mask0) _mm512_mask_storeu_ps(dst, mask0, c80);
        if (mask1) _mm512_mask_storeu_ps(dst + kSubN, mask1, c81);
    }
    if (rows > 9) {
        float *dst = out + size_t(9) * size_t(out_stride);
        if (mask0) _mm512_mask_storeu_ps(dst, mask0, c90);
        if (mask1) _mm512_mask_storeu_ps(dst + kSubN, mask1, c91);
    }
    if (rows > 10) {
        float *dst = out + size_t(10) * size_t(out_stride);
        if (mask0) _mm512_mask_storeu_ps(dst, mask0, ca0);
        if (mask1) _mm512_mask_storeu_ps(dst + kSubN, mask1, ca1);
    }
    if (rows > 11) {
        float *dst = out + size_t(11) * size_t(out_stride);
        if (mask0) _mm512_mask_storeu_ps(dst, mask0, cb0);
        if (mask1) _mm512_mask_storeu_ps(dst + kSubN, mask1, cb1);
    }
}


// C[M,N] = A[M,K] * W[N,K]^T using packed A (M12K2) and packed W (N32K2).
inline void matmul_12x32_packed_ap(const uint32_t *ap, const uint16_t *wp, float *c, int m,
                                   int n, int k) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    const int n_tiles = (n + kNr32 - 1) / kNr32;
    const int k_pairs = (k + 1) / 2;
    const int strips = (m + kMr12 - 1) / kMr12;
    const size_t w_tile_stride = size_t(k_pairs) * 64u;
    const size_t a_strip_stride = size_t(k_pairs) * size_t(kMr12);
    for (int tile = 0; tile < n_tiles; ++tile) {
        const int n0 = tile * kNr32;
        const int rem_n = n - n0;
        const uint16_t *w_tile = wp + size_t(tile) * w_tile_stride;
        for (int s = 0; s < strips; ++s) {
            const int m0 = s * kMr12;
            const int rows = std::min(kMr12, m - m0);
            kernel_12x32_strip(ap + size_t(s) * a_strip_stride, w_tile, k_pairs,
                               c + size_t(m0) * size_t(n) + n0, n, rows, rem_n);
        }
    }
}

inline void pack_and_matmul_12x32(const uint16_t *a, const uint16_t *w, float *c, int m, int n,
                                  int k) {
    std::vector<uint32_t> ap(packed_a_m12_u32_elems(m, k));
    std::vector<uint16_t> wp(packed_bf16_n32_elems(n, k));
    pack_a_m12k2_bf16(a, ap.data(), m, k);
    pack_bf16_n32k2(w, wp.data(), n, k);
    matmul_12x32_packed_ap(ap.data(), wp.data(), c, m, n, k);
}

// Canonical 3-way FP32 reduction order used by the TP=3 blueprint: rank_add((r0+r1)+r2).
inline float rank_add3(float r0, float r1, float r2) { return (r0 + r1) + r2; }

inline void reduce_rows_rank_order(const float *r0, const float *r1, const float *r2, float *out,
                                   size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] = rank_add3(r0[i], r1[i], r2[i]);
}

// Deliberately wrong arrival-order reduction helpers for counterexample tests.
inline float reduce3_order(float a, float b, float c, int i0, int i1, int i2) {
    const float v[3] = {a, b, c};
    return (v[i0] + v[i1]) + v[i2];
}

// BF16 wire AllReduce (round each partial to BF16, then round the sum to BF16).
inline uint16_t bf16_wire_reduce3(float r0, float r1, float r2) {
    const float q0 = bf16_to_f32(f32_to_bf16(r0));
    const float q1 = bf16_to_f32(f32_to_bf16(r1));
    const float q2 = bf16_to_f32(f32_to_bf16(r2));
    return f32_to_bf16((q0 + q1) + q2);
}

} // namespace hm::testnum
