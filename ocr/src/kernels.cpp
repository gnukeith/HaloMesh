#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__AVX512BF16__) && defined(__AVX512F__) && defined(__AVX512VL__)
#include <immintrin.h>
#define HM_OCR_HAS_AVX512BF16 1
#else
#define HM_OCR_HAS_AVX512BF16 0
#endif

namespace hm::ocr::kernels {

namespace {

template <typename Fn>
void parallel_for_range(int total, int threads, Fn &&fn) {
    if (total <= 0) return;
    const int nt = std::max(1, std::min(threads, total));
    if (nt <= 1) {
        fn(0, total);
        return;
    }
    std::vector<std::jthread> pool;
    pool.reserve(static_cast<size_t>(nt - 1));
    const int base = total / nt;
    const int rem = total % nt;
    int cur = 0;
    for (int t = 0; t < nt; ++t) {
        const int len = base + (t < rem ? 1 : 0);
        const int lo = cur;
        const int hi = cur + len;
        cur = hi;
        if (t + 1 == nt) {
            fn(lo, hi);
        } else {
            pool.emplace_back([&, lo, hi]() { fn(lo, hi); });
        }
    }
    for (auto &th : pool) th.join();
}

inline float dot_bf16_scalar_pairs(const uint16_t *a, const uint16_t *w, int k) {
    float acc = 0.0f;
    int i = 0;
    for (; i + 1 < k; i += 2) {
        const float p0 = bf16_to_f32(a[i]) * bf16_to_f32(w[i]);
        const float p1 = bf16_to_f32(a[i + 1]) * bf16_to_f32(w[i + 1]);
        acc += (p0 + p1);
    }
    if (i < k) acc += bf16_to_f32(a[i]) * bf16_to_f32(w[i]);
    return acc;
}

#if HM_OCR_HAS_AVX512BF16

inline __m512bh load_bf16_512(const uint16_t *p) {
    return reinterpret_cast<__m512bh>(_mm512_loadu_si512(reinterpret_cast<const void *>(p)));
}

inline __mmask16 sub_mask16(int rem, int offset) {
    const int left = rem - offset;
    if (left >= 16) return static_cast<__mmask16>(0xFFFFu);
    if (left <= 0) return static_cast<__mmask16>(0u);
    return static_cast<__mmask16>((1u << left) - 1u);
}

inline __m512 load_bias16(const uint16_t *bias, int n0, __mmask16 mask) {
    if (!bias || mask == 0) return _mm512_setzero_ps();
    alignas(64) float tmp[16] = {};
    for (int lane = 0; lane < 16; ++lane) {
        if ((mask & (1u << lane)) != 0) tmp[lane] = bf16_to_f32(bias[n0 + lane]);
    }
    return _mm512_load_ps(tmp);
}

// 12x32 Zen 5 microkernel: 24 ZMM accumulators + 2 ZMM weight vectors + 4 ZMM broadcasts
// = 30/32 ZMM registers (2 spare, zero spills).
// Sweeps full kp = 0..k_pairs-1 in exact ascending order.
__attribute__((noinline)) void kernel_12x32_full_k(const uint32_t *ap, const uint16_t *wp,
                                                   int k_pairs, __m512 o0[12], __m512 o1[12]) {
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
    __m512 cA0 = _mm512_setzero_ps(), cA1 = _mm512_setzero_ps();
    __m512 cB0 = _mm512_setzero_ps(), cB1 = _mm512_setzero_ps();

    for (int kp = 0; kp < k_pairs; ++kp, ap += kPackM, wp += 64) {
        const __m512bh w0 = load_bf16_512(wp);
        const __m512bh w1 = load_bf16_512(wp + 32);

        __m512bh b0 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int>(ap[0])));
        __m512bh b1 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int>(ap[1])));
        __m512bh b2 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int>(ap[2])));
        __m512bh b3 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int>(ap[3])));
        c00 = _mm512_dpbf16_ps(c00, b0, w0); c01 = _mm512_dpbf16_ps(c01, b0, w1);
        c10 = _mm512_dpbf16_ps(c10, b1, w0); c11 = _mm512_dpbf16_ps(c11, b1, w1);
        c20 = _mm512_dpbf16_ps(c20, b2, w0); c21 = _mm512_dpbf16_ps(c21, b2, w1);
        c30 = _mm512_dpbf16_ps(c30, b3, w0); c31 = _mm512_dpbf16_ps(c31, b3, w1);

        b0 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int>(ap[4])));
        b1 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int>(ap[5])));
        b2 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int>(ap[6])));
        b3 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int>(ap[7])));
        c40 = _mm512_dpbf16_ps(c40, b0, w0); c41 = _mm512_dpbf16_ps(c41, b0, w1);
        c50 = _mm512_dpbf16_ps(c50, b1, w0); c51 = _mm512_dpbf16_ps(c51, b1, w1);
        c60 = _mm512_dpbf16_ps(c60, b2, w0); c61 = _mm512_dpbf16_ps(c61, b2, w1);
        c70 = _mm512_dpbf16_ps(c70, b3, w0); c71 = _mm512_dpbf16_ps(c71, b3, w1);

        b0 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int>(ap[8])));
        b1 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int>(ap[9])));
        b2 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int>(ap[10])));
        b3 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int>(ap[11])));
        c80 = _mm512_dpbf16_ps(c80, b0, w0); c81 = _mm512_dpbf16_ps(c81, b0, w1);
        c90 = _mm512_dpbf16_ps(c90, b1, w0); c91 = _mm512_dpbf16_ps(c91, b1, w1);
        cA0 = _mm512_dpbf16_ps(cA0, b2, w0); cA1 = _mm512_dpbf16_ps(cA1, b2, w1);
        cB0 = _mm512_dpbf16_ps(cB0, b3, w0); cB1 = _mm512_dpbf16_ps(cB1, b3, w1);
    }

    o0[0] = c00; o1[0] = c01; o0[1] = c10; o1[1] = c11;
    o0[2] = c20; o1[2] = c21; o0[3] = c30; o1[3] = c31;
    o0[4] = c40; o1[4] = c41; o0[5] = c50; o1[5] = c51;
    o0[6] = c60; o1[6] = c61; o0[7] = c70; o1[7] = c71;
    o0[8] = c80; o1[8] = c81; o0[9] = c90; o1[9] = c91;
    o0[10] = cA0; o1[10] = cA1; o0[11] = cB0; o1[11] = cB1;
}

template <int R>
__attribute__((noinline)) void kernel_rx32_full_k(const uint32_t *ap, const uint16_t *wp,
                                                  int k_pairs, __m512 o0[12], __m512 o1[12]) {
    __m512 c0[R], c1[R];
    for (int r = 0; r < R; ++r) {
        c0[r] = _mm512_setzero_ps();
        c1[r] = _mm512_setzero_ps();
    }
    for (int kp = 0; kp < k_pairs; ++kp, ap += kPackM, wp += 64) {
        const __m512bh w0 = load_bf16_512(wp);
        const __m512bh w1 = load_bf16_512(wp + 32);
        for (int r = 0; r < R; ++r) {
            const __m512bh bv =
                reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int>(ap[r])));
            c0[r] = _mm512_dpbf16_ps(c0[r], bv, w0);
            c1[r] = _mm512_dpbf16_ps(c1[r], bv, w1);
        }
    }
    for (int r = 0; r < R; ++r) {
        o0[r] = c0[r];
        o1[r] = c1[r];
    }
}

inline void dispatch_rx32_full_k(const uint32_t *ap, const uint16_t *wp, int k_pairs, int rows,
                                 __m512 o0[12], __m512 o1[12]) {
    switch (rows) {
        case 12: kernel_12x32_full_k(ap, wp, k_pairs, o0, o1); break;
        case 11: kernel_rx32_full_k<11>(ap, wp, k_pairs, o0, o1); break;
        case 10: kernel_rx32_full_k<10>(ap, wp, k_pairs, o0, o1); break;
        case 9: kernel_rx32_full_k<9>(ap, wp, k_pairs, o0, o1); break;
        case 8: kernel_rx32_full_k<8>(ap, wp, k_pairs, o0, o1); break;
        case 7: kernel_rx32_full_k<7>(ap, wp, k_pairs, o0, o1); break;
        case 6: kernel_rx32_full_k<6>(ap, wp, k_pairs, o0, o1); break;
        case 5: kernel_rx32_full_k<5>(ap, wp, k_pairs, o0, o1); break;
        case 4: kernel_rx32_full_k<4>(ap, wp, k_pairs, o0, o1); break;
        case 3: kernel_rx32_full_k<3>(ap, wp, k_pairs, o0, o1); break;
        case 2: kernel_rx32_full_k<2>(ap, wp, k_pairs, o0, o1); break;
        case 1: kernel_rx32_full_k<1>(ap, wp, k_pairs, o0, o1); break;
        default: break;
    }
}

inline float dot_bf16_avx512(const uint16_t *a, const uint16_t *w, int k) {
    __m512 acc = _mm512_setzero_ps();
    int kk = 0;
    for (; kk + 32 <= k; kk += 32) {
        acc = _mm512_dpbf16_ps(acc, load_bf16_512(a + kk), load_bf16_512(w + kk));
    }
    float sum = _mm512_reduce_add_ps(acc);
    if (kk < k) sum += dot_bf16_scalar_pairs(a + kk, w + kk, k - kk);
    return sum;
}

// Accurate (< 2 ULP FP32) 16-lane expf for x <= 0 (used by softmax and tanh-GELU).
// Clamps x < -87.33654f to 0.0f so 2^k stays in the normal IEEE-754 exponent range.
inline __m512 exp_neg_avx512(__m512 x) {
    const __m512 lo = _mm512_set1_ps(-87.33654f);
    const __mmask16 live = _mm512_cmp_ps_mask(x, lo, _CMP_GE_OQ);
    const __m512 xc = _mm512_max_ps(x, lo);
    const __m512 inv_ln2 = _mm512_set1_ps(1.44269504088896341f);
    const __m512 k = _mm512_roundscale_ps(_mm512_mul_ps(xc, inv_ln2),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    // Cody-Waite split of ln(2)
    const __m512 ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo = _mm512_set1_ps(1.428606765330187045e-6f);
    __m512 r = _mm512_fnmadd_ps(k, ln2_hi, xc);
    r = _mm512_fnmadd_ps(k, ln2_lo, r);

    __m512 p = _mm512_set1_ps(0.0013888889f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.0083333338f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.0416666679f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.1666666716f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));

    const __m512i ki = _mm512_cvtps_epi32(k);
    const __m512 pow2k =
        _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23));
    return _mm512_maskz_mul_ps(live, p, pow2k);
}

#endif // HM_OCR_HAS_AVX512BF16

} // namespace

void f32_to_bf16_vec(const float *src, uint16_t *dst, size_t n) {
    size_t i = 0;
#if HM_OCR_HAS_AVX512BF16
    for (; i + 16 <= n; i += 16) {
        const __m512 v = _mm512_loadu_ps(src + i);
        const __m256bh b = _mm512_cvtneps_pbh(v);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), reinterpret_cast<__m256i>(b));
    }
#endif
    for (; i < n; ++i) dst[i] = f32_to_bf16(src[i]);
}

void bf16_to_f32_vec(const uint16_t *src, float *dst, size_t n) {
    size_t i = 0;
#if HM_OCR_HAS_AVX512BF16
    for (; i + 16 <= n; i += 16) {
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i));
        const __m512i u = _mm512_slli_epi32(_mm512_cvtepu16_epi32(b), 16);
        _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(u));
    }
#endif
    for (; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
}

size_t packed_bf16_elems_n32k2(int n, int k) {
    const size_t n_pad = static_cast<size_t>((n + kPackN - 1) / kPackN) * static_cast<size_t>(kPackN);
    const size_t k_pad = static_cast<size_t>((k + 1) / 2) * 2u;
    return n_pad * k_pad;
}

size_t packed_a_u32_elems_m12k2(int m, int k) {
    const size_t strips = static_cast<size_t>((m + kPackM - 1) / kPackM);
    const size_t k_pairs = static_cast<size_t>((k + 1) / 2);
    return strips * k_pairs * static_cast<size_t>(kPackM);
}

void pack_bf16_n32k2(const uint16_t *w, uint16_t *dst, int n, int k) {
    if (n <= 0 || k <= 0) return;
    const int n_tiles = (n + kPackN - 1) / kPackN;
    const int k_pairs = (k + 1) / 2;
    uint16_t *out = dst;
    for (int nt = 0; nt < n_tiles; ++nt) {
        const int n0 = nt * kPackN;
        for (int kp = 0; kp < k_pairs; ++kp) {
            const int g0 = kp * 2;
            const int g1 = g0 + 1;
            for (int sub = 0; sub < 2; ++sub) {
                const int col_base = n0 + sub * 16;
                for (int lane = 0; lane < 16; ++lane) {
                    const int col = col_base + lane;
                    if (col < n) {
                        const uint16_t *row = w + static_cast<size_t>(col) * static_cast<size_t>(k);
                        out[lane * 2 + 0] = row[g0];
                        out[lane * 2 + 1] = (g1 < k) ? row[g1] : 0u;
                    } else {
                        out[lane * 2 + 0] = 0u;
                        out[lane * 2 + 1] = 0u;
                    }
                }
                out += 32;
            }
        }
    }
}

void pack_a_m12k2_bf16(const uint16_t *a, uint32_t *dst, int m, int k) {
    if (m <= 0 || k <= 0) return;
    const int strips = (m + kPackM - 1) / kPackM;
    const int k_pairs = (k + 1) / 2;
    const bool odd_k = (k & 1) != 0;
    const int full_pairs = odd_k ? (k_pairs - 1) : k_pairs;

    for (int s = 0; s < strips; ++s) {
        const int m0 = s * kPackM;
        const int rows = std::min(kPackM, m - m0);
        uint32_t *out = dst + static_cast<size_t>(s) * static_cast<size_t>(k_pairs) *
                                  static_cast<size_t>(kPackM);
        for (int kp = 0; kp < full_pairs; ++kp) {
            uint32_t *cell = out + static_cast<size_t>(kp) * static_cast<size_t>(kPackM);
            const int off = kp * 2;
            for (int r = 0; r < rows; ++r) {
                uint32_t u = 0;
                std::memcpy(&u, a + static_cast<size_t>(m0 + r) * static_cast<size_t>(k) + off, 4);
                cell[r] = u;
            }
            for (int r = rows; r < kPackM; ++r) cell[r] = 0u;
        }
        if (odd_k) {
            uint32_t *cell = out + static_cast<size_t>(full_pairs) * static_cast<size_t>(kPackM);
            const int off = full_pairs * 2;
            for (int r = 0; r < rows; ++r) {
                cell[r] = static_cast<uint32_t>(
                    a[static_cast<size_t>(m0 + r) * static_cast<size_t>(k) + off]);
            }
            for (int r = rows; r < kPackM; ++r) cell[r] = 0u;
        }
    }
}

void matmul_bf16_packed_n32(const uint32_t *ap, const uint16_t *wp, const uint16_t *bias_bf16,
                            float *c, int m, int n, int k, int threads) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    const int n_tiles = (n + kPackN - 1) / kPackN;
    const int k_pairs = (k + 1) / 2;
    const int strips = (m + kPackM - 1) / kPackM;
    const size_t w_tile_stride = static_cast<size_t>(kPackN) * static_cast<size_t>(k_pairs) * 2u;
    const size_t a_strip_stride = static_cast<size_t>(k_pairs) * static_cast<size_t>(kPackM);

    parallel_for_range(n_tiles, threads, [&](int t_lo, int t_hi) {
        for (int tile = t_lo; tile < t_hi; ++tile) {
            const int n0 = tile * kPackN;
            const int rem_n = n - n0;
            const uint16_t *w_tile = wp + static_cast<size_t>(tile) * w_tile_stride;

#if HM_OCR_HAS_AVX512BF16
            const __mmask16 mask0 = sub_mask16(rem_n, 0);
            const __mmask16 mask1 = sub_mask16(rem_n, 16);
            const __m512 bias0 = load_bias16(bias_bf16, n0, mask0);
            const __m512 bias1 = load_bias16(bias_bf16, n0 + 16, mask1);
            alignas(64) __m512 o0[kPackM];
            alignas(64) __m512 o1[kPackM];

            for (int s = 0; s < strips; ++s) {
                const int m0 = s * kPackM;
                const int rows = std::min(kPackM, m - m0);
                const uint32_t *ap_strip = ap + static_cast<size_t>(s) * a_strip_stride;
                dispatch_rx32_full_k(ap_strip, w_tile, k_pairs, rows, o0, o1);
                for (int r = 0; r < rows; ++r) {
                    float *dst = c + static_cast<size_t>(m0 + r) * static_cast<size_t>(n) + n0;
                    _mm512_mask_storeu_ps(dst, mask0, _mm512_add_ps(o0[r], bias0));
                    if (mask1) {
                        _mm512_mask_storeu_ps(dst + 16, mask1, _mm512_add_ps(o1[r], bias1));
                    }
                }
            }
#else
            const int cols = std::min(kPackN, rem_n);
            for (int s = 0; s < strips; ++s) {
                const int m0 = s * kPackM;
                const int rows = std::min(kPackM, m - m0);
                const uint32_t *ap_strip = ap + static_cast<size_t>(s) * a_strip_stride;
                float acc[kPackM][kPackN] = {};
                for (int kp = 0; kp < k_pairs; ++kp) {
                    const uint32_t *ac = ap_strip + static_cast<size_t>(kp) * kPackM;
                    const uint16_t *wc = w_tile + static_cast<size_t>(kp) * 64u;
                    for (int r = 0; r < rows; ++r) {
                        const uint16_t a0 = static_cast<uint16_t>(ac[r] & 0xffffu);
                        const uint16_t a1 = static_cast<uint16_t>(ac[r] >> 16);
                        const float fa0 = bf16_to_f32(a0);
                        const float fa1 = bf16_to_f32(a1);
                        for (int col = 0; col < cols; ++col) {
                            const int sub = col / 16;
                            const int lane = col % 16;
                            const uint16_t *wl = wc + sub * 32 + lane * 2;
                            acc[r][col] += fa0 * bf16_to_f32(wl[0]) + fa1 * bf16_to_f32(wl[1]);
                        }
                    }
                }
                for (int r = 0; r < rows; ++r) {
                    float *dst = c + static_cast<size_t>(m0 + r) * static_cast<size_t>(n) + n0;
                    for (int col = 0; col < cols; ++col) {
                        const float b = bias_bf16 ? bf16_to_f32(bias_bf16[n0 + col]) : 0.0f;
                        dst[col] = acc[r][col] + b;
                    }
                }
            }
#endif
        }
    });
}

void matmul_bf16_packed(const uint16_t *a, const uint16_t *wp, const uint16_t *bias_bf16, float *c,
                        int m, int n, int k, int threads) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    std::vector<uint32_t> ap(packed_a_u32_elems_m12k2(m, k));
    pack_a_m12k2_bf16(a, ap.data(), m, k);
    matmul_bf16_packed_n32(ap.data(), wp, bias_bf16, c, m, n, k, threads);
}

void matmul_bf16_direct(const uint16_t *a, const uint16_t *w, const uint16_t *bias_bf16, float *c,
                        int m, int n, int k, int threads) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    parallel_for_range(n, threads, [&](int n_lo, int n_hi) {
        for (int j = n_lo; j < n_hi; ++j) {
            const uint16_t *wrow = w + static_cast<size_t>(j) * static_cast<size_t>(k);
            const float b = bias_bf16 ? bf16_to_f32(bias_bf16[j]) : 0.0f;
            for (int i = 0; i < m; ++i) {
                const uint16_t *arow = a + static_cast<size_t>(i) * static_cast<size_t>(k);
#if HM_OCR_HAS_AVX512BF16
                const float dot = dot_bf16_avx512(arow, wrow, k);
#else
                const float dot = dot_bf16_scalar_pairs(arow, wrow, k);
#endif
                c[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(j)] =
                    dot + b;
            }
        }
    });
}

void matmul_bf16_ref(const uint16_t *a, const uint16_t *w, const uint16_t *bias_bf16, float *c,
                     int m, int n, int k) {
    for (int i = 0; i < m; ++i) {
        const uint16_t *arow = a + static_cast<size_t>(i) * static_cast<size_t>(k);
        for (int j = 0; j < n; ++j) {
            const uint16_t *wrow = w + static_cast<size_t>(j) * static_cast<size_t>(k);
            float sum = 0.0f;
            for (int kk = 0; kk < k; ++kk) {
                sum += bf16_to_f32(arow[kk]) * bf16_to_f32(wrow[kk]);
            }
            if (bias_bf16) sum += bf16_to_f32(bias_bf16[j]);
            c[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(j)] = sum;
        }
    }
}

void layernorm_f32(const float *x, const uint16_t *w_bf16, const uint16_t *b_bf16, float *y,
                   int dim, float eps) {
    if (dim <= 0) return;
    double mean_acc = 0.0;
    for (int i = 0; i < dim; ++i) mean_acc += static_cast<double>(x[i]);
    const float mean = static_cast<float>(mean_acc / static_cast<double>(dim));

    double var_acc = 0.0;
    for (int i = 0; i < dim; ++i) {
        const double d = static_cast<double>(x[i] - mean);
        var_acc += d * d;
    }
    const float inv_std =
        1.0f / std::sqrt(static_cast<float>(var_acc / static_cast<double>(dim)) + eps);

    for (int i = 0; i < dim; ++i) {
        const float norm = (x[i] - mean) * inv_std;
        const float w = w_bf16 ? bf16_to_f32(w_bf16[i]) : 1.0f;
        const float b = b_bf16 ? bf16_to_f32(b_bf16[i]) : 0.0f;
        y[i] = norm * w + b;
    }
}

void rmsnorm_f32(const float *x, const uint16_t *w_bf16, float *y, int dim, float eps) {
    if (dim <= 0) return;
    double ms_acc = 0.0;
    for (int i = 0; i < dim; ++i) {
        const double v = static_cast<double>(x[i]);
        ms_acc += v * v;
    }
    const float inv_rms =
        1.0f / std::sqrt(static_cast<float>(ms_acc / static_cast<double>(dim)) + eps);
    for (int i = 0; i < dim; ++i) {
        const float w = w_bf16 ? bf16_to_f32(w_bf16[i]) : 1.0f;
        y[i] = x[i] * inv_rms * w;
    }
}

void gelu_pytorch_tanh_to_bf16_vec(const float *src, uint16_t *dst, size_t n) {
    size_t i = 0;
#if HM_OCR_HAS_AVX512BF16
    const __m512 c_s2p = _mm512_set1_ps(0.7978845608028654f);
    const __m512 c_044 = _mm512_set1_ps(0.044715f);
    const __m512 c_one = _mm512_set1_ps(1.0f);
    const __m512 c_zero = _mm512_setzero_ps();
    const __m512 c_neg2 = _mm512_set1_ps(-2.0f);
    const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);

    // Exact cancellation-free identity: 0.5 * x * (1 + tanh(z)) == x * sigmoid(2z)
    //   z >= 0: x / (1 + exp(-2|z|))
    //   z <  0: (x * exp(-2|z|)) / (1 + exp(-2|z|))
    // For 2|z| > 18.022f, FP32 tanh(z) saturates to +/-1.0f; zeroing e there matches
    // PyTorch FP32 saturation and avoids subnormal microcode assists on large negative inputs.
    const __m512 c_sat = _mm512_set1_ps(-18.022f);
    for (; i + 16 <= n; i += 16) {
        const __m512 x = _mm512_loadu_ps(src + i);
        const __m512 x2 = _mm512_mul_ps(x, x);
        const __m512 x3 = _mm512_mul_ps(x2, x);
        const __m512 z = _mm512_mul_ps(c_s2p, _mm512_fmadd_ps(c_044, x3, x));
        const __m512 az = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(z), abs_mask));
        const __m512 arg = _mm512_mul_ps(c_neg2, az);
        const __mmask16 active = _mm512_cmp_ps_mask(arg, c_sat, _CMP_GE_OQ);
        const __m512 e = _mm512_maskz_mov_ps(active, exp_neg_avx512(arg));
        const __mmask16 is_neg = _mm512_cmp_ps_mask(z, c_zero, _CMP_LT_OQ);
        const __m512 num = _mm512_mask_mul_ps(x, is_neg, x, e);
        const __m512 y = _mm512_div_ps(num, _mm512_add_ps(c_one, e));
        const __m256bh b = _mm512_cvtneps_pbh(y);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), reinterpret_cast<__m256i>(b));
    }
#endif
    for (; i < n; ++i) dst[i] = f32_to_bf16(gelu_pytorch_tanh(src[i]));
}

bool softmax_inplace_f32(float *x, size_t n) {
    if (n == 0) return false;
#if HM_OCR_HAS_AVX512BF16
    if (n >= 16) {
        const __m512i exp_mask = _mm512_set1_epi32(0x7f800000);
        __m512 vmax = _mm512_loadu_ps(x);
        // Check finiteness: (bits & 0x7f800000) == 0x7f800000 detects both NaN and +/-Inf.
        if (_mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(vmax), exp_mask),
                                    exp_mask) != 0) {
            return false;
        }
        size_t i = 16;
        for (; i + 16 <= n; i += 16) {
            const __m512 v = _mm512_loadu_ps(x + i);
            if (_mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(v), exp_mask),
                                        exp_mask) != 0) {
                return false;
            }
            vmax = _mm512_max_ps(vmax, v);
        }
        float maxv = _mm512_reduce_max_ps(vmax);
        for (; i < n; ++i) {
            if (!std::isfinite(x[i])) return false;
            if (x[i] > maxv) maxv = x[i];
        }
        const __m512 vmax_b = _mm512_set1_ps(maxv);
        __m512 vsum = _mm512_setzero_ps();
        i = 0;
        for (; i + 16 <= n; i += 16) {
            const __m512 e = exp_neg_avx512(_mm512_sub_ps(_mm512_loadu_ps(x + i), vmax_b));
            _mm512_storeu_ps(x + i, e);
            vsum = _mm512_add_ps(vsum, e);
        }
        double sum = static_cast<double>(_mm512_reduce_add_ps(vsum));
        for (; i < n; ++i) {
            const float e = std::exp(x[i] - maxv);
            x[i] = e;
            sum += static_cast<double>(e);
        }
        if (!std::isfinite(sum) || sum <= 0.0) return false;
        const float inv = static_cast<float>(1.0 / sum);
        const __m512 vinv = _mm512_set1_ps(inv);
        i = 0;
        for (; i + 16 <= n; i += 16) {
            _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), vinv));
        }
        for (; i < n; ++i) x[i] *= inv;
        return true;
    }
#endif
    float maxv = x[0];
    if (!std::isfinite(maxv)) return false;
    for (size_t i = 1; i < n; ++i) {
        if (!std::isfinite(x[i])) return false;
        if (x[i] > maxv) maxv = x[i];
    }
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float e = std::exp(x[i] - maxv);
        x[i] = e;
        sum += static_cast<double>(e);
    }
    if (!std::isfinite(sum) || sum <= 0.0) return false;
    const float inv = static_cast<float>(1.0 / sum);
    for (size_t i = 0; i < n; ++i) x[i] *= inv;
    return true;
}

bool attn_bidirectional_head_f32(const float *q, const float *k, const float *v, float *out,
                                 float *scores, uint32_t seq_len, uint32_t hd_pad, float scale) {
    if (seq_len == 0 || hd_pad == 0) return false;
#if HM_OCR_HAS_AVX512BF16
    if (hd_pad == 80u) {
        // Fast path for SigLIP head_dim=72 (padded to 5 ZMMs = 80 floats, zero-padded tail).
        for (uint32_t qi = 0; qi < seq_len; ++qi) {
            const float *qr = q + static_cast<size_t>(qi) * 80u;
            const __m512 q0 = _mm512_loadu_ps(qr + 0);
            const __m512 q1 = _mm512_loadu_ps(qr + 16);
            const __m512 q2 = _mm512_loadu_ps(qr + 32);
            const __m512 q3 = _mm512_loadu_ps(qr + 48);
            const __m512 q4 = _mm512_loadu_ps(qr + 64);

            uint32_t ki = 0;
            for (; ki + 4 <= seq_len; ki += 4) {
                const float *kr0 = k + static_cast<size_t>(ki + 0) * 80u;
                const float *kr1 = k + static_cast<size_t>(ki + 1) * 80u;
                const float *kr2 = k + static_cast<size_t>(ki + 2) * 80u;
                const float *kr3 = k + static_cast<size_t>(ki + 3) * 80u;

                __m512 a0 = _mm512_mul_ps(q0, _mm512_loadu_ps(kr0 + 0));
                __m512 a1 = _mm512_mul_ps(q0, _mm512_loadu_ps(kr1 + 0));
                __m512 a2 = _mm512_mul_ps(q0, _mm512_loadu_ps(kr2 + 0));
                __m512 a3 = _mm512_mul_ps(q0, _mm512_loadu_ps(kr3 + 0));

                a0 = _mm512_fmadd_ps(q1, _mm512_loadu_ps(kr0 + 16), a0);
                a1 = _mm512_fmadd_ps(q1, _mm512_loadu_ps(kr1 + 16), a1);
                a2 = _mm512_fmadd_ps(q1, _mm512_loadu_ps(kr2 + 16), a2);
                a3 = _mm512_fmadd_ps(q1, _mm512_loadu_ps(kr3 + 16), a3);

                a0 = _mm512_fmadd_ps(q2, _mm512_loadu_ps(kr0 + 32), a0);
                a1 = _mm512_fmadd_ps(q2, _mm512_loadu_ps(kr1 + 32), a1);
                a2 = _mm512_fmadd_ps(q2, _mm512_loadu_ps(kr2 + 32), a2);
                a3 = _mm512_fmadd_ps(q2, _mm512_loadu_ps(kr3 + 32), a3);

                a0 = _mm512_fmadd_ps(q3, _mm512_loadu_ps(kr0 + 48), a0);
                a1 = _mm512_fmadd_ps(q3, _mm512_loadu_ps(kr1 + 48), a1);
                a2 = _mm512_fmadd_ps(q3, _mm512_loadu_ps(kr2 + 48), a2);
                a3 = _mm512_fmadd_ps(q3, _mm512_loadu_ps(kr3 + 48), a3);

                a0 = _mm512_fmadd_ps(q4, _mm512_loadu_ps(kr0 + 64), a0);
                a1 = _mm512_fmadd_ps(q4, _mm512_loadu_ps(kr1 + 64), a1);
                a2 = _mm512_fmadd_ps(q4, _mm512_loadu_ps(kr2 + 64), a2);
                a3 = _mm512_fmadd_ps(q4, _mm512_loadu_ps(kr3 + 64), a3);

                scores[ki + 0] = _mm512_reduce_add_ps(a0) * scale;
                scores[ki + 1] = _mm512_reduce_add_ps(a1) * scale;
                scores[ki + 2] = _mm512_reduce_add_ps(a2) * scale;
                scores[ki + 3] = _mm512_reduce_add_ps(a3) * scale;
            }
            for (; ki < seq_len; ++ki) {
                const float *kr = k + static_cast<size_t>(ki) * 80u;
                __m512 a = _mm512_mul_ps(q0, _mm512_loadu_ps(kr + 0));
                a = _mm512_fmadd_ps(q1, _mm512_loadu_ps(kr + 16), a);
                a = _mm512_fmadd_ps(q2, _mm512_loadu_ps(kr + 32), a);
                a = _mm512_fmadd_ps(q3, _mm512_loadu_ps(kr + 48), a);
                a = _mm512_fmadd_ps(q4, _mm512_loadu_ps(kr + 64), a);
                scores[ki] = _mm512_reduce_add_ps(a) * scale;
            }

            if (!softmax_inplace_f32(scores, seq_len)) return false;

            __m512 o0a = _mm512_setzero_ps(), o0b = _mm512_setzero_ps();
            __m512 o1a = _mm512_setzero_ps(), o1b = _mm512_setzero_ps();
            __m512 o2a = _mm512_setzero_ps(), o2b = _mm512_setzero_ps();
            __m512 o3a = _mm512_setzero_ps(), o3b = _mm512_setzero_ps();
            __m512 o4a = _mm512_setzero_ps(), o4b = _mm512_setzero_ps();
            ki = 0;
            for (; ki + 2 <= seq_len; ki += 2) {
                const __m512 wa = _mm512_set1_ps(scores[ki]);
                const __m512 wb = _mm512_set1_ps(scores[ki + 1]);
                const float *va = v + static_cast<size_t>(ki) * 80u;
                const float *vb = v + static_cast<size_t>(ki + 1) * 80u;
                o0a = _mm512_fmadd_ps(wa, _mm512_loadu_ps(va + 0), o0a);
                o0b = _mm512_fmadd_ps(wb, _mm512_loadu_ps(vb + 0), o0b);
                o1a = _mm512_fmadd_ps(wa, _mm512_loadu_ps(va + 16), o1a);
                o1b = _mm512_fmadd_ps(wb, _mm512_loadu_ps(vb + 16), o1b);
                o2a = _mm512_fmadd_ps(wa, _mm512_loadu_ps(va + 32), o2a);
                o2b = _mm512_fmadd_ps(wb, _mm512_loadu_ps(vb + 32), o2b);
                o3a = _mm512_fmadd_ps(wa, _mm512_loadu_ps(va + 48), o3a);
                o3b = _mm512_fmadd_ps(wb, _mm512_loadu_ps(vb + 48), o3b);
                o4a = _mm512_fmadd_ps(wa, _mm512_loadu_ps(va + 64), o4a);
                o4b = _mm512_fmadd_ps(wb, _mm512_loadu_ps(vb + 64), o4b);
            }
            if (ki < seq_len) {
                const __m512 wa = _mm512_set1_ps(scores[ki]);
                const float *va = v + static_cast<size_t>(ki) * 80u;
                o0a = _mm512_fmadd_ps(wa, _mm512_loadu_ps(va + 0), o0a);
                o1a = _mm512_fmadd_ps(wa, _mm512_loadu_ps(va + 16), o1a);
                o2a = _mm512_fmadd_ps(wa, _mm512_loadu_ps(va + 32), o2a);
                o3a = _mm512_fmadd_ps(wa, _mm512_loadu_ps(va + 48), o3a);
                o4a = _mm512_fmadd_ps(wa, _mm512_loadu_ps(va + 64), o4a);
            }
            float *dst = out + static_cast<size_t>(qi) * 80u;
            _mm512_storeu_ps(dst + 0, _mm512_add_ps(o0a, o0b));
            _mm512_storeu_ps(dst + 16, _mm512_add_ps(o1a, o1b));
            _mm512_storeu_ps(dst + 32, _mm512_add_ps(o2a, o2b));
            _mm512_storeu_ps(dst + 48, _mm512_add_ps(o3a, o3b));
            _mm512_storeu_ps(dst + 64, _mm512_add_ps(o4a, o4b));
        }
        return true;
    }

    for (uint32_t qi = 0; qi < seq_len; ++qi) {
        const float *qr = q + static_cast<size_t>(qi) * hd_pad;
        for (uint32_t ki = 0; ki < seq_len; ++ki) {
            const float *kr = k + static_cast<size_t>(ki) * hd_pad;
            __m512 acc = _mm512_setzero_ps();
            uint32_t d = 0;
            for (; d + 16 <= hd_pad; d += 16) {
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(qr + d), _mm512_loadu_ps(kr + d), acc);
            }
            float dot = _mm512_reduce_add_ps(acc);
            for (; d < hd_pad; ++d) dot += qr[d] * kr[d];
            scores[ki] = dot * scale;
        }
        if (!softmax_inplace_f32(scores, seq_len)) return false;
        float *dst = out + static_cast<size_t>(qi) * hd_pad;
        std::fill_n(dst, hd_pad, 0.0f);
        for (uint32_t ki = 0; ki < seq_len; ++ki) {
            const __m512 wv = _mm512_set1_ps(scores[ki]);
            const float *vr = v + static_cast<size_t>(ki) * hd_pad;
            uint32_t d = 0;
            for (; d + 16 <= hd_pad; d += 16) {
                _mm512_storeu_ps(dst + d,
                                 _mm512_fmadd_ps(wv, _mm512_loadu_ps(vr + d),
                                                 _mm512_loadu_ps(dst + d)));
            }
            for (; d < hd_pad; ++d) dst[d] += scores[ki] * vr[d];
        }
    }
    return true;
#else
    for (uint32_t qi = 0; qi < seq_len; ++qi) {
        const float *qr = q + static_cast<size_t>(qi) * hd_pad;
        for (uint32_t ki = 0; ki < seq_len; ++ki) {
            const float *kr = k + static_cast<size_t>(ki) * hd_pad;
            float dot = 0.0f;
            for (uint32_t d = 0; d < hd_pad; ++d) dot += qr[d] * kr[d];
            scores[ki] = dot * scale;
        }
        if (!softmax_inplace_f32(scores, seq_len)) return false;
        float *dst = out + static_cast<size_t>(qi) * hd_pad;
        std::fill_n(dst, hd_pad, 0.0f);
        for (uint32_t ki = 0; ki < seq_len; ++ki) {
            const float w = scores[ki];
            const float *vr = v + static_cast<size_t>(ki) * hd_pad;
            for (uint32_t d = 0; d < hd_pad; ++d) dst[d] += w * vr[d];
        }
    }
    return true;
#endif
}

float dot_f32_bf16_vec(const float *q, const uint16_t *k_bf16, uint32_t dim) {
    uint32_t d = 0;
    float sum = 0.0f;
#if HM_OCR_HAS_AVX512BF16
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (; d + 32 <= dim; d += 32) {
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(k_bf16 + d));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(k_bf16 + d + 16));
        const __m512 k0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b0), 16));
        const __m512 k1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b1), 16));
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + d), k0, acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(q + d + 16), k1, acc1);
    }
    for (; d + 16 <= dim; d += 16) {
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(k_bf16 + d));
        const __m512 k0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b0), 16));
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + d), k0, acc0);
    }
    sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
#endif
    for (; d < dim; ++d) sum += q[d] * bf16_to_f32(k_bf16[d]);
    return sum;
}

void axpy_f32_bf16_vec(float *o, float w, const uint16_t *v_bf16, uint32_t dim) {
    uint32_t d = 0;
#if HM_OCR_HAS_AVX512BF16
    const __m512 wv = _mm512_set1_ps(w);
    for (; d + 16 <= dim; d += 16) {
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(v_bf16 + d));
        const __m512 vf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b), 16));
        _mm512_storeu_ps(o + d, _mm512_fmadd_ps(wv, vf, _mm512_loadu_ps(o + d)));
    }
#endif
    for (; d < dim; ++d) o[d] += w * bf16_to_f32(v_bf16[d]);
}

} // namespace hm::ocr::kernels
