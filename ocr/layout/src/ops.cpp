#include "ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>

#if defined(__AVX512F__) && defined(__FMA__)
#include <immintrin.h>
#define HM_LAYOUT_AVX512 1
#else
#define HM_LAYOUT_AVX512 0
#endif

namespace hm::layout::ops {

ExecPool::ExecPool(uint32_t threads) : threads_(threads == 0 ? 1u : threads) {}

void ExecPool::parallel_for(
    size_t count,
    const std::function<void(size_t tid, size_t begin, size_t end)> &fn) const {
    if (count == 0) return;
    if (threads_ <= 1 || count == 1) {
        fn(0, 0, count);
        return;
    }
    const size_t nworkers = std::min(static_cast<size_t>(threads_), count);
    std::vector<std::jthread> workers;
    workers.reserve(nworkers - 1u);
    const size_t base = count / nworkers;
    const size_t rem = count % nworkers;
    size_t cur = 0;
    for (size_t t = 0; t < nworkers; ++t) {
        const size_t len = base + (t < rem ? 1u : 0u);
        const size_t beg = cur;
        const size_t end = cur + len;
        cur = end;
        if (t + 1u == nworkers) {
            fn(t, beg, end);
        } else {
            workers.emplace_back([&, t, beg, end]() { fn(t, beg, end); });
        }
    }
    for (auto &w : workers) w.join();
}

void apply_activation_inplace(float *data, size_t n, Act act) noexcept {
    switch (act) {
        case Act::None:
            return;
        case Act::ReLU: {
            size_t i = 0;
#if HM_LAYOUT_AVX512
            const __m512 zero = _mm512_setzero_ps();
            for (; i + 16u <= n; i += 16u) {
                __m512 v = _mm512_loadu_ps(data + i);
                _mm512_storeu_ps(data + i, _mm512_max_ps(v, zero));
            }
#endif
            for (; i < n; ++i) {
                if (data[i] < 0.0f) data[i] = 0.0f;
            }
            return;
        }
        case Act::SiLU:
            for (size_t i = 0; i < n; ++i) data[i] = silu_f32(data[i]);
            return;
        case Act::GELU:
            for (size_t i = 0; i < n; ++i) data[i] = gelu_exact_f32(data[i]);
            return;
    }
}

namespace {

#if HM_LAYOUT_AVX512
// 6x32 FP32 microkernel: 12 accumulators + 2 B loads + 1 A broadcast = 15/32 ZMMs (zero spills).
inline void microkernel_6x32_avx512(const float *a,
                                    size_t lda,
                                    const float *b,
                                    size_t ldb,
                                    float *c,
                                    size_t ldc,
                                    size_t k,
                                    const float *row_bias) noexcept {
    __m512 c00 = row_bias ? _mm512_set1_ps(row_bias[0]) : _mm512_setzero_ps();
    __m512 c01 = c00;
    __m512 c10 = row_bias ? _mm512_set1_ps(row_bias[1]) : _mm512_setzero_ps();
    __m512 c11 = c10;
    __m512 c20 = row_bias ? _mm512_set1_ps(row_bias[2]) : _mm512_setzero_ps();
    __m512 c21 = c20;
    __m512 c30 = row_bias ? _mm512_set1_ps(row_bias[3]) : _mm512_setzero_ps();
    __m512 c31 = c30;
    __m512 c40 = row_bias ? _mm512_set1_ps(row_bias[4]) : _mm512_setzero_ps();
    __m512 c41 = c40;
    __m512 c50 = row_bias ? _mm512_set1_ps(row_bias[5]) : _mm512_setzero_ps();
    __m512 c51 = c50;

    const float *a0 = a + 0u * lda;
    const float *a1 = a + 1u * lda;
    const float *a2 = a + 2u * lda;
    const float *a3 = a + 3u * lda;
    const float *a4 = a + 4u * lda;
    const float *a5 = a + 5u * lda;

    for (size_t p = 0; p < k; ++p) {
        const float *bp = b + p * ldb;
        const __m512 b0 = _mm512_loadu_ps(bp);
        const __m512 b1 = _mm512_loadu_ps(bp + 16u);
        __m512 av;
        av = _mm512_set1_ps(a0[p]);
        c00 = _mm512_fmadd_ps(av, b0, c00);
        c01 = _mm512_fmadd_ps(av, b1, c01);
        av = _mm512_set1_ps(a1[p]);
        c10 = _mm512_fmadd_ps(av, b0, c10);
        c11 = _mm512_fmadd_ps(av, b1, c11);
        av = _mm512_set1_ps(a2[p]);
        c20 = _mm512_fmadd_ps(av, b0, c20);
        c21 = _mm512_fmadd_ps(av, b1, c21);
        av = _mm512_set1_ps(a3[p]);
        c30 = _mm512_fmadd_ps(av, b0, c30);
        c31 = _mm512_fmadd_ps(av, b1, c31);
        av = _mm512_set1_ps(a4[p]);
        c40 = _mm512_fmadd_ps(av, b0, c40);
        c41 = _mm512_fmadd_ps(av, b1, c41);
        av = _mm512_set1_ps(a5[p]);
        c50 = _mm512_fmadd_ps(av, b0, c50);
        c51 = _mm512_fmadd_ps(av, b1, c51);
    }

    _mm512_storeu_ps(c + 0u * ldc, c00);
    _mm512_storeu_ps(c + 0u * ldc + 16u, c01);
    _mm512_storeu_ps(c + 1u * ldc, c10);
    _mm512_storeu_ps(c + 1u * ldc + 16u, c11);
    _mm512_storeu_ps(c + 2u * ldc, c20);
    _mm512_storeu_ps(c + 2u * ldc + 16u, c21);
    _mm512_storeu_ps(c + 3u * ldc, c30);
    _mm512_storeu_ps(c + 3u * ldc + 16u, c31);
    _mm512_storeu_ps(c + 4u * ldc, c40);
    _mm512_storeu_ps(c + 4u * ldc + 16u, c41);
    _mm512_storeu_ps(c + 5u * ldc, c50);
    _mm512_storeu_ps(c + 5u * ldc + 16u, c51);
}

inline void microkernel_6x16_avx512(const float *a,
                                    size_t lda,
                                    const float *b,
                                    size_t ldb,
                                    float *c,
                                    size_t ldc,
                                    size_t k,
                                    const float *row_bias) noexcept {
    __m512 c0 = row_bias ? _mm512_set1_ps(row_bias[0]) : _mm512_setzero_ps();
    __m512 c1 = row_bias ? _mm512_set1_ps(row_bias[1]) : _mm512_setzero_ps();
    __m512 c2 = row_bias ? _mm512_set1_ps(row_bias[2]) : _mm512_setzero_ps();
    __m512 c3 = row_bias ? _mm512_set1_ps(row_bias[3]) : _mm512_setzero_ps();
    __m512 c4 = row_bias ? _mm512_set1_ps(row_bias[4]) : _mm512_setzero_ps();
    __m512 c5 = row_bias ? _mm512_set1_ps(row_bias[5]) : _mm512_setzero_ps();

    const float *a0 = a + 0u * lda;
    const float *a1 = a + 1u * lda;
    const float *a2 = a + 2u * lda;
    const float *a3 = a + 3u * lda;
    const float *a4 = a + 4u * lda;
    const float *a5 = a + 5u * lda;

    for (size_t p = 0; p < k; ++p) {
        const __m512 bv = _mm512_loadu_ps(b + p * ldb);
        c0 = _mm512_fmadd_ps(_mm512_set1_ps(a0[p]), bv, c0);
        c1 = _mm512_fmadd_ps(_mm512_set1_ps(a1[p]), bv, c1);
        c2 = _mm512_fmadd_ps(_mm512_set1_ps(a2[p]), bv, c2);
        c3 = _mm512_fmadd_ps(_mm512_set1_ps(a3[p]), bv, c3);
        c4 = _mm512_fmadd_ps(_mm512_set1_ps(a4[p]), bv, c4);
        c5 = _mm512_fmadd_ps(_mm512_set1_ps(a5[p]), bv, c5);
    }

    _mm512_storeu_ps(c + 0u * ldc, c0);
    _mm512_storeu_ps(c + 1u * ldc, c1);
    _mm512_storeu_ps(c + 2u * ldc, c2);
    _mm512_storeu_ps(c + 3u * ldc, c3);
    _mm512_storeu_ps(c + 4u * ldc, c4);
    _mm512_storeu_ps(c + 5u * ldc, c5);
}
#endif

void gemm_nn_f32_strided(const float *a,
                         size_t lda,
                         const float *b,
                         size_t ldb,
                         float *c,
                         size_t ldc,
                         size_t m,
                         size_t n,
                         size_t k,
                         const float *row_bias) noexcept {
    size_t i = 0;
#if HM_LAYOUT_AVX512
    for (; i + 6u <= m; i += 6u) {
        const float *rb = row_bias ? (row_bias + i) : nullptr;
        size_t j = 0;
        for (; j + 32u <= n; j += 32u) {
            microkernel_6x32_avx512(a + i * lda, lda, b + j, ldb, c + i * ldc + j, ldc, k, rb);
        }
        for (; j + 16u <= n; j += 16u) {
            microkernel_6x16_avx512(a + i * lda, lda, b + j, ldb, c + i * ldc + j, ldc, k, rb);
        }
        if (j < n) {
            const __mmask16 mask = static_cast<__mmask16>((1u << (n - j)) - 1u);
            for (size_t r = 0; r < 6u; ++r) {
                __m512 acc = rb ? _mm512_set1_ps(rb[r]) : _mm512_setzero_ps();
                const float *ar = a + (i + r) * lda;
                for (size_t p = 0; p < k; ++p) {
                    __m512 bv = _mm512_maskz_loadu_ps(mask, b + p * ldb + j);
                    acc = _mm512_fmadd_ps(_mm512_set1_ps(ar[p]), bv, acc);
                }
                _mm512_mask_storeu_ps(c + (i + r) * ldc + j, mask, acc);
            }
        }
    }
    for (; i < m; ++i) {
        const float bv0 = row_bias ? row_bias[i] : 0.0f;
        const float *ar = a + i * lda;
        float *cr = c + i * ldc;
        size_t j = 0;
        for (; j + 16u <= n; j += 16u) {
            __m512 acc = _mm512_set1_ps(bv0);
            for (size_t p = 0; p < k; ++p) {
                acc = _mm512_fmadd_ps(_mm512_set1_ps(ar[p]), _mm512_loadu_ps(b + p * ldb + j), acc);
            }
            _mm512_storeu_ps(cr + j, acc);
        }
        if (j < n) {
            const __mmask16 mask = static_cast<__mmask16>((1u << (n - j)) - 1u);
            __m512 acc = _mm512_set1_ps(bv0);
            for (size_t p = 0; p < k; ++p) {
                acc = _mm512_fmadd_ps(_mm512_set1_ps(ar[p]),
                                      _mm512_maskz_loadu_ps(mask, b + p * ldb + j), acc);
            }
            _mm512_mask_storeu_ps(cr + j, mask, acc);
        }
    }
#else
    for (; i < m; ++i) {
        const float bv0 = row_bias ? row_bias[i] : 0.0f;
        const float *ar = a + i * lda;
        float *cr = c + i * ldc;
        for (size_t j = 0; j < n; ++j) cr[j] = bv0;
        for (size_t p = 0; p < k; ++p) {
            const float av = ar[p];
            const float *bp = b + p * ldb;
            for (size_t j = 0; j < n; ++j) cr[j] += av * bp[j];
        }
    }
#endif
}

inline void compute_bn_affine(const BatchNormParams &bn,
                              size_t c,
                              std::vector<float> &scale,
                              std::vector<float> &shift) {
    scale.resize(c);
    shift.resize(c);
    for (size_t i = 0; i < c; ++i) {
        const float inv = 1.0f / std::sqrt(bn.running_var[i] + bn.eps);
        const float s = bn.weight[i] * inv;
        scale[i] = s;
        shift[i] = bn.bias[i] - bn.running_mean[i] * s;
    }
}

inline void apply_channel_affine_act(float *row, size_t n, float scale, float shift, Act act) noexcept {
    size_t i = 0;
#if HM_LAYOUT_AVX512
    const __m512 vs = _mm512_set1_ps(scale);
    const __m512 vb = _mm512_set1_ps(shift);
    const __m512 zero = _mm512_setzero_ps();
    if (act == Act::None) {
        for (; i + 16u <= n; i += 16u) {
            _mm512_storeu_ps(row + i, _mm512_fmadd_ps(_mm512_loadu_ps(row + i), vs, vb));
        }
    } else if (act == Act::ReLU) {
        for (; i + 16u <= n; i += 16u) {
            __m512 v = _mm512_fmadd_ps(_mm512_loadu_ps(row + i), vs, vb);
            _mm512_storeu_ps(row + i, _mm512_max_ps(v, zero));
        }
    }
#endif
    if (act == Act::None) {
        for (; i < n; ++i) row[i] = row[i] * scale + shift;
    } else if (act == Act::ReLU) {
        for (; i < n; ++i) {
            float v = row[i] * scale + shift;
            row[i] = v > 0.0f ? v : 0.0f;
        }
    } else if (act == Act::SiLU) {
        for (; i < n; ++i) row[i] = silu_f32(row[i] * scale + shift);
    } else if (act == Act::GELU) {
        for (; i < n; ++i) row[i] = gelu_exact_f32(row[i] * scale + shift);
    }
}

} // namespace

void gemm_nn_f32(const float *a,
                 const float *b,
                 float *c,
                 size_t m,
                 size_t n,
                 size_t k,
                 size_t ldc,
                 const float *row_bias) {
    gemm_nn_f32_strided(a, k, b, n, c, ldc, m, n, k, row_bias);
}

void linear_f32(const ExecPool &pool,
                const float *x,
                const float *w,
                const float *bias,
                float *y,
                size_t m,
                size_t k,
                size_t n,
                Act act) {
    if (m == 0 || n == 0) return;

    // Pack panels of W^T [K, 32] into L1-friendly tiles and run the 6x32 NN-GEMM microkernel.
    constexpr size_t kPanelN = 32u;
    const size_t n_panels = (n + kPanelN - 1u) / kPanelN;

    pool.parallel_for(n_panels, [&](size_t /*tid*/, size_t p_beg, size_t p_end) {
        std::vector<float> bpack(k * kPanelN);
        for (size_t p = p_beg; p < p_end; ++p) {
            const size_t j0 = p * kPanelN;
            const size_t jlen = std::min(kPanelN, n - j0);

            // Transpose W[j0..j0+jlen, 0..k) -> bpack[0..k, 0..jlen).
            for (size_t c = 0; c < jlen; ++c) {
                const float *wr = w + (j0 + c) * k;
                for (size_t kk = 0; kk < k; ++kk) {
                    bpack[kk * jlen + c] = wr[kk];
                }
            }

            gemm_nn_f32_strided(x, k, bpack.data(), jlen, y + j0, n, m, jlen, k, nullptr);

            if (bias || act != Act::None) {
                for (size_t i = 0; i < m; ++i) {
                    float *yr = y + i * n + j0;
                    if (bias) {
                        for (size_t c = 0; c < jlen; ++c) yr[c] += bias[j0 + c];
                    }
                    if (act != Act::None) apply_activation_inplace(yr, jlen, act);
                }
            }
        }
    });
}

void batch_norm_2d_inplace(const ExecPool &pool,
                           float *x,
                           size_t c,
                           size_t hw,
                           const BatchNormParams &bn,
                           Act act) {
    std::vector<float> scale, shift;
    compute_bn_affine(bn, c, scale, shift);
    pool.parallel_for(c, [&](size_t /*tid*/, size_t cb, size_t ce) {
        for (size_t ch = cb; ch < ce; ++ch) {
            apply_channel_affine_act(x + ch * hw, hw, scale[ch], shift[ch], act);
        }
    });
}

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
                float *y) {
    const size_t eff_kh = (kh - 1u) * dilation + 1u;
    const size_t eff_kw = (kw - 1u) * dilation + 1u;
    const size_t h_out = (h_in + 2u * pad - eff_kh) / stride + 1u;
    const size_t w_out = (w_in + 2u * pad - eff_kw) / stride + 1u;
    const size_t hw_out = h_out * w_out;
    const size_t hw_in = h_in * w_in;
    const size_t k_col = c_in * kh * kw;

    std::vector<float> bn_scale, bn_shift;
    if (bn) compute_bn_affine(*bn, c_out, bn_scale, bn_shift);

    // Zero-copy fast path for 1x1 stride=1 pad=0 convolutions.
    if (kh == 1u && kw == 1u && stride == 1u && pad == 0u) {
        constexpr size_t kRowBlock = 24u;
        const size_t n_blocks = (c_out + kRowBlock - 1u) / kRowBlock;
        pool.parallel_for(n_blocks, [&](size_t /*tid*/, size_t b_beg, size_t b_end) {
            for (size_t blk = b_beg; blk < b_end; ++blk) {
                const size_t co0 = blk * kRowBlock;
                const size_t co_len = std::min(kRowBlock, c_out - co0);
                gemm_nn_f32_strided(w + co0 * k_col, k_col,
                                    x, hw_in,
                                    y + co0 * hw_out, hw_out,
                                    co_len, hw_out, k_col,
                                    bias ? (bias + co0) : nullptr);
                if (bn) {
                    for (size_t r = 0; r < co_len; ++r) {
                        apply_channel_affine_act(y + (co0 + r) * hw_out, hw_out,
                                                 bn_scale[co0 + r], bn_shift[co0 + r], act);
                    }
                } else if (act != Act::None) {
                    for (size_t r = 0; r < co_len; ++r) {
                        apply_activation_inplace(y + (co0 + r) * hw_out, hw_out, act);
                    }
                }
            }
        });
        return;
    }

    // Tiled im2col over spatial strips: keeps per-thread scratch <= ~1.2 MiB (L2-friendly).
    constexpr size_t kSpatialTile = 128u;
    const size_t n_tiles = (hw_out + kSpatialTile - 1u) / kSpatialTile;

    pool.parallel_for(n_tiles, [&](size_t /*tid*/, size_t t_beg, size_t t_end) {
        std::vector<float> col(k_col * kSpatialTile);
        for (size_t tile = t_beg; tile < t_end; ++tile) {
            const size_t s0 = tile * kSpatialTile;
            const size_t slen = std::min(kSpatialTile, hw_out - s0);

            // Pack im2col for spatial positions [s0, s0 + slen).
            size_t col_row = 0;
            for (size_t ci = 0; ci < c_in; ++ci) {
                const float *x_ch = x + ci * hw_in;
                for (size_t ky = 0; ky < kh; ++ky) {
                    const ptrdiff_t ky_off = static_cast<ptrdiff_t>(ky * dilation) - static_cast<ptrdiff_t>(pad);
                    for (size_t kx = 0; kx < kw; ++kx) {
                        const ptrdiff_t kx_off = static_cast<ptrdiff_t>(kx * dilation) - static_cast<ptrdiff_t>(pad);
                        float *dst = col.data() + col_row * slen;
                        for (size_t idx = 0; idx < slen; ++idx) {
                            const size_t pos = s0 + idx;
                            const size_t oy = pos / w_out;
                            const size_t ox = pos % w_out;
                            const ptrdiff_t iy = static_cast<ptrdiff_t>(oy * stride) + ky_off;
                            const ptrdiff_t ix = static_cast<ptrdiff_t>(ox * stride) + kx_off;
                            if (iy >= 0 && iy < static_cast<ptrdiff_t>(h_in) &&
                                ix >= 0 && ix < static_cast<ptrdiff_t>(w_in)) {
                                dst[idx] = x_ch[static_cast<size_t>(iy) * w_in + static_cast<size_t>(ix)];
                            } else {
                                dst[idx] = 0.0f;
                            }
                        }
                        ++col_row;
                    }
                }
            }

            gemm_nn_f32_strided(w, k_col, col.data(), slen, y + s0, hw_out, c_out, slen, k_col, bias);

            if (bn) {
                for (size_t co = 0; co < c_out; ++co) {
                    apply_channel_affine_act(y + co * hw_out + s0, slen, bn_scale[co], bn_shift[co], act);
                }
            } else if (act != Act::None) {
                for (size_t co = 0; co < c_out; ++co) {
                    apply_activation_inplace(y + co * hw_out + s0, slen, act);
                }
            }
        }
    });
}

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
                          float *y) {
    const size_t h_out = (h_in + 2u * pad - kh) / stride + 1u;
    const size_t w_out = (w_in + 2u * pad - kw) / stride + 1u;
    const size_t hw_in = h_in * w_in;
    const size_t hw_out = h_out * w_out;
    const size_t k_area = kh * kw;

    std::vector<float> bn_scale, bn_shift;
    if (bn) compute_bn_affine(*bn, c, bn_scale, bn_shift);

    pool.parallel_for(c, [&](size_t /*tid*/, size_t cb, size_t ce) {
        for (size_t ch = cb; ch < ce; ++ch) {
            const float *x_ch = x + ch * hw_in;
            const float *w_ch = w + ch * k_area;
            float *y_ch = y + ch * hw_out;
            const float b0 = bias ? bias[ch] : 0.0f;

            for (size_t oy = 0; oy < h_out; ++oy) {
                const ptrdiff_t iy0 = static_cast<ptrdiff_t>(oy * stride) - static_cast<ptrdiff_t>(pad);
                float *y_row = y_ch + oy * w_out;
                for (size_t ox = 0; ox < w_out; ++ox) {
                    const ptrdiff_t ix0 = static_cast<ptrdiff_t>(ox * stride) - static_cast<ptrdiff_t>(pad);
                    float acc = b0;
                    for (size_t ky = 0; ky < kh; ++ky) {
                        const ptrdiff_t iy = iy0 + static_cast<ptrdiff_t>(ky);
                        if (iy < 0 || iy >= static_cast<ptrdiff_t>(h_in)) continue;
                        const float *x_row = x_ch + static_cast<size_t>(iy) * w_in;
                        const float *w_row = w_ch + ky * kw;
                        for (size_t kx = 0; kx < kw; ++kx) {
                            const ptrdiff_t ix = ix0 + static_cast<ptrdiff_t>(kx);
                            if (ix >= 0 && ix < static_cast<ptrdiff_t>(w_in)) {
                                acc += x_row[static_cast<size_t>(ix)] * w_row[kx];
                            }
                        }
                    }
                    y_row[ox] = acc;
                }
            }

            if (bn) {
                apply_channel_affine_act(y_ch, hw_out, bn_scale[ch], bn_shift[ch], act);
            } else if (act != Act::None) {
                apply_activation_inplace(y_ch, hw_out, act);
            }
        }
    });
}

void layer_norm_f32(const float *x,
                    float *y,
                    size_t rows,
                    size_t d,
                    const LayerNormParams &ln) {
    const float inv_d = 1.0f / static_cast<float>(d);
    for (size_t r = 0; r < rows; ++r) {
        const float *xr = x + r * d;
        float *yr = y + r * d;
        float sum = 0.0f;
        for (size_t i = 0; i < d; ++i) sum += xr[i];
        const float mean = sum * inv_d;
        float var = 0.0f;
        for (size_t i = 0; i < d; ++i) {
            const float diff = xr[i] - mean;
            var += diff * diff;
        }
        const float inv_std = 1.0f / std::sqrt(var * inv_d + ln.eps);
        for (size_t i = 0; i < d; ++i) {
            yr[i] = (xr[i] - mean) * inv_std * ln.weight[i] + ln.bias[i];
        }
    }
}

void pad_right_bottom_1_f32(const float *x, size_t c, size_t h, size_t w, float *y) {
    const size_t hp = h + 1u;
    const size_t wp = w + 1u;
    for (size_t ch = 0; ch < c; ++ch) {
        const float *xc = x + ch * h * w;
        float *yc = y + ch * hp * wp;
        for (size_t r = 0; r < h; ++r) {
            std::memcpy(yc + r * wp, xc + r * w, w * sizeof(float));
            yc[r * wp + w] = 0.0f;
        }
        std::memset(yc + h * wp, 0, wp * sizeof(float));
    }
}

void max_pool2d_k2s1_f32(const float *x, size_t c, size_t h, size_t w, float *y) {
    const size_t ho = h - 1u;
    const size_t wo = w - 1u;
    for (size_t ch = 0; ch < c; ++ch) {
        const float *xc = x + ch * h * w;
        float *yc = y + ch * ho * wo;
        for (size_t r = 0; r < ho; ++r) {
            const float *r0 = xc + r * w;
            const float *r1 = xc + (r + 1u) * w;
            float *dst = yc + r * wo;
            for (size_t col = 0; col < wo; ++col) {
                const float m0 = r0[col] > r0[col + 1u] ? r0[col] : r0[col + 1u];
                const float m1 = r1[col] > r1[col + 1u] ? r1[col] : r1[col + 1u];
                dst[col] = m0 > m1 ? m0 : m1;
            }
        }
    }
}

void upsample_nearest_2x_f32(const float *x, size_t c, size_t h, size_t w, float *y) {
    const size_t ho = h * 2u;
    const size_t wo = w * 2u;
    for (size_t ch = 0; ch < c; ++ch) {
        const float *xc = x + ch * h * w;
        float *yc = y + ch * ho * wo;
        for (size_t r = 0; r < h; ++r) {
            const float *src = xc + r * w;
            float *dst0 = yc + (2u * r) * wo;
            float *dst1 = yc + (2u * r + 1u) * wo;
            for (size_t col = 0; col < w; ++col) {
                const float v = src[col];
                dst0[2u * col] = v;
                dst0[2u * col + 1u] = v;
            }
            std::memcpy(dst1, dst0, wo * sizeof(float));
        }
    }
}

void softmax_rows_f32(float *x, size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; ++r) {
        float *row = x + r * cols;
        float mx = -std::numeric_limits<float>::infinity();
        for (size_t c = 0; c < cols; ++c) {
            if (row[c] > mx) mx = row[c];
        }
        float sum = 0.0f;
        for (size_t c = 0; c < cols; ++c) {
            const float e = std::exp(row[c] - mx);
            row[c] = e;
            sum += e;
        }
        const float inv = 1.0f / sum;
        for (size_t c = 0; c < cols; ++c) row[c] *= inv;
    }
}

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
                        float *out) {
    const size_t hd = d / num_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    std::vector<float> qk_in;
    const float *qk_ptr = x;
    if (pos_embed) {
        qk_in.resize(seq * d);
        for (size_t i = 0; i < seq * d; ++i) qk_in[i] = x[i] + pos_embed[i];
        qk_ptr = qk_in.data();
    }

    std::vector<float> q(seq * d), k(seq * d), v(seq * d), ctx(seq * d, 0.0f);
    linear_f32(pool, qk_ptr, wq, bq, q.data(), seq, d, d);
    linear_f32(pool, qk_ptr, wk, bk, k.data(), seq, d, d);
    linear_f32(pool, x, wv, bv, v.data(), seq, d, d);

    pool.parallel_for(num_heads, [&](size_t /*tid*/, size_t hb, size_t he) {
        std::vector<float> scores(seq);
        for (size_t h = hb; h < he; ++h) {
            const size_t hoff = h * hd;
            for (size_t i = 0; i < seq; ++i) {
                const float *qi = q.data() + i * d + hoff;
                float mx = -std::numeric_limits<float>::infinity();
                for (size_t j = 0; j < seq; ++j) {
                    const float *kj = k.data() + j * d + hoff;
                    float dot = 0.0f;
                    for (size_t m = 0; m < hd; ++m) dot += qi[m] * kj[m];
                    dot *= scale;
                    scores[j] = dot;
                    if (dot > mx) mx = dot;
                }
                float sum = 0.0f;
                for (size_t j = 0; j < seq; ++j) {
                    const float e = std::exp(scores[j] - mx);
                    scores[j] = e;
                    sum += e;
                }
                const float inv = 1.0f / sum;
                float *dst = ctx.data() + i * d + hoff;
                for (size_t m = 0; m < hd; ++m) dst[m] = 0.0f;
                for (size_t j = 0; j < seq; ++j) {
                    const float wgt = scores[j] * inv;
                    const float *vj = v.data() + j * d + hoff;
                    for (size_t m = 0; m < hd; ++m) dst[m] += wgt * vj[m];
                }
            }
        }
    });

    linear_f32(pool, ctx.data(), wo, bo, out, seq, d, d);
}

void ms_deform_attn_core_f32(const ExecPool &pool,
                             const float *value,
                             const std::vector<std::pair<size_t, size_t>> &spatial_shapes,
                             const float *sampling_locations,
                             const float *attention_weights,
                             size_t num_queries,
                             size_t num_heads,
                             size_t head_dim,
                             size_t num_points,
                             float *out) {
    const size_t num_levels = spatial_shapes.size();
    const size_t d_model = num_heads * head_dim;
    std::vector<size_t> level_offsets(num_levels, 0);
    for (size_t l = 1; l < num_levels; ++l) {
        level_offsets[l] = level_offsets[l - 1] + spatial_shapes[l - 1].first * spatial_shapes[l - 1].second;
    }

    pool.parallel_for(num_queries, [&](size_t /*tid*/, size_t qb, size_t qe) {
        for (size_t q = qb; q < qe; ++q) {
            float *out_q = out + q * d_model;
            std::memset(out_q, 0, d_model * sizeof(float));

            for (size_t h = 0; h < num_heads; ++h) {
                float *out_qh = out_q + h * head_dim;
                for (size_t l = 0; l < num_levels; ++l) {
                    const size_t H = spatial_shapes[l].first;
                    const size_t W = spatial_shapes[l].second;
                    const size_t lvl_off = level_offsets[l];
                    const float Hf = static_cast<float>(H);
                    const float Wf = static_cast<float>(W);

                    for (size_t p = 0; p < num_points; ++p) {
                        const size_t idx = ((q * num_heads + h) * num_levels + l) * num_points + p;
                        const float lx = sampling_locations[idx * 2u + 0u];
                        const float ly = sampling_locations[idx * 2u + 1u];
                        const float aw = attention_weights[idx];

                        // Exact PyTorch grid_sample(mode="bilinear", padding_mode="zeros", align_corners=False):
                        // grid = 2*loc - 1 => ix = ((grid_x + 1) * W - 1) / 2 = loc_x * W - 0.5
                        const float gx = 2.0f * lx - 1.0f;
                        const float gy = 2.0f * ly - 1.0f;
                        const float ix = ((gx + 1.0f) * Wf - 1.0f) * 0.5f;
                        const float iy = ((gy + 1.0f) * Hf - 1.0f) * 0.5f;

                        const int64_t ix0 = static_cast<int64_t>(std::floor(ix));
                        const int64_t iy0 = static_cast<int64_t>(std::floor(iy));
                        const int64_t ix1 = ix0 + 1;
                        const int64_t iy1 = iy0 + 1;

                        const float wx1 = ix - static_cast<float>(ix0);
                        const float wy1 = iy - static_cast<float>(iy0);
                        const float wx0 = 1.0f - wx1;
                        const float wy0 = 1.0f - wy1;

                        const auto sample_corner = [&](int64_t cy, int64_t cx, float weight) {
                            if (cy < 0 || cy >= static_cast<int64_t>(H) ||
                                cx < 0 || cx >= static_cast<int64_t>(W)) {
                                return;
                            }
                            const size_t pos = lvl_off + static_cast<size_t>(cy) * W + static_cast<size_t>(cx);
                            const float *val = value + pos * d_model + h * head_dim;
                            for (size_t d = 0; d < head_dim; ++d) {
                                out_qh[d] += weight * val[d];
                            }
                        };

                        sample_corner(iy0, ix0, aw * wy0 * wx0);
                        sample_corner(iy0, ix1, aw * wy0 * wx1);
                        sample_corner(iy1, ix0, aw * wy1 * wx0);
                        sample_corner(iy1, ix1, aw * wy1 * wx1);
                    }
                }
            }
        }
    });
}

} // namespace hm::layout::ops
