// Copyright 2019 Intel Corporation (flash_vector_exp polynomial constants and range reduction)
// Licensed under the Apache License, Version 2.0. See ../LICENSE.oneDNN.
// Adapted from oneDNN 80afa71049cd69a3df32adcccb623b12cd7baa22,
// src/cpu/x64/injectors/jit_uni_eltwise_injector.cpp, lines 2189-2211.
// Modified into AVX-512 and scalar C++ flash_vector_exp helpers for SDPA.
#include "ops.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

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
    auto lease = hm::ocr_pool::acquire_slot(hm::ocr_pool::PoolRole::Compute,
                                            static_cast<uint32_t>(nworkers));
    lease.parallel_for(static_cast<int>(count), [&](int tid, int beg, int end) {
        fn(static_cast<size_t>(tid), static_cast<size_t>(beg), static_cast<size_t>(end));
    });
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
                const __m512 v = _mm512_loadu_ps(data + i);
                const __mmask16 neg = _mm512_cmp_ps_mask(v, zero, _CMP_LT_OQ);
                _mm512_storeu_ps(data + i, _mm512_mask_mov_ps(v, neg, zero));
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
// 12x32 FP32 microkernel: 24 accumulators + 2 B loads + 1 A broadcast = 27/32 ZMMs (zero spills).
// The wider row tile halves B reloads and loop overhead while keeping the exact per-output
// FMA accumulation order (t = 0..k-1) of the 6-row kernel.
inline void microkernel_12x32_avx512(const float *a,
                                     size_t lda,
                                     const float *b,
                                     size_t ldb,
                                     float *c,
                                     size_t ldc,
                                     size_t k,
                                     const float *row_bias,
                                     const size_t *order) noexcept {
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
    __m512 c60 = row_bias ? _mm512_set1_ps(row_bias[6]) : _mm512_setzero_ps();
    __m512 c61 = c60;
    __m512 c70 = row_bias ? _mm512_set1_ps(row_bias[7]) : _mm512_setzero_ps();
    __m512 c71 = c70;
    __m512 c80 = row_bias ? _mm512_set1_ps(row_bias[8]) : _mm512_setzero_ps();
    __m512 c81 = c80;
    __m512 c90 = row_bias ? _mm512_set1_ps(row_bias[9]) : _mm512_setzero_ps();
    __m512 c91 = c90;
    __m512 c100 = row_bias ? _mm512_set1_ps(row_bias[10]) : _mm512_setzero_ps();
    __m512 c101 = c100;
    __m512 c110 = row_bias ? _mm512_set1_ps(row_bias[11]) : _mm512_setzero_ps();
    __m512 c111 = c110;

    const float *a0 = a + 0u * lda;
    const float *a1 = a + 1u * lda;
    const float *a2 = a + 2u * lda;
    const float *a3 = a + 3u * lda;
    const float *a4 = a + 4u * lda;
    const float *a5 = a + 5u * lda;
    const float *a6 = a + 6u * lda;
    const float *a7 = a + 7u * lda;
    const float *a8 = a + 8u * lda;
    const float *a9 = a + 9u * lda;
    const float *a10 = a + 10u * lda;
    const float *a11 = a + 11u * lda;

    for (size_t t = 0; t < k; ++t) {
        const size_t p = order ? order[t] : t;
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
        av = _mm512_set1_ps(a6[p]);
        c60 = _mm512_fmadd_ps(av, b0, c60);
        c61 = _mm512_fmadd_ps(av, b1, c61);
        av = _mm512_set1_ps(a7[p]);
        c70 = _mm512_fmadd_ps(av, b0, c70);
        c71 = _mm512_fmadd_ps(av, b1, c71);
        av = _mm512_set1_ps(a8[p]);
        c80 = _mm512_fmadd_ps(av, b0, c80);
        c81 = _mm512_fmadd_ps(av, b1, c81);
        av = _mm512_set1_ps(a9[p]);
        c90 = _mm512_fmadd_ps(av, b0, c90);
        c91 = _mm512_fmadd_ps(av, b1, c91);
        av = _mm512_set1_ps(a10[p]);
        c100 = _mm512_fmadd_ps(av, b0, c100);
        c101 = _mm512_fmadd_ps(av, b1, c101);
        av = _mm512_set1_ps(a11[p]);
        c110 = _mm512_fmadd_ps(av, b0, c110);
        c111 = _mm512_fmadd_ps(av, b1, c111);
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
    _mm512_storeu_ps(c + 6u * ldc, c60);
    _mm512_storeu_ps(c + 6u * ldc + 16u, c61);
    _mm512_storeu_ps(c + 7u * ldc, c70);
    _mm512_storeu_ps(c + 7u * ldc + 16u, c71);
    _mm512_storeu_ps(c + 8u * ldc, c80);
    _mm512_storeu_ps(c + 8u * ldc + 16u, c81);
    _mm512_storeu_ps(c + 9u * ldc, c90);
    _mm512_storeu_ps(c + 9u * ldc + 16u, c91);
    _mm512_storeu_ps(c + 10u * ldc, c100);
    _mm512_storeu_ps(c + 10u * ldc + 16u, c101);
    _mm512_storeu_ps(c + 11u * ldc, c110);
    _mm512_storeu_ps(c + 11u * ldc + 16u, c111);
}

// 12x16 FP32 microkernel for the 16-column remainder of the 12-row tile.
inline void microkernel_12x16_avx512(const float *a,
                                     size_t lda,
                                     const float *b,
                                     size_t ldb,
                                     float *c,
                                     size_t ldc,
                                     size_t k,
                                     const float *row_bias,
                                     const size_t *order) noexcept {
    __m512 c0 = row_bias ? _mm512_set1_ps(row_bias[0]) : _mm512_setzero_ps();
    __m512 c1 = row_bias ? _mm512_set1_ps(row_bias[1]) : _mm512_setzero_ps();
    __m512 c2 = row_bias ? _mm512_set1_ps(row_bias[2]) : _mm512_setzero_ps();
    __m512 c3 = row_bias ? _mm512_set1_ps(row_bias[3]) : _mm512_setzero_ps();
    __m512 c4 = row_bias ? _mm512_set1_ps(row_bias[4]) : _mm512_setzero_ps();
    __m512 c5 = row_bias ? _mm512_set1_ps(row_bias[5]) : _mm512_setzero_ps();
    __m512 c6 = row_bias ? _mm512_set1_ps(row_bias[6]) : _mm512_setzero_ps();
    __m512 c7 = row_bias ? _mm512_set1_ps(row_bias[7]) : _mm512_setzero_ps();
    __m512 c8 = row_bias ? _mm512_set1_ps(row_bias[8]) : _mm512_setzero_ps();
    __m512 c9 = row_bias ? _mm512_set1_ps(row_bias[9]) : _mm512_setzero_ps();
    __m512 c10 = row_bias ? _mm512_set1_ps(row_bias[10]) : _mm512_setzero_ps();
    __m512 c11 = row_bias ? _mm512_set1_ps(row_bias[11]) : _mm512_setzero_ps();

    const float *a0 = a + 0u * lda;
    const float *a1 = a + 1u * lda;
    const float *a2 = a + 2u * lda;
    const float *a3 = a + 3u * lda;
    const float *a4 = a + 4u * lda;
    const float *a5 = a + 5u * lda;
    const float *a6 = a + 6u * lda;
    const float *a7 = a + 7u * lda;
    const float *a8 = a + 8u * lda;
    const float *a9 = a + 9u * lda;
    const float *a10 = a + 10u * lda;
    const float *a11 = a + 11u * lda;

    for (size_t t = 0; t < k; ++t) {
        const size_t p = order ? order[t] : t;
        const __m512 bv = _mm512_loadu_ps(b + p * ldb);
        c0 = _mm512_fmadd_ps(_mm512_set1_ps(a0[p]), bv, c0);
        c1 = _mm512_fmadd_ps(_mm512_set1_ps(a1[p]), bv, c1);
        c2 = _mm512_fmadd_ps(_mm512_set1_ps(a2[p]), bv, c2);
        c3 = _mm512_fmadd_ps(_mm512_set1_ps(a3[p]), bv, c3);
        c4 = _mm512_fmadd_ps(_mm512_set1_ps(a4[p]), bv, c4);
        c5 = _mm512_fmadd_ps(_mm512_set1_ps(a5[p]), bv, c5);
        c6 = _mm512_fmadd_ps(_mm512_set1_ps(a6[p]), bv, c6);
        c7 = _mm512_fmadd_ps(_mm512_set1_ps(a7[p]), bv, c7);
        c8 = _mm512_fmadd_ps(_mm512_set1_ps(a8[p]), bv, c8);
        c9 = _mm512_fmadd_ps(_mm512_set1_ps(a9[p]), bv, c9);
        c10 = _mm512_fmadd_ps(_mm512_set1_ps(a10[p]), bv, c10);
        c11 = _mm512_fmadd_ps(_mm512_set1_ps(a11[p]), bv, c11);
    }

    _mm512_storeu_ps(c + 0u * ldc, c0);
    _mm512_storeu_ps(c + 1u * ldc, c1);
    _mm512_storeu_ps(c + 2u * ldc, c2);
    _mm512_storeu_ps(c + 3u * ldc, c3);
    _mm512_storeu_ps(c + 4u * ldc, c4);
    _mm512_storeu_ps(c + 5u * ldc, c5);
    _mm512_storeu_ps(c + 6u * ldc, c6);
    _mm512_storeu_ps(c + 7u * ldc, c7);
    _mm512_storeu_ps(c + 8u * ldc, c8);
    _mm512_storeu_ps(c + 9u * ldc, c9);
    _mm512_storeu_ps(c + 10u * ldc, c10);
    _mm512_storeu_ps(c + 11u * ldc, c11);
}

// 6x32 FP32 microkernel: 12 accumulators + 2 B loads + 1 A broadcast = 15/32 ZMMs (zero spills).
inline void microkernel_6x32_avx512(const float *a,
                                    size_t lda,
                                    const float *b,
                                    size_t ldb,
                                    float *c,
                                    size_t ldc,
                                    size_t k,
                                    const float *row_bias,
                                    const size_t *order) noexcept {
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

    for (size_t t = 0; t < k; ++t) {
        const size_t p = order ? order[t] : t;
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
                                    const float *row_bias,
                                    const size_t *order) noexcept {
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

    for (size_t t = 0; t < k; ++t) {
        const size_t p = order ? order[t] : t;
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
                         const float *row_bias,
                         const size_t *order = nullptr) noexcept {
    size_t i = 0;
#if HM_LAYOUT_AVX512
    for (; i + 12u <= m; i += 12u) {
        const float *rb = row_bias ? (row_bias + i) : nullptr;
        size_t j = 0;
        for (; j + 32u <= n; j += 32u) {
            microkernel_12x32_avx512(a + i * lda, lda, b + j, ldb, c + i * ldc + j, ldc, k, rb, order);
        }
        for (; j + 16u <= n; j += 16u) {
            microkernel_12x16_avx512(a + i * lda, lda, b + j, ldb, c + i * ldc + j, ldc, k, rb, order);
        }
        if (j < n) {
            const __mmask16 mask = static_cast<__mmask16>((1u << (n - j)) - 1u);
            for (size_t r = 0; r < 12u; ++r) {
                __m512 acc = rb ? _mm512_set1_ps(rb[r]) : _mm512_setzero_ps();
                const float *ar = a + (i + r) * lda;
                for (size_t t = 0; t < k; ++t) {
                    const size_t p = order ? order[t] : t;
                    __m512 bv = _mm512_maskz_loadu_ps(mask, b + p * ldb + j);
                    acc = _mm512_fmadd_ps(_mm512_set1_ps(ar[p]), bv, acc);
                }
                _mm512_mask_storeu_ps(c + (i + r) * ldc + j, mask, acc);
            }
        }
    }
    for (; i + 6u <= m; i += 6u) {
        const float *rb = row_bias ? (row_bias + i) : nullptr;
        size_t j = 0;
        for (; j + 32u <= n; j += 32u) {
            microkernel_6x32_avx512(a + i * lda, lda, b + j, ldb, c + i * ldc + j, ldc, k, rb, order);
        }
        for (; j + 16u <= n; j += 16u) {
            microkernel_6x16_avx512(a + i * lda, lda, b + j, ldb, c + i * ldc + j, ldc, k, rb, order);
        }
        if (j < n) {
            const __mmask16 mask = static_cast<__mmask16>((1u << (n - j)) - 1u);
            for (size_t r = 0; r < 6u; ++r) {
                __m512 acc = rb ? _mm512_set1_ps(rb[r]) : _mm512_setzero_ps();
                const float *ar = a + (i + r) * lda;
                for (size_t t = 0; t < k; ++t) {
                    const size_t p = order ? order[t] : t;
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
            for (size_t t = 0; t < k; ++t) {
                const size_t p = order ? order[t] : t;
                acc = _mm512_fmadd_ps(_mm512_set1_ps(ar[p]), _mm512_loadu_ps(b + p * ldb + j), acc);
            }
            _mm512_storeu_ps(cr + j, acc);
        }
        if (j < n) {
            const __mmask16 mask = static_cast<__mmask16>((1u << (n - j)) - 1u);
            __m512 acc = _mm512_set1_ps(bv0);
            for (size_t t = 0; t < k; ++t) {
                const size_t p = order ? order[t] : t;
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
        for (size_t t = 0; t < k; ++t) {
            const size_t p = order ? order[t] : t;
            const float av = ar[p];
            const float *bp = b + p * ldb;
            for (size_t j = 0; j < n; ++j) cr[j] = std::fma(av, bp[j], cr[j]);
        }
    }
#endif
}


// The CPU direct convolution accumulates a fresh dot product for each block
// of 16 channels, then adds it to the previous blocks. The pointwise path
// uses GEMM panels of 192, splitting the two-panel case evenly.
void panel_gemm(const float *w, const float *x, size_t ldx, float *y, size_t ldy,
               size_t rows, size_t cols, size_t channels, size_t area,
                const float *row_bias, const float *col_bias = nullptr) {
    constexpr size_t kRows = 24, kCols = 128;
    const size_t k = channels * area;
    if (k == 0) {
        for (size_t r = 0; r < rows; ++r) {
            float *row = y + r * ldy;
            if (col_bias) {
                std::memcpy(row, col_bias, cols * sizeof(float));
            } else {
                std::fill_n(row, cols, row_bias ? row_bias[r] : 0.0f);
            }
        }
        return;
    }
    const size_t panel = area == 1 ? (k > 192 && k < 384 ? (k + 1) / 2 : 192) : 16 * area;
    if (area == 1 && k <= panel && !row_bias && !col_bias) {
        gemm_nn_f32_strided(w, k, x, ldx, y, ldy, rows, cols, k, nullptr);
        return;
    }
    // Index the original OIHW and im2col rows in spatial/channel order.
    // No permutation or copy of the mapped weights is required.
    size_t small_order[16 * 9];
    std::vector<size_t> large_order;
    if (area > 9) large_order.resize(16 * area);
    size_t *order = area > 9 ? large_order.data() : small_order;
    alignas(64) float part[kRows * kCols];
    for (size_t first = 0; first < k; first += panel) {
        const size_t count = std::min(k - first, panel);
        if (area > 1) {
            const size_t block = count / area;
            for (size_t s = 0; s < area; ++s) {
                for (size_t c = 0; c < block; ++c) order[s * block + c] = c * area + s;
            }
        }
        for (size_t r = 0; r < rows; r += kRows) {
            const size_t nr = std::min(kRows, rows - r);
            for (size_t j = 0; j < cols; j += kCols) {
                const size_t nc = std::min(kCols, cols - j);
                float *dst = y + r * ldy + j;
                const bool initial = first == 0 && !row_bias && !col_bias;
                gemm_nn_f32_strided(w + r * k + first, k, x + first * ldx + j, ldx,
                                    initial ? dst : part, initial ? ldy : kCols,
                                    nr, nc, count, nullptr, area == 1 ? nullptr : order);
                if (initial) continue;
                for (size_t i = 0; i < nr; ++i) {
                    float *row = dst + i * ldy;
                    const float *sum = part + i * kCols;
                    if (first == 0 && col_bias) {
                        for (size_t t = 0; t < nc; ++t) row[t] = col_bias[j + t] + sum[t];
                    } else if (first == 0) {
                        for (size_t t = 0; t < nc; ++t) row[t] = row_bias[r + i] + sum[t];
                    } else {
                        for (size_t t = 0; t < nc; ++t) row[t] += sum[t];
                    }
                }
            }
        }
    }
}

// FrozenBatchNorm uses separate tensor multiplies and adds (-ffp-contract=off).
// Ordinary BatchNorm uses a fused affine transform, including its channel shift.
inline float affine(float x, float scale, float shift, bool frozen) noexcept {
    if (!frozen) return std::fma(x, scale, shift);
    return (x * scale) + shift;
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
        shift[i] = affine(-bn.running_mean[i], s, bn.bias[i], bn.frozen);
    }
}

inline void apply_channel_affine_act(float *row, size_t n, float scale, float shift,
                                     Act act, bool frozen) noexcept {
    size_t i = 0;
#if HM_LAYOUT_AVX512
    const __m512 vs = _mm512_set1_ps(scale);
    const __m512 vb = _mm512_set1_ps(shift);
    const __m512 zero = _mm512_setzero_ps();
    for (; i + 16u <= n; i += 16u) {
        const __m512 x = _mm512_loadu_ps(row + i);
        __m512 v = frozen ? _mm512_add_ps(_mm512_mul_round_ps(x, vs, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), vb)
                          : _mm512_fmadd_ps(x, vs, vb);
        if (act == Act::ReLU) {
            const __mmask16 neg = _mm512_cmp_ps_mask(v, zero, _CMP_LT_OQ);
            v = _mm512_mask_mov_ps(v, neg, zero);
        }
        _mm512_storeu_ps(row + i, v);
    }
#endif
    for (; i < n; ++i) {
        const float v = affine(row[i], scale, shift, frozen);
        row[i] = act == Act::ReLU && v < 0.0f ? 0.0f : v;
    }
    if (act == Act::SiLU || act == Act::GELU) apply_activation_inplace(row, n, act);
}

// CPU addmm uses separate multiply and add for the narrow box head.
// The first eight outputs reduce four lanes, the last pair reduce eight.
template <size_t Lanes>
float box_dot(const float *x, const float *w, size_t k) noexcept {
    float acc[Lanes] = {};
    for (size_t i = 0; i < k; i += 16) {
#if HM_LAYOUT_AVX512
        alignas(64) float products[16];
        _mm512_store_ps(products, _mm512_mul_round_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(w + i),
                                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#else
        float products[16];
        for (size_t j = 0; j < 16; ++j) products[j] = x[i + j] * w[i + j];
#endif
        for (size_t j = 0; j < 16; ++j) acc[j % Lanes] += products[j];
    }
    for (size_t half = Lanes / 2; half; half /= 2) {
        for (size_t j = 0; j < half; ++j) acc[j] += acc[j + half];
    }
    return acc[0];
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
    if (!row_bias) {
        panel_gemm(a, b, n, c, ldc, m, n, k, 1, nullptr);
        return;
    }
    gemm_nn_f32_strided(a, k, b, n, c, ldc, m, n, k, row_bias);
}

constexpr size_t kLinearPanelN = 32u;

void pack_linear_weight_f32(const float *w, float *dst, size_t k, size_t n) {
    if (!w || !dst || k == 0 || n == 0) return;
    const size_t n_panels = (n + kLinearPanelN - 1u) / kLinearPanelN;
    for (size_t p = 0; p < n_panels; ++p) {
        const size_t j0 = p * kLinearPanelN;
        const size_t jlen = std::min(kLinearPanelN, n - j0);
        float *panel = dst + j0 * k;
        for (size_t c = 0; c < jlen; ++c) {
            const float *wr = w + (j0 + c) * k;
            for (size_t kk = 0; kk < k; ++kk) {
                panel[kk * jlen + c] = wr[kk];
            }
        }
    }
}

void linear_f32(const ExecPool &pool,
                const float *x,
                const float *w,
                const float *bias,
                float *y,
                size_t m,
                size_t k,
                size_t n,
                Act act,
                const float *packed_w) {
    if (m == 0 || n == 0) return;

    if (n == 10 && k == 256 && bias) {
        pool.parallel_for(m, [&](size_t, size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) {
                for (size_t j = 0; j < n; ++j) {
                    const float *row = x + i * k, *weight = w + j * k;
                    const float dot = j < 8 ? box_dot<4>(row, weight, k) : box_dot<8>(row, weight, k);
                    y[i * n + j] = dot + bias[j];
                }
                if (act != Act::None) apply_activation_inplace(y + i * n, n, act);
            }
        });
        return;
    }

    // Use prepacked W^T [K, jlen] panels when provided; otherwise pack into
    // persistent per-worker scratch to avoid per-call heap churn.
    const size_t n_panels = (n + kLinearPanelN - 1u) / kLinearPanelN;
    const size_t nworkers = std::min(static_cast<size_t>(pool.threads()), n_panels);
    auto lease = hm::ocr_pool::acquire_slot(hm::ocr_pool::PoolRole::Compute,
                                            static_cast<uint32_t>(nworkers));
    if (!packed_w && k > 0) {
        const size_t bpack_need = k * kLinearPanelN;
        for (size_t t = 0; t < nworkers; ++t) {
            auto &bp = lease.scratch(static_cast<uint32_t>(t)).bpack;
            if (bp.size() < bpack_need) bp.resize(bpack_need);
        }
    }

    lease.parallel_for(static_cast<int>(n_panels), [&](int tid, int p_beg, int p_end) {
        float *bpack = (!packed_w && k > 0) ? lease.scratch(static_cast<uint32_t>(tid)).bpack.data()
                                            : nullptr;
        for (size_t p = static_cast<size_t>(p_beg); p < static_cast<size_t>(p_end); ++p) {
            const size_t j0 = p * kLinearPanelN;
            const size_t jlen = std::min(kLinearPanelN, n - j0);
            const float *panel = nullptr;
            if (k > 0) {
                if (packed_w) {
                    panel = packed_w + j0 * k;
                } else {
                    for (size_t c = 0; c < jlen; ++c) {
                        const float *wr = w + (j0 + c) * k;
                        for (size_t kk = 0; kk < k; ++kk) {
                            bpack[kk * jlen + c] = wr[kk];
                        }
                    }
                    panel = bpack;
                }
            }

            panel_gemm(x, panel, jlen, y + j0, n, m, jlen, k, 1,
                       nullptr, bias ? bias + j0 : nullptr);
            if (act != Act::None) {
                for (size_t i = 0; i < m; ++i) apply_activation_inplace(y + i * n + j0, jlen, act);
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
            apply_channel_affine_act(x + ch * hw, hw, scale[ch], shift[ch], act, bn.frozen);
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
                panel_gemm(w + co0 * k_col, x, hw_in, y + co0 * hw_out, hw_out,
                          co_len, hw_out, c_in, 1, bias ? bias + co0 : nullptr);
                if (bn) {
                    for (size_t r = 0; r < co_len; ++r) {
                        apply_channel_affine_act(y + (co0 + r) * hw_out, hw_out,
                                                 bn_scale[co0 + r], bn_shift[co0 + r], act, bn->frozen);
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

    // Tiled im2col over spatial strips: keeps per-thread scratch <= ~1.2 MiB (L2-friendly)
    // and reuses per-worker persistent scratch across calls.
    constexpr size_t kSpatialTile = 128u;
    const size_t n_tiles = (hw_out + kSpatialTile - 1u) / kSpatialTile;
    const size_t nworkers = std::min(static_cast<size_t>(pool.threads()), n_tiles);
    auto lease = hm::ocr_pool::acquire_slot(hm::ocr_pool::PoolRole::Compute,
                                            static_cast<uint32_t>(nworkers));
    const size_t col_need = k_col * kSpatialTile;
    for (size_t t = 0; t < nworkers; ++t) {
        auto &col = lease.scratch(static_cast<uint32_t>(t)).col;
        if (col.size() < col_need) col.resize(col_need);
    }

    lease.parallel_for(static_cast<int>(n_tiles), [&](int tid, int t_beg, int t_end) {
        auto &col = lease.scratch(static_cast<uint32_t>(tid)).col;
        for (size_t tile = static_cast<size_t>(t_beg); tile < static_cast<size_t>(t_end); ++tile) {
            const size_t s0 = tile * kSpatialTile;
            const size_t slen = std::min(kSpatialTile, hw_out - s0);

            // Pack im2col for spatial positions [s0, s0 + slen).
            // Split the tile into output-row segments once; each segment is a
            // contiguous destination range with no per-element division.
            struct Segment {
                size_t offset;
                size_t len;
                size_t oy;
                size_t ox;
            };
            Segment segs[kSpatialTile];
            size_t nseg = 0;
            {
                size_t done = 0;
                size_t oy = s0 / w_out;
                size_t ox = s0 % w_out;
                while (done < slen) {
                    const size_t seg = std::min(slen - done, w_out - ox);
                    segs[nseg++] = {done, seg, oy, ox};
                    done += seg;
                    ++oy;
                    ox = 0;
                }
            }
            const bool unit_stride = (stride == 1u);
            size_t col_row = 0;
            for (size_t ci = 0; ci < c_in; ++ci) {
                const float *x_ch = x + ci * hw_in;
                for (size_t ky = 0; ky < kh; ++ky) {
                    const ptrdiff_t ky_off = static_cast<ptrdiff_t>(ky * dilation) - static_cast<ptrdiff_t>(pad);
                    for (size_t kx = 0; kx < kw; ++kx) {
                        const ptrdiff_t kx_off = static_cast<ptrdiff_t>(kx * dilation) - static_cast<ptrdiff_t>(pad);
                        float *dst = col.data() + col_row * slen;
                        for (size_t si = 0; si < nseg; ++si) {
                            const Segment &seg = segs[si];
                            float *dseg = dst + seg.offset;
                            const ptrdiff_t iy = static_cast<ptrdiff_t>(seg.oy * stride) + ky_off;
                            if (iy < 0 || iy >= static_cast<ptrdiff_t>(h_in)) {
                                std::fill_n(dseg, seg.len, 0.0f);
                                continue;
                            }
                            const float *x_row = x_ch + static_cast<size_t>(iy) * w_in;
                            if (unit_stride) {
                                const ptrdiff_t ix0 = static_cast<ptrdiff_t>(seg.ox) + kx_off;
                                const ptrdiff_t w_lim = static_cast<ptrdiff_t>(w_in);
                                const ptrdiff_t len = static_cast<ptrdiff_t>(seg.len);
                                size_t lo = 0;
                                if (ix0 < 0) {
                                    const ptrdiff_t skip = -ix0;
                                    lo = skip >= len ? seg.len : static_cast<size_t>(skip);
                                }
                                size_t hi = seg.len;
                                if (ix0 >= w_lim) {
                                    hi = 0;
                                } else {
                                    const ptrdiff_t limit = w_lim - ix0;
                                    if (limit < len) hi = static_cast<size_t>(limit);
                                }
                                if (hi < lo) hi = lo;
                                if (lo > 0) std::fill_n(dseg, lo, 0.0f);
                                if (hi > lo) {
                                    std::memcpy(dseg + lo,
                                                x_row + static_cast<size_t>(ix0 + static_cast<ptrdiff_t>(lo)),
                                                (hi - lo) * sizeof(float));
                                }
                                if (hi < seg.len) std::fill_n(dseg + hi, seg.len - hi, 0.0f);
                            } else {
                                ptrdiff_t ix = static_cast<ptrdiff_t>(seg.ox * stride) + kx_off;
                                const ptrdiff_t w_lim = static_cast<ptrdiff_t>(w_in);
                                const ptrdiff_t step = static_cast<ptrdiff_t>(stride);
                                for (size_t idx = 0; idx < seg.len; ++idx) {
                                    dseg[idx] = (ix >= 0 && ix < w_lim)
                                                    ? x_row[static_cast<size_t>(ix)]
                                                    : 0.0f;
                                    ix += step;
                                }
                            }
                        }
                        ++col_row;
                    }
                }
            }

            panel_gemm(w, col.data(), slen, y + s0, hw_out, c_out, slen, c_in, kh * kw, bias);

            if (bn) {
                for (size_t co = 0; co < c_out; ++co) {
                    apply_channel_affine_act(y + co * hw_out + s0, slen, bn_scale[co], bn_shift[co], act, bn->frozen);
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

    // A tap contributes where pad <= output * stride + tap < pad + input_size.
    // Clip once per tap so adjacent outputs can use SIMD in the same FMA order.
    const auto first_output = [stride](size_t bound, size_t tap) {
        return bound <= tap ? 0u : 1u + (bound - tap - 1u) / stride;
    };

    pool.parallel_for(c, [&](size_t /*tid*/, size_t cb, size_t ce) {
        for (size_t ch = cb; ch < ce; ++ch) {
            const float *x_ch = x + ch * hw_in;
            const float *w_ch = w + ch * k_area;
            float *y_ch = y + ch * hw_out;
            const float b0 = bias ? bias[ch] : 0.0f;

            std::fill_n(y_ch, hw_out, b0);
            for (size_t ky = 0; ky < kh; ++ky) {
                const size_t oy0 = first_output(pad, ky);
                const size_t oy1 = std::min(h_out, first_output(pad + h_in, ky));
                for (size_t kx = 0; kx < kw; ++kx) {
                    const size_t ox0 = first_output(pad, kx);
                    const size_t ox1 = std::min(w_out, first_output(pad + w_in, kx));
                    const float weight = w_ch[ky * kw + kx];
                    for (size_t oy = oy0; oy < oy1; ++oy) {
                        const float *x_row = x_ch + (oy * stride + ky - pad) * w_in;
                        float *y_row = y_ch + oy * w_out;
                        size_t ox = ox0;
#if HM_LAYOUT_AVX512
                        if (stride == 1) {
                            const __m512 coeff = _mm512_set1_ps(weight);
                            for (; ox + 16 <= ox1; ox += 16) {
                                const __m512 src = _mm512_loadu_ps(x_row + (ox + kx - pad));
                                const __m512 dst = _mm512_loadu_ps(y_row + ox);
                                _mm512_storeu_ps(y_row + ox, _mm512_fmadd_ps(src, coeff, dst));
                            }
                        }
#endif
                        for (; ox < ox1; ++ox) {
                            y_row[ox] = std::fma(x_row[ox * stride + kx - pad], weight, y_row[ox]);
                        }
                    }
                }
            }

            if (bn) {
                apply_channel_affine_act(y_ch, hw_out, bn_scale[ch], bn_shift[ch], act, bn->frozen);
            } else if (act != Act::None) {
                apply_activation_inplace(y_ch, hw_out, act);
            }
        }
    });
}

// The 256-feature CPU LayerNorm reduces two groups of 16 eight-wide
// vectors with Welford updates, then merges the eight lanes in order.
static void layer_norm_256(const float *x, float *y, const LayerNormParams &ln) noexcept {
    float means[2][8] = {}, moments[2][8] = {};
    for (size_t group = 0; group < 2; ++group) {
        for (size_t step = 0; step < 16; ++step) {
            const float inv = 1.0f / static_cast<float>(step + 1);
            for (size_t lane = 0; lane < 8; ++lane) {
                float &mean = means[group][lane], &m2 = moments[group][lane];
                const float value = x[group * 128 + step * 8 + lane];
                const float delta = value - mean;
                mean = std::fma(delta, inv, mean);
                m2 = std::fma(delta, value - mean, m2);
            }
        }
    }
    float mean = 0, m2 = 0;
    for (size_t lane = 0; lane < 8; ++lane) {
        const float diff = means[1][lane] - means[0][lane];
        const float lane_mean = std::fma(diff, 0.5f, means[0][lane]);
        const float lane_m2 = std::fma(diff, diff * 8, moments[0][lane] + moments[1][lane]);
        if (lane == 0) {
            mean = lane_mean;
            m2 = lane_m2;
            continue;
        }
        const float delta = lane_mean - mean;
        const float fraction = 1.0f / static_cast<float>(lane + 1);
        mean = std::fma(delta, fraction, mean);
        m2 += std::fma(delta * delta * fraction, static_cast<float>(32 * lane), lane_m2);
    }
    const float var_eps = m2 / 256 + ln.eps;
    if (!std::isfinite(mean) || !std::isfinite(var_eps)) {
        std::fill_n(y, 256, std::numeric_limits<float>::quiet_NaN());
        return;
    }
    const float inv_std = 1.0f / std::sqrt(var_eps);
    for (size_t i = 0; i < 256; ++i) {
        y[i] = std::fma((x[i] - mean) * inv_std, ln.weight[i], ln.bias[i]);
    }
}

void layer_norm_f32(const float *x,
                    float *y,
                    size_t rows,
                    size_t d,
                    const LayerNormParams &ln) {
    if (d == 256) {
        for (size_t r = 0; r < rows; ++r) layer_norm_256(x + r * d, y + r * d, ln);
        return;
    }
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
        const float var_eps = var * inv_d + ln.eps;
        if (!std::isfinite(mean) || !std::isfinite(var_eps)) {
            std::fill_n(yr, d, std::numeric_limits<float>::quiet_NaN());
            continue;
        }
        const float inv_std = 1.0f / std::sqrt(var_eps);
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
    auto max_nan = [](float a, float b) noexcept {
        return (std::isnan(a) || a > b) ? a : b;
    };
    for (size_t ch = 0; ch < c; ++ch) {
        const float *xc = x + ch * h * w;
        float *yc = y + ch * ho * wo;
        for (size_t r = 0; r < ho; ++r) {
            const float *r0 = xc + r * w;
            const float *r1 = xc + (r + 1u) * w;
            float *dst = yc + r * wo;
            for (size_t col = 0; col < wo; ++col) {
                const float m0 = max_nan(r0[col], r0[col + 1u]);
                const float m1 = max_nan(r1[col], r1[col + 1u]);
                dst[col] = max_nan(m0, m1);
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

// CPU contiguous reductions group four vectors at a time. Each partial
// combines 16 such groups before the remaining vectors and scalar tail.
float layout_sum_f32(const float *x, size_t n) noexcept {
    const size_t vectors = n / 8;
    float total = 0.0f;
    for (size_t i = vectors * 8; i < n; ++i) total += x[i];
    for (size_t lane = 0; lane < 8; ++lane) {
        float sums[4] = {};
        for (size_t first = 0; first < vectors / 4; first += 16) {
            float group[4] = {};
            const size_t end = std::min(first + 16, vectors / 4);
            for (size_t k = first; k < end; ++k) {
                for (size_t j = 0; j < 4; ++j) group[j] += x[(4 * k + j) * 8 + lane];
            }
            for (size_t j = 0; j < 4; ++j) sums[j] += group[j];
        }
        for (size_t i = vectors / 4 * 4; i < vectors; ++i) sums[0] += x[i * 8 + lane];
        for (size_t j = 1; j < 4; ++j) sums[0] += sums[j];
        total += sums[0];
    }
    return total;
}

void softmax_rows_f32(float *x, size_t rows, size_t cols) {
    if (cols == 0) return;
    for (size_t r = 0; r < rows; ++r) {
        float *row = x + r * cols;
        float mx = -std::numeric_limits<float>::infinity();
        for (size_t c = 0; c < cols; ++c) {
            if (std::isnan(row[c]) || row[c] > mx) mx = row[c];
        }
        // Below one vector the CPU kernel adds in scalar order. For
        // longer rows the final partial vector accumulates lane by lane.
        float sums[16] = {};
        const size_t mask = cols < 16 ? 0 : 15;
        for (size_t c = 0; c < cols; ++c) {
            row[c] = activation_exp_f32(row[c] - mx);
            sums[c & mask] += row[c];
        }
        for (size_t half = 8; half; half /= 2) {
            for (size_t i = 0; i < half; ++i) sums[i] += sums[i + half];
        }
        const float inv = 1.0f / sums[0];
        for (size_t c = 0; c < cols; ++c) row[c] *= inv;
    }
}

namespace {

// The CPU flash operator has distinct vector and scalar exponent rules.
// Preserve its F32 range reduction, Horner FMAs and last two multiplies.
// Inputs are nonpositive because the row maximum has been subtracted.
#if HM_LAYOUT_AVX512
inline __m512 flash_vector_exp(__m512 x) noexcept {
    const auto f = [](float value) { return _mm512_set1_ps(value); };
    const __m512 n = _mm512_maskz_roundscale_ps(
        0xffffu, _mm512_fmadd_ps(x, f(0x1.715476p+0f), f(0.5f)),
        _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    const __m512 r = _mm512_fmadd_ps(n, f(-0x1.62e43p-1f), x);
    __m512 p = _mm512_fmadd_ps(f(0.00828929059f), r, f(0.0418978221f));
    p = _mm512_fmadd_ps(p, r, f(0.166676521f));
    p = _mm512_fmadd_ps(p, r, f(0.499991506f));
    p = _mm512_fmadd_ps(p, r, f(0.999999701f));
    p = _mm512_fmadd_ps(p, r, f(1.0f));
    const __mmask16 valid = _mm512_cmp_ps_mask(n, f(-126.0f), _CMP_GT_OQ);
    const __m512i power = _mm512_maskz_cvttps_epi32(valid, _mm512_add_ps(n, f(126.0f)));
    const __m512 scale = _mm512_castsi512_ps(_mm512_maskz_slli_epi32(0xffffu, power, 23));
    const __m512 res = _mm512_maskz_mul_ps(valid, _mm512_mul_ps(p, scale), f(2.0f));
    const __mmask16 is_nan = _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q);
    return _mm512_mask_blend_ps(is_nan, res, x);
}
#else
inline float flash_vector_exp(float x) noexcept {
    if (std::isnan(x)) return x;
    if (x > 0.0f) return std::numeric_limits<float>::infinity();
    if (x < -88.0f) return 0.0f;
    const float n = std::floor(std::fma(x, 0x1.715476p+0f, 0.5f));
    const float r = std::fma(n, -0x1.62e43p-1f, x);
    float p = std::fma(0.00828929059f, r, 0.0418978221f);
    p = std::fma(p, r, 0.166676521f);
    p = std::fma(p, r, 0.499991506f);
    p = std::fma(p, r, 0.999999701f);
    p = std::fma(p, r, 1.0f);
    if (n <= -126.0f) return 0.0f;
    const auto power = static_cast<uint32_t>(n + 126.0f) << 23;
    return (p * std::bit_cast<float>(power)) * 2.0f;
}
#endif

float flash_weights(float *scores, size_t count, float maximum) noexcept {
    constexpr size_t lanes = 16;
    float sums[lanes] = {};
    size_t i = 0;
#if HM_LAYOUT_AVX512
    __m512 acc = _mm512_setzero_ps();
    for (; i + lanes <= count; i += lanes) {
        const __m512 x = _mm512_sub_ps(_mm512_loadu_ps(scores + i), _mm512_set1_ps(maximum));
        const __m512 weights = flash_vector_exp(x);
        _mm512_storeu_ps(scores + i, weights);
        acc = _mm512_add_ps(acc, weights);
    }
    _mm512_storeu_ps(sums, acc);
#else
    for (; i + lanes <= count; i += lanes) {
        for (size_t j = 0; j < lanes; ++j) {
            scores[i + j] = flash_vector_exp(scores[i + j] - maximum);
            sums[j] += scores[i + j];
        }
    }
#endif
    for (size_t half = lanes / 2; half; half /= 2) {
        for (size_t j = 0; j < half; ++j) sums[j] += sums[j + half];
    }
    // A scalar tail rounds the library exponential to F32 before summing.
    for (; i < count; ++i) {
        const float x = scores[i] - maximum;
        scores[i] = static_cast<float>(std::exp(static_cast<double>(x)));
        sums[0] += scores[i];
    }
    return sums[0];
}

void sdpa_f32(const ExecPool &pool, const float *q, const float *k, const float *v,
              float *ctx, size_t seq, size_t d, size_t num_heads, float scale) {
    constexpr size_t block = 512;
    const size_t hd = d / num_heads;
    pool.parallel_for(num_heads, [&](size_t, size_t hb, size_t he) {
        alignas(64) float scores[block];
        std::vector<float> part(hd);
        for (size_t h = hb; h < he; ++h) {
            const size_t offset = h * hd;
            for (size_t i = 0; i < seq; ++i) {
                const float *query = q + i * d + offset;
                float *out = ctx + i * d + offset;
                std::fill_n(out, hd, 0.0f);
                float maximum = -std::numeric_limits<float>::infinity();
                float sum = 0.0f;
                for (size_t first = 0; first < seq; first += block) {
                    const size_t count = std::min(seq - first, block);
                    const float previous = maximum;
                    for (size_t j = 0; j < count; ++j) {
                        const float *key = k + (first + j) * d + offset;
                        float dot = 0.0f;
                        for (size_t m = 0; m < hd; ++m) dot = std::fma(query[m], key[m], dot);
                        scores[j] = dot * scale;
                        if (std::isnan(scores[j]) || scores[j] > maximum) maximum = scores[j];
                    }
                    const float weight_sum = flash_weights(scores, count, maximum);
                    const float rescale = first ? std::exp(previous - maximum) : 0.0f;
                    sum = std::fma(rescale, sum, weight_sum);
                    if (first) {
                        for (size_t m = 0; m < hd; ++m) out[m] *= rescale;
                    }
                    // Each value GEMM adds its first panel to the existing
                    // unnormalized context, then adds each remaining panel.
                    const size_t panel = count > 192 && count < 384 ? (count + 1) / 2 : 192;
                    for (size_t j = 0; j < count; j += panel) {
                        gemm_nn_f32_strided(scores + j, count, v + (first + j) * d + offset, d,
                                            part.data(), hd, 1, hd, std::min(panel, count - j), nullptr);
                        for (size_t m = 0; m < hd; ++m) out[m] += part[m];
                    }
                }
                const float inv = 1.0f / sum;
                for (size_t m = 0; m < hd; ++m) out[m] *= inv;
            }
        }
    });
}

} // namespace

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
                        float *out, bool transposed_input,
                        const float *packed_wq,
                        const float *packed_wk,
                        const float *packed_wv,
                        const float *packed_wo) {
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
    // Torch projects the transposed encoder feature map with matmul +
    // bias. Contiguous decoder inputs use addmm, which adds bias earlier.
    auto project = [&](const float *input, const float *weight, const float *bias,
                       const float *packed_w, float *output) {
        linear_f32(pool, input, weight, transposed_input ? nullptr : bias, output, seq, d, d,
                   Act::None, packed_w);
        if (transposed_input && bias) {
            for (size_t i = 0; i < seq; ++i) {
                for (size_t j = 0; j < d; ++j) output[i * d + j] += bias[j];
            }
        }
    };
    project(qk_ptr, wq, bq, packed_wq, q.data());
    project(qk_ptr, wk, bk, packed_wk, k.data());
    project(x, wv, bv, packed_wv, v.data());

    sdpa_f32(pool, q.data(), k.data(), v.data(), ctx.data(), seq, d, num_heads, scale);

    linear_f32(pool, ctx.data(), wo, bo, out, seq, d, d, Act::None, packed_wo);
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

    const size_t count = num_levels * num_points;
    pool.parallel_for(num_queries, [&](size_t, size_t qb, size_t qe) {
        std::vector<float> sample(head_dim);
        for (size_t q = qb; q < qe; ++q) {
            for (size_t h = 0; h < num_heads; ++h) {
                float *dst = out + q * d_model + h * head_dim;
                std::fill_n(dst, head_dim, 0.0f);
                // For 12 terms the CPU sum consumes the four scalar tail
                // entries before the eight vector entries.
                for (size_t step = 0; step < count; ++step) {
                    const size_t t = count == 12 ? (step + 8) % 12 : step;
                    const size_t l = t / num_points;
                    const auto [height, width] = spatial_shapes[l];
                    const size_t idx = (q * num_heads + h) * count + t;
                    const auto unnormalize = [](float location, size_t size) {
                        const float grid = 2.0f * location - 1.0f;
                        return std::fma(grid + 1.0f, static_cast<float>(size) * 0.5f, -0.5f);
                    };
                    const float x = unnormalize(sampling_locations[2 * idx], width);
                    const float y = unnormalize(sampling_locations[2 * idx + 1], height);
                    if (!std::isfinite(x) || !std::isfinite(y)) {
                        std::fill_n(dst, head_dim, std::numeric_limits<float>::quiet_NaN());
                        continue;
                    }
                    std::fill(sample.begin(), sample.end(), 0.0f);
                    if (x >= -1.0f && x < static_cast<float>(width) &&
                        y >= -1.0f && y < static_cast<float>(height)) {
                        const int64_t x0 = static_cast<int64_t>(std::floor(x));
                        const int64_t y0 = static_cast<int64_t>(std::floor(y));
                        const float dx = x - static_cast<float>(x0);
                        const float dy = y - static_cast<float>(y0);
                        auto corner = [&](int64_t py, int64_t px, float weight) {
                            if (py < 0 || px < 0 || static_cast<size_t>(py) >= height ||
                                static_cast<size_t>(px) >= width) return;
                            const size_t pos = level_offsets[l] + static_cast<size_t>(py) * width +
                                               static_cast<size_t>(px);
                            const float *v = value + pos * d_model + h * head_dim;
                            for (size_t m = 0; m < head_dim; ++m) {
                                sample[m] = std::fma(weight, v[m], sample[m]);
                            }
                        };
                        corner(y0, x0, (1 - dx) * (1 - dy));
                        corner(y0, x0 + 1, dx * (1 - dy));
                        corner(y0 + 1, x0, (1 - dx) * dy);
                        corner(y0 + 1, x0 + 1, dx * dy);
                    }
                    // The sampling result and the attention product are
                    // separately materialized F32 tensors in the reference (-ffp-contract=off).
                    for (size_t m = 0; m < head_dim; ++m) {
                        dst[m] += sample[m] * attention_weights[idx];
                    }
                }
            }
        }
    });
}

} // namespace hm::layout::ops
