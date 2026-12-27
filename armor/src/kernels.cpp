#include "kernels.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>
#include <vector>

namespace hm::kernels {

namespace {

#if defined(__linux__) && defined(_OPENMP)
struct OpenMpAffinityDefaults {
    OpenMpAffinityDefaults() {
        if (!std::getenv("OMP_PLACES")) ::setenv("OMP_PLACES", "cores", 0);
        if (!std::getenv("OMP_PROC_BIND")) ::setenv("OMP_PROC_BIND", "close", 0);
    }
};
const OpenMpAffinityDefaults kOpenMpAffinityDefaults;
#endif

inline __m512bh load_bf16(const uint16_t *p) {
    return reinterpret_cast<__m512bh>(_mm512_loadu_si512(reinterpret_cast<const void *>(p)));
}

#ifdef _OPENMP
inline float dot_bf16_scalar(const uint16_t *a, const uint16_t *b, int k) {
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) sum += bf16_to_f32(a[i]) * bf16_to_f32(b[i]);
    return sum;
}
#endif

inline __m512 exp512_fast(__m512 x) {
    const __m512 lo = _mm512_set1_ps(-87.0f);
    const __m512 hi = _mm512_set1_ps(88.0f);
    x = _mm512_max_ps(lo, _mm512_min_ps(hi, x));
    const __m512 log2e = _mm512_set1_ps(1.4426950408889634f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo = _mm512_set1_ps(1.428606765330187e-6f);
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e),
                                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, ln2_hi, x);
    r = _mm512_fnmadd_ps(n, ln2_lo, r);
    __m512 p = _mm512_set1_ps(1.0f / 720.0f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 120.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(p, n);
}

inline __m512 silu_mul512(__m512 v, __m512 y) {
    const __m512 zero = _mm512_setzero_ps();
    const __m512 one = _mm512_set1_ps(1.0f);
    __m512 av = _mm512_castsi512_ps(
        _mm512_and_si512(_mm512_castps_si512(v), _mm512_set1_epi32(0x7fffffff)));
    __m512 e = exp512_fast(_mm512_sub_ps(zero, av));
    __mmask16 pos = _mm512_cmp_ps_mask(v, zero, _CMP_GE_OQ);
    __m512 num = _mm512_mask_blend_ps(pos, e, one);
    __m512 sig = _mm512_div_ps(num, _mm512_add_ps(one, e));
    return _mm512_mul_ps(_mm512_mul_ps(v, sig), y);
}

inline __mmask16 sub_mask(int rem, int offset) {
    int left = rem - offset;
    if (left >= 16) return __mmask16(0xFFFFu);
    if (left <= 0) return __mmask16(0);
    return __mmask16((1u << left) - 1u);
}

// Accumulate a K-chunk [kp0 .. kp0 + k_len) for 12 rows x 32 cols into o0/o1.
// Register budget: 24 ZMM accumulators + 2 ZMM weights + 4 ZMM broadcasts = 30/32 ZMMs (2 spare).
// Strictly ascending kp order preserves 0-ULP accumulation against unblocked VDPBF16PS.
// noinline ensures isolated ZMM register allocation with zero spills.
__attribute__((noinline))
void kernel_12x32_kchunk(const uint32_t *__restrict ap_chunk, const uint16_t *__restrict w_chunk,
                         int k_len, bool zero_init, __m512 *__restrict o0,
                         __m512 *__restrict o1) {
    __m512 c00 = zero_init ? _mm512_setzero_ps() : o0[0];
    __m512 c01 = zero_init ? _mm512_setzero_ps() : o1[0];
    __m512 c10 = zero_init ? _mm512_setzero_ps() : o0[1];
    __m512 c11 = zero_init ? _mm512_setzero_ps() : o1[1];
    __m512 c20 = zero_init ? _mm512_setzero_ps() : o0[2];
    __m512 c21 = zero_init ? _mm512_setzero_ps() : o1[2];
    __m512 c30 = zero_init ? _mm512_setzero_ps() : o0[3];
    __m512 c31 = zero_init ? _mm512_setzero_ps() : o1[3];
    __m512 c40 = zero_init ? _mm512_setzero_ps() : o0[4];
    __m512 c41 = zero_init ? _mm512_setzero_ps() : o1[4];
    __m512 c50 = zero_init ? _mm512_setzero_ps() : o0[5];
    __m512 c51 = zero_init ? _mm512_setzero_ps() : o1[5];
    __m512 c60 = zero_init ? _mm512_setzero_ps() : o0[6];
    __m512 c61 = zero_init ? _mm512_setzero_ps() : o1[6];
    __m512 c70 = zero_init ? _mm512_setzero_ps() : o0[7];
    __m512 c71 = zero_init ? _mm512_setzero_ps() : o1[7];
    __m512 c80 = zero_init ? _mm512_setzero_ps() : o0[8];
    __m512 c81 = zero_init ? _mm512_setzero_ps() : o1[8];
    __m512 c90 = zero_init ? _mm512_setzero_ps() : o0[9];
    __m512 c91 = zero_init ? _mm512_setzero_ps() : o1[9];
    __m512 ca0 = zero_init ? _mm512_setzero_ps() : o0[10];
    __m512 ca1 = zero_init ? _mm512_setzero_ps() : o1[10];
    __m512 cb0 = zero_init ? _mm512_setzero_ps() : o0[11];
    __m512 cb1 = zero_init ? _mm512_setzero_ps() : o1[11];

    const uint32_t *ap = ap_chunk;
    const uint16_t *wp = w_chunk;
    for (int kp = 0; kp < k_len; ++kp, ap += kPackM, wp += 64) {
        const __m512bh w0 = load_bf16(wp);
        const __m512bh w1 = load_bf16(wp + 32);

        __m512bh b0 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[0])));
        __m512bh b1 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[1])));
        __m512bh b2 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[2])));
        __m512bh b3 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[3])));
        c00 = _mm512_dpbf16_ps(c00, b0, w0); c01 = _mm512_dpbf16_ps(c01, b0, w1);
        c10 = _mm512_dpbf16_ps(c10, b1, w0); c11 = _mm512_dpbf16_ps(c11, b1, w1);
        c20 = _mm512_dpbf16_ps(c20, b2, w0); c21 = _mm512_dpbf16_ps(c21, b2, w1);
        c30 = _mm512_dpbf16_ps(c30, b3, w0); c31 = _mm512_dpbf16_ps(c31, b3, w1);

        b0 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[4])));
        b1 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[5])));
        b2 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[6])));
        b3 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[7])));
        c40 = _mm512_dpbf16_ps(c40, b0, w0); c41 = _mm512_dpbf16_ps(c41, b0, w1);
        c50 = _mm512_dpbf16_ps(c50, b1, w0); c51 = _mm512_dpbf16_ps(c51, b1, w1);
        c60 = _mm512_dpbf16_ps(c60, b2, w0); c61 = _mm512_dpbf16_ps(c61, b2, w1);
        c70 = _mm512_dpbf16_ps(c70, b3, w0); c71 = _mm512_dpbf16_ps(c71, b3, w1);

        b0 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[8])));
        b1 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[9])));
        b2 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[10])));
        b3 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[11])));
        c80 = _mm512_dpbf16_ps(c80, b0, w0); c81 = _mm512_dpbf16_ps(c81, b0, w1);
        c90 = _mm512_dpbf16_ps(c90, b1, w0); c91 = _mm512_dpbf16_ps(c91, b1, w1);
        ca0 = _mm512_dpbf16_ps(ca0, b2, w0); ca1 = _mm512_dpbf16_ps(ca1, b2, w1);
        cb0 = _mm512_dpbf16_ps(cb0, b3, w0); cb1 = _mm512_dpbf16_ps(cb1, b3, w1);
    }

    o0[0] = c00;  o1[0] = c01;  o0[1] = c10;  o1[1] = c11;
    o0[2] = c20;  o1[2] = c21;  o0[3] = c30;  o1[3] = c31;
    o0[4] = c40;  o1[4] = c41;  o0[5] = c50;  o1[5] = c51;
    o0[6] = c60;  o1[6] = c61;  o0[7] = c70;  o1[7] = c71;
    o0[8] = c80;  o1[8] = c81;  o0[9] = c90;  o1[9] = c91;
    o0[10] = ca0; o1[10] = ca1; o0[11] = cb0; o1[11] = cb1;
}

// Direct full-K 12x32 sweep storing straight from ZMM accumulators into C[12, ldc].
// Eliminates all stack accumulator buffers for K <= 2048 projections.
__attribute__((noinline))
void kernel_12x32_full_store(const uint32_t *__restrict ap_strip,
                             const uint16_t *__restrict w_tile, int k_pairs,
                             float *__restrict c_base, size_t ldc, __mmask16 mask0,
                             __mmask16 mask1) {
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

    const uint32_t *ap = ap_strip;
    const uint16_t *wp = w_tile;
    for (int kp = 0; kp < k_pairs; ++kp, ap += kPackM, wp += 64) {
        const __m512bh w0 = load_bf16(wp);
        const __m512bh w1 = load_bf16(wp + 32);

        __m512bh b0 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[0])));
        __m512bh b1 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[1])));
        __m512bh b2 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[2])));
        __m512bh b3 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[3])));
        c00 = _mm512_dpbf16_ps(c00, b0, w0); c01 = _mm512_dpbf16_ps(c01, b0, w1);
        c10 = _mm512_dpbf16_ps(c10, b1, w0); c11 = _mm512_dpbf16_ps(c11, b1, w1);
        c20 = _mm512_dpbf16_ps(c20, b2, w0); c21 = _mm512_dpbf16_ps(c21, b2, w1);
        c30 = _mm512_dpbf16_ps(c30, b3, w0); c31 = _mm512_dpbf16_ps(c31, b3, w1);

        b0 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[4])));
        b1 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[5])));
        b2 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[6])));
        b3 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[7])));
        c40 = _mm512_dpbf16_ps(c40, b0, w0); c41 = _mm512_dpbf16_ps(c41, b0, w1);
        c50 = _mm512_dpbf16_ps(c50, b1, w0); c51 = _mm512_dpbf16_ps(c51, b1, w1);
        c60 = _mm512_dpbf16_ps(c60, b2, w0); c61 = _mm512_dpbf16_ps(c61, b2, w1);
        c70 = _mm512_dpbf16_ps(c70, b3, w0); c71 = _mm512_dpbf16_ps(c71, b3, w1);

        b0 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[8])));
        b1 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[9])));
        b2 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[10])));
        b3 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[11])));
        c80 = _mm512_dpbf16_ps(c80, b0, w0); c81 = _mm512_dpbf16_ps(c81, b0, w1);
        c90 = _mm512_dpbf16_ps(c90, b1, w0); c91 = _mm512_dpbf16_ps(c91, b1, w1);
        ca0 = _mm512_dpbf16_ps(ca0, b2, w0); ca1 = _mm512_dpbf16_ps(ca1, b2, w1);
        cb0 = _mm512_dpbf16_ps(cb0, b3, w0); cb1 = _mm512_dpbf16_ps(cb1, b3, w1);
    }

    auto store_row = [&](size_t r, __m512 v0, __m512 v1) {
        float *dst = c_base + r * ldc;
        _mm512_mask_storeu_ps(dst, mask0, v0);
        if (mask1) _mm512_mask_storeu_ps(dst + 16, mask1, v1);
    };
    store_row(0, c00, c01);  store_row(1, c10, c11);  store_row(2, c20, c21);
    store_row(3, c30, c31);  store_row(4, c40, c41);  store_row(5, c50, c51);
    store_row(6, c60, c61);  store_row(7, c70, c71);  store_row(8, c80, c81);
    store_row(9, c90, c91);  store_row(10, ca0, ca1); store_row(11, cb0, cb1);
}

template <int R>
__attribute__((noinline))
void kernel_rx32_kchunk(const uint32_t *__restrict ap_chunk, const uint16_t *__restrict w_chunk,
                        int k_len, bool zero_init, __m512 *__restrict o0,
                        __m512 *__restrict o1) {
    static_assert(R >= 1 && R <= 11);
    auto init0 = [&](int r) { return zero_init ? _mm512_setzero_ps() : o0[r]; };
    auto init1 = [&](int r) { return zero_init ? _mm512_setzero_ps() : o1[r]; };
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
    if constexpr (R > 0) { c00 = init0(0); c01 = init1(0); }
    if constexpr (R > 1) { c10 = init0(1); c11 = init1(1); }
    if constexpr (R > 2) { c20 = init0(2); c21 = init1(2); }
    if constexpr (R > 3) { c30 = init0(3); c31 = init1(3); }
    if constexpr (R > 4) { c40 = init0(4); c41 = init1(4); }
    if constexpr (R > 5) { c50 = init0(5); c51 = init1(5); }
    if constexpr (R > 6) { c60 = init0(6); c61 = init1(6); }
    if constexpr (R > 7) { c70 = init0(7); c71 = init1(7); }
    if constexpr (R > 8) { c80 = init0(8); c81 = init1(8); }
    if constexpr (R > 9) { c90 = init0(9); c91 = init1(9); }
    if constexpr (R > 10) { ca0 = init0(10); ca1 = init1(10); }

    const uint32_t *ap = ap_chunk;
    const uint16_t *wp = w_chunk;
    for (int kp = 0; kp < k_len; ++kp, ap += kPackM, wp += 64) {
        const __m512bh w0 = load_bf16(wp);
        const __m512bh w1 = load_bf16(wp + 32);
        auto step = [&](int r, __m512 &a0, __m512 &a1) {
            __m512bh bv = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[r])));
            a0 = _mm512_dpbf16_ps(a0, bv, w0);
            a1 = _mm512_dpbf16_ps(a1, bv, w1);
        };
        if constexpr (R > 0) step(0, c00, c01);
        if constexpr (R > 1) step(1, c10, c11);
        if constexpr (R > 2) step(2, c20, c21);
        if constexpr (R > 3) step(3, c30, c31);
        if constexpr (R > 4) step(4, c40, c41);
        if constexpr (R > 5) step(5, c50, c51);
        if constexpr (R > 6) step(6, c60, c61);
        if constexpr (R > 7) step(7, c70, c71);
        if constexpr (R > 8) step(8, c80, c81);
        if constexpr (R > 9) step(9, c90, c91);
        if constexpr (R > 10) step(10, ca0, ca1);
    }

    if constexpr (R > 0) { o0[0] = c00; o1[0] = c01; }
    if constexpr (R > 1) { o0[1] = c10; o1[1] = c11; }
    if constexpr (R > 2) { o0[2] = c20; o1[2] = c21; }
    if constexpr (R > 3) { o0[3] = c30; o1[3] = c31; }
    if constexpr (R > 4) { o0[4] = c40; o1[4] = c41; }
    if constexpr (R > 5) { o0[5] = c50; o1[5] = c51; }
    if constexpr (R > 6) { o0[6] = c60; o1[6] = c61; }
    if constexpr (R > 7) { o0[7] = c70; o1[7] = c71; }
    if constexpr (R > 8) { o0[8] = c80; o1[8] = c81; }
    if constexpr (R > 9) { o0[9] = c90; o1[9] = c91; }
    if constexpr (R > 10) { o0[10] = ca0; o1[10] = ca1; }
}

template <int R>
__attribute__((noinline))
void kernel_rx32_full_store(const uint32_t *__restrict ap_strip,
                            const uint16_t *__restrict w_tile, int k_pairs,
                            float *__restrict c_base, size_t ldc, __mmask16 mask0,
                            __mmask16 mask1) {
    static_assert(R >= 1 && R <= 11);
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

    const uint32_t *ap = ap_strip;
    const uint16_t *wp = w_tile;
    for (int kp = 0; kp < k_pairs; ++kp, ap += kPackM, wp += 64) {
        const __m512bh w0 = load_bf16(wp);
        const __m512bh w1 = load_bf16(wp + 32);
        auto step = [&](int r, __m512 &a0, __m512 &a1) {
            __m512bh bv = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[r])));
            a0 = _mm512_dpbf16_ps(a0, bv, w0);
            a1 = _mm512_dpbf16_ps(a1, bv, w1);
        };
        if constexpr (R > 0) step(0, c00, c01);
        if constexpr (R > 1) step(1, c10, c11);
        if constexpr (R > 2) step(2, c20, c21);
        if constexpr (R > 3) step(3, c30, c31);
        if constexpr (R > 4) step(4, c40, c41);
        if constexpr (R > 5) step(5, c50, c51);
        if constexpr (R > 6) step(6, c60, c61);
        if constexpr (R > 7) step(7, c70, c71);
        if constexpr (R > 8) step(8, c80, c81);
        if constexpr (R > 9) step(9, c90, c91);
        if constexpr (R > 10) step(10, ca0, ca1);
    }

    auto store_row = [&](size_t r, __m512 v0, __m512 v1) {
        float *dst = c_base + r * ldc;
        _mm512_mask_storeu_ps(dst, mask0, v0);
        if (mask1) _mm512_mask_storeu_ps(dst + 16, mask1, v1);
    };
    if constexpr (R > 0) store_row(0, c00, c01);
    if constexpr (R > 1) store_row(1, c10, c11);
    if constexpr (R > 2) store_row(2, c20, c21);
    if constexpr (R > 3) store_row(3, c30, c31);
    if constexpr (R > 4) store_row(4, c40, c41);
    if constexpr (R > 5) store_row(5, c50, c51);
    if constexpr (R > 6) store_row(6, c60, c61);
    if constexpr (R > 7) store_row(7, c70, c71);
    if constexpr (R > 8) store_row(8, c80, c81);
    if constexpr (R > 9) store_row(9, c90, c91);
    if constexpr (R > 10) store_row(10, ca0, ca1);
}

inline void dispatch_rx32_kchunk(const uint32_t *ap_chunk, const uint16_t *w_chunk, int k_len,
                                 int rows, bool zero_init, __m512 o0[kPackM], __m512 o1[kPackM]) {
    switch (rows) {
    case 12: kernel_12x32_kchunk(ap_chunk, w_chunk, k_len, zero_init, o0, o1); break;
    case 11: kernel_rx32_kchunk<11>(ap_chunk, w_chunk, k_len, zero_init, o0, o1); break;
    case 10: kernel_rx32_kchunk<10>(ap_chunk, w_chunk, k_len, zero_init, o0, o1); break;
    case 9: kernel_rx32_kchunk<9>(ap_chunk, w_chunk, k_len, zero_init, o0, o1); break;
    case 8: kernel_rx32_kchunk<8>(ap_chunk, w_chunk, k_len, zero_init, o0, o1); break;
    case 7: kernel_rx32_kchunk<7>(ap_chunk, w_chunk, k_len, zero_init, o0, o1); break;
    case 6: kernel_rx32_kchunk<6>(ap_chunk, w_chunk, k_len, zero_init, o0, o1); break;
    case 5: kernel_rx32_kchunk<5>(ap_chunk, w_chunk, k_len, zero_init, o0, o1); break;
    case 4: kernel_rx32_kchunk<4>(ap_chunk, w_chunk, k_len, zero_init, o0, o1); break;
    case 3: kernel_rx32_kchunk<3>(ap_chunk, w_chunk, k_len, zero_init, o0, o1); break;
    case 2: kernel_rx32_kchunk<2>(ap_chunk, w_chunk, k_len, zero_init, o0, o1); break;
    case 1: kernel_rx32_kchunk<1>(ap_chunk, w_chunk, k_len, zero_init, o0, o1); break;
    default: break;
    }
}

inline void dispatch_rx32_full_store(const uint32_t *ap_strip, const uint16_t *w_tile, int k_pairs,
                                     int rows, float *c_base, size_t ldc, __mmask16 mask0,
                                     __mmask16 mask1) {
    switch (rows) {
    case 12: kernel_12x32_full_store(ap_strip, w_tile, k_pairs, c_base, ldc, mask0, mask1); break;
    case 11: kernel_rx32_full_store<11>(ap_strip, w_tile, k_pairs, c_base, ldc, mask0, mask1); break;
    case 10: kernel_rx32_full_store<10>(ap_strip, w_tile, k_pairs, c_base, ldc, mask0, mask1); break;
    case 9: kernel_rx32_full_store<9>(ap_strip, w_tile, k_pairs, c_base, ldc, mask0, mask1); break;
    case 8: kernel_rx32_full_store<8>(ap_strip, w_tile, k_pairs, c_base, ldc, mask0, mask1); break;
    case 7: kernel_rx32_full_store<7>(ap_strip, w_tile, k_pairs, c_base, ldc, mask0, mask1); break;
    case 6: kernel_rx32_full_store<6>(ap_strip, w_tile, k_pairs, c_base, ldc, mask0, mask1); break;
    case 5: kernel_rx32_full_store<5>(ap_strip, w_tile, k_pairs, c_base, ldc, mask0, mask1); break;
    case 4: kernel_rx32_full_store<4>(ap_strip, w_tile, k_pairs, c_base, ldc, mask0, mask1); break;
    case 3: kernel_rx32_full_store<3>(ap_strip, w_tile, k_pairs, c_base, ldc, mask0, mask1); break;
    case 2: kernel_rx32_full_store<2>(ap_strip, w_tile, k_pairs, c_base, ldc, mask0, mask1); break;
    case 1: kernel_rx32_full_store<1>(ap_strip, w_tile, k_pairs, c_base, ldc, mask0, mask1); break;
    default: break;
    }
}

inline void store_swiglu_strip_n32(uint32_t *dst_base, int rows, int local_pairs, __mmask16 mask0,
                                   __mmask16 mask1, const __m512 u0[kPackM],
                                   const __m512 u1[kPackM], const __m512 v0[kPackM],
                                   const __m512 v1[kPackM]) {
    alignas(64) uint32_t packed_row[16];
    for (int r = 0; r < rows; ++r) {
        __m512 y0 = _mm512_maskz_mov_ps(mask0, silu_mul512(u0[r], v0[r]));
        __m512 y1 = _mm512_maskz_mov_ps(mask1, silu_mul512(u1[r], v1[r]));
        __m256i b0 = reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(y0));
        __m256i b1 = reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(y1));
        _mm256_store_si256(reinterpret_cast<__m256i *>(packed_row), b0);
        _mm256_store_si256(reinterpret_cast<__m256i *>(packed_row + 8), b1);
        for (int lp = 0; lp < local_pairs; ++lp) {
            dst_base[size_t(lp) * size_t(kPackM) + size_t(r)] = packed_row[lp];
        }
    }
    for (int r = rows; r < kPackM; ++r) {
        for (int lp = 0; lp < local_pairs; ++lp) {
            dst_base[size_t(lp) * size_t(kPackM) + size_t(r)] = 0u;
        }
    }
}

} // namespace

int default_threads() {
    if (const char *env = std::getenv("HALOMESH_ARMOR_THREADS"); env && *env) {
        char *end = nullptr;
        long val = std::strtol(env, &end, 10);
        if (end != env && *end == '\0' && val >= 1 &&
            val <= long(pool::BoundedSpinBarrier::kMaxParticipants)) {
            return int(val);
        }
    }
    const pool::CpuTopology topo = pool::detect_cpu_topology();
    return int(std::clamp<size_t>(topo.allowed_physical_cores.size(), 1,
                                  pool::BoundedSpinBarrier::kMaxParticipants));
}

size_t packed_bf16_elems(int n, int k) {
    if (n <= 0 || k <= 0) return 0;
    const size_t n_pad = size_t((n + kPackN - 1) / kPackN) * size_t(kPackN);
    const size_t k_pad = size_t((k + 1) / 2) * 2u;
    return n_pad * k_pad;
}

size_t packed_a_strip_stride_u32(int k) {
    if (k <= 0) return 0;
    const size_t k_pairs = size_t((k + 1) / 2);
    const size_t raw = k_pairs * size_t(kPackM);
    // Align each strip to 64 bytes (16 u32) and shift off 2 KiB / 4 KiB L1D set-index aliases.
    size_t aligned = ((raw + 15u) / 16u) * 16u;
    if ((aligned & 511u) == 0u) aligned += 16u;
    return aligned;
}

size_t packed_a_u32_elems(int m, int k) {
    if (m <= 0 || k <= 0) return 0;
    const size_t strips = size_t((m + kPackM - 1) / kPackM);
    return strips * packed_a_strip_stride_u32(k);
}

// Layout: [n_tile (32 cols)][k_pair (k_pad/2)][subtile 0..1 (16 cols)][16 lanes x 2 bf16]
// Every 64-byte line holds 16 output columns x 2 K-elements for direct VDPBF16PS.
void pack_bf16_concat_n32k2(const WeightSlice *slices, size_t n_slices, uint16_t *dst, int k) {
    if (k <= 0 || !slices || n_slices == 0) return;
    int total_n = 0;
    for (size_t i = 0; i < n_slices; ++i) total_n += slices[i].n;
    if (total_n <= 0) return;
    const int n_tiles = (total_n + kPackN - 1) / kPackN;
    const int k_pairs = (k + 1) / 2;
    auto row_ptr = [&](int col) -> const uint16_t * {
        int off = col;
        for (size_t i = 0; i < n_slices; ++i) {
            if (off < slices[i].n) return slices[i].w + size_t(off) * size_t(k);
            off -= slices[i].n;
        }
        return nullptr;
    };
    uint16_t *out = dst;
    for (int nt = 0; nt < n_tiles; ++nt) {
        const int n0 = nt * kPackN;
        const uint16_t *rows[kPackN];
        for (int c = 0; c < kPackN; ++c) rows[c] = (n0 + c < total_n) ? row_ptr(n0 + c) : nullptr;
        for (int kp = 0; kp < k_pairs; ++kp) {
            const int g0 = kp * 2;
            const int g1 = g0 + 1;
            for (int sub = 0; sub < 2; ++sub) {
                const int base = sub * 16;
                for (int lane = 0; lane < 16; ++lane) {
                    const uint16_t *row = rows[base + lane];
                    if (row) {
                        out[lane * 2 + 0] = (g0 < k) ? row[g0] : 0u;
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

void pack_bf16_n32k2(const uint16_t *w, uint16_t *dst, int n, int k) {
    WeightSlice s{w, n};
    pack_bf16_concat_n32k2(&s, 1, dst, k);
}

void pack_bf16_kslice_n32k2(const uint16_t *w, uint16_t *dst, int n, int k_total, int k_begin,
                            int k_len) {
    if (n <= 0 || k_total <= 0 || k_begin < 0 || (k_begin & 1) || k_len <= 0 ||
        k_len > k_total - k_begin)
        throw std::invalid_argument("invalid or unaligned BF16 K slice");
    const int n_tiles = (n + kPackN - 1) / kPackN;
    const int k_pairs = (k_len + 1) / 2;
    uint16_t *out = dst;
    for (int nt = 0; nt < n_tiles; ++nt) {
        const int n0 = nt * kPackN;
        const uint16_t *rows[kPackN];
        for (int c = 0; c < kPackN; ++c) {
            rows[c] = (n0 + c < n) ? (w + size_t(n0 + c) * size_t(k_total) + size_t(k_begin))
                                   : nullptr;
        }
        for (int kp = 0; kp < k_pairs; ++kp) {
            const int g0 = kp * 2;
            const int g1 = g0 + 1;
            for (int sub = 0; sub < 2; ++sub) {
                const int base = sub * 16;
                for (int lane = 0; lane < 16; ++lane) {
                    const uint16_t *row = rows[base + lane];
                    if (row) {
                        out[lane * 2 + 0] = (g0 < k_len) ? row[g0] : 0u;
                        out[lane * 2 + 1] = (g1 < k_len) ? row[g1] : 0u;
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

namespace {

template <typename Fn>
void run_range(int items, int threads, pool::PersistentThreadPool *pool, Fn &&fn) {
    if (items <= 0) return;
    if (pool) {
        pool->parallel_for_checked(items, [&](int /*tid*/, int begin, int end) {
            for (int i = begin; i < end; ++i) fn(i);
        });
        return;
    }
#ifdef _OPENMP
    const int nt = std::max(1, std::min(threads, items));
    if (nt <= 1) {
        for (int i = 0; i < items; ++i) fn(i);
        return;
    }
#pragma omp parallel for schedule(static) num_threads(nt)
    for (int i = 0; i < items; ++i) fn(i);
#else
    (void)threads;
    throw std::invalid_argument("Armor inference requires a persistent thread pool");
#endif
}

void pack_a_m12k2_bf16_impl(const uint16_t *a, uint32_t *dst, int m, int k, int threads,
                            pool::PersistentThreadPool *pool) {
    if (m <= 0 || k <= 0) return;
    const int strips = (m + kPackM - 1) / kPackM;
    const int k_pairs = (k + 1) / 2;
    const size_t strip_stride = packed_a_strip_stride_u32(k);
    const bool odd_k = (k & 1) != 0;
    const int full_pairs = odd_k ? (k_pairs - 1) : k_pairs;
    run_range(strips, threads, pool, [&](int s) {
        const int m0 = s * kPackM;
        const int rows = std::min(kPackM, m - m0);
        uint32_t *out = dst + size_t(s) * strip_stride;
        for (int kp = 0; kp < full_pairs; ++kp) {
            uint32_t *cell = out + size_t(kp) * size_t(kPackM);
            const int off = kp * 2;
            for (int r = 0; r < rows; ++r) {
                uint32_t u;
                std::memcpy(&u, a + size_t(m0 + r) * size_t(k) + size_t(off), 4);
                cell[r] = u;
            }
            for (int r = rows; r < kPackM; ++r) cell[r] = 0u;
        }
        if (odd_k) {
            uint32_t *cell = out + size_t(full_pairs) * size_t(kPackM);
            const int off = full_pairs * 2;
            for (int r = 0; r < rows; ++r) {
                cell[r] = uint32_t(a[size_t(m0 + r) * size_t(k) + size_t(off)]);
            }
            for (int r = rows; r < kPackM; ++r) cell[r] = 0u;
        }
    });
}

void matmul_bf16_packed_ap_cols_impl(const uint32_t *ap, const uint16_t *wp, float *c_chunk, int m,
                                     int n_total, int n_begin, int n_chunk, int ldc, int k,
                                     int threads, pool::PersistentThreadPool *pool) {
    if (m <= 0 || n_total <= 0 || n_chunk <= 0 || k <= 0) return;
    if (n_begin < 0 || (n_begin % kPackN) != 0 || n_begin + n_chunk > n_total || ldc < n_chunk) {
        return;
    }
    const int tile_begin = n_begin / kPackN;
    const int chunk_tiles = (n_chunk + kPackN - 1) / kPackN;
    const int k_pairs = (k + 1) / 2;
    const int strips = (m + kPackM - 1) / kPackM;
    const size_t w_tile_stride = size_t(kPackN) * size_t(k_pairs) * 2u;
    const size_t a_strip_stride = packed_a_strip_stride_u32(k);
    const bool single_k_block = (k_pairs <= kBlockKP);

    run_range(chunk_tiles, threads, pool, [&](int lt) {
        const int tile = tile_begin + lt;
        const int col_local = lt * kPackN;
        const int rem_n = n_chunk - col_local;
        const __mmask16 mask0 = sub_mask(rem_n, 0);
        const __mmask16 mask1 = sub_mask(rem_n, 16);
        const uint16_t *w_tile = wp + size_t(tile) * w_tile_stride;

        if (single_k_block) {
            for (int s = 0; s < strips; ++s) {
                const int m0 = s * kPackM;
                const int rows = std::min(kPackM, m - m0);
                const uint32_t *ap_strip = ap + size_t(s) * a_strip_stride;
                float *c_dst = c_chunk + size_t(m0) * size_t(ldc) + size_t(col_local);
                dispatch_rx32_full_store(ap_strip, w_tile, k_pairs, rows, c_dst, size_t(ldc), mask0,
                                         mask1);
            }
        } else {
            for (int s0 = 0; s0 < strips; s0 += kBlockStrips) {
                const int scount = std::min(kBlockStrips, strips - s0);
                alignas(64) __m512 o0[kBlockStrips][kPackM];
                alignas(64) __m512 o1[kBlockStrips][kPackM];
                for (int kp0 = 0; kp0 < k_pairs; kp0 += kBlockKP) {
                    const int k_len = std::min(kBlockKP, k_pairs - kp0);
                    const uint16_t *w_chunk = w_tile + size_t(kp0) * 64u;
                    const bool first = (kp0 == 0);
                    for (int bs = 0; bs < scount; ++bs) {
                        const int s = s0 + bs;
                        const int rows = std::min(kPackM, m - s * kPackM);
                        const uint32_t *ap_chunk =
                            ap + size_t(s) * a_strip_stride + size_t(kp0) * size_t(kPackM);
                        dispatch_rx32_kchunk(ap_chunk, w_chunk, k_len, rows, first, o0[bs], o1[bs]);
                    }
                }
                for (int bs = 0; bs < scount; ++bs) {
                    const int s = s0 + bs;
                    const int m0 = s * kPackM;
                    const int rows = std::min(kPackM, m - m0);
                    for (int r = 0; r < rows; ++r) {
                        float *dst = c_chunk + size_t(m0 + r) * size_t(ldc) + size_t(col_local);
                        _mm512_mask_storeu_ps(dst, mask0, o0[bs][r]);
                        if (mask1) _mm512_mask_storeu_ps(dst + 16, mask1, o1[bs][r]);
                    }
                }
            }
        }
    });
}

void ffn_swiglu_pack_a_impl(const uint32_t *ap, const uint16_t *w1p, const uint16_t *w3p,
                            uint32_t *ap_next, int m, int inter, int hidden, int threads,
                            pool::PersistentThreadPool *pool) {
    if (m <= 0 || inter <= 0 || hidden <= 0) return;
    const int n_tiles = (inter + kPackN - 1) / kPackN;
    const int k_pairs = (hidden + 1) / 2;
    const int strips = (m + kPackM - 1) / kPackM;
    const size_t w_tile_stride = size_t(kPackN) * size_t(k_pairs) * 2u;
    const size_t a_strip_stride = packed_a_strip_stride_u32(hidden);
    const size_t next_strip_stride = packed_a_strip_stride_u32(inter);
    const bool single_k_block = (k_pairs <= kBlockKP);

    run_range(n_tiles, threads, pool, [&](int tile) {
        const int n0 = tile * kPackN;
        const int rem_n = inter - n0;
        const int local_pairs = std::min(16, (rem_n + 1) / 2);
        const uint16_t *w1_tile = w1p + size_t(tile) * w_tile_stride;
        const uint16_t *w3_tile = w3p + size_t(tile) * w_tile_stride;
        const __mmask16 mask0 = sub_mask(rem_n, 0);
        const __mmask16 mask1 = sub_mask(rem_n, 16);

        if (single_k_block) {
            alignas(64) __m512 u0[kPackM], u1[kPackM];
            alignas(64) __m512 v0[kPackM], v1[kPackM];
            for (int s = 0; s < strips; ++s) {
                const int m0 = s * kPackM;
                const int rows = std::min(kPackM, m - m0);
                const uint32_t *ap_strip = ap + size_t(s) * a_strip_stride;
                dispatch_rx32_kchunk(ap_strip, w1_tile, k_pairs, rows, true, u0, u1);
                dispatch_rx32_kchunk(ap_strip, w3_tile, k_pairs, rows, true, v0, v1);
                uint32_t *dst_base = ap_next + size_t(s) * next_strip_stride +
                                     size_t(tile * 16) * size_t(kPackM);
                store_swiglu_strip_n32(dst_base, rows, local_pairs, mask0, mask1, u0, u1, v0, v1);
            }
        } else {
            for (int s0 = 0; s0 < strips; s0 += kBlockStrips) {
                const int scount = std::min(kBlockStrips, strips - s0);
                alignas(64) __m512 u0[kBlockStrips][kPackM], u1[kBlockStrips][kPackM];
                alignas(64) __m512 v0[kBlockStrips][kPackM], v1[kBlockStrips][kPackM];
                for (int kp0 = 0; kp0 < k_pairs; kp0 += kBlockKP) {
                    const int k_len = std::min(kBlockKP, k_pairs - kp0);
                    const uint16_t *w1_chunk = w1_tile + size_t(kp0) * 64u;
                    const uint16_t *w3_chunk = w3_tile + size_t(kp0) * 64u;
                    const bool first = (kp0 == 0);
                    for (int bs = 0; bs < scount; ++bs) {
                        const int s = s0 + bs;
                        const int rows = std::min(kPackM, m - s * kPackM);
                        const uint32_t *ap_chunk =
                            ap + size_t(s) * a_strip_stride + size_t(kp0) * size_t(kPackM);
                        dispatch_rx32_kchunk(ap_chunk, w1_chunk, k_len, rows, first, u0[bs],
                                             u1[bs]);
                    }
                    for (int bs = 0; bs < scount; ++bs) {
                        const int s = s0 + bs;
                        const int rows = std::min(kPackM, m - s * kPackM);
                        const uint32_t *ap_chunk =
                            ap + size_t(s) * a_strip_stride + size_t(kp0) * size_t(kPackM);
                        dispatch_rx32_kchunk(ap_chunk, w3_chunk, k_len, rows, first, v0[bs],
                                             v1[bs]);
                    }
                }
                for (int bs = 0; bs < scount; ++bs) {
                    const int s = s0 + bs;
                    const int m0 = s * kPackM;
                    const int rows = std::min(kPackM, m - m0);
                    uint32_t *dst_base = ap_next + size_t(s) * next_strip_stride +
                                         size_t(tile * 16) * size_t(kPackM);
                    store_swiglu_strip_n32(dst_base, rows, local_pairs, mask0, mask1, u0[bs],
                                           u1[bs], v0[bs], v1[bs]);
                }
            }
        }
    });
}

} // namespace

void pack_a_m12k2_bf16(const uint16_t *a, uint32_t *dst, int m, int k, int threads) {
    pack_a_m12k2_bf16_impl(a, dst, m, k, threads, nullptr);
}

void pack_a_m12k2_bf16(const uint16_t *a, uint32_t *dst, int m, int k,
                       pool::PersistentThreadPool *pool) {
    pack_a_m12k2_bf16_impl(a, dst, m, k, 1, pool);
}

void matmul_bf16_packed_ap_cols(const uint32_t *ap, const uint16_t *wp, float *c_chunk, int m,
                                int n_total, int n_begin, int n_chunk, int ldc, int k,
                                int threads) {
    matmul_bf16_packed_ap_cols_impl(ap, wp, c_chunk, m, n_total, n_begin, n_chunk, ldc, k, threads,
                                    nullptr);
}

void matmul_bf16_packed_ap_cols(const uint32_t *ap, const uint16_t *wp, float *c_chunk, int m,
                                int n_total, int n_begin, int n_chunk, int ldc, int k,
                                pool::PersistentThreadPool *pool) {
    matmul_bf16_packed_ap_cols_impl(ap, wp, c_chunk, m, n_total, n_begin, n_chunk, ldc, k, 1, pool);
}

void matmul_bf16_packed_ap(const uint32_t *ap, const uint16_t *wp, float *c, int m, int n, int k,
                           int threads) {
    matmul_bf16_packed_ap_cols_impl(ap, wp, c, m, n, 0, n, n, k, threads, nullptr);
}

void matmul_bf16_packed_ap(const uint32_t *ap, const uint16_t *wp, float *c, int m, int n, int k,
                           pool::PersistentThreadPool *pool) {
    matmul_bf16_packed_ap_cols_impl(ap, wp, c, m, n, 0, n, n, k, 1, pool);
}

void matmul_bf16_packed(const uint16_t *a, const uint16_t *wp, float *c, int m, int n, int k,
                        int threads) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    std::vector<uint32_t> ap(packed_a_u32_elems(m, k));
    pack_a_m12k2_bf16(a, ap.data(), m, k, threads);
    matmul_bf16_packed_ap(ap.data(), wp, c, m, n, k, threads);
}

void ffn_swiglu_pack_a(const uint32_t *ap, const uint16_t *w1p, const uint16_t *w3p,
                       uint32_t *ap_next, int m, int inter, int hidden, int threads) {
    ffn_swiglu_pack_a_impl(ap, w1p, w3p, ap_next, m, inter, hidden, threads, nullptr);
}

void ffn_swiglu_pack_a(const uint32_t *ap, const uint16_t *w1p, const uint16_t *w3p,
                       uint32_t *ap_next, int m, int inter, int hidden,
                       pool::PersistentThreadPool *pool) {
    ffn_swiglu_pack_a_impl(ap, w1p, w3p, ap_next, m, inter, hidden, 1, pool);
}

#ifdef _OPENMP
// 4x4 output tile reference AVX-512 kernel (kept for parity tests).
void matmul_bf16(const uint16_t *a, const uint16_t *w, float *c, int m, int n, int k, int threads) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    int nt = std::max(1, threads);
    int n_tiles = (n + 3) / 4;
#pragma omp parallel for schedule(static) num_threads(nt)
    for (int tile = 0; tile < n_tiles; ++tile) {
        const int n0 = tile * 4;
        const int w0 = n0;
        const int w1 = std::min(n0 + 1, n - 1);
        const int w2 = std::min(n0 + 2, n - 1);
        const int w3 = std::min(n0 + 3, n - 1);
        const uint16_t *wr0 = w + size_t(w0) * size_t(k);
        const uint16_t *wr1 = w + size_t(w1) * size_t(k);
        const uint16_t *wr2 = w + size_t(w2) * size_t(k);
        const uint16_t *wr3 = w + size_t(w3) * size_t(k);
        for (int m0 = 0; m0 < m; m0 += 4) {
            const int r0 = m0;
            const int r1 = std::min(m0 + 1, m - 1);
            const int r2 = std::min(m0 + 2, m - 1);
            const int r3 = std::min(m0 + 3, m - 1);
            const uint16_t *ar0 = a + size_t(r0) * size_t(k);
            const uint16_t *ar1 = a + size_t(r1) * size_t(k);
            const uint16_t *ar2 = a + size_t(r2) * size_t(k);
            const uint16_t *ar3 = a + size_t(r3) * size_t(k);

            __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(),
                   c02 = _mm512_setzero_ps(), c03 = _mm512_setzero_ps();
            __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(),
                   c12 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps();
            __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(),
                   c22 = _mm512_setzero_ps(), c23 = _mm512_setzero_ps();
            __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(),
                   c32 = _mm512_setzero_ps(), c33 = _mm512_setzero_ps();

            int kk = 0;
            for (; kk + 32 <= k; kk += 32) {
                __m512bh wv0 = load_bf16(wr0 + kk);
                __m512bh wv1 = load_bf16(wr1 + kk);
                __m512bh wv2 = load_bf16(wr2 + kk);
                __m512bh wv3 = load_bf16(wr3 + kk);
                __m512bh av0 = load_bf16(ar0 + kk);
                __m512bh av1 = load_bf16(ar1 + kk);
                __m512bh av2 = load_bf16(ar2 + kk);
                __m512bh av3 = load_bf16(ar3 + kk);
                c00 = _mm512_dpbf16_ps(c00, av0, wv0);
                c01 = _mm512_dpbf16_ps(c01, av0, wv1);
                c02 = _mm512_dpbf16_ps(c02, av0, wv2);
                c03 = _mm512_dpbf16_ps(c03, av0, wv3);
                c10 = _mm512_dpbf16_ps(c10, av1, wv0);
                c11 = _mm512_dpbf16_ps(c11, av1, wv1);
                c12 = _mm512_dpbf16_ps(c12, av1, wv2);
                c13 = _mm512_dpbf16_ps(c13, av1, wv3);
                c20 = _mm512_dpbf16_ps(c20, av2, wv0);
                c21 = _mm512_dpbf16_ps(c21, av2, wv1);
                c22 = _mm512_dpbf16_ps(c22, av2, wv2);
                c23 = _mm512_dpbf16_ps(c23, av2, wv3);
                c30 = _mm512_dpbf16_ps(c30, av3, wv0);
                c31 = _mm512_dpbf16_ps(c31, av3, wv1);
                c32 = _mm512_dpbf16_ps(c32, av3, wv2);
                c33 = _mm512_dpbf16_ps(c33, av3, wv3);
            }

            float tail00 = 0, tail01 = 0, tail02 = 0, tail03 = 0;
            float tail10 = 0, tail11 = 0, tail12 = 0, tail13 = 0;
            float tail20 = 0, tail21 = 0, tail22 = 0, tail23 = 0;
            float tail30 = 0, tail31 = 0, tail32 = 0, tail33 = 0;
            if (kk < k) {
                auto tail = [&](const uint16_t *ar, const uint16_t *wr) {
                    return dot_bf16_scalar(ar + kk, wr + kk, k - kk);
                };
                tail00 = tail(ar0, wr0); tail01 = tail(ar0, wr1); tail02 = tail(ar0, wr2); tail03 = tail(ar0, wr3);
                tail10 = tail(ar1, wr0); tail11 = tail(ar1, wr1); tail12 = tail(ar1, wr2); tail13 = tail(ar1, wr3);
                tail20 = tail(ar2, wr0); tail21 = tail(ar2, wr1); tail22 = tail(ar2, wr2); tail23 = tail(ar2, wr3);
                tail30 = tail(ar3, wr0); tail31 = tail(ar3, wr1); tail32 = tail(ar3, wr2); tail33 = tail(ar3, wr3);
            }
            float v[4][4] = {
                {_mm512_reduce_add_ps(c00) + tail00, _mm512_reduce_add_ps(c01) + tail01,
                 _mm512_reduce_add_ps(c02) + tail02, _mm512_reduce_add_ps(c03) + tail03},
                {_mm512_reduce_add_ps(c10) + tail10, _mm512_reduce_add_ps(c11) + tail11,
                 _mm512_reduce_add_ps(c12) + tail12, _mm512_reduce_add_ps(c13) + tail13},
                {_mm512_reduce_add_ps(c20) + tail20, _mm512_reduce_add_ps(c21) + tail21,
                 _mm512_reduce_add_ps(c22) + tail22, _mm512_reduce_add_ps(c23) + tail23},
                {_mm512_reduce_add_ps(c30) + tail30, _mm512_reduce_add_ps(c31) + tail31,
                 _mm512_reduce_add_ps(c32) + tail32, _mm512_reduce_add_ps(c33) + tail33},
            };
            const int rows[4] = {r0, r1, r2, r3};
            const int cols[4] = {w0, w1, w2, w3};
            for (int i = 0; i < 4 && m0 + i < m; ++i)
                for (int j = 0; j < 4 && n0 + j < n; ++j)
                    c[size_t(rows[i]) * size_t(n) + size_t(cols[j])] = v[i][j];
        }
    }
}

void matmul_fp32_ref(const uint16_t *a, const uint16_t *w, float *c, int m, int n, int k) {
    for (int j = 0; j < n; ++j) {
        const uint16_t *wrow = w + size_t(j) * size_t(k);
        for (int i = 0; i < m; ++i) {
            c[size_t(i) * size_t(n) + size_t(j)] =
                dot_bf16_scalar(a + size_t(i) * size_t(k), wrow, k);
        }
    }
}

void matmul_bf16_dpbf16_oracle(const uint16_t *a, const uint16_t *w, float *c, int m, int n,
                               int k) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    const int k_pairs = (k + 1) / 2;
    for (int i = 0; i < m; ++i) {
        const uint16_t *arow = a + size_t(i) * size_t(k);
        for (int j = 0; j < n; ++j) {
            const uint16_t *wrow = w + size_t(j) * size_t(k);
            __m128 acc = _mm_setzero_ps();
            for (int kp = 0; kp < k_pairs; ++kp) {
                const int g0 = kp * 2;
                const int g1 = g0 + 1;
                const uint32_t apair =
                    uint32_t(arow[g0]) | (uint32_t(g1 < k ? arow[g1] : 0u) << 16);
                const uint32_t wpair =
                    uint32_t(wrow[g0]) | (uint32_t(g1 < k ? wrow[g1] : 0u) << 16);
                __m128bh av = reinterpret_cast<__m128bh>(_mm_cvtsi32_si128(int(apair)));
                __m128bh wv = reinterpret_cast<__m128bh>(_mm_cvtsi32_si128(int(wpair)));
                acc = _mm_dpbf16_ps(acc, av, wv);
            }
            c[size_t(i) * size_t(n) + size_t(j)] = _mm_cvtss_f32(acc);
        }
    }
}

float dpbf16_step_high_first_scalar(float acc, uint32_t a_pair, uint32_t b_pair) {
    auto bf16_daz = [](uint16_t x) -> uint16_t {
        return ((x & 0x7f80u) == 0u) ? uint16_t(x & 0x8000u) : x;
    };
    auto f32_ftz = [](float x) -> float {
        uint32_t u = 0;
        std::memcpy(&u, &x, sizeof(u));
        if ((u & 0x7f800000u) == 0u) {
            u &= 0x80000000u;
            std::memcpy(&x, &u, sizeof(x));
        }
        return x;
    };
    const uint16_t al = bf16_daz(uint16_t(a_pair & 0xffffu));
    const uint16_t ah = bf16_daz(uint16_t(a_pair >> 16));
    const uint16_t bl = bf16_daz(uint16_t(b_pair & 0xffffu));
    const uint16_t bh = bf16_daz(uint16_t(b_pair >> 16));
    acc = f32_ftz(acc);
    float t = std::fma(bf16_to_f32(ah), bf16_to_f32(bh), acc); // high word first
    t = f32_ftz(t);
    float r = std::fma(bf16_to_f32(al), bf16_to_f32(bl), t); // low word second
    return f32_ftz(r);
}

void matmul_bf16_high_first_scalar_oracle(const uint16_t *a, const uint16_t *w, float *c, int m,
                                          int n, int k) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    const int k_pairs = (k + 1) / 2;
    for (int i = 0; i < m; ++i) {
        const uint16_t *arow = a + size_t(i) * size_t(k);
        for (int j = 0; j < n; ++j) {
            const uint16_t *wrow = w + size_t(j) * size_t(k);
            float acc = 0.0f;
            for (int kp = 0; kp < k_pairs; ++kp) {
                const int g0 = kp * 2;
                const int g1 = g0 + 1;
                const uint32_t apair =
                    uint32_t(arow[g0]) | (uint32_t(g1 < k ? arow[g1] : 0u) << 16);
                const uint32_t wpair =
                    uint32_t(wrow[g0]) | (uint32_t(g1 < k ? wrow[g1] : 0u) << 16);
                acc = dpbf16_step_high_first_scalar(acc, apair, wpair);
            }
            c[size_t(i) * size_t(n) + size_t(j)] = acc;
        }
    }
}

void ffn_swiglu_bf16_oracle(const uint16_t *a, const uint16_t *w1, const uint16_t *w3,
                            uint16_t *out_bf16, int m, int inter, int hidden) {
    if (m <= 0 || inter <= 0 || hidden <= 0) return;
    std::vector<float> p1(size_t(m) * size_t(inter));
    std::vector<float> p3(size_t(m) * size_t(inter));
    matmul_bf16_dpbf16_oracle(a, w1, p1.data(), m, inter, hidden);
    matmul_bf16_dpbf16_oracle(a, w3, p3.data(), m, inter, hidden);
    alignas(64) uint16_t tmp16[16];
    for (int i = 0; i < m; ++i) {
        const float *u = p1.data() + size_t(i) * size_t(inter);
        const float *v = p3.data() + size_t(i) * size_t(inter);
        uint16_t *dst = out_bf16 + size_t(i) * size_t(inter);
        for (int j = 0; j < inter; j += 16) {
            const int rem = std::min(16, inter - j);
            const __mmask16 mask = sub_mask(rem, 0);
            __m512 uv = _mm512_maskz_loadu_ps(mask, u + j);
            __m512 vv = _mm512_maskz_loadu_ps(mask, v + j);
            __m512 yv = _mm512_maskz_mov_ps(mask, silu_mul512(uv, vv));
            __m256i bv = reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(yv));
            _mm256_store_si256(reinterpret_cast<__m256i *>(tmp16), bv);
            std::memcpy(dst + j, tmp16, size_t(rem) * sizeof(uint16_t));
        }
    }
}

#endif

} // namespace hm::kernels
