#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <thread>
#include <vector>

namespace hm::kernels {

namespace {

#if defined(__linux__)
// Pin the OpenMP team to physical cores before libgomp creates its thread pool.
// User-provided settings still win because setenv only fills missing variables.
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

inline float dot_bf16_scalar(const uint16_t *a, const uint16_t *b, int k) {
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) sum += bf16_to_f32(a[i]) * bf16_to_f32(b[i]);
    return sum;
}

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

// Accumulate a K-chunk [kp0 .. kp0+k_len) for 8 rows x 48 cols into o0/o1/o2.
// Uses 24 ZMM accumulators + 3 ZMM weights + 4 ZMM broadcasts (31/32 ZMMs, zero spills).
// noinline guarantees clean per-function ZMM register allocation inside ffn_swiglu_pack_a.
__attribute__((noinline))
void kernel_8x48_chunk(const uint32_t *ap_chunk, const uint16_t *w_chunk, int k_len,
                       bool zero_init, __m512 o0[8], __m512 o1[8], __m512 o2[8]) {
    __m512 c00 = zero_init ? _mm512_setzero_ps() : o0[0];
    __m512 c01 = zero_init ? _mm512_setzero_ps() : o1[0];
    __m512 c02 = zero_init ? _mm512_setzero_ps() : o2[0];
    __m512 c10 = zero_init ? _mm512_setzero_ps() : o0[1];
    __m512 c11 = zero_init ? _mm512_setzero_ps() : o1[1];
    __m512 c12 = zero_init ? _mm512_setzero_ps() : o2[1];
    __m512 c20 = zero_init ? _mm512_setzero_ps() : o0[2];
    __m512 c21 = zero_init ? _mm512_setzero_ps() : o1[2];
    __m512 c22 = zero_init ? _mm512_setzero_ps() : o2[2];
    __m512 c30 = zero_init ? _mm512_setzero_ps() : o0[3];
    __m512 c31 = zero_init ? _mm512_setzero_ps() : o1[3];
    __m512 c32 = zero_init ? _mm512_setzero_ps() : o2[3];
    __m512 c40 = zero_init ? _mm512_setzero_ps() : o0[4];
    __m512 c41 = zero_init ? _mm512_setzero_ps() : o1[4];
    __m512 c42 = zero_init ? _mm512_setzero_ps() : o2[4];
    __m512 c50 = zero_init ? _mm512_setzero_ps() : o0[5];
    __m512 c51 = zero_init ? _mm512_setzero_ps() : o1[5];
    __m512 c52 = zero_init ? _mm512_setzero_ps() : o2[5];
    __m512 c60 = zero_init ? _mm512_setzero_ps() : o0[6];
    __m512 c61 = zero_init ? _mm512_setzero_ps() : o1[6];
    __m512 c62 = zero_init ? _mm512_setzero_ps() : o2[6];
    __m512 c70 = zero_init ? _mm512_setzero_ps() : o0[7];
    __m512 c71 = zero_init ? _mm512_setzero_ps() : o1[7];
    __m512 c72 = zero_init ? _mm512_setzero_ps() : o2[7];

    const uint32_t *ap = ap_chunk;
    const uint16_t *wp = w_chunk;
#pragma GCC unroll 4
    for (int kp = 0; kp < k_len; ++kp, ap += kPackM, wp += 96) {
        const __m512bh w0 = load_bf16(wp);
        const __m512bh w1 = load_bf16(wp + 32);
        const __m512bh w2 = load_bf16(wp + 64);
        __m512bh b0 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[0])));
        __m512bh b1 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[1])));
        __m512bh b2 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[2])));
        __m512bh b3 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[3])));
        c00 = _mm512_dpbf16_ps(c00, b0, w0); c01 = _mm512_dpbf16_ps(c01, b0, w1); c02 = _mm512_dpbf16_ps(c02, b0, w2);
        c10 = _mm512_dpbf16_ps(c10, b1, w0); c11 = _mm512_dpbf16_ps(c11, b1, w1); c12 = _mm512_dpbf16_ps(c12, b1, w2);
        c20 = _mm512_dpbf16_ps(c20, b2, w0); c21 = _mm512_dpbf16_ps(c21, b2, w1); c22 = _mm512_dpbf16_ps(c22, b2, w2);
        c30 = _mm512_dpbf16_ps(c30, b3, w0); c31 = _mm512_dpbf16_ps(c31, b3, w1); c32 = _mm512_dpbf16_ps(c32, b3, w2);

        b0 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[4])));
        b1 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[5])));
        b2 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[6])));
        b3 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[7])));
        c40 = _mm512_dpbf16_ps(c40, b0, w0); c41 = _mm512_dpbf16_ps(c41, b0, w1); c42 = _mm512_dpbf16_ps(c42, b0, w2);
        c50 = _mm512_dpbf16_ps(c50, b1, w0); c51 = _mm512_dpbf16_ps(c51, b1, w1); c52 = _mm512_dpbf16_ps(c52, b1, w2);
        c60 = _mm512_dpbf16_ps(c60, b2, w0); c61 = _mm512_dpbf16_ps(c61, b2, w1); c62 = _mm512_dpbf16_ps(c62, b2, w2);
        c70 = _mm512_dpbf16_ps(c70, b3, w0); c71 = _mm512_dpbf16_ps(c71, b3, w1); c72 = _mm512_dpbf16_ps(c72, b3, w2);
    }

    o0[0] = c00; o1[0] = c01; o2[0] = c02; o0[1] = c10; o1[1] = c11; o2[1] = c12;
    o0[2] = c20; o1[2] = c21; o2[2] = c22; o0[3] = c30; o1[3] = c31; o2[3] = c32;
    o0[4] = c40; o1[4] = c41; o2[4] = c42; o0[5] = c50; o1[5] = c51; o2[5] = c52;
    o0[6] = c60; o1[6] = c61; o2[6] = c62; o0[7] = c70; o1[7] = c71; o2[7] = c72;
}

template <int R>
__attribute__((noinline))
void kernel_rx48_chunk(const uint32_t *ap_chunk, const uint16_t *w_chunk, int k_len,
                       bool zero_init, __m512 o0[8], __m512 o1[8], __m512 o2[8]) {
    __m512 c0[R], c1[R], c2[R];
    for (int r = 0; r < R; ++r) {
        c0[r] = zero_init ? _mm512_setzero_ps() : o0[r];
        c1[r] = zero_init ? _mm512_setzero_ps() : o1[r];
        c2[r] = zero_init ? _mm512_setzero_ps() : o2[r];
    }
    const uint32_t *ap = ap_chunk;
    const uint16_t *wp = w_chunk;
    for (int kp = 0; kp < k_len; ++kp, ap += kPackM, wp += 96) {
        const __m512bh w0 = load_bf16(wp);
        const __m512bh w1 = load_bf16(wp + 32);
        const __m512bh w2 = load_bf16(wp + 64);
        for (int r = 0; r < R; ++r) {
            __m512bh bv = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(ap[r])));
            c0[r] = _mm512_dpbf16_ps(c0[r], bv, w0);
            c1[r] = _mm512_dpbf16_ps(c1[r], bv, w1);
            c2[r] = _mm512_dpbf16_ps(c2[r], bv, w2);
        }
    }
    for (int r = 0; r < R; ++r) {
        o0[r] = c0[r];
        o1[r] = c1[r];
        o2[r] = c2[r];
    }
}

inline void dispatch_rx48_chunk(const uint32_t *ap_chunk, const uint16_t *w_chunk, int k_len,
                                int rows, bool zero_init, __m512 o0[8], __m512 o1[8], __m512 o2[8]) {
    switch (rows) {
    case 8: kernel_8x48_chunk(ap_chunk, w_chunk, k_len, zero_init, o0, o1, o2); break;
    case 7: kernel_rx48_chunk<7>(ap_chunk, w_chunk, k_len, zero_init, o0, o1, o2); break;
    case 6: kernel_rx48_chunk<6>(ap_chunk, w_chunk, k_len, zero_init, o0, o1, o2); break;
    case 5: kernel_rx48_chunk<5>(ap_chunk, w_chunk, k_len, zero_init, o0, o1, o2); break;
    case 4: kernel_rx48_chunk<4>(ap_chunk, w_chunk, k_len, zero_init, o0, o1, o2); break;
    case 3: kernel_rx48_chunk<3>(ap_chunk, w_chunk, k_len, zero_init, o0, o1, o2); break;
    case 2: kernel_rx48_chunk<2>(ap_chunk, w_chunk, k_len, zero_init, o0, o1, o2); break;
    case 1: kernel_rx48_chunk<1>(ap_chunk, w_chunk, k_len, zero_init, o0, o1, o2); break;
    default: break;
    }
}

// L1D-resident K-blocking (Zen 5 48 KiB L1D): 128 k_pairs = 24 KiB of W_tile stays pinned in
// L1D across up to 24 strips (192 tokens) in a single DRAM pass over W, in exact kp=0..k_pairs-1
// accumulation order (0.0 ULP difference vs unblocked).
constexpr int kBlockKP = 128;
constexpr int kBlockStrips = 24;

inline __mmask16 sub_mask(int rem, int offset) {
    int left = rem - offset;
    if (left >= 16) return __mmask16(0xFFFFu);
    if (left <= 0) return __mmask16(0);
    return __mmask16((1u << left) - 1u);
}

} // namespace

int default_threads() {
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) return 1;
    // Physical cores only (never SMT oversubscription): 16 physical cores on Strix Halo
    // divides 160/128 GEMM tiles evenly during turn gaps (HM_ARMOR_FABRIC_IDLE).
    return std::max(1, int(hw / 2));
}

size_t packed_bf16_elems(int n, int k) {
    const size_t n_pad = size_t((n + kPackN - 1) / kPackN) * size_t(kPackN);
    const size_t k_pad = size_t((k + 1) / 2) * 2u;
    return n_pad * k_pad;
}

size_t packed_a_u32_elems(int m, int k) {
    const size_t strips = size_t((m + kPackM - 1) / kPackM);
    const size_t k_pairs = size_t((k + 1) / 2);
    return strips * k_pairs * size_t(kPackM);
}

// Layout: [n_tile (48 cols)][k_pair (k_pad/2)][subtile 0..2 (16 cols)][16 lanes x 2 bf16]
// Every 64-byte line holds 16 output columns x 2 K-elements for direct VDPBF16PS.
void pack_bf16_concat_n48k2(const WeightSlice *slices, size_t n_slices, uint16_t *dst, int k) {
    int total_n = 0;
    for (size_t i = 0; i < n_slices; ++i) total_n += slices[i].n;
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
            for (int sub = 0; sub < 3; ++sub) {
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

void pack_bf16_n48k2(const uint16_t *w, uint16_t *dst, int n, int k) {
    WeightSlice s{w, n};
    pack_bf16_concat_n48k2(&s, 1, dst, k);
}

void pack_a_m8k2_bf16(const uint16_t *a, uint32_t *dst, int m, int k, int threads) {
    if (m <= 0 || k <= 0) return;
    const int strips = (m + kPackM - 1) / kPackM;
    const int k_pairs = (k + 1) / 2;
    const bool odd_k = (k & 1) != 0;
    const int full_pairs = odd_k ? (k_pairs - 1) : k_pairs;
    const int nt = std::max(1, std::min(threads, strips));
#pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
    for (int s = 0; s < strips; ++s) {
        const int m0 = s * kPackM;
        const int rows = std::min(kPackM, m - m0);
        uint32_t *out = dst + size_t(s) * size_t(k_pairs) * size_t(kPackM);
        for (int kp = 0; kp < full_pairs; ++kp) {
            uint32_t *cell = out + size_t(kp) * size_t(kPackM);
            const int off = kp * 2;
            for (int r = 0; r < rows; ++r) {
                uint32_t u;
                std::memcpy(&u, a + size_t(m0 + r) * size_t(k) + off, 4);
                cell[r] = u;
            }
            for (int r = rows; r < kPackM; ++r) cell[r] = 0u;
        }
        if (odd_k) {
            uint32_t *cell = out + size_t(full_pairs) * size_t(kPackM);
            const int off = full_pairs * 2;
            for (int r = 0; r < rows; ++r) {
                cell[r] = uint32_t(a[size_t(m0 + r) * size_t(k) + off]);
            }
            for (int r = rows; r < kPackM; ++r) cell[r] = 0u;
        }
    }
}

void matmul_bf16_packed_ap(const uint32_t *ap, const uint16_t *wp, float *c, int m, int n, int k,
                           int threads) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    const int nt = std::max(1, threads);
    const int n_tiles = (n + kPackN - 1) / kPackN;
    const int k_pairs = (k + 1) / 2;
    const int strips = (m + kPackM - 1) / kPackM;
    const size_t w_tile_stride = size_t(kPackN) * size_t(k_pairs) * 2u;
    const size_t a_strip_stride = size_t(k_pairs) * size_t(kPackM);

#pragma omp parallel for schedule(dynamic, 1) num_threads(nt) if (nt > 1 && n_tiles > 1)
    for (int tile = 0; tile < n_tiles; ++tile) {
        const int n0 = tile * kPackN;
        const int rem_n = n - n0;
        const __mmask16 mask0 = sub_mask(rem_n, 0);
        const __mmask16 mask1 = sub_mask(rem_n, 16);
        const __mmask16 mask2 = sub_mask(rem_n, 32);
        const uint16_t *w_tile = wp + size_t(tile) * w_tile_stride;

        for (int s0 = 0; s0 < strips; s0 += kBlockStrips) {
            const int scount = std::min(kBlockStrips, strips - s0);
            alignas(64) __m512 o0[kBlockStrips][kPackM];
            alignas(64) __m512 o1[kBlockStrips][kPackM];
            alignas(64) __m512 o2[kBlockStrips][kPackM];
            for (int kp0 = 0; kp0 < k_pairs; kp0 += kBlockKP) {
                const int k_len = std::min(kBlockKP, k_pairs - kp0);
                const uint16_t *w_chunk = w_tile + size_t(kp0) * 96u;
                const bool first = (kp0 == 0);
                for (int bs = 0; bs < scount; ++bs) {
                    const int s = s0 + bs;
                    const int rows = std::min(kPackM, m - s * kPackM);
                    const uint32_t *ap_chunk =
                        ap + size_t(s) * a_strip_stride + size_t(kp0) * size_t(kPackM);
                    dispatch_rx48_chunk(ap_chunk, w_chunk, k_len, rows, first, o0[bs], o1[bs],
                                        o2[bs]);
                }
            }
            for (int bs = 0; bs < scount; ++bs) {
                const int s = s0 + bs;
                const int m0 = s * kPackM;
                const int rows = std::min(kPackM, m - m0);
                for (int r = 0; r < rows; ++r) {
                    float *dst = c + size_t(m0 + r) * size_t(n) + n0;
                    _mm512_mask_storeu_ps(dst, mask0, o0[bs][r]);
                    if (mask1) _mm512_mask_storeu_ps(dst + 16, mask1, o1[bs][r]);
                    if (mask2) _mm512_mask_storeu_ps(dst + 32, mask2, o2[bs][r]);
                }
            }
        }
    }
}

void matmul_bf16_packed(const uint16_t *a, const uint16_t *wp, float *c, int m, int n, int k,
                        int threads) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    std::vector<uint32_t> ap(packed_a_u32_elems(m, k));
    pack_a_m8k2_bf16(a, ap.data(), m, k, threads);
    matmul_bf16_packed_ap(ap.data(), wp, c, m, n, k, threads);
}

void ffn_swiglu_pack_a(const uint32_t *ap, const uint16_t *w1p, const uint16_t *w3p,
                       uint32_t *ap_next, int m, int inter, int hidden, int threads) {
    if (m <= 0 || inter <= 0 || hidden <= 0) return;
    const int nt = std::max(1, threads);
    const int n_tiles = (inter + kPackN - 1) / kPackN;
    const int k_pairs = (hidden + 1) / 2;
    const int next_k_pairs = (inter + 1) / 2;
    const int strips = (m + kPackM - 1) / kPackM;
    const size_t w_tile_stride = size_t(kPackN) * size_t(k_pairs) * 2u;
    const size_t a_strip_stride = size_t(k_pairs) * size_t(kPackM);
    const size_t next_strip_stride = size_t(next_k_pairs) * size_t(kPackM);

#pragma omp parallel for schedule(dynamic, 1) num_threads(nt) if (nt > 1 && n_tiles > 1)
    for (int tile = 0; tile < n_tiles; ++tile) {
        const int n0 = tile * kPackN;
        const int rem_n = inter - n0;
        const int local_pairs = std::min(24, (rem_n + 1) / 2);
        const uint16_t *w1_tile = w1p + size_t(tile) * w_tile_stride;
        const uint16_t *w3_tile = w3p + size_t(tile) * w_tile_stride;
        const __mmask16 mask0 = sub_mask(rem_n, 0);
        const __mmask16 mask1 = sub_mask(rem_n, 16);
        const __mmask16 mask2 = sub_mask(rem_n, 32);

        for (int s0 = 0; s0 < strips; s0 += kBlockStrips) {
            const int scount = std::min(kBlockStrips, strips - s0);
            alignas(64) __m512 u0[kBlockStrips][kPackM], u1[kBlockStrips][kPackM],
                u2[kBlockStrips][kPackM];
            alignas(64) __m512 v0[kBlockStrips][kPackM], v1[kBlockStrips][kPackM],
                v2[kBlockStrips][kPackM];
            for (int kp0 = 0; kp0 < k_pairs; kp0 += kBlockKP) {
                const int k_len = std::min(kBlockKP, k_pairs - kp0);
                const uint16_t *w1_chunk = w1_tile + size_t(kp0) * 96u;
                const uint16_t *w3_chunk = w3_tile + size_t(kp0) * 96u;
                const bool first = (kp0 == 0);
                // Keep 24 KiB w1_chunk pinned in L1D across all strips, then 24 KiB w3_chunk.
                for (int bs = 0; bs < scount; ++bs) {
                    const int s = s0 + bs;
                    const int rows = std::min(kPackM, m - s * kPackM);
                    const uint32_t *ap_chunk =
                        ap + size_t(s) * a_strip_stride + size_t(kp0) * size_t(kPackM);
                    dispatch_rx48_chunk(ap_chunk, w1_chunk, k_len, rows, first, u0[bs], u1[bs],
                                        u2[bs]);
                }
                for (int bs = 0; bs < scount; ++bs) {
                    const int s = s0 + bs;
                    const int rows = std::min(kPackM, m - s * kPackM);
                    const uint32_t *ap_chunk =
                        ap + size_t(s) * a_strip_stride + size_t(kp0) * size_t(kPackM);
                    dispatch_rx48_chunk(ap_chunk, w3_chunk, k_len, rows, first, v0[bs], v1[bs],
                                        v2[bs]);
                }
            }
            for (int bs = 0; bs < scount; ++bs) {
                const int s = s0 + bs;
                const int m0 = s * kPackM;
                const int rows = std::min(kPackM, m - m0);
                uint32_t *dst_base =
                    ap_next + size_t(s) * next_strip_stride + size_t(tile * 24) * size_t(kPackM);
                alignas(64) uint32_t packed_row[24];
                for (int r = 0; r < rows; ++r) {
                    __m512 y0 = _mm512_maskz_mov_ps(mask0, silu_mul512(u0[bs][r], v0[bs][r]));
                    __m512 y1 = _mm512_maskz_mov_ps(mask1, silu_mul512(u1[bs][r], v1[bs][r]));
                    __m512 y2 = _mm512_maskz_mov_ps(mask2, silu_mul512(u2[bs][r], v2[bs][r]));
                    __m256i b0 = reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(y0));
                    __m256i b1 = reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(y1));
                    __m256i b2 = reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(y2));
                    _mm256_store_si256(reinterpret_cast<__m256i *>(packed_row), b0);
                    _mm256_store_si256(reinterpret_cast<__m256i *>(packed_row + 8), b1);
                    _mm256_store_si256(reinterpret_cast<__m256i *>(packed_row + 16), b2);
                    for (int lp = 0; lp < local_pairs; ++lp) {
                        dst_base[size_t(lp) * size_t(kPackM) + r] = packed_row[lp];
                    }
                }
                for (int r = rows; r < kPackM; ++r) {
                    for (int lp = 0; lp < local_pairs; ++lp) {
                        dst_base[size_t(lp) * size_t(kPackM) + r] = 0u;
                    }
                }
            }
        }
    }
}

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

} // namespace hm::kernels
