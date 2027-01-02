// LD-DEC29: gfx1151 (RDNA 3.5, wave32) WMMA sparse attention prefill kernel.
//
// One CTA = 2 waves (64 threads) = (token m, split s, head-group hg in {0,1}).
//   wave 0 (d0): QK^T (16x F16 WMMA 16x16x16 over D=256), online softmax,
//                P->F16, alpha, PV dims 0..127 + epilogue dims 0..127
//   wave 1 (d1): V load help, PV dims 128..255 + epilogue dims 128..255
// Key tiles are 16 selected KV rows so both QK (N=16 keys) and PV (N=16 dims)
// are single 16x16x16 F16 WMMA tiles. All 32 heads share one K/V row exactly.
// LDS = 8192 (Q) + 8192 (K|V union) + 512 (P) + 64 (alpha) + 4 (bad) = 16,964 B
// (7 CTAs/WGP = 14 waves/WGP = 7 waves/SIMD). No FP64, no scratch/spills.
#include <hip/hip_runtime.h>

#include "flash_prefill_dsa_spec.hpp"

namespace fpdsa {

inline constexpr int kWmmaThreads = 64;

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)
#error "flash_prefill_dsa_wmma requires wave32 (-mno-wavefrontsize64)"
#endif
static_assert(kWmmaThreads == 64, "2-wave CTA");

using F16x8 = __fp16 __attribute__((ext_vector_type(8)));
using F16x16 = __fp16 __attribute__((ext_vector_type(16)));
using Acc8 = float __attribute__((ext_vector_type(8)));

struct Pack16 {
    F16x8 lo;
    F16x8 hi;
};
static_assert(sizeof(F16x8) == 16u && sizeof(F16x16) == 32u &&
              sizeof(Acc8) == 32u && sizeof(Pack16) == 32u, "frag sizes");

__device__ __forceinline__ uint4 ld128(const uint16_t* p) {
    return *reinterpret_cast<const uint4*>(p);
}
__device__ __forceinline__ F16x16 frag2(const uint4& a, const uint4& b) {
    Pack16 h{__builtin_bit_cast(F16x8, a), __builtin_bit_cast(F16x8, b)};
    return __builtin_bit_cast(F16x16, h);
}
__device__ __forceinline__ Acc8 wmma_acc(const F16x16& a, const F16x16& b,
                                         const Acc8& c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

__device__ __forceinline__ uint4 pack8_f16(const float v[8]) {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo = f32_to_f16_bits_fast(v[2 * i]);
        const uint32_t hi = f32_to_f16_bits_fast(v[2 * i + 1]);
        w[i] = lo | (hi << 16u);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ float dpp_sum16(float x) {
    float r;
    asm("v_add_f32_dpp %0, %1, %1 row_ror:8 row_mask:0xf bank_mask:0xf" : "=v"(r) : "v"(x));
    asm("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(r) : "v"(r));
    asm("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(r) : "v"(r));
    asm("v_add_f32_dpp %0, %1, %1 row_ror:4 row_mask:0xf bank_mask:0xf" : "=v"(r) : "v"(r));
    return r;
}
__device__ __forceinline__ float dpp_max16(float x) {
    float r;
    asm("v_max_f32_dpp %0, %1, %1 row_ror:8 row_mask:0xf bank_mask:0xf" : "=v"(r) : "v"(x));
    asm("v_max_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(r) : "v"(r));
    asm("v_max_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(r) : "v"(r));
    asm("v_max_f32_dpp %0, %1, %1 row_ror:4 row_mask:0xf bank_mask:0xf" : "=v"(r) : "v"(r));
    return r;
}

// LDS layouts (all uint16_t half-bit arrays):
//   s_q[strip 0..31][head 0..15][8 dims]       = 8192 B
//   s_buf K view: [strip 0..31][key 0..15][8]  = 8192 B
//   s_buf V view: [dim 0..255][key 0..15]      = 8192 B
//   s_p[strip 0..1][head 0..15][8 keys]        = 512 B
// Entry offsets (in half elements):
__device__ __forceinline__ int q_off(int strip, int head) {
    return (strip * 16 + head) * 8;
}
__device__ __forceinline__ int k_off(int strip, int key) {
    return (strip * 16 + key) * 8;
}
__device__ __forceinline__ int v_off(int dim, int key) {
    return dim * 16 + key;
}
__device__ __forceinline__ int p_off(int strip, int head) {
    return (strip * 16 + head) * 8;
}

template <class Row>
__device__ __forceinline__ void load_k_block(const Row* __restrict__ kv, int rows,
                                             const int* __restrict__ list, int n,
                                             int base, uint16_t* s_buf,
                                             unsigned* error, int tid) {
    const int strip = tid & 31;
    const int key0 = tid >> 5;
#pragma unroll 2
    for (int it = 0; it < 8; ++it) {
        const int key = key0 + 2 * it;
        const int pos = base + key;
        const int p = (pos < n) ? list[pos] : -1;
        bool ok = false;
        if (p != -1) {
            if (p < 0 || p >= rows) {
                if (strip == 0) atomicOr(error, invalid);
            } else {
                ok = true;
            }
        }
        uint32_t w[4] = {0u, 0u, 0u, 0u};
        if (ok) {
            const Row& row = kv[p];
            if constexpr (Row::blocks == 0) {
                const uint4 raw = ld128(&row.data[strip * 8]);
                w[0] = raw.x; w[1] = raw.y; w[2] = raw.z; w[3] = raw.w;
            } else {
                const float sc = row.scale[(strip * 8) / Row::block_elems];
                const bool scok = (sc > 0.0f) && (bits(sc) < 0x7f800000u);
                const uint32_t lo =
                    *reinterpret_cast<const uint32_t*>(&row.data[strip * 8]);
                const uint32_t hi =
                    *reinterpret_cast<const uint32_t*>(&row.data[strip * 8 + 4]);
                uint16_t h[8];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float v0 = mul(e4m3(uint8_t(lo >> (8 * i))), sc);
                    const float v1 = mul(e4m3(uint8_t(hi >> (8 * i))), sc);
                    h[i] = scok ? f32_to_f16_bits_fast(v0) : uint16_t(0x7e00u);
                    h[i + 4] = scok ? f32_to_f16_bits_fast(v1) : uint16_t(0x7e00u);
                }
                w[0] = uint32_t(h[0]) | (uint32_t(h[1]) << 16);
                w[1] = uint32_t(h[2]) | (uint32_t(h[3]) << 16);
                w[2] = uint32_t(h[4]) | (uint32_t(h[5]) << 16);
                w[3] = uint32_t(h[6]) | (uint32_t(h[7]) << 16);
            }
        }
        *reinterpret_cast<uint4*>(&s_buf[k_off(strip, key)]) =
            make_uint4(w[0], w[1], w[2], w[3]);
    }
}

template <class Row>
__device__ __forceinline__ void load_v_block(const Row* __restrict__ kv, int rows,
                                             const int* __restrict__ list, int n,
                                             int base, uint16_t* s_buf,
                                             unsigned* error, int tid) {
    const int dstrip = tid & 31;  // 8 dims
    const int key0 = tid >> 5;
#pragma unroll 2
    for (int it = 0; it < 8; ++it) {
        const int key = key0 + 2 * it;
        const int pos = base + key;
        const int p = (pos < n) ? list[pos] : -1;
        bool ok = false;
        if (p != -1) {
            if (p < 0 || p >= rows) {
                if (dstrip == 0) atomicOr(error, invalid);
            } else {
                ok = true;
            }
        }
        uint16_t h[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (ok) {
            const Row& row = kv[p];
            if constexpr (Row::blocks == 0) {
                const uint4 raw = ld128(&row.data[D + dstrip * 8]);
                const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    h[2 * i] = uint16_t(w[i] & 0xffffu);
                    h[2 * i + 1] = uint16_t(w[i] >> 16);
                }
            } else {
                const float sc = row.scale[(D + dstrip * 8) / Row::block_elems];
                const bool scok = (sc > 0.0f) && (bits(sc) < 0x7f800000u);
                const uint32_t lo =
                    *reinterpret_cast<const uint32_t*>(&row.data[D + dstrip * 8]);
                const uint32_t hi =
                    *reinterpret_cast<const uint32_t*>(&row.data[D + dstrip * 8 + 4]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float v0 = mul(e4m3(uint8_t(lo >> (8 * i))), sc);
                    const float v1 = mul(e4m3(uint8_t(hi >> (8 * i))), sc);
                    h[i] = scok ? f32_to_f16_bits_fast(v0) : uint16_t(0x7e00u);
                    h[i + 4] = scok ? f32_to_f16_bits_fast(v1) : uint16_t(0x7e00u);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) s_buf[v_off(dstrip * 8 + i, key)] = h[i];
    }
}

template <class Row, bool SHARED>
__device__ __forceinline__ void wmma_body(const float* __restrict__ q,
                                          const Row* __restrict__ kv, int rows,
                                          const int* __restrict__ indices,
                                          int M, int n, int S,
                                          float* __restrict__ out,
                                          State* __restrict__ states,
                                          unsigned* __restrict__ error) {
    __shared__ __align__(16) uint16_t s_q[32 * 16 * 8];
    __shared__ __align__(16) uint16_t s_buf[4096];
    __shared__ __align__(16) uint16_t s_p[2 * 16 * 8];
    __shared__ float s_alpha[16];
    __shared__ int s_bad;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int half = lane >> 4;
    const int bid = blockIdx.x;
    const int hg = bid & 1;
    const int t1 = bid >> 1;
    const int s = t1 % S;
    const int m = t1 / S;

    if (tid == 0) s_bad = (M < 1 || S < 1 || n < 0 || n > K || rows < 0) ? 1 : 0;
    __syncthreads();
    if (s_bad) {
        if (tid == 0) atomicOr(error, invalid);
        return;
    }
    const int* list = indices + (SHARED ? (m / TILE_Q) * K : m * K);

    // Stage Q token slice for this head-group once: 512 16B entries.
#pragma unroll 1
    for (int e = tid; e < 512; e += 64) {
        const int head = e >> 5;
        const int strip = e & 31;
        const float* src = q + (size_t(m) * H + hg * 16 + head) * D + strip * 8;
        const float4 a = *reinterpret_cast<const float4*>(src);
        const float4 b = *reinterpret_cast<const float4*>(src + 4);
        const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        *reinterpret_cast<uint4*>(&s_q[q_off(strip, head)]) = pack8_f16(v);
    }
    __syncthreads();

    Acc8 acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t)
        acc[t] = Acc8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float mx[8], lsum[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { mx[j] = neg_inf; lsum[j] = 0.0f; }

    int b0 = 0, b1 = 0;
    split_block_bounds(n, S, s, b0, b1);
    for (int b = b0; b < b1; ++b) {
        const int base = b * 16;
        load_k_block<Row>(kv, rows, list, n, base, s_buf, error, tid);
        __syncthreads();  // A: K ready

        if (wave == 0) {
            Acc8 sc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
            for (int c = 0; c < 16; ++c) {
                const F16x16 qf = frag2(ld128(&s_q[q_off(2 * c, l16)]),
                                        ld128(&s_q[q_off(2 * c + 1, l16)]));
                const F16x16 kf = frag2(ld128(&s_buf[k_off(2 * c, l16)]),
                                        ld128(&s_buf[k_off(2 * c + 1, l16)]));
                sc = wmma_acc(qf, kf, sc);
            }
            __syncthreads();  // B: QK done, K buffer reusable by V loader

            const int pos = base + l16;
            const int p = (pos < n) ? list[pos] : -1;
            const bool kok = (p >= 0 && p < rows);
            if (p != -1 && (p < 0 || p >= rows)) atomicOr(error, invalid);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                sc[j] = add(mul(sc[j], kScoreScale), 0.0f);

            const float anyf = dpp_max16(kok ? 1.0f : 0.0f);
            const int pstrip = l16 >> 3;
            const int poff = l16 & 7;
            if (anyf > 0.5f) {
#pragma unroll 2
                for (int j = 0; j < 8; ++j) {
                    const float sj = sc[j];
                    const bool fin = finite_bits(sj);
                    const float masked = (kok && fin) ? sj : neg_inf;
                    const float bmax = dpp_max16(masked);
                    const float nfj = dpp_sum16((kok && !fin) ? 1.0f : 0.0f);
                    float a_j, p_j;
                    if (nfj > 0.5f) {
                        lsum[j] = as_float(0x7fc00000u);
                        a_j = 1.0f;
                        p_j = 0.0f;
                    } else {
                        const bool larger = bmax > mx[j];
                        const float newmax = larger ? bmax : mx[j];
                        a_j = splitk_exp(add(mx[j], -newmax));
                        p_j = kok ? splitk_exp(add(sj, -newmax)) : 0.0f;
                        const float sump = dpp_sum16(p_j);
                        lsum[j] = mac(lsum[j], a_j, sump);
                        mx[j] = newmax;
                    }
                    s_p[p_off(pstrip, 2 * j + half) + poff] =
                        f32_to_f16_bits_fast(p_j);
                    if (l16 == 0) s_alpha[2 * j + half] = a_j;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    s_p[p_off(pstrip, 2 * j + half) + poff] = 0u;
                    if (l16 == 0) s_alpha[2 * j + half] = 1.0f;
                }
            }
        } else {
            __syncthreads();  // B: wait for QK before overwriting K with V
        }

        // wave 0 (after softmax) and wave 1 both help load V into union buffer.
        load_v_block<Row>(kv, rows, list, n, base, s_buf, error, tid);
        __syncthreads();  // C: V + P + alpha ready

        const F16x16 pf = frag2(ld128(&s_p[p_off(0, l16)]),
                                ld128(&s_p[p_off(1, l16)]));
        float al[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            al[j] = s_alpha[2 * j + half];
#pragma unroll
            for (int t = 0; t < 8; ++t) acc[t][j] = mul(acc[t][j], al[j]);
        }
        const int tile_base = wave * 8;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int dim = (tile_base + t) * 16 + l16;
            const F16x16 vf = frag2(ld128(&s_buf[v_off(dim, 0)]),
                                    ld128(&s_buf[v_off(dim, 8)]));
            acc[t] = wmma_acc(pf, vf, acc[t]);
            asm volatile("" : "+v"(acc[t]) : : "memory");
        }
        __syncthreads();  // D: PV done before next K load
    }

    if (S == 1) {
        if (wave == 0) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (lsum[j] == 0.0f) {
                    if (l16 == 0) s_alpha[2 * j + half] = 0.0f;
                    atomicOr(error, empty);
                } else {
                    const float inv = 1.0f / lsum[j];
                    if (l16 == 0) s_alpha[2 * j + half] = inv;
                    if (!finite_bits(mx[j]) || !finite_bits(lsum[j]))
                        atomicOr(error, nonfinite);
                }
            }
        }
        __syncthreads();
        const int tile_base = wave * 8;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int dim = (tile_base + t) * 16 + l16;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int head = hg * 16 + 2 * j + half;
                const float inv = s_alpha[2 * j + half];
                const float v = mul(acc[t][j], inv);
                out[(size_t(m) * H + head) * D + dim] = v;
                if (!finite_bits(acc[t][j]) || !finite_bits(v))
                    atomicOr(error, nonfinite);
            }
        }
    } else {
        // Split-K: unnormalized states [s][m*H + head], merge kernel folds.
        State* base_states = states + size_t(s) * size_t(M) * H + size_t(m) * H;
        const int tile_base = wave * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int head = hg * 16 + 2 * j + half;
            State& stt = base_states[head];
            if (wave == 0 && l16 == 0) stt.s = Stats{mx[j], lsum[j]};
            const bool ident = (lsum[j] == 0.0f && mx[j] == neg_inf);
            if (wave == 0 && !ident &&
                (!finite_bits(mx[j]) || !finite_bits(lsum[j])))
                atomicOr(error, nonfinite);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int dim = (tile_base + t) * 16 + l16;
                const float a = acc[t][j];
                stt.out[dim] = a;
                if (!finite_bits(a)) atomicOr(error, nonfinite);
            }
        }
    }
}

__device__ __forceinline__ void merge_body(const State* states, int S, int M,
                                           float* out, unsigned* error) {
    const int tid = threadIdx.x;  // 64 threads, 4 dims/thread (2 x float2)
    const int idx = blockIdx.x;
    Stats a{neg_inf, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool bad = false;
    bool have = false;
    for (int r = 0; r < S; ++r) {
        const State& b = states[size_t(r) * size_t(M) * H + idx];
        if (b.s.sum == 0.0f && b.s.max == neg_inf) continue;
        if (!(b.s.sum > 0.0f) || !finite_bits(b.s.max) || !finite_bits(b.s.sum)) {
            bad = true;
            break;
        }
        const bool first = !a.sum;
        const Factors f = splitk_join(a, b.s);
        const float2 v0 = *reinterpret_cast<const float2*>(&b.out[tid * 2]);
        const float2 v1 = *reinterpret_cast<const float2*>(&b.out[128 + tid * 2]);
        if (first) {
            acc[0] = v0.x; acc[1] = v0.y; acc[2] = v1.x; acc[3] = v1.y;
        } else {
            acc[0] = splitk_combine(acc[0], v0.x, f);
            acc[1] = splitk_combine(acc[1], v0.y, f);
            acc[2] = splitk_combine(acc[2], v1.x, f);
            acc[3] = splitk_combine(acc[3], v1.y, f);
        }
        have = true;
    }
    if (bad) {
        if (tid == 0) atomicOr(error, invalid);
        return;
    }
    if (!have || !a.sum) {
        if (tid == 0) atomicOr(error, empty);
        const float2 z = make_float2(0.0f, 0.0f);
        *reinterpret_cast<float2*>(&out[size_t(idx) * D + tid * 2]) = z;
        *reinterpret_cast<float2*>(&out[size_t(idx) * D + 128 + tid * 2]) = z;
        return;
    }
    const float inv = 1.0f / a.sum;
    bool nf = !finite_bits(a.max) || !finite_bits(a.sum);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float v = mul(acc[i], inv);
        if (!finite_bits(acc[i]) || !finite_bits(v)) nf = true;
        acc[i] = v;
    }
    *reinterpret_cast<float2*>(&out[size_t(idx) * D + tid * 2]) =
        make_float2(acc[0], acc[1]);
    *reinterpret_cast<float2*>(&out[size_t(idx) * D + 128 + tid * 2]) =
        make_float2(acc[2], acc[3]);
    if (nf) atomicOr(error, nonfinite);
}
#endif  // __HIP_DEVICE_COMPILE__

template <class Row, bool SHARED>
__global__ __launch_bounds__(kWmmaThreads) void flash_prefill_dsa_wmma_kernel(
        const float* __restrict__ q, const Row* __restrict__ kv, int rows,
        const int* __restrict__ indices, int M, int n, int S,
        float* __restrict__ out, State* __restrict__ states,
        unsigned* __restrict__ error) {
#if defined(__HIP_DEVICE_COMPILE__)
    if (warpSize != 32 || blockDim.x != kWmmaThreads || blockDim.y != 1 ||
        blockDim.z != 1 || gridDim.x != unsigned(2 * M * S) ||
        gridDim.y != 1 || gridDim.z != 1)
        __builtin_trap();
    wmma_body<Row, SHARED>(q, kv, rows, indices, M, n, S, out, states, error);
#else
    (void)q; (void)kv; (void)rows; (void)indices; (void)M; (void)n; (void)S;
    (void)out; (void)states; (void)error;
#endif
}

__global__ __launch_bounds__(64) void flash_prefill_dsa_merge_kernel(
        const State* __restrict__ states, int S, int M, float* __restrict__ out,
        unsigned* __restrict__ error) {
#if defined(__HIP_DEVICE_COMPILE__)
    if (warpSize != 32 || blockDim.x != 64 || blockDim.y != 1 ||
        blockDim.z != 1 || gridDim.x != unsigned(M * H) || gridDim.y != 1 ||
        gridDim.z != 1 || S < 1)
        __builtin_trap();
    merge_body(states, S, M, out, error);
#else
    (void)states; (void)S; (void)M; (void)out; (void)error;
#endif
}

// ---------------------------------------------------------------------------
// Host launchers (S==1: single attention kernel; S>1: attention + merge).
// ---------------------------------------------------------------------------
template <class Row, bool SHARED>
inline hipError_t launch_wmma(const float* q, const Row* kv, int rows,
                              const int* indices, int M, int n, int S,
                              float* out, State* states, unsigned* error,
                              hipStream_t stream = nullptr) {
    if (M <= 0 || S < 1) return hipErrorInvalidValue;
    flash_prefill_dsa_wmma_kernel<Row, SHARED>
        <<<dim3(unsigned(2 * M * S)), kWmmaThreads, 0, stream>>>(
            q, kv, rows, indices, M, n, S, out, states, error);
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return e;
    if (S > 1) {
        flash_prefill_dsa_merge_kernel<<<dim3(unsigned(M * H)), 64, 0, stream>>>(
            states, S, M, out, error);
        e = hipGetLastError();
    }
    return e;
}

// ---------------------------------------------------------------------------
// Arm A: scalar/DPP dsa-style prefill baseline. One CTA per token, 512
// threads = 16 waves, each wave owns 2 heads (16-lane rows), exactly the dsa
// splitk_dot_lanes dot + serial splitk_step/combine softmax. 8-key F32 KV tile
// in LDS (16 KiB), decoded once per key row for all 32 heads.
// ---------------------------------------------------------------------------
inline constexpr int kDppThreads = 512;
inline constexpr int kDppTile = 8;

template <class Row>
__device__ __forceinline__ void dpp_body(const float* __restrict__ q,
                                         const Row* __restrict__ kv, int rows,
                                         const int* __restrict__ indices, int M,
                                         int n, bool shared,
                                         float* __restrict__ out,
                                         unsigned* __restrict__ error) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ __align__(16) float s_kv[kDppTile][2 * D];
    __shared__ int s_bad;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 4;
    const int head = 2 * wave + g;
    const int m = blockIdx.x;
    if (tid == 0) s_bad = (M < 1 || n < 0 || n > K || rows < 0) ? 1 : 0;
    __syncthreads();
    if (s_bad) {
        if (tid == 0) atomicOr(error, invalid);
        return;
    }
    const int* list = indices + (shared ? (m / TILE_Q) * K : m * K);

    float qv[16];
    {
        const float* qh = q + (size_t(m) * H + head) * D;
        const int jj = tid & 15;  // dpp 16-lane dim layout of dsa splitk_dot_lanes
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float4 v = *reinterpret_cast<const float4*>(qh + 64 * c + 4 * jj);
            qv[4 * c + 0] = v.x;
            qv[4 * c + 1] = v.y;
            qv[4 * c + 2] = v.z;
            qv[4 * c + 3] = v.w;
        }
    }
    Stats st{neg_inf, 0.0f};
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    for (int base = 0; base < n; base += kDppTile) {
        const int cnt = (n - base < kDppTile) ? (n - base) : kDppTile;
        // Thread x handles elem e of key r = x / 512: one full key row per
        // 512-thread sweep, perfectly coalesced F16/FP8 decode into F32 LDS.
        for (int x = tid; x < cnt * (2 * D); x += kDppThreads) {
            const int r = x / (2 * D);
            const int e = x % (2 * D);
            int p = list[base + r];
            if (p != -1 && (p < 0 || p >= rows)) {
                if (e == 0) atomicOr(error, invalid);
                p = -1;
            }
            s_kv[r][e] = (p >= 0) ? row_elem(kv[p], e) : 0.0f;
        }
        __syncthreads();
        const int jr = tid & 15;
        for (int r = 0; r < cnt; ++r) {
            const int pr = list[base + r];
            if (pr < 0 || pr >= rows) continue;
            const float* krow = &s_kv[r][0];
            const float* vrow = &s_kv[r][D];
            float a0, a1, a2, a3;
            {
                const float4 k0 = *reinterpret_cast<const float4*>(krow + 4 * jr);
                const float4 k1 = *reinterpret_cast<const float4*>(krow + 64 + 4 * jr);
                a0 = mac(qv[0], k0.x, 0.0f);
                a0 = mac(qv[1], k0.y, a0);
                a0 = mac(qv[2], k0.z, a0);
                a0 = mac(qv[3], k0.w, a0);
                a1 = mac(qv[4], k1.x, 0.0f);
                a1 = mac(qv[5], k1.y, a1);
                a1 = mac(qv[6], k1.z, a1);
                a1 = mac(qv[7], k1.w, a1);
            }
            {
                const float4 k2 = *reinterpret_cast<const float4*>(krow + 128 + 4 * jr);
                const float4 k3 = *reinterpret_cast<const float4*>(krow + 192 + 4 * jr);
                a2 = mac(qv[8], k2.x, 0.0f);
                a2 = mac(qv[9], k2.y, a2);
                a2 = mac(qv[10], k2.z, a2);
                a2 = mac(qv[11], k2.w, a2);
                a3 = mac(qv[12], k3.x, 0.0f);
                a3 = mac(qv[13], k3.y, a3);
                a3 = mac(qv[14], k3.z, a3);
                a3 = mac(qv[15], k3.w, a3);
            }
            float p = add(add(a0, a1), add(a2, a3));
            {
                float r8, x1, x2, r4;
                asm("v_add_f32_dpp %0, %1, %1 row_ror:8 row_mask:0xf bank_mask:0xf" : "=v"(r8) : "v"(p));
                asm("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(x1) : "v"(r8));
                asm("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(x2) : "v"(x1));
                asm("v_add_f32_dpp %0, %1, %1 row_ror:4 row_mask:0xf bank_mask:0xf" : "=v"(r4) : "v"(x2));
                p = r4;
            }
            const float score = add(mul(p, kScoreScale), 0.0f);
            const Factors f = splitk_step(st, score);
            {
                const float4 v0 = *reinterpret_cast<const float4*>(vrow + 4 * jr);
                const float4 v1 = *reinterpret_cast<const float4*>(vrow + 64 + 4 * jr);
                const float4 v2 = *reinterpret_cast<const float4*>(vrow + 128 + 4 * jr);
                const float4 v3 = *reinterpret_cast<const float4*>(vrow + 192 + 4 * jr);
                acc[0] = splitk_combine(acc[0], v0.x, f);
                acc[1] = splitk_combine(acc[1], v0.y, f);
                acc[2] = splitk_combine(acc[2], v0.z, f);
                acc[3] = splitk_combine(acc[3], v0.w, f);
                acc[4] = splitk_combine(acc[4], v1.x, f);
                acc[5] = splitk_combine(acc[5], v1.y, f);
                acc[6] = splitk_combine(acc[6], v1.z, f);
                acc[7] = splitk_combine(acc[7], v1.w, f);
                acc[8] = splitk_combine(acc[8], v2.x, f);
                acc[9] = splitk_combine(acc[9], v2.y, f);
                acc[10] = splitk_combine(acc[10], v2.z, f);
                acc[11] = splitk_combine(acc[11], v2.w, f);
                acc[12] = splitk_combine(acc[12], v3.x, f);
                acc[13] = splitk_combine(acc[13], v3.y, f);
                acc[14] = splitk_combine(acc[14], v3.z, f);
                acc[15] = splitk_combine(acc[15], v3.w, f);
            }
        }
        __syncthreads();
    }
    const int j2 = tid & 15;
    float inv = 0.0f;
    bool nf = false;
    if (st.sum == 0.0f) {
        atomicOr(error, empty);
    } else {
        inv = 1.0f / st.sum;
        if (!finite_bits(st.max) || !finite_bits(st.sum)) nf = true;
    }
    if (nf) atomicOr(error, nonfinite);
    float* oh = out + (size_t(m) * H + head) * D;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int col = 64 * c + 4 * j2;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float v = mul(acc[4 * c + r], inv);
            oh[col + r] = v;
            if (!finite_bits(acc[4 * c + r]) || !finite_bits(v))
                atomicOr(error, nonfinite);
        }
    }
#else
    (void)q; (void)kv; (void)rows; (void)indices; (void)M; (void)n; (void)shared;
    (void)out; (void)error;
#endif
}

template <class Row>
__global__ __launch_bounds__(kDppThreads) void flash_prefill_dsa_dpp_kernel(
        const float* __restrict__ q, const Row* __restrict__ kv, int rows,
        const int* __restrict__ indices, int M, int n, bool shared,
        float* __restrict__ out, unsigned* __restrict__ error) {
#if defined(__HIP_DEVICE_COMPILE__)
    if (warpSize != 32 || blockDim.x != kDppThreads || blockDim.y != 1 ||
        blockDim.z != 1 || gridDim.x != unsigned(M) || gridDim.y != 1 ||
        gridDim.z != 1)
        __builtin_trap();
    dpp_body<Row>(q, kv, rows, indices, M, n, shared, out, error);
#else
    (void)q; (void)kv; (void)rows; (void)indices; (void)M; (void)n; (void)shared;
    (void)out; (void)error;
#endif
}

template <class Row>
inline hipError_t launch_dpp(const float* q, const Row* kv, int rows,
                             const int* indices, int M, int n, bool shared,
                             float* out, unsigned* error,
                             hipStream_t stream = nullptr) {
    if (M <= 0) return hipErrorInvalidValue;
    flash_prefill_dsa_dpp_kernel<Row>
        <<<dim3(unsigned(M)), kDppThreads, 0, stream>>>(
            q, kv, rows, indices, M, n, shared, out, error);
    return hipGetLastError();
}

}  // namespace fpdsa
