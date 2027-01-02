#pragma once
// BF12+CSR M=1..4 dense BF16 GEMV, gfx1151 (RDNA3.5) wave32.
// Same arithmetic contract as LD318 / observed.hpp:
//   CTA = 8 waves x 32 lanes = 256; each wave owns 1 row and streams K_TILE=256 tiles.
//   X[T][256] loaded once per CTA into LDSage; lane l decodes 8 consecutive cols
//   (b64 sm + b32 nib, 2 coalesced loads) -> b128 LDS -> step g reads col 32g+l
//   -> chain k=l+32g ascending -> exact 16,8,4,2,1 tree. CSR outliers patched per row
//   into the wave's LDS tile behind a warp-uniform sorted cursor (clamped row_ptr).
//
// Lead cross-build (never on compute node):
//   hipcc -O3 -std=c++20 -ffp-contract=off -fno-fast-math --offload-arch=gfx1151 \
//         -mwavefrontsize64=false -I. -o bf12_csr_bench bf12_csr_bench.hip
// ISA expectation: global_load_dwordx2 (sm b64) + global_load_dword (nib b32),
// v_perm_b32 x? decode8 ~39 VALU/8w, v_fma_f32 x32/8w/T4, ds_write_b128 + 8x ds_read_u16,
// 0 LDS LUT (lut in 4 SGPR), <=64 VGPR, 0 scratch/spill, 0 FP64.

#include <hip/hip_runtime.h>

#include "bf12_csr_spec.hpp"

#if defined(__HIP_DEVICE_COMPILE__)
#if !defined(__GFX11__)
#error "bf12_csr_gfx1151.hip requires gfx11/gfx1151 (__GFX11__)"
#endif
#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != 32)
#error "bf12_csr_gfx1151.hip requires wave32 (-mwavefrontsize64=false)"
#endif
#endif

namespace bf12_csr {
namespace gfx1151 {

using WV = uint32_t __attribute__((ext_vector_type(4), may_alias));
static_assert(sizeof(WV) == 16 && alignof(WV) == 16);

__device__ __forceinline__ WV nt_load_u128(const void *p) {
    const WV *v = reinterpret_cast<const WV *>(p);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return __builtin_nontemporal_load(v);
#else
    return *v;
#endif
}
__device__ __forceinline__ uint64_t nt_load_u64(const void *p) {
    const uint64_t *v = reinterpret_cast<const uint64_t *>(p);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return __builtin_nontemporal_load(v);
#else
    return *v;
#endif
}
__device__ __forceinline__ uint32_t nt_load_u32(const void *p) {
    const uint32_t *v = reinterpret_cast<const uint32_t *>(p);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return __builtin_nontemporal_load(v);
#else
    return *v;
#endif
}

// Identical wave32 tree helpers to LD318 (16/8/4/2/1 XOR + dpp quad adds).
template <unsigned Mask>
__device__ __forceinline__ float wave32_xor_f32(float v) {
    static_assert(Mask == 1u || Mask == 2u || Mask == 4u || Mask == 8u || Mask == 16u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    uint32_t u = f32_bits(v);
    if constexpr (Mask == 16u) {
        u = __builtin_amdgcn_permlanex16(0, u, 0x76543210u, 0xFEDCBA98u, false, true);
    } else if constexpr (Mask >= 4u) {
        u = __builtin_amdgcn_ds_swizzle(u, 31u | (Mask << 10));
    } else if constexpr (Mask == 2u) {
        u = __builtin_amdgcn_update_dpp(0, u, 0x4Eu, 15, 15, true);
    } else {
        u = __builtin_amdgcn_update_dpp(0, u, 0xB1u, 15, 15, true);
    }
    return bits_f32(u);
#else
    return __shfl_xor(v, int(Mask), 32);
#endif
}

__device__ __forceinline__ float sum_wave32_f32(float v) {
    v = strict_f32_add(v, wave32_xor_f32<16>(v));
    v = strict_f32_add(v, wave32_xor_f32<8>(v));
    v = strict_f32_add(v, wave32_xor_f32<4>(v));
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    asm("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1]" : "=v"(v) : "v"(v));
    asm("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2]" : "=v"(v) : "v"(v));
#else
    v = strict_f32_add(v, wave32_xor_f32<2>(v));
    v = strict_f32_add(v, wave32_xor_f32<1>(v));
#endif
    return v;
}

__device__ __forceinline__ bool wave32_any(bool pred) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __ballot(pred) != 0ull;
#else
    return pred;
#endif
}

__device__ __forceinline__ void flag_err(uint32_t *d_err, uint32_t bits) {
    if (d_err && bits != kErrNone) atomicOr(d_err, bits);
}

// Cooperative CTA X[T][tlen] load into LDS (float4 full tiles, tlen=128 tail ok).
template <uint32_t MaxT>
__device__ __forceinline__ void load_x_tile(float (&lds_x)[MaxT][kTileK],
                                            uint32_t (&lds_x_bad)[MaxT],
                                            const float *__restrict__ x_f32,
                                            uint32_t K, uint32_t kt, uint32_t tlen,
                                            uint32_t T, uint32_t tid) {
    const bool aligned16 = (reinterpret_cast<uintptr_t>(x_f32) & 15u) == 0u;
    if (aligned16) {
        const uint32_t v4_per_t = tlen >> 2; // 64 (256 cols) or 32 (128 cols)
        const uint32_t shift = (v4_per_t == 64u) ? 6u : 5u;
        const uint32_t mask = v4_per_t - 1u;
        const uint32_t total = T * v4_per_t;
        for (uint32_t idx = tid; idx < total; idx += kCtaThreads) {
            const uint32_t t = idx >> shift;
            const uint32_t v4 = idx & mask;
            const float4 xv = reinterpret_cast<const float4 *>(
                x_f32 + size_t(t) * K + kt)[v4];
            if (!is_finite_f32(xv.x) || !is_finite_f32(xv.y) ||
                !is_finite_f32(xv.z) || !is_finite_f32(xv.w)) {
                lds_x_bad[t] = 1u;
            }
            *reinterpret_cast<float4 *>(&lds_x[t][v4 * 4u]) = xv;
        }
    } else {
#pragma unroll
        for (uint32_t t = 0u; t < MaxT; ++t) {
            if (t < T) {
                for (uint32_t c = tid; c < tlen; c += kCtaThreads) {
                    const float v = x_f32[size_t(t) * K + kt + c];
                    if (!is_finite_f32(v)) lds_x_bad[t] = 1u;
                    lds_x[t][c] = v;
                }
            }
        }
    }
}

// Unrolled residue steps: col = 32*step + lane (NSteps=8 full tile, 4 K%256 tail).
// FullT=true is the hot M=MaxT path (all T loads/FMAs unconditional, no lane-mask branches).
template <uint32_t MaxT, uint32_t NSteps, bool FullT>
__device__ __forceinline__ void weight_steps(const float (&lds_x)[MaxT][kTileK],
                                             const uint16_t *lds_w_wave,
                                             float (&acc)[MaxT], bool &w_bad,
                                             uint32_t T, uint32_t lane) {
#pragma unroll
    for (uint32_t step = 0u; step < NSteps; ++step) {
        const uint32_t col = (step << 5) + lane;
        float xv[MaxT];
#pragma unroll
        for (uint32_t t = 0u; t < MaxT; ++t)
            xv[t] = (FullT || t < T) ? lds_x[t][col] : 0.0f;
        const uint16_t wu = lds_w_wave[col];
        if (!is_finite_bf16(wu)) {
            w_bad = true;
            continue;
        }
        const float wf = bf16_to_f32(wu);
#pragma unroll
        for (uint32_t t = 0u; t < MaxT; ++t) {
            if (FullT || t < T) acc[t] = strict_f32_fma(wf, xv[t], acc[t]);
        }
    }
}

// Shared tail: wave32 tree reduce + lane0 store + sticky nonfinite flags.
template <uint32_t MaxT, bool FullT>
__device__ __forceinline__ void reduce_store_row(
    const float (&acc)[MaxT], bool w_bad, const uint32_t (&lds_x_bad)[MaxT],
    float *__restrict__ y_f32, uint32_t *__restrict__ d_err,
    uint32_t row, uint32_t N, uint32_t T, uint32_t lane) {
    const bool wb = wave32_any(w_bad);
    uint32_t local_err = kErrNone;
    if (lane == 0u && wb) local_err |= kErrNonFiniteWeight;
#pragma unroll
    for (uint32_t t = 0u; t < MaxT; ++t) {
        if (FullT || t < T) {
            const float total = sum_wave32_f32(acc[t]);
            if (lane == 0u) {
                if (lds_x_bad[t] != 0u) local_err |= kErrNonFiniteInput;
                if (!is_finite_f32(total)) local_err |= kErrNonFiniteOutput;
                y_f32[size_t(t) * N + row] = total;
            }
        }
    }
    if (lane == 0u && local_err != kErrNone) flag_err(d_err, local_err);
}

// Exact LD318 arithmetic contract, decoded from BF12+CSR (lut in 4 SGPR args).
template <uint32_t MaxT, bool FullT>
__launch_bounds__(kCtaThreads)
__global__ void bf12_csr_gemv_kernel(
    const uint8_t *__restrict__ sm_plane,    // [N, Kp]
    const uint8_t *__restrict__ nib_plane,   // [N, Kp/2]
    const uint32_t *__restrict__ row_ptr,    // [N+1]
    const uint32_t *__restrict__ csr_entries, // [nnz] (bits<<16)|col
    uint32_t lut0, uint32_t lut1, uint32_t lut2, uint32_t lut3,
    const float *__restrict__ x_f32,         // [T, K]
    float *__restrict__ y_f32,               // [T, N]
    uint32_t *__restrict__ d_err,
    uint32_t N, uint32_t K, uint32_t Kp, uint32_t nnz, uint32_t T) {
    static_assert(MaxT == 1u || MaxT == 4u);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grid_x = blockIdx.x;

    const bool bad_launch =
        (blockDim.x != kCtaThreads || blockDim.y != 1u || blockDim.z != 1u ||
         gridDim.y != 1u || gridDim.z != 1u || N == 0u || K == 0u ||
         (K & 127u) != 0u || K > 65535u || Kp < round_up_u32(K, kTileK) ||
         (Kp & (kTileK - 1u)) != 0u || T == 0u || T > MaxT ||
         (FullT && T != MaxT) ||
         grid_x < ceil_div_u32(N, kWavesPerCta) ||
         !is_ptr_aligned(sm_plane, 8u) || !is_ptr_aligned(nib_plane, 4u) ||
         !is_ptr_aligned(row_ptr, 4u) || !is_ptr_aligned(csr_entries, 4u) ||
         !is_ptr_aligned(x_f32, 4u) || !is_ptr_aligned(y_f32, 4u) ||
         !is_ptr_aligned(d_err, 4u));
    if (bad_launch) {
        if (tid == 0u) flag_err(d_err, kErrLaunchContract);
        return;
    }

    alignas(16) __shared__ float lds_x[MaxT][kTileK];
    alignas(16) __shared__ uint16_t lds_w[kWavesPerCta][kTileK];
    __shared__ uint32_t lds_x_bad[MaxT];

    if (tid < MaxT) lds_x_bad[tid] = 0u;
    __syncthreads();

    const uint32_t row = grid_x * kWavesPerCta + wave;
    const bool row_valid = row < N;
    const uint8_t *sm_row = nullptr;
    const uint8_t *nib_row = nullptr;
    uint32_t csr_i = 0u;
    uint32_t csr_end = 0u;
    if (row_valid) {
        sm_row = sm_plane + size_t(row) * size_t(Kp);
        nib_row = nib_plane + size_t(row) * size_t(Kp >> 1);
        const uint32_t b = row_ptr[row];
        const uint32_t e = row_ptr[row + 1u];
        csr_i = b < nnz ? b : nnz;   // clamped per b12x contract
        csr_end = e < nnz ? e : nnz;
        if (csr_end < csr_i) csr_end = csr_i;
    }

    float acc[MaxT];
#pragma unroll
    for (uint32_t t = 0u; t < MaxT; ++t) acc[t] = 0.0f;
    bool w_bad = false;

    const uint32_t Teff = FullT ? MaxT : T;
    for (uint32_t kt = 0u; kt < K; kt += kTileK) {
        const uint32_t tlen = (K - kt < kTileK) ? (K - kt) : kTileK;

        load_x_tile<MaxT>(lds_x, lds_x_bad, x_f32, K, kt, tlen, Teff, tid);

        if (row_valid) {
            // 2 coalesced NT loads / 8 weights: b64 sm + b32 nib (lane owns cols 8l..8l+7).
            const uint64_t sm8 = nt_load_u64(sm_row + kt + lane * 8u);
            const uint32_t nib4 = nt_load_u32(nib_row + (kt >> 1) + lane * 4u);
            uint32_t w01, w23, w45, w67;
            decode8(uint32_t(sm8), uint32_t(sm8 >> 32), nib4,
                    lut0, lut1, lut2, lut3, w01, w23, w45, w67);
            WV wv;
            wv[0] = w01; wv[1] = w23; wv[2] = w45; wv[3] = w67;
            *reinterpret_cast<WV *>(&lds_w[wave][lane * 8u]) = wv; // ds_write_b128

            // Uniform sorted CSR cursor: patch outliers landing in this tile.
            // col is masked (&255/&31) and never used as a global index.
            const uint32_t tile_end = kt + tlen;
            while (csr_i < csr_end) {
                const uint32_t ent = csr_entries[csr_i];
                const uint32_t col = ent & 0xFFFFu;
                if (col >= tile_end) break;
                if (lane == (col & 31u)) {
                    lds_w[wave][col & 255u] = static_cast<uint16_t>(ent >> 16);
                }
                ++csr_i;
            }
        }
        __syncthreads();

        if (row_valid) {
            if (tlen == kTileK) weight_steps<MaxT, 8u, FullT>(lds_x, &lds_w[wave][0], acc, w_bad, Teff, lane);
            else weight_steps<MaxT, 4u, FullT>(lds_x, &lds_w[wave][0], acc, w_bad, Teff, lane);
        }
        __syncthreads();
    }

    if (row_valid) {
        reduce_store_row<MaxT, FullT>(acc, w_bad, lds_x_bad, y_f32, d_err, row, N, Teff, lane);
    }
}

// Raw BF16 M=4 control kernel (same layout/schedule, 1x b128 load -> LDS).
template <uint32_t MaxT, bool FullT>
__launch_bounds__(kCtaThreads)
__global__ void raw_bf16_gemv_kernel(
    const uint16_t *__restrict__ w_bf16, // [N, K]
    const float *__restrict__ x_f32,     // [T, K]
    float *__restrict__ y_f32,           // [T, N]
    uint32_t *__restrict__ d_err,
    uint32_t N, uint32_t K, uint32_t T) {
    static_assert(MaxT == 1u || MaxT == 4u);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grid_x = blockIdx.x;

    const bool bad_launch =
        (blockDim.x != kCtaThreads || blockDim.y != 1u || blockDim.z != 1u ||
         gridDim.y != 1u || gridDim.z != 1u || N == 0u || K == 0u ||
         (K & 127u) != 0u || K > (1u << 24) || T == 0u || T > MaxT ||
         (FullT && T != MaxT) ||
         grid_x < ceil_div_u32(N, kWavesPerCta) ||
         !is_ptr_aligned(w_bf16, 16u) || !is_ptr_aligned(x_f32, 4u) ||
         !is_ptr_aligned(y_f32, 4u) || !is_ptr_aligned(d_err, 4u));
    if (bad_launch) {
        if (tid == 0u) flag_err(d_err, kErrLaunchContract);
        return;
    }

    alignas(16) __shared__ float lds_x[MaxT][kTileK];
    alignas(16) __shared__ uint16_t lds_w[kWavesPerCta][kTileK];
    __shared__ uint32_t lds_x_bad[MaxT];

    if (tid < MaxT) lds_x_bad[tid] = 0u;
    __syncthreads();

    const uint32_t row = grid_x * kWavesPerCta + wave;
    const bool row_valid = row < N;
    const uint16_t *wr = row_valid ? (w_bf16 + size_t(row) * size_t(K)) : nullptr;

    float acc[MaxT];
#pragma unroll
    for (uint32_t t = 0u; t < MaxT; ++t) acc[t] = 0.0f;
    bool w_bad = false;

    const uint32_t Teff = FullT ? MaxT : T;
    for (uint32_t kt = 0u; kt < K; kt += kTileK) {
        const uint32_t tlen = (K - kt < kTileK) ? (K - kt) : kTileK;
        load_x_tile<MaxT>(lds_x, lds_x_bad, x_f32, K, kt, tlen, Teff, tid);
        if (row_valid && lane * 8u < tlen) {
            const WV wv = nt_load_u128(wr + kt + lane * 8u);
            *reinterpret_cast<WV *>(&lds_w[wave][lane * 8u]) = wv;
        }
        __syncthreads();
        if (row_valid) {
            if (tlen == kTileK) weight_steps<MaxT, 8u, FullT>(lds_x, &lds_w[wave][0], acc, w_bad, Teff, lane);
            else weight_steps<MaxT, 4u, FullT>(lds_x, &lds_w[wave][0], acc, w_bad, Teff, lane);
        }
        __syncthreads();
    }

    if (row_valid) {
        reduce_store_row<MaxT, FullT>(acc, w_bad, lds_x_bad, y_f32, d_err, row, N, Teff, lane);
    }
}

// ---------- Host launchers ----------
struct BF12GemvParams {
    const uint8_t *sm = nullptr;
    const uint8_t *nib = nullptr;
    const uint32_t *row_ptr = nullptr;
    const uint32_t *csr = nullptr;
    uint32_t lut[4] = {0u, 0u, 0u, 0u};
    const float *x = nullptr;
    float *y = nullptr;
    uint32_t *d_err = nullptr;
    uint32_t N = 0u, K = 0u, Kp = 0u, nnz = 0u, T = 0u;
};

inline BF12GemvParams make_bf12_params(const View &v, const float *x, float *y,
                                       uint32_t *d_err, uint32_t T) {
    BF12GemvParams p{};
    p.sm = v.sm;
    p.nib = v.nib;
    p.row_ptr = v.row_ptr;
    p.csr = v.csr;
    for (uint32_t q = 0u; q < 4u; ++q) p.lut[q] = v.lut[q];
    p.x = x;
    p.y = y;
    p.d_err = d_err;
    p.N = v.n_rows;
    p.K = v.k_cols;
    p.Kp = v.k_pad;
    p.nnz = v.nnz;
    p.T = T;
    return p;
}

inline uint32_t validate_bf12_params(const BF12GemvParams &p) {
    if (!p.sm || !p.nib || !p.row_ptr || !p.csr || !p.x || !p.y || !p.d_err)
        return kErrLaunchContract;
    if (p.N == 0u || p.K == 0u || (p.K & 127u) != 0u || p.K > 65535u ||
        p.Kp < round_up_u32(p.K, kTileK) || (p.Kp & (kTileK - 1u)) != 0u ||
        p.T == 0u || p.T > kMaxT) {
        return kErrInvalidDim;
    }
    if (!is_ptr_aligned(p.sm, 8u) || !is_ptr_aligned(p.nib, 4u) ||
        !is_ptr_aligned(p.row_ptr, 4u) || !is_ptr_aligned(p.csr, 4u) ||
        !is_ptr_aligned(p.x, 4u) || !is_ptr_aligned(p.y, 4u) ||
        !is_ptr_aligned(p.d_err, 4u)) {
        return kErrLaunchContract;
    }
    return kErrNone;
}

inline uint32_t launch_bf12_csr_gemv(const BF12GemvParams &p, hipStream_t stream = nullptr,
                                     hipError_t *hip_err_out = nullptr) {
    const uint32_t v = validate_bf12_params(p);
    if (v != kErrNone) {
        if (is_ptr_aligned(p.d_err, 4u)) *p.d_err |= v;
        if (hip_err_out) *hip_err_out = hipSuccess;
        return v;
    }
    const uint32_t gx = ceil_div_u32(p.N, kWavesPerCta);
    hipError_t he;
    if (p.T == 1u) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(bf12_csr_gemv_kernel<1u, true>), dim3(gx, 1u, 1u),
                           dim3(kCtaThreads, 1u, 1u), 0u, stream,
                           p.sm, p.nib, p.row_ptr, p.csr, p.lut[0], p.lut[1], p.lut[2],
                           p.lut[3], p.x, p.y, p.d_err, p.N, p.K, p.Kp, p.nnz, p.T);
    } else if (p.T == 4u) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(bf12_csr_gemv_kernel<4u, true>), dim3(gx, 1u, 1u),
                           dim3(kCtaThreads, 1u, 1u), 0u, stream,
                           p.sm, p.nib, p.row_ptr, p.csr, p.lut[0], p.lut[1], p.lut[2],
                           p.lut[3], p.x, p.y, p.d_err, p.N, p.K, p.Kp, p.nnz, p.T);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(bf12_csr_gemv_kernel<4u, false>), dim3(gx, 1u, 1u),
                           dim3(kCtaThreads, 1u, 1u), 0u, stream,
                           p.sm, p.nib, p.row_ptr, p.csr, p.lut[0], p.lut[1], p.lut[2],
                           p.lut[3], p.x, p.y, p.d_err, p.N, p.K, p.Kp, p.nnz, p.T);
    }
    he = hipGetLastError();
    if (hip_err_out) *hip_err_out = he;
    if (he != hipSuccess) {
        if (is_ptr_aligned(p.d_err, 4u)) *p.d_err |= kErrLaunchContract;
        return kErrLaunchContract;
    }
    return kErrNone;
}

struct RawGemvParams {
    const uint16_t *w = nullptr;
    const float *x = nullptr;
    float *y = nullptr;
    uint32_t *d_err = nullptr;
    uint32_t N = 0u, K = 0u, T = 0u;
};

inline uint32_t launch_raw_bf16_gemv(const RawGemvParams &p, hipStream_t stream = nullptr,
                                     hipError_t *hip_err_out = nullptr) {
    uint32_t v = kErrNone;
    if (!p.w || !p.x || !p.y || !p.d_err) {
        v = kErrLaunchContract;
    } else if (p.N == 0u || p.K == 0u || (p.K & 127u) != 0u || p.K > (1u << 24) ||
               p.T == 0u || p.T > kMaxT) {
        v = kErrInvalidDim;
    } else if (!is_ptr_aligned(p.w, 16u) || !is_ptr_aligned(p.x, 4u) ||
               !is_ptr_aligned(p.y, 4u) || !is_ptr_aligned(p.d_err, 4u)) {
        v = kErrLaunchContract;
    }
    if (v != kErrNone) {
        if (is_ptr_aligned(p.d_err, 4u)) *p.d_err |= v;
        if (hip_err_out) *hip_err_out = hipSuccess;
        return v;
    }
    const uint32_t gx = ceil_div_u32(p.N, kWavesPerCta);
    hipError_t he;
    if (p.T == 1u) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(raw_bf16_gemv_kernel<1u, true>), dim3(gx, 1u, 1u),
                           dim3(kCtaThreads, 1u, 1u), 0u, stream,
                           p.w, p.x, p.y, p.d_err, p.N, p.K, p.T);
    } else if (p.T == 4u) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(raw_bf16_gemv_kernel<4u, true>), dim3(gx, 1u, 1u),
                           dim3(kCtaThreads, 1u, 1u), 0u, stream,
                           p.w, p.x, p.y, p.d_err, p.N, p.K, p.T);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(raw_bf16_gemv_kernel<4u, false>), dim3(gx, 1u, 1u),
                           dim3(kCtaThreads, 1u, 1u), 0u, stream,
                           p.w, p.x, p.y, p.d_err, p.N, p.K, p.T);
    }
    he = hipGetLastError();
    if (hip_err_out) *hip_err_out = he;
    if (he != hipSuccess) {
        if (is_ptr_aligned(p.d_err, 4u)) *p.d_err |= kErrLaunchContract;
        return kErrLaunchContract;
    }
    return kErrNone;
}

} // namespace gfx1151
} // namespace bf12_csr
