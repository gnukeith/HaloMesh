#include <hip/hip_runtime.h>

#include "hmf8_spec.hpp"

#if defined(__HIP_DEVICE_COMPILE__)
#if !defined(__gfx1151__)
#error "hmf8_gfx1151.hip requires --offload-arch=gfx1151"
#endif
#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != 32)
#error "hmf8_gfx1151.hip requires wave32"
#endif
#endif

namespace hmf8_gpu {

using namespace hmf8;

inline constexpr unsigned kThreads = 256;
inline constexpr unsigned kWavesPerBlock = kThreads / kLanes;

static_assert(kThreads == kLutSize, "one thread loads one LUT entry");

// Mirrors kernels/hip/wave.hpp for wave32 exact reductions and scans.
constexpr unsigned kPermLo = 0x76543210u;
constexpr unsigned kPermHi = 0xfedcba98u;
constexpr unsigned swizzle_xor(unsigned mask) { return 31u | (mask << 10); }
constexpr unsigned quad_xor(unsigned mask) { return mask == 2u ? 0x4eu : 0xb1u; }

template <unsigned Mask, class T>
__device__ __forceinline__ T exchange(T v) {
    static_assert(Mask == 1u || Mask == 2u || Mask == 4u || Mask == 8u || Mask == 16u);
    auto u = __builtin_bit_cast(unsigned, v);
    if constexpr (Mask == 16u)
        u = __builtin_amdgcn_permlanex16(0, u, kPermLo, kPermHi, false, true);
    else if constexpr (Mask >= 4u)
        u = __builtin_amdgcn_ds_swizzle(u, swizzle_xor(Mask));
    else
        u = __builtin_amdgcn_update_dpp(0, u, quad_xor(Mask), 15, 15, true);
    return __builtin_bit_cast(T, u);
}

__device__ __forceinline__ unsigned scan_wave_inclusive_u32(unsigned value, unsigned lane) {
    unsigned result = value;
    auto merge = [&]<unsigned D>() {
        unsigned adjacent = exchange<D>(value);
        if (lane & D) result += adjacent;
        value += adjacent;
    };
    merge.template operator()<1u>();
    merge.template operator()<2u>();
    merge.template operator()<4u>();
    merge.template operator()<8u>();
    merge.template operator()<16u>();
    return result;
}

// Descending XOR butterfly matching kernels/hip/wave.hpp:sum_wave<32>.
__device__ __forceinline__ float sum_wave32(float v) {
    v = strict_add(v, exchange<16u>(v));
    v = strict_add(v, exchange<8u>(v));
    v = strict_add(v, exchange<4u>(v));
    asm("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1]" : "=v"(v) : "v"(v));
    asm("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2]" : "=v"(v) : "v"(v));
    return v;
}

__device__ __forceinline__ void sync_lds() {
    __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
}

__device__ __forceinline__ void reject(uint32_t *err, uint32_t code = HM_NONFINITE) {
    atomicCAS(err, 0u, code);
}

template <class T>
__device__ __forceinline__ T nt_load(const void *p) {
    return __builtin_nontemporal_load(reinterpret_cast<const T *>(p));
}

__device__ __forceinline__ uint32_t load_u32_unaligned(const uint8_t *p) {
    uint32_t v = 0;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

template <unsigned M>
__device__ __forceinline__ void accumulate_weight(const uint16_t *x_bf16, unsigned cols,
                                                  unsigned col, float wf, float (&grp)[M],
                                                  bool &nonfinite) {
#pragma unroll
    for (unsigned m = 0; m < M; ++m) {
        const float xv = bf16_to_f32(x_bf16[size_t(m) * cols + col]);
        if (!is_finite_f32(xv)) nonfinite = true;
        grp[m] = strict_fma(xv, wf, grp[m]);
    }
}

template <unsigned M>
__device__ __forceinline__ void run_raw_row(const uint16_t *x_bf16, const uint8_t *w_raw,
                                            const uint8_t *scales, unsigned row, unsigned lane,
                                            unsigned cols, unsigned blocks, float (&acc)[M],
                                            bool &nonfinite) {
    const uint8_t *row_raw = w_raw + size_t(row) * cols;
    uint32_t nan_flags = 0u;
    for (unsigned b = lane; b < blocks; b += kLanes) {
        const uint8_t sb = scales[size_t(row / 32u) * blocks + b];
        if (sb == 255u) nonfinite = true;
        const float w_scale = e8m0_scale(sb);
        const uint8_t *blk = row_raw + size_t(b) * kBlockElems;
        float grp[M]{};
#pragma unroll
        for (unsigned w = 0; w < 8u; ++w) {
            const uint32_t word = nt_load<uint32_t>(blk + w * 4u);
            nan_flags |= fp8_nan_flags_u32(word);
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                const uint32_t byte_val = (word >> (j * 8u)) & 0xFFu;
                accumulate_weight<M>(x_bf16, cols, b * kBlockElems + w * 4u + j,
                                     e4m3_to_f32(byte_val), grp, nonfinite);
            }
        }
#pragma unroll
        for (unsigned m = 0; m < M; ++m) {
            acc[m] = strict_add(acc[m], strict_mul(grp[m], w_scale));
        }
    }
    if (nan_flags & 0x80808080u) nonfinite = true;
}

// Allocate 512 B LDS only for Packed=true; Packed=false stays at 0 B LDS.
template <bool Packed>
struct LutStorage {
    __device__ __forceinline__ uint16_t *ptr() { return nullptr; }
};
template <>
struct LutStorage<true> {
    uint16_t data[kLutSize];
    __device__ __forceinline__ uint16_t *ptr() { return data; }
};

// Fused wave32 GEMV for M in {1, 4, 8}.
// Packed=true reads HMF8 (512 B LDS single-lookup LUT + coalesced 4-bit sm + per-lane exp stream).
// Packed=false reads raw F8_E4M3 with identical wave geometry, scale indexing, and reduction order.
// Host must validate the HMF8 container at load time before launching Packed=true.
template <unsigned M, bool Packed>
__launch_bounds__(kThreads, 4)
__global__ void hmf8_gemv_kernel(const uint16_t *__restrict__ x_bf16,
                                 const uint8_t *__restrict__ weights,
                                 const uint8_t *__restrict__ scales,
                                 float *__restrict__ y_fp32,
                                 unsigned rows, unsigned cols,
                                 uint32_t *__restrict__ device_error) {
    static_assert(M == 1u || M == 4u || M == 8u);

    __shared__ LutStorage<Packed> lut_store;
    uint16_t *lut = lut_store.ptr();
    const unsigned wave = threadIdx.x / kLanes;
    const unsigned lane = threadIdx.x % kLanes;
    const unsigned row = blockIdx.x * kWavesPerBlock + wave;
    const unsigned blocks = cols / kBlockElems;
    bool is_raw_tensor = !Packed;

    if constexpr (Packed) {
        const auto *hdr = reinterpret_cast<const Hmf8Header *>(weights);
        is_raw_tensor = (hdr->flags & kFlagRawTensor) != 0u;
        if (!is_raw_tensor) {
            if (threadIdx.x == 0u) {
                if (!build_decode_lut(hdr->code_lens, lut)) {
                    lut[0] = 0u;
                    reject(device_error, HM_INVALID_ARGUMENT);
                }
            }
            sync_lds();
            if (lut[0] == 0u) return;
            // Pre-shift exp4 into bits 6..3 once in LDS to remove a shift per decoded weight.
            const uint16_t entry = lut[threadIdx.x];
            lut[threadIdx.x] = static_cast<uint16_t>((entry & 0xFF00u) | ((entry & 0x0Fu) << 3));
            sync_lds();
        }
    }

    if (row >= rows) return;

    float acc[M]{};
    bool nonfinite = false;

    if (!Packed || is_raw_tensor) {
        const uint8_t *raw_ptr = Packed ? (weights + kHeaderBytes) : weights;
        run_raw_row<M>(x_bf16, raw_ptr, scales, row, lane, cols, blocks, acc, nonfinite);
    } else {
        const auto *hdr = reinterpret_cast<const Hmf8Header *>(weights);
        const uint8_t *sm_base = weights + hdr->sm_offset;
        const auto *row_offs = reinterpret_cast<const uint32_t *>(weights + hdr->row_off_offset);
        const uint8_t *lane_lens = weights + hdr->lane_len_offset;
        const uint8_t *exp_base = weights + hdr->exp_offset;

        const uint32_t entry = row_offs[row];
        const bool row_is_raw = (entry & kRowRawFlag) != 0u;
        const uint32_t r_start = entry & kRowOffsetMask;
        uint32_t nan_flags = 0u;

        if (row_is_raw) {
            const uint8_t *rexp = exp_base + r_start;
            for (unsigned b = lane; b < blocks; b += kLanes) {
                const uint8_t sb = scales[size_t(row / 32u) * blocks + b];
                if (sb == 255u) nonfinite = true;
                const float w_scale = e8m0_scale(sb);
                float grp[M]{};
#pragma unroll
                for (unsigned w = 0; w < 4u; ++w) {
                    uint32_t sm_word = nt_load<uint32_t>(
                        sm_base + sm_word_byte_offset(row, blocks, b, w));
                    const uint32_t eword = nt_load<uint32_t>(rexp + b * 16u + w * 4u);
#pragma unroll
                    for (unsigned j = 0; j < 8u; ++j) {
                        const uint32_t exp4 = (eword >> (4u * j)) & 15u;
                        const uint32_t sm4 = sm_word & 15u;
                        sm_word >>= 4;
                        const uint32_t byte_val = ((sm4 & 8u) << 4) | (exp4 << 3) | (sm4 & 7u);
                        nan_flags |= fp8_nan_flag_byte(byte_val);
                        accumulate_weight<M>(x_bf16, cols, b * kBlockElems + w * 8u + j,
                                             e4m3_to_f32(byte_val), grp, nonfinite);
                    }
                }
#pragma unroll
                for (unsigned m = 0; m < M; ++m) {
                    acc[m] = strict_add(acc[m], strict_mul(grp[m], w_scale));
                }
            }
        } else {
            const unsigned my_len = lane_lens[size_t(row) * kLanes + lane];
            const unsigned lane_off = scan_wave_inclusive_u32(my_len, lane) - my_len;
            uint32_t cur = r_start + lane_off;
            const uint32_t lane_end = cur + my_len;
            uint64_t bitbuf = 0;
            unsigned bits_in = 0;

            for (unsigned b = lane; b < blocks; b += kLanes) {
                const uint8_t sb = scales[size_t(row / 32u) * blocks + b];
                if (sb == 255u) nonfinite = true;
                const float w_scale = e8m0_scale(sb);
                float grp[M]{};
#pragma unroll
                for (unsigned w = 0; w < 4u; ++w) {
                    uint32_t sm_word = nt_load<uint32_t>(
                        sm_base + sm_word_byte_offset(row, blocks, b, w));
#pragma unroll
                    for (unsigned half = 0; half < 2u; ++half) {
                        if (bits_in < 32u && cur < lane_end) {
                            const uint32_t w32 = load_u32_unaligned(exp_base + cur);
                            cur += 4u;
                            bitbuf |= uint64_t(w32) << bits_in;
                            bits_in += 32u;
                        }
#pragma unroll
                        for (unsigned j = 0; j < 4u; ++j) {
                            const uint16_t e = lut[bitbuf & 0xFFu];
                            const unsigned clen = e >> 8;
                            bitbuf >>= clen;
                            bits_in -= clen;
                            const uint32_t sm4 = sm_word & 15u;
                            sm_word >>= 4;
                            const uint32_t byte_val =
                                ((sm4 & 8u) << 4) | (e & 0x78u) | (sm4 & 7u);
                            nan_flags |= fp8_nan_flag_byte(byte_val);
                            accumulate_weight<M>(x_bf16, cols,
                                                 b * kBlockElems + w * 8u + half * 4u + j,
                                                 e4m3_to_f32(byte_val), grp, nonfinite);
                        }
                    }
                }
#pragma unroll
                for (unsigned m = 0; m < M; ++m) {
                    acc[m] = strict_add(acc[m], strict_mul(grp[m], w_scale));
                }
            }
        }
        if (nan_flags & 0x80u) nonfinite = true;
    }

#pragma unroll
    for (unsigned m = 0; m < M; ++m) {
        const float total = sum_wave32(acc[m]);
        if (!lane) {
            if (!is_finite_f32(total)) nonfinite = true;
            y_fp32[size_t(m) * rows + row] = total;
        }
    }
    if (nonfinite) reject(device_error, HM_NONFINITE);
}

template <unsigned M, bool Packed>
inline Status launch_hmf8_gemv(hipStream_t stream, const uint16_t *x_bf16,
                               const uint8_t *weights, const uint8_t *scales,
                               float *y_fp32, unsigned rows, unsigned cols,
                               uint32_t *device_error) {
    if (!x_bf16 || !weights || !scales || !y_fp32 || !device_error ||
        (reinterpret_cast<uintptr_t>(x_bf16) & 1u) != 0u ||
        (reinterpret_cast<uintptr_t>(y_fp32) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(device_error) & 3u) != 0u ||
        (Packed && (reinterpret_cast<uintptr_t>(weights) & 15u) != 0u) ||
        rows == 0u || cols < kBlockElems || (cols % kBlockElems) != 0u) {
        return HM_INVALID_ARGUMENT;
    }
    const dim3 grid((rows + kWavesPerBlock - 1u) / kWavesPerBlock);
    hmf8_gemv_kernel<M, Packed><<<grid, kThreads, 0, stream>>>(
        x_bf16, weights, scales, y_fp32, rows, cols, device_error);
    return hipGetLastError() == hipSuccess ? HM_OK : HM_HIP_ERROR;
}

} // namespace hmf8_gpu
