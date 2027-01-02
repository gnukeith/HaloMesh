// Bitmask-gated MXFP4 squared_relu W2 v3 kernels for gfx1151 (RDNA 3.5).
//
// Wave32 only. Block = 128 threads = 4 waves = two 64-row tiles x two
// 16-neuron chunks. Each lane owns 32 output rows for one neuron and one
// token per pass; partial chains are strict FMA over g ascending, and the
// 32-neuron tree is reduced in exact order 16, 8, 4, 2, 1 with one LDS
// exchange between the two neuron-chunk waves and shfl_xor for 8, 4, 2, 1.
//
// C == 1 nibble loads are coalesced 16-byte uint4 non-temporal loads; C > 1
// entries replay the same tile in consecutive token passes and use cached loads
// instead so the second pass can hit L1/L2/MALL. Paired lanes (same neuron,
// different row halves) read adjacent halves of one 32-byte sector, so every
// sector fetched is fully used even when active group lists diverge across
// neurons. Scale bytes are cached (reused across neurons).
//
// Mock host-syntax check (no hipcc/GPU):
//   clang++ -x c++ -std=c++20 -fsyntax-only -D__HIPCC__ -Imock_hip -I. \
//     -Wall -Wextra -Wpedantic -Wshadow -Werror relu2_w2_v3_gfx1151.hip
// Cross-build on the dev build host (never on a compute node):
//   hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off \
//     -fno-fast-math -fno-gpu-flush-denormals-to-zero \
//     -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
//     --offload-arch=gfx1151 -I. -c relu2_w2_v3_gfx1151.hip -o relu2_w2_v3.o

#include <hip/hip_runtime.h>

#include "relu2_w2_v3_spec.hpp"

namespace relu2w2 {

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)
#error "relu2_w2_v3_gfx1151 requires wave32 (gfx1151 / -mno-wavefrontsize64)"
#endif
static_assert(kLanes == 32u && kRowsPerLane == 32u, "wave32 lane layout");
static_assert(kTileRows == 64u && kTileWaves == 2u, "64-row tile pair layout");
#endif

__device__ __forceinline__ bool wave32_ok_dev() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    return __builtin_amdgcn_wavefrontsize() == 32;
#else
    return true;
#endif
}

__device__ __forceinline__ void flag_error_dev(uint32_t* err_flag, uint32_t bits) {
    if (err_flag != nullptr && is_ptr_aligned(err_flag, 4u) && bits != kErrNone)
        atomicOr(err_flag, bits);
}

__device__ __forceinline__ uint32_t v3_shfl_xor_u32(uint32_t v, uint32_t offset) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __shfl_xor(v, int(offset), 32);
#else
    (void)offset;
    return v;
#endif
}

__device__ __forceinline__ float v3_shfl_xor_f32(float v, uint32_t offset) {
    return bits_to_f32(v3_shfl_xor_u32(f32_to_bits(v), offset));
}

// Non-temporal 16-byte load. Clang's AMDGPU backend lowers the builtin to a
// global_load_dwordx4 with streaming cache metadata. HIP's uint4 wrapper type
// is rejected by the builtin, so use an aligned ext_vector_type and unpack.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
using v3_u32x4 = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 v3_load_uint4_nt(const uint8_t* p) {
    const v3_u32x4* q = reinterpret_cast<const v3_u32x4*>(p);
    const v3_u32x4 v = __builtin_nontemporal_load(q);
    uint4 out;
    out.x = v[0];
    out.y = v[1];
    out.z = v[2];
    out.w = v[3];
    return out;
}
#else
__device__ __forceinline__ uint4 v3_load_uint4_nt(const uint8_t* p) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    return *q;
}
#endif

__device__ __forceinline__ uint4 v3_load_uint4_cached(const uint8_t* p) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    return *q;
}

template <uint32_t R, bool kFast>
__device__ __forceinline__ void v3_apply_row(float (&acc)[kRowsPerLane],
                                             uint32_t nibble, uint32_t sc, float x,
                                             uint32_t& local_err) {
    uint32_t wb;
    if constexpr (kFast) {
        wb = v3_weight_fast_bits(nibble, sc);
    } else {
        wb = v3_weight_bits(nibble, sc, local_err);
    }
    acc[R] = v3_fma(bits_to_f32(wb), x, acc[R]);
}

template <uint32_t R0, bool kFast>
__device__ __forceinline__ void v3_apply4_rows(float (&acc)[kRowsPerLane],
                                               uint32_t nib_bits, uint32_t sw, float x,
                                               uint32_t& local_err) {
    if constexpr (kFast) {
        v3_apply_row<R0 + 0u, true>(acc, nib_bits & 0xFu, sw & 0xFFu, x, local_err);
        v3_apply_row<R0 + 1u, true>(acc, (nib_bits >> 4u) & 0xFu, (sw >> 8u) & 0xFFu, x,
                                    local_err);
        v3_apply_row<R0 + 2u, true>(acc, (nib_bits >> 8u) & 0xFu, (sw >> 16u) & 0xFFu, x,
                                    local_err);
        v3_apply_row<R0 + 3u, true>(acc, (nib_bits >> 12u) & 0xFu, (sw >> 24u) & 0xFFu,
                                    x, local_err);
    } else {
        v3_apply_row<R0 + 0u, false>(acc, nib_bits & 0xFu, sw & 0xFFu, x, local_err);
        v3_apply_row<R0 + 1u, false>(acc, (nib_bits >> 4u) & 0xFu,
                                     (sw >> 8u) & 0xFFu, x, local_err);
        v3_apply_row<R0 + 2u, false>(acc, (nib_bits >> 8u) & 0xFu,
                                     (sw >> 16u) & 0xFFu, x, local_err);
        v3_apply_row<R0 + 3u, false>(acc, (nib_bits >> 12u) & 0xFu,
                                     (sw >> 24u) & 0xFFu, x, local_err);
    }
}

template <uint32_t R0>
__device__ __forceinline__ void v3_apply8_rows(float (&acc)[kRowsPerLane],
                                               uint32_t nib_word, uint32_t sw_lo,
                                               uint32_t sw_hi, float x,
                                               uint32_t& local_err) {
    if ((v3_scale_word_bad(sw_lo) | v3_scale_word_bad(sw_hi)) == 0u) {
        v3_apply4_rows<R0, true>(acc, nib_word, sw_lo, x, local_err);
        v3_apply4_rows<R0 + 4u, true>(acc, nib_word >> 16u, sw_hi, x, local_err);
    } else {
        v3_apply4_rows<R0, false>(acc, nib_word, sw_lo, x, local_err);
        v3_apply4_rows<R0 + 4u, false>(acc, nib_word >> 16u, sw_hi, x, local_err);
    }
}

__device__ __forceinline__ void v3_accumulate_group(
    float (&acc)[kRowsPerLane], uint32_t& local_err,
    const uint8_t* __restrict__ nibbles_e, const uint8_t* __restrict__ scales_e,
    uint32_t N, uint32_t tile, uint32_t j, uint32_t half, uint32_t g, float x,
    bool stream_weights) {
    const uint8_t* np = nibbles_e + v3_nibble_offset(N, g, tile, j, half);
    // C > 1 entries replay the same tile in consecutive token passes; keeping
    // those weight lines cached avoids a second HBM read. C == 1 streams.
    const uint4 nw = stream_weights ? v3_load_uint4_nt(np) : v3_load_uint4_cached(np);
    const uint8_t* sp = scales_e + v3_scale_half_offset(N, g, tile, half);
    const uint4 s0 = v3_load_uint4_cached(sp);
    v3_apply8_rows<0u>(acc, nw.x, s0.x, s0.y, x, local_err);
    v3_apply8_rows<8u>(acc, nw.y, s0.z, s0.w, x, local_err);
    const uint4 s1 = v3_load_uint4_cached(sp + 16u);
    v3_apply8_rows<16u>(acc, nw.z, s1.x, s1.y, x, local_err);
    v3_apply8_rows<24u>(acc, nw.w, s1.z, s1.w, x, local_err);
}

__device__ __forceinline__ float v3_load_x_checked(
    const float* __restrict__ mid_t, uint32_t k, uint32_t& local_err) {
    const float x = mid_t[k];
    if (is_nonfinite_bits(f32_to_bits(x))) local_err |= kErrNonFiniteInput;
    return x;
}

template <bool kGated>
__device__ __forceinline__ void v3_kernel_impl(
    const float* __restrict__ mid, const uint8_t* __restrict__ nibbles,
    const uint8_t* __restrict__ scales, const CompactRouteTable* __restrict__ route,
    const uint16_t* __restrict__ counts, const uint8_t* __restrict__ glists,
    float* __restrict__ slot_partial, uint32_t* __restrict__ err_flag, uint32_t M,
    uint32_t N, uint32_t K, uint32_t top_k, uint32_t num_experts,
    float* __restrict__ s_partial) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tile_slot = wave >> 1;
    const uint32_t chunk = wave & 1u;
    const uint32_t p = lane & 15u;
    const uint32_t half = lane >> 4;
    const uint32_t j = chunk * kTileLanes + p;
    const uint32_t row0 = blockIdx.x * kBlockRows;
    const uint32_t num_tiles = v3_row_tiles(N);
    const uint32_t tile = blockIdx.x * kTilesPerBlock + tile_slot;
    const bool tile_valid = (tile < num_tiles) && (row0 < N);

    bool bad_launch;
    if constexpr (kGated) {
        bad_launch = w2_v3_gated_bad_launch(
            mid, nibbles, scales, route, counts, glists, slot_partial, err_flag,
            blockDim.x, blockDim.y, blockDim.z, gridDim.x, gridDim.y, gridDim.z, N);
    } else {
        bad_launch = w2_v3_dense_bad_launch(
            mid, nibbles, scales, route, slot_partial, err_flag, blockDim.x,
            blockDim.y, blockDim.z, gridDim.x, gridDim.y, gridDim.z, N);
    }
    const uint32_t dim_err = w2_v3_dim_error(M, N, K, top_k, num_experts);
    if (bad_launch || dim_err != kErrNone) {
        if (blockIdx.x == 0u && blockIdx.y == 0u && blockIdx.z == 0u && tid == 0u)
            flag_error_dev(err_flag, (bad_launch ? kErrLaunchContract : 0u) | dim_err);
        return;
    }
    if (!wave32_ok_dev()) {
        if (blockIdx.x == 0u && blockIdx.y == 0u && blockIdx.z == 0u && tid == 0u)
            flag_error_dev(err_flag, kErrLaunchContract);
        return;
    }
    if (row0 >= N) return;

    const uint32_t z = blockIdx.z;
    const CompactRouteEntry entry = route->entries[z];
    const uint32_t ent_err = route_entry_error(entry, M, top_k, num_experts);
    if (ent_err != kErrNone) {
        if (tid == 0u) flag_error_dev(err_flag, ent_err);
        return;
    }
    if (entry.expert_id == kNoExpert) return;

    uint32_t C, o0, o1, o2, o3;
    entry_active_rows(entry, top_k, C, o0, o1, o2, o3);
    const uint32_t G = K >> 5;
    const uint32_t eid = uint32_t(entry.expert_id);
    const uint8_t* nibbles_e =
        nibbles + size_t(eid) * size_t(v3_nibble_bytes(N, K));
    const uint8_t* scales_e =
        scales + size_t(eid) * size_t(v3_scale_bytes(N, K));
    const uint16_t* counts_z = nullptr;
    const uint8_t* glists_z = nullptr;
    if constexpr (kGated) {
        counts_z = counts + size_t(z) * 32u;
        glists_z = glists + size_t(z) * 32u * size_t(G);
    }

    for (uint32_t pass = 0u; pass < C; ++pass) {
        uint32_t out_idx = o0;
        if (pass == 1u) out_idx = o1;
        else if (pass == 2u) out_idx = o2;
        else if (pass == 3u) out_idx = o3;
        const float* mid_t = mid + size_t(out_idx) * size_t(K);

        float acc[kRowsPerLane];
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
        for (uint32_t r = 0u; r < kRowsPerLane; ++r) acc[r] = 0.0f;
        uint32_t local_err = kErrNone;

        if (tile_valid) {
            if constexpr (kGated) {
                const uint32_t cnt = uint32_t(counts_z[j]);
                const uint8_t* list = glists_z + size_t(j) * size_t(G);
                for (uint32_t i = 0u; i < cnt; ++i) {
                    const uint32_t g = uint32_t(list[i]);
                    const float x =
                        v3_load_x_checked(mid_t, (g << 5) + j, local_err);
                    v3_accumulate_group(acc, local_err, nibbles_e, scales_e, N, tile,
                                        j, half, g, x, C == 1u);
                }
            } else {
                for (uint32_t g = 0u; g < G; ++g) {
                    const float x =
                        v3_load_x_checked(mid_t, (g << 5) + j, local_err);
                    v3_accumulate_group(acc, local_err, nibbles_e, scales_e, N, tile,
                                        j, half, g, x, C == 1u);
                }
            }
        }

        if (tile_valid && chunk == 1u) {
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
            for (uint32_t r = 0u; r < kRowsPerLane; ++r)
                s_partial[(size_t(tile_slot) * kRowsPerLane + r) * kLanes + lane] =
                    acc[r];
        }
        __syncthreads();
        if (tile_valid && chunk == 0u) {
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
            for (uint32_t r = 0u; r < kRowsPerLane; ++r) {
                const float other =
                    s_partial[(size_t(tile_slot) * kRowsPerLane + r) * kLanes + lane];
                acc[r] = v3_add(acc[r], other);
            }
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
            for (uint32_t r = 0u; r < kRowsPerLane; ++r) {
                float v = acc[r];
                float o = v3_shfl_xor_f32(v, 8u);
                if (p < 8u) v = v3_add(v, o);
                o = v3_shfl_xor_f32(v, 4u);
                if (p < 4u) v = v3_add(v, o);
                o = v3_shfl_xor_f32(v, 2u);
                if (p < 2u) v = v3_add(v, o);
                o = v3_shfl_xor_f32(v, 1u);
                if (p < 1u) v = v3_add(v, o);
                acc[r] = v;
            }
            if (p == 0u) {
                const uint32_t row_base = tile * kTileRows + half * kRowsPerLane;
                float* dst = slot_partial + size_t(out_idx) * size_t(N) + row_base;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
                for (uint32_t r = 0u; r < kRowsPerLane; ++r) {
                    const float ev = acc[r];
                    if (!is_finite_f32(ev)) local_err |= kErrNonFiniteCompute;
                    dst[r] = ev;
                }
            }
        }
        if (local_err != kErrNone) flag_error_dev(err_flag, local_err);
        if (pass + 1u < C) __syncthreads();
    }
}

__launch_bounds__(128)
__global__ void relu2_w2_v3_dense_kernel(
    const float* __restrict__ mid, const uint8_t* __restrict__ nibbles,
    const uint8_t* __restrict__ scales, const CompactRouteTable* __restrict__ route,
    float* __restrict__ slot_partial, uint32_t* __restrict__ err_flag, uint32_t M,
    uint32_t N, uint32_t K, uint32_t top_k, uint32_t num_experts) {
    __shared__ float s_partial[kTilesPerBlock * kRowsPerLane * kLanes];
    v3_kernel_impl<false>(mid, nibbles, scales, route, nullptr, nullptr, slot_partial,
                          err_flag, M, N, K, top_k, num_experts, s_partial);
}

__launch_bounds__(128)
__global__ void relu2_w2_v3_gated_kernel(
    const float* __restrict__ mid, const uint8_t* __restrict__ nibbles,
    const uint8_t* __restrict__ scales, const CompactRouteTable* __restrict__ route,
    const uint16_t* __restrict__ counts, const uint8_t* __restrict__ glists,
    float* __restrict__ slot_partial, uint32_t* __restrict__ err_flag, uint32_t M,
    uint32_t N, uint32_t K, uint32_t top_k, uint32_t num_experts) {
    __shared__ float s_partial[kTilesPerBlock * kRowsPerLane * kLanes];
    v3_kernel_impl<true>(mid, nibbles, scales, route, counts, glists, slot_partial,
                         err_flag, M, N, K, top_k, num_experts, s_partial);
}

// ---------------------------------------------------------------------------
// Fast parallel bitmask/list builder:
//   grid = (U, 1, 1), block = 256 threads = 8 waves.
//   Each 8-lane segment owns one group g; each lane loads one float4 (4
//   consecutive neurons) per active token, classifies zeros/unsafe exponents,
//   and ORs 4-bit pieces into a 32-bit group mask with three shfl_xor steps.
//   Eight waves x four groups = 32 groups per block iteration; 75 groups need
//   three iterations. Masks are compacted into per-neuron ascending lists by
//   one wave after a block barrier.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void v3_classify_input(float x, uint32_t safe_field,
                                                  uint32_t bit, uint32_t& m4,
                                                  uint32_t& u4) {
    const uint32_t bits = f32_to_bits(x);
    if (is_zero_bits(bits)) return;
    m4 |= bit;
    const uint32_t ef = (bits >> 23) & 0xFFu;
    if (ef == 0u || ef == 255u || ef < safe_field) u4 |= bit;
}

__launch_bounds__(256)
__global__ void relu2_bitmask_build_v3_kernel(
    const float* __restrict__ mid, const uint32_t* __restrict__ force_masks,
    const uint8_t* __restrict__ safe_min_exp, const CompactRouteTable* __restrict__ route,
    uint32_t* __restrict__ masks, uint16_t* __restrict__ counts,
    uint8_t* __restrict__ glists, uint32_t* __restrict__ err_flag, uint32_t U,
    uint32_t M, uint32_t K, uint32_t top_k, uint32_t num_experts) {
    __shared__ uint32_t s_masks[kMaxBlocks];
    __shared__ uint32_t s_unsafe;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t z = blockIdx.x;
    const bool bad_launch = bitmask_build_v3_bad_launch(
        mid, force_masks, safe_min_exp, route, masks, counts, glists, err_flag,
        blockDim.x, blockDim.y, blockDim.z, gridDim.x, gridDim.y, gridDim.z, U);
    uint32_t dim_err = compact_dim_error(M, top_k, num_experts);
    if (K == 0u || (K % kMxfp4Block) != 0u || K > kMaxNeurons ||
        U > kMaxCompactEntries)
        dim_err |= kErrInvalidDim;
    if (bad_launch || dim_err != kErrNone) {
        if (blockIdx.x == 0u && blockIdx.y == 0u && blockIdx.z == 0u && tid == 0u)
            flag_error_dev(err_flag, (bad_launch ? kErrLaunchContract : 0u) | dim_err);
        return;
    }
    if (!wave32_ok_dev()) {
        if (blockIdx.x == 0u && blockIdx.y == 0u && blockIdx.z == 0u && tid == 0u)
            flag_error_dev(err_flag, kErrLaunchContract);
        return;
    }
    if (z >= U) return;

    const uint32_t G = K >> 5;
    const CompactRouteEntry entry = route->entries[z];
    const uint32_t ent_err = route_entry_error(entry, M, top_k, num_experts);
    if (ent_err != kErrNone) {
        if (tid == 0u) flag_error_dev(err_flag, ent_err);
        return;
    }
    if (entry.expert_id == kNoExpert) {
        for (uint32_t g = tid; g < G; g += kBuildThreads) masks[size_t(z) * G + g] = 0u;
        for (uint32_t j = tid; j < 32u; j += kBuildThreads)
            counts[size_t(z) * 32u + j] = 0u;
        for (uint32_t i = tid; i < 32u * G; i += kBuildThreads)
            glists[size_t(z) * 32u * G + i] = 0u;
        return;
    }

    uint32_t C, o0, o1, o2, o3;
    entry_active_rows(entry, top_k, C, o0, o1, o2, o3);
    const uint32_t eid = uint32_t(entry.expert_id);
    const uint32_t* force_e = force_masks + size_t(eid) * size_t(G);
    const uint8_t* safe_e = safe_min_exp + size_t(eid) * size_t(G) * 32u;
    const uint32_t chunk = lane & 7u;
    const uint32_t group_slot = lane >> 3u;

    if (tid == 0u) s_unsafe = 0u;
    __syncthreads();

    const uint32_t iter_stride = kBuildWaves * kBuildGroupsPerWave;
    for (uint32_t base = 0u; base < G; base += iter_stride) {
        const uint32_t g = base + wave * kBuildGroupsPerWave + group_slot;
        uint32_t m4 = 0u;
        uint32_t u4 = 0u;
        if (g < G) {
            const uint32_t j0 = chunk * 4u;
            const uint8_t* sf = safe_e + size_t(g) * 32u + j0;
            const uint32_t s0 = uint32_t(sf[0]);
            const uint32_t s1 = uint32_t(sf[1]);
            const uint32_t s2 = uint32_t(sf[2]);
            const uint32_t s3 = uint32_t(sf[3]);
            const uint32_t col = (g << 5) + j0;
            for (uint32_t t = 0u; t < C; ++t) {
                const uint32_t row = (t == 0u) ? o0 : (t == 1u) ? o1
                                                               : (t == 2u) ? o2 : o3;
                const float4 x4 = *reinterpret_cast<const float4*>(
                    mid + size_t(row) * size_t(K) + col);
                v3_classify_input(x4.x, s0, 1u, m4, u4);
                v3_classify_input(x4.y, s1, 2u, m4, u4);
                v3_classify_input(x4.z, s2, 4u, m4, u4);
                v3_classify_input(x4.w, s3, 8u, m4, u4);
            }
        }
        uint32_t active_word = (m4 & 0xFu) << (chunk * 4u);
        uint32_t unsafe_word = (u4 & 0xFu) << (chunk * 4u);
        active_word |= v3_shfl_xor_u32(active_word, 4u);
        active_word |= v3_shfl_xor_u32(active_word, 2u);
        active_word |= v3_shfl_xor_u32(active_word, 1u);
        unsafe_word |= v3_shfl_xor_u32(unsafe_word, 4u);
        unsafe_word |= v3_shfl_xor_u32(unsafe_word, 2u);
        unsafe_word |= v3_shfl_xor_u32(unsafe_word, 1u);
        if (g < G && chunk == 0u) {
            s_masks[g] = active_word | force_e[g];
            if (unsafe_word != 0u) atomicOr(&s_unsafe, unsafe_word);
        }
    }
    __syncthreads();
    const uint32_t unsafe = s_unsafe;
    if (unsafe != 0u && tid < G) s_masks[tid] |= unsafe;
    __syncthreads();
    if (tid < G) masks[size_t(z) * G + tid] = s_masks[tid];
    if (tid < 32u) {
        uint32_t cnt = 0u;
        uint8_t* list = glists + (size_t(z) * 32u + tid) * size_t(G);
        for (uint32_t g = 0u; g < G; ++g) {
            if (((s_masks[g] >> tid) & 1u) != 0u) {
                list[cnt] = uint8_t(g);
                ++cnt;
            }
        }
        counts[size_t(z) * 32u + tid] = uint16_t(cnt);
    }
}

// ---------------------------------------------------------------------------
// Host launch helpers.
// ---------------------------------------------------------------------------
inline hipError_t relu2_launch_bitmask_build_v3(
    const float* mid, const uint32_t* force_masks, const uint8_t* safe_min_exp,
    const CompactRouteTable* route, uint32_t* masks, uint16_t* counts, uint8_t* glists,
    uint32_t* err_flag, uint32_t U, uint32_t M, uint32_t K, uint32_t top_k,
    uint32_t num_experts, hipStream_t stream = nullptr) {
    if (U == 0u) return hipSuccess;
    hipLaunchKernelGGL(relu2_bitmask_build_v3_kernel, dim3(U, 1u, 1u),
                       dim3(kBuildThreads, 1u, 1u), 0, stream, mid, force_masks,
                       safe_min_exp, route, masks, counts, glists, err_flag, U, M, K,
                       top_k, num_experts);
    return hipGetLastError();
}

inline hipError_t relu2_launch_w2_v3_gated(
    const float* mid, const uint8_t* nibbles, const uint8_t* scales,
    const CompactRouteTable* route, const uint16_t* counts, const uint8_t* glists,
    float* slot_partial, uint32_t* err_flag, uint32_t M, uint32_t N, uint32_t K,
    uint32_t top_k, uint32_t num_experts, uint32_t U, hipStream_t stream = nullptr) {
    if (U == 0u) return hipSuccess;
    const uint32_t gx = ceil_div_u32(N, kBlockRows);
    hipLaunchKernelGGL(relu2_w2_v3_gated_kernel, dim3(gx == 0u ? 1u : gx, 1u, U),
                       dim3(kBlockThreads, 1u, 1u), 0, stream, mid, nibbles, scales,
                       route, counts, glists, slot_partial, err_flag, M, N, K, top_k,
                       num_experts);
    return hipGetLastError();
}

inline hipError_t relu2_launch_w2_v3_dense(
    const float* mid, const uint8_t* nibbles, const uint8_t* scales,
    const CompactRouteTable* route, float* slot_partial, uint32_t* err_flag, uint32_t M,
    uint32_t N, uint32_t K, uint32_t top_k, uint32_t num_experts, uint32_t U,
    hipStream_t stream = nullptr) {
    if (U == 0u) return hipSuccess;
    const uint32_t gx = ceil_div_u32(N, kBlockRows);
    hipLaunchKernelGGL(relu2_w2_v3_dense_kernel, dim3(gx == 0u ? 1u : gx, 1u, U),
                       dim3(kBlockThreads, 1u, 1u), 0, stream, mid, nibbles, scales,
                       route, slot_partial, err_flag, M, N, K, top_k, num_experts);
    return hipGetLastError();
}

}  // namespace relu2w2
