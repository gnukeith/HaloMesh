// Bitmask-gated neuron-major MXFP4 down_proj (W2) v2 kernels for gfx1151.
//
// Wave32 (gfx1151 RDNA 3.5), M=1..4 verify tokens, top_k<=10, 0 FP64, no private
// scratch. All kernels use block=128 (4 waves). The gated and dense kernels map:
//
//   grid = (ceil_div(N, 128), 1, U), block = 128 (4 waves, wave = jj in 0..3).
//   Row tile = 128 output rows; lane l owns 4 contiguous rows 4*l..4*l+3.
//   Wave jj evaluates the eight leaf classes
//       jj, jj+16, jj+8, jj+24, jj+4, jj+20, jj+12, jj+28
//   and combines them into C_jj in exact tree order. Phase 1 stores C_jj in
//   static 8 KiB LDS (4 jj x 4 tokens x 128 rows x 4 B); wave t (t < C) then
//   combines D0=C0+C2, D1=C1+C3, E=D0+D1 and stores slot_partial[o_t*N + row].
//
// Per active neuron step (j,g): 32 lanes x 2 B nibble load = 64 contiguous
// bytes (rows 4l..4l+3 of neuron k=g*32+j) and 32 lanes x 4 B scale load = 128
// contiguous bytes (4 rows of group g). Four output rows share the nibble/scale
// load and the broadcast activation; the weight decode is branchless and
// bit-exact to weight_from_panel. Token counts 3/4 are split into chunks of at
// most 2 to keep VGPRs <= 64 while preserving per-token FMA chains.
//
// Dense control uses the same v2 layout, tiling and weight helper but loops all
// G groups for every leaf (no masks), giving an honest coalesced baseline.
//
// Mock host-syntax check (no hipcc/GPU):
//   clang++ -x c++ -std=c++20 -fsyntax-only -D__HIPCC__ -Imock_hip -I. \
//     -Wall -Wextra -Wpedantic -Wshadow -Werror relu2_w2_v2_gfx1151.hip
// Cross-build on the dev build host (never on a compute node):
//   hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off \
//     -fno-fast-math -fno-gpu-flush-denormals-to-zero \
//     -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
//     --offload-arch=gfx1151 -I. -c relu2_w2_v2_gfx1151.hip -o relu2_v2.o

#include <hip/hip_runtime.h>

#include "relu2_w2_v2_spec.hpp"

namespace relu2w2 {

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)
#error "relu2_w2_v2_gfx1151 requires wave32 (gfx1151 / -mno-wavefrontsize64)"
#endif
static_assert(kLanes == 32u && kRowsPerLane == 4u, "wave32 4-row tile layout");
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

__device__ __forceinline__ uint32_t wave32_or_reduce(uint32_t u) {
    u |= __shfl_xor(u, 16, 32);
    u |= __shfl_xor(u, 8, 32);
    u |= __shfl_xor(u, 4, 32);
    u |= __shfl_xor(u, 2, 32);
    u |= __shfl_xor(u, 1, 32);
    return u;
}

// Aligned vector loads: 2 nibble bytes (4 rows) and 4 scale bytes (4 rows).
__device__ __forceinline__ uint32_t v2_load_u16_as_u32(const uint8_t* p) {
    uint16_t w = 0u;
    const void* aligned = __builtin_assume_aligned(p, 2);
    __builtin_memcpy(&w, aligned, sizeof(w));
    return uint32_t(w);
}

__device__ __forceinline__ uint32_t v2_load_u32(const uint8_t* p) {
    uint32_t w = 0u;
    const void* aligned = __builtin_assume_aligned(p, 4);
    __builtin_memcpy(&w, aligned, sizeof(w));
    return w;
}

template <uint32_t CT, bool kFast>
__device__ __forceinline__ void v2_apply_loaded_g(
    uint32_t k, uint32_t nw, uint32_t sw, const float* __restrict__ x0,
    const float* __restrict__ x1, Acc4<CT>& acc, uint32_t& local_err) {
    const float xv0 = x0[k];
    local_err |= ((f32_to_bits(xv0) & 0x7F800000u) == 0x7F800000u) ? kErrNonFiniteInput : 0u;
    float xv1 = 0.0f;
    if constexpr (CT >= 2u) {
        xv1 = x1[k];
        local_err |=
            ((f32_to_bits(xv1) & 0x7F800000u) == 0x7F800000u) ? kErrNonFiniteInput : 0u;
    }
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t nib = (nw >> (4u * r)) & 0x0Fu;
        const uint32_t sc = (sw >> (8u * r)) & 0xFFu;
        float w;
        if constexpr (kFast) {
            w = bits_to_f32(v2_weight_fast_bits(nib, sc));
        } else {
            w = bits_to_f32(v2_weight_bits(nib, sc, local_err));
        }
        acc.v[0][r] = v2_fma(w, xv0, acc.v[0][r]);
        if constexpr (CT >= 2u) acc.v[1][r] = v2_fma(w, xv1, acc.v[1][r]);
    }
}

template <uint32_t CT>
__device__ __forceinline__ void v2_eval_dense_leaf(
    uint32_t j, uint32_t G, uint32_t N, const uint8_t* __restrict__ nibbles_e,
    const uint8_t* __restrict__ scales_e, uint32_t nib_row_off, uint32_t scale_row_off,
    const float* __restrict__ x0, const float* __restrict__ x1, Acc4<CT>& acc,
    uint32_t& local_err) {
    acc4_zero(acc);
    const size_t nib_pair_step = size_t(N) * 32u;  // 2 * 16 * N
    const size_t scale_pair_step = size_t(N) * 2u;
    const uint8_t* p = nibbles_e + size_t(j) * size_t(N >> 1) + size_t(nib_row_off);
    const uint8_t* s = scales_e + size_t(scale_row_off);
    uint32_t g = 0u;
    for (; g + 1u < G; g += 2u) {
        const uint8_t* p1 = p + size_t(N) * 16u;
        const uint8_t* s1 = s + size_t(N);
        const uint32_t nw0 = v2_load_u16_as_u32(p);
        const uint32_t sw0 = v2_load_u32(s);
        const uint32_t nw1 = v2_load_u16_as_u32(p1);
        const uint32_t sw1 = v2_load_u32(s1);
        const uint32_t k0 = (g << 5) + j;
        const uint32_t k1 = ((g + 1u) << 5) + j;
        if ((v2_scale_word_bad(sw0) | v2_scale_word_bad(sw1)) == 0u) {
            v2_apply_loaded_g<CT, true>(k0, nw0, sw0, x0, x1, acc, local_err);
            v2_apply_loaded_g<CT, true>(k1, nw1, sw1, x0, x1, acc, local_err);
        } else {
            v2_apply_loaded_g<CT, false>(k0, nw0, sw0, x0, x1, acc, local_err);
            v2_apply_loaded_g<CT, false>(k1, nw1, sw1, x0, x1, acc, local_err);
        }
        p += nib_pair_step;
        s += scale_pair_step;
    }
    if (g < G) {
        const uint32_t nw = v2_load_u16_as_u32(p);
        const uint32_t sw = v2_load_u32(s);
        const uint32_t k = (g << 5) + j;
        if (v2_scale_word_bad(sw) == 0u)
            v2_apply_loaded_g<CT, true>(k, nw, sw, x0, x1, acc, local_err);
        else
            v2_apply_loaded_g<CT, false>(k, nw, sw, x0, x1, acc, local_err);
    }
}

template <uint32_t CT>
__device__ __forceinline__ bool v2_needs_replay(const Acc4<CT>& acc, uint32_t count,
                                                const uint8_t* __restrict__ list,
                                                uint32_t j, const float* __restrict__ x0,
                                                const float* __restrict__ x1) {
    (void)x1;
    bool replay = false;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (uint32_t t = 0u; t < CT; ++t) {
        bool zero_seen = false;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t ab = f32_to_bits(acc.v[t][r]);
            if ((ab & 0x7FFFFFFFu) == 0u) zero_seen = true;
            if (((ab & 0x7F800000u) == 0x7F800000u) && ((ab & 0x007FFFFFu) != 0u))
                replay = true;
        }
        if (zero_seen) {
            const float* xt = (t == 0u) ? x0 : x1;
            for (uint32_t i = 0u; i < count; ++i) {
                const uint32_t g = uint32_t(list[i]);
                if (xt[(g << 5) + j] != 0.0f) {
                    replay = true;
                    break;
                }
            }
        }
    }
    return replay;
}

template <uint32_t CT>
__device__ __forceinline__ void v2_eval_gated_leaf(
    uint32_t j, uint32_t count, uint32_t G, uint32_t N, const uint8_t* __restrict__ list,
    const uint8_t* __restrict__ nibbles_e, const uint8_t* __restrict__ scales_e,
    uint32_t nib_row_off, uint32_t scale_row_off, const float* __restrict__ x0,
    const float* __restrict__ x1, Acc4<CT>& acc, uint32_t& local_err) {
    acc4_zero(acc);
    if (count == 0u) return;
    const uint8_t* nib_j = nibbles_e + size_t(j) * size_t(N >> 1) + size_t(nib_row_off);
    const uint8_t* scale_row = scales_e + size_t(scale_row_off);
    uint32_t g0 = 0u, g1 = 0u;
    if (count >= 2u) {
        g0 = uint32_t(list[0]);
        g1 = uint32_t(list[1]);
    }
    uint32_t i = 0u;
    while (i + 2u <= count) {
        uint32_t next0 = g0, next1 = g1;
        if (i + 2u < count) {
            next0 = uint32_t(list[i + 2u]);
            if (i + 3u < count) next1 = uint32_t(list[i + 3u]);
        }
        // g*N fits uint32 for the v2 shard geometry; nibble offset is (g*N)<<4.
        const uint32_t off0 = g0 * N;
        const uint32_t off1 = g1 * N;
        const uint32_t nw0 = v2_load_u16_as_u32(nib_j + (off0 << 4));
        const uint32_t sw0 = v2_load_u32(scale_row + off0);
        const uint32_t nw1 = v2_load_u16_as_u32(nib_j + (off1 << 4));
        const uint32_t sw1 = v2_load_u32(scale_row + off1);
        const uint32_t k0 = (g0 << 5) + j;
        const uint32_t k1 = (g1 << 5) + j;
        if ((v2_scale_word_bad(sw0) | v2_scale_word_bad(sw1)) == 0u) {
            v2_apply_loaded_g<CT, true>(k0, nw0, sw0, x0, x1, acc, local_err);
            v2_apply_loaded_g<CT, true>(k1, nw1, sw1, x0, x1, acc, local_err);
        } else {
            v2_apply_loaded_g<CT, false>(k0, nw0, sw0, x0, x1, acc, local_err);
            v2_apply_loaded_g<CT, false>(k1, nw1, sw1, x0, x1, acc, local_err);
        }
        g0 = next0;
        g1 = next1;
        i += 2u;
    }
    if ((count & 1u) != 0u) {
        const uint32_t gt = (count == 1u) ? uint32_t(list[0]) : g0;
        const uint32_t offt = gt * N;
        const uint32_t nwt = v2_load_u16_as_u32(nib_j + (offt << 4));
        const uint32_t swt = v2_load_u32(scale_row + offt);
        const uint32_t kt = (gt << 5) + j;
        if (v2_scale_word_bad(swt) == 0u)
            v2_apply_loaded_g<CT, true>(kt, nwt, swt, x0, x1, acc, local_err);
        else
            v2_apply_loaded_g<CT, false>(kt, nwt, swt, x0, x1, acc, local_err);
    }
    if (v2_needs_replay<CT>(acc, count, list, j, x0, x1)) {
        v2_eval_dense_leaf<CT>(j, G, N, nibbles_e, scales_e, nib_row_off, scale_row_off,
                               x0, x1, acc, local_err);
    }
}

template <uint32_t CT, bool kGated>
__device__ __forceinline__ void v2_wave_eval_leaf(
    uint32_t j, uint32_t G, uint32_t N, const uint8_t* __restrict__ nibbles_e,
    const uint8_t* __restrict__ scales_e, const uint16_t* __restrict__ counts_z,
    const uint8_t* __restrict__ glists_z, uint32_t nib_row_off, uint32_t scale_row_off,
    const float* __restrict__ x0, const float* __restrict__ x1, Acc4<CT>& acc,
    uint32_t& local_err) {
    if constexpr (kGated) {
        const uint32_t count = uint32_t(counts_z[j]);
        const uint8_t* list = glists_z + size_t(j) * size_t(G);
        v2_eval_gated_leaf<CT>(j, count, G, N, list, nibbles_e, scales_e, nib_row_off,
                               scale_row_off, x0, x1, acc, local_err);
    } else {
        v2_eval_dense_leaf<CT>(j, G, N, nibbles_e, scales_e, nib_row_off, scale_row_off,
                               x0, x1, acc, local_err);
    }
}

template <uint32_t CT>
__device__ __forceinline__ void v2_store_chunk_to_lds(float* __restrict__ s_cj,
                                                      uint32_t jj, uint32_t chunk_base,
                                                      uint32_t lane,
                                                      const Acc4<CT>& acc) {
    const uint32_t row_base = kRowsPerLane * lane;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (uint32_t t = 0u; t < CT; ++t) {
        float* dst =
            s_cj + (jj * kMaxWindowTokens + chunk_base + t) * kTileRows + row_base;
        dst[0] = acc.v[t][0];
        dst[1] = acc.v[t][1];
        dst[2] = acc.v[t][2];
        dst[3] = acc.v[t][3];
    }
}

template <uint32_t CT>
__device__ __forceinline__ void v2_load_chunk_from_lds(const float* __restrict__ s_cj,
                                                       uint32_t jj, uint32_t chunk_base,
                                                       uint32_t lane, Acc4<CT>& acc) {
    const uint32_t row_base = kRowsPerLane * lane;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (uint32_t t = 0u; t < CT; ++t) {
        const float* src =
            s_cj + (jj * kMaxWindowTokens + chunk_base + t) * kTileRows + row_base;
        acc.v[t][0] = src[0];
        acc.v[t][1] = src[1];
        acc.v[t][2] = src[2];
        acc.v[t][3] = src[3];
    }
}

template <uint32_t CT, bool kGated>
__device__ __forceinline__ void v2_wave_pass(
    uint32_t jj, uint32_t N, uint32_t K, const uint8_t* __restrict__ nibbles_e,
    const uint8_t* __restrict__ scales_e, const uint16_t* __restrict__ counts_z,
    const uint8_t* __restrict__ glists_z, uint32_t nib_row_off, uint32_t scale_row_off,
    const float* __restrict__ x0, const float* __restrict__ x1, uint32_t chunk_base,
    uint32_t lane, float* __restrict__ s_cj, uint32_t& local_err) {
    const uint32_t G = K >> 5;
    Acc4<CT> accA, accB, accC;
    v2_wave_eval_leaf<CT, kGated>(jj, G, N, nibbles_e, scales_e, counts_z, glists_z,
                                  nib_row_off, scale_row_off, x0, x1, accA, local_err);
    v2_wave_eval_leaf<CT, kGated>(jj + 16u, G, N, nibbles_e, scales_e, counts_z, glists_z,
                                  nib_row_off, scale_row_off, x0, x1, accB, local_err);
    acc4_add_inplace(accA, accB);  // A0 = s_jj + s_jj+16
    v2_wave_eval_leaf<CT, kGated>(jj + 8u, G, N, nibbles_e, scales_e, counts_z, glists_z,
                                  nib_row_off, scale_row_off, x0, x1, accB, local_err);
    v2_wave_eval_leaf<CT, kGated>(jj + 24u, G, N, nibbles_e, scales_e, counts_z, glists_z,
                                  nib_row_off, scale_row_off, x0, x1, accC, local_err);
    acc4_add_inplace(accB, accC);  // A8 = s_jj+8 + s_jj+24
    acc4_add_inplace(accA, accB);  // B0 = A0 + A8
    v2_store_chunk_to_lds<CT>(s_cj, jj, chunk_base, lane, accA);
    v2_wave_eval_leaf<CT, kGated>(jj + 4u, G, N, nibbles_e, scales_e, counts_z, glists_z,
                                  nib_row_off, scale_row_off, x0, x1, accA, local_err);
    v2_wave_eval_leaf<CT, kGated>(jj + 20u, G, N, nibbles_e, scales_e, counts_z, glists_z,
                                  nib_row_off, scale_row_off, x0, x1, accB, local_err);
    acc4_add_inplace(accA, accB);  // A4 = s_jj+4 + s_jj+20
    v2_wave_eval_leaf<CT, kGated>(jj + 12u, G, N, nibbles_e, scales_e, counts_z, glists_z,
                                  nib_row_off, scale_row_off, x0, x1, accB, local_err);
    v2_wave_eval_leaf<CT, kGated>(jj + 28u, G, N, nibbles_e, scales_e, counts_z, glists_z,
                                  nib_row_off, scale_row_off, x0, x1, accC, local_err);
    acc4_add_inplace(accB, accC);  // A12 = s_jj+12 + s_jj+28
    acc4_add_inplace(accA, accB);  // B4 = A4 + A12
    v2_load_chunk_from_lds<CT>(s_cj, jj, chunk_base, lane, accB);  // B0
    acc4_add_inplace(accB, accA);  // Cjj = B0 + B4
    v2_store_chunk_to_lds<CT>(s_cj, jj, chunk_base, lane, accB);
}

__device__ __forceinline__ void v2_phase2_store_token(
    uint32_t token, uint32_t lane, uint32_t row0, uint32_t N,
    const float* __restrict__ s_cj, float* __restrict__ slot_partial, uint32_t out_idx,
    uint32_t& local_err) {
    const uint32_t row_rel = kRowsPerLane * lane;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (uint32_t r = 0u; r < kRowsPerLane; ++r) {
        const float c0 = s_cj[(0u * kMaxWindowTokens + token) * kTileRows + row_rel + r];
        const float c1 = s_cj[(1u * kMaxWindowTokens + token) * kTileRows + row_rel + r];
        const float c2 = s_cj[(2u * kMaxWindowTokens + token) * kTileRows + row_rel + r];
        const float c3 = s_cj[(3u * kMaxWindowTokens + token) * kTileRows + row_rel + r];
        const float d0 = v2_add(c0, c2);
        const float d1 = v2_add(c1, c3);
        const float e = v2_add(d0, d1);
        if (!is_finite_f32(e)) local_err |= kErrNonFiniteCompute;
        slot_partial[size_t(out_idx) * size_t(N) + size_t(row0 + row_rel + r)] = e;
    }
}

template <bool kGated>
__device__ __forceinline__ void v2_kernel_impl(
    const float* __restrict__ mid, const uint8_t* __restrict__ nibbles,
    const uint8_t* __restrict__ scales, const CompactRouteTable* __restrict__ route,
    const uint16_t* __restrict__ counts, const uint8_t* __restrict__ glists,
    float* __restrict__ slot_partial, uint32_t* __restrict__ err_flag, uint32_t M,
    uint32_t N, uint32_t K, uint32_t top_k, uint32_t num_experts,
    float* __restrict__ s_cj) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    bool bad_launch = false;
    if constexpr (kGated) {
        bad_launch = w2_v2_gated_bad_launch(
            mid, nibbles, scales, route, counts, glists, slot_partial, err_flag, blockDim.x,
            blockDim.y, blockDim.z, gridDim.x, gridDim.y, gridDim.z, N);
    } else {
        bad_launch = w2_v2_dense_bad_launch(mid, nibbles, scales, route, slot_partial,
                                            err_flag, blockDim.x, blockDim.y, blockDim.z,
                                            gridDim.x, gridDim.y, gridDim.z, N);
    }
    const uint32_t dim_err = w2_dim_error(M, N, K, top_k, num_experts);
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
    const uint32_t row0 = blockIdx.x * kTileRows;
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
    const uint8_t* nibbles_e = nibbles + size_t(eid) * size_t(v2_nibble_bytes(N, K));
    const uint8_t* scales_e = scales + size_t(eid) * size_t(v2_scale_bytes(N, K));
    const uint16_t* counts_z = nullptr;
    const uint8_t* glists_z = nullptr;
    if constexpr (kGated) {
        counts_z = counts + size_t(z) * 32u;
        glists_z = glists + size_t(z) * 32u * size_t(G);
    }
    const float* m0 = mid + size_t(o0) * size_t(K);
    const float* m1 = mid + size_t(o1) * size_t(K);
    const float* m2 = mid + size_t(o2) * size_t(K);
    const float* m3 = mid + size_t(o3) * size_t(K);
    const uint32_t nib_row_off = (row0 >> 1) + 2u * lane;
    const uint32_t scale_row_off = row0 + kRowsPerLane * lane;
    const bool lane_valid = (row0 + kRowsPerLane * lane) < N;

    uint32_t local_err = kErrNone;
    if (lane_valid) {
        switch (C) {
            case 1u:
                v2_wave_pass<1u, kGated>(wave, N, K, nibbles_e, scales_e, counts_z,
                                         glists_z, nib_row_off, scale_row_off, m0, m0, 0u,
                                         lane, s_cj, local_err);
                break;
            case 2u:
                v2_wave_pass<2u, kGated>(wave, N, K, nibbles_e, scales_e, counts_z,
                                         glists_z, nib_row_off, scale_row_off, m0, m1, 0u,
                                         lane, s_cj, local_err);
                break;
            case 3u:
                v2_wave_pass<2u, kGated>(wave, N, K, nibbles_e, scales_e, counts_z,
                                         glists_z, nib_row_off, scale_row_off, m0, m1, 0u,
                                         lane, s_cj, local_err);
                v2_wave_pass<1u, kGated>(wave, N, K, nibbles_e, scales_e, counts_z,
                                         glists_z, nib_row_off, scale_row_off, m2, m2, 2u,
                                         lane, s_cj, local_err);
                break;
            case 4u:
                v2_wave_pass<2u, kGated>(wave, N, K, nibbles_e, scales_e, counts_z,
                                         glists_z, nib_row_off, scale_row_off, m0, m1, 0u,
                                         lane, s_cj, local_err);
                v2_wave_pass<2u, kGated>(wave, N, K, nibbles_e, scales_e, counts_z,
                                         glists_z, nib_row_off, scale_row_off, m2, m3, 2u,
                                         lane, s_cj, local_err);
                break;
            default:
                break;
        }
    }
    __syncthreads();
    if (wave < C && lane_valid) {
        uint32_t out_idx = o0;
        if (wave == 1u) out_idx = o1;
        else if (wave == 2u) out_idx = o2;
        else if (wave == 3u) out_idx = o3;
        v2_phase2_store_token(wave, lane, row0, N, s_cj, slot_partial, out_idx, local_err);
    }
    if (local_err != kErrNone) flag_error_dev(err_flag, local_err);
}

__launch_bounds__(128)
__global__ void relu2_w2_v2_dense_kernel(
    const float* __restrict__ mid, const uint8_t* __restrict__ nibbles,
    const uint8_t* __restrict__ scales, const CompactRouteTable* __restrict__ route,
    float* __restrict__ slot_partial, uint32_t* __restrict__ err_flag, uint32_t M,
    uint32_t N, uint32_t K, uint32_t top_k, uint32_t num_experts) {
    __shared__ float s_cj[kTileWaves * kMaxWindowTokens * kTileRows];  // 8 KiB
    v2_kernel_impl<false>(mid, nibbles, scales, route, nullptr, nullptr, slot_partial,
                          err_flag, M, N, K, top_k, num_experts, s_cj);
}

__launch_bounds__(128)
__global__ void relu2_w2_v2_gated_kernel(
    const float* __restrict__ mid, const uint8_t* __restrict__ nibbles,
    const uint8_t* __restrict__ scales, const CompactRouteTable* __restrict__ route,
    const uint16_t* __restrict__ counts, const uint8_t* __restrict__ glists,
    float* __restrict__ slot_partial, uint32_t* __restrict__ err_flag, uint32_t M,
    uint32_t N, uint32_t K, uint32_t top_k, uint32_t num_experts) {
    __shared__ float s_cj[kTileWaves * kMaxWindowTokens * kTileRows];  // 8 KiB
    v2_kernel_impl<true>(mid, nibbles, scales, route, counts, glists, slot_partial,
                         err_flag, M, N, K, top_k, num_experts, s_cj);
}

// ---------------------------------------------------------------------------
// Bitmask / compact active-list builder (same API/behavior as v1).
// ---------------------------------------------------------------------------
template <uint32_t C>
__device__ __forceinline__ void relu2_bitmask_build_body(
    const float* __restrict__ mid, const uint32_t* __restrict__ force_masks_e, uint32_t o0,
    uint32_t o1, uint32_t o2, uint32_t o3, uint32_t lane, uint32_t K, uint32_t G,
    uint32_t* __restrict__ masks_z, uint32_t* __restrict__ s_my) {
    const float* m0 = mid + size_t(o0) * size_t(K);
    const float* m1 = (C >= 2u) ? (mid + size_t(o1) * size_t(K)) : m0;
    const float* m2 = (C >= 3u) ? (mid + size_t(o2) * size_t(K)) : m0;
    const float* m3 = (C >= 4u) ? (mid + size_t(o3) * size_t(K)) : m0;
    (void)m1;
    (void)m2;
    (void)m3;
    for (uint32_t g = 0u; g < G; ++g) {
        const uint32_t k = (g << 5) + lane;
        bool act = (m0[k] != 0.0f);
        if constexpr (C >= 2u) act = act || (m1[k] != 0.0f);
        if constexpr (C >= 3u) act = act || (m2[k] != 0.0f);
        if constexpr (C >= 4u) act = act || (m3[k] != 0.0f);
        uint32_t word = act ? (1u << lane) : 0u;
        word = wave32_or_reduce(word);
        if (lane == 0u) {
            const uint32_t full = word | force_masks_e[g];
            s_my[g] = full;
            masks_z[g] = full;
        }
    }
}

__launch_bounds__(128)
__global__ void relu2_bitmask_build_kernel(
    const float* __restrict__ mid, const uint32_t* __restrict__ force_masks,
    const CompactRouteTable* __restrict__ route, uint32_t* __restrict__ masks,
    uint16_t* __restrict__ counts, uint8_t* __restrict__ glists,
    uint32_t* __restrict__ err_flag, uint32_t U, uint32_t M, uint32_t K, uint32_t top_k,
    uint32_t num_experts) {
    __shared__ uint32_t s_masks[4][kMaxBlocks];  // 4 KiB
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const bool bad_launch = bitmask_build_bad_launch(
        mid, force_masks, route, masks, counts, glists, err_flag, blockDim.x, blockDim.y,
        blockDim.z, gridDim.x, gridDim.y, gridDim.z, U);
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
    const uint32_t z = blockIdx.x * 4u + wave;
    bool active = false;
    CompactRouteEntry entry{};
    if (z < U) {
        entry = route->entries[z];
        const uint32_t ent_err = route_entry_error(entry, M, top_k, num_experts);
        if (ent_err != kErrNone) {
            if (lane == 0u) flag_error_dev(err_flag, ent_err);
        } else if (entry.expert_id != kNoExpert) {
            active = true;
        }
    }
    uint32_t* s_my = &s_masks[wave][0];
    if (active) {
        const uint32_t G = K >> 5;
        const uint32_t eid = uint32_t(entry.expert_id);
        const uint32_t* force_masks_e = force_masks + size_t(eid) * size_t(G);
        uint32_t* masks_z = masks + size_t(z) * size_t(G);
        uint32_t C, o0, o1, o2, o3;
        entry_active_rows(entry, top_k, C, o0, o1, o2, o3);
        switch (C) {
            case 1u:
                relu2_bitmask_build_body<1u>(mid, force_masks_e, o0, o1, o2, o3, lane, K,
                                             G, masks_z, s_my);
                break;
            case 2u:
                relu2_bitmask_build_body<2u>(mid, force_masks_e, o0, o1, o2, o3, lane, K,
                                             G, masks_z, s_my);
                break;
            case 3u:
                relu2_bitmask_build_body<3u>(mid, force_masks_e, o0, o1, o2, o3, lane, K,
                                             G, masks_z, s_my);
                break;
            case 4u:
                relu2_bitmask_build_body<4u>(mid, force_masks_e, o0, o1, o2, o3, lane, K,
                                             G, masks_z, s_my);
                break;
            default:
                if (lane == 0u) flag_error_dev(err_flag, kErrRouteTable);
                active = false;
                break;
        }
    }
    __syncthreads();
    if (active) {
        const uint32_t G = K >> 5;
        uint8_t* list = glists + (size_t(z) * 32u + size_t(lane)) * size_t(G);
        uint32_t cnt = 0u;
        for (uint32_t g = 0u; g < G; ++g) {
            if (((s_my[g] >> lane) & 1u) != 0u) {
                list[cnt] = uint8_t(g);
                ++cnt;
            }
        }
        counts[size_t(z) * 32u + lane] = uint16_t(cnt);
    }
}

// ---------------------------------------------------------------------------
// Host launch helpers.
// ---------------------------------------------------------------------------
inline hipError_t relu2_launch_bitmask_build(
    const float* mid, const uint32_t* force_masks, const CompactRouteTable* route,
    uint32_t* masks, uint16_t* counts, uint8_t* glists, uint32_t* err_flag, uint32_t U,
    uint32_t M, uint32_t K, uint32_t top_k, uint32_t num_experts,
    hipStream_t stream = nullptr) {
    if (U == 0u) return hipSuccess;
    const uint32_t gx = ceil_div_u32(U, 4u);
    const dim3 grid(gx == 0u ? 1u : gx, 1u, 1u);
    hipLaunchKernelGGL(relu2_bitmask_build_kernel, grid, dim3(128u, 1u, 1u), 0, stream, mid,
                       force_masks, route, masks, counts, glists, err_flag, U, M, K, top_k,
                       num_experts);
    return hipGetLastError();
}

inline hipError_t relu2_launch_w2_v2_gated(
    const float* mid, const uint8_t* nibbles, const uint8_t* scales,
    const CompactRouteTable* route, const uint16_t* counts, const uint8_t* glists,
    float* slot_partial, uint32_t* err_flag, uint32_t M, uint32_t N, uint32_t K,
    uint32_t top_k, uint32_t num_experts, uint32_t U, hipStream_t stream = nullptr) {
    if (U == 0u) return hipSuccess;
    const uint32_t gx = ceil_div_u32(N, kTileRows);
    const dim3 grid(gx == 0u ? 1u : gx, 1u, U);
    hipLaunchKernelGGL(relu2_w2_v2_gated_kernel, grid, dim3(128u, 1u, 1u), 0, stream, mid,
                       nibbles, scales, route, counts, glists, slot_partial, err_flag, M,
                       N, K, top_k, num_experts);
    return hipGetLastError();
}

inline hipError_t relu2_launch_w2_v2_dense(
    const float* mid, const uint8_t* nibbles, const uint8_t* scales,
    const CompactRouteTable* route, float* slot_partial, uint32_t* err_flag, uint32_t M,
    uint32_t N, uint32_t K, uint32_t top_k, uint32_t num_experts, uint32_t U,
    hipStream_t stream = nullptr) {
    if (U == 0u) return hipSuccess;
    const uint32_t gx = ceil_div_u32(N, kTileRows);
    const dim3 grid(gx == 0u ? 1u : gx, 1u, U);
    hipLaunchKernelGGL(relu2_w2_v2_dense_kernel, grid, dim3(128u, 1u, 1u), 0, stream, mid,
                       nibbles, scales, route, slot_partial, err_flag, M, N, K, top_k,
                       num_experts);
    return hipGetLastError();
}

}  // namespace relu2w2
