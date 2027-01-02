// Bitmask-gated neuron-major transposed MXFP4 down_proj (W2) kernels for gfx1151.
//
// Wave32 (gfx1151 RDNA 3.5), M=1..4 verify tokens, top_k<=10, 0 FP64, no private
// scratch. Three kernels + one dense unskipped baseline:
//
//   1. relu2_bitmask_build_kernel : block=128 (4 waves), grid=(ceil(U/4),1,1).
//        One wave per compact route entry z. Builds the union active mask
//        (any active token mid[row*K+k] != 0.0f, OR offline non-finite force_mask)
//        in shared memory and compacts per-j (j = k % 32) active K-block lists
//        (counts[32], g_lists[32*G], uint8 g because K <= 8192).
//   2. relu2_w2_gated_kernel : block=128, grid=(ceil(N/128),1,U).
//        Each wave owns one 32-row output tile (lane = output row). For each
//        j in 0..3 it computes the exact LD-AA1 lane-tree leaves for neuron
//        classes j, j+16, j+8, j+24, j+4, j+20, j+12, j+28 from the compact
//        active g-lists (neuron-major nibble columns + group-major scale tiles),
//        stages the four C_j partials in LDS (4 tokens x 4 j x 32 lanes x 4 B
//        per wave), then combines D0=C0+C2, D1=C1+C3, E=D0+D1. The arithmetic
//        sequence and operand order are bit-identical to the dense lane-tree.
//   3. relu2_w2_dense_kernel : block=128, grid=(ceil(N/4),1,U).
//        Paired dense unskipped baseline reading the original row-major
//        SwizzlePanel16 W2 layout (LD-AA1/zeroscan contract).
//
// Mock host-syntax check (no hipcc/GPU):
//   clang++ -x c++ -std=c++20 -fsyntax-only -D__HIPCC__ -Imock_hip -I. \
//     -Wall -Wextra -Wpedantic -Wshadow -Werror relu2_bitmask_w2_gfx1151.hip
// Cross-build on the dev build host (never on a compute node):
//   hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off \
//     -fno-fast-math -fno-gpu-flush-denormals-to-zero \
//     -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
//     --offload-arch=gfx1151 -I. -c relu2_bitmask_w2_gfx1151.hip -o relu2.o


#include <hip/hip_runtime.h>

#include "relu2_bitmask_w2_spec.hpp"

namespace relu2w2 {

// gfx1151 is wave32-native. ROCm 7.2 clang exposes no preprocessor macro for the
// wavefront size, so refuse wave64 at compile time when one is provided and also
// fail closed at kernel entry via __builtin_amdgcn_wavefrontsize() (constant-folded).
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)
#error "relu2_bitmask_w2_gfx1151 requires wave32 (gfx1151 / -mno-wavefrontsize64)"
#endif
static_assert(kLanes == 32u && kMaxWindowTokens == 4u, "wave32 4-token layout");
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

// ---------------------------------------------------------------------------
// Dense unskipped baseline (row-major SwizzlePanel16, LD-AA1 contract).
// ---------------------------------------------------------------------------
template <uint32_t C>
__device__ __forceinline__ void relu2_w2_dense_k_loop(
    const SwizzlePanel16* __restrict__ tp, const float* __restrict__ a0,
    const float* __restrict__ a1, const float* __restrict__ a2,
    const float* __restrict__ a3, float* __restrict__ d0, float* __restrict__ d1,
    float* __restrict__ d2, float* __restrict__ d3, uint32_t blocks, uint32_t r,
    uint32_t lane, uint32_t& local_err) {
    static_assert(C >= 1u && C <= kMaxWindowTokens);
    (void)a1;
    (void)a2;
    (void)a3;
    (void)d1;
    (void)d2;
    (void)d3;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    for (uint32_t g = 0u; g < blocks; ++g) {
        const SwizzlePanel16& panel = tp[g];
        const uint8_t sc = panel.scales[r];
        if (sc == 0xFFu) local_err |= kErrScaleNaN;
        const uint32_t word = load_panel_word_for_lane(panel.data[r], lane);
        const uint8_t nib = lane_nibble_word(word, lane);
        const float w = weight_from_panel(nib, sc);
        if (sc != 0xFFu && !is_finite_f32(w)) local_err |= kErrNonFiniteCompute;
        const uint32_t kcol = g * kMxfp4Block + lane;
        {
            const float x = a0[kcol];
            if (!is_finite_f32(x)) local_err |= kErrNonFiniteInput;
            acc0 = strict_f32_fma(w, x, acc0);
        }
        if constexpr (C >= 2u) {
            const float x = a1[kcol];
            if (!is_finite_f32(x)) local_err |= kErrNonFiniteInput;
            acc1 = strict_f32_fma(w, x, acc1);
        }
        if constexpr (C >= 3u) {
            const float x = a2[kcol];
            if (!is_finite_f32(x)) local_err |= kErrNonFiniteInput;
            acc2 = strict_f32_fma(w, x, acc2);
        }
        if constexpr (C >= 4u) {
            const float x = a3[kcol];
            if (!is_finite_f32(x)) local_err |= kErrNonFiniteInput;
            acc3 = strict_f32_fma(w, x, acc3);
        }
    }
    {
        const float total = tree_reduce32_wave(acc0);
        if (lane == 0u) {
            if (!is_finite_f32(total)) local_err |= kErrNonFiniteCompute;
            d0[0] = total;
        }
    }
    if constexpr (C >= 2u) {
        const float total = tree_reduce32_wave(acc1);
        if (lane == 0u) {
            if (!is_finite_f32(total)) local_err |= kErrNonFiniteCompute;
            d1[0] = total;
        }
    }
    if constexpr (C >= 3u) {
        const float total = tree_reduce32_wave(acc2);
        if (lane == 0u) {
            if (!is_finite_f32(total)) local_err |= kErrNonFiniteCompute;
            d2[0] = total;
        }
    }
    if constexpr (C >= 4u) {
        const float total = tree_reduce32_wave(acc3);
        if (lane == 0u) {
            if (!is_finite_f32(total)) local_err |= kErrNonFiniteCompute;
            d3[0] = total;
        }
    }
}

__launch_bounds__(128)
__global__ void relu2_w2_dense_kernel(
    const float* __restrict__ mid, const SwizzlePanel16* __restrict__ panels,
    const CompactRouteTable* __restrict__ route, float* __restrict__ slot_partial,
    uint32_t* __restrict__ err_flag, uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
    uint32_t num_experts) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const bool bad_launch = w2_dense_bad_launch(
        mid, panels, route, slot_partial, err_flag, blockDim.x, blockDim.y, blockDim.z,
        gridDim.x, gridDim.y, gridDim.z, N);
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
    const uint32_t row = blockIdx.x * 4u + wave;
    if (row >= N) return;
    const uint32_t z = blockIdx.z;
    const CompactRouteEntry entry = route->entries[z];
    const uint32_t ent_err = route_entry_error(entry, M, top_k, num_experts);
    if (ent_err != kErrNone) {
        flag_error_dev(err_flag, ent_err);
        return;
    }
    if (entry.expert_id == kNoExpert) return;

    const uint32_t mask = uint32_t(entry.token_mask);
    uint32_t n = 0u;
    uint32_t o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
    if ((mask & 1u) != 0u) {
        o0 = uint32_t(entry.slot_indices[0]);
        n = 1u;
    }
    if ((mask & 2u) != 0u) {
        const uint32_t o = 1u * top_k + uint32_t(entry.slot_indices[1]);
        if (n == 0u) o0 = o;
        else o1 = o;
        ++n;
    }
    if ((mask & 4u) != 0u) {
        const uint32_t o = 2u * top_k + uint32_t(entry.slot_indices[2]);
        if (n == 0u) o0 = o;
        else if (n == 1u) o1 = o;
        else o2 = o;
        ++n;
    }
    if ((mask & 8u) != 0u) {
        const uint32_t o = 3u * top_k + uint32_t(entry.slot_indices[3]);
        if (n == 0u) o0 = o;
        else if (n == 1u) o1 = o;
        else if (n == 2u) o2 = o;
        else o3 = o;
        ++n;
    }

    const uint32_t blocks = K / kMxfp4Block;
    const uint32_t tiles = N / kSwizzleTileN;
    const uint32_t tile_n = row >> 4;
    const uint32_t r = row & 15u;
    const uint64_t pp = uint64_t(tiles) * uint64_t(blocks);
    const SwizzlePanel16* tp = panels + size_t(entry.expert_id) * pp +
                               size_t(tile_n) * uint64_t(blocks);
    const float* ap0 = mid + size_t(o0) * K;
    const float* ap1 = (n > 1u) ? (mid + size_t(o1) * K) : ap0;
    const float* ap2 = (n > 2u) ? (mid + size_t(o2) * K) : ap0;
    const float* ap3 = (n > 3u) ? (mid + size_t(o3) * K) : ap0;
    float* dp0 = slot_partial + size_t(o0) * N + row;
    float* dp1 = (n > 1u) ? (slot_partial + size_t(o1) * N + row) : dp0;
    float* dp2 = (n > 2u) ? (slot_partial + size_t(o2) * N + row) : dp0;
    float* dp3 = (n > 3u) ? (slot_partial + size_t(o3) * N + row) : dp0;

    uint32_t local_err = kErrNone;
    switch (n) {
        case 1u:
            relu2_w2_dense_k_loop<1u>(tp, ap0, ap1, ap2, ap3, dp0, dp1, dp2, dp3,
                                      blocks, r, lane, local_err);
            break;
        case 2u:
            relu2_w2_dense_k_loop<2u>(tp, ap0, ap1, ap2, ap3, dp0, dp1, dp2, dp3,
                                      blocks, r, lane, local_err);
            break;
        case 3u:
            relu2_w2_dense_k_loop<3u>(tp, ap0, ap1, ap2, ap3, dp0, dp1, dp2, dp3,
                                      blocks, r, lane, local_err);
            break;
        case 4u:
            relu2_w2_dense_k_loop<4u>(tp, ap0, ap1, ap2, ap3, dp0, dp1, dp2, dp3,
                                      blocks, r, lane, local_err);
            break;
        default:
            local_err |= kErrRouteTable;
            break;
    }
    if (local_err != kErrNone) flag_error_dev(err_flag, local_err);
}

// ---------------------------------------------------------------------------
// Bitmask-gated neuron-major W2 kernel.
// ---------------------------------------------------------------------------
template <uint32_t C>
__device__ __forceinline__ Acc4 relu2_w2_eval_leaf_dev(
    uint32_t j, uint32_t n, uint32_t N, uint32_t G, const uint16_t* counts_z,
    const uint8_t* glists_z, const uint8_t* nibbles, const uint8_t* scales,
    const float* m0, const float* m1, const float* m2, const float* m3,
    uint32_t& local_err) {
    return w2_eval_leaf<C>(j, n, N, G, uint32_t(counts_z[j]),
                           glists_z + size_t(j) * G, nibbles, scales, m0, m1, m2, m3,
                           local_err, nullptr);
}

template <uint32_t C>
__device__ __forceinline__ void relu2_w2_gated_body(
    const float* __restrict__ mid, const uint8_t* __restrict__ nm_nibbles,
    const uint8_t* __restrict__ nm_scales, const CompactRouteEntry entry, uint32_t mask,
    uint32_t wave, uint32_t lane, uint32_t row0, const uint16_t* __restrict__ counts,
    const uint8_t* __restrict__ glists, float* __restrict__ slot_partial,
    uint32_t* __restrict__ err_flag, uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
    uint32_t z, float* __restrict__ sp) {
    (void)err_flag;
    uint32_t o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
    uint32_t seen = 0u;
    for (uint32_t m = 0u; m < M; ++m) {
        if ((mask & (1u << m)) == 0u) continue;
        const uint32_t o = m * top_k + uint32_t(entry.slot_indices[m]);
        if (seen == 0u) o0 = o;
        else if (seen == 1u) o1 = o;
        else if (seen == 2u) o2 = o;
        else o3 = o;
        ++seen;
    }
    (void)o1;
    (void)o2;
    (void)o3;
    const float* m0 = mid + size_t(o0) * K;
    const float* m1 = (C >= 2u) ? (mid + size_t(o1) * K) : m0;
    const float* m2 = (C >= 3u) ? (mid + size_t(o2) * K) : m0;
    const float* m3 = (C >= 4u) ? (mid + size_t(o3) * K) : m0;

    const uint32_t G = K / kMxfp4Block;
    const uint32_t eid = uint32_t(entry.expert_id);
    const uint8_t* nibbles = nm_nibbles + size_t(eid) * nm_nibble_bytes(N, K);
    const uint8_t* scales = nm_scales + size_t(eid) * nm_scale_bytes(N, K);
    const uint16_t* counts_z = counts + size_t(z) * 32u;
    const uint8_t* glists_z = glists + size_t(z) * 32u * G;
    const uint32_t n = row0 + lane;
    float* sp_wave = sp + size_t(wave) * (4u * 4u * kLanes);

    uint32_t local_err = kErrNone;
    for (uint32_t jj = 0u; jj < 4u; ++jj) {
        const Acc4 s0 = relu2_w2_eval_leaf_dev<C>(jj, n, N, G, counts_z, glists_z,
                                                  nibbles, scales, m0, m1, m2, m3,
                                                  local_err);
        const Acc4 s16 = relu2_w2_eval_leaf_dev<C>(jj + 16u, n, N, G, counts_z, glists_z,
                                                   nibbles, scales, m0, m1, m2, m3,
                                                   local_err);
        const Acc4 A0 = acc_add<C>(s0, s16);
        const Acc4 s8 = relu2_w2_eval_leaf_dev<C>(jj + 8u, n, N, G, counts_z, glists_z,
                                                  nibbles, scales, m0, m1, m2, m3,
                                                  local_err);
        const Acc4 s24 = relu2_w2_eval_leaf_dev<C>(jj + 24u, n, N, G, counts_z,
                                                   glists_z, nibbles, scales, m0, m1,
                                                   m2, m3, local_err);
        const Acc4 A8 = acc_add<C>(s8, s24);
        const Acc4 B0 = acc_add<C>(A0, A8);
        const Acc4 s4 = relu2_w2_eval_leaf_dev<C>(jj + 4u, n, N, G, counts_z, glists_z,
                                                  nibbles, scales, m0, m1, m2, m3,
                                                  local_err);
        const Acc4 s20 = relu2_w2_eval_leaf_dev<C>(jj + 20u, n, N, G, counts_z,
                                                   glists_z, nibbles, scales, m0, m1,
                                                   m2, m3, local_err);
        const Acc4 A4 = acc_add<C>(s4, s20);
        const Acc4 s12 = relu2_w2_eval_leaf_dev<C>(jj + 12u, n, N, G, counts_z,
                                                   glists_z, nibbles, scales, m0, m1,
                                                   m2, m3, local_err);
        const Acc4 s28 = relu2_w2_eval_leaf_dev<C>(jj + 28u, n, N, G, counts_z,
                                                   glists_z, nibbles, scales, m0, m1,
                                                   m2, m3, local_err);
        const Acc4 A12 = acc_add<C>(s12, s28);
        const Acc4 B4 = acc_add<C>(A4, A12);
        const Acc4 Cj = acc_add<C>(B0, B4);
        sp_wave[(0u * 4u + jj) * kLanes + lane] = Cj.v0;
        if constexpr (C >= 2u) sp_wave[(1u * 4u + jj) * kLanes + lane] = Cj.v1;
        if constexpr (C >= 3u) sp_wave[(2u * 4u + jj) * kLanes + lane] = Cj.v2;
        if constexpr (C >= 4u) sp_wave[(3u * 4u + jj) * kLanes + lane] = Cj.v3;
    }

    {
        const float c0 = sp_wave[(0u * 4u + 0u) * kLanes + lane];
        const float c1 = sp_wave[(0u * 4u + 1u) * kLanes + lane];
        const float c2 = sp_wave[(0u * 4u + 2u) * kLanes + lane];
        const float c3 = sp_wave[(0u * 4u + 3u) * kLanes + lane];
        const float d0 = strict_f32_add(c0, c2);
        const float d1 = strict_f32_add(c1, c3);
        const float e0 = strict_f32_add(d0, d1);
        if (!is_finite_f32(e0)) local_err |= kErrNonFiniteCompute;
        slot_partial[size_t(o0) * N + n] = e0;
    }
    if constexpr (C >= 2u) {
        constexpr uint32_t base = 1u * 4u * kLanes;
        const float c0 = sp_wave[base + 0u * kLanes + lane];
        const float c1 = sp_wave[base + 1u * kLanes + lane];
        const float c2 = sp_wave[base + 2u * kLanes + lane];
        const float c3 = sp_wave[base + 3u * kLanes + lane];
        const float d0 = strict_f32_add(c0, c2);
        const float d1 = strict_f32_add(c1, c3);
        const float e1 = strict_f32_add(d0, d1);
        if (!is_finite_f32(e1)) local_err |= kErrNonFiniteCompute;
        slot_partial[size_t(o1) * N + n] = e1;
    }
    if constexpr (C >= 3u) {
        constexpr uint32_t base = 2u * 4u * kLanes;
        const float c0 = sp_wave[base + 0u * kLanes + lane];
        const float c1 = sp_wave[base + 1u * kLanes + lane];
        const float c2 = sp_wave[base + 2u * kLanes + lane];
        const float c3 = sp_wave[base + 3u * kLanes + lane];
        const float d0 = strict_f32_add(c0, c2);
        const float d1 = strict_f32_add(c1, c3);
        const float e2 = strict_f32_add(d0, d1);
        if (!is_finite_f32(e2)) local_err |= kErrNonFiniteCompute;
        slot_partial[size_t(o2) * N + n] = e2;
    }
    if constexpr (C >= 4u) {
        constexpr uint32_t base = 3u * 4u * kLanes;
        const float c0 = sp_wave[base + 0u * kLanes + lane];
        const float c1 = sp_wave[base + 1u * kLanes + lane];
        const float c2 = sp_wave[base + 2u * kLanes + lane];
        const float c3 = sp_wave[base + 3u * kLanes + lane];
        const float d0 = strict_f32_add(c0, c2);
        const float d1 = strict_f32_add(c1, c3);
        const float e3 = strict_f32_add(d0, d1);
        if (!is_finite_f32(e3)) local_err |= kErrNonFiniteCompute;
        slot_partial[size_t(o3) * N + n] = e3;
    }
    if (local_err != kErrNone) flag_error_dev(err_flag, local_err);
}

__launch_bounds__(128)
__global__ void relu2_w2_gated_kernel(
    const float* __restrict__ mid, const uint8_t* __restrict__ nm_nibbles,
    const uint8_t* __restrict__ nm_scales, const CompactRouteTable* __restrict__ route,
    const uint16_t* __restrict__ counts, const uint8_t* __restrict__ glists,
    float* __restrict__ slot_partial, uint32_t* __restrict__ err_flag, uint32_t M,
    uint32_t N, uint32_t K, uint32_t top_k, uint32_t num_experts) {
    __shared__ float s_part[4][4][4][kLanes];  // [wave][token][j 0..3][lane] = 8 KiB
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const bool bad_launch = w2_gated_bad_launch(
        mid, nm_nibbles, nm_scales, route, counts, glists, slot_partial, err_flag,
        blockDim.x, blockDim.y, blockDim.z, gridDim.x, gridDim.y, gridDim.z, N);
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
    const uint32_t tile = blockIdx.x * 4u + wave;
    const uint32_t row0 = tile * kLanes;
    if (row0 >= N) return;
    const uint32_t z = blockIdx.z;
    const CompactRouteEntry entry = route->entries[z];
    const uint32_t ent_err = route_entry_error(entry, M, top_k, num_experts);
    if (ent_err != kErrNone) {
        flag_error_dev(err_flag, ent_err);
        return;
    }
    if (entry.expert_id == kNoExpert) return;
    const uint32_t mask = uint32_t(entry.token_mask);
    uint32_t C = 0u;
    if ((mask & 1u) != 0u) ++C;
    if ((mask & 2u) != 0u) ++C;
    if ((mask & 4u) != 0u) ++C;
    if ((mask & 8u) != 0u) ++C;
    float* sp = &s_part[0][0][0][0];
    switch (C) {
        case 1u:
            relu2_w2_gated_body<1u>(mid, nm_nibbles, nm_scales, entry, mask, wave, lane,
                                    row0, counts, glists, slot_partial, err_flag, M, N,
                                    K, top_k, z, sp);
            break;
        case 2u:
            relu2_w2_gated_body<2u>(mid, nm_nibbles, nm_scales, entry, mask, wave, lane,
                                    row0, counts, glists, slot_partial, err_flag, M, N,
                                    K, top_k, z, sp);
            break;
        case 3u:
            relu2_w2_gated_body<3u>(mid, nm_nibbles, nm_scales, entry, mask, wave, lane,
                                    row0, counts, glists, slot_partial, err_flag, M, N,
                                    K, top_k, z, sp);
            break;
        case 4u:
            relu2_w2_gated_body<4u>(mid, nm_nibbles, nm_scales, entry, mask, wave, lane,
                                    row0, counts, glists, slot_partial, err_flag, M, N,
                                    K, top_k, z, sp);
            break;
        default:
            flag_error_dev(err_flag, kErrRouteTable);
            break;
    }
}

// ---------------------------------------------------------------------------
// Bitmask / compact active-list builder kernel.
// ---------------------------------------------------------------------------
template <uint32_t C>
__device__ __forceinline__ void relu2_bitmask_build_body(
    const float* __restrict__ mid, const uint32_t* __restrict__ force_masks,
    const CompactRouteEntry entry, uint32_t mask, uint32_t lane, uint32_t z,
    uint32_t M, uint32_t K, uint32_t top_k, uint32_t* __restrict__ masks,
    uint32_t* __restrict__ s_masks) {
    uint32_t o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
    uint32_t seen = 0u;
    for (uint32_t m = 0u; m < M; ++m) {
        if ((mask & (1u << m)) == 0u) continue;
        const uint32_t o = m * top_k + uint32_t(entry.slot_indices[m]);
        if (seen == 0u) o0 = o;
        else if (seen == 1u) o1 = o;
        else if (seen == 2u) o2 = o;
        else o3 = o;
        ++seen;
    }
    (void)o1;
    (void)o2;
    (void)o3;
    const float* m0 = mid + size_t(o0) * K;
    const float* m1 = (C >= 2u) ? (mid + size_t(o1) * K) : m0;
    const float* m2 = (C >= 3u) ? (mid + size_t(o2) * K) : m0;
    const float* m3 = (C >= 4u) ? (mid + size_t(o3) * K) : m0;
    (void)m1;
    (void)m2;
    (void)m3;
    const uint32_t G = K / kMxfp4Block;
    const uint32_t eid = uint32_t(entry.expert_id);
    const uint32_t* fmp = force_masks + size_t(eid) * G;
    uint32_t* g_masks = masks + size_t(z) * G;
    for (uint32_t g = 0u; g < G; ++g) {
        const uint32_t k = (g << 5) + lane;
        bool act = (m0[k] != 0.0f);
        if constexpr (C >= 2u) act = act || (m1[k] != 0.0f);
        if constexpr (C >= 3u) act = act || (m2[k] != 0.0f);
        if constexpr (C >= 4u) act = act || (m3[k] != 0.0f);
        uint32_t word = act ? (1u << lane) : 0u;
        word = wave32_or_reduce32(word);
        if (lane == 0u) {
            const uint32_t full = word | fmp[g];
            s_masks[g] = full;
            g_masks[g] = full;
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
        mid, force_masks, route, masks, counts, glists, err_flag, blockDim.x,
        blockDim.y, blockDim.z, gridDim.x, gridDim.y, gridDim.z, U);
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
            flag_error_dev(err_flag, ent_err);
        } else if (entry.expert_id != kNoExpert) {
            active = true;
        }
    }
    uint32_t* s_my = &s_masks[wave][0];
    if (active) {
        const uint32_t mask = uint32_t(entry.token_mask);
        uint32_t C = 0u;
        if ((mask & 1u) != 0u) ++C;
        if ((mask & 2u) != 0u) ++C;
        if ((mask & 4u) != 0u) ++C;
        if ((mask & 8u) != 0u) ++C;
        switch (C) {
            case 1u:
                relu2_bitmask_build_body<1u>(mid, force_masks, entry, mask, lane, z, M,
                                             K, top_k, masks, s_my);
                break;
            case 2u:
                relu2_bitmask_build_body<2u>(mid, force_masks, entry, mask, lane, z, M,
                                             K, top_k, masks, s_my);
                break;
            case 3u:
                relu2_bitmask_build_body<3u>(mid, force_masks, entry, mask, lane, z, M,
                                             K, top_k, masks, s_my);
                break;
            case 4u:
                relu2_bitmask_build_body<4u>(mid, force_masks, entry, mask, lane, z, M,
                                             K, top_k, masks, s_my);
                break;
            default:
                flag_error_dev(err_flag, kErrRouteTable);
                active = false;
                break;
        }
    }
    __syncthreads();
    if (active) {
        const uint32_t G = K / kMxfp4Block;
        uint8_t* list = glists + (size_t(z) * 32u + size_t(lane)) * G;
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
    hipLaunchKernelGGL(relu2_bitmask_build_kernel, grid, dim3(128u, 1u, 1u), 0, stream,
                       mid, force_masks, route, masks, counts, glists, err_flag, U, M, K,
                       top_k, num_experts);
    return hipGetLastError();
}

inline hipError_t relu2_launch_w2_gated(const float* mid, const uint8_t* nm_nibbles,
                                        const uint8_t* nm_scales,
                                        const CompactRouteTable* route,
                                        const uint16_t* counts, const uint8_t* glists,
                                        float* slot_partial, uint32_t* err_flag,
                                        uint32_t M, uint32_t N, uint32_t K,
                                        uint32_t top_k, uint32_t num_experts,
                                        uint32_t U, hipStream_t stream = nullptr) {
    if (U == 0u) return hipSuccess;
    const uint32_t gx = ceil_div_u32(N, 128u);
    const dim3 grid(gx == 0u ? 1u : gx, 1u, U);
    hipLaunchKernelGGL(relu2_w2_gated_kernel, grid, dim3(128u, 1u, 1u), 0, stream, mid,
                       nm_nibbles, nm_scales, route, counts, glists, slot_partial, err_flag,
                       M, N, K, top_k, num_experts);
    return hipGetLastError();
}

inline hipError_t relu2_launch_w2_dense(const float* mid, const SwizzlePanel16* panels,
                                        const CompactRouteTable* route,
                                        float* slot_partial, uint32_t* err_flag,
                                        uint32_t M, uint32_t N, uint32_t K,
                                        uint32_t top_k, uint32_t num_experts, uint32_t U,
                                        hipStream_t stream = nullptr) {
    if (U == 0u) return hipSuccess;
    const uint32_t gx = ceil_div_u32(N, 4u);
    const dim3 grid(gx == 0u ? 1u : gx, 1u, U);
    hipLaunchKernelGGL(relu2_w2_dense_kernel, grid, dim3(128u, 1u, 1u), 0, stream, mid,
                       panels, route, slot_partial, err_flag, M, N, K, top_k, num_experts);
    return hipGetLastError();
}

}  // namespace relu2w2
